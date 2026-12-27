"""
Measure text-generation performance of the base and LoRA models.

For every model, precision, batch size and prompt length it records:
- latency: seconds to generate the requested tokens (median of repeats)
- time to first token: seconds to generate one token
- generation speed: new tokens per second for one sequence
- throughput: new tokens per second summed over the batch
- peak GPU memory

Each adapter is measured twice: with separate LoRA layers and merged into
the base weights.

Example:
    python scripts/benchmark_generation.py \
        --adapter rank8=outputs/runs/baseline/adapter \
        --adapter rank16=outputs/runs/rank16_lr5e4/adapter
"""

import argparse
import gc
import json
import statistics
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from slm.modeling import load_model_and_tokenizer, load_trained_model
from slm.utils import (
    get_device,
    load_config,
    peak_memory_mb,
    precision_to_dtype,
    reset_peak_memory,
    resolve_precision,
)

PROMPT_TEXT = (
    "The city council met on Tuesday to discuss the new public library. "
    "Residents asked how long the work would take and what it would cost. "
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--model-config", default="configs/model_lora.yaml")
    parser.add_argument(
        "--adapter", action="append", default=[], metavar="NAME=PATH",
        help="Adapter to measure (repeatable).",
    )
    parser.add_argument("--precisions", nargs="+", default=["fp16", "fp32"],
                        choices=["fp16", "fp32", "bf16"])
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 4])
    parser.add_argument("--prompt-lengths", nargs="+", type=int,
                        default=[32, 256])
    parser.add_argument("--new-tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output-dir", default="results/inference")
    return parser.parse_args()


def make_prompt(tokenizer, length, batch_size, device):
    """A prompt of exactly `length` tokens, repeated for the batch."""
    ids = tokenizer(PROMPT_TEXT)["input_ids"]
    ids = (ids * (length // len(ids) + 1))[:length]
    input_ids = torch.tensor([ids] * batch_size, device=device)
    return {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
    }


@torch.no_grad()
def timed_generate(model, inputs, new_tokens, precision, pad_token_id):
    """Generate exactly `new_tokens` tokens and return the seconds taken."""
    device = inputs["input_ids"].device
    autocast = (
        torch.autocast(device.type, dtype=precision_to_dtype(precision))
        if precision != "fp32"
        else nullcontext()
    )

    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()

    with autocast:
        output = model.generate(
            **inputs,
            max_new_tokens=new_tokens,
            min_new_tokens=new_tokens,  # same work for every model
            do_sample=False,
            use_cache=True,
            pad_token_id=pad_token_id,
        )

    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start

    generated = output.shape[1] - inputs["input_ids"].shape[1]
    if generated != new_tokens:
        raise RuntimeError(f"Expected {new_tokens} tokens, got {generated}.")
    return seconds


def measure(model, tokenizer, args, precision, device):
    """All batch size and prompt length combinations for one model."""
    model.eval()
    rows = []
    pad = tokenizer.pad_token_id

    for batch_size in args.batch_sizes:
        for length in args.prompt_lengths:
            inputs = make_prompt(tokenizer, length, batch_size, device)

            # Warm-up, not measured.
            timed_generate(model, inputs, args.new_tokens, precision, pad)
            reset_peak_memory()

            totals = [
                timed_generate(model, inputs, args.new_tokens, precision, pad)
                for _ in range(args.repeats)
            ]
            firsts = [
                timed_generate(model, inputs, 1, precision, pad)
                for _ in range(args.repeats)
            ]
            latency = statistics.median(totals)

            rows.append({
                "batch_size": batch_size,
                "prompt_tokens": length,
                "new_tokens": args.new_tokens,
                "latency_seconds": latency,
                "latency_std_seconds": statistics.pstdev(totals),
                "first_token_seconds": statistics.median(firsts),
                "tokens_per_second_per_sequence": args.new_tokens / latency,
                "throughput_tokens_per_second":
                    args.new_tokens * batch_size / latency,
                "peak_gpu_memory_mb": peak_memory_mb(),
            })
    return rows


def markdown_table(results):
    lines = [
        "# Generation benchmark",
        "",
        f"Greedy decoding, {results['new_tokens']} new tokens, median of "
        f"{results['repeats']} runs. GPU: {results['gpu']}.",
        "",
        "| Model | Precision | Batch | Prompt | Latency (s) | First token "
        "(s) | Tokens/s per sequence | Throughput tokens/s | Memory (MB) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results["rows"]:
        lines.append(
            f"| {r['model']} | {r['precision']} | {r['batch_size']} | "
            f"{r['prompt_tokens']} | {r['latency_seconds']:.3f} | "
            f"{r['first_token_seconds']:.3f} | "
            f"{r['tokens_per_second_per_sequence']:.1f} | "
            f"{r['throughput_tokens_per_second']:.1f} | "
            f"{r['peak_gpu_memory_mb']:.0f} |"
        )
    return "\n".join(lines) + "\n"


def main():
    args = parse_args()
    config = load_config(args.model_config)
    device = get_device()

    adapters = {}
    for item in args.adapter:
        name, separator, path = item.partition("=")
        if not separator or not (Path(path) / "adapter_config.json").exists():
            raise FileNotFoundError(f"--adapter needs NAME=PATH, got {item!r}")
        adapters[name] = path

    variants = [("base", None, False)]
    for name, path in adapters.items():
        variants.append((name, path, False))
        variants.append((f"{name}_merged", path, True))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "model": config["model"]["name"],
        "gpu": torch.cuda.get_device_name(0)
        if device.type == "cuda" else "none (CPU)",
        "new_tokens": args.new_tokens,
        "repeats": args.repeats,
        "adapters": adapters,
        "rows": [],
    }

    for requested in args.precisions:
        precision = resolve_precision(requested)
        if precision != requested:
            print(f"Skipping {requested}: this device would use {precision}.")
            continue

        for name, path, merge in variants:
            print(f"Measuring {name} ({precision})...", flush=True)
            if path is None:
                model, tokenizer = load_model_and_tokenizer(
                    config=config, precision=precision, for_training=False
                )
            else:
                model, tokenizer = load_trained_model(
                    config=config, adapter_path=path,
                    precision=precision, merge=merge,
                )
            model.to(device)

            for row in measure(model, tokenizer, args, precision, device):
                results["rows"].append(
                    {"model": name, "precision": precision, **row}
                )

            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # Save after every model, so a disconnect loses little.
            (output_dir / "generation.json").write_text(
                json.dumps(results, indent=2)
            )
            (output_dir / "README.md").write_text(markdown_table(results))

    print(markdown_table(results))
    print(f"Saved to {output_dir}")


if __name__ == "__main__":
    main()

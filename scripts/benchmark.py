
"""
Compare a base causal language model with its LoRA fine-tuned version.

Both models are evaluated on the same dataset split and settings.

Metrics:
- Evaluation loss and perplexity
- Next-token accuracy
- Validation forward-pass throughput
- Evaluation time
- Peak GPU memory
- Perplexity change after fine-tuning

Benchmark reliability:
- Warm-up batches are excluded from measurements.
- Each model is measured multiple times.
- Median and standard deviation are reported for timing metrics.
- Only one model is held in memory at a time.
"""

import argparse
import gc
import json
import math
import statistics
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader


# ---------------------------------------------------------
# 1. MAKE PROJECT MODULES IMPORTABLE
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from slm.collator import CausalLMCollator
from slm.data import load_mixed_dataset
from slm.modeling import load_model_and_tokenizer, load_trained_model
from slm.utils import (
    get_device,
    load_config,
    peak_memory_mb,
    precision_to_dtype,
    reset_peak_memory,
    resolve_precision,
)


# ---------------------------------------------------------
# 2. COMMAND-LINE ARGUMENTS
# ---------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark base and LoRA fine-tuned models."
    )

    parser.add_argument(
        "--eval-config",
        default="configs/eval.yaml",
        help="Evaluation settings YAML file.",
    )
    parser.add_argument(
        "--model-config",
        default="configs/model_lora.yaml",
        help="Base model and LoRA configuration.",
    )
    parser.add_argument(
        "--data-config",
        default="configs/datasets.yaml",
        help="Dataset configuration file.",
    )
    parser.add_argument(
        "--model-name",
        default=None,
        help="Optional base model override. Must match the trained adapter.",
    )
    parser.add_argument(
        "--adapter-path",
        default=None,
        help="Path to the saved LoRA adapter.",
    )
    parser.add_argument(
        "--data-dir",
        default="data/processed",
        help="Directory containing prepared datasets.",
    )
    parser.add_argument(
        "--split",
        default=None,
        choices=["train", "validation"],
        help="Dataset split to benchmark.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Evaluation batch size.",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=10,
        help="Maximum measured batches per repetition.",
    )
    parser.add_argument(
        "--warmup-batches",
        type=int,
        default=2,
        help="Warm-up batches per repetition. These are not measured.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Number of measurement repetitions per model.",
    )
    parser.add_argument(
        "--precision",
        default=None,
        choices=["auto", "fp32", "fp16", "bf16"],
        help="Precision used for both models.",
    )
    parser.add_argument(
        "--output",
        default="outputs/logs/benchmark_results.json",
        help="Path for the benchmark results JSON.",
    )

    return parser.parse_args()


# ---------------------------------------------------------
# 3. LOAD AND VALIDATE SETTINGS
# ---------------------------------------------------------

def load_benchmark_settings(args):
    """Load eval.yaml and apply command-line overrides."""

    config = load_config(args.eval_config)

    if "evaluation" not in config:
        raise ValueError(
            "The evaluation section is missing from eval.yaml."
        )

    settings = config["evaluation"]

    split = args.split or settings.get("split", "validation")

    batch_size = (
        args.batch_size
        if args.batch_size is not None
        else settings.get("batch_size", 2)
    )

    precision = args.precision or settings.get("precision", "auto")

    adapter_path = (
        args.adapter_path
        or settings.get("adapter_path", "outputs/adapter")
    )

    if split not in ("train", "validation"):
        raise ValueError("Split must be 'train' or 'validation'.")

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    if args.max_batches is not None and args.max_batches <= 0:
        raise ValueError("Maximum batches must be positive.")

    if args.warmup_batches < 0:
        raise ValueError("Warm-up batches cannot be negative.")

    if args.repeats <= 0:
        raise ValueError("Number of repetitions must be positive.")

    if not adapter_path:
        raise ValueError("Adapter path cannot be empty.")

    return {
        "split": split,
        "batch_size": batch_size,
        "precision": precision,
        "adapter_path": adapter_path,
    }


# ---------------------------------------------------------
# 4. CREATE A SHARED DATA LOADER
# ---------------------------------------------------------

def create_data_loader(
    data_dir,
    split,
    seed,
    tokenizer,
    batch_size,
):
    """Load one dataset and use it for both model evaluations."""

    dataset = load_mixed_dataset(
        processed_dir=data_dir,
        split=split,
        seed=seed,
    )

    if len(dataset) == 0:
        raise ValueError(f"The '{split}' dataset is empty.")

    collator = CausalLMCollator(tokenizer=tokenizer)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    return loader, len(dataset)


# ---------------------------------------------------------
# 5. RUN ONE PASS OVER THE DATASET
# ---------------------------------------------------------

@torch.no_grad()
def run_benchmark_pass(
    model,
    data_loader,
    device,
    precision,
    max_batches,
    warmup=False,
):
    """
    Run either a warm-up pass or a measured evaluation pass.

    Causal next-token predictions use:
        logits[:, :-1] compared with labels[:, 1:]

    Padding labels marked -100 are excluded.
    """

    use_autocast = precision in ("fp16", "bf16")
    autocast_dtype = precision_to_dtype(precision)

    total_loss = 0.0
    total_tokens = 0
    total_correct = 0
    batches_processed = 0

    if device.type == "cuda":
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    for batch_index, batch in enumerate(data_loader):

        if max_batches is not None and batch_index >= max_batches:
            break

        batch = {
            key: value.to(device, non_blocking=True)
            for key, value in batch.items()
        }

        with torch.autocast(
            device_type=device.type,
            dtype=autocast_dtype,
            enabled=use_autocast,
        ):
            outputs = model(**batch)

        batches_processed += 1

        if warmup:
            continue

        labels = batch["labels"]

        shifted_labels = labels[:, 1:]
        predicted_tokens = outputs.logits[:, :-1, :].argmax(dim=-1)

        valid_mask = shifted_labels != -100
        valid_tokens = int(valid_mask.sum().item())

        if valid_tokens == 0:
            continue

        correct_tokens = int(
            (
                (predicted_tokens == shifted_labels)
                & valid_mask
            ).sum().item()
        )

        # The model's mean loss is weighted by valid target tokens.
        batch_loss = outputs.loss.detach().float().item()

        if not math.isfinite(batch_loss):
            raise ValueError(
                "Non-finite loss encountered during benchmarking."
            )

        total_loss += batch_loss * valid_tokens
        total_tokens += valid_tokens
        total_correct += correct_tokens

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed_seconds = time.perf_counter() - start_time

    if warmup:
        return {
            "batches_processed": batches_processed,
            "elapsed_seconds": elapsed_seconds,
        }

    if total_tokens == 0:
        raise ValueError(
            "Benchmark produced zero valid prediction tokens."
        )

    mean_loss = total_loss / total_tokens

    if not math.isfinite(mean_loss):
        raise ValueError("Mean evaluation loss is not finite.")

    try:
        perplexity = math.exp(mean_loss)
    except OverflowError:
        perplexity = float("inf")

    accuracy = total_correct / total_tokens

    if elapsed_seconds <= 0:
        raise ValueError(
            "Measured evaluation time must be positive."
        )

    return {
        "loss": mean_loss,
        "perplexity": perplexity,
        "token_accuracy": accuracy,
        "valid_tokens": total_tokens,
        "correct_tokens": total_correct,
        "batches_processed": batches_processed,
        "elapsed_seconds": elapsed_seconds,
        "tokens_per_second": total_tokens / elapsed_seconds,
    }


# ---------------------------------------------------------
# 6. BENCHMARK ONE MODEL REPEATEDLY
# ---------------------------------------------------------

def benchmark_model(
    model,
    data_loader,
    device,
    precision,
    max_batches,
    warmup_batches,
    repeats,
):
    """
    Warm up and measure one model multiple times.

    Warm-up passes are excluded from reported measurements.
    Timing statistics use the median and population standard
    deviation across repetitions.
    """

    model.eval()

    run_results = []
    warmup_results = []

    for repetition in range(repeats):

        print(
            f"\nRepetition {repetition + 1}/{repeats}"
        )

        # Warm-up: execute forward passes without collecting metrics.
        if warmup_batches > 0:
            warmup_result = run_benchmark_pass(
                model=model,
                data_loader=data_loader,
                device=device,
                precision=precision,
                max_batches=warmup_batches,
                warmup=True,
            )

            warmup_results.append(warmup_result)

            print(
                "Warm-up batches:",
                warmup_result["batches_processed"],
            )

        # Measured pass: start with a fresh DataLoader iteration.
        result = run_benchmark_pass(
            model=model,
            data_loader=data_loader,
            device=device,
            precision=precision,
            max_batches=max_batches,
            warmup=False,
        )

        run_results.append(result)

        print(
            f"Loss: {result['loss']:.4f} | "
            f"PPL: {result['perplexity']:.4f} | "
            f"Accuracy: {result['token_accuracy']:.4f} | "
            f"Tokens/sec: {result['tokens_per_second']:.2f} | "
            f"Time: {result['elapsed_seconds']:.4f}s"
        )

    if not run_results:
        raise RuntimeError("No benchmark repetitions were completed.")

    losses = [item["loss"] for item in run_results]
    accuracies = [item["token_accuracy"] for item in run_results]
    elapsed_times = [
        item["elapsed_seconds"] for item in run_results
    ]
    throughputs = [
        item["tokens_per_second"] for item in run_results
    ]

    # The same validation examples are evaluated in every repetition.
    mean_loss = statistics.mean(losses)

    try:
        perplexity = math.exp(mean_loss)
    except OverflowError as exc:
        raise ValueError(
            "Perplexity overflowed; check the evaluation loss."
        ) from exc
    return {
        "loss": mean_loss,
        "perplexity": perplexity,
        "token_accuracy": statistics.mean(accuracies),
        "valid_tokens_per_run": run_results[0]["valid_tokens"],
        "correct_tokens_per_run": run_results[0]["correct_tokens"],
        "batches_processed_per_run": run_results[0]["batches_processed"],
        "repeats": repeats,
        "elapsed_seconds": statistics.median(elapsed_times),
        "elapsed_seconds_std": statistics.pstdev(elapsed_times),
        "tokens_per_second": statistics.median(throughputs),
        "tokens_per_second_std": statistics.pstdev(throughputs),
        "warmup_batches_per_run": (
            warmup_results[0]["batches_processed"]
            if warmup_results
            else 0
        ),
        "individual_runs": run_results,
    }


# ---------------------------------------------------------
# 7. MAIN BENCHMARK WORKFLOW
# ---------------------------------------------------------

def main():
    args = parse_args()
    settings = load_benchmark_settings(args)

    model_config = load_config(args.model_config)
    data_config = load_config(args.data_config)

    if "model" not in model_config or "name" not in model_config["model"]:
        raise ValueError(
            "The model name is missing from model_lora.yaml."
        )

    # The adapter must use the same base model as training.
    if args.model_name:
        model_config["model"]["name"] = args.model_name

    adapter_path = Path(settings["adapter_path"])

    if not adapter_path.exists():
        raise FileNotFoundError(
            f"Adapter directory does not exist: {adapter_path}"
        )

    if not (adapter_path / "adapter_config.json").exists():
        raise FileNotFoundError(
            f"No adapter_config.json found inside {adapter_path}."
        )

    device = get_device()
    precision = resolve_precision(settings["precision"])

    print("\n========== BENCHMARK SETTINGS ==========")
    print(f"Base model: {model_config['model']['name']}")
    print(f"Adapter: {adapter_path}")
    print(f"Device: {device}")
    print(f"Precision: {precision}")
    print(f"Split: {settings['split']}")
    print(f"Batch size: {settings['batch_size']}")
    print(f"Maximum measured batches: {args.max_batches}")
    print(f"Warm-up batches: {args.warmup_batches}")
    print(f"Measurement repetitions: {args.repeats}")

    data_seed = data_config["project"]["data_seed"]

    # -----------------------------------------------------
    # BASE MODEL
    # -----------------------------------------------------

    print("\nLoading base model...")

    base_model, tokenizer = load_model_and_tokenizer(
        config=model_config,
        precision=precision,
        for_training=False,
    )

    base_model.to(device)

    print("\nLoading benchmark dataset...")

    data_loader, dataset_size = create_data_loader(
        data_dir=args.data_dir,
        split=settings["split"],
        seed=data_seed,
        tokenizer=tokenizer,
        batch_size=settings["batch_size"],
    )

    print(f"Dataset examples: {dataset_size:,}")

    print("\n========== BASE MODEL ==========")

    reset_peak_memory()

    base_metrics = benchmark_model(
        model=base_model,
        data_loader=data_loader,
        device=device,
        precision=precision,
        max_batches=args.max_batches,
        warmup_batches=args.warmup_batches,
        repeats=args.repeats,
    )

    base_memory = peak_memory_mb()

    print("\nBase model summary:")
    print(f"Loss: {base_metrics['loss']:.4f}")
    print(f"Perplexity: {base_metrics['perplexity']:.4f}")
    print(f"Token accuracy: {base_metrics['token_accuracy']:.4f}")
    print(
        "Median validation tokens/sec:",
        f"{base_metrics['tokens_per_second']:.2f}",
    )
    print(
        "Throughput standard deviation:",
        f"{base_metrics['tokens_per_second_std']:.2f}",
    )
    print(
        "Median evaluation time:",
        f"{base_metrics['elapsed_seconds']:.4f}s",
    )
    print(f"Peak GPU memory: {base_memory:.2f} MB")

    # Save the vocabulary for a consistency check after loading the adapter.
    base_vocab = tokenizer.get_vocab()

    # Release the base model before loading the fine-tuned model.
    del base_model
    gc.collect()

    if device.type == "cuda":
        torch.cuda.empty_cache()

    # -----------------------------------------------------
    # FINE-TUNED MODEL
    # -----------------------------------------------------

    print("\nLoading fine-tuned model...")

    tuned_model, tuned_tokenizer = load_trained_model(
        config=model_config,
        adapter_path=str(adapter_path),
        precision=precision,
        merge=False,
    )

    if base_vocab != tuned_tokenizer.get_vocab():
        raise ValueError(
            "Base and fine-tuned model tokenizers do not match."
        )

    tuned_model.to(device)

    print("\n========== FINE-TUNED MODEL ==========")

    reset_peak_memory()

    tuned_metrics = benchmark_model(
        model=tuned_model,
        data_loader=data_loader,
        device=device,
        precision=precision,
        max_batches=args.max_batches,
        warmup_batches=args.warmup_batches,
        repeats=args.repeats,
    )

    tuned_memory = peak_memory_mb()

    print("\nFine-tuned model summary:")
    print(f"Loss: {tuned_metrics['loss']:.4f}")
    print(f"Perplexity: {tuned_metrics['perplexity']:.4f}")
    print(f"Token accuracy: {tuned_metrics['token_accuracy']:.4f}")
    print(
        "Median validation tokens/sec:",
        f"{tuned_metrics['tokens_per_second']:.2f}",
    )
    print(
        "Throughput standard deviation:",
        f"{tuned_metrics['tokens_per_second_std']:.2f}",
    )
    print(
        "Median evaluation time:",
        f"{tuned_metrics['elapsed_seconds']:.4f}s",
    )
    print(f"Peak GPU memory: {tuned_memory:.2f} MB")

    # -----------------------------------------------------
    # COMPARISON
    # -----------------------------------------------------

    perplexity_change = (
        tuned_metrics["perplexity"]
        - base_metrics["perplexity"]
    )

    if base_metrics["perplexity"] > 0:
        perplexity_change_percent = (
            perplexity_change / base_metrics["perplexity"]
        ) * 100
    else:
        perplexity_change_percent = None

    results = {
        "model_name": model_config["model"]["name"],
        "adapter_path": str(adapter_path),
        "split": settings["split"],
        "device": str(device),
        "precision": precision,
        "batch_size": settings["batch_size"],
        "max_batches_per_run": args.max_batches,
        "warmup_batches_per_run": args.warmup_batches,
        "measurement_repeats": args.repeats,
        "dataset_examples": dataset_size,
        "throughput_definition": (
            "Validation forward-pass throughput measured in valid "
            "prediction tokens per second. This is not generation speed."
        ),
        "measurement_protocol": (
            "Each model is warmed up and measured repeatedly. "
            "Median and population standard deviation are reported. "
            "The base model is measured before the fine-tuned model."
        ),
        "base_model": {
            **base_metrics,
            "peak_gpu_memory_mb": base_memory,
        },
        "fine_tuned_model": {
            **tuned_metrics,
            "peak_gpu_memory_mb": tuned_memory,
        },
        "comparison": {
            "perplexity_change": perplexity_change,
            "perplexity_change_percent": perplexity_change_percent,
            "lower_perplexity_after_finetuning": (
                tuned_metrics["perplexity"]
                < base_metrics["perplexity"]
            ),
            "throughput_change_tokens_per_second": (
                tuned_metrics["tokens_per_second"]
                - base_metrics["tokens_per_second"]
            ),
            "throughput_change_percent": (
                (
                    tuned_metrics["tokens_per_second"]
                    - base_metrics["tokens_per_second"]
                )
                / base_metrics["tokens_per_second"]
                * 100
                if base_metrics["tokens_per_second"] > 0
                else None
            ),
        },
    }

    # -----------------------------------------------------
    # SAVE RESULTS
    # -----------------------------------------------------

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, allow_nan=False)

    print("\n========== COMPARISON ==========")
    print(
        "Base perplexity:",
        f"{base_metrics['perplexity']:.4f}",
    )
    print(
        "Fine-tuned perplexity:",
        f"{tuned_metrics['perplexity']:.4f}",
    )
    print(f"Perplexity change: {perplexity_change:.4f}")

    if perplexity_change_percent is not None:
        print(
            "Perplexity change (%):",
            f"{perplexity_change_percent:.2f}%",
        )

    print(
        "Base median validation throughput:",
        f"{base_metrics['tokens_per_second']:.2f} tokens/sec",
    )
    print(
        "Fine-tuned median validation throughput:",
        f"{tuned_metrics['tokens_per_second']:.2f} tokens/sec",
    )

    print(f"\nBenchmark results saved to: {output_path}")


if __name__ == "__main__":
    main()

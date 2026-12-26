
"""
Compare a base causal language model with its LoRA fine-tuned version.

Both models are evaluated on the same dataset split and settings.

Metrics:
- Evaluation loss and perplexity
- Next-token accuracy
- Valid tokens per second
- Evaluation time
- Peak GPU memory
- Perplexity change after fine-tuning
"""

import argparse
import json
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
        help="Maximum batches per model. Defaults to 10 for a manageable benchmark.",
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
# 5. BENCHMARK ONE MODEL
# ---------------------------------------------------------

@torch.no_grad()
def benchmark_model(
    model,
    data_loader,
    device,
    precision,
    max_batches,
):
    """
    Measure evaluation performance without updating model weights.

    The model predicts the next token:
    logits[:, :-1] are compared with labels[:, 1:].

    Padding labels have value -100 and are excluded from accuracy.
    """

    model.eval()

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

        labels = batch["labels"]

        # Shift labels so each prediction is compared with the next token.
        shifted_labels = labels[:, 1:]
        predicted_tokens = outputs.logits[:, :-1, :].argmax(dim=-1)

        # Ignore padding positions marked with -100.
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

        # Weight each batch loss by its number of valid target tokens.
        batch_loss = outputs.loss.detach().float().item()

        total_loss += batch_loss * valid_tokens
        total_tokens += valid_tokens
        total_correct += correct_tokens
        batches_processed += 1

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed_seconds = time.perf_counter() - start_time

    if total_tokens == 0:
        raise ValueError("Benchmark produced zero valid prediction tokens.")

    mean_loss = total_loss / total_tokens
    perplexity = torch.exp(torch.tensor(mean_loss)).item()
    accuracy = total_correct / total_tokens

    return {
        "loss": mean_loss,
        "perplexity": perplexity,
        "token_accuracy": accuracy,
        "valid_tokens": total_tokens,
        "correct_tokens": total_correct,
        "batches_processed": batches_processed,
        "elapsed_seconds": elapsed_seconds,
        "tokens_per_second": (
            total_tokens / elapsed_seconds
            if elapsed_seconds > 0
            else 0.0
        ),
    }


# ---------------------------------------------------------
# 6. MAIN BENCHMARK WORKFLOW
# ---------------------------------------------------------

def main():
    args = parse_args()
    settings = load_benchmark_settings(args)

    model_config = load_config(args.model_config)
    data_config = load_config(args.data_config)

    # The adapter must be evaluated with the same base model used in training.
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
    print(f"Maximum batches per model: {args.max_batches}")

    # Load the base model without LoRA adapters.
    print("\nLoading base model...")

    base_model, tokenizer = load_model_and_tokenizer(
        config=model_config,
        precision=precision,
        for_training=False,
    )

    base_model.to(device)

    # Build one shared data loader for a fair comparison.
    print("\nLoading benchmark dataset...")

    data_seed = data_config["project"]["data_seed"]

    data_loader, dataset_size = create_data_loader(
        data_dir=args.data_dir,
        split=settings["split"],
        seed=data_seed,
        tokenizer=tokenizer,
        batch_size=settings["batch_size"],
    )

    print(f"Dataset examples: {dataset_size:,}")

    # Benchmark the base model.
    print("\n========== BASE MODEL ==========")

    reset_peak_memory()

    base_metrics = benchmark_model(
        model=base_model,
        data_loader=data_loader,
        device=device,
        precision=precision,
        max_batches=args.max_batches,
    )

    base_memory = peak_memory_mb()

    print(f"Loss: {base_metrics['loss']:.4f}")
    print(f"Perplexity: {base_metrics['perplexity']:.4f}")
    print(f"Token accuracy: {base_metrics['token_accuracy']:.4f}")
    print(f"Tokens/sec: {base_metrics['tokens_per_second']:.2f}")
    print(f"Peak GPU memory: {base_memory:.2f} MB")

    # Release the base model before loading the fine-tuned model.
    del base_model

    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Load the same base model with its trained LoRA adapter.
    print("\nLoading fine-tuned model...")

    tuned_model, tuned_tokenizer = load_trained_model(
        config=model_config,
        adapter_path=str(adapter_path),
        precision=precision,
        merge=False,
    )

    tuned_model.to(device)

    # The tokenizer should be the same because the base model is unchanged.
    if tokenizer.get_vocab() != tuned_tokenizer.get_vocab():
        raise ValueError(
            "Base and fine-tuned model tokenizers do not match."
        )

    print("\n========== FINE-TUNED MODEL ==========")

    reset_peak_memory()

    tuned_metrics = benchmark_model(
        model=tuned_model,
        data_loader=data_loader,
        device=device,
        precision=precision,
        max_batches=args.max_batches,
    )

    tuned_memory = peak_memory_mb()

    print(f"Loss: {tuned_metrics['loss']:.4f}")
    print(f"Perplexity: {tuned_metrics['perplexity']:.4f}")
    print(f"Token accuracy: {tuned_metrics['token_accuracy']:.4f}")
    print(f"Tokens/sec: {tuned_metrics['tokens_per_second']:.2f}")
    print(f"Peak GPU memory: {tuned_memory:.2f} MB")

    # Compare perplexity. Negative means it decreased after fine-tuning.
    perplexity_change = (
        tuned_metrics["perplexity"] - base_metrics["perplexity"]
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
        "max_batches": args.max_batches,
        "dataset_examples": dataset_size,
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
        },
    }

    # Save all measurements for later analysis and reporting.
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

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

    print(f"\nBenchmark results saved to: {output_path}")


if __name__ == "__main__":
    main()

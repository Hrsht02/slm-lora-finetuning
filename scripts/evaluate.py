
"""
Standalone evaluation for a LoRA fine-tuned causal language model.

Measures:
- Validation loss
- Perplexity
- Next-token accuracy
- Valid prediction token count
- Evaluation time and token throughput

Run from the repository root:
    python scripts/evaluate.py

Quick smoke test:
    python scripts/evaluate.py \
        --model-name EleutherAI/pythia-70m \
        --adapter-path outputs/adapter \
        --max-batches 1 \
        --batch-size 2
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
from slm.metrics import build_loss_metrics
from slm.modeling import load_trained_model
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
        description="Evaluate a saved LoRA adapter."
    )

    parser.add_argument(
        "--model-config",
        default="configs/model_lora.yaml",
        help="Base model and LoRA configuration.",
    )
    parser.add_argument(
        "--model-name",
        default=None,
        help=(
            "Optional base model override. "
            "Must match the model used for training."
        ),
    )
    parser.add_argument(
        "--data-config",
        default="configs/datasets.yaml",
        help="Dataset preparation configuration.",
    )
    parser.add_argument(
        "--adapter-path",
        default="outputs/adapter",
        help="Directory containing the saved LoRA adapter.",
    )
    parser.add_argument(
        "--data-dir",
        default="data/processed",
        help="Directory containing the prepared datasets.",
    )
    parser.add_argument(
        "--split",
        default="validation",
        choices=["train", "validation"],
        help="Dataset split to evaluate.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Evaluation batch size.",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Optional limit for quick evaluation tests.",
    )
    parser.add_argument(
        "--precision",
        default="auto",
        choices=["auto", "fp32", "fp16", "bf16"],
        help="Evaluation precision. Auto detects compatible hardware.",
    )
    parser.add_argument(
        "--output",
        default="outputs/logs/evaluation_metrics.json",
        help="Path where evaluation metrics will be saved.",
    )

    return parser.parse_args()


# ---------------------------------------------------------
# 3. LOAD THE EVALUATION DATASET
# ---------------------------------------------------------

def create_eval_loader(
    data_dir,
    split,
    seed,
    tokenizer,
    batch_size,
):
    """Load a prepared dataset and create its DataLoader."""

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
# 4. EVALUATION LOOP
# ---------------------------------------------------------

@torch.no_grad()
def run_evaluation(
    model,
    data_loader,
    device,
    precision,
    max_batches=None,
):
    """
    Evaluate the model without updating its parameters.

    Loss is weighted by the number of valid prediction tokens,
    so a shorter final batch does not receive the same weight
    as a full batch.

    For causal language modeling:
    - logits[:, :-1] contain next-token predictions.
    - labels[:, 1:] contain the corresponding target tokens.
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

        # Shift labels and predictions for next-token evaluation.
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

        # The causal-LM loss is averaged over valid target tokens.
        batch_loss = outputs.loss.detach().float().item()

        total_loss += batch_loss * valid_tokens
        total_tokens += valid_tokens
        total_correct += correct_tokens
        batches_processed += 1

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed_seconds = time.perf_counter() - start_time

    if total_tokens == 0:
        raise ValueError(
            "Evaluation produced zero valid prediction tokens."
        )

    mean_loss = total_loss / total_tokens
    accuracy = total_correct / total_tokens

    metrics = build_loss_metrics(mean_loss)

    metrics.update({
        "token_accuracy": accuracy,
        "valid_tokens": total_tokens,
        "correct_tokens": total_correct,
        "batches_processed": batches_processed,
        "elapsed_seconds": round(elapsed_seconds, 4),
        "tokens_per_second": (
            total_tokens / elapsed_seconds
            if elapsed_seconds > 0
            else 0.0
        ),
    })

    return metrics


# ---------------------------------------------------------
# 5. MAIN EVALUATION WORKFLOW
# ---------------------------------------------------------

def main():
    args = parse_args()

    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive.")

    if args.max_batches is not None and args.max_batches <= 0:
        raise ValueError("--max-batches must be positive.")

    model_config = load_config(args.model_config)
    data_config = load_config(args.data_config)

    # Use the same base model that was used during training.
    if args.model_name:
        model_config["model"]["name"] = args.model_name

    adapter_path = Path(args.adapter_path)

    if not adapter_path.exists():
        raise FileNotFoundError(
            f"Adapter directory does not exist: {adapter_path}"
        )

    adapter_config = adapter_path / "adapter_config.json"

    if not adapter_config.exists():
        raise FileNotFoundError(
            f"Could not find adapter_config.json in {adapter_path}. "
            "Make sure this directory contains a saved PEFT adapter."
        )

    # Select device and precision automatically.
    device = get_device()
    precision = resolve_precision(args.precision)

    print(f"Device: {device}")
    print(f"Precision: {precision}")
    print(f"Base model: {model_config['model']['name']}")
    print(f"Adapter: {adapter_path}")

    # Load the base model and saved LoRA adapter.
    print("\nLoading fine-tuned model...")

    model, tokenizer = load_trained_model(
        config=model_config,
        adapter_path=str(adapter_path),
        precision=precision,
        merge=False,
    )

    model.to(device)

    # Load the requested dataset split.
    print("\nLoading evaluation dataset...")

    data_seed = data_config["project"]["data_seed"]

    data_loader, dataset_size = create_eval_loader(
        data_dir=args.data_dir,
        split=args.split,
        seed=data_seed,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
    )

    print(f"Dataset examples: {dataset_size:,}")

    if args.max_batches is not None:
        print(f"Maximum evaluation batches: {args.max_batches}")

    # Reset GPU peak memory statistics before evaluation.
    reset_peak_memory()

    print("\nStarting evaluation...")

    metrics = run_evaluation(
        model=model,
        data_loader=data_loader,
        device=device,
        precision=precision,
        max_batches=args.max_batches,
    )

    # Add experiment metadata to the metrics.
    results = {
        "model_name": model_config["model"]["name"],
        "adapter_path": str(adapter_path),
        "split": args.split,
        "device": str(device),
        "precision": precision,
        "dataset_examples": dataset_size,
        "metrics": metrics,
        "peak_gpu_memory_mb": round(peak_memory_mb(), 2),
    }

    # Save the evaluation results.
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    # Display the most important results.
    print("\n========== EVALUATION RESULTS ==========")
    print(f"Loss: {metrics['eval_loss']:.4f}")
    print(f"Perplexity: {metrics['perplexity']:.4f}")
    print(f"Token accuracy: {metrics['token_accuracy']:.4f}")
    print(f"Valid tokens: {metrics['valid_tokens']:,}")
    print(f"Evaluation time: {metrics['elapsed_seconds']:.2f} seconds")
    print(f"Tokens per second: {metrics['tokens_per_second']:.2f}")
    print(f"Peak GPU memory: {results['peak_gpu_memory_mb']:.2f} MB")
    print(f"\nMetrics saved to: {output_path}")


if __name__ == "__main__":
    main()

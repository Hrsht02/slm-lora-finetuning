
"""
Standalone evaluation for a LoRA fine-tuned causal language model.

Measures:
- Evaluation loss and perplexity
- Next-token accuracy
- Valid prediction token count
- Evaluation time and token throughput
- Peak GPU memory

Evaluation settings are loaded from configs/eval.yaml.
Command-line arguments override the YAML settings.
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
        "--eval-config",
        default="configs/eval.yaml",
        help="Evaluation configuration YAML file.",
    )
    parser.add_argument(
        "--model-config",
        default="configs/model_lora.yaml",
        help="Base model and LoRA configuration.",
    )
    parser.add_argument(
        "--model-name",
        default=None,
        help="Optional base model override. Must match training model.",
    )
    parser.add_argument(
        "--data-config",
        default="configs/datasets.yaml",
        help="Dataset preparation configuration.",
    )
    parser.add_argument(
        "--adapter-path",
        default=None,
        help="Override the adapter directory from eval.yaml.",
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
        help="Override the evaluation dataset split.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override the evaluation batch size.",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Optional limit for quick evaluation tests.",
    )
    parser.add_argument(
        "--precision",
        default=None,
        choices=["auto", "fp32", "fp16", "bf16"],
        help="Override evaluation precision.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Override the evaluation metrics output path.",
    )

    return parser.parse_args()


# ---------------------------------------------------------
# 3. LOAD EVALUATION SETTINGS
# ---------------------------------------------------------

def load_evaluation_settings(args):
    """Load eval.yaml and apply command-line overrides."""

    eval_config = load_config(args.eval_config)

    if "evaluation" not in eval_config:
        raise ValueError(
            "The evaluation section is missing from the eval config."
        )

    settings = eval_config["evaluation"]

    # Start with values from YAML.
    split = settings.get("split", "validation")
    batch_size = settings.get("batch_size", 2)
    max_batches = settings.get("max_batches")
    precision = settings.get("precision", "auto")
    adapter_path = settings.get(
        "adapter_path", "outputs/adapter"
    )
    output_path = settings.get(
        "output_path", "outputs/logs/evaluation_metrics.json"
    )

    # Command-line arguments take priority over YAML.
    if args.split is not None:
        split = args.split

    if args.batch_size is not None:
        batch_size = args.batch_size

    if args.max_batches is not None:
        max_batches = args.max_batches

    if args.precision is not None:
        precision = args.precision

    if args.adapter_path is not None:
        adapter_path = args.adapter_path

    if args.output is not None:
        output_path = args.output

    # Validate the final settings.
    if split not in ("train", "validation"):
        raise ValueError(
            "Evaluation split must be 'train' or 'validation'."
        )

    if batch_size <= 0:
        raise ValueError("Evaluation batch size must be positive.")

    if max_batches is not None and max_batches <= 0:
        raise ValueError("Maximum batches must be positive.")

    if precision not in ("auto", "fp32", "fp16", "bf16"):
        raise ValueError("Unsupported evaluation precision.")

    if not adapter_path:
        raise ValueError("Adapter path cannot be empty.")

    if not output_path:
        raise ValueError("Output path cannot be empty.")

    return {
        "split": split,
        "batch_size": batch_size,
        "max_batches": max_batches,
        "precision": precision,
        "adapter_path": adapter_path,
        "output_path": output_path,
    }


# ---------------------------------------------------------
# 4. LOAD THE EVALUATION DATASET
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
# 5. EVALUATION LOOP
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
    Evaluate without updating model parameters.

    Causal language modeling uses shifted predictions:
    - logits[:, :-1] predict the next tokens.
    - labels[:, 1:] contain the target tokens.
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

        batch_loss = outputs.loss.detach().float().item()

        # Weight loss by valid tokens in each batch.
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
# 6. MAIN EVALUATION WORKFLOW
# ---------------------------------------------------------

def main():
    args = parse_args()

    # Read evaluation settings from YAML and apply overrides.
    eval_settings = load_evaluation_settings(args)

    model_config = load_config(args.model_config)
    data_config = load_config(args.data_config)

    # Use the same base model that was used during training.
    if args.model_name:
        model_config["model"]["name"] = args.model_name

    adapter_path = Path(eval_settings["adapter_path"])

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
    precision = resolve_precision(eval_settings["precision"])

    print(f"Device: {device}")
    print(f"Precision: {precision}")
    print(f"Base model: {model_config['model']['name']}")
    print(f"Adapter: {adapter_path}")
    print(f"Evaluation split: {eval_settings['split']}")
    print(f"Batch size: {eval_settings['batch_size']}")

    # Load base model and saved LoRA adapter.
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
        split=eval_settings["split"],
        seed=data_seed,
        tokenizer=tokenizer,
        batch_size=eval_settings["batch_size"],
    )

    print(f"Dataset examples: {dataset_size:,}")

    max_batches = eval_settings["max_batches"]

    if max_batches is not None:
        print(f"Maximum evaluation batches: {max_batches}")

    reset_peak_memory()

    print("\nStarting evaluation...")

    metrics = run_evaluation(
        model=model,
        data_loader=data_loader,
        device=device,
        precision=precision,
        max_batches=max_batches,
    )

    # Store experiment metadata with the metrics.
    results = {
        "model_name": model_config["model"]["name"],
        "adapter_path": str(adapter_path),
        "split": eval_settings["split"],
        "device": str(device),
        "precision": precision,
        "dataset_examples": dataset_size,
        "metrics": metrics,
        "peak_gpu_memory_mb": round(peak_memory_mb(), 2),
    }

    # Save evaluation results.
    output_path = Path(eval_settings["output_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    # Display important results.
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

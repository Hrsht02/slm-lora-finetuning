
"""
Train a causal language model with LoRA.

The script:
1. Loads the dataset, model/LoRA, and training configurations.
2. Selects the available device and safe precision automatically.
3. Loads the prepared training and validation datasets.
4. Attaches LoRA adapters to the base model.
5. Trains only the LoRA parameters.
6. Evaluates periodically and saves adapter checkpoints.
7. Saves a final adapter and a JSON training summary.

Run from the repository root:
    python scripts/train.py

Small smoke test:
    python scripts/train.py \
        --model-name EleutherAI/pythia-70m \
        --max-train-batches 2 \
        --max-eval-batches 1
"""

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader


# ---------------------------------------------------------
# 1. MAKE THE PROJECT MODULES IMPORTABLE
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


# Project modules are imported after adding src/ to sys.path.
from slm.collator import CausalLMCollator
from slm.data import load_mixed_dataset
from slm.logging_utils import (
    finish_wandb,
    init_wandb,
    log_metrics,
)
from slm.metrics import build_loss_metrics
from slm.modeling import (
    check_trainable_dtype,
    count_parameters,
    load_model_and_tokenizer,
)
from slm.utils import (
    ensure_dir,
    get_device,
    get_environment_info,
    load_config,
    peak_memory_mb,
    precision_to_dtype,
    reset_peak_memory,
    resolve_precision,
    set_seed,
)


# ---------------------------------------------------------
# 2. CONFIGURATION AND COMMAND-LINE OPTIONS
# ---------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune a causal language model with LoRA."
    )

    parser.add_argument(
        "--data-config",
        default="configs/datasets.yaml",
        help="Dataset preparation configuration.",
    )
    parser.add_argument(
        "--model-config",
        default="configs/model_lora.yaml",
        help="Base model and LoRA configuration.",
    )
    parser.add_argument(
        "--train-config",
        default="configs/train.yaml",
        help="Training configuration.",
    )
    parser.add_argument(
        "--model-name",
        default=None,
        help="Optional model override, useful for small smoke tests.",
    )
    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=None,
        help="Limit training batches per epoch for a smoke test.",
    )
    parser.add_argument(
        "--max-eval-batches",
        type=int,
        default=None,
        help="Limit evaluation batches for a smoke test.",
    )

    return parser.parse_args()


def load_all_configs(args):
    """Load the three YAML files and apply optional test overrides."""

    data_config = load_config(args.data_config)
    model_config = load_config(args.model_config)
    train_config = load_config(args.train_config)

    if args.model_name:
        model_config["model"]["name"] = args.model_name

    if args.max_train_batches is not None:
        train_config["training"]["max_train_batches"] = (
            args.max_train_batches
        )

    if args.max_eval_batches is not None:
        train_config["training"]["max_eval_batches"] = (
            args.max_eval_batches
        )

    return data_config, model_config, train_config


# ---------------------------------------------------------
# 3. DATA LOADING
# ---------------------------------------------------------

def create_dataloaders(data_config, train_config, tokenizer):
    """Load the prepared corpus and wrap it in PyTorch DataLoaders."""

    training_cfg = train_config["training"]

    processed_dir = training_cfg["processed_data_dir"]
    seed = data_config["project"]["data_seed"]

    train_dataset = load_mixed_dataset(
        processed_dir=processed_dir,
        split="train",
        seed=seed,
    )

    eval_dataset = load_mixed_dataset(
        processed_dir=processed_dir,
        split="validation",
        seed=seed,
    )

    collator = CausalLMCollator(tokenizer=tokenizer)

    train_loader = DataLoader(
        train_dataset,
        batch_size=training_cfg["per_device_train_batch_size"],
        shuffle=True,
        collate_fn=collator,
        num_workers=training_cfg["dataloader_num_workers"],
        pin_memory=(
            training_cfg["pin_memory"] and torch.cuda.is_available()
        ),
    )

    eval_loader = DataLoader(
        eval_dataset,
        batch_size=training_cfg["per_device_eval_batch_size"],
        shuffle=False,
        collate_fn=collator,
        num_workers=training_cfg["dataloader_num_workers"],
        pin_memory=(
            training_cfg["pin_memory"] and torch.cuda.is_available()
        ),
    )

    return train_loader, eval_loader


# ---------------------------------------------------------
# 4. LEARNING-RATE SCHEDULER
# ---------------------------------------------------------

def create_scheduler(optimizer, total_steps, warmup_ratio):
    """
    Create a warmup + cosine learning-rate schedule.

    During warmup, the learning rate increases gradually.
    After warmup, it follows a cosine decay towards zero.
    """

    warmup_steps = int(total_steps * warmup_ratio)

    def learning_rate_multiplier(current_step):
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)

        remaining_steps = max(1, total_steps - warmup_steps)
        progress = (
            current_step - warmup_steps
        ) / remaining_steps

        progress = min(max(progress, 0.0), 1.0)

        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=learning_rate_multiplier,
    )


# ---------------------------------------------------------
# 5. EVALUATION
# ---------------------------------------------------------

@torch.no_grad()
def evaluate(
    model,
    eval_loader,
    device,
    precision,
    max_eval_batches=None,
):
    """
    Calculate token-weighted validation loss and perplexity.

    The model internally shifts causal-LM labels by one position.
    Therefore, the number of prediction targets is counted from
    labels[:, 1:], excluding padding positions marked with -100.
    """

    model.eval()

    use_autocast = precision in ("fp16", "bf16")
    autocast_dtype = precision_to_dtype(precision)

    total_loss = 0.0
    total_tokens = 0

    for batch_index, batch in enumerate(eval_loader):
        if (
            max_eval_batches is not None
            and batch_index >= max_eval_batches
        ):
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

        # Causal LM loss predicts token 1 from token 0, and so on.
        valid_tokens = int(
            (batch["labels"][:, 1:] != -100).sum().item()
        )

        if valid_tokens == 0:
            continue

        total_loss += outputs.loss.detach().float().item() * valid_tokens
        total_tokens += valid_tokens

    if total_tokens == 0:
        raise ValueError(
            "Evaluation produced zero valid prediction tokens."
        )

    mean_loss = total_loss / total_tokens
    metrics = build_loss_metrics(mean_loss)
    metrics["valid_tokens"] = total_tokens

    model.train()
    return metrics


# ---------------------------------------------------------
# 6. CHECKPOINT SAVING
# ---------------------------------------------------------

def save_checkpoint(
    model,
    tokenizer,
    output_dir,
    global_step,
    save_total_limit,
):
    """Save the LoRA adapter and retain only recent checkpoints."""

    checkpoint_dir = Path(output_dir) / f"checkpoint-{global_step}"
    ensure_dir(checkpoint_dir)

    model.save_pretrained(checkpoint_dir)
    tokenizer.save_pretrained(checkpoint_dir)

    # Keep the most recent checkpoints to control disk usage.
    checkpoints = sorted(
        Path(output_dir).glob("checkpoint-*"),
        key=lambda path: int(path.name.split("-")[-1]),
    )

    while len(checkpoints) > save_total_limit:
        old_checkpoint = checkpoints.pop(0)
        shutil.rmtree(old_checkpoint)

    print(f"Checkpoint saved: {checkpoint_dir}")


# ---------------------------------------------------------
# 7. MAIN TRAINING FUNCTION
# ---------------------------------------------------------

def train():
    args = parse_args()

    data_config, model_config, train_config = load_all_configs(args)
    training_cfg = train_config["training"]

    # Reproducibility.
    set_seed(training_cfg["seed"])

    # Device and precision are detected at runtime.
    device = get_device()
    precision = resolve_precision(training_cfg["precision"])

    print(f"Selected precision: {precision}")
    print(f"Device: {device}")

    # Create output directories.
    checkpoint_dir = ensure_dir(training_cfg["output_dir"])
    adapter_dir = ensure_dir(training_cfg["adapter_dir"])
    logs_dir = ensure_dir(training_cfg["logs_dir"])

    # Load model and attach LoRA.
    print("\nLoading model and attaching LoRA adapters...")

    model, tokenizer = load_model_and_tokenizer(
        config=model_config,
        precision="fp32",
        for_training=True,
        gradient_checkpointing=training_cfg["gradient_checkpointing"],
    )

    model.to(device)
    check_trainable_dtype(model)

    parameter_info = count_parameters(model)

    print("\nModel parameter information:")
    for name, value in parameter_info.items():
        print(f"{name}: {value:,}" if isinstance(value, int) else f"{name}: {value}")

    # Load the prepared datasets.
    print("\nLoading prepared datasets...")

    train_loader, eval_loader = create_dataloaders(
        data_config=data_config,
        train_config=train_config,
        tokenizer=tokenizer,
    )

    max_train_batches = training_cfg["max_train_batches"]
    max_eval_batches = training_cfg["max_eval_batches"]

    batches_per_epoch = len(train_loader)

    if max_train_batches is not None:
        if max_train_batches <= 0:
            raise ValueError("max_train_batches must be positive.")
        batches_per_epoch = min(
            batches_per_epoch,
            max_train_batches,
        )

    if batches_per_epoch == 0:
        raise ValueError("The training DataLoader contains no batches.")

    accumulation_steps = training_cfg["gradient_accumulation_steps"]

    if accumulation_steps <= 0:
        raise ValueError(
            "gradient_accumulation_steps must be positive."
        )

    optimizer_steps_per_epoch = math.ceil(
        batches_per_epoch / accumulation_steps
    )

    total_steps = (
        optimizer_steps_per_epoch
        * training_cfg["num_train_epochs"]
    )

    max_steps = training_cfg["max_steps"]
    if max_steps > 0:
        total_steps = min(total_steps, max_steps)

    if total_steps <= 0:
        raise ValueError("The calculated number of training steps is zero.")

    print(f"Training batches per epoch: {batches_per_epoch:,}")
    print(f"Planned optimizer steps: {total_steps:,}")

    # Optimizer updates only parameters that require gradients.
    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=training_cfg["learning_rate"],
        weight_decay=training_cfg["weight_decay"],
    )

    scheduler = create_scheduler(
        optimizer=optimizer,
        total_steps=total_steps,
        warmup_ratio=training_cfg["warmup_ratio"],
    )

    # FP16 needs gradient scaling. BF16 and FP32 do not.
    scaler = torch.cuda.amp.GradScaler(
        enabled=(device.type == "cuda" and precision == "fp16")
    )

    use_autocast = precision in ("fp16", "bf16")
    autocast_dtype = precision_to_dtype(precision)

    # Optional experiment tracking.
    tracking_config = {
        "data": data_config,
        "model": model_config,
        "training": training_cfg,
        "wandb": train_config.get("wandb", {}),
    }

    init_wandb(
        config=tracking_config,
        run_name=f"{model_config['model']['name'].split('/')[-1]}-lora",
        tags=["lora", "causal-lm"],
    )

    # Begin measuring peak GPU memory.
    reset_peak_memory()

    global_step = 0
    training_loss_total = 0.0
    training_token_total = 0
    start_time = time.time()
    history = []

    optimizer.zero_grad(set_to_none=True)
    model.train()

    try:
        for epoch in range(training_cfg["num_train_epochs"]):
            print(f"\n========== Epoch {epoch + 1} ==========")

            epoch_batches = 0

            for batch_index, batch in enumerate(train_loader):
                if batch_index >= batches_per_epoch:
                    break

                batch = {
                    key: value.to(device, non_blocking=True)
                    for key, value in batch.items()
                }

                # Correctly scale a final incomplete accumulation group.
                group_start = (
                    batch_index // accumulation_steps
                ) * accumulation_steps

                group_size = min(
                    accumulation_steps,
                    batches_per_epoch - group_start,
                )

                with torch.autocast(
                    device_type=device.type,
                    dtype=autocast_dtype,
                    enabled=use_autocast,
                ):
                    outputs = model(**batch)
                    loss = outputs.loss

                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Non-finite loss detected at batch {batch_index}."
                    )

                valid_tokens = int(
                    (batch["labels"][:, 1:] != -100).sum().item()
                )

                if valid_tokens == 0:
                    raise ValueError(
                        f"Batch {batch_index} has no valid prediction tokens."
                    )

                # Accumulate gradients before updating LoRA weights.
                scaled_loss = loss / group_size
                scaler.scale(scaled_loss).backward()

                training_loss_total += (
                    loss.detach().float().item() * valid_tokens
                )
                training_token_total += valid_tokens
                epoch_batches += 1

                is_accumulation_boundary = (
                    (batch_index + 1) % accumulation_steps == 0
                )
                is_last_batch = (
                    batch_index + 1 == batches_per_epoch
                )

                if is_accumulation_boundary or is_last_batch:
                    scaler.unscale_(optimizer)

                    torch.nn.utils.clip_grad_norm_(
                        trainable_parameters,
                        training_cfg["max_grad_norm"],
                    )

                    scaler.step(optimizer)
                    scaler.update()

                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()

                    global_step += 1

                    if (
                        training_cfg["logging_steps"] > 0
                        and global_step % training_cfg["logging_steps"] == 0
                    ):
                        average_loss = (
                            training_loss_total / training_token_total
                        )

                        train_metrics = {
                            "train/loss": average_loss,
                            "train/learning_rate": scheduler.get_last_lr()[0],
                            "train/epoch": epoch + 1,
                        }

                        print(
                            f"Step {global_step}/{total_steps} | "
                            f"Train loss: {average_loss:.4f} | "
                            f"LR: {scheduler.get_last_lr()[0]:.2e}"
                        )

                        log_metrics(train_metrics, step=global_step)

                    # Periodic validation.
                    if (
                        training_cfg["eval_steps"] > 0
                        and global_step % training_cfg["eval_steps"] == 0
                    ):
                        eval_metrics = evaluate(
                            model=model,
                            eval_loader=eval_loader,
                            device=device,
                            precision=precision,
                            max_eval_batches=max_eval_batches,
                        )

                        print(
                            f"Validation | "
                            f"Loss: {eval_metrics['eval_loss']:.4f} | "
                            f"Perplexity: {eval_metrics['perplexity']:.4f}"
                        )

                        log_metrics(
                            {
                                "eval/loss": eval_metrics["eval_loss"],
                                "eval/perplexity": eval_metrics["perplexity"],
                            },
                            step=global_step,
                        )

                        history.append({
                            "step": global_step,
                            **{
                                f"eval_{key}": value
                                for key, value in eval_metrics.items()
                            },
                        })

                    # Periodic adapter checkpoint.
                    if (
                        training_cfg["save_steps"] > 0
                        and global_step % training_cfg["save_steps"] == 0
                    ):
                        save_checkpoint(
                            model=model,
                            tokenizer=tokenizer,
                            output_dir=checkpoint_dir,
                            global_step=global_step,
                            save_total_limit=training_cfg["save_total_limit"],
                        )

                    if global_step >= total_steps:
                        break

            print(f"Epoch batches processed: {epoch_batches:,}")

            if global_step >= total_steps:
                break

        # Run a final validation pass.
        print("\nRunning final validation...")

        final_eval_metrics = evaluate(
            model=model,
            eval_loader=eval_loader,
            device=device,
            precision=precision,
            max_eval_batches=max_eval_batches,
        )

        elapsed_seconds = time.time() - start_time

        # Save the final adapter separately from periodic checkpoints.
        model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)

        summary = {
            "model_name": model_config["model"]["name"],
            "lora_config": model_config["lora"],
            "precision": precision,
            "device": str(device),
            "global_step": global_step,
            "epochs_configured": training_cfg["num_train_epochs"],
            "train_batches_processed": epoch_batches,
            "train_loss": (
                training_loss_total / training_token_total
                if training_token_total > 0
                else None
            ),
            "training_tokens": training_token_total,
            "final_evaluation": final_eval_metrics,
            "parameter_info": parameter_info,
            "elapsed_seconds": round(elapsed_seconds, 2),
            "peak_gpu_memory_mb": round(peak_memory_mb(), 2),
            "environment": get_environment_info(),
            "evaluation_history": history,
        }

        summary_path = logs_dir / "training_summary.json"

        with open(summary_path, "w", encoding="utf-8") as file:
            json.dump(summary, file, indent=4)

        log_metrics(
            {
                "final/eval_loss": final_eval_metrics["eval_loss"],
                "final/perplexity": final_eval_metrics["perplexity"],
                "final/peak_gpu_memory_mb": peak_memory_mb(),
            },
            step=global_step,
        )

        print("\n========== TRAINING COMPLETE ==========")
        print(f"Final evaluation loss: {final_eval_metrics['eval_loss']:.4f}")
        print(f"Final perplexity: {final_eval_metrics['perplexity']:.4f}")
        print(f"Adapter saved to: {adapter_dir}")
        print(f"Summary saved to: {summary_path}")

    except Exception:
        finish_wandb(exit_code=1)
        raise

    else:
        finish_wandb(exit_code=0)


# ---------------------------------------------------------
# 8. SCRIPT ENTRY POINT
# ---------------------------------------------------------

if __name__ == "__main__":
    train()

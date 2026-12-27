
"""
Train a causal language model with LoRA.

Features:
- Automatic CPU/GPU and precision selection.
- LoRA-only optimization.
- Gradient accumulation and clipping.
- Token-weighted training and validation metrics.
- Base-model baseline and delta perplexity.
- Perplexity by sequence length and by dataset.
- Best adapter, checkpoint ranking and example generations.
- Next-token accuracy and perplexity.
- Periodic adapter and full training-state checkpoints.
- Resume support from a saved checkpoint.
- Optional Weights & Biases tracking.
- Failure records for interrupted or unsuccessful runs.

Run from the repository root:
    python scripts/train.py

Small smoke test:
    python scripts/train.py \
        --model-name EleutherAI/pythia-70m \
        --max-train-batches 2 \
        --max-eval-batches 1

Comparison runs (any existing config key):
    python scripts/train.py --run-name rank16 --set lora.r=16
    python scripts/train.py --run-name len256 --set training.max_length=256

Resume:
    python scripts/train.py \
        --resume-from-checkpoint outputs/checkpoints/checkpoint-50
"""

import argparse
import json
import math
import shutil
import sys
import time
import traceback
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
import yaml
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from slm.collator import CausalLMCollator
from slm import names
from slm.data import limit_length, load_mixed_dataset
from slm.logging_utils import (
    current_run_id,
    finish_wandb,
    init_wandb,
    log_metrics,
    log_table,
    set_local_log,
)
from slm.metrics import build_loss_metrics, length_bucket, per_example_stats
from slm.modeling import (
    check_trainable_dtype,
    count_parameters,
    load_model_and_tokenizer,
    load_tokenizer,
)
from slm.utils import (
    apply_overrides,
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


# =========================================================
# 1. COMMAND-LINE ARGUMENTS AND CONFIGURATION
# =========================================================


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
        help="Optional model override for smoke tests.",
    )
    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=None,
        help="Limit training batches per epoch.",
    )
    parser.add_argument(
        "--max-eval-batches",
        type=int,
        default=None,
        help="Limit evaluation batches.",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
        help="Resume from a checkpoint directory.",
    )

    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a config value, e.g. --set lora.r=16 (repeatable).",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Name the run and keep its outputs under outputs/runs/NAME.",
    )

    # W&B sweep parameters
    parser.add_argument(
        "--training.learning_rate",
        dest="sweep_learning_rate",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--training.weight_decay",
        dest="sweep_weight_decay",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--lora.r",
        dest="sweep_lora_r",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--lora.dropout",
        dest="sweep_lora_dropout",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--training.warmup_ratio",
        dest="sweep_warmup_ratio",
        type=float,
        default=None,
    )

    return parser.parse_args()


def load_all_configs(args):
    data_config = load_config(args.data_config)
    model_config = load_config(args.model_config)
    train_config = load_config(args.train_config)

    # Optional model override
    if args.model_name:
        model_config["model"]["name"] = args.model_name

    # Apply W&B sweep parameters
    sweep_overrides = {
        "learning_rate": args.sweep_learning_rate,
        "weight_decay": args.sweep_weight_decay,
        "warmup_ratio": args.sweep_warmup_ratio,
    }

    for key, value in sweep_overrides.items():
        if value is not None:
            train_config["training"][key] = value

    if args.sweep_lora_r is not None:
        model_config["lora"]["r"] = args.sweep_lora_r

    if args.sweep_lora_dropout is not None:
        model_config["lora"]["dropout"] = args.sweep_lora_dropout

    # Optional smoke-test limits
    if args.max_train_batches is not None:
        train_config["training"]["max_train_batches"] = (
            args.max_train_batches
        )

    if args.max_eval_batches is not None:
        train_config["training"]["max_eval_batches"] = (
            args.max_eval_batches
        )

    # Generic --set KEY=VALUE overrides (applied last, so they win).
    overrides = parse_overrides(args.overrides)
    if overrides:
        merged = apply_overrides({**train_config, **model_config}, overrides)
        train_config = {key: merged[key] for key in train_config}
        model_config = {key: merged[key] for key in model_config}

    if args.run_name:
        run_dir = Path("outputs/runs") / args.run_name
        train_config["training"]["output_dir"] = str(run_dir / "checkpoints")
        train_config["training"]["adapter_dir"] = str(run_dir / "adapter")
        train_config["training"]["logs_dir"] = str(run_dir / "logs")

    return data_config, model_config, train_config


def parse_overrides(items):
    """Turn ["lora.r=16", ...] into {"lora.r": 16, ...}."""
    overrides = {}
    for item in items:
        key, separator, raw = item.partition("=")
        if not separator:
            raise ValueError(f"--set needs KEY=VALUE, got {item!r}")

        value = yaml.safe_load(raw)

        # YAML reads "1e-4" as text, so convert numbers explicitly.
        if isinstance(value, str):
            try:
                value = float(value)
            except ValueError:
                pass

        overrides[key] = value
    return overrides


# =========================================================
# 2. DATA LOADING
# =========================================================


def create_dataloaders(data_config, train_config, tokenizer):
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

    max_length = training_cfg.get("max_length")
    if max_length is not None:
        prepared = data_config["model"]["max_length"]
        if max_length > prepared:
            raise ValueError(
                f"training.max_length={max_length} exceeds the prepared "
                f"chunk size {prepared}. Prepare the data again."
            )
        train_dataset = limit_length(train_dataset, max_length)
        eval_dataset = limit_length(eval_dataset, max_length)

    collator = CausalLMCollator(tokenizer=tokenizer)

    # A dedicated generator makes the shuffled order reproducible.
    train_generator = torch.Generator()
    train_generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=training_cfg["per_device_train_batch_size"],
        shuffle=True,
        collate_fn=collator,
        num_workers=training_cfg["dataloader_num_workers"],
        pin_memory=(
            training_cfg["pin_memory"] and torch.cuda.is_available()
        ),
        generator=train_generator,
    )

    eval_loader = DataLoader(
        eval_dataset,
        batch_size=training_cfg["per_device_eval_batch_size"],
        shuffle=False,
        collate_fn=collator,
        # Own generator: validation never advances the training RNG.
        generator=torch.Generator().manual_seed(seed),
        num_workers=training_cfg["dataloader_num_workers"],
        pin_memory=(
            training_cfg["pin_memory"] and torch.cuda.is_available()
        ),
    )

    return train_loader, eval_loader


# =========================================================
# 3. LEARNING-RATE SCHEDULER
# =========================================================


def create_scheduler(optimizer, total_steps, warmup_ratio):
    """Create a warmup followed by cosine decay schedule."""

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


# =========================================================
# 4. MODEL LOADING AND CHECKPOINT RESUMPTION
# =========================================================


def load_training_model(
    model_config,
    precision,
    gradient_checkpointing,
    checkpoint_path=None,
):
    """
    Load a fresh LoRA model or restore an existing adapter.

    For resume, the saved adapter is loaded as trainable. This avoids
    attaching a second LoRA adapter to the same base model.
    """

    if checkpoint_path is None:
        return load_model_and_tokenizer(
            config=model_config,
            precision="fp32",
            for_training=True,
            gradient_checkpointing=gradient_checkpointing,
        )

    tokenizer = load_tokenizer(model_config["model"])

    model_cfg = model_config["model"]

    base_model = AutoModelForCausalLM.from_pretrained(
        model_cfg["name"],
        revision=model_cfg.get("revision"),
        dtype=torch.float32,
    )

    base_model.config.use_cache = False

    if gradient_checkpointing:
        base_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        base_model.enable_input_require_grads()

    model = PeftModel.from_pretrained(
        base_model,
        checkpoint_path,
        is_trainable=True,
    )

    return model, tokenizer


def save_checkpoint(
    model,
    tokenizer,
    optimizer,
    scheduler,
    scaler,
    output_dir,
    global_step,
    epoch,
    next_batch,
    training_state,
    save_total_limit,
):
    """
    Save both the LoRA adapter and the state needed to resume training.

    Checkpoints are created at optimizer-update boundaries, so there
    are no partially accumulated gradients to restore.
    """

    checkpoint_dir = Path(output_dir) / f"checkpoint-{global_step}"
    ensure_dir(checkpoint_dir)

    model.save_pretrained(checkpoint_dir)
    tokenizer.save_pretrained(checkpoint_dir)

    state = {
        "global_step": global_step,
        "epoch": epoch,
        "next_batch": next_batch,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "wandb_run_id": current_run_id(),
        "training_state": training_state,
        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": np.random.get_state(),
        "python_rng_state": __import__("random").getstate(),
    }

    if torch.cuda.is_available():
        state["cuda_rng_states"] = torch.cuda.get_rng_state_all()

    torch.save(
        state,
        checkpoint_dir / "training_state.pt",
    )

    checkpoints = sorted(
        Path(output_dir).glob("checkpoint-*"),
        key=lambda path: int(path.name.split("-")[-1]),
    )

    while len(checkpoints) > save_total_limit:
        old_checkpoint = checkpoints.pop(0)
        if old_checkpoint != checkpoint_dir:
            shutil.rmtree(old_checkpoint)

    print(f"Full checkpoint saved: {checkpoint_dir}")

    return checkpoint_dir


def load_checkpoint_state(
    checkpoint_path,
    optimizer,
    scheduler,
    scaler,
):
    """Restore optimizer, scheduler, scaler and random-number states."""

    state_path = Path(checkpoint_path) / "training_state.pt"

    if not state_path.exists():
        raise FileNotFoundError(
            f"Missing training_state.pt in {checkpoint_path}. "
            "This adapter-only checkpoint cannot resume optimizer state."
        )

    state = torch.load(
        state_path,
        map_location="cpu",
        weights_only=False,
    )

    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])

    torch.set_rng_state(state["torch_rng_state"])
    np.random.set_state(state["numpy_rng_state"])
    __import__("random").setstate(state["python_rng_state"])

    if (
        torch.cuda.is_available()
        and "cuda_rng_states" in state
    ):
        torch.cuda.set_rng_state_all(state["cuda_rng_states"])

    return state


# =========================================================
# 5. VALIDATION
# =========================================================


@torch.no_grad()
def evaluate(
    model,
    eval_loader,
    device,
    precision,
    max_eval_batches=None,
):
    """
    Calculate token-weighted validation loss, perplexity and accuracy.

    Causal-LM labels are shifted by one position:
    logits[:, :-1] predict labels[:, 1:].
    """

    model.eval()

    use_autocast = precision in ("fp16", "bf16")
    autocast_dtype = precision_to_dtype(precision)

    total_loss = 0.0
    total_tokens = 0
    correct_tokens = 0

    # The loader is not shuffled, so rows line up with the dataset order.
    dataset = eval_loader.dataset
    sources = (
        dataset["source"]
        if "source" in getattr(dataset, "column_names", [])
        else None
    )
    bucket_totals = {}
    sequence_losses = []
    source_totals = {}
    row = 0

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

        losses, corrects, valids = per_example_stats(
            outputs.logits, batch["labels"]
        )
        lengths = batch["attention_mask"].sum(dim=1).tolist()

        for loss, correct, valid, length in zip(
            losses, corrects, valids, lengths
        ):
            total_loss += loss
            total_tokens += valid
            correct_tokens += correct
            if valid > 0:
                sequence_losses.append(loss / valid)

            groups = [(bucket_totals, length_bucket(length))]
            if sources is not None:
                groups.append((source_totals, sources[row]))

            for totals, key in groups:
                entry = totals.setdefault(key, [0.0, 0])
                entry[0] += loss
                entry[1] += valid

            row += 1

    if total_tokens == 0:
        raise ValueError(
            "Evaluation produced zero valid prediction tokens."
        )

    mean_loss = total_loss / total_tokens
    metrics = build_loss_metrics(mean_loss)

    metrics["token_accuracy"] = correct_tokens / total_tokens
    metrics["valid_tokens"] = total_tokens
    metrics["sequence_loss"] = sum(sequence_losses) / len(sequence_losses)
    metrics["n_sequences"] = len(sequence_losses)
    metrics["bpt"] = mean_loss / math.log(2)

    for label, totals in (
        ("perplexity_by_length", bucket_totals),
        ("perplexity_by_source", source_totals),
    ):
        metrics[label] = {
            key: build_loss_metrics(loss / tokens)["perplexity"]
            for key, (loss, tokens) in sorted(totals.items())
            if tokens > 0
        }

    model.train()
    return metrics


def validation_log(metrics, base, epoch):
    """Turn evaluation results into the W&B validation metrics."""
    record = {
        names.EPOCH: epoch,
        names.VAL_TOKEN_LOSS: metrics["eval_loss"],
        names.VAL_SEQUENCE_LOSS: metrics["sequence_loss"],
        names.VAL_PPL: metrics["perplexity"],
        names.VAL_BPT: metrics["bpt"],
        names.VAL_PPL_BY_LENGTH: metrics["perplexity_by_length"],
        names.VAL_N_TOKENS: metrics["valid_tokens"],
        names.VAL_N_SEQUENCES: metrics["n_sequences"],
        names.VAL_DELTA_PPL: base["perplexity"] - metrics["perplexity"],
        names.VAL_ACCURACY: metrics["token_accuracy"],
    }
    if metrics["perplexity_by_source"]:
        record[names.VAL_PPL_BY_SOURCE] = metrics["perplexity_by_source"]
    return record


def build_run_tags(model_config, training_cfg, precision, run_name):
    """Tags for model, datasets, hyperparameters and the variant."""
    manifest_path = (
        Path(training_cfg["processed_data_dir"]) / "dataset_manifest.json"
    )
    with open(manifest_path, encoding="utf-8") as file:
        datasets = [item["name"] for item in json.load(file)["datasets"]]

    tags = [
        "lora",
        model_config["model"]["name"].split("/")[-1],
        *[f"data:{name}" for name in datasets],
        f"r:{model_config['lora']['r']}",
        f"dropout:{model_config['lora']['dropout']}",
        f"lr:{training_cfg['learning_rate']}",
        f"wd:{training_cfg['weight_decay']}",
        f"warmup:{training_cfg['warmup_ratio']}",
        f"bs:{training_cfg['per_device_train_batch_size']}",
        f"accum:{training_cfg['gradient_accumulation_steps']}",
        f"len:{training_cfg.get('max_length') or 'prepared'}",
        f"precision:{precision}",
        f"variant:{run_name or 'default'}",
    ]
    return [tag[:64] for tag in tags]  # W&B limits tag length


EXAMPLE_PROMPTS = (
    "The history of the city begins",
    "Once upon a time, there was a little girl who",
    "The government announced on Tuesday that",
    "I bought this product last week and",
)


@torch.no_grad()
def generate_examples(model, tokenizer, device, precision, max_new_tokens=40):
    """Greedy continuations from the base and the fine-tuned model."""
    model.eval()
    rows = []

    for prompt in EXAMPLE_PROMPTS:
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        outputs = []

        for use_base in (True, False):
            context = model.disable_adapter() if use_base else nullcontext()
            with context, torch.autocast(
                device_type=device.type,
                dtype=precision_to_dtype(precision),
                enabled=precision in ("fp16", "bf16"),
            ):
                tokens = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=tokenizer.pad_token_id,
                )
            outputs.append(tokenizer.decode(
                tokens[0, inputs["input_ids"].shape[1]:],
                skip_special_tokens=True,
            ))

        rows.append([prompt, *outputs])

    model.train()
    return rows


# =========================================================
# 6. FAILURE RECORDS AND VALIDATION HELPERS
# =========================================================


def save_failure_record(logs_dir, error, global_step=None):
    """Write a JSON record when training fails."""

    failure_path = Path(logs_dir) / "training_failure.json"

    record = {
        "status": "failed",
        "error_type": type(error).__name__,
        "error_message": str(error),
        "global_step": global_step,
        "traceback": traceback.format_exc(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    with open(failure_path, "w", encoding="utf-8") as file:
        json.dump(record, file, indent=4)

    print(f"Failure record saved to: {failure_path}")


def validate_training_config(training_cfg):
    """Fail early when important training settings are invalid."""

    positive_fields = [
        "num_train_epochs",
        "per_device_train_batch_size",
        "per_device_eval_batch_size",
        "gradient_accumulation_steps",
    ]

    for field in positive_fields:
        if training_cfg[field] <= 0:
            raise ValueError(f"{field} must be greater than zero.")

    if training_cfg["learning_rate"] <= 0:
        raise ValueError("learning_rate must be greater than zero.")

    if training_cfg["max_grad_norm"] <= 0:
        raise ValueError("max_grad_norm must be greater than zero.")

    if training_cfg["save_total_limit"] <= 0:
        raise ValueError("save_total_limit must be greater than zero.")

    if not 0 <= training_cfg["warmup_ratio"] <= 1:
        raise ValueError("warmup_ratio must be between zero and one.")


def gradients_are_finite(parameters):
    """Check whether all existing gradients contain finite values."""

    for parameter in parameters:
        if parameter.grad is not None:
            if not torch.isfinite(parameter.grad).all():
                return False

    return True


# =========================================================
# 7. MAIN TRAINING FUNCTION
# =========================================================


def train():
    args = parse_args()

    data_config, model_config, train_config = load_all_configs(args)
    training_cfg = train_config["training"]

    validate_training_config(training_cfg)

    set_seed(training_cfg["seed"])

    device = get_device()
    precision = resolve_precision(training_cfg["precision"])

    print(f"Selected precision: {precision}")
    print(f"Device: {device}")

    checkpoint_dir = ensure_dir(training_cfg["output_dir"])
    adapter_dir = ensure_dir(training_cfg["adapter_dir"])
    logs_dir = ensure_dir(training_cfg["logs_dir"])

    resume_path = args.resume_from_checkpoint

    if resume_path is not None and not Path(resume_path).is_dir():
        raise FileNotFoundError(
            f"Checkpoint directory does not exist: {resume_path}"
        )

    print("\nLoading model and LoRA adapters...")

    model, tokenizer = load_training_model(
        model_config=model_config,
        precision=precision,
        gradient_checkpointing=training_cfg["gradient_checkpointing"],
        checkpoint_path=resume_path,
    )

    model.to(device)
    check_trainable_dtype(model)

    parameter_info = count_parameters(model)

    print("\nModel parameter information:")
    for name, value in parameter_info.items():
        print(
            f"{name}: {value:,}"
            if isinstance(value, int)
            else f"{name}: {value}"
        )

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

    if batches_per_epoch <= 0:
        raise ValueError("The training DataLoader contains no batches.")

    accumulation_steps = training_cfg["gradient_accumulation_steps"]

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
        raise ValueError("Calculated training steps must be positive.")

    print(f"Training batches per epoch: {batches_per_epoch:,}")
    print(f"Planned optimizer steps: {total_steps:,}")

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

    # Modern GradScaler API. Enabled only for CUDA FP16 training.
    scaler = torch.amp.GradScaler(
        "cuda",
        init_scale=1024.0,
        growth_factor=2.0,
        backoff_factor=0.5,
        growth_interval=2000,
        enabled=(device.type == "cuda" and precision == "fp16"),
    )
    print(f"Initial GradScaler scale: {scaler.get_scale()}")

    start_epoch = 0
    start_batch = 0
    global_step = 0

    training_state = {
        "loss_total": 0.0,
        "token_total": 0,
        "batches_processed": 0,
        "epoch_batches_processed": 0,
        "max_length": training_cfg.get("max_length"),
        "batches_per_epoch": batches_per_epoch,
        "total_steps": total_steps,
        "seconds": 0.0,
        "skipped_steps": 0,
        "history": [],
        "ema_token_loss": None,
    }
    wandb_run_id = None

    if resume_path is not None:
        print(f"\nResuming from checkpoint: {resume_path}")

        restored = load_checkpoint_state(
            checkpoint_path=resume_path,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
        )

        global_step = restored["global_step"]
        start_epoch = restored["epoch"]
        start_batch = restored["next_batch"]
        saved_state = restored["training_state"]
        for key in ("max_length", "batches_per_epoch", "total_steps"):
            if key in saved_state and saved_state[key] != training_state[key]:
                raise ValueError(
                    f"Cannot resume: {key} was {saved_state[key]} in the "
                    f"checkpoint and is {training_state[key]} now."
                )
        training_state = {**training_state, **saved_state}
        wandb_run_id = restored.get("wandb_run_id")

        print(
            f"Restored step {global_step}, "
            f"epoch {start_epoch + 1}, "
            f"next batch {start_batch}."
        )

    use_autocast = precision in ("fp16", "bf16")
    autocast_dtype = precision_to_dtype(precision)

    tracking_config = {
        "data": data_config,
        "model": model_config,
        "training": training_cfg,
        "wandb": train_config.get("wandb", {}),
    }

    init_wandb(
        config=tracking_config,
        run_name=args.run_name
        or f"{model_config['model']['name'].split('/')[-1]}-lora",
        tags=build_run_tags(
            model_config, training_cfg, precision, args.run_name
        ),
        run_id=wandb_run_id,
    )
    set_local_log(logs_dir / "metrics.jsonl")

    reset_peak_memory()

    history = training_state["history"]
    best_path = Path(adapter_dir).parent / "best_adapter"

    previous_seconds = training_state["seconds"]

    def training_seconds():
        return previous_seconds + time.time() - start_time

    # Baseline: the same model with the adapter switched off.
    print("\nEvaluating the base model...")
    with model.disable_adapter():
        base_metrics = evaluate(
            model, eval_loader, device, precision, max_eval_batches
        )
    print(f"Base perplexity: {base_metrics['perplexity']:.4f}")

    log_metrics(
        {
            names.BASE_TOKEN_LOSS: base_metrics["eval_loss"],
            names.BASE_PPL: base_metrics["perplexity"],
            names.BASE_ACCURACY: base_metrics["token_accuracy"],
            names.MODEL_TRAINABLE: parameter_info["trainable_params"],
            names.MODEL_TOTAL: parameter_info["total_params"],
            names.MODEL_TRAINABLE_PERCENT:
                parameter_info["trainable_percent"],
        },
        step=global_step,
    )

    # Time training only, not the baseline evaluation.
    start_time = time.time()

    optimizer.zero_grad(set_to_none=True)
    model.train()

    try:
        for epoch in range(start_epoch, training_cfg["num_train_epochs"]):
            print(f"\n========== Epoch {epoch + 1} ==========")

            # Recreate the same shuffled order when resuming this epoch.
            train_loader.generator.manual_seed(
                data_config["project"]["data_seed"] + epoch
            )

            interval_loss_total = 0.0
            interval_token_total = 0
            interval_sequence_losses = []
            interval_samples = 0
            interval_seconds = 0.0
            interval_steps = 0
            step_loss_total = 0.0
            step_token_total = 0
            mark = time.time()
            epoch_batches = 0

            for batch_index, batch in enumerate(train_loader):
                if batch_index >= batches_per_epoch:
                    break

                if epoch == start_epoch and batch_index < start_batch:
                    continue

                batch = {
                    key: value.to(device, non_blocking=True)
                    for key, value in batch.items()
                }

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

                if valid_tokens <= 0:
                    raise ValueError(
                        f"Batch {batch_index} has no valid prediction tokens."
                    )

                scaled_loss = loss / group_size
                scaler.scale(scaled_loss).backward()

                batch_loss_total = (
                    loss.detach().float().item() * valid_tokens
                )

                interval_loss_total += batch_loss_total
                interval_token_total += valid_tokens
                step_loss_total += batch_loss_total
                step_token_total += valid_tokens

                with torch.no_grad():
                    losses, _, valids = per_example_stats(
                        outputs.logits.detach(), batch["labels"]
                    )
                interval_sequence_losses.extend(
                    loss_sum / count
                    for loss_sum, count in zip(losses, valids)
                    if count > 0
                )
                interval_samples += batch["input_ids"].shape[0]

                training_state["loss_total"] += batch_loss_total
                training_state["token_total"] += valid_tokens
                training_state["batches_processed"] += 1

                epoch_batches += 1
                training_state["epoch_batches_processed"] += 1

                is_accumulation_boundary = (
                    (batch_index + 1) % accumulation_steps == 0
                )
                is_last_batch = (
                    batch_index + 1 == batches_per_epoch
                )

                if not (
                    is_accumulation_boundary or is_last_batch
                ):
                    continue

                # Convert scaled gradients to their original magnitude.
                scaler.unscale_(optimizer)

                gradients_finite = gradients_are_finite(
                    trainable_parameters
                )

                # If GradScaler is disabled, invalid gradients must stop
                # training before the optimizer can update model weights.
                if not gradients_finite:
                    if not scaler.is_enabled():
                        optimizer.zero_grad(set_to_none=True)

                        raise FloatingPointError(
                            f"Non-finite gradients detected at "
                            f"step {global_step + 1}."
                        )

                    # With FP16, let GradScaler detect the overflow,
                    # skip the optimizer update and reduce its scale.
                    previous_scale = scaler.get_scale()

                    scaler.step(optimizer)
                    scaler.update()

                    current_scale = scaler.get_scale()

                    optimizer.zero_grad(set_to_none=True)
                    training_state["skipped_steps"] += 1
                    step_loss_total = 0.0
                    step_token_total = 0

                    print(
                        f"WARNING: Non-finite gradients detected. "
                        f"Optimizer update skipped. "
                        f"GradScaler scale: {previous_scale} -> "
                        f"{current_scale}"
                    )

                    continue

                # Clip only finite gradients.
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    trainable_parameters,
                    training_cfg["max_grad_norm"],
                )

                scaler.step(optimizer)
                scaler.update()

                optimizer.zero_grad(set_to_none=True)

                # Only successful optimizer updates advance the scheduler
                # and the global training step.
                scheduler.step()
                global_step += 1

                interval_seconds += time.time() - mark
                interval_steps += 1

                step_loss = step_loss_total / step_token_total
                previous = training_state["ema_token_loss"]
                training_state["ema_token_loss"] = (
                    step_loss if previous is None
                    else 0.9 * previous + 0.1 * step_loss
                )
                step_loss_total = 0.0
                step_token_total = 0

                # Log interval averages, then reset the interval counters.
                if (
                    training_cfg["logging_steps"] > 0
                    and global_step % training_cfg["logging_steps"] == 0
                ):
                    interval_loss = (
                        interval_loss_total / interval_token_total
                    )

                    ppl = build_loss_metrics(interval_loss)["perplexity"]
                    seconds = max(interval_seconds, 1e-9)

                    train_metrics = {
                        names.EPOCH: epoch + 1,
                        names.TRAIN_TOKEN_LOSS: interval_loss,
                        names.TRAIN_SEQUENCE_LOSS: (
                            sum(interval_sequence_losses)
                            / len(interval_sequence_losses)
                        ),
                        names.TRAIN_PPL: ppl,
                        names.TRAIN_BPT: interval_loss / math.log(2),
                        names.TRAIN_LR: scheduler.get_last_lr()[0],
                        names.TRAIN_GRAD_NORM: float(grad_norm),
                        names.TRAIN_WEIGHT_DECAY: training_cfg["weight_decay"],
                        names.TRAIN_TOKENS_PER_SEC:
                            interval_token_total / seconds,
                        names.TRAIN_SAMPLES_PER_SEC: interval_samples / seconds,
                        names.TRAIN_STEP_TIME:
                            interval_seconds / max(interval_steps, 1),
                        names.TRAIN_EMA_TOKEN_LOSS:
                            training_state["ema_token_loss"],
                        names.TRAIN_OPTIMIZER: type(optimizer).__name__,
                        names.TRAIN_PRECISION: precision,
                        names.TRAIN_LORA_RANK: model_config["lora"]["r"],
                        names.TRAIN_ACCUM_STEPS: accumulation_steps,
                        names.TRAIN_SEED: training_cfg["seed"],
                        names.SYSTEM_PEAK_MEMORY: peak_memory_mb(),
                    }

                    print(
                        f"Step {global_step}/{total_steps} | "
                        f"Train loss: {interval_loss:.4f} | "
                        f"LR: {scheduler.get_last_lr()[0]:.2e}"
                    )

                    log_metrics(train_metrics, step=global_step)

                    interval_loss_total = 0.0
                    interval_token_total = 0
                    interval_sequence_losses = []
                    interval_samples = 0
                    interval_seconds = 0.0
                    interval_steps = 0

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
                        f"Perplexity: {eval_metrics['perplexity']:.4f} | "
                        f"Accuracy: {eval_metrics['token_accuracy']:.4f}"
                    )

                    log_metrics(
                        validation_log(eval_metrics, base_metrics, epoch + 1),
                        step=global_step,
                    )

                    if all(
                        eval_metrics["eval_loss"] < item["eval_loss"]
                        for item in history
                    ):
                        model.save_pretrained(best_path)
                        tokenizer.save_pretrained(best_path)

                    history.append({
                        "step": global_step,
                        "epoch": epoch + 1,
                        "eval_loss": eval_metrics["eval_loss"],
                        "perplexity": eval_metrics["perplexity"],
                        "token_accuracy": eval_metrics["token_accuracy"],
                    })

                # Save only after a successful optimizer update.
                if (
                    training_cfg["save_steps"] > 0
                    and global_step % training_cfg["save_steps"] == 0
                ):
                    training_state["seconds"] = training_seconds()
                    saved_dir = save_checkpoint(
                        model=model,
                        tokenizer=tokenizer,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                        output_dir=checkpoint_dir,
                        global_step=global_step,
                        epoch=epoch,
                        next_batch=batch_index + 1,
                        training_state=training_state,
                        save_total_limit=training_cfg["save_total_limit"],
                    )
                    log_metrics(
                        {
                            names.TRAIN_CHECKPOINT: str(saved_dir),
                            names.TRAIN_CHECKPOINT_EPOCH: epoch + 1,
                            names.TRAIN_CHECKPOINT_STEP: global_step,
                        },
                        step=global_step,
                    )

                # Validation and saving do not count as training time.
                mark = time.time()

                if global_step >= total_steps:
                    break

            print(f"Epoch batches processed: {epoch_batches:,}")

            start_batch = 0

            if global_step >= total_steps:
                break

        # Do not report a successful run if overflow skips prevented
        # completion of the planned number of optimizer updates.
        if global_step < total_steps:
            raise RuntimeError(
                f"Training ended before completing all planned steps. "
                f"Completed: {global_step}/{total_steps}."
            )

        print("\nRunning final validation...")

        final_eval_metrics = evaluate(
            model=model,
            eval_loader=eval_loader,
            device=device,
            precision=precision,
            max_eval_batches=max_eval_batches,
        )

        elapsed_seconds = training_seconds()

        model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)

        # Rank every validated point, including the final one.
        candidates = {item["step"]: item for item in history}
        final_is_best = all(
            final_eval_metrics["eval_loss"] <= item["eval_loss"]
            for item in history
        )
        if final_is_best:
            model.save_pretrained(best_path)
            tokenizer.save_pretrained(best_path)
        candidates[global_step] = {
            "step": global_step,
            "eval_loss": final_eval_metrics["eval_loss"],
            "perplexity": final_eval_metrics["perplexity"],
            "token_accuracy": final_eval_metrics["token_accuracy"],
        }
        columns = ["rank", "step", "eval_loss", "perplexity", "token_accuracy"]
        ranking = [
            {"rank": rank, **{key: item[key] for key in columns[1:]}}
            for rank, item in enumerate(
                sorted(candidates.values(), key=lambda x: x["eval_loss"]), 1
            )
        ]

        examples = generate_examples(model, tokenizer, device, precision)

        summary = {
            "status": "completed",
            "model_name": model_config["model"]["name"],
            "lora_config": model_config["lora"],
            "precision": precision,
            "device": str(device),
            "global_step": global_step,
            "epochs_configured": training_cfg["num_train_epochs"],
            "train_batches_processed": training_state["batches_processed"],
            "training_tokens": training_state["token_total"],
            "train_loss": (
                training_state["loss_total"] / training_state["token_total"]
                if training_state["token_total"] > 0
                else None
            ),
            "run_name": args.run_name,
            "overrides": args.overrides,
            "training_config": training_cfg,
            "base_evaluation": base_metrics,
            "final_evaluation": final_eval_metrics,
            "delta_ppl": (
                base_metrics["perplexity"] - final_eval_metrics["perplexity"]
            ),
            "skipped_steps": training_state["skipped_steps"],
            "best_step": ranking[0]["step"],
            "checkpoint_ranking": ranking,
            "examples": [
                dict(zip(("prompt", "base", "fine_tuned"), row))
                for row in examples
            ],
            "parameter_info": parameter_info,
            "elapsed_seconds": round(elapsed_seconds, 2),
            "peak_gpu_memory_mb": round(peak_memory_mb(), 2),
            "environment": get_environment_info(),
            "evaluation_history": history,
        }

        summary_path = logs_dir / "training_summary.json"

        with open(summary_path, "w", encoding="utf-8") as file:
            json.dump(summary, file, indent=4)

        log_table(
            names.VAL_EXAMPLES, ["prompt", "base", "fine_tuned"], examples
        )
        log_table(
            names.VAL_RANKINGS,
            columns,
            [[item[key] for key in columns] for item in ranking],
        )

        log_metrics(
            {
                **validation_log(
                    final_eval_metrics, base_metrics, epoch + 1
                ),
                names.SYSTEM_PEAK_MEMORY: peak_memory_mb(),
                names.SYSTEM_TRAIN_SECONDS: elapsed_seconds,
            },
            step=global_step,
        )

        print("\n========== TRAINING COMPLETE ==========")
        print(f"Final evaluation loss: {final_eval_metrics['eval_loss']:.4f}")
        print(f"Final perplexity: {final_eval_metrics['perplexity']:.4f}")
        print(f"Final token accuracy: {final_eval_metrics['token_accuracy']:.4f}")
        print(f"Adapter saved to: {adapter_dir}")
        print(f"Summary saved to: {summary_path}")

    except BaseException as error:  # includes Ctrl+C / stopped Colab cell
        save_failure_record(
            logs_dir=logs_dir,
            error=error,
            global_step=global_step,
        )

        if isinstance(error, torch.cuda.OutOfMemoryError):
            print(
                "CUDA out of memory. Consider reducing batch size or "
                "sequence length before retrying."
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        finish_wandb(exit_code=1)
        raise

    else:
        finish_wandb(exit_code=0)


# =========================================================
# 8. SCRIPT ENTRY POINT
# =========================================================


if __name__ == "__main__":
    train()

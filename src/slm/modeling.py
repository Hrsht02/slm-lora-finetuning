"""
Load the base model and tokenizer, and attach LoRA adapters.

Two situations, two ways of loading:

TRAINING   -> base weights in fp32. Speed comes from autocast (mixed
              precision) in the training loop, not from storing the weights
              in fp16. The trainable LoRA weights are therefore fp32, which
              avoids "Attempting to unscale FP16 gradients".

INFERENCE  -> base weights in the requested precision (fp32 / fp16 / bf16),
              because that is what we want to benchmark. The adapter is
              loaded from disk and can optionally be merged into the base.
"""

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from slm.utils import precision_to_dtype


# =========================================================
# 1. TOKENIZER
# =========================================================

def load_tokenizer(model_cfg):
    """
    Load the tokenizer.

    Pythia has no padding token, so we reuse the end-of-text token.
    IMPORTANT for the collator: because pad and EOS share one id, padding
    must be found with attention_mask (not with input_ids == pad_id),
    otherwise real EOS tokens would also be ignored in the loss.
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["name"],
        revision=model_cfg.get("revision"),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


# =========================================================
# 2. LORA CONFIG
# =========================================================

def build_lora_config(lora_cfg):
    """
    Turn the YAML 'lora' section into a PEFT LoraConfig.

    alpha: null means alpha = 2 * r. That keeps the LoRA scaling factor
    (alpha / r) constant at 2 when we sweep the rank, so a rank sweep
    changes capacity only, not the effective learning signal.
    """
    r = lora_cfg["r"]
    alpha = lora_cfg.get("alpha")
    if alpha is None:
        alpha = 2 * r

    return LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=lora_cfg["dropout"],
        bias=lora_cfg.get("bias", "none"),
        target_modules=list(lora_cfg["target_modules"]),
        task_type=TaskType.CAUSAL_LM,
    )


def add_lora(model, lora_cfg, gradient_checkpointing=False):
    """Freeze the base model and attach trainable LoRA adapters."""
    if gradient_checkpointing:
        # Recompute activations in the backward pass to save memory.
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        # With a frozen base, the embedding output has no gradient, which
        # would break checkpointing. This makes it require grad.
        model.enable_input_require_grads()

    return get_peft_model(model, build_lora_config(lora_cfg))


# =========================================================
# 3. TRAINING MODEL
# =========================================================

def load_model_and_tokenizer(config, precision="fp32", for_training=True,
                             gradient_checkpointing=False):
    """
    Return (model, tokenizer).

    for_training=True : fp32 weights + LoRA attached (see top of file).
    for_training=False: plain base model in the requested precision,
                        no LoRA. Used to measure the base model's perplexity
                        (needed for delta_ppl).
    """
    model_cfg = config["model"]
    tokenizer = load_tokenizer(model_cfg)

    dtype = torch.float32 if for_training else precision_to_dtype(precision)

    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["name"],
        revision=model_cfg.get("revision"),
        dtype=dtype,   # was torch_dtype in older transformers versions
    )

    if for_training:
        model.config.use_cache = False   # cache and checkpointing do not mix
        model = add_lora(model, config["lora"], gradient_checkpointing)
    else:
        model.eval()

    return model, tokenizer


# =========================================================
# 4. INFERENCE MODEL (base + saved adapter)
# =========================================================

def load_trained_model(config, adapter_path, precision="fp16", merge=False):
    """
    Load the base model in `precision` and apply a saved adapter.

    merge=True folds the adapter into the base weights. The result is a
    normal model with no extra LoRA computation, so generation is faster.
    Comparing merged and unmerged speed is a useful result for the report.
    """
    model_cfg = config["model"]
    tokenizer = load_tokenizer(model_cfg)

    base = AutoModelForCausalLM.from_pretrained(
        model_cfg["name"],
        revision=model_cfg.get("revision"),
        dtype=precision_to_dtype(precision),
    )
    model = PeftModel.from_pretrained(base, adapter_path)

    if merge:
        model = model.merge_and_unload()

    model.eval()
    return model, tokenizer


# =========================================================
# 5. CHECKS AND REPORTING
# =========================================================

def count_parameters(model):
    """Trainable vs total parameters (log these to W&B and the report)."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {
        "trainable_params": trainable,
        "total_params": total,
        "trainable_percent": round(100 * trainable / total, 4),
    }


def check_trainable_dtype(model):
    """
    Stop early if any trainable weight is not fp32.

    fp16 trainable weights cause the gradient-unscale error, and the error
    message appears only after the first backward pass. This check fails
    fast, with a clear message.
    """
    bad = [name for name, p in model.named_parameters()
           if p.requires_grad and p.dtype != torch.float32]
    if bad:
        raise TypeError(
            f"{len(bad)} trainable parameters are not fp32, e.g. {bad[0]}. "
            "Load the base model in fp32 for training."
        )
"""
Small helpers used by every script: seeding, config loading,
device and precision selection, and environment logging.

Nothing here is specific to one GPU. The device and precision are
detected when the script runs, so the same code works on a Colab T4,
a newer GPU, or a CPU.
"""

import os
import platform
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml


# =========================================================
# 1. SEEDING
# =========================================================

def set_seed(seed, deterministic=False):
    """
    Seed every random number generator we use.

    The same seed gives the same LoRA initialization, the same data order
    and the same dropout masks.

    deterministic=True also asks PyTorch for deterministic GPU kernels.
    That is slower, and some operations still differ slightly between runs,
    so we leave it off by default and state this in the report.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Only affects subprocesses; Python reads it once at startup.
    os.environ["PYTHONHASHSEED"] = str(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


# =========================================================
# 2. CONFIGURATION
# =========================================================

def load_config(path):
    """Read a YAML file into a dictionary."""
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def apply_overrides(config, overrides):
    """
    Change settings from the command line, e.g. {"lora.r": 16}.

    Keys use dots for nested values. A key must already exist, so a typo
    raises an error instead of silently adding a new setting.
    The original dictionary is not modified.
    """
    import copy
    result = copy.deepcopy(config)

    for dotted_key, value in overrides.items():
        node = result
        parts = dotted_key.split(".")
        for part in parts[:-1]:
            if part not in node:
                raise KeyError(f"Unknown config key: {dotted_key}")
            node = node[part]
        if parts[-1] not in node:
            raise KeyError(f"Unknown config key: {dotted_key}")
        node[parts[-1]] = value

    return result


def ensure_dir(path):
    """Create a folder (and parents) if needed, and return it as a Path."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


# =========================================================
# 3. DEVICE AND PRECISION
# =========================================================

def get_device():
    """Return the best available device, and say which one was chosen."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print(
            "WARNING: no GPU found, using CPU. Training will be very slow. "
            "In Colab: Runtime > Change runtime type > T4 GPU."
        )
    return device


def supports_bf16():
    """
    True only on GPUs with native bf16 (Ampere or newer, compute capability 8+).

    We check the capability directly. torch.cuda.is_bf16_supported() can
    return True on a T4 because bf16 can be emulated, but emulation is slow
    and not what we want to benchmark.
    """
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major >= 8


def resolve_precision(requested="auto"):
    """
    Turn the config value into one of "fp32", "fp16", "bf16".

    "auto" picks the fastest safe option for the current machine:
        newer GPU -> bf16, T4 -> fp16, CPU -> fp32.

    A precision the machine cannot run falls back with a printed warning,
    so a sweep does not crash, and the log shows what was really used.
    """
    requested = str(requested).lower()
    valid = ("auto", "fp32", "fp16", "bf16")
    if requested not in valid:
        raise ValueError(f"precision must be one of {valid}, got {requested!r}")

    has_gpu = torch.cuda.is_available()

    if requested == "auto":
        if has_gpu and supports_bf16():
            return "bf16"
        return "fp16" if has_gpu else "fp32"

    if requested == "bf16" and not supports_bf16():
        fallback = "fp16" if has_gpu else "fp32"
        print(f"WARNING: bf16 is not supported here, using {fallback} instead.")
        return fallback

    if requested == "fp16" and not has_gpu:
        print("WARNING: fp16 training needs a GPU, using fp32 instead.")
        return "fp32"

    return requested


def precision_to_dtype(precision):
    """Map a precision name to a torch dtype (used for autocast and inference)."""
    return {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }[precision]


# =========================================================
# 4. GPU MEMORY (used by train.py and benchmark.py)
# =========================================================

def reset_peak_memory():
    """Start measuring peak GPU memory from zero."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def peak_memory_mb():
    """Highest GPU memory allocated since the last reset, in MB (0 on CPU)."""
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024 ** 2)


# =========================================================
# 5. ENVIRONMENT INFO (logged to W&B for reproducibility)
# =========================================================

def get_environment_info():
    """Collect the facts needed to reproduce or explain a run."""
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["gpu_memory_gb"] = round(props.total_memory / (1024 ** 3), 1)
        info["cuda_version"] = torch.version.cuda

    for package in ("transformers", "peft", "datasets", "accelerate", "wandb"):
        try:
            module = __import__(package)
            info[package] = module.__version__
        except Exception:
            info[package] = "not installed"

    try:
        info["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        info["git_commit"] = "unknown"

    return info
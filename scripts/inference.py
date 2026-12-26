
"""
Text generation using a saved LoRA fine-tuned language model.

Features:
- Loads the base model and saved LoRA adapter.
- Automatically selects GPU or CPU.
- Supports greedy and sampling-based generation.
- Saves prompts, generated text and settings to JSON.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch


# ---------------------------------------------------------
# 1. MAKE PROJECT MODULES IMPORTABLE
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from slm.modeling import load_trained_model
from slm.utils import (
    get_device,
    load_config,
    resolve_precision,
)


# ---------------------------------------------------------
# 2. COMMAND-LINE ARGUMENTS
# ---------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate text using a saved LoRA adapter."
    )

    parser.add_argument(
        "--model-config",
        default="configs/model_lora.yaml",
        help="Model and LoRA configuration YAML.",
    )

    parser.add_argument(
        "--model-name",
        default=None,
        help="Optional base model override. Must match training model.",
    )

    parser.add_argument(
        "--adapter-path",
        default="outputs/adapter",
        help="Directory containing the saved LoRA adapter.",
    )

    parser.add_argument(
        "--prompt",
        required=True,
        help="Input text used to generate a continuation.",
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=100,
        help="Maximum number of new tokens to generate.",
    )

    parser.add_argument(
        "--precision",
        default="auto",
        choices=["auto", "fp32", "fp16", "bf16"],
        help="Model loading precision.",
    )

    parser.add_argument(
        "--do-sample",
        action="store_true",
        help="Use sampling instead of greedy generation.",
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature. Used only with --do-sample.",
    )

    parser.add_argument(
        "--top-p",
        type=float,
        default=0.95,
        help="Nucleus sampling probability. Used only with --do-sample.",
    )

    parser.add_argument(
        "--num-return-sequences",
        type=int,
        default=1,
        help="Number of generated sequences.",
    )

    parser.add_argument(
        "--output",
        default="outputs/logs/inference_samples.json",
        help="Path where generation results will be saved.",
    )

    return parser.parse_args()


# ---------------------------------------------------------
# 3. VALIDATE INPUT SETTINGS
# ---------------------------------------------------------

def validate_args(args):
    """Check generation settings before loading the model."""

    if not args.prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    if args.max_new_tokens <= 0:
        raise ValueError("max-new-tokens must be positive.")

    if args.num_return_sequences <= 0:
        raise ValueError("num-return-sequences must be positive.")

    if args.temperature <= 0:
        raise ValueError("Temperature must be greater than zero.")

    if not 0 < args.top_p <= 1:
        raise ValueError("top-p must be between 0 and 1.")

    if not args.do_sample and args.num_return_sequences > 1:
        raise ValueError(
            "Multiple return sequences require sampling. "
            "Add --do-sample."
        )


# ---------------------------------------------------------
# 4. GENERATE TEXT
# ---------------------------------------------------------

@torch.inference_mode()
def generate_text(
    model,
    tokenizer,
    prompt,
    device,
    max_new_tokens,
    do_sample,
    temperature,
    top_p,
    num_return_sequences,
):
    """
    Generate text from a prompt.

    The model predicts one token at a time. Each generated token is
    added to the input and used to predict the next token.
    """

    model.eval()

    # Convert the input prompt into token IDs.
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
    )

    # Move input tensors to the selected device.
    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    generation_settings = {
        "max_new_tokens": max_new_tokens,
        "num_return_sequences": num_return_sequences,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }

    if do_sample:
        generation_settings.update({
            "do_sample": True,
            "temperature": temperature,
            "top_p": top_p,
        })
    else:
        generation_settings["do_sample"] = False

    # Generate token sequences.
    output_ids = model.generate(
        **inputs,
        **generation_settings,
    )

    # Decode generated sequences into readable text.
    generated_texts = []

    for sequence in output_ids:
        text = tokenizer.decode(
            sequence,
            skip_special_tokens=True,
        )
        generated_texts.append(text)

    return generated_texts


# ---------------------------------------------------------
# 5. MAIN WORKFLOW
# ---------------------------------------------------------

def main():
    args = parse_args()
    validate_args(args)

    # Load the model configuration.
    model_config = load_config(args.model_config)

    # Use the same base model that was used during training.
    if args.model_name:
        model_config["model"]["name"] = args.model_name

    adapter_path = Path(args.adapter_path)

    if not adapter_path.exists():
        raise FileNotFoundError(
            f"Adapter directory does not exist: {adapter_path}"
        )

    if not (adapter_path / "adapter_config.json").exists():
        raise FileNotFoundError(
            f"No adapter_config.json found in {adapter_path}."
        )

    # Automatically select device and precision.
    device = get_device()
    precision = resolve_precision(args.precision)

    print("\n========== INFERENCE SETTINGS ==========")
    print(f"Base model: {model_config['model']['name']}")
    print(f"Adapter: {adapter_path}")
    print(f"Device: {device}")
    print(f"Precision: {precision}")
    print(f"Maximum new tokens: {args.max_new_tokens}")
    print(f"Sampling: {args.do_sample}")

    # Load the base model and trained LoRA adapter.
    print("\nLoading fine-tuned model...")

    model, tokenizer = load_trained_model(
        config=model_config,
        adapter_path=str(adapter_path),
        precision=precision,
        merge=False,
    )

    model.to(device)
    model.eval()

    # Generate text.
    print("\nGenerating text...")

    generated_texts = generate_text(
        model=model,
        tokenizer=tokenizer,
        prompt=args.prompt,
        device=device,
        max_new_tokens=args.max_new_tokens,
        do_sample=args.do_sample,
        temperature=args.temperature,
        top_p=args.top_p,
        num_return_sequences=args.num_return_sequences,
    )

    # Prepare a reproducible record of this generation.
    results = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": model_config["model"]["name"],
        "adapter_path": str(adapter_path),
        "device": str(device),
        "precision": precision,
        "prompt": args.prompt,
        "generation_settings": {
            "max_new_tokens": args.max_new_tokens,
            "do_sample": args.do_sample,
            "temperature": args.temperature if args.do_sample else None,
            "top_p": args.top_p if args.do_sample else None,
            "num_return_sequences": args.num_return_sequences,
        },
        "generated_texts": generated_texts,
    }

    # Save the generation results.
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    # Display generated text.
    print("\n========== GENERATED TEXT ==========")

    for index, text in enumerate(generated_texts, start=1):
        print(f"\nSequence {index}:")
        print(text)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()

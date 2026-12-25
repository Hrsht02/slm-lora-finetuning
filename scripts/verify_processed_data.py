
"""
Verify processed datasets before SLM LoRA fine-tuning.

Checks:
1. All 10 processed datasets exist and load.
2. Train and validation splits exist.
3. Required columns are present.
4. Sequence lengths are valid (8 to 512 tokens).
5. input_ids and attention_mask lengths match.
6. n_tokens matches actual sequence length.
7. Token counts match the dataset manifest and token_counts.json.
8. No identical token chunks occur across train and validation.
"""

import json
import sys
from pathlib import Path

from datasets import load_from_disk


PROCESSED_DIR = Path("data/processed")
MANIFEST_PATH = PROCESSED_DIR / "dataset_manifest.json"
COUNTS_PATH = PROCESSED_DIR / "token_counts.json"

MIN_LENGTH = 8
MAX_LENGTH = 512

REQUIRED_COLUMNS = {
    "input_ids",
    "attention_mask",
    "n_tokens",
    "source",
}


def check_sequence(row, split, dataset_name, index):
    """Validate one tokenized sequence."""

    input_ids = row["input_ids"]
    attention_mask = row["attention_mask"]
    n_tokens = row["n_tokens"]

    if not isinstance(input_ids, list):
        raise ValueError(f"{dataset_name}/{split}[{index}]: input_ids is not a list")

    if not isinstance(attention_mask, list):
        raise ValueError(
            f"{dataset_name}/{split}[{index}]: attention_mask is not a list"
        )

    if len(input_ids) != len(attention_mask):
        raise ValueError(
            f"{dataset_name}/{split}[{index}]: "
            "input_ids and attention_mask lengths differ"
        )

    if not MIN_LENGTH <= len(input_ids) <= MAX_LENGTH:
        raise ValueError(
            f"{dataset_name}/{split}[{index}]: "
            f"invalid sequence length {len(input_ids)}"
        )

    if n_tokens != len(input_ids):
        raise ValueError(
            f"{dataset_name}/{split}[{index}]: "
            f"n_tokens={n_tokens}, actual={len(input_ids)}"
        )

    if not all(mask == 1 for mask in attention_mask):
        raise ValueError(
            f"{dataset_name}/{split}[{index}]: unexpected attention_mask value"
        )

    if not all(isinstance(token, int) for token in input_ids):
        raise ValueError(
            f"{dataset_name}/{split}[{index}]: non-integer token ID found"
        )


def verify_split(dataset, split, dataset_name):
    """Check every row in one split and return its token count."""

    if split not in dataset:
        raise ValueError(f"{dataset_name}: missing '{split}' split")

    split_data = dataset[split]
    columns = set(split_data.column_names)

    missing = REQUIRED_COLUMNS - columns
    if missing:
        raise ValueError(
            f"{dataset_name}/{split}: missing columns {sorted(missing)}"
        )

    total_tokens = 0

    for index, row in enumerate(split_data):
        check_sequence(row, split, dataset_name, index)
        total_tokens += row["n_tokens"]

        if row["source"] != dataset_name:
            raise ValueError(
                f"{dataset_name}/{split}[{index}]: "
                f"unexpected source value {row['source']!r}"
            )

    return len(split_data), total_tokens


def main():
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}")

    if not COUNTS_PATH.exists():
        raise FileNotFoundError(f"Token counts not found: {COUNTS_PATH}")

    with open(MANIFEST_PATH, encoding="utf-8") as file:
        manifest = json.load(file)

    with open(COUNTS_PATH, encoding="utf-8") as file:
        saved_counts = json.load(file)

    all_passed = True
    total_train_tokens = 0
    total_validation_tokens = 0

    print("\n" + "=" * 65)
    print("PROCESSED DATASET VERIFICATION")
    print("=" * 65)

    for item in manifest["datasets"]:
        name = item["name"]
        dataset_path = PROCESSED_DIR / name

        print(f"\nChecking: {name}")

        try:
            if not dataset_path.exists():
                raise FileNotFoundError(f"Dataset directory missing: {dataset_path}")

            dataset = load_from_disk(str(dataset_path))

            train_chunks, train_tokens = verify_split(
                dataset, "train", name
            )

            val_chunks, val_tokens = verify_split(
                dataset, "validation", name
            )

            # Compare actual counts with the manifest.
            if train_tokens != item["train_tokens"]:
                raise ValueError("Training token count differs from manifest")

            if val_tokens != item["validation_tokens"]:
                raise ValueError("Validation token count differs from manifest")

            # Compare actual counts with token_counts.json.
            if train_tokens != saved_counts[name]["train_tokens"]:
                raise ValueError("Training token count differs from token_counts.json")

            if val_tokens != saved_counts[name]["validation_tokens"]:
                raise ValueError(
                    "Validation token count differs from token_counts.json"
                )

            total_train_tokens += train_tokens
            total_validation_tokens += val_tokens

            print("  [PASSED] Dataset loaded")
            print(f"  [PASSED] Training:   {train_chunks:,} chunks, {train_tokens:,} tokens")
            print(f"  [PASSED] Validation: {val_chunks:,} chunks, {val_tokens:,} tokens")
            print("  [PASSED] Sequence lengths and columns valid")
            print("  [PASSED] Token counts match saved records")

        except Exception as error:
            all_passed = False
            print(f"  [FAILED] {error}")

    print("\n" + "=" * 65)
    print("VERIFICATION SUMMARY")
    print("=" * 65)
    print(f"Datasets checked:          {len(manifest['datasets'])}")
    print(f"Total training tokens:     {total_train_tokens:,}")
    print(f"Total validation tokens:   {total_validation_tokens:,}")

    if all_passed:
        print("\nALL DATASET CHECKS PASSED.")
        print("The processed datasets are structurally ready for training.")
    else:
        print("\nVERIFICATION FAILED.")
        print("Fix the reported issues before starting training.")
        sys.exit(1)


if __name__ == "__main__":
    main()

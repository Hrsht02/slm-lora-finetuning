"""
Data preparation pipeline for SLM LoRA fine-tuning.

What it does:
- Loads each configured Hugging Face dataset (streaming or regular).
- Cleans text, skips unwanted rows, removes exact duplicates.
- Uses the official validation split, or carves one out deterministically
  with a text hash (so the split never depends on row order).
- Tokenizes, splits long documents into chunks, drops tiny chunks.
- Stops at a token budget per dataset (budgets count real tokens).
- Guarantees no text appears in both train and validation.
- Adds a "source" column so validation can be reported per dataset.
- Saves each dataset to disk plus a manifest for reproducibility.

Run:
    python src/slm/data.py --config configs/datasets.yaml --overwrite
"""

import argparse
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import yaml
from datasets import (
    Dataset,
    DatasetDict,
    concatenate_datasets,
    load_dataset,
    load_from_disk,
)


# =========================================================
# 1. CONFIGURATION
# =========================================================

def load_config(config_path):
    """Read the YAML configuration file."""
    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def file_sha256(path):
    """Hash a file so the manifest records exactly which config was used."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# =========================================================
# 2. TEXT HASHING AND DETERMINISTIC SPLITTING
# =========================================================

def normalize_text(text):
    """Collapse whitespace (used only for hashing, text is not changed)."""
    return " ".join(text.split())


def get_text_hash(text, seed):
    """Deterministic hash of a document. Same text + seed -> same hash."""
    value = f"{seed}:{normalize_text(text)}"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def belongs_to_validation(text_hash, validation_fraction):
    """
    Assign a document to validation using its hash.

    The assignment depends only on the text and the seed, not on the
    position of the row, so it is reproducible and unbiased.
    """
    bucket = int(text_hash[:8], 16) % 10000
    return bucket < int(validation_fraction * 10000)


# =========================================================
# 3. CLEANING: yields only usable documents
# =========================================================

def clean_documents(dataset, dataset_config, preprocessing, seed, stats):
    """
    Yield (text, text_hash) for every row that passes the filters.

    Counts every skipped row in `stats` so the manifest can report it.
    """
    text_field = dataset_config["text_field"]
    prefixes = tuple(dataset_config.get("skip_if_startswith") or [])

    for example in dataset:
        stats["rows_seen"] += 1

        text = example.get(text_field)
        if not isinstance(text, str):
            stats["skipped_not_text"] += 1
            continue

        text = text.strip()

        if preprocessing["remove_empty"] and not text:
            stats["skipped_empty"] += 1
            continue

        if len(text) < preprocessing["min_chars"]:
            stats["skipped_too_short"] += 1
            continue

        if prefixes and text.startswith(prefixes):
            stats["skipped_prefix"] += 1  # e.g. WikiText headings
            continue

        yield text, get_text_hash(text, seed)


# =========================================================
# 4. TOKENIZATION AND CHUNKING
# =========================================================

def tokenize_text(text, tokenizer, tok_cfg, max_chars):
    """
    Turn one document into a list of token-id chunks.

    - chunk_long_documents=True : long documents become several chunks.
    - chunk_long_documents=False: long documents are cut to max_length.
    - Chunks shorter than min_chunk_tokens are dropped. A 1-token chunk
      has nothing to predict and would give a NaN sequence loss.
    - EOS is added only when the whole document is kept, so a document
      that was cut is not falsely marked as finished.

    max_chars avoids tokenizing a huge document when only a few tokens
    of it can fit in the remaining budget.

    Returns (chunks, n_tokens_before_chunking).
    """
    max_length = tok_cfg["max_length"]
    min_chunk = tok_cfg["min_chunk_tokens"]

    cut_by_chars = len(text) > max_chars
    if cut_by_chars:
        text = text[:max_chars]

    token_ids = tokenizer.encode(text, add_special_tokens=False)
    total_tokens = len(token_ids)

    eos = tokenizer.eos_token_id
    if eos is not None and not cut_by_chars:
        if not token_ids or token_ids[-1] != eos:
            token_ids.append(eos)

    if not tok_cfg["chunk_long_documents"]:
        token_ids = token_ids[:max_length]

    chunks = []
    for start in range(0, len(token_ids), max_length):
        piece = token_ids[start:start + max_length]
        if len(piece) < min_chunk:
            continue
        chunks.append(piece)

    return chunks, total_tokens


def add_document_chunks(text, source, tokenizer, tok_cfg, remaining_tokens,
                        output_rows, stats):
    """
    Tokenize a document and append its chunks to output_rows.

    Never exceeds remaining_tokens. Returns the number of tokens added.
    """
    # Generous upper bound: real text averages about 4 characters per token.
    max_chars = remaining_tokens * 10 + 200

    chunks, total_tokens = tokenize_text(text, tokenizer, tok_cfg, max_chars)

    if not tok_cfg["chunk_long_documents"] and total_tokens > tok_cfg["max_length"]:
        stats["docs_truncated"] += 1
        stats["tokens_lost_to_truncation"] += total_tokens - tok_cfg["max_length"]

    added = 0
    for piece in chunks:
        remaining = remaining_tokens - added
        if remaining < tok_cfg["min_chunk_tokens"]:
            stats["docs_cut_by_budget"] += 1
            break

        if len(piece) > remaining:
            piece = piece[:remaining]
            stats["docs_cut_by_budget"] += 1

        output_rows.append({
            "input_ids": piece,
            "attention_mask": [1] * len(piece),
            "n_tokens": len(piece),
            "source": source,
        })
        added += len(piece)

    if added > 0:
        stats["docs_used"] += 1

    return added


# =========================================================
# 5. SHUFFLING
# =========================================================

def shuffle_dataset(dataset, streaming, seed, buffer_size):
    """Shuffle reproducibly. Streams use a buffer, regular data a full shuffle."""
    if streaming:
        return dataset.shuffle(seed=seed, buffer_size=buffer_size)
    return dataset.shuffle(seed=seed)


# =========================================================
# 6. COLLECT AN OFFICIAL SPLIT
# =========================================================

def collect_split(documents, source, tokenizer, tok_cfg, token_budget,
                  remove_duplicates, seen_hashes, forbidden_hashes, stats):
    """
    Collect chunks from one split until the token budget is reached.

    seen_hashes     : hashes accepted so far in THIS split (across datasets).
                      Always updated, so leakage checks keep working even
                      when remove_duplicates is False.
    forbidden_hashes: hashes of the OPPOSITE split. Always enforced.
    """
    rows = []
    used = 0

    for text, text_hash in documents:
        if token_budget - used < tok_cfg["min_chunk_tokens"]:
            break

        if text_hash in forbidden_hashes:
            stats["skipped_leakage"] += 1
            continue

        if remove_duplicates and text_hash in seen_hashes:
            stats["skipped_duplicate"] += 1
            continue

        added = add_document_chunks(
            text, source, tokenizer, tok_cfg, token_budget - used, rows, stats
        )
        if added == 0:
            continue

        used += added
        seen_hashes.add(text_hash)  # always record, whatever the flag says

    return rows, used


# =========================================================
# 7. CARVE TRAIN/VALIDATION FROM ONE SPLIT
# =========================================================

def collect_carved_splits(documents, source, tokenizer, tok_cfg, train_budget,
                          validation_budget, remove_duplicates,
                          validation_fraction, train_hashes, validation_hashes,
                          stats):
    """
    Build train and validation data from a single source split.

    Each document goes to validation or train based on its hash, so the
    same text can never land in both.
    """
    min_chunk = tok_cfg["min_chunk_tokens"]

    train_rows, validation_rows = [], []
    train_used = 0
    validation_used = 0

    for text, text_hash in documents:
        train_full = train_budget - train_used < min_chunk
        validation_full = validation_budget - validation_used < min_chunk
        if train_full and validation_full:
            break

        to_validation = belongs_to_validation(text_hash, validation_fraction)

        if to_validation:
            if validation_full:
                continue
            own_hashes, other_hashes = validation_hashes, train_hashes
            rows, remaining = validation_rows, validation_budget - validation_used
        else:
            if train_full:
                continue
            own_hashes, other_hashes = train_hashes, validation_hashes
            rows, remaining = train_rows, train_budget - train_used

        # Leakage guard: text already used in the other split
        # (possibly by an earlier dataset).
        if text_hash in other_hashes:
            stats["skipped_leakage"] += 1
            continue

        if remove_duplicates and text_hash in own_hashes:
            stats["skipped_duplicate"] += 1
            continue

        added = add_document_chunks(
            text, source, tokenizer, tok_cfg, remaining, rows, stats
        )
        if added == 0:
            continue

        own_hashes.add(text_hash)  # always record

        if to_validation:
            validation_used += added
        else:
            train_used += added

    return train_rows, validation_rows, train_used, validation_used


# =========================================================
# 8. PREPARE ONE DATASET
# =========================================================

def open_split(dataset_config, split_name, seed, buffer_size):
    """Load one split and shuffle it."""
    args = {
        "path": dataset_config["hf_id"],
        "split": split_name,
        "streaming": dataset_config["streaming"],
    }
    if dataset_config.get("config") is not None:
        args["name"] = dataset_config["config"]

    dataset = load_dataset(**args)
    return shuffle_dataset(dataset, dataset_config["streaming"], seed, buffer_size)


def resolve_validation_mode(dataset_config, global_config):
    """Return 'official' or 'carve', and check the config is consistent."""
    strategy = dataset_config["validation_strategy"]
    has_split = dataset_config.get("validation_split") is not None
    use_official = global_config["validation"]["use_official_split_when_available"]

    if strategy not in ("official", "carve"):
        raise ValueError(f"{dataset_config['name']}: unknown strategy {strategy!r}")
    if strategy == "official" and not has_split:
        raise ValueError(f"{dataset_config['name']}: 'official' needs validation_split")
    if strategy == "carve" and has_split:
        raise ValueError(f"{dataset_config['name']}: 'carve' needs validation_split: null")

    if strategy == "official" and not use_official:
        return "carve"
    return strategy


def prepare_dataset(dataset_config, global_config, tokenizer,
                    global_train_hashes, global_validation_hashes):
    """Prepare one configured dataset. Returns (DatasetDict, info dict)."""
    name = dataset_config["name"]

    seed = global_config["project"]["data_seed"]
    sampling = global_config["sampling"]
    preprocessing = global_config["preprocessing"]

    tok_cfg = {
        "max_length": global_config["model"]["max_length"],
        "min_chunk_tokens": preprocessing["min_chunk_tokens"],
        "chunk_long_documents": preprocessing["chunk_long_documents"],
    }

    train_budget = sampling["train_tokens_per_dataset"]
    validation_budget = sampling["validation_tokens_per_dataset"]
    buffer_size = sampling["shuffle_buffer_size"]
    remove_duplicates = preprocessing["remove_duplicates"]

    mode = resolve_validation_mode(dataset_config, global_config)

    print(f"\n{'=' * 60}\nPreparing dataset: {name}  (validation: {mode})\n{'=' * 60}")

    train_stats = Counter()
    validation_stats = Counter()

    train_dataset = open_split(
        dataset_config, dataset_config["train_split"], seed, buffer_size
    )
    train_docs = clean_documents(
        train_dataset, dataset_config, preprocessing, seed, train_stats
    )

    if mode == "official":
        train_rows, train_tokens = collect_split(
            train_docs, name, tokenizer, tok_cfg, train_budget,
            remove_duplicates, global_train_hashes, global_validation_hashes,
            train_stats,
        )

        validation_dataset = open_split(
            dataset_config, dataset_config["validation_split"], seed, buffer_size
        )
        validation_docs = clean_documents(
            validation_dataset, dataset_config, preprocessing, seed,
            validation_stats,
        )
        validation_rows, validation_tokens = collect_split(
            validation_docs, name, tokenizer, tok_cfg, validation_budget,
            remove_duplicates, global_validation_hashes, global_train_hashes,
            validation_stats,
        )
    else:
        (train_rows, validation_rows,
         train_tokens, validation_tokens) = collect_carved_splits(
            train_docs, name, tokenizer, tok_cfg, train_budget,
            validation_budget, remove_duplicates,
            global_config["validation"]["carve_fraction"],
            global_train_hashes, global_validation_hashes, train_stats,
        )

    if not train_rows:
        raise ValueError(f"No training examples collected for {name}.")
    if not validation_rows:
        raise ValueError(f"No validation examples collected for {name}.")

    prepared = DatasetDict({
        "train": Dataset.from_list(train_rows),
        "validation": Dataset.from_list(validation_rows),
    })

    print(f"Training chunks:     {len(train_rows):,}  ({train_tokens:,} tokens)")
    print(f"Validation chunks:   {len(validation_rows):,}  ({validation_tokens:,} tokens)")
    if train_tokens < train_budget * 0.9:
        print(f"WARNING: {name} reached only {train_tokens:,} of {train_budget:,} train tokens.")

    # In carve mode both splits share one stats counter (train_stats).
    info = {
        "name": name,
        "hf_id": dataset_config["hf_id"],
        "config": dataset_config.get("config"),
        "license_status": dataset_config.get("license_status"),
        "validation_mode": mode,
        "train_tokens": train_tokens,
        "validation_tokens": validation_tokens,
        "train_chunks": len(train_rows),
        "validation_chunks": len(validation_rows),
        "train_stats": dict(train_stats),
        "validation_stats": dict(validation_stats),
    }
    return prepared, info


# =========================================================
# 9. LOAD THE MIXED CORPUS (used by train.py)
# =========================================================

def load_mixed_dataset(processed_dir, split, seed):
    """Load all prepared datasets, concatenate them and shuffle."""
    processed_dir = Path(processed_dir)
    with open(processed_dir / "dataset_manifest.json", encoding="utf-8") as file:
        manifest = json.load(file)

    parts = [
        load_from_disk(str(processed_dir / item["name"]))[split]
        for item in manifest["datasets"]
    ]
    return concatenate_datasets(parts).shuffle(seed=seed)


def limit_length(dataset, max_length, min_tokens=8):
    """
    Re-split prepared chunks into pieces of at most `max_length` tokens.

    Used for the sequence-length comparison: the same tokens are kept, so
    runs differ only in context length. Pieces shorter than `min_tokens`
    are dropped. Lengths above the prepared chunk size have no effect.
    """
    if max_length < min_tokens:
        raise ValueError(f"max_length must be at least {min_tokens}.")

    rows = []
    for example in dataset:
        ids = example["input_ids"]
        for start in range(0, len(ids), max_length):
            piece = ids[start:start + max_length]
            if len(piece) < min_tokens:
                continue
            rows.append({
                "input_ids": piece,
                "attention_mask": [1] * len(piece),
                "n_tokens": len(piece),
                "source": example["source"],
            })

    if not rows:
        raise ValueError("No examples left after limiting sequence length.")
    return Dataset.from_list(rows)


# =========================================================
# 10. MAIN
# =========================================================

def library_versions():
    import datasets
    import transformers
    return {
        "python": sys.version.split()[0],
        "datasets": datasets.__version__,
        "transformers": transformers.__version__,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Prepare datasets for SLM LoRA fine-tuning."
    )
    parser.add_argument("--config", default="configs/datasets.yaml")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace existing processed datasets.")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    config = load_config(args.config)

    max_length = config["model"]["max_length"]
    if max_length <= 0:
        raise ValueError("max_length must be greater than zero.")

    tokenizer_name = config["model"]["tokenizer_name"]
    print(f"Loading tokenizer: {tokenizer_name}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    tokenizer.model_max_length = int(1e9)  # we chunk ourselves; silence the length warning

    output_dir = Path(config["output"]["directory"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Check everything up front, so a late failure doesn't leave half the work.
    for dataset_config in config["datasets"]:
        resolve_validation_mode(dataset_config, config)
        target = output_dir / dataset_config["name"]
        if target.exists():
            if not args.overwrite:
                raise FileExistsError(
                    f"{target} already exists. Use --overwrite to replace it."
                )
            shutil.rmtree(target)

    global_train_hashes = set()
    global_validation_hashes = set()

    manifest = {
        "data_seed": config["project"]["data_seed"],
        "tokenizer": tokenizer_name,
        "max_length": max_length,
        "chunk_long_documents": config["preprocessing"]["chunk_long_documents"],
        "min_chunk_tokens": config["preprocessing"]["min_chunk_tokens"],
        "config_file": args.config,
        "config_sha256": file_sha256(args.config),
        "versions": library_versions(),
        "datasets": [],
    }

    for dataset_config in config["datasets"]:
        prepared, info = prepare_dataset(
            dataset_config, config, tokenizer,
            global_train_hashes, global_validation_hashes,
        )
        path = output_dir / dataset_config["name"]
        prepared.save_to_disk(str(path))
        info["output_path"] = str(path)
        manifest["datasets"].append(info)

    if config["output"]["save_dataset_manifest"]:
        manifest_path = output_dir / "dataset_manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as file:
            json.dump(manifest, file, indent=4)
        print(f"\nManifest saved: {manifest_path}")

    if config["output"]["save_token_counts"]:
        counts = {
            item["name"]: {
                "train_tokens": item["train_tokens"],
                "validation_tokens": item["validation_tokens"],
            }
            for item in manifest["datasets"]
        }
        counts_path = output_dir / "token_counts.json"
        with open(counts_path, "w", encoding="utf-8") as file:
            json.dump(counts, file, indent=4)
        print(f"Token counts saved: {counts_path}")

    print("\n" + "=" * 60 + "\nDATA PREPARATION COMPLETE\n" + "=" * 60)


if __name__ == "__main__":
    main()
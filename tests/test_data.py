
from collections import Counter

from slm.data import (
    normalize_text,
    get_text_hash,
    belongs_to_validation,
    clean_documents,
    tokenize_text,
    add_document_chunks,
    collect_split,
    shuffle_dataset,
)


class FakeTokenizer:
    """A lightweight tokenizer for testing without downloading a model."""

    eos_token_id = 99

    def encode(self, text, add_special_tokens=False):
        return [int(token) for token in text.split()]


def test_normalize_text():
    text = "  Hello    world \n  from Python  "

    result = normalize_text(text)

    assert result == "Hello world from Python"


def test_get_text_hash_is_deterministic():
    first_hash = get_text_hash("Hello   world", seed=42)
    second_hash = get_text_hash("Hello world", seed=42)

    assert first_hash == second_hash


def test_get_text_hash_changes_with_seed():
    first_hash = get_text_hash("Hello world", seed=42)
    second_hash = get_text_hash("Hello world", seed=100)

    assert first_hash != second_hash


def test_belongs_to_validation_boundaries():
    text_hash = get_text_hash("Some document", seed=42)

    assert belongs_to_validation(text_hash, 0.0) is False
    assert belongs_to_validation(text_hash, 1.0) is True


def test_clean_documents_filters_invalid_rows():
    dataset = [
        {"text": "This is a valid document."},
        {"text": None},
        {"text": ""},
        {"text": "Hi"},
        {"text": "Title: unwanted heading"},
    ]

    dataset_config = {
        "text_field": "text",
        "skip_if_startswith": ["Title:"],
    }

    preprocessing = {
        "remove_empty": True,
        "min_chars": 5,
    }

    stats = Counter()

    documents = list(
        clean_documents(
            dataset,
            dataset_config,
            preprocessing,
            seed=42,
            stats=stats,
        )
    )

    assert len(documents) == 1
    assert documents[0][0] == "This is a valid document."

    assert stats["rows_seen"] == 5
    assert stats["skipped_not_text"] == 1
    assert stats["skipped_empty"] == 1
    assert stats["skipped_too_short"] == 1
    assert stats["skipped_prefix"] == 1


def test_tokenize_text_chunks_long_documents():
    tokenizer = FakeTokenizer()

    tok_cfg = {
        "max_length": 2,
        "min_chunk_tokens": 2,
        "chunk_long_documents": True,
    }

    chunks, total_tokens = tokenize_text(
        text="1 2 3 4 5",
        tokenizer=tokenizer,
        tok_cfg=tok_cfg,
        max_chars=100,
    )

    assert chunks == [
        [1, 2],
        [3, 4],
        [5, 99],
    ]

    # The count excludes the EOS token added by the function.
    assert total_tokens == 5


def test_add_document_chunks_respects_token_budget():
    tokenizer = FakeTokenizer()

    tok_cfg = {
        "max_length": 2,
        "min_chunk_tokens": 2,
        "chunk_long_documents": True,
    }

    output_rows = []
    stats = Counter()

    added = add_document_chunks(
        text="1 2 3 4 5",
        source="test_dataset",
        tokenizer=tokenizer,
        tok_cfg=tok_cfg,
        remaining_tokens=3,
        output_rows=output_rows,
        stats=stats,
    )

    assert added == 2
    assert sum(row["n_tokens"] for row in output_rows) == 2
    assert len(output_rows) == 1
    assert output_rows[0]["source"] == "test_dataset"
    assert output_rows[0]["input_ids"] == [1, 2]
    assert stats["docs_used"] == 1


def test_collect_split_removes_duplicates_and_respects_budget():
    tokenizer = FakeTokenizer()

    tok_cfg = {
        "max_length": 2,
        "min_chunk_tokens": 2,
        "chunk_long_documents": True,
    }

    first_hash = get_text_hash("1 2 3", seed=42)
    second_hash = get_text_hash("4 5 6", seed=42)

    documents = [
        ("1 2 3", first_hash),
        ("1 2 3", first_hash),
        ("4 5 6", second_hash),
    ]

    seen_hashes = set()
    forbidden_hashes = set()
    stats = Counter()

    rows, used_tokens = collect_split(
        documents=documents,
        source="test_dataset",
        tokenizer=tokenizer,
        tok_cfg=tok_cfg,
        token_budget=6,
        remove_duplicates=True,
        seen_hashes=seen_hashes,
        forbidden_hashes=forbidden_hashes,
        stats=stats,
    )

    assert used_tokens == 6
    assert sum(row["n_tokens"] for row in rows) == 6
    assert len(rows) == 3
    assert len(seen_hashes) == 2
    assert stats["skipped_duplicate"] == 1


def test_shuffle_dataset_uses_streaming_buffer():
    class FakeDataset:
        def __init__(self):
            self.arguments = None

        def shuffle(self, **kwargs):
            self.arguments = kwargs
            return self

    dataset = FakeDataset()

    result = shuffle_dataset(
        dataset=dataset,
        streaming=True,
        seed=42,
        buffer_size=100,
    )

    assert result is dataset
    assert dataset.arguments == {
        "seed": 42,
        "buffer_size": 100,
    }


def test_shuffle_dataset_regular_mode():
    class FakeDataset:
        def __init__(self):
            self.arguments = None

        def shuffle(self, **kwargs):
            self.arguments = kwargs
            return self

    dataset = FakeDataset()

    result = shuffle_dataset(
        dataset=dataset,
        streaming=False,
        seed=42,
        buffer_size=100,
    )

    assert result is dataset
    assert dataset.arguments == {"seed": 42}

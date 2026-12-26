
"""
Data collator for causal language model training.

Responsibilities:
- Pad sequences in a batch to the same length.
- Create attention masks.
- Mask padding positions in labels with -100.
- Preserve genuine EOS tokens, even when EOS is also the padding token.

Compatible with Hugging Face causal language models.
"""

from dataclasses import dataclass
from typing import Any, Optional

import torch


@dataclass
class CausalLMCollator:
    """
    Dynamically pad tokenized examples for causal LM training.

    The tokenizer must have a padding token configured.

    Because Pythia uses EOS as its padding token, we use
    attention_mask to identify padding positions rather than
    comparing input_ids with the padding token ID.
    """

    tokenizer: Any
    pad_to_multiple_of: Optional[int] = None

    def __call__(self, features: list) -> dict:
        """
        Convert a list of examples into a padded PyTorch batch.

        Each example must contain:
            input_ids: List of token IDs
            attention_mask: List of 1s for real tokens

        Returns:
            input_ids:      (batch_size, sequence_length)
            attention_mask: (batch_size, sequence_length)
            labels:         (batch_size, sequence_length)
        """

        if not features:
            raise ValueError("Cannot create a batch from empty features.")

        if self.tokenizer.pad_token_id is None:
            raise ValueError("Tokenizer must have a pad_token_id.")

        # Keep only the fields required for model training.
        # Dataset metadata such as source and n_tokens is not passed
        # to the model.
        model_features = []

        for index, feature in enumerate(features):
            if "input_ids" not in feature:
                raise ValueError(
                    f"Example {index} is missing input_ids."
                )

            if "attention_mask" not in feature:
                raise ValueError(
                    f"Example {index} is missing attention_mask."
                )

            input_ids = feature["input_ids"]
            attention_mask = feature["attention_mask"]

            if len(input_ids) != len(attention_mask):
                raise ValueError(
                    f"Example {index}: input_ids and attention_mask "
                    "must have the same length."
                )

            if len(input_ids) == 0:
                raise ValueError(
                    f"Example {index} contains an empty sequence."
                )

            model_features.append({
                "input_ids": list(input_ids),
                "attention_mask": list(attention_mask),
            })

        # Dynamically pad shorter examples to the longest sequence.
        padded_batch = self.tokenizer.pad(
            model_features,
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )

        input_ids = padded_batch["input_ids"]
        attention_mask = padded_batch["attention_mask"]

        # Labels initially contain the same token IDs as inputs.
        labels = input_ids.clone()

        # Ignore padding positions when calculating the loss.
        # -100 is the default ignore_index for PyTorch cross-entropy.
        labels[attention_mask == 0] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

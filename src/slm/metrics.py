
"""
Evaluation metrics for causal language models.

Metrics:
- Perplexity
- Next-token accuracy
- Valid token count
- Token-weighted mean loss

Compatible with Hugging Face Trainer's evaluation workflow.
"""

import math
from typing import Any

import numpy as np
import torch


def perplexity_from_loss(loss: float) -> float:
    """
    Convert average cross-entropy loss into perplexity.

    Perplexity = exp(loss)

    Lower perplexity generally indicates better next-token predictions.
    """
    loss = float(loss)

    if not math.isfinite(loss) or loss < 0:
        raise ValueError("Loss must be a finite, non-negative number.")

    try:
        return math.exp(loss)
    except OverflowError:
        return float("inf")


def mean_loss_from_totals(
    total_loss: float,
    total_tokens: int,
) -> float:
    """
    Calculate token-weighted mean loss.

    total_loss should represent the sum of per-token losses,
    not the sum of batch-average losses.
    """
    if total_tokens <= 0:
        raise ValueError("total_tokens must be greater than zero.")

    if not math.isfinite(float(total_loss)):
        raise ValueError("total_loss must be finite.")

    return float(total_loss) / total_tokens


def preprocess_logits_for_metrics(
    logits: Any,
    labels: Any,
) -> torch.Tensor:
    """
    Convert model logits into predicted token IDs.

    Hugging Face Trainer can call this before storing evaluation
    predictions. This avoids retaining the full vocabulary logits.
    """
    if isinstance(logits, (tuple, list)):
        logits = logits[0]

    if not isinstance(logits, torch.Tensor):
        logits = torch.as_tensor(logits)

    if logits.ndim != 3:
        raise ValueError(
            "Expected logits with shape (batch, sequence, vocabulary)."
        )

    return torch.argmax(logits, dim=-1)


def compute_causal_lm_metrics(eval_pred: Any) -> dict:
    """
    Calculate next-token accuracy for a causal language model.

    Compatible with Hugging Face Trainer's compute_metrics argument.

    Predictions may contain:
    - Raw logits: (batch, sequence, vocabulary)
    - Predicted token IDs: (batch, sequence)

    Labels use -100 for positions that should be ignored.
    """
    predictions = eval_pred.predictions
    labels = eval_pred.label_ids

    # Some models return predictions inside a tuple.
    if isinstance(predictions, (tuple, list)):
        predictions = predictions[0]

    # Convert predictions and labels to NumPy arrays.
    predictions = np.asarray(predictions)
    labels = np.asarray(labels)

    # If raw logits were provided, convert them to token IDs.
    if predictions.ndim == 3:
        predictions = np.argmax(predictions, axis=-1)

    if predictions.ndim != 2 or labels.ndim != 2:
        raise ValueError(
            "Expected predictions and labels with shape "
            "(batch, sequence)."
        )

    if predictions.shape != labels.shape:
        raise ValueError(
            "Predictions and labels must have matching shapes."
        )

    # In causal language modeling, position t predicts token t+1.
    predictions = predictions[:, :-1]
    labels = labels[:, 1:]

    # Ignore padding and other masked positions.
    valid_mask = labels != -100
    valid_tokens = int(np.sum(valid_mask))

    if valid_tokens == 0:
        raise ValueError("No valid tokens available for evaluation.")

    correct_tokens = np.sum(
        (predictions == labels) & valid_mask
    )

    accuracy = float(correct_tokens / valid_tokens)

    return {
        "token_accuracy": accuracy,
        "valid_tokens": valid_tokens,
    }


LENGTH_BUCKETS = ((1, 64), (65, 128), (129, 256), (257, None))


def length_bucket(length: int) -> str:
    """Name of the sequence-length bucket (in tokens) for one example."""
    for low, high in LENGTH_BUCKETS:
        if high is None:
            return f"{low}_plus"
        if length <= high:
            return f"{low}_{high}"


def per_example_stats(logits: torch.Tensor, labels: torch.Tensor):
    """
    Return (summed loss, correct tokens, valid tokens), one value per row.

    Positions with label -100 are ignored. Summing these over a data set
    gives the same token-weighted loss as the model's own mean loss.
    """
    shift_logits = logits[:, :-1].float()
    shift_labels = labels[:, 1:]
    valid = shift_labels != -100

    loss = torch.nn.functional.cross_entropy(
        shift_logits.transpose(1, 2),
        shift_labels,
        ignore_index=-100,
        reduction="none",
    )
    correct = (shift_logits.argmax(dim=-1) == shift_labels) & valid

    return (
        loss.sum(dim=1).tolist(),
        correct.sum(dim=1).tolist(),
        valid.sum(dim=1).tolist(),
    )


def build_loss_metrics(eval_loss: float) -> dict:
    """
    Build evaluation metrics from the evaluation loss.

    Note: eval_loss should be the model's average cross-entropy loss.
    """
    eval_loss = float(eval_loss)

    if not math.isfinite(eval_loss) or eval_loss < 0:
        raise ValueError("eval_loss must be finite and non-negative.")

    return {
        "eval_loss": eval_loss,
        "perplexity": perplexity_from_loss(eval_loss),
    }

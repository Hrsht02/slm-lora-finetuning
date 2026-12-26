
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from slm.metrics import (
    perplexity_from_loss,
    mean_loss_from_totals,
    preprocess_logits_for_metrics,
    compute_causal_lm_metrics,
    build_loss_metrics,
)


def test_perplexity_from_loss():
    loss = 2.0

    result = perplexity_from_loss(loss)

    assert result == pytest.approx(math.exp(2.0))


def test_perplexity_zero_loss():
    assert perplexity_from_loss(0.0) == 1.0


def test_mean_loss_from_totals():
    result = mean_loss_from_totals(
        total_loss=20.0,
        total_tokens=10,
    )

    assert result == pytest.approx(2.0)


def test_mean_loss_with_no_tokens():
    with pytest.raises(ValueError):
        mean_loss_from_totals(
            total_loss=10.0,
            total_tokens=0,
        )


def test_preprocess_logits_for_metrics():
    logits = torch.tensor([
        [
            [0.1, 0.9, 0.0],
            [0.8, 0.1, 0.1],
        ]
    ])

    labels = torch.tensor([[1, 0]])

    predictions = preprocess_logits_for_metrics(logits, labels)

    assert torch.equal(
        predictions,
        torch.tensor([[1, 0]]),
    )


def test_compute_causal_lm_metrics():
    predictions = np.array([[10, 20, 30, 40]])
    labels = np.array([[999, 10, 20, 99]])

    eval_pred = SimpleNamespace(
        predictions=predictions,
        label_ids=labels,
    )

    result = compute_causal_lm_metrics(eval_pred)

    assert result["token_accuracy"] == pytest.approx(2 / 3)
    assert result["valid_tokens"] == 3


def test_compute_causal_lm_metrics_with_logits():
    logits = np.array([
        [
            [0.9, 0.1],
            [0.8, 0.2],
            [0.3, 0.7],
        ]
    ])

    labels = np.array([[999, 1, 0]])

    eval_pred = SimpleNamespace(
        predictions=logits,
        label_ids=labels,
    )

    result = compute_causal_lm_metrics(eval_pred)

    assert result["token_accuracy"] == pytest.approx(0.5)
    assert result["valid_tokens"] == 2


def test_build_loss_metrics():
    result = build_loss_metrics(2.0)

    assert result["eval_loss"] == 2.0
    assert result["perplexity"] == pytest.approx(math.exp(2.0))

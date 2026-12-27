"""
End-to-end tests of scripts/train.py on a tiny GPT-NeoX model and synthetic
data. No downloads and no GPU needed.
"""

import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from datasets import Dataset, DatasetDict
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    GPTNeoXConfig,
    GPTNeoXForCausalLM,
    PreTrainedTokenizerFast,
)

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "scripts" / "train.py"


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    work = tmp_path_factory.mktemp("train")

    vocab = {"<eos>": 0, "<unk>": 1, **{f"w{i}": i + 2 for i in range(98)}}
    core = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    core.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    PreTrainedTokenizerFast(
        tokenizer_object=core, eos_token="<eos>", unk_token="<unk>"
    ).save_pretrained(work / "model")
    GPTNeoXForCausalLM(GPTNeoXConfig(
        vocab_size=100, hidden_size=32, num_hidden_layers=2,
        num_attention_heads=4, intermediate_size=64,
        max_position_embeddings=128, eos_token_id=0, bos_token_id=0,
    )).save_pretrained(work / "model")

    rng = random.Random(0)

    def split(count):
        lengths = [rng.randint(8, 100) for _ in range(count)]
        return Dataset.from_list([{
            "input_ids": [rng.randint(2, 20) for _ in range(n)],
            "attention_mask": [1] * n,
            "n_tokens": n,
            "source": "a" if i % 2 else "b",
        } for i, n in enumerate(lengths)])

    DatasetDict({"train": split(24), "validation": split(8)}).save_to_disk(
        str(work / "data" / "toy")
    )
    (work / "data" / "dataset_manifest.json").write_text(
        json.dumps({"datasets": [{"name": "toy"}]})
    )

    def config(name):
        return yaml.safe_load((ROOT / "configs" / name).read_text())

    data_cfg = config("datasets.yaml")
    data_cfg["model"]["max_length"] = 128
    model_cfg = config("model_lora.yaml")
    model_cfg["model"]["name"] = str(work / "model")
    train_cfg = config("train.yaml")
    train_cfg["training"].update(
        processed_data_dir=str(work / "data"), gradient_accumulation_steps=2,
        learning_rate=0.01, logging_steps=1, eval_steps=2, save_steps=2,
        save_total_limit=10, pin_memory=False,
    )
    train_cfg["wandb"]["enabled"] = False

    for filename, content in (
        ("data.yaml", data_cfg),
        ("model.yaml", model_cfg),
        ("train.yaml", train_cfg),
    ):
        (work / filename).write_text(yaml.safe_dump(content))
    return work


def run(work, name, *extra):
    return subprocess.run(
        [sys.executable, str(TRAIN), "--data-config", "data.yaml",
         "--model-config", "model.yaml", "--train-config", "train.yaml",
         "--run-name", name, *extra],
        cwd=work, capture_output=True, text=True,
        env={**os.environ, "HF_HUB_OFFLINE": "1"},
    )


def summary(work, name):
    path = work / "outputs" / "runs" / name / "logs" / "training_summary.json"
    return json.loads(path.read_text())


def test_full_run_records_everything(workspace):
    result = run(workspace, "full")
    assert result.returncode == 0, result.stderr

    data = summary(workspace, "full")
    assert data["global_step"] == 6
    assert data["delta_ppl"] > 0
    assert data["examples"] and data["checkpoint_ranking"][0]["rank"] == 1
    assert set(data["final_evaluation"]["perplexity_by_source"]) == {"a", "b"}
    assert data["final_evaluation"]["perplexity_by_length"]

    run_dir = workspace / "outputs" / "runs" / "full"
    assert (run_dir / "best_adapter" / "adapter_config.json").exists()
    logged = (run_dir / "logs" / "metrics.jsonl").read_text()
    for key in ("val/delta_ppl", "base/ppl", "train/grad_norm"):
        assert key in logged


def test_resume_matches_uninterrupted_run(workspace):
    checkpoint = workspace / "outputs/runs/full/checkpoints/checkpoint-2"
    result = run(workspace, "resumed", "--resume-from-checkpoint",
                 str(checkpoint))
    assert result.returncode == 0, result.stderr

    full = summary(workspace, "full")
    resumed = summary(workspace, "resumed")
    assert resumed["final_evaluation"]["eval_loss"] == pytest.approx(
        full["final_evaluation"]["eval_loss"], abs=1e-6
    )
    assert resumed["training_tokens"] == full["training_tokens"]


def test_overrides_change_the_run(workspace):
    result = run(
        workspace, "variant", "--set", "lora.r=4",
        "--set", "training.max_length=32",
        "--set", "training.per_device_train_batch_size=4",
        "--set", "training.learning_rate=1e-3",
    )
    assert result.returncode == 0, result.stderr

    data = summary(workspace, "variant")
    assert data["lora_config"]["r"] == 4
    assert data["training_config"]["learning_rate"] == 0.001
    assert set(data["final_evaluation"]["perplexity_by_length"]) == {"1_64"}


def test_unknown_override_is_rejected(workspace):
    result = run(workspace, "typo", "--set", "lora.rank=4")
    assert result.returncode != 0
    assert "Unknown config key" in result.stderr


def test_changed_sequence_length_cannot_resume(workspace):
    checkpoint = workspace / "outputs/runs/full/checkpoints/checkpoint-2"
    result = run(workspace, "bad", "--set", "training.max_length=32",
                 "--resume-from-checkpoint", str(checkpoint))
    assert result.returncode != 0
    assert "Cannot resume" in result.stderr


def test_wandb_offline_run(workspace):
    result = run(workspace, "tracked", "--set", "wandb.enabled=true",
                 "--set", "wandb.mode=offline")
    assert result.returncode == 0, result.stderr
    assert "W&B run initialized" in result.stdout
    assert "Could not" not in result.stdout


REQUIRED = """step epoch
train/token_loss train/sequence_loss train/ppl train/bpt train/lr
train/grad_norm train/weight_decay train/throughput_tokens_per_sec
train/samples_per_sec train/step_time train/ema_token_loss train/optimizer
train/precision train/lora_rank train/grad_accum_steps train/seed
train/checkpoint train/checkpoint_epoch train/checkpoint_step
val/token_loss val/sequence_loss val/ppl val/bpt val/ppl_by_length_bucket
val/n_tokens val/n_sequences val/delta_ppl""".split()


def test_every_required_metric_is_logged(workspace):
    path = workspace / "outputs/runs/full/logs/metrics.jsonl"
    logged = set()
    for line in path.read_text().splitlines():
        logged.update(json.loads(line))
    assert not set(REQUIRED) - logged

    # The two required tables are sent to W&B under these names.
    source = TRAIN.read_text()
    assert "names.VAL_EXAMPLES" in source
    assert "names.VAL_RANKINGS" in source

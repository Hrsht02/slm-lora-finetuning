# SLM LoRA Fine-Tuning, Evaluation & Performance Analysis

LoRA fine-tuning of `EleutherAI/pythia-410m` with Hugging Face PEFT on a mix of 10 text datasets, run on a Colab Tesla T4.

## Results

Full validation set, 832 optimizer steps, fp16, seed 42.

| Model | Trainable parameters | Perplexity | Token accuracy |
|---|---|---|---|
| Base | - | 19.72 | 41.96% |
| LoRA rank 8, lr 2e-4 | 786,432 (0.19%) | 16.82 | 43.96% |
| **LoRA rank 16, lr 5e-4** | 1,572,864 (0.39%) | **16.50** | 44.13% |

- Comparisons of rank, learning rate, precision, batch size and sequence length: [results/README.md](results/README.md)
- Generation latency, speed, throughput and memory: [results/inference/README.md](results/inference/README.md)
- W&B project: https://forge.coreweave.com/wandb/hrsht002-indian-institute-of-technology-patna/slm-lora-finetuning
- Method, findings and failed configurations: [documentation.md](documentation.md)

## Setup

```bash
git clone https://github.com/Hrsht02/slm-lora-finetuning.git
cd slm-lora-finetuning
pip install -r requirements.txt
```

A GPU is recommended. Log in to W&B with `wandb login`, or add `--set wandb.enabled=false`.

## Reproduce

```bash
# 1. Prepare the data (needed once)
python src/slm/data.py --config configs/datasets.yaml

# 2. Smoke test
python scripts/train.py --run-name smoke --max-train-batches 16 --max-eval-batches 2

# 3. Full runs
python scripts/train.py --run-name baseline
python scripts/train.py --run-name rank16_lr5e4 --set lora.r=16 --set training.learning_rate=5e-4

# 4. Generation benchmark
python scripts/benchmark_generation.py --adapter rank16=outputs/runs/rank16_lr5e4/adapter

# 5. Tests (CPU, no downloads)
python -m pytest -q
```

Any existing setting can be changed with `--set key=value`. Each named run saves to `outputs/runs/NAME/`.

Resume an interrupted run:

```bash
python scripts/train.py --run-name baseline --resume-from-checkpoint outputs/runs/baseline/checkpoints/checkpoint-400
```

## Datasets

WikiText, OpenWebText, TinyStories, AG News, CNN/DailyMail, XSum, Yelp Reviews, Amazon Polarity, SQuAD and DialogSum. Sources, splits and preprocessing settings are in [configs/datasets.yaml](configs/datasets.yaml). The budget is 200,000 training and 20,000 validation tokens per dataset, with a maximum length of 512.

Licences differ by dataset, and some restrict commercial use (see `license_status` in the config).

## Repository layout

```text
configs/   dataset, model, training, evaluation and sweep settings
src/slm/   data, model, collator, metrics, logging and helpers
scripts/   train, evaluate, inference, benchmarks and data checks
tests/     unit and end-to-end tests
results/   logs, summaries and benchmark results
report/    LaTeX report
```

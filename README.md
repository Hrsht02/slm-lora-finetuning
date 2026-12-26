
# SLM LoRA Fine-Tuning, Evaluation & Performance Analysis

A reproducible pipeline for fine-tuning small autoregressive language models using **LoRA (Low-Rank Adaptation)** and **Hugging Face PEFT**.

The project covers dataset preparation, parameter-efficient fine-tuning, evaluation, and performance measurement. Training and evaluation settings are managed through YAML configuration files.

## Key Features

- **Parameter-efficient fine-tuning:** Train LoRA adapter parameters instead of updating the entire base model.
- **Causal language modeling:** Fine-tune autoregressive language models for next-token prediction.
- **Mixed-domain training data:** Prepare a corpus from multiple Hugging Face datasets.
- **Reproducible preprocessing:** Deterministic shuffling, duplicate filtering, train-validation leakage checks, and token budgets.
- **Configurable training:** Control learning rate, batch size, gradient accumulation, precision, and other settings through YAML.
- **Evaluation:** Measure loss, perplexity, next-token accuracy, token throughput, and memory usage.
- **Optional experiment tracking:** Supports optional Weights & Biases logging.
- **Hardware flexibility:** Automatically selects CUDA when available and falls back to CPU.

## Project Structure

```text
slm-lora-finetuning/
│
├── configs/
│   ├── datasets.yaml          # Dataset sources and preprocessing settings
│   ├── model_lora.yaml        # Base model and LoRA configuration
│   ├── train.yaml             # Training and logging settings
│   ├── eval.yaml              # Evaluation settings
│   └── sweep.yaml             # Hyperparameter search space
│
├── scripts/
│   ├── train.py               # LoRA fine-tuning
│   ├── evaluate.py            # Model evaluation
│   ├── verify_datasets.py     # Dataset availability checks
│   └── verify_processed_data.py
│
├── src/
│   └── slm/
│       ├── data.py            # Dataset preparation and loading
│       ├── modeling.py        # Model and LoRA utilities
│       ├── collator.py        # Dynamic batch padding
│       ├── metrics.py         # Evaluation metrics
│       ├── logging_utils.py   # Optional W&B integration
│       └── utils.py           # Shared utilities
│
├── tests/
├── report/
├── requirements.txt
├── documentation.md
└── README.md
```

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/Hrsht02/slm-lora-finetuning.git
cd slm-lora-finetuning
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Linux / macOS**
```bash
source .venv/bin/activate
```

**Windows**
```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Dataset Preparation

The data pipeline uses datasets from the Hugging Face Hub.

The current configuration includes:

| Dataset | Purpose |
|---|---|
| WikiText | General language modeling |
| OpenWebText | Web-based text |
| TinyStories | Short-form storytelling |
| AG News | News articles |
| CNN/DailyMail | News articles |
| XSum | News documents |
| Yelp Reviews | Review text |
| Amazon Polarity | Product reviews |
| SQuAD | Reading comprehension passages |
| DialogSum | Conversational text |

Dataset availability, access requirements, and usage terms may vary. Check each dataset's Hugging Face dataset card before use or redistribution.

### Prepare the datasets

Run:

```bash
python src/slm/data.py --config configs/datasets.yaml
```

To replace existing prepared datasets:

```bash
python src/slm/data.py --config configs/datasets.yaml --overwrite
```

The pipeline:

1. Loads the configured datasets.
2. Cleans text and filters invalid or short examples.
3. Removes exact duplicate documents.
4. Uses official validation splits where configured.
5. Creates deterministic validation splits for datasets without an official validation split.
6. Tokenizes documents and splits long documents into chunks.
7. Applies per-dataset train and validation token budgets.
8. Checks for train-validation text leakage.
9. Saves the prepared datasets and metadata.

Prepared data is stored in:

```text
data/processed/
```

The pipeline also saves a dataset manifest and token-count information.

**Important:** Dataset preparation must be completed before training. The training script reads the prepared datasets; it does not automatically download and preprocess the full corpus.

## Model and LoRA Configuration

The base model and adapter settings are defined in:

```text
configs/model_lora.yaml
```

The configuration supports:

- Base model selection
- LoRA rank (`r`)
- LoRA scaling (`alpha`)
- Dropout
- Target modules
- Bias configuration

The default model configuration uses:

```yaml
model:
  name: "EleutherAI/pythia-410m"

lora:
  r: 8
  alpha: null
  dropout: 0.05
  bias: "none"
  target_modules: ["query_key_value"]
```

When `alpha` is not specified, the implementation derives it from the LoRA rank.

## Training

Training settings are managed through:

```text
configs/train.yaml
```

The training pipeline supports:

- Gradient accumulation
- Gradient clipping
- Learning-rate scheduling
- Warmup
- Weight decay
- Automatic precision selection
- Gradient checkpointing
- Periodic validation
- Adapter checkpoint saving
- Optional Weights & Biases logging

### Run training

```bash
python scripts/train.py
```

### Override the base model

For a smaller model or a quick experiment:

```bash
python scripts/train.py --model-name EleutherAI/pythia-70m
```

### Run a small smoke test

```bash
python scripts/train.py \
    --model-name EleutherAI/pythia-70m \
    --max-train-batches 2 \
    --max-eval-batches 1
```

The smoke-test options limit the number of batches. They are useful for checking the pipeline, but they are **not a substitute for a full training run**.

### Training outputs

The default configuration saves:

```text
outputs/
├── adapter/
├── checkpoints/
└── logs/
    └── training_summary.json
```

The adapter directory contains the trained LoRA adapter. The training summary records the run's final metrics and configuration information.

## Evaluation

Evaluation settings are defined in:

```text
configs/eval.yaml
```

Run:

```bash
python scripts/evaluate.py
```

The evaluation script supports command-line overrides, including:

```bash
python scripts/evaluate.py \
    --model-name EleutherAI/pythia-70m \
    --adapter-path outputs/adapter \
    --split validation
```

To run a small evaluation smoke test:

```bash
python scripts/evaluate.py \
    --model-name EleutherAI/pythia-70m \
    --adapter-path outputs/adapter \
    --max-batches 1
```

### Evaluation metrics

| Metric | Description |
|---|---|
| Evaluation loss | Average causal language modeling loss |
| Perplexity | Exponential of the evaluation loss |
| Token accuracy | Fraction of valid next-token predictions that are correct |
| Valid tokens | Number of non-masked target tokens evaluated |
| Tokens per second | Evaluation throughput |
| Peak GPU memory | Maximum GPU memory recorded during evaluation |

Evaluation results are saved by default to:

```text
outputs/logs/evaluation_metrics.json
```

## Hyperparameter Search Configuration

The search space is defined in:

```text
configs/sweep.yaml
```

It specifies candidate values for:

- Learning rate
- Weight decay
- LoRA rank
- LoRA dropout
- Warmup ratio

This file currently **defines the search space only**. Automated W&B sweep execution and application of sampled values to training are not yet integrated into the training script.

## Hardware and Precision

The code automatically selects the available device:

- CUDA GPU when available
- CPU when CUDA is unavailable

Precision can be configured as:

- `auto`
- `fp32`
- `fp16`
- `bf16`

Automatic precision selection uses hardware support where available. CPU execution is supported, although training can be considerably slower than on a GPU.

## Reproducibility

The project uses configurable random seeds for training and data preparation.

Reproducibility-related settings include:

- Training seed
- Data seed
- Deterministic validation splitting
- Dataset token budgets
- Dataset preprocessing configuration
- Saved dataset manifest
- YAML-based experiment settings

For comparable experiments, keep the model, dataset, preprocessing, and training configurations consistent.

## Current Limitations

- CPU training is supported but may be slow for larger models.
- A smoke test validates pipeline execution, not final model quality.
- Full-corpus training and evaluation results depend on the available hardware and dataset budgets.
- Automated hyperparameter sweep execution is not yet connected to `sweep.yaml`.
- Dataset licensing and redistribution conditions must be checked individually.

## Future Improvements

- Integrate automated W&B hyperparameter sweeps.
- Add systematic base-model versus LoRA-adapter comparisons.
- Expand benchmark coverage across model sizes and precision settings.
- Add more detailed per-dataset evaluation reports.
- Improve experiment visualization and reporting.

## License

Add a repository license before redistributing this project. Individual datasets may have separate licensing and usage restrictions.

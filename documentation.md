
# Technical Documentation
## SLM LoRA Fine-Tuning, Evaluation & Performance Analysis

## 1. Project Overview

This project implements a parameter-efficient fine-tuning pipeline for small autoregressive language models using Low-Rank Adaptation (LoRA) and Hugging Face PEFT.

The pipeline consists of five main stages:

1. Dataset preparation and preprocessing.
2. Base model and tokenizer loading.
3. LoRA adapter configuration and attachment.
4. Model fine-tuning and checkpoint saving.
5. Evaluation and performance measurement.

The implementation uses PyTorch, Hugging Face Transformers, Hugging Face Datasets, and PEFT.

The default base model is `EleutherAI/pythia-410m`. A smaller `EleutherAI/pythia-70m` model can be selected for quick experiments.

---

## 2. Repository Architecture

### Configuration files

| File | Responsibility |
|---|---|
| `configs/datasets.yaml` | Dataset sources, token budgets, preprocessing, and splitting |
| `configs/model_lora.yaml` | Base model and LoRA parameters |
| `configs/train.yaml` | Training hyperparameters and output paths |
| `configs/eval.yaml` | Evaluation settings |
| `configs/sweep.yaml` | Candidate hyperparameter search space |

### Source modules

| File | Responsibility |
|---|---|
| `src/slm/data.py` | Dataset preparation, tokenization, chunking, and loading |
| `src/slm/modeling.py` | Tokenizer, base model, and LoRA adapter loading |
| `src/slm/collator.py` | Batch padding and label masking |
| `src/slm/metrics.py` | Perplexity, loss, and next-token accuracy |
| `src/slm/utils.py` | Device selection, precision, seeding, and utilities |
| `src/slm/logging_utils.py` | Optional Weights & Biases logging |

### Execution scripts

| Script | Responsibility |
|---|---|
| `scripts/verify_datasets.py` | Check configured dataset availability |
| `scripts/verify_processed_data.py` | Inspect prepared datasets |
| `scripts/train.py` | Fine-tune the model |
| `scripts/evaluate.py` | Evaluate a saved adapter |

---

## 3. Dataset Preparation

The dataset preparation pipeline is implemented in:

```text
src/slm/data.py
```

It reads its configuration from:

```text
configs/datasets.yaml
```

### 3.1 Dataset sources

The configured corpus combines 10 datasets:

- WikiText
- OpenWebText
- TinyStories
- AG News
- CNN/DailyMail
- XSum
- Yelp Reviews
- Amazon Polarity
- SQuAD
- DialogSum

These sources provide different types of text, including general language, stories, news, reviews, passages, and conversations.

The purpose of mixing sources is to expose the model to multiple text domains during language-model fine-tuning.

Dataset licensing and usage restrictions must be checked individually. A dataset being publicly accessible does not automatically mean its underlying text can be redistributed.

### 3.2 Text cleaning

The preprocessing pipeline:

1. Reads the configured text field.
2. Skips rows whose text is not a string.
3. Removes leading and trailing whitespace.
4. Removes empty documents.
5. Skips documents shorter than the configured minimum character count.
6. Optionally skips documents beginning with configured prefixes.
7. Computes a SHA-256 hash of normalized text for duplicate and leakage checks.

The default minimum document length is 20 characters.

Whitespace normalization is used for hashing. It does not rewrite the original text supplied to the tokenizer.

### 3.3 Duplicate removal

Exact duplicate detection uses a deterministic text hash.

Conceptually:

```python
normalized_text = " ".join(text.split())
text_hash = sha256(seed + normalized_text)
```

The hash is used to identify repeated documents.

Duplicate tracking is maintained across the configured datasets, rather than only within an individual dataset.

The `remove_duplicates` setting controls whether duplicates within the same split are skipped. Train-validation leakage checks are enforced separately.

### 3.4 Train-validation splitting

The pipeline supports two validation strategies.

**Official validation split**

If a dataset provides a configured validation split, the pipeline can use it directly.

**Deterministic carved split**

If no official validation split is available, the pipeline assigns documents to train or validation using a hash-based decision.

The process:

1. Hash the normalized document text using the configured data seed.
2. Convert part of the hash into a numeric bucket.
3. Compare the bucket against the configured validation fraction.
4. Assign the document to the corresponding split.

The default carved validation fraction is 10%.

Because assignment depends on the document hash and seed rather than its row position, the same document receives the same assignment when the inputs and configuration remain unchanged.

A separate set of hashes is maintained for train and validation. This prevents the same text from appearing in both splits, including across different dataset sources.

### 3.5 Tokenization

The tokenizer is loaded from the configured model name.

The default tokenizer is:

```text
EleutherAI/pythia-410m
```

Documents are tokenized without automatically adding special tokens. The preprocessing pipeline handles the end-of-sequence token explicitly.

### 3.6 Long-document chunking

The maximum sequence length is configurable. The default is 512 tokens.

When chunking is enabled, a tokenized document is divided into consecutive chunks:

```text
Document tokens:
[t1, t2, t3, ..., t1200]

Maximum chunk length: 512

Chunk 1: tokens 1–512
Chunk 2: tokens 513–1024
Chunk 3: tokens 1025–1200
```

Chunks shorter than the configured minimum are discarded.

The default minimum chunk size is 8 tokens.

When a complete document is retained, an EOS token is appended if needed. A document cut because of the character safety limit is not incorrectly marked as complete.

The pipeline also tracks token budgets so that one dataset cannot contribute unlimited data.

### 3.7 Token budgets

The default configuration specifies:

| Setting | Default |
|---|---:|
| Training tokens per dataset | 200,000 |
| Validation tokens per dataset | 20,000 |
| Maximum sequence length | 512 |
| Minimum chunk length | 8 |

These are upper budgets, not guarantees that every dataset will supply exactly that many tokens.

### 3.8 Prepared dataset format

Each prepared example contains:

```python
{
    "input_ids": [...],
    "attention_mask": [...],
    "n_tokens": 512,
    "source": "wikitext"
}
```

The fields have the following meanings:

- `input_ids`: Token IDs produced by the tokenizer.
- `attention_mask`: Indicates which positions contain real tokens.
- `n_tokens`: Number of tokens in the stored example.
- `source`: Dataset name used to identify the example's origin.

Each dataset is saved to disk. A manifest records dataset metadata, token counts, preprocessing information, and software versions.

The final prepared directory is:

```text
data/processed/
```

### 3.9 Dataset preparation command

```bash
python src/slm/data.py --config configs/datasets.yaml
```

To replace previously prepared datasets:

```bash
python src/slm/data.py --config configs/datasets.yaml --overwrite
```

The `--overwrite` option deletes existing prepared dataset directories before recreating them. Use it only when replacement is intended.

---

## 4. Causal Language Modeling

The project fine-tunes an autoregressive language model.

An autoregressive model predicts the next token using the tokens that came before it.

For a sequence:

```text
The model learns language
```

The training objective is conceptually:

```text
Input:  The
Target: model

Input:  The model
Target: learns

Input:  The model learns
Target: language
```

The model produces a probability distribution over the vocabulary at each sequence position.

### 4.1 Causal language modeling loss

The training objective is cross-entropy loss:

\[
\mathcal{L}_{CE}
=
-\frac{1}{N}
\sum_{t=1}^{N}
\log P(x_t \mid x_{<t})
\]

Where:

- \(x_t\) is the target token.
- \(x_{<t}\) represents the preceding context.
- \(N\) is the number of valid target tokens.

The objective is to increase the probability assigned to the correct next token.

The model's causal attention mask prevents it from using future tokens to predict earlier tokens.

---

## 5. LoRA: Low-Rank Adaptation

### 5.1 Why LoRA?

Full fine-tuning updates all model parameters.

For a large language model, this can require substantial GPU memory and storage.

LoRA reduces the number of trainable parameters by freezing the original model weights and learning smaller low-rank matrices.

The original model remains available, while the learned adapter stores the task-specific parameter updates.

### 5.2 Mathematical formulation

Consider a pretrained weight matrix:

\[
W_0 \in \mathbb{R}^{d \times k}
\]

Instead of directly updating \(W_0\), LoRA represents the weight update as:

\[
\Delta W = BA
\]

Where:

\[
A \in \mathbb{R}^{r \times k}
\]

\[
B \in \mathbb{R}^{d \times r}
\]

The adapted weight becomes:

\[
W = W_0 + \frac{\alpha}{r}BA
\]

Where:

- \(W_0\): Frozen pretrained weight matrix.
- \(A\) and \(B\): Trainable low-rank matrices.
- \(r\): LoRA rank.
- \(\alpha\): LoRA scaling parameter.

When \(r\) is much smaller than the original matrix dimensions, the number of trainable parameters is substantially reduced.

### 5.3 LoRA configuration

The default configuration is:

```yaml
lora:
  r: 8
  alpha: null
  dropout: 0.05
  bias: "none"
  target_modules: ["query_key_value"]
```

If `alpha` is not specified, the implementation uses:

\[
\alpha = 2r
\]

Therefore:

\[
\frac{\alpha}{r} = 2
\]

This keeps the scaling factor constant when comparing different LoRA ranks.

The target module `query_key_value` corresponds to the combined attention projection used by the configured Pythia GPT-NeoX architecture.

### 5.4 Parameter efficiency

The implementation reports:

- Total model parameters.
- Trainable parameters.
- Percentage of trainable parameters.

For example, a training run with Pythia-70M reported:

```text
Trainable parameters: 98,304
Total parameters:     70,524,928
Trainable percentage: 0.1394%
```

Only the trainable adapter parameters are optimized. The pretrained base model weights remain frozen.

### 5.5 Attaching the adapter

The implementation uses:

```python
get_peft_model(model, lora_config)
```

from Hugging Face PEFT.

The adapter is configured for causal language modeling using:

```python
TaskType.CAUSAL_LM
```

---

## 6. Batch Construction and Padding

The data collator is implemented in:

```text
src/slm/collator.py
```

Different examples may have different sequence lengths. A batch requires tensors with consistent dimensions.

The collator dynamically pads shorter examples to the length of the longest example in that batch.

### 6.1 Input IDs

The padded token IDs form a tensor:

\[
\text{input\_ids}
\in
\mathbb{N}^{B \times L}
\]

Where:

- \(B\) is the batch size.
- \(L\) is the padded sequence length.

### 6.2 Attention mask

The attention mask identifies real tokens and padding positions.

Example:

```text
Input IDs:
[10, 20, 30, 40]
[50, 60,  1,  1]

Attention mask:
[1, 1, 1, 1]
[1, 1, 0, 0]
```

A value of 1 indicates a real token. A value of 0 indicates padding.

### 6.3 Label masking

Labels are initially copied from `input_ids`.

Padding positions are replaced with `-100`:

```python
labels = input_ids.clone()
labels[attention_mask == 0] = -100
```

PyTorch cross-entropy ignores targets with an `ignore_index` of `-100`.

This ensures padding tokens do not contribute to the loss.

**Important implementation detail:** Pythia does not provide a separate padding token by default. The tokenizer therefore reuses EOS as its padding token.

Because the EOS token and padding token share an ID, padding cannot safely be identified by comparing token IDs. The collator uses the attention mask instead. This preserves genuine EOS tokens in the loss calculation.

---

## 7. Training Pipeline

The main training script is:

```text
scripts/train.py
```

Training settings are read from:

```text
configs/train.yaml
configs/model_lora.yaml
configs/datasets.yaml
```

### 7.1 Training configuration

Important default settings:

| Parameter | Default |
|---|---:|
| Epochs | 1 |
| Train batch size | 2 |
| Evaluation batch size | 2 |
| Gradient accumulation | 8 |
| Learning rate | 0.0002 |
| Weight decay | 0.01 |
| Warmup ratio | 0.03 |
| Scheduler | Cosine |
| Maximum gradient norm | 1.0 |
| Gradient checkpointing | Enabled |
| Precision | Automatic |

The effective batch size is:

\[
B_{\text{effective}}
=
B_{\text{device}}
\times
G
\times
N
\]

Where:

- \(B_{\text{device}}\) is the per-device batch size.
- \(G\) is the gradient accumulation factor.
- \(N\) is the number of devices.

For one device with the default configuration:

\[
2 \times 8 \times 1 = 16
\]

This is the effective batch size when all configured accumulation steps are completed.

### 7.2 Optimizer

The training configuration uses AdamW:

```yaml
optimizer: adamw_torch
```

AdamW adapts parameter updates using estimates of the first and second moments of gradients and applies decoupled weight decay.

The optimizer updates the trainable LoRA parameters rather than the frozen base-model weights.

### 7.3 Gradient accumulation

Gradient accumulation allows the model to process several smaller batches before performing an optimizer update.

Conceptually:

1. Process a mini-batch.
2. Calculate loss.
3. Backpropagate the scaled loss.
4. Repeat for the configured accumulation steps.
5. Clip gradients.
6. Update trainable parameters.

This increases the effective batch size without requiring the full batch to fit into memory at once.

### 7.4 Gradient clipping

The maximum gradient norm is configured as:

```yaml
max_grad_norm: 1.0
```

Gradient clipping limits the magnitude of gradients before the optimizer update.

This helps reduce unstable updates caused by unusually large gradients.

### 7.5 Learning-rate scheduling

The training configuration uses a cosine learning-rate schedule with warmup.

During warmup, the learning rate increases toward its configured maximum.

After warmup, it follows a cosine decay schedule.

This helps avoid applying the maximum learning rate immediately at the beginning of training.

### 7.6 Gradient checkpointing

Gradient checkpointing reduces memory usage by recomputing selected activations during the backward pass rather than retaining all of them.

The trade-off is additional computation time.

It is enabled through:

```yaml
gradient_checkpointing: true
```

The model's cache is disabled during training because caching and gradient checkpointing are not used together in this training setup.

### 7.7 Training precision

Precision is selected by the utility functions in:

```text
src/slm/utils.py
```

Supported settings:

| Setting | Meaning |
|---|---|
| `fp32` | 32-bit floating point |
| `fp16` | 16-bit floating point |
| `bf16` | Brain floating point 16 |
| `auto` | Select based on available hardware |

Automatic selection:

- Newer supported GPUs: BF16.
- Other CUDA GPUs: FP16.
- CPU: FP32.

Unsupported precision requests fall back to a supported option with a warning.

For training, the base model is loaded in FP32 and mixed precision is applied through autocast. This keeps trainable LoRA parameters in FP32 and avoids FP16 gradient-unscaling issues.

### 7.8 Training loop

The training workflow is:

1. Load configuration files.
2. Set random seeds.
3. Select the available device and precision.
4. Load the base model and tokenizer.
5. Attach LoRA adapters.
6. Check trainable parameter information and dtype.
7. Load prepared training and validation datasets.
8. Create DataLoaders and the collator.
9. Initialize the optimizer and learning-rate scheduler.
10. Run forward and backward passes.
11. Accumulate and clip gradients.
12. Update the optimizer and scheduler.
13. Run periodic validation.
14. Save periodic adapter checkpoints.
15. Run final validation.
16. Save the final adapter and training summary.

### 7.9 Training outputs

A run started with `--run-name NAME` saves to:

```text
outputs/runs/NAME/
├── adapter/
├── best_adapter/
├── checkpoints/
└── logs/
    ├── metrics.jsonl
    └── training_summary.json
```

Without `--run-name`, the same folders are created directly under `outputs/`.

The `outputs/` folder is created during training and is not stored in Git. Logs and summaries of the reported runs are in `results/`.

The training summary records information such as:

- Base model name.
- LoRA configuration.
- Device and precision.
- Training steps and tokens.
- Training loss.
- Final validation metrics.
- Parameter counts.
- Elapsed time.
- Peak GPU memory.
- Environment information.
- Evaluation history.

---

## 8. Evaluation

Evaluation is implemented in:

```text
scripts/evaluate.py
```

The script loads the base model and the saved LoRA adapter, then evaluates them on the configured prepared dataset split.

Evaluation settings are read from:

```text
configs/eval.yaml
```

Command-line arguments override YAML settings.

### 8.1 Evaluation procedure

1. Load evaluation and model configurations.
2. Verify that the adapter directory exists.
3. Select the device and precision.
4. Load the base model.
5. Load the saved adapter using PEFT.
6. Load the requested prepared dataset split.
7. Create evaluation batches.
8. Run inference without gradient computation.
9. Calculate loss and prediction metrics.
10. Record elapsed time and throughput.
11. Save results as JSON.

The model is placed in evaluation mode, and the evaluation loop uses `torch.no_grad()`.

No model parameters are updated during evaluation.

### 8.2 Causal shift

For causal language modeling, logits at position \(t\) predict the token at position \(t+1\).

Therefore, predictions and labels must be shifted:

```python
predicted_tokens = logits[:, :-1, :].argmax(dim=-1)
target_tokens = labels[:, 1:]
```

This prevents comparing a position's prediction with the token that was already provided at that same position.

### 8.3 Evaluation loss

The model returns an average causal language modeling loss for each batch.

The evaluation loop weights each batch loss by its number of valid target tokens:

\[
L_{\text{mean}}
=
\frac{\sum_i L_i N_i}
{\sum_i N_i}
\]

Where:

- \(L_i\) is the average loss of batch \(i\).
- \(N_i\) is the number of valid target tokens in batch \(i\).

This produces a token-weighted mean loss rather than giving every batch equal weight regardless of its number of valid tokens.

### 8.4 Perplexity

Perplexity is calculated from the average loss:

\[
PPL = e^{L_{\text{mean}}}
\]

A lower perplexity generally indicates that the model assigns higher probabilities to the observed next tokens.

Perplexity should be compared on the same evaluation data and under consistent tokenization and preprocessing conditions.

### 8.5 Next-token accuracy

Next-token accuracy measures the fraction of valid target tokens predicted correctly:

\[
\text{Accuracy}
=
\frac{\text{Correct predictions}}
{\text{Valid target tokens}}
\]

Positions whose labels are `-100` are excluded.

Accuracy is useful as a complementary metric, but it does not capture the quality of the full probability distribution. It should not be interpreted alone.

### 8.6 Throughput

Evaluation throughput is calculated as:

\[
\text{Tokens per second}
=
\frac{\text{Valid target tokens}}
{\text{Evaluation time in seconds}}
\]

This provides a basic measure of evaluation speed.

Throughput depends on model size, batch size, precision, hardware, and sequence lengths. Comparisons should use consistent settings.

### 8.7 GPU memory

Peak allocated GPU memory is measured using PyTorch CUDA memory statistics.

On CPU-only execution, the reported GPU memory is zero. This does not represent total CPU RAM consumption.

### 8.8 Evaluation output

The default result file is:

```text
outputs/logs/evaluation_metrics.json
```

It contains:

- Model name.
- Adapter path.
- Evaluation split.
- Device.
- Precision.
- Dataset size.
- Loss and perplexity.
- Token accuracy.
- Valid and correct token counts.
- Number of processed batches.
- Evaluation time.
- Tokens per second.
- Peak GPU memory.

---

## 9. Reproducibility

The project uses configurable random seeds for Python, NumPy, and PyTorch.

The default training and data seeds are both 42.

Reproducibility also depends on:

- The exact base model and revision.
- Dataset versions and availability.
- Tokenizer version.
- Dataset preprocessing settings.
- Train-validation split strategy.
- Training hyperparameters.
- Hardware and precision.
- Library versions.

The dataset manifest records the preprocessing configuration hash and relevant software versions.

A fixed seed improves repeatability, but it does not guarantee bit-for-bit identical results across different hardware, software versions, or nondeterministic GPU operations.

The implementation does not enable fully deterministic execution by default because it can reduce performance.

---

## 10. Weights & Biases Integration

Tracking is implemented in `src/slm/logging_utils.py`, and every metric name is listed in `src/slm/names.py`.

- W&B is enabled by default. Disable it with `--set wandb.enabled=false`.
- Training, validation, example and checkpoint-ranking metrics are logged.
- Runs are tagged with the model, datasets, hyperparameters and variant name.
- A resumed run continues the same W&B run.
- If W&B cannot connect, the run is recorded offline.
- Metrics are also written to `logs/metrics.jsonl`.

`val/delta_ppl` is base perplexity minus fine-tuned perplexity, so a positive value is an improvement. The base model is the same model with the adapter disabled.

Project: https://forge.coreweave.com/wandb/hrsht002-indian-institute-of-technology-patna/slm-lora-finetuning

`configs/sweep.yaml` defines a W&B sweep search space. No automated sweep was run; the comparisons below were run individually.

---

## 11. Running the Project

### Step 1: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Verify configured datasets

```bash
python scripts/verify_datasets.py
```

### Step 3: Prepare datasets

```bash
python src/slm/data.py --config configs/datasets.yaml
```

### Step 4: Verify prepared datasets

```bash
python scripts/verify_processed_data.py
```

### Step 5: Train the model

```bash
python scripts/train.py
```

### Step 6: Evaluate the adapter

```bash
python scripts/evaluate.py
```

### Quick smoke test

For a small pipeline test:

```bash
python scripts/train.py \
    --model-name EleutherAI/pythia-70m \
    --max-train-batches 2 \
    --max-eval-batches 1
```

Then evaluate using the same base model:

```bash
python scripts/evaluate.py \
    --model-name EleutherAI/pythia-70m \
    --max-batches 1
```

The model used for evaluation must match the model used to train the adapter.

A smoke test checks that the pipeline executes. It is not a full experiment and should not be used as the final model-quality result.

---

## 12. Experiments and Findings

Tables for all comparisons are in `results/README.md` and `results/inference/README.md`.

### 12.1 Full runs

Perplexity fell from 19.72 (base) to 16.82 with rank 8 and learning rate 2e-4, and to 16.50 with rank 16 and 5e-4. Rank and learning rate changed together, so their separate effects in the full run are unknown.

### 12.2 Perplexity by dataset

| Dataset | Base | Rank 8, lr 2e-4 | Rank 16, lr 5e-4 |
|---|---|---|---|
| ag_news | 40.44 | 23.15 | 21.37 |
| amazon_polarity | 32.40 | 29.47 | 29.23 |
| cnn_dailymail | 17.76 | 17.64 | 17.64 |
| dialogsum | 10.84 | 7.70 | 7.62 |
| openwebtext | 19.51 | 19.91 | 20.17 |
| squad | 17.94 | 17.42 | 17.40 |
| tinystories | 7.66 | 6.10 | 5.84 |
| wikitext | 28.15 | 21.83 | 20.81 |
| xsum | 16.97 | 16.94 | 16.94 |
| yelp | 28.01 | 25.20 | 24.79 |

The gain is uneven. AG News, WikiText and DialogSum improve clearly, while OpenWebText gets slightly worse.

### 12.3 Short comparisons

In 200-step runs, rank 16 did better than rank 8, which did better than rank 4. A learning rate of 5e-4 did better than 2e-4 at rank 8. These runs use one seed and a shorter schedule, so they are not comparable with the 832-step runs.

### 12.4 Training speed and memory

fp16 trained about 1.6 times faster than fp32. Batch size 4 processed about 46% more tokens per second than batch size 2 and used about 32% more memory. Shorter sequences used less memory and processed fewer tokens per second. These come from 40-step runs.

### 12.5 Inference

In fp16, separate LoRA layers raised generation latency by about 18% compared with the base model. Merging the adapter removed this cost. Rank 4, 8 and 16 showed no clear speed difference. Batch size 4 gave about four times the throughput. fp32 was often faster than fp16 for generation but used about twice the memory; the cause was not investigated.

### 12.6 Failed configuration

The first GPU smoke test failed at step 1 with non-finite gradients under fp16, using an initial `GradScaler` scale of 65536. CPU tests could not reproduce this. The initial scale was lowered to 1024, and overflowed steps are now skipped. The final full runs skipped no steps.

---

## 13. Limitations and Future Work

- Each configuration was run once, so variation between seeds is unknown.
- The best checkpoint and configuration were chosen on the validation set, and there is no separate test set.
- Training covers one epoch and 832 optimizer steps.
- Speed results apply to a shared Colab T4 and can vary between sessions.
- Gradient accumulation weights each microbatch's mean loss equally. Microbatches have different numbers of valid tokens, so the gradient is not strictly token-weighted.
- Model and dataset Hub revisions were not pinned, so future reproductions may download different versions.
- The setup steps were tested from a fresh clone on a Colab T4 with a short smoke run. The full training runs were not repeated.
- Future work: repeat with several seeds, separate the rank and learning-rate effects, and run an automated sweep.

---

## Final report
- PDF: report/main.pdf
- Editable Overleaf link: https://www.overleaf.com/project/6b317451cc76e5227009bdd3/share#e92986ab61ecf19cb7044d692b55017695e2e96852a28013

---

## 14. References

- LoRA: [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- Hugging Face PEFT: https://huggingface.co/docs/peft
- Hugging Face Transformers: https://huggingface.co/docs/transformers
- Hugging Face Datasets: https://huggingface.co/docs/datasets
- PyTorch: https://pytorch.org/docs/stable/index.html
- Weights & Biases: https://docs.wandb.ai/



# Results

Model: EleutherAI/pythia-410m with LoRA. GPU: Tesla T4. One seed (42) per run.

## Baseline (832 steps, rank 8, fp16)

| Measure | Base | Fine-tuned |
|---|---|---|
| Perplexity | 19.72 | 16.82 |
| Token accuracy | 41.96% | 43.96% |

## Perplexity by dataset

| Dataset | Base | Fine-tuned |
|---|---|---|
| ag_news | 40.44 | 23.15 |
| amazon_polarity | 32.40 | 29.47 |
| cnn_dailymail | 17.76 | 17.64 |
| dialogsum | 10.84 | 7.70 |
| openwebtext | 19.51 | 19.91 |
| squad | 17.94 | 17.42 |
| tinystories | 7.66 | 6.10 |
| wikitext | 28.15 | 21.83 |
| xsum | 16.97 | 16.94 |
| yelp | 28.01 | 25.20 |

## Perplexity by sequence length (tokens)

| Length | Base | Fine-tuned |
|---|---|---|
| 1_64 | 45.07 | 27.96 |
| 65_128 | 26.23 | 20.43 |
| 129_256 | 16.79 | 14.20 |
| 257_plus | 16.79 | 16.13 |

## Quality comparisons (200 steps, full validation set)

| Run | Rank | Learning rate | Trainable parameters | Perplexity | delta_ppl |
|---|---|---|---|---|---|
| rank4_s200 | 4 | 0.0002 | 393,216 | 17.96 | 1.77 |
| rank8_s200 | 8 | 0.0002 | 786,432 | 17.65 | 2.07 |
| rank16_s200 | 16 | 0.0002 | 1,572,864 | 17.46 | 2.26 |
| lr5e4_s200 | 8 | 0.0005 | 786,432 | 17.30 | 2.42 |

## Speed and memory comparisons (40 steps)

Perplexity from these runs uses 20 validation batches and is not reported.

| Run | Tokens/s | Samples/s | Seconds per step | Peak memory (MB) |
|---|---|---|---|---|
| speed_base | 1362 | 9.0 | 1.78 | 2462 |
| speed_fp32 | 866 | 5.7 | 2.81 | 2463 |
| speed_bs4 | 1990 | 13.1 | 1.22 | 3253 |
| speed_len128 | 843 | 9.4 | 1.70 | 1872 |
| speed_len256 | 1238 | 9.5 | 1.68 | 2069 |

## Best model (832 steps, rank 16, learning rate 5e-4, fp16)

| Run | Rank | Learning rate | Perplexity | delta_ppl | Token accuracy |
|---|---|---|---|---|---|
| baseline | 8 | 0.0002 | 16.82 | 2.90 | 43.96% |
| rank16_lr5e4 | 16 | 0.0005 | 16.50 | 3.23 | 44.13% |

Rank and learning rate were both changed, so this run does not show how much each one contributed.

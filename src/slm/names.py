"""
W&B metric names, exactly as listed in the assignment.
"""

STEP = "step"
EPOCH = "epoch"

TRAIN_TOKEN_LOSS = "train/token_loss"          # mean loss per predicted token
TRAIN_SEQUENCE_LOSS = "train/sequence_loss"    # mean of per-sequence losses
TRAIN_PPL = "train/ppl"                        # exp(token_loss)
TRAIN_BPT = "train/bpt"                        # token_loss / ln(2)
TRAIN_LR = "train/lr"
TRAIN_GRAD_NORM = "train/grad_norm"            # before clipping
TRAIN_WEIGHT_DECAY = "train/weight_decay"
TRAIN_TOKENS_PER_SEC = "train/throughput_tokens_per_sec"
TRAIN_SAMPLES_PER_SEC = "train/samples_per_sec"
TRAIN_STEP_TIME = "train/step_time"            # seconds, no validation/saving
TRAIN_EMA_TOKEN_LOSS = "train/ema_token_loss"
TRAIN_OPTIMIZER = "train/optimizer"
TRAIN_PRECISION = "train/precision"
TRAIN_LORA_RANK = "train/lora_rank"
TRAIN_ACCUM_STEPS = "train/grad_accum_steps"
TRAIN_SEED = "train/seed"
TRAIN_CHECKPOINT = "train/checkpoint"
TRAIN_CHECKPOINT_EPOCH = "train/checkpoint_epoch"
TRAIN_CHECKPOINT_STEP = "train/checkpoint_step"

VAL_TOKEN_LOSS = "val/token_loss"
VAL_SEQUENCE_LOSS = "val/sequence_loss"
VAL_PPL = "val/ppl"
VAL_BPT = "val/bpt"
VAL_PPL_BY_LENGTH = "val/ppl_by_length_bucket"
VAL_N_TOKENS = "val/n_tokens"
VAL_N_SEQUENCES = "val/n_sequences"
VAL_DELTA_PPL = "val/delta_ppl"                # base - fine-tuned, >0 is better
VAL_EXAMPLES = "val/examples"
VAL_RANKINGS = "val/checkpoint_rankings"

# Extra metrics, not required by the assignment.
VAL_ACCURACY = "val/token_accuracy"
VAL_PPL_BY_SOURCE = "val/ppl_by_source"
BASE_TOKEN_LOSS = "base/token_loss"
BASE_PPL = "base/ppl"
BASE_ACCURACY = "base/token_accuracy"
SYSTEM_PEAK_MEMORY = "system/peak_gpu_memory_mb"
SYSTEM_TRAIN_SECONDS = "system/training_seconds"
MODEL_TRAINABLE = "model/trainable_params"
MODEL_TOTAL = "model/total_params"
MODEL_TRAINABLE_PERCENT = "model/trainable_percent"

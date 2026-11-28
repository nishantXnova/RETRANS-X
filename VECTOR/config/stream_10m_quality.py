# Quality-first 10M Stream run (recommended starting point).
#
# Budget (verified with `python analyze_budget.py --config config/stream_10m_quality.py`):
#   14L / 256D / d_state=16 / n_predict=4 / patch_factor=2 = 10.03M params.
#
# patch_factor=2 runs the SSM stack on 1 latent per 2 bytes, so a 2048-byte
# sample is 1024 recurrent positions. The byte-rate residual keeps spelling,
# code and Unicode exact. This is the architecture-native answer to byte-level
# sequence length; it is NOT a tokenizer and adds no vocabulary.
#
# Data: build it first with
#   python data/prepare_quality.py \
#       --input data/tinystories/TinyStories-train.txt \
#       --out data/tinystories_quality
#
# Token budget: 8 * 2048 * 12500 = 204.8M bytes, i.e. ~20 bytes/param. The
# previous 10M configs used 1200 iters (~20M bytes, ~2 bytes/param), roughly
# 10x below compute-optimal. Do not judge the architecture on a 2 bytes/param
# run.
dataset = 'tinystories_quality'
batch_size = 8
block_size = 2048          # bytes per sample; 1024 latent positions at patch=2
n_embd = 256
n_layer = 14
ssm_d_state = 16
n_predict = 4
patch_factor = 2
patch_residual = True
dropout = 0.0
bias = False
learning_rate = 6e-4
max_iters = 12500
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0
decay_lr = True
warmup_iters = 500
lr_decay_iters = 12500
min_lr = 6e-5
dtype = 'float16'
compile = False
triton_scan = 'auto'
activation_checkpointing = False
eval_interval = 1000
eval_iters = 25
log_interval = 10
always_save_checkpoint = True
out_dir = 'out_stream_10m_quality'

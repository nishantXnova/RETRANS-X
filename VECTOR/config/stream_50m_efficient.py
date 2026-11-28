# 50M-tier, efficiency-first Stream run. Same architecture family as
# stream_10m_efficient.py, scaled up. NOT a new architecture: byte vocab 256,
# no tokenizer, no attention, pure SSM recurrence.
#
# Budget (verified: `python analyze_budget.py --config config/stream_50m_efficient.py --used_bytes 168`):
#   22L / 576D / d_state=32 / dt_rank=32 / s4d = 49,428,864 params.
#   SSM blocks 97.6%, head 1.06%, patcher 1.06%, embedding 0.27%.
#
# Why this beats 18L/512D/full-rank-dt (49,380,352 params):
#   * the full-rank timestep map costs hidden^2 = 1.05M params per block, i.e.
#     38.4% of the block, to produce one scalar per channel. Rank 32 is the
#     Mamba default and frees 17.7M params at 18L/512D.
#   * those params buy +4 layers, +12.5% width and 2x the recurrent state.
#     Total state across layers goes 18*512*16 = 147k -> 22*576*32 = 405k.
#   * s4d init makes the 32 modes distinct; with the legacy flat pole, N=32 is
#     32 copies of the same recurrence and buys nothing.
#
# Compute: 30,169 steps * 8 * 2048 bytes * 2 accum = 988.6M bytes
#          = 20.0 bytes/param = 0.635 epochs of the 1.557 GB train split.
#
# T4 squeeze: batch 8 with 2 accumulation steps instead of batch 16. Same
# 32,768 bytes/step, same LR, roughly half the activation memory. The T4 is
# latency-bound on the sequential scan, so accumulation costs little wall time
# while buying VRAM headroom. If you still OOM:
#   --batch_size=4 --gradient_accumulation_steps=4
#   or --activation_checkpointing=True
# For a faster (but tighter) run, --batch_size=16 --gradient_accumulation_steps=1.
dataset = 'tinystories_quality'
batch_size = 8
gradient_accumulation_steps = 2
block_size = 2048          # 1024 latent positions at patch_factor=2
n_embd = 576
n_layer = 22
ssm_d_state = 32
ssm_expand = 2
ssm_d_conv = 4
dt_rank = 32
n_predict = 4
patch_factor = 2           # flip to 0 only if the 10M patch A/B says so
patch_residual = True
ssm_init = 's4d'
ssm_dt_min = 0.1
ssm_dt_max = 1.0
dropout = 0.0
bias = False
learning_rate = 8e-4       # sqrt(2)x the 10M LR for the 2x effective batch
max_iters = 30169
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0
decay_lr = True
warmup_iters = 1000
lr_decay_iters = 30169
min_lr = 8e-5
dtype = 'float16'
compile = False
triton_scan = 'auto'
activation_checkpointing = False
eval_interval = 2000
eval_iters = 20
log_interval = 20
always_save_checkpoint = True
out_dir = 'out_stream_50m_efficient'

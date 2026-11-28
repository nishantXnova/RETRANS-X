# Equal-parameter allocation A/B against config/stream_10m_quality.py.
#
#   baseline : 14L / 256D / d_state=16 / dt_rank=0   = 10,028,544 params
#   this     : 20L / 256D / d_state=32 / dt_rank=32  = 10,033,664 params
#
# Same width, same bytes (12,500 * 8 * 2048 = 204.8M), same LR schedule.
# Only the parameter allocation changes:
#   * the timestep map drops from full-rank (hidden -> hidden, 38.4% of every
#     block) to a rank-32 bottleneck, which is what Mamba does by default;
#   * the freed budget buys +6 layers and 2x the recurrent state width;
#   * s4d init gives those 32 state modes distinct log-spaced poles instead of
#     32 copies of -1 (the legacy flat pole is degenerate at d_state > 16).
#
# The gate is BPB at equal parameters AND equal wall-clock, plus the
# position-wise BPB in eval_stream.py. If the recipe loses at 10M, do not
# scale it. See PRE_50M_PLAN.md.
dataset = 'tinystories_quality'
batch_size = 8
block_size = 2048          # 1024 latent positions at patch_factor=2
n_embd = 256
n_layer = 20
ssm_d_state = 32
ssm_expand = 2
ssm_d_conv = 4
dt_rank = 32
n_predict = 4
patch_factor = 2
patch_residual = True
ssm_init = 's4d'
ssm_dt_min = 0.1
ssm_dt_max = 1.0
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
out_dir = 'out_stream_10m_efficient'

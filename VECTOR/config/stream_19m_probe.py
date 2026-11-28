# 19M point on the efficient-family scaling curve (see PRE_50M_PLAN.md).
#
# 18L / 384D / d_state=32 / dt_rank=32 / s4d = 19,021,056 params.
# 23,219 steps * 8 * 2048 = 380.4M bytes = 20.0 bytes/param.
#
# Same recipe as stream_10m_efficient.py and stream_50m_efficient.py, only
# scale differs, so {10M, 19M} gives a two-point BPB ~ N^-alpha fit that
# predicts the 50M gain before you spend 988M bytes on it. If the predicted
# 50M improvement is inside the 10M bootstrap CI, spend the compute elsewhere.
dataset = 'tinystories_quality'
batch_size = 8
block_size = 2048
n_embd = 384
n_layer = 18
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
max_iters = 23219
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0
decay_lr = True
warmup_iters = 800
lr_decay_iters = 23219
min_lr = 6e-5
dtype = 'float16'
compile = False
triton_scan = 'auto'
activation_checkpointing = False
eval_interval = 2000
eval_iters = 20
log_interval = 10
always_save_checkpoint = True
out_dir = 'out_stream_19m_probe'

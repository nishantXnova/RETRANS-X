# Equal-parameter byte-rate ablation for config/stream_10m_quality.py.
#
# 14L / 256D / n_predict=4 / patch_factor=0 = 9.90M params vs 10.03M with the
# patcher. Same block_size and batch, so both arms see the same bytes per step;
# the patched arm does ~2x fewer recurrent positions per byte.
#
# Run both with the same seed/data and compare BPB (eval_stream.py). If the
# patched arm does not win, the patcher stays off and the extra 131k params go
# back into a layer.
dataset = 'tinystories_quality'
batch_size = 8
block_size = 2048
n_embd = 256
n_layer = 14
ssm_d_state = 16
n_predict = 4
patch_factor = 0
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
out_dir = 'out_stream_10m_quality_byte'

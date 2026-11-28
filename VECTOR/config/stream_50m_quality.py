# 50M-tier baseline Stream run: the fallback arm for the allocation A/B.
#
# Prefer config/stream_50m_efficient.py (22L/576D/N32/dt_rank=32). This file
# keeps the historical full-rank timestep map at 18L/512D so the two can be
# compared directly if the 10M equal-param gate (config/stream_10m_efficient.py)
# rejects the low-rank recipe. See PRE_50M_PLAN.md.
#
# Budget (verified with `python analyze_budget.py --config config/stream_50m_quality.py --used_bytes 168`):
#   18L / 512D / d_state=16 / n_predict=4 / patch_factor=2 = 49,380,352 params.
#   SSM blocks 97.61%, head 1.06%, patcher 1.06%, embedding 0.27%.
#   Dead vocabulary (88 unused bytes) is only 0.456% of the budget.
#
# Efficiency choices:
#   * batch 16 (not 8): same bytes/step as B=8/T=4096 but ~2x more parallel
#     samples and half the sequential recurrent depth -> better T4 occupancy.
#   * 30,150 steps * 32,768 bytes = 988.4M bytes = 20.0 bytes/param, i.e. the
#     full compute-optimal budget on the 1.557 GB train split (~0.63 epochs).
#   * eval only 2% of the training bytes (15 evals * 2 splits * 20 iters).
#   * checkpoints overwrite a single ckpt.pt on Drive; resume with --resume=auto.
#
# VRAM safety: ~0.4 GB weights+grads+Adam, activations roughly 4-8 GB at
# B=16/T=2048/D=512. If the 10M run reports peak VRAM near the T4 limit, either
# set activation_checkpointing=True or use --batch_size=8 --max_iters=60300
# (same byte budget, half the activation memory).
dataset = 'tinystories_quality'
batch_size = 16
block_size = 2048          # 1024 latent positions at patch_factor=2
n_embd = 512
n_layer = 18
ssm_d_state = 16
n_predict = 4
patch_factor = 2           # FLIP TO 0 if the 10M A/B shows byte-rate wins
patch_residual = True
dropout = 0.0
bias = False
learning_rate = 8e-4       # sqrt(2)x the 10M LR for the 2x larger batch
max_iters = 30150
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0
decay_lr = True
warmup_iters = 1000
lr_decay_iters = 30150
min_lr = 8e-5
dtype = 'float16'
compile = False
triton_scan = 'auto'
activation_checkpointing = False
eval_interval = 2000
eval_iters = 20
log_interval = 20
always_save_checkpoint = True
out_dir = 'out_stream_50m_quality'

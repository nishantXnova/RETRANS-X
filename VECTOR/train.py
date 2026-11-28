"""
Stream training script — byte-level SSM language model.
"""

import os, time, math, pickle, json, subprocess, numpy as np
from contextlib import nullcontext
import torch
import torch.nn as nn
import torch.nn.functional as F
from data.packing import pack_windows
out_dir = 'out'
# Resume from out_dir/ckpt.pt (or an explicit path). The checkpoint stores the
# model, optimizer, GradScaler, RNG state and iter_num, so a Colab disconnect
# costs only the steps since the last eval instead of the whole run.
resume = ''
eval_interval = 500
log_interval = 10
eval_iters = 2
eval_only = False
always_save_checkpoint = True
dataset = 'bytes'
# Document-disjoint loader: when data/<dataset>/bounds_{train,val}.npy exist,
# windows are sampled inside documents and never cross a boundary.
document_aware = True
# When bounds exist, pack consecutive documents into one window and mask the
# targets that cross a document boundary. Without this, documents shorter than
# block_size are zero-padded: at TinyStories' ~787-byte median, block 2048
# wastes >50% of every batch and block 4096/16K wastes almost all of it.
pack_documents = True
gradient_accumulation_steps = 1
batch_size = 1
block_size = 256
n_embd = 256
n_layer = 6
ssm_d_state = 16
n_predict = 4
# SSM pole/Δ initialization. 'legacy' = flat pole -1 (default; measured better
# at 0.85M/1500 steps), 's4d' = distinct log-spaced poles (opt-in).
ssm_init = 'legacy'
ssm_dt_min = 0.1
ssm_dt_max = 1.0
# Continuous byte patcher (0 = byte-rate; 2 or 4 = latent rate with byte residual)
patch_factor = 0
patch_residual = True
dropout = 0.0
bias = False
learning_rate = 6e-4
max_iters = 2000
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0
decay_lr = True
warmup_iters = 200
lr_decay_iters = 2000
min_lr = 6e-5
device = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
# Apple Silicon: float16 is 2x on MPS/ANE, bfloat16 slow; CUDA prefers bfloat16; CPU stays float32
dtype = 'float16' if device == 'mps' else ('bfloat16' if device == 'cuda' else 'float32')
compile = True if device == 'mps' else False  # AMX fusion on Apple doubles throughput
# T4 execution controls. `auto` selects the verified fused/chunked Triton scan
# by runtime shape; `off` keeps the portable TorchScript reference path.
# Default is now 'auto' — proven 5.06x over JIT (efficiency.html:262), with
# safe fallback to JIT when Triton/CUDA unavailable (triton_scan.py:978).
triton_scan = 'auto'  # off | fused | chunked | auto
activation_checkpointing = False
log_cuda_memory = True
# VECTOR-specific (defaults for Stream; overridden by VECTOR configs)
model_type = 'stream'
n_head = 4
n_kv_head = 2
c_dim = 32
n_experts = 4
theta_init = 0.5
gate_temperature = 1.0
alpha_recon = 1.0
beta_budget = 0.01
gamma_anchor = 0.001
C_target = 160
T_min = 32
T_max = 192
gate_bypass = False
# MoE-Stream specific
ssm_d_conv = 4
ssm_expand = 2
# 0 = full-rank timestep projection (historical). >0 = low-rank bottleneck,
# which frees ~36% of a 512-wide block at dt_rank=32. See PRE_50M_PLAN.md.
dt_rank = 0
top_k = 2
expert_hidden_mult = 4
importance_momentum = 0.999
replacement_threshold = 0.05
expert_min_tokens = 5000
moe_balance_coeff = 0.01
replace_experts_interval = 0  # 0 = disabled
# StreamR (retrieval) specific; default config comes from config files
n_retrieval = 0
n_attn_head = 4
window_size = 128
n_global = 16
per_head_bias = False
retr_stride = 0
retr_stride_slots = 16
retr_mem_slots = 0
retr_mem_seg = 32
retr_gated = False
# Gated delta memory (Stream-D); default config comes from config files
n_delta = 0
delta_head = 4
delta_window = 0
delta_lam_init = 2.2
delta_beta_init = 0.0

exec(open('configurator.py').read())
# Recompute *after* the config file runs so keys it introduces (patch_factor,
# ssm_init, document_aware, ...) are saved in the checkpoint's config dict.
config_keys = [k for k, v in globals().items() if not k.startswith('_') and isinstance(v, (int, float, bool, str))]
config = {k: globals()[k] for k in config_keys}

ddp = int(os.environ.get('RANK', -1)) != -1
if ddp:
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.distributed import init_process_group, destroy_process_group
    init_process_group(backend='nccl')
    ddp_rank = int(os.environ['RANK'])
    ddp_local_rank = int(os.environ['LOCAL_RANK'])
    ddp_world_size = int(os.environ['WORLD_SIZE'])
    device = f'cuda:{ddp_local_rank}'
    torch.cuda.set_device(device)
    master_process = ddp_rank == 0
    seed_offset = ddp_rank
    assert gradient_accumulation_steps % ddp_world_size == 0
    gradient_accumulation_steps //= ddp_world_size
else:
    master_process = True
    seed_offset = 0
    ddp_world_size = 1

tokens_per_iter = gradient_accumulation_steps * ddp_world_size * batch_size * block_size
print(f"tokens per iteration will be: {tokens_per_iter:,}")

if master_process:
    os.makedirs(out_dir, exist_ok=True)
torch.manual_seed(1337 + seed_offset)
device_type = 'cuda' if 'cuda' in device else 'cpu'
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

if device_type == 'mps':
    # Apple Silicon: MPS graphs prefer contiguous, float16, and no synchronizes
    torch.mps.empty_cache() if hasattr(torch.mps, 'empty_cache') else None
elif device_type == 'cuda':
    torch.backends.cudnn.benchmark = True  # fixed-shape causal convolutions
    if hasattr(torch, 'set_float32_matmul_precision'):
        torch.set_float32_matmul_precision('high')

# Data
data_dir = os.path.join('data', dataset)
meta_path = os.path.join(data_dir, 'meta.pkl')
vocab_size = 256
if os.path.exists(meta_path):
    with open(meta_path, 'rb') as f:
        meta = pickle.load(f)
    vocab_size = meta['vocab_size']
    print(f"found vocab_size = {vocab_size}")
else:
    print(f"defaulting vocab_size to 256")

train_data = np.memmap(os.path.join(data_dir, 'train.bin'), dtype=np.uint8, mode='r')
val_data = np.memmap(os.path.join(data_dir, 'val.bin'), dtype=np.uint8, mode='r')

document_bounds = {}
for _split in ('train', 'val'):
    _path = os.path.join(data_dir, f'bounds_{_split}.npy')
    document_bounds[_split] = (np.load(_path) if document_aware and os.path.exists(_path)
                               else None)
if document_bounds['train'] is not None and document_bounds['val'] is not None:
    print(f"document-aware sampling: {len(document_bounds['train']):,} train docs, "
          f"{len(document_bounds['val']):,} val docs")
elif document_aware:
    print("document-aware sampling: no bounds_*.npy found (byte-offset windows)")

def _git_sha():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ''

git_sha = _git_sha()
data_manifest = None
_manifest_path = os.path.join(data_dir, 'manifest.json')
if os.path.exists(_manifest_path):
    with open(_manifest_path, 'r', encoding='utf-8') as _handle:
        data_manifest = json.load(_handle)
    print(f"data manifest: {data_manifest.get('train_docs', '?')} train docs, "
          f"seed {data_manifest.get('seed', '?')}, "
          f"sha {str(data_manifest.get('input_sha256', ''))[:12]}")

def get_batch(split):
    data = train_data if split == 'train' else val_data
    bounds = document_bounds.get(split)
    if bounds is not None and len(bounds) > 0:
        if pack_documents and len(data) > block_size + 1:
            # Packed: every position is real text, cross-document targets are -1.
            starts = torch.randint(0, len(data) - block_size, (batch_size,)).tolist()
            xs, ys = pack_windows(data, bounds, starts, block_size)
        else:
            xs = np.zeros((batch_size, block_size), dtype=np.int64)
            ys = np.full((batch_size, block_size), -1, dtype=np.int64)
            picks = torch.randint(0, len(bounds), (batch_size,)).tolist()
            for row, doc in enumerate(picks):
                start, end = int(bounds[doc][0]), int(bounds[doc][1])
                if end - start >= block_size + 1:
                    offset = int(torch.randint(start, end - block_size, (1,))[0])
                    chunk = data[offset:offset + block_size + 1]
                    xs[row] = chunk[:-1]
                    ys[row] = chunk[1:]
                else:
                    chunk = data[start:end]
                    length = len(chunk)
                    xs[row, :length] = chunk
                    if length >= 2:
                        ys[row, :length - 1] = chunk[1:]
        x = torch.from_numpy(xs)
        y = torch.from_numpy(ys)
    else:
        ix = torch.randint(len(data) - block_size, (batch_size,))
        x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix])
    if device_type == 'cuda':
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    else:
        x, y = x.to(device), y.to(device)
    return x, y

# Model
if model_type == 'vector':
    from model_vector import VECTORModel, VECTORConfig
    model_args = dict(
        vocab_size=vocab_size, n_embd=n_embd, n_layer=n_layer,
        n_head=n_head, n_kv_head=n_kv_head, c_dim=c_dim,
        ssm_d_state=ssm_d_state, n_experts=n_experts,
        block_size=block_size, dropout=dropout, bias=bias,
        theta_init=theta_init, gate_temperature=gate_temperature,
        alpha_recon=alpha_recon, beta_budget=beta_budget,
        gamma_anchor=gamma_anchor, C_target=C_target,
        T_min=T_min, T_max=T_max,
    )
    gptconf = VECTORConfig(**model_args)
    model = VECTORModel(gptconf)
    if gate_bypass:
        model.set_gate_bypass(True)
        print("VECTOR gate BYPASSED — no pruning, SSM backbone only")
elif model_type == 'moe_stream':
    from moe_stream import MoEStream, MoEStreamConfig
    model_args = dict(
        vocab_size=vocab_size, n_embd=n_embd, n_layer=n_layer,
        ssm_d_state=ssm_d_state, ssm_d_conv=ssm_d_conv,
        ssm_expand=ssm_expand, n_predict=n_predict,
        block_size=block_size, dropout=dropout, bias=bias,
        n_experts=n_experts, top_k=top_k,
        expert_hidden_mult=expert_hidden_mult,
        importance_momentum=importance_momentum,
        replacement_threshold=replacement_threshold,
        expert_min_tokens=expert_min_tokens,
        moe_balance_coeff=moe_balance_coeff,
    )
    gptconf = MoEStreamConfig(**model_args)
    model = MoEStream(gptconf)
else:
    from model import Stream, StreamConfig
    model_args = dict(
        vocab_size=vocab_size, n_embd=n_embd, n_layer=n_layer,
        ssm_d_state=ssm_d_state, n_predict=n_predict,
        ssm_d_conv=ssm_d_conv, ssm_expand=ssm_expand, dt_rank=dt_rank,
        block_size=block_size, dropout=dropout, bias=bias,
        n_retrieval=n_retrieval, n_attn_head=n_attn_head,
        window_size=window_size, n_global=n_global,
        per_head_bias=per_head_bias, retr_stride=retr_stride,
        retr_stride_slots=retr_stride_slots, retr_mem_slots=retr_mem_slots,
        retr_mem_seg=retr_mem_seg, retr_gated=retr_gated,
        n_delta=n_delta, delta_head=delta_head, delta_window=delta_window,
        delta_lam_init=delta_lam_init, delta_beta_init=delta_beta_init,
        patch_factor=patch_factor, patch_residual=patch_residual,
        ssm_init=ssm_init, ssm_dt_min=ssm_dt_min, ssm_dt_max=ssm_dt_max,
        activation_checkpointing=activation_checkpointing,
    )
    gptconf = StreamConfig(**model_args)
    model = Stream(gptconf)
model.to(device)

if device_type == 'mps':
    # Apple Silicon: Triton is CUDA-only — use native Metal cumsum scan (apple_scan.py) + ANE quantization
    if triton_scan != 'off':
        print(f"[Apple] Triton '{triton_scan}' ignored on MPS — using Apple cumsum scan (3µs vs 120µs) + AMX fusion")
    try:
        from apple_optimize import enable_apple_optimizations
        # keep byte_embed fp32 for quality, quantize linears to int8/fp16 for ANE
        model = enable_apple_optimizations(model, quantize=(dtype=='float16'), compile=compile)
    except Exception as e:
        print(f"[Apple] optimization skipped: {e}")
elif triton_scan != 'off':
    if triton_scan not in {'fused', 'chunked', 'auto'}:
        raise ValueError("triton_scan must be one of: off, fused, chunked, auto")
    why = None
    if model_type != 'stream':
        why = 'Triton scan is supported only by the Stream SSM backbone'
    elif device_type != 'cuda':
        why = 'Triton scan requires CUDA'
    if why is not None:
        # 'auto' is the default, so it must degrade gracefully on CPU/MPS/other
        # backbones. Only an explicit fused/chunked request is an error.
        if triton_scan == 'auto':
            print(f"[scan] {why}; using the portable JIT reference scan")
        else:
            raise ValueError(why)
    else:
        from triton_scan import enable_triton
        enable_triton(model, auto=(triton_scan == 'auto'),
                      fused=(triton_scan == 'fused'),
                      chunked=(triton_scan == 'chunked'))

scaler = torch.amp.GradScaler(device_type, enabled=(dtype == 'float16')) if device_type == 'cuda' else None
optimizer = model.configure_optimizers(weight_decay, learning_rate, (beta1, beta2), device_type)

if compile and device_type != 'mps':
    print("compiling the model...")
    model = torch.compile(model)
# MPS compile already handled via apple_optimize (AMX fusion)

if ddp:
    model = DDP(model, device_ids=[ddp_local_rank])


def unwrap_model():
    """Return the actual model whether training is local, compiled, or DDP."""
    return model.module if ddp else model


def checkpoint_payload():
    """Everything needed for an auditable, deterministic resume."""
    rng_state = {'torch': torch.get_rng_state(), 'numpy': np.random.get_state()}
    if torch.cuda.is_available():
        rng_state['cuda'] = torch.cuda.get_rng_state_all()
    return {
        'format_version': 2,
        'model_type': model_type,
        'model': unwrap_model().state_dict(),
        'optimizer': optimizer.state_dict(),
        'scaler': scaler.state_dict() if scaler is not None else None,
        'model_args': model_args,
        'iter_num': iter_num,
        'best_val_loss': best_val_loss,
        'config': config,
        'rng_state': rng_state,
        'data_manifest': data_manifest,
        'git_sha': git_sha,
    }

# Learning rate schedule
def get_lr(it):
    if it < warmup_iters:
        return learning_rate * it / warmup_iters
    if it > lr_decay_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)

# Estimate loss
@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            with ctx:
                _, loss = model(X, targets=Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out

# Training loop — restore everything needed for a deterministic resume.
iter_num = 0
best_val_loss = 1e9
if str(resume).lower() not in ('', '0', 'false', 'none'):
    if str(resume).lower() in ('1', 'true', 'yes', 'auto'):
        resume_path = os.path.join(out_dir, 'ckpt.pt')
    else:
        resume_path = str(resume)
    if not os.path.isfile(resume_path):
        raise SystemExit(f'--resume: no checkpoint at {resume_path}')
    ckpt = torch.load(resume_path, map_location=device, weights_only=False)
    # Compare tensor shapes, not the config dict. A config such as
    # activation_checkpointing or dropout changes no weights, so it must be
    # allowed to change when resuming (e.g. to fit a smaller GPU); only a real
    # architecture mismatch should block the load.
    current_sd = unwrap_model().state_dict()
    saved_sd = ckpt['model']
    if set(current_sd) != set(saved_sd) or any(
            current_sd[k].shape != saved_sd[k].shape for k in current_sd):
        raise SystemExit('--resume: checkpoint model shapes do not match the current config')
    unwrap_model().load_state_dict(saved_sd)
    optimizer.load_state_dict(ckpt['optimizer'])
    if scaler is not None and ckpt.get('scaler') is not None:
        scaler.load_state_dict(ckpt['scaler'])
    iter_num = int(ckpt['iter_num'])
    best_val_loss = float(ckpt['best_val_loss'])
    rng = ckpt.get('rng_state', {})
    # `map_location=device` puts every saved tensor on the GPU, but both CPU
    # and CUDA generator set_state() require CPU ByteTensors. Move them back.
    if 'torch' in rng:
        torch.set_rng_state(rng['torch'].cpu())
    if 'numpy' in rng:
        np.random.set_state(rng['numpy'])
    if device_type == 'cuda' and 'cuda' in rng:
        torch.cuda.set_rng_state_all([state.cpu() for state in rng['cuda']])
    print(f"resumed from {resume_path} at iter {iter_num:,} "
          f"(best val loss {best_val_loss:.4f})")

X, Y = get_batch('train')
t0 = time.time()
last_log_iter = -1
local_iter_num = 0
running_mfu = -1.0

while True:
    lr = get_lr(iter_num) if decay_lr else learning_rate
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    if iter_num % eval_interval == 0 and master_process:
        losses = estimate_loss()
        print(f"step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
        if model_type == 'moe_stream':
            print("Expert utilization:")
            print(model.log_expert_utilization())
        if losses['val'] < best_val_loss or always_save_checkpoint:
            best_val_loss = losses['val']
            if iter_num > 0:
                print(f"saving checkpoint to {out_dir}")
                torch.save(checkpoint_payload(), os.path.join(out_dir, 'ckpt.pt'))
        # Evaluation is deliberately excluded from throughput telemetry.
        if device_type == 'cuda':
            torch.cuda.synchronize()
        t0 = time.time()
        last_log_iter = iter_num - 1
    if iter_num == 0 and eval_only:
        break

    # Replace dead experts periodically (MoE-Stream only)
    if model_type == 'moe_stream' and replace_experts_interval > 0 \
       and iter_num > 0 and iter_num % replace_experts_interval == 0:
        n_replaced = model.replace_dead_experts(threshold=replacement_threshold)
        if n_replaced > 0 and master_process:
            print(f"step {iter_num}: replaced {n_replaced} dead experts")

    for micro_step in range(gradient_accumulation_steps):
        X, Y = get_batch('train')
        if ddp:
            model.require_backward_grad_sync = (micro_step == gradient_accumulation_steps - 1)
        with ctx:
            _, loss = model(X, targets=Y, iter_num=iter_num)
            loss = loss / gradient_accumulation_steps
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

    if grad_clip != 0.0:
        if scaler is not None:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

    if scaler is not None:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    if iter_num % log_interval == 0 and master_process:
        if device_type == 'cuda':
            torch.cuda.synchronize()
        t1 = time.time()
        dt = t1 - t0
        t0 = t1
        window_iters = iter_num - last_log_iter
        last_log_iter = iter_num
        bytes_per_second = tokens_per_iter * window_iters / max(dt, 1e-9)
        lossf = loss.item() * gradient_accumulation_steps
        extra = ""
        if model_type == 'vector' and hasattr(model, 'loss_debug') and model.loss_debug:
            ld = model.loss_debug
            extra = f" | pred={ld['pred']:.4f} recon={ld['recon']:.4f} budget={ld['budget']:.4f} active={ld['active_ratio']:.3f}"
        memory = ""
        if device_type == 'cuda' and log_cuda_memory:
            peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
            memory = f", peak_vram {peak_gib:.2f}GiB"
            torch.cuda.reset_peak_memory_stats()
        print(f"iter {iter_num}: loss {lossf:.4f}, window {dt*1000:.2f}ms, "
              f"{bytes_per_second / 1e6:.3f}M byte/s, mfu {running_mfu*100:.2f}%{memory}{extra}")
    iter_num += 1
    local_iter_num += 1

    if iter_num > max_iters:
        break

if ddp:
    destroy_process_group()

"""Honest byte-level evaluation: BPB with bootstrap CI + horizon acceptance.

This is the missing Phase-0/Phase-2 gate from ENGINEERING_AUDIT.md: one command
that reports a reproducible scoreboard row instead of a single train/val scalar.

    python eval_stream.py --checkpoint out_stream/ckpt.pt --dataset bytes
    python eval_stream.py --config config/stream_light.py --max_windows 64

Metrics
-------
  bpb              bits per byte, primary head only (the honest next-byte model)
  bpb_ci95         document/window bootstrap 95% interval (not a seed average)
  bpb_by_horizon   BPB of each multi-horizon head (value of the auxiliary heads)
  bpb_by_position  BPB per eighth of the window; late/early ratio diagnoses
                   recurrent-state saturation (raise ssm_d_state, not depth)
  top1_h0..hN      argmax agreement of each horizon head with the true byte
  tokens_per_round projected self-speculative yield if heads were independent:
                   1 + a1 + a1a2 + ... (head 0 is always accepted)
  decode_state     bytes of persistent state after prefill (must not grow with T)

Windows never cross a document boundary when `<|endoftext|>` separators are
present; pass --no-documents to use plain contiguous windows instead.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import runpy

import numpy as np
import torch
import torch.nn.functional as F

from model import Stream, StreamConfig
from sample import load_stream_checkpoint

SEPARATOR = b'<|endoftext|>'


def _document_ranges(data: np.ndarray, separator: bytes = SEPARATOR) -> list[tuple[int, int]]:
    """Return [start, end) ranges split on the TinyStories separator.

    Only a fallback: `prepare_documents.py` / `prepare_quality.py` write the
    documents concatenated *without* separators, so their `bounds_val.npy`
    must be used instead.  Relying on the separator there collapses the whole
    validation split into one range and silently leaks across documents.
    """
    raw = data.tobytes()
    ranges = []
    start = 0
    while True:
        index = raw.find(separator, start)
        if index < 0:
            break
        if index > start:
            ranges.append((start, index))
        start = index + len(separator)
    if start < len(raw):
        ranges.append((start, len(raw)))
    return ranges


def _bounds_ranges(path: str) -> list[tuple[int, int]]:
    """Load [start, end) document ranges written by the data builders."""
    array = np.load(path)
    if array.ndim != 2 or array.shape[1] != 2:
        raise SystemExit(f'{path} is not an (n_docs, 2) bounds array')
    return [(int(start), int(end)) for start, end in array]


def _window_starts(length: int, block: int, limit: int,
                   ranges: list[tuple[int, int]] | None) -> list[int]:
    if ranges is None:
        last = length - block - 1
        if last < 0:
            raise SystemExit(f'val.bin has {length} bytes; block_size={block} is too large')
        count = min(limit, last + 1)
        return np.linspace(0, last, count, dtype=np.int64).tolist()

    candidates = []
    for start, end in ranges:
        if end - start >= block + 1:
            candidates.append((start, end))
    if not candidates:
        raise SystemExit('no document is longer than block_size+1; pass --no-documents')

    # Deterministic, document-balanced sampling: one centred window per selected
    # document when there are plenty of documents, otherwise several per doc.
    starts: list[int] = []
    if len(candidates) >= limit:
        picks = np.linspace(0, len(candidates) - 1, limit)
        for index in picks.round().astype(np.int64):
            start, end = candidates[int(index)]
            starts.append(start + (end - start - block) // 2)
    else:
        base, extra = divmod(limit, len(candidates))
        for di, (start, end) in enumerate(candidates):
            n = max(1, base + (1 if di < extra else 0))
            span = end - start - block - 1
            for j in range(n):
                offset = 0 if n == 1 else int(round(j * span / (n - 1)))
                starts.append(start + offset)
    return starts[:limit]


def build_model(args) -> tuple[Stream, str]:
    device = args.device
    if args.checkpoint and os.path.isfile(args.checkpoint):
        return load_stream_checkpoint(args.checkpoint, device), 'checkpoint'
    if not args.config:
        raise SystemExit('provide --checkpoint and/or --config')
    settings = runpy.run_path(args.config)
    cfg = StreamConfig(
        vocab_size=256,
        n_embd=settings.get('n_embd', 256),
        n_layer=settings.get('n_layer', 6),
        ssm_d_state=settings.get('ssm_d_state', 16),
        n_predict=settings.get('n_predict', 4),
        block_size=settings.get('block_size', 1024),
        bias=settings.get('bias', False),
        ssm_init=settings.get('ssm_init', 'legacy'),
        ssm_dt_min=settings.get('ssm_dt_min', 0.1),
        ssm_dt_max=settings.get('ssm_dt_max', 1.0),
        patch_factor=settings.get('patch_factor', 0),
        patch_residual=settings.get('patch_residual', True),
        n_retrieval=settings.get('n_retrieval', 0),
        n_attn_head=settings.get('n_attn_head', 4),
        window_size=settings.get('window_size', 128),
        n_global=settings.get('n_global', 16),
        per_head_bias=settings.get('per_head_bias', False),
        retr_stride=settings.get('retr_stride', 0),
        retr_stride_slots=settings.get('retr_stride_slots', 16),
        retr_mem_slots=settings.get('retr_mem_slots', 0),
        retr_mem_seg=settings.get('retr_mem_seg', 32),
        retr_gated=settings.get('retr_gated', False),
        n_delta=settings.get('n_delta', 0),
        delta_head=settings.get('delta_head', 4),
        delta_window=settings.get('delta_window', 0),
    )
    return Stream(cfg).to(device), 'random-init'


def _state_bytes(state) -> int:
    total = 0
    for block in state.blocks:
        for tensor in (getattr(block, 'ssm', None), getattr(block, 'conv', None)):
            if tensor is not None:
                total += tensor.numel() * tensor.element_size()
    return total


@torch.inference_mode()
def evaluate(args) -> dict:
    model, provenance = build_model(args)
    model.eval()
    device = args.device

    data_dir = os.path.join('data', args.dataset)
    val = np.memmap(os.path.join(data_dir, 'val.bin'), dtype=np.uint8, mode='r')
    if len(val) < 2:
        raise SystemExit('val.bin is empty')

    block = min(args.block_size or model.config.block_size, len(val) - 1)
    bounds_path = os.path.join(data_dir, 'bounds_val.npy')
    if not args.no_documents and os.path.exists(bounds_path):
        ranges = _bounds_ranges(bounds_path)
    else:
        ranges = None if args.no_documents else _document_ranges(val)
    if ranges is not None:
        long_docs = sum(1 for start, end in ranges if end - start >= block + 1)
        if long_docs < args.max_windows:
            print(f'warning: only {long_docs} documents are >= block_size+1 '
                  f'({block + 1} bytes); BPB is biased toward long documents. '
                  f'Use --block_size 512 for TinyStories-scale corpora.')
    starts = _window_starts(len(val), block, args.max_windows, ranges)

    batch = args.batch_size
    npred = model.config.n_predict
    nll = []
    counts = []
    correct = np.zeros(npred, dtype=np.int64)
    horizon_counts = np.zeros(npred, dtype=np.int64)
    total_targets = 0
    # Diagnostics that turn BPB into a decision: where in the window does the
    # recurrent state run out, and how much is each extra horizon worth?
    n_buckets = 8
    bucket_nll = np.zeros(n_buckets, dtype=np.float64)
    bucket_counts = np.zeros(n_buckets, dtype=np.float64)
    horizon_nll = np.zeros(npred, dtype=np.float64)
    horizon_nll_counts = np.zeros(npred, dtype=np.float64)

    for offset in range(0, len(starts), batch):
        chunk = starts[offset:offset + batch]
        xs = np.stack([np.asarray(val[s:s + block + 1], dtype=np.int64) for s in chunk])
        windows = torch.from_numpy(xs).to(device)
        x, y = windows[:, :-1], windows[:, 1:]
        logits, _ = model(x)
        logits = logits.view(x.shape[0], x.shape[1], npred, model.config.vocab_size)

        primary = logits[:, :, 0]
        per_position = F.cross_entropy(
            primary.reshape(-1, primary.shape[-1]), y.reshape(-1),
            reduction='none').view(x.shape[0], -1)
        nll.extend((per_position.sum(dim=1) / math.log(2.0)).tolist())
        counts.extend([float(per_position.shape[1])] * per_position.shape[0])
        total_targets += y.numel()

        column_nll = per_position.sum(dim=0).double().cpu().numpy() / math.log(2.0)
        edges = np.linspace(0, per_position.shape[1], n_buckets + 1).astype(int)
        for b in range(n_buckets):
            lo_i, hi_i = int(edges[b]), int(edges[b + 1])
            if hi_i > lo_i:
                bucket_nll[b] += float(column_nll[lo_i:hi_i].sum())
                bucket_counts[b] += float((hi_i - lo_i) * per_position.shape[0])

        for k in range(npred):
            valid = x.shape[1] - k
            if valid <= 0:
                continue
            head_k = logits[:, :valid, k]
            target_k = y[:, k:k + valid]
            predicted = head_k.argmax(dim=-1)
            correct[k] += int((predicted == target_k).sum())
            horizon_counts[k] += predicted.numel()
            ce_k = F.cross_entropy(
                head_k.reshape(-1, model.config.vocab_size),
                target_k.reshape(-1), reduction='sum')
            horizon_nll[k] += float(ce_k) / math.log(2.0)
            horizon_nll_counts[k] += float(target_k.numel())

    nll = np.asarray(nll, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)

    bpb = float(nll.sum() / counts.sum())
    rng = np.random.default_rng(args.seed)
    boots = []
    for _ in range(args.bootstrap):
        pick = rng.integers(0, len(nll), size=len(nll))
        boots.append(float(nll[pick].sum() / counts[pick].sum()))
    lo, hi = np.percentile(boots, [2.5, 97.5])

    acc = (correct / np.maximum(horizon_counts, 1)).tolist()
    projected = 1.0
    running = 1.0
    for k in range(1, npred):
        running *= acc[k]
        projected += running

    edges = np.linspace(0, block, n_buckets + 1).astype(int)
    bpb_by_position = [
        {'bytes': [int(edges[b]), int(edges[b + 1])],
         'bpb': (round(float(bucket_nll[b] / bucket_counts[b]), 5)
                 if bucket_counts[b] else None)}
        for b in range(n_buckets)
    ]
    bpb_by_horizon = [
        (round(float(horizon_nll[k] / horizon_nll_counts[k]), 5)
         if horizon_nll_counts[k] else None)
        for k in range(npred)
    ]
    # Late-window BPB / early-window BPB. A value well above 1 means the fixed
    # recurrent state is saturating: raise ssm_d_state before adding layers.
    first = bpb_by_position[0]['bpb']
    last = bpb_by_position[-1]['bpb']
    saturation = round(last / first, 4) if first and last else None

    _, state = model.prefill(torch.zeros(1, 1, dtype=torch.long, device=device))
    # A BPB number is only reproducible together with the data it was measured
    # on, so carry the dataset manifest (input SHA-256, seed, split sizes) in
    # every result instead of relying on the directory name.
    data_identity = None
    manifest_path = os.path.join(data_dir, 'manifest.json')
    if os.path.exists(manifest_path):
        with open(manifest_path, 'r', encoding='utf-8') as handle:
            data_identity = json.load(handle)

    return {
        'model_source': provenance,
        'device': device,
        'parameters': model.get_num_params(),
        'dataset': args.dataset,
        'data_manifest': data_identity,
        'block_size': block,
        'windows': len(starts),
        'evaluated_bytes': int(total_targets),
        'documents': len(ranges) if ranges else None,
        'bpb': round(bpb, 5),
        'bpb_ci95': [round(float(lo), 5), round(float(hi), 5)],
        'bpb_stderr': round(float(boots_std(boots)), 5),
        'top1_horizons': [round(a, 4) for a in acc],
        'bpb_by_horizon': bpb_by_horizon,
        'bpb_by_position': bpb_by_position,
        'late_over_early_bpb': saturation,
        'projected_tokens_per_speculative_round': round(projected, 4),
        'decode_state_bytes': _state_bytes(state),
        'n_predict': npred,
    }


def boots_std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    return float(np.std(values, ddof=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config/stream_light.py')
    parser.add_argument('--checkpoint', default='')
    parser.add_argument('--dataset', default='bytes')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--block_size', type=int, default=0,
                        help='0 = model config block_size')
    parser.add_argument('--max_windows', type=int, default=128)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--bootstrap', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--no-documents', action='store_true')
    parser.add_argument('--output', default='')
    args = parser.parse_args()
    if args.max_windows <= 0 or args.batch_size <= 0:
        raise SystemExit('--max_windows and --batch_size must be positive')

    result = evaluate(args)
    print(json.dumps(result, indent=2))
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as handle:
            json.dump(result, handle, indent=2)


if __name__ == '__main__':
    main()

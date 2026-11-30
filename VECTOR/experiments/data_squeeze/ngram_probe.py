"""Cheap CPU proxy for "does the squeezed corpus teach more per byte?"

The real test is a training A/B on the T4, but that costs a GPU-hour and the
answer is only useful before the 50M run starts. This is the cheapest honest
stand-in: fit a byte-level n-gram model on N bytes of each corpus and score the
same untouched validation split.

    bits/byte = -log2 p(val byte | last k bytes)

A corpus that is information-dense gives a lower number at the same N. Because
the validation file is byte-identical between arms, the comparison is
controlled: same target distribution, same budget, different training bytes.

The model is deliberately not the SSM. An n-gram model only sees k bytes of
context, so it cannot reward long-range coherence and it will understate the
cost of shredding stories. Treat the result as a lower bound on the effect and
a veto, not as a substitute for the A/B.

Implementation
--------------
Counts are stored as a sorted array of `(context << 8 | next_byte)` codes, so a
row of the conditional table is a contiguous slice found by two binary
searches. That keeps 40 MB of training text under 500 MB of RAM and makes
scoring fully vectorised.

    python ngram_probe.py --raw-root data/tinystories_quality \
        --squeezed-root data/tinystories_mask --budget 40000000
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

import squeeze_lib as S

LAMBDA = {4: 0.70, 2: 0.20}
LAMBDA_UNIFORM = 0.10


MIX = np.uint64(0x9E3779B97F4A7C15)


def context_codes(data: np.ndarray, order: int) -> np.ndarray:
    """key[t] = the `order` bytes ending at position t-1, little-endian.

    Above 7 bytes the key no longer fits once a target byte is appended, so it
    is folded to 56 bits with a multiplicative mix. Collisions at that width are
    ~1e-5 over 40M contexts, far below the sampling noise of the measurement.
    """
    n = len(data) - order
    key = np.zeros(n, dtype=np.uint64)
    for j in range(order):
        key |= data[j:j + n].astype(np.uint64) << np.uint64(8 * j)
    if order >= 7:
        key = (key * MIX) >> np.uint64(8)
    return key


def build_table(data: np.ndarray, order: int):
    key = context_codes(data, order)
    target = data[order:].astype(np.uint64)
    codes = np.sort((key << np.uint64(8)) | target)
    pair, counts = np.unique(codes, return_counts=True)
    del codes
    cumulative = np.r_[0, np.cumsum(counts, dtype=np.int64)]
    return pair, counts.astype(np.float64), cumulative


def score(data: np.ndarray, order: int, table, val: np.ndarray) -> np.ndarray:
    """Per-position probability of the observed byte under one order."""
    pair, counts, cumulative = table
    key = context_codes(val, order)
    target = val[order:].astype(np.uint64)
    base = key << np.uint64(8)

    lo = np.searchsorted(pair, base, side='left')
    hi = np.searchsorted(pair, base + np.uint64(256), side='left')
    total = cumulative[hi] - cumulative[lo]

    idx = np.searchsorted(pair, base | target, side='left')
    idx_clipped = np.minimum(idx, len(pair) - 1)
    hit = (idx < len(pair)) & (pair[idx_clipped] == (base | target))
    prob = np.where(hit & (total > 0), counts[idx_clipped] / np.maximum(total, 1), 0.0)
    return prob


def bits_per_byte(data: np.ndarray, val: np.ndarray, orders=(4, 2)) -> dict:
    tables = {k: build_table(data, k) for k in orders}
    probs = {k: score(data, k, tables[k], val) for k in orders}
    n = len(val) - max(orders)
    # Interpolation weights: the longest order carries most of the mass, the
    # shorter ones catch contexts the long order never saw, the uniform term
    # keeps the log finite.
    weights = {k: (0.65 if i == 0 else 0.25 / max(len(orders) - 1, 1))
               for i, k in enumerate(orders)}
    mixed = np.full(n, LAMBDA_UNIFORM / 256.0)
    for k in orders:
        mixed += weights[k] * probs[k][:n]
    ce = -np.mean(np.log2(np.maximum(mixed, 1e-12)))
    return {
        'bits_per_byte': round(float(ce), 4),
        'val_positions': int(n),
        'weights': {str(k): round(weights[k], 3) for k in orders},
        'orders': {str(k): round(float(-np.mean(np.log2(np.maximum(probs[k][:n], 1e-12)))), 4)
                   for k in orders},
        'coverage': {str(k): round(float((probs[k][:n] > 0).mean()), 4) for k in orders},
        'table_entries': {str(k): int(len(tables[k][0])) for k in orders},
    }


def load_bytes(root: str, budget: int) -> np.ndarray:
    data = np.memmap(Path(root) / 'train.bin', dtype=np.uint8, mode='r')
    return np.asarray(data[:min(budget, len(data))])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw-root', default=S.DEFAULT_ROOT)
    parser.add_argument('--squeezed-root', required=True)
    parser.add_argument('--budget', type=int, default=40_000_000,
                        help='training bytes per arm (equal for both)')
    parser.add_argument('--val-bytes', type=int, default=2_000_000)
    parser.add_argument('--orders', default='4,2',
                        help='comma-separated context lengths, longest first')
    parser.add_argument('--output', default='results/ngram_probe.json')
    args = parser.parse_args()

    orders = [int(x) for x in args.orders.split(',') if x.strip()]
    val_full = np.memmap(Path(args.raw_root) / 'val.bin', dtype=np.uint8, mode='r')
    val = np.asarray(val_full[:args.val_bytes])
    print(f'val {len(val):,} bytes from {args.raw_root}', flush=True)

    rows = {}
    for name, root in (('raw', args.raw_root), ('squeezed', args.squeezed_root)):
        data = load_bytes(root, args.budget)
        rows[name] = bits_per_byte(data, val, orders)
        rows[name]['train_bytes'] = int(len(data))
        print(name, json.dumps(rows[name]), flush=True)

    delta = rows['squeezed']['bits_per_byte'] - rows['raw']['bits_per_byte']
    payload = {
        'budget': args.budget,
        'val_bytes': len(val),
        'raw': rows['raw'],
        'squeezed': rows['squeezed'],
        'bits_per_byte_delta': round(float(delta), 4),
        'relative_improvement': round(float(-delta / rows['raw']['bits_per_byte']), 4),
        'verdict': 'squeezed better' if delta < -0.002 else
                   ('squeezed worse' if delta > 0.002 else 'no measurable difference'),
    }
    print(json.dumps({k: payload[k] for k in
                      ('bits_per_byte_delta', 'relative_improvement', 'verdict')},
                     indent=2))

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(f'wrote {out}')


if __name__ == '__main__':
    main()

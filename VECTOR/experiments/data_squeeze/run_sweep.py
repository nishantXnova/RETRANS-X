"""Coverage-based byte-level pruning, measured against a random-drop control.

The question this answers: at a fixed training-byte budget, does dropping
low-novelty documents buy more distinct text than dropping random documents?

Method
------
1. Hash every 32-byte window that lies wholly inside a document (stride 8).
2. Keep only the first occurrence of each hash. A document's *novelty* is the
   fraction of its windows whose hash had not appeared earlier in the corpus.
3. Sweep a threshold: keep a document iff novelty >= theta.
4. Compare, at matched byte counts, against dropping random documents.

Metrics
-------
unique_mass    distinct 32-byte windows the kept set still contains
val_coverage   fraction of held-out windows still present in the kept set
bytes          raw training bytes

A method is only useful if it moves unique_mass up and leaves val_coverage
alone at the same bytes. Otherwise it is just deleting data.

Run:
    python run_sweep.py                 # full corpus, ~5 min
    python run_sweep.py --max-bytes 200000000
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import squeeze_lib as S

WINDOW = 32
STRIDE = 8
THRESHOLDS = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def random_control(lengths: np.ndarray, target_bytes: int, seed: int = 0) -> np.ndarray:
    """Keep a uniformly random set of documents until `target_bytes` is reached."""
    order = np.random.default_rng(seed).permutation(len(lengths))
    cumulative = np.cumsum(lengths[order])
    k = int(np.searchsorted(cumulative, target_bytes)) + 1
    keep = np.zeros(len(lengths), dtype=bool)
    keep[order[:min(k, len(order))]] = True
    return keep


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default=S.DEFAULT_ROOT)
    parser.add_argument('--max-bytes', type=int, default=0,
                        help='0 = full split; otherwise truncate to this many bytes')
    parser.add_argument('--stride', type=int, default=STRIDE)
    parser.add_argument('--thresholds', default='0.5,0.6,0.7,0.8,0.85,0.9')
    parser.add_argument('--output', default='results/sweep.json')
    args = parser.parse_args()

    t_start = time.time()
    data, starts, ends = S.load_corpus(args.root, 'train')
    if args.max_bytes:
        n_docs = int(np.searchsorted(starts, args.max_bytes, side='right'))
        starts, ends = starts[:n_docs], ends[:n_docs]
        data = np.asarray(data[:int(ends[-1])])
    n_docs = len(starts)
    lengths = (ends - starts).astype(np.int64)
    total_bytes = int(lengths.sum())
    print(f'corpus: {n_docs:,} docs, {total_bytes:,} bytes', flush=True)

    t = time.time()
    pos, doc = S.shingle_positions(starts, ends, WINDOW, args.stride)
    hashes = S.shingle_hashes(data, pos, WINDOW)
    print(f'shingles: {len(hashes):,} ({time.time() - t:.1f}s)', flush=True)

    t = time.time()
    first = S.first_occurrence(hashes)
    stats = S.per_document(hashes, doc, first, n_docs)
    print(f'first occurrence ({time.time() - t:.1f}s): '
          f'{first.mean():.4f} of windows are new', flush=True)

    within = S.within_document_duplicates(hashes, doc)
    print(f"within-document duplicate fraction: "
          f"{within['within_doc_duplicate_fraction']:.5f}", flush=True)

    val_data, val_starts, val_ends = S.load_corpus(args.root, 'val')
    vpos, _ = S.shingle_positions(val_starts, val_ends, WINDOW, args.stride)
    val_hashes = S.shingle_hashes(np.asarray(val_data), vpos, WINDOW)
    print(f'val shingles: {len(val_hashes):,}', flush=True)

    base_unique = int(np.unique(hashes).size)
    rows = []

    def evaluate(name: str, keep: np.ndarray) -> dict:
        kept_bytes = int(lengths[keep].sum())
        kept_hashes = hashes[keep[doc]]
        unique = int(np.unique(kept_hashes).size)
        coverage = S.val_coverage(val_hashes, kept_hashes)
        row = {
            'name': name,
            'docs': int(keep.sum()),
            'bytes': kept_bytes,
            'byte_fraction': round(kept_bytes / total_bytes, 4),
            'unique_mass': unique,
            'unique_fraction_of_all': round(unique / base_unique, 4),
            'val_coverage': round(coverage, 5),
            'mean_doc_novelty': round(float(stats['novelty'][keep].mean()), 4),
        }
        print(json.dumps(row), flush=True)
        return row

    rows.append(evaluate('baseline', np.ones(n_docs, dtype=bool)))

    for theta in [float(x) for x in args.thresholds.split(',') if x.strip()]:
        keep = stats['novelty'] >= theta
        if not keep.any():
            continue
        rows.append(evaluate(f'coverage theta={theta:.2f}', keep))

    # Random-drop controls at the byte counts the coverage thresholds produced.
    targets = sorted({r['bytes'] for r in rows if r['name'].startswith('coverage')})
    seen = set()
    for target in targets:
        key = round(target / 5e6)
        if key in seen:
            continue
        seen.add(key)
        keep = random_control(lengths, target)
        rows.append(evaluate(f'random drop -> {target / 1e6:.0f}MB', keep))

    # Residual redundancy of the strongest non-degenerate coverage arm.
    best = max((r for r in rows if r['name'].startswith('coverage')),
               key=lambda r: r['unique_fraction_of_all'] / max(r['byte_fraction'], 1e-9))
    keep = stats['novelty'] >= float(best['name'].split('=')[1])
    kept_hashes = hashes[keep[doc]]
    residual_first = S.first_occurrence(kept_hashes)
    residual = {
        'arm': best['name'],
        'residual_duplicate_fraction': round(1.0 - float(residual_first.mean()), 5),
        'bytes': int(lengths[keep].sum()),
        'unique_mass': int(np.unique(kept_hashes).size),
    }
    print('residual:', json.dumps(residual), flush=True)

    payload = {
        'window': WINDOW,
        'stride': args.stride,
        'docs': n_docs,
        'bytes': total_bytes,
        'shingles': int(len(hashes)),
        'distinct_shingles': base_unique,
        'duplicate_fraction': round(1.0 - base_unique / len(hashes), 5),
        'within_document': within,
        'residual': residual,
        'rows': rows,
        'elapsed_seconds': round(time.time() - t_start, 1),
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(f'wrote {out} in {payload["elapsed_seconds"]:.0f}s')


if __name__ == '__main__':
    main()

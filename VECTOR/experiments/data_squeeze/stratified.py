"""Does a pruning policy keep the long tail and drop the head?

`run_sweep.py` answers "how many distinct windows survive". That is the wrong
question on its own: a corpus is redundant exactly where a pattern repeats, so
a good squeeze should drop *high-frequency* text and keep *singleton* text.

This stratifies every 32-byte window by how many times it occurs in the whole
corpus, then measures what fraction of each stratum survives a policy:

    freq 1        singletons -- the long tail, the only text that teaches
                  something the model cannot already average over
    freq 2-4      rare
    freq 5-16     common
    freq 17-64    template
    freq 65+      boilerplate

Two retention numbers are reported per stratum:

    position_retention  share of the corpus's window positions still present
    pattern_retention   share of distinct window patterns still present

A policy is worth using if singleton retention stays high while the byte count
falls. The random control shows what "no policy" looks like at the same bytes.

Everything is aggregated per *pattern* rather than per position, so the run
stays linear and never materialises a 100M-element sort of positions.

    python stratified.py --thresholds 0.5,0.7,0.8,0.85,0.9
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import squeeze_lib as S

BUCKETS = [(1, 1), (2, 4), (5, 16), (17, 64), (65, 10 ** 9)]
LABELS = ['1', '2-4', '5-16', '17-64', '65+']
CHUNK = 8_000_000


def bucket_of(freq: np.ndarray) -> np.ndarray:
    out = np.zeros(len(freq), dtype=np.int8)
    for i, (lo, hi) in enumerate(BUCKETS):
        out[(freq >= lo) & (freq <= hi)] = i
    return out


def random_control(lengths: np.ndarray, target_bytes: int, seed: int = 0) -> np.ndarray:
    order = np.random.default_rng(seed).permutation(len(lengths))
    cumulative = np.cumsum(lengths[order])
    k = int(np.searchsorted(cumulative, target_bytes)) + 1
    keep = np.zeros(len(lengths), dtype=bool)
    keep[order[:min(k, len(order))]] = True
    return keep


def pattern_survival(inv: np.ndarray, kept_positions: np.ndarray,
                     n_patterns: int) -> np.ndarray:
    """True for each pattern if any of its positions survived, in chunks."""
    alive = np.zeros(n_patterns, dtype=bool)
    for start in range(0, len(inv), CHUNK):
        stop = min(start + CHUNK, len(inv))
        chunk_keep = kept_positions[start:stop]
        if chunk_keep.any():
            alive[inv[start:stop][chunk_keep]] = True
    return alive


def retention(pattern_bucket: np.ndarray, counts: np.ndarray,
              alive: np.ndarray) -> dict:
    """Per-stratum position and pattern retention."""
    result = {}
    for i, label in enumerate(LABELS):
        sel = pattern_bucket == i
        total_positions = int(counts[sel].sum())
        kept_positions = int(counts[sel & alive].sum())
        total_patterns = int(sel.sum())
        kept_patterns = int((sel & alive).sum())
        result[label] = {
            'positions': total_positions,
            'patterns': total_patterns,
            'position_retention': round(kept_positions / total_positions, 4)
            if total_positions else 0.0,
            'pattern_retention': round(kept_patterns / total_patterns, 4)
            if total_patterns else 0.0,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default=S.DEFAULT_ROOT)
    parser.add_argument('--window', type=int, default=32)
    parser.add_argument('--stride', type=int, default=8)
    parser.add_argument('--thresholds', default='0.5,0.7,0.8,0.85,0.9')
    parser.add_argument('--max-bytes', type=int, default=0,
                        help='0 = full split; otherwise truncate to this many bytes')
    parser.add_argument('--output', default='results/stratified.json')
    args = parser.parse_args()

    data, starts, ends = S.load_corpus(args.root, 'train')
    if args.max_bytes:
        n_docs = int(np.searchsorted(starts, args.max_bytes, side='right'))
        starts, ends = starts[:n_docs], ends[:n_docs]
        data = np.asarray(data[:int(ends[-1])])
    n_docs = len(starts)
    lengths = (ends - starts).astype(np.int64)
    total_bytes = int(lengths.sum())

    pos, doc = S.shingle_positions(starts, ends, args.window, args.stride)
    hashes = S.shingle_hashes(data, pos, args.window)
    n_positions = len(hashes)
    print(f'shingles {n_positions:,}', flush=True)

    # Pattern frequency table. `counts` is indexed by pattern id.
    uniq, inv, counts = np.unique(hashes, return_inverse=True,
                                  return_counts=True)
    n_patterns = len(uniq)
    print(f'distinct patterns {n_patterns:,}', flush=True)

    # First occurrence per pattern, at position level, for document novelty.
    _, first_index = np.unique(hashes, return_index=True)
    del uniq, hashes
    first = np.zeros(n_positions, dtype=bool)
    first[first_index] = True
    del first_index

    stats = S.per_document(inv, doc, first, n_docs)
    del first
    print(f'mean doc novelty {stats["novelty"].mean():.4f}', flush=True)

    pattern_bucket = bucket_of(counts)
    population = {}
    for i, label in enumerate(LABELS):
        sel = pattern_bucket == i
        population[label] = {
            'positions': int(counts[sel].sum()),
            'position_fraction': round(float(counts[sel].sum()) / n_positions, 4),
            'patterns': int(sel.sum()),
            'pattern_fraction': round(float(sel.sum()) / n_patterns, 4),
        }

    rows = []

    def add_row(policy: str, keep: np.ndarray) -> dict:
        kept_positions = keep[doc]
        alive = pattern_survival(inv, kept_positions, n_patterns)
        kept_bytes = int(lengths[keep].sum())
        row = {
            'policy': policy,
            'docs': int(keep.sum()),
            'bytes': kept_bytes,
            'byte_fraction': round(kept_bytes / total_bytes, 4),
            'unique_mass_fraction': round(float(alive.sum()) / n_patterns, 4),
            'retention': retention(pattern_bucket, counts, alive),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
        return row

    add_row('baseline', np.ones(n_docs, dtype=bool))

    for theta in [float(x) for x in args.thresholds.split(',') if x.strip()]:
        keep = stats['novelty'] >= theta
        if not keep.any():
            continue
        add_row(f'coverage theta={theta:.2f}', keep)

    # Random control at each coverage arm's byte count, deduplicated by 5 MB.
    seen = set()
    for row in list(rows):
        if not row['policy'].startswith('coverage'):
            continue
        key = round(row['bytes'] / 5e6)
        if key in seen:
            continue
        seen.add(key)
        add_row(f"random -> {row['bytes'] / 1e6:.0f}MB",
                random_control(lengths, row['bytes']))

    payload = {
        'window': args.window,
        'stride': args.stride,
        'docs': n_docs,
        'bytes': total_bytes,
        'shingles': n_positions,
        'patterns': n_patterns,
        'population': population,
        'rows': rows,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(f'wrote {out}')


if __name__ == '__main__':
    main()

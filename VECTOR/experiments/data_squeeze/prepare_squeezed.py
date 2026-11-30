"""Materialise a squeezed corpus as a drop-in dataset directory.

Every policy here is a *document* predicate, so the output keeps the same
contract as `data/prepare_quality.py`: concatenated documents, an (n_docs, 2)
bounds array, no separators. `train.py`, `eval_stream.py` and the packing
loader then work unchanged.

The validation split is copied byte-for-byte, so two arms evaluated against the
same directory are comparable by construction.

Policies
--------
none        copy the training split (baseline / control)
novelty     keep documents whose 32-byte shingle novelty >= --threshold
structural  keep documents that look like complete stories (see doc_features)
random      keep a uniform random --fraction of documents (matched-bytes control)
combined    structural AND novelty

    python prepare_squeezed.py --policy structural --out data/tinystories_struct
    python prepare_squeezed.py --policy novelty --threshold 0.85 --out data/tinystories_nov85
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import squeeze_lib as S

TERMINAL = set(b'.!?"\')')


def novelty_mask(data, starts, ends, threshold: float, stride: int,
                 window: int) -> np.ndarray:
    pos, doc = S.shingle_positions(starts, ends, window, stride)
    hashes = S.shingle_hashes(data, pos, window)
    first = S.first_occurrence(hashes)
    stats = S.per_document(hashes, doc, first, len(starts))
    return stats['novelty'] >= threshold


def structural_mask(data, starts, ends, min_length: int,
                    max_run_fraction: float) -> np.ndarray:
    keep = np.zeros(len(starts), dtype=bool)
    for i, (start, end) in enumerate(zip(starts, ends)):
        chunk = bytes(data[int(start):int(end)])
        stripped = chunk.rstrip()
        if len(stripped) < min_length:
            continue
        if not stripped or stripped[-1] not in TERMINAL:
            continue
        # Degenerate byte loops: one value for >= max_run_fraction of the doc.
        arr = np.frombuffer(chunk, dtype=np.uint8)
        if arr.size > 1:
            change = np.flatnonzero(arr[1:] != arr[:-1])
            runs = np.diff(np.concatenate(([-1], change, [arr.size - 1])))
            if runs.size and runs.max() >= max_run_fraction * arr.size:
                continue
        keep[i] = True
    return keep


def write_dataset(data, starts, ends, keep: np.ndarray, root: str,
                  out_dir: str) -> dict:
    n_docs = len(starts)
    if keep.shape != (n_docs,):
        raise SystemExit(f'keep mask has shape {keep.shape}, expected ({n_docs},)')

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    kept = np.flatnonzero(keep)
    lengths = (ends - starts).astype(np.int64)
    total = int(lengths[keep].sum())

    # Stream the kept documents into the new train.bin so peak RAM stays at one
    # document rather than the whole corpus.
    new_bounds = np.zeros((len(kept), 2), dtype=np.int64)
    with open(out / 'train.bin', 'wb') as handle:
        offset = 0
        for row, doc in enumerate(kept):
            chunk = bytes(data[int(starts[doc]):int(ends[doc])])
            handle.write(chunk)
            new_bounds[row] = (offset, offset + len(chunk))
            offset += len(chunk)
    np.save(out / 'bounds_train.npy', new_bounds)

    for name in ('val.bin', 'bounds_val.npy'):
        shutil.copy2(os.path.join(root, name), out / name)

    manifest = {
        'format': 'stream-squeezed-v1',
        'source': str(Path(root).resolve()),
        'policy': None,  # filled by caller
        'train_docs': int(len(kept)),
        'train_bytes': total,
        'val_docs': int(len(np.load(out / 'bounds_val.npy'))),
        'val_bytes': int(os.path.getsize(out / 'val.bin')),
        'dropped_docs': int(n_docs - len(kept)),
        'kept_fraction': round(len(kept) / n_docs, 6),
        'byte_fraction': round(total / int(lengths.sum()), 6),
        'created_utc': datetime.now(timezone.utc).isoformat(),
    }
    np.save(out / 'keep_mask.npy', keep)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default=S.DEFAULT_ROOT)
    parser.add_argument('--out', required=True)
    parser.add_argument('--policy', default='structural',
                        choices=['none', 'novelty', 'structural', 'random', 'combined'])
    parser.add_argument('--threshold', type=float, default=0.85,
                        help='novelty policy: minimum 32-byte shingle novelty')
    parser.add_argument('--fraction', type=float, default=1.0,
                        help='random policy: fraction of documents to keep')
    parser.add_argument('--min-length', type=int, default=200)
    parser.add_argument('--max-run-fraction', type=float, default=0.05)
    parser.add_argument('--stride', type=int, default=8)
    parser.add_argument('--window', type=int, default=32)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max-bytes', type=int, default=0,
                        help='0 = full split; otherwise truncate to this many bytes')
    args = parser.parse_args()

    data, starts, ends = S.load_corpus(args.root, 'train')
    if args.max_bytes:
        n_docs = int(np.searchsorted(starts, args.max_bytes, side='right'))
        starts, ends = starts[:n_docs], ends[:n_docs]
        data = np.asarray(data[:int(ends[-1])])
    n_docs = len(starts)
    print(f'corpus: {n_docs:,} docs, {int((ends - starts).sum()):,} bytes', flush=True)

    if args.policy == 'none':
        keep = np.ones(n_docs, dtype=bool)
    elif args.policy == 'random':
        rng = np.random.default_rng(args.seed)
        keep = rng.random(n_docs) < args.fraction
    elif args.policy == 'structural':
        keep = structural_mask(data, starts, ends, args.min_length,
                               args.max_run_fraction)
    else:
        keep = novelty_mask(data, starts, ends, args.threshold,
                            args.stride, args.window)
        if args.policy == 'combined':
            keep &= structural_mask(data, starts, ends, args.min_length,
                                    args.max_run_fraction)

    print(f'policy={args.policy}: keep {int(keep.sum()):,} / {n_docs:,} docs '
          f'({int((ends - starts)[keep].sum()):,} bytes)', flush=True)

    manifest = write_dataset(data, starts, ends, keep, args.root, args.out)
    manifest['policy'] = {
        'name': args.policy,
        'threshold': args.threshold,
        'fraction': args.fraction,
        'min_length': args.min_length,
        'max_run_fraction': args.max_run_fraction,
        'window': args.window,
        'stride': args.stride,
        'seed': args.seed,
    }
    with open(Path(args.out) / 'manifest.json', 'w', encoding='utf-8') as handle:
        json.dump(manifest, handle, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()

"""Packed document windows for byte-level training.

The per-document sampler pads any document shorter than `block_size` with
zeros.  TinyStories documents have a median length of ~787 bytes, so at
`block_size=2048` more than half of every batch is padding, and at 4096/16K
almost all of it is.  That padding is not free: the SSM still runs over it and
the zero byte is a real input value.

`pack_windows` instead fills the whole window with consecutive bytes and masks
the *targets* that cross a document boundary with -1.  The loss then ignores
cross-document predictions while every position carries real text.  This is
standard packed-sequence pretraining; it does not leak across the train/val
split because the split is already two separate files.
"""

from __future__ import annotations

import numpy as np


def pack_windows(data: np.ndarray, bounds: np.ndarray, starts,
                 block_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Build (x, y) windows that span documents with boundary-masked targets.

    Args:
        data: uint8 memmap/array of the concatenated split.
        bounds: (n_docs, 2) int64 [start, end) offsets, sorted by start.
        starts: iterable of window start offsets.
        block_size: number of predicted positions per window.

    Returns:
        xs: (n, block_size) int64 inputs.
        ys: (n, block_size) int64 targets, -1 where the target crosses a
            document boundary (or falls outside the split).
    """
    starts = np.asarray([int(s) for s in starts], dtype=np.int64)
    if len(starts) == 0:
        empty = np.zeros((0, block_size), dtype=np.int64)
        return empty, empty.copy()

    bounds = np.asarray(bounds, dtype=np.int64)
    if bounds.ndim != 2 or bounds.shape[1] != 2:
        raise ValueError('bounds must be an (n_docs, 2) array')
    doc_starts = bounds[:, 0]
    if np.any(doc_starts[1:] < doc_starts[:-1]):
        raise ValueError('bounds must be sorted by document start')

    rows = len(starts)
    xs = np.zeros((rows, block_size), dtype=np.int64)
    ys = np.full((rows, block_size), -1, dtype=np.int64)
    length = int(len(data))

    for row, start in enumerate(starts.tolist()):
        end = min(start + block_size + 1, length)
        chunk = np.asarray(data[start:end]).astype(np.int64)
        w = len(chunk)
        if w < 2:
            continue
        xs[row, :w - 1] = chunk[:-1]
        ys[row, :w - 1] = chunk[1:]

    # Mask only the targets that predict the first byte of a new document.
    # A window spans ~2-3 documents at TinyStories' ~880-byte mean, so
    # enumerating the boundaries is far cheaper than classifying all positions
    # (the previous version ran a searchsorted over block_size+1 positions per
    # row, which dominated the loader at ~3.3 ms/step).
    lo = np.searchsorted(doc_starts, starts, side='right')
    hi = np.searchsorted(doc_starts, starts + block_size, side='right')
    for row in range(rows):
        base = int(starts[row])
        for j in range(int(lo[row]), int(hi[row])):
            offset = int(doc_starts[j]) - base - 1   # index of the boundary target
            if 0 <= offset < block_size:
                ys[row, offset] = -1

    return xs, ys

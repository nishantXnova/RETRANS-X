"""Byte-level redundancy measurement for a document-bounded corpus.

Everything here works on raw bytes, not tokens, because the model is
byte-level: a "duplicate" is a duplicated 32-byte window, whatever words it
contains.

The core primitive is an exact first-occurrence mask over shingle hashes:

    order the shingles by hash, keep the earliest index of each hash

which is O(n log n) and fully vectorised. It answers "is this 32-byte window
the first time the corpus has said this?" for every position at once, which is
what a coverage-based dedup needs and what a tokeniser-based pipeline cannot
express.

Memory is the only constraint. 792 MB of text at stride 8 is ~99M shingles;
hashes are folded to uint32 before `np.unique` so the peak stays near 2 GB.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

_VECTOR_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = str(_VECTOR_ROOT / 'data' / 'tinystories_quality')


def load_corpus(root: str = DEFAULT_ROOT, split: str = 'train'):
    """Return (memmap bytes, starts int64, ends int64) for a prepared split."""
    data = np.memmap(os.path.join(root, f'{split}.bin'), dtype=np.uint8, mode='r')
    bounds = np.load(os.path.join(root, f'bounds_{split}.npy'))
    if bounds.ndim != 2 or bounds.shape[1] != 2:
        raise ValueError(f'{split} bounds are not an (n_docs, 2) array')
    return data, bounds[:, 0].astype(np.int64), bounds[:, 1].astype(np.int64)


def _hash_multipliers(window: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Odd, large multipliers: additive hashing over a random basis. Stride and
    # window share factors, so a plain polynomial hash would collide more than
    # its bit width suggests.
    return (rng.integers(1, 2 ** 62, window, dtype=np.uint64) | np.uint64(1))


def shingle_positions(starts: np.ndarray, ends: np.ndarray, window: int,
                      stride: int) -> tuple[np.ndarray, np.ndarray]:
    """Shingle start offsets that lie wholly inside one document.

    Windows that straddle a document boundary are dropped: they are artefacts
    of concatenation and would create phantom duplicates.
    """
    total = int(ends[-1])
    pos = np.arange(0, max(total - window + 1, 0), stride, dtype=np.int64)
    doc = np.searchsorted(starts, pos, side='right') - 1
    inside = (doc >= 0) & (pos + window <= ends[np.maximum(doc, 0)])
    return pos[inside].astype(np.int32), doc[inside].astype(np.int32)


def shingle_hashes(data: np.ndarray, pos: np.ndarray, window: int,
                   seed: int = 0) -> np.ndarray:
    """uint32 hash per shingle, folded down from a 64-bit additive hash."""
    mult = _hash_multipliers(window, seed)
    h = np.zeros(len(pos), dtype=np.uint64)
    for j in range(window):
        # uint8 -> uint64 gather, then a wide multiply. Wraparound is intended.
        h += data[pos + j].astype(np.uint64) * mult[j]
    return ((h >> np.uint64(32)) ^ h).astype(np.uint32)


def first_occurrence(hashes: np.ndarray) -> np.ndarray:
    """True where this shingle's hash has not appeared earlier in the array."""
    _, first_index = np.unique(hashes, return_index=True)
    mask = np.zeros(len(hashes), dtype=bool)
    mask[first_index] = True
    return mask


def per_document(hashes: np.ndarray, doc: np.ndarray, first: np.ndarray,
                 n_docs: int) -> dict:
    """Aggregate shingle-level stats to document level, without a Python loop."""
    counts = np.bincount(doc, minlength=n_docs).astype(np.float64)
    novel = np.bincount(doc[first], minlength=n_docs).astype(np.float64)
    novelty = np.divide(novel, counts, out=np.zeros_like(novel), where=counts > 0)
    return {'counts': counts, 'novel': novel, 'novelty': novelty}


def within_document_duplicates(hashes: np.ndarray, doc: np.ndarray) -> dict:
    """How much redundancy survives even if you dedup across documents.

    A (doc, hash) pair that repeats inside one document is exact repeated text
    -- template paragraphs, runaway loops. That redundancy cannot be fixed by
    dropping whole documents.
    """
    key = doc.astype(np.uint64) * np.uint64(1 << 32) + hashes.astype(np.uint64)
    distinct_pairs = int(np.unique(key).size)
    return {
        'shingles': int(len(key)),
        'distinct_pairs': distinct_pairs,
        'within_doc_duplicate_fraction': 1.0 - distinct_pairs / max(len(key), 1),
    }


def unique_mass(hashes: np.ndarray, keep_docs: np.ndarray, doc: np.ndarray) -> int:
    """Number of distinct shingle hashes in the kept documents."""
    mask = keep_docs[doc]
    return int(np.unique(hashes[mask]).size)


def val_coverage(val_hashes: np.ndarray, train_hashes: np.ndarray) -> float:
    """Fraction of held-out shingles that appear in the training set.

    This is the safety metric for any dedup: pruning is only acceptable if the
    kept corpus still covers the same held-out n-grams. `np.isin` on sorted
    arrays is a merge, not a hash join, so it stays linear.
    """
    if val_hashes.size == 0:
        return 0.0
    train_sorted = np.sort(train_hashes)
    idx = np.searchsorted(train_sorted, val_hashes)
    idx = np.clip(idx, 0, train_sorted.size - 1)
    return float(np.mean(train_sorted[idx] == val_hashes))

"""Tests for the byte-level first-occurrence mask.

The mask is the one part of the squeeze pipeline whose correctness is a
*claim* rather than a measurement: every distinct window in the corpus must
survive verbatim. These tests pin the interval algebra that claim depends on.

    python -m pytest test_byte_mask.py -q
"""

from __future__ import annotations

import numpy as np

from byte_mask import kept_runs, mask_corpus


def corpus(*docs: bytes):
    lengths = [len(d) for d in docs]
    ends = np.cumsum(lengths).astype(np.int64)
    starts = np.r_[0, ends[:-1]].astype(np.int64)
    return np.frombuffer(b''.join(docs), dtype=np.uint8), starts, ends


def test_kept_runs_merges_touching_intervals():
    pos = np.array([0, 8, 16, 64], dtype=np.int32)
    first = np.array([True, True, True, True])
    doc = np.zeros(4, dtype=np.int32)
    runs, group_start = kept_runs(pos, first, doc, window=32, stride=8)
    # 0..48 merges, then a separate run at 64; each is dilated by `stride`.
    assert runs.tolist() == [[0, 56], [56, 104]]
    assert group_start.tolist() == [0, 3]


def test_kept_runs_never_merges_across_documents():
    # Two documents that happen to be byte-adjacent; the mask must not join
    # them, or the output would contain a sentence that never existed.
    pos = np.array([0, 8, 32, 40], dtype=np.int32)
    first = np.ones(4, dtype=bool)
    doc = np.array([0, 0, 1, 1], dtype=np.int32)
    runs, group_start = kept_runs(pos, first, doc, window=32, stride=8)
    assert len(runs) == 2
    assert group_start.tolist() == [0, 2]


def test_min_hole_fills_short_gaps():
    pos = np.array([0, 8, 64, 72], dtype=np.int32)
    first = np.ones(4, dtype=bool)
    doc = np.zeros(4, dtype=np.int32)
    # Gap between the 0..40 run and the 64..104 run is 24 bytes.
    split, _ = kept_runs(pos, first, doc, window=32, stride=8, min_hole=0)
    joined, _ = kept_runs(pos, first, doc, window=32, stride=8, min_hole=64)
    assert len(split) == 2
    assert len(joined) == 1


def test_second_copy_of_a_document_is_dropped():
    doc = (b'A short story about a cat. ' * 8)
    data, starts, ends = corpus(doc, doc)
    result = mask_corpus(data, starts, ends, window=16, stride=8)
    summary = result['summary']
    assert summary['docs_fully_kept'] == 1
    assert summary['byte_fraction'] < 0.55


def test_distinct_documents_are_untouched():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, 200, dtype=np.uint8).tobytes()
    b = rng.integers(0, 256, 200, dtype=np.uint8).tobytes()
    data, starts, ends = corpus(a, b)
    result = mask_corpus(data, starts, ends, window=16, stride=8)
    summary = result['summary']
    assert summary['docs_fully_kept'] == 2
    assert summary['byte_fraction'] == 1.0


def test_runs_are_inside_their_document():
    a = b'One day a girl found a needle. ' * 6
    b = b'One day a boy found a coin. ' * 6
    data, starts, ends = corpus(a, b)
    result = mask_corpus(data, starts, ends, window=16, stride=8)
    runs, doc_of_run = result['runs'], result['doc_of_run']
    assert len(runs) == len(doc_of_run)
    assert (runs[:, 0] >= starts[doc_of_run]).all()
    assert (runs[:, 1] <= ends[doc_of_run]).all()
    # Runs come out sorted and non-overlapping, which the writer relies on.
    assert (np.diff(runs[:, 0]) > 0).all()


if __name__ == '__main__':
    # pytest is not installed in the training venv; this keeps the file runnable.
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print(f'ok  {name}')

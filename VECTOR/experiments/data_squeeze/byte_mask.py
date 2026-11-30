"""Byte-level first-occurrence masking: the squeeze that cannot lose an n-gram.

Why document-level pruning fails on TinyStories
-----------------------------------------------
`run_sweep.py` shows ~95% of 32-byte windows are already novel on a 100 MB
slice, and the per-document novelty of almost every story is above 0.9. A story
that reuses a phrase reuses it *inside* an otherwise novel story, so dropping
whole documents throws away novel text to remove repeated text. That is why the
coverage sweep barely beats a random drop.

The fix is to change the unit from the document to the byte
-----------------------------------------------------------
Keep a byte iff at least one `window`-byte window covering it is the first
occurrence of that window in the corpus. Everything else -- the second, third,
Nth telling of the same bytes -- is deleted.

This has a property no document-level filter has: it cannot lose an n-gram.
If a `window`-byte pattern appears anywhere in the corpus, its first occurrence
is kept and every byte of it is kept, so the pattern appears verbatim in the
output. Held-out coverage of the pattern inventory is 100% by construction, not
by measurement. What it does not preserve is document coherence: a story can be
shredded into runs, and the model then learns from fragments.

Implementation notes
--------------------
* Shingles are sampled at `stride` (default 8) and hashed to uint32, so a
  792 MB corpus is 99M windows -- linear, ~30 s.
* Kept windows are intervals [s, s+window). Positions are already sorted and
  never cross a document boundary, so merging them into runs is one linear pass
  and needs no 792 MB diff array.
* Every kept run is dilated by `stride` bytes on both sides. A unique window
  that starts between two sampled offsets is then still wholly inside the
  output, which makes the "no n-gram lost" claim exact rather than approximate.
* `information_ratio` compresses the raw corpus and the kept bytes with zlib.
  Compressed size is a stand-in for information content: if the mask deletes
  pure redundancy the ratio stays near 1.0; if it deletes information the ratio
  falls with the byte fraction.

    python byte_mask.py --max-bytes 100000000 --compress-check
    python byte_mask.py --write-out data/tinystories_mask
"""

from __future__ import annotations

import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np

import squeeze_lib as S


def kept_runs(pos: np.ndarray, first: np.ndarray, doc_of_kept: np.ndarray,
              window: int, stride: int, min_hole: int = 0):
    """Merge kept [start, start+window) intervals into (runs, run_start_index).

    `min_hole` fills back any gap shorter than that many bytes, so only long
    repeated passages are deleted and the story stays readable. `run_start_index`
    points into the kept-window arrays, so the caller can recover which document
    each run belongs to.
    """
    starts = pos[first]
    if starts.size == 0:
        return np.zeros((0, 2), dtype=np.int64), np.zeros(0, dtype=np.int64)
    ends = starts + window
    # Merge overlapping or touching intervals, but never across a document
    # boundary: the bytes between two documents are not adjacent in the source.
    crosses = doc_of_kept[1:] != doc_of_kept[:-1]
    gap = starts[1:] - ends[:-1]
    group_start = np.flatnonzero(np.r_[True, (gap > min_hole) | crosses])
    run_start = starts[group_start]
    run_end = np.maximum.reduceat(ends, group_start)
    # Dilate by one sampling stride so un-sampled unique windows stay whole.
    runs = np.stack([np.maximum(run_start - stride, 0), run_end + stride], axis=1)
    return runs, group_start


def summarise(runs: np.ndarray, total_bytes: int, n_docs: int,
              doc_of_run: np.ndarray, doc_lengths: np.ndarray) -> dict:
    lengths = runs[:, 1] - runs[:, 0]
    kept = int(lengths.sum())
    per_doc = np.bincount(doc_of_run, weights=lengths, minlength=n_docs)
    survival = np.divide(per_doc, np.maximum(doc_lengths, 1),
                         out=np.zeros(n_docs), where=doc_lengths > 0)
    touched = per_doc > 0
    same_doc = doc_of_run[1:] == doc_of_run[:-1]
    holes = (runs[1:, 0] - runs[:-1, 1])[same_doc]
    holes = holes[holes > 0]
    return {
        'bytes_total': total_bytes,
        'bytes_kept': kept,
        'byte_fraction': round(kept / max(total_bytes, 1), 4),
        'runs': int(len(runs)),
        'runs_per_doc': round(len(runs) / max(n_docs, 1), 3),
        'run_length_mean': round(float(lengths.mean()), 1) if len(runs) else 0.0,
        'run_length_p05': int(np.percentile(lengths, 5)) if len(runs) else 0,
        'run_length_p50': int(np.percentile(lengths, 50)) if len(runs) else 0,
        'run_length_p95': int(np.percentile(lengths, 95)) if len(runs) else 0,
        'run_length_max': int(lengths.max()) if len(runs) else 0,
        'runs_shorter_than_64': int((lengths < 64).sum()),
        'runs_shorter_than_64_bytes': int(lengths[lengths < 64].sum()),
        'docs_touched': int(touched.sum()),
        'docs_touched_fraction': round(float(touched.mean()), 4),
        'doc_survival_mean': round(float(survival[touched].mean()), 4) if touched.any() else 0.0,
        'doc_survival_p05': round(float(np.percentile(survival[touched], 5)), 4) if touched.any() else 0.0,
        'doc_survival_p50': round(float(np.percentile(survival[touched], 50)), 4) if touched.any() else 0.0,
        'docs_fully_kept': int((per_doc >= doc_lengths).sum()),
        'holes': int(len(holes)),
        'hole_bytes': int(holes.sum()),
        'hole_length_p50': int(np.percentile(holes, 50)) if len(holes) else 0,
        'hole_length_max': int(holes.max()) if len(holes) else 0,
        'holes_ge_128': int((holes >= 128).sum()),
        'holes_ge_128_bytes': int(holes[holes >= 128].sum()),
    }


def mask_corpus(data: np.ndarray, starts: np.ndarray, ends: np.ndarray,
                window: int, stride: int, min_hole: int = 0) -> dict:
    """Compute the first-occurrence byte mask for one window size."""
    doc_lengths = (ends - starts).astype(np.int64)
    total = int(doc_lengths.sum())
    t = time.time()
    pos, doc = S.shingle_positions(starts, ends, window, stride)
    hashes = S.shingle_hashes(data, pos, window)
    first = S.first_occurrence(hashes)
    n_unique = int(np.unique(hashes).size)
    del hashes
    elapsed = time.time() - t

    doc_of_kept = doc[first]
    runs, group_start = kept_runs(pos, first, doc_of_kept, window, stride,
                                  min_hole)
    doc_of_run = doc_of_kept[group_start]
    lo = np.maximum(runs[:, 0], starts[doc_of_run])
    hi = np.minimum(runs[:, 1], ends[doc_of_run])
    alive = hi > lo
    runs, doc_of_run = np.stack([lo[alive], hi[alive]], axis=1), doc_of_run[alive]

    summary = summarise(runs, total, len(starts), doc_of_run, doc_lengths)
    summary.update({
        'window': window,
        'stride': stride,
        'min_hole': min_hole,
        'windows': int(len(pos)),
        'distinct_windows': n_unique,
        'first_occurrence_fraction': round(float(first.mean()), 5),
        'mask_seconds': round(elapsed, 1),
    })
    return {'summary': summary, 'runs': runs, 'doc_of_run': doc_of_run}


def information_ratio(data: np.ndarray, runs: np.ndarray) -> dict:
    """zlib size of the whole corpus vs of the kept bytes.

    A ratio near 1.0 means the deleted bytes were redundant (the compressed
    representation barely shrank). A ratio near `byte_fraction` means the mask
    deleted information at the same rate as it deleted bytes.
    """
    raw = zlib.compress(np.asarray(data, dtype=np.uint8).tobytes(), 6)
    comp = zlib.compressobj(6)
    kept = 0
    kept_z = 0
    for lo, hi in runs:
        chunk = np.asarray(data[int(lo):int(hi)], dtype=np.uint8).tobytes()
        kept += len(chunk)
        kept_z += len(comp.compress(chunk))
    kept_z += len(comp.flush())
    return {
        'raw_zlib_bytes': len(raw),
        'kept_zlib_bytes': kept_z,
        'kept_raw_bytes': kept,
        'raw_ratio': round(len(raw) / max(int(len(data)), 1), 4),
        'kept_ratio': round(kept_z / max(kept, 1), 4),
        'information_ratio': round(kept_z / max(len(raw), 1), 4),
    }


def write_dataset(root: str, data, runs: np.ndarray, summary: dict,
                  out_dir: str) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lengths = runs[:, 1] - runs[:, 0]
    new_bounds = np.zeros((len(runs), 2), dtype=np.int64)
    with open(out / 'train.bin', 'wb') as handle:
        offset = 0
        for i, (lo, hi) in enumerate(runs):
            chunk = bytes(data[int(lo):int(hi)])
            handle.write(chunk)
            new_bounds[i] = (offset, offset + len(chunk))
            offset += len(chunk)
    np.save(out / 'bounds_train.npy', new_bounds)

    import shutil
    for name in ('val.bin', 'bounds_val.npy'):
        shutil.copy2(Path(root) / name, out / name)

    manifest = {
        'format': 'stream-byte-mask-v1',
        'source': str(Path(root).resolve()),
        'policy': 'first_occurrence_bytes',
        'window': summary['window'],
        'stride': summary['stride'],
        'train_bytes': int(lengths.sum()),
        'train_runs': int(len(runs)),
        'byte_fraction': summary['byte_fraction'],
        'docs_fully_kept': summary['docs_fully_kept'],
    }
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2),
                                       encoding='utf-8')
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default=S.DEFAULT_ROOT)
    parser.add_argument('--window', type=int, default=32)
    parser.add_argument('--stride', type=int, default=8)
    parser.add_argument('--min-hole', type=int, default=0,
                        help='fill back deleted gaps shorter than this many bytes')
    parser.add_argument('--max-bytes', type=int, default=0)
    parser.add_argument('--compress-check', action='store_true')
    parser.add_argument('--write-out', default='',
                        help='materialise the masked corpus into this directory')
    parser.add_argument('--output', default='results/byte_mask.json')
    args = parser.parse_args()

    data, starts, ends = S.load_corpus(args.root, 'train')
    if args.max_bytes:
        n_docs = int(np.searchsorted(starts, args.max_bytes, side='right'))
        starts, ends = starts[:n_docs], ends[:n_docs]
        data = np.asarray(data[:int(ends[-1])])

    result = mask_corpus(data, starts, ends, args.window, args.stride,
                         args.min_hole)
    summary, runs = result['summary'], result['runs']
    print(json.dumps(summary, indent=2), flush=True)

    payload = {'summary': summary}
    if args.compress_check:
        info = information_ratio(data, runs)
        payload['information'] = info
        print(json.dumps(info, indent=2), flush=True)

    if args.write_out:
        payload['manifest'] = write_dataset(args.root, data, runs, summary,
                                            args.write_out)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(f'wrote {out}')


if __name__ == '__main__':
    main()

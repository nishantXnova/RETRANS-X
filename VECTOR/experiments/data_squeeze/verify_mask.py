"""Check that a materialised mask really preserves every distinct window.

The claim of `byte_mask.py` is structural, so it should be verified
structurally rather than by re-measuring a proxy:

1. every first-occurrence window [s, s+w) lies inside exactly one written run
2. the bytes of a sampled run in the output file equal the source bytes
3. `bounds_train.npy` is contiguous and matches the file size
4. the copied validation split is byte-identical to the source

Together these imply that any window that existed in the source still exists
verbatim in the output. That is the whole point of the method.

    python verify_mask.py --max-bytes 50000000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

import squeeze_lib as S
from byte_mask import mask_corpus, write_dataset


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default=S.DEFAULT_ROOT)
    parser.add_argument('--window', type=int, default=32)
    parser.add_argument('--stride', type=int, default=8)
    parser.add_argument('--min-hole', type=int, default=0)
    parser.add_argument('--max-bytes', type=int, default=50_000_000)
    parser.add_argument('--samples', type=int, default=5000)
    parser.add_argument('--keep', default='',
                        help='write the masked dataset here instead of a temp dir')
    args = parser.parse_args()

    data, starts, ends = S.load_corpus(args.root, 'train')
    if args.max_bytes:
        n_docs = int(np.searchsorted(starts, args.max_bytes, side='right'))
        starts, ends = starts[:n_docs], ends[:n_docs]
        data = np.asarray(data[:int(ends[-1])])

    result = mask_corpus(data, starts, ends, args.window, args.stride,
                         args.min_hole)
    runs, summary = result['runs'], result['summary']

    out = Path(args.keep) if args.keep else Path(tempfile.mkdtemp(prefix='mask_'))
    manifest = write_dataset(args.root, data, runs, summary, str(out))

    # 1. Every first-occurrence window sits inside one run.
    pos, doc = S.shingle_positions(starts, ends, args.window, args.stride)
    hashes = S.shingle_hashes(data, pos, args.window)
    first = S.first_occurrence(hashes)
    kept_starts = pos[first]
    idx = np.searchsorted(runs[:, 0], kept_starts, side='right') - 1
    inside = (idx >= 0) & (runs[np.maximum(idx, 0), 1] >= kept_starts + args.window)
    # A window may also be covered by an earlier, longer run.
    if not inside.all():
        # Fall back to a doc-bounded linear check for the stragglers only.
        bad = np.flatnonzero(~inside)
        for j in bad:
            s = int(kept_starts[j])
            d = int(doc[first][j])
            covered = ((runs[:, 0] <= s) & (runs[:, 1] >= s + args.window)
                       & (runs[:, 0] >= starts[d]) & (runs[:, 1] <= ends[d]))
            inside[j] = bool(covered.any())
    windows_preserved = float(inside.mean())

    # 2. Sampled runs are byte-identical in the output file.
    rng = np.random.default_rng(0)
    pick = rng.choice(len(runs), size=min(args.samples, len(runs)), replace=False)
    written = np.memmap(out / 'train.bin', dtype=np.uint8, mode='r')
    bounds = np.load(out / 'bounds_train.npy')
    mismatch = 0
    for i in pick:
        src = np.asarray(data[int(runs[i, 0]):int(runs[i, 1])])
        dst = np.asarray(written[int(bounds[i, 0]):int(bounds[i, 1])])
        if not np.array_equal(src, dst):
            mismatch += 1

    # 3. Bounds are contiguous and cover the file.
    contiguous = bool(np.array_equal(bounds[1:, 0], bounds[:-1, 1]))
    file_size = (out / 'train.bin').stat().st_size
    bounds_match = bool(int(bounds[-1, 1]) == file_size and int(bounds[0, 0]) == 0)

    # 4. Validation split untouched.
    val_identical = (sha256(Path(args.root) / 'val.bin')
                     == sha256(out / 'val.bin'))

    report = {
        'summary': summary,
        'windows_checked': int(len(kept_starts)),
        'windows_preserved_fraction': round(windows_preserved, 6),
        'runs_byte_checked': int(len(pick)),
        'runs_byte_mismatch': mismatch,
        'bounds_contiguous': contiguous,
        'bounds_match_file': bounds_match,
        'val_byte_identical': val_identical,
        'output': str(out),
        'manifest': manifest,
    }
    print(json.dumps(report, indent=2))
    ok = (windows_preserved == 1.0 and mismatch == 0 and contiguous
          and bounds_match and val_identical)
    print('PASS' if ok else 'FAIL')
    if not ok:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

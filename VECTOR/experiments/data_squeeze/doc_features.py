"""Per-document structural audit: what the dedup pass cannot see.

The 32-byte coverage experiment shows how much text is *repeated*. This one
asks the complementary question: how much text is *broken*?

TinyStories documents are separated on `<|endoftext|>`; if the splitter or the
source cut a story mid-sentence, the document ends without terminal
punctuation. Those bytes still cost training compute but teach the model that
sentences stop in the middle of a word, which is exactly the failure mode you
see in samples.

All features are byte-level and computed without a tokeniser, so they apply
unchanged to any corpus this pipeline accepts.

    python doc_features.py --sample 200000
    python doc_features.py            # full split, ~3 min
"""

from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np

import squeeze_lib as S

TERMINAL = set(b'.!?"\')')
SUSPICIOUS_ENDINGS = set(b',;:-_/\\')


def features_for_doc(chunk: bytes) -> dict:
    n = len(chunk)
    arr = np.frombuffer(chunk, dtype=np.uint8)
    stripped = chunk.rstrip()
    last = stripped[-1:] if stripped else b''
    counts = np.bincount(arr, minlength=256)

    # Longest run of one byte value: degenerate loops survive a duplicate check
    # because they are not long enough to be a duplicated document.
    if n > 1:
        change = np.flatnonzero(arr[1:] != arr[:-1])
        runs = np.diff(np.concatenate(([-1], change, [n - 1])))
        longest_run = int(runs.max()) if runs.size else n
    else:
        longest_run = n

    distinct = int((counts > 0).sum())
    return {
        'length': n,
        'ends_terminal': bool(last) and last[0] in TERMINAL,
        'ends_suspicious': bool(last) and last[0] in SUSPICIOUS_ENDINGS,
        'periods': int(counts[ord('.')]),
        'commas': int(counts[ord(',')]),
        'quotes': int(counts[ord('"')] + counts[ord("'")]),
        'digits': int(sum(counts[ord(c)] for c in '0123456789')),
        'upper': int(counts[65:91].sum()),
        'newlines': int(counts[10]),
        'distinct_bytes': distinct,
        'longest_run': longest_run,
        'zlib_ratio': len(zlib.compress(chunk, 6)) / max(n, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default=S.DEFAULT_ROOT)
    parser.add_argument('--sample', type=int, default=0,
                        help='0 = all documents, otherwise a uniform random sample')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--worst', type=int, default=12,
                        help='print this many of the most suspicious documents')
    parser.add_argument('--output', default='results/doc_features.json')
    args = parser.parse_args()

    data, starts, ends = S.load_corpus(args.root, 'train')
    n_docs = len(starts)
    idx = np.arange(n_docs)
    if args.sample:
        rng = np.random.default_rng(args.seed)
        idx = np.sort(rng.choice(n_docs, size=min(args.sample, n_docs), replace=False))

    rows = []
    for i in idx:
        chunk = bytes(data[int(starts[i]):int(ends[i])])
        f = features_for_doc(chunk)
        f['doc'] = int(i)
        rows.append(f)

    keys = [k for k in rows[0] if k != 'doc']
    col = {k: np.array([r[k] for r in rows]) for k in keys}
    lengths = col['length']

    summary = {}
    for k in keys:
        v = col[k]
        if v.dtype == bool:
            summary[k] = {'true_fraction': round(float(v.mean()), 5),
                          'count': int(v.sum())}
        else:
            summary[k] = {
                'mean': round(float(v.mean()), 4),
                'p05': round(float(np.percentile(v, 5)), 4),
                'p50': round(float(np.percentile(v, 50)), 4),
                'p95': round(float(np.percentile(v, 95)), 4),
                'max': round(float(v.max()), 4),
            }

    # Documents that look structurally broken. A document is flagged if it ends
    # mid-sentence, or if it is a near-degenerate byte loop.
    broken_end = ~col['ends_terminal']
    degenerate = col['longest_run'] >= np.maximum(32, 0.05 * lengths)
    too_short = lengths < 200
    flagged = broken_end | degenerate | too_short
    bytes_flagged = int(lengths[flagged].sum())

    # Ranking for inspection: worst = broken ending, then low distinct-byte
    # diversity, then high longest-run.
    score = (
        (~col['ends_terminal']).astype(np.float64) * 3.0
        + (col['longest_run'] / np.maximum(lengths, 1)) * 2.0
        + (1.0 - col['distinct_bytes'] / np.maximum(lengths, 1)) * 1.0
    )
    order = np.argsort(-score)[:args.worst]
    worst = []
    for j in order:
        doc = int(rows[j]['doc'])
        chunk = bytes(data[int(starts[doc]):int(ends[doc])])
        worst.append({
            'doc': doc,
            'length': int(lengths[j]),
            'ends_terminal': bool(col['ends_terminal'][j]),
            'longest_run': int(col['longest_run'][j]),
            'distinct_bytes': int(col['distinct_bytes'][j]),
            'head': chunk[:90].decode('utf-8', 'replace'),
            'tail': chunk[-90:].decode('utf-8', 'replace'),
        })

    payload = {
        'documents': int(len(idx)),
        'bytes': int(lengths.sum()),
        'summary': summary,
        'flags': {
            'ends_mid_sentence': int(broken_end.sum()),
            'ends_mid_sentence_bytes': int(lengths[broken_end].sum()),
            'degenerate_run': int(degenerate.sum()),
            'shorter_than_200_bytes': int(too_short.sum()),
            'any_flag': int(flagged.sum()),
            'any_flag_bytes': bytes_flagged,
            'any_flag_fraction': round(bytes_flagged / max(int(lengths.sum()), 1), 5),
        },
        'worst': worst,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding='utf-8')

    print(json.dumps(payload['flags'], indent=2))
    print('length percentiles:', summary['length'])
    print('zlib ratio:', summary['zlib_ratio'])
    print(f'wrote {out}')


if __name__ == '__main__':
    main()

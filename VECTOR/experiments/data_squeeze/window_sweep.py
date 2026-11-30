"""How aggressive can the byte mask get before it shreds stories?

`byte_mask.py` has two knobs, and they answer different questions.

    window      the definition of "already said". window 16 deletes a byte if
                every 16-byte neighbourhood of it has been said before; window
                64 only deletes long verbatim passages.
    min_hole    the smallest deletion worth making. Small holes are filled back
                in, so the story stays readable and only genuinely long repeated
                passages disappear.

The output that matters is the tradeoff between bytes kept and story integrity:

    docs_fully_kept     fraction of stories that survive verbatim, no hole
    doc_survival_p05    retention of the worst decile
    runs_per_doc        ~1 means the story is still one piece

    python window_sweep.py --max-bytes 200000000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import squeeze_lib as S
from byte_mask import mask_corpus

KEYS = ['window', 'min_hole', 'byte_fraction', 'bytes_kept', 'runs_per_doc',
        'run_length_p50', 'docs_fully_kept', 'doc_survival_p05',
        'doc_survival_mean', 'holes', 'hole_bytes', 'hole_length_p50',
        'holes_ge_128', 'holes_ge_128_bytes', 'first_occurrence_fraction']


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default=S.DEFAULT_ROOT)
    parser.add_argument('--windows', default='16,24,32')
    parser.add_argument('--min-holes', default='0,32,64,128,256')
    parser.add_argument('--stride', type=int, default=8)
    parser.add_argument('--max-bytes', type=int, default=200000000)
    parser.add_argument('--output', default='results/window_sweep.json')
    args = parser.parse_args()

    data, starts, ends = S.load_corpus(args.root, 'train')
    if args.max_bytes:
        n_docs = int(np.searchsorted(starts, args.max_bytes, side='right'))
        starts, ends = starts[:n_docs], ends[:n_docs]
        data = np.asarray(data[:int(ends[-1])])
    print(f'corpus {len(starts):,} docs, {len(data):,} bytes', flush=True)

    rows = []
    for window in [int(x) for x in args.windows.split(',') if x.strip()]:
        for min_hole in [int(x) for x in args.min_holes.split(',') if x.strip()]:
            result = mask_corpus(data, starts, ends, window, args.stride,
                                 min_hole)
            row = result['summary']
            rows.append(row)
            print(json.dumps({k: row[k] for k in KEYS}), flush=True)

    payload = {
        'stride': args.stride,
        'docs': int(len(starts)),
        'bytes': int(len(data)),
        'rows': rows,
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(f'wrote {out}')


if __name__ == '__main__':
    main()

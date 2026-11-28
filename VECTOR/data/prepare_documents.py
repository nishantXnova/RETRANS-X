"""Build a document-disjoint byte dataset with exact boundary manifests.

The old pipeline split the concatenated stream at a byte offset, so validation
documents leaked into training and windows could straddle document boundaries
(ENGINEERING_AUDIT.md, "Data and training"). This script splits on the corpus
separator, assigns whole documents to train/val by a seeded content hash, and
writes:

    train.bin, val.bin          uint8 bytes, documents concatenated
    bounds_train.npy            int64 (n_docs, 2) [start, end) per document
    bounds_val.npy
    meta.pkl                    {'vocab_size': 256, 'dtype': 'uint8'}
    manifest.json               hashes, counts, seed, git revision

`train.py` uses the bounds automatically when `document_aware = True`.

    python data/prepare_documents.py \
        --input data/bytes/TinyStories-train.txt \
        --out data/bytes_docs

    # cheap validation run
    python data/prepare_documents.py --limit-docs 500 --out data/bytes_docs_smoke
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import subprocess
from datetime import datetime, timezone

import numpy as np

SEPARATOR = b'<|endoftext|>'


def iter_documents(path: str, separator: bytes, chunk: int = 1 << 22):
    """Stream documents without holding the whole corpus (or split list) in RAM."""
    carry = b''
    with open(path, 'rb') as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            parts = (carry + block).split(separator)
            carry = parts.pop()
            for part in parts:
                yield part
    if carry:
        yield carry


def assign_split(document: bytes, seed: int, val_frac: float) -> bool:
    digest = hashlib.sha256(str(seed).encode('ascii') + document).digest()
    return int.from_bytes(digest[:4], 'big') / 2 ** 32 < val_frac


def git_revision() -> str:
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], text=True,
            stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', default='data/bytes/TinyStories-train.txt')
    parser.add_argument('--out', default='data/bytes_docs')
    parser.add_argument('--val_frac', type=float, default=0.01)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--min_doc_bytes', type=int, default=2,
                        help='drop degenerate documents (a single byte has no target)')
    parser.add_argument('--limit-docs', type=int, default=0,
                        help='stop after N documents (smoke tests)')
    args = parser.parse_args()
    if not 0.0 < args.val_frac < 1.0:
        raise SystemExit('--val_frac must be in (0, 1)')
    if not os.path.isfile(args.input):
        raise SystemExit(f'missing input: {args.input}')

    os.makedirs(args.out, exist_ok=True)
    paths = {split: os.path.join(args.out, f'{split}.bin') for split in ('train', 'val')}
    bounds = {split: [] for split in ('train', 'val')}
    counts = {split: 0 for split in ('train', 'val')}
    offsets = {split: 0 for split in ('train', 'val')}
    handles = {split: open(path, 'wb') for split, path in paths.items()}

    print(f'hashing {args.input} ...')
    with open(args.input, 'rb') as handle:
        input_sha = hashlib.file_digest(handle, 'sha256').hexdigest()

    try:
        for index, document in enumerate(iter_documents(args.input, SEPARATOR)):
            if args.limit_docs and index >= args.limit_docs:
                break
            if len(document) < args.min_doc_bytes:
                continue
            split = 'val' if assign_split(document, args.seed, args.val_frac) else 'train'
            start = offsets[split]
            handles[split].write(document)
            offsets[split] += len(document)
            bounds[split].append((start, offsets[split]))
            counts[split] += 1
            if (index + 1) % 200000 == 0:
                print(f'  {index + 1:,} documents ...')
    finally:
        for handle in handles.values():
            handle.close()

    for split in ('train', 'val'):
        array = np.asarray(bounds[split], dtype=np.int64).reshape(-1, 2)
        np.save(os.path.join(args.out, f'bounds_{split}.npy'), array)
        print(f'{split}: {counts[split]:,} docs, {offsets[split]:,} bytes')

    with open(os.path.join(args.out, 'meta.pkl'), 'wb') as handle:
        pickle.dump({'vocab_size': 256, 'dtype': 'uint8'}, handle)

    manifest = {
        'format': 'stream-documents-v1',
        'input': os.path.abspath(args.input),
        'input_sha256': input_sha,
        'separator': SEPARATOR.decode('ascii'),
        'val_frac': args.val_frac,
        'seed': args.seed,
        'min_doc_bytes': args.min_doc_bytes,
        'train_docs': counts['train'],
        'val_docs': counts['val'],
        'train_bytes': offsets['train'],
        'val_bytes': offsets['val'],
        'git_revision': git_revision(),
        'created_utc': datetime.now(timezone.utc).isoformat(),
    }
    with open(os.path.join(args.out, 'manifest.json'), 'w', encoding='utf-8') as handle:
        json.dump(manifest, handle, indent=2)

    if counts['train'] == 0 or counts['val'] == 0:
        raise SystemExit('one split is empty; adjust --val_frac or --limit-docs')
    print(f'wrote {args.out} (manifest.json, bounds_*.npy)')


if __name__ == '__main__':
    main()

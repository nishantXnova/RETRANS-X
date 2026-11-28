"""Build a quality-filtered, deduplicated, document-disjoint byte dataset.

The existing `prepare_documents.py` fixes the *split* leak but keeps every
document it sees. At 10M parameters the model is data-starved, so noisy,
degenerate and duplicate documents cost more than they teach. This script is
the data-quality gate:

    python data/prepare_quality.py \
        --input data/tinystories/TinyStories-train.txt \
        --out data/tinystories_quality

Filters (all configurable; every drop is counted in the report):

  invalid_utf8     document is not valid UTF-8 (noise for a byte model)
  too_short        < --min-bytes (a target-less fragment)
  too_long         > --max-bytes (one document dominating windows)
  control_chars    C0 controls other than \\n and \\t
  low_alpha        letters+spaces < --min-alpha of characters
  high_nonascii    non-ASCII share > --max-nonascii (English corpora)
  url_or_code      URLs / code fences / template markers
  repetitive       unique-word ratio < --min-unique (degenerate loops)
  duplicate        identical after casefold/whitespace/punctuation normalisation
  near_duplicate   MinHash Jaccard >= --near-dup (opt-in)

Split assignment is a seeded content hash of the *normalised* document, so a
duplicate can never straddle train/val and the split is reproducible. Outputs
match the `prepare_documents.py` contract (`train.bin`, `val.bin`,
`bounds_*.npy`, `meta.pkl`) plus `manifest.json` and `quality_report.json`.

Run the smoke version first:

    python data/prepare_quality.py --limit-docs 20000 --out data/quality_smoke
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import re
import subprocess
from collections import Counter
from datetime import datetime, timezone

import numpy as np

SEPARATOR = b'<|endoftext|>'
WORD_RE = re.compile(r"[A-Za-z']+")
KEY_RE = re.compile(r"[a-z0-9']+")
URL_RE = re.compile(r"https?://|www\.|\.com\b", re.IGNORECASE)
CODE_RE = re.compile(r"```|<\|.*?\|>|\bdef [A-Za-z_]\w*\(|\bclass [A-Za-z_]\w*\(")
# C0 controls except \t \n \r.  A regex search is ~100x faster than the
# per-character `ord(c) < 9 or 13 < ord(c) < 32` generator it replaces.
CONTROL_RE = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f]')
# ASCII letters + whitespace.  Only used on the ASCII fast path; non-ASCII
# documents fall back to the exact per-character definition.
NON_ALPHA_ASCII_RE = re.compile(r'[^A-Za-z\s]')


def iter_documents(path: str, separator: bytes = SEPARATOR, chunk: int = 1 << 22):
    """Stream documents without holding the corpus in RAM."""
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


def normalize_text(text: str) -> str:
    """Canonical line endings / trailing whitespace / blank-line runs."""
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    text = '\n'.join(line.rstrip() for line in text.split('\n'))
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def dedup_key(text: str) -> str:
    """Aggressive identity key: case, punctuation and spacing are irrelevant."""
    return ' '.join(KEY_RE.findall(text.casefold()))


def assign_split(key: str, seed: int, val_frac: float) -> bool:
    digest = hashlib.sha256(str(seed).encode('ascii') + key.encode('utf-8')).digest()
    return int.from_bytes(digest[:4], 'big') / 2 ** 32 < val_frac


def _sketch(text: str, k: int = 32) -> tuple[int, ...]:
    """Bottom-k MinHash sketch over word 4-grams."""
    words = WORD_RE.findall(text.casefold())
    if len(words) < 4:
        return ()
    hashes = (hash(' '.join(words[i:i + 4])) & 0xFFFFFFFF
              for i in range(len(words) - 3))
    return tuple(sorted(set(hashes))[:k])


def _jaccard(a: tuple[int, ...], b: tuple[int, ...]) -> float:
    if not a or not b:
        return 0.0
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb)


def quality_reasons(text: str, args) -> list[str]:
    reasons = []
    # `text.isascii()` is a C-level scan and true for ~99.9% of TinyStories.
    # On that path every statistic below is one regex/encode call instead of a
    # per-character Python loop, which is what made the full corpus pass slow.
    ascii_only = text.isascii()
    n_bytes = len(text) if ascii_only else len(text.encode('utf-8'))
    if n_bytes < args.min_bytes:
        reasons.append('too_short')
    if n_bytes > args.max_bytes:
        reasons.append('too_long')
    if CONTROL_RE.search(text):
        reasons.append('control_chars')
    if text:
        if ascii_only:
            # `sub` returns only letters+whitespace, so its length is the count.
            alpha = len(NON_ALPHA_ASCII_RE.sub('', text))
        else:
            alpha = sum(map(str.isalpha, text)) + sum(map(str.isspace, text))
        if alpha / len(text) < args.min_alpha:
            reasons.append('low_alpha')
        if not ascii_only:
            nonascii = len(text) - len(text.encode('ascii', 'ignore'))
            if nonascii / len(text) > args.max_nonascii:
                reasons.append('high_nonascii')
    if URL_RE.search(text) or CODE_RE.search(text):
        reasons.append('url_or_code')
    words = WORD_RE.findall(text)
    if len(words) >= 10:
        if len({w.casefold() for w in words}) / len(words) < args.min_unique:
            reasons.append('repetitive')
    return reasons


def git_revision() -> str:
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], text=True,
            stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', default='data/tinystories/TinyStories-train.txt')
    parser.add_argument('--out', default='data/tinystories_quality')
    parser.add_argument('--val_frac', type=float, default=0.01)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--min-bytes', type=int, default=100)
    parser.add_argument('--max-bytes', type=int, default=100_000)
    parser.add_argument('--min-alpha', type=float, default=0.70,
                        help='minimum share of letters+whitespace')
    parser.add_argument('--max-nonascii', type=float, default=0.05,
                        help='maximum share of non-ASCII characters (1.0 disables)')
    parser.add_argument('--min-unique', type=float, default=0.30,
                        help='minimum unique-word ratio for docs with >=10 words')
    parser.add_argument('--near-dup', type=float, default=0.0,
                        help='MinHash Jaccard threshold; 0 disables near-dup')
    parser.add_argument('--limit-docs', type=int, default=0,
                        help='stop after N input documents (smoke tests)')
    parser.add_argument('--keep-duplicates', action='store_true',
                        help='report duplicates but keep them (not recommended)')
    args = parser.parse_args()

    if not 0.0 < args.val_frac < 1.0:
        raise SystemExit('--val_frac must be in (0, 1)')
    if not os.path.isfile(args.input):
        raise SystemExit(f'missing input: {args.input}')

    os.makedirs(args.out, exist_ok=True)
    paths = {split: os.path.join(args.out, f'{split}.bin') for split in ('train', 'val')}
    bounds = {split: [] for split in ('train', 'val')}
    offsets = {split: 0 for split in ('train', 'val')}
    handles = {split: open(path, 'wb') for split, path in paths.items()}

    print(f'hashing {args.input} ...')
    with open(args.input, 'rb') as handle:
        input_sha = hashlib.file_digest(handle, 'sha256').hexdigest()

    seen: set[str] = set()
    buckets: dict[tuple[int, ...], list[tuple[int, ...]]] = {}
    drops = Counter()
    drop_bytes = Counter()
    kept_docs = 0
    kept_bytes = 0
    input_docs = 0
    byte_hist = np.zeros(256, dtype=np.int64)
    lengths = []

    try:
        for index, raw in enumerate(iter_documents(args.input)):
            if args.limit_docs and index >= args.limit_docs:
                break
            input_docs += 1
            try:
                text = raw.decode('utf-8')
            except UnicodeDecodeError:
                drops['invalid_utf8'] += 1
                drop_bytes['invalid_utf8'] += len(raw)
                continue

            text = normalize_text(text)
            reasons = quality_reasons(text, args)
            if reasons:
                for reason in reasons:
                    drops[reason] += 1
                    drop_bytes[reason] += len(raw)
                continue

            key = dedup_key(text)
            if not key:
                drops['empty'] += 1
                drop_bytes['empty'] += len(raw)
                continue
            if key in seen:
                drops['duplicate'] += 1
                drop_bytes['duplicate'] += len(raw)
                if not args.keep_duplicates:
                    continue
            else:
                seen.add(key)

            if args.near_dup > 0:
                sketch = _sketch(text)
                if sketch:
                    bucket = sketch[:4]
                    is_near = any(_jaccard(sketch, other) >= args.near_dup
                                  for other in buckets.get(bucket, ()))
                    if is_near and not args.keep_duplicates:
                        drops['near_duplicate'] += 1
                        drop_bytes['near_duplicate'] += len(raw)
                        continue
                    buckets.setdefault(bucket, []).append(sketch)

            document = text.encode('utf-8')
            split = 'val' if assign_split(key, args.seed, args.val_frac) else 'train'
            start = offsets[split]
            handles[split].write(document)
            offsets[split] += len(document)
            bounds[split].append((start, offsets[split]))
            kept_docs += 1
            kept_bytes += len(document)
            lengths.append(len(document))
            byte_hist += np.bincount(np.frombuffer(document, dtype=np.uint8),
                                     minlength=256)
            if (index + 1) % 200000 == 0:
                print(f'  {index + 1:,} input docs, {kept_docs:,} kept ...', flush=True)
    finally:
        for handle in handles.values():
            handle.close()

    for split in ('train', 'val'):
        array = np.asarray(bounds[split], dtype=np.int64).reshape(-1, 2)
        np.save(os.path.join(args.out, f'bounds_{split}.npy'), array)
        print(f'{split}: {len(bounds[split]):,} docs, {offsets[split]:,} bytes')

    with open(os.path.join(args.out, 'meta.pkl'), 'wb') as handle:
        pickle.dump({'vocab_size': 256, 'dtype': 'uint8'}, handle)

    used_bytes = int((byte_hist > 0).sum())
    report = {
        'format': 'stream-quality-v1',
        'input': os.path.abspath(args.input),
        'input_sha256': input_sha,
        'seed': args.seed,
        'val_frac': args.val_frac,
        'filters': {
            'min_bytes': args.min_bytes,
            'max_bytes': args.max_bytes,
            'min_alpha': args.min_alpha,
            'max_nonascii': args.max_nonascii,
            'min_unique': args.min_unique,
            'near_dup': args.near_dup,
            'keep_duplicates': args.keep_duplicates,
        },
        'input_docs': input_docs,
        'kept_docs': kept_docs,
        'kept_bytes': kept_bytes,
        'dropped_docs': int(sum(drops.values())),
        'dropped_bytes': int(sum(drop_bytes.values())),
        'drop_reasons': dict(drops),
        'drop_bytes': dict(drop_bytes),
        'train_docs': len(bounds['train']),
        'val_docs': len(bounds['val']),
        'train_bytes': offsets['train'],
        'val_bytes': offsets['val'],
        'length_bytes': {
            'min': int(min(lengths)) if lengths else 0,
            'p10': int(np.percentile(lengths, 10)) if lengths else 0,
            'median': int(np.percentile(lengths, 50)) if lengths else 0,
            'p90': int(np.percentile(lengths, 90)) if lengths else 0,
            'max': int(max(lengths)) if lengths else 0,
            'mean': round(float(np.mean(lengths)), 1) if lengths else 0,
        },
        'byte_coverage': {
            'used_values': used_bytes,
            'unused_values': 256 - used_bytes,
            'unused_embedding_rows': 256 - used_bytes,
            'ascii_byte_fraction': round(float(byte_hist[:128].sum()) / max(kept_bytes, 1), 6),
            'histogram': [int(v) for v in byte_hist],
        },
        'git_revision': git_revision(),
        'created_utc': datetime.now(timezone.utc).isoformat(),
    }
    with open(os.path.join(args.out, 'quality_report.json'), 'w', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2)
    with open(os.path.join(args.out, 'manifest.json'), 'w', encoding='utf-8') as handle:
        json.dump({k: report[k] for k in
                   ('format', 'input', 'input_sha256', 'seed', 'val_frac',
                    'train_docs', 'val_docs', 'train_bytes', 'val_bytes',
                    'git_revision', 'created_utc')}, handle, indent=2)

    print(json.dumps({k: report[k] for k in
                      ('input_docs', 'kept_docs', 'dropped_docs',
                       'drop_reasons', 'kept_bytes', 'byte_coverage')}, indent=2))
    if kept_docs == 0:
        raise SystemExit('no documents survived the quality gate')
    if not bounds['train'] or not bounds['val']:
        raise SystemExit('one split is empty; adjust --val_frac or --limit-docs')
    print(f'wrote {args.out} (train/val bins, bounds, meta, manifest, quality_report)')


if __name__ == '__main__':
    main()

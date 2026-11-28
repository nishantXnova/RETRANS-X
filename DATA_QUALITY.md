# Data quality and vocabulary efficiency at 10M

This note records what the corpus actually contains, what the new quality gate
removes, and where a 10M Stream model spends its parameters. Numbers come from
`data/prepare_quality.py`, `analyze_budget.py`, and a full pass over
`data/tinystories/TinyStories-train.txt` (888,799,232 bytes).

## TL;DR

- **The corpus is cleaner than feared, but not clean.** 0 invalid UTF-8 and 4
  URLs in 976k documents, but **6.93% of documents are exact duplicates** and
  2.2% are degenerate repetition. The quality gate drops **71,615 documents
  (7.34%)** — 67,219 duplicates, 4,316 repetitive, 76 too short, 4 URL/code —
  keeping **904,453 documents (799,649,543 bytes)**. The audit's 2.2%
  repetition figure used a 0.35 unique-word threshold while the pipeline
  default is 0.30, so the pipeline drops fewer repetitive documents (4,316 vs
  21,518) and the duplicates dominate the total. Every removal is counted by
  reason in `quality_report.json`.
- **The byte vocabulary is already parameter-efficient.** Embedding + head are
  only **3.3%** of a 10M model. 153 of 256 byte values occur; the unused
  embedding rows and head columns are ~1.3% of the budget. Compacting them is
  not worth losing arbitrary UTF-8.
- **The real waste is sequence length, not vocabulary.** On this corpus a
  GPT-2 BPE tokenizer averages ~2.0 bytes/token, so a byte model runs ~2x the
  recurrent positions. `patch_factor=2` halves SSM work for 131k params (1.3%)
  while keeping a byte-rate residual for spelling, code and Unicode.
- **The biggest bottleneck is not in the data at all: the 10M configs are
  undertrained.** `B=4, T=4096, 1200 iters` is ~19.7M bytes, or **~2 bytes per
  parameter**. Compute-optimal is ~20. The new config uses 204.8M bytes
  (~20 bytes/param). A 2 bytes/param run cannot rank architectures or data
  pipelines.
- **Short documents were being zero-padded, not packed.** The median document
  is 787 bytes, so a 2,048-byte document-aware window was >50% padding, and a
  4,096- or 16K-byte window was almost entirely padding. `train.py` now packs
  consecutive documents and masks cross-document targets, so every position is
  real text. This is a larger win than deduplication.

## What the corpus contains

Full pass over the raw TinyStories train text:

| Property | Value |
|---|---|
| Documents | 976,068 |
| Bytes | 888,799,232 |
| Mean / median document | 897.6 / 787 bytes |
| p10 / p90 document | 585 / 1,374 bytes |
| Max document | 5,498 bytes |
| Distinct byte values | 153 of 256 |
| ASCII byte share | 99.88% |
| Invalid UTF-8 documents | 0 |
| Exact duplicate documents | 67,627 (**6.93%**) |
| Repetitive documents (unique-word ratio < 0.35) | 21,518 (2.2%) |
| Unbalanced quotes | 5,170 (0.53%) |
| Documents under 50 bytes | 74 |
| URLs / code markers | 4 / 0 |

Duplicates are spread through the file rather than concentrated in one block,
and the rate rises toward the end (111 in docs 0-50k, 7,152 in docs 850-900k).
A random byte-offset split would therefore put identical stories on both sides
of train/val; the content-hash split in `prepare_documents.py` /
`prepare_quality.py` prevents that, and the quality gate removes the copies.

## The quality gate

```bash
python data/prepare_quality.py \
    --input data/tinystories/TinyStories-train.txt \
    --out data/tinystories_quality \
    --val_frac 0.01 --seed 0
```

Per document it:

1. decodes strict UTF-8 and drops invalid bytes;
2. normalises line endings, trailing whitespace and blank-line runs;
3. rejects short/long, control-character, low-alpha, high-non-ASCII,
   URL/code and repetitive documents;
4. drops exact duplicates under a case/punctuation/whitespace-insensitive key;
5. optionally drops MinHash near-duplicates (`--near-dup 0.8`);
6. assigns train/val by a seeded hash of the normalised document.

Outputs match the existing loader contract: `train.bin`, `val.bin`,
`bounds_*.npy`, `meta.pkl`, plus `manifest.json` and `quality_report.json`.
The report carries input SHA-256, every drop reason and its byte cost, length
percentiles, and the byte histogram. Nothing is silently discarded.

Use it for any new corpus, not just TinyStories. `--limit-docs 20000` is a
cheap smoke run; `--keep-duplicates` reports without dropping.

## Padded batches were wasting half the compute

`train.py`'s document-aware sampler used to keep a window inside one document.
When the document was shorter than `block_size`, it copied the document to the
front of the row and left the rest as zeros, with `-1` targets. That is safe
but expensive:

| block_size | median doc / block | real positions per row |
|---:|---:|---:|
| 512 | 787 / 512 | ~100% (most docs fit) |
| 2,048 | 787 / 2,048 | ~38% |
| 4,096 | 787 / 4,096 | ~19% |
| 16,384 | 787 / 16,384 | ~5% |

The zero byte is also a real input, so the SSM spends state on padding. The
loader now has `pack_documents=True` (default): it samples a window over the
concatenated split, fills every position with consecutive bytes, and sets the
target to `-1` exactly where the next byte belongs to a different document
(`data/packing.py`). Train/val are still separate files, so nothing leaks
across the split; within a split this is standard packed pretraining.

At `block_size=2048` this recovers ~2.6x more real targets per step for free.
The old behaviour remains available with `pack_documents=False`.

## Where a 10M model spends parameters

`analyze_budget.py` reads a real `Stream` config:

```bash
python analyze_budget.py --config config/stream_10m_quality.py --used_bytes 153
```

| Group | Params | Share |
|---|---:|---:|
| SSM blocks (14) | 9,569,280 | 95.42% |
| Head (4 horizons) | 262,144 | 2.61% |
| Patcher (2x) | 131,072 | 1.31% |
| Byte embedding | 65,536 | 0.65% |
| Norm / other | 512 | 0.01% |
| **Total** | **10,028,544** | **10.03M** |

Vocabulary detail at 153 used byte values:

| Item | Params |
|---|---:|
| Unused embedding rows (103 x 256) | 26,368 |
| Unused head columns (103/256 of 262,144) | 105,472 |
| **Dead vocabulary total** | **131,840 (1.31%)** |
| Extra cost of horizons 1-3 | 196,608 (1.96%) |

Three conclusions follow:

- **Do not compact the vocabulary.** A 153-entry byte alphabet saves 1.3% and
  breaks the only real advantage of the interface: any UTF-8 input, no
  tokenizer, no resize when the language changes.
- **Do not add BPE at 10M.** A 4k-token embedding is 1.02M params (10% of the
  budget) before the head; a 1k vocabulary is still 262k (2.6%) and brings a
  tokenizer pipeline. The patcher buys the sequence-length win with continuous
  latents, no vocabulary and a 131k-param projection.
- **The multi-horizon head is defensible.** It costs 2% and supplies the
  auxiliary training signal plus the speculative-decoder drafts. Keep it; ablate
  `n_predict=2` only if BPB is the sole objective.

## The recommended 10M configuration

`config/stream_10m_quality.py`:

```
14L / 256D / d_state=16 / n_predict=4 / patch_factor=2  ->  10.03M params
batch 8 x block 2048 bytes x 12,500 iters               ->  204.8M bytes
```

- `patch_factor=2` runs 1,024 latent positions for a 2,048-byte sample, so the
  same wall-clock buys ~2x the text. The byte-rate residual is kept
  (`patch_residual=True`) for exact spelling and Unicode.
- 204.8M bytes is ~20 bytes/param, the Chinchilla-scale budget for 10M.
- `ssm_init='legacy'` stays the default; the measured S4D spectrum was parity
  at best at this scale (ENGINEERING_AUDIT.md).

Ablate the patcher against `config/stream_10m_quality_byte.py` (14L, same
batch/block, `patch_factor=0`, 9.90M params) with the same seed and data. Report
BPB from `eval_stream.py`, which now loads `bounds_val.npy` directly. If the
patched arm does not win, set `patch_factor=0` and spend the 131k params on a
15th layer.

## Evaluation integrity

`eval_stream.py` used to find document boundaries by scanning for
`<|endoftext|>`. The data builders write documents *without* separators, so
that scan collapsed the whole validation split into one range and sampled
windows across document boundaries. It now prefers `bounds_val.npy` and only
falls back to the separator scan for legacy datasets. Any BPB number produced
before this fix on a `bytes_docs` / `tinystories_quality` dataset was not
document-disjoint.

## Efficiency of the pipeline and loader

Both bottlenecks discovered here have been fixed and measured, not just
described:

| Component | Before | After | Speedup |
|---|---:|---:|---:|
| `prepare_quality.py` (20k docs) | 46.98 s | 6.20 s | **7.6x** |
| `pack_windows` (B=8, T=2048) | 3.32 ms/step | 1.53 ms/step | **2.2x** |

- `quality_reasons` was 90% of the corpus pass (42.3 of 46.7 s): three
  per-character Python loops over every document. The ASCII fast path replaces
  them with one `str.isascii()` C call plus one regex substitution; byte output
  is byte-identical (verified by SHA-256 on `train.bin`/`val.bin`/`bounds_*.npy`
  over a 20k-document sample).
- `pack_windows` classified every position with a `searchsorted` over
  `block_size+1` offsets. It now enumerates the handful of document boundaries
  inside the window (mean document ~880 bytes), so a 2048-byte window crosses
  ~2 boundaries. Output is unchanged (tests still pass).
- Eval overhead in the 10M configs: `eval_interval 500 -> 1000` and
  `eval_iters 50 -> 25`, cutting eval-time work from ~41M bytes (20% of the
  training budget) to ~9.8M bytes (4.8%). Twelve eval points over 12,500
  iterations is still enough to track convergence.
- `get_batch` already pins memory and transfers non-blocking on CUDA, so the
  loader is not the bottleneck there.

## What to measure next

1. Run the 10M quality config to convergence; report BPB with the document
   bootstrap CI, not a two-batch val loss.
2. A/B `patch_factor` 2 vs 0 at equal parameters, seed and bytes.
3. A/B the quality gate on vs off at the same token budget; the hypothesis is
   that 9% fewer duplicates/repetitions buys more than 9% extra steps.
4. Keep the `quality_report.json` next to every checkpoint; a loss number
   without its data manifest is not reproducible.

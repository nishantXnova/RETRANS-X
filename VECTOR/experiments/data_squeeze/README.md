# Data squeezing for a byte-level Stream model

Experiments to find a way to make the 792 MB TinyStories corpus (895,412 docs,
SHA `e8f266a8`) cheaper to train on without changing the architecture, before
the 50M run starts. **Result: there is no reliable data squeeze on this corpus.**
Two candidate methods were built, measured and verified; both come out
neutral-to-worse at equal training bytes, and the one that is genuinely safe
removes only ~3% of the corpus.

Companion to `PRE_50M_PLAN.md`: the efficiency levers that *are* reliable
(`patch_factor=2`, `dt_rank=32`, `s4d` init, the 22L/576D recipe) are unchanged
by this work.

## TL;DR

- Document-level dedup/filtering: **dead end.** 11.04% of 32-byte windows are
  duplicates at full scale, but they are scattered *inside* otherwise novel
  stories, so pruning by document novelty removes more unique text than random
  deletion and *lowers* held-out val coverage at every matched byte count.
- Byte-level first-occurrence masking: **safe but tiny.** Keeps every distinct
  32-byte window verbatim (verified 100% on 1,880,657 windows), preserves
  document coherence (1.006 runs/doc), removes ~3.0% of bytes, and barely
  touches the compressed size (information ratio 0.989).
- Proxy A/B at equal training bytes: every squeeze arm is within ±0.003
  bits/byte of raw, i.e. indistinguishable from doing nothing; the aggressive
  arm is 1.68% *worse*.
- Recommendation: **do not squeeze.** Spend the 50M budget on bytes and
  parameters; run the 10M data-scaling exponent measurement to decide between
  25M@1.98B and 50M@0.99B.

## 1. What we measured

- **Corpus:** `data/tinystories_quality`, 895,412 docs, 791,694,450 train bytes,
  7,955,093 val bytes, `stream-quality-v1`, split seed 0.
- **Unit of redundancy:** 32-byte window, stride 8, exact 64-bit additive hash
  folded to uint32. Document boundaries are respected: windows that straddle a
  document are dropped, because they are concatenation artefacts, not real text.
- **Metrics:** `unique_mass` (distinct windows retained), `val_coverage`
  (fraction of held-out windows still present), `within_doc_duplicate_fraction`,
  and a zlib information ratio as a stand-in for information content.

## 2. Negative result: document-level dedup

`run_sweep.py` computes a per-document novelty score (fraction of its 32-byte
windows that are the first occurrence of that window in corpus order) and
sweeps a keep-threshold, against a random-drop control at matched byte counts.

| corpus slice | duplicate 32-byte windows | within-doc dup |
|---|---|---|
| 100 MB | 4.79% | 0.00014 |
| 792 MB (full) | **11.04%** | 0.00015 |

The redundancy is almost entirely *across* documents. But it is concentrated in
short phrases and story openings, not in whole stories: at full scale the median
document novelty is 0.887 and the mean is 0.887.

**The sweep result (full corpus):**

| arm | bytes | byte frac | unique mass frac | val coverage |
|---|---|---|---|---|
| baseline | 791.7 MB | 1.000 | 1.000 | 0.1530 |
| coverage θ=0.7 | 765.8 MB | 0.967 | 0.977 | 0.1501 |
| coverage θ=0.8 | 682.7 MB | 0.862 | 0.890 | 0.1392 |
| coverage θ=0.9 | 431.1 MB | 0.545 | 0.585 | 0.1023 |
| random drop → 683 MB | 682.7 MB | 0.862 | 0.868 | **0.1445** |
| random drop → 766 MB | 765.8 MB | 0.967 | 0.969 | **0.1510** |

At every matched byte count the coverage arm has *lower* val coverage than the
random drop (`0.1392 < 0.1445`, `0.1501 < 0.1510`). Dropping low-novelty
documents throws away more held-out n-grams than dropping random documents,
because the "low-novelty" stories are the ones that carry the common phrases
the validation set is full of. **Document-level dedup is actively harmful here.**

`stratified.py` confirms the mechanism: at 100 MB, 97% of 32-byte windows are
singletons, and coverage pruning at θ=0.85 keeps 99.1% of singletons while
removing 1.1% of bytes — indistinguishable from random.

## 3. Negative result: structural filtering

`doc_features.py` audited 200,000 random documents for broken text (mid-sentence
endings, degenerate byte runs, suspiciously short stories).

- 2,214 docs (1.1%) end without terminal punctuation → 2,287,606 bytes (1.3%).
- 0 degenerate byte loops.
- 3 docs shorter than 200 bytes.
- Mean zlib ratio 0.508 (normal compressibility; no incompressible garbage).

There is ~1.3% of "broken-ending" bytes available, and `prepare_squeezed.py
--policy structural` can remove them, but that is the ceiling and it is tiny.
Combined with the dedup result, **there is no document-level squeeze worth
shipping.**

## 4. The method that is safe: byte-level first-occurrence masking

`byte_mask.py`. Change the unit from the document to the byte.

**Definition.** Keep a byte iff at least one `window`-byte window covering it
is the first occurrence of that window in the corpus. Everything else — the
second, third, Nth telling of the same bytes — is deleted.

**Why it cannot lose an n-gram.** If a `window`-byte pattern appears anywhere
in the corpus, its first occurrence is kept and every byte of it is kept, so
the pattern appears verbatim in the output. Held-out coverage of the pattern
inventory is 100% by construction, not by measurement. `verify_mask.py` checks
this structurally: 1,880,657 / 1,880,657 windows preserved, 3,000 / 3,000
sampled runs byte-identical in the output file, bounds contiguous and matching
the file size, validation split byte-identical.

**Algorithm.** Shingles at stride `stride` (default 8), hashed to uint32.
First-occurrence mask via `np.unique(..., return_index=True)` (O(n log n)).
Kept windows are intervals `[s, s+window)`; because positions are already sorted
and never cross a document boundary, merging them into runs is one linear pass
with `np.maximum.reduceat`, no 792 MB diff array. Every run is dilated by
`stride` bytes on both sides, so a unique window that starts between two sampled
offsets is still wholly inside the output.

**Knobs.** `window` (definition of "already said") and `min_hole` (smallest
deletion worth making; smaller holes are filled back in so stories stay
readable).

**Full-corpus operating point (window 32, min_hole 64):**

| metric | value |
|---|---|
| bytes in | 791,694,450 |
| bytes out | 767,843,951 (96.99%) |
| deleted | 23,850,499 (3.01%) |
| runs | 900,487 (1.006 per doc) |
| docs fully kept | 234,029 (26.1%) |
| doc survival, median | 0.967 |
| doc survival, worst decile | 0.878 |
| holes ≥ 128 bytes | 155 (25,048 bytes) |
| information ratio (zlib) | 0.9892 |

The deletion is concentrated in story openings ("Once upon a time…"): 900,487
runs across 895,412 documents means the typical story loses its first sentence
and then survives intact. There is no shredding (compare window 16: 10.57
runs/doc, 56-byte median run).

**Information ratio.** Compressed size is a stand-in for information content.
At 50 MB with window 16: raw zlib 15,281,071 bytes → kept zlib 15,357,106
bytes (ratio 1.005) while keeping 96.0% of the raw bytes. The deleted 4% carried
essentially zero information. At full scale with the conservative setting the
ratio is 0.989, i.e. the 3% deletion removes 1.08% of the compressed
representation — the deleted bytes were mostly, but not entirely, redundant.

## 5. Tradeoff curve (200 MB slice, `window_sweep.py`)

| window | min_hole | bytes kept | runs/doc | docs fully kept | doc surv. p05 |
|---|---|---|---|---|---|
| 16 | 0 | 90.0% | 10.57 | 14% | 0.68 |
| 16 | 128 | 93.9% | 1.01 | 6% | 0.80 |
| 24 | 64 | 96.6% | 1.01 | 18% | 0.87 |
| 32 | 64 | **97.8%** | 1.00 | 34% | 0.90 |
| 64 | 0 | 99.5% | 1.00 | 81% | 0.96 |

Aggressive settings buy 6–10% deletion but shred stories into 56-byte
fragments; conservative settings buy ~2–3% and keep stories whole. There is no
operating point that removes a large fraction *and* keeps stories readable,
because TinyStories' redundancy is short-phrase and opening-level, not
passage-level (holes ≥ 128 bytes total only 25,048 bytes on the full corpus).

## 6. Proxy A/B: does squeezing help at equal training bytes?

`ngram_probe.py`: fit a byte-level n-gram model (orders 8/4/2, interpolated)
on N bytes of each corpus, score the same untouched 2,000,000-byte validation
split, report bits/byte. Deterministic, no seed variance, runs on CPU in a
few minutes. Lower is better; the validation file is byte-identical between arms.

| arm | budget | bits/byte raw | bits/byte squeezed | Δ | verdict |
|---|---|---|---|---|---|
| mask w16, h0 | 40 MB | 1.572 | 1.598 | +0.026 | squeezed worse |
| mask w32, h64 | 40 MB | 1.572 | 1.575 | +0.003 | squeezed worse |
| doc-drop θ=0.9 | 40 MB | 1.572 | 1.574 | +0.002 | squeezed worse |
| mask w32, h64 (order 8) | 20 MB | 1.309 | 1.310 | +0.001 | no difference |

**Every arm is neutral-to-worse.** The n-gram model is local, so this is a
lower bound on the damage (it cannot reward long-range coherence that masking
might preserve), but it is also the honest measurement: at equal training bytes,
none of the squeezes beat raw TinyStories. The aggressive mask is measurably
harmful (−1.7%), and the conservative masks are indistinguishable from zero.

Note on power: a real SSM A/B at 50M would be the decisive test, but the
checkpoint's own analysis shows a CPU A/B at 250k params / 3 MB is too
under-powered to detect ~1% effects. Given the proxy already shows ≤0.2% for
the conservative masks, spending a GPU-hour on an A/B is not justified. If the
10M data-scaling measurement (below) shows the model is data-limited at >1
epoch, revisit squeezing at that point — multi-epoch training is where dedup
usually pays off.

## 7. What this means for the 50M plan

1. **Do not squeeze.** The 50M recipe (22L/576D/d_state=32/dt_rank=32/s4d,
   B=8×accum 2, block 2048, 30,169 steps = 988.6 M bytes = 0.635 epochs on
   the 1.557 GB Colab corpus) stands. The available efficiency levers are the
   ones already in `PRE_50M_PLAN.md`: patch_factor=2, dt_rank=32, s4d init,
   and the G0–G4 gate sequence.
2. **The corpus is not the bottleneck.** 88.96% of 32-byte windows are already
   novel at 792 MB; the 11.04% that repeat are short and opening-level. At 0.64
   epochs nothing is re-seen anyway, so dedup cannot help.
3. **The next experiment that matters is the data-scaling exponent on the 10M.**
   Extend the 10M checkpoint to one full epoch (~95,032 iters), evaluating every
   ~100 M bytes. Decision rule: data-limited → 25M@1.98B bytes; params-limited
   → 50M@0.99B bytes. Save the 205 M-byte checkpoint under a second name first,
   since `always_save_checkpoint=True` overwrites `ckpt.pt`.
4. **When you do revisit squeezing**, the tooling is ready: `byte_mask.py
   --write-out` produces a drop-in dataset dir (same contract as
   `prepare_quality.py`), `verify_mask.py` proves the n-gram-preservation claim,
   and `ngram_probe.py` gives a 10-minute directional answer before spending
   GPU time. Use the Colab corpus (1.557 GB), which has a higher duplicate
   fraction than the 792 MB local slice.

## 8. Files

| file | purpose |
|---|---|
| `squeeze_lib.py` | shingle hashing, first-occurrence mask, per-doc novelty, val coverage |
| `run_sweep.py` | coverage-threshold sweep + random-drop control (full corpus: 1516 s) |
| `stratified.py` | singleton/long-tail retention by frequency bucket |
| `doc_features.py` | structural audit (terminal punctuation, degenerate runs, zlib ratio) |
| `byte_mask.py` | byte-level first-occurrence masking (the safe method) |
| `window_sweep.py` | (window, min_hole) tradeoff curve |
| `prepare_squeezed.py` | materialise a policy as a drop-in dataset dir |
| `verify_mask.py` | structural proof that no n-gram is lost |
| `ngram_probe.py` | CPU proxy A/B at equal training bytes |
| `test_byte_mask.py` | 6 unit tests for the interval algebra (all green) |
| `results/*.json` | all measured numbers cited above |

## 9. How to run

```bash
# Document-level sweep (full corpus, ~25 min)
python run_sweep.py --output results/sweep_full_w32.json

# Structural audit
python doc_features.py --sample 200000

# Byte mask on the full corpus, conservative setting
python byte_mask.py --window 32 --min-hole 64 --compress-check \
    --write-out data/mask_w32_h64_full --output results/byte_mask_full_w32_h64.json

# Verify the n-gram-preservation claim
python verify_mask.py --max-bytes 50000000 --window 16

# Proxy A/B before spending GPU time
python byte_mask.py --max-bytes 60000000 --window 32 --min-hole 64 \
    --write-out data/mask_w32_h64_60mb
python ngram_probe.py --squeezed-root data/mask_w32_h64_60mb --budget 40000000
```

## 10. Honest limitations

- The n-gram proxy measures local context only; it cannot validate long-range
  effects. A real SSM A/B is the only decisive test, and it is under-powered
  at the scale we can afford on CPU.
- The full-corpus mask removes only 3.0% of bytes; even a perfect squeeze
  would not change the 50M plan's epoch count meaningfully (0.635 → 0.655).
- All numbers are on the 792 MB local corpus. The Colab corpus is 1.557 GB and
  almost certainly has a higher duplicate fraction; re-run the sweep there if
  you want a Colab-specific number.
- The mask depends on corpus order (first occurrence = earliest in file order).
  The retained copy is the first one; reordering the corpus changes which bytes
  survive but not how many.
- `information_ratio` uses zlib level 6 as a proxy for information content;
  it is a sanity check, not a measurement of model-relevant information.

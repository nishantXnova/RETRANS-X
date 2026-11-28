# Before 50M: four transformer tricks, re-derived for a byte-level SSM

The 10M run is the measuring instrument. This plan turns its output into
decisions, then spends the T4 budget where it actually buys BPB.

**The objective is not BPB per parameter. It is BPB per T4-hour** at
15.36 GiB. A T4 is latency-bound on the sequential scan, not FLOP-bound, so
"fewer, fatter parameters" and "more, thinner parameters" are not free
choices. Every gate below is scored in BPB *and* bytes/s.

Nothing here adds a tokenizer, attention, or a vocabulary. Vocab stays 256
bytes; the recurrence stays O(T).

---

## 0. Two numbers that frame everything

**Corpus ceiling.** Train split = 1.557 GB. At one epoch, bytes/param is
`1.557e9 / N`:

| N | bytes/param at 1 epoch |
|---:|---:|
| 10M | 155 |
| 19M | 82 |
| 50M | 31 |

**The bytes/param trap.** Chinchilla's "20 tokens/param" is ~80 *bytes*/param
for a byte-level model, because a token carries ~4 bytes. So a 50M byte model
"wants" ~4 GB of text and the corpus caps it at 31. That is fine, but it means:

- 50M at 20 bytes/param (0.64 epochs) is **deliberately under-trained** by
  token-model standards, chosen to avoid repeating data;
- the iso-compute alternative is **19M at 2.6B bytes (1.7 epochs)** — identical
  FLOPs to 50M at 1B;
- if the 50M shows no gain over the 10M, the diagnosis is "not enough bytes",
  and the fix is a smaller model trained longer, **not** a bigger one.

Do not discover that after 988M bytes. Gate G2 exists to price it first.

---

## 1. Parameter allocation: 17.7M params are lying on the floor

`SSMBlock` computes the timestep with a **full-rank** map
`dt_proj: hidden → hidden` (bias included). At `n_embd=512`, `ssm_expand=2`,
that is `1024×1024 + 1024 = 1,049,600` params per block — **39.2% of every
block** — to produce one scalar per channel. Mamba's default is a rank
`ceil(d_model/16)` bottleneck for exactly this reason.

`dt_rank=32` replaces it with `hidden → 32 → hidden = 66,560` params:

| | 18L / 512D | 22L / 576D |
|---|---:|---:|
| full-rank dt | 1,049,600 / block | 1,328,256 / block |
| rank-32 dt | 66,560 / block | 74,880 / block |
| saved | **17,694,720** (18 layers) | **27,574,272** (22 layers) |

Where the freed budget goes — all ≈49.4M total, all `patch=2`, `n_predict=4`:

| option | shape | params | state floats | note |
|---|---|---:|---:|---|
| baseline | 18L / 512D / N16 / full | 49,380,352 | 147k | current plan |
| deep | 29L / 512D / N16 / rank32 | 50,327,552 | 237k | +61% depth, +61% step time |
| **chosen** | **22L / 576D / N32 / rank32** | **49,428,864** | **405k** | +22% depth, +12.5% width, 2× state |
| wide | 20L / 608D / N32 / rank32 | 49,939,904 | 389k | +18% width |

Why `d_state=32` comes with it: total recurrent state goes 147k → 405k
floats (2.75×), which is the only thing that raises *recall* rather than
composition. Cost is 4·D·N + D·N ≈ 41k params/layer, i.e. noise. Scan FLOPs
grow linearly in N but are ~2% of block FLOPs, so the real cost is the extra
sequential layer launches, not the state width.

Why `ssm_init='s4d'` is now mandatory: with the legacy flat pole every one of
the N modes is the *same* recurrence (`A = -1`). `N=32` then buys 32 copies of
one timescale and nothing else. `s4d` gives modes decay `1..N` and a
log-uniform Δ, which is what makes the extra state meaningful.

Deliberately **not** doing:

- **weight tying** — the head is 1.06% of the budget (524k); tying horizon 0
  saves 131k and breaks the other three horizons.
- **vocab compaction** — 88 unused byte values = 0.456% of params, and a
  168-symbol vocab breaks arbitrary UTF-8, which is the entire point of
  byte-level.
- **`patch_factor=0`** — `patch=2` halves SSM work for 1.06% params; only the
  10M A/B can overturn that.

Near-free lever to A/B later: `ssm_d_conv` 4 → 8 costs `4·hidden` per block
(101k total at D=576) and, at `patch=2`, extends local context from 8 to 16
bytes — roughly 2–3 TinyStories words.

---

## 2. Data curation: let the corpus grade itself

Exact dedup is done (15.0% of the HF split). The Stream-native move is
**loss-ranked curriculum**, and it only works because byte-level BPB is a
per-byte quantity with no tokenizer to align:

1. Run one `inference_mode` pass of the **10M checkpoint** over the train
   split, recording per-document BPB. ~1.56 GB at 10M params ≈ 20–30 min on a
   T4, saved once to Drive.
2. Score every document, then sample with weight

   ```
   w_i ∝ clip((bpb_i - p20) / (p80 - p20), 0, 1) ** gamma      # gamma ≈ 1
   drop: bottom 20% (already known, no gradient value)
   drop: top 1%     (noise, code/unicode tails — high loss ≠ learnable)
   cap:  4x the uniform weight
   ```

   A pure hard-example miner amplifies noise; the band plus the cap is what
   makes it safe.
3. Cheap version if 25 min is unwelcome: score a 200M-byte sample, fit a
   5-feature regressor (length, punctuation rate, digit fraction, 4-gram
   entropy, repeat rate) to the measured BPB, then rank all 1.5 GB in seconds.

**Byte-coverage slice.** The corpus uses 168/256 byte values and is 99.88%
ASCII, so 88 embedding rows and the digit/quote/backslash columns of the head
start dead. ~5M bytes of code, digits and Unicode from the documents the
quality gate already rejects (9 URL/code, 3 high-non-ASCII) fixes that for
0.5% of the budget and removes a real sample-quality failure mode (numbers,
quotes, backslashes).

**Near-dedup:** MinHash is implemented (`--near-dup 0.8`) but off. On
TinyStories, near-duplicates are mostly shared "Once upon a time" scaffolding,
which is *signal* at this scale. Do not rebuild the dataset mid-comparison.

**Packing** is already on (`pack_documents=True`): median document 787 bytes
vs a 2048-byte block means unpacked windows waste >50% of every batch;
boundary-masked packing recovers ~2.6× real positions.

---

## 3. Distillation: three options, only one is cheap

Transformer KD assumes teacher and student share a tokenizer. Here the student
is byte-level, so a token-level teacher needs byte-marginalisation and a
tokenizer-specific approximation. Three Stream-native alternatives:

**A. Context distillation — recommended.** Teacher = *the same weights with a
longer window*. Run the 50M no-grad on T=4096 windows and distill its h=0
distribution into the student on the T=2048 sub-windows. For an SSM this is
strictly more information, not a different model: the teacher's state at
position t has seen 2× the history. It attacks Stream's actual weakness
(bounded recall) with zero new parameters, zero external models, exact vocab
alignment. Cost: one extra no-grad forward ≈ +35% step time.

**B. The ablation is the teacher.** The 10M patch A/B arm you are already
paying for is a free teacher. If `patch=0` wins, use it to distill the
byte-residual route of the 50M `patch=2` student. If `patch=2` wins, use the
10M patch=2 checkpoint as a warm-start/soft-target teacher for the first ~20%
of the 50M run.

**C. Big byte-level teacher — best ceiling, worst cost.** A 200M+ byte model
is forward-only-affordable on a T4 but has to be trained first. Only worth it
if G1 shows Stream losing to a matched byte-level GPT by more than the CI.

**Horizon distillation — the novel bit.** The four heads currently regress to
hard labels with decayed weights `[1, .35, .15, .05]`. Instead distill each
`h_k` head from the teacher's `h_0` distribution at `t+k`. Same forward pass,
no extra cost, and it converts the auxiliary heads from a regulariser into a
usable speculative draft — which is what makes
`projected_tokens_per_speculative_round` actually pay at inference.

Measure with the new `bpb_by_horizon` and `top1_horizons` in
`eval_stream.py`. If `bpb_by_horizon` for k≥2 is no better than the unigram
entropy of the corpus, those heads are dead weight: set `n_predict=2` and put
262k params into `d_state`.

---

## 4. Post-training: the part transformers cannot do as cheaply

**Acceptance-aware fine-tune.** The multi-horizon head *is* a draft model, and
`generate_speculative` / `verify_chunk` already implement the verification
kernel. Fine-tune only the `h≥1` rows of `head` (196k params) for ~2k steps on

```
loss = CE(h_k, y_{t+k}) + λ · KL(h_k || h_0 at t+k)
```

Acceptance rises, decode gets 2–3× faster, parameter count unchanged. Score it
with `projected_tokens_per_speculative_round` — that number is the whole point.

**Best-of-N rejection fine-tune (RFT).** Sample N=8 continuations from the
50M, score with a *free* heuristic verifier (no repeated 8-gram, ends on
terminal punctuation, length in range, no `<|endoftext|>` leakage), SFT on the
winners for ~1k steps. No reward model, no labels, +0 params. This is the
cheapest real sample-quality gain available for TinyStories.

**State priming — Stream-only.** Inference state is O(1), so prefill a fixed
512-byte domain primer once and reuse the state across requests. Post-training
can *learn* the primer by gradient descent on 512 soft bytes (512×D floats =
1.2 MB at D=576). One prefill per session instead of per request.

**Not worth it at 50M:** RLHF/PPO (the reward model would be larger than the
policy), LoRA (nothing to adapt — a full fine-tune is 200 MB), int8
quantisation (inference VRAM is not the constraint).

---

## 5. Squeezing 50M into a T4: the arithmetic

T4 = 15.36 GiB, ~14.5 GiB usable.

- **Training state:** fp16 weights + grads + Adam moments ≈ 8 B/param =
  **0.40 GB** at 49.4M. Not the problem.
- **The scan is the memory story.** The fused/chunked Triton paths save only
  `u, dt, A, B, out` and recompute `a_t` in the backward. The portable path
  materialises `(B,T,H,N)` — at B=16, T_latent=1024, H=1152, N=32 that is
  **1.21 GB per tensor, per layer**, and there are two of them. Never fall
  back to the portable path at 50M. `auto` picks fused because it switches at
  `B·H ≥ 256` and here `B·H = 8·1152 = 9216`.
- **Activations:** ~250 MB/layer at B=16 with the fused scan (saved
  `u/dt/out` ≈ 113 MB, projections ≈ 140 MB), ×22 layers ≈ **5.5 GB**, plus
  logits/CE ≈ 0.3 GB → **~6 GB**. Fits, but with little room for a long
  context or a bigger batch.

**The squeeze: `batch_size=8` × `gradient_accumulation_steps=2`.** Identical
32,768 bytes/step, identical LR schedule, roughly **half** the activation
memory (~3 GB), and the T4 is latency-bound on the sequential scan, so wall
time barely moves. This is the default in `stream_50m_efficient.py`.

Escalation ladder if it still OOMs:

```
B=16 acc1   fastest, ~6 GB      (use only if the 10M peak_vram was comfortable)
B=8  acc2   default,  ~3 GB
B=4  acc4   safe,     ~1.8 GB
+ activation_checkpointing=True      frees per-layer activations, ~25% slower
+ block_size=1024                    halves T, costs long-range context
```

Other T4 facts already exploited: `dtype='float16'` (T4 has no bf16 tensor
cores), fused AdamW, `patch_factor=2` (half the SSM work), and eval at 2% of
training bytes (15 evals × 2 splits × 20 iters).

**The one untested lever:** `torch.compile` (10–30% on paper). Custom autograd
+ activation checkpointing can break it, so A/B it on 20 steps; do not assume.

---

## 6. Gate sequence — what to run, in order

| gate | cost | question | decision rule |
|---|---|---|---|
| **G0** | free | read `eval_10m.json` + `peak_vram` | `late_over_early_bpb > 1.3` → raise `d_state`; `bpb_by_horizon` flat → `n_predict=2`; `peak_vram` near 14 GiB → start the ladder at B=8 |
| **G1** | 205M bytes | equal-param recipe A/B: 14L/256D/N16/full (10,028,544) vs 20L/256D/N32/rank32/s4d (10,033,664) | recipe loses BPB or bytes/s → **do not scale it**; fall back to 18L/512D/full |
| **G2** | 380M bytes | 19M point in the winning family → BPB ∝ N^-α fit | predicted 50M gain inside the 10M CI → spend the compute on the fork in §0 instead |
| **G3** | 60 s | 3-step 50M smoke + 2-step resume | confirms fused scan, finite loss, clean resume, actual peak VRAM |
| **G4** | 988M bytes | the run | — |

G1 is the important one: it is the *only* cheap test of the change that is
worth 17.7M params, and it runs at the scale you can afford to repeat.

```bash
# G1
python train.py config/stream_10m_efficient.py --out_dir=/drive/.../out_10m_eff
python eval_stream.py --checkpoint /drive/.../out_10m_eff/ckpt.pt \
    --dataset tinystories_quality --block_size 512 --max_windows 256 \
    --bootstrap 500 --output /drive/.../eval_10m_eff.json

# G2
python train.py config/stream_19m_probe.py --out_dir=/drive/.../out_19m

# G3 (real shape, tiny step budget)
python train.py config/stream_50m_efficient.py --out_dir=/drive/.../out_smoke --max_iters=3
python train.py config/stream_50m_efficient.py --out_dir=/drive/.../out_smoke --max_iters=5 --resume=auto

# G4
python train.py config/stream_50m_efficient.py --out_dir=/drive/.../out_50m
```

---

## 7. What none of this fixes

Stream's state is fixed-size: no parameter shuffle gives unbounded exact
recall. If G1 shows a large gap to a matched byte-level GPT and context
distillation does not close it, the answer is `n_retrieval` (StreamR) or
`n_delta` (StreamD) — both already implemented — not scale.

And 0.64 epochs means the corpus, not the GPU, is the ceiling. More data beats
a bigger model from here.

---

## Artifacts

| file | what |
|---|---|
| `VECTOR/model.py` | `dt_rank`, `ssm_expand`, `ssm_d_conv` on `StreamConfig`; `dt_rank=0` is byte-identical to the historical block |
| `VECTOR/config/stream_10m_efficient.py` | G1 recipe, 10,033,664 params |
| `VECTOR/config/stream_19m_probe.py` | G2 point, 19,021,056 params, 380M bytes |
| `VECTOR/config/stream_50m_efficient.py` | G4 run, 49,428,864 params, 988.6M bytes |
| `VECTOR/eval_stream.py` | `bpb_by_position`, `bpb_by_horizon`, `late_over_early_bpb` |
| `VECTOR/analyze_budget.py` | timestep-path audit (`saved_total`, `pct_of_block`) |
| `VECTOR/tests/test_dt_rank.py` | 7 tests: shape parity, init scale, step/chunk equivalence, backward |

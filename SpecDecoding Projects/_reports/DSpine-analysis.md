# DSpine applicability analysis for RustingStrata

**Scope:** Investigation only. No RustingStrata source was modified.
Repo investigated: `C:\Users\mmeadow\Documents\Kaleidoscope quant\SpecDecoding Projects\DSpine`
(commit state not checked; all citations are working-tree file:line).

**TL;DR:** DSpine is a *trained, parallel* (non-autoregressive) block drafter.
Its classic form plugs directly into the existing DFlash lane conceptually;
its Qwen4-35B-A3B form ("DSpine2") is a bespoke 5-layer dense drafter that
reads the *target's own* QSA KV / GDN state and was trained for exactly our
model shape (hidden 2048, vocab 248320, 40 layers). It is the only candidate
reviewed so far that simultaneously attacks gaps (a) proposal quality without
ngram repetition, (b) sequential-draft cost, (d) second-model VRAM handicap,
and (e) expensive ngram-miss fallback. It does **not** attack the real
bottleneck unless batched verify is cheap on this box, and a faithful port is
either a medium CUDA project (classic) or a very large one (DSpine2 Triton).

---

## Mechanism

DSpine replaces the usual autoregressive draft (one token at a time) with a
single parallel forward over a block `[anchor, MASK, MASK, ...]`, and fixes
DFlash's weakness — mask positions are initially independent, so inter-token
dependencies are weak — by *Adjacent Causal Injection through depth*
(`README.md:14-16`): after every draft layer, a low-rank "code bridge"
(`sglang_dspine/models/dspine.py:76-352`, `kernels/dspine.py:11-108`)
projects each position's hidden state to a normalised code
(`sqrt(C)·z/||z||`, anchor row replaced by the learned `codebook[anchor]`),
packs `[gate; predecessor_gate; prev] @ codes`, and writes into position *i*
a gated message from position *i−1*'s code:
`gate = σ(q_i + s_{i−1} + b)`, `message = gate ⊙ v_{i−1}`,
`out = raw + rms·(message @ W_write[layer])` (anchor untouched). Each layer
therefore re-conditions token *i* on the *predicted* token *i−1*, so causal
dependence is modelled through depth during one parallel pass. A second,
cheap "serial last-write refinement" tail then redoes only the last layer's
write *exactly*: per position it takes the top-K (power of two, 2..64,
typically 16; `models/dspine.py:28-73`) pass-1 candidates from the target
`lm_head`, builds a K×K score table conditioned on which candidate lane the
predecessor chose (using precomputed tables `TG [V,R]`, `TSV [V,2R]`,
`kernels/dspine.py:327-465`), and walks the chain (greedy `serial_chain`,
or sampled `serial_sample_chain` for temp>0). The resulting block
(gamma = block−1 proposals) is verified by the target exactly like any
speculative draft: greedy = argmax chain, sampled = chain rejection sampling
(`runtime/worker.py:735`, `dspine_mlx/dspine_mlx/propose.py:191-216`,
`generate.py:213-228`).

**Two different things share the name in this repo — do not conflate them:**

| | Classic DSpine (Qwen3-8B, Qwen3.8-27B) | DSpine2 (Qwen4-35B-A3B) |
|---|---|---|
| Draft | DFlash-family transformer + code bridge (`models/dspine.py:388-511`, subclass of `DFlashDraftModel`) | Hand-built `CLSM + QSP-Bridge + CausalTailCorrector` (`models/qwen4_dspine2.py:1-9`), 5 layers, dense SwiGLU MLP (intermediate 6144), **no MoE in the draft** |
| Conditioning | `fc` projection of concatenated target hidden states at `target_layer_ids` (`dspine_mlx/model.py:177,241-250`); own draft KV cache | Reads **target's** QSA KV pools and target GDN recurrent states directly (`qwen4/config.py:22-44`: QSA layers 23,27,31,35,39; GDN only 34 readonly / 38 in-block WY); `zero_draft_kv: True` (`scripts/export_qwen4_dspine2_hf.py:84`) |
| Block | Served 2..trained (16 for b16 ckpts) (`models/dspine.py:439-461`) | **Fixed 8** (7 proposals); server refuses any other `--speculative-num-draft-tokens` (`qwen4/worker.py:361-365`) |
| Precision | BF16 activations mandatory (`models/dspine.py:275-276`); unquantised BF16 `lm_head` required (`runtime/worker.py:664-666`) | FP8-packed weights on SM89+ (one 485 MB FP8 `lm_head` pack serves pass-1, QSP gather and tail rescore, `models/qwen4_dspine2.py:487-495`); BF16 fallback on SM80/86 with zero FP8 tensors (`models/qwen4_dspine2.py:5-6`, `tests/test_qwen4.py:909-995`) |
| Code size | core ~597 + 772 lines (+1195-line worker/sampler) | ~7,150 lines across `qwen4_dspine2.py` (2102) + `qwen4/worker.py` (1855) + `qwen4/kernels.py` (1423) + `qwen4/tail_and_commit.py` (1770), all Triton |

Only DSpine2 matches our target. Only classic DSpine is portable at
reasonable cost. This split drives the whole verdict.

---

## What It Needs

- **Hardware / runtime (as shipped):** CUDA + SGLang **1.0.0 pinned exactly**
  (`pyproject.toml:14`: `sglang==1.0.0`, `torch==2.14.1`,
  `flashinfer-python==0.7.4`), Python ≥3.11, Triton kernels, CUDA graphs per
  batch size. Qwen4 path: TP 1..16 (`spec.py:16`), `pp_size==1`, no
  disaggregation (`spec.py:93-103`); FP8 needs SM89+ (`qwen4/worker.py:370-373`);
  QSA split-K sizing assumes 58–148 SMs (`tests/test_qwen4.py:101-116`).
  MLX path additionally shows a pure single-stream mode (M1+, ~21 GB unified
  memory for BF16 Qwen3-8B, `dspine_mlx/README.md:13-16`) — proof batch-1
  works, but on Apple Silicon, not Windows/WDDM CUDA.
- **Target model:** exact vocab/hidden match enforced at load
  (`runtime/worker.py:692-699`; `dspine_mlx/generate.py:96-103`).
  DSpine2 config defaults are literally our shape: hidden 2048, vocab 248320,
  `target_layer_ids=(19,23,27,31,35)`, `qsa_target_layers=(23,27,31,35,39)`,
  `mask_token_id=248077`, RoPE θ=10⁷ (`qwen4/config.py:14-69`).
- **Draft model:** a separate trained checkpoint (HF):
  `tencent/Qwen3-8B-DSpine-b16`, `tencent/Qwen3.8-27B-DSpine-b16`,
  `tencent/Qwen4-35B-A3B-DSpine2-b8` (`README.md:37-42`). The runtime
  *fails loud* on any config deviation (bridge shape, head_topk agreement,
  causal flag, conv taps — `dspine_mlx/config.py:53-277`).
- **VRAM:** DSpine2 reserves ~1.45 GB for packed draft weights + FP8 lm_head +
  static workspace (`qwen4/worker.py:430-432`); per-request draft state pools
  are tiny (~18 MB for 64 requests, `qwen4/worker.py:689-720`) because there
  is no draft KV; sampling graphs cost ~1.6 GiB for all 8 batch sizes
  (`README.md:168-169`) — at batch-1 only the bs=1 graph is needed.
  Classic DSpine additionally needs the codebook `[V,C]` BF16 plus
  `TG [V,R]` + `TSV [V,2R]` tables (`kernels/dspine.py:327-351`): at
  V=248320 and the witness rank R=512 used by the optimised path
  (`runtime/worker.py:176-187`), TG≈254 MB and TSV≈508 MB before the
  codebook. Code size C for released classic ckpts is **not stated in this
  repo** (unverifiable from the tree).
- **Verify-side extras (optional):** dynamic verification budgets (SPS)
  tuned per hardware/batch (`docs/sps_tuning.md`, `verification/policy.py`),
  confidence calibration shipped as `verification/calibration.json`
  (gamma=15). Both are serving-stack machinery; neither is needed for a
  batch-1 greedy port (full-block verify is the default fallback,
  `docs/sps_tuning.md:65`).

---

## Mapping Onto Our System

Our exact arbiter is already the right shape and would not change:
`verify_greedy` (`RustingStrata/src/gpu_model.rs:4186-4219`) runs one batched
forward, `argmax_rows`, and the `keep` closure counts the accepted prefix;
`step_greedy` (`gpu_model.rs:4104-4106`) is the 1-token degenerate case.
Every DSpine proposal enters exactly there, proposal-only, with
`rollback`/`rollback_tokens` truncating state on partial accept — bit-exact
greedy is preserved by construction *provided the draft never mutates target
state* (see Caveats).

Per lane (our 7):

1. **N-gram-mod (lane 1) — complements; the hybrid already anticipates it.**
   DSpine's MLX mode has precisely our lane-1 idea as an optional `--copy`
   path: if the last `copy_min` (default 12) tokens occurred earlier, propose
   the continuation (starting at 4 tokens, doubling to 15 on full accept)
   and skip the draft entirely (`dspine_mlx/generate.py:52-78,189-199`,
   `dspine_mlx/README.md:110-123`). That is FlashCascade's ngram bypass
   re-derived; RustingStrata's `ngram_spec_step` (`gpu_model.rs:6243-6284`)
   already does it. DSpine adds nothing here except the doubling-length
   heuristic, which is a 5-line tweak if wanted.
2. **Ext-draft lane (lane 2) — replaced.** `ext_draft_spec_step`
   (`gpu_model.rs:5924-6040`) spends one sequential `step_greedy` per draft
   token (`gpu_model.rs:5981-5991`) on a second full MoE model and then pays
   re-anchor copies (`gpu_model.rs:6013-6037`). DSpine drafts the whole
   block in **one** parallel forward (classic: small DFlash transformer;
   DSpine2: 5 dense layers reading target state) and has no expert streaming
   at all. This is the single biggest synergy: gaps (b) per-token draft cost
   and (d) second-model VRAM handicap are both removed, because the draft
   becomes ~1.45 GB resident instead of a second 35B GGUF + shrunken expert
   pools (480→300).
3. **Hybrid FlashCascade (lane 3) — plugs into the miss branch.**
   `hybrid_spec_step` (`gpu_model.rs:6122-6237`) already routes: strong
   ngram hit → verify directly (`gpu_model.rs:6131-6152`, gate
   `len>=14 && order>=8`); miss → `spec_step`/`ext_draft_spec_step`
   (`gpu_model.rs:6161-6201`). Dropping a `dspine_spec_step` into that miss
   branch is a one-line dispatch change (`gpu_model.rs:6162`), keeping the
   ngram fast path and its 96.2%-acceptance bursts untouched. Gap (e)
   (ngram miss → expensive chain fallback) is exactly what this fixes.
4. **LoopMax block-extend (lane 4) — superseded in spirit.** `ext_block_extend`
   (`gpu_model.rs:5869-5922`) Jacobi-corrects an ngram seed with batched
   draft passes, proposal-only, state rewound after. DSpine's adjacent
   injection is the *trained* version of the same idea: one pass, dependency
   carried through depth instead of re-forwarding. They are mutually
   exclusive per round (DSpine block inputs are `[anchor, MASK…]`; seeding
   predicted tokens into mask slots deviates from its training distribution).
   Keep LoopMax only if ext-draft remains as a fallback.
5. **SoloSpec lane infra (lane 5) — alternative occupant of the same slot.**
   Our SoloSpec infra (PEFT LoRA → q/k/v/o, `--spec-adapter`/`--spec-head`
   pair validation in `RustingStrata/src/cpu_tree.rs:440-475`, CUDA
   `solospec_topk`/`litetree_score` in `src/backend.rs:413-430,1242-1285`)
   has no trained adapter. DSpine classic is another trained self-drafter
   for that slot, but it is **not** a LoRA delta: it needs a whole draft
   transformer + bridge weights + codebook + TG/TSV tables. Reuse is limited
   to the top-k machinery: `gpu.topk_rows` (`gpu_model.rs:4136,5542`) returns
   top-K rows, but DSpine's tail needs *ascending-id stable* top-K
   (`kernels/dspine.py:165-207`, two-stage 64-chunk method) plus a K×K
   serial table — a new kernel, though small. If we ever train, DSpine's
   training recipe (external, see below) is the thing to copy, not its
   checkpoint format.
6. **TreeGraft / MTP / DFlash / EAGLE3 (lane 6) — classic DSpine *is* a
   DFlash.** `spec.py:25-26` (`is_dflash_family`), `DSpineDraftModel`
   subclasses `DFlashDraftModel` (`models/dspine.py:388`). RustingStrata's
   `dflash_spec_step` (`gpu_model.rs:5407-5619`) already has the skeleton:
   parallel block forward over mask embeddings, CUDA-graph capture keyed by
   block size (`gpu_model.rs:5476-5487`), selector/markov candidate paths
   (`gpu_model.rs:5528-5611`). Classic DSpine would slot in as: bridge write
   after each of the 6 draft layers + refinement tail replacing the plain
   argmax-row read (`gpu_model.rs:5606-5611`). That is a medium port, not a
   new lane. DSpine2 does **not** fit here: its `mtp_slot0`/`slot_init` entry
   (`qwen4/config.py`, `models/qwen4_dspine2.py:510-526`) is a custom
   5-layer backbone, not an `mtp_run` head (`gpu_model.rs:6335-6349`).
7. **B1 packed BF16 expert tier + draft VRAM knobs (lane 7) — direct cost.**
   Classic tables (codebook+TG+TSV) and DSpine2's 1.45 GB pack both come out
   of the same 12 GB that sizes expert pools. DSpine2 is far cheaper than a
   second full model but still not free: expect pool slots to shrink
   somewhat (unmeasurable from this repo; on 12 GB WDDM with desktop sharing,
   budget ~1.5–2 GB resident draft). DSpine2's FP8 lm_head pack (485 MB)
   additionally duplicates a head RustingStrata dequantises from Q4_0 on the
   fly — acceptable, but it is VRAM spent to avoid a dequant we may not need
   at batch-1 (7 rows × 248320 is small).

**Concrete touch points** (all in `RustingStrata/src/gpu_model.rs` unless noted):

- `verify_greedy:4186` — unchanged arbiter; feed `[anchor, dspine_block]`.
- `step_greedy:4104` — fallback when draft unavailable / block < 2 /
  `rope_offset!=0`, mirroring `ext_draft_spec_step:5927` guards.
- `ngram_spec_step:6243` — unchanged; DSpine only on miss (via hybrid).
- `ext_draft_spec_step:5924` — bypassed entirely if DSpine is exclusive;
  its sequential loop at `:5981-5991` is the cost being deleted.
- `hybrid_spec_step:6122` — miss branch `:6161-6164` dispatch point.
- `ext_block_extend:5869` — gate off when DSpine owns the round (both are
  greedy batched-proposal mechanisms with state save/restore).
- **Re-anchor (`gpu_model.rs:5930,6013,6185`)** — DSpine2 eliminates the
  bidirectional copy (draft *reads* target pools; per-request
  `h_prev/aux_prev/bnd` updated by a commit kernel, `qwen4/worker.py:1199-1246`)
  but demands a new commit in our terms: after `verify_greedy`, capture the
  accepted rows' final hidden + 5 aux taps + GDN boundary inputs (3 rows ×
  layers 34/38) + QSA selected-slot indices, and truncate those pools in
  `rollback` alongside KV/DeltaNet state (`gpu_model.rs:4819-4894`).
  Classic DSpine's analogue is MLX's `append_context` of verified hidden
  rows into the draft KV cache (`dspine_mlx/model.py:267-281`) — equivalent
  work to our existing `ext_draft_pend` bookkeeping (`gpu_model.rs:5948-5979`).
- **Draft pools** — new allocations sized *before* expert pools: draft
  weights, codebook/TG/TSV (classic) or FP8 packs + workspace (DSpine2,
  `models/qwen4_dspine2.py:133-355`; at batch-1 the max_bs=32 workspace
  collapses to bs=1). SGLang sizes this via `preloaded_weights_bytes`
  (`qwen4/worker.py:430-432`); we would need the same accounting in
  `expert_cache.rs` pool sizing or the 480→300 handicap returns.
- **Delta snapshot cap** — `spec_draft_cap` (`gpu_model.rs:119-122`) caps
  proposals at `nsnap` when DeltaNet layers are present. DSpine2's fixed
  block of 8 is incompatible if `nsnap < 7`; classic's 2..trained flexibility
  (`models/dspine.py:446-449`) avoids the issue. Actual `nsnap` for our
  Qwen4 GGUF is in the model config, not verified here (flagged below).

---

## Strengths

- **Best published acceptance at equal budget (greedy).** Qwen3-8B, T=0,
  acceptance length averaged over 7 benchmarks: DSpine **7.83** vs DSpark
  7.44, DFlash2 7.55, DFlash (official ckpt) 5.92 (`README.md:50-61`) —
  trained on identical data/budget, so the gain is the mechanism, not data.
- **Single-stream proof.** MLX, Qwen3-8B BF16, M4 Pro: 15.37 → **38.52 tok/s
  (2.50×)**, accept length 6.53 at block 16 (`dspine_mlx/README.md:173-183`).
  For the hybrid Qwen3.8-27B on MLX: 4-bit target 31.9→**64.7 tok/s (2.03×,
  block 5)**, 8-bit 2.91×, BF16 4.31× (`dspine_mlx/README.md:157-167`) —
  i.e. it already works on a hybrid DeltaNet+attention target, with exact
  rollback of recurrent state (`dspine_mlx/README.md:131-137`,
  `dspine_mlx/hybrid.py`).
- **Draft cost is one dense forward, not gamma forwards.** Classic: one
  DFlash block pass + K×K tail. DSpine2: 5 dense layers, zero draft KV,
  ~1.45 GB packed (`qwen4/worker.py:431`), 485 MB FP8 head shared across
  three roles (`models/qwen4_dspine2.py:487`). On a GPU-resident draft this
  is milliseconds against a ~300 ms CPU-streamed verify — the exact
  inversion of our ext-draft lane's cost profile.
- **Trained for our exact architecture.** DSpine2's config *is* Qwen4-35B-A3B
  (2048 / 248320 / taps at 19..39 / GDN at 34,38). No other reviewed project
  ships a checkpoint for this target; the HF checkpoint
  `tencent/Qwen4-35B-A3B-DSpine2-b8` exists (`README.md:41`).
- **Greedy path is simple and exactness-friendly.** Greedy = argmax chain
  over a K×K table (`runtime/worker.py:735`); MLX greedy verify is plain
  argmax-prefix (`dspine_mlx/sampler.py`, used at `generate.py:213-214`).
  Nothing in the greedy path needs distributions, RNG, or calibration.

## Caveats & Weaknesses

- **Exactness risk is concentrated in state sharing, not acceptance.**
  DSpine2's draft reads target QSA KV and GDN pools and its in-block WY GDN
  reader computes *within-block* recurrence (`qwen4/config.py:38-44`).
  If any draft write leaks into target recurrent/KV state for positions
  beyond acceptance, the next exact step is silently corrupted — fatal for
  bit-exact greedy. SGLang survives via hook-captured taps and commit-only-
  accepted kernels (`qwen4/worker.py:768-896,1199-1246`); we would need the
  equivalent transaction discipline around `save_state`/`rollback`
  (`gpu_model.rs:4237-4262,4819-4894`). Classic DSpine is safer here: draft
  KV is its own, and MLX `trim` only touches target cache
  (`dspine_mlx/target.py:414-453`).
- **Port cost is dominated by the stack, not the idea.** As shipped it needs
  SGLang 1.0.0 internals, Triton, FlashInfer, FA3/FA4 and CUDA graphs
  (`pyproject.toml:14`). None of that runs in a Rust/Windows/WDDM box. The
  Qwen4 path is ~7,150 lines of Triton tied to SGLang pool layouts (NHD/HND
  KV, FP4 KV modes, TP sharding) — porting it faithfully is a multi-week
  kernel-rewrite with high subtle-bug risk. The classic path (~1,370 core
  lines + sampler) is the only realistically portable piece.
- **Fixed vs flexible block.** DSpine2 refuses served block ≠ 8
  (`qwen4/worker.py:361-365`) — no graceful degradation when `nsnap`,
  context room, or verify cost argues for a shorter block. Classic allows
  2..trained (`models/dspine.py:446-449`).
- **Tap semantics are load-bearing and easy to get wrong.** MLX captures
  layer *outputs* via hooks (`dspine_mlx/target.py:87-99,313-323`); SGLang
  DSpine2 captures at layer+1 *inputs* (`qwen4/worker.py:838-895`). Our
  `row_ptr` hidden rows (`gpu_model.rs:6323-6331`) must match the training
  convention exactly or acceptance collapses (output stays exact — verify
  still gates — but speed vanishes). Whether RustingStrata's QSA/PLE ring
  layout matches SGLang's QSA KV pools and `k_sel=2048` top-k slot indices
  (`qwen4/config.py:65`, `qwen4/worker.py:1170-1193`) is **unverifiable from
  this repo** and is the pivotal unknown for DSpine2.
- **Trained against a different target numerics.** Checkpoints were trained
  against BF16/FP8 Qwen4 in SGLang. Our target is Q4_0 GGUF + klsb exact.
  Proposals remain legal (verify arbitrates), but hidden-state conditioning
  and argmax-near-tie behaviour differ; acceptance on our target is
  **unmeasured anywhere in this repo** (no Qwen4 acceptance numbers at all —
  `README.md:141-171` is a serve command only; model-card numbers are
  external, unverifiable offline).
- **Sampled path is weaker and more complex.** At T=1 DSpine (6.98) trails
  DSpark (7.44) (`README.md:57-61`), and sampled correctness depends on an
  exact sparse-q rejection sampler that *refuses stale state*
  (`runtime/worker.py:1096-1119`) plus TF32-off fp32 tables
  (`runtime/worker.py:86-93`). For our greedy-only hard constraint: ignore
  the sampled path entirely (greedy chain only).
- **VRAM on 12 GB WDDM.** ~1.45 GB pack + (classic) up to ~0.75 GB tables +
  graphs, on a desktop-shared card. Smaller than a second model, but the
  expert-pool handicap does not vanish; it shrinks from "second model" to
  "1.5–2 GB resident draft". B1 tier interactions are unmeasured.
- **Batch-1 viability is proven only where verify is flat.** MLX hybrid
  numbers explicitly rely on "a quantized 27B forward costs about the same
  for 1 to 5 tokens" (`dspine_mlx/README.md:152-155`). Our verify is
  CPU-expert-streaming-bound, so block cost scaling is the open question
  (see Expected Gain). SPS/dynamic-width tuning exists precisely because
  verify width trades against cost per hardware (`docs/sps_tuning.md:3-5`).

## Training Needed?

**Yes for a first-class port; maybe not for a trial.**

- Classic Qwen3-8B ckpts: trained on Open-PerfectBlend (`mlabonne/
  open-perfectblend`), same budget as baselines (`README.md:47-48`).
  Training code is *not in this repo*: it lives in SpecForge PR #1038
  (`README.md:197-200`, `README.md:30`) — external, unverifiable offline.
- DSpine2 Qwen4: `scripts/export_qwen4_dspine2_hf.py:137-243` consumes an
  external learner checkpoint (`weights_final.pt` + `spec.json`,
  arm `M3_clsm_qsp_nolex`). Training data, budget, and steps for Qwen4 are
  **not disclosed in this repo** (`trained_steps`/`seen_tokens` are copied
  from the ckpt if present, `export_qwen4_dspine2_hf.py:199-201`).
- A zero-shot trial with the published DSpine2-b8 checkpoint is *possible*
  (proposal-only ⇒ wrong taps only cost acceptance, not correctness), but
  acceptance against our Q4_0/kLSB target with RustingStrata tap semantics
  is genuinely unknown. A production port almost certainly needs retraining
  or fine-tuning against traces from the exact decoder — which also plugs
  our gap (g) "no trained self-drafter" permanently, and is a bigger
  commitment than SoloSpec LoRA training would be.

## Expected Gain On This Hardware

No Qwen4 numbers exist in-repo, so this is a sensitivity model, not a
measurement. Let T₁ = 309 ms/token (3.24 tok/s plain). Per round:

```
tok/s = (E[accepted] + 1) / (T_verify(B)·handicap + T_draft + T_overhead)
```

DSpine2: B=8 (7 proposals). `T_draft` for one dense 5-layer forward +
FP8-head pass-1 over 7 rows is GPU-resident and small (order 5–15 ms;
estimate, unmeasured) — negligible next to a CPU-streamed verify. The two
unknowns are `T_verify(8)/T₁` and `E[accepted]` on *our* target.

| Scenario | E[acc] (of 7) | T_verify(8) | handicap | tok/s | vs plain 3.24 | vs hybrid ≤3.7 |
|---|---:|---:|---:|---:|---:|---:|
| Optimistic (hot experts shared, ckpt transfers) | 4 | 1.3×T₁ | 1.15× | ~10.5 | 3.2× | 2.8× |
| Middle | 3 | 2.5×T₁ | 1.15× | ~4.4 | 1.4× | 1.2× |
| Pessimistic (verify cost ~linear in block) | 4 | 5×T₁ | 1.15× | ~2.8 | 0.9× | worse |
| Ckpt doesn't transfer (acc≈1) | 1 | 2.5×T₁ | 1.15× | ~2.2 | worse | worse |

Break-even vs plain exact: need `(E[acc]+1) > T_verify(B)/T₁ × handicap`.
Our existing data points bound this: ngram-only hits 5.07 tok/s on repetitive
text (verify amortises when the same experts recur) but 3.24 on fresh text,
and FlashCascade sustains 96.2% acceptance yet only 2.3–3.7 tok/s — i.e. on
this box, *draft cost + pool handicap*, not acceptance, has been the binding
constraint. DSpine2 attacks exactly that term (parallel dense draft, no
second expert pool), which is why the optimistic row is credible **iff**
`T_verify(8)/T₁ ≲ 2.5`. That ratio is measurable today with existing
instrumentation (`STRATA_VK_PROF`, `gpu_model.rs:4192-4216`) and should gate
everything else. Classic DSpine at block 16 would raise the ceiling
(MLX accept length 6.53) but requires a Qwen4 classic checkpoint that does
not exist in the release list (`README.md:37-42`) — i.e. training.

## Verdict

**Adopt after <condition> — the mechanism and (for a trial) the DSpine2
checkpoint; skip the SGLang/Triton runtime wholesale.**

Conditions, in order (each is a kill-gate):

1. **Measure `T_verify(8)/T₁` and the draft-residency handicap** on the
   target box (existing `verify_greedy` profiling + pool sizing). If the
   ratio is ≳3, no parallel drafter beats ngram-only on fresh text here —
   skip everything except the copy-doubling tweak.
2. **Offline acceptance probe:** dump RustingStrata hidden taps / QSA slots
   for representative prompts, replay the published DSpine2-b8 draft against
   them (Python harness), and score `E[accepted]` against exact greedy
   continuations. Proceed only if `E[acc] ≳ 3` of 7. This also resolves the
   tap-semantics and `nsnap` unknowns before any CUDA is written.
3. **Port narrowly:** greedy-only. Classic-style bridge + serial refinement
   tail inside the existing DFlash lane (`dflash_spec_step` skeleton,
   `gpu_model.rs:5407`), dispensed from `hybrid_spec_step`'s miss branch
   (`gpu_model.rs:6162`), committed through `verify_greedy` + `rollback`.
   Do not port SPS calibration, sampled chains, TP, FP4-KV formats, or
   CUDA-graph sampling. Budget the ~1.5 GB draft residency into expert-pool
   sizing up front.
4. **Retraining decision last:** if the probe shows the mechanism works but
   the ckpt doesn't transfer to Q4_0/kLSB, the follow-up is a training run
   (SpecForge recipe, traces from our exact decoder) — at which point
   DSpine-vs-SoloSpec becomes a training-budget decision, not a porting one.

If condition 1 or 2 fails: **skip**. The idea (adjacent causal injection)
remains the best-documented upgrade path for our DFlash lane when training
capacity exists.

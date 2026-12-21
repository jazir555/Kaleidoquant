# WaveFront Decoding — Applicability Analysis for RustingStrata (Qwen4-35B-A3B)

**Subject:** `SpecDecoding Projects\wavefront-decoding` (2 commits, 2026-09-26; `README.md:1-7`)
**System judged against:** RustingStrata Qwen4-35B-A3B exact decoder as briefed — 40 distinct
layers, MoE 256 experts/layer top-~8, DeltaNet recurrent (sequence-axis) layers, PLE rings,
QSA layers, embd 2048, vocab 248320, Q4_0 GGUF + exact klsb sidecar, bit-exact greedy,
12 GB VRAM Windows/WDDM box, batch-1, per-token cost dominated by CPU-side expert streaming
(~2 GB/token). Baselines (`-n 64`, ctx 2048): plain exact 3.24 tok/s (308.6 ms/tok);
n-gram-only 5.07 tok/s repetitive (197.2 ms/tok, 1.56×) / 3.24 fresh; chain/hybrid
2.3–3.7 tok/s (270–435 ms/tok).
**Investigation only. No RustingStrata source was modified.**

---

## Mechanism

WaveFront Decoding (WFD) is training-free, lossless self-speculative decoding native to
*looped/recurrent-depth* language models, where one weight block is applied `T_total` times
per token (Parcae `T_total=8`, Ouro `T_total=4`, Huginn `T_total=32`;
`experiments/exp2_spec_bench/run.py:53-70`, `:8-10`): each token is split into a prelude `P`,
one recurrent-core step `R`, and a coda+head `C` (`src/decoding/blocks.py:22-68`), and when a
token reaches shallow draft depth `T_draft` (e.g. 4 of 32, 1–2 of 4;
`src/decoding/policy.py:18-19`) a *copy* of its hidden state is run through `C` to propose the
next token (`src/decoding/parcae_blocks.py:575-579`, copy-on-draft-point in `R_dyn`), while the
original keeps stepping; tokens are staggered diagonally into a wave of width
`W = T_total/T_draft` (`policy.py:50-51`), every scheduler iteration advances the whole wave by
one batched `R` tick (per-step-slot varlen attention, `parcae_blocks.py:310-353`), the leader
reaching `T_total` is verified at full depth and its argmax is chain-compared against the next
token already in the wave (accept longest prefix, first mismatch commits the gold and rolls
back everything after it — cascade; `src/decoding/scheduler.py:146-201`), and a new leading-edge
draft enters every `T_draft` ticks (`scheduler.py:207-217`), so in steady state ~1 token commits
per tick with the draft for the next position produced as a free byproduct of work already being
done; a second scheduler in the same repo, Draft-then-Verify (DtV,
`scheduler.py:228-367`), drafts `γ` tokens autoregressively at shallow depth and then *continues
the same saved hidden states* from `T_draft` to `T_total` in parallel for verify (nested reuse,
`scheduler.py:246-250`).

---

## What It Needs

|Requirement|Evidence in repo|Present for Qwen4-35B-A3B?|
|---|---|---|
|**Looped-depth model**: same block re-applied `T_total`×/token, LM head usable at intermediate depths (trained variable recurrence)|Registry is only Parcae/Ouro/Huginn (`exp2_spec_bench/run.py:53-70`); `RecursiveLM.forward(num_iterations, return_intermediates)` (`src/recursive_models/base.py:38-64`); intermediate-vs-final top-1 acceptance is the exp1 metric (`src/eval/acceptance_rate.py:43-121`)|**No.** 40 *distinct* layers (brief). RustingStrata represents this as identity `phys_layer[il]==il` unless looped (`src/config.rs:353-354`, `:475-487`). There is no depth axis and no trained shallow-depth logits.|
|**No separate draft model / no adapter** (same weights draft and verify)|`README.md:3-4` "training-free, lossless self-speculative"; one `RecursiveBlocks` per checkpoint (`blocks.py:22-83`)|Would be the prize — but only obtainable because looped pretraining makes depth-`T_draft` a competent drafter (see Training).|
|**Dense BF16 weights resident on GPU**, per-token cost = sequential depth steps × weight reads|All benchmarks BF16 CUDA (`exp2 run.sh:57`, `exp4_emu/run.py:57-83`); attention via torch-SDPA default / FA4-CuTeDSL (`src/decoding/fa4_attention.py:24-37`, `:93-95`); env probe targets A100/H100/B200/GB10 (`env/verify_env.py:42-58`)|**No.** Q4_0 + klsb exact kernels, experts mostly streamed from host RAM/page cache (~2 GB/token). The cost WFD amortizes (GPU weight-bandwidth per recurrent step) is not our bottleneck.|
|**Per-step-slot KV cache**: one buffer per (prelude/core-recurrence/coda) slot, position == index|StaticKVCache slot layout `n_prelude + r*n_core + l` (`src/decoding/kv_cache.py:12-22`, `:39-61`); Huginn slots = `2+4·T+2` = 132 at T=32 vs 8 at KV-share `s=1` (`experiments/exp4_emu/run.py:39-41`)|KV multiplies by `T_total`. On 12 GB shared WDDM this replaces the second-model VRAM problem with a ×T KV problem (see Caveats).|
|Data/training|None at decode time; Spec-Bench prompts for exp2 (`exp2 run.py:89-125`), GSM8K/MATH-500 for exp3|—|

Hardware actually benchmarked: **A6000** for all figure data (`figures/speedup_over_acceptance.py:3`,
`figures/scatter_plot_draft_depth.py:3`, `figures/speedup_over_seq.py:3`); B200/GB10 mentioned only
as env-probe targets (`verify_env.py:6-9`). No Windows/WDDM, no 12 GB, no MoE, no quantized weights
anywhere in the repo. Flagged: the `external/parcae` submodule is **not initialized** in this
checkout (empty dir), and no `results/` JSON exists, so figure curves cannot be regenerated here.

## Mapping Onto Our System

The one-sentence mapping: **WFD's core trick — batch `W` tokens through shared weights so each
weight read serves `W` tokens — is already our batched `verify_greedy`; its novel part — producing
drafts for free as a shallow-depth copy of a token mid-flight — requires a trained depth axis that
Qwen4 does not have.** Per lane:

|Our lane (touch point)|WFD relation|
|---|---|
|**1. N-gram-mod** (`ngram_spec_step`, `gpu_model.rs:6243-6284`)|No replacement. N-gram drafts are free because they are dictionary lookups; WFD drafts are free because they are depth copies. Both feed the same argmax-chain verify (`verify_greedy` keep-closure, `:4186-4219`, `:6270`). WFD has nothing to say about n-gram misses (gap e).|
|**2. Ext-draft + RE-ANCHOR** (`ext_draft_spec_step:5924-6040`; `ext_draft_reanchor:5767`, copy at `:5795-5859`)|WFD would *replace the need* for a second model and hence for re-anchor — if the model were looped. For Qwen4 it cannot. Note the structural rhyme: WFD's rollback (`src/decoding/state.py:102-109`, `drop_positions_at_and_after`) ↔ our `rollback/rollback_tokens` + recurrent-state restore; WFD's draft-copy-at-`T_draft` ↔ our re-anchor copy of exact KV/Delta/PLE/QSA state into the draft (`gpu_model.rs:5805-5857`). Both exist to stop a drafter drifting from exact state — we already pay this cost explicitly.|
|**3. Hybrid FlashCascade** (`hybrid_spec_step:6122-6237`)|No plug-in. Cascade ordering (free n-gram first, paid chain on miss) is orthogonal to WFD's diagonal scheduling, and our 96.2% acceptance already exceeds WFD's measured α (below).|
|**4. LoopMax block-extend** (`ext_block_extend:5869-5922`, `STRATA_EXT_BLOCK` Jacobi rounds over the draft's own block, then rewind)|**Closest existing analogue — already implemented.** WFD's DtV scheduler (`scheduler.py:291-319`) is the same shape: batched shallow passes to correct/extend a block, then parallel continuation. Difference that matters: DtV *reuses* the draft hidden as the verify prefix (`scheduler.py:248-250` "nested reuse, nothing recomputed"), which is exact only because draft and verify are the same weights/depths. Our draft lane explicitly forbids this: committed KV/recurrent/PLE state untouched, draft rows live in uncommitted cache and are overwritten by the exact verify (`gpu_model.rs:3581-3587`). Batched Jacobi drafting is therefore **not** a gap WFD plugs — it is lane 4, done.|
|**5. SoloSpec** (`--spec-adapter` PEFT LoRA on q/k/v/o, `--spec-head` LiteTree, CUDA topk; `solospec_draft_forward_gpu:3588-3611`, cloned DeltaNet stacks `:3420-3453`, `:3583-3585`)|This is where a WFD-*shaped* Qwen4 drafter would live: a batched block draft over cloned recurrent state, proposal-only, verified by `verify_greedy`. But WFD's selling point is "no training" — for Qwen4 the shallow drafter must be *trained* (LoRA/head), which is exactly the untrained-adapter gap (g) WFD was supposed to plug. WFD does not plug it; it relocates it into looped pretraining. Its batched-draft engineering (draft KV in uncommitted rows, cloned recurrent stacks) is already lane 5's design.|
|**6. TreeGraft / MTP / DFlash / EAGLE3** (`spec_step:6046-6117`, `verify_tree_sampled_target:4098-4101`, tree capacity `:3381`)|No interaction. WFD is a chain (not tree) method; its verify chain (`scheduler.py:155-201`) is the same longest-prefix law our lanes use.|
|**7. B1 packed BF16 tier + draft pools** (`load_part_snap` draft-pool reserve `STRATA_DRAFT_POOL_MB:1318-1325`; `ExpertCache` budget `:2104`)|WFD needs no draft model, so no draft pool — but needs ×`T_total` KV slots instead (`kv_cache.py:12-16`). On this card that trade is not obviously better: target pools already shrink 480→300 with a draft loaded; ×T KV at ctx 2048 (our baseline) plus `W` in-flight DeltaNet/PLE/QSA snapshots (our rollback is bounded by `nsnap`, `spec_draft_cap` at `:5889`, `:5925`) would squeeze the same 12 GB from the other side.|

Concrete touch points, honestly assessed:

- **`verify_greedy` (`gpu_model.rs:4186`) / `step_greedy` (`:4104-4106`)**: reusable as-is; WFD's greedy acceptance (`src/decoding/acceptance.py:47-58`, argmax-equality) is exactly our `keep` closure `(0..k).take_while(|&i| am[i]==toks[i+1])`. No change needed or possible.
- **`ngram_spec_step` / `hybrid_spec_step` / `ext_draft_spec_step`**: a WFD wave would be a *new* entry point beside these, but its per-tick primitive ("advance all in-flight tokens one depth step") has no Qwen4 counterpart — our `pass(nt)` (`:4200`) advances `nt` *positions* through all 40 layers, not one token through `nt` depths.
- **`ext_block_extend`**: as above, already the batched-draft idea; WFD adds nothing here.
- **Re-anchor**: WFD's equivalent is inherent (same weights ⇒ draft state *is* verify state at shallow depth). The copy machinery at `:5795-5859` is the price of having a separate draft model; WFD avoids it only by not having one.
- **Draft pools**: see lane 7.

One genuine transfer: **evaluation methodology**. Exp4 injects an emulated Bernoulli(α)
acceptance stream into the real schedulers (`src/decoding/emu.py:19-35`,
`experiments/exp4_emu/run.py:121-123`) to measure speedup-vs-α before any drafter exists, and
exp5 replays forced steady-state schedules (α=1, eager vs CUDA-graph) for pure-cost curves
(`src/decoding/forced_schedule.py:3-7`). That harness idea — measure tokens/verify × cost/verify
on *our* CPU-bound cost curve as a function of assumed α and burst width `W` — is adoptable
verbatim and cheap.

Also genuine but out-of-scope: RustingStrata already supports a *looped* architecture
(`sensenova_loop`: `loop.start/end/count` → repeating `phys_layer`, `src/config.rs:443-487`;
test expects `phys_layer == [0,1,0,1]`, `src/model.rs:5712`). If that model's weights are trained
for variable loop depth with a usable intermediate head, native WFD is the right algorithm *for
that model*. That is not the Qwen4 workload baselined above and is flagged unverifiable from this
checkout (no such GGUF inspected).

## Strengths

1. **Training-free and second-model-free** for looped models (`README.md:3-4`): plugs gaps (d)
   VRAM handicap and (g) no trained self-drafter *in its native setting* — drafts are byproducts
   of verify work already scheduled.
2. **Lossless under greedy** at full-depth verify with KV-sharing off: acceptance is argmax
   equality, reject commits the gold (`acceptance.py:5-6`, `:47-58`); temperature mode is
   speculation-sampling exact *in distribution* (`acceptance.py:140-160`). Caveat stated by the
   authors themselves: bf16 batch-shape drift means token streams can diverge from AR despite
   algorithmic identity (`src/decoding/benchmark.py:9-14`) — acceptable there, **not** acceptable
   against our bit-exact klsb reference (see Caveats).
3. **Real measured acceptance on looped models**: α = 0.92 (Ouro-2.6B) and 0.94 (Huginn-3.5B),
   batch-1, 1k prefill, 512 decode, A6000 (`figures/speedup_over_acceptance.py:1-5`, `:22-23`);
   one fully-hardcoded point: Huginn-3.5B `T_draft=4`, walltime 51 144.6 ms vs AR 129 992.9 ms
   for 512 tokens at α=0.8806 → **2.54× (253.9 → 99.9 ms/tok)**
   (`figures/scatter_plot_draft_depth.py:26-35`). This is the only speedup number in the repo
   verifiable without the missing `results/` JSONs.
4. **Batch-1 native**: all figure studies are batch-1 first (`speedup_over_seq.py:3`,
   `exp5_graph/run.py:3-4`), so gap (f) is not a blocker in principle.
5. **Two schedulers, honestly compared**: diagonal WFD vs nested-reuse DtV share one P/R/C
   primitive set (`blocks.py:85-109`), and exp4's emulated-α design separates "is the schedule
   fast if α holds?" from "does α hold?" — good methodology (see transfer above).

## Caveats & Weaknesses

- **Exactness risk — the hard constraint.** Native WFD at `T_total` verify, KV-share off, is
  greedy-lossless *modulo bf16 drift* (`benchmark.py:9-14`); our constraint is bit-exact vs the
  klsb reference, and we already know batched-vs-sequential rows can differ at near-ties
  (`gpu_model.rs:6044-6045`). Worse, two of WFD's three headline levers are explicitly lossy and
  would be forbidden: KV-sharing budget `s` (depths share slots round-robin;
  `experiments/exp3_accuracy/run.py:61-63`; the Huginn comment cites GSM8K 78.9→18.7 from
  first-step reuse, `src/decoding/huginn_blocks.py:141-155`) and adaptive-`T` early exit
  (verify commits at shallow depth; `exp3 run.py:64-71`). Temperature mode is distribution-exact
  only (`acceptance.py:24-30`). Any Qwen4 adaptation must therefore keep `verify_greedy` on the
  exact model as sole arbiter — at which point it is no longer WFD but lanes 2/4/5 again.
- **Architecture assumption is load-bearing, not incidental.** The entire gain comes from
  `T_total` = 32 (Huginn) or 8/4 sequential re-applications of shared weights per token being
  batchable across a wave. Qwen4 does one pass of 40 distinct layers per token; there is no
  sequential depth to parallelize, and a "shallow draft" (early layers + head) is out-of-distribution
  — the repo itself warns that exceeding/outside trained depth is OOD
  (`exp2 run.py:165-172`). Expected α for untrained early-exit on a 248320 vocab is ≈0.
- **Cost-model inversion on this hardware.** WFD amortizes *GPU weight reads* across wave rows.
  Our `verify_greedy` already reads each weight once per batched pass (`gpu_model.rs:4108-4109`
  "each weight read once"), and our bottleneck is *host→VRAM expert streaming*, whose cost grows
  with the union of experts across rows (top-8×256/layer). A wave tick on Qwen4 would be a full
  40-layer batched forward ≈ a verify pass, committing 1 token per `T_draft` ticks — strictly
  worse than committing a whole accepted burst per verify pass as lanes 1–4 do.
- **VRAM.** Per-step-slot KV ×`T_total` (132 slots Huginn no-share vs 8 shared,
  `exp4 run.py:39-41`); the seq/batch figure studies explicitly draw OOM crosses without KV
  sharing (`figures/speedup_over_seq.py:4-6`, `figures/speedup_over_batch.py:5-6`). Add `W`
  in-flight copies of DeltaNet conv/state, PLE rings and QSA rings — state our current lanes
  snapshot only at burst boundaries (`nsnap`-bounded, `gpu_model.rs:4789-4798`).
- **Complexity.** A faithful port means rewriting the forward into P/R/C depth-split primitives
  per architecture (Parcae 597 lines, Ouro 502, Huginn 292, plus FA4 backend 381, KV cache,
  batch scheduler, CUDA-graph engines) — for a model family (dense looped transformers) that is
  not our workload, with MoE/DeltaNet/PLE/QSA/klsb all unaddressed.
- **Batch-1 viability**: fine in native setting (figures are batch-1); irrelevant here because
  the depth axis is absent.
- **Unverifiable claims (flagged):** (i) paper arXiv:2609.23033 (`README.md:7`) — no PDF in repo,
  ID is future-dated relative to knowledge; (ii) all `results/exp2|exp3|exp4/*.json` referenced by
  `figures/*.py` are absent from this checkout, so speedup-over-α/batch/seq curves beyond the one
  hardcoded Huginn point cannot be checked; (iii) exp4 headline speedups use *emulated* Bernoulli
  acceptance (`emu.py:3-7`), not real draft acceptance — faithful compute, assumed decisions;
  (iv) `external/parcae` submodule uninitialized.

## Training Needed?

**Native WFD: no.** Its "training-free" claim is inherited: looped models are pretrained so the
shared block + head produce usable logits at every recurrence depth (that is precisely what
`src/eval/acceptance_rate.py` measures). **For Qwen4: yes, unavoidably.** Making a shallow-depth
Qwen4 drafter competent requires variable-depth/early-exit training or a trained adapter/head —
which is our lane-5 SoloSpec program (infra exists, `--spec-adapter`/`--spec-head`, CUDA topk;
no trained adapter exists yet, per brief). WFD therefore does not remove the training gap (a)/(g)
for our system; it only shows what the payoff looks like when pretraining has already paid it.

## Expected Gain On This Hardware

**Native WFD on Qwen4: not runnable → 0 tok/s.** There is no `T_total`/`T_draft` to set; the
policy dataclass itself requires `1 ≤ T_draft ≤ T_total` over a looped block
(`src/decoding/policy.py:28-47`).

**Hypothetical untrained early-exit adaptation:** α≈0 ⇒ ~1 committed token per round regardless
of burst width (expected committed/round including bonus is `(1−α^(γ+1))/(1−α)`; at α→0 this is
→1), while paying a draft forward *plus* a full verify forward per round. Expected throughput
**below** the 3.24 tok/s exact baseline (pure overhead on top of ≈309 ms/tok passes), plausibly
1–3 tok/s depending on draft depth tried. This is a model-based estimate, not measured — flagged.

**Hypothetical α granted for free** (α=0.88–0.94, as on Huginn/Ouro): the ceiling is set by our
verify cost curve, not theirs. Huginn's 2.54× comes from collapsing 32 sequential core passes
into wave ticks on resident BF16 weights; Qwen4's passes are already single forwards whose cost
is host-streaming-bound and grows with row count, so tokens/verify must rise faster than
cost/verify. Our existing lanes already harvest exactly this trade: n-gram at 89.6% acceptance
reaches 5.07 tok/s repetitive (1.56×) and hybrid at 96.2% reaches only 2.3–3.7 tok/s because of
the draft-model VRAM handicap. A *free* drafter at hybrid acceptance would at best recover that
handicap — landing back in the ~3.2–5 tok/s envelope already bounded by lanes 1–3 — and obtaining
a free drafter on Qwen4 is the thing WFD cannot give us without training. **Net expected gain
over current baselines: none; over exact-only on fresh prompts: none without a trained drafter,
which is lane 5's program, not WFD.**

## Verdict

**Skip for the Qwen4 workload. Adopt after condition: only if the primary model becomes a
depth-looped checkpoint trained for variable recurrence (e.g. a qualifying `sensenova_loop`
weight set in RustingStrata's existing `phys_layer` path), in which case native WFD — greedy
mode only, KV-sharing and adaptive-`T` off to preserve bit-exactness — is the correct first
algorithm to try before any second-model lane.**

Reasons, in order: (1) the mechanism's free draft is a shallow-depth copy that exists only when
pretraining loops one block `T_total` times; Qwen4's 40 distinct layers offer no such axis, so
the proposal-quality/VRAM/training gaps it plugs in its native setting (a, d, g) remain unplugged
here. (2) Its cost amortization (GPU weight reads across a depth wave) duplicates what batched
`verify_greedy` already does for position bursts, while our actual bottleneck — CPU expert
streaming ∝ expert-union across rows — is untouched or worsened. (3) Its lossy levers
(KV-sharing `s`, adaptive-`T`) are incompatible with the bit-exact hard constraint, and its
lossless mode still carries bf16 batch-shape drift the authors flag themselves. (4) The
transferable parts — batched Jacobi block drafting (lane 4 `ext_block_extend`), batched
block-draft forwards over cloned recurrent state (lane 5 SoloSpec), and argmax-chain
verify/rollback (all lanes) — are already implemented; the one piece worth taking now is
methodological, not algorithmic: exp4-style emulated-α / forced-schedule measurement
(`src/decoding/emu.py`, `forced_schedule.py`) to price burst width vs acceptance on this box
before training any drafter.

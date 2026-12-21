# BlockPilot — Applicability Analysis for RustingStrata

Source: `C:\Users\mmeadow\Documents\Kaleidoscope quant\SpecDecoding Projects\BlockPilot`
(git origin `https://github.com/132966/BlockPilot.git`, 2 commits, both 2026-06-30;
`README.md` is an 87-line quickstart — **no paper, no license file, no results table in repo**).
Investigation only; no RustingStrata source modified (read-only inspection of
`RustingStrata/src/gpu_model.rs` etc. for touch points).
Items marked **[unverifiable]** could not be confirmed from the checkout.

**Headline:** BlockPilot is stock z-lab DFlash inference plus one addition — a learned
per-prompt *block-size pilot*. The DFlash decoder is not novel here and we already have
that lane (6, untested). The pilot's only shipped evidence is train-set memorization
(see Leakage, below); its ceiling over the best fixed block size is +3–4% τ even where
it is perfect.

## Mechanism

BlockPilot runs a pretrained DFlash block-diffusion drafter (`model/draft_model.py:147-196`):
at each step the already-committed anchor token plus `block_size-1` mask tokens are embedded
with the target's embedding (`benchmark.py:82`), a small Qwen3 draft transformer attends
non-causally (`is_causal=False`, `benchmark.py:87-90`) to a fused feature built from several
target layers' hidden states (`model/utils.py:17-26` `extract_context_feature` →
`model/draft_model.py:166,183` `fc`+`hidden_norm`; per-layer K/V is the concatenation of
context K/V from target hidden states and noise K/V from the draft's own block,
`model/draft_model.py:73-78`) and emits the whole block in **one parallel forward**, which the
target then verifies in one batched forward with argmax-chain acceptance
(`benchmark.py:105-110`: `(block[:,1:]==posterior[:,:-1]).cumprod().sum()+1` tokens kept per
verify, including the target's bonus token at the rejection point). On top of this stock
decoder, BlockPilot's actual contribution is a **pilot**: an MLP
(`utils/predict.py:20-57`, hidden 2048, 2 residual layers, 5 classes) that reads the target's
**prefill last-token logits vector** (151936-dim for Qwen3; saved at prefill in
`benchmark.py:51-63` / `dataset.py:68,256-261` — misnamed `hidden_states_dict`, it is
`output.logits` with `logits_to_keep=1`) and predicts, **once per prompt**, which fixed block
size in {14,15,16,17,18} (`pred+14`, `utils/predict.py:92`) maximised mean acceptance length
for that prompt in an offline sweep; the labels are the per-prompt argmax of mean τ over
block sizes (verified directly from `utils/dataset.pt`, see below).

## What It Needs

- **Hardware:** one CUDA GPU, PyTorch + transformers (`requirements.txt:1-11`), FlashAttention-2
  if installed else SDPA fallback (`benchmark.py:173-187`). Scripts assume a Linux multi-GPU
  box (`CUDA_VISIBLE_DEVICES=6` in `run_benchmark_TXT.sh:2`; `torchrun --nproc_per_node=1` in
  `run_benchmark.sh:52-53` — single-process in practice). Target and draft both loaded BF16
  fully on-device (`benchmark.py:183-193`). No Windows, no quantized/host-streamed weights, no
  consumer-card path anywhere.
- **Model:** dense Qwen3 only. Targets in scripts: `Qwen/Qwen3-4B` (`run_benchmark.sh:58`,
  `run_benchmark_acceptance_lengths.sh:47`) and `Qwen/Qwen3-8B`
  (`run_benchmark_block_size.sh:24`). Draft arch is hard-coded to `transformers` Qwen3 classes
  (`model/draft_model.py:5-16`, `config_class = Qwen3Config` at `:148`).
- **Draft model: yes, pretrained per target.** `z-lab/Qwen3-4B-DFlash-b16` /
  `z-lab/Qwen3-8B-DFlash-b16` (`run_benchmark.sh:59`, `run_benchmark_block_size.sh:25`).
  The "b16" in the name is the trained block size; scripts then override block size freely
  (14–18, `run_benchmark_block_size.sh:48`). Draft layer count / hidden size are **not stated
  anywhere in the repo** (checkpoint config not shipped) **[unverifiable]**.
- **Training/data (pilot):** offline sweep per prompt × block size
  (`run_benchmark_acceptance_lengths.sh:44`: block sizes `1 2 4 8 14 15 16 17 18`,
  `MAX_NEW_TOKENS=2048` at `:49`), recording mean acceptance length per size into
  `utils/{dataset}_0T0.0/{bs}.json` (`benchmark.py:234,240-243`); per-prompt argmax over
  14–18 becomes the label (`data_analysis/max_value_counter.py:40-50` counts wins by τ;
  labels in `dataset.py` output). Shipped pilot training set `utils/dataset.pt`
  (parsed directly): **348 samples**, each `{input: BF16 (1,1,151936) prefill logits,
  label: 0–4, task, index}` — gsm8k 32, math500 32, humaneval 32, mbpp 32,
  livecodebench 32, swe-bench 32, alpaca 32, mt-bench 64, aime24 30, aime25 30;
  label distribution {14:17, 15:61, 16:147, 17:101, 18:22}.
- **Training code: absent.** No trainer for the DFlash drafter and none for the pilot MLP
  in the repo. The only trace is a stale bytecode file
  `utils/__pycache__/train_mlp_on_dataset.cpython-312.pyc`, which disassembles to an
  *inference* duplicate of `predict.py` (loads a checkpoint, writes `1.json`) — no training
  loop, no split, no hyperparameters **[unverifiable: how `utils/model.pt` was trained]**.
  Shipped paths are also broken as-is (`utils/predict.py:16,69` loads
  `Predictor/utils/dataset.pt` / `model.pt`; repo layout is `utils/…`).
- **Pilot checkpoint size:** `utils/model.pt` first layer is 2048×151936 BF16 = **622 MB**
  (311,164,928 params; total ~315M) — for a 5-class block-size controller trained on 348 samples.

### Shipped numbers (the only quantitative evidence in the repo)

Mean acceptance length τ (tokens kept per verify, bonus included) per fixed block size,
computed from `utils/{gsm8k,math500}_0T0.0/*.json` (n=32 prompts each, the only two datasets
with results shipped of the 10 in the scripts):

| block | 4 | 8 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 32 | pilot (mapped) | oracle 14–18 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GSM8K τ | 3.28 | 5.02 | 5.99 | 6.21 | 6.41 | 6.51 | 6.53 | 6.28 | 5.85 | 4.17 | **6.74** | 6.74 |
| MATH500 τ | 3.50 | 5.66 | 7.33 | 7.70 | 7.91 | 8.20 | 8.17 | 8.09 | 7.71 | 5.04 | — (no file) | 8.53 |

- **No tok/s and no speedup numbers are shipped anywhere** (benchmarks print
  `Decoding speedup: t1/tb` at `benchmark.py:256-259` but no logs/results files exist in repo)
  **[unverifiable: end-to-end gain even on their own hardware]**.
- τ(bs) is flat near the peak: bs14–18 span only ~5% (GSM8K) / ~6.5% (MATH500) around their
  means; per-prompt (max−min)/mean over bs14–18 averages 0.11–0.12. bs32 collapses
  (draft quality decays with position), confirming "bigger block" is not monotone.

#### Leakage finding (load-bearing)

Parsing `utils/dataset.pt` entries directly: for both GSM8K and MATH500, `label+14` equals
the per-prompt oracle argmax-τ block size over 14–18 on **32/32 prompts** — i.e. the
"training" labels are derived from the *same* 32 prompts whose acceptance JSONs are the
evaluation. The shipped predictor output (`utils/gsm8k_0T0.0/1.json`, and `1.json` for
math500) reproduces those train labels **32/32 on both datasets**, and
`utils/predict.py:16` loads the training file itself as `test_dataset` (no held-out split
anywhere). A 311M-parameter MLP on 348 samples matching the oracle perfectly is
memorization, not generalization evidence. Held-out pilot accuracy: **no evidence in repo**
**[unverifiable, expected ≈ fixed-bs16]**.

## Mapping Onto Our System

Our touch points (`RustingStrata/src/gpu_model.rs`): `step_greedy:4104` (returns argmax only,
`verify_greedy(&[token])`), `verify_greedy:4186` (batched pass + `argmax_rows:4204`,
`keep` = take-while `am[i]==toks[i+1]` at call sites 5632/6098/6142/6177/6270),
`ngram_spec_step:6243`, `ext_draft_spec_step:5924`, `hybrid_spec_step:6122` (FlashCascade),
`ext_block_extend:5869` (LoopMax Jacobi), `ext_draft_reanchor:5767` (+ copy `:5795`),
`dflash_spec_step:5407` (lane 6), draft pools `:1321` / expert-cache override `:2104`.
Caps that bind any block-size scheme: `TMAX=17` (`src/cpu_worker.rs:26`;
CUDA `verify_rows` `src/cuda/mod.rs:3362`), `SNAP_MAX=16` (`gpu_model.rs:831`),
`spec_draft_cap:120-123` (`has_delta → nsnap.min(tmax-1)`), rollback replay for
`keep > SNAP_MAX` (`:4881,4893-4894`).

| BlockPilot piece | Our lane(s) | Mapping / touch points |
|---|---|---|
| DFlash parallel block drafter (1 forward/block, target-hidden taps via `fc`) | **(6) DFlash — already implemented, untested here** | Direct already-existing equivalent: target taps captured in-pass (`:4996-5032`, `dflash_capture`+`fc`/`hidden_norm`), `dflash_block_forward:5250`, draft+verify in `dflash_spec_step:5407` → `verify_greedy:5632`. BlockPilot adds nothing here beyond stock z-lab inference. Needs a Qwen4-35B-A3B drafter checkpoint — none exists in repo (only Qwen3-4B/8B `*-DFlash-b16`). |
| Pilot MLP: per-prompt fixed block ∈ {14..18} from prefill logits | (6) as alternative controller; nominally (2)(3)(4) via `k_eff` | Seating would be: after prefill, read back logits row (today `verify_greedy` reads only `amax` rows `:4204-4205`; greedy path discards logits — new plumbing, 248320×f32 ≈ 1 MB read once/prompt), run MLP, seed `df.cur_block` (init `:1670`, resets `:2219,:2289`) before first `dflash_spec_step`. But lane (6) already has three controllers that dominate a one-shot prediction: `STRATA_DFLASH_BLOCK` fixed override (`:5409,5429-5433`), `cur_block` acceptance ladder 8→12→16 (`:5659-5694`), and `STRATA_DFLASH_GATE` acceptance-following length (`:5410-5427`, feedback `:5648-5654`). Pilot could at best set the ladder's *starting* rung. |
| Pilot applied to sequential ext-draft (choose `k`) | (2) `ext_draft_spec_step`, (3) hybrid ext branch, (4) `ext_block_extend` | **Do not map naively.** Lane (2) drafts sequentially (`ed.step_greedy` per token, `:5981-5991`), so draft cost grows linearly in `k`; BlockPilot's label (argmax τ) is cost-blind (correct only when draft+verify are ~free/flat, dense-GPU regime). In hybrid ext branch (`:6166-6200`) and `ext_block_extend` (`:5869`, cap `:5890`), pilot-seeded length would need a cost-aware label (τ per unit time), which the repo does not produce. |
| Pilot applied to ngram / SoloSpec / TreeGraft | (1) `ngram_spec_step:6243`, (5) SoloSpec, (6) TreeGraft | No synergy: ngram draft length is set by match length/order under `spec_draft_cap` (`:6247-6248`), proposals are free, and our measured 89.6%/5.07 tok/s repetitive-text lane has no block-size knob worth predicting. SoloSpec has no trained adapter (gap g) — a controller for its width (`solospec_draft_begin` width check `:3468`) is meaningless until lane (5) has weights. |
| Acceptance rule (argmax chain, bonus token) | All lanes via `verify_greedy:4186` | **Exactness-safe by construction if routed as length control only.** Their T=0 rule (`benchmark.py:106`) is the same take-while chain as ours (`:5632` etc.). Pilot chooses *how many* tokens to propose; `verify_greedy` remains sole decider. No lossy acceptance anywhere in the T=0 path (scripts all `TEMPERATURE=0.0`); **[unverifiable/irrelevant here]** their T>0 path uses sampled-posterior equality (`model/utils.py:28-35`), not Leviathan residual — we would never route that through `verify_greedy`. |
| Re-anchor interaction | (2)(3) `ext_draft_reanchor:5767` | None. Pilot is pre-decode control; it neither reads nor writes draft KV/recurrent state. If seeded into lane (2)/(3), re-anchor maintenance (`:6013-6024`, `:6185-6198`) is unchanged. |
| VRAM pools / B1 tier (7) | — | Pilot must be **CPU-resident** if ever built: shipped-input-dim version is 622 MB BF16; at our vocab 248320 × 2048 BF16 ≈ **1.02 GB** (FP32 2.03 GB) for layer 0 alone — indefensible against a 12 GB WDDM-shared card where a draft model already shrinks target pools 480→300 (gap d). Repo loads it on CUDA (`utils/predict.py:7,66`). One matvec/prompt on CPU (~0.5 GMAC) is amortised-negligible; VRAM placement is the only sane option, and it is not what the repo does. |

Width ceiling note: pilot classes {14..18} propose 13–17 draft tokens. Our caps
(`tmax-1 = 16`, `nsnap ≤ SNAP_MAX = 16`, `spec_draft_cap:120-123`, `dflash_spec_step`
`max_k` clamp `:5422-5435`) clamp block-18 to an effective block-17 — and in DeltaNet mode
`cap_delta = nsnap`, so the top class is unreachable as labelled. Any port must relabel
classes to our feasible set, another reason the shipped checkpoint cannot transfer.

## Strengths

- **Clean control/proposal separation:** the pilot only picks a block size before decode;
  acceptance stays an exact argmax chain. This is precisely our `verify_greedy` contract —
  zero exactness risk *for the controller itself* if implemented as seeding (see Caveats
  for the drafter, which is a different matter).
- **Free, causal feature:** prefill last-token logits are already computed and available
  before any generation; one-shot per prompt, no per-step overhead (CPU placement aside,
  the repo's own inference is a single MLP forward, `utils/predict.py:74-75`).
- **The τ-vs-block-size sweep itself is real, shipped data** (2 datasets × 32 prompts ×
  10 block sizes): it demonstrates the peak at 16–17 and the bs32 collapse, i.e. block
  size is a genuine knob with a non-monotone response — useful prior knowledge for tuning
  our existing `STRATA_DFLASH_BLOCK` / ladder, even though we would re-measure locally.
- **Batch-1, greedy regime matches ours** (single sequence `(1, …)` throughout,
  `benchmark.py:39-44`; T=0.0 in every script).

## Caveats & Weaknesses

- **Leakage / memorization (load-bearing):** labels == oracle on the evaluated prompts
  (32/32 both datasets, verified from `dataset.pt`); predictor evaluated on its own
  training file (`utils/predict.py:16`); no held-out split, no generalization number.
  311M params vs 348 samples. Expected held-out gain over fixed bs16 ≈ 0.
- **No end-to-end numbers at all:** no tok/s, no speedup, no logs shipped; only τ JSONs
  for 2 of the 10 scripted datasets. Even on Qwen3-4B/8B dense BF16, the pilot's realised
  speedup over fixed bs16 is **[unverifiable]**.
- **Objective mismatch on our hardware (cost-blind τ):** labels maximise tokens/verify,
  ignoring that (a) sequential drafting costs linearly in width (lane 2), and (b) our
  verify cost grows with width — ~2 GB/token CPU expert streaming, union of
  256-expert/layer top-~8 routing across 16 rows, page-cache/B1-pool pressure — whereas
  on a dense BF16-resident GPU a 16-token verify is ~free vs 1 token. Argmax-τ block
  sizes (14–18) are therefore likely *above* our cost-optimal width; our chain/hybrid
  baselines (2.3–3.7 tok/s vs 3.24 exact) already show width is not free here.
- **Architecture lock-in:** dense Qwen3 + RoPE + `DynamicCache.crop`
  (`benchmark.py:46-47,112`) vs our hybrid (DeltaNet recurrent state + PLE rings + QSA,
  snapshot rollback). Nothing in BlockPilot addresses recurrent-state verify/rollback;
  their draft-KV handling (`draft_model.py:83-85,252` cache update + crop) has no analogue
  to our `save_state:4237`/rollback/re-anchor machinery and cannot be lifted.
- **Missing precondition (the real project):** no DFlash checkpoint exists for
  Qwen4-35B-A3B and no drafter training code is shipped. Adopting the *decoder* means
  training a block drafter (distillation on target hidden taps) — a separate large
  project, identical to what lane (6) already needs; BlockPilot contributes no shortcut.
- **Pilot transfer impossibility:** input dim = target vocab (151936 ≠ our 248320),
  classes = {14..18} tied to a b16-trained dense drafter, features = Qwen3 BF16 logits.
  Every dimension must be rebuilt and retrained for our model; the shipped `model.pt`
  is usable only as a shape reference.
- **One-shot vs adaptive:** pilot fixes block size for the whole generation from the
  prompt alone. Acceptance varies within a generation; our `cur_block` ladder and
  `STRATA_DFLASH_GATE` react per round to realised acceptance (`:5648-5694`). A static
  prediction is strictly less informed than feedback we already have.
- **Repo hygiene:** decode loop duplicated across 6 files with drift risk
  (`model/draft_model.py:198-283`, `benchmark.py`, `benchmark_TXT.py`,
  `benchmark_hidden_states.py`, `dataset.py`, `run_auto_device.py`), broken relative
  paths, no tests, no license. Nothing here is drop-in code for a Rust/CUDA GGUF engine;
  at best it is a Python reference for concepts we already have in Rust.

## Training Needed?

Yes — two trainings, neither shipped, both precondition-heavy:

1. **DFlash drafter for Qwen4-35B-A3B** (gap g's sibling): train a block-parallel drafter
   on our target's hidden taps. No code, no checkpoint, no data recipe in repo. This is
   the gate for lane (6) regardless of BlockPilot.
2. **Pilot MLP:** sweep each training prompt at every candidate block size (full
   generations), extract prefill-logits features, label by argmax τ, train with a
   held-out split (protocol absent — we would have to invent it). Cost on this box:
   replicating their 348-prompt × 5-size × 2048-token sweep at 2.3–3.24 tok/s is
   3.56M tokens ≈ **13–18 days serial**; even their 32-prompt JSONs at 512 tokens ≈ 7 h
   per dataset — and that buys labels whose own authors' evaluation leaked.
   A cheaper rational variant, if ever justified: small CPU logistic/MLP on a handful of
   prefill-logit summary features (entropy, top-1 prob/margin) instead of the raw
   151936/248320-dim vector, trained on a few hundred prompts with held-out validation —
   but only after lane (6) measurements show per-prompt optimal width varies enough
   to matter (their own curves: ±5% τ across 14–18).

## Expected Gain On This Hardware

Tokens/verify × cost/verify, against baselines (exact 3.24 tok/s ≈ 309 ms/token;
ngram 5.07 repetitive / 3.24 fresh; chain/hybrid 2.3–3.7):

- **Pilot-only delta (assuming a working DFlash drafter existed and τ behaved as on
  Qwen3):** perfect pilot vs best fixed block = +3.2% τ (GSM8K 6.74 vs 6.53@17) to
  +4.0% (MATH500 oracle 8.53 vs 8.20@16). If cost/verify were width-independent that is
  +0.1 tok/s on a 3 tok/s lane — inside noise. Held-out, expected ≈ **0** (memorization
  evidence; flat τ peak).
- **Cost/verify growth eats the rest:** going bs8→16 raises their τ +30% (GSM8K) / +45%
  (MATH500), but on this box each added row touches more distinct MoE experts
  (host-streamed, ~2 GB/token scale) and DeltaNet snapshot/rollback work
  (`SNAP_MAX=16` replay `:4893-4894`). Net tok/s change from width 8→16 here is
  **[unverifiable]** without a lane-(6) measurement; it could plausibly be ≤0 on fresh
  prompts, which is exactly the regime where our chain/hybrid already trails exact.
- **DFlash-as-a-whole (not BlockPilot's addition):** one parallel draft forward per block
  would attack gap (b) sequential draft cost and gap (d) second-model VRAM — *if* a
  Qwen4 drafter were trained. That upside belongs to lane (6) evaluation, cannot be
  sized from this repo (no tok/s shipped), and must not be credited to the pilot.
- **Verdict on gain:** pilot-only expected gain on this hardware ≈ **0.00–0.15 tok/s**
  (optimistic bound), likely 0 held-out, with downside risk if its cost-blind 14–18
  preference overrides our adaptive controllers.

## Verdict

**Skip BlockPilot as shipped; adopt-after-condition only the seeding idea, which our
existing controllers already subsume.**

Reasons:

1. The decoder half is stock DFlash — already our lane (6), implemented with target-tap
   capture (`:4996-5032`) and three block-length controllers (fixed override, acceptance
   ladder, gate). BlockPilot adds no draft mechanism we lack.
2. The pilot half — the only novel piece — is evidenced solely by train-set memorization
   (labels == oracle == predictions, 32/32, evaluated on its training file), with no
   held-out result, no timing, and a ≤4% τ ceiling over best-fixed even if perfect.
3. Its τ-only objective is wrong for a host-streamed MoE where verify/draft cost grows
   with width; its classes {14–18} partly exceed our `tmax-1`/`nsnap` caps; its
   151936-dim input and 622 MB–1 GB footprint don't fit this model/card.
4. Both required trainings (Qwen4 DFlash drafter; pilot sweep+MLP) are absent from the
   repo and expensive on this box (sweep ≈ weeks at measured tok/s).

**Reconsider only if all of these hold:** (a) lane (6) gets a trained Qwen4-35B-A3B
drafter and measured τ/cost curves showing per-prompt optimal block width varies widely
on *held-out* prompts (spread ≫ their 5%); then (b) a cheap CPU pilot on summary
prefill-logit features, trained cost-aware (τ/second, not τ) with a held-out split,
seeding `cur_block` initial value in `dflash_spec_step:5407` — never replacing the
acceptance ladder/gate, never touching `verify_greedy:4186` as decider, never taking VRAM
from expert pools. Until (a) is measured, the correct action is `STRATA_DFLASH_BLOCK`
sweeps / ladder tuning inside lane (6) — zero training, already wired.

**Flagged unverifiable:** pilot training procedure and held-out accuracy; end-to-end
speedup/tok-s on any hardware; z-lab drafter config (layers/hidden) and its behaviour
at block ≠ 16; DFlash/pilot transfer to hybrid MoE + DeltaNet/PLE/QSA; verify-cost
scaling with width on 12 GB host-streamed decoding.

# ReaDy — Applicability Analysis for RustingStrata (Qwen4-35B-A3B)

**Subject:** `SpecDecoding Projects/ReaDy` (StartLuxLabs/ReaDy, arXiv:2610.20503v2, 18 Oct 2026)
**System judged against:** RustingStrata — Rust/CUDA, Qwen4-35B-A3B hybrid (40 layers, MoE 256 experts/layer
top-~8, DeltaNet recurrent layers, PLE rings, QSA layers; embd 2048; vocab 248320), Q4_0 GGUF + exact klsb
sidecar (bit-exact greedy), 12 GB VRAM Windows/WDDM single box, batch-1 decoding dominated by CPU-side
expert streaming (~2 GB/token). Hard constraint: greedy output bit-exact vs the exact reference decoder;
speculation is proposal-only, decided by the target's batched argmax-chain verify.

Investigation only. No RustingStrata source was modified. Every ReaDy claim below cites a repo file or the
paper (arXiv HTML v2); every RustingStrata claim cites `RustingStrata/src/gpu_model.rs` (abbreviated
`gpu_model.rs:N`) unless noted. Items that could not be verified from the repo/paper/downstream model are
explicitly flagged **[UNVERIFIABLE]**.

---

## Mechanism

ReaDy is a DSpark drafter augmented with a learned reader over the target's *committed* DeltaNet recurrent
states: a small parallel (DFlash-style) backbone produces one representation per future draft position, and
for each position j a rank-8 query built from that representation reads the target's recurrent state matrices
(before any draft token is committed), fuses the readout with the state's log-RMS scale through a bottleneck
MLP, and adds it as a residual to the draft representation in the final draft layer; a sequential Markov head
then turns the enriched representations into a 7-token block, which the target verifies with the ordinary
greedy argmax chain (`README.md:13-37`, `MODEL_SPEC.txt:7-19`, `ready_inference/reader.py:8-32`,
`ready_inference/adapter.py:34-46`). Only states from the accepted prefix are visible to the next round —
rejected continuations are discarded and the target's correction (or bonus) token is committed before the
state is read again (paper §3.1 "Drafting, verification, and commitment").

Released configuration (all values from `MODEL_SPEC.txt`, `reader/reader_config.json` on HF, and paper App. D.3):

- Target: Qwen3.8-27B, 64 layers (48 Gated-DeltaNet + 16 full-attention), hidden 5120; recurrent state per
  head 128×128, 48 heads/layer.
- Reader source layers: target layers 30 and 62 (zero-based) — state tensor `[2, 48, 128, 128]` FP32 per
  request (`MODEL_SPEC.txt:8`).
- Reader (`ready_inference/reader.py:11-16,18-32`): `query` Linear 5120→768 (2·48·8), `query_up`
  [2,48,8,128], `value_down` [2,48,128,8], `down` 864→128, `up` 128→5120 (zero-initialised — an untrained
  reader is exactly the identity). Pipeline: RMS-normalise state → compress value axis 128→8 (`T = VᵀS̄`) →
  per-position query expanded 8→128 on the key axis → read `T·q/√128` → concat per-head log-RMS scale →
  864 features → RMSNorm → SiLU MLP → residual add to draft hidden.
- Draft backbone: the RadixArk `Qwen3.8-27B-DSpark` checkpoint — 5 full-attention layers, hidden 5120,
  32 query / 8 KV heads, auxiliary target features from layers 5, 19, 33, 47, 61, rank-256 Markov head
  (paper App. D.3; HF `config.json` for `startlux-models/ReaDy-Qwen3.8-27B` agrees: `block_size 7`,
  `markov_rank 256`, `mask_token_id 248070`, vocab 248320). In SGLang it is literally a `DFlashDraftModel`
  subclass (`ready_inference/adapter.py:6,46`).
- Checkpoint size: 1,857,358,337 BF16 parameters, 3.71 GB file (`safetensors` section of the HF API record);
  the 5120×248320 LM head alone is 1.27 B parameters / 2.54 GB. Reader itself is 5 tensors, ~4.8 M params
  (~9.6 MB BF16) — the reader is not the VRAM problem; the draft backbone + head is.
- Reported results (paper Table 1, B200, temp 0, block 7, throughput excludes prefill): AR 95.86 TPS /
  DSpark 280.42 TPS (τ = 4.17 tokens/verify) / ReaDy 302.78 TPS (τ = 4.53) → 3.16× over AR, **+7.97% TPS
  and +8.50% τ over DSpark**; `README.md:23` repeats these numbers. Crucially, the no-state fine-tuned
  control reaches 286.50 TPS / τ 4.2732 (paper Table 2), so of the headline +7.97%, only **+5.68% TPS /
  +5.97% τ is attributable to recurrent-state access**; the rest is continued fine-tuning of DSpark.
  Operator overhead after Triton fusion: state gather 16.388→4.622 µs, reader 65.519→47.094 µs on B200
  (paper §3.2) — noise against a ~10 ms/token AR step.

## What It Needs

- **Hardware/OS/runtime (as released):** Linux · Python 3.12 · CUDA 12.9 · one NVIDIA B200 ·
  SGLang pinned to commit `2948168546…` with SHA-256 source fingerprint (`environment.json`,
  `scripts/prepare_engine.py:17-19`, `serve.py:26-32`), PyTorch 2.13+cu129, Triton 3.7.1, FlashInfer
  0.6.17 (`README.md:54-68`). Launcher: `--speculative-algorithm DSPARK`, block 7, BF16 target + BF16 KV,
  FP32 recurrent state, `--mem-fraction-static 0.6`, ctx 16384, concurrency 1, CUDA graphs for bs 1/2/4
  (`serve.py:45-55`; validated scope table `README.md:153-161`).
- **Model:** a *pretrained DSpark draft checkpoint for the exact target* (init in the paper), the target
  itself (Qwen3.8-27B, provided separately), and the 5-tensor reader weights inside the released checkpoint
  (`MODEL_SPEC.txt:27-28`; hashes checked in `serve.py:21-24`). No standalone chat model — "a specialized
  draft checkpoint" (`README.md:50`).
- **Training (non-negotiable, see "Training Needed?" below):** two-stage adaptation — stage 1 reader-only
  on 20k samples, stage 2 reader + drafter LoRA on 50k samples, target frozen, loss
  CE + 0.1·L1 vs target distribution with position weights exp(−j/4), AdamW (peaks 1e-4 / 5e-5), data =
  Open-PerfectBlend regenerated in **thinking mode** by the target (paper §4.1, App. B; "averaged across the
  four training GPUs" — GPU type **[UNVERIFIABLE]** from repo/paper text retrieved).
- **Draft model?** Yes — ReaDy does not eliminate the draft model; it *conditions* one. The entire
  3.16× headline is DSpark's parallel-block drafting; ReaDy's reader is a +~6% acceptance enhancement on top.
- **No training code ships in this repo** (file inventory: `ready_inference/{reader,adapter,kernels,patches}.py`,
  `serve.py`, `generate.py`, `scripts/prepare_engine.py` — inference only). Kernels are Triton
  (`ready_inference/kernels.py`), i.e. Linux/CUDA-graph-oriented; `patches.py` (deterministic verify +
  natural-EOS) is SGLang-specific plumbing with no RustingStrata analogue needed.

## Mapping Onto Our System

### Which lane it plugs into / replaces / complements

ReaDy is an enhancement of our **lane 6 (DFlash)** — in SGLang it is implemented by patching
`DFlashDraftModel` and hooking its `post_attention_layernorm` (`ready_inference/adapter.py:6,17-46`), and
our `DFlashGpu` already implements the same family (parallel block-diffusion backbone + optional
`DSparkMarkov` sequential head, `gpu_model.rs:572-615`, `DSparkMarkov` at `gpu_model.rs:383`). It does **not**
plug into MTP/EAGLE3 (single-token sequential heads fed from one hidden row — there is no per-future-position
representation `h_j` to build a reader query from; our `mtp_run` path, `gpu_model.rs:6335+`) and it does not
replace n-gram lookup.

| Our lane | Relationship |
|---|---|
| (1) n-gram-mod context lookup | **Complements.** N-gram hits stay free and are verified directly; ReaDy-DSpark is the fallback on misses (gap (e)). No change to `ngram_spec_step` (`gpu_model.rs:6243`). |
| (2) Ext-draft (second full model, sequential draft + re-anchor) | **Replaces in principle, if a trained Qwen4 DSpark existed.** This is the real synergy: one parallel draft forward (small dense model, resident) vs k sequential full-model draft steps that each stream experts from host RAM. Until a Qwen4 DSpark checkpoint exists, ext-draft remains the only working chain lane. |
| (3) FlashCascade hybrid | **Complements.** Sits behind the existing strong-ngram gate in `hybrid_spec_step` (`gpu_model.rs:6131-6132`: bypass DFlash only when `draft.len() >= 14 && order >= 8`); miss path already falls through to `dflash_spec_step` (`gpu_model.rs:6153`). ReaDy would live inside that call. |
| (4) LoopMax `ext_block_extend` | **Orthogonal / superseded if ReaDy adopted.** Jacobi block passes exist to make the *sequential* ext-draft behave block-parallel (`gpu_model.rs:5869-5922`); a DSpark backbone is block-parallel natively. Keep for the ext lane. |
| (5) SoloSpec (PEFT LoRA → q/k/v/o, LiteTree head, CUDA topk) | **Training-infra analogue, not a runtime plug.** Stage-2 of ReaDy training (reader + LoRA) is conceptually what SoloSpec's mapping was built for (`--spec-adapter`/`--spec-head`, `src/cpu_tree.rs:440-475`), but the reader's 5 tensors are new tensor names/shapes that the q/k/v/o LoRA mapper does not load, and SoloSpec has no trained adapter either. Reusable: the CUDA `lora_delta`/topk kernels (`src/cuda/kernels.cu:10327,3170`) show the backend pattern a reader kernel would follow. |
| (6) TreeGraft / MTP / DFlash / EAGLE3 | **Plugs into DFlash;** MTP/EAGLE3 untouched; TreeGraft untouched (reader output is a block of argmax proposals, not a tree — though nothing forbids grafting its top-1 path later). |
| (7) B1 packed BF16 tier + draft VRAM pools | **Orthogonal, with one honest caveat (below).** The draft is dense (no `ExpertCache`), so it does not trigger the ext-draft pool shrink (`draft_pool` applies only when `m.draft_model.is_some()`, `gpu_model.rs:1321-1325`) — but its resident bytes still compete with target expert pools on a 12 GB card. |

### Concrete touch points in `gpu_model.rs` machinery

- **`verify_greedy` (`gpu_model.rs:4186-4219`) — unchanged, and this is the exactness guarantee.** Acceptance
  remains the argmax chain (`take_while(|&i| am[i] == toks[i+1])`, e.g. `gpu_model.rs:5996,6177,6270`).
  The reader only shapes proposals inside the draft forward; it never writes target KV, DeltaNet state, PLE
  rings or QSA rings. Reading *stale* (wrong) state would only lower acceptance, never correctness —
  provided the gather happens after `rollback` restores committed state (our rollback restores DeltaNet
  snapshots, `gpu_model.rs:4881`, `SNAP_MAX = 16` at `gpu_model.rs:831`, so a 7-token block is well inside
  snapshot range) and provided no buffer sharing lets draft computation leak into the verifier's buffers.
  SGLang's `patches.py` deterministic-verify patch exists because Triton verify attention is
  non-deterministic there; our exact klsb `verify_greedy` needs no equivalent.
- **`step_greedy` (`gpu_model.rs:4104-4106`) — unchanged** (it is `verify_greedy` on one token).
- **`dflash_block_forward` (`gpu_model.rs:5250-5402`) — the injection point.** The ReaDy hook sits in the
  final draft layer after `post_norm` RMSNorm (`gpu_model.rs:5330` GEMM path / `5349` gemvq path, feeding
  `df.h`), before the MLP gate/up — exactly SGLang's `post_attention_layernorm` hook
  (`adapter.py:46`) and the paper's best placement (post-attention > pre-attention, Table 6, by a small
  margin). Implementation with existing backend primitives: `rms_norm_q` (already used for post_norm),
  dense `gemm_dense`/`gemvq` for `query`/`down`/`up`, and an einsum-shaped read over the gathered state —
  no Triton required; our graph capture (`g.graph(key, …)` at `gpu_model.rs:5484`) already keys DFlash
  forwards by fixed shapes, and batch-1/block-7 is a fixed shape. The draft representations needed are
  `df.x` rows pre-MLP (materialised as `df.h` after post_norm) for all `b_len` rows.
- **Committed-state gather — new, small.** SGLang gathers layers 30/62 `temporal` mamba state into a stable
  FP32 buffer before each propose (`adapter.py:48-61`, buffer at `:31-32`). Our analogue: after verify +
  rollback, copy the selected target layers' `Mixer::Delta.s` buffers (`gpu_model.rs:1451`:
  `nv * ssm_dv() * dk` floats; `dk = ssm_d_state`, `nv = ssm_dt_rank` per `gpu_model.rs:1404`,
  `config.rs:341-344,556`) into a reader buffer — a `dtod` copy of exactly the kind
  `ext_draft_reanchor_copy` already performs for Delta layers (`gpu_model.rs:5848-5853`). Two layout
  unknowns must be resolved against the actual Qwen4 GGUF **[UNVERIFIABLE — no GGUF present in the repo]**:
  (a) our state is grouped by value heads with `k_interleave` variants (`config.rs:62-63,546-548`: value
  head h reads key head h/(nv/nk) or h%nk), whereas ReaDy assumes a flat `[48 heads, 128, 128]` value-major
  layout (`kernels.py:54-59` asserts strides `(16384,128,1)`) — head indexing/order would need verification
  and possibly a permutation in the gather; (b) our `ssm_dv`/`ssm_d_state` values for Qwen4-35B-A3B are not
  in the repo (they come from GGUF metadata, `config.rs:523-525`), so even the reader's tensor shapes
  (heads, dv, dk, and hence `query` width 2·H·r and feature width H·(r+1)) cannot be finalised from source
  alone. Also unresolved: which of our 40 layers are DeltaNet and which are the right analogues of
  "30 and 62" — the paper's own ablation shows source-layer choice matters a lot (layer 62 alone +7.48% τ,
  layer 30 alone +2.85%, both +8.50%; adding layer 2 *hurts*, Table 4), and late layers dominate. On a
  40-layer hybrid-with-PLE/QSA model the useful sources must be re-ablated, not assumed.
- **Hidden-width mismatch is total for the released checkpoint.** Ours: embd 2048, and with hyper-connections
  the hidden row is `hc_n * n_embd` (`gpu_model.rs:6330-6331`); DFlash features are collapsed from
  `[TMAX, n_target_layers * n_embd]` via `fc` + hc-mean collapse (`gpu_model.rs:579-586`). Released reader:
  `query` [768,5120], `up` [5120,128] (`reader.py:11-15`). Nothing loads; shapes must be re-derived and
  retrained for 2048-wide (and hc-collapsed) draft representations. Vocab coincidentally matches (248320 on
  both HF config and our system context), which removes the tokenizer obstacle but nothing else.
- **`ext_draft_spec_step` (`gpu_model.rs:5924-6040`) / `hybrid_spec_step` (`gpu_model.rs:6122-6237`) /
  `ext_block_extend` (`gpu_model.rs:5869`) — no changes needed to adopt the reader;** adoption means the
  DFlash branch of `hybrid_spec_step` gets a trained draft that is better by ~6% τ. The re-anchor machinery
  (`ext_draft_reanchor_copy`, `gpu_model.rs:5795-5859`, including PLE-ring and QSA-ring copies at
  `:5810-5832`) remains ext-lane-only: a DFlash draft maintains its own KV (`DFlashLayer.kc/vc`,
  `gpu_model.rs:567-568`, committed via `dflash_commit_ctx`, `gpu_model.rs:5180`) and the reader is read-only
  on target state, so no bidirectional sync is required.
- **`ngram_spec_step` (`gpu_model.rs:6243-6284`) — unchanged.** N-gram remains the zero-cost first try;
  on repetitive text it will (and should) keep winning.
- **Draft pools / VRAM (`gpu_model.rs:1321-1325, 2011-2015, 2104`).** A Qwen4-sized DSpark draft is not the
  1.86 B-param / 3.71 GB BF16 checkpoint: at hidden 2048 the LM head alone is 2048×248320 ≈ 0.51 B params
  (≈1.02 GB BF16, ≈0.51 GB Q8_0 — our DFlash converter already emits Q8_0 GGUF, `src/gguf.rs:915+`), plus
  5 dense layers and KV. Order 1–2 GB resident is realistic **[UNVERIFIABLE — depends on the draft's ff /
  head dims, which do not exist yet for Qwen4]**. On this box every resident GB is paid for in target expert
  pool size (the measured 480→300 shrink with a draft loaded is the cautionary precedent), and pool size
  directly sets the CPU-streaming hit rate that dominates per-token cost.

## Strengths

1. **Proposal-only by construction; exactness risk ≈ 0 if implemented as specified.** The reader touches
   only draft-side computation; acceptance is still `verify_greedy`'s argmax chain. The repo validates this
   end-to-end: three B200 prompts with token IDs, text and verify counts identical across implementations
   (`VALIDATION.json:20-60`, `README.md:163`).
2. **Attacks our two measured bottlenecks at once — if the underlying DSpark lane works.** Parallel block
   drafting (one draft forward for 7 tokens) removes the sequential draft steps that dominate the ext-draft
   lane (gap (b)), and a small dense draft removes the second-full-model VRAM handicap (gap (d)) and lengthens
   each verify (gap (c): τ 4.53 vs our chain's effective tokens/verify). The reader itself is a bonus on top.
3. **Reader cost is negligible and ctx-independent.** ~4.8 M params at the released width (less at 2048),
   47 µs on B200, and the state footprint is fixed-size (`M·dv·dk`, independent of prefix length — paper
   §3.2) unlike token-wise KV reads whose cost grows with context. At our ctx 2048 the gather is a couple of
   `dtod` copies.
4. **Batch-1 is the validated regime**, not an afterthought: concurrency 1, CUDA graphs bs 1/2/4, greedy
   (`README.md:153-163`, `serve.py:52-53`). Gap (f) is a non-issue for the mechanism (though see caveats on
   sampled decoding).
5. **Quietly good ablation hygiene:** FT-without-state control isolates the reader's true contribution
   (+5.97% τ); rank-8 ≈ rank-128 in τ (Tables 3–6) means the cheap configuration is the right one; single
   final-layer injection beats multi-layer (throughput falls with more readers, τ flat).

## Caveats & Weaknesses

- **The headline is DSpark's, not ReaDy's.** 3.16× over AR collapses to +5.68% TPS / +5.97% τ over an
  equally-fine-tuned DSpark once the control is applied (paper Table 2). Adopting ReaDy means first adopting
  (and proving) a DSpark/DFlash lane for Qwen4 — which our system context lists as existing-but-untested,
  with **no trained Qwen4 DSpark checkpoint known to this investigation**: the only Qwen4-35B-A3B DSpark
  draft found on HF is `agostino-code/Qwen4-35B-A3B-DSpark24-v20-Infernix` (Dec 2026, `.infernix` blobs for a
  GB10/NVFP4 engine, not SGLang safetensors), which our `gguf.rs` DFlash converter (expects HF
  `DFlashDraftModel` safetensors + `config.json`, `src/gguf.rs:792-797,915+`) cannot ingest as-is
  **[UNVERIFIABLE whether its weights are extractable]**. No RadixArk-style SGLang checkpoint for
  Qwen4-35B-A3B was found in HF searches run for this analysis.
- **Architecture mismatch is total** (see Mapping): 64→40 layers, hidden 5120→2048 (+hc streams here),
  dense→MoE+PLE+QSA, BF16→Q4_0+klsb-exact, mask/head dims, source layers 30/62 meaningless here. The released
  checkpoint and reader weights are usable only as a *recipe*, not as artifacts. Additionally, PLE rings and
  QSA indexer state are target context that ReaDy-style reading ignores — plausible upside or noise,
  **[UNVERIFIABLE]** without experiment.
- **Quantized-exact teacher mismatch.** ReaDy is trained against the BF16 target's distribution (CE + L1
  vs target probabilities). Our verifier is the exact klsb Q4_0 argmax; the codebase itself notes batched
  verify argmax can differ from plain-step argmax at near-ties (`gpu_model.rs:6044-6045`). A BF16-trained
  reader/draft will systematically propose the BF16 argmax where the exact verifier disagrees, depressing
  τ by an amount that is **[UNVERIFIABLE]** from the repo. Training against exact-verifier outputs instead
  means generating 20k+50k training sequences with a 3.24 tok/s decoder: at e.g. 256 tokens/sample that is
  ~440–1,100 decoder-hours for stage data alone, before any gradient step — on the only box available.
  Training against a non-klsb BF16/GGUF teacher avoids that cost but reintroduces the mismatch. Either way,
  the training data problem is the project's centre of gravity, and the repo ships no training code.
- **VRAM economics on 12 GB are hostile.** All paper numbers are BF16-resident on a B200 (192 GB class):
  there, batched verify is ~free per extra row, which is exactly why block speculation pays 3.16×. Here,
  per-token cost is CPU expert streaming (~2 GB/token); a verify over 8 rows must stream the *union* of
  routed experts across rows (up to 64 distinct experts/layer vs 8 for one row), so verify cost grows with
  block width in a way the B200 numbers do not capture. Our own baselines already demonstrate the discount:
  n-gram (free proposals, high acceptance on repetitive text) reaches only 5.07 tok/s = 1.56× plain, and the
  ext chain/hybrid — with acceptance — sits at 2.3–3.7 tok/s under the VRAM handicap. A resident draft's
  1–2 GB **[estimate, UNVERIFIABLE]** further shrinks target pools. Net gain is an empirical question that
  the existing `STRATA_VK_PROF` instrumentation (`gpu_model.rs:4213-4216`) could answer for verify-cost
  scaling before any training investment.
- **Platform:** released path is Linux + Triton + CUDA graphs + pinned SGLang (3124-file source tree,
  SHA-checked, `serve.py:27-32` — brittle by design). On Windows/WDDM the Triton kernels and SGLang
  integration are dead code; the reader must be reimplemented against our `Backend` trait (feasible —
  `dflash_block_forward` already composes `rms_norm_q`/`gemm_dense`/`gemvq` — but it is new kernel work,
  and graph-capture parity for the gather+read sequence needs care so the draft forward stays one captured
  graph).
- **Scope limits:** validated greedy-only, block 7, ctx ≤16384, concurrency 1 (`README.md:153-163`).
  Sampled (temp>0) behaviour of the sequential head + reader is **[UNVERIFIABLE]** from the release (our
  lanes support Leviathan sampling; ReaDy would need separate validation there). Draft-prefix survival gains
  are real but modest at late positions (7th-position survival on MT-Bench 12.59%→16.11%, paper §4.3).
- **Licensing/provenance:** the HF checkpoint card carries no license field in its API record, and the repo
  states third-party components retain upstream licensing (`README.md:167`) **[license UNVERIFIABLE from
  local files]**. The paper itself is CC BY 4.0. Moot for us unless weights were reusable (they are not, per
  architecture mismatch).

## Training Needed?

**Yes — mandatory, and it is the whole project.** The reader's `up` projection is zero-initialised
(`reader.py:16`), so an untrained reader is the identity map: zero gain, pure overhead. The paper's recipe:
init from a pretrained DSpark for the target → stage 1 reader-only (20k samples, peak lr 1e-4) → stage 2
reader + drafter LoRA (50k samples, peak lr 5e-5), AdamW FP32 master weights, loss CE + 0.1·L1 with
position weights exp(−j/4), no confidence/KL loss, data regenerated by the target in thinking mode on
Open-PerfectBlend prompts (paper §4.1, App. B Tables 7–8). For RustingStrata this additionally requires:

1. A pretrained (or from-scratch-trained) DSpark/DFlash draft **for Qwen4-35B-A3B** — the larger prerequisite
   that ReaDy assumes away. Our SoloSpec infra (`--spec-adapter` PEFT mapping + LiteTree head + CUDA topk)
   is the closest existing machinery for stage-2-style adaptation, but there is no training loop in
   RustingStrata and no trained adapter (system context, gap (g)).
2. A PyTorch-side training pipeline that can run Qwen4-35B-A3B (DeltaNet + PLE + QSA + hc + MoE) and emit
   committed recurrent states + hidden features — i.e. an HF/SGLang implementation of our exact target.
   Whether upstream SGLang (pinned commit `29481685…`) supports this exact hybrid is **[UNVERIFIABLE]**;
   the release's own integration is written against SGLang's `mamba2_layer_cache(...).temporal`
   (`adapter.py:55-60`), a Qwen3.8-27B-shaped interface.
3. On-policy data from *our* exact verifier (or acceptance of BF16-teacher mismatch — see Caveats), at
   3.24 tok/s generation speed.

Realistic assessment: the reader adds ~5 small tensors and one hook to an existing training recipe; the
recipe + base DSpark for Qwen4 is a multi-week training programme on hardware we do not have (the paper used
4 training GPUs of unstated type **[UNVERIFIABLE]**), using a 12 GB Windows box only for inference-side
validation.

## Expected Gain On This Hardware

Tokens-per-verify is the only knob ReaDy turns: paper τ = 4.53 (block 7 + correction/bonus; ≈3.5 accepted
proposals avg) vs DSpark τ = 4.17. On this box the cycle is `t_draft + t_verify(rows)` and both terms differ
from B200 conditions:

- `t_draft`: parallel block forward of a small dense draft — plausibly 5–20 ms if resident and quantized
  **[UNVERIFIABLE — our DFlash lane is untested here]**. Negligible next to target passes; and crucially it
  replaces the ext-draft lane's k *sequential* full-model draft steps, each paying expert streaming. Against
  the ext chain (2.3–3.7 tok/s), this is where the win would come from — not from the reader.
- `t_verify(8 rows)`: **the decisive unknown.** Single-token pass = 309 ms at 3.24 tok/s. Batched verify
  amortises dense/shared weights but streams the union of routed experts per layer. Illustrative bounds at
  τ = 4.53:
  - Optimistic (verify(8) ≈ 2× single ≈ 620 ms): ~7.3 tok/s (≈2.2× plain) — requires expert-union streaming
    to be cheap (e.g. B1 packed BF16 tier + page-cache warmth doing heavy lifting).
  - Mid (verify(8) ≈ 3.5× single ≈ 1.08 s): ~4.2 tok/s (≈1.3× plain, ≈ DSpark-only would be ~3.9 — the
    reader's +6% τ is worth ~0.2–0.3 tok/s here).
  - Pessimistic (verify scales near-linearly with distinct experts, ≈6× ≈ 1.85 s): ~2.4 tok/s — *slower*
    than plain, matching the ext-chain experience.
  
  These are scenario bounds, not measurements **[UNVERIFIABLE without running `verify_greedy` at widths
  1/4/8 on this box]**; the n-gram baseline (5.07 tok/s repetitive, 3.24 fresh) brackets what batched verify
  currently delivers: on repetitive text n-gram keeps the crown (free proposals), and ReaDy's contest is
  fresh text only, where it must beat plain 3.24 and the hybrid's 2.3–3.7. A defensible planning estimate is
  **1.0–1.5× over plain exact on fresh prompts, conditional on a trained Qwen4 DSpark existing and on
  verify-cost scaling being favourable** — with the reader contributing ≈+6% τ (≈+0.2 tok/s at mid-range)
  of that. If verify scaling is unfavourable, expected gain is ≤0 and the ext-chain numbers (2.3 tok/s low
  end) are the warning.

## Verdict

**Adopt after condition — specifically: (1) the existing DFlash/DSpark lane is first proven end-to-end on
Qwen4-35B-A3B with a trained checkpoint and measured τ, and (2) batched-verify cost scaling on this 12 GB
box is measured (via the existing `STRATA_VK_PROF` path) to show an 8-row verify costs ≪8× a single step.
Only then is the reader worth adding — at which point it is a cheap, low-risk +~6% τ enhancement to a lane
that already works. Do not start from ReaDy: the released checkpoint/reader are shape-locked to
Qwen3.8-27B (hidden 5120, layers 30/62, BF16/SGLang/Triton, 3.71 GB), no training code ships, and no usable
pretrained Qwen4 DSpark was found — ReaDy as published is a recipe, not an artifact we can apply.**

Reasons, in order of weight:

1. **It optimises the wrong layer of our stack first.** Our measured problem is not proposal quality in
   isolation — it is proposal *cost* (sequential ext-draft steps) and *verify economics under CPU expert
   streaming* (chain/hybrid at 2.3–3.7 tok/s despite acceptance; n-gram capped at 5.07). ReaDy's reader
   improves acceptance by 5.97% τ over an already-fine-tuned DSpark (paper Table 2 control); the DSpark
   parallel-draft structure it rides on is where the real gain (or loss) will be decided, and that lane is
   untested here.
2. **Exactness is safe; everything else is upstream of prerequisites we don't have:** no Qwen4 DSpark
   weights, no training pipeline for our hybrid target, no exact-teacher data path affordable at 3.24 tok/s,
   and a Windows/WDDM box where the Triton/SGLang substrate cannot run.
3. **The reader itself is genuinely attractive once those exist:** ~5 tensors, one post-norm hook in
   `dflash_block_forward`, a post-rollback `dtod` gather of committed DeltaNet state (precedent:
   `ext_draft_reanchor_copy`), proposal-only semantics that cannot perturb bit-exact greedy output, and a
   controlled +6% τ that held across all seven benchmarks and every draft position. If condition (1)–(2)
   are ever met, this is a small, well-isolated change behind `dflash_spec_step`, with FlashCascade's
   n-gram gate (`hybrid_spec_step`) untouched.

**Flagged as unverifiable:** Qwen4 GGUF SSM dims/head grouping and Delta layer indices (no GGUF in repo);
existence/usability of any SGLang-format DSpark checkpoint for Qwen4-35B-A3B (one GB10/Infernix artifact
found, format incompatible as-is); training-GPU type/count beyond "four training GPUs"; magnitude of
BF16-teacher → exact-klsb acceptance drop; draft-forward latency and verify-width cost scaling on this box;
sampled-decoding behaviour; checkpoint license.

*Sources: `SpecDecoding Projects/ReaDy/README.md`, `MODEL_SPEC.txt`, `VALIDATION.json`, `environment.json`,
`ready_inference/{reader,adapter,kernels,patches}.py`, `ready_inference/hooks/sitecustomize.py`,
`serve.py`, `generate.py`, `scripts/prepare_engine.py`; arXiv:2610.20503v2 (HTML) §§2–4, Apps. B/D;
HF API records for `startlux-models/ReaDy-Qwen3.8-27B` (+ `config.json`, `reader/reader_config.json`) and
`agostino-code/Qwen4-35B-A3B-DSpark24-v20-Infernix`; `RustingStrata/src/gpu_model.rs` and
`src/config.rs`, `src/cpu_tree.rs`, `src/gguf.rs` as cited inline.*

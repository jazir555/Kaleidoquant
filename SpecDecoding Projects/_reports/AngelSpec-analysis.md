# AngelSpec — Applicability Analysis for RustingStrata

Source investigated: `SpecDecoding Projects\AngelSpec` (Tencent Hunyuan AI Infra,
v0.2.0, `pyproject.toml:9`). All claims below cite files in that repo, or in
`RustingStrata\src\gpu_model.rs`. Anything not grounded in a file is flagged
**[unverifiable]**.

## Mechanism

AngelSpec is a **training framework**, not an inference engine (`README.md:9,19`:
"a torch-native framework for training speculative-decoding draft models...
the training framework behind the AngelSpec and DFly2 technical reports").
It trains seven feature-space draft architectures behind one pipeline
(`README.md:30`): Eagle3 and MTP are autoregressive (one token per forward,
test-time-training loop); DFlash, DFlare, DFly, DSpark and DFly2 are
block-parallel (a whole block, default `block_size=16`, in one forward with a
block-causal mask, `docs/concepts/dflash.md:9-12`). All drafters consume the
target model's intermediate hidden states rather than tokens alone
(`docs/concepts/speculative_decoding.md:32-36`), share the target's frozen
embedding and `lm_head` (`docs/concepts/draft_model_family.md:34-35`), and are
trained with acceptance-aligned losses (CE, top-k KL, LK loss, D-PACE
positional weighting, end-to-end TV; `README.md:32`). At serving time the
trained drafter is exported to HuggingFace format for vLLM/SGLang
(`docs/basic_usage/checkpoint_conversion.md:8-20`); AngelSpec's own inference
workers exist only to (a) stream target hidden states to trainers during
training via Mooncake (`docs/concepts/disaggregated_architecture.md:26-37`)
and (b) run online evaluation of the latest checkpoint
(`README.md:35`, `docs/basic_usage/training.md:116-118`). DFly2, the headline
result, is a DSpark-family block drafter specialised for sparse-attention
(MLA/DSA) targets: each draft layer reuses the target layer's MLA KV latents
and the target DSA indexer's top-k picks (top-2048 on Hy4/GLM-5.3, top-512+128
window on DeepSeek-V4.1; `docs/concepts/dfly2.md:12-24`, `README.md:61-65`),
giving constant draft cost (~2K keys) at any context length and zero extra
draft KV memory.

## What It Needs

- **Hardware/OS:** Linux, CUDA 12.4+, Python 3.11+ (`docs/get_started/installation.md:5-6`).
  The documented quickstart needs **8 GPUs (4 inference + 4 training)**
  (`docs/get_started/installation.md:7-8`, `docs/get_started/quickstart.md:8`);
  a reduced 4-GPU override exists (`quickstart.md:35-38`). Multi-node runs need
  RDMA for Mooncake (`installation.md:8`); single-node can use TCP
  (`installation.md:105-106`). Offline (dump-replay) training still needs
  "micro-batch 1, FULL_SHARD and at least two training GPUs"
  (`docs/advanced_features/offline_dflash.md:19`).
- **Stack:** PyTorch + Ray + FSDP2 trainers, vLLM (first-class) / SGLang /
  HuggingFace inference engines extracting hidden states
  (`docs/basic_usage/inference_backends.md:8-12`), Mooncake tensor store
  (`pip install mooncake-transfer-engine`, `README.md:80`), optional
  flash-attn/tilelang extras (`pyproject.toml:55-63`).
- **Target model:** an HF/vLLM-servable checkpoint. It must serve hidden
  states from selected layers; draft embedding/`lm_head` are borrowed frozen
  from it. vLLM must support the target (for the sparse-attention recipes,
  vLLM 0.34.0 at a specific commit, `installation.md:62-64`). DFly2 additionally
  requires an MLA/DSA sparse-attention target whose KV latents and indexer
  picks can be shared (`docs/concepts/dfly2.md:26-29`); the config code
  enforces this (`angelspec/models/draft/dflash.py:417-429`: `target_kv_layers`
  requires a target-MLA attention type).
- **Training data:** conversational JSONL (OpenAI-style role/content, optional
  multimodal parts), assistant-token loss mask from a chat template
  (`docs/basic_usage/data_preparation.md:7-20,64-71`). The shipped Qwen3.5
  configs point at a sample file (`examples/data/sample_conversations.jsonl`,
  ~0.95 MB) or an env-var path (`configs/vllm_qwen35_35b_a3b_mtp.yaml:10`,
  `configs/vllm_qwen35_35b_a3b_dflash.yaml:10`).
- **Draft model?** Yes — the output *is* a draft model. Two shipped configs
  match our target's shape exactly: MTP (`angelspec/config/mtp_qwen35_35b_a3b_draft_config.json`:
  hidden 2048, vocab 248320, 256 experts, top-8, 1 shared, `moe_intermediate_size`
  512, 16 heads / 2 KV heads, head_dim 256, partial RoPE 0.25, `rms_norm_type:
  qwen3_5`, `attn_output_gate: true`) and DFlash
  (`angelspec/config/dflash_qwen35_35b_a3b_draft_config.json`: hidden 2048,
  vocab 248320, 5 draft layers, 5 target layers `[2,10,19,28,36]` of 40,
  dense intermediate 8192, `mask_token_id` 248319). **No trained weights for
  Qwen3.5-35B-A3B are released**: the example table shows "—" for
  `qwen35-35b-a3b-mtp` (`README.md:138`) and no released-model row exists for
  either Qwen3.5 recipe (`README.md:162-171` lists only Hy4-flash, DS-V4.1,
  GLM-5.3, Hy3 and Qwen3-8B drafters). The shipped training configs are smoke
  recipes (`num_train_steps: 20`, `configs/vllm_qwen35_35b_a3b_mtp.yaml:35`).
- **Serving:** exported HF drafters served by vLLM speculative config
  (e.g. `method="mtp"`, `tools/convert_mtp_to_hf.py:3`;
  `angelspec/inference/engine/eval_engine.py:114-132`) or packed into the
  target checkpoint for DFly2 (`tools/export_dfly_to_target.py`,
  `docs/concepts/dfly2.md:42-45`).

## Mapping Onto Our System

Our seven lanes (per task brief) and where AngelSpec plugs in:

| Our lane | AngelSpec relation |
|---|---|
| (1) ngram-mod lookup | **Complement, keep.** Free proposals; AngelSpec draft becomes the miss fallback (see hybrid below). No training needed on either side. |
| (2) ext-draft (second full model + re-anchor) | **Replace.** A trained 1-layer MTP or 5-layer block DFlash drafter replaces the full second model: gaps (b) sequential draft cost and (d) VRAM handicap disappear; re-anchor drift disappears because the drafter reads verifier hidden states directly each step instead of maintaining parallel KV/recurrent state. |
| (3) FlashCascade hybrid | **Plug into.** `hybrid_spec_step` already routes strong ngram hits to direct verify and misses to the draft lane (`gpu_model.rs:6131-6155` DFlash branch, `6166-6200` ext branch). An AngelSpec-trained DFlash/MTP is exactly the miss-fallback body those branches call. |
| (4) LoopMax block-extend | **Supersede (idea), keep (code path).** `ext_block_extend` (`gpu_model.rs:5869`) does Jacobi block refinement with the ext model. DFlash is the *trained* version of the same block-parallel idea (block-causal mask, anchor + mask-token seeding, `docs/concepts/dflash.md:9-18`). If a trained DFlash lands, Jacobi rounds on the full draft model stop being needed. |
| (5) SoloSpec LoRA / LiteTree | **Borrow losses only.** AngelSpec trains whole draft layers, not LoRA on the target. Its acceptance-aligned objectives (LK loss, D-PACE weighting, e2e TV; `README.md:32`) are the transferable part for any future SoloSpec adapter training. No code drop-in. |
| (6) TreeGraft / MTP / DFlash / EAGLE3 lanes | **Direct supply.** AngelSpec is a training pipeline *for these exact lane bodies*. Trained MTP weights map onto `MtpHead` (`eh_proj`/`enorm`/`hnorm` + one decoder layer, `gpu_model.rs:724-745`; `mtp_run_inner` at `6339`), which is precisely AngelSpec's `MTPDraftModel` shape: `enorm(embed)+hnorm(hidden) → eh_proj → one MoE decoder layer → tied lm_head` (`angelspec/models/draft/mtp.py:3-14`). Trained DFlash weights map onto `dflash_spec_step` (`gpu_model.rs:5407`). |
| (7) B1 packed BF16 expert tier + draft pools | **Orthogonal/complementary.** A 256-expert MTP drafter would want the same packed-expert residency treatment; `STRATA_DRAFT_POOL_MB` / `draft_pool` (`gpu_model.rs:1318-1321,2104`) would size its pool instead of shrinking the target's. |

Concrete touch points in `gpu_model.rs` machinery:

- **`verify_greedy`** (`gpu_model.rs:4186-4219`): unchanged. AngelSpec drafters
  are proposal-only; acceptance stays the exact target's batched argmax chain
  (`am[i] == toks[i+1]` prefix count, as used at `5996`, `6098`, `6177`, `6270`).
  This is the bit-exactness firewall — AngelSpec's own sampling path uses
  rejection sampling to preserve the target distribution
  (`docs/concepts/speculative_decoding.md:27-28`), which for our temp-0 hard
  constraint we would *not* use; we keep the greedy argmax chain.
- **`step_greedy`** (`gpu_model.rs:4104-4106`): unchanged fallback when no
  draft is available or the draft is paused.
- **`ngram_spec_step`** (`gpu_model.rs:6243`): unchanged first resort. On
  repetitive text it is already free and fastest (5.07 tok/s baseline);
  AngelSpec adds nothing there.
- **`ext_draft_spec_step`** (`gpu_model.rs:5924`): the lane AngelSpec would
  replace. Today it burns `k_eff` sequential full-model forwards
  (`step_greedy` loop at `5981-5991`) — gap (b). A block-parallel DFlash draft
  is one small forward; an MTP draft is `k_eff` forwards of *one* layer via
  `mtp_run` (`6046-6117`, `spec_step`).
- **`hybrid_spec_step`** (`gpu_model.rs:6122`): the integration point. Its
  strong-ngram bypass (`len >= 14 && order >= 8`, `6132`) stays; the miss path
  currently calls `dflash_spec_step`/`spec_step`/`ext_draft_spec_step`. Swap
  the trained body behind the same interface; re-anchor bookkeeping for the
  ext branch (`6185-6198`) becomes unnecessary for a hidden-state-fed drafter.
- **`ext_block_extend`** (`gpu_model.rs:5869`): becomes redundant if a trained
  block drafter is present (see lane 4). Its seed-correction semantics
  (`STRATA_EXT_BLOCK_SEED=keep`) mirror DFlash training's anchor sampling.
- **Re-anchor** (`ext_draft_reanchor`, `gpu_model.rs:5751,5790`): AngelSpec
  feature-space drafters do not re-anchor; they consume the verifier's hidden
  row for the current anchor every round. Our equivalent already exists:
  `row_ptr` (`gpu_model.rs:6324-6328`) hands `mtp_run` the verifier's `x` rows,
  and `Eagle3Gpu.feat` (`gpu_model.rs:354-357`) already captures concatenated
  multi-layer hidden states for the Eagle3 lane — the same capture a DFly-style
  dual-source-KV drafter needs.
- **Draft pools:** sizing knobs stay; the win is that a 1-layer or 5-layer
  drafter needs a fraction of the ext model's pool, returning the target pool
  from 300 back toward 480 (task brief).

DFly2 specifically does **not** map: it requires target MLA latents + a DSA
indexer to share (`docs/concepts/dfly2.md:12-20`). Our target has QSA layers,
PLE rings and DeltaNet recurrent layers — no MLA latent, no DSA top-k picks to
share. **[Unverifiable]** whether QSA could play the "index pick" role; nothing
in AngelSpec supports a non-MLA/DSA target for DFly2 (`dflash.py:417-429`
hard-requires `attention_type` in {mla, glm53_mla, dsv41_mla} for
`target_kv_layers`).

## Strengths

- **Exact-config match for our model shape.** The shipped Qwen3.5-35B-A3B MTP
  and DFlash configs match our dims (2048 / 248320 / 256 experts / 40 layers)
  with no resizing — the training recipe for *this* target size already
  exists in-repo, even if weights do not.
- **Block-parallel drafting attacks the right bottleneck.** DFlash drafts a
  block in one forward (`docs/concepts/dflash.md:3-5`) vs our ext lane's
  `k_eff` sequential full-model forwards. This plugs gaps (b) and (c)
  simultaneously: cheap drafts *and* more tokens per batched verify.
- **No second full model.** A 1-layer MoE MTP (top-8 of 256 experts active per
  token) or a 5-layer dense DFlash (hidden 2048, intermediate 8192,
  `dflash_qwen35_35b_a3b_draft_config.json`) is orders of magnitude smaller
  than a second 35B-A3B GGUF. Gap (d) (target pools 480→300) goes away.
- **Proven acceptance at batch-1 greedy.** DFly2 reports mean accepted length
  τ = 3.1–5.5 at temp 0 and decode speedups of 1.6–4.55× at concurrency one
  on DS-V4.1-Flash / GLM-5.3-Flash / Hy4 flash (`README.md:181-213`); DFlash
  rows in the same tables reach τ ≈ 2.5–4.4 temp-0 on long-context sets.
  These plug gap (a) — proposal quality without *our* training from scratch
  on this box — *if* training can be run somewhere (see Caveats).
- **Losses aligned to the metric.** LK loss + D-PACE positional weighting +
  e2e TV directly optimise accepted length rather than plain CE
  (`README.md:32`; `configs/vllm_qwen3_8b_dfly.yaml:43-50` shows the
  two-stage recipe). This is the part worth borrowing even for SoloSpec.
- **Provenance/licence clean:** Apache-2.0 with Tencent modifications
  (`LICENSE:7`); based on TorchSpec/Mooncake (`README.md:43`).

## Caveats & Weaknesses

- **No trained draft exists for our target.** `README.md:138` shows "—" for
  `qwen35-35b-a3b-mtp`; `README.md:162-171` lists no Qwen3.5-35B-A3B released
  drafter. Adoption therefore means *training one*, not downloading one.
  Shipped configs are 20-step smoke recipes
  (`configs/vllm_qwen35_35b_a3b_mtp.yaml:35`); real released models'
  training-step counts are not stated in-repo **[unverifiable]**.
- **Training cannot run on this box.** 8× Linux GPUs documented
  (`docs/get_started/installation.md:7-8`); even offline mode needs ≥2
  training GPUs (`docs/advanced_features/offline_dflash.md:19`). We have one
  12 GB Windows/WDDM GPU. AngelSpec's pipeline (Ray + Mooncake + vLLM worker
  extensions + FSDP2) has no Windows path in-repo. This is the single largest
  blocker: without external/cluster training capacity, there is nothing to adopt.
- **Architecture mismatch (hybrid vs HF Qwen3.5).** AngelSpec's MTP body is a
  standard GQA decoder layer (`angelspec/models/draft/mtp.py:575-581`:
  "qk_norm GQA attention"); DFlash attention is GQA/MLA variants
  (`docs/concepts/dflash.md:100-104`). Our target interleaves DeltaNet
  recurrent layers, PLE rings and QSA layers. A GQA draft layer reading only
  the final hidden (MTP) can still propose tokens, but a DFlash drafter
  capturing hidden states from layers `[2,10,19,28,36]`
  (`dflash_qwen35_35b_a3b_draft_config.json:17`) was designed around
  transformer KV layers; what those captured rows mean across DeltaNet
  boundaries in our exact decoder is **[unverifiable]** from the repo.
  Relatedly, AngelSpec trains against the HF/vLLM BF16 target
  (`trust_remote_code`, `model.language_model.embed_tokens.weight`,
  `configs/vllm_qwen35_35b_a3b_mtp.yaml:3-7`), while we verify against
  Q4_0 GGUF + exact klsb sidecar. Hidden-state distribution drift between
  the BF16 teacher and our exact rows could depress acceptance
  **[unverifiable]** — proposal-only verify keeps output exact regardless.
- **DFly2 is inapplicable.** Requires MLA latents + DSA indexer sharing
  (`docs/concepts/dfly2.md:12-20`; enforced at `dflash.py:421-423`). Our
  headline-number source (DFly2 τ/sp speedup tables, `README.md:183-213`)
  is therefore *not* evidence for our box; only the weaker DFlash/DSpark
  rows transfer, and those are on different targets/hardware.
- **Exactness risk is low but not zero-new.** Using AngelSpec drafters
  proposal-only through `verify_greedy` adds no new acceptance rule. The
  residual risk is the pre-existing one: batched verify vs sequential
  `step_greedy` can disagree at near-ties (already noted in-tree,
  `gpu_model.rs:6044-6045`). More tokens per verify = more near-tie rows per
  forward, but the rule itself is unchanged. No lossy acceptance is introduced
  if we keep the argmax-chain verify.
- **VRAM on our box:** a 5-layer dense DFlash at hidden 2048 / intermediate
  8192 is ~0.3B params (~0.6 GB BF16) — fits. A 256-expert MTP drafter is
  ~0.8B params total but only top-8 experts active per token; it needs expert
  pooling/streaming like the target (or an expert-subset init,
  `docs/concepts/dflash.md:91-93`), else it recreates a smaller version of the
  ext-draft pool problem. **[Unverifiable]** without a residency experiment.
- **Complexity:** weights must be converted HF/Safetensors →
  GGUF tensors matching `MtpHead`/DFlash loaders. AngelSpec's converters emit
  HF dirs for vLLM (`docs/basic_usage/checkpoint_conversion.md:8-17`;
  `tools/convert_to_hf.py`, `tools/qwen35_mtp.py` packs into an HF model).
  No GGUF exporter exists in-repo; that converter is ours to write.
  DFly-style per-layer fusion weights may also exceed what our existing
  DFlash struct loads today (our in-tree DFlash already has
  `DSparkMarkov`/selector extras, `gpu_model.rs:372-395`, suggesting partial
  coverage; exact tensor-name parity is **[unverifiable]** without a sample ckpt).
- **Batch-1 viability:** fine in principle — AngelSpec's own headline numbers
  are "greedy at a concurrency of one" (`README.md:198`). The transfer
  problem is hardware, not batching: their verify is a datacenter-GPU
  parallel pass where extra rows are nearly free; ours is CPU-expert-streaming
  bound (~2 GB/token, task brief), so tokens/verify gains are taxed by expert
  union growth (see Expected Gain).

## Training Needed?

**Yes, unconditionally.** AngelSpec is a training framework; there is no
zero-training mode. Paths:

1. **Online (documented default):** 4 GPUs vLLM tp=4 serving the HF target +
   4 GPUs FSDP2 training, hidden states streamed via Mooncake
   (`examples/qwen35-35b-a3b-mtp/run.sh:4-6`;
   `configs/vllm_qwen35_35b_a3b_mtp.yaml:51-58`). Needs a conversational
   dataset, chat template, and the target's hidden states per assistant token
   (`docs/basic_usage/data_preparation.md:3-5`).
2. **Offline:** capture hidden states once (inference-only pass), replay from
   disk on ≥2 GPUs (`docs/advanced_features/offline_dflash.md:19,40-42`).
   MTP and DFlash-family are supported offline; Eagle3 is not (`:9-17`).
   This decoupling is the only plausible route for us: capture could in
   principle be done with our own exact decoder's hidden rows (via the
   existing `Eagle3Gpu.feat` capture path) and shipped to a small cluster —
   but the dump format expects the HF target's embedding/`lm_head`/norm
   bundle (`:67-83`), so a Rust-side capture would need format adaptation.
   **[Unverifiable]** cost/effort.

No trained adapter/drafter for Qwen3.5-35B-A3B exists in-repo to shortcut
this (`README.md:138,162-171`).

## Expected Gain On This Hardware

Baselines (task brief, `-n 64`, ctx 2048): plain exact 3.24 tok/s (~309 ms/token,
CPU-expert-bound); ngram-only 5.07 repetitive / 3.24 fresh; chain/hybrid
2.3–3.7 (VRAM handicap).

Model: effective tok/s ≈ (accepted tokens per verify) / (verify cost +
draft cost). On our box a batched verify of `b` tokens costs more than one
token (union of per-row experts must stream; non-expert weights are read
once), but far less than `b` sequential steps. A block-parallel DFlash draft
costs one small forward; an MTP draft costs `k` one-layer forwards.

- **If** a trained drafter achieved AngelSpec-class acceptance on our target
  (τ ≈ 2.5–3.5 temp-0, the DFlash/DSpark rows of `README.md:183-196` rather
  than DFly2's), with verify of ~8 rows costing ~1.3–1.8 single-token costs
  and draft cost ≈ 0.1–0.3 token costs: τ=3.0 → ~3.0/1.7 ≈ 1.8× plain →
  **~5.5–6 tok/s on fresh prompts**, where ngram gives 3.24 and hybrid chain
  gives 2.3–3.7. On repetitive text ngram's free 5.07 stays competitive; the
  hybrid bypass keeps it.
- **Realistic discount:** hybrid-target mismatch + BF16-teacher vs
  Q4_0+klsb hidden drift (both flagged above) plausibly halve acceptance.
  τ ≈ 1.8–2.2 → ~1.3–1.5× plain → **~4.2–4.9 tok/s fresh**, still above every
  current fresh-prompt lane and without the second-model VRAM handicap.
- **Downside case:** if hidden-state capture across DeltaNet layers is as
  awkward as feared, τ ≈ 1.2–1.5 → ~3.9–4.4 tok/s, roughly hybrid-parity —
  but then the trained-drafter route should be abandoned for the MTP-only
  variant (final-hidden-only, no mid-layer capture) before abandoning entirely.

All three scenarios beat the ext-chain on fresh text because draft cost
collapses from `k` full-model forwards to ≤1 small forward, and the target
expert pool is restored. None of the AngelSpec repo numbers (1.6–4.55×
decode speedups, `README.md:198-213`) should be quoted for our hardware:
they assume datacenter verify economics. **[Unverifiable]** until a trained
drafter exists and is measured against `verify_greedy` on this box.

## Verdict

**Adopt after <condition> — specifically, after a trained Qwen3.5-35B-A3B
MTP or DFlash drafter exists and passes a hidden-state compatibility check
against our exact decoder. Do not adopt the AngelSpec codebase itself.**

Reasons:

1. **Mechanism fit is excellent.** A trained block-parallel/1-layer drafter
   is the textbook fix for gaps (a) proposal quality, (b) sequential draft
   cost, (c) verify amortisation and (d) second-model VRAM handicap, and
   (g) no trained self-drafter. It plugs into existing seams
   (`hybrid_spec_step` miss path → `dflash_spec_step`/`spec_step`, hidden rows
   via `row_ptr`/`Eagle3Gpu.feat`), keeps `verify_greedy` as the sole arbiter,
   and therefore cannot break bit-exactness by construction.
2. **Nothing adoptable exists today.** No released Qwen3.5-35B-A3B draft
   (`README.md:138`); training needs an 8-GPU Linux cluster we do not have
   (`docs/get_started/installation.md:7-8`); DFly2 (the headline results)
   requires MLA/DSA sharing our hybrid target lacks
   (`docs/concepts/dfly2.md:12-20`). "Adopt now" is not an available action.
3. **Condition:** (i) obtain training capacity (rented/borrowed 8-GPU node or
   offline capture+replay on ≥2 GPUs, `offline_dflash.md:19`), train the MTP
   variant first (final-hidden-only — least exposed to DeltaNet-capture risk,
   exact shape match to `MtpHead`); (ii) write the HF→GGUF converter for the
   Rust loaders; (iii) measure τ on fresh prompts through `verify_greedy`
   before touching any lane defaults. If τ < ~1.8, skip permanently and keep
   FlashCascade/ext as-is.
4. **Meanwhile, borrow for free:** the LK/D-PACE/e2e-TV loss recipes
   (`README.md:32`) for any future SoloSpec adapter training (gap (g) via
   lane 5), and the DFlash block-parallel design as the rationale for
   eventually replacing `ext_block_extend`'s Jacobi rounds.

### Unverifiable items (flagged)

- Acceptance of an HF-BF16-trained drafter against Q4_0+klsb exact hidden rows.
- Meaningfulness of mid-layer hidden capture across DeltaNet/PLE/QSA layers
  for a DFlash dual-source-KV drafter.
- Training-step counts / wall-clock / dataset scale behind AngelSpec's
  released drafters (in-repo configs are 20-step smoke recipes).
- Tensor-name parity between AngelSpec HF exports and our GGUF `MtpHead` /
  DFlash loaders (no sample Qwen3.5-35B-A3B checkpoint in-repo to diff).
- Whether any QSA "index pick" could substitute for DFly2's DSA sharing.

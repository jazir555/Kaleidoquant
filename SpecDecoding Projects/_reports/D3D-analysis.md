# D3D — Applicability Analysis for RustingStrata

**Project:** D3D: Decoupled Diffusion Drafting for Asynchronous Speculative Decoding
(`SpecDecoding Projects/D3D`, arXiv:2611.06425 per `README.md:10,249-254`)
**System judged against:** RustingStrata, Qwen4-35B-A3B (hybrid MoE/DeltaNet/PLE/QSA,
Q4_0 GGUF + exact klsb sidecar, bit-exact greedy), one 12 GB VRAM Windows/WDDM box,
batch-1 single-sequence, ~2 GB/token CPU expert streaming dominating per-token cost.
Hard constraint: greedy output bit-exact vs the exact decoder; speculation is
proposal-only, acceptance by the exact target's batched argmax chain only.

Baselines used below (given): plain exact 3.24 tok/s (~308 ms/token);
ngram-only 5.07 tok/s repetitive / 3.24 fresh; chain/hybrid 2.3–3.7 tok/s
(second-model VRAM handicap: target expert pools shrink 480→300).

## Mechanism

D3D replaces the sequential autoregressive draft with a trained **diffusion (masked-block)
draft model**decoupled onto a second GPU: given the target's last committed token as an
*anchor*, the draft fills a block `[anchor, MASK×15]` (block 16) in **one parallel forward**
(1 denoising step in the async path, `inference/native/single_request/eval_async_packed.py:820-821`)
using a Qwen3-derived dense transformer (`inference/model/modeling_d3d.py`,
`configuration_d3d.py:147` vocab 151936), with block-causal or causal attention masks
(`eval_sync.py:210-248`); while the target on GPU 0 verifies the pending block, the draft
GPU 1 runs **one packed forward that precomputes continuations for every possible
verification outcome** — each accept-length 1..16 crossed with `anchor_num` (default 3)
alternative correction tokens taken from the draft's top-k at the rejection position
(`eval_async_packed.py:467-661,986-1016`; at block 16/anchor 3 that is 46 branches × 16
tokens = 736 candidate tokens, cf. the "46/46 keys and 736/736 tokens match" check in
`docs/environment.md:34`) — and when verification returns, the coordinator commits the
accepted prefix plus the target's correction token and **reuses the packed candidate whose
(accept_len, correction_token) key matches**, falling back to a synchronous redraft on a
miss (`eval_async_packed.py:1097-1174`, `docs/architecture.md:33-44`); verification itself
is the standard greedy argmax chain (posterior argmax, first-mismatch cumprod count,
correction = posterior at the mismatch, `eval_async_packed.py:169-175`,
`eval_sync.py:926-931`), so draft tokens are never committed unverified.

## What It Needs

- **Hardware (as designed/validated): two GPUs, 80 GB class.** Validated on
  2× NVIDIA H800 80 GB (`docs/environment.md:23`, `benchmarks/README.md:20`: "2 × NVIDIA
  H800 80 GB: target on `cuda:0`, draft on `cuda:1`"). The native async/multi-request
  paths *enforce* this: `check_hardware()` raises unless target and draft are two
  distinct CUDA devices with compute capability ≥ 8 / native BF16
  (`common/runtime.py:31-43`). The SGLang "Hybrid" mode still needs two GPUs (target +
  local draft on GPU 0, optional remote draft on GPU 1; `docs/sglang-backend.md:6-16`);
  only the synchronous single-process path (`eval_sync.py:1000` `run_d3d_generate_cached`)
  can in principle put both models on one device, losing the overlap that is D3D's point.
- **A second, separate draft model — trained, per-target.** Six released checkpoints,
  all Qwen3-derived dense drafts paired to Qwen3-8B or Qwen3-32B targets only
  (`README.md:45-52`, `docs/models.md:6-13`). Smallest: D3D-1.7B-8B, 28 layers,
  2.03 B params (≈4.1 GB in BF16 before KV; 8.13 GB FP32 on the Hub). There is **no
  checkpoint for Qwen4-35B-A3B**, and the released drafts' 151936-token Qwen3 vocabulary
  (`configuration_d3d.py:147`) cannot even name tokens in our 248320 vocab.
- **Training (see "Training Needed?").** Full fine-tune of a Qwen3-1.7B/8B init into a
  masked-block diffusion drafter on target-generated responses, FSDP2 on 4 GPUs by
  default (`scripts/train.sh:12-13`), BF16 + FlashAttention-2.
- **Data.** Target-model-generated responses over Open-PerfectBlend prompts; released
  corpora are ~1.42 M samples each (`README.md:209-219`, e.g. PerfectBlend-Qwen3-8B
  NoThink Greedy = 1,420,908 rows); formal experiments require ≥32,768 *distinct*
  training prompts (`docs/training.md:44-47`).
- **Software/OS.** Linux-oriented Python stack: Python 3.12, PyTorch 2.8.0+cu128,
  Transformers 4.57.3, FlashAttention 2.8.3 (`requirements.txt`, `docs/environment.md:7-17`);
  the async verifier is a spawned subprocess over a Pipe using `os.sched_setaffinity`
  (`eval_async_packed.py:56-67,216-246`) — not Windows-portable as-is. The optional
  SGLang backend is a second, incompatible pinned stack (PyTorch 2.13.0+cu129,
  Transformers 5.12.1, `docs/sglang-backend.md:63-73`) over a vendored SGLang fork
  (`third_party/sglang/`, `inference/sglang/hybrid.py`).

## Mapping Onto Our System

D3D is a *replacement* for our ext-draft lane's drafting mechanism, a *complement* to the
hybrid cascade, and — its genuinely new idea on this hardware class, the packed-outcome
precompute — largely *subsumed* by lanes that already exist (TreeGraft, LoopMax
block-extend, DFlash). Lane by lane:

| Our lane | Relationship |
|---|---|
| (1) ngram-mod context lookup | **Complements in principle, replaced on hits it can't make.** D3D's draft covers ngram misses (gap e) with a neural block instead of our expensive ext chain. Its packed-outcome trick has a free CPU analogue: ngram continuations for each accept-length/correction token cost lookups, not forwards (see below). |
| (2) Ext-draft lane (second full model, sequential draft + re-anchor) | **Replaces.** D3D substitutes 1 parallel diffusion forward for `k` sequential `ed.step_greedy` draft steps (`gpu_model.rs:5981-5991`), and substitutes draft-KV crop + fused pending-commit (`eval_async_packed.py:634,996`; `eval_sync.py:629-645`) for our exact-state re-anchor. |
| (3) FlashCascade hybrid | **Complements on the miss branch.** `hybrid_spec_step` falls back to `spec_step`/ext chain on ngram miss (`gpu_model.rs:6161-6164`); a D3D block draft would occupy exactly that slot, with re-anchor maintenance. |
| (4) LoopMax block-extend (`ext_block_extend`) | **Closest existing analogue.** Both do batched, proposal-only block passes over a draft and let exact verify arbitrate (`gpu_model.rs:5864-5922`, Jacobi rounds via `ed.verify_greedy(&block, …)` + `restore_state` rewind). D3D's trained diffusion drafter is the trained version of what `ext_block_extend` does untrained with the same-weights draft. |
| (5) SoloSpec (LoRA→GGUF, LiteTree head, CUDA topk; no trained adapter) | **Training-recipe donor.** D3D's anchor-block packing, position-decayed CE + AR objective, and target-generated-data pipeline (`training/train/blocks.py`, `losses.py:40-51,380-468`, `scripts/train.sh:21-30`) are directly reusable as the training spec SoloSpec lacks — but D3D itself trains a separate full draft net, not a LoRA on target q/k/v/o. |
| (6) TreeGraft / MTP / DFlash / EAGLE3 | **Overlaps heavily.** Packed candidates keyed by (accept_len, anchor token) *are* tree branches (accept-length × top-k correction alternatives); verified-tree machinery exists (`tree_verify_greedy`, `src/model.rs:1420`). DFlash in our stack is already a block-diffusion-style drafter. D3D's marginal novelty over lane (6) is only the async two-GPU overlap + precompute-during-verify. |
| (7) B1 packed BF16 tier + draft VRAM pool knobs | **Conflicts.** A second resident model is precisely what shrinks target pools 480→300 (gap d); D3D needs ~4.1 GB BF16 draft weights (smallest checkpoint) + packed-branch KV (736 draft positions/step at defaults) on top. |

Concrete touch points in `src/gpu_model.rs`:

- **`verify_greedy` (`gpu_model.rs:4186-4219`)** — D3D's verifier
  (`eval_async_packed.py:115-199`) is semantically identical: one batched pass, per-row
  argmax, `keep` closure counts the matching prefix, correction token = argmax at the
  stop row. **But it is synchronous**: `pass(nt)` then host-readback of argmax rows
  (`gpu_model.rs:4200-4208`). D3D's overlap requires verify to be non-blocking and the
  draft to run *during* it on another device/stream; there is no async verify API to
  hang packed precompute on. On one GPU there is nothing to overlap with.
- **`step_greedy` (`gpu_model.rs:4104-4106`)** — the unit D3D eliminates: one diffusion
  forward replaces the per-token `ed.step_greedy(prev_d)` loop in
  `ext_draft_spec_step` (`gpu_model.rs:5984`). This is D3D's real attraction for gap (b):
  sequential draft steps dominate when CPU-expert-bound, and a *resident dense* draft
  would not stream experts per token. (A second full Qwen4 draft would stream just like
  today's ext lane — the win requires the small dense draft, which requires training.)
- **`ngram_spec_step` (`gpu_model.rs:6243-6284`)** — proposals are inserted before a
  single `verify_greedy`. D3D's packed candidates would have to be produced *while*
  `verify_greedy`'s `pass()` runs; with the current blocking call that means a worker
  thread + cancellation, or a CPU-only ngram packed precompute (cheap lookups for every
  accept-length × plausible correction token) — the one D3D idea that needs no draft
  model, no VRAM, and no training, and could be prototyped inside `hybrid_spec_step`'s
  miss branch as a gated experiment.
- **`ext_draft_spec_step` (`gpu_model.rs:5924-6040`)** — sequential draft loop
  (`5981-5991`), `ext_draft_pend` catch-up, post-verify re-anchor (`6013-6036`). D3D's
  redraft-on-miss (`eval_async_packed.py:1172-1174`) maps to the non-anchored fallback
  path here; D3D's packed-hit path has no analogue because our draft state is a single
  recurrent/KV state, not 46 branchable KV caches.
- **`hybrid_spec_step` (`gpu_model.rs:6122-6237`)** — ngram hit → direct verify
  (`6166-6200`, with re-anchor); miss → `spec_step` (`6161-6164`). A D3D drafter slots
  into the miss branch exactly where the ext chain sits today; the hybrid's maintained
  re-anchor is strictly stronger than D3D's crop-and-recommit.
- **`ext_block_extend` (`gpu_model.rs:5869-5922`)** — already implements proposal-only
  batched Jacobi drafting with state rewind (`save_state`/`restore_state`,
  `5903-5919`), opt-in via `STRATA_EXT_BLOCK`. It captures most of D3D's "parallel block
  draft" benefit with zero training and zero extra VRAM — at the cost of proposal
  quality (untrained same-weights draft), which is gap (a).
- **Re-anchor (`gpu_model.rs:5767-5859`, `ext_draft_reanchor_copy`)** — copies the
  verifier's exact KV rows, DeltaNet conv/state pairs, PLE rings and QSA rings into the
  draft (`5808-5856`). D3D assumes pure-attention semantics: `_crop_cache(draft_kv, len)`
  rewinds by truncating rows (`eval_async_packed.py:634,996,1124`). **That assumption
  breaks on our hybrid model**: DeltaNet/PLE/QSA state is recurrent, not per-position
  rows; cropping does not rewind it. Our rollback path (`save_state`/`restore_state`
  `gpu_model.rs:4237+`, `rollback`/`rollback_tokens` `4812-4894`, snapshot-capped by
  `nsnap`) is single-slot — there is no per-branch snapshot stack for 46 packed
  candidates. Note `spec_draft_cap` (`gpu_model.rs:120-123`): with Delta layers the
  verify burst is capped at `nsnap` regardless of the requested block size, whereas
  D3D's design assumes a free 16-token verify (bursts beyond `nsnap` pay sequential
  replay in `rollback_tokens`, eroding amortization — gap c).
- **Draft pools** — D3D's `check_paged_capacity` reserves worst-case branch tokens per
  device (`common/runtime.py:46-64`: draft branch tokens = `block × (2 + (block−1) ×
  anchors)` = 16×47 = 752 at defaults). On 12 GB shared VRAM that reservation comes
  straight out of the target expert pools — the 480→300 handicap (gap d) that already
  makes today's hybrid slower than plain exact.

## Strengths

- **Exactness-safe by construction (greedy).** Acceptance is the target argmax chain and
  every packed candidate is re-verified before commit; a candidate is reused only as the
  *next pending block*, never as committed output (`eval_async_packed.py:1115,1130-1148`).
  This matches our proposal-only rule exactly. Their greedy equivalence check (exact
  match vs Transformers, 4 prompts × 32 tokens, `docs/environment.md:33`) is small-scale
  but directionally confirming.
- **Kills the sequential-draft bubble (gap b).** One parallel draft forward per 16-token
  block instead of 16 sequential draft steps. If the draft were a small resident dense
  net, its marginal cost per block would be GPU compute (~16 positions batched), not
  16× expert streaming — the right shape for our cost model.
- **Kills the redraft bubble on 2 GPUs (gaps c, e).** Packed precompute means a verify
  result almost always finds a ready next block; the coordinator's hit/miss accounting
  (`packed_outcome_hits`, `async_discarded_blocks`, `eval_async_packed.py:1194-1244`)
  makes the waste explicit and measurable.
- **Headline throughput (their hardware/context).** SGLang Hybrid, D3D-1.7B→Qwen3-8B,
  concurrency 1, anchor 1, block 16, greedy: aggregate **501.60 tok/s = 3.717×** the
  single-GPU AR baseline, per-dataset 1.916× (MT-Bench) to 4.876× (GSM8K)
  (`README.md:184-198`). Implied baseline ≈135 tok/s on one H800.
- **Complete, released training path.** Data corpora (~1.42 M rows/target, `README.md:211-219`),
  anchor-block training code (`training/train/blocks.py:73-239` packs `[anchor, MASK…]`
  blocks with block-causal masks and position-decayed CE+AR losses,
  `losses.py:40-51,380-468`), and a progressive layer-pruning pipeline
  (select→prune→train→choose per layer, `docs/training.md:87-144`) for shrinking the draft.
- **Batch-1 native.** The async single-request path is explicitly batch-1
  (`speculative_sampling.py:42-45` even hard-rejects batch ≠ 1), so unlike most
  serving-oriented spec schemes it does not depend on batching to pay off — its payoff
  depends on the second GPU instead.

## Caveats & Weaknesses

- **Exactness risk: low in design, medium-high in port.** The mechanism preserves greedy
  equivalence *given* that batched-verify argmax == sequential argmax — the same
  assumption our existing lanes already rely on (`verify_greedy`). The port risks are
  state management, not acceptance math: (i) D3D rewinds draft state by KV-row crop
  (`eval_async_packed.py:634,996`), which is **invalid for DeltaNet/PLE/QSA recurrent
  state** — our equivalent rewind is snapshot rollback (`gpu_model.rs:4812-4894`) capped
  by `nsnap`, and 46 packed branches would need 46 state snapshots or sequential replay;
  (ii) D3D's fused draft commit writes pending tokens into draft KV during the next draft
  forward then crops (`eval_sync.py:629-645`) — with recurrent state, "pending" tokens
  mutate state irreversibly without a snapshot; (iii) our `verify_greedy` calls
  `dflash_commit_ctx()` (`gpu_model.rs:4191`) and the re-anchor explicitly refuses
  MTP/DFlash heads (`gpu_model.rs:5797-5799`) — a D3D lane would need the same care.
  Mitigating factor: our re-anchor already copies *exact* verifier state into the draft,
  which is stronger than D3D's own-state-plus-crop scheme; a port should keep re-anchor
  and drop crop semantics entirely.
- **VRAM: the design assumes ~free second-device memory; we have none.** Smallest draft
  ≈4.1 GB BF16 weights + packed KV for ~752 branch positions/step
  (`common/runtime.py:48`) + its own activations, on a 12 GB card already shared with the
  WDDM desktop and already pool-limited (480→300 with a full second model today). Every
  GB given to a draft is a GB out of target expert pools, i.e. more host streaming per
  verify — the exact tax that makes today's hybrid (2.3–3.7 tok/s) lose to plain exact
  (3.24) on fresh prompts.
- **Architecture/HW assumptions are total.** Dense Qwen3 transformer draft, 151936 vocab,
  tied embeddings, pure-attention KV cache (`inference/model/modeling_d3d.py` entire file;
  `configuration_d3d.py:25-29` "Qwen3-derived diffusion draft"). Our target is a hybrid
  MoE with DeltaNet recurrent layers, PLE rings, QSA layers, 256 experts/layer, 248320
  vocab. No released checkpoint is usable; the draft arch does not exist in our GGUF/CUDA
  stack; training one for this target is a research project, not a port.
- **The async overlap — D3D's namesake win — does not exist on one GPU.** Draft (GPU 1)
  and verify (GPU 0) overlap only because they are different devices
  (`docs/architecture.md:43-44`, `common/runtime.py:36-37` even *rejects* same-device).
  Serialized on one card, draft + packed-precompute + verify all pay full price, and the
  packed precompute deliberately computes ~46 blocks to use 1
  (`async_discarded_blocks = async_count − 1` per hit, `eval_async_packed.py:1146`).
  On an H800 draft GPU that waste is free; on a CPU-streaming-bound 12 GB box it is the
  most expensive possible way to draft.
- **Complexity.** Native path: Python multiprocessing verifier process + Pipe protocol +
  two model stacks (`eval_async_packed.py:56-346`), Linux affinity calls, plus a vendored
  SGLang fork with its own pinned environment (`third_party/sglang/`,
  `docs/sglang-backend.md:160-163`). Porting to Rust/CUDA-on-Windows means reimplementing
  `modeling_d3d.py` (943 lines) + packed mask construction (`eval_async_packed.py:552-602`)
  + training pipeline if we want our own draft. This is weeks-to-months of work before
  the first measurement.
- **Determinism caveat on their side.** The SGLang performance default runs *without*
  batch-invariant operators (`docs/sglang-backend.md:49-51`); their headline numbers are
  not bit-exactness-preserving across batch shapes. Our constraint is stricter than
  anything D3D validates (their exact-match check is 128 tokens total,
  `docs/environment.md:33`).

## Training Needed?

**Yes — full stop, and it is the long pole.** D3D is not training-free and not
LoRA-scale: it fine-tunes a whole Qwen3-1.7B (or 8B) init into a masked-block diffusion
drafter on *target-generated* responses:

- Objective: position-decayed CE (decay γ; `losses.py:40-51`) + clean-AR auxiliary loss
  (`losses.py:380-468`), both weight 1.0 in `scripts/train.sh:21-30`; block 16, 128
  parallel anchors/example, lr 1e-5, 1 epoch, save every 5000 steps, BF16, FSDP2,
  grad-accum 8, **4 GPUs default** (`scripts/train.sh:5,12-49`).
- Data: ≥32,768 distinct prompts formally (`docs/training.md:44-47`); released corpora
  are ~1.42 M target-generated rows each (`README.md:211-219`) — for Qwen3/Gemma targets,
  none for Qwen4-35B-A3B. Generating 1.42 M responses *with our exact klsb decoder* at
  3.24 tok/s is itself ~120+ GPU-hours per 100 tokens/response average — infeasible on
  this box; the corpus would have to come from elsewhere and would then be off-policy
  for our exact target.
- Optional progressive pruning (remove one layer per select→prune→train→choose cycle,
  `docs/training.md:87-144`) if the 1.7B draft is still too big — more training, not less.
- Note a docs/script inconsistency (flagged below): `docs/training.md:68-76` and
  `training/train/arguments.py:50-53` disagree with `scripts/train.sh:24-26` on defaults
  (block 32/anchors 32/γ=15.5 in code defaults vs block 16/anchors 128/γ=7.75 in the
  launcher).

For us this is strictly more training than SoloSpec lane (5) needs (LoRA + LiteTree head
on existing tensors), for a draft architecture we would also have to implement in Rust.
D3D's training *recipe* (anchor-block packing in `training/train/blocks.py:73-239`,
position-decayed CE+AR in `losses.py`, target-generated data discipline in
`docs/training.md:28-47`) is the part worth stealing for lane (5) — for our DFlash lane
(6) which already does block drafting — not the trained artifact.

## Expected Gain On This Hardware

Tokens/verify × cost/verify, against baselines plain 3.24 / ngram 5.07 (repetitive) /
hybrid 2.3–3.7 tok/s. All D3D figures below are **scenarios, not predictions** — no D3D
number was produced on anything resembling this box (their protocol is 2×H800 80 GB,
BF16 dense Qwen3, `benchmarks/README.md:20-26`), and their accept-length for the 3.717×
headline is not stated in the repo (only tok/s + speedup, `README.md:189-198`), so
tokens/verify cannot be extracted from their table.

- **Scenario A — D3D as designed, serialized on one 12 GB GPU (the literal port):**
  draft forward + packed forward (46 branches × 16 tokens at defaults) + verify, all
  serialized, plus pool shrink from the resident draft. If the draft shares the
  CPU-expert-streaming bus (any MoE/full-size draft), packed precompute streams
  orders of magnitude more expert bytes than the 1-token-equivalent verify it feeds:
  throughput **below plain exact 3.24**, likely below today's hybrid floor 2.3.
  The 45 discarded branches/step are pure loss here.
- **Scenario B — hypothetical best case (does not exist):** a small *dense resident*
  diffusion draft (trained for Qwen4-35B-A3B, fits in ~2–4 GB without shrinking pools
  much), accept-length ~5/16 (a guess consistent with ≤3.7× two-GPU speedup; unverified),
  draft+packed overhead ~0.5× a verify, pool tax ~20%. Then
  tok/s ≈ 3.24 × 5 / 1.5 × 0.8 ≈ **8.6 tok/s** — above ngram-repetitive 5.07. Every
  factor in this product is currently unmeasured or nonexistent: no trained draft, no
  such Rust kernels for masked-block recurrent drafting, no pool headroom. Even if the
  arithmetic worked, `spec_draft_cap` (`gpu_model.rs:120-123`) caps Delta-model verify
  bursts at `nsnap`, so a 16-token block does not verify in one free pass the way it
  does for a pure-attention target.
- **Scenario C — the extractable idea, no D3D model:** CPU-only packed ngram
  precompute during verify (continuations for each accept-length × top correction
  candidates, looked up while `verify_greedy`'s `pass()` runs). Cost ≈ 0 GPU, 0 VRAM,
  0 training; benefit bounded by ngram hit quality on fresh prompts (today: 3.24 = no
  gain when the lookup misses). Plausible gain: converts some `hybrid_spec_step` miss
  redrafts into ready-made next bursts. Expected: **small, positive-if-it-works,
  measurable in an afternoon**, and gated like lanes (1)–(4).

Net: expected gain from adopting D3D itself on this hardware is **negative in the
realistic case, speculative-positive only under a stack of unverified assumptions**.
It does not beat 5.07 tok/s ngram-repetitive under any scenario that exists today, and
it threatens the 3.24 fresh-prompt floor via pool shrink.

## Verdict

**Skip** D3D as a system/port for RustingStrata on this hardware.

Reasons, in order of decisiveness:

1. **Its core mechanism is a second GPU.** Async overlap and free packed-branch waste
   are the entire win (`docs/architecture.md:43-44`; same-device explicitly rejected,
   `common/runtime.py:36-37`); we have one 12 GB WDDM-shared card where draft, packed
   precompute, and verify serialize and compete for the same expert-streaming bus.
2. **No usable artifact exists for our model.** All six checkpoints pair to Qwen3-8B/32B
   with a 151936 vocab (`README.md:45-52`); our target is a 248320-vocab hybrid
   MoE/DeltaNet/PLE/QSA model whose recurrent state invalidates D3D's KV-crop state
   management and caps verify bursts at `nsnap` (`gpu_model.rs:120-123`).
3. **Training is the project, and it's unaffordable here.** Full diffusion-draft
   fine-tune on ~1.4 M target-generated rows, 4-GPU FSDP2 (`scripts/train.sh:12-49`);
   generating such a corpus with our 3.24 tok/s exact decoder is infeasible on-box.
   Gap (g) — no trained self-drafter — is not plugged by D3D; it is *priced* by D3D.
4. **The transferable parts are already in our stack.** Parallel block drafting ≈
   `ext_block_extend` Jacobi passes (lane 4) + DFlash (lane 6); packed accept-length ×
   anchor branches ≈ TreeGraft (lane 6); both without a second model or VRAM tax.

**Reopening conditions** (any one would justify re-examination): (i) a second GPU or
≥24 GB VRAM becomes available, making overlap + packed waste free as designed;
(ii) a trained block-diffusion/Jacobi drafter for Qwen4-35B-A3B emerges from lane (5)
SoloSpec or lane (6) DFlash work — at which point the *training recipe* in
`training/train/blocks.py`/`losses.py` should be revisited as its spec;
(iii) measurement shows verify bursts are actually cheap relative to draft steps on
this box (counter to current hybrid numbers), making packed precompute worth its
serialized cost. Separately, the CPU-only ngram packed-precompute experiment
(Scenario C) is worth a gated prototype inside `hybrid_spec_step` — it borrows D3D's
one good idea at zero model/VRAM cost, but that is an experiment in lane (1)/(3), not
an adoption of D3D.

### Unverifiable / flagged claims

- **Paper not in repo:** no PDF under `SpecDecoding Projects/D3D` (searched `**/*.pdf`:
  none); arXiv:2611.06425 (`README.md:10`) was not fetched/verified for this analysis.
  All mechanism claims here are grounded in code/docs, not the paper.
- **No raw benchmark outputs committed:** the 501.60 tok/s / 3.717× table
  (`README.md:189-198`) has no corresponding result JSONs in the repo (searched tracked
  files; only `training/model/config.json` outside `third_party/`), despite the protocol
  requiring recorded versions/revisions/peak memory (`benchmarks/README.md:25-26`).
  Accept-length for the headline config is not reported anywhere in the repo.
- **Speedup denominator flatters:** SGLang hybrid numbers compare 2-GPU D3D vs 1-GPU AR
  (explicitly noted, `docs/sglang-backend.md:136`); the 3.717× is not a per-GPU or
  per-watt figure and includes async overlap we cannot reproduce.
- **Version stack inconsistency:** native env pins PyTorch 2.8.0+cu128 / Transformers
  4.57.3 (`requirements.txt:1-11`), SGLang backend pins PyTorch 2.13.0+cu129 /
  Transformers 5.12.1 (`docs/sglang-backend.md:69-70`) — two different futures; neither
  was install-tested here.
- **Training-defaults discrepancy:** `docs/training.md:68-71` (γ=15.5) vs
  `scripts/train.sh:26` (γ=7.75) vs `training/train/arguments.py:50-53` (block 32,
  anchors 32 defaults). The launcher values were assumed authoritative.
- **Environment-check scale:** "exact match with Transformers" is 4 prompts × 32 tokens
  (`docs/environment.md:33`) — far below the evidence bar our bit-exact constraint needs;
  and the headline SGLang runs are non-deterministic-kernel by default
  (`docs/sglang-backend.md:49-51`).
- One table oddity: `README.md:211` lists a "PerfectBlend: Qwen3.8-27B Thinking" corpus
  against target "Qwen3.8-27B" while every other row pairs Qwen3-x/Gemma-4 targets —
  possibly a naming error in their table; immaterial here since no corpus targets our model.

# SpecOPD — Applicability Analysis for RustingStrata

**Scope.** Investigation only; no RustingStrata source was modified. The SpecOPD repository at
`SpecDecoding Projects\SpecOPD` (HEAD `7fe9f9f`, 2026-11-10) contains **no implementation code and no
weights**: `git ls-files` shows only `README.md`, `CITATION.cff`, artwork under `assets/`, and a static
site under `docs/` (`en.html`/`index.html`, CSS/JS, figures, and `docs/specopd-paper.pdf`, 28 pp.).
The README states this explicitly: *"Training code, evaluation scripts, and model weights are not
included in this initial release"* (`SpecOPD/README.md:150`). Every claim below is therefore grounded
in the paper PDF and README, and anything that cannot be checked from those artifacts is flagged.

**System being judged against** (restated): Rust batch-1 greedy decoding of Qwen4-35B-A3B (hybrid
DeltaNet/QSA/PLE, MoE 256 experts/layer, embd 2048, vocab 248320), Q4_0 GGUF + exact klsb sidecar,
12 GB VRAM Windows/WDDM, per-token cost dominated by CPU expert streaming (~2 GB/token). Hard
constraint: greedy output bit-exact vs the reference exact decoder; speculation proposal-only via
`verify_greedy` argmax chain. Baselines (-n 64, ctx 2048): plain exact 3.24 tok/s; n-gram-only
5.07 tok/s repetitive / 3.24 fresh prompt; chain/hybrid 2.3–3.7 tok/s (96.2% acceptance, penalised
by the second-model VRAM handicap, expert pools 480→300).

## Mechanism

SpecOPD is a **training recipe, not an inference algorithm**: it improves an already-pretrained
*parallel* drafter (DFlash / DSpark / DFlash V2, which predict a whole block in one forward pass)
by on-policy distillation without sequential draft-and-verify rollouts. Reference responses form a
shared "trunk"; at randomly sampled anchor positions the current drafter samples its own continuation
branch (W tokens), and all branches are packed into a proposal tree scored by the frozen target in
parallel while reusing the shared trunk prefix — via tree attention masks for full attention (GQA),
branch-consistent 4-token indexer groups for sparse attention (QSA), and indexed recurrent-state
replay from FP32 checkpoints (every 64 tokens) for linear attention (GDN), with PLE n-gram context
derived from each branch's ancestor tokens (paper §2, §2.2, App. D.3). The drafter is trained with
the E2E-TV surrogate (from Bebop): per position, acceptance probability under exact rejection
sampling equals the draft–target overlap α = Σ min(q, p) = 1 − TV(q, p), and the loss weights early
positions more because each term is a prefix product Παᵢ (§2.3, Eq. 8–9; App. C.2). At serving time
nothing changes structurally — a better drafter proposes, the unchanged target verifier decides; the
paper's serving stack is SGLang with BF16 weights, FA3, CUDA Graphs, 7 proposed tokens / 8 verify
positions (App. A.1, A.8).

## What It Needs

**A pretrained parallel drafter.** SpecOPD is a continuation recipe applied on top of existing
drafters: public `z-lab/Qwen3-8B-DFlash-b16` and DSpark for the 8B target, public DFlash V2 for the
27B target, and an in-house DFlash V2 pretrained to step 196,000 for the 125B target (App. B.1).
It does not create a drafter from scratch; block-diffusion pretraining/SFT is a prerequisite the
release does not provide either.

**Target models evaluated.** Qwen3-8B (full-attention GQA), Qwen3.8-27B (full+linear, GQA+GDN),
and Qwen3.8-Flash-Next-125B (sparse+linear, QSA+GDN: 36 GDN + 12 QSA layers, QSA selection budget
2048, compression ratio 4; App. A.4). Drafters: DFlash (block 16 train / 8 eval), DSpark, DFlash V2
(block 8, W=7 branch tokens, selector top-k 16 with a predecessor-conditioned bias, Eq. 16–17;
App. D.1). Evaluation tasks: MT-Bench, HumanEval, MATH-500, SWE-bench and Terminal-Bench
fixed-history replays, at T=0 (greedy) and T=1 (App. A.1).

**Hardware.** Training-throughput headlines are measured on **eight unnamed "high-performance"
GPUs** (paper Fig. 1 caption; App. B.2: two runs per method over updates 17–32, offline reference
preparation excluded). The off-policy comparison uses **16 GPUs** (6 draft ranks + 10 target
workers) vs **32 GPUs** for SpecOPD (12 draft + 20 target) (App. A.6) — the authors note "different
compute allocations and gradient paths" (App. A.6 / §3.4). The 125B recipe runs on "two eight-GPU
nodes; separate draft-training and frozen-target-serving processes share devices" (App. B.1). The
27B recipe: global batch 48 reference sequences, microbatch 1, accumulation 8, at most 512 scored
anchors, AdamW peak LR 1e-5, 7,669 warmup updates, six draft ranks (App. B.1). Serving: 8B on one
GPU (BF16, TP=1, FlashInfer, ctx 8192); 27B acceptance on TP=2 or eight TP=1 replicas; 125B on
TP=2/EP=2 with FP8 target and BF16 drafter, concurrency 16, ctx 32768–40960 (App. A.2–A.4).
**No GPU model, memory size, or datacenter-vs-consumer detail is ever given** — "high-performance
GPUs" throughout (flagged below).

**Training data.** Open-PerfectBlend references (§3.1). For 27B: 1,227,197 filtered sequences
"regenerated before training at T=1, top-p=0.95, top-k=20" by the target (App. B.1). The paper
notes references may instead be "supplied with the raw dataset" (§1), but the headline recipes
regenerate them. Offline reference preparation is excluded from all training-throughput numbers
(App. B.2). Selected checkpoints: step 20,000 (8B DFlash), 26,382 (DSpark), 36,000 (27B), 22,000
(125B), from runs spanning 10k–36k optimizer steps (App. A.2–A.4, Fig. 9–11).

**A custom target-scoring executor.** Branch-parallel scoring requires: tree masks + predecessor-row
readout + semantic (not packed) RoPE positions (§2.2, App. C.1); QSA branch-consistent indexer
groups with a 4-slot raw reserve and causal tail (Eq. 6, Fig. 4); GDN indexed replay from immutable
FP32 checkpoints at C=64 with private per-branch state tiles and ancestor-windowed convolutions
(Eq. 7, Fig. 5, App. D.3); PLE ancestor n-gram context (App. D.3); full-vocabulary FP32 softmax for
the TV computation, keeping teacher mass outside the draft's top-k support (Eq. 13, App. C.2);
objective-preserving distributed normalisation across ranks (Eq. 18, App. D.5); and a determinism
contract for the frozen target — fixed reduction/fusion boundaries, canonical top-k tie-breaking —
without which cross-layout logit differences reach max abs 4.25 / KL 0.058, and with which they are
exactly 0 on the tested configurations (Table 4, App. D.4). The trainer reconstructs logits from
selected hidden rows with the frozen LM head (App. C.1).

**Software.** SGLang for serving evaluation (App. A.1); vLLM/SGLang batch-invariance mechanisms are
referenced for the determinism contract (App. D.4); Triton attention / FA2 for QSA, FP32 recurrent
state (App. A.4). None of this code is in the repository.

## Mapping Onto Our System

SpecOPD plugs into exactly **one** of our lanes — the parallel **DFlash** lane (lane 6) — as an
offline way to produce a better DFlash/DFlash-V2 checkpoint for our target. It replaces nothing,
complements the rest, and by itself changes no runtime behaviour.

| Lane | Relationship |
|---|---|
| (1) n-gram-mod | **Complement.** Untouched; free proposals still bypass the drafter on hits. A SpecOPD-trained DFlash only improves the miss fallback (gap e). |
| (2) Ext-draft (sequential 2nd model + re-anchor) | **No direct plug.** SpecOPD trains *parallel* drafters, never a sequential second full model. Its indexed state replay is the training-side analogue of our re-anchor, not a replacement. |
| (3) FlashCascade hybrid | **Complement.** Same arbitration; the trained drafter would be reached via the existing `spec_step → dflash_spec_step` dispatch on n-gram misses. |
| (4) LoopMax block-extend | **Partially obsoleted-if-trained.** `ext_block_extend` Jacobi-passes a *sequential* model to refine a block; a parallel DFlash produces the block in one pass, so for that lane LoopMax rounds become unnecessary. LoopMax remains the only option for the untrained ext-draft. |
| (5) SoloSpec (LoRA + LiteTree) | **Conceptual donor only.** E2E-TV + branch-sampled histories are objective ideas that could train any differentiable drafter, but SpecOPD's recipe is built for the DFlash backbone+selector, not for LoRA-on-q/k/v/o + LiteTree. No trained SoloSpec adapter exists, and SpecOPD supplies no training code for either. |
| (6) TreeGraft / MTP / DFlash / EAGLE3 | **Direct hit on DFlash only.** SpecOPD *is* a DFlash/DSpark/DFlash-V2 training method. MTP and EAGLE3 are sequential heads — paper mentions MTP only as a serving baseline. TreeGraft: SpecOPD's proposal *tree* is a training-time scoring construct; it does not supply a serving tree verifier. |
| (7) B1 packed BF16 tier + draft pools | **Orthogonal, with a VRAM side-benefit.** A small parallel drafter avoids loading a second full model, which is what shrinks target pools 480→300 (gap d). |

**Concrete touch points in our machinery** (`RustingStrata/src/gpu_model.rs` unless noted):

- **Runtime integration cost is ~zero *if* a compatible checkpoint existed.** We already implement
  the exact architecture SpecOPD trains: `DFlashConfig` with `selector_rank`/`selector_top_k`
  (`src/config.rs:26-54`, `is_dflash2()` = selector present), `DFlashGpu`/`DFlash2Selector`
  (`gpu_model.rs:372-381`, `:552-602`), and the predecessor-conditioned selector scoring of Eq. 16
  in `select_path_topk` (pred-embedding ⊙ h_proj dotted with successor embeddings, `u·out_mult +
  dot`, `gpu_model.rs:436-456`). One-pass block drafting + verify lives in `dflash_spec_step`
  (`gpu_model.rs:5407`), dispatched from `spec_step` (`:6047-6049`) and from `hybrid_spec_step`
  (`:6126-6155`, strong n-gram burst `len≥14 && order≥8` bypass at `:6131-6132`). A HF→GGUF
  converter exists (`src/gguf.rs:915`). Loading is gated by `dflash_check`
  (`gpu_model.rs:634-669`), which **requires draft embd == target embd (2048), matching
  heads/rope/ff, and `target_layer_ids`** — i.e. the checkpoint must be trained *for
  Qwen4-35B-A3B specifically*. No such checkpoint is provided by SpecOPD (or, per system context,
  exists locally).
- **`verify_greedy` (`gpu_model.rs:4186`) / `step_greedy` (`:4104`)**: unchanged and sole arbiter.
  SpecOPD proposals would enter as ordinary draft tokens; acceptance stays the argmax-chain prefix
  count (`(0..k).take_while(|&i| am[i] == toks[i+1])`, e.g. `:6098`, `:6142`, `:6177`). The paper's
  E2E-TV objective is derived for rejection-sampling acceptance at fixed history (Eq. 8), whereas
  our greedy acceptance is argmax equality — the objective is a proxy for our criterion, though the
  paper does report greedy (T=0) gains (§3.2, Table 1).
- **`ngram_spec_step` (`:6243`)**: unchanged; serves hits before any trained drafter is consulted.
- **`ext_draft_spec_step` (`:5924`)**: *not* improved by SpecOPD. Its per-token sequential draft
  steps (`ed.step_greedy` loop, `:5981-5991`) are precisely the cost parallel drafters exist to
  remove (our gap b), but SpecOPD only helps if we switch that slot to a trained DFlash.
- **`ext_block_extend` (`:5869`)**: LoopMax-style Jacobi rounds over the block; a trained parallel
  drafter supersedes this for the drafter slot (see table).
- **Re-anchor (`ext_draft_reanchor` `:5767`, copy `:5795`)**: SpecOPD's indexed replay (checkpoint
  every 64 tokens, replay suffix, fork private recurrent state; App. D.3) is conceptually the same
  trick as our bidirectional copy of KV rows + Delta conv/state + PLE ring + QSA ring
  (`:5810-5857`). It validates the design but provides no code we can reuse; our re-anchor operates
  on the live sequential draft, theirs on a frozen target during training-data scoring.
- **Draft caps**: our draft width is capped by DeltaNet snapshots and backend verify width —
  `spec_draft_cap` (`:120-123`), `nsnap` in `dflash_spec_step` (`:5408`, `:5435`) and
  `rollback`/`rollback_tokens` (`:4799`, `:4882`, remainder replayed). The paper proposes W=7 with
  8 verify positions unconditionally. Any acceptance-length gains beyond our `nsnap`/`tmax−1` cap
  are truncated locally; the paper's emphasised position-7 survival gain (+4.33 pp, §3.4) sits
  exactly in the region our cap may cut off (local `nsnap` value not stated in system context —
  flagged).
- **Draft VRAM pools**: a DFlash checkpoint loads through the draft-model path guarded by
  `STRATA_DRAFT_POOL_MB` (`:1318-1325`, load `:2011-2015`, target pool subtraction `:2104`). A
  ~6-layer dense drafter is far smaller than a second full Qwen4-35B-A3B copy, so target expert
  pools could return toward 480 — but the exact pool arithmetic for a DFlash load on a 12 GB WDDM
  card is unmeasured (flagged).
- **Offline training touch points: none exist in RustingStrata.** All SpecOPD training machinery
  (tree-masked packed scoring, GDN checkpoint replay, QSA indexer rebuild, full-vocab FP32 TV loss,
  autograd through backbone+selector, distributed normalisation) would be a *separate* PyTorch/
  SGLang-style trainer on other hardware. Our `verify_flat` (`:4117`) can produce full logit rows,
  but there is no autograd, no frozen-target scoring executor, and no branch-tree layout anywhere in
  the Rust codebase (`tree_verify_impl` at `:3992` is a serving-side tree verify for TreeGraft,
  unrelated to training supervision).

## Strengths

- **Removes the sequential-rollout bottleneck of on-policy draft training.** Supervision needs only
  the reference prefix + the branch's own sampled history, so branches at different anchors collect
  in parallel instead of waiting for verified trajectories (§1–2). Measured on 27B/DFlash V2 with
  eight GPUs: 16.09× supervised-token throughput vs sequential Draft-OPD (1.77k → 28.42k tok/s;
  4.95× updates/s × 3.25× supervised tokens/update: 22.94k → 74.58k), and recorded GPU activity
  26.37% → 77.23% in the illustrated windows (Fig. 1, §3.3). Authors caution activity ≠ occupancy
  and offline reference prep is excluded (App. B.2).
- **History-consistent supervision after divergence.** Scoring each branch against the target at its
  *sampled* predecessor histories (not the reference continuation) targets the exact failure mode of
  serving-time rejection; at matched steps/batches it beats off-policy E2E-TV by up to 15.71% mean
  AL and off-policy CE by up to 6.96%, and improves accepted-prefix survival at all seven draft
  positions (+4.33 pp at position 7 vs −2.57 pp for off-policy CE) (§3.4, Fig. 8, Table 2). Note the
  15.71% is relative to the *weaker off-policy baseline*, not to the initial drafter (§3.4).
- **Acceptance-shaped objective.** E2E-TV's prefix products distinguish "wrong early" from "wrong
  late" at equal token-wise TVD (worked example, App. C.2 derivatives 0.71/0.57/0.18), which matches
  how verify rounds actually advance.
- **Handles exactly our awkward layers.** The executor preserves branch histories across GDN
  recurrent state (indexed replay, immutable checkpoints), QSA sparse selection (branch-consistent
  indexer groups, causal tail bypassing top-k), and PLE ancestor-token context (App. D.3) — the
  three stateful mechanisms that make naive packed scoring wrong for Qwen4-35B-A3B. Few speculative
  training papers address recurrent-state branching at all.
- **Determinism-first supervision.** With their determinism contract on, target logits are bitwise
  identical across full-prefix recomputation, cached single/batched branch scoring, and merged-tree
  execution (Table 4: max abs diff 3.06–4.25 and KL up to 0.058 with it off → exactly 0 with it on,
  over all 248,320 vocab entries — the same vocab size as our target). This is the right instinct
  for training a drafter against a bit-exact verifier.
- **Broadest hybrid-target evidence available.** Gains reported at both temperatures across
  full-attention (8B), full-linear (27B), and sparse-linear (125B) targets, including public-checkpoint
  continuation on a Flash-Next FP8 target (best-checkpoint AL +7.72% at block 4, +15.57% at block 8
  vs matched init; App. A.5).

## Caveats & Weaknesses

- **Nothing to adopt.** No training code, no eval scripts, no weights (`README.md:150`). Reproducing
  SpecOPD means reimplementing the shared-prefix executor (tree masks, QSA indexer rebuild, GDN
  indexed replay, distributed loss normalisation, determinism contract) — a research-scale engine,
  not an integration. (Exactness: training numerics cannot break our bit-exactness as long as
  `verify_greedy` remains the sole acceptance arbiter and proposals stay proposal-only; the risk is
  cost/complexity, not correctness — see Verdict.)
- **Headline gains are for the wrong architecture class.** The "+41.45% mean AL" is 8B
  full-attention DFlash (2.649 → 3.747, Table 1). On the **hybrid** targets that resemble ours:
  27B GQA+GDN +2.72% greedy (5.103 → 5.242) / +3.48% sampled; 125B QSA+GDN +4.59% greedy
  (3.941 → 4.122) / +5.01% sampled (§3.2). Agentic workloads on hybrids are ~flat (27B Terminal
  −1.02% at T=1; "125B drafter pretrained without agentic data" caveat, §3.2). Our target is
  DeltaNet+QSA+PLE+MoE — i.e. the modest-gain column, not the headline.
- **Serving gain over an already-trained drafter is ~3%.** On 27B at concurrency 1, geometric-mean
  throughput vs AR is 2.97× (SpecOPD) vs 2.89× (original DFlash V2) — i.e. SpecOPD-trained weights
  are **+2.83%** over the untrained-by-SpecOPD drafter (App. A.8). At concurrency 32 the delta is
  +1.21% and SWE is 4.46% *slower* than the original drafter. The 3.56× headline is vs plain AR,
  credit belonging to the DFlash architecture + datacenter serving, not to SpecOPD training.
- **Hardware/regime mismatch is total.** Training: 8–32 unnamed datacenter GPUs, BF16 (27B) or
  FP8-target/BF16-drafter (125B), TP=2/EP=2, ctx 32k–41k, concurrency 8–16. Serving speedups assume
  a resident-weight, compute-bound GPU (all experts on-device; verify pass ≈ 1-token cost, FA3 +
  CUDA Graphs). Our regime is the inverse: 12 GB shared with WDDM desktop, Q4_0+klsb, batch-1,
  cost dominated by streaming ~2 GB of experts per token from host RAM. In our regime a wider
  verify reads *more distinct experts* (top-~8 per row per layer), so tokens/verify does **not**
  multiply throughput 1:1 — proven by our own measurements (96.2% acceptance yet only 2.3–3.7
  tok/s hybrid vs 3.24 plain). The paper's throughput model does not transfer quantitatively.
- **Data cost is excluded and, locally, prohibitive.** 27B recipe regenerates 1.23M reference
  sequences with the target (App. B.1); timings exclude this (App. B.2). At our 3.24 tok/s
  single-sequence rate, generating references with the exact target is not a viable local path;
  using supplied dataset responses instead is allowed by the method (§1) but those responses were
  not produced by our klsb-exact target, adding distribution mismatch (flagged as untested in the
  paper's recipes).
- **Training target ≠ our exact target.** Paper trainers score branches with BF16/FP32-softmax
  (27B) or FP8 (125B eval) frozen targets. A drafter optimised against those distributions is
  misaligned with Q4_0+klsb argmax near ties. This costs acceptance rate only — never correctness,
  since `verify_greedy` decides — but it further discounts transfer of the 3–5% hybrid AL gains.
- **Objective/acceptance mismatch for greedy.** E2E-TV is exact for rejection sampling at a fixed
  history; for conditional (sequential-selector) proposals the prefix product is a *surrogate*, with
  an explicit counterexample (exact 0.10 vs surrogate 0.18; App. C.2), and sampled branches beyond a
  would-be rejection are counterfactual histories whose benefit is asserted, not ablated (App. C.1).
  Greedy T=0 gains are reported, but the loss optimises distribution overlap, not argmax-chain
  survival; transfer to our argmax-chain criterion is empirical hope, not a theorem.
- **Checkpoint selection variance.** Best checkpoints differ per task/temperature/block size
  (App. A.5: "the best checkpoint varies across tasks and temperatures"), and scaling curves are
  non-monotonic (Figs. 9–11; off-policy runs degrade despite falling loss, Fig. 8). One selected
  checkpoint is used per line in Table 1 — cherry-picking per benchmark is possible in the public
  continuation study.
- **Determinism caveats cut both ways.** Layout-invariance is validated only for "tested scoring
  configurations; native cached decoding and CUDA graphs are outside this validation" (App. D.4) —
  yet the serving numbers use CUDA Graphs. App. A.3 also notes greedy outputs *differ* between
  original and trained weights in the archived 27B standard-task runs (while matching on agentic
  workloads). For us this is a warning against importing any paper serving kernel/layout; our
  acceptance arbiter must remain exactly the current `verify_greedy` path.
- **MoE behaviour is thinly covered.** The 125B study uses EP=2 (App. A.4) and App. D.4 warns that
  small arithmetic differences "can change MoE routing… and amplify into substantial logit
  differences", but no MoE-specific acceptance results, expert-streaming costs, or 256-expert
  top-8 routing regime resembling ours are reported. Our expert-pool/VRAM interplay (gap d) is
  entirely unaddressed by the paper.
- **Batch-1 is the worst case in their data too.** All training-throughput wins are amortisation
  over many branches/sequences; at serving concurrency 1 the SpecOPD-vs-original-drafter delta is
  the +2.83% above, and speculative benefit generally shrinks with concurrency (2.97× → 2.23× →
  1.35× vs AR at conc 1/8/32). Nothing here helps batch-1 specifically beyond a slightly better
  drafter checkpoint.

## Training Needed?

**Yes — entirely. SpecOPD is 100% a training method, and the release contains none of it.**
Concretely, adopting it for Qwen4-35B-A3B requires, in order:

1. **Pretrain a DFlash/DFlash-V2 drafter for our target from scratch** (block-diffusion SFT with
   target-layer features; metadata must pass `dflash_check`: embd 2048, target layer ids, mask
   token, selector dims). SpecOPD continuation assumes this exists (public or in-house; App. B.1).
   This is the bulk of the work and is *not* SpecOPD's contribution.
2. **Regenerate or source reference responses** (paper: target-regenerated preferred, App. B.1;
   dataset-supplied allowed, §1 — untested locally).
3. **Build the branch-parallel scoring executor** in a training framework (PyTorch/SGLang-class):
   proposal-tree packing, tree masks + predecessor readout, QSA indexer-group rebuild, GDN indexed
   replay from FP32 C=64 checkpoints, PLE ancestor convolutions, full-vocab FP32 E2E-TV loss, and
   the determinism contract for the frozen target (App. C–D). Then run 10k–36k continuation steps
   at global batch 48–96 (App. B.1, A.6).
4. **Convert and load** via the existing HF→GGUF DFlash converter (`src/gguf.rs:915`) and
   `--draft-model` DFlash path. This last step is the only part our codebase already does.

None of steps 1–3 can run on this box at any useful scale: step 3 needs the *target* resident for
scoring (BF16 weights of a 35B-A3B-class model exceed 12 GB before activations/optimiser), and the
paper's own runs use 8–32 datacenter GPUs. A cheaper variant — borrowing only the E2E-TV +
branch-sampling *idea* to train our SoloSpec LoRA/LiteTree lane offline — is conceivable in
principle (any differentiable drafter admits the Eq. 9 loss), but the paper offers zero evidence
for sequential/LoRA drafters, LiteTree's scoring differs from the DFlash selector, and we have no
training stack for SoloSpec either. That is a new research project, not adoption.

## Expected Gain On This Hardware

Model: tok/s ≈ (mean accepted tokens per verify, incl. bonus) / (verify-pass cost + draft cost +
rollback overhead). Capabilities and limits transfer very differently:

- **Scenario A — SpecOPD as polish on a hypothetical already-trained parallel drafter (what the
  paper actually measures):** hybrid-target AL gain **+2.7% (greedy 27B) to +4.6% (greedy 125B)**,
  serving throughput **+2.83%** geomean at concurrency 1 (App. A.8), everything else equal.
  Applied to our hybrid baseline 2.3–3.7 tok/s → **≈2.4–3.9 tok/s**; n-gram repetitive case
  (5.07 tok/s) essentially unchanged because hits bypass the drafter (`gpu_model.rs:6131`); fresh
  prompts still pay draft cost on misses. Gain is capped further by our `nsnap`/`tmax−1` draft cap
  (`:120-123`, `:5408`) and by BF16-trainer vs Q4+klsb argmax mismatch. **Net: a few percent, well
  within run-to-run variance of our gated lanes.**
- **Scenario B — crediting the whole parallel-DFlash architecture (not SpecOPD):** paper hybrid ALs
  are 4.12–5.24 tokens/verify incl. bonus. If a verify pass here cost the same as one plain token
  pass (~309 ms at 3.24 tok/s), throughput could naively reach several× plain — but that assumption
  is false in our expert-streaming regime (distinct experts per row are streamed per verify), and
  our measured hybrid (96.2% acceptance, sequential draft) already sits at/below plain speed.
  A parallel drafter would remove sequential draft steps (gap b) and the second-model pool shrink
  (gap d), which are real structural wins — but they belong to *having a trained DFlash at all*,
  a prerequisite SpecOPD does not supply and whose local cost (Scenario A steps 1–3) is measured in
  multi-GPU-weeks, not hours. Expected gain from *this project* (as opposed to a hypothetical
  future DFlash training programme) is therefore Scenario A only.
- **Training-throughput numbers (16.09× etc.) have zero serving value here** — they reduce the cost
  of producing a checkpoint we have no hardware to produce, measured excluding reference generation
  (App. B.2).

## Verdict

**Skip** — do not adopt SpecOPD for RustingStrata now.

Reasons, in order of weight: (1) there is literally nothing to adopt — no code, no weights, no
Qwen4-35B-A3B drafter (`README.md:150`), and the checkpoint our loader requires must be trained for
our exact target (embd 2048, `dflash_check`, `gpu_model.rs:637`); (2) producing it needs an
8–32-GPU BF16/FP8 training stack with a custom branch-parallel executor for GDN/QSA/PLE state —
absent here and infeasible on one 12 GB WDDM card, with reference regeneration at 3.24 tok/s
additionally prohibitive; (3) even if a trained drafter existed, the measured SpecOPD increment on
hybrid targets like ours is +2.7–5.0% acceptance length and +2.83% serving throughput over the
original drafter — noise-level against our 2.3–3.7 tok/s hybrid baseline and its VRAM/sequential-
draft handicaps, which SpecOPD does not address. Exactness is **not** a blocker: as a pure training
recipe feeding proposal-only drafting behind `verify_greedy`, it cannot change greedy output; the
blocker is cost-to-benefit on this hardware.

**Revisit triggers** (any one reopens the question, none is present today): (a) upstream releases
training code **and** a DFlash-V2 checkpoint for a hybrid MoE Qwen target whose metadata passes
`dflash_check` for embd 2048/vocab 248320, followed by a local measurement that `dflash_spec_step`
beats the 3.7 tok/s hybrid ceiling on this card; (b) an external multi-GPU training budget is
allocated to pretrain a Qwen4-35B-A3B DFlash anyway — in that case SpecOPD is the right finishing
recipe (16× cheaper than sequential-rollout OPD to produce, worth ~3–5% AL on hybrids), and the
budget decision should be justified by the parallel-drafter architecture, not by SpecOPD; (c) a
SoloSpec training pipeline gets built for other reasons — then borrow the E2E-TV objective and
anchor-branch sampling as a design input, recognising zero published evidence for LoRA/LiteTree
drafters.

### Unverifiable / flagged items

- GPU models behind every "high-performance GPU" result; memory, interconnect, datacentre cooling —
  never stated in paper or README.
- No code, weights, configs, seeds (beyond 42 in places), or raw logs in the repo; reference-data
  subset and checkpoint identifiers "remain to be documented for each run" (App. B).
- 16.09× training throughput excludes offline reference preparation and compares against a
  sequential baseline at a *different* GPU count (8 vs 8 for the headline; 16 vs 32 for Table 2);
  authors state comparisons "do not measure time to a matched acceptance threshold" (App. B.2).
- Whether a DFlash checkpoint for Qwen4-35B-A3B exists anywhere (HF or otherwise) — not in this
  repo; cannot confirm from SpecOPD artifacts.
- Transfer to: MoE 256-expert top-~8 routing with CPU expert streaming; Q4_0+klsb exact logits vs
  BF16/FP8 trainer target; our `nsnap`/`tmax` draft caps (local values not in system context);
  WDDM 12 GB draft-pool arithmetic for a DFlash load; greedy argmax-chain optimisation by an
  overlap surrogate (paper evaluates T=0 but derives loss for sampling).
- Determinism validation excludes CUDA graphs and native cached decoding (App. D.4) while serving
  results use CUDA Graphs; archived greedy outputs differ between compared weights (App. A.3) —
  unexplained within the repo.
- Figures are committed as images (`docs/*.webp`, `assets/*.svg/png`); underlying data tables for
  Fig. 6 throughput (absolute tok/s per workload) are not machine-readable in the repo, so
  workload-level absolute speeds could not be extracted beyond the ratios quoted above.

### Evidence index (primary files read)

- `SpecOPD/README.md` (177 lines; headline numbers :78-81, status :150), `docs/en.html` (blog mirror).
- `SpecOPD/docs/specopd-paper.pdf` — abstract/§1 (p.1–2), method §2 (Figs. 2–5, Eq. 1–9), Table 1 &
  §3.2 (p.6–7), Fig. 6–8 & §3.3–3.4 (p.7–8), related work §4 (p.9), App. A.1–A.8 (p.14–18, incl.
  Table 2 on-policy ablation p.17, serving protocol p.18), App. B training recipes (p.19), App. C
  conditioning/surrogate (p.20–21), App. D implementation incl. determinism Table 4 (p.21–24),
  App. E cost analysis (p.24–25).
- `RustingStrata/src/gpu_model.rs` — `spec_draft_cap` :120, `DFlash2Selector` :372, `dflash_check`
  :634, draft-pool reserve :1318-1325/:2011/:2104, `step_greedy` :4104, `verify_greedy` :4186,
  `rollback` :4799, `dflash_spec_step` :5407, re-anchor :5767/:5795, `ext_block_extend` :5869,
  `ext_draft_spec_step` :5924, `spec_step` dispatch :6047, `hybrid_spec_step` :6122,
  `ngram_spec_step` :6243; `src/config.rs:26-54`; `src/gguf.rs:915` (DFlash converter).

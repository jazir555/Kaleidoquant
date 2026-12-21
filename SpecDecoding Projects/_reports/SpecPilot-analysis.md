# SpecPilot — Applicability Analysis for RustingStrata

Source: `C:\Users\mmeadow\Documents\Kaleidoscope quant\SpecDecoding Projects\SpecPilot`
(arXiv:2611.02501 per `README.md:12`). Investigation only; no RustingStrata source modified.
All SpecPilot claims below cite repo files. Items marked **[unverifiable]** could not be
confirmed from the checkout (e.g. per-mechanism ablations are not shipped).

## Mechanism

SpecPilot is not one algorithm but an agentic discovery loop (cost model → parallel
proposal agents → kernel sub-agent → token-forcing check → structured memory,
`README.md:34-37`) whose shipped artifacts are six heavily tuned engines built on an
already-speculative stock system (pretrained DFlash2 / DSpark block drafters on SGLang).
The batch-1 finals stack five ideas: **W12** lossless 12-bit split-plane weight streaming
(BF16 → 1.5 B/weight, decoded in registers inside a persistent stream-K GEMM,
`settings/h100_c1_qwen38-27b_dflash2/files/python/sglang/kernels/ops/gemm/specpilot_d5_w12.py`);
**two-level verification (TLV)** — a cheap quantized-view pass (`Q-step`, no commit) builds a
best-first draft tree, its accepted chain `C` plus a second draft anchored at Q's bonus are
composed into one tree verified by a single exact pass (`.../srt/speculative/specpilot_d8_tlv.py`,
`compose_chain_tree`); **wide DDTree verify** (32 nodes over a 16-token draft block) with
**snapshot-free GDN tree kernels** that store ~33 KiB/node/layer of commit inputs instead of
3 MiB/node/layer of fp32 state and replay-commit the accepted path (`.../specpilot_tree_gdn.py`);
a **certified exact-argmax LM head** (INT8 screen with Cauchy–Schwarz error bound, exact BF16
rescore of ≤128 candidates, `.../kernels/ops/gemm/specpilot_d4_lmhead.py`); and kernel-level
glue (tail skip, PDL, L2 prefetch, FP8 drafter). Reported batch-1 results (`README.md:48-55`,
reproduced fresh-clone `README.md:70-75`): 8.86–10.87× over AR vs stock's 3.74–4.69×, i.e.
2.13–2.52× over stock, with τ (tokens per exact pass) rising 4.4–5.2 → 12.6–13.1.

## What It Needs

- **Hardware:** one H100 80 GB SXM5 (sm_90) or RTX PRO 6000 Blackwell 96 GB (sm_120a only —
  `README.md:230-231`, `settings/pro6000_c1_qwen38-27b_dflash2/README.md:61`). W12 GEMMs are
  Hopper wgmma/TMA persistent stream-K kernels (M ≤ 64); the PRO 6000 final re-implements them
  on `mma.sync`. Linux, Python 3.11, torch 2.13 + CUDA 13.0, R580 driver (`README.md:232-233`),
  SGLang server with CUDA graphs and Triton.
- **Model:** dense BF16 Qwen3.8-27B (hybrid GDN + full attention, `qwen3_5.py`) or
  Muse-Glimmer-30B, all weights VRAM-resident (`--mem-fraction-static 0.90`, settings READMEs).
  Batch settings use Qwen3.8-27B-FP8 at 16/20/24 concurrency.
- **Draft model: yes, pretrained per target.** DFlash2 (`z-lab/Qwen3.8-27B-DFlash2`) or DSpark
  (`RadixArk/Qwen3.8-27B-DSpark`), pinned revisions in `README.md:157-160`. The drafter is a
  5-layer block-parallel transformer that borrows the target embedding/LM head and consumes
  target hidden taps (`.../srt/models/dflash.py` header; `specpilot_d1_dspark.py` header:
  "5 layers, fc over the target taps"). One draft forward yields a 16-token block of per-slot
  top-K candidates (selector lattice `score[b,s,p,c] = unary + <A·proj(h), B[c]>`); DSpark
  differs only in the head — a trained Markov bigram (`base + markov_w2(markov_w1[prev])`,
  [V,256] tables).
- **Training/data:** the SpecPilot finals themselves are training-free ("without training or
  quality loss", `README.md:21`; "Weights stay fixed", `research/dflash_lab/README.md:30`),
  but they presuppose the upstream-trained drafter checkpoints (training code/data not in
  repo). Benchmarks: dev-split first turns of gsm8k/humaneval/math500/mbpp/mt-bench, greedy,
  2048 new tokens (`README.md:188-191`). The PEAR variant additionally needs unpublished
  GPTQ calibration Hessians (~94 GB, `settings/pro6000_c1_pear-qwen38-27b_dflash2_er/README.md:89`)
  — optional, lossless without it.
- **The discovery agent is not shipped:** `research/autoresearch/` contains only
  `cudaslot.py`; what ships is the `dflash_lab` diagnostic-hook plugin (trace/lattice/accept
  experiments) and the six final engines as file overlays on the stock SGLang tree
  (`README.md:206-208`).

## Mapping Onto Our System

Our touch points (all in `RustingStrata/src/gpu_model.rs`): `step_greedy:4104`,
`verify_greedy:4186` (chain argmax via `argmax_rows:4204`, `keep` = take-while
`am[i]==toks[i+1]` at call sites 5632/6098/6142/6177/6270), `verify_run:4222` (batched forward,
no logits copy), `ngram_spec_step:6243`, `ext_draft_spec_step:5924`,
`hybrid_spec_step:6122` (FlashCascade), `ext_block_extend:5869` (LoopMax Jacobi),
`ext_draft_reanchor:5767` (+ copy at 5795), `solospec_draft_run:3536`, draft pools at
1318-1322 and expert-cache pool override at 2104.

| SpecPilot mechanism | Our lane | Verdict per mechanism |
|---|---|---|
| TLV two-level cycle (Q-pass proposes chain, one exact pass commits chain+subtree) | Complements (2) ext-draft + (3) hybrid; attacks gaps (b) per-token draft cost and (c) verify amortization | **Adopt the pattern, prototype-only:** our plain-GGUF draft model already *is* a Q view (no klsb) vs the klsb-exact target — TLV ≈ replace sequential `ed.step_greedy` drafting (5924ff) with one batched tree-verify on the draft via `verify_run:4222`, compose chain+subtree in `hybrid_spec_step:6122`, keep `verify_greedy:4186` as the sole exact decider, re-anchor unchanged (`ext_draft_reanchor:5767`). Q-step no-commit mirrors our `save_state:4237`/rollback semantics. `ext_block_extend:5869` Jacobi passes are a chain-only ancestor of this. |
| DDTree best-first + snapshot-free recurrent tree verify | Plugs into (6) TreeGraft `--spec-tree` and (5) SoloSpec LiteTree | **Adopt the design, not the kernels:** lattice raw material exists (`topk_rows`, SoloSpec CUDA topk at 3536ff, `select_path_topk:408`). The transferable invention is replay-commit: store per-node inputs, walk root paths in registers, replay only the accepted path — this is what makes tree verify viable on recurrent (DeltaNet) layers; our per-snapshot `save_state` copy (4237-4262) cannot scale to 32 nodes. Kernels must be rewritten for DeltaNet+PLE+QSA (PLE/QSA have no SpecPilot analogue) and proven arithmetic-identical per path. |
| Certified exact-argmax LM head (INT8 screen + bound + exact rescore) | Complements `verify_greedy` argmax (4204) / lane (7) B1 tier | **Skip for the exact pass; optional for proposal passes only.** Their header concedes equality "up to accumulation-order rounding" (`specpilot_d4_lmhead.py`). Bit-exactness would require proving the bound against our klsb accumulation order and bit-matching rescore rows — possible in principle (row-independent GEMM) but unproven **[unverifiable]** without a prototype. As a Q-pass-only screen (their `specpilot_d2q.py`) it is exactness-safe. |
| W12 12-bit streaming | Lane (7) B1 tier in spirit only | **Skip:** we already stream Q4_0 (0.5625 B/w) + klsb sidecar; BF16→12-bit planes target HBM-resident dense MLPs (gate_up/down, in_proj, qkv only — `specpilot_d5_w12.py`), not host-streamed MoE experts, which are our entire cost. 1.15–1.26× standalone gain (`README.md:182`) does not transfer. |
| DSpark Markov lattice / union candidates, vocab-restricted draft head (98 304), calibrated edge scores | Complements (3) hybrid + (5) SoloSpec | **Adopt after a trained adapter exists:** lattice-merge of ngram + draft top-K candidates is proposal-only and exactness-safe, and the calibration table (`specpilot_d3m_calib_table.py` `LOG_Q`) is built from traces. But Markov tables and the base logits themselves need training (gap (g)) — meaningless until lane (5) has weights. Vocab restriction is cheap to try behind a flag (proposal-only). |
| DFlash2 block drafter itself (5-layer, target-tap-fed, block-parallel) | Would replace (2) ext-draft's second full model; attacks gaps (b) and (d) | **Biggest synergy, biggest precondition:** a small block drafter removes the 480→300 expert-pool handicap and sequential draft latency at once. But no checkpoint exists for Qwen4-35B-A3B (repo lists only Qwen3.8-27B/Muse/PEAR drafters, `README.md:153-160`) — training one is a separate project. Our untested DFlash lane (6) is the natural landing spot. |
| Tail skip, PDL, L2 prefetch, fused glue | — | **Skip:** tail skip fixes an overlap-scheduler artifact (discarded final verify) that our synchronous batch-1 loop does not have (`specpilot_d4_tailskip.py`); the rest are Hopper/Blackwell-specific micro-opts. |
| Batch finals (ragged trees, tiered budget, segment admission, per-request block length; τ 4.56→5.39, 1.93×) | — | **Skip:** batch-1 only is our regime (gap (f)); a 12 GB shared card cannot batch anyway. Note their batch gain is mostly kernel/routing, not τ. |
| PEAR "efficient reasoning" lossy accept (p ≥ 0.3) | — | **Veto:** explicitly non-lossless (`specpilot_lossy.py`, T>0 only) — violates the hard bit-exact constraint. |
| Cost-model + `dflash_lab` trace hooks (commit histograms, lattice dumps) | All lanes (measurement hygiene) | **Adopt cheaply:** diagnostics only, no exactness/VRAM risk; matches our gated/measured practice. |

## Strengths

- **Proven in exactly our regime (batch-1, greedy):** 2.13–2.52× over an already-speculative
  stock system, reproduced from a fresh clone with 95% CIs (e.g. 2.25× [2.18, 2.32],
  `README.md:70-75`); τ 4.65 → 13.08 on H100/DFlash2 (settings `config.json` paper fields).
- **Acceptance architecture matches our hard constraint:** the exact pass decides every token;
  the Q pass is proposal-only (`specpilot_d8_tlv.py:10-11` — "the chain only proposes tokens,
  like any draft"). This is precisely our `verify_greedy` + argmax-chain contract.
- **Training-free finals**, each mechanism behind its own env switch (46–66 `SPECPILOT_*` per
  setting) — same gating discipline as our lanes.
- **Snapshot-free recurrent tree verify** solves, in principle, the DeltaNet branching-state
  problem that currently blocks tree speculation on hybrid recurrent models (33 KiB vs
  3 MiB per node per layer, `specpilot_tree_gdn.py` header), with path outputs claimed equal
  to the sequential recurrence.
- Fast accept kernel is output-identical by construction (9 µs vs 35 µs spin, N=32 —
  `specpilot_d7_accept.py` header **[unverifiable]** on our hardware).

## Caveats & Weaknesses

- **Exactness risk (load-bearing):** "Outputs are not bitwise identical to AR for any
  speculative decoder here, stock included… near-ties can flip" (`README.md:197-199`). Their
  "lossless" means greedy w.r.t. *their batched numerics* (stream-K split reductions,
  INT8-screened heads), not bit-identical to a reference single-token exact decoder. Porting
  any of their verify kernels verbatim breaks our klsb bit-exactness. Only proposal-side
  logic and path-replay designs whose arithmetic is proven identical to our chain pass are
  safe; `verify_greedy:4186` must remain untouched as decider.
- **VRAM/hardware mismatch:** 80–96 GB resident BF16 dense weights + extra Q copies
  (INT6/INT8 copy; PEAR GPTQ copy alone 16.18 GB) vs our 12 GB WDDM-shared card where a second
  full model already shrinks expert pools 480→300 (gap (d)). Kernels target sm_90 wgmma /
  sm_120a `mma.sync` only; no consumer-card, Windows, or host-streamed-weight path exists.
- **Cost-model inversion on MoE:** their verify cost is ~flat in rows (HBM-resident GEMM,
  M ≤ 64), so τ 13 ≈ 13 tokens per ~1-exact-pass cost. Ours is dominated by CPU-side expert
  streaming (~2 GB/token); a 32-node tree touches the *union* of experts across nodes, so
  verify cost grows with tree width (mitigated only partly by pools, B1 BF16 tier, page
  cache). τ gains will not convert 1:1; on fresh prompts wide trees could be net-negative
  vs chain. **[Unverifiable]** — no SpecPilot number exists on a host-streamed MoE.
- **Architecture mismatch:** dense 27B MLPs vs our 256-expert MoE (top-~8) + DeltaNet + PLE
  rings + QSA. W12 doesn't even cover MoE experts in their own engine; PLE/QSA state
  branching has no analogue in their GDN kernels.
- **Drafter prerequisite:** every final presupposes a per-target trained block drafter; none
  exists for Qwen4-35B-A3B in or referenced by this repo. Training one (data generation from
  the target, block-diffusion training on hidden taps of a hybrid MoE) is a major project,
  not a port.
- **Complexity:** finals are 49–66-file overlays on a 3 160-line worker with dual CUDA-graph
  variants (d8q/d8x) and 46–66 switches; a Rust/CUDA port of the tree kernels alone is
  months-scale. No per-mechanism ablation is shipped, so the 2.24× cannot be decomposed
  from repo evidence **[unverifiable]**.
- **Workload scope:** dev-split reasoning/code first-turns at 2048 tokens; our repetitive
  (ngram 89.6%) and fresh-prompt regimes are unrepresented.

## Training Needed?

- **To use SpecPilot mechanisms (TLV cycle, tree build, lattice merge, replay-commit): no.**
  They are training-free and weights-fixed by design.
- **To get SpecPilot-class gains here: yes, one trained artifact** — a DFlash2/DSpark-style
  block drafter (or our SoloSpec adapter, lane (5)) for Qwen4-35B-A3B. The TLV prototype
  proposed above deliberately avoids this by reusing the existing ext-draft GGUF as the Q
  view, at the cost of keeping the second-model VRAM handicap and weaker proposals than a
  trained block head. Optional trace-calibration (edge-score table, Markov tables) needs
  captured traces from our own decoder — cheap once lane (5)/(6) produces top-K distributions.

## Expected Gain On This Hardware

Baselines (-n 64, ctx 2048): exact 3.24 tok/s (~308 ms/token); ngram-only 5.07 repetitive /
3.24 fresh; chain/hybrid 2.3–3.7 (VRAM handicap) — i.e. today our sequential draft overhead
already eats the τ gains (gap (b)), while SpecPilot's batch-1 lesson is that replacing
sequential drafting with one batched proposal pass + one exact pass roughly triples τ
(4.65→13.08) at ~1.3× pass cost. Translating with our expert-streaming costs (explicit
assumptions; **all figures [unverifiable]** until prototyped):

- **TLV prototype on today's ext-draft lane (no training):** fresh-prompt 3.24 → ~3.5–4.5 tok/s
  (1.1–1.4× over exact; vs hybrid's 2.3–3.7 today) if batched draft-tree verify via
  `verify_run:4222` amortizes draft expert streaming the way batched rows share expert pages.
  Repetitive text: ≤ +10–20% over FlashCascade's current output — ngram hits already verify
  directly at 89.6% acceptance, so headroom is small. Downside case: expert-union growth in
  wide trees makes verify >2× chain cost and the lane lands at/below today's hybrid.
- **With a trained block drafter + tree-TLV stack (not available):** τ 6–10 per exact pass at
  1.3–2× verify cost → ~4.5–7 tok/s fresh-prompt (1.4–2.2× over exact), still well below
  their 8.86×/3.95×-of-AR figures because our verify cost scales with distinct experts while
  theirs does not. This is the ceiling case, gated on training + bit-exact tree kernels.
- **W12, certified exact head (exact pass), tail skip, batch mechanisms:** ~0 gain expected
  here (wrong bottleneck, wrong scheduler, wrong regime).

## Verdict

**Adopt after conditions — mechanisms, not the engine.** Skip wholesale SpecPilot/SGLang
adoption (wrong hardware class, VRAM model, numerics, and no drafter for our target).
Adopt two ideas, each behind existing gates and measured against the 3.24/5.07 baselines:

1. **TLV cycle on the ext-draft lane** (condition: prototype in `hybrid_spec_step:6122` /
   `ext_draft_spec_step:5924` using `verify_run:4222` as the batched Q/proposal pass with the
   plain-GGUF draft as Q view, `verify_greedy:4186` untouched, re-anchor preserved; ship only
   if fresh-prompt tok/s beats hybrid's 2.3–3.7 band *and* output stays token-identical to
   the reference exact decoder).
2. **Snapshot-free replay tree-verify design for TreeGraft** (condition: DeltaNet/PLE/QSA
   path-replay demonstrated bit-identical to the chain pass along accepted paths, and tree
   verify cost measured against expert-union streaming before any width > chain is enabled).

Skip outright: W12, certified head on the exact pass, tail skip/PDL/micro-kernels, all batch
mechanisms, and the PEAR lossy rule (constraint veto).

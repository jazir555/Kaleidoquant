# SoloSpec integration

Status of the SoloSpec workstream (NVIDIA SoloSpec, `../SoloSpec`) as of **2026-12-17** (Wave 3e SoloSpec runtime:
GPU-native draft + fused top-K/log-softmax + graph-captured draft subgraph + LiteTree scorer with CPU fallback,
fused CUDA tree conv/DeltaNet scan, direct pinned/UVA PLE gather, and TreeGraft middle-drafter registration hooks).
Master tracker: [IMPLEMENTATION.md](IMPLEMENTATION.md).

## Status

| Item | Status | Location / note |
|---|---|---|
| Survey of `../SoloSpec` and Rust port strategy | Completed | Survey summary below; native Rust/CUDA port plan |
| Native core: PEFT loader, module mapping, hash pins | Implemented | `src/solospec.rs` (`load_peft_adapter_*`, `map_peft_module_name`, `PinnedHashes`) |
| Native core: LiteTree config/tensor validation, BF16 embedding checks | Implemented | `src/solospec.rs` (`LiteTreeHeadConfig`, `validate_litetree_head_tensors`, `check_embedding_bf16`) |
| Native core: CPU LiteTree scorer, projection tables, log-softmax | Implemented | `src/solospec.rs` (`ProjectionTables`, `LiteTreeScorer`, `LiteTreeScores`) |
| Native core: best-first lattice tree builder | Implemented | `src/solospec.rs` (`TreeBuildConfig`, `build_best_first_tree`, `SoloSpecTree`) |
| Native core: verifier carry / soft-carry embeddings | Implemented | `src/solospec.rs` (`CarryRow`, `VerifierCarry`, `soft_carry_embedding_*`) |
| Native core: request-control eligibility validation | Implemented | `src/solospec.rs` (`RequestControlState`, `check_solospec_request`) |
| Core tests | Verified passing | Final merged-tree observed filtered results (RTX 4070 SUPER, CUDA sm_89): lib `klsb` **55 pass / 3 ignored**, `cpu_moe` 19 pass / 2 ignored, `expert_cache` **15**, `spec_tree` **25**, `solospec` **9**, `--test backend` **20 pass / 1 ignored** (CUDA + Vulkan incl. `spirv_is_fresh`), `tree_runtime` **6**, `solospec_runtime` **11**, `tests/solospec` **21**, bin `tree` **9**, bin `spec` **28 pass / 1 ignored**, `weights` **17**, `cargo check --lib --bin rustingstrata` clean. Core coverage: 3 core lib tests (expanded to 9 lib `solospec` tests in the final merged tree) + `tests/solospec.rs` 21. NVRTC truncated KLSB test `INFINITY` replaced with `__int_as_float(0x7f800000)` in `solospec_lt_none_qcf` (`klsb` 55/3 ignored). Full model test run may be added separately; pre-existing full bin suite has unrelated environment-specific `answers_become_the_arguments_of_the_command` failure because `C:\no\such` exists on this machine. Tests cover fused top-K/log-softmax (ties, mask/EOS exclusions, LSE), compact draft forward vs full GPU/CPU reference + graph replay parity, fused tree conv/DeltaNet bit-exact scan, pinned/UVA PLE gather parity + graph replay, and per-node middle-drafter grafting |
| Draft-lane LoRA via separate `--spec-adapter` (never baked; verifier untouched) | Implemented (GPU-native CUDA draft forward + fused compact top-K + graph-captured draft subgraph + CPU fallback) | `model::DraftLora`/`bind_draft_lora`, CPU `draft_block_forward`, GPU `GpuModel::solospec_draft_forward_gpu`/`solospec_draft_forward_gpu_compact` (`src/gpu_model.rs`): dense Qwen-family attention/DeltaNet/MLP/MoE draft rows reuse `attn_tree` with all-row masks (block-bidirectional draft + causal prefix), cloned conv/DeltaNet scratch stacks, and draft-only CUDA `solospec_lora_a/b` deltas (`DraftLoraGpu`); committed KV/recurrent/PLE state untouched (`pos` unchanged). The compact path (`Backend::solospec_topk`, CUDA `solospec_topk_part`/`solospec_topk_finish`) performs per-row device top-K + full-vocabulary log-sum-exp (finite-only, mask/EOS excluded, `f32::total_cmp` + ascending token tie order) and returns only ids/logprobs/LSE/hidden to host; CPU `tree_layout_from_draft_candidates` consumes it (`src/model.rs`). The stable draft forward + top-K subgraph is recorded as a CUDA graph keyed by width/gq/rope/LoRA/scratch (`GpuModel::solospec_draft_run`) with host uploads outside capture and no allocations/syncs inside (`STRATA_NO_GRAPH`/test hook bypass capture; `finish` resume runs outside capture). `STRATA_SOLOSPEC_CPU_DRAFT=1` or unsupported config/backend keeps the CPU reference shadow lane. Limits: Qwen4Exp-family draft lane (PLE/QSA/mHC/HC/Hadamard/sinks/SWA/M-RoPE/routed-expert LoRA) is not wired and fails closed; one-pass packed 64-row lane and sparse draft attention are designed but not implemented; tree verification topology remains dynamic/not graph-captured (draft forward+topK captured); HIP runtime unvalidated, Vulkan host-share unavailable; real-model SoloSpec draft-lane/PLE-offload/tree-v4 benchmarks not measured |
| Head-driven scorer/tree path and GPU scorer | Implemented (GPU-native CUDA LiteTree scorer + CPU fallback) | `GpuLiteTreeScorer` (`src/solospec.rs`) uploads head weights once, projects compact exact-BF16 candidate token rows on device (`solospec_lt_proj`/`parent_norm`), runs the full head math in CUDA (`solospec_lt_hnorm/wh/ln/none_qcf/prep/slots`, exact BF16/FP32 rounding boundaries, `[depth,K+1,K]` log-softmax), and reads back only scores; `SoloSpecRuntime::load` still validates `--spec-head` BF16 embedding shape/hash (KLSB-exact reconstruction, lossy dequant fails closed). GPU runner builds the SoloSpec tree from the GPU draft output + GPU scores, with CPU score fallback when unsupported |
| `spec_tree` `DraftSource` / verification integration | Implemented (SoloSpec tree + functional middle-drafter adapters + per-node registration/graft hook) | `SoloSpecTree::to_draft_tree`/`to_layout`/`to_plan`, `SoloSpecTreeDraftSource`, `SoloSpecCandidateTable`, functional `SoloSpecMtpAdapter`/`SoloSpecDFlashAdapter`/`SoloSpecDSparkAdapter` and unified `SoloSpecMiddleAdapter` (`DraftSource`, `DraftSourceKind::Middle`) for TreeGraft `step_graft`; `SoloSpecMiddleAdapter::insert_node_logits`/`insert_node_chain` register candidates per tree-node prefix and `cpu_tree::build_ngram_tree_layout_with_middle` (`src/cpu_tree.rs:236`) grafts them into the shared-tree loop (non-destructive, EOS-filtered, existing small branches preserved). Live GPU hook `GpuModel::register_tree_mtp_candidates` (`src/gpu_model.rs:5146`) runs the existing MTP head at a node prefix and fills the adapter; linear MTP/DFlash/DSpark paths and defaults are unchanged. `SoloSpecAdapterStub` remains for unwired model-side hooks; runtime scorer/tree wired into CPU and GPU runners; shared tree runtime in [SPECULATION.md](SPECULATION.md). Limits: live CLI still rejects combining `--spec-tree` with `--mtp/--mtp-model/--draft-model` (adapters/registration exist); DFlash/DSpark block-proposal capture and per-node hidden-state maintenance in the tree decode loop remain queued; tree verification topology is dynamic/not graph-captured (draft forward+topK captured) |
| `VerifierCarry` / serving loop integration | Implemented (best-effort alignment) | `SoloSpecCarryState` stores per-position top-k verifier probabilities (mask excluded/renormalized) after committed path verification, aligns rows after accepted prefix/bonus, supplies Bf16 soft-carry embeddings to the next draft block's masked rows, and resets on EOS/cap/reset/image/constraint paths |
| Request validation before streaming | Implemented | Tree eligibility remains wired before decode/serve; SoloSpec `check_solospec_request` rejects penalties, DRY, grammar/response_format/structured constraints, logit_bias, min_new_tokens/min_tokens, out-of-range top_k/top_p/min_p and constrained tool choice with structured `400` before streaming; CLI/decode rejects equivalently |
| CPU tree oracle | Implemented | `src/model.rs` (`tree_layout_logits`, `tree_verify_greedy`, `tree_verify_sampled_target`, `tree_commit_layout_rows`, `tree_verify_self_test`); final observed `tree_runtime` 6; earlier `model` 58 |
| CUDA tree attention + GDN tree/conv branching + tree KV gather/commit | Implemented (exact path replay + fused CUDA tree scan) | CUDA `attn_tree` ancestor-masked kernels, `GpuModel::verify_tree_*`, `TreeVerifyOutput`; fused parent-before-child CUDA tree kernels `conv_silu_tree` and `solospec_deltanet_tree` (`src/cuda/kernels.cu`, backend `conv_silu_tree`/`deltanet_tree`, `supports_fused_tree_scan`) replace the per-DFS-row dtod replay with one launch per layer over per-depth state slots, matching RustingStrata's exact FP32 accumulation/order (not SoloSpec BF16 rounding); bit-exact vs sequential per-path reference on a branched synthetic tree and tiny hybrid qwen35 greedy tree test; non-CUDA backends keep the exact per-row fallback. Pure-attention KV gather/commit; mHC/Hadamard/PLE/QSA/LoRA/host-KV exact per-path fallback; earlier GPU unit 5 / final `tree_runtime` 6. Tree verification topology is dynamic/not graph-captured; fused tree scan is implemented |
| Decode CLI / serve / bench stats | Implemented | `--spec-tree*` flags, `CpuRunner`/`GpuRunner::tree_spec_step`, structured serve `400` rejection, bench JSON tree + SoloSpec fields (`solo_draft_calls`, `solo_carry_hits`, `solo_scorer_us`/`solo_scorer_ms`), serve/finish log lines; final observed bin tree **9**, bin spec **28 pass / 1 ignored** (earlier 26) |
| KLSB exact tree guard (no lossy fallback; embedding hash required) | Implemented | `GpuModel::check_tree_klsb_guard` rejects Q4_0 without sidecar/exact coverage; `--spec-klsb-exact` requires an attached sidecar; see [KLSB.md](KLSB.md) |
| Optional one-pass packed lane / sparse draft attention | Queued (design notes; not claimed done) | Two-pass correctness path (now with fused compact top-K + graph-captured draft subgraph) is implemented; a fused 64-row packed base-verify+draft-lane forward and sparse draft attention are not wired. Design: keep draft rows in uncommitted tree rows, reuse `attn_tree`/KV-store with a combined mask (prefix + ancestor verify rows + all draft rows), mark draft LoRA factors by row range, and skip draft-row K/V writes for non-attended cells; requires a fused attention kernel and graph-safe scratch allocation |
| Vulkan/HIP reject or fallback | Implemented (explicit reject) | HIP/Vulkan report `supports_tree_verification=false` / `tree_verify_rows=0`; CLI fails closed with a clear message (CPU tree path available without `--gpu`) |
| Benchmarks: greedy identity, KLSB exact, sampled distribution, AR vs chain vs tree | Partial (ngram GPU tree measured; SoloSpec real-model not) | Synthetic CPU/GPU parity and distribution tests exist. Final real-model GPU TreeGraft n-gram (`--spec-tree -n 8 --temp 0`, RTX 4070 SUPER, Qwen4-35B-A3B Q4_0 + engram.v2.klsb, greedy): prompt 2.90 tok/s, gen **3.57 tok/s**, capacity 33 rows, output `" Paris. The capital of France is not"` matching greedy prefix, native/per-path fallback logged. Real-model SoloSpec draft lane, PLE-offload and tree-v4 benchmarks not measured |
| Training / offline value training | N/A | Inference-only repository scope |
| Porting SGLang/FlashInfer patch stacks | N/A | Replaced by native Rust/CUDA implementation |

## Survey summary: what SoloSpec is

`../SoloSpec` is a nested research and serving patch suite, not a standalone linkable library:

- **PyTorch/Triton research path** (`pytorch/`, training and LiteTree replay) plus Triton/LiteTree head kernels.
- **Large pinned serving patches** for SGLang, FlashInfer and vLLM under `serving/`, carrying engine-version-pinned
  code and model-specific integrations rather than a stable FFI surface.
- **Licensing/attribution**: NVIDIA-original SoloSpec source is MIT; upstream serving/framework terms and
  attributions are tracked in `../SoloSpec/THIRD-PARTY.txt` (MIT/Apache-style upstream notices). RustingStrata's
  native implementation is independent and does not copy SGLang or FlashInfer patches (also recorded in
  `src/solospec.rs` header).
- **Model-specific constraints**: released checkpoints/serving paths target specific models and GPU configurations
  (notably Qwen3.8-27B and GB200/NVFP4 serving paths), with fixed head dimensions/weights, LoRA adapter layouts and
  kernel assumptions. They cannot be linked into this single-GPU Rust binary as-is; the math, config/artifact
  validation and serving controls must be reimplemented natively.
- **Not linkable**: the research code is Python/Torch/Triton, serving integration is pinned patch stacks, and the
  adapter artifacts are safetensors/PEFT configs plus model-specific GGUF weights.

## Native Rust/CUDA port strategy

Port the contracts and algorithms, not the patch stacks:

1. **Fail-closed artifact loading** in Rust (safetensors/PEFT/GGUF metadata, optional pinned SHA-256 checks), with
   strict shape/dtype/layout validation before any model state is touched.
2. **Separate draft lane** — the SoloSpec LoRA adapter stays a runtime-only draft lane (`--spec-adapter`), never
   baked into target weights; verifier/backbone state is untouched, keeping greedy/sampled exactness provable.
3. **CPU reference first** — LiteTree head config/tensor validation, BF16 embedding checks, projection tables,
   CPU scorer/log-softmax, best-first tree builder with deterministic tie-break and FP64 path scores, verifier
   carry/soft-carry embeddings, and request-control eligibility validation.
4. **Tree integration** — convert SoloSpec trees/verification rows to/from the shared TreeGraft
   `DraftTree`/`VerificationPlan` layout ([SPECULATION.md](SPECULATION.md)) for one runtime path.
5. **Exactness first** — KLSB exact tree verification with no lossy fallback, embedding hash requirement enforced,
   CPU tree oracle, GPU tree attention/GDN branching/KV commit, and backend reject/fallback for Vulkan/HIP until
   implemented.
6. **Benchmark ladder** — greedy identity (bit-exact vs autoregressive), KLSB exact, sampled distribution checks,
   and AR vs chain vs tree throughput/latency.

## Implemented core (`src/solospec.rs`, `tests/solospec.rs`)

- **PEFT adapter loading**: parses `adapter_config.json` and safetensors adapter tensors with fail-closed validation
  (non-positive ranks/shapes, dtype bounds, malformed headers/data, missing/duplicate tensors, incompatible A/B
  pairs), maps GGUF module names/leaf names to LoRA roles, and verifies optional pinned SHA-256 hashes. Includes a
  minimal safetensors reader/decoder and SHA-256 implementation.
- **LiteTree head**: parses/validates head config (`depth`, `K`/`k`, `r`, `d_h`, `hid`, `m_h`, `drop`, `drop_h`,
  Qwen3.8 defaults and generic overrides), validates tensor names/shapes/dtypes, and rejects inconsistent configs.
- **BF16 embedding checks**: validates shape and dtype plus optional expected SHA-256 hash before use.
- **CPU LiteTree scorer**: builds unary/child/parent projection tables with documented BF16 autocast rounding
  boundaries, consumes aligned draft ids/log-probs and hidden states, computes the per-depth/per-slot log-softmax
  (`[depth, K + 1, K]` with root tail slot), and rejects malformed dimensions/non-finite inputs. Includes feature
  fixture and projection BF16-rounding boundary tests.
- **Best-first lattice tree builder**: expands up to `depth`/`K`/32-node budget using best-first search with
  deterministic tie-break, per-parent ordering, FP64 cumulative log-prob/path scores, and tail handling for exhausted
  paths; converts to the shared `DraftTree` shape.
- **Verifier carry**: `CarryRow`/`VerifierCarry` construct from top-k logits/ids, apply temperature softmax, mask
  mask-token probabilities, normalize, align rows, and shift after acceptance; soft-carry embeddings support f32 and
  BF16-rounded accumulation from BF16 bytes/f32 embeddings.
- **Request-control eligibility**: validates `RequestControlState` before streaming/accepting a request, rejecting
  unsupported constraints with structured field/reason codes: logit bias, min new/total tokens, penalties, DRY, regex,
  EBNF, JSON schema, structural tags, non-text response formats, constrained tool choice, invalid temperature, and
  unsupported top-k/min-p/top-p ranges while accepting the supported neutral cases.

Recorded core test results: **3** library tests in `src/solospec.rs` + **21** integration tests in `tests/solospec.rs`
pass (per implementation work). Run targets when re-verifying:

```
cargo test --lib solospec
cargo test --test solospec
```

## Remaining runtime plan

The tree/layout hooks, GPU-native two-pass SoloSpec runtime and shared tree runtime are implemented (see status
table and [SPECULATION.md](SPECULATION.md)). Remaining work:

- **Draft-lane feature coverage**: supported architectures are dense `qwen3`/`qwen3moe`/`qwen35`/`qwen35moe`/
  `qwen3next` without HC/mHC, Hadamard rotation, PLE/Engram, QSA indexer, attention sinks, SWA, M-RoPE, or
  routed-expert LoRA targets. Qwen4Exp-family (PLE/QSA/mHC/HC/Hadamard) fails closed with an explicit message in
  `Model::solospec_draft_support` and in the GPU tree-native gate; adding it requires multi-stream/PLE/QSA draft
  state and an mHC-aware scoring lane. Routed-expert LoRA adapters are rejected by `bind_draft_lora` (only dense
  attention/DeltaNet/MLP projections are supported).
- **Middle-drafter model hooks**: functional `SoloSpecMtpAdapter`/`SoloSpecDFlashAdapter`/`SoloSpecDSparkAdapter` +
  `SoloSpecMiddleAdapter` implement scored-candidate `DraftSource` tables, per-node registration
  (`insert_node_logits`/`insert_node_chain`) and `cpu_tree::build_ngram_tree_layout_with_middle` grafts them into
  the shared-tree loop after small expansion. `GpuModel::register_tree_mtp_candidates` is the live MTP head hook
  (runs existing `mtp_draft` at a tree-node prefix). Remaining limits: the live CLI still rejects combining
  `--spec-tree` with `--mtp/--mtp-model/--draft-model` (adapters/registration exist); maintaining MTP head
  pending/KV state across tree commits and capturing DFlash block proposals / DSpark Markov logits per node inside
  the GPU tree decode loop are queued. Host fusion helpers `insert_logits_with_bias`/`insert_chain` remain available.
- **`VerifierCarry` / request control**: already wired for committed paths, EOS/cap resets and structured `400`
  rejection; no remaining core work in this pass.
- **Optional one-pass packed lane / sparse draft attention**: designed but **not implemented** (design notes in the
  status table). The two-pass GPU-native draft + exact verifier path (compact device top-K + graph-captured draft
  subgraph) is the correctness baseline; the fused 64-row packed base-verify+draft-lane forward and sparse draft
  attention are not wired.
- **Qwen4Exp-family draft lane**: **not wired**. PLE/Engram/QSA/mHC/HC/Hadamard and sinks/SWA/M-RoPE/routed-expert
  LoRA draft-lane support remains gated fail-closed; Qwen4Exp uses the CPU reference path only where supported and
  fails closed on the draft lane. The direct pinned/UVA PLE gather kernel is implemented for Qwen4Exp PLE GPU
  offload (`PleOffload::gather_pinned_to_slot`, CUDA `ple_gather_rows`), with `copy_pinned_to_slot` wired for pinned
  decode staging; see [ENGRAM.md](ENGRAM.md).
- **Benchmarks**: synthetic GPU scorer/first draft parity, compact top-K parity, graph replay parity, fused tree
  scan bit-exactness and tiny tree-vs-AR greedy tests pass. Final real-model **GPU TreeGraft n-gram** (`--spec-tree
  -n 8 --temp 0`, RTX 4070 SUPER, `Qwen4-35B-A3B-Q4_0.gguf` + `Qwen4-35B-A3B-engram.v2.klsb`, greedy, native
  release `RUSTFLAGS="-C target-cpu=native"`): prompt 2.90 tok/s, gen **3.57 tok/s**, capacity 33 rows, output
  `" Paris. The capital of France is not"` matching the greedy prefix; native/per-path fallback was logged.
  Real-model **SoloSpec draft-lane**, **PLE-offload** and **tree-v4** benchmarks were not measured. The GPU scorer
  computes candidate projections on demand for only unique candidate tokens (no full vocab table upload); the draft
  forward + compact top-K graph is captured (`draft_scratch`, fixed metadata/eos/top-K buffers), while **tree
  verification topology remains dynamic/not graph-captured** so only its fixed draft computed subgraph is graphed.
- **Fused tree scan / backend limits**: fused CUDA tree conv/DeltaNet scan is implemented and wired (see Wave 3e);
  HIP runtime is unvalidated and Vulkan host-share is unavailable.

## Realized integration (Wave 3e performance/runtime pass)

- **Fused compact draft top-K/log-softmax**: `Backend::solospec_topk` / CUDA `solospec_topk_part` +
  `solospec_topk_finish` (`src/cuda/kernels.cu:3181-3270`, `src/cuda/mod.rs:3327`): per-row top-K selection over
  finite logits excluding mask/EOS with `f32::total_cmp` + ascending token tie order, full-vocabulary log-sum-exp
  and logprobs; host receives only `K` ids/logprobs + row LSE + hidden rows (`DraftCandidateRows`,
  `GpuModel::solospec_draft_forward_gpu_compact`, `SoloSpecRuntime::tree_layout_from_draft_candidates`). Main
  GPU SoloSpec tree step prefers the compact path when `k <= 32`, `eos <= 64`, and the backend supports it, with full
  logits fallback. LSE uses a deterministic device block reduction; candidate ids/tie order are exact vs CPU and
  logprob/LSE parity is tested within `1e-4` (`tests/solospec_runtime.rs`).
- **CUDA graph capture of stable draft subgraph**: `GpuModel::solospec_draft_run` records the draft forward + optional
  compact top-K as a graph keyed by width/gq/current slot/rope/LoRA factors/scratch/top-K geometry, with fixed
  metadata/eos/top-K scratch allocated outside capture (`draft_scratch`), host embedding/metadata uploads before
  launch, and `finish` resume outside capture. Graph replay is bit-identical to an uncaptured twin in
  `solospec_gpu_draft_forward_matches_cpu_reference_tiny_cuda`.
- **Fused CUDA tree conv/DeltaNet scan**: backend `conv_silu_tree`/`deltanet_tree` (`src/cuda/kernels.cu`,
  `GpuModel` tree forward when `supports_fused_tree_scan`) process all layout rows in parent-before-child DFS order
  in one launch per layer over per-depth state slots. Arithmetic/reduction order matches existing RustingStrata
  conv/DeltaNet kernels bit-for-bit; `tree_fused_conv_deltanet_scan_bit_exact_tiny_cuda` compares outputs and full
  depth-slot stacks against the sequential per-row reference on a branched synthetic tree, and the hybrid qwen35
  greedy tree test still matches sequential greedy/committed state.
- **Direct pinned/UVA PLE gather**: `PleOffload::gather_pinned_to_slot` / CUDA `ple_gather_rows` copies exact row bits
  from the mapped pinned slab using device byte offsets (`Model::ple_batch_gather`, `GpuModel::upload_decode_ple_gather`)
  on the side stream with fixed per-slot offset scratch; `copy_pinned_to_slot` is wired for pinned decode staging.
  Existing PLE parity/graph replay test now runs with the pinned cache enabled, checks the gather hook bytes and a
  warm gather plan, and remains bit-identical to legacy uploads.
- **Live middle-drafter registration/grafting**: `SoloSpecMiddleAdapter::{insert_node_logits,insert_node_chain}`,
  `cpu_tree::build_ngram_tree_layout_with_middle`, and `GpuModel::register_tree_mtp_candidates` (existing MTP head
  logits at a node prefix); synthetic per-node candidate tables graft into ngram tree while preserving small branches.
  The live CLI still rejects combining `--spec-tree` with `--mtp`/`--draft-model` (adapters/registration exist).
- **Tree verification graph status**: tree verification topology remains dynamic/not graph-captured; only the
  draft forward + compact top-K subgraph is captured. Fused CUDA tree conv/DeltaNet scan is implemented.
- **NVRTC truncated KLSB test fix**: `INFINITY` in `solospec_lt_none_qcf` was defined outside the truncated section;
  replaced with `__int_as_float(0x7f800000)` in `src/cuda/kernels.cu`; final `cargo test --lib klsb` 55 pass / 3
  ignored.

## Realized integration (Wave 3d SoloSpec runtime)

- Non-baked draft-lane LoRA (`DraftLora`, `bind_draft_lora`, CPU `draft_block_forward`), CPU reference delta
  (`ops::lora_delta_apply`) and CUDA `solospec_lora_a`/`solospec_lora_b` (`Backend::lora_delta`); verifier bit-identical
  with or without the adapter.
- GPU-native draft forward (`GpuModel::solospec_draft_forward_gpu`, `DraftLoraGpu`): root + mask/soft-carry draft
  rows run on the verifier device using the tree attention path with all-row masks (block-bidirectional draft
  attention + causal prefix), cloned conv/DeltaNet scratch stacks (committed recurrent/KV/PLE state untouched),
  draft-only LoRA deltas via CUDA kernels, last-layer pre-output-norm hidden capture and logits; `GpuSoloState`
  skips the CPU shadow prefix when GPU-native, and `STRATA_SOLOSPEC_CPU_DRAFT=1` forces the CPU reference lane.
- GPU-native LiteTree scorer (`GpuLiteTreeScorer`, backend seam `litetree_project`/`litetree_score`, CUDA kernels
  `solospec_lt_*`): exact BF16 embedding row decoding from the validated KLSB/BF16 source, BF16 autocast projection
  rounding, f32 LayerNorm/MLP/bilinear similarity and per-slot log-softmax; CPU fallback remains the reference.
- `SoloSpecRuntime::load`: exact BF16 embedding materialization (`Model::solospec_embedding`, KLSB exact reconstruction
  when attached, lossy F32/Q4 without sidecar rejected), head embedding shape/hash validation, head-driven depth/K,
  CPU LiteTree scorer (`LiteTreeScorer`), clamped best-first tree layout in CPU/GPU runners.
- `SoloSpecCarryState`: verifier top-k carry alignment/soft Bf16 embeddings, reset on EOS/cap/reset/rollback/image.
- Request-control structured `400` in serve and fail-closed checks in decode; bench JSON/serve/finish stats.
- Functional middle-drafter adapters (`SoloSpecCandidateTable`, `SoloSpecMtpAdapter`, `SoloSpecDFlashAdapter`,
  `SoloSpecDSparkAdapter`, `SoloSpecMiddleAdapter`) for TreeGraft `step_graft` with scored candidates, mask/EOS
  exclusion, deterministic dedup/tie-break and chain insertion for DFlash proposals.
- Tests: `tests/solospec_runtime.rs` **11** tests cover CUDA LoRA parity, GPU LiteTree scorer vs CPU + tree topology,
  GPU-native draft forward vs CPU reference (attention + hybrid DeltaNet/qwen35, LoRA deltas, soft-carry masks,
  state/KV untouched, verifier bits unchanged), fused top-K/log-softmax parity, compact draft + graph replay parity,
  per-node middle-drafter grafting, two-pass GPU-native tree greedy vs AR, CLI GPU-native/CPU-fallback parity and
  fail-closed, and MTP/DFlash/DSpark adapter grafting. Final merged-tree observed filtered suites: lib `klsb` 55
  pass / 3 ignored, `cpu_moe` 19/2 ignored, `expert_cache` 15, `spec_tree` 25, lib `solospec` 9, `--test backend`
  20/1 ignored, `tree_runtime` 6, `solospec_runtime` 11, `tests/solospec` 21, bin `tree` 9, bin `spec` 28/1
  ignored, `weights` 17, `cargo check --lib --bin rustingstrata` clean. Earlier Wave 3d/3e pass also recorded
  `model` 69 passed / 2 ignored, `ops` 17, GPU tree 5; full model test run may be added separately. NVRTC truncated
  KLSB test fix: `INFINITY` in `solospec_lt_none_qcf` replaced with `__int_as_float(0x7f800000)`.

## Realized integration (Wave 3b tree runtime)

- `SoloSpecTree` conversion to shared `DraftTree`/`VerificationPlan`/`TreeVerificationLayout` and
  `SoloSpecTreeDraftSource`/`SoloSpecAdapterStub` (`src/solospec.rs`).
- CPU tree oracle and runtime (`src/model.rs`, `src/cpu_tree.rs`); GPU tree verification runtime with CUDA
  `attn_tree` kernels, `TreeVerifyOutput`, exact per-path fallback and Delta/conv branch-state handling
  (`src/gpu_model.rs`, `src/cuda/kernels.cu`), KLSB exact guard, and HIP/Vulkan explicit reject.
- CLI/serve/bench flags and stats (`src/main.rs`); reported tests include `solospec` 3, `spec_tree` 25, `ops` 12,
  `tree_runtime` 6, GPU unit 5, `cpu_tree` 6, bin tree 9, bin spec 26, `model` 58.

## N/A

- Training and offline value training (repository is single-GPU inference-only; SoloSpec training scripts are not
  ported).
- Porting SGLang/FlashInfer/vLLM patch stacks or depending on their pinned runtimes.

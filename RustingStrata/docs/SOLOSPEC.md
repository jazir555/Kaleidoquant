# SoloSpec integration

Status of the SoloSpec workstream (NVIDIA SoloSpec, `../SoloSpec`) as of **2026-12-16**.
Documentation-only sync: statuses reflect the completed implementation work and present tree; this pass did not
re-run tests or modify source. Master tracker: [IMPLEMENTATION.md](IMPLEMENTATION.md).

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
| Core tests | Recorded passing | `src/solospec.rs` lib tests **3** + `tests/solospec.rs` integration tests **21** (recorded by implementation work; not re-run in docs pass); Wave 3b `spec_tree` 25 / `ops` 12 / tree runtime suites reported separately |
| Draft-lane LoRA via separate `--spec-adapter` (never baked; verifier untouched) | In progress (validated, fail-closed) | `--spec-adapter`/`--spec-head` validate artifacts through the core loaders then fail closed (`src/cpu_tree.rs::validate_solospec_draft_lane`); draft-lane LoRA/GPU scorer/head-driven k/carry not wired |
| GGUF weight binding and GPU scorer path | Queued | Head-driven k/carry and GPU scorer path still queued |
| `spec_tree` `DraftSource` / verification integration | Implemented (layout/DraftSource hooks); runtime scorer pending | `SoloSpecTree::to_draft_tree`/`to_layout`/`to_plan`, `SoloSpecTreeDraftSource`, `SoloSpecAdapterStub`; shared tree runtime in [SPECULATION.md](SPECULATION.md) |
| `VerifierCarry` / serving loop integration | Pending / Queued | Core carry/soft-carry helpers exist; runtime serving integration pending |
| Request validation before streaming | In progress | Tree/request eligibility wired before decode and serve returns structured `400` for ineligible tree requests; SoloSpec-specific `check_solospec_request` serving wiring still queued |
| CPU tree oracle | Implemented | `src/model.rs` (`tree_layout_logits`, `tree_verify_greedy`, `tree_verify_sampled_target`, `tree_commit_layout_rows`, `tree_verify_self_test`); reported `tree_runtime` 6, `model` 58 |
| CUDA tree attention + GDN tree/conv branching + tree KV gather/commit | Implemented (exact path replay; fused scan future) | CUDA `attn_tree` ancestor-masked kernels, `GpuModel::verify_tree_*`, `TreeVerifyOutput`; Delta/conv DFS branch-state exact FP32 kernels/path-replay commit, pure-attention KV gather/commit; mHC/Hadamard/PLE/QSA/LoRA/host-KV exact per-path fallback; reported GPU unit 5 / `tree_runtime` 6 |
| Decode CLI / serve / bench stats | Implemented | `--spec-tree*` flags, `CpuRunner`/`GpuRunner::tree_spec_step`, structured serve `400` rejection, bench JSON tree fields (`src/main.rs`); reported bin tree 9 / bin spec 26 |
| KLSB exact tree guard (no lossy fallback; embedding hash required) | Implemented | `GpuModel::check_tree_klsb_guard` rejects Q4_0 without sidecar/exact coverage; `--spec-klsb-exact` requires an attached sidecar; see [KLSB.md](KLSB.md) |
| Optional one-pass packed lane / sparse draft attention | Queued | Optional optimization; not wired |
| Vulkan/HIP reject or fallback | Implemented (explicit reject) | HIP/Vulkan report `supports_tree_verification=false` / `tree_verify_rows=0`; CLI fails closed with a clear message (CPU tree path available without `--gpu`) |
| Benchmarks: greedy identity, KLSB exact, sampled distribution, AR vs chain vs tree | Queued / Partial | Synthetic CPU/GPU parity and distribution tests exist; real-model benchmark ladder pending |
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

The tree/layout hooks and shared tree runtime are implemented (see status table and
[SPECULATION.md](SPECULATION.md)). Remaining runtime work:

- **Draft-lane LoRA**: `--spec-adapter`/`--spec-head` currently validate artifacts via the core loaders then fail
  closed; the draft-lane LoRA/GPU scorer and head-driven `k`/carry are not wired yet. The adapter must stay a
  runtime-only draft lane (never baked into base weights); verifier weights/state remain untouched.
- **GGUF weight binding + GPU scorer path**: bind LiteTree head/embedding/projection weights to model tensors and
  port the CPU scorer contract to CUDA for GPU decoding; head-driven `k`/carry integration.
- **`VerifierCarry` / serving loop**: integrate carry rows/soft-carry embeddings and accepted-prefix shifting into
  the decode and server loops.
- **SoloSpec request-control serving wiring**: tree request eligibility is checked before decode and served
  requests are rejected with structured `400`; the SoloSpec-specific request-control check still needs serving wiring.
- **MTP/DFlash/DSpark adapters**: currently fail-closed `SoloSpecAdapterStub` stubs; existing runtime MTP/DFlash
  paths use linear loops.
- **Optional one-pass packed lane / sparse draft attention**: evaluate only after two-pass exactness and runtime
  integration are proven.
- **Benchmarks**: greedy identity (tree greedy output identical to autoregressive greedy), KLSB exact verification,
  sampled distribution checks, and AR vs linear chain vs tree latency/throughput on supported checkpoints.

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

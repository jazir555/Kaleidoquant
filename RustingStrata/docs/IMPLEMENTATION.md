# Implementation tracker

Master status for the Q4/KLSB, TreeGraft, Engram/PLE and SoloSpec workstreams as of **2026-12-17**.
This is the final documentation sync of the completed source work: documentation-only edits, no source changes and no
commit. Final real-model measurements, final merged-tree test observations and remaining gaps are recorded below and
in [KLSB.md](KLSB.md), [BENCHMARKS.md](BENCHMARKS.md), [SPECULATION.md](SPECULATION.md), [ENGRAM.md](ENGRAM.md),
[SOLOSPEC.md](SOLOSPEC.md) and [USAGE.md](USAGE.md). Older implementation-pass counts are identified as such; the
final observations were recorded during integration verification and were not re-run by this docs pass.

Status legend:

- **Implemented** — code exists and is wired where stated. Tests may exist; see the test column/note. Recorded test
  results are quoted only for the work that produced them.
- **In progress** — partially present or actively changing in the working tree.
- **Queued** — planned/not yet implemented.
- **N/A** — out of scope for this repository (single-GPU inference, no training stack).

Related docs: [KLSB.md](KLSB.md), [KLSB_FORMAT.md](KLSB_FORMAT.md), [USAGE.md](USAGE.md),
[BENCHMARKS.md](BENCHMARKS.md), [SPECULATION.md](SPECULATION.md), [ENGRAM.md](ENGRAM.md),
[SOLOSPEC.md](SOLOSPEC.md).

Final-tree caveat: the working tree contains uncommitted source and doc edits plus untracked files (including
`src/spec_tree.rs`, `src/solospec.rs`, `src/deepseek/engram.rs`, `src/deepseek/engram_mphf.rs`, `src/cpu_tree.rs`,
`tests/solospec.rs`, `tests/tree_runtime.rs`, `tests/solospec_runtime.rs`, `tests/engram_deepseek.rs`,
`tests/engram_hy4.rs`); do not assume it equals `f776986` (`WIPcommit`), which still needs an audit/split. Nothing
was committed or changed in source by this documentation pass. Final merged-tree verification observed: lib `klsb`
**55 pass / 3 ignored**, `cpu_moe` **19 pass / 2 ignored**, `expert_cache` **15**, `spec_tree` **25**, `solospec`
**9**, `--test backend` **20 pass / 1 ignored** (CUDA + Vulkan incl. `spirv_is_fresh`), `tree_runtime` **6**,
`solospec_runtime` **11**, `tests/solospec` **21**, bin `tree` **9**, bin `spec` **28 pass / 1 ignored**, `weights`
**17**, and `cargo check --lib --bin rustingstrata` clean. A full model test run may be added separately. The
pre-existing full bin suite has an unrelated environment-specific
`answers_become_the_arguments_of_the_command` failure because `C:\no\such` exists on this machine. Limitations
remain: HIP runtime unvalidated (no ROCm device), Vulkan host-share unavailable; real-model SoloSpec/PLE-offload/
tree-v4 benchmarks were not measured.

## Status table

| Workstream | Status | Landed evidence | Remaining / notes |
|---|---|---|---|
| CPU exact KLSB fallback: sidecar record/index prefetch ranges, Windows background prefetch, fused on-pool work-claim dispatch | Implemented | `src/klsb/experts.rs` (`expert_sidecar_ranges`, `prefetch_records`, `fill_missing`), `src/cpu_worker.rs:130-269`, `src/cpu_moe.rs:4762-5200`, `src/weights.rs:524-579` | Final measurements exercise CPU exact fallback (83.0-84.2% of GPU exact generate time; CPU-only n16 1.07 tok/s); stress runs not separately reported |
| CPU exact BF16 cache (Wave 2a): profile-aware default budget/preload, pinning, conservative budget, deferred admission, direct u16 cached reconstruct, Windows P-core affinity, cache stats | Implemented (Wave 2a, done) | `src/klsb/experts.rs` (`CacheStats`, `Cache`, `preload_from_profile`, `new_pinned`, probation/deferred admission, bypass paths, direct `u16` cached reconstruct), `src/main.rs:51-116,1155-1185,1292,1372,1652-1719`, `src/model.rs:120-197`, `src/cpu_worker.rs` Windows P-core affinity | Final merged-tree tests: `cpu_moe` 19 pass / 2 ignored, `expert_cache` 15, `weights` 17; earlier implementation pass recorded 7 experts / 42 model / 10 cpu_worker. Final real-model profile: GPU exact runs put CPU expert work at 83.0-84.2% of generate time; CPU exact `--no-spec` n16 1.07 tok/s (cold-ish sample) |
| CPU exact profiler (`STRATA_KLSB_PROF=1`) | Implemented | `src/model.rs:18-197`, `src/main.rs:798-811` | Cache hit/miss/eviction/preload/fill/bypass/resident/pinned stats wired via `klsb_cache_stats`; tests present |
| CLI/runtime defaults: chunk 64, auto ngram-mod, `--no-spec`, thread topology | Implemented | `src/main.rs:57-112,1185-1244,1652-1719`, `src/ngram.rs` | Documented in [KLSB.md](KLSB.md), [BENCHMARKS.md](BENCHMARKS.md) and [USAGE.md](USAGE.md). Final measurement: default auto `ngram-mod` corresponds to the q12h-derived default and was slower than `--no-spec` on a novel prompt (2.90 vs 3.38 tok/s GPU exact); recommend `--no-spec`/tuning for novel prompts; tests present |
| GPU exact BF16 decode kernels, expert BF16 slots, paired kernels, grouped prefill | Implemented (Wave 2a/2b; final measured) | `src/cuda/kernels.cu:8985-9690`, `src/cuda/mod.rs:1395-1460,2118-2290`, `src/expert_cache.rs:120-270,450-760`, `src/gpu_model/prefill.rs:91-170,870-1690` | Final real-model GPU exact KLSB: `--no-spec` **3.38 tok/s** generate (prompt 2.64 tok/s; 880 experts/5280 MB decoded BF16, hit 59.2%, CPU experts 83.0%); default auto ngram **2.90 tok/s** (hit 56.9%, CPU experts 84.2%); lossy Q4 baseline **34.05 tok/s** (exact-vs-lossy ~10x); long prompt **1.75 tok/s** prompt (+28%) / 2.94 gen, upload 10.58 GB. Final tests: `backend` 20/1 ignored, `klsb` 55/3 ignored, `expert_cache` 15. HIP runtime unvalidated; Vulkan host-share unavailable; GPU v4 completed |
| GPU exact Wave 2b follow-up (decoded BF16 slots default, dense BF16 kernels, paired gemvq2/gemvq2_silu, verify reuse, swiglu2/down+combine, upload-validation cache, CPU-exact miss split, host-share staging, adaptive thresholds, slot logs) | Implemented (Wave 2b GPU follow-up; final smoke fixes applied) | `src/cuda/kernels.cu` (`klsb_bf16`, `klsb_bf16_pair`, `klsb_bf16_moe_gemv_multi`, `swiglu2`, `klsb_bf16_down_combine`, `klsb_moe_gemv_host`), `src/cuda/mod.rs:2130-2290,2510-3016`; `src/expert_cache.rs:120-270,486-499,611-767`; `src/gpu_model/host_share.rs`; `src/gpu_model/prefill.rs:44-80,384-401,900-960,1340-1690`; `src/gpu_model.rs:1989-2025,5595-5780`; `src/backend.rs:8-60` | Final integration fixes: `moe_down_combine_klsb_mode` now receives `GgmlType::BF16` when decoded slots are active (was `Q4_0`, causing illegal address via `klsb_moe_gemv` with `rec/index=0`) plus stream sync after decoded `klsb_unpack_into`; `klsb_bf16_moe_gemv_multi` chunk scan uses `continue` on `m == 0` so positions beyond the first chunk are not skipped. Earlier pass tests `klsb` 46/3, `expert_cache` 13, `prefill` 13, `backend` 17/1, `gpu_model` 23, `host_share` 3; final observed `klsb` 55/3 ignored, `expert_cache` 15, `backend` 20/1 ignored. Final real-model measurements recorded in [KLSB.md](KLSB.md)/[BENCHMARKS.md](BENCHMARKS.md); HIP runtime unvalidated; Vulkan host-share unavailable |
| KLSB v4 core (q==0-aware compact records, bitmap mode, compact lo, exceptions, mixed u32/u64 index, BF16 decode, mmap accounting; Wave 2c q12h/host-helper/compact-pool follow-up) | Implemented (Wave 2c follow-up landed) | `src/klsb.rs` (v4 codec/decoders, `validated_block_range*`, plain fast path + subnormal-safe fallback, AVX-512 v4 dot, `compact_pool`); `src/bin/klsb_tool.rs:41-50,463-535,645-835,901-1128,1762-1950`; `src/weights.rs:558-616` | Core and Wave 2c CPU follow-up done: tool build/convert default v4 (`--v2` legacy, `--compact-pool` flag bit1), mixed u32/u64 index, q12h parity (branchless one-hot `vpblendvb` escape patch, 32-block prefetch over Q4/record/index, plain fast path with subnormal-safe fallback, AVX-512 v4 dot), GPU-ready host helpers (`validated_block_range*`, spans/record geometry, rebased u32/u64 index). Compact pool measured real slice: pool -24.0%, q0 records -7.4%, sidecar 145,768 B vs raw v4 157,216 B vs v2 181,832 B; tool/Python/C byte parity/verify 0 mismatches. Earlier Wave 2c-GPU-v4 pass recorded `klsb` 54 pass / 3 ignored (60/3 in the earlier CPU follow-up); final merged-tree `klsb` **55 pass / 3 ignored**, `expert_cache` **15**, `weights` **17** |
| Wave 2c-GPU-v4: CUDA/HIP/Vulkan v4 q0/bitmap/raw+compact-pool + u32/u64 index | Completed | `src/cuda/kernels.cu`, `src/cuda/mod.rs`, `src/hip/mod.rs`, `src/vulkan/mod.rs`, `src/vulkan/shaders/klsb*.comp` (+ regenerated `.spv`), `src/backend.rs` (`klsb_kernel_flags`), `src/expert_cache.rs` (`validated_block_range_with(Some(q4))`, q4 aux buffer), `src/gpu_model/host_share.rs`, `src/gpu_model/prefill.rs` | Kernels updated across unpack/matvec/MoE/gemv_rows/dequant/grouped prefill/host-share; Vulkan GLSL/shared shader/push constants + pinned-glslc SPIR-V; host upload validation sentinel index/native index widths; dense unaligned Q4 aux. Earlier tests: `backend` 20 pass / 1 ignored (CUDA + Vulkan incl. `spirv_is_fresh`), `klsb` 54 / 3 ignored, `expert_cache` 14, `prefill` 14; final merged-tree observed `backend` 20 pass / 1 ignored, `klsb` 55 pass / 3 ignored, `expert_cache` 15. Limitations: HIP runtime unvalidated (no ROCm device), Vulkan host-share unavailable, lavapipe ICD not present; `STRATA_MAP_EXPERTS` still needs a sidecar-mapping registration API |
| q12h-derived CPU hot-loop parity, verify tuning, ceilings | Implemented (CPU hot-loop parity + Wave 2c host helpers; final measured) | Branchless one-hot `vpblendvb` escape patch, 32-block prefetch over Q4/record/index, plain fast path with subnormal-safe fallback, AVX-512 v4 dot (`src/klsb.rs`); paired paths (`src/cpu_moe.rs:4698`, `src/cuda/kernels.cu:9150-9205`); host helpers (`validated_block_range*`) | CPU q12h parity, compact-pool follow-up and GPU v4 completed. Final CPU exact `--no-spec` n16 1.07 tok/s; default auto ngram-mod corresponds to the q12h-derived default and was slower than `--no-spec` on the novel prompt (2.90 vs 3.38 tok/s GPU exact). Cold-cache tiling and full ceiling comparison still not separately measured |
| Weights `DirectRows::read_many` / batch PLE reads | Implemented (host side) | `src/weights.rs:898-1190,1946-2074` (`ReadRange`, `read_many`, `read_many_contig`, scratch reuse, EOF/shape validation); `src/model.rs:2289-2449` PLE direct batch read wiring | Helpers and PLE host batch-read path are wired; `weights` final observed 17 tests; see [ENGRAM.md](ENGRAM.md) |
| TreeGraft core (`src/spec_tree.rs`, `src/ops.rs`) | Implemented | Draft tree, expansion, grafting, budgeted verification plan, greedy/sampled verify, root-aware `TreeVerificationLayout`, target-sampling-match/eligibility helpers, `OnlineScheduler`; ngram adapter; CPU/SoloSpec layout hooks; reported tests spec_tree 25, ops 12, solospec 3 (plus ngram suite) | [SPECULATION.md](SPECULATION.md) |
| TreeGraft runtime (GPU Wave 3b + CPU/CLI + Wave 3e) | Implemented (GPU tree runtime + CPU/CLI tree runtime; fused tree scan implemented) | CUDA `attn_tree` ancestor-masked kernels, `STRATA_TREE_ROWS` default 33 (chain `TMAX` 17), `GpuModel::verify_tree_greedy`/`verify_tree_sampled_target`, `TreeVerifyOutput` contract, native attention + exact per-path fallback, fused CUDA tree conv/DeltaNet scan (`conv_silu_tree`/`solospec_deltanet_tree`) plus exact FP32 per-path fallback, pure-attention KV gather commit, KLSB exact guard, `SoloSpecTree` layout/DraftSource hooks, functional middle-drafter adapters/per-node graft hook, HIP/Vulkan explicit reject; CPU `src/cpu_tree.rs` config/EOS-filtered layout/stats/eligibility/scheduler, `model.rs` CPU tree oracle/commit/self-test, `main.rs` tree flags, `CpuRunner`/`GpuRunner::tree_spec_step`, serve 400 rejection, bench JSON tree fields. Final observed tests: `tree_runtime` 6, `spec_tree` 25, `solospec_runtime` 11, `solospec` 9, bin tree 9, bin spec 28/1 ignored, `--test backend` 20/1 ignored; earlier GPU unit 5, `cpu_tree` 6, `model` 58 recorded in Wave 3b. Final real-model GPU TreeGraft n-gram (`--spec-tree -n 8 --temp 0`): prompt 2.90 tok/s, gen **3.57 tok/s**, capacity 33 rows, output matches greedy prefix. `cargo test --lib klsb` 55/3 ignored; `cpu_moe` 19/2 ignored; `expert_cache` 15; `weights` 17; `check` clean | Remaining: live CLI middle-drafter combination of `--spec-tree` with `--mtp`/`--draft-model` still rejected (adapters/registration exist); tree verification topology dynamic/not graph-captured (draft forward+topK captured); Qwen4Exp-family SoloSpec draft lane not wired; one-pass packed 64-row lane/sparse draft attention designed not implemented; HIP runtime unvalidated; Vulkan host-share unavailable; real-model SoloSpec/PLE-offload/tree-v4 benchmarks not measured |
| Engram/PLE Wave 3a/3c core: shared helpers, tokenizer compression, DeepSeek host-only fix, diagnostics, MPHF | Implemented (Wave 3a/3c core) | `src/tokenizer.rs:62-166,300-332`, `src/deepseek/engram.rs`, `src/deepseek/engram_mphf.rs`, `src/deepseek/forward.rs`, `src/hy4/forward.rs`, `tests/engram_deepseek.rs`, `tests/engram_hy4.rs` | Reported tests: tokenizer 5 / deepseek 35 / hy4 2 / engram_deepseek 1 / deepseek_synthetic 1 / hy4_forward 2 (not re-run here). Default colliding multi-head hash preserved; [ENGRAM.md](ENGRAM.md) |
| Engram-Nine experimental MPHF hot tier | Implemented, experimental/off by default | `src/deepseek/engram_mphf.rs`, opt-in `STRATA_ENGRAM_MPHF`; 7 unit tests present | Findings: no consistent validation-loss benefit, ~11-12% throughput cost |
| Qwen4Exp PLE host integration | Implemented | `src/model.rs` PLE row cache (`ple_cache`, `STRATA_PLE_CACHE_MB`, `STRATA_PLE_PREFETCH`), token compression map, diagnostics, MPHF flag validation and shared-helper wiring; direct-batch PLE reads via `DirectRows::read_rows_with_scratch` | Host integration and exact row cache/prefetch/diagnostics are wired; weights `read_many`/batch PLE reads host side implemented; real-model PLE-offload/pinned benchmark not measured |
| Wave 3a-gpu/3e PLE offload (pinned host cache, GPU input slots, prewarm/prefetch, KLSB row cache, direct pinned/UVA gather) | Implemented (Wave 3a-gpu + Wave 3e gather) | `src/backend.rs` (`PinnedHost`, `PleOffload`, `PLE_OFFLOAD_SLOTS`, `gather_pinned_to_slot`, `copy_pinned_to_slot`, `Backend::ple_offload`); `src/cuda/mod.rs` (`PleOffloadCuda`: `cuMemHostAlloc` `DEVICEMAP\|PORTABLE`, side stream/events/fencing/cleanup); `src/cuda/kernels.cu` (`ple_gather_rows`); `src/gpu_model.rs` (`PleGpu` fixed decode slots, parity-keyed graphs, fixed double prefill slots with overlapped copy/waits, `upload_decode_ple_gather`, candidate/tree prefetch wired into MTP/DFlash/external/ngram/hybrid/TreeGraft, `STRATA_PLE_GPU_OFFLOAD=0` legacy fallback); `src/model.rs` (`model::ple_pin` bounded LRU pinned exact f32 bits + migration/stats, KLSB v2/v4 exact row cache via `reconstruct_row_f32`, `ple_batch_gather`, prewarm profile text `row_id [count]`); `src/main.rs` (`--ple-pin-mb`, `--ple-prewarm`, `--ple-prefetch`, env `STRATA_PLE_PIN_MB`/`STRATA_PLE_PREWARM`/`STRATA_PLE_STATS`) | Direct pinned/UVA row gather now wired for decode/verify fixed slots (up to 8192 rows/call) with exact row bits, side-stream event ordering and fixed per-slot offset scratch; `copy_pinned_to_slot` uses pinned decode staging. Prefill chunks still use host value staging on the side stream. Earlier tests: `model` 62/2 ignored, `prefill` 14, CUDA `ple_offload_cuda_pinned_and_slot_event_ordering`, `kernel_names` 606/582, CLI parse 1; final observed `--test backend` 20/1 ignored, `check` clean. Pinned budget defaults to 0 (off), HIP/Vulkan use the legacy path, real Qwen4 PLE-offload/pinned benchmark not measured; [ENGRAM.md](ENGRAM.md) |
| SoloSpec integration | Implemented (native core + Wave 3d/3e two-pass GPU-native runtime; explicit design gaps remain) | `src/solospec.rs`, `tests/solospec.rs`, `tests/solospec_runtime.rs`, `src/cpu_tree.rs` (`validate_solospec_draft_lane`, `build_ngram_tree_layout_with_middle`), `src/spec_tree.rs`, `src/gpu_model.rs` (`solospec_draft_forward_gpu`/`_compact`, `solospec_draft_run`, `GpuLiteTreeScorer`, `register_tree_mtp_candidates`), `src/cuda/kernels.cu` (`solospec_topk_*`, `solospec_lt_*`, `solospec_lora_*`, `conv_silu_tree`, `solospec_deltanet_tree`); final observed tests: lib `solospec` 9, `tests/solospec` 21, `solospec_runtime` 11, `spec_tree` 25, `tree_runtime` 6, bin tree 9, bin spec 28/1 ignored, `check` clean | Non-baked draft-lane LoRA, GPU-native draft forward + fused compact top-K/log-softmax + graph-captured draft subgraph, device LiteTree scorer with CPU fallback, `VerifierCarry`, request-control rejection, functional MTP/DFlash/DSpark/middle adapters and per-node registration/graft hook are wired; NVRTC truncated KLSB test `INFINITY` fixed to `__int_as_float(0x7f800000)` in `solospec_lt_none_qcf` (`klsb` 55/3 ignored). Not wired: Qwen4Exp-family draft lane (PLE/QSA/mHC/HC/Hadamard/sinks/SWA/M-RoPE/routed-expert LoRA), one-pass packed 64-row lane and sparse draft attention (designed only), live CLI combination of `--spec-tree` with `--mtp`/`--draft-model` remains rejected (adapters/registration exist), tree verification topology dynamic/not graph-captured (draft forward+topK captured), HIP runtime unvalidated, Vulkan host-share unavailable, real-model SoloSpec/PLE-offload/tree-v4 benchmarks not measured; [SOLOSPEC.md](SOLOSPEC.md) |
| Verification and real-model benchmarks | Final sync recorded (labeled conditions; gaps remain) | Final real-model measurements in [KLSB.md](KLSB.md) and [BENCHMARKS.md](BENCHMARKS.md): GPU exact KLSB 3.38 tok/s (`--no-spec`) / 2.90 default auto ngram; lossy Q4 34.05 tok/s; CPU exact n16 1.07 tok/s; long-prompt GPU exact prefill 1.75 tok/s; GPU TreeGraft ngram gen 3.57 tok/s. Final merged-tree test observations in the caveat above and [SPECULATION.md](SPECULATION.md)/[SOLOSPEC.md](SOLOSPEC.md)/[ENGRAM.md](ENGRAM.md). Final smoke fixes: BF16 slot type/stream sync, multi-chunk scan `continue`, NVRTC `INFINITY` replacement | Explicit gaps: real-model SoloSpec draft lane, PLE-offload/pinned and tree-v4 benchmarks not measured; full model test run may be added separately; pre-existing full bin suite `answers_become_the_arguments_of_the_command` fails on this machine because `C:\no\such` exists; HIP runtime unvalidated; Vulkan host-share unavailable; paired probe matrix entries not all run. All docs updated in this final docs-only pass; no source changes or commit |

## 1. KLSB / Q4 exact performance

### 1.1 CPU exact fallback

The CPU exact path is selected when a sidecar entry matches a tensor and no exact GPU kernel can run it. Sidecar
blocks are decoded to exact BF16 values and dotted in the reference order described in [KLSB.md](KLSB.md) and
[KLSB_FORMAT.md](KLSB_FORMAT.md).

- **Sidecar record/index async prefetch ranges** — **Implemented**.
  - `KlsbSlice::expert_sidecar_ranges` computes the record and index byte ranges an expert matrix will validate/read,
    including the neighbouring record/index entries required by framing checks (`src/klsb/experts.rs:324-370`).
  - `CpuWorker` adds those ranges for missed experts; cached BF16 matrices skip the Q4 range to avoid competing with
    genuine misses (`src/cpu_worker.rs:199-224`).
  - Non-Windows uses `weights::will_need` (`madvise(MADV_WILLNEED)` or Windows `PrefetchVirtualMemory` wrapper,
    `src/weights.rs:524-548`).
- **Windows prefetch off the worker thread** — **Implemented**.
  - On Windows, `PrefetchVirtualMemory` stalls the calling thread even for resident pages. Expert record prefetch is
    queued to a shared background `weights::Prefetch` thread instead of calling it on the expert worker
    (`src/klsb/experts.rs:585-600`). This also avoids the measured 25-30% MTP 2/3 regression noted in
    `src/cpu_worker.rs:216-220`.
- **Fused single on-pool work-claim CPU dispatch** — **Implemented**.
  - `klsb_expert_batch_impl` claims gate/up row tasks from one atomic cursor, performs inline SwiGLU once a group's
    gate+up tasks complete, then claims down chunks from a per-group counter and scatters into token-major outputs
    (`src/cpu_moe.rs:4762-5085`; `claim_down` at `src/cpu_moe.rs:5168`, `on_pool` at `5200`).
  - Gate/up/down phases skip the second weight read for multi-token batches by reusing decoded rows across tokens in
    the group (`exact_dot_row_multi_bf16...` helpers).
  - Exactness invariant: identical reference-order dot, BF16-rounded activations, per-matrix scale applied once; the
    fused dispatch must match `expert_outputs_klsb` bit-for-bit. Tests present in `src/cpu_moe.rs:7359,7453`.
  - `--no-fused` forces the two-pass path (`src/main.rs` flag; see [USAGE.md](USAGE.md)).
- **Direct BF16 / tile reconstruction / cached u16 reconstruct** — **Implemented (Wave 2a core)**.
  - Direct BF16 reconstruction exists: `reconstruct_bf16_bits`, `reconstruct_bf16_into` fill `u16` BF16 bits without
    an intermediate f32 row (`src/klsb.rs:2250-2303`); AVX2 paths for v2/v4 at `src/klsb.rs:2762-3045`.
  - Cached reconstruct paths (`reconstruct_bf16_cached_avx2_v2/v4`, scalar fallbacks) reconstruct directly into
    `u16` buffers from cached validated blocks (`src/klsb.rs:2267-2300,2305-2360,2738-3045`), used by the Wave 2a
    CPU expert cache (`src/klsb/experts.rs`).
  - v4 AVX2 decode uses compact-lo `lo_idx` expansion and branchless `pshufb` escape gather
    (`src/klsb.rs:162-340`, `707-760`).
  - Wave 2c q12h CPU hot-loop parity landed: branchless one-hot `vpblendvb` escape patch, 32-block prefetch over
    Q4/record/index, plain fast path with subnormal-safe fallback, AVX-512 v4 dot, and GPU-ready host helpers; see
    §1.4/§1.5. Cold cache-bypass row tiling/ceiling comparison remains pending.
- **CPU BF16 cache (Wave 2a)** — **Implemented (Wave 2a, done; final real-model profile measured)**.
  - On-demand cache of exact BF16 expert matrices keyed by `(q4 ptr, elem_base, len)`, storing unscaled bits,
    second-chance eviction, and a batch cannot evict in-flight weights. Wave 2a lands `CacheStats`, admission/
    probation/pinned-preload bookkeeping, `Matrix::new_pinned`, conservative default budget, deferred admission,
    bypass counters, direct `u16` cached reconstruct and cache-hit/miss tracking (`src/klsb/experts.rs`). Final
    real-model profiling (`STRATA_KLSB_PROF=1`, default auto ngram on GPU exact) showed cache budget 1024 MiB, hits
    3216 / misses 40479 / preloads 510 / evictions 3588 / deferred 30744 / rejected 6145, fill 4100 matrices
    (4.10 GB), CPU exact share 81.0% from timers; see [KLSB.md](KLSB.md).
  - Budget default: without a saved routing profile it is **off** (`KLSB_CACHE_DEFAULT_MB = 0`). With a saved routing
    profile and no explicit flag/env, the default is a conservative profile-aware budget
    `min(available_mb / 8, 1024)` MiB, only when at least 4 GiB is available, and never above remaining room after
    model allocations and `--cache-ram` (`default_klsb_cache_mb` / `resolve_klsb_cache_mb`, `src/main.rs:51-116`).
    `--fixed-experts` / `STRATA_FIXED_EXPERTS` disables the profile-aware default.
  - Explicit overrides: `--klsb-cache-mb MB` and `STRATA_KLSB_CACHE_MB` (flag wins; env parsed as whole MiB; capped
    by room). `0` disables the cache; invalid env text errors. `STRATA_KLSB_PRELOAD=0` disables the automatic
    profile preload; otherwise a nonzero cache with an existing routing profile preloads from the saved routing
    profile (skipping GPU-resident experts on GPU runs) via `klsb_preload_profile` / `preload_from_profile`
    (`src/main.rs:1155-1185,1292,1372`, `src/model.rs:194-200`, `src/klsb/experts.rs:436-505`). The older
    `STRATA_KLSB_PRELOAD=1` check in `src/expert_cache.rs:636-657` remains in the tree.
  - `klsb_prof` reports cache hits/misses/evictions/admissions, admission deferred/rejected, preloads/MiB,
    matrix fills/MiB, bypass rows/calls, resident MiB, pinned matrices/MiB and capacity MiB
    (`src/model.rs:120-197`). `klsb_cache_stats()`/`klsb_cache_stats_reset()` expose the counters.
  - Earlier Wave 2a tests: **7** `src/klsb/experts.rs` / **19** `cpu_moe` / **42** `model` / **10** `cpu_worker`
    (implementation pass records). Final merged-tree observed `cpu_moe` **19 pass / 2 ignored**, `expert_cache`
    **15**, `weights` **17**.
  - **Weights `read_many` (implemented, host side)**: `DirectRows` exposes `read_many` / `read_many_contig` with
    scratch reuse and EOF/overflow/shape validation (`src/weights.rs:898-1190,1946-2074`), wired into PLE direct
    batch reads (`src/model.rs:2289-2449`); see [ENGRAM.md](ENGRAM.md).
  - Memory note: exact BF16 experts are ~6.29 MB each versus ~5.95 MB Q4+sidecar, so a large anonymous cache competes
    with the OS page cache on models that exceed RAM. See [KLSB.md](KLSB.md).
- **Windows hybrid P-core default + worker affinity/priority** — **Implemented (Wave 2a, done)**.
  - `physical_cores()` reads `GetLogicalProcessorInformationEx` on Windows; `physical_core_count_from_info` uses
    `EfficiencyClass` and returns the highest (P-core) class on hybrid CPUs (8 on an i7-12700KF instead of 12 physical
    cores) (`src/main.rs:1652-1719`). Non-hybrid buffers keep the physical count.
  - Used as default worker count for `--gpu`, `--fast-cpu` and KLSB exact runs (`src/main.rs:909-913,1230`);
    `--threads N` overrides; explicit `--threads` or calibration wins.
  - Linux `--pin` reserves the first physical core for the GPU driver thread and pins expert pool threads via
    `sched_setaffinity` (`src/cpu_worker.rs:130-139,327-361`). Windows has `windows_affinity_plan`/P-core affinity
    policy helpers and tests (`src/cpu_worker.rs:399-446,674-695`, reported `cpu_worker` 10 tests) and the dedicated
    Windows Rayon expert pool pins workers to P-cores and raises them to above-normal priority when the requested
    count fits the P-cores; a count above the P-cores is left unpinned rather than shrunk. Non-hybrid Windows uses
    affinity only with `--pin`.
- **CPU profiler** — **Implemented**.
  - Enabled by `STRATA_KLSB_PROF=1` (`src/model.rs:24`, `src/main.rs:807-811`).
  - `klsb_prof_print()`/`klsb_prof_dump()` print dense MV/MM, MoE, reconstruct (including MoE rows split), fill,
    sidecar size, cache budget, wall/busy/wait, CPU exact share, `threads_max` and cache stats (hits/misses/evictions/
    admissions/preloads/bypass/resident/pinned/capacity) (`src/model.rs:18-197`). `add_reconstruct_moe` /
    `add_moe_rows` are recorded in the fused CPU path (`src/cpu_moe.rs:4935-5084`).
  - Sidecar/cache bytes are set by `klsb_prof_set_klsb_context` from `main.rs` (`src/main.rs:1135-1185`); wall/busy
    split is supplied at runner finish (`src/main.rs:798-811`). No `kprof` CLI subcommand exists; use the env var.

### 1.2 CLI and runtime defaults

- **Prefill chunk 64** — **Implemented**. `KLSB_DEFAULT_CHUNK = 64` (`src/main.rs:57`); `resolve_chunk_arg` applies
  it only when `--chunk` is absent and a calibrated value is not smaller (`src/main.rs:94-105`). Explicit `--chunk`
  or `dynamic` always wins. Tests present at `src/main.rs:9005`.
- **Automatic `ngram-mod` speculation** — **Implemented**. Exact KLSB mode enables `ngram-mod` with parent defaults
  (`n_match=24`, `n_min=48`, `n_max=64`) when no explicit `--spec-type`, no MTP/DFlash/draft model, and `--parallel
  <= 1`; `klsb_auto_ngram_enabled` (`src/main.rs:75-81`, wiring `1194-1210`). Opt out with `--no-spec` or
  `STRATA_NO_SPEC=1` / `STRATA_SPEC=0` (`spec_opt_out_from`, `src/main.rs:69-73,1405`). Explicit
  `--spec-type`/`--spec-default` still override. Greedy/sampled token rules remain exact; see [KLSB.md](KLSB.md).
- **Thread topology** — **Implemented** (see previous bullet).
- CLI/env reference: [USAGE.md](USAGE.md) and [KLSB.md](KLSB.md). Existing defaults are covered by unit tests in
  `src/main.rs` (`no_spec_opts_out_and_klsb_defaults_enable_ngram_mod`,
  `klsb_chunk_defaults_to_64_and_explicit_or_small_calibration_wins`,
  `klsb_cache_budget_defaults_off_and_accepts_overrides`); not run in this pass.

### 1.3 GPU exact path (CUDA/HIP/Vulkan)

- **Decoded BF16 dense kernels** — **Implemented**.
  - `klsb_unpack` decodes a dense subview once into BF16 on CUDA (`src/cuda/kernels.cu:9065-9098`); `klsb_decode_dense`
    releases compressed buffers after conversion (`src/cuda/mod.rs:1430-1456`). `STRATA_KLSB_DENSE=0` keeps dense
    tensors compressed (`src/cuda/mod.rs:2141`).
  - `klsb_bf16` computes exact dense GEMV/GEMM over BF16 rows with BF16-rounded `x` cached in shared memory and two
    rows per warp (`KLSB_BF16_RPW`, `src/cuda/kernels.cu:9100-9146`); `del`/`act` 0/1/2 support matches the exact
    act modes. Separate `__fadd_rn`/`__fmul_rn` and the warp reduction tree match CPU order.
  - `klsb_bf16_pair` serves `gemvq2` and fused `gemvq2_silu` (`src/cuda/kernels.cu:9148-9205`, dispatch
    `src/cuda/mod.rs:1409-1435,2170-2199`).
- **CUDA expert slots decoded to BF16** — **Implemented**. On CUDA when `supports_klsb_grouped()`, expert slots are
  allocated as decoded BF16 regions and each miss is decoded directly into its slot (`src/expert_cache.rs:146-175,
  447-449`). `STRATA_KLSB_EXPERT_BF16=0` opts out (`src/expert_cache.rs:449`). Exact `klsb_bf16_moe_gemv` reads
  decoded slots; paired gate/up uses the slot pair path (`src/gpu_model.rs:5499-5660`).
- **Exact MoE GEMV and grouped prefill** — **Implemented**.
  - `klsb_moe_gemv` / `klsb_bf16_moe_gemv` exact per-expert decode kernels (`src/cuda/kernels.cu:9274-9358`,
    `src/cuda/mod.rs:2216-2247`).
  - `klsb_gemm_grouped` exact grouped prefill over sidecar-backed tiles (`src/cuda/kernels.cu:9418-9450`,
    `src/gpu_model/prefill.rs:1321-1600`). Mixed KLSB/non-KLSB layers stay on the CPU exact fallback for prefill
    unless all expert matrices are sidecar-backed and the backend supports the grouped kernel
    (`src/gpu_model/prefill.rs:896-900,932-950`). This is the implemented "mixed BF16/compressed grouped prefill"
    fallback boundary: exact GPU grouped prefill is all-sidecar layers; mixed layers use CPU exact misses.
  - Staged sidecar uploads copy record/index streams with rebased indices into staging sections
    (`src/gpu_model/prefill.rs:91-151`).
  - HIP mirrors the exact dispatch (`src/hip/mod.rs:1212-1741`); Vulkan has dedicated shaders/SPIR-V
    (`src/vulkan/shaders/klsb*.comp`, `src/vulkan/mod.rs`) validated on NVIDIA and lavapipe per [KLSB.md](KLSB.md).
- **Wave 2b GPU follow-up** — **Implemented** (final smoke fixes and real-model measurements recorded in
  [KLSB.md](KLSB.md) / [BENCHMARKS.md](BENCHMARKS.md)):
  - **Decoded BF16 CUDA expert slots by default** (`src/expert_cache.rs:611-698`): slots hold the three BF16
    matrices with no per-slot sidecar sections; `STRATA_KLSB_EXPERT_BF16=0` opts out; mixed/subset sidecar layers
    stay compressed.
  - **Dense BF16 kernels**: `klsb_bf16` pre-rounds `x` to BF16 in shared memory per block/chunk and runs two rows
    per warp (`KLSB_BF16_RPW=2`, `src/cuda/kernels.cu:9098-9148`); exact paired gate/up `gemvq2`/`gemvq2_silu`
    via `klsb_bf16_pair` (`src/cuda/kernels.cu:9150-9205`, dispatch `src/cuda/mod.rs:2148-2200`).
  - **Verify reuse and fusions**: `klsb_bf16_moe_gemv_multi` shares a decoded slot's weight read across
    multi-position verify tokens (`src/cuda/kernels.cu:9527-9603`, dispatch when `k > xg` at
    `src/cuda/mod.rs:2235`); `swiglu2` fuses shared+routed SwiGLU (`src/cuda/kernels.cu:9515-9521`,
    `src/gpu_model.rs:5704-5712`); `klsb_bf16_down_combine` fuses exact BF16 down GEMV + weighted combine
    (`src/cuda/kernels.cu:9640+`, `src/cuda/mod.rs:2277-2295`, `src/gpu_model.rs:5742-5745`).
  - **Prefill upload-validation cache**: `KlsbUploadCache` caches per-expert/range validation and the rebased index
    (LRU bounded by `STRATA_KLSB_UPLOAD_CACHE_MB`, default 64 MiB) reused by slot uploads and prefill staging
    (`src/expert_cache.rs:120-270`), with upload bytes counted in `klsb_gpu_prof`.
  - **CPU-exact prefill miss split by default**: sidecar models on the exact grouped GPU path split misses between
    GPU staging and the CPU exact worker via adaptive `cpu_frac` seeded by `STRATA_KLSB_PREFILL_CPU_FRAC` (0.5 for
    KLSB); `STRATA_KLSB_PREFILL_CPU=0` disables; experts warm in the KLSB CPU cache route CPU first
    (`src/gpu_model/prefill.rs:44-80,900-908,1346-1385`, `src/gpu_model.rs:2021-2024`).
  - **Long-prompt chunk adaptation**: exact KLSB keeps the default chunk 64; prompts with >1 chunk adapt hot-expert
    placement between chunks by default via `STRATA_PF_ADAPT` (every chunk up to 4 chunks, else every 4)
    (`src/gpu_model/prefill.rs:384-401`).
  - **KLSB host-share pinned staging**: `--host-share` / `STRATA_KLSB_HOST_SHARE` threshold with
    `--arena`/anonymous spans stages sidecar record+index streams into a bounded pinned registered buffer
    (`STRATA_KLSB_HOST_SHARE_MB`, default 512 MiB) and runs exact `klsb_moe_gemv_host` over PCIe; unstaged or
    budget-exhausted layers stay on the CPU exact worker; v2 8-byte index only
    (`src/gpu_model/host_share.rs`, `src/cuda/kernels.cu:9605-9638`, `src/gpu_model.rs:5688-5780`).
  - **Adaptive cache thresholds / prefetch**: swap promotion via `STRATA_ADAPT_RATIO` (default 1.2),
    `STRATA_ADAPT_BIAS` (default 1.0); `STRATA_ADAPT_PREFETCH=0` disables swapped-in slot L2 prefetch;
    `STRATA_ADAPT_EVERY`/`STRATA_ADAPT_SWAPS` (defaults 8/64, serve 16/16) (`src/expert_cache.rs:483-499,765,1200-1239`,
    `src/gpu_model.rs:2011-2012,5815-5818`).
  - **Slot accounting logs**: load log reports resident experts/slot MiB; detail log reports expert traffic and
    slots at MB/slot; prefill resizes report `expert slots N -> M`; `vram` resize reports slot counts/bytes
    (`src/gpu_model.rs:1989-2009,2655,2780-2824`, `src/expert_cache.rs:971`).
  - **Map-experts rationale**: `STRATA_MAP_EXPERTS` is disabled for KLSB because exact reconstruction needs the
    separate sidecar record/index mmap, which is not exposed as registerable ranges; supporting it needs a
    sidecar-mapping registration API (`src/expert_cache.rs:719-729`). KLSB logs that the setting is ignored.
  - **Known remaining**: GPU v4 support landed in Wave 2c-GPU-v4 (see §1.4); HIP runtime unvalidated (no ROCm
    device); Vulkan host-share unavailable; lavapipe ICD not present on the current machine. Final real-model
    measurements are now recorded: GPU exact KLSB `--no-spec` 3.38 tok/s (2.64 prompt), default auto ngram 2.90
    tok/s, lossy Q4 34.05 tok/s, long prompt 1.75 tok/s prompt / 2.94 gen; fixed GPU decoded BF16 slot type/stream
    sync and multi-chunk scan `continue`.
  - Knobs in this area: `STRATA_KLSB_EXPERT_BF16=0`, `STRATA_KLSB_DENSE=0`, `STRATA_KLSB_UPLOAD_CACHE_MB`,
    `STRATA_KLSB_PREFILL_CPU=0`, `STRATA_KLSB_PREFILL_CPU_FRAC`, `STRATA_PF_ADAPT`, `STRATA_KLSB_HOST_SHARE`,
    `STRATA_KLSB_HOST_SHARE_MB`, `STRATA_ADAPT_RATIO`, `STRATA_ADAPT_BIAS`, `STRATA_ADAPT_PREFETCH`;
    `klsb_gpu_prof` reports sidecar upload bytes, mapped-host fallbacks, exact launches/elems and prefill GPU/CPU
    expert counts (`src/backend.rs:8-60`).
  - Earlier pass tests on RTX 4070 SUPER: **klsb 46 pass / 3 ignored**, **expert_cache 13**, **prefill 13**,
    **backend 17 pass / 1 ignored**, **gpu_model 23**, **host_share 3**. Final merged-tree observed: **klsb 55
    pass / 3 ignored**, **expert_cache 15**, **--test backend 20 pass / 1 ignored**, **weights 17**, `cargo check
    --lib --bin rustingstrata` clean.

### 1.4 KLSB v4 and core format work

Overall **Implemented (core + Wave 2c CPU follow-up + Wave 2c-GPU-v4 done)**.
Existing format notes remain in [KLSB_FORMAT.md](KLSB_FORMAT.md); `klsb_tool build` defaults to v4 and
`klsb_tool convert` defaults to v4 explicit-bitmap records unless `--v2` is passed (`src/bin/klsb_tool.rs:41-50`).
Measured real slice: v4 records are **12.7% smaller** and GPU slots **13.5% smaller** than v2. Optional
exact `--compact-pool` (v4 flag bit1) on the real slice: pool **-24.0%** (47,634 → 36,190 B), q0 records
**-7.4%** (154,907 → 143,463 B), sidecar **145,768 B** vs raw v4 **157,216 B** vs v2 **181,832 B**
(**-19.8%** vs v2); tool/Python/C byte parity and `verify` reported 0 mismatches. The v4 summary and completed
GPU v4 status are also in [KLSB.md](KLSB.md).

- **q==0-aware bitmap-free compact records** — **Implemented** in encoder/tool and CPU decoder.
  - `encode_tensor_v4` derives the base escape set from Q4 `q==0` groups, emits sparse exception positions, compact
    `lo`, and a sorted absolute `u16` pool (`src/bin/klsb_tool.rs:895-1015`);
    `validate_v4_record`/`walk_v4_block_bits` validate/decode this layout (`src/klsb.rs:1511-1637,714-760`).
  - Explicit-bitmap mode (`v4_bitmap_mode`, entry flag bit0) supports sidecar-only conversion from v1/v2
    (`compact_bitmap_record`, `run_convert_v4`, `src/bin/klsb_tool.rs:1615-1865`).
- **Compact lo, exception table/escape pool** — **Implemented** in record layout and AVX2/scalar decoders
  (`src/klsb.rs:288-340,707-760`).
- **u32/per-row index** — **Implemented** per tensor: `v4_idx_width_for` chooses 4 bytes when the record stream fits
  in 4 GiB else 8 (`src/klsb.rs:27-31`); encoder selects it (`src/bin/klsb_tool.rs:1011,1808`) and reader validates
  width/range (`src/klsb.rs:1799-1811`). Tests present at `src/klsb.rs:5651`.
- **rec_cap padding removal / compact stream framing** — **Implemented** in the v4 record writer/reader: records are
  written back-to-back with no per-record fixed bitmap padding in q0 mode; framing is
  `exc_pos[n_exc] | lo_compact[256-n_q0-n_exc] | pool[2*(n_q0+n_exc)]` (`src/klsb.rs:1504-1630`). v2 remains strict
  contiguous with bitmap framing.
- **Hot-path validation elimination after validation** — **Implemented (Wave 2c CPU host/decode)**.
  - v2 AVX2 has a per-block validated bitmap that skips repeated bounds/popcount/framing checks
    (`resolve_block_avx2_cached`, `src/klsb.rs:2016-2058`).
  - v4 CPU decode validates each accessed block in `prepare_v4_block_raw`/`resolve_block_v4_span_raw`, with
    GPU uploads validating via `validated_block_range_with(Some(q4))`/span helpers and rebased index emission before
    any device copy; CUDA/HIP/Vulkan kernels consume v4 (Wave 2c-GPU-v4, §1.4).
- **Direct BF16 decode** — **Implemented**. `reconstruct_bf16_into`/`reconstruct_bf16_bits` and AVX2 v4/v2 paths
  (`src/klsb.rs:2250-2325,2762-3045`). `exact_dot_row_sidecar_v4_avx2` fuses v4 decode and reference-order dot
  (`src/klsb.rs:3408`).
- **mmap advice / RAM accounting** — **Implemented**. `advise_sidecar_mapping` requests large pages/random/dontdump
  where supported (`src/weights.rs:558-577`); `sidecar_mapped_add/sub` count read-only sidecar mappings toward the
  RAM policy and tests (`src/weights.rs:579-616`; called from `src/klsb.rs:1837-1838,1373`).
- **Parent encoder/tool/tests** — **Implemented for v4/compact-pool parity**. `klsb_tool` build/convert/verify/info
  supports v2+v4 including compact pool (`src/bin/klsb_tool.rs`); CPU tests cover v4 round-trip vs v2 bit-exactness
  and validation failures; reported Wave 2c tool/Python/C byte parity and `verify` 0 mismatches. The working tree
  also has uncommitted parent files `../kaleido_accel.c` and `../streaming_kaleidoscope.py` outside this crate.
- **Wave 2c CPU follow-up (landed)**:
  - **q12h CPU hot-loop parity**: branchless one-hot `vpblendvb` escape patch (16-bit lane patch against broadcast
    pool entries), 32-block prefetch over Q4/record/index streams, plain fast path with subnormal-safe fallback,
    and an AVX-512 v4 dot (runtime-gated, bit-parity with AVX2/scalar; AVX-512 has the existing NaN-payload caveat).
  - **GPU-ready v4 host helpers**: `validated_block_range*` (including `validated_block_range_q4`), spans/record
    geometry helpers, and rebased `u32`/`u64` index emission (`Some(4)` accepted for v4, `u64` for v2); validation
    rejects malformed framing/ranges with context before any device copy. These are host-side preparation; at that
    stage device kernels were not yet v4 consumers (later completed in Wave 2c-GPU-v4 below).
  - **Exact compact pool (`--compact-pool`, v4 flag bit1)**: optional lossless escape-pool compression in
    `klsb_tool build`/`convert` and all CPU decoders/verifier/info paths; default v4 stays raw. Measured real
    slice: pool -24.0%, q0 records -7.4%, sidecar 145,768 vs 157,216 (raw v4) vs 181,832 (v2); tool/Python/C
    byte parity and `verify` reported 0 mismatches. Earlier test record: `klsb` 60 pass / 3 ignored; final merged-tree
  `klsb` 55 pass / 3 ignored.
- **Wave 2c-GPU-v4 (completed)**:
  - **CUDA/HIP kernels**: v4 q0-aware compact records, explicit-bitmap records, raw and compact escape pools, and
    per-tensor `u32`/`u64` index widths across `klsb_unpack`, `klsb_matvec`, `klsb_moe_gemv`, `klsb_gemv_rows`,
    `klsb_dequant`, `klsb_gemm_grouped` and the host-share kernel (`src/cuda/kernels.cu`, `src/cuda/mod.rs`,
    `src/hip/mod.rs`). Shared kernel flag bits (`src/backend.rs::klsb_kernel_flags`) select version, index width,
    bitmap mode and compact pool.
  - **Vulkan**: GLSL shaders (`src/vulkan/shaders/klsb*.comp` + shared `klsb.glsl`), push constants and committed
    SPIR-V were updated for the same v4 modes and regenerated with the pinned `glslc` (`tests/backend.rs::spirv_is_fresh`).
  - **Host upload validation**: uploads use `validated_block_range_with(Some(q4))` with the q0 sentinel and native
    index width before device copy (`src/expert_cache.rs`, `src/gpu_model/host_share.rs`, `src/gpu_model/prefill.rs`);
    unaligned dense v4 q0 uploads carry a block-aligned Q4_0 auxiliary buffer.
  - **Earlier tests** (RTX 4070 SUPER): `backend` **20 pass / 1 ignored** (CUDA + Vulkan, including
    `spirv_is_fresh`), `klsb` **54 pass / 3 ignored**, `expert_cache` **14**, `prefill` **14**. Final merged-tree
    observed: `backend` **20 pass / 1 ignored**, `klsb` **55 pass / 3 ignored**, `expert_cache` **15**, `weights`
    **17**, `check` clean.
  - **Limitations**: HIP runtime is unvalidated (no ROCm device on the development machine); KLSB host-share is
    unavailable on Vulkan; the lavapipe ICD is not present on the current machine (earlier lavapipe validation is
    historical); `STRATA_MAP_EXPERTS` still needs a sidecar-mapping registration API.

### 1.5 q12h-derived items

These are workstream items derived from the q12h reference comparison; status reflects only what is visible in this
tree.

| Item | Status | Evidence / note |
|---|---|---|
| CPU hot-loop parity (full q12h parity) | Implemented (CPU Wave 2c) | Branchless one-hot `vpblendvb` escape patch, 32-block prefetch over Q4/record/index, plain fast path with subnormal-safe fallback, AVX-512 v4 dot, GPU-ready v4 host helpers (`validated_block_range*`, spans/record geometry, rebased u32/u64 index), exact `--compact-pool` (`src/klsb.rs`, `src/bin/klsb_tool.rs`); reported `klsb` 60 pass / 3 ignored |
| Remove safe-masking fast path | Implemented as plain fast path + safe fallback | Row/block-level plain precondition (`pool_plain_ok_avx2`, `block_dot_plain_ok_avx2`) skips per-group safe masking for ordinary values, while tiny/subnormal/zero-scale/NaN paths keep `accum8_safe_avx2`/`group_needs_safe_avx2` for bit-exact behavior |
| Default routing-profile preload / CPU BF16 cache | Implemented (Wave 2a, done) | Profile-aware default cache `min(RAM/8, 1 GiB)`/preload/pinning/deferred admission/stats in `src/main.rs:51-116,1155-1185,1292,1372` and `src/klsb/experts.rs`; `klsb_preload_profile` in `src/model.rs:194-200`; opt out with `STRATA_KLSB_PRELOAD=0` or cache `0`; older `expert_cache.rs` preload path still present |
| Speculative verify tuning | Implemented (linear + tree runtime; final measured on novel prompt) | CPU speculative verify and batched verify are wired in `src/model.rs` / `src/main.rs`; auto `ngram-mod` in exact KLSB and multi-position CUDA verify reuse implemented; TreeGraft tree runtime/CLI wiring implemented and final GPU TreeGraft n-gram measured (gen 3.57 tok/s, prompt 2.90 tok/s, 33 rows). Final caveat: default auto `ngram-mod` was slower than `--no-spec` on the novel prompt (2.90 vs 3.38 tok/s GPU exact); recommend `--no-spec`/tuning for novel prompts. See [SPECULATION.md](SPECULATION.md) |
| KLSB gate+up pair | Implemented (CPU/CUDA pair paths) | CPU grouped/pair helper `src/cpu_moe.rs:4698`; CUDA `klsb_bf16_pair` for `gemvq2`/`gemvq2_silu` (`src/cuda/kernels.cu:9150-9205`) |
| Exact ceiling analysis / reference comparison | Partial / final measurements recorded | Pre-change measurements and reference-order parity in [KLSB.md](KLSB.md) and [KLSB_FORMAT.md](KLSB_FORMAT.md); final post-change real-model runs recorded in [KLSB.md](KLSB.md) / [BENCHMARKS.md](BENCHMARKS.md) (GPU exact 3.38, default auto ngram 2.90, lossy Q4 34.05, CPU exact n16 1.07, long prompt 1.75 tok/s, GPU TreeGraft ngram gen 3.57). Paired probes (chunk sweep, host-share, PLE-offload/tree-v4) and full ceiling comparison remain unmeasured |

Exactness invariants for all KLSB items:

1. Reconstructed values must equal the paired BF16 weights bit-for-bit.
2. Dot order is fixed: BF16-round activations with RNE/quiet-NaN semantics, 32 lanes accumulated in ascending groups,
   separate multiply/add (no FMA contraction), fixed reduction tree `(c0+c16)+(c8+c24)` folds, scale applied once.
3. Malformed index/record framing must fail with tensor/block/offset context; never silently fall back to zeros or a
   lossy kernel for a sidecar-backed block.
4. Subnormal/zero/signed-zero/NaN behavior in safe fast paths must match the scalar reference; skipping lanes is only
   legal when the sign/NaN payload of the accumulator is provably preserved.
5. v4 and v2 decode must produce identical BF16 bits for the same paired tensors (covered by `v4_q0_compact_roundtrip_matches_v2_bit_exactly`).

## 2. TreeGraft (arXiv:2608.26112)

Detailed module/API status is in [SPECULATION.md](SPECULATION.md). Summary:

- **Implemented core**: `src/spec_tree.rs` and tree helpers in `src/ops.rs` (`TreeAcceptStep`, `dist_normalize`,
  `dist_argmax`, `residual_dist`, `sample_dist`, `tree_greedy_step`, `tree_sampled_step`). Includes `DraftTree`/
  `DraftNode`, cumulative scores, Top-W/top-m expansion, small-drafter newly-generated-only expansion, middle-drafter
  revisiting/rescoring/non-destructive grafting, ancestor-preserving budgeted `VerificationPlan`, greedy/sampled
  lossless path acceptance, and `OnlineScheduler` (14 normalized features, deterministic heuristic plus versioned JSON
  linear/MLP weights with log hook).
- **Implemented ngram `DraftSource` adapter**: immutable candidate queries for simple/suffix/map/mod/cache,
  `NgramCandidateSet`/`NgramCandidateMeta` metadata, `NgramDraftSource` query adapter and newly-generated-only
  filtering (`src/ngram.rs:24-50,1940-2020,2261-2558`). Recorded tests: ngram 37 + spec_tree 19 + tree_ops 1 pass
  (at adapter landing; not re-run here).
- **Implemented core helpers**: root-aware verification layout (`TreeVerificationLayout`), target-sampling-match
  law (`tree_sampled_target_step`), and sampling eligibility (`TreeSamplingParams`/`tree_sampling_eligible`) in
  `src/spec_tree.rs:1037+` / `src/ops.rs:646-910`; current tree has additional layout/target-law/eligibility test
  definitions beyond the 19 recorded at adapter landing (not re-run here).
- **Implemented Wave 3b GPU tree runtime** (`src/cuda/kernels.cu`, `src/cuda/mod.rs`, `src/gpu_model.rs`,
  `src/backend.rs`):
  - CUDA `attn_tree_64/128/256/512` ancestor-masked tree-attention kernels (one `u64` ancestor bitset, max 64
    rows); `STRATA_TREE_ROWS` default **33** root-inclusive rows, clamped 2..=64, decoupled from chain
    `TMAX`/verify_rows **17**.
  - `GpuModel::verify_tree_greedy` and `verify_tree_sampled_target` with the `TreeVerifyOutput` contract:
    `committed_tokens` includes the root row, `accepted_tokens` are the accepted drafts, `next_token` is the
    uncommitted bonus, and KV/Delta/conv/pos state is committed to the accepted path; rejected sibling branches
    are not rolled back individually (state commit is prefix/path replay or pure-attention KV gather).
  - Native attention path plus exact per-path fallback for mHC/Hadamard/PLE/QSA/LoRA/host-KV (and unsupported
    attention gates/windows); Delta/conv branch-state exact FP32 path replay plus fused one-launch CUDA tree scan
    (`conv_silu_tree`/`solospec_deltanet_tree`, bit-exact branched-tree test); pure attention commits via KV gather.
  - KLSB exact tree guard (refuses lossy verifier rows when a sidecar is attached without exact coverage, or Q4_0
    without sidecar); `SoloSpecTree` layout/`DraftSource` hooks; HIP and Vulkan explicitly reject tree verification
    (`supports_tree_verification=false`, `tree_verify_rows=0`).
  - Earlier Wave 3b tests: `tree_runtime` **6**, GPU tree unit tests **5**, `spec_tree` **25**, `ops` **12**,
    `solospec` **3**. Final merged-tree observed: `tree_runtime` 6, `spec_tree` 25, `solospec` 9,
    `solospec_runtime` 11, tests/solospec 21, bin tree 9, bin spec 28 pass / 1 ignored, `--test backend` 20 pass /
    1 ignored, `check` clean.
- **Implemented CPU/CLI tree runtime** (`src/cpu_tree.rs`, `src/model.rs`, `src/main.rs`):
  - `src/cpu_tree.rs`: `TreeRuntimeConfig` resolution/validation, root-inclusive layout builder, EOS-filtered draft
    layout, `TreeStats`, request eligibility, SoloSpec draft-lane validation/fail-closed, scheduler weights loader.
  - `src/model.rs`: CPU tree oracle/commit/self-test (`tree_layout_logits`, `tree_verify_greedy`,
    `tree_verify_sampled_target`, `tree_commit_layout_rows`, `tree_verify_self_test`).
  - `src/main.rs`: flags `--spec-tree`/`--no-spec-tree`/`--spec-adapter`/`--spec-head`/`--spec-tree-width`/`-k`/
    `--spec-tree-branch-k`/`--spec-carry-topk`/`--spec-mask-token`/`--spec-klsb-exact`/`--spec-tree-top-w`/`-m`/
    `--spec-tree-verify-budget`/`--spec-tree-scheduler-weights`; `CpuRunner::tree_spec_step`, `GpuTreeRuntime` +
    `GpuRunner` Deref with `tree_spec_step`, deterministic sampler seed, tree precedence over linear speculation,
    capacity/budget clamping, duplicate-root prevention, GPU reply-trimming disabled in tree mode, structured serve
    `400` rejection for ineligible requests, bench JSON tree fields; HIP/Vulkan/SoloSpec draft-lane fail closed.
  - Earlier tests: `cpu_tree` **6**, bin tree **9**, bin spec **26**, `model` **58**; final observed bin tree 9,
    bin spec 28 pass / 1 ignored.
- **Final additions (Wave 3d/3e)**: functional MTP/DFlash/DSpark/middle adapters and per-node registration/graft
  helpers; GPU-native two-pass SoloSpec draft forward + fused compact top-K/log-softmax + graph-captured draft
  subgraph + device LiteTree scorer with CPU fallback; verifier carry and request-control rejection; fused CUDA tree
  conv/DeltaNet scan (implemented and wired); direct pinned/UVA PLE gather; GPU TreeGraft n-gram real-model
  measurement (gen **3.57 tok/s**, prompt 2.90 tok/s, 33 rows, output matches greedy prefix).
- **Remaining**: live CLI combination of `--spec-tree` with `--mtp`/`--mtp-model`/`--draft-model` still rejected
  (adapters/registration exist); live model-side DFlash/DSpark block capture and per-node hidden maintenance;
  Qwen4Exp-family SoloSpec draft lane not wired; one-pass packed 64-row lane/sparse draft attention designed but not
  implemented; tree verification topology dynamic/not graph-captured (draft forward+topK captured); HIP runtime
  unvalidated; Vulkan host-share unavailable; real-model SoloSpec/PLE-offload/tree-v4 benchmarks not measured.
- **N/A**: offline value-system training (no training stack; scheduler weights are loaded from external JSON), DP and
  multi-GPU scheduler work.
- Note: existing runtime speculation (ngram-mod default in KLSB mode, MTP/DFlash) uses linear draft/verify paths;
  `--spec-tree` now selects the TreeGraft runtime path and takes precedence over linear n-gram speculation.

## 3. vLLM Engram/PLE and Engram-Nine (arXiv:2601.16531v2)

Detailed status, gaps, API and invariants are in [ENGRAM.md](ENGRAM.md). Summary:

- **Existing**: RustingStrata Qwen4Exp PLE (`src/model.rs:344-385,1217-1240,1669-1798`) and DeepSeek/Hy4 CPU Engram
  references (`src/deepseek/forward.rs`, `src/hy4/forward.rs`, shared metadata in `src/deepseek/mod.rs`).
- **Completed Wave 3a/3c core**: tokenizer compression pipeline + `EngramTokenMap` + compressed vocab validation
  (NFKC -> NFD -> strip accents -> lowercase -> whitespace collapse with lone-space sentinel -> strip -> restore;
  mismatch validation; tests 5), shared exact hash/mask/policy helpers, prime/disjoint-range/table validation,
  DeepSeek host-only PLE table fix (`Mat::load_host` + `validate_table`), route-stratified observation-only
  diagnostics (`STRATA_ENGRAM_DIAG`, default off), and optional feature-gated MPHF hot tier with fingerprint
  membership + fail-safe cold fallback (default colliding multi-head hash preserved; opt-in `STRATA_ENGRAM_MPHF`,
  default off). Findings cited in `src/deepseek/engram_mphf.rs`: no consistent validation loss benefit, collisions may
  act as implicit regularization, ~11-12% throughput cost.
- **Implemented**: Qwen4Exp PLE host integration for shared helpers/token compression/row cache/prefetch/diagnostics
  and MPHF flag (`src/model.rs` has `ple_cache`/`STRATA_PLE_CACHE_MB`/`STRATA_PLE_PREFETCH`, token map and
  diagnostics wiring); weights `DirectRows::read_many`/batch PLE reads are implemented on the host side. See
  [ENGRAM.md](ENGRAM.md).
- **Completed Wave 3a-gpu PLE offload**:
  - **Backend hooks**: `src/backend.rs` defines `PinnedHost` (host-side pinned allocation abstraction) and `PleOffload`
    (pinned host alloc, `copy_pinned_to_slot`, `copy_host_to_slot`, event wait/mark slots, `PLE_OFFLOAD_SLOTS = 4`,
    `Backend::ple_offload()` default `None`).
  - **CUDA implementation**: `PleOffloadCuda` (`src/cuda/mod.rs`) allocates pinned host memory with
    `cuMemHostAlloc(DEVICEMAP | PORTABLE)`, owns a side stream plus per-slot events for fencing, and cleans up
    stream/events/host allocations on drop. `copy_pinned_to_slot`/`copy_host_to_slot` enqueue async copies on the
    side stream with wait/mark ordering; `STRATA_PLE_GPU_OFFLOAD=0` keeps the legacy synchronous `put_embed` path.
  - **Model pinned cache**: `model::ple_pin` (`src/model.rs`) is a bounded LRU pinned host cache of exact f32 row
    bits (bit-identical to fresh reads) with migration from the pageable `ple_cache`, capacity limits and stats
    (`configure_ple_offload`, `ple_pin_summary`, `ple_pin_stats`). Rows are exact for v2 and v4 KLSB sidecars via
    `KlsbSlice::reconstruct_row_f32` and the existing KLSB exact row cache.
  - **GPU buffers/graphs**: `PleGpu` (`src/gpu_model.rs`) uses fixed decode slots aliasing the existing `emb` buffer
    with parity-keyed decode graphs (double buffering), fixed double prefill slots for successive chunks so
    overlapped copies/waits cannot race, and `PleOffload` event slots (decode `0..2`, prefill `2..4`). No direct GPU
    gather kernel from pinned/UVA exists yet; staging is side-stream htod to the fixed slots via the
    `copy_pinned_to_slot` hook.
  - **Prewarm/prefetch**: CLI `--ple-pin-mb`, `--ple-prewarm <path>`, `--ple-prefetch true|false` and env
    `STRATA_PLE_PIN_MB` (pinned budget, default 0 = off), `STRATA_PLE_PREWARM`, `STRATA_PLE_STATS` (prints the PLE
    pin summary). Prewarm profile text format is one `row_id [count]` per non-comment line
    (`Model::prewarm_ple_profile`). Candidate/tree PLE prefetch (`prefetch_ple_candidates`,
    `prefetch_ple_sequence_candidates`, `prefetch_ple_tree`) is wired into MTP, DFlash, external drafts, ngram,
    hybrid and TreeGraft verify paths; hints are observation-only and never change outputs.
  - **Wave 3e direct pinned/UVA gather**: `PleOffload::gather_pinned_to_slot` (`src/backend.rs`) + CUDA
    `ple_gather_rows` (`src/cuda/kernels.cu`) copy exact row bits by device byte offsets from the mapped pinned slab
    into fixed decode/verify PLE slots on the side stream with fixed per-slot offset scratch and graph-safe event
    ordering; `Model::ple_batch_gather`/`GpuModel::upload_decode_ple_gather` wire the decode/verify path; pinned
    `copy_pinned_to_slot` staging is wired for host-computed values. Prefill chunks still use host value staging.
  - **Earlier tests**: `model` **62 pass / 2 ignored**, `prefill` **14**, CUDA
    `ple_offload_cuda_pinned_and_slot_event_ordering`, `kernel_names` **606/582**, CLI parse **1**. Final merged-tree
    observed: `--test backend` 20 pass / 1 ignored, `cargo check --lib --bin rustingstrata` clean; final real-model
    `klsb` 55 pass / 3 ignored. Full model suite may be added separately.
  - **Limitations**: gather plan covers decode/verify fixed slots (up to 8192 rows/call); larger prefill chunks still
    use host value staging; pinned budget defaults to 0 (off); HIP and Vulkan remain on the legacy path; real-model
    PLE-offload/pinned benchmark not measured.
- **Queued**: deterministic host index precompute, `preadv`/disk offload, multi-rank speculative PLE prefetch beyond
  the wired candidate/tree hooks.
- **N/A**: DP/TP sharding, whole-table pinning, training-time experiments.
- Earlier recorded tests: tokenizer 5 / deepseek 35 / hy4 2 / engram_deepseek 1 / deepseek_synthetic 1 /
  hy4_forward 2. Module definitions: 8 in `src/deepseek/engram.rs`, 7 in `src/deepseek/engram_mphf.rs`, 5 in
  `src/tokenizer.rs`, integration `tests/engram_deepseek.rs` and `tests/engram_hy4.rs`. Final merged-tree check
  clean; full model test run may be added separately. [ENGRAM.md](ENGRAM.md) is synced in this final pass.

## 4. SoloSpec

Survey of `../SoloSpec` (`C:\Users\mmeadow\Documents\Kaleidoscope quant\SoloSpec`) is complete and the native Rust
core is **Implemented** in `src/solospec.rs` + `tests/solospec.rs`: PEFT adapter_config/safetensors fail-closed
loader, GGUF module mapping and optional pinned SHA-256 checks; LiteTree head config/tensor validation; BF16
embedding shape/hash checks; CPU LiteTree scorer, projection tables and log-softmax; best-first lattice tree builder
with deterministic tie-break/FP64 cumulative scores/32-node budget; verifier carry and soft-carry embeddings; and
request-control eligibility validation. Final merged-tree observed tests: lib `solospec` **9**, `tests/solospec`
**21**, `solospec_runtime` **11** (core lib had 3 core tests earlier; see [SOLOSPEC.md](SOLOSPEC.md)).

SoloSpec is a nested PyTorch/Triton research and serving patch suite with huge pinned SGLang/FlashInfer/vLLM patches
(MIT/Apache attribution in upstream `THIRD-PARTY.txt`), model-specific GB200/NVFP4/head constraints, and no linkable
library boundary; the adaptation is a native Rust/CUDA port, not patch porting. **Implemented tree/layout hooks**:
`SoloSpecTree` conversion to shared `DraftTree`/`TreeVerificationLayout` and `SoloSpecTreeDraftSource`
(`src/solospec.rs`), plus CPU/GPU tree runtime, KLSB exact guard, HIP/Vulkan reject and CLI/serve stats above.
**Wave 3d/3e runtime integration is implemented**: non-baked draft-lane LoRA (`--spec-adapter`) and exact BF16
LiteTree head validation (`--spec-head`), GPU-native two-pass draft forward + fused compact top-K/log-softmax +
CUDA-graph-captured stable draft subgraph, device `GpuLiteTreeScorer` with CPU fallback, `VerifierCarry` serving
wiring, SoloSpec request-control structured rejection, functional MTP/DFlash/DSpark/middle adapters and per-node
grafting (`build_ngram_tree_layout_with_middle`, live `register_tree_mtp_candidates` hook), fused CUDA tree
conv/DeltaNet scan, and solo bench/serve stats. Final real-model GPU TreeGraft n-gram measurement: gen **3.57
tok/s**, prompt 2.90 tok/s, capacity 33 rows, output matches greedy prefix. Explicit gaps: Qwen4Exp-family SoloSpec
draft lane (PLE/QSA/mHC/HC/Hadamard/sinks/SWA/M-RoPE/routed-expert LoRA) not wired and fails closed; one-pass packed
64-row lane/sparse draft attention designed but not implemented; live CLI still rejects `--spec-tree` with
`--mtp`/`--draft-model`; tree verification topology dynamic/not graph-captured (draft forward+topK captured); HIP
runtime unvalidated; Vulkan host-share unavailable; real-model SoloSpec/PLE-offload/tree-v4 benchmarks not measured.
**N/A**: training/offline value training, SGLang/FlashInfer patch porting. Full survey and plan:
[SOLOSPEC.md](SOLOSPEC.md).

## 5. Verification and measurement plan

This final documentation sync ran no new probes, full suites or benchmarks; it records the final measurements and
final merged-tree test observations from integration verification, with earlier implementation-pass results labeled
as such. Record actual commands, dates, build flags (`RUSTFLAGS="-C target-cpu=native"` for release CPU work),
device, model files and results before promoting any item to a verified release claim. Remaining gaps: full model
test run may be added separately; real-model SoloSpec draft lane, PLE-offload/pinned and tree-v4 benchmarks not
measured; paired probe matrix entries not all run; HIP runtime unvalidated; Vulkan host-share unavailable.

### 5.1 Probe matrix

| Probe | Purpose | Intended invocation (record exact values used) |
|---|---|---|
| `verbose` | Full load/timing/diagnostics output, default cache and speculation settings | `--klsb <sidecar> --gpu` (or CPU) with verbose runner logging; keep `STRATA_KLSB_PROF=1` recorded separately |
| `dense0` | Keep dense KLSB tensors compressed (compressed exact dense kernels) | `STRATA_KLSB_DENSE=0` compared with default decoded BF16 dense |
| `chunk64` | Verify/compare 64-token prefill chunk default against explicit larger chunk | `--chunk 64` vs `--chunk 4096` (or calibrated) with same profile/VRAM |
| `cache12g` | Explicit exact CPU BF16 cache budget probe | `--klsb-cache-mb 12288` (confirm/report actual MiB used); compare with cache off (`--klsb-cache-mb 0`), default profile-aware budget, and inspect `klsb_prof` cache stats/capacity |
| `preload` | CPU cache warmed at load from routing profile | Default profile-aware preload with a saved profile and nonzero cache budget; compare with `STRATA_KLSB_PRELOAD=0`, without profile, and with `--fixed-experts` |
| `threads8` | P-core default vs explicit thread count on hybrid Windows | `--threads 8` vs default on i7-12700KF (or comparable hybrid); record worker count and tok/s |
| `kprof` | CPU exact profile dump | `STRATA_KLSB_PROF=1`; inspect `dense_mv`/`dense_mm`/`moe`/`reconstruct`/`fill`, dot/reconstruct split, wall/busy/wait, `sidecar_mb`, `cache_budget_mb`, `threads_max` |

### 5.2 Synthetic test suites

All commands below are targets to run from `RustingStrata/`. Final merged-tree observed filtered results:
`klsb` 55 pass / 3 ignored; `cpu_moe` 19 pass / 2 ignored; `expert_cache` 15; `spec_tree` 25; `solospec` 9;
`--test backend` 20 pass / 1 ignored (CUDA + Vulkan incl. `spirv_is_fresh`); `tree_runtime` 6; `solospec_runtime`
11; `tests/solospec` 21; bin `tree` 9; bin `spec` 28 pass / 1 ignored; `weights` 17; `cargo check --lib --bin
rustingstrata` clean. Counts marked earlier below are implementation-pass records. A full model test run may be
added separately; the pre-existing full bin suite has an unrelated environment-specific
`answers_become_the_arguments_of_the_command` failure because `C:\no\such` exists on this machine. Avoid unfiltered
`cargo test --lib` (pre-existing GPU/NVRTC tests are slow).

- **KLSB v4 / CPU exact**:
  - `cargo test --lib klsb` (format, v2/v4 decode, exact dot, fused CPU kernels, v4 round-trip/validation)
  - `cargo test --lib cpu_moe::tests` (exact CPU MoE wrappers, mixed sidecar paths, fused dispatch)
  - `cargo test --lib expert_cache` (slot layout, preload/upload validation, sidecar capacity checks)
  - `cargo test --lib model::tests::klsb` (dense/matmul/verify exactness, prefetch/worker checks)
- **Wave 2c-GPU-v4 / Wave 3a-gpu**: earlier Wave 2c-GPU-v4 results were `backend` 20 pass / 1 ignored (CUDA +
  Vulkan incl. `spirv_is_fresh`), `klsb` 54 pass / 3 ignored, `expert_cache` 14, `prefill` 14; earlier Wave 3a-gpu
  results were `model` 62 pass / 2 ignored, `prefill` 14, CUDA
  `ple_offload_cuda_pinned_and_slot_event_ordering`, `kernel_names` 606/582, CLI parse 1. Final merged-tree:
  `backend` 20 pass / 1 ignored, `klsb` 55 pass / 3 ignored, `expert_cache` 15, `weights` 17, `check` clean.
  Limitations: HIP runtime unvalidated (no ROCm device), Vulkan host-share unavailable, lavapipe ICD not present;
  direct pinned/UVA gather now implemented for decode/verify slots, prefill chunks still host staging, pinned
  budget default 0, HIP/Vulkan PLE offload legacy, no real Qwen4 PLE-offload/pinned benchmark yet.
- **CUDA exact / Wave 2b**: earlier pass on RTX 4070 SUPER: `klsb` 46 pass / 3 ignored, `expert_cache` 13,
  `prefill` 13, `backend` 17 pass / 1 ignored, `gpu_model` 23, `host_share` 3. Final merged-tree observed `klsb`
  55 pass / 3 ignored, `expert_cache` 15, `backend` 20 pass / 1 ignored. Commands include `cargo test --lib klsb`,
  `cargo test --lib expert_cache`, `cargo test --lib gpu_model::prefill::tests`,
  `cargo test --lib gpu_model::host_share::tests`, `cargo test --test backend`; `cargo test --lib cuda::tests::klsb`
  covers unpack/decoded BF16, `klsb_bf16`, pair, MoE verify reuse, fused down+combine/host GEMV and grouped prefill
  (synthetic fixtures; requires CUDA/NVRTC). Final smoke fixes: decoded BF16 slot type + stream sync; multi-chunk
  scan `continue`.
- **HIP exact**: `cargo test --lib hip::tests::klsb` (`klsb_host_side_rebases_records_and_index`,
  `klsb_attach_and_exact_dispatch_match_cpu`, `klsb_grouped_exact_prefill_matches_cpu`; needs a ROCm device).
- **Vulkan exact**: see [KLSB.md](KLSB.md): `cargo test --test backend spirv_is_fresh`,
  `cargo test --test backend shared_memory_matches_the_committed_spirv`,
  `cargo test --test backend vulkan_klsb -- --test-threads=1`, `cargo test --lib vulkan::spv_smem`. Lavapipe setup
  (`STRATA_VK_ALLOW_CPU=1 LP_NATIVE_VECTOR_WIDTH=1024`) is documented in [KLSB.md](KLSB.md).
- **SPIR-V freshness/SMEM**: included above (`tools/gen_spirv.sh` must stay consistent with committed `.spv` files).
- **Engram/PLE**: `cargo test --lib tokenizer` (Engram normalization/compression map),
  `cargo test --lib deepseek::engram`, `cargo test --lib deepseek::engram_mphf`,
  `cargo test --test engram_deepseek --test engram_hy4` (diagnostics observation-only, DeepSeek host-only table,
  bit-identical Hy4 logits).
- **TreeGraft / tree runtime**: final observed `cargo test --lib spec_tree` 25, `cargo test --test tree_runtime`
  6, bin tree 9, bin spec 28 pass / 1 ignored; earlier pass `ops` 12, `cpu_tree` 6, GPU tree unit 5, `model` 58.
- **SoloSpec**: final observed `cargo test --lib solospec` 9, `cargo test --test solospec` 21, `cargo test
  --test solospec_runtime` 11.
- **Wave 2a CPU cache/affinity (done)**: earlier `experts` 7, `cpu_moe` 19, `model` 42, `cpu_worker` 10; final
  observed `cpu_moe` 19 pass / 2 ignored, `expert_cache` 15, `weights` 17.

### 5.3 Real-model benchmarks and probes

Use the tools already in `tools/` and existing docs:

- Parity/oracle: `python tools/klsb_parity.py --q4 ... --klsb ...` (see [KLSB.md](KLSB.md)); expected greedy BF16
  completion hash and parity notes are recorded there.
- Wall time/IO-capped runs: `python tools/timed_run.py <seconds> --max-io-gb <GB> -- target/release/rustingstrata ...`.
- Greedy n64/long-prompt/spec/PLE A/B:
  - greedy n64: `generate --model <q4> --klsb <sidecar> --prompt "The capital of France is" -n 64 --temp 0` with
    `--gpu` and CPU-exact variants; compare `--no-spec` vs automatic `ngram-mod` and `--spec-ngram-mod-*` overrides.
  - long prompt: prompt/chunk probe at 32 tokens and long context with `--chunk 64` vs larger/dynamic; record
    prefill tok/s, expert slot counts/hit rates, `klsb_prof`/`klsb_gpu_prof` counters.
  - PLE/Engram A/B: Qwen4Exp PLE greedy n64 and long prompt with/without tokenizer compression map once integrated;
    DeepSeek/Hy4 synthetic and real prompts with `STRATA_ENGRAM_DIAG` on/off (diagnostics must be observation-only).
  - Type-perf probes: `dense0`, `cache12g`, `preload`, `threads8`, `kprof` as in §5.1; keep profiles/caches identical
    per pair and report actual generated token counts as well as tok/s.
- Final post-change real-model measurements are recorded in [KLSB.md](KLSB.md) and [BENCHMARKS.md](BENCHMARKS.md):
  RTX 4070 SUPER 12 GB, i7-12700KF, 32 GB RAM, native release `RUSTFLAGS="-C target-cpu=native"`,
  `Qwen4-35B-A3B-Q4_0.gguf` (31.3 GB) + `Qwen4-35B-A3B-engram.v2.klsb` (73.8 GB), greedy `--temp 0`:
  - GPU exact KLSB `--no-spec` n64: prompt 5 tok 2.64 tok/s, gen **3.38 tok/s**; 880 experts/5280 MB, hit 59.2%
    (9008 misses), 75 swaps, CPU experts 83.0%.
  - Same default auto ngram-mod: prompt 8.39 tok/s, gen **2.90 tok/s** (slower on this novel prompt); 720
    experts/4320 MB, hit 56.9% (9512 misses), 80 swaps, expert CPU 84.2%; CPU exact profile (wall 22680.6 ms, busy
    19097.7 ms, wait 3582.9 ms, exact share 81.0%, budget 1024 MiB, hits 3216/misses 40479/preloads 510/evictions
    3588/deferred 30744/rejected 6145, fill 4100 matrices/4.10 GB, dot 18380.9 ms, reconstruct 77899.4 ms, fill
    5275.8 ms), sidecar upload 6.504 GB. Output matched `--no-spec` through char 123 then diverged at a near tie
    (batched verify caveat). Default corresponds to q12h-derived default; recommend `--no-spec`/tuning for novel
    prompts.
  - GPU lossy Q4 (no `--klsb`) greedy 64: prompt 24.53 tok/s, gen **34.05 tok/s**, hit 96.9% (691 misses), CPU
    experts 51.4% (earlier 27.35 tok/s; variance/warm cache noted). Exact-vs-lossy gap ~10x (was 13.3x at baseline
    2.05 vs 27.35); CPU exact fallback dominates (~83-84% time).
  - CPU exact KLSB `--no-spec` n16: prompt 5 tok 0.53 tok/s, gen **1.07 tok/s** (cold-ish sample; earlier 1.10).
  - Long prompt GPU exact KLSB `--no-spec` (32-token sky prompt, n4): prompt 32 tok **1.75 tok/s** (was 1.37, ~+28%),
    gen 2.94 tok/s; sidecar upload 10.58 GB (was 16.38 GB); prefill GPU layers 40/experts 2825/missed 832, CPU
    layers 40/experts 1463.
  - GPU TreeGraft ngram `--spec-tree -n 8 --temp 0`: prompt 2.90 tok/s, gen **3.57 tok/s**, capacity 33 rows,
    output matches greedy prefix; native/per-path fallback logged.
- Historical pre-change measurements (GPU exact 2.05, CPU exact 1.10, lossy 27.35 tok/s) remain in
  [KLSB.md](KLSB.md) as historical evidence. Real-model SoloSpec draft lane, PLE-offload/pinned and tree-v4
  benchmarks were not measured. The tuning/probe matrix (including PLE flags/env probes) is in
  [BENCHMARKS.md](BENCHMARKS.md).

### 5.4 Stray commit / worktree audit

- Commit `f776986` (`WIPcommit`) mixes KLSB/CPU/CUDA/expert-cache work with docs updates and should be audited and
  split before release claims. Verify each file belongs with the intended change set.
- Working tree currently has additional uncommitted source/doc edits and untracked new files (`spec_tree`,
  `solospec`, `engram`, `tests/solospec_runtime.rs`, tests and new docs). Do not assume the current tree equals
  `f776986`. Nothing was committed or changed in source by this documentation task.
- Final docs-only sync updated `KLSB.md`, `BENCHMARKS.md`, `IMPLEMENTATION.md`, `SPECULATION.md`, `ENGRAM.md`,
  `SOLOSPEC.md`, `USAGE.md` and `README.md`, and cross-linked final measurements, final merged-tree tests and the
  explicit remaining gaps. `KLSB_FORMAT.md` was not changed in this pass. Pre-existing full bin suite failure
  `answers_become_the_arguments_of_the_command` is environment-specific (`C:\no\such` exists on this machine).

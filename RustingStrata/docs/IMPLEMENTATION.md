# Implementation tracker

Master status for the Q4/KLSB, TreeGraft, Engram/PLE and SoloSpec workstreams as of **2026-12-17**.
This is a documentation-only snapshot of the working tree; it does not modify source. Test counts named below are
**recorded results from the completed implementation work**; this docs sync did not re-run the full suites. Statuses
are based on code inspection, existing docs and the tests present in the tree.

Status legend:

- **Implemented** — code exists and is wired where stated. Tests may exist; see the test column/note. Recorded test
  results are quoted only for the work that produced them.
- **In progress** — partially present or actively changing in the working tree.
- **Queued** — planned/not yet implemented.
- **N/A** — out of scope for this repository (single-GPU inference, no training stack).

Related docs: [KLSB.md](KLSB.md), [KLSB_FORMAT.md](KLSB_FORMAT.md), [USAGE.md](USAGE.md),
[BENCHMARKS.md](BENCHMARKS.md), [SPECULATION.md](SPECULATION.md), [ENGRAM.md](ENGRAM.md),
[SOLOSPEC.md](SOLOSPEC.md).

Working-tree caveat: other agents are actively editing `src/model.rs`, `src/main.rs`, GPU/CUDA files and the
docs `ENGRAM.md`, `USAGE.md`, `KLSB_FORMAT.md`. This sync updates `docs/KLSB.md`, `docs/BENCHMARKS.md`,
`docs/IMPLEMENTATION.md`, `docs/SPECULATION.md`, `docs/SOLOSPEC.md` and `docs/README.md`; it leaves `USAGE.md`,
`ENGRAM.md` and `KLSB_FORMAT.md` to the other agents. Untracked new files include `src/spec_tree.rs`,
`src/solospec.rs`, `src/deepseek/engram.rs`, `src/deepseek/engram_mphf.rs`, `src/cpu_tree.rs`,
`tests/solospec.rs`, `tests/tree_runtime.rs`, `tests/engram_deepseek.rs`, `tests/engram_hy4.rs` and the new docs.
Commit `f776986` (`WIPcommit`) also contains prior WIP changes and still needs an audit/split; see
[Verification and measurement plan](#verification-and-measurement-plan). Recorded Wave 2b GPU test counts and the
Wave 3b tree/KLSB Wave 2c test counts in this tracker are implementation-reported (RTX 4070 SUPER, isolated copy
for GPU work) and were not re-run by this docs sync; a transient CUDA WIP state can still affect CUDA-filtered tests.

## Status table

| Workstream | Status | Landed evidence | Remaining / notes |
|---|---|---|---|
| CPU exact KLSB fallback: sidecar record/index prefetch ranges, Windows background prefetch, fused on-pool work-claim dispatch | Implemented | `src/klsb/experts.rs` (`expert_sidecar_ranges`, `prefetch_records`, `fill_missing`), `src/cpu_worker.rs:130-269`, `src/cpu_moe.rs:4762-5200`, `src/weights.rs:524-579` | Benchmarks and stress runs pending |
| CPU exact BF16 cache (Wave 2a): profile-aware default budget/preload, pinning, conservative budget, deferred admission, direct u16 cached reconstruct, Windows P-core affinity, cache stats | Implemented (Wave 2a, done) | `src/klsb/experts.rs` (`CacheStats`, `Cache`, `preload_from_profile`, `new_pinned`, probation/deferred admission, bypass paths, direct `u16` cached reconstruct), `src/main.rs:51-116,1155-1185,1292,1372,1652-1719`, `src/model.rs:120-197`, `src/cpu_worker.rs` Windows P-core affinity | Reported tests: 7 experts / 19 cpu_moe / 42 model / 10 cpu_worker (not re-run in this docs sync). Post-change cold-cache tuning/real-model benchmarks pending final integration |
| CPU exact profiler (`STRATA_KLSB_PROF=1`) | Implemented | `src/model.rs:18-197`, `src/main.rs:798-811` | Cache hit/miss/eviction/preload/fill/bypass/resident/pinned stats wired via `klsb_cache_stats`; tests present |
| CLI/runtime defaults: chunk 64, auto ngram-mod, `--no-spec`, thread topology | Implemented | `src/main.rs:57-112,1185-1244,1652-1719`, `src/ngram.rs` | Documented in [KLSB.md](KLSB.md) / [BENCHMARKS.md](BENCHMARKS.md); `USAGE.md` retrosync still pending; tests present |
| GPU exact BF16 decode kernels, expert BF16 slots, paired kernels, grouped prefill | Implemented (Wave 2a/2b) | `src/cuda/kernels.cu:8985-9690`, `src/cuda/mod.rs:1395-1460,2118-2290`, `src/expert_cache.rs:120-270,450-760`, `src/gpu_model/prefill.rs:91-170,870-1690` | CUDA implemented and reported tested on RTX 4070 SUPER; HIP runtime unvalidated (no ROCm device); Vulkan validated bit-exactly on NVIDIA (earlier also lavapipe; lavapipe ICD not present on current machine); GPU v4 completed in Wave 2c-GPU-v4 |
| GPU exact Wave 2b follow-up (decoded BF16 slots default, dense BF16 kernels, paired gemvq2/gemvq2_silu, verify reuse, swiglu2/down+combine, upload-validation cache, CPU-exact miss split, host-share staging, adaptive thresholds, slot logs) | Implemented (Wave 2b GPU follow-up) | `src/cuda/kernels.cu` (`klsb_bf16`, `klsb_bf16_pair`, `klsb_bf16_moe_gemv_multi`, `swiglu2`, `klsb_bf16_down_combine`, `klsb_moe_gemv_host`), `src/cuda/mod.rs:2130-2290,2510-3016`; `src/expert_cache.rs:120-270,486-499,611-767`; `src/gpu_model/host_share.rs`; `src/gpu_model/prefill.rs:44-80,384-401,900-960,1340-1690`; `src/gpu_model.rs:1989-2025,5595-5780`; `src/backend.rs:8-60` | Reported tests on RTX 4070 SUPER (isolated copy; not re-run here): `klsb` 46 pass/3 ignored, `expert_cache` 13, `prefill` 13, `backend` 17 pass/1 ignored, `gpu_model` 23, `host_share` 3. GPU v4 landed in Wave 2c-GPU-v4; HIP runtime unvalidated (no ROCm device); Vulkan host-share unavailable; post-change real-model benchmarks pending |
| KLSB v4 core (q==0-aware compact records, bitmap mode, compact lo, exceptions, mixed u32/u64 index, BF16 decode, mmap accounting; Wave 2c q12h/host-helper/compact-pool follow-up) | Implemented (Wave 2c follow-up landed) | `src/klsb.rs` (v4 codec/decoders, `validated_block_range*`, plain fast path + subnormal-safe fallback, AVX-512 v4 dot, `compact_pool`); `src/bin/klsb_tool.rs:41-50,463-535,645-835,901-1128,1762-1950`; `src/weights.rs:558-616` | Core and Wave 2c CPU follow-up done: tool build/convert default v4 (`--v2` legacy, `--compact-pool` flag bit1), mixed u32/u64 index, q12h parity (branchless one-hot `vpblendvb` escape patch, 32-block prefetch over Q4/record/index, plain fast path with subnormal-safe fallback, AVX-512 v4 dot), GPU-ready host helpers (`validated_block_range*`, spans/record geometry, rebased u32/u64 index). Compact pool measured real slice: pool -24.0%, q0 records -7.4%, sidecar 145,768 B vs raw v4 157,216 B vs v2 181,832 B; tool/Python/C byte parity/verify 0 mismatches. Reported `klsb` tests 54 pass / 3 ignored in the Wave 2c-GPU-v4 pass (60/3 quoted for the earlier CPU follow-up) |
| Wave 2c-GPU-v4: CUDA/HIP/Vulkan v4 q0/bitmap/raw+compact-pool + u32/u64 index | Completed | `src/cuda/kernels.cu`, `src/cuda/mod.rs`, `src/hip/mod.rs`, `src/vulkan/mod.rs`, `src/vulkan/shaders/klsb*.comp` (+ regenerated `.spv`), `src/backend.rs` (`klsb_kernel_flags`), `src/expert_cache.rs` (`validated_block_range_with(Some(q4))`, q4 aux buffer), `src/gpu_model/host_share.rs`, `src/gpu_model/prefill.rs` | Kernels updated across unpack/matvec/MoE/gemv_rows/dequant/grouped prefill/host-share; Vulkan GLSL/shared shader/push constants + pinned-glslc SPIR-V; host upload validation sentinel index/native index widths; dense unaligned Q4 aux. Reported tests: `backend` 20 pass / 1 ignored (CUDA + Vulkan incl. `spirv_is_fresh`), `klsb` 54 / 3 ignored, `expert_cache` 14, `prefill` 14. Limitations: HIP runtime unvalidated (no ROCm device), Vulkan host-share unavailable, lavapipe ICD not present; `STRATA_MAP_EXPERTS` still needs a sidecar-mapping registration API |
| q12h-derived CPU hot-loop parity, verify tuning, ceilings | Implemented (CPU hot-loop parity + Wave 2c host helpers) | Branchless one-hot `vpblendvb` escape patch, 32-block prefetch over Q4/record/index, plain fast path with subnormal-safe fallback, AVX-512 v4 dot (`src/klsb.rs`); paired paths (`src/cpu_moe.rs:4698`, `src/cuda/kernels.cu:9150-9205`); host helpers (`validated_block_range*`) | CPU q12h parity and compact-pool follow-up landed; GPU v4 completed; cold-cache tiling and full ceiling comparison still pending |
| Weights `DirectRows::read_many` / batch PLE reads | In progress | `src/weights.rs:898-1190,1946-2074` (`ReadRange`, `read_many`, `read_many_contig`, scratch reuse, EOF/shape validation); `src/model.rs:2289-2449` PLE direct batch read wiring | Helpers and PLE host batch-read path are in the tree; full host-integration wiring/verification still in progress |
| TreeGraft core (`src/spec_tree.rs`, `src/ops.rs`) | Implemented | Draft tree, expansion, grafting, budgeted verification plan, greedy/sampled verify, root-aware `TreeVerificationLayout`, target-sampling-match/eligibility helpers, `OnlineScheduler`; ngram adapter; CPU/SoloSpec layout hooks; reported tests spec_tree 25, ops 12, solospec 3 (plus ngram suite) | [SPECULATION.md](SPECULATION.md) |
| TreeGraft runtime (GPU Wave 3b + CPU/CLI) | Implemented (GPU tree runtime + CPU/CLI tree runtime); remaining adapters/tuning queued | CUDA `attn_tree` ancestor-masked kernels, `STRATA_TREE_ROWS` default 33 (chain `TMAX` 17), `GpuModel::verify_tree_greedy`/`verify_tree_sampled_target`, `TreeVerifyOutput` contract, native attention + exact per-path fallback, Delta/conv DFS branch-state exact FP32 path replay commit, pure-attention KV gather commit, KLSB exact guard, `SoloSpecTree` layout/DraftSource hooks, HIP/Vulkan explicit reject; CPU `src/cpu_tree.rs` config/EOS-filtered layout/stats/eligibility/scheduler, `model.rs` CPU tree oracle/commit/self-test, `main.rs` tree flags, `CpuRunner`/`GpuRunner::tree_spec_step`, serve 400 rejection, bench JSON tree fields. Reported tests: `tree_runtime` 6, GPU unit 5, `cpu_tree` 6, bin tree 9, bin spec 26, `model` 58, `spec_tree` 25, `ops` 12, `solospec` 3 | MTP/DFlash/DSpark adapters; SoloSpec draft-lane LoRA/GPU scorer/head-driven k/carry, `VerifierCarry`, one-pass packed lane/sparse draft attention, fused tree scan; end-to-end distribution/real-model benchmarks |
| Engram/PLE Wave 3a/3c core: shared helpers, tokenizer compression, DeepSeek host-only fix, diagnostics, MPHF | Implemented (Wave 3a/3c core) | `src/tokenizer.rs:62-166,300-332`, `src/deepseek/engram.rs`, `src/deepseek/engram_mphf.rs`, `src/deepseek/forward.rs`, `src/hy4/forward.rs`, `tests/engram_deepseek.rs`, `tests/engram_hy4.rs` | Reported tests: tokenizer 5 / deepseek 35 / hy4 2 / engram_deepseek 1 / deepseek_synthetic 1 / hy4_forward 2 (not re-run here). Default colliding multi-head hash preserved; [ENGRAM.md](ENGRAM.md) |
| Engram-Nine experimental MPHF hot tier | Implemented, experimental/off by default | `src/deepseek/engram_mphf.rs`, opt-in `STRATA_ENGRAM_MPHF`; 7 unit tests present | Findings: no consistent validation-loss benefit, ~11-12% throughput cost |
| Qwen4Exp PLE host integration | In progress | `src/model.rs` PLE row cache (`ple_cache`, `STRATA_PLE_CACHE_MB`, `STRATA_PLE_PREFETCH`), token compression map, diagnostics, MPHF flag validation and shared-helper wiring actively landing | Existing PLE path remains the baseline until full host integration is wired/verified; weights `read_many` and direct-batch PLE read wiring are part of the in-progress work |
| Wave 3a-gpu PLE offload (pinned host cache, GPU input slots, prewarm/prefetch, KLSB row cache) | Completed (Wave 3a-gpu) | `src/backend.rs` (`PinnedHost`, `PleOffload`, `PLE_OFFLOAD_SLOTS`, `copy_pinned_to_slot`, `Backend::ple_offload`); `src/cuda/mod.rs` (`PleOffloadCuda`: `cuMemHostAlloc` `DEVICEMAP\|PORTABLE`, side stream/events/fencing/cleanup); `src/gpu_model.rs` (`PleGpu` fixed decode slots, parity-keyed graphs, fixed double prefill slots with overlapped copy/waits, candidate/tree prefetch wired into MTP/DFlash/external/ngram/hybrid/TreeGraft, `STRATA_PLE_GPU_OFFLOAD=0` legacy fallback); `src/model.rs` (`model::ple_pin` bounded LRU pinned exact f32 bits + migration/stats, KLSB v2/v4 exact row cache via `reconstruct_row_f32`, prewarm profile text `row_id [count]`); `src/main.rs` (`--ple-pin-mb`, `--ple-prewarm`, `--ple-prefetch`, env `STRATA_PLE_PIN_MB`/`STRATA_PLE_PREWARM`/`STRATA_PLE_STATS`) | Reported tests: `model` 62 pass / 2 ignored, `prefill` 14, CUDA `ple_offload_cuda_pinned_and_slot_event_ordering`, `kernel_names` 606/582, CLI parse 1. Limitations: no direct GPU gather kernel from pinned/UVA yet (staged side-stream htod to fixed slots via `copy_pinned_to_slot` hook), pinned budget defaults to 0 (off), HIP/Vulkan use the legacy path, no real Qwen4 benchmark yet; [ENGRAM.md](ENGRAM.md) |
| SoloSpec integration | Survey complete; native core implemented; tree/layout hooks landed; runtime draft-lane integration in progress | `src/solospec.rs`, `tests/solospec.rs`, `src/cpu_tree.rs` (`validate_solospec_draft_lane`), `src/spec_tree.rs`; core tests reported: solospec 3; [SOLOSPEC.md](SOLOSPEC.md) | Runtime integration now in progress; `--spec-adapter`/`--spec-head` validate artifacts then fail closed; draft-lane LoRA/GPU scorer/head-driven k/carry, MTP/DFlash/DSpark adapters, one-pass packed lane/sparse draft attention, `VerifierCarry`, SoloSpec request-control wiring, benchmarks pending |
| Verification and real-model benchmarks | Pending / partial docs retrosync | Probe/suite/benchmark matrix in [BENCHMARKS.md](BENCHMARKS.md) and below; pre-change numbers in [KLSB.md](KLSB.md); reported Wave 2a/2b/2c, Wave 2c-GPU-v4, Wave 3a-gpu and Wave 3b test counts above | This sync updated `KLSB.md`, `BENCHMARKS.md`, `IMPLEMENTATION.md` and `README.md`; `USAGE.md`, `ENGRAM.md`, `SOLOSPEC.md` and `KLSB_FORMAT.md` are being edited by other agents. No new probes/benchmarks or full suites were run in this docs sync; real-model post-change benchmarks (incl. Qwen4 PLE and GPU v4) remain pending final integration and SoloSpec runtime work is in progress |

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
- **CPU BF16 cache (Wave 2a)** — **Implemented (Wave 2a, done; tuning/benchmarks pending final integration)**.
  - On-demand cache of exact BF16 expert matrices keyed by `(q4 ptr, elem_base, len)`, storing unscaled bits,
    second-chance eviction, and a batch cannot evict in-flight weights. Wave 2a lands `CacheStats`, admission/
    probation/pinned-preload bookkeeping, `Matrix::new_pinned`, conservative default budget, deferred admission,
    bypass counters, direct `u16` cached reconstruct and cache-hit/miss tracking (`src/klsb/experts.rs`). Tuning and
    real-model benchmarks are still pending.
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
  - Reported Wave 2a tests: **7** `src/klsb/experts.rs` / **19** `cpu_moe` / **42** `model` / **10** `cpu_worker`
    (passing per implementation work; not re-run in this docs sync). Note: transient CUDA WIP KLSB test failures
    should be re-verified after the active CUDA edits settle.
  - **Weights `read_many` (in progress)**: `DirectRows` exposes `read_many` / `read_many_contig` with scratch
    reuse and EOF/overflow/shape validation (`src/weights.rs:898-1190,1946-2074`), wired into PLE direct batch
    reads (`src/model.rs:2289-2449`); full Qwen4 PLE host integration is still landing.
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
- **Wave 2b GPU follow-up** — **Implemented** (reported tested on RTX 4070 SUPER in an isolated copy; not re-run
  during this docs sync):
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
    device); Vulkan host-share unavailable; lavapipe ICD not present on the current machine; post-change real-model
    benchmarks pending final integration.
  - Knobs in this area: `STRATA_KLSB_EXPERT_BF16=0`, `STRATA_KLSB_DENSE=0`, `STRATA_KLSB_UPLOAD_CACHE_MB`,
    `STRATA_KLSB_PREFILL_CPU=0`, `STRATA_KLSB_PREFILL_CPU_FRAC`, `STRATA_PF_ADAPT`, `STRATA_KLSB_HOST_SHARE`,
    `STRATA_KLSB_HOST_SHARE_MB`, `STRATA_ADAPT_RATIO`, `STRATA_ADAPT_BIAS`, `STRATA_ADAPT_PREFETCH`;
    `klsb_gpu_prof` reports sidecar upload bytes, mapped-host fallbacks, exact launches/elems and prefill GPU/CPU
    expert counts (`src/backend.rs:8-60`).
  - Reported tests on RTX 4070 SUPER, isolated copy: **klsb 46 pass / 3 ignored**, **expert_cache 13**,
    **prefill 13**, **backend 17 pass / 1 ignored**, **gpu_model 23**, **host_share 3** (not re-run here).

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
    rejects malformed framing/ranges with context before any device copy. These are host-side preparation; device
    kernels are not yet v4 consumers.
  - **Exact compact pool (`--compact-pool`, v4 flag bit1)**: optional lossless escape-pool compression in
    `klsb_tool build`/`convert` and all CPU decoders/verifier/info paths; default v4 stays raw. Measured real
    slice: pool -24.0%, q0 records -7.4%, sidecar 145,768 vs 157,216 (raw v4) vs 181,832 (v2); tool/Python/C
    byte parity and `verify` reported 0 mismatches. Reported tests: `klsb` 60 pass / 3 ignored.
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
  - **Reported tests** (RTX 4070 SUPER, isolated copy; not re-run in this docs sync): `backend` **20 pass / 1 ignored**
    (CUDA + Vulkan, including `spirv_is_fresh`), `klsb` **54 pass / 3 ignored**, `expert_cache` **14**,
    `prefill` **14**.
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
| Speculative verify tuning | In progress (linear done; tree runtime implemented) | CPU speculative verify and batched verify are wired in `src/model.rs` / `src/main.rs`; auto `ngram-mod` in exact KLSB and multi-position CUDA verify reuse implemented; TreeGraft tree runtime/CLI wiring implemented (see [SPECULATION.md](SPECULATION.md)); real-model tuning/benchmarks pending |
| KLSB gate+up pair | Implemented (CPU/CUDA pair paths) | CPU grouped/pair helper `src/cpu_moe.rs:4698`; CUDA `klsb_bf16_pair` for `gemvq2`/`gemvq2_silu` (`src/cuda/kernels.cu:9150-9205`) |
| Exact ceiling analysis / reference comparison | Pending | Pre-change measurements and reference-order parity recorded in [KLSB.md](KLSB.md) and [KLSB_FORMAT.md](KLSB_FORMAT.md); fresh real-model post-change probes are pending final integration (GPU v4 is completed) and listed in [BENCHMARKS.md](BENCHMARKS.md) and the verification plan below |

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
    attention gates/windows); Delta/conv use DFS branch-state stacks with exact FP32 kernels and path-replay commit
    (a fused CUDA tree-scan kernel remains a future optimization); pure attention commits via KV gather.
  - KLSB exact tree guard (refuses lossy verifier rows when a sidecar is attached without exact coverage, or Q4_0
    without sidecar); `SoloSpecTree` layout/`DraftSource` hooks; HIP and Vulkan explicitly reject tree verification
    (`supports_tree_verification=false`, `tree_verify_rows=0`).
  - Reported Wave 3b tests: `tree_runtime` **6**, GPU tree unit tests **5**, `spec_tree` **25**, `ops` **12**,
    `solospec` **3**.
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
  - Reported tests: `cpu_tree` **6**, bin tree **9**, bin spec **26**, `model` **58**.
- **Remaining**: MTP/DFlash/DSpark adapters; SoloSpec draft-lane LoRA/GPU scorer/head-driven k/carry, `VerifierCarry`
  integration, one-pass packed lane/sparse draft attention; fused CUDA tree scan; end-to-end distribution tests and
  real-model benchmarks.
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
- **In progress**: Qwen4Exp PLE host integration for shared helpers/token compression/row cache/prefetch/diagnostics
  and MPHF flag (`src/model.rs` has `ple_cache`/`STRATA_PLE_CACHE_MB`/`STRATA_PLE_PREFETCH`, token map and
  diagnostics wiring landing); weights `DirectRows::read_many` batch reads are also in progress. Existing `model.rs`
  PLE path remains the baseline until wiring/testing completes.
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
  - **Reported tests** (implementation work; not re-run in this docs sync): `model` **62 pass / 2 ignored**,
    `prefill` **14**, CUDA `ple_offload_cuda_pinned_and_slot_event_ordering`, `kernel_names` **606/582**, CLI parse
    **1**.
  - **Limitations**: no direct GPU gather kernel from pinned/UVA yet (staged side-stream htod to fixed slots with the
    `copy_pinned_to_slot` hook); pinned budget defaults to 0 (off); HIP and Vulkan remain on the legacy path; no real
    Qwen4 benchmark yet.
- **Queued**: deterministic host index precompute, `preadv`/disk offload, multi-rank speculative PLE prefetch beyond
  the wired candidate/tree hooks.
- **N/A**: DP/TP sharding, whole-table pinning, training-time experiments.
- Reported tests: tokenizer 5 / deepseek 35 / hy4 2 / engram_deepseek 1 / deepseek_synthetic 1 / hy4_forward 2
  (passing per implementation work; not re-run in this docs sync). Module definitions: 8 in `src/deepseek/engram.rs`,
  7 in `src/deepseek/engram_mphf.rs`, 5 in `src/tokenizer.rs`, integration `tests/engram_deepseek.rs` and
  `tests/engram_hy4.rs`. Docs retrosync for [ENGRAM.md](ENGRAM.md) is still pending.

## 4. SoloSpec

Survey of `../SoloSpec` (`C:\Users\mmeadow\Documents\Kaleidoscope quant\SoloSpec`) is complete and the native Rust
core is **Implemented** in `src/solospec.rs` + `tests/solospec.rs`: PEFT adapter_config/safetensors fail-closed
loader, GGUF module mapping and optional pinned SHA-256 checks; LiteTree head config/tensor validation; BF16
embedding shape/hash checks; CPU LiteTree scorer, projection tables and log-softmax; best-first lattice tree builder
with deterministic tie-break/FP64 cumulative scores/32-node budget; verifier carry and soft-carry embeddings; and
request-control eligibility validation. Recorded tests: **3** lib + **21** integration pass (per implementation work;
not re-run in this docs pass).

SoloSpec is a nested PyTorch/Triton research and serving patch suite with huge pinned SGLang/FlashInfer/vLLM patches
(MIT/Apache attribution in upstream `THIRD-PARTY.txt`), model-specific GB200/NVFP4/head constraints, and no linkable
library boundary; the adaptation is a native Rust/CUDA port, not patch porting. **Implemented tree/layout hooks**:
`SoloSpecTree` conversion to shared `DraftTree`/`TreeVerificationLayout` and `SoloSpecTreeDraftSource`
(`src/solospec.rs`), plus CPU/GPU tree runtime, KLSB exact guard, HIP/Vulkan reject and CLI/serve stats above.
**Runtime integration is now in progress**: `--spec-adapter`/`--spec-head` currently validate via the core loaders then fail closed;
draft-lane LoRA/GPU scorer/head-driven k/carry are not wired; MTP/DFlash/DSpark adapters are stubs; `VerifierCarry`
integration, SoloSpec request-control wiring, optional one-pass packed lane/sparse draft attention and benchmarks
(greedy identity, KLSB exact, sampled distribution, AR vs chain vs tree) remain queued. **N/A**: training/offline
value training, SGLang/FlashInfer patch porting. Full survey and plan: [SOLOSPEC.md](SOLOSPEC.md).

## 5. Verification and measurement plan

No new probes, full suites or benchmarks were run in this documentation sync; recorded test counts elsewhere in this
tracker are quoted from the completed implementation work. Record actual commands, dates, build flags
(`RUSTFLAGS="-C target-cpu=native"` for release CPU work), device, model files and results before promoting any item
to a verified release claim.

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

All commands below are targets to run from `RustingStrata/`. No suites were re-run by this docs sync; counts marked
"reported" come from the implementation work with the context given. Avoid unfiltered `cargo test --lib`
(pre-existing GPU/NVRTC tests are slow).

- **KLSB v4 / CPU exact**:
  - `cargo test --lib klsb` (format, v2/v4 decode, exact dot, fused CPU kernels, v4 round-trip/validation)
  - `cargo test --lib cpu_moe::tests` (exact CPU MoE wrappers, mixed sidecar paths, fused dispatch)
  - `cargo test --lib expert_cache` (slot layout, preload/upload validation, sidecar capacity checks)
  - `cargo test --lib model::tests::klsb` (dense/matmul/verify exactness, prefetch/worker checks)
- **Wave 2c-GPU-v4 / Wave 3a-gpu** (reported per implementation work; not re-run in this docs sync):
  Wave 2c-GPU-v4: `backend` 20 pass / 1 ignored (CUDA + Vulkan incl. `spirv_is_fresh`), `klsb` 54 pass / 3 ignored,
  `expert_cache` 14, `prefill` 14. Wave 3a-gpu: `model` 62 pass / 2 ignored, `prefill` 14, CUDA
  `ple_offload_cuda_pinned_and_slot_event_ordering`, `kernel_names` 606/582, CLI parse 1.
  Limitations: HIP runtime unvalidated (no ROCm device), Vulkan host-share unavailable, lavapipe ICD not present;
  no direct GPU gather kernel from pinned/UVA yet (staged side-stream htod to fixed slots), pinned budget default 0,
  HIP/Vulkan PLE offload legacy, no real Qwen4 PLE benchmark yet.
- **CUDA exact / Wave 2b**: reported on RTX 4070 SUPER in an isolated copy (not re-run in this docs sync):
  `klsb` 46 pass / 3 ignored, `expert_cache` 13, `prefill` 13, `backend` 17 pass / 1 ignored, `gpu_model` 23,
  `host_share` 3. Commands include `cargo test --lib klsb`, `cargo test --lib expert_cache`,
  `cargo test --lib gpu_model::prefill::tests`, `cargo test --lib gpu_model::host_share::tests`,
  `cargo test --test backend`; `cargo test --lib cuda::tests::klsb` covers unpack/decoded BF16, `klsb_bf16`, pair,
  MoE verify reuse, fused down+combine/host GEMV and grouped prefill (synthetic fixtures; requires CUDA/NVRTC).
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
- **TreeGraft / tree runtime**: `cargo test --lib spec_tree` (reported 25), `cargo test --lib ops` (reported 12),
  `cargo test --lib cpu_tree` (reported 6), `cargo test --test tree_runtime` (reported 6; CUDA parity, skips without
  a device), `cargo test --lib gpu_model::tests::tree` (reported 5 GPU unit tests), plus bin tree/spec and `model`
  filtered suites reported at 9/26/58.
- **SoloSpec**: `cargo test --lib solospec` (reported 3) and `cargo test --test solospec` (reported 21).
- **Wave 2a CPU cache/affinity (done)**: `cargo test --lib experts` (reported 7), `cargo test --lib cpu_moe`
  (reported 19), `cargo test --lib model` (reported 42), `cargo test --lib cpu_worker` (reported 10). Re-verify
  CUDA-filtered KLSB tests after the transient CUDA WIP settles. Wave 2b GPU results are listed in the CUDA
  exact / Wave 2b bullet above.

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
- Prior pre-change measurements are in [KLSB.md](KLSB.md) (GPU exact 2.05 tok/s, CPU exact 1.10 tok/s, GPU lossy Q4
  baseline 27.35 tok/s on the 4070 SUPER survey; grouped prefill CPU-miss counters) and [BENCHMARKS.md](BENCHMARKS.md).
  Those are historical pre-change evidence, not results from this pass; real-model post-change (Wave 2a/2b + v4 +
  Wave 3a-gpu PLE) benchmarks are pending final integration. The tuning/probe matrix (including PLE flags/env probes)
  is in [BENCHMARKS.md](BENCHMARKS.md).

### 5.4 Stray commit / worktree audit

- Commit `f776986` (`WIPcommit`) mixes KLSB/CPU/CUDA/expert-cache work with docs updates and should be audited and
  split before release claims. Verify each file belongs with the intended change set.
- Working tree currently has additional uncommitted source/doc edits and untracked new files (`spec_tree`,
  `solospec`, `engram`, tests and new docs). Do not assume the current tree equals `f776986`. Do not commit from this
  documentation task.
- `USAGE.md`, `ENGRAM.md` and `KLSB_FORMAT.md` are being edited by other agents; this sync did not touch them.
  This sync updated `KLSB.md` (q12h parity, compact-pool measurements, v4/GPU-v4 status), `BENCHMARKS.md`
  (compact-pool probe and pending-benchmark status), `IMPLEMENTATION.md`, `SPECULATION.md`, `SOLOSPEC.md` and the
  `README.md` links, and cross-links them.

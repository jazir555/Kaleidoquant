# Implementation tracker

Master status for the Q4/KLSB, TreeGraft, Engram/PLE and SoloSpec workstreams as of **2026-12-16**.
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

Working-tree caveat: other agents are actively editing source/tests and the existing docs. This sync only updates
`docs/IMPLEMENTATION.md`, `docs/SPECULATION.md`, `docs/ENGRAM.md`, `docs/SOLOSPEC.md` and `docs/README.md`. Existing
`docs/KLSB.md`, `docs/USAGE.md`, `docs/BENCHMARKS.md` and `docs/KLSB_FORMAT.md` have pending retrosync edits from
other agents; do not treat them as final until that retrosync lands. Untracked new files include
`src/spec_tree.rs`, `src/solospec.rs`, `src/deepseek/engram.rs`, `src/deepseek/engram_mphf.rs`,
`tests/solospec.rs`, `tests/engram_deepseek.rs`, `tests/engram_hy4.rs` and these new docs. Commit `f776986`
(`WIPcommit`) also contains prior WIP changes and still needs an audit/split; see
[Verification and measurement plan](#verification-and-measurement-plan). A transient CUDA WIP state can make
CUDA-filtered KLSB tests fail; re-verify them before treating those failures as regressions.

## Status table

| Workstream | Status | Landed evidence | Remaining / notes |
|---|---|---|---|
| CPU exact KLSB fallback: sidecar record/index prefetch ranges, Windows background prefetch, fused on-pool work-claim dispatch | Implemented | `src/klsb/experts.rs` (`expert_sidecar_ranges`, `prefetch_records`, `fill_missing`), `src/cpu_worker.rs:130-269`, `src/cpu_moe.rs:4762-5200`, `src/weights.rs:524-579` | Benchmarks and stress runs pending |
| CPU exact BF16 cache (Wave 2a): profile-aware default budget/preload, pinning, conservative budget, deferred admission, direct u16 cached reconstruct, Windows P-core affinity, cache stats | Implemented (Wave 2a) | `src/klsb/experts.rs` (`CacheStats`, `Cache`, `preload_from_profile`, `new_pinned`, probation/deferred admission, bypass paths, direct `u16` cached reconstruct), `src/main.rs:51-116,1155-1185,1292,1372,1652-1719`, `src/model.rs:120-197`, `src/cpu_worker.rs` Windows P-core affinity | Recorded tests: 7 experts / 19 cpu_moe / 42 model / 10 cpu_worker. Note transient CUDA WIP KLSB failures to re-verify. Cold-cache tuning/benchmarks pending |
| CPU exact profiler (`STRATA_KLSB_PROF=1`) | Implemented | `src/model.rs:18-171`, `src/main.rs:798-811` | Cache hit/miss counters wired via `klsb_cache_stats`; tests recorded in model suite |
| CLI/runtime defaults: chunk 64, auto ngram-mod, `--no-spec`, thread topology | Implemented | `src/main.rs:57-112,1185-1244,1652-1719`, `src/ngram.rs` | Recorded in [USAGE.md](USAGE.md) / [KLSB.md](KLSB.md) (retrosync pending); tests present |
| GPU exact BF16 decode kernels, expert BF16 slots, paired kernels, grouped prefill | Implemented (CUDA WIP follow-up) | `src/cuda/kernels.cu:8985-9450`, `src/cuda/mod.rs:1395-1460,2118-2270`, `src/expert_cache.rs:447-449`, `src/gpu_model/prefill.rs:91-151,1321-1600` | CUDA/HIP/Vulkan runtime tests not re-run in docs pass; HIP untested on NVIDIA-only hosts; see transient CUDA WIP caveat |
| GPU exact Wave 2b follow-up (prefill cache/rebasing, verify weight reuse, remaining fusions, host-share staging, swap thresholds) | In progress (KLSB CUDA WIP) | Existing grouped prefill + staged sidecar uploads (`prefill.rs:91-151,883-950,1321-1600`); active CUDA/WIP changes in tree | Remaining items listed below; re-verify CUDA KLSB tests after WIP settles |
| KLSB v4 core (q==0-aware compact records, compact lo, exceptions, u32 index, BF16 decode, mmap accounting) | In progress / largely implemented | `src/klsb.rs:29-30,288-340,626-760,1511-1637,1799-1831,2250-2325`; `src/bin/klsb_tool.rs:43-46,895-1015,1615-1865`; `src/weights.rs:558-616` | Direct BF16 reconstruct implemented; hot-path validation elimination/tiling and parent-side parity pending; tests present, not re-run here |
| KLSB v4 GPU parity and q==0 absolute-pool compression | Queued | `validated_block_range` still requires v2 (`src/klsb.rs:2080-2095`) | Vulkan/HIP/CUDA v4 parity and grouped prefill v4 queued |
| q12h-derived CPU hot-loop parity, verify tuning, ceilings | Queued (partial helpers landed) | Split anchor LUT / `lo_idx`, branchless escape gather, 32-block prefetch (`src/klsb.rs:80-130,162-240,767-838`); paired paths (`src/cpu_moe.rs:4698`, `src/cuda/kernels.cu:9148-9205`) | Full q12h CPU hot-loop parity still queued; safe-masking fast-path removal, cold-cache tiling and full ceiling comparison pending |
| TreeGraft core (`src/spec_tree.rs`, `src/ops.rs`) | Implemented | Draft tree, expansion, grafting, budgeted verification plan, greedy/sampled verify, `OnlineScheduler`; ngram adapter complete; recorded tests ngram 37 + spec_tree 19 + tree_ops 1 at adapter landing; current tree has 25 spec_tree test definitions (6 in-progress layout/target-law) | No end-to-end runtime driver/CLI yet; [SPECULATION.md](SPECULATION.md) |
| TreeGraft adapters and runtime integration | In progress / Queued | N-gram `DraftSource` adapter complete (`NgramDraftSource`, candidate APIs, newly-generated-only filters); root-aware layout/target-sampling-match/eligibility helpers in progress | MTP/DFlash/DSpark adapters, GPU/CPU runtime integration (tree-attention backend/CUDA/CPU oracle, commit/rollback), CLI/serve/calibrate flags, distribution tests/benchmarks queued |
| Engram/PLE Wave 3a/3c core: shared helpers, tokenizer compression, DeepSeek host-only fix, diagnostics, MPHF | Implemented (Wave 3a/3c core) | `src/tokenizer.rs:62-166,300-332`, `src/deepseek/engram.rs`, `src/deepseek/engram_mphf.rs`, `src/deepseek/forward.rs`, `src/hy4/forward.rs`, `tests/engram_deepseek.rs`, `tests/engram_hy4.rs` | Recorded tests: tokenizer 5 / deepseek 35 / hy4 2 / engram_deepseek 1 / deepseek_synthetic 1 / hy4_forward 2. Default colliding multi-head hash preserved; [ENGRAM.md](ENGRAM.md) |
| Engram-Nine experimental MPHF hot tier | Implemented, experimental/off by default | `src/deepseek/engram_mphf.rs`, opt-in `STRATA_ENGRAM_MPHF`; 7 unit tests present | Findings: no consistent validation-loss benefit, ~11-12% throughput cost |
| Qwen4Exp PLE host integration | In progress | `src/model.rs` PLE row cache/prefetch/diagnostics/MPHF flag and shared-helper wiring actively landing | Shared helpers/token compression/row cache/prefetch/diagnostics/MPHF flag host integration not fully verified; existing PLE path remains baseline |
| Engram/PLE GPU offload/prewarm/prefetch/graph-safe buffers | Queued | Existing host table + `random_access` hints (`src/deepseek/forward.rs:148-159`, `src/hy4/forward.rs:120-121,327-333`) | GPU offload prefetch queued; deterministic index precompute, preadv/disk offload, pinned/UVA tiles, side prefetch, fixed/double buffers, prewarm, multi-path PLE prefetch, KLSB row decode cache |
| SoloSpec integration | Survey complete; native core implemented; phases queued | `src/solospec.rs`, `tests/solospec.rs`; core tests recorded: lib 3 + integration 21 pass; [SOLOSPEC.md](SOLOSPEC.md) | Draft-lane `--spec-adapter`, GGUF/GPU binding, spec_tree integration, verifier carry/serving loop, request validation pre-stream, CPU oracle, CUDA tree attention/GDN/KV commit, CLI/serve/bench, KLSB exact guard, optional one-pass path, Vulkan/HIP fallback, benchmarks queued |
| Verification and real-model benchmarks | Queued / docs retrosync pending | Probe/suite/benchmark plan below; prior numbers in [KLSB.md](KLSB.md), [BENCHMARKS.md](BENCHMARKS.md) | Existing KLSB.md/USAGE.md/BENCHMARKS.md/KLSB_FORMAT.md retrosync pending; no new probes/benchmarks executed in this docs sync |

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
  - Cold cache-bypass row tiling and the dedicated skip-popcount=0 escape patch are not complete/verified as a
    distinct fast path; full q12h CPU hot-loop parity is still queued (see §1.5).
- **CPU BF16 cache (Wave 2a)** — **Implemented (Wave 2a; tuning/benchmarks pending)**.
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
  - Recorded Wave 2a tests: **7** `src/klsb/experts.rs` / **19** `cpu_moe` / **42** `model` / **10** `cpu_worker`
    (passing per implementation work; not re-run in docs pass). Note: transient CUDA WIP KLSB test failures should be
    re-verified after the active CUDA edits settle.
  - Memory note: exact BF16 experts are ~6.29 MB each versus ~5.95 MB Q4+sidecar, so a large anonymous cache competes
    with the OS page cache on models that exceed RAM. See [KLSB.md](KLSB.md).
- **Windows hybrid P-core default + worker affinity** — **Implemented (Wave 2a core count/P-core policy; Linux pin
  path present)**.
  - `physical_cores()` reads `GetLogicalProcessorInformationEx` on Windows; `physical_core_count_from_info` uses
    `EfficiencyClass` and returns the highest (P-core) class on hybrid CPUs (8 on an i7-12700KF instead of 12 physical
    cores) (`src/main.rs:1652-1719`). Non-hybrid buffers keep the physical count.
  - Used as default worker count for `--gpu`, `--fast-cpu` and KLSB exact runs (`src/main.rs:909-913,1230`);
    `--threads N` overrides; explicit `--threads` or calibration wins.
  - Linux `--pin` reserves the first physical core for the GPU driver thread and pins expert pool threads via
    `sched_setaffinity` (`src/cpu_worker.rs:130-139,327-361`). Windows has `windows_affinity_plan`/P-core affinity
    policy helpers and tests (`src/cpu_worker.rs:399-446,674-695`, recorded `cpu_worker` 10 tests); the Windows hybrid
    gain also comes from the P-core thread count default.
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
- **Wave2b remaining work** — **In progress / Queued (KLSB CUDA WIP follow-up)**:
  - KLSB CUDA WIP follow-up is in progress in the working tree; re-verify CUDA-filtered KLSB tests after it settles.
  - Prefill validation/rebasing cache and CPU-exact miss split/upload reduction on the grouped path (current path
    validates and stages per chunk/group; see `prefill.rs:91-151,1321-1600`).
  - Exact verify cross-token weight reuse beyond the current paired/gemv paths.
  - Remaining exact fusions: SwiGLU (`swiglu`), `sw2`, MoE down+combine.
  - KLSB host-share / on-demand pinned staging: current host-share paths are disabled or bypassed for KLSB layers
    (`src/gpu_model.rs:5619,5651` debug assertions; `src/expert_cache.rs:552-553`).
  - Responsive GPU swap thresholds and prefetch overlap on KLSB slots.
  - Base GPU host-copy reduction and GPU slot accounting/map-experts/anti-pattern tests for KLSB.
  - `STRATA_KLSB_EXPERT_BF16=0`, `STRATA_KLSB_DENSE=0`, `STRATA_KLSB_PRELOAD=1` are the current knobs; `klsb_gpu_prof`
    reports sidecar upload bytes, mapped-host fallbacks, exact launches/elems and prefill GPU/CPU expert counts
    (`src/backend.rs:8-55`).

### 1.4 KLSB v4 and core format work

Overall **In progress** (format/tool/runtime largely present; parent parity, GPU v4 and remaining optimizations
pending). Existing format notes remain in [KLSB_FORMAT.md](KLSB_FORMAT.md); `klsb_tool build` defaults to v4 and
`klsb_tool convert` defaults to v4 explicit-bitmap records unless `--v2` is passed (`src/bin/klsb_tool.rs:43-46`).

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
- **Hot-path validation elimination after validation** — **In progress**.
  - v2 AVX2 has a per-block validated bitmap that skips repeated bounds/popcount/framing checks
    (`resolve_block_avx2_cached`, `src/klsb.rs:2016-2058`).
  - v4 CPU decode validates each accessed block in `prepare_v4_block_raw`/`resolve_block_v4_span_raw`; a cached
    validated fast path analogous to v2 is not yet applied everywhere (v4 hot loop parity work).
- **Direct BF16 decode** — **Implemented**. `reconstruct_bf16_into`/`reconstruct_bf16_bits` and AVX2 v4/v2 paths
  (`src/klsb.rs:2250-2325,2762-3045`). `exact_dot_row_sidecar_v4_avx2` fuses v4 decode and reference-order dot
  (`src/klsb.rs:3408`).
- **mmap advice / RAM accounting** — **Implemented**. `advise_sidecar_mapping` requests large pages/random/dontdump
  where supported (`src/weights.rs:558-577`); `sidecar_mapped_add/sub` count read-only sidecar mappings toward the
  RAM policy and tests (`src/weights.rs:579-616`; called from `src/klsb.rs:1837-1838,1373`).
- **Parent encoder/tool/tests** — **In progress**. `klsb_tool` build/convert/verify/info supports v2+v4
  (`src/bin/klsb_tool.rs:609,895,1076,1615,2114`); CPU tests cover v4 round-trip vs v2 bit-exactness and validation
  failures (`src/klsb.rs:5538,5651`). Parent-side v4 encoder parity/cross-checks are still to be recorded; the
  working tree also has uncommitted parent files `../kaleido_accel.c` and `../streaming_kaleidoscope.py` outside this
  crate.
- **Queued**: q==0 absolute pool compression; Vulkan/HIP/CUDA v4 parity and grouped prefill v4. `validated_block_range`
  currently rejects non-v2 entries for GPU uploads (`src/klsb.rs:2088-2091`).

### 1.5 q12h-derived items

These are workstream items derived from the q12h reference comparison; status reflects only what is visible in this
tree.

| Item | Status | Evidence / note |
|---|---|---|
| CPU hot-loop parity (full q12h parity) | Queued (partial kernel helpers landed) | Full q12h CPU hot-loop parity is still queued. Partial helpers present: split anchor LUT + `lo_idx` (`src/klsb.rs:80-130`), branchless escape gather (`patch_escapes_masks_avx2`/`decode_half_v4_avx2`, `162-340`), 32-block prefetch (`prefetch_klsb_*_avx2`, `767-838`) |
| Remove safe-masking fast path | Queued / In progress | Subnormal-safe accumulation remains (`accum8_safe_avx2`, `group_needs_safe_avx2`, `src/klsb.rs:365-460`); removal must keep bit-exact subnormal/sign/NaN behavior |
| Default routing-profile preload / CPU BF16 cache | Implemented (Wave 2a) | Profile-aware default cache/preload/pinning/deferred admission/stats in `src/main.rs:51-116,1155-1185,1292,1372`; `klsb_preload_profile` in `src/model.rs:194-200`; opt out with `STRATA_KLSB_PRELOAD=0` or cache `0`; older `expert_cache.rs:636-657` path still present |
| Speculative verify tuning | In progress | CPU speculative verify and batched verify are wired in `src/model.rs` / `src/main.rs`; see [KLSB.md](KLSB.md). TreeGraft-specific tuning is separate and queued |
| KLSB gate+up pair | Implemented (CPU/CUDA pair paths present) | CPU grouped/pair helper `src/cpu_moe.rs:4698`; CUDA `klsb_bf16_pair` for `gemvq2`/`gemvq2_silu` (`src/cuda/kernels.cu:9148-9205`) |
| Exact ceiling analysis / reference comparison | Queued | Prior measurements and reference-order parity recorded in [KLSB.md](KLSB.md) and [KLSB_FORMAT.md](KLSB_FORMAT.md) (docs retrosync pending); fresh probes are in the verification plan below |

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
- **In progress**: root-aware verification layout (`TreeVerificationLayout`), target-sampling-match law
  (`tree_sampled_target_step`), and sampling eligibility (`TreeSamplingParams`/`tree_sampling_eligible`) in
  `src/spec_tree.rs:1037+` / `src/ops.rs:646-910`; current tree has 25 spec_tree test definitions (19 recorded plus 6
  in-progress layout/target-law tests).
- **Queued**: MTP/DFlash/DSpark adapters; GPU/CPU runtime integration (tree-attention backend/CUDA/CPU oracle, path
  commit/rollback including PLE/DeltaNet/QSA); CLI/serve/calibrate flags; end-to-end distribution tests and
  benchmarks.
- **N/A**: offline value-system training (no training stack; scheduler weights are loaded from external JSON), DP and
  multi-GPU scheduler work.
- Note: existing runtime speculation (ngram-mod default in KLSB mode, MTP/DFlash) uses the linear draft/verify paths;
  TreeGraft's tree driver is not yet wired into CLI/serve.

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
  and MPHF flag (existing `model.rs` PLE path remains the baseline until wiring/testing completes).
- **Queued**: GPU offload prefetch for PLE/Engram tables; deterministic host index precompute, `preadv`/disk offload,
  pinned/UVA hot tiles, side-stream prefetch, graph-safe fixed/double buffers, prewarm, speculative multi-path PLE
  prefetch, KLSB row decode cache.
- **N/A**: DP/TP sharding, whole-table pinning, training-time experiments.
- Recorded tests: tokenizer 5 / deepseek 35 / hy4 2 / engram_deepseek 1 / deepseek_synthetic 1 / hy4_forward 2
  (passing per implementation work; not re-run here). Module definitions: 8 in `src/deepseek/engram.rs`, 7 in
  `src/deepseek/engram_mphf.rs`, 5 in `src/tokenizer.rs`, integration `tests/engram_deepseek.rs` and
  `tests/engram_hy4.rs`.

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
library boundary; the adaptation is a native Rust/CUDA port, not patch porting. **Queued integration phases**:
draft-lane LoRA via separate `--spec-adapter` (not baked; verifier untouched), GGUF weight binding/GPU scorer path,
`spec_tree` `DraftSource`/verification integration, `VerifierCarry`/serving loop, request validation before
streaming, CPU tree oracle, CUDA tree attention + GDN tree/conv branching + tree KV gather/commit, decode CLI/serve/
bench stats, KLSB exact tree guard (no lossy fallback/embedding hash required), optional one-pass packed lane/sparse
draft attention, Vulkan/HIP reject/fallback, and benchmarks (greedy identity, KLSB exact, sampled distribution,
AR vs chain vs tree). **N/A**: training/offline value training, SGLang/FlashInfer patch porting. Full survey and
plan: [SOLOSPEC.md](SOLOSPEC.md).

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

All commands below are targets to run from `RustingStrata/`; results are **not yet recorded** in this pass. Avoid
unfiltered `cargo test --lib` (pre-existing GPU/NVRTC tests are slow).

- **KLSB v4 / CPU exact**:
  - `cargo test --lib klsb` (format, v2/v4 decode, exact dot, fused CPU kernels, v4 round-trip/validation)
  - `cargo test --lib cpu_moe::tests` (exact CPU MoE wrappers, mixed sidecar paths, fused dispatch)
  - `cargo test --lib expert_cache` (slot layout, preload/upload validation, sidecar capacity checks)
  - `cargo test --lib model::tests::klsb` (dense/matmul/verify exactness, prefetch/worker checks)
- **CUDA exact**: `cargo test --lib cuda::tests::klsb` (unpack/decoded BF16, `klsb_bf16`, pair, MoE, grouped
  prefill, attach/host rebasing; uses synthetic fixtures and requires a working CUDA device/NVRTC).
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
- **TreeGraft**: `cargo test --lib ngram` (recorded 37), `cargo test --lib spec_tree` (recorded 19; current tree
  also has 6 in-progress layout/target-law tests), `cargo test --lib ops::tests::tree_ops` (recorded 1).
- **SoloSpec**: `cargo test --lib solospec` (recorded 3) and `cargo test --test solospec` (recorded 21).
- **Wave 2a CPU cache/affinity**: `cargo test --lib experts` (recorded 7), `cargo test --lib cpu_moe` (recorded 19),
  `cargo test --lib model` (recorded 42), `cargo test --lib cpu_worker` (recorded 10). Re-verify CUDA-filtered KLSB
  tests after the transient CUDA WIP settles.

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
- Prior recorded measurements are in [KLSB.md](KLSB.md) (GPU exact 2.05 tok/s, CPU exact 1.10 tok/s, GPU lossy Q4
  baseline 27.35 tok/s on the 4070 SUPER survey; grouped prefill CPU-miss counters) and [BENCHMARKS.md](BENCHMARKS.md).
  Those are historical evidence, not results from this pass.

### 5.4 Stray commit / worktree audit

- Commit `f776986` (`WIPcommit`) mixes KLSB/CPU/CUDA/expert-cache work with docs updates and should be audited and
  split before release claims. Verify each file belongs with the intended change set.
- Working tree currently has additional uncommitted source/doc edits and untracked new files (`spec_tree`,
  `solospec`, `engram`, tests and new docs). Do not assume the current tree equals `f776986`. Do not commit from this
  documentation task.
- Existing docs (`docs/KLSB.md`, `USAGE.md`, `BENCHMARKS.md`, `KLSB_FORMAT.md`) are being edited by other agents:
  docs retrosync for those existing files is pending. This tracker cross-links them rather than rewriting them.

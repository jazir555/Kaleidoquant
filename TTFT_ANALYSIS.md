# TTFT Analysis - llama.cpp exact path (Q4_0 base + .klsb sidecar)

Recorded 2026-12-22 from static analysis of the working tree (no model runs; heavy runs
wait for a coordinated resource window). Scope: the llama.cpp fork only (RustingStrata is
the other agent's). Goal: time-to-first-token and decode throughput for the project's real
workload - Q4 + sidecar, bit/token-exact lossless-BF16-equivalent, MoE offload as the
inference default.

Companion files: `PORT_STATUS.md` (port ledger), `ttft_profile.ps1` (measurement harness),
`run_llama.ps1` (existing launcher pattern this harness mirrors).

## 1. How the exact path works today (evidence map)

### Activation (three modes, one runtime)

| Mode | Env / trigger | Entry | Exact compute kernel |
|---|---|---|---|
| KAL7 tile cache | `KALEIDOSCOPE_ENGRAM=<sidecar.kal7>` | `ggml_engram_init` (engram.c:272) | `ggml_vec_dot_q4_0_engram` (ggml-cpu.c:1250): acquire_row -> decode tile -> stock `ggml_vec_dot_bf16` |
| **KLSB v2 (real workload)** | `KALEIDOSCOPE_KLSB=<sidecar.klsb>` | `ggml_engram_init_klsb` (engram.c:536) via loader (llama-model-loader.cpp:1634-1642) | CPU: `ggml_vec_dot_q4_0_klsb` fused (quants.c:570), traits patched at ggml-cpu.c:1300-1304 (`vec_dot_type=BF16`). GPU: `klsb-cuda.cuh` via ggml-cuda.cu:2231 / :2355 |
| Virtual BF16 | GGUF KVs `kaleidoscope.virtual_bf16` + `kaleidoscope.virtual_map` | `ggml_engram_init_virtual` (engram.c:402) | rows served from BF16 file, stock BF16 dot (run_llama.ps1 materialization path) |

### CPU hot path per Q4 row (KLSB mode)

`ggml_vec_dot_q4_0_klsb` (quants.c:570) -> `ggml_klsb_lookup` (engram.c:835):
TLS one-entry hint (lock-free) or locked binary search -> returns a `ggml_klsb_view`
(pointers into the sidecar mmap: rec stream, idx stream, Q4 base) -> the AVX2 kernel
reconstructs exact BF16 in registers (lex-anchor LUTs, one-hot escape blends) and
accumulates with BF16 semantics. Optional expert segment cache (`klsb_seg_acquire`,
engram.c:728) is **off by default** (`g_seg_budget=0`, engram.c:219).

### GPU path (klsb-cuda.cuh, 543 lines)

- Sidecar mapped raw demand-paged: `map_ro` (klsb-cuda.cuh:128-141, comment: "demand-paged,
  never loaded into RAM wholesale"). **No prefetch anywhere.**
- `init_from_env` (:143): parses the same KLSB header; **`ver != 2` -> disabled silently**
  (:154, g_state=-1, no error message on this path).
- Dense `try_mul_mat` (:279): `ensure_device` (:203) cudaMallocs the WHOLE tensor rec+idx
  and async-uploads it once (fine for small dense tensors; would fail VRAM-wise for expert
  tensors).
- Expert decode `try_mul_mat_id` (:482): ids copied D2H (:502), `ensure_device` (:503), then
  **every used expert slab uploaded synchronously before the kernel** (:505-511), each slab
  = cudaMemcpyAsync from the demand-paged mmap (:472-476) + `cudaStreamSynchronize`.
- VRAM slab cache: budget `KLSB_VRAM_CACHE_MB` default **6 GiB** (:450). **No eviction:**
  `g_slab_bytes` only grows; on budget exhaustion `upload_slab` returns false forever for
  new experts (:469).
- Kernels: `klsb_ref_kernel` reference-order dot "matches ggml_vec_dot_q4_0_klsb bitwise"
  (:317), `klsb_mmid_kernel` per-slot slab pointers (:392), `klsb_round_f32_to_bf16` RNE +
  quiet-NaN activation rounding (:308). Per ENGRAM_NEXT_STEPS.md an end-to-end `-ngl 14`
  run was token-identical to the CPU oracle ("zero fallbacks", 1.5 prompt / 1.6 gen t/s).

### Existing I/O mitigations - and the gap

- Model GGUF: whole-file `PrefetchVirtualMemory` at mmap time (llama-model-loader.cpp:1662-1664
  `prefetch_size = -1` -> llama-mmap.cpp:839-861), disabled only for virtual mode
  (loader:1617).
- Per-slice read-ahead inside matmuls: `ggml_prefetch_range` (ggml-cpu.c:1220) called at
  ggml-cpu.c:1357 (mul_mat slice) and :1725 (mul_mat_id per-expert slice) - **covers only the
  Q4 model tensor ranges**.
- **The sidecar (63-70 GB, the LARGER read: ~8.4 bpw corrections vs 4.5 bpw base) gets no
  prefetch in any mode, on CPU or GPU.** Every rec/idx/q4 byte outside the OS cache is a
  random ~4 KB demand fault.
- `llama-moe-cache.cpp` (the `--moe-cache-mib` / `--moe-cache-cpu-share` mechanism,
  ClassLRU half-life 128 tokens): caches **model-weight** expert tensors in a GPU device
  buffer with host slot maps; grep shows **zero** klsb/engram/sidecar references - it does
  not cache sidecar reconstruction data.

## 2. Sidecar version gating (v4 cannot run today)

Runtime accepts **only version 2**: engram.c:551 (`"unsupported version %u (need v2; run
klsb_convert)"`) and klsb-cuda.cuh:154 (silent disable). KLSB_FORMAT.md: v4 is the current
producer default (q==0-aware compact records ~278 B/block vs v2 332.4 B/block, 4 B vs 8 B
index, -16% record size).

On-disk inventory (headers read 2026-12-22):

| File | ver | Size | llama.cpp runtime |
|---|---|---|---|
| `Qwen4-35B-A3B-engram.klsb` | 1 | 69.5 GB | rejected |
| `Qwen4-35B-A3B-engram.v2.klsb` | 2 | 70.4 GB | **works today** |
| `Qwen4-35B-A3B-engram.v4.klsb` | 4 | 63.3 GB | rejected |

Consequence: exact llama.cpp runs must point `KALEIDOSCOPE_KLSB` at the **v2** file. v4
runtime support (compact-record decode in engram.c + quants.c + klsb-cuda.cuh) is new
implementation work, added to `PORT_STATUS.md` item 7.

## 3. TTFT bottlenecks (ranked)

**B1 - Sidecar demand paging (critical; CPU and GPU).** First token routes 8 experts x 40
layers x 3 tensors ~ 960 expert slabs ~ 2 GB of sidecar+Q4 reads (README.md:99 measured
~2 GB/token streaming). Cold, that is random 4 KB faults at ~31 MB/s effective vs 2.53-3.6
GB/s unbuffered NVMe (todolist.md:111) - an ~80x gap; minutes vs sub-second. Warm-vs-cold
already swings throughput 5.3x on the model file alone (todolist.md:66-68). The model file
has prefetch; the sidecar has none.

**B2 - KLSB mode has no async prefetch/lookahead (CPU).** The Phase-1 scheduler (worker
ring, `engram_lookahead_locked`, PF_QUEUE_SIZE 16384) is wired only into KAL7 mode: setup at
engram.c:363-385, single enqueue call site at :1556 (KAL7 acquire_row miss path). KLSB
short-circuits at :1386 before any of it. `engram_start_workers` never runs in KLSB mode.

**B3 - GPU slab uploads are synchronous and the cache never evicts.** `try_mul_mat_id`
uploads every selected slab (each preceded by demand faults through the mmap) with
`cudaStreamSynchronize` per slab (:476) before the kernel; budget exhaustion is permanent
(no LRU, :469). First-token/prefill TTFT on GPU = fault-bound uploads, serialized.

**B4 - Caches default OFF, on stale evidence.** `KLSB_SEG_CACHE_MB` default 0 with comment
"proven slower than mmap path" (engram.c:219; the "default 20 GiB" comment at :675 is
stale). Dense pinning default OFF, "measured no gen gain" (:630-632). Both verdicts predate
any prefetch work - a cache sitting on top of sequential prefetch behaves very differently
from one competing with demand faults. Re-measure after B1/B3.

**B5 - No KLSB observability.** Counters (`g_acquire_count`, `g_hint_hits`,
`g_decode_count`, `g_seg_hits`, `engram_profile_dump`) are KAL7-only: KLSB returns at
:1386 before the counter block (:1473-1480), `g_seg_hits` is never allocated in KLSB init,
and `engram_profile_dump` no-ops without it (:1310). The only working KLSB hook is
`KLSB_TRACE` (expert touch runs, :660-670, called at :841/:898) - enough for routing-oracle
and prefetch-list analysis, not enough for hit/fill accounting.

**B6 - Exactness hazard on GPU fallback (correctness).** `ggml_cuda_mul_mat`
(ggml-cuda.cu:2231-2233) and `ggml_cuda_mul_mat_id` (:2355-2357) fall through to the
**lossy stock CUDA kernels** when the exact `try_*` returns false. Failure modes include
slab-budget exhaustion (:511), `ensure_device` cudaMalloc failure (:503), `pairs > 8192`
(:500), unregistered tensor (:496). For a registered tensor this silently computes lossy
Q4 - breaking the token-exact contract - while `log_once` prints at most one line per
tensor. (KAL7/virtual modes are CPU-side and unaffected; the hazard is KLSB+CUDA-specific.)

## 4. Optimization plan (measurement-gated phases)

**Phase A - baseline + observability (needs a window; cheap).**
- A1: run `ttft_profile.ps1` on the CPU build with the v2 sidecar, `-ngl 0`: cold vs warm
  TTFT, prompt t/s, decode t/s; capture `KLSB_TRACE` touch sequences for the oracle.
- A2: add KLSB counters (index space already exists: `g_segs` is tidx*256+expert):
  per-(tensor,expert) lookup hits/misses, seg-cache fills/evictions, and on CUDA slab
  uploads/failures; dump via `KLSB_PROFILE=<path>` at exit (mirror the KAL7 pattern).

**Phase B - prefetch (the actual TTFT lever).**
- B1: sidecar read-ahead at activation or first touch. Options, cheapest first:
  (a) per-slab sequential read-ahead when a slab is first touched (`upload_slab` /
  `klsb_seg_acquire` prefetch the whole ~2 MB slab instead of 4 KB faults);
  (b) `PrefetchVirtualMemory` over the mapping at init, mirroring the model file
  (loader:1662) - CAUTION: model (29 GB) + sidecar (70 GB) > 32 GB RAM, so whole-file
  prefetch of both thrashes; prefer (a) or staged prefetch (idx stream first, then rec);
  (c) background ReadFile streamer thread over the sidecar (the pattern ENGRAM_DESIGN.md
  describes for the model file).
- B2: generalize the KAL7 prefetch ring/workers to KLSB slab granularity (gid space
  (tidx,expert) already indexed); enqueue lookahead slabs on first row touch.
- B3: GPU - add LRU eviction to the slab cache (fixes permanent exhaustion), then overlap:
  upload a ubatch's slabs on a side stream with events, or pre-upload next-layer slabs once
  router ids exist (the moe-cache "cpu_ids/host experts" pattern is prior art in-tree).

**Phase C - caches and tuning (re-test stale verdicts with prefetch in place).**
- C1: `KLSB_SEG_CACHE_MB` re-evaluation (CPU); C2: `KLSB_VRAM_CACHE_MB` sizing + eviction
  policy (GPU); C3: dense pin re-evaluation for cold start; C4: hot-set prewarm list built
  offline from A1's `KLSB_TRACE` captures (routing is concentrated: "hot set ~12K segments"
  per engram.c:677-678; BOUNCE measured 680/10240 experts on GPU).

**Phase D - exactness guard (B6).** When `KALEIDOSCOPE_KLSB` is active and the tensor IS in
the klsb registry, a failed exact `try_*` must NOT fall through to lossy CUDA: hard-error
(or route to the CPU exact kernel). Unregistered tensors (draft models) keep the lossy
fallthrough. Small, high-value correctness fix.

## 5. Harness: `ttft_profile.ps1`

Root-level launcher mirroring `run_llama.ps1` (orphan sweep, parent-death watchdog,
timeout job) but for the KLSB exact path:
- Defaults: `Qwen4-35B-A3B-Q4_0.gguf` + `Qwen4-35B-A3B-engram.v2.klsb`, exe =
  `build-cpu\bin\llama-cli.exe` (CPU iteration build; pass `-Exe` for the CUDA build once
  rebuilt), `-t 12 --temp 0 --no-warmup -st`.
- Pre-flight: verifies exe/model exist and the sidecar header is magic `KLSB` + ver 2
  (fails fast with the on-disk version table otherwise).
- Knobs: `-Env` hashtable (e.g. `@{KLSB_SEG_CACHE_MB='8192'; KLSB_VRAM_CACHE_MB='8192'}`),
  `-TraceFile` (sets `KLSB_TRACE`), `-ExtraArgs` passthrough (GPU flags like `-ngl`,
  `-ncmoe`), `-TimeoutSec`.
- Captures: wall seconds, activation/error lines (`[engram] klsb active`, `[klsb-cuda]
  registry`, `unsupported version`, `[klsb] FATAL`, `slab_budget`/`mmid_entry` fallback
  warnings), prompt-eval ms + t/s (TTFT proxy), eval ms + t/s (decode), total ms, RAM free
  at start (cold/warm context), and appends one row per run to `ttft_results.csv`.

## 6. Open questions (answer during the window)

1. In the ENGRAM_NEXT_STEPS.md "-ngl 14, zero fallbacks" run, were expert tensors CPU
   (moe offload) or GPU slabs? Decides whether GPU TTFT work starts at B1 (host faults) or
   B3 (upload overlap/eviction).
2. v4 strategy: keep testing on v2 (exists, works) or implement v4 record support now
   (smaller sidecar = less I/O per token, but new kernel code on CPU+GPU).
3. KLSB fused-path exactness at ubatch > 1 (HOW_IT_WORKS.md verified ub 1 and 128 for the
   tier-3 Q12H file; assume same for KLSB, verify in A1 with a hash-compare run).
4. Does `--moe-cache-mib` interact correctly with KLSB-mode expert tensors at all (it
   caches model-weight tensors; the sidecar reconstruction still happens per row/slab)?

## 7. Addendum — MSVC vs GCC runtime split (found 2026-12-22 during build-speed work)

**Two engram runtimes exist, selected by CMake** (ggml-cpu/CMakeLists.txt:29-36):

- **MSVC (every build on this machine):** `engram_klsb_msvc.c` — a REAL KLSB
  implementation (registry parse, TLS-hint `ggml_klsb_lookup`, anchor LUTs,
  `acquire_row` via `klsb_decode_range`, log line `[engram] klsb(msvc) active`).
  KAL7 tile cache, virtual mode, the Phase-1 prefetch scheduler, the expert
  segment cache, dense pinning, tracing and counters are **inactive stubs** there
  (engram.c needs GCC-only `__int128`/`__atomic_*`). Activation logs `klsb(msvc) active`,
  not `klsb active`.
- **Non-MSVC (GCC/Clang):** `engram.c` + `kaleido_accel.c` — the full runtime
  described in sections 1/3 above.

Corrections to this document:

- All engram.c line references in §1/§3 describe the **GCC path**. On this machine the
  runtime is engram_klsb_msvc.c (241 lines): §3-B1 (sidecar demand paging, zero prefetch)
  and §3-B3 (GPU sync uploads) hold for BOTH paths; §3-B2/B4/B5 (scheduler, cache knobs,
  counters) are GCC-path facts — the MSVC path has **no** scheduler, **no** segment cache
  (KLSB_SEG_CACHE_MB is inert here), **no** trace, **no** counters at all.
- KAL7 (`KALEIDOSCOPE_ENGRAM`) and virtual modes return -1 under MSVC builds
  (engram_klsb_msvc.c:228-229) → **KLSB is the only exact mode that runs on this
  machine**, consistent with the stated real workload.
- **Phase B prefetch work must target `engram_klsb_msvc.c` + the quants.c fused kernel
  (+ `klsb-cuda.cuh` for GPU)** on this machine. Alternative: port engram.c to MSVC
  (blocker is `__int128`; atomics exist as InterlockedXxx intrinsics) to regain the
  scheduler/cache/observability infrastructure.
- `ttft_profile.ps1` activation pattern fixed to match `klsb(msvc) active`.
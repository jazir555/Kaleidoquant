# A6 - MoE / weights / memory partition audit (RustingStrata -> llama.cpp)

Read-only audit. Baseline `6545e81`. RustingStrata reference is read-only and was not modified.
Scope (exhaustive): `RustingStrata/src/{cpu_moe.rs, cpu_worker.rs, cpu_tree.rs, expert_cache.rs, memory.rs, weights.rs}`.
llama.cpp equivalents searched in `llama.cpp/src` (esp. `llama-moe-cache.{h,cpp}`, `llama-model-loader.cpp`,
`llama-mmap.cpp`, `llama-context.cpp`, `llama-adapter.cpp`), `llama.cpp/common/arg.cpp`,
`llama.cpp/ggml/src/ggml-cpu` (threadpool, engram KLSB runtime) and `llama.cpp/ggml/src/ggml-cuda`.

Status legend: EQUIV = an equivalent mechanism exists; PARTIAL = some of it exists; MISSING = nothing comparable.
Recommendation: PORT / EQUIVALENT-EXISTS / SKIP(reason). Impact tags: TTFT, DEC = decode throughput,
RAM/VRAM, CORR = correctness/determinism.

Architecture note: RustingStrata splits MoE work between the GPU and a dedicated CPU expert worker over a
host-mapped mailbox (`cpu_worker.rs`), with a VRAM expert cache that has a persistent routing profile
(`expert_cache.rs`). llama.cpp instead keeps expert weights in host memory and either (a) computes misses in the
same graph on the CPU backend with a `cpu_share` fraction, or (b) copies hot experts into device banks driven by a
CRF/class-LRU (`llama-moe-cache.cpp`), plus the engram KLSB runtime for exact sidecar reads (`ggml-cpu/engram.c`).
So the *policy* ideas are comparable even where the plumbing is not.

Item count: 101 (M 8, W 31, X 31, U 16, K 13, T 2).

---

## 1. memory.rs - host RAM budgeting (8 items)

| # | Feature | RustingStrata entry point | Mechanism | Impact | llama.cpp equivalent | Rec |
|---|---------|---------------------------|-----------|--------|----------------------|-----|
| M1 | Physical RAM with cgroup limit | `RustingStrata/src/memory.rs:8-37`, `memory.rs:72-83` | Linux MemTotal, capped by the process cgroup's `memory.max` (walks up v2 hierarchy, falls back to v1); Windows `GlobalMemoryStatusEx` | RAM | EQUIV: cgroup-aware available memory in `llama.cpp/src/llama-moe-cache.cpp:344-345` | EQUIVALENT-EXISTS |
| M2 | Available RAM | `RustingStrata/src/memory.rs:40-67` | MemAvailable / `ullAvailPhys` | RAM | EQUIV: `llama.cpp/src/llama-moe-cache.cpp:345` | EQUIVALENT-EXISTS |
| M3 | Usable cap = max_ram or total-margin | `RustingStrata/src/memory.rs:260-266` | Explicit `--max-ram` wins, else total minus safety margin | RAM | PARTIAL: device free/total queried in `llama.cpp/src/llama-moe-cache.cpp:1062`; explicit cap is CLI-level (`--moe-cache-mib`, `llama.cpp/common/arg.cpp:2765-2773`) | EQUIVALENT-EXISTS |
| M4 | Working-set cap from env | `RustingStrata/src/memory.rs:90-112`, `memory.rs:114-138` | `STRATA_WS_CAP_MB` sets the process max working set (`SetProcessWorkingSetSizeEx`, soft cap) | RAM | MISSING as a cap: llama.cpp only *grows* the WS quota to satisfy mlock (`llama.cpp/src/llama-mmap.cpp:988-1001`) | PORT |
| M5 | WS cap floored at resident arena | `RustingStrata/src/memory.rs:94-112` | Never cap below arena bytes, else the OS trims anonymous arena pages to the pagefile and every expert read re-faults | RAM/CORR | MISSING | PORT (same family as M4) |
| M6 | Bounded-memory mode predicate | `RustingStrata/src/memory.rs:140-152` | Mapped footprint (GGUF+sidecar+tier) > 2x available RAM engages pacing | DEC/RAM | MISSING | PORT |
| M7 | Thread cap in bounded mode | `RustingStrata/src/memory.rs:154-168` | 2 concurrent token threads when > 4x available, 4 when > 2x, else unbounded | DEC | MISSING | PORT |
| M8 | Working-set governor thread | `RustingStrata/src/memory.rs:170-258` | 4 s tick, measures true WS, when 25% over target sets quota to target = arena + extra + 6 GiB (env can only tighten, never below arena + 2 GiB) | RAM | MISSING as a periodic governor; one-shot `SetProcessWorkingSetSize` in `llama.cpp/src/llama-mmap.cpp:997` | PORT |

---

## 2. weights.rs - tensor views, mmap advice, file preload, table reads (31 items)

| # | Feature | RustingStrata entry point | Mechanism | Impact | llama.cpp equivalent | Rec |
|---|---------|---------------------------|-----------|--------|----------------------|-----|
| W1 | Tensor views over mmapped GGUF, `expert()` slicing | `RustingStrata/src/weights.rs:10-21`, `weights.rs:140-145` | Zero-copy rows over the mapping; a 3-D expert tensor sliced per expert | RAM | EQUIV: ggml tensor views / `llama_model` | EQUIVALENT-EXISTS |
| W2 | Rayon matvec + row-outer L2-blocked matmul | `RustingStrata/src/weights.rs:47-101` | Each weight row decoded once for all tokens, rows blocked to fit L2 | DEC | EQUIV: ggml-cpu mul_mat blocking (`llama.cpp/ggml/src/ggml-cpu/ggml-cpu.c`) | EQUIVALENT-EXISTS |
| W3 | Strip-mined SGEMM for many tokens | `RustingStrata/src/weights.rs:103-138` | Row band sized to ~8-16 MB L3, token block, via `sgemm_nt` | DEC | EQUIV: ggml-cpu GEMM path | EQUIVALENT-EXISTS |
| W4 | Canonical BF16 matvec | `RustingStrata/src/weights.rs:52-58` | BF16-rounded x, 32-lane tree, scale after tree, bit-identical to KLSB exact matvec | CORR | PARTIAL: engram exact BF16 row reconstruction `llama.cpp/ggml/src/ggml-cpu/engram.h:28-31` | SKIP (product exactness semantics) |
| W5 | Weight registry, aliases, qkv split, physical layer map | `RustingStrata/src/weights.rs:169-347` | Synthesises derived tensors (SSM beta/alpha), maps logical to physical layers | TTFT | EQUIV: tensor mapping in `llama.cpp/src/llama-model.cpp` | EQUIVALENT-EXISTS |
| W6 | PTQ1_0 in-place repack | `RustingStrata/src/weights.rs:361-385` | Repacks PTQ1_0 rows to a kernel-friendly layout at load | DEC | MISSING by format (llama.cpp has no PTQ family; it has its own repack, `llama.cpp/ggml/src/ggml-cpu/repack.cpp`) | SKIP (format-specific) |
| W7 | Bake LoRA into weights | `RustingStrata/src/weights.rs:410-466` | Applies LoRA factors to tensors once, with an availability check | TTFT/DEC | PARTIAL: LoRA applied per graph in `llama.cpp/src/llama-adapter.cpp:138-140` | SKIP (runtime apply is llama.cpp's design) |
| W8 | Quant-type validation per tensor | `RustingStrata/src/weights.rs:467-482` | Rejects unsupported types before compute | CORR | EQUIV: type checks in `llama.cpp/src/llama-model-loader.cpp` | EQUIVALENT-EXISTS |
| W9 | `madvise` wrapper | `RustingStrata/src/weights.rs:483-489` | Thin portable madvise | RAM | EQUIV: `llama.cpp/src/llama-mmap.cpp:728-756` | EQUIVALENT-EXISTS |
| W10 | mlock experts only | `RustingStrata/src/weights.rs:490-516` | `STRATA_MLOCK_EXPERTS` mlocks just the expert tensors (Linux) instead of the whole model | RAM/DEC | PARTIAL: whole-model mlock load mode (`llama.cpp/src/llama-model.cpp:1862`) and MoE host pins (`llama.cpp/src/llama-moe-cache.cpp:1281-1297`) | EQUIVALENT-EXISTS |
| W11 | Trim working set | `RustingStrata/src/weights.rs:518-529` | One-shot working-set trim | RAM | EQUIV: `llama.cpp/src/llama-mmap.cpp:988-1001` | EQUIVALENT-EXISTS |
| W12 | Process affinity mask | `RustingStrata/src/weights.rs:531-551` | Pins the process to a CPU mask | DEC | EQUIV: `llama.cpp/ggml/src/ggml-cpu/ggml-cpu.c:2482-2522`, `--cpu-mask` `llama.cpp/common/arg.cpp:1529` | EQUIVALENT-EXISTS |
| W13 | `will_need` range prefetch | `RustingStrata/src/weights.rs:552-580` | Windows `PrefetchVirtualMemory`, else `MADV_WILLNEED` in 128 KiB chunks | DEC/TTFT | EQUIV: `llama.cpp/src/llama-mmap.cpp:741-746`, `llama-mmap.cpp:841-856` | EQUIVALENT-EXISTS |
| W14 | Sidecar mapping advice | `RustingStrata/src/weights.rs:582-607` | `MADV_HUGEPAGE` + `MADV_RANDOM` + `MADV_DONTDUMP` on the sidecar mapping at attach | RAM/DEC | PARTIAL: `MADV_RANDOM` only (`llama.cpp/src/llama-mmap.cpp:747`, `llama-mmap.cpp:750`); no HUGEPAGE/DONTDUMP | PORT (one-time advice, cheap) |
| W15 | Mapped/sidecar byte accounting | `RustingStrata/src/weights.rs:582-645` | Atomic counters of mapped bytes feed `fits_ram` and logs | RAM | PARTIAL: MoE cache memory breakdown `llama.cpp/src/llama-moe-cache.cpp:1737-1753` | EQUIVALENT-EXISTS |
| W16 | `fits_ram` gate | `RustingStrata/src/weights.rs:646-658` | mapped + 4 GiB <= RAM budget (cached budget), `STRATA_PRELOAD` override | RAM | PARTIAL: memory-fit pass referenced at `llama.cpp/src/llama-model-loader.cpp:1523`, device memory at `llama-moe-cache.cpp:1062` | EQUIVALENT-EXISTS |
| W17 | Network-fs detection | `RustingStrata/src/weights.rs:660-674` | Parses mountinfo, flags cifs/smb/nfs/9p/fuse; disables mmap preload and arena reads there (`RustingStrata/src/gguf.rs:297`, `gguf.rs:512`) | TTFT/CORR | MISSING (only an NFS/FUSE comment in `llama.cpp/src/file-lock.cpp:118`) | PORT (prevents hopeless preloads) |
| W18 | btrfs compression warning | `RustingStrata/src/weights.rs:676-722` | If model > RAM and mount compresses, warn; checks `chattr +m/+C` via FS_IOC_GETFLAGS to suppress | DEC | MISSING | PORT (cheap advisory, issue #168 evidence) |
| W19 | Table read mode policy | `RustingStrata/src/weights.rs:724-838` | Pread / O_DIRECT / Mmap; Auto = direct when model does not fit RAM and fs is ZFS; direct disables prewarm and PLE preload | DEC/TTFT | PARTIAL: `llama_file` O_DIRECT support `llama.cpp/src/llama-mmap.cpp:421`, lazy tensors `llama.cpp/src/llama-model-loader.h:70` | PORT (policy, not the plumbing) |
| W20 | fadvise prewarm | `RustingStrata/src/weights.rs:850-920` | `posix_fadvise(WILLNEED)` in 16 MiB chunks | TTFT | EQUIV: `llama.cpp/src/llama-mmap.cpp:741-746` | EQUIVALENT-EXISTS |
| W21 | Direct row reader | `RustingStrata/src/weights.rs:922-1217` | O_DIRECT positioned reads, coalesced spans via preadv, EOF/overflow handling | DEC | PARTIAL: lazy read `llama.cpp/src/llama-model-loader.cpp:1199-1228`; O_DIRECT file `llama-mmap.cpp:421` | PORT (batched span read) |
| W22 | Preload thread count | `RustingStrata/src/weights.rs:1373-1400` | Default 4 threads (env override) for background file preload | TTFT | MISSING: llama.cpp relies on kernel `MAP_POPULATE` (`llama.cpp/src/llama-mmap.cpp:721`) | PORT |
| W23 | Background file preload | `RustingStrata/src/weights.rs:1402-1492` | 2 MiB pieces, 1 MiB buffers, cancel handle and a permit so preload does not outlive its use | TTFT | MISSING (synchronous populate at mapping) | PORT |
| W24 | Post-map WILLNEED preload | `RustingStrata/src/weights.rs:1494-1560` | One thread per CPU, 2 MiB pieces, MADV_WILLNEED | TTFT | EQUIV: `llama.cpp/src/llama-mmap.cpp:741-746` | EQUIVALENT-EXISTS |
| W25 | `preloaded()` readahead gate | `RustingStrata/src/weights.rs:1596-1612` | Stops extra readahead once everything is queued | DEC | MISSING (tied to W22/W23) | SKIP (only meaningful with W22) |
| W26 | `cold()` | `RustingStrata/src/weights.rs:1614-1622` | `MADV_DONTNEED` (or `MADV_COLD` with `STRATA_COLD_KEEP`) on pages now on GPU, only when model > RAM | RAM/DEC | MISSING | PORT |
| W27 | `random_access()` | `RustingStrata/src/weights.rs:1624-1632` | `MADV_RANDOM` on a sparsely-read table stops readahead pollution | RAM | EQUIV: `llama.cpp/src/llama-mmap.cpp:747`, `llama-mmap.cpp:750` (lazy ranges / NUMA) | EQUIVALENT-EXISTS |
| W28 | `drop_cached()` | `RustingStrata/src/weights.rs:1634-1640` | `MADV_PAGEOUT` (else `cold`), `STRATA_NO_PAGEOUT` off switch | RAM/DEC | MISSING | PORT (key for >RAM models) |
| W29 | Prefetch thread, bounded queue | `RustingStrata/src/weights.rs:1642-1679` | Background `will_need` in order; queue of 64 batches, drops on overflow (hint only), thread below normal priority | DEC | PARTIAL: engram prefetch threads `llama.cpp/ggml/src/ggml-cpu/engram.c:381`; MoE reader `llama-moe-cache.cpp:411-530` | PORT (bounded, low-prio hint queue) |
| W30 | 16-accumulator dot | `RustingStrata/src/weights.rs:1681-1689` | 16 independent partial sums so the compiler vectorises | DEC | EQUIV: `ggml_vec_dot_f32` | EQUIVALENT-EXISTS |
| W31 | Register-blocked SGEMM-NT | `RustingStrata/src/weights.rs:1691-1930` | 4x4 AVX-512F / 3x3 AVX2+FMA kernels | DEC | EQUIV: ggml-cpu GEMM | EQUIVALENT-EXISTS |

---

## 3. expert_cache.rs - VRAM expert cache, pools, profile, prefill protection (31 items)

| # | Feature | RustingStrata entry point | Mechanism | Impact | llama.cpp equivalent | Rec |
|---|---------|---------------------------|-----------|--------|----------------------|-----|
| X1 | Size-classed expert pools, 3 matrices per slot | `RustingStrata/src/expert_cache.rs:1-3`, `expert_cache.rs:74-84`, `expert_cache.rs:908-913` | Experts with equal byte size share a slot pool; one slot holds gate/up/down back to back (16 B aligned); per-layer id->slot table | VRAM | EQUIV: device banks per tensor group `llama.cpp/src/llama-moe-cache.cpp:884-896`, `llama-moe-cache.cpp:1146-1159` | EQUIVALENT-EXISTS |
| X2 | Sidecar sections inside a slot | `RustingStrata/src/expert_cache.rs:73-84`, `expert_cache.rs:975-997` | KLSB index + record capacity appended per matrix in the slot | VRAM | EQUIV: KLSB sidecar views `llama.cpp/ggml/src/ggml-cpu/engram.h:33-46` | EQUIVALENT-EXISTS |
| X3 | Pool split at 2 GiB | `RustingStrata/src/expert_cache.rs:892`, `expert_cache.rs:943` | New pool when `(count+n)*slot > MAX_POOL_FULL_BYTES` | VRAM | MISSING (ggml buffers have no such limit needed) | SKIP (RustingStrata allocator constraint) |
| X4 | Validated-upload cache | `RustingStrata/src/expert_cache.rs:179-228`, `expert_cache.rs:244-319` | 64 MiB LRU of validated (rec range, rebased idx) keyed by pointer/length/fingerprint; `STRATA_KLSB_UPLOAD_CACHE_MB` | DEC | MISSING: engram segment cache exists but is off by default (`llama.cpp/ggml/src/ggml-cpu/engram.c:219`) | PORT |
| X5 | DMA staging ring | `RustingStrata/src/expert_cache.rs:494-565` | Async H2D through a pinned slot ring with main-queue events; bounded mode forces the ring only | DEC | EQUIV: async sets + backend events `llama.cpp/src/llama-moe-cache.cpp:456`, `llama-moe-cache.cpp:520`, `llama-moe-cache.cpp:677-704` | EQUIVALENT-EXISTS |
| X6 | Page advice after placement | `RustingStrata/src/expert_cache.rs:600-603` | Uploaded expert pages become `MADV_PAGEOUT` (hot) or `MADV_COLD` (cold) | RAM/DEC | MISSING | PORT |
| X7 | Slot split by largest remainder | `RustingStrata/src/expert_cache.rs:616-643` | Floor per pool then leftover slots to largest fractional remainders | VRAM | EQUIV: slot loop to budget `llama.cpp/src/llama-moe-cache.cpp:1093-1097` | EQUIVALENT-EXISTS |
| X8 | Allocation retry with 2% shrink | `RustingStrata/src/expert_cache.rs:658-685`, `expert_cache.rs:1624-1638` | Retry smaller after a refused pool allocation; free figure used only when > 2% below failed size | VRAM/TTFT | MISSING: llama.cpp throws on allocation failure | PORT (graceful degradation) |
| X9 | Host block allocator for evicted slots | `RustingStrata/src/expert_cache.rs:686-728` | First-fit with coalescing over a host buffer | RAM | MISSING (only exists as part of X20/X21) | PORT (with X20/X21) |
| X10 | Dual-timescale routing counts | `RustingStrata/src/expert_cache.rs:13-15`, `expert_cache.rs:1528-1529` | Short counts decay 0.95 per adapt (every 8 tokens), long counts 0.999 | DEC | EQUIV: CRF with 128-token half-life, retained across evictions `llama.cpp/src/llama-moe-cache.cpp:43-48`, `llama-moe-cache.cpp:141-150` | EQUIVALENT-EXISTS |
| X11 | Steady-state count scaling | `RustingStrata/src/expert_cache.rs:1013-1016` | Profile counts normalised so early tokens do not over-move placement | DEC | MISSING (profile-related) | PORT (with X12) |
| X12 | Routing profile persistence | `RustingStrata/src/expert_cache.rs:792-805`, `expert_cache.rs:1594-1622` | Per-model f32 file of long-term counts, merged across device caches, loaded at start | TTFT/DEC | MISSING (only `LLAMA_MOE_CACHE_TRACE` dump, `llama.cpp/src/llama-moe-cache.cpp:1081-1087`) | PORT (P0) |
| X13 | `STRATA_FIXED_EXPERTS` | `RustingStrata/src/expert_cache.rs:1003` | Ignore the saved profile (reproducible placement) | CORR | MISSING | PORT (trivial) |
| X14 | Zero-copy expert mapping | `RustingStrata/src/expert_cache.rs:806-876`, `expert_cache.rs:1018-1031` | `STRATA_MAP_EXPERTS`: register the mmap and read experts in place through the GPU instead of duplicating them in VRAM | VRAM | PARTIAL: host registration `llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu:3970-3994`, MoE pins `llama.cpp/src/llama-moe-cache.cpp:1281-1297` | PORT (medium) |
| X15 | Mapping vs LoRA/override gating | `RustingStrata/src/expert_cache.rs:868-876` | Mapping only when no LoRA and no explicit expert size | CORR | MISSING (same item as X14) | PORT |
| X16 | Hottest-first fill | `RustingStrata/src/expert_cache.rs:1075-1139` | Fill order by heat (counts + 0.01 long), readahead in that order | TTFT | PARTIAL: no profile-ordered fill; page advice absent (`llama.cpp/src/llama-moe-cache.cpp` fills on demand) | PORT (with X6/X12) |
| X17 | Bounded-mode fill pacing | `RustingStrata/src/expert_cache.rs:1095-1137` | Token bucket 512 MiB/s of placed slots, prefetch batch skipped | DEC/RAM | MISSING | PORT |
| X18 | KLSB CPU-tier preload from profile | `RustingStrata/src/expert_cache.rs:1140-1162` | Warms the host expert cache in descending profile frequency (skips VRAM-served matrices) | TTFT | PARTIAL: engram profile hook `llama.cpp/ggml/src/ggml-cpu/engram.c:240`, pin budget `engram.c:203-204` | PORT (with X12) |
| X19 | Runtime pool resize | `RustingStrata/src/expert_cache.rs:1166-1183` | Free pools, reallocate to a new budget, refill | VRAM | MISSING (llama.cpp sizes at context creation) | SKIP (context re-creation covers it) |
| X20 | Prefill host cache | `RustingStrata/src/expert_cache.rs:1189-1208` | Reserve pinned host RAM to hold slots evicted for the prefill buffer | VRAM/RAM | MISSING | PORT (medium) |
| X21 | `fit_below`: trade slots for prefill buffer | `RustingStrata/src/expert_cache.rs:1210-1341` | Evict coldest slots to host until pools end below a limit, move last slot into the hole, then restore hottest after prefill | VRAM | MISSING | PORT (medium, complex) |
| X22 | Fully-resident fast path | `RustingStrata/src/expert_cache.rs:1414-1416` | Skips worker, mailbox and adapt when every expert is resident | DEC | EQUIV (implicit): every lookup hits, `llama.cpp/src/llama-moe-cache.cpp:1402-1414` | EQUIVALENT-EXISTS |
| X23 | Working-set byte logging | `RustingStrata/src/expert_cache.rs:1421-1428` | Per-layer active set and per-token read bytes | - | EQUIV: slots "tokens worth" log `llama.cpp/src/llama-moe-cache.cpp:1267-1274` | EQUIVALENT-EXISTS |
| X24 | Slot L2 prefetch after swap | `RustingStrata/src/expert_cache.rs:1430-1435`, `expert_cache.rs:1577-1589` | After tables sync, a kernel hints the swapped-in expert lines into L2 (skipped if active set exceeds L2) | DEC | MISSING: only per-dot prefetch inside kernels (`llama.cpp/ggml/src/ggml-cuda/common.cuh:138-140`, `ggml-cuda/mmvq.cu:865-876`, `ggml-cuda/mmq-few.cu:784-794`) | PORT |
| X25 | Record routing | `RustingStrata/src/expert_cache.rs:1437-1448` | Bumps short and long counts (prompt counts separately) | DEC | EQUIV: `plan()` use() `llama.cpp/src/llama-moe-cache.cpp:232-243` | EQUIVALENT-EXISTS |
| X26 | Prefill protection | `RustingStrata/src/expert_cache.rs:1450-1491` | After prefill the prompt routing blends at 25% of steady state and swaps at most 10% of slots; `STRATA_PREFILL_PROTECT=1/0/strict`; decode counts restored | DEC | MISSING | PORT |
| X27 | Cold-expert ordering | `RustingStrata/src/expert_cache.rs:1493-1500` | Non-resident experts sorted by heat | DEC | EQUIV: LRU head order `llama.cpp/src/llama-moe-cache.cpp:164-171` | EQUIVALENT-EXISTS |
| X28 | Next-layer expert readahead | `RustingStrata/src/expert_cache.rs:1502-1521` | Top-k hottest non-resident experts of layer i+1 queued as mmap ranges while layer i computes | DEC | MISSING | PORT |
| X29 | Swap admission thresholds | `RustingStrata/src/expert_cache.rs:770-785`, `expert_cache.rs:1523-1531` | Swap only when hot > ratio*cold + bias (`STRATA_ADAPT_RATIO/BIAS`, defaults 1.2/1.0); decay then swap | DEC | EQUIV: victim/CRF comparison `llama.cpp/src/llama-moe-cache.cpp:173-196` | EQUIVALENT-EXISTS |
| X30 | Bounded-mode swap byte budget | `RustingStrata/src/expert_cache.rs:1533-1545` | Cap 128 MiB staged per adapt burst, across pools | DEC | MISSING | PORT |
| X31 | Profile save guards | `RustingStrata/src/expert_cache.rs:1594-1610` | Do not write when nothing was recorded or `STRATA_FREEZE_ADAPT=1` (determinism) | CORR | MISSING | PORT (with X12) |

---

## 4. cpu_worker.rs - CPU expert worker, mailbox, affinity, waits (16 items)

| # | Feature | RustingStrata entry point | Mechanism | Impact | llama.cpp equivalent | Rec |
|---|---------|---------------------------|-----------|--------|----------------------|-----|
| U1 | Mailbox word layout, flags on own cache lines | `RustingStrata/src/cpu_worker.rs:14-26` | REQ/NTOK/SKIP/VERDICT/DONE/IDS at fixed word offsets | DEC | MISSING as such; llama.cpp splits the graph instead (`llama.cpp/src/llama-moe-cache.cpp:1694-1708`) | SKIP (split architecture) |
| U2 | Max tokens per request TMAX=17 | `RustingStrata/src/cpu_worker.rs:25-26` | 1 decode + up to 16 draft tokens | DEC | EQUIV: `max_batch = 32` `llama.cpp/src/llama-moe-cache.cpp:924` | EQUIVALENT-EXISTS |
| U3 | Tail skip by rank | `RustingStrata/src/cpu_worker.rs:28-69` | `--tail-skip R`: a CPU expert every token ranks >= R is neither read nor computed; weight dropped, not rescaled; counters reported at end | DEC | MISSING | PORT (opt-in, off by default) |
| U4 | Mailbox sizing and stride | `RustingStrata/src/cpu_worker.rs:85-103` | ids/weights/slots + per-token activations/results/partials, 16 B aligned | DEC | MISSING (architecture) | SKIP |
| U5 | Worker runs on its own pool | `RustingStrata/src/cpu_worker.rs:144-157` | The mailbox loop runs inside `pool.install` so expert passes start at once | DEC | EQUIV: ggml-cpu threadpool `llama.cpp/ggml/src/ggml-cpu/ggml-cpu.c:509-600` | EQUIVALENT-EXISTS |
| U6 | `--pin` affinity | `RustingStrata/src/cpu_worker.rs:147-156`, `cpu_worker.rs:383-546` | Linux: one thread per physical core except the first (GPU driver spins there); Windows: hybrid-aware P-core selection, priority boost | DEC | PARTIAL: affinity/priority exist `llama.cpp/ggml/src/ggml-cpu/ggml-cpu.c:2482-2522`, `ggml-cpu.c:2844-2917`, `--cpu-mask` `llama.cpp/common/arg.cpp:1529`; no hybrid P-core detection | PORT (hybrid selection) |
| U7 | Sequence channel | `RustingStrata/src/cpu_worker.rs:136`, `cpu_worker.rs:339-344`, `cpu_worker.rs:599-605` | mpsc seq per token; Drop stops and joins | DEC | MISSING (architecture) | SKIP |
| U8 | Skip logic on newer sequence | `RustingStrata/src/cpu_worker.rs:171-186`, `cpu_worker.rs:548-553` | If the GPU moved on (newer seq on first MoE layer), skip stale layers instead of hanging | CORR | MISSING (architecture) | SKIP |
| U9 | SeqCst fences around WC mailbox | `RustingStrata/src/cpu_worker.rs:187-189`, `cpu_worker.rs:325-331` | mfence orders write-combining loads/stores (Vulkan BAR) | CORR | MISSING (no WC mailbox in llama.cpp) | SKIP |
| U10 | Streaming loads from WC memory | `RustingStrata/src/cpu_worker.rs:587-597` | `_mm_stream_load_si128` fetches whole lines from the BAR | DEC | MISSING | SKIP |
| U11 | Miss prefetch policy | `RustingStrata/src/cpu_worker.rs:160-164`, `cpu_worker.rs:201-242` | Prefetch missed expert ranges, skipping KLSB-cached and tier-served experts; >2 tokens uses direct will_need except Windows | DEC | PARTIAL: same family as W29/X28 | PORT (policy, with W29) |
| U12 | Verify multi-token miss rows | `RustingStrata/src/cpu_worker.rs:243-324` | Per-token miss rows in routed order plus partials for the combine | CORR | EQUIV: native batched graph execution | EQUIVALENT-EXISTS |
| U13 | Done wait + verdict reopen | `RustingStrata/src/cpu_worker.rs:362-373` | 50 us poll, detects a dead worker, resets verdict | CORR | MISSING (architecture) | SKIP |
| U14 | Busy-time accounting | `RustingStrata/src/cpu_worker.rs:331`, `cpu_worker.rs:375-376` | Nanoseconds the worker spent computing | - | EQUIV: MoE cache stats `llama.cpp/src/llama-moe-cache.cpp:917-922`, `llama-moe-cache.cpp:1602-1619` | EQUIVALENT-EXISTS |
| U15 | Request wait: spin then nap | `RustingStrata/src/cpu_worker.rs:379-381`, `cpu_worker.rs:555-564` | Spin 2 ms, then 50 us naps so a request that never comes costs no core | DEC | EQUIV: threadpool polling level `--poll` `llama.cpp/common/arg.cpp:1566`, barrier spin `llama.cpp/ggml/src/ggml-cpu/ggml-cpu.c:604-640` | EQUIVALENT-EXISTS |
| U16 | Hot request wait | `RustingStrata/src/cpu_worker.rs:566-585` | One thread waits, others spin up to 2 ms so the pool is awake for the passes (~12 us/layer saved) | DEC | PARTIAL: `--poll` wakes threads, no hot-wait handshake | SKIP (architecture micro-opt) |

---

## 5. cpu_moe.rs - expert execution, kernel batching, pool dispatch (13 items)

| # | Feature | RustingStrata entry point | Mechanism | Impact | llama.cpp equivalent | Rec |
|---|---------|---------------------------|-----------|--------|----------------------|-----|
| K1 | Q8K activation quant, GPU decode layout | `RustingStrata/src/cpu_moe.rs:14-20`, `cpu_moe.rs:39-66` | Per-32 group int8 with scales matching the GPU quant8 layout | DEC | EQUIV: ggml-cpu quantize_row_q8_K and vec_dot | EQUIVALENT-EXISTS |
| K2 | Const-generic multi-token integer dots | `RustingStrata/src/cpu_moe.rs:756-1067` | dot4/dot8/dot16 share one decoded row across tokens; x8 row tiles | DEC | EQUIV: ggml-cpu vec_dot_*_4/8/16 | EQUIVALENT-EXISTS |
| K3 | KLSB exact expert batch | `RustingStrata/src/cpu_moe.rs:4862-4872`, `cpu_moe.rs:5229-5233` | Group pairs by expert, gate/up then down with a thread-local workspace | CORR/DEC | EQUIV: engram KLSB kernels `llama.cpp/ggml/src/ggml-cpu/engram.h:33-46` | EQUIVALENT-EXISTS |
| K4 | Thread-count chunk heuristics | `RustingStrata/src/cpu_moe.rs:4968` | 8 rows per chunk at k>=32, 32 at k<=2, else 16 | DEC | MISSING (ggml has its own chunking, `llama.cpp/ggml/src/ggml-cpu/ggml-cpu.c:210-211`) | SKIP (kernel-internal tuning) |
| K5 | Spare-core-aware dispatch | `RustingStrata/src/cpu_moe.rs:5328-5337` | `rayon::broadcast` when a logical CPU is spare, else a work-queue par_iter so a descheduled thread cannot stall a barrier | DEC | MISSING: ggml uses static splits + barriers (`llama.cpp/ggml/src/ggml-cpu/ggml-cpu.c:604-640`) | PORT (exploratory, high effort) |
| K6 | Decode scratch reuse | `RustingStrata/src/cpu_moe.rs:5347-5358`, `cpu_moe.rs:5400` | Per-layer scratch buffers grown once; 128-row gate/up and down chunks | DEC | EQUIV: ggml-cpu work buffer reuse | EQUIVALENT-EXISTS |
| K7 | Fused gate/up -> down dispatch | `RustingStrata/src/cpu_moe.rs:5339-5345`, `cpu_moe.rs:5367-5522` | One dispatch, no barrier between phases; the last gate/up chunk of an expert makes its SwiGLU input | DEC | EQUIV: ggml graph fusion / mul_mat_id ops | EQUIVALENT-EXISTS |
| K8 | Fused verify pairs | `RustingStrata/src/cpu_moe.rs:5637-6052`, `cpu_moe.rs:5792` | Scratch reused across layers, chunk 128 for <=4 tokens else 32 | DEC | EQUIV: batched `mul_mat_id` | EQUIVALENT-EXISTS |
| K9 | Expert work claiming | `RustingStrata/src/cpu_moe.rs:5300-5326` | Atomic per-expert chunk counters, cursor favors the last expert (row locality), spin then yield after 256 spins | DEC | MISSING: static chunk split | PORT (exploratory, with K5) |
| K10 | Fused-path capability gate | `RustingStrata/src/cpu_moe.rs:5291-5298` | Only integer kernels, matching gate/up type, no rotation | CORR | EQUIV: `supports_op` dispatch | EQUIVALENT-EXISTS |
| K11 | Env overrides for pairing/fusion | `RustingStrata/src/cpu_moe.rs:5609`, `cpu_moe.rs:6024`, `cpu_moe.rs:6097` | `STRATA_PAIR_ROWS`, no-fused debug switches | - | MISSING | SKIP (debug knobs) |
| K12 | Canonical BF16 experts, fail-closed | `RustingStrata/src/cpu_moe.rs:4697-4709` | Exactness mode; panics rather than silently fall back with LoRA or non-32-multiple widths | CORR | PARTIAL: no exactness mode, engram reconstructs exact BF16 rows (`llama.cpp/ggml/src/ggml-cpu/engram.h:28-31`) | SKIP (product exactness) |
| K13 | Fused rows with two-pass fallback | `RustingStrata/src/cpu_moe.rs:6070-6075` | Uses the fused path when supported, else two-pass expert rows | DEC | EQUIV: op dispatch in ggml | EQUIVALENT-EXISTS |

---

## 6. cpu_tree.rs - tree verification helpers (2 items, adjacent scope)

| # | Feature | RustingStrata entry point | Mechanism | Impact | llama.cpp equivalent | Rec |
|---|---------|---------------------------|-----------|--------|----------------------|-----|
| T1 | CPU tree oracle capacity | `RustingStrata/src/cpu_tree.rs:28-29`, `cpu_tree.rs:72-78` | 64 root-inclusive rows; the worker mailbox is sized to the configured tree rows (`cpu_worker.rs:126-131`) | VRAM | EQUIV: llama.cpp has its own speculative tree limits in `llama.cpp/common/speculative.cpp` | EQUIVALENT-EXISTS (not MoE) |
| T2 | Tree defaults | `RustingStrata/src/cpu_tree.rs:16-27` | width 32, K 20, carry top-k 8, top-w 8, top-m 4, max depth 16 | DEC | EQUIV: speculation parameters in `llama.cpp/common/speculative.cpp` | EQUIVALENT-EXISTS (not MoE) |

---

## 7. Tuning constants worth porting as defaults

| Constant | Value | Where | Why |
|---|---|---|---|
| Bounded-mode threshold | mapped > 2x available RAM | `RustingStrata/src/memory.rs:145-146` | engages pacing exactly when the working set cannot fit |
| Deep-bounded threshold / thread caps | >4x -> 2 threads, >2x -> 4 | `RustingStrata/src/memory.rs:157-163` | keeps staged reads a slow sequential stream |
| WS governor | 4 s tick, 25% over target, +6 GiB file-page room | `RustingStrata/src/memory.rs:226-251` | target formula separates arena from file pages |
| Fill pacing | 512 MiB/s | `RustingStrata/src/expert_cache.rs:1121-1137` | avoids faulting the whole cache at memcpy speed |
| Swap burst budget | 128 MiB per adapt | `RustingStrata/src/expert_cache.rs:1536-1544` | prevents multi-hundred-MB read bursts every few tokens |
| Short/long decay | 0.95 / 0.999 | `RustingStrata/src/expert_cache.rs:13-15` | dual timescale; long survives a prefill |
| Swap admission | ratio 1.2, bias 1.0 | `RustingStrata/src/expert_cache.rs:770-771` | avoids ping-pong at equal heat |
| Prefill protect | 25% blend cap, 10% of min pool swapped | `RustingStrata/src/expert_cache.rs:1465-1489` | keeps the reply's hot set after a long prompt (83% vs 76% hit rate noted at `expert_cache.rs:1456-1457`) |
| Fill hot fraction | 2/3 dropped, 1/3 kept cold | `RustingStrata/src/expert_cache.rs:1115-1119` | keeps a warm tail for post-swap misses |
| Pool retry step | 0.98 | `RustingStrata/src/expert_cache.rs:1624-1626` | minimal wasted VRAM after a refusal |
| KLSB upload cache | 64 MiB | `RustingStrata/src/expert_cache.rs:189-191` | validated sidecar streams are re-read every fill |
| FIFO prefetch depth | 64 batches | `RustingStrata/src/weights.rs:1653` | bounded backlog; drops are hint-only |
| mlock fs read chunk | 16 MiB fadvise, 2 MiB preload pieces | `RustingStrata/src/weights.rs:857`, `weights.rs:1414-1420` | matches kernel readahead granularity |
| fits_ram headroom | 4 GiB | `RustingStrata/src/weights.rs:648-658` | keeps page cache for non-expert tensors |
| Direct-read policy | ZFS + model > RAM -> O_DIRECT | `RustingStrata/src/weights.rs:794-805` | ZFS page-cache behavior |
| Worker request wait | spin 2 ms, nap 50 us | `RustingStrata/src/cpu_worker.rs:555-564` | no core burned on a request that never comes |
| Gate/up chunk | 128 rows at <=4 tokens, 32 above | `RustingStrata/src/cpu_moe.rs:5792-5793` | L2 residency |

---

## 8. Prioritized port list

### P0 - robustness and biggest wins

1. Routing-profile persistence and warm start: X12 (`expert_cache.rs:792-805`, `1594-1622`), X11 (`1013-1016`), X13 (`1003`), X16 (`1075-1139`), X18 (`1140-1162`), X31 (`1594-1610`).
   Rationale: RustingStrata's TTFT and expert hit rate depend on starting the cache already full of the right experts; llama.cpp's MoE cache starts empty every run. The trace dump (`llama-moe-cache.cpp:1081-1087`) is a ready foundation for an offline/online profile. Keep the "do not clobber" and freeze-for-determinism guards.
2. Page-cache lifecycle for models larger than RAM: W28 `drop_cached` (`weights.rs:1634-1640`), W26 `cold` (`weights.rs:1614-1622`), X6 page advice after placement (`expert_cache.rs:600-603`).
   Rationale: without `MADV_PAGEOUT`, pages read once (or uploaded to VRAM) outlive the experts decode still needs; this is the cheapest large RAM/DEC win and applies to both the MoE cache and the KLSB sidecar.
3. Bounded/thrash-avoidance mode: M6 (`memory.rs:145-146`), M7 (`157-163`), M8 (`170-258`), M4/M5 (`90-138`), X17 (`expert_cache.rs:1095-1137`), X30 (`1536-1544`).
   Rationale: llama.cpp has no concept of "mapped footprint far exceeds available RAM"; on Windows with a 2x-oversubscribed model it saturates the disk instead of streaming. The working-set governor also protects anonymous arena pages from being trimmed to the pagefile.
4. MoE pool allocation retry-shrink: X8 (`expert_cache.rs:658-685`, `1624-1638`). Rationale: llama.cpp throws when the MoE cache buffer does not fit; a 2% shrink loop converts a hard failure into a slightly smaller cache.

### P1 - throughput and quality

5. Prefill protection: X26 (`expert_cache.rs:1450-1491`). Keeps decode's hot set after a long prompt; the CRF-LRU does not distinguish prefill from decode.
6. Swap-time L2 slot prefetch: X24 (`expert_cache.rs:1430-1435`, `1577-1589`). No llama.cpp counterpart; complements the per-kernel prefetch at `ggml-cuda/common.cuh:138-140`.
7. Next-layer expert readahead + bounded prefetch queue: X28 (`expert_cache.rs:1502-1521`), W29 (`weights.rs:1642-1679`), U11 (`cpu_worker.rs:201-242`). The queue's drop-on-overflow policy is the important part (thrash amplifier evidence in the comment at `weights.rs:1645-1648`).
8. Threaded model preload: W22 (`weights.rs:1373-1400`), W23 (`1402-1492`). llama.cpp blocks in `MAP_POPULATE` (`llama-mmap.cpp:721`); a 4-thread background preload overlaps with context setup (TTFT).
9. Tail skip: U3 (`cpu_worker.rs:28-69`). Cheap opt-in DEC knob; must stay off by default because weights are dropped without rescaling.
10. File-system advisories: W17 net-fs detection (`weights.rs:660-674`), W18 btrfs compression warning (`676-722`).
11. Zero-copy expert mapping: X14 (`expert_cache.rs:806-876`, `1018-1031`), X15 (`868-876`). Saves VRAM when the model fits in RAM by reading experts in place through the registered mapping.
12. Prefill host cache: X20 (`expert_cache.rs:1189-1208`), X21 (`1210-1341`). More complex; only valuable with an arena-backed pool.
13. KLSB validated-upload cache: X4 (`expert_cache.rs:179-228`, `244-319`). engram's segment cache is off by default (`engram.c:219`).
14. Sidecar hugepage/dontdump advice: W14 (`weights.rs:582-607`).

### P2 - polish and exploratory

15. Hybrid P-core affinity on Windows: U6 (`cpu_worker.rs:496-538`). ggml-cpu has affinity/priority but no efficiency-class selection.
16. Table read policy for ZFS/direct I/O and batched direct row reads: W19 (`weights.rs:724-838`), W21 (`922-1217`).
17. Work-claiming dispatch instead of barrier-split (`cpu_moe.rs:5300-5337`): K5, K9. Big ggml-cpu change; benchmark before porting.
18. Runtime resize X19 (`expert_cache.rs:1166-1183`) and 2 GiB pool split X3 (`expert_cache.rs:892`): skip, allocator/architecture differences.

### Already equivalent - do not port

The CRF class-LRU eviction policy (`llama-moe-cache.cpp:41-48`, `173-196`) is a stronger design than RustingStrata's ratio/bias swap and already covers X10/X27/X29; the pinned O_DIRECT reader (`llama-moe-cache.cpp:411-530`) covers W29's spirit and more; the `cpu_share` graph merge (`llama-moe-cache.cpp:1694-1708`) replaces the whole mailbox architecture (U1-U16); engram covers the KLSB CPU cache with its own pin budget and prefetch threads (`engram.c:203-241`, `348-381`).

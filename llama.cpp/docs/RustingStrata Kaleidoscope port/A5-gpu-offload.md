# A5 - GPU / offload partition parity audit (RustingStrata -> llama.cpp)

Baseline `6545e81`. Read-only audit. Sources: `RustingStrata/src/gpu_model.rs` (9200 lines),
`gpu_model/{prefill,arena,host_share,pf_prof,rpc}.rs`, `cuda/{mod,nvrtc,host_share}.rs`, `cuda/kernels.cu`,
`hip/{mod,ffi}.rs`, `vulkan/{mod,spv_smem,preflight}.rs`.
llama.cpp equivalents searched in `llama.cpp/src` (esp. `llama-moe-cache.*`, `llama-model-loader.cpp`,
`llama-mmap.cpp`, `llama-kv-cache.cpp`, `llama-context.cpp`), `ggml/src/ggml-cuda`, `ggml/src/ggml-vulkan`,
`ggml/src/ggml-hip`, `ggml/src/ggml-rpc`.

Recommendation values: **PORT** = distinct optimization with no llama.cpp equivalent; **EQ** = equivalent already
exists; **SKIP** = not worth porting (reason given).

## 1. `gpu_model.rs` + `gpu_model/{arena,host_share,pf_prof,rpc}.rs` - VRAM budgeting, KV, expert pool, host share

| ID | Feature | Mechanism | Entry point | Impact | llama.cpp equivalent | Rec |
|----|---------|-----------|-------------|--------|----------------------|-----|
| G1 | Weight-type capability gate | Refuses a tensor type the backend cannot run unless it is PLE (CPU-only) or F16 promoted to F32 | `gpu_model.rs:1363`, `f32_up:181`, `cpu_only:152` | correctness | `llama-model-loader.cpp` type checks + `ggml_backend_supports_op` | EQ |
| G2 | KLSB sidecar attach on upload | Attaches exact Q4_0 sidecar to the uploaded tensor; warns when backend lacks exact path | `gpu_model.rs:1377`, `:1368` | correctness | `ggml-cuda/klsb-cuda.cuh:102` (slab), `:279` try_mul_mat | EQ |
| G3 | Canonical BF16 marking | Marks native BF16 tensor as decoded so exact tree kernels run canonical 32-lane dot with in-kernel BF16 rounding | `gpu_model.rs:1378-1387` | correctness | `ggml-cuda/klsb-cuda.cuh:28` bf16 helpers | SKIP (KLSB-format specific; llama.cpp klbs path already owns bf16 rounding) |
| G4 | Dense weight arena | 64 MiB chunks, 256 B aligned, first-fit across chunks, views keep chunk alive via `Arc` keepalive; avoids hipMalloc's 2 MiB rounding waste (400 MB on Qwen4) | `gpu_model/arena.rs:17-71`, gate `:38` | VRAM (more resident experts) | `ggml_gallocr` packs all weights into one big per-backend buffer (`ggml-backend.cpp` alloc_graph) - no per-tensor rounding | EQ (concept); no port needed |
| G5 | Dynamic prefill arena gating | Arena only for MoE, single slot, no LoRA, no mapped experts, no growing KV; otherwise fixed chunk | `gpu_model.rs:2972-2977`, `:1391-1407` | VRAM | none - llama.cpp ubatch is fixed | PORT |
| G6 | Prefill scratch shares VRAM with expert pool | Scratch slab is carved from the same arena after the pools; pools are refit below it (`fit_below`) instead of a separate allocation | `gpu_model.rs:1924-2000`, `pf_arena`, `prefill.rs:359-412` | VRAM / TTFT (bigger chunk than a separate slab allows) | none - llama.cpp compute buffers are separate from `llama_moe_cache` banks | PORT (high) |
| G7 | Scratch refit into arena | On chunk change: shrink pools to `end - slab`, binary-search `fit_chunk` if short, fall back to previous buffer on failure | `gpu_model.rs:2979-3096`, `prefill.rs:393-400` | TTFT / VRAM | none | PORT (high) |
| G8 | Adaptive prefill chunk sizing | Chooses chunk from prompt length (`tokens/passes`, multiple of 256, bounded by min/max), halves candidate on failure | `gpu_model.rs:3098-3124`, `prefill.rs:484-511` | TTFT | none - `n_ubatch` is fixed at context creation | PORT |
| G9 | Return prefill VRAM to pools | After a prompt, re-fits the resting-size buffer so the expert cache gets the slots back | `gpu_model.rs:3128-3142`, `prefill.rs:541-542` | decode throughput | none | PORT |
| G10 | KV on-demand growth | Each slot's KV starts at `KV_START=512` (or `KV_MIN=256`) and doubles on need instead of allocating `n_ctx` up front | `gpu_model.rs:27-29`, `:1448-1471`, `kv_need` | VRAM (enables big ctx + expert cache) | none - full KV allocated at creation (`llama-kv-cache.cpp:233-234`) | PORT (high) |
| G11 | KV growth ladder | Four halving retries when the wanted size finds no VRAM, so a failed reserve does not leave the slot at the start size | `gpu_model.rs:30-33`, `:2677-2686` | correctness / VRAM | none | PORT |
| G12 | KV sliding-window fallback | When growth fails and `STRATA_KV_WINDOW=1`: keep the rows, window to `cap - kv_slack`, drop in `KV_DROP_STEP=128` multiples aligned to QSA/PLE rings and 128-position mask words | `gpu_model.rs:34-38`, `:2652-2693`, `:2698-2710` | correctness under VRAM pressure | none - SWA exists statically per layer (`llama-kv-cache-iswa.cpp`) but no dynamic fallback | PORT (high) |
| G11b | KV row shift | Moves attention K/V and pooled QSA keys down in `d`-row pieces to realize the window | `gpu_model.rs:2714-2729` | correctness | `llama-kv-cache.cpp` defrag/shift ops exist but not window-driven | PORT (with G12) |
| G13 | KV growth funded by expert-pool shrink | On `KvNoRoom`, computes the shortfall with margin + 64 MiB slack, resizes the expert cache down, retries the whole KV growth | `gpu_model.rs:41-48`, `:2757-2771` | correctness / decode throughput | none | PORT (high) |
| G14 | Per-layer KV placement | KV in host memory for layers without device read (`cpu_reads`), device otherwise; unified across slots | `gpu_model.rs:1518-1528`, `kv_alloc:9196` | VRAM / PCIe | `--no-kv-offload` (`llama-kv-cache.cpp:217-237` dev_layer choice) | EQ |
| G15 | Per-slot KV arrays | `kv_cap/kv_win/kv_drop` vectors grow each slot independently as slots fill | `gpu_model.rs:2267-2268` | VRAM / multi-user | unified cache with cells, fixed size | PORT (with G10) |
| G16 | Slot count from VRAM | `ns` slots are capped by fitting `ns * kv0` plus pools; a slot that cannot grow slides its window | `gpu_model.rs:1448-1471` | multi-user capacity | `--parallel` allocates all slots up front | PORT |
| G17 | WDDM slack reserve | Reserves extra VRAM on Windows WDDM where allocations are deferred by the driver | `gpu_model.rs:2143-2151` | correctness on Windows | none | PORT (low effort, Windows) |
| G18 | VRAM margin floor | Enforces `--vram-margin` on every allocation and re-checks after load, shrinking the prefill chunk if violated | `gpu_model.rs:1358-1362`, `:2111-2118` | correctness (no OOM) | none (`--vram-margin` does not exist) | PORT |
| G19 | Post-pool reserve accounting | Reserves for buffers allocated after pools (prefetch ids, host-share hidden buffer, HC counts), one granule each | `gpu_model.rs:154-180`, `after_pools` | correctness | none | PORT |
| G20 | Expert-pool budget derivation | Pool budget = free VRAM - margin - after_pools - att_reserve - post_arena, instead of a user number | `gpu_model.rs:1895-1916`, `:2150-2153` | decode throughput | `llama-moe-cache.cpp:1049-1088` splits a user-given size by device; does not derive it from free VRAM | PORT (partial EQ) |
| G21 | Expert pages pinned with the device | `cuMemHostRegister(PORTABLE` or `READ_ONLY)` of mmap'd expert pages; on GeForce where RO registration is refused, remap to anonymous private pages in place and pin those | `cuda/mod.rs:1990-2026`, `gpu_model.rs:2166-2191` | TTFT (upload bandwidth) | `llama-moe-cache.cpp:719-770` `moe_cache_pins` (same idea, refcounted, budget half RAM); `ggml-cuda.cu:3976` | EQ |
| G22 | Host-share expert GEMV | GPU kernel runs a layer's last missed experts reading Q4 weights from pinned host memory over PCIe, beside the CPU worker; KLSB sidecar staged into a bounded pinned buffer (512 MiB) | `gpu_model/host_share.rs:16-50`, `stage_pinned_parts:73`, `cuda/host_share.rs:3-26`, `gpu_model.rs:2194` | PCIe / CPU-offload | none - llama.cpp runs host experts on the CPU (`llama-moe-cache.cpp:245`) | SKIP (default off; measured slower than the CPU worker on the pinned pool) |
| G23 | PLE offload, pinned double buffer | PLE input copied to device slots on a side stream with 2 event slots, waited before the layer reads it | `gpu_model.rs:1572-1574`, `3343-3371`, `2086-2107` | TTFT / PCIe | none PLE-specific (generic scheduler copies) | PORT (medium) |
| G24 | PLE prefetch hints | Deterministic token-id hashing warms the bounded host/pinned PLE row cache before the gather | `gpu_model.rs:3392-3396`, `3413-3417` | TTFT | none | PORT (low) |
| G25 | MoE expert L2 prefetch | Warms selected experts' slot lines into L2 before the GEMV (gate: backend supports it) | `gpu_model.rs:2196-2203` | decode throughput | helper exists `ggml-cuda/common.cuh:138` but no expert-slot prefetch kernel | PORT (low) |
| G26 | Dense weight prefetch ranges | Per-layer contiguous ranges of dense tensors prefetched on HIP gfx12 before their GEMV | `gpu_model.rs:2204-2218`, `dense_ranges:302` | decode throughput (AMD) | none | PORT (low, AMD) |
| G27 | Expert traffic accounting | Counts expert bytes read per load and logs it for the budget decision | `gpu_model.rs:2234-2243` | observability | `llama-moe-cache.cpp:917-923,1602` stats | EQ |
| G28 | Adapt cadence | Placement adaptation interval shortened to 4 for short runs (base <= 8), off when base 0 | `gpu_model.rs:63-65`, `:2245-2251` | decode throughput | CRF half-life decay (`llama-moe-cache.cpp:47-48`) covers the cadence | EQ |
| G29 | Prompt-state parking | Saved/stashed states kept in host RAM (`cache_ram`), parked by owner and taken back by a continuing prompt; fits predicate on shape | `gpu_model.rs:340-367`, `790-839`, `4555-4568`, `4778-4865` | TTFT (prefix reuse) | state save/restore exists (`llama-context.cpp:3889-4149`); automatic parking pool is server-side (`server` slot cache) | PORT (medium) |
| G30 | Snapshot buffers for spec rollback | `SNAP_MAX=16` snapshots at stride 4 for recurrent state rollback, allocated lazily | `gpu_model.rs:849-850`, `:1478-1489`, `2160-2165` | correctness (spec decode) | state_seq save/restore is full-state and host-roundtrip | PORT (low) |
| G31 | Adaptive draft widths | `DraftGate`, graded draft length from hit rates, pause after miss | `gpu_model.rs:765-838`, `808-830` | spec throughput | none (`--draft-max` is fixed; server has no gate) | SKIP (speculation scope, not GPU/offload) |
| G32 | RPC layer stages | Workers run the first layers; rows shipped one round trip per worker; SAVE/RESTORE/ROLLBACK state ops | `gpu_model/rpc.rs:1-46`, `:104-160` | multi-machine | `ggml/src/ggml-rpc/ggml-rpc.cpp` | EQ |
| G33 | Multi-device layer split by shares | `--split` shares per device, layer ranges from cumulative ends | `gpu_model.rs:1170-1178`, `1297` | multi-GPU | `--tensor-split`, `--split-mode layer` (`llama-model.cpp` layer assignment) | EQ |
| G34 | Runtime expert-cache resize API | JSON report and resize of the pool to a target reserve while serving | `gpu_model.rs:2906-2943` | ops (serve) | none - `llama_moe_cache` size fixed at context creation | PORT (medium) |
| G35 | Temporary VRAM room for vision encode | Shrinks GPU 0's expert cache to free `need`, runs the encode, then restores the previous budget (with a 1-slot floor recovery) | `gpu_model.rs:3146-3178` | multimodal correctness | none | PORT (medium) |
| G36 | Draft model pool reservation | Reserves room in the derived budget for a nested standalone draft model, or takes `STRATA_DRAFT_POOL_MB` | `gpu_model.rs:1349-1356`, `:1917-1923` | spec throughput | draft model gets its own context/budget in server | PORT (low) |
| G37 | Working-set trim at load | Trims process working set once after load on Windows | `gpu_model.rs:2260-2265` | RAM | none | PORT (low, Windows) |
| G38 | Bounded memory mode | Caps staging per settle in low-RAM mode, disables intermediate adapts and early staging | `prefill.rs:469`, `523-529`, `1080-1083` | RAM | none | SKIP (llama.cpp has no bounded mode; orthogonal memory policy) |

Subtotal S1: 38 rows.

## 2. `gpu_model/prefill.rs` - chunked prefill pipeline, staging, CPU/GPU split

| ID | Feature | Mechanism | Entry point | Impact | llama.cpp equivalent | Rec |
|----|---------|-----------|-------------|--------|----------------------|-----|
| P1 | Chunked prefill with tensor-core GEMMs | Prompt runs `chunk` tokens per layer pass, GEMM per projection | `prefill.rs:1-3`, `450-480`, `969` | TTFT | `llama_context` ubatch loop + `ggml_mul_mat` | EQ |
| P2 | Scratch slab with region aliasing | One slab; mixer and FFN regions alias; HC/PLE temporaries outside both; per-chunk plan | `prefill.rs:259-357`, `372-412` | VRAM | `ggml_gallocr` aliases graph tensors automatically | EQ |
| P3 | Triple-buffered staging sections | Staging holds 3 groups of 16 experts; copy of group j+1 overlaps GEMM of group j | `prefill.rs:24`, `40`, `1106-1118` | TTFT | `llama-moe-cache.cpp` uploads through the copy callback while the graph runs; not the same triple-buffer pipeline | PORT (medium) |
| P4 | Early speculative staging | Predicts the next layer's cold experts (`cold_experts`) and stages them during the current layer, gated off in bounded mode | `prefill.rs:1080-1105`, `1136-1148` | TTFT | none | PORT |
| P5 | CPU/GPU split of missed experts | Splits misses between exact GPU staging and the exact CPU worker by transfer-vs-compute cost, whole experts, early experts preferred on GPU | `prefill.rs:42-67`, `1598-1625` | TTFT / PCIe | `llama-moe-cache.cpp:205-290` CPU misses (zero slots, sorted by CRF) | EQ (split exists) |
| P6 | Adaptive CPU fraction | Feedback adjusts `cpu_frac` by 0.02 from measured CPU vs GPU time of the layer | `prefill.rs:86-89`, `1584-1587`, `1622-1624` | TTFT | `llama-moe-cache.cpp:1531` keeps the share right on average by carry, no feedback loop | PORT |
| P7 | CPU-share probe | Probes a small batch when the split was starved 7 times, to measure instead of assuming | `prefill.rs:1616`, `1622-1624` | TTFT | none | PORT (low) |
| P8 | Zero-copy experts | Missed expert GEMMs read mmap'd (mlocked, device-registered) weights in place instead of staging | `prefill.rs:26-34` | PCIe | host-mapped pinned weights exist (`ggml-cuda.cu:3976`) but experts are copied to banks | SKIP (measured slower: 2.91 vs 4.18 ms/step) |
| P9 | File-order prefetch of staged ranges | Warms exactly the Q4 runs and sidecar idx/rec spans that the group upload will read, on the bounded prefetch thread | `prefill.rs:138-211`, `986-987` | TTFT | `llama-mmap.cpp:1065` `llama_prefetch` / `:710` mapping prefetch; MoE reader direct I/O (`llama-moe-cache.cpp:411`) | EQ |
| P10 | Pipelined prefill across parts | Each device part runs on its own thread; a part starts chunk k+1 once chunk k is handed on, so devices compute different chunks concurrently | `prefill.rs:557-676` | TTFT on multi-GPU | none - llama.cpp layer split runs parts sequentially per token | PORT (high, large) |
| P11 | Pinned hand-off pool | Two pinned host buffers per hop, returned by the receiver after upload, reused across chunks; falls back to `Vec` | `prefill.rs:580-596`, `632-646` | TTFT | none (scheduler copies between splits internally) | PORT (with P10) |
| P12 | Prefill component profiling | `STRATA_PF_PROF=1`: per-mark stream waits and 11 named components per part per chunk, plus pipeline waits and gap | `pf_prof.rs:1-113`, `prefill.rs:1250` | observability | none comparable (ggml sched timings are coarser) | PORT (low) |
| P13 | Async hidden-row read-back | Prefill hidden rows are copied to a pinned buffer on a forked stream with an event; CPU split reads them while the GPU proceeds | `cuda/mod.rs:1586-1615`, `2076-2095`, `prefill.rs:1532-1534` | TTFT | `ggml_backend_tensor_get` is synchronous | PORT (low) |
| P14 | Exact KLSB grouped prefill | Grouped exact GEMM over sorted (token, expert) pairs with sidecar tiles, bit-matching step semantics | `prefill.rs:1071`, `1634-2084` | correctness | `ggml-cuda/klsb-cuda.cuh:482` try_mul_mat_id (partial) | SKIP (KLSB-format specific; existing klbs path covers) |
| P15 | KLSB CPU-cache preference | Experts already decoded in the KLSB CPU exact cache go to the CPU instead of being re-staged | `prefill.rs:1607-1621` | TTFT | klbs slab in llama.cpp keeps decoded experts resident (`klsb-cuda.cuh:102`) | SKIP (KLSB-specific) |
| P16 | Host KV attention in prefill | Prefill attention reads KV staged in host memory when KV offload is off | `prefill.rs:1419`, `2076-2085` | VRAM | `--no-kv-offload` | EQ |
| P17 | MTP block inside prefill | The MTP head's layer runs in the same chunk pass with its own embedding/projection handling | `prefill.rs:1158-1216` | TTFT (spec) | MTP exists in llama.cpp for supported models (`llama-graph.cpp`) | EQ (model-specific) |

Subtotal S2: 17 rows.

## 3. `cuda/mod.rs`, `cuda/nvrtc.rs`, `cuda/host_share.rs`

| ID | Feature | Mechanism | Entry point | Impact | llama.cpp equivalent | Rec |
|----|---------|-----------|-------------|--------|----------------------|-----|
| C1 | NVRTC loaded by name | Resolves NVRTC at runtime (cudarc's name list is build-time-fixed, Windows DLLs are versioned), toolkit root discovery incl. CUDA_PATH | `cuda/nvrtc.rs:1-73` | portability | none - llama.cpp compiles ahead of time with nvcc/cmake | SKIP (build/distribution mechanism, not an optimization) |
| C2 | Cubin disk cache | Hash(src, arch, NVRTC version+opts) -> `<cache>/<hash>.cubin`; atomic publish, recheck after compile, 7-day prune, mtime refresh on hit | `cuda/mod.rs:687-791` | startup time | none | SKIP (with C1) |
| C3 | Arch support check and device log | Rejects a device/NVRTC pair the kernel set cannot target; logs arch per device | `cuda/mod.rs:502-534` | correctness | `ggml-cuda.cu:438-458` device info log + per-arch compile guards | EQ |
| C4 | Dynamic shared-memory opt-in with clamp | Opts in only when need > 48 KiB, clamped to device opt-in minus static usage so load never fails | `cuda/mod.rs:593-602` | correctness | `ggml-cuda.cu` sets `cudaFuncAttributeMaxDynamicSharedMemorySize` per kernel | EQ |
| C5 | SMEM carveout policy | Chooses L1/shared carveout percentage per kernel family so wanted blocks fit; `min` mode picks the smallest fit for static GEMMs | `cuda/mod.rs:604-666` | decode throughput | none found in `ggml-cuda` | PORT (low/medium) |
| C6 | Turing FMA / no tensor-core path | Per-arch kernel selection (sm_75 m16n8k8, no int8 mma; TU116 dp4a) | `cuda/mod.rs:534-558`, `:163-166` | correctness | arch-specific templates in `ggml-cuda` (MMQ configs per arch) | EQ |
| C7 | Stream-ordered pool stats | Reads mempool reserved/used to know cached-but-free bytes | `cuda/mod.rs:1517-1533` | VRAM accounting | VMM pool (`ggml-cuda.cu:673`) + leg pool (`:537`) | EQ |
| C8 | Pinned copy ring | 64 MiB pinned ring for htod with per-region events, reuse only after the copy's event; bypassed for pinned sources | `cuda/mod.rs:230-233`, `1548-1563` | TTFT | pinned host buffer type (`ggml-cuda.cu:1784`), async copies in `cpy.cu` | EQ |
| C9 | Host pin read-only first | Tries RO+portable registration, then portable; remaps to anonymous pages in place when the card refuses RO registration of the file mapping | `cuda/mod.rs:1990-2026` | TTFT | `ggml-cuda.cu:3976` registers RO+portable; MoE pin table (`llama-moe-cache.cpp:785-858`) | EQ |
| C10 | Pinned RW registration | Portable-only registration for pages a device copy writes into | `cuda/mod.rs:2029-2045` | TTFT | pinned host allocation `ggml-cuda.cu:1784-1818` | EQ |
| C11 | Stream marks | Ring of the last 64 events to order side/main stream work without allocating events per use | `cuda/mod.rs:1566-1583`, `2060-2063` | decode throughput | events in `graph.cuh`/fusion paths | EQ |
| C12 | Side and copy streams | Second stream alternates launches in `batch`; copy stream for `copy_beside`, with a lag event | `cuda/mod.rs:148-157`, `:234-235` | TTFT / decode | multiple streams + `concurrent_stream_context` (`ggml-cuda.cu:880`, `GGML_CUDA_MAX_STREAMS`) | EQ |
| C13 | Keyed CUDA graph capture | Graphs cached by call-site key; a graph that found no memory disables capture; pool resize clears graphs | `cuda/mod.rs:203-208`, graph path | decode throughput | `graph.cuh:42-50`, `ggml-cuda.cu:884-905` (with 10 s eviction) | EQ |
| C14 | Lazy per-stream scratch | GEMMD split slot, split-K partials, xh halves, tile counters allocated on first use, one slot per stream | `cuda/mod.rs:172-182`, `236-252` | VRAM / decode | device pool reuse (`ggml-cuda.cu:537-670`) | EQ |
| C15 | Q8 activation cache | Caches int8-quantized X for the last integer GEMM keyed by (x, stride, n, cols) to skip re-quantizing on SAME_X | `cuda/mod.rs:167-171` | decode throughput | MMQ quantizes activations per op (`quantize.cu`), no cross-op keyed cache | PORT (low) |
| C16 | Dedicated DMA staging queue | Lazily built staging queue for expert-slot fills, separate from the ring | `cuda/mod.rs:158-159` | TTFT | `llama-moe-cache.cpp` reader ring (`:411-500`) | EQ |
| C17 | Rope tables cache | rope_freq and rope_cs scratch cached by (base bits, n_rot); capture-requested ones kept | `cuda/mod.rs:218-221`, `971-1005` | decode | `rope.cu` caches corr dims/tables | EQ |
| C18 | Kernel profiling | `STRATA_KPROF`: per-kernel wall time and count dumped at exit | `cuda/mod.rs:824-867` | observability | none direct (`GGML_CUDA_POOL_DEBUG` only) | SKIP (debug tooling) |

Subtotal S3: 18 rows.

## 4. `hip/mod.rs`, `hip/ffi.rs`

| ID | Feature | Mechanism | Entry point | Impact | llama.cpp equivalent | Rec |
|----|---------|-----------|-------------|--------|----------------------|-----|
| H1 | Runtime HIP/hiprtc loading | No ROCm headers or hipcc at build: HIP runtime, hiprtc and hipBLAS resolved by name; gfx target read from the version-specific prop struct by shape | `hip/ffi.rs:1-43`, `70-118`, `293-412`, `414-534`; `hip/mod.rs:1-11` | portability | none - llama.cpp HIP is ggml-cuda built with hipcc/ROCm | SKIP (build model; huge, not an optimization) |
| H2 | Codegen determinism flags | `-O3 --std=c++17 -ffp-contract=on`: avoids cross-statement FMA fusion so 1-token and multi-token kernels round identically | `hip/ffi.rs:46-52` | correctness (spec parity) | none | PORT (low, cheap) |
| H3 | hipBLAS grouped MoE GEMM | Groups experts into batched GEMMs with hipBLAS strided-batched; sizes/rounds planned per shape | `hip/mod.rs:261-423` | TTFT (AMD) | hipBLAS used in `ggml-cuda` (`ggml-cuda.cu` hipBLAS init) but experts go through MMQ | EQ (BLAS exists) |
| H4 | hipBLAS attention prefill | Prefill attention through BLAS when shapes fit | `hip/mod.rs:451-488` | TTFT (AMD) | FA matrix-core path (`fattn-mma-f16.cuh`) | EQ |
| H5 | WMMA GEMM path | Uses WMMA on supported archs via runtime select | `hip/mod.rs:767-770`, `990-994` | TTFT | WMMA path in `ggml-cuda` (AMD WMMA) | EQ |
| H6 | Rows-per-warp heuristic | Picks rows per warp from rows/cols/CU count to keep 2 blocks per CU | `hip/mod.rs:722-744` | decode | `mmvq.cu` nwarps heuristics | EQ |
| H7 | Pinned host + staging | `hipHostMalloc` pinned buffers and a staging ring for copies | `hip/mod.rs:996-1032` | TTFT | pinned host buffer type | EQ |
| H8 | Events and graph capture | HIP events with marks, graph capture/instantiate/launch with `STRATA_HIP_NO_GRAPH` opt-out | `hip/mod.rs:1032-1040`, `771-780` | decode | HIP graphs under `USE_CUDA_GRAPH` | EQ |
| H9 | DRM free-memory query | Reads free VRAM from the DRM node by PCI address when the runtime is absent | `hip/mod.rs:3192-3210` (test) | VRAM accounting | `hipMemGetInfo` in `ggml-cuda` | EQ |
| H10 | Race-free library lifetime | HIP library kept mapped for the process (`OnceLock`) so a later `dlclose` of another lib cannot unload it | `hip/ffi.rs:288-291` | correctness | N/A (llama.cpp links at build) | SKIP (with H1) |

Subtotal S4: 10 rows.

## 5. `vulkan/mod.rs`, `vulkan/spv_smem.rs`, `vulkan/preflight.rs`

| ID | Feature | Mechanism | Entry point | Impact | llama.cpp equivalent | Rec |
|----|---------|-----------|-------------|--------|----------------------|-----|
| V1 | Dynamically loaded Vulkan (`ash`) | Runtime loader, no link-time Vulkan | `vulkan/mod.rs:1-3` | portability | `ggml-vulkan.cpp` loads the loader too | EQ |
| V2 | Embedded SPIR-V with nofp64 variant | SPV blobs compiled in; a no-fp64 set picked by device capability | `vulkan/mod.rs:22-129` | portability | shader codegen at build (`ggml-vulkan.cpp` gen) | EQ |
| V3 | Push-constant args + device addresses | Every buffer has its own allocation and BDA; kernels take addresses as push constants | `vulkan/mod.rs:1-3`, `1004-1021` | simplicity | `ggml-vulkan.cpp` uses descriptors/push constants | EQ (concept) |
| V4 | Specialization-constant pipeline cache | Pipeline keyed by (kernel, spec) with `VkSpecializationInfo` | `vulkan/mod.rs:950-987`; `ggml-vulkan.cpp:759-785` | TTFT | same | EQ |
| V5 | Memory heap selection | DEVICE, HOST, BAR, AMD BAR preference lists; iGPU heaps combine VRAM+GTT without duplicates or uncached types | `vulkan/mod.rs:170-182`, `2252-2287` | VRAM / correctness | `ggml-vulkan.cpp` device memory types (uma/rebar detection `:4888`, `:6190`) | EQ |
| V6 | Staging buffer and submit batching | 64 MiB staging, submits every 4 MiB, ring waits | `vulkan/mod.rs:17-19`, `824-938`, `15462` | TTFT | staging buffers in `ggml-vulkan.cpp` | EQ |
| V7 | Command-buffer ring + fence wait | Opens one CB, records ops, submits at host copy or sync; full compute+transfer barrier per op | `vulkan/mod.rs:751-823`, `3-4` | correctness | same structure in `ggml-vulkan.cpp` | EQ |
| V8 | Batch/beside overlap on Vulkan | Tensor-query decides whether a second stream can overlap launches | `vulkan/mod.rs:1519-1559`, `1280-1308` | TTFT | single compute queue in `ggml-vulkan.cpp` | PORT (low; Vulkan queue limits) |
| V9 | Host mailbox for the CPU worker | Pinned BAR buffer where the CPU worker writes hits/misses while the GPU runs | `vulkan/mod.rs:1615-1618` | TTFT | none (CPU and GPU splits are sequential in the scheduler) | PORT (low) |
| V10 | SPIR-V Workgroup accounting | Parses the committed SPIR-V, evaluates spec constants (incl. SpecConstantOp), sizes Workgroup arrays; errors on unsupported opcodes instead of 0 | `vulkan/spv_smem.rs:1-120`, `43-80` | correctness | none | PORT (medium) |
| V11 | Shared-memory preflight | Checks every (kernel, specialization) pair a model's weight types reach against `maxComputeSharedMemorySize` before any weight is uploaded; mirrors the kernel-choice logic | `vulkan/preflight.rs:14-137` | correctness (fail fast, clear message) | none - llama.cpp lets pipeline creation fail | PORT (medium) |
| V12 | Vulkan graph support | Captures/replays the command sequence for a stable op sequence | `vulkan/mod.rs:1561-1596` | decode | command buffer reuse in `ggml-vulkan.cpp` | EQ |
| V13 | Q8 buffer per mutex | Per-buffer activation quant cache guarded by a mutex | `vulkan/mod.rs:1168-1189` | decode | `ggml-vulkan.cpp` shared XQ buffer (`XQ`) | EQ |

Subtotal S5: 13 rows.

## 6. `cuda/kernels.cu` - kernel families (representative entry points)

| ID | Feature | Mechanism | Entry point | Impact | llama.cpp equivalent | Rec |
|----|---------|-----------|-------------|--------|----------------------|-----|
| K1 | Flash-attention prefill tile kernel | mma-based tile kernel with cp.async double buffering, online softmax, sliding window | `kernels.cu:8186`, `8275` | TTFT | `fattn-mma-f16.cuh`, `fattn-tile.cu` | EQ |
| K2 | Vectorized decode attention family | One kernel per head_dim (64/128/256/512) and per KV format (q4/q8/k4v4/k8v4/k8v8), GQA-combined variant | `kernels.cu:6006-6374` | decode | `fattn-vec.cuh` (per-type vec kernels) | EQ |
| K3 | Prefill attention load variants | `ldkv1`, `_at`, `q8`, `ldkv4`, `wm`, TMA variant | `kernels.cu:6423-6790`, `7910` | TTFT | `fattn-mma-f16.cuh` + TMA in newer CUDA | EQ |
| K4 | Split attention + merge | Splits one head over blocks, partials merged after | `kernels.cu:8595-8635` | TTFT | FA parallel blocks + combine in `fattn.cu` | EQ |
| K5 | QSA score kernel | Sparse-attention scoring, bit-identical to the alternative kernel (tested) | `kernels.cu:8642` | decode (long ctx) | `lightning-indexer.cu` | EQ (model-specific) |
| K6 | Hyper-connection fused write+norm / mix+quant | One launch writes HC streams and normalizes; mix fused with quantize | `kernels.cu:9062`, `9105`; `dsv4_hc_pre:9615`, `dsv4_hc_post:9640` | decode | `dsv4-hc.cu`, `inkling2.cu` | EQ |
| K7 | MoE gate-up SwiGLU fusion | Gate/up matmul fused with SwiGLU epilogue; HIP twin-set variant | `kernels.cu:5877`, `4020`, `4659` | decode | `fusion.cu` | EQ |
| K8 | KLSB MoE down+combine, gate-up+GLU, grouped exact GEMM | Exact Q4+sidecar kernels fused with routing combine | `kernels.cu:7606`, `7637`, `8085` | correctness | `klsb-cuda.cuh:279,482` | EQ (KLSB-specific) |
| K9 | Conv+SiLU / tree conv / conv sequence+state | Causal depthwise conv fused with optional L2 norm; tree DFS variant bit-exact with per-row state stack; state snapshot for rollback | `kernels.cu:4676-4748` | decode / TTFT | `ssm-conv.cu` | EQ |
| K10 | DeltaNet scan | Register-resident state rows, shared staging to fit 5 blocks/SM, Turing reg cap variant; tree variant with parent state slots | `kernels.cu:4786`, `4875` | decode | `gated_delta_net.cu`, `gated-delta-net-mma.cu` | EQ |
| K11 | MMA GEMM family | LDS/WS/full/tn32/dp variants, int8 and f16, tile split with partial counters | `kernels.cu:2617-2940` | TTFT | `mmq.cu`, `mma.cuh` | EQ |
| K12 | GEMV family | Per-quant GEMV with `_p` pair variants, `gemvr` row variants | `kernels.cu` (gemv_*) | decode | `mmvq.cu` | EQ |
| K13 | Activation quantize | q8 quantization of X rows and SwiGLU output quant | `kernels.cu:1570`, `1599`, `4627` | decode | `quantize.cu` | EQ |
| K14 | KV load helpers | Dequantizing loads of 8-value KV blocks, q4/q8 variants | `kernels.cu:2135-2183` | decode | `wkv.cu`, `getrows.cu` | EQ |
| K15 | Warp reductions | 8-row reduction, generic sum | `kernels.cu:2039`, `2060` | decode | `reduce_rows.cuh`, `sumrows.cu` | EQ |
| K16 | Argmax / top-k rows | Block partials then final; fused router top-k | `kernels.cu:1991`, `2217` | decode | `argmax.cu`, `top-k.cu` | EQ |
| K17 | Router + weighted MoE reduction | Route kernel with bias/sigmoid, weighted sum of expert outputs with mailbox | `kernels.cu:4542`, `4450-4512` | decode | `topk-moe.cu`, `moe-weighted-reduction.cu` | EQ |
| K18 | Hadamard rotation | In-place blocked FWHT with signs and output permutation | `kernels.cu:4602` | decode | `fwht.cu` | EQ |
| K19 | SSM gates | beta/g from dt_bias and A | `kernels.cu:4668` | decode | `gated_delta_net.cu` | EQ |
| K20 | M-RoPE | RoPE with per-section positions | `kernels.cu:3850` | TTFT (VL) | `rope.cu` (mrope sections) | EQ |
| K21 | Gather/scatter/transpose helpers | x_gather, blas_scatter, q_to_h, kv_to_h, x_to_hg, interleave | `kernels.cu:3495-3936` | TTFT | `cpy.cu`, `concat.cu`, `convert.cu` | EQ |
| K22 | Tree decode row kernel | One token of a verify tree at its parent slot | `kernels.cu:3548` | spec decode | `llama-graph` verify path | EQ |
| K23 | SoloSpec draft kernels | LoRA A/B and LiteTree projections, norms, scorers | `kernels.cu:10545-10805` | spec decode | none (SoloSpec is RustingStrata-specific draft) | SKIP (model-specific draft) |
| K24 | Set rows i32 / group counters | Indexed row writes and per-group counters used by routing | `kernels.cu:3905`, `3932` | TTFT | `set-rows.cu` | EQ |

Subtotal S6: 24 rows.

## Totals

- Items: 38 + 17 + 18 + 10 + 13 + 24 = **121**
- EQUIVALENT-EXISTS: 67
- SKIP: 13
- PORT: **41**

## Prioritized port list

Tier 1 - VRAM elasticity (the core of RustingStrata's advantage; each unlocks big context plus expert residency):
1. **G10/G15/G16 - on-demand per-slot KV growth** (`gpu_model.rs:1448-1471`), with **G11** ladder (`:2677-2686`).
2. **G13 - KV growth funded by expert-cache shrink** (`gpu_model.rs:2757-2771`, `kv_growth_shrink:46`).
3. **G12/G11b - KV sliding-window fallback with aligned drops and row shift** (`gpu_model.rs:2652-2729`).
4. **G6/G7/G8/G9 - prefill scratch shared with the expert pool, refit, adaptive chunk, return VRAM** (`gpu_model.rs:2979-3142`, `prefill.rs:282-412`).

Tier 2 - budgeting and safety:
5. **G18/G19/G17 - VRAM margin floor, post-pool reserve accounting, WDDM slack** (`gpu_model.rs:154-180`, `2111-2118`, `2143-2151`).
6. **G20 - derive the expert pool budget from free VRAM** (`gpu_model.rs:1895-1916`).
7. **G5 - gate the dynamic arena** (`gpu_model.rs:2972`).
8. **G35 - temporary cache shrink for vision encode** (`gpu_model.rs:3146-3178`).
9. **G34 - runtime expert-cache resize API** (`gpu_model.rs:2906-2943`).

Tier 3 - prefill throughput:
10. **P10/P11 - pipelined prefill across device parts with pinned hand-off** (`prefill.rs:557-676`).
11. **P4 - early speculative expert staging** (`prefill.rs:1080-1148`).
12. **P3 - triple-buffered staging sections** (`prefill.rs:24-40`, `1106-1118`).
13. **P6/P7 - adaptive CPU fraction with probe** (`prefill.rs:86-89`, `1584-1625`).

Tier 4 - smaller wins:
14. **G29 - prompt-state parking pool** (`gpu_model.rs:340-367`, `790-839`).
15. **G23/G24 - PLE pinned double-buffer + prefetch** (`gpu_model.rs:3343-3417`).
16. **V10/V11 - SPIR-V shared-memory accounting + Vulkan preflight** (`vulkan/spv_smem.rs`, `vulkan/preflight.rs`).
17. **C5 - SMEM carveout policy** (`cuda/mod.rs:604-666`); **C15 - q8 activation cache** (`cuda/mod.rs:167-171`).
18. **H2 - `-ffp-contract=on` determinism** (`hip/ffi.rs:52`).
19. **G25/G26 - MoE L2 prefetch and dense prefetch** (`gpu_model.rs:2196-2218`); **P12/P13 - pf_prof, async row read-back**.
20. **G36/G37/G30 - draft pool reservation, working-set trim, snapshot buffers**.

Not ported: NVRTC/hiprtc runtime compilation (C1/C2/H1/H10) and the host-share GEMV (G22) - the first is a
build/distribution model llama.cpp does not share, the second measured slower than the CPU worker.

---

Summary: 121 GPU/offload items audited across 14 files. 67 already have a llama.cpp equivalent (CUDA graphs,
pools/VMM, pinned memory, MoE cache with LRU/CRF/CPU share/direct I/O, Vulkan specialization constants, RPC,
loader prefetch, KLSB slab). 13 are skipped (NVRTC/hiprtc build model, measured-slower host share and zero-copy,
model-specific draft kernels, debug tooling). 41 PORT candidates, all MISSING in llama.cpp; top priorities are the
elastic VRAM stack: on-demand per-slot KV growth, KV funded by expert-pool shrink, the KV sliding-window fallback,
and the prefill scratch that shares the arena with the expert pool. Tier 2 is budgeting (margin floor, WDDM slack,
derived pool budget). Tier 3 is multi-part pipelined prefill and speculative staging.

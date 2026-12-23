# RS_FEATURE_MATRIX - consolidated RustingStrata -> llama.cpp parity matrix

Program: parity program (agent A9 consolidation). Baseline `6545e81`. Compiled 2026-12-23 from the nine
audit reports in `Temp\kilo\parity-audit\` (A1, A2a, A2b, A3, A4, A5, A6, A7, A8) plus `PARITY_LEDGER.md`.
Read-only deliverable: no source was edited, nothing was built.

## How to read this document

- **Dedup rule.** Rows are merged by *mechanism*, not by report. When several reports survey the same
  feature (A2b surveys files that A5/A6/A7 also deep-dived), one row keeps the strongest evidence
  (`file:line`) and lists every audit ID in the last column.
- **Paths.** `RS source` is relative to `RustingStrata/src/` unless it starts with a module name
  (`gpu_model/...`, `klsb/...`, `cuda/...` are still under `RustingStrata/src/`). `llama.cpp` paths are
  relative to `llama.cpp/`.
- **Status vocabulary.** `EXISTS(file:line)` = direct counterpart; `PARTIAL(file:line)` = related
  mechanism exists but the feature is incomplete; `MISSING` = nothing comparable.
- **Tiers.** TTFT = prefill / time-to-first-token, DEC = decode throughput, MEM = memory or VRAM,
  COR = correctness / determinism, TOOL = tooling / observability.
- **Split verdicts.** A row whose reports disagree keeps every verdict in the audit-refs cell, marked
  `SPLIT`. The matrix keeps anything that at least one report recommended PORT; pure SKIP or pure
  EQUIVALENT items are in Appendix A/B.
- **ID prefixes.** SIDE (sidecar runtime), QNT (numerics/quant), Q12 (Carson series remainder), MOE
  (MoE/expert management), GPU (offload, VRAM, prefill), KV (KV cache), ATTN (attention kernels),
  SPEC (speculation), NG (n-gram), SAM (sampling/grammar), LOAD (loader/prefetch), MEM (memory
  residency), SRV (serving/product), FAM (model families, vision).

**Headline:** 126 unique PORT rows (deduplicated from ~199 raw PORT recommendations across the nine
reports), organized in 14 themes and 21 file-disjoint implementation batches over 5 waves. The v6
sidecar chain (SB1 -> SB2 / SB3) is the critical path; it is already in flight.

---

## 1. Master matrix (PORT rows, deduplicated)

### 1.1 Sidecar runtime - `SIDE-*` (13)

| ID | Feature | RS source (file:line) | llama.cpp today | Tier | Deps | Effort | Audit refs |
|---|---|---|---|---|---|---|---|
| SIDE-VIEW | Extend `ggml_klsb_view`: raw index bytes + `idx_width`, `version`, `flags`, `rec_bytes` | `klsb.rs:2533-2563`, `klsb.rs:3110` | PARTIAL `ggml/src/ggml-cpu/engram.h:37-46` (v2 view only) | COR | - | S | A3 §3.6, A2a §4.3.1, A4 f776986/228eab1 |
| SIDE-PARSE | Accept v2/v4/v6 in both parsers: version set, `f2/f3/f4` semantics, per-version flag rules, overflow-checked bounds, duplicate-name reject | `klsb.rs:2493-2588`, `klsb.rs:2533-2548`, `klsb.rs:2627-2669` | MISSING - rejects `ver != 2` at `ggml/src/ggml-cpu/engram.c:552`, `engram_klsb_msvc.c:100`, `ggml-cuda/klsb-cuda.cuh:154` | COR | SIDE-VIEW | M | A3 §3.1, A2a §4.3.1, A4 228eab1 |
| SIDE-SEG | Segment cache: widen u32 idx while copying, carry effective `rec_len` for the last block, rebase to slab start | `klsb.rs:902-910`, `klsb.rs:931-936` | PARTIAL `engram.c:764-804` (u64 idx copy, no rec_len) | COR | SIDE-PARSE | S | A3 §3.2/§6, A2a §4.3.4 |
| SIDE-DECODE | Scalar `klsb_decode_range` for v4/v6 through one shared block-prepare (q0 mask, exception merge, v6 width unpack, compact pool) | `klsb.rs:1962-2113`, `klsb.rs:2124-2359`, `klsb.rs:1006-1054` | MISSING - v2 layout hard-coded in `quants.c:521-568` | COR | SIDE-SEG | M | A3 §3.4, A2a §4.3.2, A4 228eab1/857b837 |
| SIDE-FUSED | Fused AVX2 v4/v6 dot: width-aware span, sequential lo consumption, merged escape bitmap, prepared pool, stack-local scratch, keep the 32-lane tree, 32-block-ahead prefetch | `klsb.rs:4045-4064`, `klsb.rs:4370-4544`, `klsb.rs:1059`, `klsb.rs:1102` | PARTIAL - v2 only in `quants.c:570-729` (tree already matches at `quants.c:708-713`) | COR, DEC | SIDE-DECODE | M | A3 §3.5, A2a O5/O18/O20, A4 857b837 |
| SIDE-CUDA | CUDA v4/v6: registry parse, idx widening in slabs, block prepare in both kernels, exact order in the expert kernel | `klsb.rs:3187-3213`, `cuda/kernels.cu:9412-9698` | PARTIAL - v2-only registry `klsb-cuda.cuh:143-182`; lossy expert kernel `:392-448` | COR | SIDE-DECODE | M | A3 Phase 3, A2a §4.1, A4 a8fe910 |
| SIDE-GUARD | Fail-loud guard: never fall through to a lossy kernel when the sidecar version is unsupported (CPU fused and CUDA) | n/a (safety) | MISSING - silent disable at `klsb-cuda.cuh:154` (`g_state=-1`) | COR | SIDE-PARSE (CPU), SIDE-CUDA | S | A3 §3.7, A2a §4.3 |
| SIDE-VALID | Per-block span/monotonic/per-mode validation with memoized lazy per-block validation | `klsb.rs:913-974`, `klsb.rs:2736-2805`, `klsb.rs:3109-3131` | MISSING - fixed v2 framing assumed | COR | SIDE-DECODE | S | A3 §5, A2a §4.3.3, A2a O7 |
| SIDE-VALMODES | Validation modes: lazy metadata default, `KLSB_FULL_VALIDATE=1` deep walk, runtime validation on access | `klsb.rs:1754-1764`, `klsb.rs:2612-2691` | MISSING | COR, TOOL | SIDE-VALID | S | A2a O8, A3 §5 |
| SIDE-HASHCACHE | Sidecar SHA-256 manifest binding + `(size,mtime)` `.ok` cache + sequential-scan flag; `STRATA_KLSB_REQUIRE_HASH` policy | `klsb.rs:5494-5498`, `klsb.rs:5598-5665`, `klsb.rs:5731` | MISSING | COR | - | S | A2a O9, A4 32bd2dd |
| SIDE-DEEPCRC | Opt-in deep CRC verification of reconstructed BF16 words per entry (`STRATA_KLSB_DEEP_VERIFY=1`) | `klsb.rs:5787-5815` | MISSING | COR, TOOL | SIDE-HASHCACHE | S | A2a O10 |
| SIDE-ZCVIEW | Zero-copy record/index slices + pointer-range registry mapping a Q4 slice to `(entry, elem_base)` | `klsb.rs:1694-1733`, `klsb.rs:2693-2733`, `klsb.rs:5176-5183` | MISSING | MEM, DEC | SIDE-VIEW | M | A2a O17 |
| SIDE-REBASE | Validated, rebased GPU-upload index (4/8 B) + validated-upload LRU cache | `klsb.rs:2840-3006`; `expert_cache.rs:179-228`, `expert_cache.rs:244-319` | PARTIAL - slabs upload u64 idx `klsb-cuda.cuh:454-479`; no upload cache (segment cache off by default `engram.c:219`) | TTFT | SIDE-CUDA | S | A2a O21, A6 X4 |

### 1.2 Numerics / quant - `QNT-*` (6)

| ID | Feature | RS source (file:line) | llama.cpp today | Tier | Deps | Effort | Audit refs |
|---|---|---|---|---|---|---|---|
| QNT-FMACTRL | No-FMA contraction discipline in KLSB/numeric kernels (`-ffp-contract=off` or barriers; HIP codegen `-ffp-contract=on` for cross-statement determinism) | `klsb.rs:5108-5110`; `hip/ffi.rs:46-52` | MISSING - C `add(mul())` may contract at `quants.c:698-702` | COR | SIDE-FUSED | S | A2a §4.3.6, A3 risk 7, A5 H2 |
| QNT-EXPRN | Deterministic `exp_rn` + silu/sigmoid mirrors (CPU and CUDA) | `ops.rs:106-124`; `cuda/kernels.cu:24-42` | MISSING - libm `expf`, no exp_rn mirror | COR | - | M | A2a N13-N15, A4 f44e8d2, A7 O5 (SPLIT: SKIP), A2b G10 (SPLIT: EQ) |
| QNT-COMBINE | Canonical routed-order MoE combine (rn mul/add per pick, shared term last) | `cuda/kernels.cu:7919-7932`; `cpu_moe.rs:5384-5519` | MISSING | COR | - | S | A2a N16-N17, A4 f44e8d2, A2b F4 (EQ) |
| QNT-CANONBF16 | Canonical BF16 mode: provenance widening, RNE activation rounding, canonical matvec, fail-closed | `klsb.rs:5054-5165`; `cpu_moe.rs:4697-4709`, `cpu_moe.rs:4746` | MISSING - PARTIAL exact BF16 rows only `ggml/src/ggml-cpu/engram.h:28-31` | COR | SIDE-DECODE | M | A2a N7-N8/N18, A4 196946d, A6 K4/K12 (SKIP), A5 G3 (SKIP) |
| QNT-AVX512FB | Reference-order fallback dot on AVX512 hosts (stock `ggml_vec_dot_bf16` differs) | `klsb.rs:1624-1634` | PARTIAL - AVX512 `ggml/src/ggml-cpu/vec.cpp:148-170` is not reference order; AVX2 `:172-195` matches | COR | SIDE-FUSED | S | A3 §3.7/risk 6 |
| QNT-SAFEACC | Subnormal-safe accumulation path for KLSB blocks (value-preserving fast/safe split) | `klsb.rs:577-631`, `klsb.rs:660-746` | MISSING | COR | SIDE-FUSED | S | A3 §3.5, A2a N11 |

### 1.3 Carson patch series remainder - `Q12-*` (7)

| ID | Feature | RS source (file:line) | llama.cpp today | Tier | Deps | Effort | Audit refs |
|---|---|---|---|---|---|---|---|
| Q12-PROFILE | `GGML_META_PROFILE` substrate: profile=1 graph/all-reduce timers (0001) + profile=2 CPU-share breakdown in the meta backend (0004) | `q12h/patches/0001-*`, `q12h/patches/0004-*` | MISSING - no `GGML_META_PROFILE` anywhere | TOOL | - | S-M | A1 0001/0004 |
| Q12-XEFA | coopmat1 flash attention on Intel Xe with native 8x16x16 tile (`mat_m` in pipeline state, caps detection, tuning, shader) | `q12h/patches/0005-*` | MISSING - `flash_attn_cm1.comp:27-28` hardcodes 16x16; no `mat_m` in `ggml-vulkan-types.h` | DEC | - | M-L | A1 0005 (env-deferred: Vulkan SDK + Intel Xe) |
| Q12-MMVCOLS | Unify the Vulkan `mul_mat_vec` column limit per device | `q12h/patches/0012-*` | PARTIAL / BLOCKED-conflict - base has `ggml_vk_mul_mat_vec_max_cols()` `ggml/src/ggml-vulkan/ggml-vulkan.cpp:1751-1752`, global bound 8 `ggml-vulkan-types.h:396` | DEC | - | S-M | A1 0012 |
| Q12-Q11BVK | q11b Vulkan consumers: dequant shader, type ids, pipelines, get_rows/cpy/set_rows, test-backend-ops entries | `q12h/patches/0013-*` | PARTIAL - CPU half ported (`ggml/include/ggml.h:264`, `ggml-common.h:224-237`); MISSING all Vulkan (`dequant_q11b.comp` absent) | COR, TOOL | - | L | A1 0013 |
| Q12-RPCDCT | RPC DCT-overlap hunk (`next_is_rpc` in the backend) | `q12h/patches/0013-*` | MISSING - `ggml/src/ggml-backend.cpp` | COR | - | S | A1 0013 |
| Q12-Q12KVVK | q12kv Vulkan FA consumers: dequant shader, `fa_types`, `flash_attn*`, `copy_to_quant`, pipelines (CUDA kernel is net-new, not in the patch) | `q12h/patches/0014-*` | PARTIAL - CPU half (`ggml/include/ggml.h:265`, `ggml-cpu/quants.c:444-464`); MISSING Vulkan (`dequant_q12kv.comp` absent) | COR, DEC | - | L | A1 0014 |
| Q12-NUMCOLS | `mul_mat_vec.comp` NUM_COLS hoist (`dequantize4` out of the loop) | `q12h/patches/0014-*` | MISSING - `vulkan-shaders/mul_mat_vec.comp:47,77,96` | DEC | Q12-MMVCOLS | S | A1 0014 |

### 1.4 MoE / expert management - `MOE-*` (15)

| ID | Feature | RS source (file:line) | llama.cpp today | Tier | Deps | Effort | Audit refs |
|---|---|---|---|---|---|---|---|
| MOE-PROFILE | Routing-profile persistence + warm start: steady-state scaling, fixed-experts override, hottest-first fill, KLSB CPU-tier preload, save guards (freeze/determinism) | `expert_cache.rs:792-805`, `expert_cache.rs:1013-1016`, `expert_cache.rs:1075-1162`, `expert_cache.rs:1594-1622`; `inkling2/forward/pool.rs:12-21` | PARTIAL - trace dump only `src/llama-moe-cache.cpp:1081-1087` | DEC | - | M | A2b C4, A6 X11/X12/X13/X16/X18/X31, A8 M3 |
| MOE-PFNEXT | Next-layer expert prefetch + miss-prefetch policy (bulk `will_need` for verify windows, skip tier-served) | `expert_cache.rs:1502-1521`, `cpu_worker.rs:160-242`, `weights.rs:554` | MISSING - `llama_prefetch` exists `src/llama-mmap.h:90-91` but the MoE cache never calls it | DEC | LOAD-PREFQ | M | A2b C5, A6 X28/U11 |
| MOE-PFILL | Prefill protection: blend prompt routing at 25% of steady state, swap <=10% of slots, restore decode counts | `expert_cache.rs:1446-1491` | MISSING | DEC | MOE-PROFILE | M | A2b C3, A6 X26 |
| MOE-MAILBOX | CPU-worker mailbox refinements: SKIP flag when no miss, hot broadcast wait, WC bulk reads | `cpu_worker.rs:142-241`, `cpu_worker.rs:325-335`, `cpu_worker.rs:548-597` | PARTIAL - CPU share of misses `src/llama-moe-cache.h:44`, `src/llama-moe-cache.cpp:942`, `:1532`; no mailbox (A6: architecture replaced by in-graph split) | DEC | - | L | A2b C7, A6 U1-U16 (SPLIT: SKIP) |
| MOE-TAILSKIP | Tail skip by rank (opt-in; weights dropped, not rescaled; end-of-run report) | `cpu_worker.rs:28-83` | MISSING | DEC | - | S | A2b C8, A6 U3, A8 P21 (SPLIT: SKIP - changes outputs) |
| MOE-HOSTSHARE | Host-share expert GEMV from pinned host weights, KLSB record+index staged in a bounded pinned buffer | `gpu_model/host_share.rs:5-100`; `cuda/host_share.rs:3-26` | MISSING - host experts run on the CPU `src/llama-moe-cache.cpp:245` | MEM, DEC | - | L | A2b C9 (PORT-high), A5 G22 (SPLIT: SKIP - measured slower) |
| MOE-STAGECOST | Cost-based staged-miss pick (transfer + compute) instead of FIFO | `gpu_model/prefill.rs:23-43` | PARTIAL - static share only `src/llama-moe-cache.cpp:942-943` | TTFT | - | M | A2b A3 |
| MOE-L2PF | Expert-slot L2 prefetch before GEMV and after swap | `gpu_model.rs:2196-2203`; `expert_cache.rs:1430-1435`, `expert_cache.rs:1577-1589` | MISSING - only in-kernel per-dot prefetch `ggml/src/ggml-cuda/common.cuh:138-140` | DEC | - | S | A5 G25, A6 X24 |
| MOE-PAGEADV | Page advice after expert placement/lookup: `MADV_PAGEOUT` for hot, `MADV_COLD` for cold | `expert_cache.rs:600-603` | MISSING | MEM | - | S | A6 X6 |
| MOE-RETRY | Pool allocation retry with 2% shrink instead of a hard failure | `expert_cache.cpp` equivalent `expert_cache.rs:658-685`, `expert_cache.rs:1624-1638` | MISSING - llama.cpp throws on allocation failure | MEM | - | S | A6 X8, A2b C10 |
| MOE-ZCMAP | Zero-copy expert mapping through the registered mmap, gated on no-LoRA/no-explicit-size | `expert_cache.rs:806-876`, `expert_cache.rs:1018-1031` | PARTIAL - host registration `ggml/src/ggml-cuda/ggml-cuda.cu:3970-3994`, MoE pins `src/llama-moe-cache.cpp:1281-1297` | MEM | - | M | A6 X14/X15 (PORT), A5 P8 (SPLIT: SKIP), A2b A5, A8 P9 (SKIP) |
| MOE-FILLPACE | Bounded-mode fill pacing (512 MiB/s) + 128 MiB swap burst budget | `expert_cache.rs:1095-1137`, `expert_cache.rs:1533-1545` | MISSING | DEC | MEM-BOUNDED | S | A6 X17/X30, A5 G38 (SPLIT: SKIP) |
| MOE-WORKCLAIM | Work-claiming dispatch + spare-core-aware scheduling instead of barrier split | `cpu_moe.rs:5291-5337` | MISSING - static splits + barriers `ggml/src/ggml-cpu/ggml-cpu.c:604-640` | DEC | - | L | A6 K5/K9 (exploratory) |
| MOE-HYBRIDAFF | Windows hybrid P-core affinity selection for the worker | `cpu_worker.rs:147-156`, `cpu_worker.rs:383-546` | PARTIAL - `--cpu-mask`/priority exist `ggml-cpu.c:2482-2522`, `:2844-2917`; no efficiency-class selection | DEC | - | M | A6 U6 |
| MOE-ADAPTSPLIT | Feedback-adaptive GPU/CPU expert split (+ starvation probe) across prefill and family forwards | `gpu_model/prefill.rs:86-89`, `:1584-1625`; `hy4/forward.rs:633-690` | PARTIAL - fixed `--moe-cache-cpu-share` `common/arg.cpp:2775`, applied `llama-moe-cache.cpp:1531` | TTFT | - | M | A5 P6/P7, A8 M2, A2b top-4 |

### 1.5 GPU / offload / VRAM / prefill - `GPU-*` (26)

| ID | Feature | RS source (file:line) | llama.cpp today | Tier | Deps | Effort | Audit refs |
|---|---|---|---|---|---|---|---|
| GPU-CHUNKARENA | Prefill scratch shares the expert-pool arena (dynamic arena gate: MoE, single slot, no LoRA, no mapped experts, no growing KV) | `gpu_model.rs:1924-2000`, `gpu_model.rs:2972-2977`, `gpu_model.rs:1391-1407` | MISSING - compute buffers separate from MoE banks | MEM, TTFT | - | L | A5 G5/G6, A2b A8 |
| GPU-CHUNKREFIT | Refit pools below the chunk slab on chunk change + return VRAM after prefill; prefill host cache and fit-below eviction | `gpu_model.rs:2979-3096`, `gpu_model.rs:3128-3142`; `prefill.rs:393-400`, `:541-542`; `expert_cache.rs:1189-1341` | MISSING | MEM, TTFT | GPU-CHUNKARENA | L | A5 G7/G9, A6 X20/X21/X9 |
| GPU-CHUNKAUTO | Adaptive chunk sizing from prompt length (multiple of 256, min/max clamp, halve on failure) | `gpu_model.rs:3098-3124`; `prefill.rs:484-511` | MISSING - `n_ubatch` fixed at context creation | TTFT | GPU-CHUNKARENA | M | A5 G8, A8 P3 |
| GPU-PFPIPE | Pipelined prefill across device parts + pinned hand-off pool | `prefill.rs:557-676`, `prefill.rs:580-646` | MISSING - parts run sequentially per token | TTFT | - | L | A2b A6, A5 P10/P11 (multi-device only) |
| GPU-SHORTPF | Short-prompt bypass through the decode step | `gpu_model.rs:1107-1109` | MISSING | TTFT | - | S | A2b A7 |
| GPU-CHUNKEXACT | Exactness bypass: chunked prefill bit-matches the decode step or falls back; forced-chunked gate for testing | `prefill.rs:415-440` | MISSING - chunked prefill makes no bit-exactness promise | COR | - | M | A2b A2, A4 ad045a8/6a7e07e/4164a8b |
| GPU-MARGIN | VRAM margin floor enforced on every allocation of >=1 MiB (half-margin grace, one warning) | `gpu_model.rs:1358-1362`, `gpu_model.rs:2111-2118`; `backend.rs:399-410` | MISSING - `--vram-margin` absent | MEM | - | S | A2b D9, A5 G18, A8 B12 |
| GPU-POSTPOOL | Post-pool reserve accounting (prefetch ids, host-share hidden buffer, HC counts) | `gpu_model.rs:154-180` | MISSING | MEM | GPU-MARGIN | S | A5 G19 |
| GPU-WDDM | WDDM slack reserve on Windows | `gpu_model.rs:2143-2151` | MISSING | MEM | - | S | A5 G17 |
| GPU-POOLBUDGET | Derive the expert-pool budget from free VRAM - margin - reserves instead of a user number | `gpu_model.rs:1895-1916` | PARTIAL - user `--moe-cache-mib` split per device `src/llama-moe-cache.cpp:1049-1088` | MEM, DEC | GPU-MARGIN | M | A2b C10, A5 G20 |
| GPU-POOLRESIZE | Runtime expert-cache resize API (JSON report + resize while serving) | `gpu_model.rs:2906-2943` | MISSING (A6 X19 says context re-creation covers it) | MEM, TOOL | GPU-POOLBUDGET | M | A5 G34, A6 X19 (SPLIT: SKIP) |
| GPU-VISIONROOM | Temporary expert-cache shrink around a vision encode, restore after | `gpu_model.rs:3146-3178` | MISSING | MEM | GPU-POOLRESIZE | M | A5 G35 |
| GPU-DRAFTPOOL | Draft-model pool reservation in the derived budget (or `STRATA_DRAFT_POOL_MB`) | `gpu_model.rs:1349-1356`, `gpu_model.rs:1917-1923` | MISSING - draft model gets its own context in the server | MEM | GPU-POOLBUDGET | S | A5 G36 |
| GPU-PLEDBUF | PLE pinned double-buffered staging slots on a side stream with per-slot events | `gpu_model.rs:1572-1574`, `:2086-2107`, `:3343-3371` | MISSING - generic scheduler copies only | TTFT | - | M | A5 G23, A2b A9 (SPLIT: SKIP - RS-specific) |
| GPU-DENSEPF | Dense-weight prefetch while the combine waits; HIP dense ranges before GEMV | `gpu_model.rs:282-292`, `gpu_model.rs:2204-2218` | MISSING | DEC | - | S | A2b C6, A5 G26 |
| GPU-PFPROF | Prefill component profiler (`STRATA_PF_PROF=1`, per-part per-chunk timings) | `gpu_model/pf_prof.rs:1-113`; `prefill.rs:1250` | MISSING - llama-bench is end-to-end only | TOOL | - | S | A2b G6, A5 P12 |
| GPU-ASYNCROW | Async hidden-row read-back on a forked stream with event | `cuda/mod.rs:1586-1615`, `cuda/mod.rs:2076-2095` | MISSING - `ggml_backend_tensor_get` is synchronous | TTFT | - | S | A5 P13 |
| GPU-STAGE3 | Triple-buffered staging sections (copy group j+1 overlaps GEMM of group j) | `prefill.rs:24-40`, `prefill.rs:1106-1118` | PARTIAL - copy-callback overlap in the MoE reader | TTFT | - | M | A5 P3 |
| GPU-EARLYSTAGE | Early speculative staging of the next layer's predicted cold experts | `prefill.rs:1080-1148` | MISSING | TTFT | MOE-PFNEXT | M | A5 P4 |
| GPU-SMEMCARVE | SMEM carveout policy per kernel family | `cuda/mod.rs:604-666` | MISSING | DEC | - | S-M | A5 C5 |
| GPU-Q8CACHE | Keyed Q8 activation cache reused across integer GEMMs on the same X | `cuda/mod.rs:167-171` | MISSING - per-op quantize `ggml-cuda/ggml-cuda.cu:1957-2009` | DEC | - | S | A5 C15, A8 B7 (SPLIT: SKIP-micro) |
| GPU-VKOVERLAP | Vulkan batch/beside overlap when the tensor query allows a second stream | `vulkan/mod.rs:1280-1308`, `vulkan/mod.rs:1519-1559` | MISSING | TTFT | - | S | A5 V8 |
| GPU-VKMAILBOX | Vulkan host mailbox for the CPU worker | `vulkan/mod.rs:1615-1618` | MISSING | TTFT | - | S | A5 V9 |
| GPU-SPVSMEM | SPIR-V workgroup memory accounting (spec constants incl. SpecConstantOp) | `vulkan/spv_smem.rs:1-120` | MISSING | COR | - | M | A5 V10 |
| GPU-VKPREFLIGHT | Shared-memory preflight for every (kernel, specialization) pair before upload | `vulkan/preflight.rs:14-137` | MISSING | COR | GPU-SPVSMEM | M | A5 V11 |
| GPU-HIPARENA | HIP weight arena: 64 MiB chunks, 256 B alignment, first-fit, views keep chunks alive | `gpu_model/arena.rs:17-71` | MISSING (A5 G4: gallocr packs weights, EQ concept) | MEM | - | M | A2b D10, A5 G4 (SPLIT: EQ concept) |

### 1.6 KV cache - `KV-*` (9)

| ID | Feature | RS source (file:line) | llama.cpp today | Tier | Deps | Effort | Audit refs |
|---|---|---|---|---|---|---|---|
| KV-GROW | On-demand per-slot KV growth (start 512/256, double toward need, per-slot registry, slot count from VRAM) | `gpu_model.rs:26-37`, `gpu_model.rs:1141-1154`, `gpu_model.rs:1448-1471`, `gpu_model.rs:2267-2268`, `gpu_model.rs:2626-2640` | MISSING - KV sized at init `src/llama-kv-cache.cpp:233-234` | MEM | - | L | A2b D1, A5 G10/G15/G16 |
| KV-LADDER | Halving retry ladder when a reserve fails | `gpu_model.rs:30-33`, `gpu_model.rs:2677-2686` | MISSING | MEM | KV-GROW | S | A5 G11 |
| KV-WINDOW | Sliding-window fallback + KV row shift with ring/mask-aligned drops | `gpu_model.rs:34-38`, `gpu_model.rs:2641-2710`, `gpu_model.rs:2714-2729` | MISSING - static SWA only `src/llama-kv-cache-iswa.cpp` | MEM | KV-GROW | M | A2b D2, A5 G12/G11b |
| KV-SHRINK | KV growth funded by shrinking the expert pool (shortfall + margin + 64 MiB slack) | `gpu_model.rs:41-48`, `gpu_model.rs:2757-2771` | MISSING | MEM, DEC | KV-GROW | M | A5 G13 |
| KV-RESIZE | `kv_move` / `kv_resize` (all-or-nothing, covers the MTP head, drops graphs) | `gpu_model.rs:2712-2733` | MISSING | MEM | KV-GROW | M | A2b D3 |
| KV-SNAP | Snapshot buffers for speculative rollback (stride 4, `SNAP_MAX=16`, lazy alloc) + chunked verify/replay rollback | `gpu_model.rs:846-850`, `gpu_model.rs:1478-1489`; `model.rs:1625-1941` | PARTIAL - full-state host roundtrip save/restore; recurrent rollback `src/llama-context.cpp:187-193` | COR | - | M | A5 G30, A8 M20 (EQ), A2b B3, A7 M2 |
| KV-HOSTSEL | Per-layer host KV selection (`--kv-host N|all`) | `host_attn.rs:428-435` | MISSING - `-nkvo` is all-or-nothing `common/arg.cpp:2411-2412` | MEM | - | S | A7 H2, A2b D5 |
| KV-HOSTPREFILL | Host-layer KV copies for prefill | `gpu_model.rs:956` | MISSING | TTFT | KV-HOSTSEL | S | A2b D6 |
| KV-TURBO | TurboQuant KV type: Lloyd-Max 2/3/4-bit centroids, Turbo4/Turbo3 packing, QJL 1-bit residual | `kv_turbo.rs:30-196` | MISSING - ggml KV types are uniform block quant; WHT rotation already exists `src/llama-kv-cache.cpp:21-27`, `:350-367` | MEM | - | L | A2b D7, A7 Q2-Q5, A8 P19 |

### 1.7 Attention kernels - `ATTN-*` (4)

| ID | Feature | RS source (file:line) | llama.cpp today | Tier | Deps | Effort | Audit refs |
|---|---|---|---|---|---|---|---|
| ATTN-HOSTROW | Multi-token KV row sharing: each cache row read once for all verify tokens | `host_attn.rs:85-89` | MISSING - FA runs per token/ubatch | DEC | KV-HOSTSEL | M | A7 H11, A2b D5 |
| ATTN-HOSTVSKIP | Zero-weight V row skipping (softmax weights below -88 become exact 0) | `host_attn.rs:507-532` | MISSING | DEC | KV-HOSTSEL | M | A7 H12 |
| ATTN-HEADTILE | Head-tiling heuristic balancing workers without splitting a KV group | `host_attn.rs:347-373` | MISSING | DEC | KV-HOSTSEL | S | A7 H14 |
| ATTN-DELTAAVX2 | AVX2 DeltaNet state-update kernel (8 value rows, GPU lane order, separate mul/add) | `model/delta_avx2.rs:1-99` | PARTIAL - generic GDN `ggml/src/ggml-cpu/ops.cpp:11334-11588`; RVV specialization only | DEC | - | M | A7 D1 |

### 1.8 Speculation - `SPEC-*` (9)

| ID | Feature | RS source (file:line) | llama.cpp today | Tier | Deps | Effort | Audit refs |
|---|---|---|---|---|---|---|---|
| SPEC-TREE-CORE | DraftTree + GraftConfig + expand (standard/small) + graft + candidate sanitization | `spec_tree.rs:74-112`, `:462-487`, `:522-543`, `:633-810` | MISSING - speculative decoding is linear `common/speculative.cpp` | DEC | - | L | A7 S1-S6, A2b E3 |
| SPEC-TREE-PLAN | Budgeted verification plan + root-aware verification layout (ancestor chains/masks, capacity clamp) | `spec_tree.rs:852-934`, `:1040-1540` | MISSING | DEC | SPEC-TREE-CORE | M | A7 S7/S8 |
| SPEC-TREE-VERIFY | Tree verification laws (greedy, target-sampling-match, Leviathan) + model-side tree layout logits/commit/self-test + tree verification forward | `spec_tree.rs:1561-1854`; `model.rs:1701-1882`; `gpu_model.rs:855-952`; `ops.rs:724-1201` | MISSING - linear rejection only | DEC, COR | SPEC-TREE-PLAN | L | A7 S9-S11, M3/M4, O18-O20; A2b B4/E6 |
| SPEC-TREE-SCHED | OnlineScheduler: heuristic margin + optional trained JSON weights + decision log | `spec_tree.rs:1940-2448` | MISSING | DEC | SPEC-TREE-CORE | M | A7 S12, A2b G4 |
| SPEC-TREE-CPU | CPU tree helpers: layout build from the n-gram source with EOS filter, middle-drafter graft, path truncation, stats JSON | `cpu_tree.rs:98-236`, `cpu_tree.rs:302-430` | MISSING | DEC | SPEC-TREE-CORE | M | A2b E6, A7 T1/T2 (EQ) |
| SPEC-DRAFTGATE | Acceptance-adaptive draft widths (12-step window, bypass after collapse, DFlash pause) | `gpu_model.rs:130-140`, `:774-838`, `:1086-1097` | MISSING - fixed `--draft-max`; only ngram_mod reset `common/speculative.cpp:2573`, `:2711-2718` | DEC | - | M | A2b E1, A5 G31 (SPLIT: scope-SKIP) |
| SPEC-MTPSHORT | MTP shortlist head (sorted vocab subset, auto-disable after 4 out-of-shortlist tokens) | `gpu_model.rs:754-760` | MISSING | DEC | - | S | A2b E2 |
| SPEC-SOLO | SoloSpec LiteTree stack: head config, SHA-256 pinned loading, PEFT adapter mapping, BF16 boundary, projection tables, CPU scorer, best-first tree, carry rows, tree integration, eligibility gate, draft lane | `solospec.rs:27-32`, `:851-1680`, `:1784-2933`, `:3451-4178`; `model.rs:4519-4865` | MISSING - no SoloSpec lane (EAGLE3/DFlash/DSpark exist `common/common.h:179-184`) | DEC | SPEC-TREE-CORE | L | A7 SS1-SS6/SS8-SS12, A2b E4, A8 P24 (SPLIT: WIP-SKIP) |
| SPEC-SOLO-GPU | GPU LiteTree scorer (device upload, batched scoring) | `solospec.rs:2367-2486` | MISSING | DEC | SPEC-SOLO | M | A7 SS7 |

### 1.9 N-gram - `NG-*` (9)

| ID | Feature | RS source (file:line) | llama.cpp today | Tier | Deps | Effort | Audit refs |
|---|---|---|---|---|---|---|---|
| NG-CANDAPI | Immutable candidate-set API + tree adapter (metadata order/matched_n/confidence, newly-generated filter, top_m) | `ngram.rs:2141-2499`, `ngram.rs:2584-2646` | MISSING - drafters mutate state and return a token list | DEC | - | M | A7 N15 |
| NG-PMIN | `p_min` confidence truncation | `ngram.rs:1448-1495` | MISSING - "n-gram drafters ignore p_min" `common/speculative.cpp:3466` | DEC | - | S | A7 N9, A4 f111e6e |
| NG-AIMD | AIMD draft cap (grow on acceptance, halve on zero-accept) | `ngram.rs:1738-1739`, `ngram.rs:1999-2002` | MISSING - fixed `n_draft` | DEC | - | S | A7 N13 |
| NG-RECENCY | Recency-decayed candidate weights (`0.5^rank`) | `ngram.rs:63-136`, `ngram.rs:213-247` | MISSING - first match only | DEC | NG-CANDAPI | S | A7 N8 |
| NG-PRESEED | Corpus preseed of the caches (text files, windows 8192 / overlap 256) | `ngram.rs:1604-1691` | MISSING - only prebuilt binary cache load | TTFT | - | M | A7 N11, A4 125b9cc/eb11e51 |
| NG-EOS | EOS-aware simple draft | `ngram.rs:141-248`, `ngram.rs:380-432` | MISSING | COR | - | S | A7 N7 |
| NG-VOCAB | Vocabulary filtering of keys/candidates | `ngram.rs:1577-1595` | MISSING | COR | - | S | A7 N10 |
| NG-PRUNE | Prune/cap entries with deterministic tie-break | `ngram.rs:1693-1718` | MISSING | MEM | - | S | A7 N12 |
| NG-COOLDOWN | Short cooldown after a bad verify | `ngram.rs:1737`, `ngram.rs:1858`, `ngram.rs:1890` | MISSING | DEC | - | S | A7 N14 |

### 1.10 Sampling / grammar - `SAM-*` (4)

| ID | Feature | RS source (file:line) | llama.cpp today | Tier | Deps | Effort | Audit refs |
|---|---|---|---|---|---|---|---|
| SAM-RNG | Position-keyed SplitMix64 RNG keyed by `(seed, draw counter)` - independent of scheduling/interleaving | `ops.rs:759-781` | MISSING - `std::mt19937` per sampler `src/llama-sampler.cpp:1129`, `:1414` | COR | - | M | A7 O16 |
| SAM-PHASETEMP | Phase temperatures (inside `think` and after) | `ops.rs:402-406`, `ops.rs:421-423` | MISSING | COR | - | S | A7 O13 |
| SAM-TOOLPEN | Tool-tag penalty exemption (tool-call spans excluded from penalty history) | `ops.rs:559`, `ops.rs:611-619` | MISSING | COR | - | S | A7 O11 |
| SAM-GRAMBUDGET | Grammar resource budgets: parse expansion caps, runtime stack/step caps, JSON-schema depth/size budget | `grammar.rs:439-449`, `grammar.rs:615-679`, `grammar.rs:186-220` | MISSING - only parse recursion limit `src/llama-grammar.cpp:664` | COR, TOOL | - | M | A7 G3/G9 |

### 1.11 Loader / prefetch - `LOAD-*` (10)

| ID | Feature | RS source (file:line) | llama.cpp today | Tier | Deps | Effort | Audit refs |
|---|---|---|---|---|---|---|---|
| LOAD-PRELOAD | Threaded background model preload (4 threads, 2 MiB pieces, cancel + permit) | `weights.rs:1373-1492` | MISSING - synchronous `MAP_POPULATE` `src/llama-mmap.cpp:721` | TTFT | - | M | A6 W22/W23 |
| LOAD-NETFST | Network-filesystem detection; disable preload/arena reads on cifs/smb/nfs/9p/fuse | `weights.rs:660-674` | MISSING | TTFT, COR | LOAD-PRELOAD | S | A6 W17 |
| LOAD-BTRFS | btrfs compression advisory (mountinfo + FS_IOC_GETFLAGS) | `weights.rs:676-722` | MISSING | DEC | - | S | A6 W18 |
| LOAD-READPOLICY | Table read-mode policy: pread / O_DIRECT / mmap auto by RAM fit and filesystem | `weights.rs:724-838` | PARTIAL - O_DIRECT file support `src/llama-mmap.cpp:421`; lazy tensors `src/llama-model-loader.h:70` | TTFT, DEC | - | M | A6 W19 |
| LOAD-PREAD | Direct coalesced span row reader (preadv) + bounded pread mode for tier rows | `weights.rs:922-1217`; `klsb/packed.rs:559-584` | PARTIAL - lazy read `src/llama-model-loader.cpp:1199-1228` | DEC | LOAD-READPOLICY | M | A6 W21, A2a O16, A4 6545e81 |
| LOAD-PREFQ | Bounded low-priority prefetch queue (64 batches, drop on overflow, below-normal thread) | `weights.rs:1642-1679` | PARTIAL - engram prefetch threads `ggml-cpu/engram.c:381`; MoE reader `src/llama-moe-cache.cpp:411-530` | DEC | - | S | A6 W29, A2a O4 |
| LOAD-COLD | `cold()` / `drop_cached()` page lifecycle after upload (`MADV_DONTNEED` / `MADV_PAGEOUT`) | `weights.rs:1614-1640` | MISSING | MEM, DEC | - | S | A6 W26/W28 |
| LOAD-PLEHOT | PLE/Engram bounded hot-row cache with pinned slab, prewarm profile and deterministic row prefetch | `main.rs:392-407`; `gguf.rs:61-111`; `gpu_model.rs:3392-3417` | PARTIAL - lazy per-row reads with prefetch `src/llama-model-loader.h:70`, `src/llama-model.cpp:2013-2015`; no bounded pinned hot set | TTFT, DEC | - | M | A8 P8, A5 G24 |
| LOAD-DEFERPF | Deferred background page-cache preload until after GPU init/upload/warm-up (cancellable) | `gguf.rs:50-87`, `gguf.rs:315-330` | MISSING - prefetch at mapping creation `src/llama-mmap.cpp:721`, `:741-751`, `llama-model-loader.cpp:1662` | TTFT | LOAD-PRELOAD | S | A8 P7 |
| LOAD-SIDEADV | Sidecar mapping advice: `MADV_HUGEPAGE` + `MADV_RANDOM` + `MADV_DONTDUMP` | `weights.rs:582-607` | PARTIAL - `MADV_RANDOM` only `src/llama-mmap.cpp:747`, `:750` | MEM | - | S | A6 W14, A2a O2 |

### 1.12 Memory residency - `MEM-*` (8)

| ID | Feature | RS source (file:line) | llama.cpp today | Tier | Deps | Effort | Audit refs |
|---|---|---|---|---|---|---|---|
| MEM-WSCAP | Working-set cap from env, floored at the resident arena | `memory.rs:90-138` | MISSING as a cap - llama.cpp only grows the WS quota `src/llama-mmap.cpp:988-1001` | MEM, COR | - | M | A6 M4/M5, A5 G38 (SPLIT: SKIP) |
| MEM-BOUNDED | Bounded-memory mode predicate (mapped > 2x available RAM) | `memory.rs:140-152` | MISSING | MEM | MEM-WSCAP | S | A6 M6 |
| MEM-THREADCAP | Thread caps in bounded mode (>4x -> 2, >2x -> 4) | `memory.rs:154-168` | MISSING | DEC | MEM-BOUNDED | S | A6 M7 |
| MEM-GOVERNOR | 4 s working-set governor (true WS, arena floor, 6 GiB file-page room) | `memory.rs:170-258` | MISSING - one-shot `SetProcessWorkingSetSize` `src/llama-mmap.cpp:997` | MEM | MEM-WSCAP | M | A6 M8, A4 6908f66/6545e81 |
| MEM-PINARENA | File-backed lazy pin arena for hot sidecar spans (RAM/file storage, rebased idx, lazy rec/Q4 materialization, munlock) | `klsb.rs:53-191`, `klsb.rs:223-225`; `klsb/packed.rs:830-1100` | MISSING | MEM, DEC | SIDE-VIEW | L | A2a O11, A4 930e0f0/9753818/6794e86/0733720 |
| MEM-LPARENA | Large-page RAM arena + best-effort VirtualLock with working-set raise | `klsb/packed.rs:77-104`, `:183-337` | MISSING | MEM | MEM-PINARENA | M | A2a O15, A4 73a8523/0733720 |
| MEM-PKT-TIER | PKT1 packed BF16 tier: pre-decoded u16 rows keyed by (entry, elem_base), profile-hash validated, u16 view, tier-active cache default 0 | `klsb/packed.rs:20-160`, `:339-610`; `klsb.rs` `packed_active` | MISSING | DEC, MEM | SIDE-VIEW | L | A2a O13/O22, A4 36f3c0d/5448cf1/6545e81 |
| MEM-PKT2 | PKT2 entropy codec: sign plane, exponent RUN3 + canonical Huffman (<=12), 7-bit mantissas, Inf/NaN pool, 256-block seeking, 12-bit LUT | `klsb/ent.rs:1-346` | MISSING | MEM, DEC | MEM-PKT-TIER | L | A2a O14, A4 eac2b97 |

### 1.13 Serving / product - `SRV-*` (3)

| ID | Feature | RS source (file:line) | llama.cpp today | Tier | Deps | Effort | Audit refs |
|---|---|---|---|---|---|---|---|
| SRV-PARK | Automatic conversation-state parking pool in host RAM: owner isolation, fits predicate, prefix reuse, system-prompt stash | `gpu_model.rs:335-367`, `:790-839`, `:4555-4568`; `prefill.rs:740-752` | PARTIAL - state save/restore `src/llama-context.cpp:3889-4149`; server slot cache `tools/server/server-context.cpp:3205-3267` | TTFT | - | M | A5 G29, A2b D4 (SPLIT: EQ), A8 P2 (EQ) |
| SRV-WARMUP | Real 512-token warm-up prefill at load (fills expert + page caches), then reset | `serve.rs:254-263` | PARTIAL - server `--warmup` is an empty run `tools/server/server-context.cpp:1287` | TTFT | - | S | A8 P6, A2b G2 |
| SRV-CALIBRATE | Runtime calibration auto-search (low-discrepancy sweep, multi-start descent, joint polish, budgeted, weighted-geomean objective, JSON trace, 2% write threshold) for chunk/spec/split knobs | `calibrate.rs:1-19`, `calibrate.rs:81-213`; `main.rs:6688-6879` | MISSING - llama-bench measures only; `tools/tuning` is an offline Metal tuner | TTFT, DEC, TOOL | - | L | A2b G5, A8 P4 |

### 1.14 Model families / vision - `FAM-*` (3)

| ID | Feature | RS source (file:line) | llama.cpp today | Tier | Deps | Effort | Audit refs |
|---|---|---|---|---|---|---|---|
| FAM-MULTIGEMV | Multi-GPU batched GEMV: one GEMV per matrix on every GPU before one readback per GPU | `deepseek/mat.rs:640-690` | MISSING - per-device split execution, no cross-device batch-then-readback | DEC | - | M | A8 M4 |
| FAM-VISIONEST | Token count + peak VRAM estimate before a vision encode | `vision/projector.rs:72-110` | PARTIAL - token counts only after preprocessing; no per-encode peak prediction | MEM, COR | - | S | A8 V4 |
| FAM-IMGHASH | Image-hash prefix-cache keys (`1<<31 | hash(image)`) so cached prefixes only extend past byte-identical images | `vision/prompt.rs:23-32`; `main.rs:2859` | PARTIAL - mtmd tokens carry an optional id `tools/mtmd/mtmd.cpp:201`, `:314`, `:393`; server prefix cache not keyed on image content | TTFT | - | S | A8 V6 |

---

## 2. Appendix A - SKIP items (documented, not to be ported)

| # | Item | Audit refs | Reason |
|---|---|---|---|
| APX-S01 | Zero-copy prefill staging (read missed expert GEMMs in place instead of staging) | A5 P8, A2b A5 | Measured slower in RS itself: 2.91 vs 4.18 ms/step, pp 953 vs 879 tok/s. The VRAM-saving mapping variant is kept as MOE-ZCMAP. |
| APX-S02 | Expert memory options: anonymous arena copy, mlock, prefill-CPU, fixed CPU fraction | A8 P9 | llama.cpp's MoE direct-I/O + pinned host slots already solve the cold-miss problem. |
| APX-S03 | NVRTC loaded by name + cubin disk cache | A5 C1/C2 | Build/distribution mechanism llama.cpp does not share (CMake AOT). |
| APX-S04 | Runtime HIP/hiprtc loading, race-free library lifetime | A5 H1/H10 | llama.cpp HIP is built with hipcc/ROCm. |
| APX-S05 | Kernel profiling `STRATA_KPROF` | A5 C18 | Debug tooling only. |
| APX-S06 | GigaChat 4 architecture | A8 M21 | Architecture support, not an optimization; RS-specific (no llama.cpp model file). |
| APX-S07 | Engram-Nine MPHF hot tier | A8 M16 | Measured ~11-12% throughput cost, no consistent loss gain; off by default. |
| APX-S08 | Docker sandbox, MCP client, self-update | A8 P14/P15/P16 | Product features, not inference performance. |
| APX-S09 | SSRF-safe remote image fetch | A8 V7 | Security hardening, not perf; separate track. |
| APX-S10 | AMDGPU queue kick (driver timeout workaround) | A8 B8 | Driver-specific workaround. |
| APX-S11 | Fixed expert placement | A8 P22 | Debug/parity knob; already covered as the fixed-experts flag inside MOE-PROFILE. |
| APX-S12 | PTQ1_0 in-place repack | A6 W6 | llama.cpp has no PTQ family; it has its own repack. |
| APX-S13 | Bake LoRA into weights at load | A6 W7 | llama.cpp applies adapters per graph by design. |
| APX-S14 | `preloaded()` readahead gate | A6 W25 | Only meaningful together with LOAD-PRELOAD. |
| APX-S15 | Pool split at 2 GiB | A6 X3 | RS allocator constraint; ggml buffers do not need it. |
| APX-S16 | Mailbox word layout, sequence channel, WC fences/stream loads, done-wait, hot-wait handshake | A6 U1/U4/U7/U8/U9/U10/U13/U16 | RS split-process architecture; llama.cpp merges the CPU share in-graph. Only the refinements survive as MOE-MAILBOX. |
| APX-S17 | CPU MoE chunk heuristics + debug env knobs | A6 K4/K11 | Kernel-internal tuning/debug. |
| APX-S18 | Canonical BF16 dense matvec in weights.rs | A6 W4 | Covered by QNT-CANONBF16. |
| APX-S19 | Host-attn Q4 permutation, polynomial exp, profiling, mailbox worker | A7 H4/H6/H16/H17 | Layout detail, different accuracy contract, diagnostic, design-specific. |
| APX-S20 | GPU-order CPU mirrors (RMS norm, norm gate, l2 norm, decode attention) | A7 O1/O2/O3/M5 | Bit-exact CPU=GPU mirror exists only to serve RS's parity contract. |
| APX-S21 | LoRA delta BF16 contract | A7 O21 | RS bit-exactness contract; llama.cpp's LoRA math has its own order. |
| APX-S22 | DeltaNet AVX2 equivalence test | A7 D2 | Test-only. |
| APX-S23 | QSA sparse indexer; PLE input staging | A2b A10/A9 | RS-specific architecture (PLE staging split with GPU-PLEDBUF). |
| APX-S24 | Hyper-connection fusions; mHC Sinkhorn router | A2b F5/F7 | RS-specific architecture. |
| APX-S25 | Backend build model (runtime NVRTC/hiprtc, Vulkan per-buffer allocation) | A2b F8 | Different build model by design. |
| APX-S26 | RPC layer-stage pipeline | A2b G7 | Multi-machine design; ggml-rpc already covers tensor offload. |
| APX-S27 | SoloSpec CUDA draft kernels as a standalone skip | A5 K23 | Not skipped after all - carried by SPEC-SOLO-GPU (A7 SS7 PORT). |
| APX-S28 | Working-set trim after load | A5 G37 vs A6 W11 | Equivalent exists: one-shot trim `src/llama-mmap.cpp:988-1001`. |
| APX-S29 | `SAME_X` int8 reuse micro-optimization | A8 B7 | Covered by GPU-Q8CACHE (A5 C15 PORT). |

## 3. Appendix B - EQUIVALENT-EXISTS families (grouped; every audit ID accounted)

| # | Family | Audit IDs covered | Reason |
|---|---|---|---|
| APX-E01 | Backend/GPU plumbing | A5 G1, G2, G4, G14, G21, G27, G28, G32, G33; C3, C4, C6-C14, C16, C17; H3-H9; K1-K22, K24; V1-V7, V12, V13 | ggml-cuda pools/graphs/pinned memory/VMM, Vulkan specialization constants and queues, RPC, KLSB slab, FA/GEMM/GEMV families already exist. |
| APX-E02 | MoE cache policy + family code | A2b C1, C2, C11, C12, C13; A6 X1, X2, X5, X7, X10, X22, X23, X25, X27, X29, T1, T2; A8 M1, M5, M6, M7, M8, M10-M15, M17-M20 | `llama-moe-cache` CRF/class-LRU + direct I/O + pinned slots is at least as strong; family code is a reference of the corresponding llama.cpp model. |
| APX-E03 | Prefill / serving / spec basics | A2b A1, A4, A11, B1, B2, B3, D4, G1, G2, G3, G8, G9, G10; A5 P1, P2, P5, P9, P16, P17; A8 P1, P2, P5, P10-P13, P17, P18, P20, P25; A7 P1-P3, G1, G2, G4-G8, G10, M1, M6-M15, O4, O6-O10, O12, O14, O15, O17 | ubatch loop, continuous batching, flash attention, grammar engine, sampler stack, state save/restore already exist. |
| APX-E04 | KV / attention basics | A7 H1, H3, H5, H7-H10, H13, H15; Q1, Q6; A2b D5 (part); A8 B1-B6, B9-B11 | CPU flash attention, KV types, split-merge, graph capture exist. |
| APX-E05 | Memory mapping / prefetch / GEMM | A6 W1-W3, W5, W8-W13, W15, W16, W20, W24, W27, W30, W31; A2a O1, O3, O19; A5 G14, G21 | `llama-mmap` madvise/prefetch, `MAP_POPULATE`, mlock, ggml GEMM and the engram anchor LUT already exist. |
| APX-E06 | Carson patches already ported | A1 0002, 0003, 0006, 0007, 0008, 0009, 0010, 0011, 0015 | Already in the live tree (some superseded by newer in-tree designs); nothing to port. |
| APX-E07 | Sidecar optimizations already present | A2a O12 (expert cache ~ `llama-moe-cache`), O19 (anchor LUT `ggml-cpu/engram.c:599-626`, `engram_klsb_msvc.c:134-149`) | Existing machinery covers the mechanism. |

---

## 4. Implementation batching plan

Rule: batches in the **same wave** are file-disjoint so parallel implementers never touch the same
file; a file may recur in a **later** wave once the earlier batch has landed. The sidecar chain comes
first - it is already in flight: **SB1 v6 CPU, SB2 fused AVX2, SB3 CUDA+guard**.

| Batch | Wave | Rows | Primary files touched | Depends on |
|---|---|---|---|---|
| SB1 `sidecar-cpu-v6` (in flight) | 1 | SIDE-VIEW, SIDE-PARSE, SIDE-SEG, SIDE-DECODE, SIDE-VALID, SIDE-VALMODES, SIDE-HASHCACHE, SIDE-DEEPCRC, SIDE-GUARD (CPU half) - 9 | `ggml/src/ggml-cpu/engram.h`, `engram.c`, `engram_klsb_msvc.c`, `quants.c` | - |
| KV1 `kv-elastic-turbo` | 1 | KV-GROW, KV-LADDER, KV-WINDOW, KV-SHRINK, KV-RESIZE, KV-SNAP, KV-TURBO - 7 | `src/llama-kv-cache.cpp/.h`, `src/llama-context.cpp` | - |
| MOE1 `moe-profile-prefetch` | 1 | MOE-PROFILE, MOE-PFNEXT, MOE-PFILL, MOE-L2PF, MOE-PAGEADV, MOE-RETRY - 6 | `src/llama-moe-cache.cpp/.h` | - |
| LOAD1 `loader-memory` | 1 | LOAD-PRELOAD, LOAD-NETFST, LOAD-BTRFS, LOAD-READPOLICY, LOAD-PREAD, LOAD-PREFQ, LOAD-COLD, LOAD-SIDEADV, LOAD-DEFERPF, MEM-WSCAP, MEM-BOUNDED, MEM-THREADCAP, MEM-GOVERNOR - 13 | `src/llama-mmap.cpp/.h`, `src/llama-model-loader.cpp` | - |
| SAM1 `sampling-grammar` | 1 | SAM-RNG, SAM-PHASETEMP, SAM-TOOLPEN, SAM-GRAMBUDGET - 4 | `src/llama-sampler.cpp`, `common/sampling.cpp`, `src/llama-grammar.cpp`, `common/json-schema-to-grammar.cpp` | - |
| CAR1 `carson-tooling` | 1 | Q12-PROFILE, Q12-RPCDCT - 2 | `ggml/src/ggml-backend-meta.cpp`, `ggml/src/ggml-backend.cpp` | - |
| SB2 `sidecar-fused-v6` | 2 | SIDE-FUSED, SIDE-ZCVIEW, QNT-SAFEACC, QNT-AVX512FB, QNT-FMACTRL - 5 | `ggml/src/ggml-cpu/quants.c`, `quants.h`, `ggml/src/ggml-cpu/CMakeLists.txt` (arch flags) | SB1 |
| SB3 `sidecar-cuda-v6` | 2 | SIDE-CUDA, SIDE-REBASE, SIDE-GUARD (CUDA half) - 2 | `ggml/src/ggml-cuda/klsb-cuda.cuh`, `ggml/src/ggml-cuda/ggml-cuda.cu` | SB1 (index/format spec) |
| NG1 `ngram-quality` | 2 | NG-CANDAPI, NG-PMIN, NG-AIMD, NG-RECENCY, NG-PRESEED, NG-EOS, NG-VOCAB, NG-PRUNE, NG-COOLDOWN - 9 | `common/ngram-cache.cpp/.h`, `common/ngram-map.cpp`, `common/ngram-mod.cpp`, `common/speculative.h` | - |
| PF1 `prefill-arena` | 2 | GPU-CHUNKARENA, GPU-CHUNKREFIT, GPU-CHUNKAUTO, GPU-CHUNKEXACT - 4 | `src/llama-context.cpp`, `src/llama-moe-cache.cpp`, `src/llama-graph.cpp` | KV1, MOE1 |
| VK1 `vulkan-carson` | 2 | Q12-MMVCOLS, Q12-NUMCOLS, Q12-XEFA, Q12-Q11BVK, Q12-Q12KVVK - 5 | `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, `vulkan-shaders/*` (new `.comp`), `vulkan-shaders-gen.cpp` | - |
| HA1 `host-attn-kernels` | 2 | KV-HOSTSEL, KV-HOSTPREFILL, ATTN-HOSTROW, ATTN-HOSTVSKIP, ATTN-HEADTILE - 5 | `ggml/src/ggml-cpu/ops.cpp`, `src/llama-kv-cache.cpp` | KV1 |
| TREE1 `tree-core` | 3 | SPEC-TREE-CORE, SPEC-TREE-PLAN, SPEC-TREE-CPU - 3 | `common/speculative.cpp/.h`, `common/sampling.cpp` | SAM1 |
| TIER1 `packed-tier-pin` | 3 | MEM-PKT-TIER, MEM-PKT2, MEM-PINARENA, MEM-LPARENA - 4 | `src/klsb-tier.cpp/.h` (new), `ggml/src/ggml-cpu/engram.c` | SB1, SB2 |
| VRAM1 `vram-budget-arena` | 3 | GPU-MARGIN, GPU-POSTPOOL, GPU-WDDM, GPU-POOLBUDGET, GPU-POOLRESIZE, GPU-VISIONROOM, GPU-DRAFTPOOL, GPU-HIPARENA - 8 | `src/llama-moe-cache.cpp`, `src/llama-context.cpp`, `ggml/src/ggml-cuda/ggml-cuda.cu` (allocator/VMM) | MOE1, PF1 |
| NUM1 `numerics-contract` | 3 | QNT-EXPRN, QNT-COMBINE, QNT-CANONBF16 - 3 | `ggml/src/ggml-cpu/vec.cpp`, `ggml/src/ggml-cpu/engram.c`, `src/llama-graph.cpp`, `ggml/src/ggml-cuda/common.cuh` | SB2 |
| ATTN1 `attention-delta-avx2` | 3 | ATTN-DELTAAVX2 - 1 | `ggml/src/ggml-cpu/ops.cpp` | HA1 |
| TREE2 `tree-verify-sched-solo` | 4 | SPEC-TREE-VERIFY, SPEC-TREE-SCHED, SPEC-DRAFTGATE, SPEC-MTPSHORT, SPEC-SOLO, SPEC-SOLO-GPU - 6 | `common/speculative.cpp`, `src/llama-graph.cpp`, `src/llama-sampler.cpp` | TREE1, NG1 |
| MOE2 `moe-exec-misc` | 4 | MOE-STAGECOST, MOE-ADAPTSPLIT, MOE-MAILBOX, MOE-TAILSKIP, MOE-HOSTSHARE, MOE-ZCMAP, MOE-FILLPACE, MOE-WORKCLAIM, MOE-HYBRIDAFF - 9 | `src/llama-moe-cache.cpp/.h`, `src/llama-context.cpp`, `ggml/src/ggml-cpu/ggml-cpu.c` | VRAM1 |
| SRV1 `serving-families` | 4 | SRV-PARK, SRV-WARMUP, SRV-CALIBRATE, FAM-MULTIGEMV, FAM-VISIONEST, FAM-IMGHASH - 6 | `tools/server/server-context.cpp`, `common/common.cpp`, `common/arg.cpp`, `tools/mtmd/mtmd.cpp` | - |
| GPU2 `gpu-misc-prefetch-ple` | 5 | GPU-PLEDBUF, LOAD-PLEHOT, GPU-DENSEPF, GPU-PFPROF, GPU-ASYNCROW, GPU-STAGE3, GPU-EARLYSTAGE, GPU-SMEMCARVE, GPU-Q8CACHE, GPU-VKOVERLAP, GPU-VKMAILBOX, GPU-SPVSMEM, GPU-VKPREFLIGHT, GPU-PFPIPE, GPU-SHORTPF - 15 | `src/llama-context.cpp`, `src/llama-model-loader.cpp`, `ggml/src/ggml-cuda/*`, `ggml/src/ggml-vulkan/*` | PF1, VK1, MOE2 |

Notes:
- SB2 and SB3 are file-disjoint (`quants.c` vs `klsb-cuda.cuh`) and can run in parallel once SB1's
  format work is stable; the ledger chain lists them as B1 -> B2 -> B3, so SB3 may also wait for SB2.
- TIER1 and NUM1 both need `engram.c`; TIER1 runs first in the wave, NUM1's engram work is a follow-up
  edit in the same wave only after TIER1 lands (or split NUM1 to wave 4 if strict parallelism is wanted).
- MOE2 and GPU2 are ordered because both touch `llama-context.cpp` / CUDA sources.

---

## 5. Critical path

Shortest sequence that makes the v6 sidecar exact path run end-to-end, then unblocks TTFT:

1. **SIDE-VIEW** (SB1) - view carries raw idx + width, version, flags, rec_bytes.
2. **SIDE-PARSE** (SB1) - both parsers (MSVC is the only one compiled on Windows,
   `ggml/src/ggml-cpu/CMakeLists.txt:31-32`) accept v4/v6; the real file is v6 (header `ver=6`,
   557 entries, `data_off=58112`).
3. **SIDE-SEG** (SB1) - segment idx widening + last-block end.
4. **SIDE-DECODE + SIDE-VALID** (SB1) - scalar exact decode with per-block validation; CPU exact path is
   then functional through the materialize fallback.
5. **SIDE-GUARD** (SB1 CPU / SB3 CUDA) - closes the silent lossy fallthrough immediately
   (`klsb-cuda.cuh:154` today).
6. **SIDE-FUSED** (SB2) - fused AVX2 v6/v4 dot with QNT-FMACTRL + QNT-AVX512FB so the CPU prefill/decode
   path is fast **and** bit-faithful.
7. **SIDE-CUDA** (SB3, parallel with SB2) - CUDA v6/v4 exact decode and expert kernel; the v6 exact path
   is then end-to-end on CPU and GPU.

**Then the TTFT unblock.** The exact path is correct after step 7 but TTFT is still fault-bound: the
sidecar gets no prefetch (TTFT_ANALYSIS.md §3 B1/B3). The first TTFT wins are the rows that hide sidecar
and expert I/O: SIDE-FUSED's 32-block prefetch (SB2), MOE-PFNEXT + LOAD-PREFQ (queued in MOE1/LOAD1,
already startable in wave 1), KV-GROW (KV1, long context without OOM), and GPU-EARLYSTAGE / GPU-STAGE3
plus GPU-CHUNKAUTO/CHUNKARENA (PF1/GPU2). The fork-side slab LRU/upload overlap and KLSB counters noted
in TTFT_ANALYSIS §4 (B3/B5) layer on top of SIDE-CUDA/SIDE-REBASE.

---

## 6. Statistics

| Metric | Count |
|---|---|
| Audit reports consolidated | 9 (A1, A2a, A2b, A3, A4, A5, A6, A7, A8) |
| Raw PORT recommendations across reports (approx.) | ~199 |
| **Unique PORT rows in the matrix** | **126** |
| SKIP rows in Appendix A | 29 |
| EQUIVALENT-EXISTS families in Appendix B | 7 (covering ~200 individual EQ/ported audit IDs) |
| Implementation batches | 21 |
| Waves | 5 |

Per-theme counts:

| Theme | Rows | Theme | Rows |
|---|---|---|---|
| SIDE | 13 | KV | 9 |
| QNT | 6 | ATTN | 4 |
| Q12 | 7 | SPEC | 9 |
| MOE | 15 | NG | 9 |
| GPU | 26 | SAM | 4 |
| LOAD | 10 | MEM | 8 |
| SRV | 3 | FAM | 3 |

Per-batch counts:

| Wave | Batches (rows) | Wave total |
|---|---|---|
| 1 | SB1 (9, in flight), KV1 (7), MOE1 (6), LOAD1 (13), SAM1 (4), CAR1 (2) | 41 |
| 2 | SB2 (5), SB3 (2), NG1 (9), PF1 (4), VK1 (5), HA1 (5) | 30 |
| 3 | TREE1 (3), TIER1 (4), VRAM1 (8), NUM1 (3), ATTN1 (1) | 19 |
| 4 | TREE2 (6), MOE2 (9), SRV1 (6) | 21 |
| 5 | GPU2 (15) | 15 |
| **Total** | **21 batches** | **126** |

Per-report contribution (audit -> matrix rows referencing it): A1 -> Q12 rows (7); A2a -> SIDE, QNT,
LOAD, MEM rows; A2b -> MOE, GPU, KV, SPEC, SRV, ATTN rows; A3 -> SIDE, QNT, KV rows; A4 -> cross-cutting
refs; A5 -> GPU, KV, MEM, MOE rows; A6 -> MOE, LOAD, MEM rows; A7 -> SPEC, NG, SAM, KV, ATTN rows;
A8 -> MOE, KV, LOAD, GPU, SRV, FAM rows.

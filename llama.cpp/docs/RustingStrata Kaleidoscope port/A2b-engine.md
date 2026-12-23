# A2b - Engine-level parity audit: RustingStrata -> llama.cpp

Read-only audit. No source was edited, nothing was built, no git state was touched. `RustingStrata/` was only read.
Workspace baseline: `6545e81` (single repo containing both trees).

Tiers: TTFT = prefill / time-to-first-token; DEC = decode throughput; MEM = memory or VRAM; COR = correctness or
determinism; TOOL = tooling.

## Method and coverage

- Read in full: `RustingStrata/src/gpu_model/host_share.rs`, `gpu_model/rpc.rs`, `gpu_model/arena.rs`,
  `gpu_model/pf_prof.rs`, `cpu_worker.rs`, `host_attn.rs`, `kv_turbo.rs`, `memory.rs`, `sampling.rs`, `config.rs`.
- Outlined by header / entry-point greps (every cited line below is from the real file, but only the cited regions
  were inspected): `gpu_model.rs`, `gpu_model/prefill.rs`, `expert_cache.rs`, `cpu_moe.rs`, `spec_tree.rs`,
  `ngram.rs`, `solospec.rs`, `serve.rs`, `backend.rs`, `cpu_tree.rs`, `calibrate.rs`, `grammar.rs`, `ops.rs`,
  `model.rs`, `weights.rs`, `cuda/mod.rs`, `vulkan/mod.rs`, `hip/mod.rs`.
- Not audited: per-architecture forwards (`deepseek/`, `gemma4/`, `glm/`, `hy4/`, `inkling2/`, `kolibri/`, `raon/`,
  `gigachat4/`), `vision/`, `quant/`, `klsb/` internals, `main.rs`/`lib.rs`/`chat*.rs`/`tokenizer.rs`/`gguf.rs`/
  `hf.rs`/`mcp.rs`/`sandbox.rs`/`term.rs`/`update.rs`, backend kernel bodies, and the parts of `gpu_model.rs` /
  `prefill.rs` beyond the ones cited. Those are outside the requested engine-optimization list or too large for
  this pass; nothing is claimed about them.
- llama.cpp side: `llama-moe-cache.h` read in full; `speculative.h` and `llama-mmap.h` read in full; everything
  else cited was verified by targeted grep in this working tree.

---

## A. Prefill (TTFT)

| # | Item | Mechanism | Entry point | Tier | llama.cpp today | Rec |
|---|------|-----------|-------------|------|-----------------|-----|
| A1 | Batched chunked prefill | Whole prompt runs as chunks sized to a preallocated scratch slab (`slab_bytes = 4*plan.total`) fitted to a budget | `RustingStrata/src/gpu_model/prefill.rs:360-403`, `:448-450` | TTFT | `llama.cpp/src/llama-context.cpp:319-321` (n_batch/n_ubatch), `:2239-2289` (batch split into ubatches) | EQUIVALENT-EXISTS |
| A2 | Exactness bypass (chunked vs step) | Chunked body falls back to the decode-step tree where chunked kernels do not bit-match the step, in exact modes; `STRATA_FORCE_CHUNKED_PREFILL=1` disables every fallback so the parity gate is non-vacuous | `prefill.rs:415-440` | COR | lacks (chunked prefill makes no bit-exactness promise) | PORT |
| A3 | Cost-based expert pick for staging | Staged misses are picked by transfer plus compute cost, not FIFO | `prefill.rs:42-43`, `:23-33` | TTFT | static share only: `llama-moe-cache.cpp:942-943`, `common/arg.cpp:2775-2782` | PORT (adaptive pick; the static share exists) |
| A4 | Upload read-ahead of exact ranges | Queue prefetch for exactly the ranges the next staging upload reads; faults land on a background thread instead of the staging thread's htod | `prefill.rs:138-141` | TTFT | direct-I/O worker pool: `llama-moe-cache.cpp:412-526` | EQUIVALENT-EXISTS |
| A5 | Zero-copy experts | Missed expert GEMMs read file pages in place (mlock'd) instead of a staged copy; off by default, measured slower (2.91 vs 4.18 ms/step; pp 953 vs 879 tok/s at 9000) | `prefill.rs:26-33` | TTFT | no (moe-cache pins mmap pages: `llama-moe-cache.cpp:819`) | SKIP (measured slower in RS itself) |
| A6 | Pipelined prefill across `--device` parts | Each part on its own thread; a part starts chunk k+1 as soon as it handed chunk k to the next part; `STRATA_PF_PIPE=0` off; only `--parallel 1` | `prefill.rs:557-568` | TTFT | lacks (layer/tensor split, one ubatch at a time: `include/llama.h:341-350`) | PORT (multi-device only) |
| A7 | Short-prompt bypass | Prompts shorter than a threshold go through the decode step instead of setting up the batched prefill | `gpu_model.rs:1107-1109` | TTFT | lacks | PORT (low) |
| A8 | Dynamic chunk arena | `--chunk dynamic`: the per-prompt prefill slab shares its allocation with the expert pools (`pf_set`), min/max chunk | `gpu_model.rs:1272-1274`, `expert_cache.rs:878-883` | MEM | lacks | PORT |
| A9 | PLE input staging | Double-buffered fixed device slots, side stream plus per-slot events, graph-safe replay, pinned host staging | `gpu_model.rs:255-271`, `backend.rs:108-159` | MEM | lacks (qwen4exp PLE is RS-specific) | SKIP (RS-specific architecture) |
| A10 | QSA sparse indexer | Pooled keys per 4 positions, ring buffers, gather vs masked/tile kernel policy per backend | `gpu_model.rs:214-233` | MEM | DeepSeek sparse-attention caches exist (`llama-kv-cache-dsa.cpp`, `llama-kv-cache-dsa-iswa.cpp`, `llama-kv-cache-dsv4.cpp`) | SKIP (RS-specific architecture) |
| A11 | M-RoPE segmented rotation | Image rows rotate per M-RoPE section, with stay/move runs batched into segments | `backend.rs:347-376` | TTFT | llama.cpp has multimodal support (mtmd); its M-RoPE batching was not re-verified in this audit | EQUIVALENT-EXISTS (unverified detail) |

## B. Decode batching and verification (DEC)

| # | Item | Mechanism | Entry point | Tier | llama.cpp today | Rec |
|---|------|-----------|-------------|------|-----------------|-----|
| B1 | Multi-slot decode rows | Up to `STEP_ROWS = 4` distinct slots in one forward, each weight read once, graphs keyed per (slot, attention regime) | `gpu_model.rs:7-9`, `:2790-2792`, `:1154-1158` | DEC | an ubatch can already carry several sequences: `llama-context.cpp:2239-2289` | EQUIVALENT-EXISTS |
| B2 | Batched decode on GEMM kernels | `step_batch` runs up to `batch_cap` rows on prefill GEMM kernels; logits differ from `step_rows` in the last bits | `prefill.rs:2082-2103` | DEC | same ubatch machinery | EQUIVALENT-EXISTS |
| B3 | Chain verify and strided rollback | Multi-token verify up to `TMAX = 17`; `SNAP_MAX = 16` snapshots restored by dtod, else restore snapshot 15 and replay the rest; snapshot stride 4 | `gpu_model.rs:846-849`, `cpu_worker.rs:26` | DEC | verify batches exist (`common/speculative.h:56-82`); KV rollback via sequence removal (`llama-kv-cache.cpp`) | EQUIVALENT-EXISTS (recurrent-state strided rollback is the RS-specific gap) |
| B4 | Native tree verification forward | Tree metadata (parents, depths, positions, preorder) drives tree attention kernels; `STRATA_TREE_ROWS` default 33, clamp 2..64; exact per-path fallback | `gpu_model.rs:855-880`, `:950-952` | DEC | lacks | PORT |

## C. MoE and expert management

| # | Item | Mechanism | Entry point | Tier | llama.cpp today | Rec |
|---|------|-----------|-------------|------|-----------------|-----|
| C1 | Expert cache pools | Equal-byte-size experts share pools of slots, gate/up/down back to back; per-layer id-to-slot table (-1 = CPU) | `expert_cache.rs:1-3`, `:20-72` | MEM | `llama-moe-cache.h:39-46`, `:56-61` | EQUIVALENT-EXISTS |
| C2 | Routing heat model | Short counts decayed per adapt (every 8 tokens, 4 for short generations: `gpu_model.rs:61-62`), long counts (~10k tokens) for placement/profile, prompt counts kept apart (issue #44), hysteresis threshold `1.5x + 2` | `expert_cache.rs:13`, `:741-749`, `:767`, `:1523` | DEC | CRF with half-life plus LRU classes: `llama-moe-cache.cpp:43-45`, `:141-163` | EQUIVALENT-EXISTS |
| C3 | Prefill settle and protect | After a prompt, its routing folds into placement scaled to steady state; serve mode blends 25%, swaps at most 10%, then restores decode counts (#139); `STRATA_PREFILL_PROTECT` overrides | `expert_cache.rs:1446-1458`, `:1478-1479` | DEC | lacks | PORT |
| C4 | Routing profile persistence | Save long counts (merged with other caches' layers), load at start for the initial placement | `expert_cache.rs:1594-1614` | DEC | lacks | PORT (high) |
| C5 | Next-layer expert prefetch | Top-k hottest non-resident experts of layer i+1 become mmap byte ranges for async NVMe read-ahead while layer i computes; bulk `will_need` for verify windows | `expert_cache.rs:1502-1505`, `cpu_worker.rs:160-165`, `:201-241`, `weights.rs:554` | DEC | `llama_prefetch` primitive exists (`src/llama-mmap.h:90-91`) but the MoE cache never prefetches (no prefetch call in `llama-moe-cache.cpp`) | PORT (high) |
| C6 | Dense-weight prefetch | While the combine waits on the CPU worker, read the layer's dense weights; `DENSE_PF_MAX` ranges; `STRATA_DENSE_PREFETCH` MiB, default 48 (48/64/96 all +2% on Qwen4-35B-A3B gfx1201) | `gpu_model.rs:282-292` | DEC | lacks | PORT |
| C7 | Mailbox CPU worker | Pinned mailbox: REQ/NTOK/SKIP/VERDICT/DONE/IDS words on separate cache lines; per-token sequence number; CUDA raises SKIP when no miss; 2 ms spin then 50 us nap; mfence for write-combining order; bulk WC reads; hot broadcast wait; P-core/affinity pinning; busy-ns sampling | `cpu_worker.rs:14-26`, `:142-165`, `:170-241`, `:325-335`, `:379-381`, `:548-597` | DEC | CPU share of misses exists (`llama-moe-cache.h:44`, `llama-moe-cache.cpp:942`, `:1532`); no mailbox/sequence protocol | PORT (refinements; basic overlap exists) |
| C8 | Tail skip | `--tail-skip R`: a CPU expert whose best rank over the request's tokens is below R is neither read nor computed; weights are not rescaled; end-of-run report | `cpu_worker.rs:28-69`, `:79-83` | DEC | lacks | PORT (lossy quality tradeoff) |
| C9 | Host share | In a layer with at least `hmin` misses, the last misses run on the GPU with `moe_gemv` over the expert's weights in pinned host memory; KLSB record and index staged into a bounded pinned buffer (512 MiB default) and registered; exact host kernel | `gpu_model/host_share.rs:5-15`, `:61-100`, `:158-272` | MEM | lacks (the MoE cache either uploads to device or computes on CPU) | PORT (high) |
| C10 | Pool budget and resize | Budget from driver free VRAM minus `--vram-margin`; refusal retries shrink 2% (10% without margin); fractional slot allocation; `resize` never past load size, drops graphs; `keep_evicted`/`uncap` | `expert_cache.rs:616-666`, `:1166-1190`, `:1343-1347`, `:1624-1631` | MEM | size fixed by `--moe-cache-mib` (`common/arg.cpp:2765-2771`); no resize | PORT |
| C11 | Mapped experts | Register the model file's expert pages and read every expert in place (integrated GPU / unified memory); skipped when the model does not fit RAM or a LoRA rewrites weights | `expert_cache.rs:800-805`, `:866-867` | MEM | MoE cache pins mmap pages: `llama-moe-cache.cpp:819` | EQUIVALENT-EXISTS (partial) |
| C12 | Fully-resident fast path | If every expert of every layer is in VRAM, the mailbox and adapt are skipped | `expert_cache.rs:1414-1416` | DEC | `llama-moe-cache.cpp:1532` (CPU share only when all slots filled) | EQUIVALENT-EXISTS |
| C13 | Placement cadence | Adapt every `adapt_every` tokens (0 = fixed placement), max 64 swaps per pool | `gpu_model.rs:1045-1050` | DEC | continuous CRF decay: `llama-moe-cache.cpp:43` | EQUIVALENT-EXISTS |

## D. Memory, KV cache and allocation

| # | Item | Mechanism | Entry point | Tier | llama.cpp today | Rec |
|---|------|-----------|-------------|------|-----------------|-----|
| D1 | KV grows on demand per slot | Doubles toward the needed size (cap ctx), keeps rows; `KV_START`/`KV_MIN`; `KV_LADDER` smaller retries after an OOM; per-slot size registry | `gpu_model.rs:26-37`, `:1141-1154`, `:2626-2640` | MEM | KV tensors sized at context init: `llama-kv-cache.cpp:233-234`; no growth | PORT (high) |
| D2 | Sliding-window fallback | If a slot cannot grow and `STRATA_KV_WINDOW=1`, attention sees the last `cap - slack` positions; `kv_room` drops leading rows in `KV_DROP_STEP` multiples (aligned to the QSA ring 32, PLE ring 16 and 128-position mask words); window stays until reset; one-part models only | `gpu_model.rs:1147-1154`, `:2641-2664`, `:2695-2697` | MEM | SWA masking exists but only for model-declared SWA: `llama-kv-cache.cpp:1077-1104`, `:1377-1389` | PORT (high) |
| D3 | KV move and resize | `kv_move` shifts rows down in non-overlapping pieces; `kv_resize` is all-or-nothing (zeroed or kept rows), covers the MTP head, drops recorded graphs | `gpu_model.rs:2712-2733` | MEM | lacks | PORT |
| D4 | Conversation state parking | Save/stash/park states in host RAM (`cache_ram` budget), disk persistence (Warm Start), per-owner isolation, `parked_fits`, `keep_reply`/`mark_reply`, system-prompt stash reused across conversations, prefix reuse for prompts and images | `gpu_model.rs:335-352`, `:1017-1045`, `:2480-2504`, `prefill.rs:740-752`, `:788-789` | TTFT | `llama_state_seq_*` (`include/llama.h:891-959`); server slot save/restore (`tools/server/server-context.cpp:3205-3267`, `:6683-6743`) | EQUIVALENT-EXISTS |
| D5 | Host KV with CPU attention | `STRATA_KV_HOST=N or all`: GPU copies q and positions into mapped pinned memory, a stream host function runs attention over cache rows; AVX-512 VNNI q4 K-scores, opt-in AVX2 fast q8, head tiling at 1024-position softmax boundaries, own pool on every logical core; `ha_post`/`ha_wait` mailbox | `host_attn.rs:1-4`, `:12-16`, `:56-111`, `:322-345`, `:375-422`, `:424-461` | MEM | `-nkvo` keeps KV off the GPU (`common/arg.cpp:2411-2412`); attention then runs in the CPU backend (flash-attn ext: `ggml-cpu/ops.cpp:9011-9695`) | PORT (the specialized host kernels; functionality exists) |
| D6 | Host-layer KV copies for prefill | VRAM copies of one host layer's K and V so prefill runs on the GPU | `gpu_model.rs:956` | TTFT | lacks | PORT (low) |
| D7 | TurboQuant KV (`kv_turbo`) | WHT-128 rotation on store (and on Q), Lloyd-Max 2/3/4-bit centroids, QJL 1-bit residual, attention entirely in the rotated domain, inverse rotation only on the output | `kv_turbo.rs:1-6`, `:51-146`, `:148-191` | MEM | KV is a free ggml type (`llama-kv-cache.cpp:233-234`, `:1279-1283`); no turbo types in `ggml.h`/`llama.h` | PORT (medium) |
| D8 | RAM cap and working-set governor | cgroup-aware RAM detection, `STRATA_WS_CAP_MB`, 4 s governor thread (true WS measure, arena floor, 6 GiB page room), bounded mode (>2x RAM) capping token threads at 2/4 | `memory.rs:1-6`, `:85-112`, `:140-168`, `:170-258`, `:260-266` | MEM | mlock/mmap/prefetch/direct I/O: `src/llama-mmap.h:9-10`, `:48-91` | PORT (low; Windows-centric) |
| D9 | VRAM margin floor | `--vram-margin` enforced on every allocation of 1 MiB or more (half-margin grace, one warning), `margin_floor` toggle | `backend.rs:399-410`, `gpu_model.rs:1137-1139` | MEM | lacks | PORT |
| D10 | HIP weight arena | Dense tensors carved from 64 MiB chunks at 256-byte alignment, first fit, views keep chunks alive; load plan 4281 MB vs 3715 MB on Vulkan, about 400 more resident experts | `gpu_model/arena.rs:1-10`, `:17-71` | MEM | lacks | PORT (HIP only) |
| D11 | Multi-device split | Layers split in proportion to free VRAM or `--split` shares; hidden rows handed off through pinned memory; per-part margins | `gpu_model.rs:1092-1095`, `:1164-1165`, `:1169-1188` | MEM | `split_mode`/`tensor_split`: `include/llama.h:203`, `:341-350` | EQUIVALENT-EXISTS |

## E. Speculative decoding

| # | Item | Mechanism | Entry point | Tier | llama.cpp today | Rec |
|---|------|-----------|-------------|------|-----------------|-----|
| E1 | Adaptive proposal widths | Acceptance-adaptive draft widths across ngram/hybrid/ext-draft lanes (`DraftGate`), MTP keeps `adaptive_draft_len`; 12-step acceptance window; bypass steps after collapse; DFlash gate (#154) with pause | `gpu_model.rs:130-140`, `:774-804`, `:827-829`, `:1086-1097` | DEC | spec types exist (`arg.cpp:353-371`, `speculative.h:56-82`); adaptation is only ngram_mod reset on low acceptance (`speculative.cpp:2573`, `:2711-2718`) | PORT |
| E2 | MTP shortlist head | Sorted vocab subset (0.55 MB index) for the MTP draft `lm_head`; auto-disabled after more than 4 out-of-shortlist tokens | `gpu_model.rs:754-760` | DEC | lacks | PORT (low) |
| E3 | TreeGraft multi-drafter tree | Shared draft tree over several `DraftSource`s; Top-W/Top-M expansion; non-destructive middle-drafter grafting with recomputed path scores; budgeted verification plan ranked by path score; Leviathan sampled acceptance; `OnlineScheduler` heuristic plus optional trained JSON weights | `spec_tree.rs:1-18`, `:462-489`, `:631-647`, `:713-722`, `:799-834`, `:936-942` | DEC | lacks (no tree speculation in `common/speculative.cpp`) | PORT (high) |
| E4 | SoloSpec draft lane | LiteTree log-linear head (unary/child/parent tables), CPU and GPU scorers, PEFT LoRA draft-lane adapter with pinned hashes, fused top-K + log-softmax kernel, CUDA-graph draft forwards, verifier carry | `solospec.rs:1333-1496`, `:1784-1900`, `:1995-2078`, `:2363-2490`, `backend.rs:419-436`, `gpu_model.rs:880-921` | DEC | lacks | PORT (medium; high effort) |
| E5 | N-gram drafter family | simple/map-k/map-k4v/mod/cache, multi-order suffix matcher, static cache preseeded from text corpora, vocab filtering, prune/cap, llama.cpp-compatible binary cache format, immutable candidate-set adapter for tree drafting | `ngram.rs:1-6`, `:376-434`, `:487-746`, `:924-1085`, `:1116-1272`, `:1497-1705`, `:2141-2212` | DEC | `common/ngram-cache.cpp`, `common/ngram-map.cpp`, `common/ngram-mod.cpp`; `speculative.cpp:2682-2718` | EQUIVALENT-EXISTS (RS extras: corpus preseed, tree adapter) |
| E6 | CPU tree helpers | Flag validation, layout build from the ngram source with EOS filtering, middle-drafter graft, EOS/cap truncation of the committed path, sampler eligibility, stats JSON | `cpu_tree.rs:1-5`, `:98-100`, `:164-236`, `:302-320`, `:389-430` | DEC | lacks | PORT (part of E3) |
| E7 | Standalone draft heads | EAGLE3, DFlash/DFlash2 block diffusion, DSpark confidence head, external draft LM | `gpu_model.rs:367-660` | DEC | spec types exist: `common/arg.cpp:353-371`, `speculative.h:56-82` | EQUIVALENT-EXISTS |
| E8 | MTP head KV and worker | The MTP draft head gets its own KV cache and CPU worker | `gpu_model.rs:321` | DEC | MTP type exists: `arg.cpp:353-355` | EQUIVALENT-EXISTS |

## F. Attention kernels and backend

| # | Item | Mechanism | Entry point | Tier | llama.cpp today | Rec |
|---|------|-----------|-------------|------|-----------------|-----|
| F1 | GQA attention regime selection | `ATT_GQA_MIN` (break-even near 2K positions) picks shared K/V loads vs one head per block, per token; splits; only the needed kernel is launched | `backend.rs:67-79`, `gpu_model.rs:72-74` | DEC | vec/tile FA paths: `ggml-cuda/fattn-vec.cuh`, `fattn-tile.cu`, `fattn.cu` | EQUIVALENT-EXISTS |
| F2 | KLSB exact kernels | Exact grouped prefill, staged sidecar upload, canonical BF16 tree | `prefill.rs:415-440`, `backend.rs:163-231` | COR | this fork carries KLSB in `ggml-cpu` (`engram.c`, `engram_klsb_msvc.c`) and CUDA | EQUIVALENT-EXISTS |
| F3 | CUDA MoE fusions | topk-moe fusion, shared-expert match, MoE weighted reduction | graph fusions in `gpu_model.rs` (see `prefill.rs` chunk body) | DEC | `ggml-cuda/fusion.cu:588-701`, `:882-1015`, `:185-301` | EQUIVALENT-EXISTS |
| F4 | CPU MoE in GPU-decode numerics | Per-32 int8 activation quant, warp xor-tree order, per-type exact dot kernels (Q4_K/Q5_K/Q6_K, IQ2/IQ3/IQ4_XS, PTQ1R, TQ1_0, NVFP4...), AVX2 and SSSE3 | `cpu_moe.rs:1-4`, `:14-20`, `:34-65`, `:142-147`, `:724-728` | DEC | `ggml-cpu/ggml-cpu.c:1684-2156` (mul_mat_id, tiled path at `:1957`) | EQUIVALENT-EXISTS (bit-exact GPU parity is the RS-specific piece) |
| F5 | Hyper-connection fusions | `hc_write_norm` tickets, cross-layer pending stream write fused into the next layer's read | `gpu_model.rs:246`, `:1065-1069` | DEC | lacks (qwen4exp hc is RS-specific) | SKIP (RS-specific architecture) |
| F6 | Hadamard-rotated weights | Gyro/Prism files: rotate inputs per block, dense mode, `ssm_out` regroup | `config.rs:90-227` | DEC | `llama-quant.cpp:1900` has a deterministic Hadamard projection for quantization; model-input rotation path not verified here | EQUIVALENT-EXISTS (partial, unverified) |
| F7 | mHC Sinkhorn router | Manifold-constrained hyper-connection routing (sensenova_loop) | `config.rs:349-352` | DEC | lacks | SKIP (RS-specific architecture) |
| F8 | Backend build model | NVRTC plus cubin disk cache; HIP hiprtc runtime compile; Vulkan one allocation per buffer | `cuda/mod.rs:1-2`, `hip/mod.rs:1-11`, `vulkan/mod.rs:1-4` | TOOL | llama.cpp compiles ggml backends ahead of time with CMake | SKIP (different build model) |

## G. Serving, scheduling and tooling

| # | Item | Mechanism | Entry point | Tier | llama.cpp today | Rec |
|---|------|-----------|-------------|------|-----------------|-----|
| G1 | HTTP serving hardening | Request deadline, body caps, DNS-rebinding host check, CORS, API keys with per-key open caps, queued SSE head, 15 s keep-alive during long prefill, drain-before-close, GPU-dead detection, model listing incl. HF cache | `serve.rs:1-7`, `:59-71`, `:150-184`, `:204-246`, `:264-297`, `:309-342`, `:498-574`, `:600-648` | TOOL | `tools/server` | EQUIVALENT-EXISTS |
| G2 | Load warmup | One untimed 512-token prefill at load, then reset, to fill the expert VRAM cache and page cache (`STRATA_WARMUP=0` skips) | `serve.rs:250-254` | TTFT | server `--warmup` exists (`tools/server/README.md:175`, `server-context.cpp:1287`) but is an empty run | EQUIVALENT-EXISTS (partial: RS warms with a real prefill) |
| G3 | Chunk interleaving | `between` callbacks between chunks let other slots decode during a long prompt; `prefill_slots` batches several prompts in shared forwards | `prefill.rs:482-484`, `:751-752`, `:841-846` | DEC | continuous batching in the server (`server-context.cpp`) | EQUIVALENT-EXISTS |
| G4 | Online scheduling for tree steps | Deterministic heuristic plus optional externally trained linear/MLP margin weights from a versioned JSON | `spec_tree.rs:8-17`, `cpu_tree.rs:429-430` | DEC | lacks | PORT (part of E3) |
| G5 | Calibration search | Deterministic low-discrepancy coarse sweep, multi-start coordinate descent, joint polish, sample budget with early stop, weighted geometric-mean objective, JSON trace, 2% write threshold | `calibrate.rs:1-19`, `:81-111`, `:139-172`, `:209-213` | TOOL | lacks | PORT |
| G6 | Prefill profiler | `STRATA_PF_PROF=1`: per-part per-chunk component timing with stream syncs, pipeline waits and gap, printed in ms | `gpu_model/pf_prof.rs:1-3`, `:39-51`, `:98-112` | TOOL | lacks (llama-bench measures end to end only) | PORT (low) |
| G7 | RPC layer-stage pipeline | Workers run the first layers over TCP frames; keepalive, model hash check, negotiated snapshot/draft caps, KV and numerics agreement, state ops | `gpu_model/rpc.rs:1-7`, `:121-203`, `:205-219`, `:338-345`, `:347-400` | TTFT | ggml-rpc offloads tensors as a backend, not layer stages | SKIP (multi-machine; different design, ggml-rpc covers offload) |
| G8 | Sampling stack | GGUF sampling defaults (`general.sampling.*`) with request > flag > GGUF > default precedence; DRY, penalties, distribution-based acceptance for spec; GPU top-k path | `sampling.rs:1-5`, `:83-121`, `ops.rs:414-674` | DEC | `common/sampling.cpp:219-348` | EQUIVALENT-EXISTS |
| G9 | Constrained decoding | GBNF grammar plus `logit_bias`, JSON-schema `response_format`, think-block handling, mask/apply/accept | `grammar.rs:1-2`, `:162`, `:614`, `:768-850` | COR | `src/llama-grammar.cpp:482-519`, `common/sampling.cpp:226-282`, `common/json-schema-to-grammar.cpp` | EQUIVALENT-EXISTS |
| G10 | Bit-faithful scalar reference math | Round-to-nearest `exp_rn`, warp-order softmax, sink softmax, f16 rounding, to mirror the GPU kernels exactly | `ops.rs:1`, `:90-132`, `:217-257` | COR | `ggml-cpu/vec.cpp` has its own reference math | EQUIVALENT-EXISTS (the bit-parity discipline is the RS-specific piece; see A2) |

---

## Prioritized top-10 port list

Target profile: single machine, 12 GB VRAM, 29 GB MoE model, some experts on the CPU, some in VRAM.

1. **C9 Host-share expert GEMV** (`host_share.rs`). Lets the GPU run the last misses straight out of pinned host
   weights instead of queueing them to the CPU worker or uploading them. It converts VRAM pressure into PCIe reads,
   which is exactly the 12 GB vs 29 GB regime. No llama.cpp equivalent.
2. **D1-D3 KV grow on demand, window fallback, resize** (`gpu_model.rs:2626-2733`). KV is the second-largest VRAM
   consumer after experts. Growing per slot and falling back to a sliding window instead of failing a request is the
   most robust way to keep long contexts alive on 12 GB. llama.cpp sizes KV at init only.
3. **C4-C6 Profile persistence, next-layer prefetch, dense prefetch** (`expert_cache.rs:1502-1614`,
   `gpu_model.rs:282-292`). Decode on a partly hosted MoE is dominated by cold expert reads. A saved routing profile
   gives a warm start, and prefetching the next layer's cold experts hides NVMe latency behind compute.
4. **C3 + C7 + A3 Adaptive CPU fraction and mailbox refinements** (`expert_cache.rs:1446-1458`,
   `cpu_worker.rs:548-597`). llama.cpp has only a static `--moe-cache-cpu-share`. RS measures the worker's cost and
   rebalances the GPU/CPU split per token and per chunk, and its mailbox protocol avoids stalls (skip flag, WC reads,
   hot wait).
5. **A8 Dynamic chunk arena** (`gpu_model.rs:1272-1274`). The prefill slab shares one allocation with the expert pools,
   so a long prompt does not evict the resident experts. Pure VRAM win at prefill time.
6. **A2 Deterministic exact chunked prefill** (`prefill.rs:415-440`). Chunked prefill is bit-matched to the decode step
   or falls back to it. This is a correctness foundation for comparing runs and for trusting speculative verification.
   Nothing equivalent exists in llama.cpp.
7. **E3 + E6 + G4 Tree speculation** (`spec_tree.rs`, `cpu_tree.rs`). Shared multi-drafter trees with budgeted
   verification, grafting and a scheduler. The largest single decode lever available and completely absent from
   `common/speculative.cpp`.
8. **E1 + E2 Adaptive proposal widths and shortlist head** (`gpu_model.rs:130-140`, `:754-804`). Cheap relative to its
   gain: it tunes draft depth from acceptance instead of a fixed `n_max`, and the MTP shortlist shrinks the draft head
   read.
9. **D7 kv_turbo** (`kv_turbo.rs`). TurboQuant KV (2-4 bit plus a 1-bit residual) in the rotated domain cuts KV bytes
   several-fold at long context. The integration into llama.cpp's KV cache and FA kernels is substantial, so it ranks
   below the cheaper wins.
10. **D9 + D10 + C10 VRAM budgeting trio** (`backend.rs:399-410`, `arena.rs`, `expert_cache.rs:616-666`). A hard
    margin floor, the HIP weight arena (about 400 more resident experts) and the margin-aware retry/resize ladder
    together decide how much of the 12 GB actually goes to experts instead of fragmentation.

Honorable mentions, in order: D5 host-attention kernels (only if host KV is used), E4 SoloSpec draft lane (high
effort), G5 calibration search (tooling), C8 tail skip (lossy), D8 working-set governor (Windows).

## Skip list and why

- A5 zero-copy experts: measured slower than staging in RS itself.
- A9, A10, F5, F7: tied to RS-specific architectures (PLE, QSA, hyper-connections, mHC).
- F8: backend build model differs by design (runtime NVRTC/hiprtc vs CMake AOT).
- G7: multi-machine layer pipeline; ggml-rpc already covers tensor offload for the single-machine case that matters
  here.

## Summary

- 65 engine items inventoried across prefill, decode batching, MoE/expert policy, KV and memory, speculation,
  kernels/backend, and serving/tooling.
- Per tier: 11 TTFT, 30 decode-throughput, 16 memory-or-VRAM, 4 correctness-or-determinism, 4 tooling.
- Per recommendation: 31 PORT, 27 EQUIVALENT-EXISTS, 7 SKIP.
- Top 10 ports: host-share expert GEMV; KV grow/window/resize; profile persistence + expert prefetch + dense prefetch;
  adaptive CPU fraction + mailbox refinements; dynamic chunk arena; exact chunked prefill; tree speculation; adaptive
  proposal widths + shortlist head; kv_turbo; VRAM budgeting trio (margin floor, HIP arena, pool retry/resize).
- Coverage note: 10 RS engine files were read in full and 19 more were outlined through their headers and entry
  points; per-architecture forwards, vision, quant and backend kernel bodies were not audited.

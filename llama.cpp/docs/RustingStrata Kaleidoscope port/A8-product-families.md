# A8 audit - Product/IO layer, model families, vision

Workspace: `C:\Users\mmeadow\Documents\Kaleidoscope quant`, baseline `6545e81`.
Reference (read-only): `RustingStrata/`. Target: `llama.cpp/` (this fork already contains many RS-era ports).
Read-only audit: nothing was built, edited or committed.

Method
- Full reads: `hf.rs`, `tokenizer.rs`, `gguf.rs`, `config.rs`, `calibrate.rs`, `backend.rs`, `mcp.rs`, `update.rs`, `chats.rs`, all of `vision/*`.
- Outlined then targeted reads: `main.rs` (11 935 lines), `serve.rs`, `chat.rs`, `term.rs`, `sandbox.rs`, plus `deepseek/mat.rs`, `deepseek/engram*.rs`, `inkling2/forward/{worker,pool,device}.rs`, `raon/dflash.rs`; family forwards were grepped for `fused|prefetch|cache|simd|avx|kernel|pipeline|overlap|stream|batch|quant` as instructed.
- `bin/klsb_tool.rs` was skimmed only (another agent's WIP).

Legend
- Impact: TTFT = time to first token / prefill, DEC = decode throughput, MEM = memory or VRAM, COR = correctness, DX = developer/user ergonomics.
- llama.cpp column: `EQUIVALENT` cites the existing implementation; `PARTIAL` means a related mechanism exists but not the full feature; `MISSING` means no counterpart was found.
- Recommendation: PORT / EQUIVALENT-EXISTS / SKIP(reason).
- "RS-specific" marks a feature tied to an RS-only architecture or to RS's own engine design.

---

## 1. Product / IO layer

Files: `serve.rs`, `main.rs`, `chat.rs`, `chats.rs`, `term.rs`, `sandbox.rs`, `mcp.rs`, `update.rs`, `tokenizer.rs`, `gguf.rs`, `hf.rs`, `config.rs`, `calibrate.rs`, `backend.rs`, `bin/klsb_tool.rs`.

| ID | Item | Mechanism + entry point | Impact | llama.cpp equivalent | Rec |
|----|------|--------------------------|--------|----------------------|-----|
| P1 | History-prefix KV reuse per request | Prompt ids that extend the previous request's history reuse its KV/recurrent state; `keep` computed from longest common prefix, system block tracked separately. `main.rs:1422-1445` (`Runner::chat`), `prefill_cached` | TTFT | `llama.cpp/tools/server/server-context.cpp` slot prompt caching; `--cache-reuse` `llama.cpp/common/arg.cpp:3652`; K-shift `llama.cpp/src/llama-kv-cache.cpp:891-928` | EQUIVALENT-EXISTS |
| P2 | Persistent warm-start prompt cache | `--prompt-cache` file or directory stores KV + recurrent prefix states per model hash across requests, model switches and restarts (`<model>-<hash>.stratapc`). `main.rs:314-318` | TTFT | `--prompt-cache` `llama.cpp/common/arg.cpp:1860-1877`; `--cache-ram` `arg.cpp:1708-1727`; slot save path `arg.cpp:3687-3693`; state save/restore `llama.cpp/src/llama-context.cpp` (`llama_state_seq_save_file`) | EQUIVALENT-EXISTS |
| P3 | Chunked prefill with adaptive chunk size | Prefill is cut into `--chunk` token pieces; size resolves from `--chunk` > calibration > KLSB default 256 else 4096; min/max clamps `auto_min_chunk`/`auto_max_chunk`; `dynamic` uses the prompt's own arena buffer. `main.rs:48-58`, `main.rs:117-129`, `main.rs:187-189` | TTFT/MEM | Physical batch `n_ubatch` `llama.cpp/common/common.h:481`, `llama.cpp/src/llama-cparams.h:14`, server batching `server-context.cpp:54-65`. Auto-sizing of the chunk is not present | PORT (auto-sizing only) |
| P4 | Runtime calibration auto-search | Deterministic low-discrepancy coarse sweep + multi-start coordinate descent + joint polish, noise-aware, budgeted, per workload/task, stores chunk/spec/device-split knobs in a calibration file applied at load. `calibrate.rs:1-13`, `main.rs:6688-6879`, `main.rs:3423`, `main.rs:3455` | TTFT+DEC | No runtime knob search. `llama.cpp/tools/tuning` is an offline Metal kernel autotuner (`tools/tuning/README.md:1-5`); `llama-bench` only measures | PORT |
| P5 | Prefix-stable chat rendering | Keeps the think block of earlier replies (`preserve_thinking`) so a new user turn does not rewrite earlier text and the cached prefix stays valid. `chat.rs:720-760` | TTFT | Jinja `preserve_thinking` capability `llama.cpp/common/jinja/caps.cpp:25` | EQUIVALENT-EXISTS |
| P6 | Serve warm-up with a real 512-token prefill | One untimed prefill at load fills the VRAM expert cache and OS page cache before the first request (GigaChat 4: 33 tok/s -> ~400 on first request). `serve.rs:254-263` | TTFT | `warmup` empty run `llama.cpp/common/common.cpp:1514-1515` only warms weights/kernels, not the expert/page caches | PORT (small) |
| P7 | Deferred background page-cache preload | Background `MADV_WILLNEED`/`PrefetchVirtualMemory` reader is started only after GPU init, weight upload and warm-up, so NVMe I/O does not contend with them; cancellable on drop. `gguf.rs:50-52`, `gguf.rs:80-87`, `gguf.rs:315-330` | TTFT (startup) | Prefetch happens at mapping creation (`MAP_POPULATE`/`POSIX_MADV_WILLNEED`) `llama.cpp/src/llama-mmap.cpp:721`, `741-751`, `llama-model-loader.cpp:1662`; no deferral | PORT (small) |
| P8 | PLE/Engram hot-row caches | Bounded host row cache (default 64 MiB), optional pinned/UVA hot-tile slab, prewarm profile of known hot rows, deterministic prefetch of prompt/candidate rows. `main.rs:392-407`; preload paths `gguf.rs:61-64`, `gguf.rs:89-111` | TTFT/DEC (large-table models) | Lazy per-row reads with prefetch for `per_layer_tok_embd` `llama.cpp/src/llama-model-loader.h:70`, `llama.cpp/src/llama-model.cpp:2013-2015`. No bounded hot-row cache with pinned slab | PORT |
| P9 | Expert memory options: arena, mlock, prefill-CPU, fixed CPU fraction | `MoeOptions` selects anonymous-memory copy of the file (`--arena`), mlock of expert pages, CPU computation of cache misses during prefill, and a fixed CPU share. `gguf.rs:43-53`, `gguf.rs:416-445`, `gguf.rs:500-513` | MEM/TTFT | PARTIAL: `mlock` exists `llama.cpp/src/llama-mmap.cpp:924-1060`; MoE cache direct-I/O + pinned host slots covers the cold-miss problem `llama-moe-cache.cpp:411-526`, `718-862`. No arena equivalent | SKIP (direct I/O + pinned slots already solve this) |
| P10 | Resumable Hugging Face downloads | `.part` file named with an FNV hash of repo/path, HTTP `Range` resume, restart when 206 is not honoured, per-read timeouts, cancellation. `hf.rs:67-111` | DX | Resume with `Range` `llama.cpp/common/download.cpp:205-216`, kept temp file `472` | EQUIVALENT-EXISTS |
| P11 | Preset/router TOML with per-model sections | Sections inherit top-level flags, CLI overrides both, `[name]` sections select model/ctx/kv/device. `main.rs:4144-4180`, `main.rs:9080-9257` | DX | `--models-dir` router mode and `--preset` in `llama.cpp/tools/server` / `llama.cpp/common/arg.cpp:281` | EQUIVALENT-EXISTS |
| P12 | Live stats and slot snapshots | Prefill tok/s, cached vs processed tokens, expert hit/miss, drafts accepted, busy slots, per-slot llama-server record published by the model thread so `/slots` never queues behind generation. `serve.rs:896-970` | DX | Server metrics/timings and `/slots` `llama.cpp/tools/server/server-context.cpp` | EQUIVALENT-EXISTS |
| P13 | Minimal HTTP/1.1 server with body limits and draining | 64 KiB header cap, 8 MiB body default (route-specific larger limits), chunked bodies, drains unread data after early errors. `serve.rs:28-34`, `serve.rs:61-107` | DX | `llama.cpp/tools/server` HTTP layer | EQUIVALENT-EXISTS |
| P14 | Docker sandbox for model-run commands | Locked-down container (`--read-only`, `--cap-drop ALL`, pids/memory/cpu limits, tmpfs, timeout kill), changed-file diff before/after. `sandbox.rs:350-368`, `sandbox.rs:441-477` | DX/security | MISSING (no code-execution sandbox in llama.cpp) | SKIP (product feature, not inference perf) |
| P15 | MCP client | stdio and streamable-HTTP MCP servers, tool listing/calls, timeout via reader thread. `mcp.rs:1-15`, `mcp.rs:275-297` | DX | MISSING | SKIP (product feature) |
| P16 | Self-update | GitHub release check and binary swap (`exe.new`/`exe.old`), package-manager installs left alone. `update.rs:53-68`, `update.rs:72-122` | DX | MISSING | SKIP (product feature) |
| P17 | Engram tokenizer compression map | vLLM-order normalizer (NFKC, NFD, strip accents, lowercase, whitespace collapse, space sentinel) maps vocab entries to the compressed Engram vocab; validated against checkpoint size. `tokenizer.rs:62-110`, `tokenizer.rs:143-160`, `tokenizer.rs:316-330` | COR/DX | `engram_token_map` is read directly from GGUF `llama.cpp/src/models/deepseek41.cpp:97-98` | EQUIVALENT-EXISTS |
| P18 | Pre-tokenizer regex parity table | Qwen3.5, Qwen2, GLM-4, MiniCPM5, DeepSeek-V4 JoyAI, Flint, Raon, GPT-4o regexes copied from llama.cpp pre-types. `tokenizer.rs:15-45` | COR | Source of truth is `llama.cpp/src/llama-vocab.cpp` | EQUIVALENT-EXISTS |
| P19 | KV cache formats | `--kv` / `--k` / `--v`: f16, q8, q4, q2, turbo4, turbo3, turbo2. `main.rs:472-523` | MEM/DEC | `kv_cache_types` `llama.cpp/common/arg.cpp:281-293` (f32, f16, bf16, f8_e4m3, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1, q12kv). `turbo*` and `q2` are absent | PORT (turbo types; implementation lives in `RustingStrata/src/kv_turbo.rs`, outside my file set) / q2: SKIP |
| P20 | Parallel slots with scheduler | `--parallel` request threads, slot assignment, shared-step experts, auto-unload on idle. `main.rs:500-503`, `main.rs:7650-7720` | DEC (batching) | Continuous batching slots `llama.cpp/tools/server/server-context.cpp` | EQUIVALENT-EXISTS |
| P21 | Route tail skip | Experts outside VRAM ranked at R or lower among a token's picks are neither read nor computed (weight dropped); main engine and Inkling 2 only, not with `--parallel`. `main.rs:379-385`, `main.rs:2362-2366` | DEC (quality trade-off) | MISSING | SKIP (changes model outputs) |
| P22 | Fixed expert placement | Places experts in layer order and never moves them; ignores and keeps the routing profile, for repeatable parity runs. `main.rs:375-378` | DX/COR | MISSING | SKIP (debug/parity knob) |
| P23 | Tree speculative decoding (TreeGraft + OnlineScheduler) | Shared tree of drafts verified in one pass, Top-W/Top-M expansion, row budget, scheduler weights decide middle-drafter call/skip; CPU reference runner. `main.rs:267-313`, modules `spec_tree.rs`, `cpu_tree.rs` | DEC | No tree verification in `llama.cpp/common/speculative.cpp` (linear chains only) | PORT |
| P24 | SoloSpec adapter/head draft lane | PEFT adapter and LiteTree head loaded and validated, then fails closed until the scorer is integrated. `main.rs:274-301` | DEC | MISSING | SKIP (WIP, fails closed) |
| P25 | Static/dynamic n-gram lookup caches | Static cache file (llama.cpp binary ngram cache or text corpus), dynamic cache updated across requests, corpus seeding with token/entry budgets. `main.rs:248-266` | DEC | ngram types and caches `llama.cpp/common/common.h:185-189`, `390-391` | EQUIVALENT-EXISTS |
| P26 | Streaming KLSB tooling | `klsb_tool` build/verify/convert/info over bounded 256-block chunks, never loading a full tensor. `bin/klsb_tool.rs:1-11` | MEM/DX | EQUIVALENT: KLSB is Kaleidoscope-specific and supported by this fork's engram/KLSB runtime (`llama.cpp/ggml/src/ggml-cpu/engram.h:10-31`). Skimmed only (WIP) | SKIP (other agent's WIP) |

Notes
- P4 is the strongest product-layer port: `calibrate.rs` is model- and backend-agnostic (`measure` closure), so it can drive llama.cpp's own bench harness. It already stores chunk, spec and tensor-split decisions per task and the runtime consumes them (`main.rs:3423`, `main.rs:3455`).
- P8 differs from llama.cpp's lazy reads: llama.cpp prefetches the whole PLE tensor range, while RS keeps an explicit bounded working set with pinning and a prewarm profile. On very large Engram tables that is the difference between random page faults and a controlled hot set.

---

## 2. Vision (`RustingStrata/src/vision/*.rs`)

| ID | Item | Mechanism + entry point | Impact | llama.cpp equivalent | Rec |
|----|------|--------------------------|--------|----------------------|-----|
| V1 | GPU vision encoder with CPU fallback | Per-call weight upload, one x up / one result down per matrix, FFN rows batched (`R=2048`), disables GPU after OOM/unsupported shape and falls back to CPU. `projector.rs:996-1028`, `projector.rs:94-110` | TTFT (image) | mtmd runs on a ggml scheduler with `use_gpu` true `llama.cpp/tools/mtmd/mtmd.cpp:936-963`, `common/arg.cpp:594` | EQUIVALENT-EXISTS |
| V2 | Head-major tiled CPU vision attention | Transposes Q/K to `[head][n][d]` and V to `[head][d][n]` so both products are contiguous GEMMs; `BQ=16` keeps the score tile in L2; Rayon over heads and query blocks. `projector.rs:1031-1072` | TTFT (CPU image) | CPU flash attention tiled kernel `llama.cpp/ggml/src/ggml-cpu/ops.cpp:9244`; mtmd uses `ggml_flash_attn_ext` when enabled `mtmd-graph.cpp:583-591` | EQUIVALENT-EXISTS |
| V3 | Video pipeline | ffprobe metadata, streaming ffmpeg pipe with frame skipping, 2 fps clamped 4..768 frames, budget lowers fps to fit tokens, layout (stamps + grid) from probe without decoding, two frames per group encoded with `v.patch_embd.weight` and `.1`, timestamp stamps per pair. `video.rs:1-48`, `video.rs:276-311`, `video.rs:400+` | TTFT/MEM (video) | ffmpeg video decoder `llama.cpp/tools/mtmd/mtmd-helper-video-ffmpeg.cpp:1`, `276-311`; two-frame video input in the graph `mtmd-graph.cpp:377` | EQUIVALENT-EXISTS |
| V4 | Token count and VRAM estimate before encoding | `count_tokens` computes the merged grid from resize rules only; `vram_bytes` predicts peak VRAM per projector kind so the caller can refuse or schedule before running. `projector.rs:72-110` | MEM/COR | mtmd has token counts after preprocessing (`mtmd_image_tokens_get_n_tokens`) and scheduler memory estimates. Per-encode peak prediction is not exposed | PORT (small) |
| V5 | Header-only image dimensions | Reads PNG/JPEG/WebP headers (and data-URL headers) without decoding pixels; used to plan token counts. `image.rs:83-120` | TTFT/MEM | stb_image info-style header read in mtmd; same idea | EQUIVALENT-EXISTS |
| V6 | Image-hash prefix-cache keys | First image row token id is replaced by `1<<31 | hash(image)` so a cached prefix only extends past an image that is byte-identical. `prompt.rs:23-32`, `main.rs:2859` | TTFT (multi-turn images) | mtmd tokens carry an optional `id` "useful for KV cache tracking" `llama.cpp/tools/mtmd/mtmd.cpp:201`, `314`, `393`, but the server prefix cache does not automatically key on image content | PORT (small) |
| V7 | SSRF-safe remote image fetch | Only `data:` and `http(s)` sources for request-supplied images, public-address check, redirect re-check, size limit, proxy-aware resolver. `image.rs:69-81`, `image.rs:122+` | COR/security | No equivalent check found in `mtmd-image.cpp`/`mtmd-helper.cpp` | SKIP (security, not perf; raise separately) |

---

## 3. Model families

All eight family directories have a llama.cpp counterpart except GigaChat 4. The RS code is explicitly a CPU reference that mirrors a llama.cpp model file (see module docs), so the *architectures* are EQUIVALENT-EXISTS; the value of this section is the optimization machinery layered around them.

| ID | Item | Mechanism + entry point | Impact | llama.cpp equivalent | Rec |
|----|------|--------------------------|--------|----------------------|-----|
| M1 | VRAM expert cache | Slab allocator over a budget, CRF/LRU-style victims, pin/unpin of pool-owned slots, per-layer-group GPU affinity, staging buffer for misses. `deepseek/mat.rs:398-426`, `505-508`, `563-625`, `1775-1782` | DEC/MEM | `llama-moe-cache.cpp:41-45` (class-LRU + CRF), `984-1123`, direct-I/O ring `411-526`, pinned host slots `718-862`; `--moe-cache-mib` `common/arg.cpp:2765` | EQUIVALENT-EXISTS |
| M2 | Adaptive GPU/CPU split of expert misses | Per layer, times of the GPU side and the CPU side (both run concurrently with `rayon::join`) move a share toward the faster side; fixed without a GPU or when the user sets it. `hy4/forward.rs:633-690`, `inkling2/forward.rs:897-1043`, `deepseek/forward.rs:590-608` | DEC | `--moe-cache-cpu-share` is a fixed user value `llama.cpp/common/arg.cpp:2775`, applied in `llama-moe-cache.cpp:942`, `1531-1534` | PORT |
| M3 | Persisted expert routing profile | Decayed long-term use counts are saved to a profile file and read at the next load to place experts; a loaded profile freezes placement so hits and misses compute identically. `inkling2/forward/pool.rs:12-21`, `82-100`, `360-374` | DEC (warm start) | Only an offline trace for simulation `llama-moe-cache.cpp:950-951`, `1355-1360`; no persisted placement | PORT |
| M4 | Multi-GPU batched GEMV | Queues one GEMV per matrix on every GPU before a single readback per GPU, so cards run simultaneously; staged experts uploaded once per batch. `deepseek/mat.rs:640-690` | DEC (multi-GPU) | ggml-cuda split buffers execute per device; no cross-device batch-then-readback | PORT (conditional on multi-GPU MoE) |
| M5 | Chunked MoE GEMM with fused activation | Builds GEMM tile lists (expert weight + pair range), runs gate/up GEMM, fused situ/SwiGLU, down GEMM, combine; 3 x 64 MiB slots stream staged experts with side-stream overlap. `deepseek/mat.rs:851-900`, `907-1000` | TTFT (MoE prefill) | `mul_mat_id` (`ggml-cuda/mmid.cu`), `moe-weighted-reduction.cu`, MoE cache bulk `copy_experts`/`upload_experts` `llama-context.cpp:3255-3279` | EQUIVALENT-EXISTS |
| M6 | Shared q8_K dot across many matrices | One `quantize_q8k` of the activation and one Rayon pass over the concatenated rows of several matrices; mixed quant types; integer dot per type. `deepseek/mat.rs:1365-1414`, `1416-1445`, `1449-1478` | DEC (CPU MoE) | ggml-cpu `ggml_vec_dot_*_q8_K` + repack kernels `llama.cpp/ggml/src/ggml-cpu/arch-fallback.h:24-48`, `ggml-cpu/repack.cpp` | EQUIVALENT-EXISTS |
| M7 | Expert page prefetch | `madvise(WILLNEED)` (whole matrix in steps) before a layer's experts are read, so all selected experts queue on the SSD together. `deepseek/mat.rs:1800-1826` | TTFT (cold) | Direct-I/O pread ring with pinned slots does the same job when the model does not fit in RAM `llama-moe-cache.cpp:411-526` | EQUIVALENT-EXISTS |
| M8 | CPU expert worker | Spinning worker thread with mailbox flags (REQ/SKIP/DONE/IDS), sequence tokens and volatile reads so GPU and CPU expert work overlap in one token. `inkling2/forward/worker.rs:29-107` | DEC | ggml backend scheduler runs CPU and GPU subgraphs concurrently; no dedicated spinner | EQUIVALENT-EXISTS |
| M9 | DFlash2 block drafter | Parallel block-diffusion drafting (block of tokens in one pass), sliding-window bidirectional block attention, QK-RMSNorm + NeoX RoPE, grouped dynamic causal conv prepare/finish, low-rank candidate selector over top-k vocab. `raon/dflash.rs:1-8`, `33-63`, `380-441` | DEC | `llama.cpp/src/models/dflash2.cpp`, `COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2` `common/common.h:183` | EQUIVALENT-EXISTS |
| M10 | Inkling loop device path | Depth mix, loop controllers, conv, clip-to-KV, graph segments for the loop, batched verify, DSpark visit recording. `inkling2/forward/device.rs:139-227`, `874-931`, `1268-1381`; backend kernels `backend.rs:787-843` | DEC/TTFT | `llama.cpp/src/models/inkling2.cpp`, `inkling2-loop.cpp`; `ggml-cuda/inkling2.cu` | EQUIVALENT-EXISTS |
| M11 | Sliding-window KV ring | SWA layer's slot is a ring of `n_swa` rows (`pos % n_swa`), full layers grow. `inkling2/forward/device.rs:38-41`, `369-376`, `238-240` | MEM | `llama.cpp/src/llama-kv-cache-iswa.cpp` | EQUIVALENT-EXISTS |
| M12 | Decode-state checkpoint/restore | Saves K/V slots, conv histories and positions to host and restores them on demand. `inkling2/forward/device.rs:541-583`, `673-723` | MEM/TTFT | `llama_state_seq_save_file` / slot save `llama.cpp/common/arg.cpp:3687` | EQUIVALENT-EXISTS |
| M13 | Sparse indexers | k-pool pooling of earlier positions with gate-softmax mixes (`hy4/forward.rs:228-256`, `459-474`), DSA indexer (`glm/mod.rs:9`), Kolibri indexer + shared K/V layers (`kolibri/mod.rs:33-39`, `55-67`) | TTFT/MEM | `llama.cpp/src/llama-kv-cache-dsa.cpp`, `ggml-cuda/lightning-indexer.cu`, `build_kpool_select` in `llama-graph.cpp` | EQUIVALENT-EXISTS |
| M14 | Hyper-connection streams | 4 residual streams mixed by Sinkhorn-normalized coefficients, collapse/post kernels. `deepseek/ops.rs:70-140`, `glm/mod.rs:41-43`, `glm/mod.rs:113` | DEC | `GGML_OP_HYPER_CONNECTION` docs `llama.cpp/ggml/include/ggml.h:2536`; `ggml-cuda/dsv4-hc.cu`; `deepseek4.cpp` | EQUIVALENT-EXISTS |
| M15 | Engram hashing + mask policies + diagnostics | Shared xor-mul hash, per-checkpoint mask policies (DeepSeek fills/blocks, Hy4 skips current, Qwen4Exp replaces with EOS), route-stratified loss and alpha histograms. `deepseek/engram.rs:1-18`, `166-330`; `main.rs:408-421` | COR/DX | Hash `llama.cpp/src/models/deepseek41.cpp:230-260`; engram tensors `llama-arch.h:388-389`, `933-938`. Diagnostics have no counterpart | EQUIVALENT-EXISTS (diagnostics: SKIP, optional) |
| M16 | Engram-Nine MPHF hot tier | Collision-free MPHF + fingerprint membership test for hot rows. `deepseek/engram_mphf.rs:1-11`, `22-30` | DEC (negative) | MISSING | SKIP (module doc reports ~11-12% throughput cost and no consistent loss gain; off by default) |
| M17 | Hadamard-rotated weights | `prism.hadamard.*` metadata: weights stored as `W diag(s) H^T`, input rotated as `H (s x)`; dense and routed variants, grouped GDN reorder. `config.rs:90-117` | COR | `hdmd.rot/inv`, `llama_verify_hadamard_graph` `llama.cpp/src/llama-context.cpp:3072`, `GGML_HINT_SRC0_IS_HADAMARD` `ggml/include/ggml.h:288`, `ggml-cuda/fwht.cu` | EQUIVALENT-EXISTS |
| M18 | Metadata-driven attention variants | `q_gate` (fused query+sigmoid gate), `k_interleave` (Qwen3Next value-head mapping), hybrid DeltaNet/full layers, SWA layers, shared-KV layers (`gemma4/mod.rs:85`). `config.rs:56-88` | MEM/COR | `qwen35.cpp`, `qwen3next.cpp`, `gemma4.cpp` `llama.cpp/src/models/` | EQUIVALENT-EXISTS |
| M19 | Latent/absorbed MLA + fused attention | f16 MLA latent KV rows, fused head batch attention, softmax sink row packing. `gigachat4/forward.rs:111-116`, `499-556`; `deepseek/forward.rs:60-81` | MEM/TTFT | `llama-kv-cache-dsv4.cpp`, `deepseek41.cpp`, `gated-delta-net-mma.cu` | EQUIVALENT-EXISTS |
| M20 | Recurrent snapshot pool for verify rollback | Per-token RDA state snapshots let a rejected speculative suffix restore exactly. `raon/forward.rs:863-980`, `1349-1373` | COR (spec) | Per-token recurrent rollback snapshots `llama.cpp/src/llama-memory-recurrent.cpp:234-254` | EQUIVALENT-EXISTS |
| M21 | GigaChat 4 architecture | 3 Gated DeltaNet + 1 MLA with lightning indexer, gated RMS norms, sigmoid-routed MoE with shared expert, clamped SwiGLU, softcap. `gigachat4/mod.rs:1-5` | COR | MISSING (no `gigachat4` model file; only chat template/vocab references in `llama-chat.cpp`, `llama-vocab.cpp`) | SKIP (architecture support is not an optimization; RS-specific) |

Family classification
- RS-specific (no llama.cpp counterpart): GigaChat 4 (M21); Engram-Nine MPHF is RS-specific research with a negative result (M16); SoloSpec lanes (P24).
- Generic optimizations that would help llama.cpp: adaptive expert share (M2), persisted expert profile (M3), multi-GPU batched GEMV (M4).
- Already mirrored: everything else, because the RS family code is a CPU reference of the corresponding llama.cpp model.

---

## 4. Backend seam (`backend.rs`)

These are the RS abstraction's kernel/launch capabilities. The concrete CUDA/Vulkan/HIP implementations live in `RustingStrata/src/{cuda,vulkan,hip}` (outside my file set), so entries here are the declared seam.

| ID | Item | Mechanism + entry point | Impact | llama.cpp equivalent | Rec |
|----|------|--------------------------|--------|----------------------|-----|
| B1 | Split-K decode attention | Positions split across `ATT_SPLITS=32` blocks (16 for the one-head-per-block path below the threshold), merged with per-split weights. `backend.rs:67-80` | DEC | Flash-attention parallel blocks / tile kernels `llama.cpp/ggml/src/ggml-cuda/fattn.cu`, `fattn-tile.cu` | EQUIVALENT-EXISTS |
| B2 | GQA-shared K/V loads | Past 2048 positions a GQA group shares K/V loads (measured break-even), tunable by env. `backend.rs:71-77` | DEC | GQA optimization `llama.cpp/ggml/src/ggml-cuda/fattn.cu:283-290` | EQUIVALENT-EXISTS |
| B3 | Barrier-free op batching | A batch of independent ops is recorded without barriers where the backend can. `backend.rs:535`, `538` | DEC (Vulkan) | Vulkan command batching in `llama.cpp/ggml/src/ggml-vulkan` | EQUIVALENT-EXISTS |
| B4 | Side-stream overlap | A second stream runs copies and compute beside each other (`beside`, `beside_join`, `copy_beside_overlaps`). `backend.rs:542-561` | DEC | ggml-cuda concurrent stream context `llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu:865-880`, `995-1012` | EQUIVALENT-EXISTS |
| B5 | Pinned host memory | `pin_host`/`pin_host_rw`/`unpin_host` register host ranges for device DMA and expose their device address. `backend.rs:509-516`, `1235` | DEC/MEM | Host buffer type and `ggml_backend_register_host_buffer` used by MoE cache `llama.cpp/src/llama-moe-cache.cpp:510`, `718-862` | EQUIVALENT-EXISTS |
| B6 | Fused kernel set | `rms_norm_q`, `rms_norm_streams_q8`, `gemvq2_silu`, `swiglu2`, `swiglu_q`, `norm_gate_q`, `ds_rope`, `situ_q`, `softcap`, hyper-connection and Inkling kernels. `backend.rs:625-630`, `700-843` | DEC | `ggml-cuda/fusion.cu`, `norm.cu`, `rope.cu`, `mmvf.cu`, `dsv4-hc.cu`, `inkling2.cu` | EQUIVALENT-EXISTS |
| B7 | Int8 activation reuse for a repeated input (`SAME_X`) | A GEMM flag says x is unchanged since the last GEMM with the same x, so its int8 copy is reused. `backend.rs:338-345` | DEC (small) | Per-op conversion only `llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu:1957-2009` | SKIP (micro; graph fusion already removes most repeats) |
| B8 | AMDGPU queue kick | Periodic kick so a long queue does not hit the driver's ~10 s timeout. `backend.rs:556` | COR (AMD) | MISSING | SKIP (driver-specific workaround) |
| B9 | KV-layout-aware writes | Kernels write directly in the active KV layout (quantized K/V) instead of a round trip. `backend.rs:816-843` | MEM/DEC | `llama-kv-cache.cpp` `set_input_k_*` / `set_input_v_*` `llama.cpp/src/llama-kv-cache.cpp:1681+` | EQUIVALENT-EXISTS |
| B10 | Vision compute ops | `vit_attn`, patch/merge helpers used by the projector. `backend.rs` (vit_* declarations), `projector.rs:1023` | TTFT | mtmd graph ops `llama.cpp/tools/mtmd/mtmd-graph.cpp:575-613` | EQUIVALENT-EXISTS |
| B11 | Graph capture/replay keyed by state | `graph(key, f)` / `graph_drop` / `graph_clear`; keys combine kernel choice, position bucket (every 64) and KV addresses, so a replay is only used when addresses are unchanged. `backend.rs:525-532`, `inkling2/forward/device.rs:741-760`, `874-931` | DEC | CUDA graph cache keyed by first node, evicted by idle time `llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu:884-922`, `3127+`; `graph.cuh` | EQUIVALENT-EXISTS |
| B12 | VRAM margin / floor semantics | `--vram-margin` per device: a reserve the backend refuses to allocate into and a floor later allocations keep; `margin_floor` switch lets small buffers dip into half the margin. `backend.rs` (`check_margin`, tests `1376-1392`), `main.rs:191-195` | MEM/COR | No `--vram-margin`; llama.cpp sizes buffers from `n_gpu_layers`/tensor split. MISSING as a knob | PORT (small, robustness) |

---

## 5. Prioritized port list

1. **P4 Calibration auto-search** - generic, already isolates a `measure` closure, pays off on every backend/arch by choosing chunk, spec and split knobs. Biggest DX+perf win in this audit.
2. **P23 Tree speculative decoding (TreeGraft + OnlineScheduler)** - llama.cpp has only linear spec chains; tree verification raises accepted tokens per target pass.
3. **M2 Adaptive GPU/CPU share of expert misses** - llama.cpp today requires a fixed `--moe-cache-cpu-share`; RS tunes it per layer from measured times.
4. **M3 Persisted expert routing profile** - turns expert placement into a warm-start instead of relearning every process start.
5. **P8 PLE/Engram bounded hot-row cache with pinned slab and prewarm** - matters for models whose Engram table exceeds RAM.
6. **P19 TurboQuant KV types (`turbo4/3/2`)** - KV memory reduction; implementation is in `kv_turbo.rs` (outside this file set, coordinate with its owner).
7. **P3 Auto chunk sizing** and **P6 real warm-up prefill** - small, low-risk TTFT improvements.
8. **V6 Image-hash prefix keys** and **V4 pre-encode VRAM estimate** - small, self-contained vision wins.
9. **P7 Deferred page-cache preload**, **B12 VRAM margin knob**, **M4 multi-GPU batched GEMV** - niche/conditional.
10. Not recommended: MPHF hot tier (measured negative), tail skip (changes outputs), sandbox/MCP/update (product, not inference), SoloSpec lanes (WIP), AMDGPU kick and `SAME_X` (micro).

---

## Summary

- 66 items audited across product/IO (26), vision (7), model families (21) and the backend seam (12).
- PORT: 13 (P3, P4, P6, P7, P8, P19, P23, V4, V6, M2, M3, M4, B12).
- MISSING in llama.cpp: 19 rows, of which 8 are PORT candidates (P4, P7, P19, P23, M2, M3, M4, B12) and 11 are SKIP (P14-P16, P21, P22, P24, V7, M16, M21, B7, B8).
- PARTIAL (mechanism exists but the feature is incomplete): 6 rows (P3, P6, P8, P9, V4, V6); the first five are PORT candidates, P9 is SKIP.
- EQUIVALENT-EXISTS: 41 rows - this fork already carries MoE cache with direct I/O and pinned slots, CUDA graphs, GQA flash attention, mtmd GPU/video, engram, Hadamard, hyper-connections, MTP/EAGLE3/DFlash/DSpark and seven of the eight RS model families (GigaChat 4, M21, is the only RS architecture with no llama.cpp counterpart).
- Top priorities: calibration auto-search (P4), tree speculative decoding (P23), adaptive expert CPU share (M2), persisted expert profile (M3), PLE hot-row cache (P8).

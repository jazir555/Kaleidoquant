# A4 - RustingStrata commit ledger (parity program)

Audit agent A4. Workspace: `C:\Users\mmeadow\Documents\Kaleidoscope quant`, single git repo, HEAD `6545e81`.
Read-only audit: no source edits, no builds, no commits. Reference tree `RustingStrata/` is owned by another agent.

## Scope and method

- The literal range asked for was `124716a..HEAD`. `124716a` ("spacereclaimed") touches only `todolist.md`
  (`1 file changed, 1 insertion`), and only **4** commits touch `RustingStrata` after it: `32bd2dd`, `1162c8b`,
  `6908f66`, `6545e81`. To miss nothing, this ledger covers **every commit that has ever touched
  `RustingStrata/`**: 57 commits, `c26a013` (2026-12-15) through `6545e81` (2026-12-23).
- Every RustingStrata commit message is a one-line squash subject with no body, so headline features were
  derived from `git show --name-status`, hunk headers, added/removed symbol definitions, and targeted diff
  reads (`git show <c> -- <path>`), not from messages.
- Port evidence was searched under `llama.cpp/` at HEAD. Legend:
  - `NOT-PORTED` - no equivalent found in `llama.cpp/`.
  - `PARTIAL:<evidence>` - an equivalent mechanism exists, but it is not verified to match this commit.
  - `n/a` - repo plumbing, bench artifacts, logs, or build flags with no runtime feature.
- Owner sections: **A2a** = sidecar/numerics, **A2b** = engine, **A3** = sidecar runtime.

## Ledger

| commit | headline feature(s) | files | exactness-affecting? | port status | owner |
|---|---|---|---|---|---|
| `c26a013` rustingstratafork | Adds `RustingStrata` gitlink (placeholder); superseded one commit later | `RustingStrata` (gitlink) | no | n/a | A2b |
| `90d63b1` rustingfork | Vendor import of the whole RustingStrata fork: 508 files, +132,309 lines (Rust engine, CUDA/HIP/Vulkan, docs incl. `docs/parity/*.json`, tests, tools) | entire tree | no (snapshot) | source-of-truth import; `llama.cpp` carries a separate KLSB port | A2b |
| `f111e6e` portingprogress | KLSB v2 runtime (`klsb.rs`), `klsb_tool` build/verify/convert/info, `KLSB_FORMAT.md`, `klsb_parity.py`/`timed_run.py`, GGUF KLSB metadata, AVX2/AVX512 exact dot (32-lane tree, no FMA), CPU MoE exact batch, CUDA KLSB kernels, n-gram draft confidence `p_min`, exact embedding/PLE reads | `docs/{KLSB,USAGE,README}.md`, `docs/KLSB_FORMAT.md`, `examples/klsb_dot_bench.rs`, `src/bin/klsb_tool.rs`, `src/{klsb,cpu_moe,cuda/kernels.cu,cuda/mod,gguf,gpu_model,model,main,ngram,vision/mmproj}.rs`, `tools/{klsb_parity,timed_run}.py` | yes (defines reference dot order) | PARTIAL: v2 sidecar decode exists in `llama.cpp` (`ggml-cpu/quants.c`, `ggml-cpu/engram.c`, `ggml-cuda/klsb-cuda.cuh`); no `klsb_tool`, no AVX2 exact row, no `p_min` | A2a |
| `a8fe910` cpuandgpufixes | GPU KLSB on CUDA/HIP/Vulkan: `klsb_matvec`, `klsb_moe_gemv`, `klsb_gemv_rows`, `klsb_gemm_grouped`, `klsb_dequant`; Vulkan shaders + committed SPIR-V; `KlsbSide`/host-side rebase; grouped exact MoE prefill; GPU profiler counters; multi-row exact dot; spec draft cap | `docs/KLSB.md`, `src/{backend,klsb,model,cuda/mod,cuda/kernels.cu,expert_cache,gpu_model,gpu_model/prefill,hip/mod,vulkan/mod,vulkan/preflight}.rs`, `src/vulkan/shaders/klsb*.{glsl,comp}`, `src/vulkan/spv/klsb*.spv`, `tests/backend.rs` | yes | PARTIAL: `klsb-cuda.cuh` has KLSB mul_mat/mul_mat_id; no Vulkan KLSB, no grouped exact prefill | A2b |
| `dee1c3a` cpuports | CPU exact dense/matmul paths, validated block ranges + deep validation, `CpuRunner` CPU n-gram spec step with state snapshot/rollback, HIP/Vulkan/CUDA KLSB plumbing, `KLSB_FULL_VALIDATE` | `docs/{KLSB,KLSB_FORMAT,USAGE}.md`, `src/{backend,gguf,klsb,model,main,cuda/mod,hip/mod,vulkan/mod,expert_cache}.rs` | yes | PARTIAL: CPU KLSB dot exists; no validated-range/deep-validation or CPU spec rollback | A2b |
| `4164a8b` portprogress | CPU batched prefill/verify chunks for PLE/mHC (`forward_*_chunk`, `mhc_route_batch`) with step-bit tests; Vulkan preflight + `klsb_dequant`/`klsb_gemm_grouped` shader fixes | `docs/{KLSB,KLSB_FORMAT}.md`, `src/{model,vulkan/mod}.rs`, Vulkan shaders/SPIR-V, `tests/backend.rs`, `tools/gen_spirv.sh` | yes (batched == step bits) | NOT-PORTED | A2b |
| `0246094` portprogress | New `klsb/experts.rs`: bounded KLSB expert cache (`Cache`, `Matrix`); CUDA decoded-BF16 dense/expert path (`klsb_decoded_dot`, `klsb_decode_dense`, `GpuTensor.klsb_decoded`); cpu_worker/mailbox; spec metrics | `docs/KLSB.md`, `src/{backend,cpu_moe,cpu_worker,cuda/kernels.cu,cuda/mod,expert_cache,gpu_model,klsb,main}.rs`, `src/klsb/experts.rs` (new), `tools/klsb_speed.py` (new) | yes | PARTIAL: CUDA KLSB expert mul_mat_id exists; no bounded sidecar expert cache | A3 |
| `f776986` WIPcommit | CUDA BF16-decoded expert kernels (`klsb_bf16_pair`, `klsb_bf16_moe_gemv`, `_multi`, `klsb_unpack_into`); CPU v4 decode (`walk_v4_block_bits`, `validate_v4_record`, compact pool); AVX2 prefetch; PLE row cache; host share; sidecar madvise; chunk/spec defaults | `docs/{BENCHMARKS,KLSB,USAGE}.md`, `src/{cpu_moe,cpu_worker,cuda/kernels.cu,cuda/mod,expert_cache,gpu_model,klsb,klsb/experts,main,model,weights}.rs` | yes | PARTIAL: v4 encoder only in `llama.cpp` (`ggml-cpu/kaleido_accel.c`); CPU decode is v2-only | A2a |
| `61f6e36` WIPCommitIntentionalbyUser | Giant WIP: adds `spec_tree.rs`, `solospec.rs`, `deepseek/engram.rs` + `engram_mphf.rs`, n-gram candidate sets/`NgramDraftSource`, PLE row cache, Windows hybrid-core affinity, expert-cache admission/heat/swap + routing-profile preload, host-share pinned staging, KLSB v4 GPU kernels + CPU v4, tokenizer Engram compression, LoRA reload APIs, doc pair | `docs/{BENCHMARKS,ENGRAM,IMPLEMENTATION,KLSB,KLSB_FORMAT,SOLOSPEC,SPECULATION,USAGE,README}.md`, `src/{backend,bin/klsb_tool,cpu_worker,cuda/*,expert_cache,gpu_model,gpu_model/host_share,gpu_model/prefill,hy4/*,klsb,klsb/experts,lib,main,model,ngram,ops,solospec,spec_tree,tokenizer,weights}.rs`, `src/deepseek/{engram,engram_mphf,forward,mod}.rs`, `tests/{engram_deepseek,engram_hy4,solospec}.rs` | yes | PARTIAL: `ggml-cpu/engram.c` covers Engram/PLE; v4 encoder; no spec tree/SoloSpec/MPHF | A2b (A3 for cache) |
| `4cb8011` wipintentionalcommitbyuser | CPU tree oracle/runtime (`tree_layout_logits`, `tree_verify_{greedy,sampled_target}`, `tree_commit_*`, `StateSnapshot` rollback); PLE offload + pinned slots; PLE pin cache; KLSB kernel flags (v4/bitmap/compact/idx32) + `KlsbSide`; `attn_tree` kernels; tree CLI/runtime; SoloSpec tree layout; `tests/tree_runtime.rs` | many docs, `src/{backend,bin/klsb_tool,cpu_tree,cpu_worker,cuda/*,expert_cache,gpu_model,gpu_model/{host_share,prefill},hip/mod,klsb,lib,main,model,ops,solospec,vulkan/mod}.rs`, Vulkan shaders/SPIR-V, `tests/{backend,tree_runtime}.rs` | yes | NOT-PORTED | A2b |
| `d512c2d` moreprogress | SoloSpec GPU draft forward (two-pass, fused compact top-K/log-softmax, GPU LiteTree scorer), fused CUDA tree conv/DeltaNet scan, PLE pinned gather, graph-captured draft subgraph, cpu_tree middle-drafter adapter, `tests/solospec_runtime.rs` | docs, `src/{backend,cpu_tree,cuda/kernels.cu,cuda/mod,gpu_model,main,model,solospec}.rs`, `tests/solospec_runtime.rs` | yes (bit-exact tree scan) | NOT-PORTED | A2b |
| `f15dd8c` | Exposes `Matrix::key()`; commits a `__pycache__` artifact | `src/klsb/experts.rs`, `tools/__pycache__/klsb_parity.cpython-314.pyc` | no | NOT-PORTED | A3 |
| `920db72` tokenizeclicommand | New `tokenize` CLI command (text from stdin or token-id list) | `src/main.rs`, `src/klsb/experts.rs` | no | NOT-PORTED | A2b |
| `aaf32eb` | Commits benchmark output files (`ngram_spec_run`, `nospec_run`, `q4only_baseline`) + CLI wiring | `RustingStrata/*.txt`, `src/main.rs` | no | n/a | A2b |
| `623a632` uptodate | Adds `build_freeze_adapt.log`; one-line `expert_cache` change | `build_freeze_adapt.log`, `src/expert_cache.rs` | no | n/a | A3 |
| `0b471d2` progressondiagnostics | Diagnostics: KLSB profiler fill wall + MoE dot/spin, slot-hash probe, logits dump, MoE diagnostics in cpu_moe/cpu_worker/model | `src/{cpu_moe,cpu_worker,expert_cache,klsb/experts,main,model}.rs` | no | NOT-PORTED | A2b |
| `36f3c0d` progress | New `klsb/packed.rs` PKT1 packed tier (raw u16 rows, `packed_dot`), `Klsb::file_path`, pack build/report CLI, weights trim | `src/{klsb,klsb/experts,klsb/packed,main,weights}.rs` | yes (tier rows must be bit-exact) | NOT-PORTED | A3 |
| `f65b85d` selfspecprogress | Bidirectional ext-draft re-anchor (`STRATA_EXT_DRAFT_REANCHOR`) replacing pending catch-up | `src/gpu_model.rs` | yes (draft lane) | NOT-PORTED | A2b |
| `e7f0e8e` bidirectionalsync | Bidirectional sync: copies verifier PLE/QSA rings + DeltaNet conv/state into the draft; per-layer KV copy replaces the flat buffer copy | `src/gpu_model.rs` | yes | NOT-PORTED | A2b |
| `41ee97d` vramdraft | `STRATA_DRAFT_POOL_MB` / `pool_override` expert-pool budget for the nested standalone draft model; RPC fix | `src/gpu_model.rs`, `src/gpu_model/rpc.rs` | no (allocation only) | NOT-PORTED | A2b |
| `f80c850` loopmaxstage1 | LoopMax-style parallel block draft (`STRATA_EXT_BLOCK`, `STRATA_EXT_BLOCK_SEED=keep`), proposal-only Jacobi rounds | `src/gpu_model.rs` | no (proposal only; exact verify unchanged) | NOT-PORTED | A2b |
| `a20ad20` specupdates | CUDA v4 prepare/pool-word updates, spec tuning, packed init, seed fix, profiler taps | `src/cuda/mod.rs`, `src/gpu_model.rs`, `src/klsb/packed.rs`, `src/main.rs` | yes | PARTIAL: v4 encoder only | A2a |
| `f44e8d2` fitindependenceplaindecode | Deterministic `exp_rn` (CPU + CUDA, no FMA) unifying silu/sigmoid; canonical `moe_combine` (routed order, rn mul/add, shared last, mailbox weights); mailbox cap; KV growth; prefill stage cases; real-file v4 GPU tests; `STRATA_NO_BESIDE` | `src/{backend,cpu_worker,cuda/kernels.cu,cuda/mod,expert_cache,gpu_model,gpu_model/prefill,hip/mod,klsb,ops,vulkan/mod}.rs` | YES (declared semantics) | NOT-PORTED (no `exp_rn`/canonical combine in `llama.cpp`) | A2a (combine: A2b) |
| `28fb31e` hashidenticalspecchainplain | Pool slot counts distributed by largest remainder so the expert-pool layout is fit-independent | `src/expert_cache.rs` | yes | NOT-PORTED | A3 |
| `9612dbf` bitandtokenexact | Bit/token-exactness fixes and tests in prefill + KLSB experts | `src/gpu_model/prefill.rs`, `src/klsb/experts.rs` | yes | NOT-PORTED | A2a |
| `78deee2` readme | Adds `docs/EXACTNESS.md` (271 lines): the bit/token exactness contract | `docs/EXACTNESS.md` (new) | yes (contract doc) | NOT-PORTED | A2a |
| `eac2b97` testsandportedfeatures | New `klsb/ent.rs` (Huffman record codec), exact KLSB MoE gemv kernel, backend KLSB trait methods, expert-cache v4 dense/upload, packed v4 + CLI, EXACTNESS update, kernel tests | `docs/EXACTNESS.md`, `src/{backend,cuda/kernels.cu,cuda/mod,expert_cache,gpu_model,klsb,klsb/ent (new),klsb/experts,klsb/packed,main}.rs`, `tests/kernels.rs` | yes | NOT-PORTED | A3 (ent: A2a) |
| `e099eeb` llama.cppport | Lazy snapshot allocation (`snap_wanted`/`snap_failed`/`ensure_snap`) so draft snapshots do not tax the expert pool; eager for multi-part/RPC | `src/gpu_model.rs`, `src/gpu_model/rpc.rs` | yes (state snapshot) | NOT-PORTED | A2b |
| `20538a5` upprogress | Adds `docs/H_REF_MANIFEST.md`: locked greedy-output anchor hashes | `docs/H_REF_MANIFEST.md` (new) | yes (anchors) | NOT-PORTED | A2a |
| `5448cf1` bigfixes | Packed tier active => auto KLSB expert cache defaults to 0 (tier bypass reads; A/B tokens identical); `packed_active` plumbing | `src/{klsb,klsb/packed,main}.rs` | yes (cache default) | NOT-PORTED | A3 |
| `c39dce8` moreprogress | KLSB profiler splits packed vs v4 time/elements; Matrix tweaks | `src/klsb/experts.rs`, `src/model.rs` | no | NOT-PORTED | A3 |
| `125b9cc` prefetch | N-gram cache seeding from tokens and text files (window 8192, overlap 256), engine config | `src/main.rs`, `src/ngram.rs` | no | PARTIAL: `common/ngram-map.cpp` self-spec exists; no seed-files | A2b |
| `eb11e51` seedprogress | N-gram multi-candidate static draft, prune min-count, cap entries, seed-file options | `src/main.rs`, `src/ngram.rs` | no | PARTIAL: n-gram self-spec exists | A2b |
| `a440d8b` update | `.cargo/config.toml` codegen flags + Cargo.toml dep/profile tweaks | `.cargo/config.toml` (new), `Cargo.toml` | no | n/a | A2b |
| `930e0f0` fixedbuilds | `PinArena` (pinned sidecar arena: RAM/file storage, per-entry ranges), `pin_init`, packed v4 rows, main | `src/{klsb,klsb/packed,main}.rs` | yes (pinned bytes must equal validated upload) | NOT-PORTED | A3 |
| `5b4d074` prefillbugfix | `pin_lookup`, staged expert upload, prefill group staging, pin range fix, packed pin slice | `src/{expert_cache,gpu_model/prefill,klsb,klsb/packed}.rs` | yes | NOT-PORTED | A3 |
| `3ff4483` indexedaccess | Indexed-access fixes in experts `Matrix` + packed pin-slice copy | `src/{klsb/experts,klsb/packed}.rs` | yes | NOT-PORTED | A3 |
| `6794e86` performancefixes | `PinStorage` RAM/file split, pin cap budget (4 GiB max, 10 GiB headroom), non-blocking `Prefetch::try_send`, weights `drop_cached`, cargo flags | `.cargo/config.toml`, `src/{klsb,klsb/packed,weights}.rs` | no | NOT-PORTED | A3 |
| `8fa8511` moreperformancefixes | `prefetch_group_ranges`/`prefetch_ranges`/`prefetch_expert`, KLSB default chunk 64 -> 256, thread priority, sync `Prefetch` channel | `src/{gpu_model/prefill,klsb/experts,main,weights}.rs` | no | NOT-PORTED | A3 |
| `651bd88` morefixes | PF `short` threshold 32 -> 8 (`STRATA_PF_SHORT`) | `src/gpu_model.rs` | no | NOT-PORTED | A2b |
| `73a8523` cargofixes | Cargo profile/deps; Windows large-page arena (`VirtualAlloc MEM_LARGE_PAGES` + privilege); packed `arena_bytes` | `Cargo.toml`, `src/{gpu_model,klsb/packed}.rs` | no | NOT-PORTED | A3 |
| `bbf5c41` ttftanalysis | `.cargo/config.toml` only (codegen) | `.cargo/config.toml` | no | n/a | A2b |
| `9753818` diskthrashingfixes | PinArena file-backed storage rework (`SrcPtr`, `pin_ram_bytes`), packed pin copy, GPU/prefill/main/weights integration, munlock | `src/{gpu_model,klsb,klsb/packed,main,weights}.rs` | yes (served sidecar bytes) | PARTIAL: `llama.cpp` MoE cache direct I/O mitigates disk thrash but has no pin arena | A3 |
| `d628d88` morefixes | Removes `prefetch_records`; packed row changes | `src/{klsb/experts,klsb/packed}.rs` | no | NOT-PORTED | A3 |
| `0733720` diskwritefixes | `virtual_lock_arena` (VirtualLock + working-set size), large-page arena, Cargo | `Cargo.toml`, `src/klsb/packed.rs` | no | PARTIAL: MoE cache pins its experts | A3 |
| `228eab1` progress | Introduces KLSB **v6** (per-q-width lo table `V6_QWIDTH`, `V6_FLAG_QWIDTH`, index width), `klsb_tool` v6, CUDA v4 flags/tests, expert-cache index width, host_share/vulkan/main | `Cargo.toml`, `src/{backend,bin/klsb_tool,cuda/kernels.cu,cuda/mod,expert_cache,gpu_model/host_share,klsb,vulkan/mod}.rs` | yes | NOT-PORTED (no v6 in `llama.cpp`) | A2a |
| `52e509f` determinismfixes | Determinism: CUDA v4 prepare/group-lane (hoists `__shfl_sync` out of divergent branch), pinned-index sentinel fix (garbage final-block length), real-file pin validation test, packed tests | `src/{cuda/kernels.cu,cuda/mod,klsb,klsb/packed}.rs` | YES (determinism bug) | PARTIAL: `klsb-cuda.cuh` is v2-only | A2b |
| `6a7e07e` exactness.mdinreporoot | Root `EXACTNESS.md` snapshot (277 lines), todolist, chunked-prefill decode test | `EXACTNESS.md` (root), `todolist.md`, `src/gpu_model/prefill.rs` | yes | NOT-PORTED | A2b |
| `ad045a8` chunkedprefillexactnessfixes | Chunked prefill: exact sequential / batched sequential / chunk-covered gating; route tally fix; `PREFILL_ENV_LOCK` tests | `src/gpu_model.rs`, `src/gpu_model/prefill.rs` | YES | NOT-PORTED | A2b |
| `196946d` exactnessupdates | Canonical-BF16 exactness: `bf16_canonical_pair`, `expert_outputs_bf16_canonical`, `exact_dot_row_bf16_canonical{,_bits}`, `bf16_canonical_matvec`, canonical tensor selection; EXACTNESS §2.6 + H_REF | `docs/{EXACTNESS,H_REF_MANIFEST}.md`, `src/{cpu_moe,gpu_model,gpu_model/prefill,klsb,model,weights}.rs` | YES | NOT-PORTED | A2a |
| `19ed24b` morecorrectnessfixes | Correctness gate: `exact_sequential` gating, forced chunked-prefill test, multi-slot batch parity, canonical fast dot, KLSB kernel list, Vulkan, expert cache, model; EXACTNESS/H_REF updates | `docs/{EXACTNESS,H_REF_MANIFEST}.md`, `src/{cpu_moe,cuda/mod,expert_cache,gpu_model,gpu_model/prefill,klsb,model,vulkan/mod}.rs` | YES | NOT-PORTED | A2a (runtime: A2b) |
| `b801525` moreexactnessfixes | `klsb_tool` v6 encoder (`encode_tensor_v6`, `push_bits`); EXACTNESS/H_REF updates | `docs/{EXACTNESS,H_REF_MANIFEST}.md`, `src/bin/klsb_tool.rs` | yes | NOT-PORTED | A2a |
| `857b837` klsbv6performanceimprovementsanddefault | KLSB v6 performance + **v6 as default**; whole-file rustfmt rewrite of `klsb.rs` (8492 -> 8673 lines, but `-w` diff is only 198 added / 17 removed lines); packed `pin_init`; H_REF v6 sidecar note | `docs/H_REF_MANIFEST.md`, `src/klsb.rs`, `src/klsb/packed.rs` | YES | NOT-PORTED | A2a |
| `32bd2dd` CPUGPUparityfixes | CPU/GPU parity: CPU mirrors GPU op order (`warp_sum32`, `gpu_decode`/`gpu_dot`, `Q8K.dx`, rope/QSA/sumsq/softmax warp order, `f16_round`); SHA-256 binding manifest + `verify_all_crc`; CUDA kernel tweaks; exact prefill; KLSB slice geometry; tree backend checks | `docs/EXACTNESS.md`, `src/{bin/klsb_tool,cpu_moe,cuda/kernels.cu,gpu_model,gpu_model/prefill,klsb,main,model,ops}.rs` | YES | NOT-PORTED | A2a |
| `1162c8b` vulkanprogress | Vulkan/progress: `build.rs` generates the v6 q-width values; NVRTC opts; working-set cap (`memory.rs`); KLSB/CUDA/HIP/Vulkan updates; `model.rs` rewrite (8012 -> 8044 lines; 64 real added lines); softmax; prefill; EXACTNESS/H_REF | `build.rs` (new), `docs/{EXACTNESS,H_REF_MANIFEST}.md`, `src/{cpu_moe,cuda/kernels.cu,cuda/mod,cuda/nvrtc,gpu_model/prefill,hip/mod,klsb,main,memory,model,ops}.rs` | yes | PARTIAL: v4 encoder exists; no q-width | A2b |
| `6908f66` exactnessanddiskspacefixes | Exactness + disk spill: CUDA `exp_rn`/softmax, DeltaNet GPU-order tests, SSM gates softplus, norm gate, memory bounded mode + working-set governor, KLSB binding cache, packed tier bytes, delta head update, `xor_tree8`, `log1p_rn` softplus; gigachat forward; prefill/klsb/packed/model/delta_avx2/ops | `src/{cuda/kernels.cu,cuda/mod,gigachat4/forward,gpu_model/prefill,klsb,klsb/packed,main,memory,model,model/delta_avx2,ops}.rs` | YES | NOT-PORTED | A2b (numerics: A2a) |
| `6545e81` diskthrashingfixes | Disk-thrash fixes: DmaStage ring-only mode, packed tier file-backed pread (`row_pread`/`row_with`/`tier_serves`), working-set governor `extra_bytes` + counters, public `read_span_until_required`, integration across cpu_worker/expert_cache/gpu_model/prefill/klsb/experts/main/memory/weights | `src/{cpu_worker,expert_cache,gpu_model,gpu_model/prefill,klsb,klsb/experts,klsb/packed,main,memory,weights}.rs` | yes (I/O bytes only) | PARTIAL: MoE cache direct I/O | A3 |

## Documentation inventory

Paths are relative to the workspace root. One line each, from `docs/README.md` and direct reads.

| file | contents |
|---|---|
| `RustingStrata/docs/EXACTNESS.md` | Canonical bit/token exactness contract (Pass 14 canonical; amended to Pass 62: canonical-BF16 fidelity, forced-chunked gate, Vulkan refusal, chunked-prefill bit-match, `exp_rn`/`--fmad=false` semantics change). |
| `RustingStrata/docs/H_REF_MANIFEST.md` | Locked greedy-output anchors (`h16 = SHA-256(u32 LE ids)[:16]`) per prompt, n=64/128/512, recapture status, and the v6-sidecar note. |
| `RustingStrata/docs/KLSB.md` | KLSB runtime integration: commands, `klsb_tool`, CPU/GPU exact paths, tests, real-model measurements, knobs, parity checking, limits. |
| `RustingStrata/docs/KLSB_FORMAT.md` | On-disk KLSB format and math: v1/v2/v4 records, integer BF16 reconstruction, escape policy, compact pool, exact dot order, design history. |
| `RustingStrata/docs/IMPLEMENTATION.md` | Master tracker for KLSB/Q4, PLE, TreeGraft, Engram and SoloSpec with final measurements, observed test counts and remaining gaps. |
| `RustingStrata/docs/SPECULATION.md` | TreeGraft shared tree-speculation core and CPU/GPU tree-runtime status, invariants, API, adapters and gaps. |
| `RustingStrata/docs/SOLOSPEC.md` | SoloSpec integration: native Rust core, GPU draft lane, LiteTree scorer, verifier carry, middle-drafter adapters, gaps. |
| `RustingStrata/docs/ENGRAM.md` | Engram/PLE status: tokenizer compression, shared hash/mask helpers, PLE cache/offload/pin, diagnostics, MPHF hot tier. |
| `RustingStrata/docs/README.md` | Documentation index. |
| `RustingStrata/docs/USAGE.md` | Every command and flag, chat page, server API, prompt caching, multi-GPU. |
| `RustingStrata/docs/MODELS.md` | Supported models and GGUF types with per-model notes. |
| `RustingStrata/docs/HOSTING.md` | Running a server for others: keys, TLS, systemd, usage log. |
| `RustingStrata/docs/CALIBRATION.md` | `rustingstrata calibrate` and the file it writes. |
| `RustingStrata/docs/VISION.md` | Image input. |
| `RustingStrata/docs/LORA.md` | LoRA and abliteration adapters. |
| `RustingStrata/docs/SUPPORTED_GPUS.md` | Every GPU tried so far. |
| `RustingStrata/docs/AMD.md` | Known AMD issues and what to include in a report. |
| `RustingStrata/docs/HIP.md` | HIP/ROCm backend for AMD. |
| `RustingStrata/docs/INTEL_ARC.md` | Intel Arc notes. |
| `RustingStrata/docs/DEEPSEEK_L40S.md` | DeepSeek-V4.1 settings on 2x L40S (not yet measured there). |
| `RustingStrata/docs/RPC.md` | RPC backend. |
| `RustingStrata/docs/BENCHMARKS.md` | Model-vs-llama.cpp benchmark history, KLSB runtime defaults, final real-model numbers, test status. |
| `RustingStrata/docs/baseline.md`, `m2-results.md`, `m4-results.md`, `m6-results.md`, `V100-results.md`, `datacenter-nvidia-results.md`, `qwen4-long-context-results.md` | Raw single-run results: llama.cpp baseline/`-ncmoe` sweep, GPU forward parity, chunked prefill, v1.0 gate, V100, A100/A30/L40S/H100, Qwen4 long context. |
| `RustingStrata/docs/parity/cross-backend.json`, `cuda-sm70.json`, `vk-sm70.json` | Backend parity data (CUDA sm70 / Vulkan sm70 / cross-backend). |
| `RustingStrata/README.md`, `ROADMAP.md`, `LICENSE.md`, `THANKS.md` | Project readme, roadmap, license, credits. |
| `RustingStrata/tools/hip/README.md`, `tools/deepseek_ref/README.md` | HIP tool notes; DeepSeek reference-comparison tool notes. |
| `EXACTNESS.md` (workspace root) | Older snapshot of the exactness contract (Pass 57); `RustingStrata/docs/EXACTNESS.md` is the canonical later version. |
| `KLSB_FORMAT.md` (workspace root) | Root copy of the KLSB format spec. |

## Ground-truth changes, deletions and supersessions

- **`124716a` "spacereclaimed" is not a RustingStrata commit** - it only adds a line to `todolist.md`. The literal
  `124716a..HEAD` window contains just 4 RustingStrata commits (`32bd2dd`, `1162c8b`, `6908f66`, `6545e81`).
- **Fork import was replaced**: `c26a013` added a `RustingStrata` gitlink; `90d63b1` deleted it and added the full
  508-file tree. Treat `90d63b1` as the real import baseline.
- **Sidecar version ladder: v1 -> v2 -> v4 -> v6.** v2 was the original runtime format; v4 (q==0-aware compact
  records) became the default; v6 (per-q-width bit-packed `lo`) was introduced at `228eab1`, its encoder at
  `b801525`, and made the default at `857b837`.
- **H_REF_MANIFEST note (Pass 61)**: the file at the `engram.v4.klsb` path now holds **v6-format** records (swapped
  by rename after verify+parity; the v4 original is kept as `engram.v4.klsb.v4bak`). The adjacent packed tier is
  v6-built too (`.packedtier.v4allbak` / `.packedtier.1620bak` are the v4-era tiers). Decoders dispatch on the
  header version, so paths/anchors are unchanged, but any tool that assumes v4 bytes at that path is stale.
- **EXACTNESS semantics change (Pass 62)**: NVRTC now compiles `--fmad=false` and decode/router exponentials use
  `exp_rn`. H_REF says Pass-61 anchor values are superseded (`867984f189a4617c`, `e63ed8f8133d3fe3`,
  `0a740e150c03bd95`, `b6371522342050f2`, `27f2855e8afdb297`, `47c6a7cc113907d5`, `cc3f6528add75427`), with most
  n=512 recaptures still PENDING.
- **`857b837` is not a mass deletion despite its diffstat** (8791+/8557-). It is a whole-file rustfmt rewrite of
  `klsb.rs` (8492 -> 8673 lines); `git diff -w` shows only 198 added / 17 removed real lines. Modules `ent`,
  `experts`, `packed`, `PinArena` etc. are removed and re-added textually, not dropped. Same caution for
  `1162c8b`'s `model.rs` rewrite (8012 -> 8044 lines; 64 real added lines).
- **Runtime defaults changed**: KLSB default prefill chunk 64 -> 256 (`8fa8511`, `KLSB_DEFAULT_CHUNK`); auto KLSB
  expert cache now defaults to 0 when a packed tier is active (`5448cf1`, tier bypass reads; A/B tokens identical);
  lazy snapshot allocation is the default for lazy loads (`e099eeb`), with eager allocation for multi-part/RPC.
- **Working-set/disk controls were reworked repeatedly**: working-set cap (`1162c8b`) -> bounded mode + governor
  (`6908f66`) -> ring-only DMA stage + `extra_bytes` governor + packed pread (`6545e81`). Use the HEAD behaviour,
  not the intermediate one.
- **Expert cache was successively displaced by the packed tier**: bounded KLSB expert cache (`0246094` et al.),
  packed tier PKT1 (`36f3c0d`), Huffman PKT2 (`eac2b97`), tier-active cache default 0 (`5448cf1`), file-backed
  pread serving (`6545e81`).

## Port evidence found in llama.cpp (for the coordinator)

- KLSB sidecar runtime (v2 only at load): `llama.cpp/ggml/src/ggml-cpu/engram.c` (`ggml_engram_init_klsb`,
  rejects version != 2), `engram.h`, `engram_stub.c`, `engram_klsb_msvc.c`, `ggml-cpu/quants.c`
  (`ggml_vec_dot_q4_0_klsb`, `klsb_decode_range`), `ggml-cuda/klsb-cuda.cuh` (`try_mul_mat`, `try_mul_mat_id`),
  `common/common.cpp` (`KALEIDOSCOPE_KLSB` disables repacking).
- KLSB v4 encoders: `llama.cpp/ggml/src/ggml-cpu/kaleido_accel.c` (`klsb_encode_chunk`, `klsb_encode_chunk_v4`,
  `klsb_encode_chunk_v4_pool`).
- Engram/PLE runtime: `llama.cpp/ggml/src/ggml-cpu/engram.c` + `engram.h`.
- MoE expert cache with CPU share, pinned slots, direct-I/O ring: `llama.cpp/docs/moe-cache.md`.
- N-gram self-speculation: `llama.cpp/common/ngram-map.cpp`, `llama.cpp/docs/speculative.md`.
- Not found anywhere in `llama.cpp`: KLSB v6 / per-q-width tables, packed tier (`PKT1`/`PKT2`), `PinArena`,
  canonical-BF16 mode, `exp_rn`, tree attention / spec tree / SoloSpec / LiteTree, MPHF two-tier Engram,
  exact chunked prefill gating, KLSB binding hash manifest, Huffman record codec.

## Summary

- **57 commits** touch `RustingStrata/` between `c26a013` and HEAD `6545e81`; the literal `124716a..HEAD` window
  holds only 4 of them, because `124716a` ("spacereclaimed") touches only `todolist.md`.
- **37 commits are exactness-affecting** (yes), 20 are not (docs/logs/bench/profiling/allocation/codegen or
  proposal-only speculation); the exactness-critical clusters are KLSB dot/format work, canonical-BF16,
  `exp_rn`/`moe_combine`, chunked prefill, determinism fixes and v6.
- **Docs found**: `docs/EXACTNESS.md`, `docs/H_REF_MANIFEST.md`, `docs/KLSB.md`, `docs/KLSB_FORMAT.md`,
  `docs/IMPLEMENTATION.md`, `docs/SPECULATION.md`, `docs/SOLOSPEC.md`, `docs/ENGRAM.md`, plus USAGE/MODELS/
  HOSTING/CALIBRATION/VISION/LORA/SUPPORTED_GPUS/AMD/HIP/INTEL_ARC/DEEPSEEK_L40S/RPC/BENCHMARKS and the raw
  results files; a Pass-57 `EXACTNESS.md` also sits at the workspace root.
- **Notable ground-truth changes**: sidecar v4 -> v6 default (the `engram.v4.klsb` path now holds v6 records,
  v4 kept as `.v4bak`); Pass-62 `exp_rn`/`--fmad=false` semantics supersede Pass-61 anchors (recaptures pending);
  `857b837` is a rustfmt rewrite, not a deletion; KLSB chunk default 64 -> 256; auto expert cache defaults to 0
  with a packed tier.
- **Port status**: `llama.cpp` has an independent v2-only KLSB runtime, v4 encoders, Engram/PLE and a MoE cache
  with direct I/O; everything else in this ledger is NOT-PORTED as of HEAD.

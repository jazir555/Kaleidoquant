# Port Status — q12h Patch Series → llama.cpp (Kaleidoscope)

Recorded 2026-12-22. Authoritative patch record: `q12h/patches/` (0001–0015, preserved intact).
This document tracks what has landed in the llama.cpp fork, what remains to be ported, and the
constraints every remaining port must respect.

Related (same day): `TTFT_ANALYSIS.md` — exact-path bottleneck map + optimization plan;
`ttft_profile.ps1` — TTFT measurement harness. Notable finding there: the CUDA exact path
silently falls through to lossy kernels when an exact op fails (exactness hazard, §3 B6).

## Reference tree

- **Base:** `3808295 dec8-cuda-restore+buildable` (Dec-8 tree). All port work continues on top of it.
- **Repo:** workspace root `Kaleidoquant` (remote `github.com/jazir555/Kaleidoquant`); `llama.cpp/` is a plain subdirectory (no nested repo; `llama.cpp/docs/upstream-git-backup` is tracked regular files, not a gitlink).
- **Port commits (in history):**
  | Commit | Content |
  |---|---|
  | `f8a978c` | 0015 sampling (build-verified) |
  | `db291f9` | 0007 Vulkan Q12H (+110/−1) |
  | `9f560c2` | 0008 Vulkan packed sm/nibble loads |
  | `bc69a00` | 0009 Vulkan half + 0010 Vulkan half + 0011 |
  | `13d35db` | 0014 CPU half (GGML_TYPE_Q12KV) |
- **Working tree:** clean for `llama.cpp/` (5,314 files tracked). Uncommitted WIP elsewhere (`RustingStrata/src/klsb.rs`, `todolist.md`) belongs to the RustingStrata agent — do not stage.

## Patch-by-patch status

| Patch | Subject | Status | Evidence / notes |
|---|---|---|---|
| 0001 | vulkan two-device all-reduce (split-mode tensor) | **REMAINS — deferred** | Vulkan-only, ~19 KB. No Vulkan SDK on this machine (`GGML_VULKAN=OFF`) → cannot compile-verify. Only meaningful on a 2-GPU Vulkan box. |
| 0002 | all-reduce without CPU stop relay | **REMAINS — deferred** | Same as 0001. |
| 0003 | all-reduce ordered by host counters | **REMAINS — deferred** | Same as 0001. |
| 0004 | GGML_META_PROFILE=2 CPU-share timing | **REMAINS — blocked** | Base tree has **no** `GGML_META_PROFILE` infrastructure at all; cannot be ported standalone. Requires porting the whole profiling substrate first (not currently justified). |
| 0005 | coopmat1 flash attention on Intel Xe | **REMAINS — deferred** | Vulkan-only; no SDK here and no Intel Xe GPU on this machine. |
| 0006 | GGML_TYPE_Q12H core (12.875 bpw) | **DONE (in base)** | Landed via the earlier b13098-era port that the Dec-8 base carries. Verified: `ggml.h` Q12H enum; `ggml-quants.c` 22 q12h refs; `ggml-common.h` `block_q12h`. |
| 0007 | vulkan Q12H dequant shader, get_rows, fused mat-vec | **PORTED** `db291f9` | 5 `case GGML_TYPE_Q12H:` after each `TQ2_0` case, 6 pipeline registrations, `block_q12h` in `types.glsl`, `DATA_A_Q12H` in `dequant_funcs.glsl`, new `dequant_q12h.comp`, `"q12h"` in `vulkan-shaders-gen.cpp`, test-backend-ops entries. **Not compile-verified** (no Vulkan SDK). |
| 0008 | vulkan q12h mat-vec packed sm/nibble loads | **PORTED** `9f560c2` | `q12h_except`, `block_q12h_packed16/packed32`, `A_PACKED16/32` bindings, `A_TYPE_PACKED16/32` defines. **Not compile-verified.** |
| 0009 | q12h v2 per-block shift-offset mode | **DONE — both halves** | CPU half was already in base (verified: shift-mode code in `ggml-quants.c` / `ggml-common.h`; ENGRAM_DESIGN.md records the earlier 0006+0009 CPU port). Vulkan half ported in `bc69a00`: `q12h_is_shift`, shift branches in `q12h_dequant1`/`dequantize`/`dequantize4`, `get_dm` → `2^(base-134)` in `dequant_funcs.glsl` + `dequant_q12h.comp`. **Not compile-verified.** |
| 0010 | fix dequant dispatch workgroup count | **PORTED (Vulkan half)** `bc69a00`; **CPU half CLOSED — superseded** | Vulkan: `#define BLOCKS_PER_WG 32` loop + `{256*32}` dispatch (fixes the 311M-element dispatch assert). CPU half intentionally **not** ported: base's AVX2 fused kernel + BF16-scratch fallback is bit-exact to `ggml_vec_dot_bf16` and supersedes it. |
| 0011 | vulkan force f32 accumulation for q12h dequant | **PORTED** `bc69a00` | Forced `GGML_PREC_F32` accumulation, adapted to Dec-8's `mmp_type_a`/`mmp_type_b` refactor. **Not compile-verified.** |
| 0012 | vulkan per-device mul_mat_vec column limit | **REMAINS — blocked on conflict** | Dec-8 base already has its own system: `ggml_vk_mul_mat_vec_max_cols(device)` (7 refs; returns 4 for coopmat2 else 8; used at ~:8729/~:18907). Carson's `mmv_max_cols` would create two competing per-device mechanisms. **0014's numcols hoist references `ctx->device->mmv_max_cols` and inherits this conflict.** Decision required: unify into one mechanism before either ports. |
| 0013 | Q11B lossless bitplane type | **DONE (in base)** | Verified: `ggml.h` Q11B=45; `ggml-quants.c` 16 q11b refs. Note: Q11B is format-complete but **infeasible for this model** (33% of `ffn_gate_exps` rows overflow the 8-escape pool — ENGRAM_DESIGN.md); Q12H remains the exact tier-3 format. |
| 0014 | q12kv flash-attn + numcols hoist (198 KB, largest) | **CPU half PORTED** `13d35db`; **consumer half REMAINS** | CPU half: `GGML_TYPE_Q12KV=46`/`COUNT=47`, `block_q12kv` (52 B, `QK_Q12KV 32`), RELOM-horizon quantize/dequant refs, `quantize_q12kv`, 4×double-acc `ggml_vec_dot_q12kv_f32`, type traits (`vec_dot_type=GGML_TYPE_F32`), `ops.cpp` dispatch (7 switches), `arg.cpp` `kv_cache_types` (`-ctk/-ctv q12kv` live). **Remains:** Vulkan/CUDA consumer half (q12kv flash-attn consumers + numcols hoist — the latter blocked by 0012). Also: **q12kv has no CUDA kernel at all** — a CUDA kernel would be net-new work, not a port. Build-verified (full CPU build exit 0). |
| 0015 | sampling: speculative grammar over active candidates only | **PORTED** `f8a978c` | Grammar rejection runs only over non-zero top_k/top_p candidates (`active_k` + `allowed[]` in `common/sampling.cpp`; ~40 vs 248,320 vocab). **The only patch that is build-verified on CUDA-affecting code** (full build exit 0, `llama-cli.exe` relinked). |

## What remains to be ported (actionable list, in dependency order)

1. **0012 (Vulkan mul_mat_vec column limit)** — blocked on the design decision to unify with base's `ggml_vk_mul_mat_vec_max_cols`. Must be resolved before 0014's numcols hoist.
2. **0014 consumer half** — q12kv flash-attn consumers (Vulkan) + numcols hoist (blocked by #1). A **CUDA** q12kv kernel does not exist anywhere and would be net-new.
3. **0001–0003 (Vulkan two-device all-reduce)** — only valuable on a 2-GPU Vulkan deployment; unverifiable on this machine.
4. **0005 (coopmat1 Intel Xe FA)** — only valuable on Intel Xe; unverifiable here.
5. **0004 (GGML_META_PROFILE=2)** — only if the profiling substrate is ported first.
6. **Master-spec (todolist.md) features not yet in the llama.cpp tree:** Pass 14/15 canonical exactness items (mirrored `exp_rn` silu, canonical routed-order combine), entropy-coded packed tier PKT2, speculation lanes, predictive scheduler. **Caveat:** several of these are RustingStrata engine features (the other agent's scope) — confirm per-item which side owns it before porting.
7. **v4 sidecar runtime support (new work, outside the Carson series)** — `ggml_engram_init_klsb` (engram.c:551) and `klsb_cuda::init_from_env` (klsb-cuda.cuh:154, silent disable) accept sidecar version **2** only; the current producer default is v4 (q==0-aware compact records ~278 B/block vs v2 332.4 B/block, 4 B vs 8 B index). Headers verified on disk 2026-12-22: `engram.klsb`=ver1 (rejected), `engram.v2.klsb`=ver2, 70.4 GB (**what llama.cpp runs today**), `engram.v4.klsb`=ver4, 63.3 GB (rejected). v4 record decode in engram.c + quants.c + klsb-cuda.cuh is net-new implementation; `ttft_profile.ps1` pre-flight rejects v1/v4 with guidance. Details: TTFT_ANALYSIS.md §2.

All deferred/blocked patches remain preserved in `q12h/patches/` — nothing is lost by deferral.

## Porting constraints & lessons (apply to every remaining port)

- **`git apply` is unusable for this series.** Carson's base blobs are absent from both repos (`git cat-file -t` fails on his pre-images), so `--3way` is impossible, and ~600 lines of positional drift break plain apply. **All ports are manual anchor-based edits.**
- **0014 and 0015 are UTF-16 LE** — git cannot parse them. UTF-8 copies live at `C:\Users\mmeadow\AppData\Local\Temp\kilo\patch-utf8\{0014,0015}.patch`.
- **Enum shift:** patches assume Carson's base (`Q12H=43/Q11B=44`); the Dec-8 base has `F8_E4M3=43`, so the real values are **Q12H=44, Q11B=45, Q12KV=46, COUNT=47**. Any future type insertion must use these.
- **No Vulkan SDK, no `glslangValidator`, no GNU `patch`, no ccache** on this machine; `GGML_VULKAN=OFF`. Vulkan shader/`.cpp` edits **cannot be compile-verified locally** — mark them "unverified" until run on an SDK machine.
- **Use the `edit` tool for source insertions.** A PowerShell `List.Insert` script once corrupted `ggml-vulkan.cpp` (appended 6 lines at EOF, reversed); recovered via `git checkout HEAD -- <file>`.
- **Verification protocol:** CPU-affecting ports → CPU-only build (`Temp\kilo\build-cpu-llama.ps1`, ~2m42s fresh) + smoke run. Vulkan ports → static review only here.
- **The temp build mirror can drift.** `C:\Users\mmeadow\AppData\Local\Temp\kilo\llama-q12b` lost `common.cpp` and held a stale `ggml-vulkan.cpp` vs. the workspace during this session. **Re-verify mirror-vs-workspace before trusting any build from it.** The workspace is the source of truth (git-clean).

## Build environment snapshot (2026-12-22)

- **CPU-only build: working.** `build-cpu\` (Ninja, `GGML_CUDA=OFF`, `LLAMA_BUILD_SERVER=ON` — required, the `llama-cli` target is gated behind it in this fork — `LLAMA_BUILD_UI=OFF`): **162 s fresh**, seconds incremental. Script: `Temp\kilo\build-cpu-llama.ps1`.
- **CUDA build (`build\`): stale** — 316 commands pending (150 nvcc) because `ggml.h`/`ggml-common.h` changed after the last build. Full rebuild needs a coordinated window: the RustingStrata agent's runs spike this box (observed 17 GB RAM / 11.6 GB VRAM), and 32 GB RAM cannot host a ~15 GB nvcc build concurrently.
- **Hardware:** RTX 4070 SUPER 12 GB (`CMAKE_CUDA_ARCHITECTURES=89`), i7-12700K-class, 32 GB DDR4, ~210 GB disk free.
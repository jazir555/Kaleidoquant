# A1 Audit — Carson q12h patch series vs the live llama.cpp fork

Auditor: A1 (read-only audit). Date: 2026-12-23.
Workspace: `C:\Users\mmeadow\Documents\Kaleidoscope quant` (baseline `6545e81`).
Live tree audited: `llama.cpp/` (working tree clean; 5,314 files tracked per PORT_STATUS.md:23).
Inputs: `q12h/patches/0001..0015-*.patch`, `q12h/SPEC.md`, `q12h/README.md`, `PORT_STATUS.md`.

Method: for every patch I extracted the added symbols (function names, `#define`s, enum values,
shader files, comments) from the patch, then searched the live `llama.cpp/` tree for them with
ripgrep/grep and read the matching code. No source file was modified; no build was run.

Encoding note: `0013`, `0014` and `0015` in `q12h/patches/` are UTF-16LE (first bytes `FF FE`).
UTF-8 copies of `0014` and `0015` exist at
`C:\Users\mmeadow\AppData\Local\Temp\kilo\patch-utf8\`; there is no UTF-8 copy of `0013` there
(it was read with `Select-String -Encoding utf8` / PowerShell Unicode decoding).

The live tree is a much newer upstream base than the Carson patches were written against
(`q12h/README.md:183` says the patches are against llama.cpp `6050b467c`). Several patches are
therefore *superseded* rather than literally present: the feature exists in a newer in-tree form
while Carson's exact code does not. Where that happens I say so explicitly and cite the in-tree
implementation.

---

## 1. Patch-by-patch status

State legend: **PORTED** = full (the code the patch introduced is present, possibly via a newer
superseding implementation), **PARTLY** = some components present, some absent, **MISSING** =
no equivalent found, **BLOCKED** = cannot proceed without a decision/conflict resolution,
**DEFERRED** = environment-dependent (Vulkan SDK / Intel Xe / multi-GPU Vulkan box).

| # | Title | State | Evidence (live `llama.cpp/`) | Remaining work | Deps | Effort | Verification |
|---|---|---|---|---|---|---|---|
| 0001 | vulkan: two-device all-reduce for split-mode tensor | **PARTLY** (all-reduce superseded; profile timing absent) | All-reduce feature exists in a newer design: `ggml/src/ggml-vulkan/ggml-vulkan-comm.cpp:450` (`ggml_backend_vk_comm_init`), `:510` (`ggml_backend_vk_comm_allreduce_tensor`), wired from `ggml/src/ggml-backend-meta.cpp:2052-2064` and `:2697-2716`. Carson's exact symbols (`vk_sync_ticket`, `ggml_vk_synchronize_submit/wait`, `ggml_vk_comm_context`, `GGML_VK_DISABLE_COMM`) are absent. `GGML_META_PROFILE` is absent everywhere. | Only the `GGML_META_PROFILE=1` timing instrumentation from this patch remains; it shares work with 0004. The comm path is `#if !defined(_WIN32)` (`ggml-vulkan-comm.cpp:3`, `ggml-vulkan.cpp:18567-18577`), so the Windows box in this workspace falls back to generic all-reduce. | 0004 (same profiling substrate) | S (profile only); M–L if the exact Carson comm is ever wanted on Windows | Static review + CPU build for the profile code; all-reduce needs a 2-GPU Vulkan box |
| 0002 | vulkan: two-device all-reduce without a CPU stop relay | **PORTED** (superseded) | Base implements exactly this without a CPU stop relay via host bridge / SYNC_FD: `ggml-vulkan-comm.cpp:34-39` (`host_bridge` / `sync_fd`), `:142-190` (submit + host semaphore notify/wait), `:293-430` (SFD export/import). Carson's `GGML_VK_COMM_SYNC` / `GGML_VK_COMM_RELAY` env switches are absent (no grep hits). | None functionally; only if the base path is found to regress on the target 2-GPU box would the Carson ring-slot design need porting. | 0001 | 0 (superseded) | 2-GPU Vulkan box; static review only here |
| 0003 | vulkan: two-device all-reduce ordered by host counters | **PORTED** (superseded) | Ordering is handled by round counters + semaphores in base: `ggml-vulkan-comm.cpp:60-78` (`round`, `submitted`, `imported` atomics), `:234-262` (bridge thread), `:361-396` (SFD exchange thread). `ggml_vk_buffer_from_host_ptr` exists (`ggml-vulkan-buffers.cpp:1064`, decl `ggml-vulkan-common.h:70`) but without Carson's `cached` parameter. | None functionally; the `cached` import variant is absent (base imports host pointers without it). | 0001 | 0 (superseded) | 2-GPU Vulkan box; static review only here |
| 0004 | ggml-backend: GGML_META_PROFILE=2, time the CPU's share | **MISSING** | No `GGML_META_PROFILE` anywhere in `llama.cpp/` (grep: no files). `ggml/src/ggml-backend-meta.cpp` has no profile/timing code (`prof_`, `ggml_time_us` absent). | Re-create the profile substrate: `GGML_META_PROFILE` env read + `profile==1` graph/all-reduce timers (from 0001) and the `profile==2` CPU-share breakdown in `ggml-backend-meta.cpp`. | 0001 (profile=1 part) | S–M (one file, ~100 lines) | CPU build + run with `GGML_META_PROFILE=2` and compare printed timings; no GPU needed |
| 0005 | vulkan: coopmat1 flash attention on Intel Xe with native 8x16x16 tile | **MISSING** (Vulkan-only) | `vk_fa_pipeline_state` has no `mat_m` field (`ggml-vulkan-types.h` around :822-826 has only `coopmat1_fa_support`); `coopmat_support_8x16x16_f16acc/f32acc` absent (grep no hits); `flash_attn_cm1.comp:27-28` still hardcodes `const uint32_t MatBr = 16; const uint32_t MatBc = 16;` | Add `mat_m` to `vk_fa_pipeline_state` (+ `operator<`), 8x16x16 caps detection in `ggml-vulkan.cpp` device init, plumbing into `get_fa_tuning_params_coopmat1` (`ggml-vulkan.cpp:1361`), and the shader changes in `vulkan-shaders/flash_attn_cm1.comp`. | none | M–L (shader + device caps + tuning) | Static review; needs Vulkan SDK + Intel Xe GPU for runtime |
| 0006 | ggml: GGML_TYPE_Q12H — lossless 12.875-bit storage | **PORTED** | Enum `ggml/include/ggml.h:263` (`GGML_TYPE_Q12H = 44`), ftype `:323`; `block_q12h` + static_assert `ggml/src/ggml-common.h:213-222`; ref quant/dequant `ggml-quants.c:89,167`; `quantize_q12h` `:2474`; CPU traits `ggml-cpu/ggml-cpu.c:244-249`; 9 case sites `ggml-cpu/ops.cpp:679,1139,1274,5018,5351,5599,6309`; type table `ggml.c:705-708`; gguf-py `constants.py` (3 refs); `llama.h` ftype; `llama-model-loader.cpp` (2 refs); `llama-quant.cpp:523-525`; `tools/quantize/quantize.cpp:39`-adjacent; test-backend-ops `:12537,12568`. Note: enum is 44, not the patch's 43 (documented shift, PORT_STATUS.md:61). | None | — | Already build-verified CPU per PORT_STATUS |
| 0007 | vulkan: Q12H dequant shader, get_rows, fused mat-vec | **PORTED** (not compile-verified) | 6 pipeline registrations present: `ggml-vulkan.cpp:3608` (dmmv f32), `:3639` (dmmv f16), `:3716` (dmmv_id), `:3785` (dequant), `:3817` (get_rows), `:3849` (get_rows_f32); 5 case sites `:6610,6677,6767,17801,17941`; shader `vulkan-shaders/dequant_q12h.comp` exists; `DATA_A_Q12H` `dequant_funcs.glsl:567`; `block_q12h` `types.glsl:938`; `q12h` in `vulkan-shaders-gen.cpp` (1 ref). | None; only re-verify when a Vulkan SDK machine is available. | 0006 | 0 | Static review; Vulkan SDK build + `test-backend-ops` on GPU |
| 0008 | vulkan: q12h mat-vec reads sm and nibbles packed | **PORTED** (not compile-verified) | `q12h_except` `dequant_funcs.glsl:572`; `data_a_packed16/32` loads `:616-637`; `struct block_q12h_packed16/32` and `A_TYPE_PACKED16/32` `types.glsl:950-973`; bindings `dequant_q12h.comp:8-9`. | None | 0007 | 0 | Static review; Vulkan SDK build |
| 0009 | q12h v2: per-block shift-offset mode | **PORTED** (both halves) | CPU: `Q12H_MODE_SHIFT` `ggml-common.h:213`; `q12h_shift_scale` `ggml-quants.c:82,174`; shift branches `ggml-quants.c:116,145-147`; AVX2 `ggml-cpu/quants.c:244,348,383`. Vulkan: `q12h_is_shift` `dequant_funcs.glsl:592`; shift branches `:601,620,638,667`; `get_dm` `:665-671` (`(lut[1]-7) << 23` == 2^(base-134)). | None | 0006/0007 | 0 | Static review; CPU build already covers CPU half |
| 0010 | q12h: fix dequant dispatch workgroup count, widen the vec-dot accumulation | **PORTED** (Vulkan); CPU half **superseded by design** | Vulkan: `BLOCKS_PER_WG 32` + loop `dequant_q12h.comp:21-31` and dispatch `{256 * 32, 1, 1}` `ggml-vulkan.cpp:3785`. CPU: base AVX2 fused kernel accumulates bit-identically to `ggml_vec_dot_bf16` (`ggml-cpu/quants.c:206-313`, comment `:204-211`), so the patch's double-accumulation fix is moot (decision recorded in PORT_STATUS.md:38). | None; the CPU-half decision is documented. | 0007 | 0 | Static review; Vulkan SDK for dispatch fix |
| 0011 | vulkan: force f32 accumulation for q12h dequant | **PORTED** (not compile-verified) | `ggml-vulkan.cpp:7642` `const ggml_prec acc_prec = (src0->type == GGML_TYPE_Q12H) ? GGML_PREC_F32 : ggml_prec_get_acc(dst);` then `:7643` pipeline map lookup. | None | 0007 | 0 | Static review; Vulkan SDK |
| 0012 | vulkan: choose the mul_mat_vec column limit per device | **BLOCKED** (mechanism conflict) | Base has its own per-device mechanism: `ggml_vk_mul_mat_vec_max_cols()` `ggml-vulkan.cpp:1751-1752` (4 on coopmat2, else 8), used at `:8729` and `:18907`; global bound still `mul_mat_vec_max_cols = 8` `ggml-vulkan-types.h:396` (pipeline arrays `:888-892`). Carson's `mmv_max_cols` device field is absent. | Decide one mechanism: either extend the base function/array bound to 32 for non-coopmat2 devices (Intel), or import Carson's per-device field. Then update pipeline array sizing and the `NUM_COLS` dispatch limit. | 0014 (numcols hoist references the limit) | S–M (unify + raise bound) | Static review; Vulkan SDK + Intel Arc for the actual NUM_COLS win |
| 0013 | q11b: lossless bitplane type | **PARTLY** | CPU core PORTED: enum `ggml.h:264` (Q11B=45), ftype `:324`; `block_q11b` `ggml-common.h:224-237`; quant/dequant `ggml-quants.c:199-280`; `quantize_q11b` `:2486-2495`; CPU traits `ggml-cpu/ggml-cpu.c:250-255`; ops `ggml-cpu/ops.cpp:680,1140,1275,5019,5352,5600,6310`; `ggml.c:710-716,1494,8376`; `llama-quant.cpp:3176`; gguf-py/llama.h/quantize.cpp entries. MISSING: Vulkan half (`dequant_q11b.comp` absent from `vulkan-shaders/`; no `Q11B` anywhere under `ggml-vulkan/`), the RPC DCT-overlap hunk (`next_is_rpc` absent in `ggml-backend.cpp`), and `test-backend-ops` entries (only Q12H appear, `:12537,12568`). | Vulkan: new `dequant_q11b.comp`, `types.glsl` struct + `DATA_A_Q11B`, `vulkan-shaders-gen.cpp` entry, pipeline registrations in `ggml-vulkan.cpp`, get_rows/cpy/set_rows wiring. Plus `ggml-backend.cpp` DCT hunk and test entries. | 0006-style Vulkan patterns (0007/0008) | L (Vulkan consumers) + S (RPC hunk) | CPU half is already build-verified; Vulkan needs SDK; RPC hunk is statically reviewable and needs a 2-device RPC run |
| 0014 | q12kv flash-attn and numcols hoist | **PARTLY** | CPU half PORTED: enum `ggml.h:265` (Q12KV=46); `block_q12kv` `ggml-common.h:239-248`; ref quant/dequant `ggml-quants.c:307-402`; `quantize_q12kv` `:2498`; CPU traits with `vec_dot_type = GGML_TYPE_F32` `ggml-cpu/ggml-cpu.c:256-261`; `ggml_vec_dot_q12kv_f32` (double accumulation) `ggml-cpu/quants.c:444-464`; 7 ops case sites `ggml-cpu/ops.cpp:681,1141,1276,5020,5353,5601,6311`; `-ctk/-ctv q12kv` `common/arg.cpp:292`. MISSING (consumer half): `dequant_q12kv.comp` absent; no `Q12KV` in any `ggml-vulkan/` shader or `ggml-vulkan.cpp`; `fa_types.glsl`/`flash_attn*.comp` untouched; `mul_mat_vec.comp` hoist absent (`dequantize4` still inside the `for j < NUM_COLS` loop, `:47,77,96`, `get_dm` at `:80`). | Vulkan: `dequant_q12kv.comp`, `ggml_type_ids.glsl`, `types.glsl`, `fa_types.glsl`, `flash_attn.comp`, `flash_attn_decode_phase_1/2.comp`, `flash_attn_dequant.glsl`, `copy_to_quant.comp`, pipeline registrations, set_rows/cpy/dequant-transpose; then the `mul_mat_vec.comp` hoist. No CUDA kernel exists for q12kv in the patch either (net-new, not a port). | 0012 (for the NUM_COLS limit part); nothing for the hoist itself | L (largest remaining item, 198 KB patch) | CPU half already build-verified (`13d35db`); Vulkan needs SDK; hoist is statically reviewable and benchmarkable only on GPU |
| 0015 | sampling: speculative grammar over active candidates only | **PORTED** | Identical code live: `common/sampling.cpp:768-796` (`active_k`, `cand`, `allowed`, `p_raw`) matches the patch hunk 1:1. | None | — | 0 | Already build-verified (`f8a978c`) |

Counts: **PORTED 9** (0002, 0003, 0006, 0007, 0008, 0009, 0010, 0011, 0015),
**PARTLY 3** (0001, 0013, 0014), **MISSING 2** (0004, 0005), **BLOCKED 1** (0012),
**DEFERRED 0** (0005 is MISSING *and* environment-deferred; 0001-0003 would be deferred only
if the base implementation is ever dropped).

---

## 2. Master-spec triage (`todolist.md`)

The todolist is the RustingStrata master spec (v3.1) plus a long log of execution passes. Its
own status banner says Phase 1 is **CLOSED / SUPERSEDED** (`todolist.md:12`), and Pass 16 §J
(`:684-687`) records which Phase 1 boxes remain open as diagnostics. RS = `RustingStrata/src`.
All of these are RustingStrata-port work, not fork-port work; the fork's role is only to provide
the ggml kernels that RS calls.

| Item | RS-implemented? | Owner |
|---|---|---|
| Phase 1 Item 1 — tensor residency/ownership byte ledger | No formal report; diagnostics scattered (open per `todolist.md:687`) | RS-port |
| Phase 1 Item 2 — immutable `H_ref` golden manifest | Partly: token manifest in `RustingStrata/docs/H_REF_MANIFEST.md`; logits/expert/hidden/KV hashes not captured (`:686`) | RS-port |
| Phase 1 Item 3 — hardware/alignment benchmarks | Partly: ad-hoc benchmarks across Passes 1-2/5; no consolidated report (`:687`) | RS-port |
| Phase 1 Item 4 — full-context memory report (3 categories) | No: RAM sampler in Pass 5 only; no capacity-vs-populated report (`:687`) | RS-port |
| Phase 1 Item 5 — ngram-mod confound + Q4→exact agreement | Yes for the confound (closed Pass 9/16, `:40`); optional agreement sample open | RS-port |
| Phase 1 Item 6 — exact format byte audit | Partly: sizes in `RustingStrata/docs/EXACTNESS.md`; no per-file byte ledger produced (`:687`) | RS-port |
| Phase 2 — explicit 3-tier RAM expert cache | Yes: `RS/src/expert_cache.rs` (132 KB, slab/pool machinery), `RS/src/main.rs:89-111` (`klsb_cache_mb` sizing) | RS-port |
| Phase 3 — unbuffered async SSD I/O (`NO_BUFFERING|OVERLAPPED`) | Partly: `O_DIRECT`/`OVERLAPPED` read modes in `RS/src/weights.rs:732-923`; no IOCP found | RS-port |
| Phase 4 — independently aligned packed expert slabs | Partly/Yes: page-aligned packed pools `RS/src/klsb/packed.rs:2` (+ `:480` alignment guard), slab machinery in `expert_cache.rs` | RS-port |
| Phase 5 — offline oracle critical-path simulation (economic gate) | No: `oracle` in RS is the exact CPU reference (`RS/src/cpu_tree.rs:5`, `RS/src/model.rs:2`), not a simulator | RS-port |
| Phase 6 — live predictive deadline-aware scheduler | Partly: prefetch exists in `backend.rs`, `cpu_moe.rs`, `cpu_worker.rs`, `deepseek/*`; deadline logic only as cleanup waits (`RS/src/weights.rs:1584`) | RS-port |
| Phase 7 — adaptive multi-token speculative batch verification | Yes: `RS/src/solospec.rs` (153 KB), `RS/src/spec_tree.rs` (164 KB), tree verification in `RS/src/cpu_tree.rs` | RS-port |
| Phase 8 — Q8 refinement + error-bounded routing certification | Partly: refinement search in `RS/src/calibrate.rs:148,483`; no certification code (grep `certif` = no hits) | RS-port |
| Pending diagnostics (`todolist.md:185-190`): busy-split instrumentation, token-26 ULP check, cross-path kernel parity test, 3rd determinism run | Not done | RS-port |

Consequence for the fork port: none of these items should be scheduled as llama.cpp fork-port
work. The fork port only owes RS the kernels/formats (Q12H, Q11B, Q12KV, Vulkan FA/all-reduce)
that RS consumes.

---

## 3. Recoverable extras (`llama.cpp/docs/upstream-git-backup/`)

- It is a real, partial git directory (`HEAD -> refs/heads/main` = `7b9a6d7ec0d29416186e768d3e8c3800f7f06821`,
  author Pascal, parent `99cb2135…`). The pack `objects/pack/pack-74177b4b…pack` (41 MB)
  contains a **complete tree of that upstream commit**: `git --git-dir=<backup> ls-tree -r 7b9a6d7`
  lists 5,013 files. The parent commit is missing, so history is not recoverable, but the full
  snapshot is (`log` fails with `Could not read 99cb2135…`).
- Content check: no q12h/q11b/q12kv files in that tree (searched dequant shaders and `q12*`;
  only unrelated `fattn-tile-instance-…-q128` matches). It is a clean upstream reference/merge
  base, not a source of Carson work.
- Nothing else in `docs/upstream-git-backup/` beyond that repo (`hooks/`, `info/`, `logs/`,
  `objects/`, `refs/`, `config`, `index`).
- Patch-side recoverable copy: `Temp\kilo\patch-utf8\{0014,0015}.patch` are decoded UTF-8 copies
  of the UTF-16 originals; `0013` has no UTF-8 copy (decode with `Get-Content -Encoding Unicode`).

---

## 4. Caveats / audit notes

- Vulkan items (0001-0003, 0005, 0007-0012, 0013 Vulkan, 0014 consumer) can only be statically
  reviewed here: no Vulkan SDK, `GGML_VULKAN=OFF`, and no Intel Xe / 2-GPU Vulkan box
  (PORT_STATUS.md:62).
- The PORT_STATUS table is stale for 0001-0003: it lists them as "REMAINS", but the live tree now
  has a newer in-tree all-reduce (`ggml-vulkan-comm.cpp`) that covers the feature on Linux.
- Enum values in the live tree are shifted vs. the patches (Q12H=44, Q11B=45, Q12KV=46,
  `ggml.h:263-265`); any re-port must use the live values.
- `PARITY_LEDGER.md` (untracked, workspace root) was not read or touched, per instructions.

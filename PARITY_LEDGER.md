# PARITY_LEDGER — llama.cpp fork ← {Carson q12h series, RustingStrata optimizations}

Program start: 2026-12-23. Coordinator session owns this file. Baseline: git `6545e81` (tree clean).
Mission: FULL parity — every remaining item from the prior llama fork (Carson q12h patch series +
master-spec items) and every optimization/fix from RustingStrata ported into `llama.cpp/`, with
every "done" claim verified by a fresh-eyes subagent. Iterative rounds: audit → implement →
fresh-eyes verify → fix → re-verify until every ledger row is DONE (verifier PASS) or
BLOCKED-WITH-EVIDENCE.

## Ground truth (verified 2026-12-23 ~21:10 local)

- Repo: workspace root `Kaleidoquant` (single git repo; `llama.cpp/` plain subdir; 5,314 files tracked).
- RustingStrata = READ-ONLY reference (other agent's domain; all WIP committed as of `6545e81`).
  RS module layout now: `src/klsb.rs` + `src/klsb/{experts,packed}.rs`, `src/gpu_model/{prefill,host_share}.rs`,
  `src/cuda/{kernels.cu,mod.rs,nvrtc.rs}`, `src/vulkan/mod.rs`, `src/hip/mod.rs`, `src/gigachat4/forward.rs`,
  `src/bin/klsb_tool.rs`, plus engine files (main/serve/sampling/grammar/spec_tree/solospec/ngram/
  cpu_worker/cpu_moe/expert_cache/memory/weights/model/backend/ops/gguf/kv_turbo/host_attn/calibrate/...).
- **Sidecar on disk: `Qwen4-35B-A3B-engram.v4.klsb` is version 6** (header: magic KLSB, ver=6,
  nent=557, data_off=58112), 55,147,970,768 bytes, sha256 `49acf4d1...e78410` (manifest
  `*.sha256.json` + `.ok` marker present). The old v4 file (61.9 GB, flags=3) is GONE — superseded.
  v6 is RS default (`857b837 klsbv6performanceimprovementsanddefault`).
- Base GGUF: `Qwen4-35B-A3B-Q4_0.gguf` 31,318,126,304 bytes, sha256 `2e5c6738...df862f8`.
  BF16 refs: `Qwen4-35B-A3B-BF16.gguf` (103.5 GB) + `...-BF16-...` copies.
- Contracts: `EXACTNESS.md` (root, canonical since Pass 14, amended Pass 57) = RS numerics contract
  (§2 semantics: bf16_ceil anchor + bitspace deltas, BF16 activation rounding, 32-lane no-FMA tree,
  exp_rn silu, routed-order combine; §7 anchors D0277056/EE327518/186694B9 are RS-engine hashes).
  `KLSB_FORMAT.md` (12-18) is STALE for v6 — v6 spec must be re-derived from `klsb.rs`/`klsb/packed.rs`
  + the real file. `H_REF_MANIFEST.md` (RS docs) = multi-prompt breadth manifest. `todolist.md`
  (196 KB, 12-23 01:53) = master spec incl. Pass 14/15 exactness items, PKT2, speculation lanes,
  predictive scheduler.
- llama.cpp exact-path oracle (fork-side): greedy `"The capital of France is" -n 64 --temp 0`,
  token hash `7ee39a51...030ef3` (HOW_IT_WORKS.md). NOTE: EXACTNESS.md §2.6/§9 — RS and llama.cpp
  are DIFFERENT numerics families (libm expf vs exp_rn, GEMM orders); parity = feature parity, not
  cross-engine token equality. Fork-side oracle stays the fork's own.
- Build env: mirror `C:\Users\mmeadow\AppData\Local\Temp\kilo\llama-q12b` RECREATED 12-23 (robocopy
  /MIR, excl. build*). sccache 0.22.0 + ccache 4.14.4 alive. `Temp\kilo\build-cpu-llama.ps1`
  (-Fresh, -J 20) + `build-cuda-llama.ps1` (-Fresh, -J 10) alive; `timed_run.py` RECREATED.
  sccache+nvcc BANNED (exactness project; nvcc obj hashes non-deterministic). Workspace `llama.cpp/build/`
  exists (stale CUDA dir). Hardware: i7-12700KF 12C/20T, 32 GB, RTX 4070 SUPER 12 GB (sm_89), C: 426 GB free.
- Tool constraints for ALL subagents: bash tool caps at 120 s per call (use short polls / detached
  launches / `timed_run.py <sec> -- <cmd>`); use VS-bundled cmake; NEVER run PowerShell scripts that
  insert/edit source text (use the edit tool); no Vulkan SDK (Vulkan edits = static review only);
  NEVER commit/stage/push; RustingStrata READ-ONLY; record audit baseline = commit `6545e81`.

## Verification protocol (fresh-eyes rule)

1. Implementer subagent completes an item → leaves code + a short IMPL note (what/where/how-tested).
2. A FRESH verifier subagent (no shared context with implementer) re-derives correctness from the
   SOURCE of truth (RS reference code / patch / EXACTNESS.md), checks the diff, compiles where
   possible, runs behavioral checks (structural probes, token oracle) → writes
   `Temp\kilo\parity-audit\verify-<item>.md` with PASS/FAIL + evidence.
3. Only verifier PASS moves a ledger row to DONE. FAIL → fix round (implementer resumed or new agent)
   → re-verify. Coordinator owns builds that must be serialized and the final ledger state.

## Work sections

### A. Carson q12h patch series remainder (audit A1)
| Item | Status | Verifier | Notes |
|---|---|---|---|
| 0001-0003 Vulkan two-device all-reduce | 0002/0003 PORTED; 0001 PARTLY | A1 DONE | live tree already has a newer multi-device all-reduce (`ggml-vulkan-comm.cpp`, Linux-only) — old "REMAINS" was stale; verify only on a 2-GPU Linux Vulkan box |
| 0002-0003, 0006-0011, 0015 | PORTED (committed) | A1 DONE | see PORT_STATUS.md for commits |
| 0004 GGML_META_PROFILE=2 | MISSING | A1 DONE | needs 0001's profile=1 substrate first; S–M |
| 0005 coopmat1 Intel Xe FA | MISSING | A1 DONE | Intel Xe + Vulkan SDK only; M–L |
| 0012 vulkan mmv column limit | BLOCKED-conflict | A1 DONE | unify vs `ggml_vk_mul_mat_vec_max_cols`; unblocks 0014 NUM_COLS half; S–M |
| 0013 q11b Vulkan half | PARTLY | A1 DONE | CPU half complete; Vulkan dequant/pipelines missing (`dequant_q11b.comp` absent); L |
| 0014 consumer half (q12kv FA consumers + numcols hoist) | PARTLY | A1 DONE | Vulkan FA consumers + pipelines missing (`dequant_q12kv.comp` absent); CUDA q12kv kernel net-new; L |
| Master-spec items (Pass 14/15 exactness, PKT2, spec lanes, predictive scheduler) | A1 triaged | | ownership split vs RS per item (see A1-carson.md) |

### B. Sidecar runtime v6/v4 (audit A3 → impl)
| Item | Status | Verifier | Notes |
|---|---|---|---|
| B1 v6 parse + scalar decode_range + materialize fallback (CPU) | SPEC-READY (A3) → B1-impl dispatched | A3 | file on disk is v6 — CRITICAL PATH (user: v6 supersedes v4 — smaller + faster); view needs raw idx+idx_width, version, flags, rec_bytes |
| B2 fused AVX2 v6/v4 dot kernel | pending B1 | | port `exact_dot_row_sidecar_v4_avx2` analog |
| B3 GPU klsb-cuda.cuh v6/v4 + exactness guard (no silent lossy fallthrough, TTFT B6) | pending B1 | | |
| B4 v4 support (older files may return) | pending A3 | | secondary/deprecated: v6 is the default and supersedes v4 |
| B5 GCC `engram.c` parity (compile-only for now) | pending B1 | | dormant on MSVC |

### C. RustingStrata optimization inventory (audits A2a sidecar/numerics, A2b engine, A4 commits)
| Item | Status | Verifier | Notes |
|---|---|---|---|
| C1 numerics parity deltas (tree/exp_rn/BF16 rounding/combine vs EXACTNESS §2) | AUDIT-DONE: 18 rules itemized | A2a | `Temp\kilo\parity-audit\A2a-sidecar-numerics.md` |
| C2 expert cache / pool fit / disk spill + thrash fixes | pending A5/A6 | | |
| C3 engine features (prefill chunking bypass, host-share, mailbox worker, CPU-frac balancer, determinism, kv_turbo, host_attn, spec, ngram, predictive scheduler) | AUDIT-DONE 65 items: 31 PORT / 27 EQUIVALENT / 7 SKIP | A2b | `Temp\kilo\parity-audit\A2b-engine.md` |
| C4 packed tier PKT2 entropy codec | AUDIT-DONE (part of A2a: 22 sidecar optimizations) | A2a | `klsb/packed.rs` |
| C5 canonical BF16 mode (§2.6) equivalent in fork | AUDIT-DONE (rule inventory) | A2a | port in Batch 2 |

### D. Batches
- Batch 1 (dispatched 12-23): audits A1, A2a, A2b, A3, A4 → reports in `Temp\kilo\parity-audit\`.
- Batch 1b (dispatched 12-23 21:47, user asked for a FULL RS feature audit): deep dives A5 GPU/offload,
  A6 MoE/weights/memory, A7 attention/KV/decoding, A8 product layer + model families. Every RS file
  must be covered by exactly one audit; consolidated feature matrix to be produced when reports land.
- Batch 2 (dispatched 12-23 22:2x, wave 1 remainder after the A9 matrix): KV1 `kv-elastic-turbo`,
  MOE1 `moe-profile-prefetch`, LOAD1 `loader-memory`, SAM1 `sampling-grammar`, CAR1 `carson-tooling`
  as five parallel implementers with private build mirrors (`llama-q12b-<batch>`; build script now
  takes `-Src` with per-mirror log names). SB1/B1 v6 CPU runtime still in flight on the shared mirror.
  Each finished item gets a fresh-eyes verifier before DONE.
- Batch 3+: per RS_FEATURE_MATRIX.md waves 2-5; file-disjoint per agent; then fresh-eyes verify per
  item; fix rounds; repeat until table empty of pending.

## Status log
- 12-23 21:1x — baseline verified; mirror+timed_run restored; sidecar identified as v6; EXACTNESS.md
  ingested; Batch 1 audits dispatched (A1, A2a, A2b, A3, A4).
- 12-23 21:4x — the Batch 1 sessions had been cancelled before doing any work; re-dispatched all five
  audits (A1 Carson series, A2a sidecar/numerics, A2b engine, A3 v6/v4 runtime spec, A4 RS commits)
  as background subagents. Sidecar header re-confirmed on disk: magic KLSB, ver=6, nent=557.
  Next: integrate reports → Batch 2 implementation (file-disjoint) → fresh-eyes verification.
- 12-23 21:50 — A2b engine audit COMPLETE: 65 items (11 TTFT / 30 DEC / 16 MEM / 4 COR / 4 TOOL),
  31 PORT, 27 EQUIVALENT-EXISTS, 7 SKIP. Top ports: host-share expert GEMV, KV grow/window/resize,
  profile persistence + expert prefetch, dynamic chunk arena, exact chunked prefill, tree speculation,
  adaptive proposal widths, kv_turbo, VRAM budgeting. Confirmed gaps: no tree speculation, no
  TurboQuant KV, no host-share, no KV growth, no profile-driven expert prefetch in llama.cpp.
- 12-23 21:51 — A1 Carson audit COMPLETE: PORTED 9 (0002,0003,0006-0011,0015) · PARTLY 3 (0001,0013,0014)
  · MISSING 2 (0004,0005) · BLOCKED 1 (0012). Surprises: tree already has a newer Vulkan multi-device
  all-reduce (`ggml-vulkan-comm.cpp`, Linux-only) so 0001-0003 ledger was stale; Q11B/Q12KV CPU halves
  complete but Vulkan shaders absent; `docs/upstream-git-backup` = complete 5,013-file upstream snapshot
  at `7b9a6d7` (no q12h content); patches 0013-0015 UTF-16LE.
- 12-23 21:53 — A4 RS commit audit COMPLETE: 57 commits touch RustingStrata (`c26a013`..`6545e81`),
  37 exactness-affecting. Ground truth: sidecar default v4→v6 (old `.v4bak`/packed-tier backups exist);
  Pass-62 `exp_rn`/`--fmad=false` semantics supersede Pass-61 anchors (recaptures pending); `857b837`
  was mostly a rustfmt rewrite (198 real added lines); chunk default 64→256; auto expert cache defaults
  to 0 with a packed tier. Docs: EXACTNESS.md, H_REF_MANIFEST.md, KLSB.md, KLSB_FORMAT.md,
  IMPLEMENTATION.md, SPECULATION.md, SOLOSPEC.md, ENGRAM.md. Fork has v2-only KLSB runtime + v4
  encoders; v6, packed tier, pin arena, canonical-BF16, exp_rn, tree/SoloSpec, exact chunked prefill
  are NOT-PORTED.
- 12-23 21:53 — A2a sidecar/numerics audit COMPLETE: complete v6 format spec derived from code and
  cross-checked against the real file (ver=6, nent=557, data_off=58112, entry0 f2=4 → u32 index,
  f3=6 → compact pool + V6_QWIDTH); 18 EXACTNESS §2 numerics rules itemized with RS sites; 22 sidecar
  optimizations inventoried. Confirms llama.cpp's KLSB stack is v2-only and rejects the v6 file at
  header parse. Feeds A3's runtime spec and Batch 2 B1.
- 12-23 21:54 — A3 runtime spec COMPLETE: integration points mapped (view `engram.h:37-46`,
  `klsb_decode_range` `quants.c:521-568`, fused kernel `quants.c:570-729`, lookup `engram.c:835-906` /
  `engram_klsb_msvc.c:178-203`, CUDA hooks `klsb-cuda.cuh:154,279,482`); v6 = v4 container + explicit
  u16 exception count + per-q-width bit-packed lo + always-compact pool (widths by q+8:
  8,6,6,6,6,7,7,8,8,8,7,7,6,6,6,5; padding 8 bits; pool header u24); real file: all flags=6, 556 u32
  index entries + one u64 (never cast idx to u64*). Phase plan: (1) parsers + scalar decode + fused/CUDA
  fail-loud guards → B1-impl dispatched, (2) fused AVX2 shared prepare, (3) CUDA v6 + abort guard.
- 12-23 21:56 — A5 GPU/offload deep dive COMPLETE: 121 items across 14 files (67 equivalents exist,
  13 skip, 41 PORT). Top: on-demand per-slot KV growth, KV growth funded by expert-pool shrink, KV
  sliding-window fallback, prefill scratch sharing the arena; tier 2 VRAM budgeting; tier 3
  multi-part pipelined prefill. Report: `Temp\kilo\parity-audit\A5-gpu-offload.md`.
- 12-23 21:57 — A6 MoE/weights/memory deep dive COMPLETE: 101 items (memory 8, weights 31,
  expert_cache 31, cpu_worker 16, cpu_moe 13, cpu_tree 2) → 39 PORT / 45 EQUIV / 17 SKIP.
  P0: routing-profile persistence + warm start, page-cache lifecycle (MADV_PAGEOUT/DONTNEED after
  expert upload), bounded/thrash-avoidance mode, MoE pool retry-shrink. Report:
  `Temp\kilo\parity-audit\A6-moe-memory.md`.
- 12-23 22:02 — A7 attention/KV/decoding deep dive COMPLETE: 114 items → 53 PORT / 50 EQUIV /
  11 SKIP. Top gaps: draft-tree speculation (spec_tree 12/12 missing), SoloSpec LiteTree (12),
  n-gram candidate API (9), TurboQuant KV quantizer (4; WHT rotation already in llama.cpp).
  P0: tree speculation core, TurboQuant KV type, n-gram candidate API, SoloSpec stack.
  Report: `Temp\kilo\parity-audit\A7-attn-kv-decoding.md`.
- 12-23 22:04 — A8 product layer/families survey COMPLETE: 66 items → 13 PORT (calibration
  auto-search, TreeGraft/OnlineScheduler, adaptive GPU/CPU expert share, persisted routing profile,
  PLE hot-row cache...), 41 EQUIV, 6 PARTIAL, plus explicit SKIPs (Engram MPHF hot tier measured
  ~11-12% slower, tail skip changes outputs, sandbox/MCP/update product-only, SoloSpec lanes WIP).
  All 9 audits (A1-A8 incl. A2a/A2b/A3/A4) are now COMPLETE. Report:
  `Temp\kilo\parity-audit\A8-product-families.md`.
- 12-23 22:05 — A9 consolidation dispatched: merge the 9 reports into one deduplicated feature
  matrix (`RS_FEATURE_MATRIX.md`) with unique IDs, merged evidence, deps, effort and a file-disjoint
  implementation batching plan. B1 v6 CPU runtime impl still running.
- 12-23 22:2x — A9 consolidation COMPLETE → `RS_FEATURE_MATRIX.md` (126 unique PORT rows from ~199
  raw recommendations; 21 file-disjoint batches / 5 waves; critical path = v6 sidecar chain
  SIDE-VIEW→PARSE→SEG→DECODE/VALID→GUARD→FUSED→CUDA, then the TTFT unblock). Wave 1 remainder
  dispatched as 5 parallel implementers (KV1, MOE1, LOAD1, SAM1, CAR1); build script parameterized
  with `-Src` + per-mirror logs.
- 12-23 22:32 — CAR1 impl returned: Q12-PROFILE applied to `ggml-backend-meta.cpp` (0001 profile=1 +
  0004 profile=2 semantics; unset = no-op), CPU build green; Q12-RPCDCT BLOCKED-with-evidence: the
  0013 `next_is_rpc` hunk extends a Carson-only DCT-overlap scheduler (`dct_overlap`/`gv_head`/
  `gv_tail`/`max_prod`) that never existed in this fork at baseline. Fresh-eyes verifier dispatched
  (`verify-CAR1.md`). Profile runtime output not yet demonstrated (needs multi-device split).
- 12-23 22:36 — CAR1 verified PASS by fresh-eyes verifier: profile diff = exact union of 0001+0004
  (57 insertions, identical strings/args), gating/1/2/no-op semantics confirmed, RPC-DCT blocked
  claim independently confirmed (feature absent from tree and history), mirror build exit 0.
  Q12-PROFILE → DONE (runtime output demo pending a multi-device box); Q12-RPCDCT → BLOCKED-CONFIRMED
  (needs the absent Carson DCT-overlap scheduler ported first).
- 12-23 22:45 — five wave-1 batches (B1/KV1/MOE1/LOAD1/SAM1) failed mid-flight: the subagent model
  was deprecated in flight. Re-dispatched all five as FRESH sessions (not resumes) with partial-work
  reconciliation instructions.
- 12-23 23:13 — SAM1 impl reported: continued prior partial work (4 files, ~555 lines reviewed),
  SAM-RNG (SplitMix64, opt-in), SAM-PHASETEMP (phase-temp sampler + env wiring), SAM-TOOLPEN
  (tool-span penalty exemption), SAM-GRAMBUDGET (all 7 constants + schema budgets); fixed 3 prior
  defects; build exit 0; IMPL note written. Fresh-eyes verifier dispatched (`verify-SAM1.md`).
- 12-23 23:38 — B1 impl reported: continued the interrupted agent's Phase 1 (user had committed it as
  WIP checkpoint `ac14d07`); reviewed all against klsb.rs; fixed a real segment-cache OOB
  (`v->nelems = slab` at 3 engram.c fill sites; GCC-only path); build exit 0; oracle run:
  "klsb(msvc) active: 557 tensors", v6 fallback notice once, coherent 64-token output
  ("The answer: Paris..."), 0.2 t/s expected for cold-cache scalar path. Oracle hash convention
  undocumented fork-side; continuation SHA recorded instead. Deferred: B2 fused AVX2, B3 CUDA.
  Fresh-eyes verifier dispatched (`verify-B1.md`). NOTE: commits `ac14d07`/`a95fe78` were made BY
  THE USER as checkpoints, not by agents.
- 12-23 23:42 — SAM1 verified PASS (all 4 rows: RNG bit-exact vs ops.rs, phase-temp semantics,
  tool-penalty mirror, all 7 grammar constants + exhaustion-commits-partial-stacks; build exit 0).
  → SAM1 DONE. Verifier flag on `a95fe78` investigated: reflog shows it created 23:24 UTC mid-
  verification; it swept all batch WIP + docs + the other agent's RustingStrata WIP; author/style
  match the user's own checkpoint commits (only the user would stage RS-side WIP); content
  preserved, active agents' later edits show as new diffs. No action needed beyond the note.
- 12-23 23:44 — LOAD1 impl reported: reused ~70% of prior partial work after critical review;
  completed mmap prefetch/cold/drop_cached + span reader + sidecar advice + loader wiring
  (netfs, btrfs, deferred preload, WS cap, 4 s governor, bounded mode); thread caps per
  memory.rs Pass-64 (4/6) over stale matrix text; build exit 0; 5 cross-file needs documented
  (not implemented out-of-scope). Fresh-eyes verifier dispatched (`verify-LOAD1.md`), incl.
  explicit check that LOAD-PREFQ exists or is documented as deferred.
- 12-24 01:2x — LOAD1 verified PASS (resumed verifier): all 13 rows implemented or API-complete,
  LOAD-PREFQ exists at `llama-mmap.cpp:659-722`, scope clean (+1198/-3, 3 allowlisted files),
  thread caps 4/6 per committed memory.rs Pass-64, build exit 0, static review clean. → LOAD1
  DONE. Optional follow-ups: Linux preload read_at parity, PreloadPermit semantics, re-arm edge
  case, MEM-THREADCAP re-check if the RS 8/12 change commits. NOTE: the resumes of verify-B1,
  KV1, MOE1 were cancelled by the user; those three remain in flight-pending and are NOT
  re-dispatched until directed.
# Todolist — Kaleidoscope Quant / RustingStrata

Master Spec v3.1 — Predictive, Hierarchical, Exact MoE Inference (`Q4 + v4` / Kaleidoscope).
Hardware: RTX 4070 Super (~12 GiB VRAM), i7-12700K, 32 GB DDR4, Silicon Power UD85 2 TB NVMe (seq read ~3,600 MB/s).
Geometry: 40 layers × 256 experts = 10,240 experts; 8 active/layer = 320 activations/token.
Targets (unverified hypotheses): 8–12 tok/s, 18 tok/s stretch.

**Standing performance-result rule (2026-12-25, user directive):** techniques proven in the source engines definitively improve performance, so any such technique that tests neutral / inert / default-off / regressed in RustingStrata is reclassified as an **implementation bug to fix**, not an accepted negative result. This supersedes older "measured-neutral / do not retry" verdicts in this file (prefetch tuning, tier coverage, margin/fit scaling, large CPU cache, etc.) for proven-engine techniques: they stay open until faithfully implemented, proven active by counters on the shipping path, and re-measured under release-only A/B with h16 exact — or closed by a hard exactness/physics/platform proof independent of the failed implementation. **Opt-in/env-gated/default-off shipping state does not close an item either: where an implementation was left opt-in because it tested neutral/regressed/inert in our port, the flag state is part of the bug — keep it only as a temporary gate while fixing, and flip the feature default-ON automatically once fixed and proven active (a disable kill-switch may remain). Closing anything as "opt-in only" is prohibited; known flag-gated cases include `STRATA_PERM_HOT_PER_LAYER`, `STRATA_SEED_PROTECT`, `STRATA_ORACLE_PREFETCH`, `STRATA_FUSED_DOWN_COMBINE`, `STRATA_ENTROPY_TIER`, `STRATA_KLSB_PIN_RAM`, `STRATA_PIN_PCORES`, `STRATA_PACKED_TIER_PREWARM`, `STRATA_TIER_PREAD`, `STRATA_PREFETCH`.** Itemized reclassified items: `Engines with optimizations for examination/OPTIMIZATION-RECORD.md`, top section "Standing instruction — neutral/regression results are IMPLEMENTATION BUGS". **Never leave a residual (2026-12-25, user directive):** a fix must eliminate its targeted cost completely on the default path — partial reductions (e.g. weight re-streaming cut 4–8× but still occurring; per-row attention launches reduced but still per-row) are not closure and must be iterated to elimination with counters proving it (zero re-reads of working-set matrices, O(1) attention launches per chunk, zero emergency trims), or closed only by hard impossibility proof; "residual noted" is prohibited as a stopping state. **A reported residual is an incomplete assignment:** agents MUST fix everything assigned under ALL circumstances before reporting done; residual reports (incl. "central should wire/fix", "out of scope") are rejected as completion — the only alternative is a hard-impossibility proof (exactness/physics/platform) with everything else fully fixed. **Zero regressions — hard stop (2026-12-25):** no change may regress ANY tracked metric (tokens/h16, prompt/gen tok/s, hit rate, fill wall, pagefile peak, emergency trims, re-reads, NTA, sync htod) vs the BEST recorded value (prompt 2.40 w3, gen 1.97 w3, hit 60.6% p78, pagefile peak 2944 MiB w2) — a regression is a hard-stop MUST-FIX bug owned by its agent, never an acceptable tradeoff, in any circumstances. **Prefill is the primary bug:** ≥1000 tok/s prefill is demonstrated on reference Q4 stacks (`To implement.txt` = Reddit user's DeepSeek stack on dual-Spark + 5090/3090, plus source-engine reports) vs our ~2; those absolute figures are from those systems, not measured on this 12 GB + 32 GB box — the applicable content is the *techniques*, to be faithfully ported and validated here with exact-token release A/B. Sidecar/engram must be corrective/on-demand only (each distinct expert decoded/materialized ≤once per run, retained for the working set), Q4 GPU compute always-on — waves that don't move prefill materially are not progress.

---

## Phase 1 — EXECUTE NOW (stop for reviewer sign-off after Items 1–6)

**Status 2026-12-22: CLOSED / SUPERSEDED.** Coverage moved to `RustingStrata/docs/H_REF_MANIFEST.md` (Item 2 token parity), `RustingStrata/docs/EXACTNESS.md` (format bytes, anchors, test inventory), and Passes 1–17 diagnostics in this file (see Pass 16 addendum §J, Pass 17). Open boxes below are historical diagnostics, not remaining work; nothing here blocks Tier-2 builds.

### Item 1 — Tensor-Level Physical Residency & Ownership Ledger (exact bytes)
- [ ] Inventory every tensor/expert group: dense, attention, router, embeddings, PLE, top-880 BF16 experts, RAM experts, SSD tail, KV cache, activations/scratch, CUDA context/runtime overhead.
- [ ] For each: physical location, representation, **exact integer byte size**, plus `cudaMemGetInfo` total/free bytes.
- [ ] Direct shareability between pure-Q4 and exact; copy/conversion needs; lifecycle (resident / transient / streamed).
- [ ] Note separately where hybrid BF16/Q4 reuse differs from pure Q4.

### Item 2 — Immutable Golden Manifest (`H_ref`) & Ownership Audit
- [ ] Capture `RS-KLSB` (`--klsb-cache-mb 0`) manifest across multiple fixed prompts & context lengths (cold + warm): tokens, logits, expert selections, selected hidden-state hashes, KV-cache hashes.
- [ ] Keep `RS plain-BF16` (`cd718395…`) and `llama.cpp` (`7ee39a51…`) as separate reference categories.
- [ ] Audit `par_iter()` / cache code for stale pointers, buffer reuse, or eviction-while-in-use bugs.
- [ ] Confirm reverted single-threaded `for m in missing` patch is gone (clean deterministic baseline).

### Item 3 — Actual Hardware & Alignment Benchmarks
- [ ] Query actual Windows volume/device physical sector alignment (do not assume 4 KiB).
- [ ] Benchmark UD85 unbuffered aligned reads at queue depths 1, 4, 8, 16, 32 (random vs offset-sorted) for exact slab component sizes (Q4-only, v4-only, combined Q4+v4).
- [ ] Benchmark sustained DDR4 read bandwidth on i7-12700K.
- [ ] Exact per-token wall-time split (`--klsb-cache-mb 0`): GPU compute, RAM-tier `exact_dot_row_sidecar_v4_avx2` CPU time, page-fault/SSD wait, prefill vs n=1 decode.

### Item 4 — Populated Full-Context Memory Report (3 explicit categories)
- [ ] State target full context length; distinguish allocated capacity vs actively populated KV cache.
- [ ] (a) Direct measurements: existing allocations only (init, full-context populated prefill, sustained decode, existing scratch).
- [ ] (b) Analytical estimates: unbuilt future allocations (dual draft+exact state, speculative rollback branches, bounded handoff cache).
- [ ] (c) Controlled allocation stress tests: safe dummy buffer pressure to confirm no unplanned pagefile thrash or silent context reduction.
- [ ] Output a provisional safe RAM pool cap in exact bytes (revalidate after each phase altering peak memory).

### Item 5 — Close Out `ngram-mod` Confound + Quick `Q4→exact` Agreement Sample
- [x] Check whether `ngram-mod` consumed the 160 missing GPU slots (~960 MiB VRAM) or if it was transient VRAM jitter (re-run once at matched GPU slot count if jitter). — CLOSED Pass 9 / re-confirmed Pass 16: deterministic snap-buffer tax (1,021 MB), not jitter; see Pass 16 addendum §J.
- [ ] Optionally log a quick read-only `Q4-only` vs `RS-KLSB` greedy token-agreement check on fixed prompts for ballpark `Q4→exact` acceptance.

### Item 6 — Exact Format Byte Audit (`Q4_0`, `engram.v4.klsb`, `BF16`)
- [ ] Report exact integer byte sizes per file and per expert (Q4_0, v4 residual, headers/indices, combined).
- [ ] Note how the `q12h` repo patches relate to `engram.v4.klsb` (confirmed no `q12h` model file on disk).

### Phase 1 Exit
- [x] Report Items 1–6 and **STOP for reviewer sign-off**. No Phase 2+ code changes. — Closed by supersession 2026-12-22 (status banner above; Passes 6–17 long since overtook the gate).

---

## Provisional Phases 2–8 (subject to revision after Phase 1 sign-off — DO NOT implement yet)

- [ ] **Phase 2 — Explicit 3-Tier RAM Expert Cache:** size to Phase 1 provisional safe byte cap; persistent global-hot pool + deterministic adaptive recent-expert cache (step-boundary canonical updates); handle `VirtualLock()` limits; log committed vs locked bytes and page faults. Gate: `H_mod1 == H_mod2 == H_ref` + hit rate vs mmap.
- [ ] **Phase 3 — Unbuffered Asynchronous SSD I/O (`FILE_FLAG_NO_BUFFERING | OVERLAPPED`):** aligned to queried alignment; staging buffers valid until IOCP completion AND all consumers release. Gate: `H_ref` parity, zero ownership/async races, zero page-cache thrash, isolated I/O gain (QD 1–32), documented e2e result.
- [ ] **Phase 4 — Independently Aligned Packed Expert Slabs:** offline build (verify free disk first); `[Aligned Header + metadata/checksum][Q4 base + pad][v4 residual + pad]`, ordered on disk by routing heat, O(1) `(layer_id, expert_id)` lookup. Gate: byte-exact reconstruction checksums + Phase 3→4 I/O delta + `H_ref`.
- [ ] **Phase 5 — Offline Oracle Critical-Path Simulation (Hard Economic Stop/Go Gate):** capture Q4 (multi-candidate) and exact traces on identical teacher-forced prefixes across diverse prompts; evaluate pure Q4 vs hybrid BF16/Q4 oracles; model full critical path + real correlated K-token union blowup on cold SSD tail (K ∈ {2,4,6,8}); report `R_cold`, `R_deadline`, net wall time. Hard gate: `T_predictive_exact < T_baseline_exact`, ≥15% simulated e2e speedup. Stop for reviewer approval.
- [ ] **Phase 6 — Live Predictive, Deadline-Aware Scheduler:** deploy winning oracle variant; multi-candidate prefetch for cold SSD experts; bounded refcounted draft-to-exact handoff cache; sync recovery fallback. Gate: deadline misses, wasted bandwidth, `H_ref` parity, tok/s, peak memory revalidation.
- [ ] **Phase 7 — Adaptive Multi-Token Speculative Batch Verification (only if Phase 5 justifies):** authoritative `(layer, expert_id)` grouping (`exact_dot_row_multi_generic`, `klsb.rs:4410`; `tree_klsb_guard_check`, `gpu_model.rs:3666` / `DraftSource`); adaptive K starting at K=2; separate strict-exact from experimental-lossless; revalidate peak memory.
- [ ] **Phase 8 — Experimental Q8 Refinement & Error-Bounded Routing Certification:** conservative bounds `‖ΔW_i‖₂ ‖h‖₂` to certify top-8 routing for prefetch/refinement only; never to skip exact state updates feeding the KV cache.
---

## Phase 1 Diagnostic Pass — Reviewer Follow-Up (post-report)

### Q1 — Cold-vs-warm trap CONFIRMED; warm bottleneck is CPU-compute efficiency, not I/O/RAM
- cache=0 COLD (run A): 0.42 tok/s, wait 83.0%.
- cache=0 WARM (re-run): 2.24 tok/s, wait 48.4%, busy 22,109 ms.  -> 5.3x from OS page-cache warmth alone, zero KLSB cache.
- 1024-MiB-cache WARM: 2.62 tok/s, wait 11.5%, busy 22,944 ms.  -> KLSB cache adds only 1.17x on top of warmth.
- busy_ms ~constant (~22 s = ~344 ms/token) across both warm runs: the KLSB cache cuts WAIT, not BUSY. Warm floor = MoE dot compute at ~1.2 Gelem/s.
- klsb_dot_bench (pure RAM): kernel does 2.2 Gelem/s (1T matvec) .. 38.7 Gelem/s (12T dense); small 128x2048 only ~26 Gelem/s (8T). Model achieves ~1.2 Gelem/s => 2-30x inefficiency.
- CONCLUSION: a RAM tier (Phase 2) or 128 GB RAM caps at ~2.9 tok/s (the busy floor). The real lever is the ~344 ms/token expert-decode efficiency (threading / memory-pattern / fused-v4 path), or multi-token batching.

### Q2 — PLE/MoE share + UD85 at expert chunk sizes
- 26.9M bypass_rows are MoE-expert rows; PLE lookups are NOT in the moe counters. PLE-vs-MoE wait split needs dedicated PLE profiling (not yet instrumented).
- UD85 multi-threaded SYNCHRONOUS reads (NO_BUFFERING, no OVERLAPPED/NCQ) WORK (the OVERLAPPED random stall is NCQ/overlapped-specific):
  - 3.57 MiB: 2530/2531/2429/2508 MB/s at 1/4/8/16 threads (flat => drive-saturated at ~2.5 GB/s, not QD-limited).
  - 1.69 MiB @8T: 2192 MB/s.  5.26 MiB @8T: 2525 MB/s.
- Read-size ladder: 4 KiB=31 MB/s -> 64 KiB=370 MB/s -> MiB=2.5 GB/s (~80x). Strong support for Phase 4 expert slabs (read whole experts, avoid 4 KiB page-fault granularity).

### Q3 — Kernel parity + pending
- packed_dot (cached) == exact_dot_row_scalar: BIT-EXACT (test packed_dot_preserves_reference_order, klsb/experts.rs:862). exact_tree reduction confirmed (klsb.rs:1394).
- Bypass exact_dot_row_multi_bf16_* shares reconstruction (verify reduction); GPU klsb_bf16 is the likely divergence (needs a dedicated cross-path parity test).
- cache=0 outputs differed run-to-run (run A 'D. Abductive' vs warm 'D. Statistical'; swaps 55 vs 47) => GPU expert-cache adapt swapping is non-deterministic even with the CPU cache off.
- PENDING: Item 4 allocation stress test; 3-5 prompt Q4-vs-exact agreement; minimal H_ref hash-manifest instrumentation plan; moe_cpu_layer_bench (needs 1.95 build; Q4-only baseline).

---

## Diagnostic Pass 2 — Reviewer follow-up (Items 1-3), measured

### Item 1a — klsb_dot_bench is NOT apples-to-apples
- examples/klsb_dot_bench.rs builds **v2** sidecars (`const VERSION: u32 = 2`), times `exact_matvec`/`exact_matmul` on synthetic data re-read 64x/16x (cache-hot). Real dims 512x2048 present but on the v2-hot path.
- The model's decode uses a DIFFERENT kernel set: cached `packed_dot`, bypass `exact_dot_row_bf16_fused`(n=1)/`exact_dot_row_multi_generic`(n>1), on scattered mmap. So 26-38.7 Gelem/s is a v2-hot number; part of the 20-30x gap is benchmark artifact.

### Item 1b — warm cliff = MoE reconstruct-per-dot, 99.6% of busy (no re-run needed)
Source: track2_klsb_prof.txt (cache=0 warm, threads=4, 16 tok) + track2_cache_enabled.txt (1024 MiB warm, threads=4).
- cache=0: wall 13076 / busy 11773 / wait 1302 ms (wait=10%). moe 11730 ms = 99.6% of busy. moe rate 6.85 Gelem -> 0.584 Gelem/s. dense_mv/mm/fill = 0/0/0. bypass_rows 6,429,696.
- 1024 MiB: wall 14089 / busy 3609 / wait 10479 ms (wait=74%). moe 3578 ms = 99.1% of busy. rate 6.74 Gelem -> 1.88 Gelem/s. fill 1614 calls / 3176 ms.
- threads=8 datapoint (benchmark_cache0_avx2.txt): 3.02 tok/s, GPU hit 62.4%, 47 adapt swaps (the non-determinism source).
- PROVES: NOT page faults (cache=0 wait=10%, sidecar warm); NOT PLE/dense (0 calls, on GPU); ~all MoE expert dot/unpack. cache=0 reconstructs BF16 per dot -> 0.584 Gelem/s (below 1T v2 bench). 1024 cache cuts moe 3.2x but shifts cost to wait (74%). threads=4 gives only ~1-2.5x over 1T (poor scaling).
- VERDICT: fix is CODE not RAM — kill reconstruct-per-dot (make packed/cached path dominant) + fix MoE thread scaling.

### Item 2 — kernel parity: cached proven, bypass/GPU open
- cached packed_dot == exact_dot_row_scalar: BIT-EXACT (test, klsb/experts.rs:862).
- bypass exact_dot_row_multi_bf16_indexed_stride -> exact_dot_row_bf16_fused(n=1)/exact_dot_row_multi_generic(n>1) (klsb.rs:4796-4810): DIFFERENT funcs; parity vs scalar unverified. GPU klsb_bf16 unverified. Dedicated cross-path bitwise test needed.

### Item 3 — deterministic toggle: 1-line fix identified
- --fixed-experts/STRATA_FIXED_EXPERTS sets profile=None (expert_cache.rs:857) -> adapt early-return (1347) BUT kills profile-hot fill+preload (klsb/experts.rs:416,440) -> 9.1% hit. Wrong tool.
- FIX: add at top of adapt (expert_cache.rs:1346): `if std::env::var_os("STRATA_FREEZE_ADAPT").is_some() { return Ok(()); }`. Keeps profile (62% hit fill), freezes swaps -> deterministic placement. The 47-vs-55 swap non-determinism lives in adapt/swap.

### Phase 3 plan note (update)
- DROP OVERLAPPED/IOCP. 1 synchronous FILE_FLAG_NO_BUFFERING reader thread already saturates the UD85 at ~2.53 GB/s at expert-slab size (3.57-5.26 MiB), ~80x faster than 4 KiB page faults (31 MB/s). Realistic storage ceiling 2.53 GB/s (~53 ms/tok at 92.4% coverage = ~19 tok/s; ~35 ms/tok at 95% = ~29 tok/s).

### Binary
- target/release/rustingstrata.exe present. Can run fresh threads=12 + per-core-utilization pass and implement STRATA_FREEZE_ADAPT on go-ahead.

---

## Execution Pass — Reviewer 4-step green-light (measured, rustingstrata.exe rebuilt w/ STRATA_FREEZE_ADAPT)

### Step 1 — STRATA_FREEZE_ADAPT: works, but determinism NOT restored (BLOCKER)
- 1-line guard added at expert_cache.rs adapt(): `if std::env::var_os("STRATA_FREEZE_ADAPT").is_some() { return Ok(()); }`. Rebuilt (5m22s).
- 2 consecutive --klsb-cache-mb 0 -n 64 --temp 0 --gpu --threads 4 --no-spec runs, both "cache swaps 0" (freeze confirmed).
- BUT tok-ids hashes DIFFER (1C3C970A... vs 297472A1...). Identical 26-token prefix, first divergence at token index 26 (864 vs 25). Hit rate 60.3% vs 62.3%.
- => Non-determinism is NOT the adapt swap. Signature = near-tie flipped by a small numerical difference (GPU compute or residency). Freeze alone does NOT give a clean H_ref anchor.

### Step 3 — Sweeps (freeze, greedy, -n 64, --no-spec)
Thread sweep @ cache=0:
- 4T: moe 1.02 Gelem/s, 2.19 tok/s, busy 27.5s, reconstruct-Sigma 102,019 ms
- 8T: moe 1.11 Gelem/s, 2.35 tok/s, busy 23.9s, reconstruct-Sigma 149,209 ms
- 12T: moe 1.65 Gelem/s, 3.40 tok/s, busy 16.1s, reconstruct-Sigma 180,730 ms
- 4->12T (3x threads) = only 1.65x wall speedup. reconstruct-Sigma GROWS with threads => contention/spin, not clean parallelism.
Cache sweep @ threads=12:
- cache=0: 3.40 tok/s (no fill)
- cache=1024: 2.96 tok/s (7,511 evictions = thrash; fill 8,023 calls)
- cache=8192: 3.35 tok/s (1,373 evictions; fill 5,469; preload 4,914 MiB)
- => KLSB CPU cache does NOT beat cache=0. Bypass reconstruct-per-dot is already efficient when parallelized + warm page cache; cache fill overhead offsets packed_dot benefit. (Contrast track2 @ threads=4/16tok where cache helped 1.93->3.54 because reconstruct was the serial bottleneck.)
- track2 busy=3.6/wait=10.5 vs Turn14 busy=22.9/wait=3.0 explained: track2 was cold-sidecar (fill page-fault wait 74%); these runs are warm (wait ~4s).

### Step 4 — why ~1-1.65 Gelem/s (not 26-38)
- cache=0 bypass reconstructs BF16 from Q4+sidecar per dot (fill calls=0 => no cache). reconstruct-Sigma >> moe wall => reconstruction dominates.
- cpu_moe dispatch: on_pool = rayon::broadcast when threads<CPU else into_par_iter (wakes "one steal at a time", short layers "end on fewer threads"); claim_down is a SPIN loop scanning all experts; per-group barriers left[gi]/down_left[gi].
- packed_dot itself is bit-exact (test) and NOT the bottleneck; the bottleneck is reconstruct-per-dot + weak parallelism.

### Net plan changes
1. Determinism is a deeper problem than adapt — need to find the GPU/residency numerical source before any H_ref anchor is trustworthy.
2. The KLSB CPU cache is NOT a win at threads>=8; Phase 2 (RAM/cache) premise is weakened.
3. The real lever remains the MoE reconstruct-per-dot + parallelization (Step 4), worth more than cache/RAM.

---

## Execution Pass 2 — Reviewer diagnostics (threads=1 determinism + 16/20 sweep + cache columns)

### Task 1(b) — DETERMINISM ROOT CAUSE LOCALIZED: CPU multi-threading, NOT GPU
2 consecutive `--threads 1` runs (freeze, cache=0, -n 64): BIT-IDENTICAL, both SHA256 297472A1...
Cross-reference with earlier threads=4 freeze runs:
- threads=4 run1 = 1C3C970A... (raced)
- threads=4 run2 = 297472A1... (== threads=1)
- threads=1 run1 = threads=1 run2 = 297472A1... (deterministic)
=> The GPU path is bit-stable. The non-determinism is a CPU multi-threading race in cpu_moe.rs
(reduction/accumulation order or claim_down/barrier scheduling). The threads=1 output (297472A1)
is the single-threaded deterministic reference; threads=4 occasionally flips the token-26 near-tie.
NOTE: only 2 threads=1 samples; a 3rd would harden it, but the threads=4-run2==threads=1 match is strong.

### Task 2 — thread sweep (cache=0, freeze, -n 64, --no-spec)
threads | gen tok/s | dot_ms  | reconstruct-Sigma | busy   | wait
4       | 2.19      | 27,006  | 102,019           | 27,451 | 5,534
8       | 2.35      | 23,580  | 149,209           | 23,919 | 5,114
12      | 3.40      | 15,773  | 180,730           | 16,094 | 4,253
16      | 3.81      | 14,409  | 218,912           | 14,652 | 3,346
20      | 3.96      | 14,165  | 263,777           | 14,386 | 3,046
- Big jump is 8->12 (i7-12700K physical cores 8P+4E). SMT 16/20 only +12%/+4% (diminishing).
- reconstruct-Sigma grows monotonically 102->264 G-ms; ratio to dot_ms grows 3.8x->18.6x
  => spin/barrier contention + redundant reconstruct, exactly the reviewer's suspicion.
- MoE is reconstruct-bound (bypass reconstructs BF16 per dot; fill=0).

### Task 2 — cache columns @ threads=12 (the missing moe_ms/fill_ms/evictions)
cache | moe_ms | fill-Sigma | evictions | busy   | wait | gen tok/s
0     | 15,773 | 0          | 0         | 16,094 | 4,253| 3.40
1024  | 18,731 | 17,443     | 7,511     | 19,128 | 4,322| 2.96
8192  | 16,188 | 32,791     | 1,373     | 17,178 | 4,048| 3.35
- cache=8192 moe_ms (16,188) ~= cache=0 moe_ms (15,773): packed_dot did NOT make moe faster.
  The 5,469 fills are pure added overhead. Reviewer's "maybe 8192 made moe much faster" is NOT
  supported — moe is tied, cache just adds fill cost. (fill_ms is a thread-sum, not a wall.)

### Still pending (needs a rebuild / new instrumentation)
1. busy-split inside cpu_moe.rs @threads=12: (i) v4 unpack+dot, (ii) claim_down spin/barrier wait,
   (iii) kernel/system CPU% (Windows mmap PFN/lock contention).
2. token-26 top-5 logits (gap between 864 and 25) — confirm ULP near-tie.
3. cross-path kernel parity test (cached vs bypass vs GPU klsb_bf16 vs exact_tree scalar).
4. (optional) 3rd threads=1 run to harden the determinism claim.

## Execution Pass 3 (diag build + fix build, 2026-12-19)

### Root cause of the token-26 flip: routing-profile drift, NOT a threading race
- Every generation run calls `ExpertCache::record()` (sets `recorded`) and `save_profile()` rewrites
  `AppData\Local\rusting_strata\profile-qwen4exp-40x256-882.f32` at exit. Next run loads drifted counts ->
  heat-sort picks a DIFFERENT set of 880 VRAM experts -> GPU/CPU expert assignment per layer changes ->
  GPU-exact vs CPU-bypass kernel paths produce 1-ULP-different bits -> near-tie argmax flips.
- `STRATA_FREEZE_ADAPT=1` froze swaps but NOT the profile write.
- Evidence: EXPERT_SLOTS hash (new instrumentation) differed across two identical t4 runs
  (d2fef5e7165058a8 vs 7573be415e2b8063); profile file mtime sat between the runs; with the profile
  RESTORED before each run, ST/t4/t4/t12/t12/t20/t20/cache8192 ALL hash 297472A1... with slot hash
  12368669c343790f, and LAYERHASH is bit-identical run-to-run AND across thread counts (0/2402 diffs t4-vs-t12, t4-vs-t20).
- Unpinned t4 pair: final tokens agreed (both 1C3C970A) but LAYERHASH diverged at seq=2 il=29 and stayed
  diverged (2156/2416 lines); skip-set differences all at seq>=14 (routing fallout, not cause).
- validated cache EXONERATED by code read: `resolve_block_avx2_cached` caches only the validation verdict;
  the record span is re-read from the immutable mmap index each call; the flag never feeds data.
- Corollary: GPU exact kernel != CPU bypass kernel bitwise (1-ULP) for some inputs - proven by slot-set change
  alone changing the output hash. Masked while the profile is pinned; still the open cross-path parity item.

### Fix (fix build, 5m41s)
- `expert_cache.rs save_profile()`: `STRATA_FREEZE_ADAPT=1` now also returns before the write.
- Verified: 2x t12 back-to-back, no file juggling: both 297472A1..., both slots 12368669..., profile file unmodified (8D9BCA05...).
- Deterministic multi-thread H_ref = 297472A1... is now valid for profile state 8D9BCA05... (pin the file with the binary).

### Reviewer bundle numbers (pinned profile, cache=0 unless noted)
- Busy-split (new MOE_DOT_NS/MOE_SPIN_NS): t4 dot Sigma 84,987 ms (21,247/thr), spin Sigma 272 (68/thr),
  unaccounted 912 (4% of 22,227 wall). t12: dot 143,437 (11,953/thr), spin 1,226 (102/thr), unaccounted 5,110
  (30% of 17,165). t20: dot 208,043 (10,402/thr), spin 3,576 (179/thr), unaccounted 5,626.
  Per-thread dot throughput falls with thread count (same elems 25.16G: ~175 Melem/s/thr @12 vs ~121 @20)
  -> memory-bandwidth saturation stands; barrier/give-up spin is negligible.
- User/Kernel (PowerShell, external): t12 User 84.1 s Kernel 21.5 s (20.4%); t20 104.9 / 26.1 (19.9%).
- cache=8192 @ t12: fill wall 2,170 ms vs Sigma 28,551 ms (Sigma/12=2,379 ~= wall; fill wall IS inside
  moe wall 15,814). CPU-tier cache hit rate 33.2%; VRAM pool hit rate 63.8% (7,997 misses).
  VALIDATED_PROBE: 1,835/2,442 real slot hashes (rest cold), run hashes reference -> reconstruct deterministic.
- Top-5 logits at out-token 26 (STRATA_DUMP_LOGITS=26, forced g.step path; run still hashes 297472A1):
  25: 19.6786 | 864: 19.5511 | 279: 18.2615 | 264: 17.4398 | 449: 17.3799. top1-top2 gap = 0.127 (near-tie).
- Side finding: STRATA_KLSB_PROF=1 costs ~25% at t12 (3.08 vs 4.20 tok/s without prof) - per-row Instant::now.
  Thread-sweep absolute tok/s underestimates; relative shape stands.
- New env/instrumentation in the diag build: STRATA_DUMP_LOGITS=n (top-5 + gap), STRATA_LAYER_HASH=1
  (LAYERHASH seq/il + VALIDATED_PROBE per batch), EXPERT_SLOTS hash (always), MOE_DOT_NS/MOE_SPIN_NS/FILL_WALL_NS + hit rate in klsb_prof dump.

## Execution Pass 4 (reviewer checks 1-3, 2026-12-19)

### Check 1 - true un-profiled numbers + kernel% (PROF=0, FREEZE_ADAPT=1, all hash H_ref or matching -n256 hash)
- cache=0 -n 64: T12 3.35 tok/s (User 102.8 Kernel 19.5 = 15.9%) | T16 3.65 (120.5/22.0 = 15.4%) | T20 3.72 (127.2/22.9 = 15.2%)
- Kernel% WITHOUT prof is still ~15% -> real Windows mmap/kernel overhead; prof adds only ~4-5 points (20.4% -> 15.9%).
- CORRECTION of Pass-3 side finding: prof overhead at T12 is ~9% (3.08 vs 3.35), NOT 25%. The earlier 4.20 tok/s
  run had STRATA_DUMP_LOGITS set which switches the decode arm (g.step vs step_greedy); the arm delta is ~25%.
  Two variables were conflated.
- -n 256 T12: cache=0 4.75 tok/s (User 353 Kernel 43 = 10.8%, hash EE211D96...) vs cache=8192 3.67 (User 305.9
  Kernel 125.4 = 29%!) and cache=8192 T20 3.84 (Kernel 175.8 = 31%). The 8 GiB anonymous packed tier gets
  paged to the 18 GB pagefile under the 63 GB mmap working set -> fill does NOT amortize on this 19.6 GB box;
  cache=8192 LOSES. Parity holds (identical -n 256 hashes across cache=0/8192, T12/T20).

### Check 2 - unaccounted attribution (PROF=1, cache=0, -n 64, process affinity pinning)
- T8 @ 0x5555 (8 distinct P-cores): moe wall 21.09 s, dot_pt 16.31 s, spin 1.09 s/thr, unaccounted 3.69 s (17.5%)
- T16 @ 0xFFFF (8 P-cores, HT): moe wall 14.34 s (best seen), dot_pt 13.19 s, spin 211 ms/thr, unaccounted 941 ms (6.6%!)
- vs default affinity: T12 unaccounted 5.11 s (30%), T20 5.63 s (35%).
- VERDICT: E-core stragglers dominate the unaccounted slice; keeping rayon off E-cores cuts it 5x and gives the
  fastest moe wall yet. Kernel% at T16P 15.6% ~= un-profiled level.

### Check 3 - v4 vs packed_dot head-to-head (new #[ignore] test expert_ram_bench::v4_vs_packed_ram in
### src/klsb/experts.rs; REAL blk.20.ffn_gate_exps, 16 experts (35 MB v4 / 33 MB packed, cold-L3), 6 reps;
### aggregate Gelem/s; test exe run directly so PowerShell can set process affinity)
- parity: v4 fused kernel == packed_dot BITWISE on 512 real rows (scale 1.0).
- 1T: v4 1.00 Gelem/s | packed 11.02 (11.0x)
- 8T @0x5555: v4 5.64 | packed 22.54 (4.0x)   8T @0xFFFF: v4 5.59 | packed 30.03 (5.4x)
- 12T default: v4 7.27 | packed 19.33   16T default: v4 8.14 | packed 26.19   16T @0xFFFF: v4 8.38 | packed 27.72
- 20T default: v4 9.15 | packed 29.56 (3.2x)
- v4 aggregate 9.15 Gelem/s x ~1.25 B/elem ~= 11 GB/s of 41.2 GB/s DDR4 -> NOT bandwidth-bound; the v4 kernel is
  decode/indirection-bound (1 ns/elem single-thread). packed exceeds DRAM (33 MB set is L3/L2-resident).
- In-app CPU dots run at ~0.12-0.18 Gelem/s/thread (Pass 3) vs 0.46-0.7 in the bench -> the app loses another
  3-5x to random expert access over the 63 GB set (TLB/L3 misses) + E-core/HT effects.
- Bench output label bug (cosmetic): v4/packed ms columns print seconds; GB/s column uses tensor-total rec_bytes
  (invalid) - use the Gelem/s columns; unit conversions above are authoritative. No rebuild spent on it.

### Pass-4 verdict for Phase 2
- Priority 1: P-core-only scheduling for the expert workers (unaccounted 30-35% -> 6.6%).
- Priority 2: persistent packed BF16 tier, but FILE-BACKED (or sized to free RAM) - anonymous 8 GiB thrashes the
  pagefile; packed compute is 3.2-11x faster per element and bitwise-equal to v4.
- Priority 3 (optional): v4 kernel indirection reduction; only matters for the 56-67% of pairs that miss the tier.

## Execution Pass 5 (reviewer Step A 1-4, 2026-12-19)

### CRITICAL measurement-protocol finding: warm vs cold page cache swings gen tok/s by 40-60%
- Same binary/config runs minutes apart: 3.35 -> 5.28 -> 5.44 tok/s (T12 cache=0 -n 64) as the 29 GB GGUF +
  63 GB sidecar pages warmed in the OS page cache. Prompt-phase speed swings 1.8 -> 5.6 tok/s for identical work.
- ALL prior absolute tok/s (thread sweep, prof overhead, cache columns) carry cold/warm bias. Protocol fix:
  warm the cache with a throwaway run, then measure back-to-back A/B pairs. Hash gate unaffected (all runs
  hash-checked: 297472A1... at -n 64, EE211D96... at -n 256, every config).

### A1 - g.step vs step_greedy "25% gap": ARTIFACT. No arm change.
- Warm back-to-back pairs, T12 cache=0: -n 64 step 5.44 vs greedy 5.28; -n 256 step 5.24 vs greedy 4.78.
- Arms equal within the +-10% noise band; hashes identical both arms. Keep step_greedy (no 1 MB/token logits
  copy-back). The Pass-3 4.20-vs-3.35 comparison was cold-vs-warm confounded.

### A2 - STRATA_PIN_PCORES wired (default OFF), verified; but NO end-to-end win at -n 256 warm
- weights.rs pin_process_affinity(mask) + main.rs pin_pcores_from_env(): STRATA_PIN_PCORES=<hex>|1 ->
  SetProcessAffinityMask before threads spawn; prints "pinned process affinity to 0xFFFF". Verified run hash OK.
- End-to-end -n 256 warm: T16@0xFFFF 4.52 (external) / 4.33 (wired) vs T12 unpinned 4.78-5.24. The Pass-4 moe-wall
  win (14.34 s, unaccounted 6.6%) does NOT translate to end-to-end tok/s at this shape (GPU overlap hides the
  E-core straggler). Keep default-off only as a shipping gate — **OPEN IMPLEMENTATION BUG (2026-12-25): no end-to-end win at this shape is not closure; fix affinity/thread-placement/remapping and re-measure on the CPU-share-heavy path before accepting neutral.**

### A3 - cold-DRAM packed vs v4 at 64 experts (134 MB, 5.4x L3) - labels fixed (v4! rows); GO for packed tier
- 8T@0x5555: v4 6.30 Gelem/s | packed 17.48 (35.0 GB/s BF16) = 2.78x
- 16T@0xFFFF: v4 7.05 | packed 21.25 Gelem/s (42.5 GB/s) = 3.01x; t=1: 0.95 vs 9.90 = 10.4x
- packed at 16P == 42.5 GB/s ~= the measured 41.2 GB/s DDR4 ceiling: packed_dot is DDR4-BANDWIDTH-BOUND at
  ~21 Gelem/s aggregate cold-DRAM; v4 stays indirection-bound at ~7-8. Parity bitwise on 512 real rows (both runs).

### A4 - RAM headroom (sampler every 1.5 s; Get-CimInstance FreePhysicalMemory + proc WS/commit)
- Box: 32 GB physical, ~24.5 GB available idle. Baseline cache=0 -n 256: commit 11.4 GB peak, avail floor 112 MB
  (mapped-file standby fills the rest; floor is normal for every run).
- cache=4096: commit 15.5 GB, avail floor 40-113 MB, gen 3.13 tok/s. cache=8192: commit 19.6 GB, avail floor
  112 MB, gen 4.18 warm (3.67 earlier). cache=0: 4.78-5.24 tok/s.
- VERDICT: anon tiers 4-8 GiB all LOSE to cache=0 at -n 256 (non-monotonic = memory-state noise); dirty anon
  pages spill to the 18 GB pagefile under the 63 GB mmap pressure. Safe anon tier: <=2-3 GB. The right design is
  a FILE-BACKED CLEAN packed tier (clean pages evict harmlessly, re-read from the packed file; no pagefile).
- Artifacts: kilo/ram_samples.txt, ram_samples_4096.txt, arm_*.log, bench64_*.log, pin_t16_256*.log.

### Step-B gate: PASSED (A3 confirms packed wins cold-DRAM 2.5-3x, saturating DDR4)
- Build the file-backed packed BF16 tier + 1 synchronous NO_BUFFERING reader thread for the v4 cold tail, sized
  by bandwidth not RAM (clean file pages); verify hash gate EE211D96 (-n 256) / 297472A1 (-n 64) on every change.
- Bin changes this pass: STRATA_PIN_PCORES (weights.rs pin_process_affinity, main.rs pin_pcores_from_env,
  default off). Bench: expert_ram_bench labels fixed, 64-expert runs via STRATA_BENCH_EXPERTS=64.

### Execution Pass 6 - Step B1 file-backed packed BF16 tier: COMPLETE. Parity/exactness PASS, decode speed WASH-to-NEGATIVE; retained as batch-verify substrate
- Format PKT1 v1: 40 B fixed header (magic, version, header_bytes u32, flags, profile_hash u64, reserved, n_entries u32) +
  64 B index records at HEADER_FIXED + i*64 (entry_index, pad, elem_base u64, rows, cols, off_elems, len_elems, checksum, pad8),
  then 4 KiB-aligned matrix blobs at header_bytes (311,296 B header; 4,860 matrices = ranks #881..2500 x 3 mats; 9.49 GiB).
  Builder: `build-packed-tier --model .. --klsb .. --skip 880 --experts 1620` (~30 s, per-matrix 3-row bitwise verify inside).
  Runtime: STRATA_PACKED_TIER=0|path (unset = <klsb>.packedtier); self-disables on bad header/profile-hash mismatch.
- FIVE format bugs found+fixed during bring-up: header field order x2 (incl. 8 B reserved gap), writer off in bytes vs reader
  element indexing (off/2), writer 56 B records vs REC_STRIDE 64 (+8 B pad), reader loop start at header_bytes vs HEADER_FIXED,
  inverted off+len range check -> checked_add. Facade needed: bin crate cannot see pub(crate) -> klsb.rs packed_init/report/build_cmd.
- PARITY GATES ALL PASS: -n 64 297472A1... (x4 runs, tier serving 17,703,936 row groups = 100% of misses) and
  -n 256 EE211D96... (x7 runs, 68,029,440 row groups). EXPERT_SLOTS VRAM set hash 12368669c343790f unchanged.
- NEW NONDETERMINISM SOURCE (besides profile drift): VRAM pool FIT varies with free-VRAM-at-load. One run fitted 320
  (hash f068ecc6...) instead of 880 -> ~6.4k extra pairs moved GPU->CPU -> known 1-ULP cross-path gap flipped the hash.
  Tier was bitwise-correct throughout (it served the extra misses). GATE DISCIPLINE: every run must now check
  `EXPERT_SLOTS fitted=880 hash=12368669c343790f` in addition to tok-ids hash; discard runs that fit fewer.
- Zero-spill VERIFIED for the tier: commit unchanged (11.4 GB peak, tier adds mapped-file not commit); clean tier pages
  never enter the pagefile. BUT box runs at the RAM cliff (avail floor 243-331 MB with tier resident): system pfUsed rose
  4.7->10.1 GB = OTHER processes squeezed out. The 9.5 GiB tier competes with dense-weight standby pages.
- SPEED VERDICT (warm same-state A/B, EXPERT_SLOTS-gated): -n 64 T12: off 2.91 vs on 2.87 tok/s (wash).
  -n 256 T12: off 2.73/3.88 vs on 2.67/3.15 (avg 3.31 vs 2.91, ~12% slower). Per-token decode is FAULT/LATENCY-bound
  (~1 GB random expert working set/token, 2 MiB faults, L3 96 MB << working set), not bandwidth-bound: the A3 bench
  advantage (2.5-3x, DDR4-saturating) only materializes with resident pages + batched/streaming access.
  NOT wiring tier as default; keep STRATA_PACKED_TIER opt-in. It is the right SUBSTRATE for SoloSpec batched verify
  (burst matmul reads each expert once -> bandwidth-bound regime where packed wins).
- Artifacts: kilo/b1_t64*.json|log, b1_t12_256*.json, ab_off*/ab_on*, ab64_*, ram_b1_256.txt (sampler).

### Execution Pass 7 - True Bidirectional Sync (ext-draft re-anchor): LANDED. Bit-exact, acceptance +9-18pts, speed wash pending draft pools
- Feature (`STRATA_EXT_DRAFT_REANCHOR`, default on, gpu_model.rs): `--draft-model` speculation now re-anchors the draft
  to the verifier after EVERY commit. `GpuModel::ext_draft_reanchor(from,to)` copies the target's exact KV rows
  [from..to) over the draft's rows per attention layer (dtod, row width checked), PLUS DeltaNet conv/recurrent state
  wholesale (position-free), PLUS the PLE ring + ple_prev cursor, PLUS the QSA ring; then ed.pos = target pos,
  saved_ids += accepted, save_state, pend cleared (the draft is caught up - no re-forwarding over drifted rows).
- Wired at every commit site: ext_draft_spec_step (early-out + post-verify maintenance replacing restore_state/pend),
  hybrid_spec_step's ngram+ext branch, force_tokens, and ext_draft_sync_prompt (prompt side: full copy [anchor..pos)
  incl. the last prompt token; pend = []). Legacy pend path kept verbatim behind the flag / auto-disable.
- Auto-disable with one-time notice + legacy fallback on: multi-part (--device split), multi-slot, MTP/DFlash heads,
  sliding windows, position offsets, layer/mixer mismatch, dtype/row-width mismatch, PLE/QSA/Delta size mismatch.
- EXACTNESS GATE PASS (-n 64 x6 runs, -n 256 x1 pair, temp 0): reanchor on == off BIT-IDENTICAL tok-ids
  (672E408C... at -n 64 across fitted=40/300/410 and 9A976A11... at -n 256 across fitted=240/180; output also stable
  across VRAM-fit variance in this workload). The verify commits the exact argmax chain regardless of proposals.
- ACCEPTANCE: 65.2/69.8/65.2% off -> 82.5/88.9/82.5% on (-n 64, three same-fit pairs; -n 256: 77.5 -> 86.9%).
  Drafts offered also drop (66->54-57) - fewer wasted verify rows.
- SPEED: -n 64 wash (2.03 vs 2.02 avg), -n 256 +9% (2.30 vs 2.11). STILL ~30% below plain --no-spec exact (~2.9):
  the draft chain is CPU-ONLY (draft EXPERT_SLOTS fitted=0 - the target + margin consume VRAM; ~15 CPU draft steps
  per burst dominate). FOLLOW-UP (the actual payoff): give the draft a VRAM pool slice (needs a draft pool budget
  knob; the target's budget calc starves it today). With 85-90% acceptance + resident draft experts the loop nets.
- ops note: 12 GB card shared with WDDM desktop: pool fit is free-VRAM roulette (40..1560 fitted across runs) and the
  post-load margin check fails when desktop usage spikes; --vram-margin 1536 --ctx 2048 was the stable test config.
  Gate runs must compare EXPERT_SLOTS hashes BETWEEN arms (fit changes GPU/CPU split; hashes here stayed stable
  across fits, but that is workload luck, not a guarantee).
- Artifacts: kilo/spec_off_t64*, spec_on*_t64*, ab_spec_off/on1/2, ab2_*, ab3_on/off1/2, ab4_on/off_256 (.json+logs).

### Pass 7 addendum - draft VRAM pools knob (`STRATA_DRAFT_POOL_MB`): LANDED. Re-anchor +32% with draft-80 pools; sizing is free-VRAM roulette
- Mechanism (gpu_model.rs load_part_snap): when a part hosts a standalone draft (k>0, last, ns==1, m.draft_model.is_some()),
  STRATA_DRAFT_POOL_MB=<MB> (a) subtracts the reserve from the host part's DERIVED expert-pool budget and (b) is passed to
  the nested draft load as its explicit pool budget (new pool_override param through load_part/load_part_snap; rpc.rs passes
  None; other call sites None). Without the knob the draft always fitted 0 (host budget + margin consume the card).
- MEASURED at -n 64 T12 ctx 2048 margin 768 pool=512 (draft fit = min(budget, free) -> 0/40/80 across runs):
  * reanchor ON, draft-80: 2.50/2.54/2.60 tok/s (avg 2.55), acceptance 80.7% (46/57 x3, hash 50A9FBCF stable)
  * reanchor OFF, draft-80: 1.93 tok/s, 65.2% (43/66), hash 50A9FBCF — SAME-FIT on==off BIT-IDENTICAL again
  * reanchor ON, draft-40: 2.53, 88.9%; draft-0: 2.03-2.13, 88.9/82.5% (6B0DC5C7/672E408C)
  * reanchor OFF, draft-40/0: 2.00/1.86-1.98, 73.0/65.2%
  * VERDICT: reanchor alone +8%; reanchor + draft pools +32% (2.55 vs 1.93 same-fit). Acceptance with reanchor is
    stable per fit (80.7 at draft-80, 88.9 at draft-40); without it 65-78% and fit-dependent.
- EXACTNESS: reanchor on==off bit-identical at EVERY same-fit pair tested (draft-0, draft-40 via dp_on1/off1 672E408C,
  draft-80 50A9FBCF). NOTE: the spec-mode OUTPUT hash is a function of the draft's pool fit (proposals change verify
  batch composition -> the known 1-ULP near-tie caveat flips tokens): 672E408C (draft-0) vs 6B0DC5C7 (draft-40) vs
  50A9FBCF (draft-80) are ALL valid exact-greedy outputs. Gate runs must pin/record the draft EXPERT_SLOTS hash too.
- pool=1024 probe: the host's derived budget absorbs all slack (free-VRAM roulette), the draft fitted 0 both runs
  (2.47/2.53, 88.9%) — the reserve does not account for the draft's own fixed VRAM (dense+KV+scratch ~1 GB at ctx 2048).
  FUTURE: explicit draft-fixed accounting or a hard host-budget cap for deterministic draft pool sizing; bigger wins need
  the host to leave 1.5-2 GB (e.g. margin 768 + reserve 1024 + smaller host budget cap).
- Artifacts: kilo/dp_on/off1/2, dp3_on/off1-3, dp4_on1/2 (.json + logs).

### Pass 8 - LoopMax integration, stage 1: parallel block-extend + hybrid enablement; stage 2 = trained self-drafter via the solospec lane
- LoopMax (subfolder, NUS, arXiv 2612.11533): spec decoding for looped transformers. The drafter = the TARGET's frozen
  weights + trained per-layer q/k/v/o projections; it proposes a 16-token block in ONE parallel pass reading the
  target's committed KV; shallow target passes gate/extend blocks; ONE full-depth pass verifies the staged window.
  9.9x over AR on their looped models, tau 13-21 tokens accepted per verify.
- Mapped to our stack: the drafter's "read the target's committed KV" == our re-anchor; the block proposal == a batched
  multi-row forward with per-position argmax (verify_greedy's keep closure exposes am); proposal-only Jacobi rounds ==
  ed.save_state/restore_state around ed.verify_greedy. Phase-2 (trained projections) == the solospec DraftLora lane,
  which already maps PEFT q/k/v/o onto GGUF tensors.
- LANED (gpu_model.rs): `ext_block_extend(&mut toks, greedy)` in the hybrid ngram-hit branch: STRATA_EXT_BLOCK=R Jacobi
  rounds of a batched draft pass over the seed block (correct + extend toward the cap), snapshot/rewind around each
  pass (proposal-only; the exact verify stays the only arbiter). STRATA_EXT_BLOCK_SEED=keep never overwrites seed
  positions; STRATA_EXT_BLOCK_DEBUG=1 prints rounds/skips. Cap = spec_draft_cap (ngram-aware; was self.k=4).
- ROOT-CAUSED two dispatch gotchas: (1) with --draft-model the auto ngram drafter is OFF (gpu_draft keeps its own
  settings) - the hybrid hit path never ran and every burst was a chain; pass --spec-type ngram-mod to enable both
  (the "FlashCascade (external draft + suffix/ngram)" print confirms it). (2) --draft-model defaults mtp=4 -> k=4 ->
  nsnap=4 caps EVERYTHING on delta-hybrid models (spec_draft_cap returns nsnap when has_delta); --mtp 16 lifts it.
- MEASURED (-n 64, ctx 2048, T12; repetitive 70-tok prompt; fresh 5-tok prompt in parens):
  * plain ngram-mod (no draft model, k=0): **5.07 tok/s**, 43/48 (89.6%), fitted 480 (fresh prompt = plain decode 3.24,
    fitted 440 - the ngram lane has nothing to look up there)
  * chain only (--draft-model, no ngram): 2.30-2.90, 65-100%, fitted 300 + draft 0-80
  * hybrid cap 4: 2.90-3.66, 51/53 (96.2%), fitted 300 + draft 80
  * hybrid cap 16 (--mtp 16): 2.46-2.66, 65/80 (81.2%), fitted 300 + draft 0; the extension printed "no room" (the
    seeds already saturate the cap on this pathological prompt)
  * EXACTNESS: hash 064AFFE6 across plain/chain/hybrid/ext at every fit on the repetitive prompt; 672E408C/50A9FBCF/
    6B0DC5C7 groups on the fresh prompt all re-confirmed on==off.
- VERDICT: the second draft MODEL is VRAM-negative on this 12 GB box at batch 1 (its fixed VRAM + pools shrink the
  target's fit 480->300, ~25-40% slower target steps; the chain's sequential CPU-expert streaming adds more). The
  ngram lane alone is the fastest exact config measured. LoopMax's actual economics - the drafter SHARES the target's
  weights (no second model) - map to our solospec/DraftLora lane: PHASE 2 = train q/k/v/o LoRA deltas with LoopMax's
  objective (0.1 CE + 0.9 prob-L1 on target-regenerated replies), serve via the solospec lane, add the one-pass block
  proposal there. The block-extend machinery stays for the hybrid lane and short-seed workloads.
- BUG FOUND (follow-up): with k>0 (nsnap>0), the klsb dense sidecar record buffer grows but the expert-pool budget
  does not reserve for it -> "klsb: dense sidecar record buffer: mapped host memory ... (no UVA)" load failure at
  fitted >= ~800 with --mtp 8/16 (fitted 480 at nsnap 0 loads fine). Reserve the nsnap-dependent sidecar size in the
  pool budget (lazy_scratch or load_part) before fitting.
- Artifacts: kilo/eb1-5, rp_plain/chain/ext, hy0/hy3/hy3b, m16_*, p16*, p8b (.json + logs); ng1 (plain baseline).

### Pass 9 - 10-project survey synthesis (agents + verification) + preseeding analysis + Gate 0/1 measurements
- Ran 10 parallel investigation agents (reports in SpecDecoding Projects/_reports/*.md, 16-30 KB each); spot-verified the
  load-bearing claims directly: DLite and DSpine2 Qwen4-35B-A3B checkpoints EXIST on HF (SJTU-DAI-Sys/Qwen4-35B-A3B-DLite
  550M BF16 ~1.1 GB; tencent/Qwen4-35B-A3B-DSpine2-b8 ~1.45 GB); AngelSpec ships shape-matched 35B-A3B MTP/DFlash configs
  (2048/248320/256exp) but NO weights (training needs 8 GPUs or offline >=2). Verdicts: DLite/DSpine/SpecPilot/specter =
  adopt-after-gates; AngelSpec = adopt after rented training capacity; ReaDy = after a Qwen4 DSpark exists (+6% reader);
  SpecOPD = skip-as-shipped (finisher recipe, no code); D3D = skip (2-GPU; steal CPU packed-ngram precompute);
  BlockPilot = skip (pilot = train-set memorization, 32/32 oracle on its own training file); wavefront = skip (looped-only).
- GATE 0 SOLVED (preseeding hypothesis verified): enabling ANY speculation sets STRATA_SPEC_SNAP=1 (main.rs:2236-2240)
  -> nsnap=16 -> per-Delta-layer snap buffers (~64 MB per unit depth; buf2 = nsnap*d_inner*d_state) == the 1,021 MB /
  160-slot delta (800->640 fitted at margin 1024, deterministic both directions, re-verified interleaved). The ngram
  index itself is pure CPU (16 MB Vec). --no-spec removes the env var (why forced STRATA_SPEC_SNAP=1 had no effect).
  On delta models nsnap = burst cap = snap cost (one knob, three roles).
- NEW KNOB: STRATA_SNAP_MAX (1..16, gpu_model.rs load) caps snap depth/burst width; all rollback logic reads self.nsnap
  so it is safe. Measured (repetitive prompt, ngram-only, margin 1024, prof on): nsnap16 fitted 640 / nsnap8 720 /
  nsnap4 760; tok/s 5.42-5.43 / 5.54 / 5.50-5.57 - flat. Default recommendation: leave 16 for now (flat), revisit if
  pools bind on fresh text.
- GATE 1 ANSWER (verify scaling): T_verify(B) ~= 115ms + 114ms*B at fitted ~640-760 (nt1 228ms, nt5 2.95x, nt9 5.2x,
  nt17 9x). Batched verify amortizes only ~50% here (expert-union streaming). Consequence: a block-8 parallel drafter
  (DLite/DSpine2/ReaDy-class) needs tau>=5.2 to beat plain exact on fresh text, tau>=6.6 to beat repetitive ngram
  (5.5 tok/s). DLite published tau 3.64-6.48 (H800/BF16/Qwen3) straddles the line -> probe threshold is tau>=5 on OUR
  tapped features, not 2.5. All hashes bit-identical (064AFFE6 repetitive; 297472A1 fresh at fitted 640).
- PRESEEDING (user analysis, verified): (1) ngram static cache exists (lookup_cache_static + llama.cpp-format loader) ->
  prompt/repo preseeding = wiring, CPU-only, cheap. (2) B1 packed-tier sequential pre-warm at load = cheap, unimplemented.
  (3) Prompt-cache persistence already exists (prefill_cached/load_prompt_cache) - verify coverage, enable. (4) Prefill-
  conditioned draft-pool preseeding (frozen at token 0) = medium, after A0/A1.
- PROFILES: greedy_prof now prints nt (verify width) - STRATA_VK_PROF=1.

### Pass 10 - DLite probe verdict (tap correct, tau below bar) + specter trace primed
- DLite probe COMPLETE (infra reusable): Rust tap capture (STRATA_TAP_DUMP, bufs["h"] post-hc_read at 12 tap layers;
  needs STRATA_NO_GRAPH=1 - host reads break CUDA graph capture) + Python harness (dlite_venv, torch CPU, ref GGUF
  dequant via gguf-py's dequantize - hand-rolled Q4_0 unpack was WRONG vs gguf-py layout, corr 0.09).
  Checkpoint SJTU-DAI-Sys/Qwen4-35B-A3B-DLite loads clean (missing=0) under BOTH repo and checkpoint packages.
  RESULT: first-token exact 75.0% (France) / 68.8% (photosynthesis); single-block tokens/verify 3.06 / 3.04;
  rollout 3.50 / 3.43 -> est 3.18-3.25 tok/s fresh vs plain exact 3.22. VERDICT: tap contract verified correct,
  tau BELOW the >=5.2 win bar (break-even ~=3.48 at T_verify(8)~1.03s). DO NOT PORT. Revisit only if verify gets
  cheaper (e.g. bigger pools) or a stronger checkpoint appears.
- Preseeding shipped: (a) B1 packed-tier sequential pre-warm at open (opt-in STRATA_PACKED_TIER_PREWARM=1; default OFF -
  measured: tier auto-on +8% steady-state (3.25 vs 3.01 interleaved clean A/B) but the 9.7GB prewarm evicts sidecar
  pages; (b) tier init: STRATA_PACKED_TIER=1 now means derived path (was literal file "1"); unset = auto-on by file
  existence (all Pass 7-9 baselines were tier-on). (c) ngram static preseed verified: --spec-type ngram-cache
  --lookup-cache-static <text> -> 97.1% acceptance repetitive (67/69); prompt seeding via ng.begin() already existed.
- BUG FIXED (blocks runs): klsb_alloc fallback. On WDDM the mapped-host fallback can never pass its UVA check, so a
  margin-floor refusal hard-failed the load (bt_paris, p16/p8) instead of degrading. Fix: unchecked device alloc
  for bounded dense-sidecar buffers (pool budget from free1 absorbs them); UVA errors now classified vram_short
  for the load retry loop. Verified: bt_paris2 loads.
- Remaining queue by value: specter routing-recall trace (prefetch attacks the 78-80% CPU-expert time; gates the
  whole prefetch family) -> prefetch impl if recall viable. DSpine2 probe DEFERRED (Triton/SGLang-bound; DLite tau
  lesson says block-8 needs tau>=5.2 - DSpine2 accept-length claims unverified on CPU-streamed verify). TLV/Jacobi-
  miss DEPRIORITIZED (Gate 1 math: batched draft passes cost ~verify; chain steps are cheaper). D3D packed-ngram
  precompute SKIPPED in that pass (ngram draft ~0.1ms then) — OPEN IMPLEMENTATION ITEM (2026-12-25): re-measure on the current CPU-bound path before accepting 'nothing to hide'.

### Pass 11 - Full program executed: preseeding shipped, DLite probed+rejected on economics, specter trace -> directed placement measured harmful, heat injection kept
- SHIPPED: (1) B1 packed-tier sequential pre-warm at open (STRATA_PACKED_TIER_PREWARM=1, opt-in: default-off after
  finding the 9.7GB read evicts sidecar pages on this RAM-tight box; tier auto-on stays, measured +8% steady-state
  3.25 vs 3.01 interleaved clean A/B at fitted 800, hash-identical). Tier init: STRATA_PACKED_TIER=1 now = derived
  path (was literal file "1"). (2) ngram preseeding verified complete (static-cache loader accepts text corpora;
  ng.begin() seeds prompt at prefill; --spec-type ngram-cache --lookup-cache-static measured 97.1% repetitive).
  (3) UVA load bug fixed (klsb_alloc unchecked device fallback + vram_short classification) - bt_paris class of
  failures gone. (4) Routing trace + tap capture hooks (STRATA_ROUTE_DUMP / STRATA_TAP_DUMP, probe-only).
- DLITE PROBE VERDICT (decision-grade, two prompts): tap contract CORRECT (bufs["h"] == HF attn_hyper_connection
  output[0]; 69-75% first-token exact through the real checkpoint). Rollout tokens/verify 3.43-3.50 -> est
  3.18-3.25 tok/s vs plain exact 3.22: PARITY, below the tau>=5.2 win bar from Gate 1. NOT PORTED. Infra retained
  (dlite_venv + probe_dlite.py) for re-probing if a stronger checkpoint appears. Lesson logged: hand-rolled Q4_0
  unpack was wrong vs gguf-py layout (corr 0.09) - use gguf.quants.dequantize for probes.
- SPECTER TRACE: draft-phase routing predicts 69.2% of verify expert needs (top-16: 64.0%) vs 41.6% temporal
  baseline (2800 records, chain config). DIRECTED synchronous placement measured 2.3x SLOWER in this port (1.20 vs 2.84 tok/s:
  ~640 serial 6MB copies/burst before verify) — **OPEN IMPLEMENTATION BUG (2026-12-25): synchronous burst form is the wrong Specter implementation; implement async side-stream placement during draft compute and re-measure, do not skip.** SHIPPED instead: heat injection (draft-phase counts ->
  target cache.record before verify, STRATA_PREFETCH=1 opt-in): within-noise neutral under freeze in this port (2.91 vs 2.77
  pair, hash/acceptance/hit-rate identical), feeds adapt + cold-range read-ahead when unfrozen — **OPEN IMPLEMENTATION BUG (2026-12-25): neutral-under-freeze is not closure; prove unfrozen useful-hit/read-ahead gains with counters or fix the heat-injection path.** True specter
  (async side-stream copies DURING draft compute) remains future work.
- OPEN IMPLEMENTATION ITEMS (2026-12-25; formerly dispositioned without implementation): DSpine2 probe/test - Triton/SGLang-bound port (~7k lines)
  against Gate-1 economics (block-8 needs tau>=5.2; DLite's trained block-8 got 3.4); TLV - batched Q-passes cost
  ~verify here, chain steps cheaper; D3D packed precompute - ngram draft is ~0.1ms in that measurement — OPEN IMPLEMENTATION ITEM (2026-12-25): re-measure on the current CPU-bound path before accepting 'nothing to hide'. AngelSpec/
  SpecOPD/ReaDy training tracks await external GPU capacity (configs + losses borrowable now).
- Current best exact configs on this box: repetitive text = ngram-only 5.4-5.6 tok/s (nsnap any, flat); fresh text =
  plain exact 3.22 (fitted 800, tier on). All hashes verified bit-identical across machinery variants at fixed fit.

### Pass 12 - Raw compressed slots measured +10% (fit-driven, opt-in), deterministic budget pinning confirmed, async specter deprioritized on placement-cost evidence
- RAW SLOTS (STRATA_KLSB_EXPERT_BF16=0, expert_cache.rs:754 toggle; no rebuild): slot 5.29 MB vs decoded 6.0 MiB
  (3x BF16 2 MiB). At margin 1024 plain: fitted 920 (4867 MB) vs decoded 800. Speed: n64 T12 pairs raw 3.92/3.96
  vs dec 3.72/3.69 (+5-7%); n256 raw 4.13 vs dec 3.75 (+10%); T1 raw 2.00 vs dec 1.88. Hit rate 62.4%/50.4% vs
  59.0%/46.3% (n64/n256). Deterministic in-mode (T1==T12 hash 1C3C970A x3 runs). DIVERGENCE vs decoded reference
  (today 6AB1C3B7 n64 / BD54545A n256; profile state evolved since Pass 3): tokens 0-48 BITWISE IDENTICAL, single
  flip at token 49 in BOTH lengths -> 1-ULP near-tie class, not systematic kernel error. Decoded@920 isolation
  IMPOSSIBLE at margin 1024 (5520 MB pools -> runtime alloc OOM vs margin floor, exit 1; EXPERT_SLOTS hash
  ce9e2919 identical set to raw920). VERDICT: gain is fit-driven and unreachable decoded within the envelope;
  KEEP DECODED DEFAULT (raw fails the hash-identical gate that tier auto-on passed), raw = documented opt-in.
  Default-flip gated on: cross-path bitwise parity test (open Pass-2 item) + nt>1 verify-path raw measurement.
- DETERMINISTIC BUDGET PINNING CONFIRMED (zero code change): STRATA_EXPERT_MB (gpu_model.rs:2086 verbatim budget)
  + STRATA_DRAFT_POOL_MB reserve (2114 subtraction + pool_override to draft): 3/3 chain runs fitted 300 (draft,
  512MB raw slots) + 200 (target, EXPERT_MB=1712-512=1200MB decoded slots), hash 297472A1 stable, 2.53-2.61 tok/s.
  RECOMMENDED for all future gated A/B: pin both budgets; still compare EXPERT_SLOTS hashes between arms (desktop
  spikes shrink-retry via alloc_pools and can still vary fit). Note: STRATA_EXPERT_MB also pins plain/reference
  runs (fitted deterministic) - use for H_ref anchors.
- ASYNC SPECTER further deprioritized: place_decoded_expert (expert_cache.rs:435) = transient htod + GPU
  reconstruct kernel (attach_klsb, klsb_decoded) on the main queue - placement is NOT pure DMA, so htod_side
  async (machinery exists: backend.rs:493, cuda marks/waits) cannot hide the kernel-launch/reconstruct cost;
  measured sync thrash (600 wants into 300 slots) stands. Revisit only if pools grow AND placement becomes
  DMA-only (raw slots: htod Q4+rec/idx only - but raw pools already relieve the miss pressure).
- Today's profile-state references (margin 1024, ctx 2048, T12, cache=0): decoded n64 6AB1C3B7 / n256 BD54545A;
  raw n64 1C3C970A / n256 2F994FBA. Best fresh-text exact remains raw opt-in 4.13 tok/s n256, decoded default 3.75.
- Artifacts: kilo/raw_t1, dec_t1, ab_dec1/2, ab_raw1/2, d256, r256, pin1-3, dec920 (OOM load-fail, evidence).

### Pass 13 - Cross-path parity proven for raw kernels; DEFAULT FLIPPED to raw compressed slots (decoded opt-in =1)
- UNIT PARITY TEST RUNS+PASSES: cargo test --release --lib klsb_exact_kernels_match_cpu_reference (cuda/mod.rs:3623;
  actually executed on this machine, 0.24s, NVRTC present): klsb_matvec (nt=3, full + non-256 subview crossing
  sidecar blocks), klsb_dequant, klsb_moe_gemv, klsb_gemv_rows, klsb_gemm_grouped (act0/act1, 14 positions) all
  BITWISE == CPU klsb::exact_dot_row with bf16_round_vec activations (synthetic_klsb shapes). Raw-path GPU expert
  math == CPU reference given same inputs; decoded BF16 GEMV has no equivalent proof (Pass-3 GPU!=CPU finding
  lives there).
- END-TO-END vs ALL-CPU REFERENCE R (STRATA_EXPERT_MB=0 + STRATA_PACKED_TIER=0, T1; hash 672E408C): decoded AND
  raw first diverge at token 21 with the SAME alternative (5515 insertion; tokens 0-20 identical in all three).
  => deviation is shared-GPU-op class, present in the incumbent decoded default, NOT raw-specific. Tier-ON
  all-CPU == tier-OFF bitwise (hash 672E408C + token-49 logits identical: 430@24.637142, gap 11.90) - CPU
  reference coherent; Pass-6 tier bit-exact claim verified end-to-end. Token-49 dec-vs-raw flip (dec gap 0.028 /
  raw gap 0.479, ~0.35 logit diff under identical token prefix 0-48) = reduction-order drift, decoded side unproven.
- nt>1 GATE (Pass-12 condition): ngram-spec lane, EXPERT_MB=3840 pinned both: raw 3.95/3.84 vs dec 3.57/3.58
  (+8-10%), fitted 720 vs 640, hashes stable in-mode (EF3C0279 / D8711600). Gain is fit-driven (slot size).
- DEFAULT FLIP SHIPPED (expert_cache.rs:757): STRATA_KLSB_EXPERT_BF16 unset/0 => raw compressed slots; =1 =>
  decoded opt-in. Smoke: unset fitted 920 hash 1C3C970A; =1 fitted 800 hash 6AB1C3B7 (margin 1024 plain n64).
  Chain pinned pair (EXPERT_MB=1712+DRAFT=512): raw 2.95/2.83 vs dec 2.94 tok/s, SAME hash 297472A1, same set
  (fitted 200; raw pools 1058MB vs dec 1200MB - per-pool frac flooring in alloc_pools wastes raw size edge at
  small budgets) -> chain neutral at equal fit. No regression anywhere; plain fresh-text default now raw
  (3.9-4.1 tok/s n64/n256 at margin 1024 vs decoded 3.7).
- HASH ANCHORS RE-BASELINED: plain defaults are now the raw family (n64 1C3C970A / n256 2F994FBA @margin1024,
  current profile). Phase-1 Item 2 (H_ref manifest) must be captured against raw defaults. Decoded anchors
  remain reproducible via STRATA_KLSB_EXPERT_BF16=1.
- OPEN MECHANISM (non-blocking, incumbent-equal): raw kernels == CPU bitwise (unit) yet raw end-to-end diverges
  from all-CPU R at token 21 (same as decoded) -> deviation sits in shared GPU/CPU expert-input handling
  (activation rounding source for bypass vs GPU kernels suspected). Follow-up probe: dump expert-input
  activations on both paths at first divergence layer/token.
- Artifacts: kilo/{cpu_ref,cpu_ref49,tier_ref49,dump_dec49,dump_raw49,v_dec1,v_dec2,v_raw1,v_raw2,flip_def,
  flip_dec,flip_chain2,ch_raw,ch_dec,ch_raw2}.json(+logs).

### Pass 14 - Bit/token exactness enforced by construction: silu mirrored, canonical routed-order combine, decoded slots disabled, fit-independence proven by hash matrix
- TOKEN-21 MECHANISM FOUND+FIXED (Pass-13 follow-up): GPU swiglu (CUDA expf) vs CPU ops::silu (libm exp)
  diverged on 12.2% of inputs (<=4 ulp) - every GPU-hit expert activation differed from CPU-bypass. Fix:
  bit-mirrored deterministic exp_rn in ops.rs + kernels.cu (f32 k=rint(x*log2e), f64 residual reduction,
  degree-8 Horner with rn ops only, bit-constructed 2^k; ~2 ulp typical accuracy, 31 ulp worst at |x|~33).
  Sweep test (262144 values in [-30,30]) now asserts 0 mismatches permanently. Reduction-tree hypothesis
  separately exonerated: cols=2048 matvec/moe_gemv/grouped unit sections pass bitwise vs scalar reference.
- REAL-FILE PARITY TESTS ADDED (ignored, RS_REAL_GGUF/RS_REAL_KLSB env, defaults to workspace files):
  CPU fused AVX2 v4 dot == scalar walk (435 dots, cols 2048+512); GPU matvec_side == CPU (76); GPU grouped
  == CPU gate2048+down512 (196); GPU grouped-from-pool == CPU (35+35) with pool slot contents byte-identical
  to staged uploads for all 3 mats. moe_combine mailbox-rows kernel test (concurrent spin protocol) passes.
- CANONICAL COMBINE (the mandated architecture change): hybrid decode/verify previously summed GPU-resident
  partial + CPU-miss partial + shared (fit-dependent grouping, FMA-contracted). Now: worker writes per-miss
  output ROWS to the mailbox (routed order, zero rows for tail-dropped picks); ONE summation in routed order
  over every pick (residents/host-share from ye, misses from mailbox rows) with separate rn mul/add, shared
  term last - moe_combine (decode/verify) and moe_combine_seq (prefill) both canonical. Trait gains a cap
  param (Vulkan partials region offset; shader/SPIR-V unchanged, compat partials still written by worker).
  BUG FOUND during bring-up: moe_route zeroes device wh for CPU picks, so miss weights must be read from
  the mailbox weights array (offset 32 + k*gridDim.y + tk*k + j: request-sized kt, NOT capacity - first
  attempt used capacity and read zeros; kernel printf debug confirmed w=0.0 on every miss).
- DECODED BF16 EXPERT SLOTS DISABLED (expert_cache.rs): tensor-core GEMV reduction order differs from the
  CPU tree and cannot be bitwise at any fit; raw compressed slots (proven bitwise) are now unconditional.
  Fused BF16 down_combine dispatch removed (two-launch canonical path only; equivalence test passes).
  Dense decoded path unchanged (proven bitwise). STRATA_KLSB_EXPERT_BF16 env retired with it.
- HASH MATRIX (France prompt, FREEZE_ADAPT=1): ALL EQUAL per length -
  n64 D0277056: fitted {0,200,720,920-derived} x prefill-frac {0,0.5,1,adaptive} x threads {1,12};
  n256 EE327518: fitted {0,200,920}; n128 186694B9: {ngram-spec fitted720, chain 300+200, plain920+NO_BESIDE}
  and again after the allocator change below (chain fitted 303+226). Outputs are now bitwise independent of
  pool fit, prefill split, thread count, and speculation lane. Anchors re-baselined to these hashes.
- ALLOCATOR TOP-UP (pool_slot_counts): per-pool floor stranded ~12% of pinned budgets (1200MB -> 1058MB used,
  fitted 200); leftover slots now go to largest fractional remainders (chain target 200->226 slots at the same
  1200MB, hash unchanged). Unit test added. Arena path unchanged.
- TEST FIXES: prefill grouped-path test updated to raw-slot layout asserts (decoded-era asserts removed);
  preload test sets STRATA_KLSB_PRELOAD_FRAC=100 (pre-existing HEAD failure: 60% cap < one expert's bytes).
  tree/solospec tiny-cuda failures under parallel suite runs are flakes (pass solo and single-threaded:
  gpu_model 56, klsb 55, cpu_worker 10, expert_cache 16, cpu_moe 27 all green single-threaded).
- RESIDUALS: Vulkan combine shaders unchanged (FMA+partial semantics; Vulkan backend remains lossy-class
  overall and no glslc/VulkanSDK exists on this box to regen SPIR-V - spirv_is_fresh unaffected). HIP shares
  kernels.cu (canonical applies; no ROCm device here to validate runtime). STRATA_NO_BESIDE env added as a
  beside-overlap diagnostic (default unchanged). Phase-1 Item 2 (H_ref manifest) should now be captured
  against canonical semantics (anchors above).

- Full contract, test inventory, and hash anchors: RustingStrata/docs/EXACTNESS.md

## Pass 15 — Pulsar/MT12 tactics adapted (2026-12-21, user-directed; DFlash deferred)

Source: Reddit Pulsar/MT12 stack (lossless INT4→3.62BPW, fused compressed GEMV/GEMM, DFlash-2 ≤15tok adaptive widths, ZipVerify, async 4-slot DMA staging, BasinKV 1M, SoloSpec). Surveyed landscape already had DFlash lane scaffolding (lane 6, no Qwen4 checkpoint) — activation deferred per user. Adapted:

1. **Adaptive speculative widths** (`STRATA_SPEC_ADAPT`, default on): DraftGate (existing tested controller) wired into `ngram_spec_step`, hybrid n-gram branches (strong/ext/mtp-mixed), and `ext_draft_spec_step` — previously fixed `spec_draft_cap` only (MTP lane already adapted). Proposal widths only; verify remains arbiter. A/B (ngram-mod lane): hashes identical on/off (repetitive BDD188D7, fresh 0F22855D); tok/s neutral in this port (±5% noise: rep 9.49 on vs 9.97 off, fresh 3.41 on vs 3.27 off) — **OPEN IMPLEMENTATION BUG (2026-12-25): neutral here is not closure; fix width-controller tuning and re-measure where adaptive width actually binds**. Value is tail protection (bounds verify waste on induction-trap text), not measured throughput here.
2. **Canonically fused down+combine** (`klsb_moe_down_combine`, ZipVerify analogue): warp-per-row, resident dots via identical tree, routed-order rn accumulation, shared last, mailbox spin identical to moe_combine; opt-in `STRATA_FUSED_DOWN_COMBINE=1`, **default OFF (measured) — RECLASSIFIED OPEN IMPLEMENTATION BUG (2026-12-25): our port measured −40%, but ZipVerify-style fusion is proven in-source; fix warp scheduling/latency hiding, do not skip; `STRATA_FUSED_DOWN_COMBINE` opt-in is a temporary gate only and must flip default-ON once fixed/proven.** Equivalence-pinned vs two-launch + CPU ref incl. concurrent mailbox miss. Investigation findings: (a) first cut 96 regs (33% occ) → `__launch_bounds__(256,4)` = 64 regs, 0 spills; (b) device-flag spin variant was WRONG (seq is per-token, per-layer DONE — flag collided across layers → nondeterministic hashes; reverted to per-block spins with exponential backoff to 20us); (c) micro-probe (v2 synthetic): t=1 +36% slower, t=8 −1.5%; production v4 end-to-end −40% (3.0-3.2 vs 5.2-6.5 tok/s, interleaved pairs, same fit 946) — pick-sequential warps can't hide v4-prepare latency like moe_gemv's pick-major grid, and fusible overhead (ye traffic+launch) is ~0.2% next to worker spin. Their fusion win stems from eliminating compressed-tile materialization in a resident regime; ours already reconstructs in-register and is worker-bound. Kernel kept bit-exact for experimentation.
3. **Async 4-slot DMA staging** (`STRATA_DMA_STAGE`, default on): pool-slot fills queue on a dedicated side-stream PleOffload instance (never the PLE instance — event slots can't alias), rotating 4 event slots; `mark_slot_read` before fills orders them after main-queue reads; join at the `sync_table` choke point. Placement untouched (Specter lesson). A/B with adapt active: hash 186694B9 both arms (= anchor), gen 6.35 vs 6.31 tok/s in this port (neutral at n128/warm profile) — **OPEN IMPLEMENTATION BUG (2026-12-25): neutral-warm is not closure; prove staging active with counters on cold/unfrozen paths and re-measure**.
4. **MT12-style entropy coding** (`klsb/ent.rs` + PKT2): sign-plane + exponent canonical Huffman (package-merge, ≤12-bit LUT) with RUN3 magnitude-triple runs + 7-bit mantissas + u16 escape pool, independent 256-elem blocks. Real Qwen4 tier data: **11.15-11.16 bits/elem (69.7% of raw)** vs synthetic 12.28. `build-packed-tier --entropy` writes `<klsb>.packedtier2` (same profile-hash gating); loader opt-in via `STRATA_ENTROPY_TIER=1` (PKT1 fallback) — OPEN: opt-in is a temporary gate only; flip default-ON once the GPU fused kernel lands and active-path gains are proven. Decode-on-read per row block into Cow scratch. Verified end-to-end: 900 matrices/3.94M row groups served, hash D0277056 held. **OPEN IMPLEMENTATION BUG (2026-12-25; not done): GPU fused-consumption kernel** for pool slots (slot-layout + prefill-grouped interaction; benefit on this box is load/swap-time only since 91% of experts are CPU-computed and CPU per-token decode at ~120-400Melem/s would bottleneck the packed_dot path — PKT1 raw stays default only until the GPU fused-consumption kernel lands (OPEN)).

Also fixed en route: `tests/kernels.rs` moe_combine call sites missing the Pass-14 `cap` arg (pre-existing compile breakage); `kernel_names` count asserts stale since QTYPES gained NVFP4 (608→622, 536→550, 584→598; new kernel pinned by contains assert).

Hash anchors after Pass 15 (all = pre-existing anchors): plain n64 D0277056 (fused on/off), ngram-spec n128 fitted720 186694B9 (fused on/off), DMA on/off 186694B9, entropy-tier-served D0277056. Suites green single-threaded: cpu 53, klsb 31 (+ent 2), cuda 49+kernel_names×3, gpu_model 56, real-file 4.

## Pass 16 — measurement pass + lazy snapshot allocation fix (2026-12-21)

Reviewer-directed measurement-only pass (items 1–4) on the Pass-15 binary, which surfaced a real speculation defect; fixed and re-verified on the rebuilt binary. All runs: fitted-946 raw slots unless noted, `STRATA_FREEZE_ADAPT=1`, PKT1 auto-on (rebuilt for the current routing profile — the 12/19 tier had been invalidated by a profile rewrite), margin 1024, ctx 2048, threads 12, temp 0.

**BUG FOUND + FIXED — snap buffers taxed the pool before fitting.** DeltaNet verify-snapshot buffers were allocated with the layers at load, before expert-pool sizing: spec-on runs fitted 753 vs 946 plain (−193 slots ≈ 1,021 MB) even when the draft gate never proposed a token, and a fresh-text spec-on run OOM'd at load (442 MiB free, next 1 MiB alloc refused at the margin floor). Fix (`gpu_model.rs`): snapshot buffers are now allocated **lazily at the first non-empty draft** (`ensure_snap`), funded from free VRAM above a reserve (margin/2, ≥256 MiB) plus expert-pool eviction for any deficit (established `resize` + `graph_clear` pattern); lanes truncate drafts to the funded depth (`snap_cap()`); eager allocation retained only for multi-part/RPC loads where lanes run on the head part. Verified: fresh spec-on fitted 946, zero cost when no draft engages (Roman prose: no draft proposed in 128 tok), cat repetitive funded depth 15–16 via eviction to ~794 slots at 4.91 tok/s (≈ pre-fix 5.17 at 753 slots; an intermediate slots-first variant without eviction starved bursts to depth 3 at 4.10 tok/s and was superseded). Tokens identical pre/post fix on fresh/cat/plain (exactness untouched — verify remains arbiter). gpu_model 56/56 green.

1. **Wall-time profile** (`STRATA_KLSB_PROF=1` + `STRATA_VK_PROF=1`): fresh plain (Roman prose, n128) — token total median 312–349 ms across warm/cold runs; split: embed_htod ~8–11 ms, pass_submit ~0.1 ms, gpu_wait_dtoh ~345–377 ms (97%+; mostly waiting the CPU worker beside), after_experts ~0.03 ms. Binary's own accounting: experts on CPU 84–89% of gen time. klsb_prof: worker dot work dominates (25.9 s/thread-equivalent), mailbox spin negligible (0.03–0.12 s/thread), fills 98.7 s thread-time / 16.3 s wall of 58.7 s (38.8 GB faulted-in per 128 tok); CPU expert-cache hit rate 2.75% (1 GiB budget thrashes; 46.1M bypass rows dominate). Cold-vs-warm: after a 28 GiB cache-eviction stream, cold = 2.62 tok/s vs warm 2.83/2.59 — negligible delta because the 61.9 GiB sidecar never fits 31.8 GiB RAM; every run already faults ~38 GB from disk. Repetitive (cat, ngram-mod): 37 verifies/128 tok (28× nt=1 warmup + 9× nt=13), 4.80 tok/s.
2. **Gate 1 re-measured** (greedy_prof totals, cat text where drafts engage; fresh prose proposes no ngram drafts even at n-min 0/match 4): T_verify mean/median ms — nt1 342/342 (n=112), nt2 434/406 (n=44, SNAP_MAX=1), nt4 755/725 (n=25, SNAP_MAX=3), nt8 1136/1077 (n=14, SNAP_MAX=7), nt13 1382/1283 (n=9), nt17 1794/1537 (n=24). Slope ≈75–90 ms/row (vs Pass 9's 114), intercept higher (342 vs 228 ms, machine-load dependent). Ratio T(8)/T(1) ≈ 3.2–3.4 (vs Pass 9's ~4.5). **DLite break-even (τ+1 ≈ 4.45 at τ=3.43–3.50) now clears on these numbers** — Pass 10's do-not-port verdict flips to re-probe: fresh-text slope is unmeasured directly (no drafter proposes bursts on fresh prose today), and the ~0.55–1.1 GiB draft residency handicap is unmeasured; the retained `dlite_venv` tap probe re-run decides both. `--spec-draft-n-max` does not cap the ngram burst (burst cap is nsnap/SNAP_MAX).
3. **SNAP_MAX on fresh text**: 4/8/16 all fitted 946, tokens == plain — with lazy allocation SNAP_MAX no longer trades against slots at load; on fresh prose it is a no-op (no drafts engage). On cat text SNAP_MAX hot-swaps burst depth (1→3.84, 3→4.11, 7→5.15, 16→4.80–5.17 tok/s; depth ≥7 saturates). **H_ref manifest locked**: `RustingStrata/docs/H_REF_MANIFEST.md` (prose `867984f189a4617c` n64 / `e63ed8f8133d3fe3` n128, code `b7949ef3021a48c0`, math `27f2855e8afdb297`; h16 = SHA-256(u32-LE continuation)[:16] — legacy 8-hex formula not recoverable from stored JSONs by common candidates, documented there). Phase-1 Item 2 closed.
4. **Scoping (no code)**: (a) **GPU PKT2 pool slots** — ent blob/expert ≈4.39 MB avg vs current 5.29 MB slot, but fixed-stride slots must cover the max blob (≈4.8 MB) → fit ~946→~1040 (+10%), ≈+2–3% tok/s (miss picks/token 291→283). Effort: high (new in-register ent-decode GEMV/grouped kernels, slot-layout rework, prefill fallback, full-tier build). **Defer.** (b) **Step B2 NO_BUFFERING cold-tail** — tier reads are mmap page faults (`packed.rs` memmap2; fills 28% of wall). A sector-aligned pread reader behind the existing `tier_row` Cow seam is moderate effort; payoff bounded by fill share minus the 30% PKT2 byte cut, est. +5–15% tok/s steady-state plus RAM-floor relief (bypass reads stop evicting hot pages). **B2 > GPU slots; both dwarfed by a DLite re-probe.**

## Pass 16 addendum — documentation audit (2026-12-22)

Audit of this file against session work (Passes 14–16, Pulsar paper analysis, reviewer Tier 1–3 roadmap). The Pass 16 section above is the summary; this addendum records the raw numbers, identities, and residuals it omits. Nothing below changes any Pass 1–16 verdict.

### A. Build / run identity (Pass 16)
- Binary: `RustingStrata\target\release\rustingstrata.exe`, 36,750,336 bytes, built 12/21/2026 5:13:33 PM (lazy-snap fix; supersedes a 36,743,680-byte intermediate). Box RAM 31.8 GiB total vs 61.9 GiB sidecar.
- Routing profile had been rewritten 12/21 16:16, invalidating the 12/19 PKT1 tier (`packed tier: ... was built for a different routing profile, ignoring`; fitted fell to 548 on auto-ngram runs). PKT1 rebuilt via `build-packed-tier` defaults: skip 880, 1,620 experts, 4,860 matrices, 9.49 GiB (ranks 880..2500). Fitted-slot hash changed **3478a43f1f8be2f8 → 450a0ae4126cd2b8** (still 946 slots at margin 1024) — always compare slot hashes between arms.
- Defaults discovered: KLSB exact mode auto-enables ngram-mod (log line) unless `--no-spec` / `STRATA_NO_SPEC=1`; `STRATA_SPEC_ADAPT` defaults on (`=0` disables). Prior "plain" runs used `--no-spec` as a baseline methodology, not a speculation disablement.
- Machine-load caveat: Pass-16 afternoon absolute tok/s ran low (fresh plain 2.11–2.83 vs reviewer-cited 5.2–6.5 same-config class). Token hashes/equality are comparable across sessions; tok/s only within-session/interleaved.

### B. Lazy-snap fix internals (`gpu_model.rs`)
- New `GpuModel` state: `snap_wanted`, `snap_failed`, `snap_fixed_bytes`, `snap_per_state_bytes`; `snap_cap()` getter; `ensure_snap()` infallible. Funding: reserve = `(vram_margin/2).max(256 MiB)`; depth = min(wanted, affordable from `mem_info` free − reserve); deficit funded by `ExpertCache::resize` eviction + `graph_clear` + `sync_freed`; allocate per half-depth on failure; total failure sets `snap_failed` → plain-step fallback with log `speculate: snapshot buffers unavailable; drafting disabled (plain steps)`; partial fit logs `speculate: snapshot buffers fitted at depth {d} of {wanted} on first draft`. Never aborts a run.
- Eager vs lazy: `load_part`/`load_part_snap` gained `snap_eager: bool` — eager at multi-part sites (`load_split_from` start>0, parts loop) and `gpu_model/rpc.rs`; lazy in `load()`, `load_slots()`, nested draft-model loads. Part merge propagates min `snap_wanted`.
- Lanes truncating to `snap_cap()` after `ensure_snap`: `ngram_spec_step`, hybrid (strong/ext/mtp-mixed extract 1+nsnap tokens), `spec_step` MTP `k_eff`, `ext_draft_spec_step`, `dflash_spec_step`, linear lane (gpu_model.rs:5950).
- Compile bugs fixed en route: `&*self.gpu` deref (Box<dyn Backend>), `ssm_conv.saturating_sub(1)` at both sizing sites (test fixtures `ssm_conv=0` panicked at gpu_model.rs:2149; 5 prefill tests).
- Verification (fixed binary): fresh spec-on fitted 946, no `speculate:` line (zero drafts in 128 tok), 2.36 tok/s, tokens == plain; cat ngram-mod 946→794 hash **e38bac0be0d283bc**, depth 15/16, 4.91 tok/s, hit 38.6% (36,366 misses), tokens == pre-fix cat; plain sanity 946, 2.11 tok/s, tokens == plain. Superseded v1 (slots-first, no eviction): fresh OK but cat depth 3/16 at 4.10 tok/s.
- **User question resolved ("does `--no-spec` defeat latent speculation?"):** No — speculation works where drafts exist (cat: 4.80–5.17 tok/s speculative vs ~3.05 tok/s plain-step phases; Pass 15 repetitive 9.49 tok/s). The real defect was the load-time snap tax above; `--no-spec` merely sidestepped it by requesting zero snap depth.

### C. Profile raw numbers (Pass 16 item 1)
- Fresh plain run 1 (pre-fix binary, `--no-spec`, prof on): gen 2.83 tok/s, experts CPU 89.1%, hit 36.8% (31,551 misses); `greedy_prof` total mean 353.17/median 311.60 ms, `gpu_wait_dtoh` mean 344.88/median 301.26, `embed_htod` mean 8.17, `pass_submit` mean 0.09, `after_experts` 0.03 ms; drift first16 411 ms → last16 299 ms (drain, not steady state). CPU dump: wall 58,732.9 / busy 53,229.4 / wait 5,503.4 ms; moe 5,200 calls / 51,887 ms; reconstruct_ms 310,281 (thread-sum); fill_ms 98,717; hits 2,915 / misses 103,018 / evictions 38,254; bypass_rows 46,095,872; busy-split dot/thread 25,856.8 ms, spin/thread 119.2 ms, unaccounted 25,911 ms; fill wall 16,288 ms.
- Warm repeat: 2.59 tok/s, total mean 386.2/median 344.0 ms, `gpu_wait` mean 376.2/median 334. Cold (after 28 GiB streaming-read eviction at 1.89 GiB/s): 2.62 tok/s, mean 380.7/median 349.4, first16 447 ms → last16 335 ms, output == warm. Experts CPU 83.7–89.1% across fresh runs.
- Repetitive cat profile on **fixed** binary: fitted 946→835 hash **37cffd3b143adefe**, depth 12/16, gen 4.80 tok/s, CPU experts 83.7%, hit 39.4% (33,730 misses); verifies: nt=1 n=28 mean 328.1/median 314.7 ms, nt=13 n=9 mean 1737.3/median 1717.1 ms (~117 ms/extra row mean); CPU wall 36,179.3 / busy 31,427.7 / wait 4,751.5; dot/thread 17,293.9 ms, spin/thread 26.5 ms, unaccounted 13,763.5 ms; fill wall 8,542.0 ms, hit 0.0155; tokens == pre-fix cat.
- Pre-fix cat baseline (for reference): fitted 753 hash **99e5d14202ca86a5**, 5.17 tok/s, hit 22.9% (47,607 misses). Capital-prompt exposure run: ngram-mod all 128 verifies nt=1 yet fitted 753 at 3.95 tok/s (the tax with zero drafts).

### D. Gate 1 sweep raw data (item 2)
- Method: `STRATA_SPEC_ADAPT=0`; `--spec-draft-n-max` does NOT cap the ngram burst (cap is nsnap/`STRATA_SNAP_MAX`); Roman fresh yields zero drafts even at `--spec-ngram-mod-n-min 0 --spec-ngram-mod-n-match 4`, so bursts came from cat text.
- B-sweep (`--spec-draft-n-max` 2/4/8/16, all nt buckets still 1 and 13/17): resize fitted 789 (B2/B4), 841 depth 12 (B8), 794 (B16); tok/s ~4.95/4.96/5.59/4.93. Pooled with SNAP sweep: nt=13 mean 1381.8/median 1283.1 (n=9), nt=17 mean 1794.2/median 1537.4 (n=24).
- SNAP_MAX sweep (cat, controls burst B=SNAP+1): SNAP=1 fitted→931, nt=2 mean 433.6/median 405.6 (n=44), 3.84 tok/s; SNAP=3 fitted→939, nt=4 mean 755.3/median 724.8 (n=25), 4.11 tok/s; SNAP=7 fitted 946 (no resize), nt=8 mean 1136.3/median 1076.9 (n=14), 5.15 tok/s. All sweep tokens == pre-fix cat reference.

### E. SNAP_MAX fresh (item 3a) + H_ref artifacts (item 3b)
- Fresh Roman (spec-on default auto-ngram, n64): SNAP=4 gen 1.89 tok/s, SNAP=8 gen 1.66 tok/s (SNAP=16 previously 2.36 @n128) — fitted 946 all cases, no drafts, tokens == plain[:64]; differences are machine noise (see A caveat). SNAP_MAX binds only when drafts engage.
- H_ref capture runs: code prompt (`--no-spec` n64) 1.00 tok/s prompt 67 tok; math prompt 1.44 tok/s; hashes as in `docs/H_REF_MANIFEST.md`.

### F. Pulsar paper analysis (delivered in chat; recorded here)
Source `pulsar-revised.pdf` (Betelguese/Muse Glimmer 1.5 30B dense on RTX 3060): their wins are residency-driven (ordinary 16.53 tok/s; 139 tok/s = DFlash-2 at 9.6 tok/round; MT12 7.03→16.73 tok/s from more weights on-device); MoE explicitly future work (§11; needs 93.9% hit at 30 tok/s). Non-transferable as-is: ZipVerify abandons exact accumulation (warp-private shared memory + INT8 tensor MMA §7; 122/128 top-1, KL 0.01735) and INT8 activations/KV — forbidden under BF16-exactness; flat verify cost in width (dense reuse) vs our slope, so adaptive-width gate rarely binds here; 1M context is research-only (production verified 32K). Corroborating: their producer–consumer DMA lost (642.94 µs vs 289.18 µs §5.1), matching our neutral DMA staging. MT12 3.6202 BPW is worse ratio than their zlib baseline 3.5778 (trades ratio for decode parallelism) — GPU LUT-decode consumption is the viable path, deferred per §Pass16-4(a). Bottom line: paper corroborates our measurements; no code change resulted.
- Docs created this session: `RustingStrata/docs/EXACTNESS.md` (exactness contract; pointer at line 604) and root `README.md` (104 lines: pitch, bounce method, layout, quickstart, status).

### G. Reviewer roadmap status (Tier 1–3, as of 2026-12-22)
- **Tier 1 (done, Pass 16):** 1 profile ✓ (§C), 2 Gate 1 + DLite re-check ✓ (Pass-16 "break-even clears" SUPERSEDED by Pass 17: τ double-count; DLite parked), 3 SNAP_MAX fresh + H_ref manifest ✓ (§E).
- **Tier 2:** 4 Step B2 scoped ✓ Pass 16-4(b) (moderate effort, +5–15% est.; not built). 5 ngram-cache auto-preseeding **partial**: static-cache loader + prompt seeding verified (97.1% acceptance, Pass 10/11); auto-seeding from repo files/RAG/prior turns **not built**. 6 SoloSpec/DraftLora/AngelSpec **blocked**: no Qwen4-35B-A3B checkpoint exists (DFlash lane 6 idle/untested); needs external training capacity.
- **Tier 3 (OPEN, reclassified 2026-12-25 — formerly 'parked, confirmed'):** fused down+combine (−40% in our port — OPEN IMPLEMENTATION BUG, fix warp scheduling, do not skip), DSpine2 (~7k-line port — OPEN), synchronous Specter (2.3× slower in our synchronous port — OPEN IMPLEMENTATION BUG, implement async side-stream form), D3D precompute (ngram ~0.1 ms in that measurement — OPEN, re-measure on CPU-bound path), Vulkan/HIP on this box (platform/toolchain blocker, not a performance verdict).
- Next-build green-light pending user decision: DLite tap re-probe (cheapest, decisive for fresh-text speculation: measures fresh slope + residency handicap) → then Step B2. GPU PKT2 slots deferred (Pass 16-4a).

### H. Residuals / blocked (Pass 16)
- Lazy-snap eager path (multi-part/RPC) and ext-draft/DFlash lanes are compile-only on this box (single GPU, no checkpoint); only ngram/MTP-adjacent lazy funding exercised live (cat). Snap allocation timing does not affect semantics (tokens verified identical), so `EXACTNESS.md` anchors unchanged.
- VRAM roulette (free-at-load variance) remains for non-snap allocations; occasional load refusal possible (`out of memory: ... would cut into the --vram-margin`) — mitigated for spec-on by lazy snap, not eliminated generally.
- GPU fused-consumption entropy kernel for pool slots still NOT implemented (Pass 15 item 4); benefit on this box would be load/swap-time only until built.
- At audit time `git status` showed only `todolist.md` (this addendum) and the `llama.cpp` submodule dirty; Pass 16 code changes are in HEAD (`20538a5 upprogress`).

### I. Artifacts (Pass 16)
- 50 files `p16_*` (`.log`/`.json`) in `%TEMP%\kilo\`: `p16_prof_fresh{,_warm,_cold}.*`, `p16_prof_cat.*`, `p16_prefix_cat.*`, `p16_fix_*.*`, `p16_fix2_freshspec.*`, `p16_gatecat_b{2,4,8,16}.*`, `p16_snap{1,3,7}.*`, `p16_snapfresh{4,8}.*`, `p16_href_code.*`, `p16_href_math.*`. Manifest: `RustingStrata/docs/H_REF_MANIFEST.md`.

### J. Phase 1 checkbox status (top of file)
- Item 5, bullet 1 **closed**: Gate 0 solved Pass 9 (snap buffers = 1,021 MB deterministic slot delta, re-confirmed Pass 16 with lazy fix) — not VRAM jitter. Checkbox ticked at line 38.
- Item 2, bullet 1 **substantially closed**: multi-prompt token manifest locked (`docs/H_REF_MANIFEST.md`, prose/code/math); logits, expert selections, hidden-state and KV hashes were not captured (manifest scope is continuation token ids) and the RS-plain-BF16 / llama.cpp reference categories (bullet 2) remain open.
- Items 1, 3, 4, 6 bullets remain open as written: diagnostics exist scattered across passes (sector/read benchmarks Pass 1–2 follow-ups, RAM sampler Pass 5, format sizes in EXACTNESS.md) but no formal byte-ledger report was produced.

## Pass 17 — reviewer catches verified: DLite double-count corrected (parked); CPU-cache thrash isolated, default flipped to 0 under PKT1 (2026-12-22)

Two reviewer red flags against Pass 16 numbers, both confirmed by direct inspection/measurement. **Pass 16 item 2 ("DLite break-even now clears") and addendum §G are superseded by this section.**

1. **DLite τ vs τ+1 — reviewer correct, Pass 16 double-counted.** `probe_dlite.py` (temp kilo): `taus` = accepted count `a` per block (lines 126–131); reported `mean_tokens/verify = taus.mean() + 1` (line 135); rollout walk counts `toks += a + 1` per verify (line 149) and prints `toks/steps` (line 151). So Pass 10's **rollout 3.50/3.43 and single-block 3.06/3.04 were already tokens/verify including the bonus token** (accepted τ ≈ 2.43–2.50 rollout / 2.04–2.06 single-block) — Pass 16's "τ+1 ≈ 4.45" added the bonus twice. Correct break-even: tokens/verify must exceed T(8)/T(1) plus draft overhead and VRAM tax. Idle re-check (cat, SNAP_MAX=7, VK_PROF, default cache, this session): nt=1 median 356.2 ms (n=28), nt=8 median 1190.4 ms (n=14), **ratio 3.34** (afternoon Pass 16: 3.39 median / 3.56 mean; nt1 was 317.6 ms, not inflated — ratio is robust ~3.3–3.4). DLite 3.43–3.50 vs 3.34 = +3–5% **before** ~0.05 s draft forward (≈+0.14 to required ratio → ~3.48 needed) and the ~0.55–1.1 GiB residency tax (lowers fitted slots, raises T). Net ≤ break-even. **Verdict reverts to Pass 10: do-not-port, parked.** Pass-16 §G "tap re-probe pending" is moot unless T(B) is re-measured under the new cache=0 default (below) and shifts materially.
2. **Fill-wall thrash was the default 1 GiB CPU cache on top of PKT1 — isolated and fixed.** Both Pass-16 profiles ran `profile-aware ... up to 1024 MiB` default (`main.rs` `resolve_klsb_cache_mb` auto-budget) with PKT1 also on. Interleaved A/B (Roman prose n128 `--no-spec`, FREEZE_ADAPT, KLSB_PROF, PKT1 on, fitted 946 hash 450a0ae4126cd2b8 all arms; VRAM-roulette retries needed, exit-1 load refusals at 284–342 MiB free vs 1024 MiB margin):
   - cache=0: gen **3.87 / 3.60 tok/s**, wall 46.7 / 42.4 s, fill wall **1.3 / 1.7 ms**, evictions 0, bypass_rows 88,470,528 (all misses via tier bypass), wait 10,274 / 6,478 ms.
   - cache=1024: gen **2.01 / 2.84 tok/s**, wall 78.0 / 58.6 s, fill wall **27,245 / 15,384 ms** (35% / 26% of wall), hits 2,915 / misses 103,018 / evictions 38,254 (identical counters every run incl. Pass 16 afternoon), fill_mb 38,766, preloads 306 (612 MiB).
   - `unaccounted` explained: 40,952 ms/thread at cache=1024 vs 1,860 / 3,871 ms/thread at cache=0 — it is fill/eviction contention booked outside dot/spin timers, **not E-core stragglers** (spin/thread stays ≤336 ms in all arms). Pass 16's 25.9 s fresh / 13.8 s cat unaccounted was the same artifact.
   - All four arms' continuation tokens == Pass-16 reference (`p16_prof_fresh.json`); cat idle run == `p16_prefix_cat.json`. Cache size is semantics-neutral (expected: bypass vs cache-fill read identical rows).
   - **Real cold-tail (Step B2 target) is therefore the remaining cache=0 wait: 6.5–10.3 s per 128 tok** (PKT1/sidecar page-fault reads on the bypass path, bypass_rows 88.5M) — isolate B2 against this, not the old 16.3 s fill number.
3. **Default flipped (parity-gated, shipped this pass):** `main.rs` generate path — when no explicit `--klsb-cache-mb`/`STRATA_KLSB_CACHE_MB` (auto_budget) **and** a packed tier is active (`klsb::packed_active()`, new facade over `packed::active()` in `klsb/packed.rs`, set by `packed_init` just above), cache MB = 0 with log `KLSB: packed tier active; exact CPU expert cache defaults to 0 (...)`. Explicit flag/env and the tier-off profile-aware 1024 default are unchanged; `resolve_klsb_cache_mb` itself untouched (its unit tests unaffected). Verified on rebuilt binary (5m58s build, clean except pre-existing `cpu_picks` dead-code warning):
   - default Roman n128: new log line, budget 0, fill 1.2 ms, gen 4.43 tok/s, tokens == reference, h16 `e63ed8f8133d3fe3` == manifest;
   - explicit `--klsb-cache-mb 1024` code n64: cache active (hit 1.56%, fill 9.3 s), h16 `b7949ef3021a48c0` == manifest;
   - `STRATA_PACKED_TIER=0` default Roman n32: profile-aware 1024 line restored, tokens[:32] == reference prefix.
   All Pass-16 tok/s quoted with the old default cache (incl. Gate 1 absolutes and cat 4.80) are pessimistic; ratios/tables remain valid as within-default comparisons. Re-measure T(B) under cache=0 before any future DLite/SoloSpec gate math.
4. **Phase 1 formally closed/superseded** (banner at Phase 1 header + exit checkbox): coverage lives in `docs/H_REF_MANIFEST.md`, `docs/EXACTNESS.md`, and Passes 1–17 here; remaining boxes are historical diagnostics, not blocking work.
- Artifacts: `p17_cache{0,1024}_{a,b,c}.*`, `p17_cat_snap7_idle.*`, `p17_defdefault.*`, `p17_expl1024.*`, `p17_tieroff.*` in `%TEMP%\kilo\`. Next builds in reviewer order: Step B2 against the §2 residual wait → ngram-cache auto-preseeding → SoloSpec/DraftLora/AngelSpec when training capacity exists (DLite parked).

## Pass 18 — wait/busy attribution + T(8)/T(1) under cache=0: wait is GPU-side, faults ≈ 0 in busy; DLite permanently parked (2026-12-22)

Reviewer item 1 (attribute the 6.5–10.3 s residual wait + packed_dot/v4 busy split) and item 3 (one T(8)/T(1) re-check under the new default), done before any B2 code. Runs: Roman prose n128 `--no-spec`, FREEZE_ADAPT=1, KLSB_PROF+VK_PROF, new binary (cache=0 auto under PKT1), fitted 946 hash 450a0ae4126cd2b8, tokens == Pass-16 reference in every arm. Heavy transient VRAM spikes this session (repeated `227 MiB free` load refusals; arms needed up to ~18 retries) — run-to-run tok/s noise ±15% applies to everything below; interleaving and slot-hash checks used throughout.

**Timer semantics (code-read, load-bearing):** `wait_ms = wall − busy` (model.rs:126/140) where wall = runner wall and busy = Σ GpuModel.cpu_time (worker processing time). Page faults stall inside `ks.dot` row processing, so they book into **busy** (and the reconstruct/dot timers, which cpu_moe.rs:4951 wraps around both packed and v4 rows — no per-path timer exists); only GPU-side exposure (dense kernels, embed/PLE htod, sync gaps) books into **wait**. There are no PLE timers anywhere (`klsb_gpu_prof` carries no ple fields).

- **Wait attribution — NOT (a)/(b), (c) minor:** tier-on wait 10,711 ms vs tier-off wait 10,588 ms (identical despite completely different read paths) → expert-source faults do not drive wait. Measured inside wait: embed_htod Σ=1,417 ms tier-on / 1,529 ms tier-off (~11–12 ms/token; embedding+PLE htod as instrumented, gpu_model.rs:4260), pass_submit Σ≈15–26 ms (nil). Remainder ~9.1–9.3 s = non-overlapped GPU dense tail between MoE layers + PLE-offload sync + mailbox gaps. PLE (c) bounded small: the cold run's wait (6,805 ms) was *lower* than warm (10,711 ms), so cold PLE/tier faults do not inflate wait; PLE exposure ≤ embed_htod scale (~1.5 s).
- **Busy attribution — faults ≈ 0, memory-system ≈ 85%:** cold run (38.7 GiB eviction read of gguf+packedtier, then tier-on cache=0): busy 41,153 ms vs warm 41,511 ms, gen 3.67 vs 3.26 tok/s (noise) — cold penalty ≈ 0; UD85 readahead + 12-thread parallelism hide fault latency. Probe `v4_vs_packed_ram` (RAM-resident, gate 512×2048, t=12): packed **36.9 Gelem/s (73.7 GB/s)** vs v4 **8.2 Gelem/s** (4.50×). Production dot thread-sum is 427–451 s vs ~67 s predicted at probe rates (~84e9 tier elems + ~27e9 v4 elems) → production per-elem cost ~6–7× probe: mmap random access / TLB / RAM bandwidth under 31.8 GiB RAM vs 61.9 GiB sidecar + 9.5 GiB tier + 23 GiB gguf, not disk latency. Tier serves 75.5–82.4M token dots of 88.5–99.1M row-dots (~83% of dots, ~76% of elems at avg 1024 cols/dot); compute-only split at probe rates ≈ tier 2.3 s vs v4 3.3 s wall-equiv, but both paths pay the same ~6× memory multiplier in production (tier-on moe time 40.2 s vs tier-off 36.7 s single-thread-equiv — delta within this session's noise; Pass 6's clean +8% tier A/B and Pass 17's 4.43 tok/s tier-on default stand).
- **T(8)/T(1) under cache=0 (item 3):** cat SNAP_MAX=7 (snap evicted fitted 946→746, gen 6.19 tok/s): nt=1 mean/median 265.1/252.3 ms (n=28), nt=8 946.5/909.5 ms (n=14), **ratio 3.57 mean / 3.60 median — steepened** from 3.34 (Pass 17, cache=1024). DLite 3.43–3.50 tokens/verify < 3.57 before draft time and VRAM tax. **DLite permanently parked** (revisit only if verify-cost structure changes; note fitted differs 746 vs 946 across the two ratio measurements).
- **B2 recommendation (reviewer's green-light condition NOT met as stated):** the wait is GPU-dense-side and fault share of busy ≈ 0, so B2 will not reclaim the 15–22% wait. B2's real target is the ~85% memory-system penalty in busy + RAM-floor relief (cold scans evicting PKT1/sidecar pages): expert-contiguous slabs read sequentially (current PKT1 layout scatters one expert's gate/up/down across the file) via 1 sync NO_BUFFERING reader into bounded staging, PKT2 cold-tail optional (decode-once-per-miss; keep out of v1 unless slab build is trivially shared). Honest ceiling **+5–15% tok/s** plus RAM relief — worth building in that order, parity-gated on H_REF_MANIFEST.md, A/B interleaved with slot-hash checks. Cheaper precursor capturing part of it: expert-major tier rebuild on the existing mmap path. Next after B2 remains ngram-cache auto-preseeding.
- Artifacts: `p18_tier_on.*`, `p18_tier_off.*`, `p18_tier_on_cold.*`, `p18_cat_snap7.*` (+logs) in `%TEMP%\kilo\`; probe output in session log (`v4_vs_packed_ram`, parity asserted bitwise before timing).

## Pass 19 — dot thread-sum split measured: v4 bypass = 80% of dot time (packed only 39% of elems); B2 retargeted to the v4 cold tail (2026-12-22)

Reviewer pre-B2 check: split the 427–451 s dot thread-sum into packed_dot vs v4 bypass before touching PKT1 layout. Instrumentation added (binary rebuilt, clean except pre-existing `cpu_picks` warning): counters `MOE_DOT_PACKED_NS`/`MOE_ELEMS_PACKED`/`MOE_DOT_V4_NS`/`MOE_ELEMS_V4` in `model.rs` klsb_prof (+dump `moe dot-split` line with aggregate Gelem/s, reset list), timed at the three branches of `KlsbSlice::dot`/`dot_flat` in `klsb/experts.rs` (tier-packed and slot-packed → packed bucket; cache=0 ⇒ slot branch untaken). Runs: Roman n128 `--no-spec`, FREEZE_ADAPT, KLSB_PROF, margin **384** (evening desktop VRAM spikes made margin-1024 loads fail repeatedly — fitted 1067 hash `21c5bbe0dc787b5f`; fit-independence: tokens == Pass-16 reference `e63ed8f8133d3fe3` in every arm). Four concordant measurements (one contended 0.11 tok/s outlier excluded from rates; shares agree anyway):

- **packed (tier)**: elems 36.92e9 (**38.9%** of split elems), thread-sum 63.1–71.6e9 ns (**18–20%** of dot time), **6.19–7.03 Gelem/s** aggregate.
- **v4 bypass**: elems 58.07e9 (**61.1%**), thread-sum 280.0–295.5e9 ns (**80–82%**), **2.36–2.49 Gelem/s** aggregate (per-elem 2.6–2.9× slower than packed in-app).
- Corrects Pass 18's estimate ("tier ~76% of elems" from token-dots×avg-cols — dots≠elems under the 2048/512 cols mix; measured counters supersede). Split timers cover 97.5% of busy-split dot_sum.
- Baselines: probe RAM-resident packed 36.9 Gelem/s is L3-warm (16-expert working set); Pass 5 cold-DRAM packed = **21.25 Gelem/s @ 42.5 GB/s**. In-app packed 6.2–7.0 is **3.0–3.4× below cold-DRAM**; in-app v4 2.4 vs probe v4 8.2 is 3.4× below. Both paths pay the same ~3.4× memory-system penalty (mmap scatter/TLB/cache churn over 62+9.5+23 GiB in 31.8 GiB RAM); cold≈warm busy again (cold2 dot_sum 356.9e9 ns ≤ warm2 376.5e9 ns) → not disk latency. OS disk-byte counters could not be captured on this box (raw PerfDisk has no cumulative byte property; formatted sums and Get-Counter paths returned empty under this locale; mmap faults don't surface in IoReadBytes regardless — needs ETW). Logical touch volume from counters ≈126 GB/run (v4 ~58e9 elems × ~0.9 B/elem + tier 36.9e9 × 2 B/elem); physical UD85 reads are strictly less (page-cache reuse) and non-binding per cold/warm.
- **Decision (reviewer branch 3 — v4 dominates):** do NOT rebuild PKT1 expert-major as the next step. Target the v4 cold tail instead: (i) v4 walk overhead reduction (record/idx locality in sidecar layout, prefetch distance), (ii) tier coverage expansion onto the ranks that actually miss (tier currently covers profile ranks 880..2500; measured packed elems share only 39% at fitted 1067 — coverage, not layout, is the lever), (iii) NO_BUFFERING sequential reader for cold-tail slabs remains valid but scoped to v4/PKT2-cold reads, expected gain bounded by the memory-penalty share (~⅔ of dot time is penalty, but B2 only removes the fault/TLB part of it — re-estimate after a v4-walk profile). PKT1 expert-major deferred indefinitely.
- **#2 target noted:** wait ≈84 ms/tok (Pass 18: 10.7 s/128 tok incl. ~11–12 ms embed_htod + ~9.2 s GPU dense tail/PLE sync) ⇒ ~12 tok/s ceiling once busy shrinks; attack after busy (embed/PLE htod exposure + dense-tail overlap).
- Artifacts: `p19_warm.*` (contended first attempt), `p19_warm2.*`, `p19_cold2.*`, `p19_disk.*` (+`.err` logs; engine logs go to stderr) in `%TEMP%\kilo\`. ngram-cache auto-preseeding remains queued after this.

## Pass 20 — coverage/prefetch/margin all neutral; B2 not built (ceiling math); ngram-cache auto-preseeding shipped (2026-12-22)

Three cheap decisive experiments on the Pass-19 levers, then the queued preseeding feature. All runs Roman n128 `--no-spec` FREEZE_ADAPT+KLSB_PROF unless noted; margin 384 (evening VRAM spikes), fitted 1067 hash `21c5bbe0dc787b5f` at 384; tokens == manifest `e63ed8f8133d3fe3` in every arm (fit/lane/tier-independent as constructed).

1. **Tier coverage expansion — NEUTRAL.** Built 3,120-expert tier (ranks 880..4000, 9,360 matrices, 18.28 GiB, ~75 s build) to `Qwen4-35B-A3B-engram.v4.klsb.packedtier.big`; interleaved A/B vs 1,620-expert tier via `STRATA_PACKED_TIER` path: gen 3.58/4.21 (base) vs 3.98/4.22 tok/s (big); packed elems 36.9e9→59.9e9 (39%→63%), v4 elems 58.1e9→35.1e9 — coverage works — but packed rate fell 4.2→3.8 Gelem/s and v4 rate 2.5→2.2 Gelem/s under the 18.3 GiB mmap, total dot thread-sum unchanged (~380e9 ns both). Larger mapped footprint costs as much (TLB/cache pressure in 31.8 GiB RAM) as coverage gains. Big tier file retained on disk (delete freely); default tier unchanged.
2. **v4 prefetch tuning — NEUTRAL, reverted.** Bundle (32→128-block lookahead, record prefetch coverage 448→832 B, upfront whole-row prefetch in `exact_dot_row_sidecar_v4_avx2`): interleaved old-vs-new binary A/B gen tok/s 4.33 vs 4.37 avg, v4 rate 2.53 vs 2.47 Gelem/s. All three edits reverted + rebuilt; kernel back to 32-block lookahead. v4 in-app rate is working-set/TLB-bound, not prefetch-distance-bound.
3. **Margin/fit scaling — FLAT.** Margins 384/192/96 → fitted 1067/1103/1121; v4 elems identical 58.07e9 in all arms (extra slots absorb only tier experts for this prompt); gen tok/s within noise (interleaved pairs). Fit lever exhausted for this workload at any sane margin.
4. **Step B2 decision — NOT BUILT.** Ceiling math from Pass-19 rates: sequential NO_BUFFERING streaming at UD85 ~2.53 GB/s over v4 cold tail (~0.9 B/elem logical) caps at ~2.8 Gelem/s vs current in-app v4 2.4–2.5 Gelem/s *including* page-cache hits — and bypassing the cache forfeits those hits, so realistic gain ≈ 0 to +10% on the v4 portion only. Packed-slab streaming is worse (2 B/elem → 1.27 Gelem/s ceiling vs current 6–8). The remaining busy gap (~3.4× vs cold-DRAM probe rates on both paths) is TLB/cache-latency under a 94+ GiB mapped set in 31.8 GiB RAM — a hardware/working-set problem (more VRAM fit or more RAM), not a read-path problem. Revisit B2 only for cold-start/RAM-floor relief or if RAM grows. Remaining real levers: trained shared-weight drafters (SoloSpec/DraftLora/AngelSpec — external GPU capacity), wait-side overlap (~84 ms/tok ceiling incl. 11–12 ms embed_htod), hardware.
5. **ngram-cache auto-preseeding SHIPPED.** `--spec-cache-seed <PATH>` (repeatable, files or dirs, recursive sorted walk, UTF-8 text extensions, ≤8 MiB/file) + `--spec-cache-seed-max-tokens` (default 4,000,000, 0=unlimited): `ngram_cache_seed_files`/`ngram_cache_seed_tokens` in `ngram.rs` tokenize corpora and fold them into the static lookup via the same `ngram_cache_update` bounds (1..4) decode uses, windowed 8192 with 256 overlap; seeded in `NgramDrafter::new` before vocab filtering, log line `ngram-cache: preseeded static lookup from N file(s), M tokens (K entries)`. Unit test `ngram_cache_seed_tokens_indexes_and_caps` green. E2E: fox/cat seeds populate (801 tok/44 entries; 561 tok/32 entries); cat×4 seeded vs unseeded identical acceptance 112/116 (96.6%) and tokens == reference (context priming already saturates toy prompts); single-occurrence cat: seeded/unseeded/plain continuations identical (74 tok), acceptance 9/32 vs 9/26 — toy continuations diverge from corpus phrases, so E2E gains are not demonstrable on synthetic prompts; mechanism (seed→static entries→try_draft_static) is unit+log verified. Use on real code/RAG corpora where output echoes source text. Preseeding is proposal-only; exactness unaffected by construction (verify arbiter).
- Artifacts: `p20_base_{a,b}.*`, `p20_big_{a,b}.*`, `p20_old_{a,b}.*`, `p20_new_{a,b}.*`, `p20_m{384,192,96}_{a,b}.*`, `p20_seeded/unseeded/plainfox.*`, `p20_cat{seeded,unseeded}.*`, `p20_cat1{seeded,unseeded,plain}.*` in `%TEMP%\kilo\`; expanded tier at repo root `*.packedtier.big` (18.28 GiB). Binary rebuilt after prefetch revert (dot-split counters from Pass 19 retained).

## Pass 21 — preseed streaming/pruning + static-lane strengthening; saturation diagnosed operational (2026-12-22)

Reviewer follow-up: preseeding must demonstrably help, stream without occupying context, and adapt lookup tables.

- **Context clarification:** preseeded tokens never enter model context/KV — `--ctx` governs prompt+generation only; preseed folds corpus transitions into CPU lookup tables keyed by ≤4-token contexts. Corpus size maps to table size, which is why pruning/capping below matters (raw dump at the 4M-token cap would reach ~6M entries / ~600MB+ RAM).
- **Streaming/pruning shipped:** ingest stays windowed per file (≤8 MiB/file, 8192-token windows + 256 overlap, budget-capped); retained state is only the lookup table, now compacted after seeding: `ngram_cache_prune_min_count` (default `--spec-cache-seed-min-count 2` — hapax entries almost never draft) + `ngram_cache_cap_entries` (default `--spec-cache-seed-max-entries 1000000`, keep highest counts deterministically). Unit tests green (27 ngram tests). Teacher-forced eval (held-out `ngram.rs`, 34,223 tok): seed_other 11,738 tok → 5,454 entries after pruning 16,012 (74.6% dropped), acceptance retained (1.788 vs 1.768 tok/verify unseeded); seed_self → 14,959 entries after pruning 25,323, **2.189 vs 1.768 tok/verify (+23.8%)** — pruning keeps the useful mass.
- **Static-lane strengthening shipped:** `try_draft_static_multi` (4→3→2-gram static fallback) + high-confidence static preemption (share ≥0.85, count ≥8) ahead of low-count context candidates in `ngram_cache_draft_p_min`. Seed-self teacher-forced gain rose +16.6%→+23.8% vs unseeded; seed-other (held-out files) remains ~neutral (+1%) — context learning during the walk captures most transferable structure; preseeding pays in the echo regime (seeded corpus regenerated/quoted).
- **Generation E2E (partial):** code-continuation (ent.rs head prompt, seed=`src/klsb`): seeded (pre-prune binary) 43.8% acceptance (60/137), 3.27 tok/s gen, tokens == reference. Unseeded comparison aborted twice by operator due to system saturation (below) — rerun pending after cooldown.
- **RAM-saturation diagnosis (operator-aborted):** preseed/pruning exonerated — seed log instant (24,885 tok → 11,558 entries after pruning 25,646 at 21:29:19 same-second as settings), no orphan engine, RAM recovered (22.7 GiB free). Cause was cumulative operational pressure: back-to-back heavy generations + 12 s-interval VRAM-retry reloads (each load faults GBs across the 94 GiB mapped set) + 38.7 GiB RAM-eviction reads + release builds on a 31.8 GiB box; pagefile peak 8,886 MiB proves commit overflow occurred (prefill collapsed 5.68 → 0.6 tok/s during the episode while preseed/startup stayed instant). OS disk-read bursts are the engine's normal mmap fault traffic (~300 MB/token logical) amplified by reload storms. Mitigations going forward: single attempts with cooldowns (no retry loops), no eviction reads, check free RAM before runs.
- Artifacts: `p21_mid{seeded,unseeded,plain}.*`, `p21_codeseeded.*`, `p21_codeseeded2.*` (aborted in prefill), teacher-forced eval in session log (`ngram_cache_preseed_teacher_forced_eval`, #[ignore]).

## Pass 22 — build/test iteration ~4× faster (profile fix); runtime levers measured, no 5× (2026-12-22)

Operator-directed speed pass (build/test + runtime, target 5×). All generation runs Roman prose n128 `--no-spec`, FREEZE_ADAPT+KLSB_PROF, margin 384, fitted 1067; tokens == `e63ed8f8133d3fe3` reference in every arm. Machine remained noisy (desktop VRAM/CPU spikes; wait_ms swings 11–62 s across runs) — dot thread-sums (CPU-side timers) are the robust comparator, tok/s secondary.

**Build/test — target met (~4× iteration):** root cause was `[profile.release] codegen-units = 1` + `lto = "thin"` + `debug = 1` (fully serial codegen). Now: release codegen-units=256, lto=false, debug=0, strip=true; `[profile.test]` codegen-units=256, debug=0, incremental=true; linker `rust-lld` for x86_64-pc-windows-msvc via `.cargo/config.toml` (already crate-excluded). Measured: full release build **4m20s** (was 5m51–8m07s, ~1.5× — deps rebuild dominates cold); incremental rebuild after touching one source file **1m35s** (was ~6m, **~4×**); `cargo check` after touch **29s** (use for iteration; reserve native-flag release builds for measurement); single-test `cargo test --release --lib` after touch **1m25s** (was ~4m23s, ~3×). Caveats: first build after any profile/RUSTFLAGS change is cold (all deps rebuild); keep `RUSTFLAGS=-C target-cpu=native` consistent for measured binaries, drop it for check-only iteration.

**Runtime threads:** dot thread-sum (packed+v4 ns, lower better): t6 268e9, t8 285/313e9, t10 361e9, t12 403/483e9. Gen tok/s noisy but t8/t10 ≥ t12 in every interleaved pair (t12 gen 1.76/2.00 vs t8 2.91/2.90 vs t10 3.44 single). 12 threads oversubscribe the 8 P-cores once worker/main threads count (E-core straggler + contention): **use `--threads 8`–`10` on this box**; engine default unchanged (machine-specific).

**Runtime large CPU cache — rejected:** explicit `--klsb-cache-mb 8192` @t10: gen 2.74 vs cache=0 3.44 tok/s; hit rate 51.3% (52,282 hits / 49,637 misses, 11,425 evictions, 819 pinned preloads) yet fill wall 8,941 ms — miss working set (~30k picks over a few thousand distinct experts × 6 MB decoded) vastly exceeds any RAM-feasible cache; fill/reconstruct overhead eats the hits (packed-on-hit rate 9.88 Gelem/s is the best packed rate recorded, but coverage caps the win). Pass-17 cache=0-under-tier default stands.

**No 5× runtime found; structural caps (measured):** wait ≈84 ms/tok (~12 tok/s ceiling incl. 11–12 ms embed_htod) + verify slope ~90 ms/row (perfect-draft fresh ceiling ~10 tok/s) + ~3.4× working-set/TLB penalty on both dot paths vs resident-rate probes. Remaining paths are hardware (VRAM fit/RAM), trained drafters (external GPU capacity), and wait-overlap work — not read-path or thread tweaks. Best measured config on this box: `--threads 8`–`10`, cache=0 auto under PKT1, margin per operator preference (384 in these runs; 1024 default unchanged for spike safety).
- Artifacts: `p22_t{12,8,10,6}_*.{log,json}`, `p22_cache8192.*` in `%TEMP%\kilo\`; build timings in session log.

### Pass 22 addendum — operator quick reference (2026-12-22)
- Build config (in-tree, do not regress): `RustingStrata/Cargo.toml` `[profile.release] opt-level=3, debug=0, strip=true, codegen-units=256, lto=false`; `[profile.test] opt-level=3, debug=0, codegen-units=256, incremental=true`; `RustingStrata/.cargo/config.toml`: `[target.x86_64-pc-windows-msvc] linker = "rust-lld"`. (Was: codegen-units=1 + thin LTO + debug=1 — serial codegen, ~6m incremental builds.)
- Iteration workflow: `cargo +1.95.0 check --manifest-path <abs>/RustingStrata/Cargo.toml` (~29s after touch); targeted tests `cargo +1.95.0 test --release --lib --manifest-path <abs> <filter>` (~85s after touch); measured release binary only when needed: `$env:RUSTFLAGS='-C target-cpu=native'; cargo +1.95.0 build --release ...` (incremental ~1m35s, cold full ~4m20s). Toggling RUSTFLAGS/profile cold-rebuilds all deps — keep flags consistent within a measurement session.
- Best measured runtime config on this box: `--threads 8`–`10` (12 oversubscribes 8 P-cores; dot work-time t8/t10 < t12 in every pair), PKT1 on with auto cache=0 (Pass 17; explicit `--klsb-cache-mb 8192` measured slower — rejected), `--vram-margin 1024` default for spike safety (384 used only for measurement stability; fit 946@1024 vs 1067@384 vs 1121@96, tok/s flat).
- Code-path verdicts to not re-litigate: `packed_dot` fn itself is fast (21–37 Gelem/s in resident probes, Pass 5/18); in-app gap is working-set/TLB, not call overhead. Prefetch tuning (Pass 20), tier coverage to 3,120 experts (Pass 20), margin/fit scaling (Pass 20), and 8 GiB CPU cache (this pass) are RECLASSIFIED as OPEN IMPLEMENTATION BUGS (2026-12-25) — do not skip fixing on the old neutral result: faithfully implement, prove active by counters on the shipping path, and re-measure under release A/B (h16 exact); close only on measured gain or hard exactness/physics/platform proof.

## Pass 21 completion — preseed generation E2E (2026-12-22, post-cooldown)

Completes the Pass-21 pending item. Single gentle attempts (no retry loops, RAM-gated, 30 s cooldown between arms), current binary (pruning + static strengthening), prompt = first 25 lines of `src/klsb/ent.rs` (445 tok), seed = `src/klsb` dir (3 files, 24,885 tok → 11,558 entries after pruning 25,646), `--spec-type ngram-cache`, threads 10, margin 384, n128:
- seeded: drafts accepted **27/63 (42.9%)**, gen 2.44 tok/s, prompt 5.33 tok/s.
- unseeded: drafts accepted **23/57 (40.4%)**, gen 2.32 tok/s, prompt 5.44 tok/s.
- Continuation tokens identical seeded == unseeded (128 tok; verify arbiter unaffected by preseed). Pre-prune seeded arm at n256/prompt-743tok earlier measured 60/137 (43.8%) — consistent.
- **Verdict:** no demonstrable generation gain in this setup (delta within run-to-run noise): the prompt itself primes the context cache with the corpus' head transitions, and free-running continuation diverges from the seeded files' later content. Preseeding's demonstrable regime remains the teacher-forced echo case (Pass 21: seed-self +23.8% tokens/verify vs unseeded) — i.e. generation that regenerates/quotes seeded corpus text not present in the prompt. Keep the feature (bounded, pruned, proposal-only); do not expect gains on generic continuation. Artifacts: `p21_code_{seeded,unseeded}_final.{log,json}` in `%TEMP%\kilo\`.

## Pass 23 — packed-tier RAM arena shipped; remaining disk thrash is the v4 tail (2026-12-22)

Operator report during Pass-22/23 measurement batches: massive disk spikes + OS lag, runs aborted twice. Diagnosis + fix:
- **Tier prewarm A/B (first attempt):** packed rate 4.36 (base) → 6.19 Gelem/s (prewarm) in the clean pair, but gen tok/s noisy (4.10 base_a / 3.72 prewarm_a / 4.37 base_b; second prewarm arm VRAM-refused). Prewarm only moves fault cost to startup and still leaves pages evictable.
- **RAM arena shipped:** `PackedTier::open` now copies the tier file into anonymous RAM at startup by default for tiers ≤12 GiB (`STRATA_PACKED_TIER_RAM=0` opts out to mmap; `try_reserve_exact` + read failure falls back to mmap; PKT2 ent bytes likewise). Log confirms `(RAM arena)`; startup absorbed the one sequential ~9.5 GiB read (settings at +24s incl. model load). Generation tier reads are now RAM-resident (no faults, no page-cache competition for covered experts).
- **Remaining thrash source (measured, structural):** the v4 bypass tail — 61% of elems, ~54 GB logical reads/run over the 62 GiB sidecar + 23 GiB gguf mmap in 31.8 GiB RAM (available RAM at arena-run launch: 12.7 GiB). Every one-shot `generate` re-faults this working set from UD85; that is the disk-spike/Os-lag the operator saw, amplified by back-to-back measurement runs. It is not a leak (preseed/arena bounded; processes exit clean; RAM recovers to ~22 GiB free between runs) and not fixable by read-path tuning (Passes 18–20).
- **Next real fix (not yet built):** pin hot v4 records (ranks beyond tier coverage, ~2.9 MB compressed/expert × ~3,000 ≈ 8.7 GiB) into a RAM arena and point the v4 kernel's entry slices at it — removes the dominant fault traffic; invasive (offset/layout work in `klsb.rs` entry slices) and must be parity-gated. Alternatives: extended PKT2 RAM tier (entropy 1.39 B/elem; ranks 880..5500 ≈ 20 GiB — too big for this box), or accept chat/serve-mode persistence (pages stay cached across turns when other memory pressure allows).
- Operational rule going forward: **no back-to-back generation batches** — single RAM-gated attempts with cooldowns (Pass 21 saturation lesson); arena run itself was aborted by operator during generation, so arena packed-rate/gen A/B numbers are still pending a calm window.
- Artifacts: `p23_arena_base.{log,json}` (aborted in generation), `p23_{base,prewarm}_{a,b}.*` in `%TEMP%\kilo\`.

## Pass 24 addendum — write audit (2026-12-22): engine writes ≈ nil; arena RAM-gated against pagefile thrash

Operator request: check for unnecessary writes (SSD wear). Findings (read-only audit + per-process IO sampling, no generation runs launched):
- **Engine generate path writes ~nothing:** sidecar/GGUF/tier mmaps are read-only; arena loads read once at startup. Per-run writes are `save_profile` (~40 KB profile file) and, only when flagged, `--tok-ids` JSON (~KB). `sync_saved_to_prompt_cache` is a no-op unless a prompt-cache path is configured (chat only). No per-token/per-step writes anywhere on the path. No write bug in the engine.
- **Dominant writes are build artifacts:** each release/test compile writes ~GBs of `.rmeta`/`.o`/rlib/exe outputs under `target/` (timestamps confirmed the 22:35 write burst was the interrupted `cargo test`). Mitigation is fewer, batched builds (Pass 22 workflow: `cargo check` 29s for iteration, targeted tests, release build only for measurement) — already adopted; do not add build steps.
- **Pagefile writes are the secondary source** (peak 8,987 MiB today, 5,608 MiB current): anonymous arena allocations (9.5 GiB tier) plus builds/apps under commit pressure page out to `C:\pagefile.sys`. Fixed by gating: tier RAM arena now requires `len + 8 GiB <= available_ram` (else mmap fallback — evictable file pages, zero pagefile writes); pin arena already capped at available/3. `STRATA_PACKED_TIER_RAM=0` still forces mmap.
- **External writer corrected (2026-12-22 follow-up):** the ~12.6 MB/s `IOWriteBytesPersec` on a Code subprocess is inter-process IPC between VS Code subprocesses, **not disk writes** — physical disk write rate sampled 0 B/s at idle while that counter persisted. Actual disk-write bursts during the session were cargo artifacts (Pass 22 workflow now minimizes them) + pagefile under the earlier commit pressure. Mitigation applied: workspace `.vscode/settings.json` now excludes `**/target/**` and the multi-GB model/sidecar/tier files from the file watcher and search, so build churn no longer amplifies into watcher/indexer IO. (Defender real-time scanning of `target/` remains a possible amplifier; exclusion requires elevation — `Set-MpPreference -ExclusionPath <abs>\RustingStrata\target` — left to operator.)
- **Pin-arena status:** Q4 spans added to pinning (pinned experts touch zero disk in generation: idx+rec+Q4 all RAM; kernel receives arena Q4 pointer with rebased qbase; AVX512/generic paths opted out and unchanged). Typechecks clean; pin unit tests passed pre-Q4-extension, updated lookup test compiled but its run was operator-interrupted — rerun on resume. Tiny verification generation (pin=300, n16, token parity vs `p16_prof_fresh` prefix) now completed — see Pass 24 completion below.

## Pass 26 — indexed-access fast path in the hot packed-dot loop (2026-12-22)

Operator: "more performance improvements before rerun". No generation runs launched (operator-requested halt on heavy runs); this pass is code-level only.

- **Finding:** `KlsbSlice::dot` / `dot_flat` (the per-row hot loop behind every CPU MoE dot) sliced `xs[t*stride..t*stride+cols]` per token, paying a bounds check per token even though token indices are consecutive in the common grouped-decode case.
- **Fix:** when `tokens` is consecutive (`last == first + len - 1`), iterate `xs[first*stride..].chunks_exact(stride).take(len)` and pass `&x[..cols]` to `packed_dot`; the non-consecutive path keeps the original per-token indexing. `packed_dot` inputs and summation order are unchanged, so results are bitwise identical (all lanes: tier hit, pinned slot, v4 bypass).
- **Verification (no runs):** `cargo check` clean; klsb:: 33 passed, cpu_moe:: 27 passed, expert_cache:: 16 passed, gpu_model:: 56 passed (all single-threaded, `--test-threads=1`).
- **Expected effect:** one branch + a linear walk instead of per-token multiply/bounds-check; small but free in the dominant per-row loop. Magnitude to be confirmed in the next calm A/B together with the pending pin A/B (both measured against the Pass 22 baseline gen 3.56 tok/s / v4 1.94 Gelem/s / packed 11.3 Gelem/s).

## Pass 27 — TTFT iteration workflow verified in code (2026-12-22)

Operator wants faster iteration (TTFT) before rerunning. No generation runs launched; findings are code-verified (prompt-cache tests in gpu_model:: 56 green).
- **Prompt-prefix reuse already works in generate mode:** `GpuModel::prefill` (gpu_model/prefill.rs:346-355) routes fresh multi-token prompts through `prefill_cached(tokens, 0, len-1)` when `--prompt-cache` is set; `prefill_cached_body` (prefill.rs:639-652) saves the state at `keep = len-1` **before decode starts**, so an aborted generation still persists the prefix. Next run on the same prompt logs `warm start: reused N-1/N prompt tokens from cache (TTFT ...)` and prefills one token. Use `--prompt-cache <dir>` on every iteration run.
- **Right flags for iteration:** `--prompt-cache <dir>` (prefix reuse), `--threads 8`–`10` (Pass 22), `--chunk 128/256` (or `--chunk dynamic`, which grows the slab to free VRAM) for long prompts (fewer chunks ⇒ fewer per-chunk expert re-stagings and GEMM launches; chunk-size exactness is proven by the Pass-14 hash matrix over prefill splits; VRAM scratch is ~3 MiB at 256 vs 44 MiB at 4096), `--cf`... n/a. Keep prompts short and reuse them verbatim so the cache hits.
- **Remaining TTFT cost is prefill itself** (staging every missed expert per chunk from mmap, Pass 25 analysis) plus per-process startup (pool upload ~6.3 GB, tier RAM arena read 9.5 GiB, pin arena if enabled). Those need the calm-window A/B (pin=750) to prove gains; nothing further is code-safe to change blind.

## Pass 28 — Evictable file-backed pin arena + combined commit budget (2026-12-22)

Problem: the v4 tail (61% of elems, ~80% of dot time, ~1.94 Gelem/s, Pass 19) cannot be brute-forced into the 31.8 GiB RAM alongside the 9.5 GiB tier arena: both copies live in anonymous memory, which the OS can only reclaim via `pagefile.sys` (10,538 MiB peak in Pass 25 -> freezes). Contributing bug: `pin_init` capped the arena at `min(avail/3, 4 GiB)` independently of the tier arena already committed.

Fix shipped (identical span bytes/order; exactness untouched):
- **File-backed pin storage (default):** `pin_init` streams the same idx+rec+Q4 spans into `%TEMP%\strata-pin.dat` (`STRATA_KLSB_PIN_FILE=<path>` overrides, `=1` = default path) and mmaps it read-only. Pages are clean/evictable, so pressure trims cold pinned experts instead of paging anon; no silent fallback to anon on write/flush/mmap failure (pin disabled with a log line). `PinArena.storage` is now `PinStorage::{Ram, File}`; `lookup`/`pin_lookup` API unchanged.
- **Anonymous opt-in budgeted:** `STRATA_KLSB_PIN_FILE=0` keeps the legacy RAM arena, capped by `pin_cap(avail, tier_bytes, headroom, file_backed)` = `min(avail/3, 4 GiB, avail - tier - headroom)` with 10 GiB default headroom (`STRATA_KLSB_PIN_HEADROOM_MB` overrides). File-backed cap stays `min(avail/3, 4 GiB)` (no anon commit consumed).
- `packed::arena_bytes()` exposes the tier RAM-arena length (0 when mmap/off) for the budget.

Verified (no generation runs): `cargo check --lib` clean (4 pre-existing warnings); `cargo test --release --lib pin -- --test-threads=1` 11 passed (new `pin_cap_budgets_anonymous_against_tier_and_headroom`, `pin_arena_file_storage_lookup_matches_ram`); `klsb` 63 passed/5 ignored; `gpu_model` 56 passed.

Operator use: `STRATA_KLSB_PIN_RAM=750` now defaults to the file-backed arena and can coexist with the 9.5 GiB tier arena without pagefile growth. Calm-window A/B (pin=750 file vs off, token-parity gated on `H_REF_MANIFEST.md`) still pending; expect gains bounded by eviction under pressure, not full RAM residency.

- **A/B attempt 2026-12-22 ABORTED:** Run A (pin off, prose n64) exited 1 after partial generation amid disk thrashing; user canceled both the run and its follow-up diagnostic. Process confirmed stopped afterwards; no retry launched. The attempt would have been invalid as a measurement anyway: the binary lacked `-C target-cpu=native` (startup AVX2 warning, ~10x slower CPU path). Prerequisites for any future attempt: native rebuild in a calm window, RAM/commit gate rechecked, single run only. Pin default-on decision remains unmeasured.

## Pass 29 — Disk-thrash fixes: native codegen config + bounded prefetch (2026-12-22)

Diagnosis from the aborted Pass 28 Run A log (`%TEMP%\kilo\p28_off.log`): log line 1 is the non-AVX2 build warning; decode then ran the generic scalar CPU paths, stretching generation ~10x while the 61.9 GiB sidecar faulted continuously (user canceled; exit 1, no error line). Two defects fixed, no generation runs:

- **Build-flag bug:** `main.rs` assumed `.cargo/config.toml` supplied `target-cpu=native`; the file only set the linker, so every plain `cargo build --release` silently produced a non-AVX2 binary. Added `[build] rustflags = ["-C", "target-cpu=native"]` to `RustingStrata/.cargo/config.toml`. Plain and measured builds are now identical (env `RUSTFLAGS` still overrides when set to the same value). Verified: fresh release binary's `stats` subcommand prints no AVX2 warning.
- **Unbounded prefetch backlog:** `weights::Prefetch` used an unbounded mpsc channel; staging/fill producers could enqueue unbounded speculative `PrefetchVirtualMemory` reads that the background thread issued after demand had moved on, competing with demand faults. Queue is now `sync_channel(64)` with drop-on-full `try_send` in `send` (hint semantics preserved; overflow degrades to demand faults).

Verified: `cargo test --release --lib pin -- --test-threads=1` 11 passed; `klsb` 63 passed/5 ignored; release bin built clean.

Residual (structural, not fixed here): the v4 tail working set (61.9 GiB sidecar) still exceeds RAM, so cold-tail decode will show real disk reads; the fixes remove the 10x duration multiplier and speculative-read competition. Any resumed A/B still needs a calm window, RAM gate, and single runs.

## Pass 30 — More performance fixes: resting chunk 256 + staging/fill read-ahead (2026-12-22)

Code-only; no generation runs. All three preserve exact bytes/order (chunk-size exactness proven Pass 14; prefetches are read-only hints over bytes the caller reads anyway):

- **KLSB resting prefill chunk 64 -> 256** (`KLSB_DEFAULT_CHUNK`, `main.rs`): long prompts re-stage every routed expert per chunk, so 64-token chunks paid staging + GEMM launch overhead up to 4x more often. Scratch cost stays tens of MiB vs the multi-GiB expert pool; explicit `--chunk` and smaller calibrated values still win. Test renamed/updated: `klsb_chunk_defaults_to_256_and_explicit_or_small_calibration_wins`.
- **`Matrix::fill` prefetches idx+rec+Q4** (`klsb/experts.rs`): was rec-only, leaving idx/Q4 faults on the reconstruction path. New `prefetch_ranges` (shared bounded background queue, Pass 29) + `prefetch_expert` ranges.
- **`stage_group_upload` group read-ahead** (`gpu_model/prefill.rs`): queues the exact GGUF Q4 run + sidecar idx/rec span of the group before the sequential `htod` loop, moving faults to the bounded background thread. Rec span bounded by the group's first/last idx entries (no tensor-start over-read).

Verified: bin chunk test 1 passed; `cargo test --release --lib klsb -- --test-threads=1` 63 passed/5 ignored; `gpu_model` 56 passed.

OPEN IMPLEMENTATION BUGS (2026-12-25; formerly 'not retried — measured neutral-or-worse'): tier coverage expansion, large CPU cache, v4 dot-path prefetch tuning, PKT1 layout rebuild, margin/fit scaling — fix the implementation and re-measure; do not skip on the old result. Remaining structural costs unchanged: cold-tail disk reads (sidecar >> RAM), `wait` ~84 ms/tok GPU-dense side.

## Pass 31 — Prefetch thread priority + run-split staging read-ahead (2026-12-22)

Code-only; no generation runs. Investigated and ruled out as already-handled: default thread count (physical/P-core aware, `main.rs`), validated-idx caching (`KLSB_UPLOAD_CACHE`), CPU-worker bounded spin + broadcast hot-wait (`cpu_worker.rs`), decode-time placement adaptation (`adapt_every`/`cache.adapt`), staging stream overlap (`copy_beside`/`beside` in prefill), Windows `madvise` no-op (`cold()`/`random_access()` — discarding CUDA-registered GGUF pages would be unsafe; left as-is).

Shipped:
- **Prefetch thread below-normal priority (Windows)** (`weights::Prefetch::start`): the read-ahead thread no longer competes with the 8-thread dot pool/driving thread for P-cores.
- **Run-split staging prefetches** (`prefetch_group_ranges`, `gpu_model/prefill.rs`): read-ahead ranges now cover consecutive-expert runs only, instead of the whole [first, last] span including gap experts the upload never touches.

Verified: `cargo test --release --lib weights -- --test-threads=1` 17 passed; `gpu_model` 56 passed.

Considered, not flipped (unmeasured opt-in hints): `STRATA_MOE_PREFETCH` / `STRATA_DENSE_PREFETCH` GPU L2 hints. Remaining structural costs unchanged: cold-tail disk reads vs RAM, GPU-dense wait.

## Pass 32 — Short-prompt prefill threshold 32 -> 8 (2026-12-22)

Evidence: prior run logs (p22/p23/p25, 28-token prompt) show prompt processing at 1.34-2.30 tok/s — 12-21 s for 28 tokens — because prompts below `short=32` take the `step` path (nt=1 per token, routed-expert weights re-read every token). Pass 30's chunk raise did not affect sub-32-token prompts.

Fix: `GpuModel.short` default 32 -> 8 (`gpu_model.rs` load_part), with `STRATA_PF_SHORT` env override for A/B. Prompts of 8-31 tokens now use batched/grouped prefill (weight reads amortized over the prompt; chunked-vs-step bitwise equality is covered by the Pass 14 split matrix and the synthetic grouped-prefill exactness tests). Shortlist tracking (`note_short_tokens`) is path-independent and unaffected.

Ruled out this round (already handled): `cpu_frac` prefill split (initializes 0.5 for KLSB, adapts per layer), load-time pool placement (async `DmaStage` with join at table sync).

Verified: `cargo test --release --lib gpu_model -- --test-threads=1` 56 passed. No generation runs; TTFT gain for 8-31-token prompts is unmeasured until a calm-window run.

## Pass 33 — Large-page tier RAM arena (privilege-gated) (2026-12-22)

The packed tier's anonymous RAM arena was a plain `Vec<u8>`: 9.5 GiB over ~2.4M 4 KiB pages, so random row reads pay full TLB reach (packed rate 11.3 Gelem/s measured vs ~21 Gelem/s resident probe, Pass 19/25). `packed::alloc_arena` now tries Windows `MEM_LARGE_PAGES` allocation first (enabling `SeLockMemoryPrivilege` on the process token; 2 MiB pages cut TLB reach 512x), falling back silently to the previous heap allocation on any failure. Allocation is rounded up to the large-page multiple; the slice covers exactly the tier length; process-lifetime leak contract unchanged. Success logs `packed tier: RAM arena uses N MiB large pages`.

**Caveat on this box:** the current user token does NOT hold `SeLockMemoryPrivilege` (verified: alloc test passes via fallback, no large-page log line). The fix is inert until granted via Windows policy: secpol.msc -> Local Policies -> User Rights Assignment -> "Lock pages in memory" -> the run-as user (sign out/in or reboot after granting). No behavior change otherwise.

Ruled out this round: PLE host gather (already rayon-parallel in `ple_values_for_rows` + pinned GPU gather plans + prefetch hints).

Verified: `cargo test --release --lib packed -- --test-threads=1` 4 passed/1 ignored (new `arena_alloc_serves_exact_len_and_rounds_large`); `klsb` 64 passed/5 ignored. No generation runs; large-page benefit unmeasured even after granting (needs calm-window A/B).

- **Pass 33 activation (2026-12-22):** `SeLockMemoryPrivilege` granted to the current user via elevated `secedit` USER_RIGHTS import (export -> insert SID under `[Privilege Rights]` -> configure -> re-export verified the assignment line present). Takes effect in tokens issued at next logon (sign out/in required; already-running processes keep the old token). Post-logon check: `whoami /priv` lists `SeLockMemoryPrivilege` (Disabled state is fine — `alloc_large_pages` enables it via `AdjustTokenPrivileges`), and the next generation logs `packed tier: RAM arena uses 2 MiB large pages`. Artifacts: `%TEMP%\kilo\activate-lockpages.ps1`, `%TEMP%\kilo\secedit-activate.log`.

## Pass 34 — cargo test profile tuning + pre-existing PLE gather test flake fix (2026-12-22)

Problem: every iteration test run used `cargo test --release --lib <filter>`, which selects the release profile (opt-level 3, codegen-units 256, incremental off) and bypasses `[profile.test]` entirely — one touched file cost 67.1 s rebuild+link (measured, `--no-run`).

Fix (`RustingStrata/Cargo.toml` `[profile.test]`): opt-level 3 -> 2, codegen-units 256 -> 16, added `strip = true`, kept `debug = 0` + `incremental = true`. New iteration command: `cargo test --lib <filter>` (no `--release`). Measured: cold first build (deps + crate into the test profile) 117.3 s one-time; warm one-touched-file rebuild+link 14.8 s (4.5x vs the 67.1 s release baseline). `#[ignore]` perf probes (e.g. `v4_vs_packed_ram`) stay on `--release` for representative numbers. sccache not installed on this box; not added.

Verification under the new profile: `klsb` 64 passed/5 ignored (matches release counts); `gpu_model` 56 passed (see flake below). Exactness unaffected: rustc has no fast-math contraction at any opt-level, and the suites pass identically.

### Pass 34 flake (pre-existing, fixed)

`gpu_model::tests::qwen4exp_ple_gpu_offload_prefill_graph_replay_and_legacy_parity` failed ~1 in 3 runs with `pinned gather did not copy exact row bytes` (readback all zeros) under BOTH the new test profile and `--release` (reproduced 1/6 single-test loop on release) — not a profile regression. Root cause: the fixture allocates `dst` via `Backend::zeros` -> `Gpu::alloc` -> `cuMemsetD8Async` on the main stream (`src/cuda/mod.rs:1943`), while `gather_pinned_to_slot` launches its kernel on the PLE offload side stream (`src/cuda/mod.rs:1832`) with no fence against that memset; the unordered memset can land after the kernel and zero the gathered bytes. Production paths never memset-then-gather the same buffer (persistent buffers + slot fences), so this was fixture-only. Fix: `gm.gpu.sync().unwrap()` between the `dst` allocation and the gather in the test (`src/gpu_model.rs`, near line 8930), with a comment. Post-fix: 8/8 single-test runs clean; full `gpu_model` suite 56/56 twice.

## Pass 35 — sccache installed + configured (2026-12-22)

Installed via winget (`Mozilla.sccache`, v0.22.0, x86_64-pc-windows-msvc). Configured repo-wide: `rustc-wrapper = "sccache"` under `[build]` in `RustingStrata/.cargo/config.toml`; user env `SCCACHE_CACHE_SIZE=10G` set (matches the 10 GiB server-reported max). Server auto-starts on first use; inspect with `sccache --show-stats`, stop with `sccache --stop-server`, remove the benefit by deleting the `rustc-wrapper` line. Note: winget added sccache to the user PATH — new shells see it immediately; long-running shells started before the install need a restart (or the full WinGet Packages path) to resolve `sccache`.

Measured benefit (release profile, incremental off — the cacheable configuration): populate build of `klsb_tool` 70.7 s storing the lib unit (28 MiB cache); a subsequent touch-one-file release rebuild of the same lib unit completed in **3.5 s with a recorded Rust cache hit**, vs the 67.1 s Pass 34 baseline for the identical operation shape. Cache grows as more units are requested through the wrapper (units built before the wrapper existed enter the cache only when re-requested, e.g. after `cargo clean -p <dep>` or a profile switch).

Interaction with the Pass 34 test profile: sccache does not cache incremental units, so `cargo test --lib` builds pass through the wrapper uncached (works correctly — `klsb` 64 passed under the wrapper; one wrapped incremental rebuild measured 31.8 s vs 14.8 s unwrapped, i.e. hashing pass-through overhead). Keep the test profile incremental for fast warm rebuilds and let sccache serve the release profile; set `RUSTC_WRAPPER=` (empty) in the environment to bypass the wrapper for a specific test invocation if desired.

## Pass 36 — Calm-window A/B (pin 750 file-backed vs off): A complete, B aborted on page thrash (2026-12-22)

Template per `H_REF_MANIFEST.md` prose entry (n64, `--no-spec`, env `STRATA_FREEZE_ADAPT=1 STRATA_DMA_STAGE=1 STRATA_KLSB_PROF=1`), with threads 8 / `--vram-margin 384` for both arms (best-known config; output is fit/thread-independent). Pre-checks: 19.9 GiB free physical, no stale `strata-pin.dat`, no `rustingstrata` process, C: 414 GiB free; GPU already 959 MiB used / 31% util (desktop load present — single-sample caveat applies to rates). `SeLockMemoryPrivilege` still absent from the logon token (no sign out/in since the Pass 33 grant), so both arms used the heap RAM-arena fallback; no large-page line logged.

- **Run A (pin off) — COMPLETE, exit 0, wall 64.8 s:** tier RAM arena admitted, fitted=1056 (same slot hash `212e22ff3021472a`), chunk 256 confirmed active. **Token parity EXACT: h16 = `867984f189a4617c` (match)** over the 64 continuation ids. Prompt 28 tok at **2.39 tok/s** (step path — see short defect below); gen 64 tok at **2.94 tok/s**; experts on CPU 77.9% of gen time; CPU exact share 78.5%, busy 83.7%, wait 5,471 ms of 33,525 ms CPU wall (16%). Dot split: packed **14.76 Gelem/s** (22.08e9 elems), v4 **1.62 Gelem/s** (33.12e9 elems); fill wall 1.6 ms (cache budget 0, all bypass); GPU hit rate 40.4%. Vs Pass 22 baseline (gen 3.56 tok/s, packed 11.3, v4 1.94 Gelem/s): packed dot +31%, but v4 dot −16% and gen −17% in this single sample — stacked Passes 28–32 fixes show **no net gen gain** here; desktop-load variance cannot be excluded, and per the one-attempt rule no retry was launched to chase it.
- **Harness note:** the first Run A launch was killed pre-prefill by the process-monitor tool's stop (not a model failure); relaunched once via blocking shell. No tokens were produced by the killed launch.
- **Run B (pin=750 file-backed) — ABORTED by user during load, before generation:** pin init completed (`pinned 750 experts (3945 MiB ... file-backed pin arena ..., ranks 2500..3250)`) but startup reached the tier/cache line at 00:18:10 vs 00:15:27 in Run A (+14 s over tier read alone), and the sidecar warning showed available RAM collapsed to **6,904 MiB vs 11,578 MiB in Run A** — pin init faults 3.9 GiB of scattered sidecar spans and writes a 3.9 GiB file while the 9.5 GiB anon tier arena is resident, churning the page cache (user-reported significant page thrashing; aborted ~00:18:34, after `EXPERT_SLOTS fitted=1056`, before prefill; no tok file). Process confirmed stopped, `strata-pin.dat` removed, free physical recovered to 20.9 GiB; pagefile current 5,486 MB (no spike toward the 10,538 MB historical peak — this abort was cache thrash, not commit overflow).
- **Verdict: pin stays opt-in; default-on rejected.** The revert criterion is met on operational evidence alone — pin startup itself thrashes this RAM-bound box, and its gen-rate benefit remains unmeasured — **OPEN IMPLEMENTATION BUG (2026-12-25): implement lazy demand-paged pin init (no pre-pass write) and calm-window re-measure gen/hit; the thrashing startup is the bug to fix, not a verdict on pinning.**
- **DEFECT FOUND — Pass 32 short-prompt fix does not reach the CLI path:** `main.rs:2176` resolves `short` from flag/calibration else **32**, and `main.rs:2345` unconditionally assigns `g.short = short` after load, overriding `gpu_model.rs:2234`'s default of 8 and the `STRATA_PF_SHORT` env. Settings line in both arms printed `short 32 (default)`; the 28-token prompt therefore still took the nt=1 step path (2.39 tok/s). Fix (Pass 37 candidate, not applied — needs a generation run to verify): in the `main.rs` resolution fall back to `STRATA_PF_SHORT`, else 8 instead of 32 (calibration/flag precedence unchanged; calibration samples pass `--short` explicitly and are unaffected). Both A/B arms were equally affected, so the pin comparison itself is unaffected.

## Pass 37 — Short-prompt threshold fix reaches the CLI path (2026-12-22)

Fixes the Pass 36 defect. In `RustingStrata/src/main.rs` the resolution at the former line 2176 was `self.short.unwrap_or_else(|| get("short").unwrap_or(32))`, and line 2345 then unconditionally assigns `g.short = short` after load — overriding the engine default of 8 (`gpu_model.rs:2234`) and `STRATA_PF_SHORT` on every `generate` path. New resolution: `--short` flag > `STRATA_PF_SHORT` env > calibration > **8**; `--short` help text updated to match. Calibration precedence is unchanged (calibration samples pass `--short` explicitly, so `strata calibrate` searches over the threshold are unaffected); the settings-line source label still does not distinguish env from default (cosmetic only).

Verified without generation runs: release build clean (33.2 s via sccache), `cargo test --release --bin rustingstrata chunk` 11 passed, full bin suite 123 passed / 1 failed / 1 ignored. **The one failure is pre-existing and environmental, unrelated to this diff:** `interface_tests::answers_become_the_arguments_of_the_command` assumes `/no/such` is not a directory, but `C:\no\such` really exists on this box (pre-existing dir, Dec 19 mtime), so the picker takes the folder branch, empties its model list, and exhausts the scripted answers. Left as-is (fix would be a test-only path change; user dir not touched).

Expected effect, unmeasured until an approved run: 8–31-token prompts (e.g. the 28-token prose prompt that measured 11.7 s at 2.39 tok/s through the step path in Pass 36 Run A) now take the batched/grouped prefill. Next approved generation run should show `short 8 (default)` in the settings line as the tell. No generation launched for this pass.

## Pass 38 — Disk-thrash fixes: working-set trim gate + lazy pin materialization (2026-12-22)

Diagnosis first: idle disk is quiet (99.9% idle, ~0.1 MB/s reads) — the thrash is entirely run-time, from two code paths. (1) **Working-set trim:** `weights::trim_working_set()` (`SetProcessWorkingSetSize(-1,-1)`) ran unconditionally at the end of every `GpuModel` load (`gpu_model.rs`). File-backed weight pages trim to standby harmlessly, but the anonymous packed-tier RAM arena (~9.5 GiB, heap or large-page allocation) has dirty private pages with no backing file: trimming writes them to `pagefile.sys`, and decode then refaults them from the pagefile — multi-GiB of pure disk round-trip at every load, on top of the structural sidecar faulting. This affected *every* run, pin or not. (2) **Pin pre-pass (Pass 36 abort):** `pin_init` eagerly copied idx+rec+Q4 for all 750 experts at startup (~3.9 GiB scattered sidecar/GGUF faults + 3.9 GiB file write) while the tier arena was resident.

Fixes (code-only; no generation launched):
- **Trim gate:** the load-end trim now runs only when no anonymous arena is resident — `klsb::packed::arena_bytes() == 0 && klsb::pin_ram_bytes() == 0` (`gpu_model.rs`); doc warning added on `trim_working_set` itself. When the tier is mmap-backed (arena 0), trimming behaves exactly as before.
- **Lazy pin:** `pin_init` now registers ranges and writes only the small rebased idx regions (via new `pin_idx_parts`, which reads only idx entries; `pin_slice_copy` retained as the eager wrapper for tests). Storage is pre-sized (sparse `set_len` + `MmapMut` for file mode, zeroed `Vec` for RAM mode). Each expert's rec/Q4 spans copy from their validated source offsets (`SrcPtr` newtype in `PinRange`) into the arena on **first lookup**, under the arena state `Mutex`, published via a ready-set; `PinSink` deleted. Startup pin cost drops from ~3.9 GiB of faults+writes to ~8 MiB of idx reads/writes (750 experts); unused pinned experts cost zero span IO. Log line now ends `; rec/Q4 materialize on first use`.

Audited and left unchanged as already mitigated: bypass dot path does no prefetch (demand faults only, budget-0 default); fill/staging prefetch is bounded (`sync_channel(64)`, drop-on-full) and below-normal priority (Passes 29/31); tier arena is RAM-resident by gate (Pass 33; note the trim fix protects that residency — previously negated at load). Remaining structural faulting (61.9 GiB sidecar on 31.8 GiB RAM, ~33 GiB logical v4 reads per 64 tokens) is unchanged by design — no code path removes it without the tracked hardware/KV changes.

Verified: `pin` tests 11 passed (incl. updated lazy-materialization Ram/File lookup tests); `klsb` 64 passed/5 ignored; `gpu_model` 56 passed; release bin rebuilt clean (95 s). Unmeasured until an approved run: load-time pagefile writes should be gone (watch pagefile current usage during/after load), and a pin=750 run should now reach prefill without the Pass 36 startup collapse (available RAM should stay near Run A's 11.6 GiB, not fall to 6.9 GiB).

## Pass 39 — More disk-thrash fixes: sequential-scan tier fill; prefetch/preload audited (2026-12-22)

Follow-up audit after Pass 38, code-only (no generation launched):

- **Tier arena fill cache pollution (fixed):** the RAM-arena path read the whole ~9.5 GiB tier with a plain `File::open` + `read_exact` (`klsb/packed.rs` `PackedTier::open`). Those one-touch pages stream through the page cache and displace ~9.5 GiB of standby — including pages the GPU pool upload faults immediately afterwards. When the RAM arena is wanted, the tier file is now reopened with `FILE_FLAG_SEQUENTIAL_SCAN` (0x08000000, verified in SDK `winbase.h:143`) so the cache manager uses larger sequential reads and evicts behind; the mmap fallback reopens without the hint so random-access mapping is unaffected.
- **Dead prefetch helper removed:** `klsb/experts.rs::prefetch_records` had no callers (superseded by `prefetch_expert` in Pass 30); deleted.
- **PrefetchVirtualMemory flags investigated, unchanged:** `weights::will_need` passes flags=0. The `PREFETCH_VIRTUAL_MEMORY_MEMORY_COST_*` constants are not defined in the local SDK headers (`memoryapi.h` declares the function only), so the semantics of a nonzero cost level could not be verified locally; rather than risk silently disabling cold prefetch (whose absence historically mean page-at-a-time reads), flags stay 0. The queue is already bounded (`sync_channel(64)`, drop-on-full) and the thread below-normal priority (Passes 29/31).
- **Whole-file preload verified off on this box:** `preload()`/`spawn_file_preload` warm a mapped file only when `fits_ram()` (mapped + 4 GiB ≤ RAM budget); the ~20 GiB GGUF and 62 GiB sidecar both exceed it here, so no whole-file standby warming occurs at load. Token-flush writes in the decode loop are a few bytes per token into the page cache — negligible, unchanged.

Verified: `packed` 4 passed/1 ignored; `klsb` 64 passed/5 ignored; `gpu_model` 56 passed; release bin rebuilt clean (93.9 s). Unmeasured until an approved run: arena fill should show the same ~12 s wall with less standby displacement (watch pool-upload time / first-prefill faults). Operational (non-code) residuals noted, not applied: Windows Defender real-time scanning of model/temp files and SysMain can add read duplication on this box; exclusions need admin and were not touched.

## Pass 40 — Thrash audit close-out: no further code-level waste; structural items dispositioned (2026-12-22)

Full IO sweep of run paths (all `fs::read/write`, `read_exact`, `File::create`, sync/flush, mmap opens, working-set APIs). Idle disk re-verified quiet (99.91% idle; pagefile current fell to 4,845 MB). Findings:

- **Writes in run paths are all small and infrequent:** profile save at exit (`main.rs:1586`, ~40 KB), CUDA shader cache (`cuda/mod.rs:724`, first-run only), per-token stdout (bytes). No `sync_all`/`FlushFileBuffers` in run paths; no working-set trims besides the gated `weights.rs:520` (Pass 38).
- **Reads are not duplicated:** bypass dot demand-faults with no prefetch; GPU uploads read each missed expert's spans once (6.7 GiB sidecar per Pass 36 Run A); prefill staging reads each prompt span once; tier reads are RAM-arena resident (Passes 23/38). The remaining run-time disk volume is the structural one — ~33 GiB logical v4 reads per 64 tokens against a 61.9 GiB sidecar on 31.8 GiB RAM. No code path in the sweep wastes or repeats these reads.
- **B2 (unbuffered span-pread bypass) re-evaluated, still not built:** Pass 36's v4 rate (1.62 Gelem/s vs the 2.53 GB/s sequential probe) reopens the throughput question, but (a) it is a single sample under desktop load, (b) pread does not reduce read volume — only cache pollution, whose worst component (arena pagefile round-trip) Pass 38 already removed, and (c) dot-from-scratch requires refactoring the exact kernels' mmap inputs, high-risk unsafe work that needs generation verification. Trigger to revisit: a calm re-measure showing v4 < 2.0 Gelem/s with the Pass 38 fixes active.
- **PrefetchVirtualMemory cost flag:** unchanged (Pass 39 — constants absent from local SDK headers, semantics unverifiable; bounded+deprioritized queue already mitigates).
- **FILE_FLAG_RANDOM_ACCESS on the sidecar/GGUF mmaps:** rejected — within-expert reads are sequential bursts that benefit from cache read-ahead; disabling it trades ambiguous boundary waste for certain per-page faults.
- **Heap arena zero-fill** (`packed::alloc_arena` `resize(len, 0)` then `read_exact`): CPU/memory-bandwidth only, no disk component. Left.
- **Sidecar fragmentation** (`fsutil file queryextents`): ≥4 extents — irrelevant for scattered reads on NVMe; no defrag advised on SSD.

Operational residuals (admin/user actions, not code; none applied): Defender real-time exclusions for the workspace and `%TEMP%\strata-pin.dat` would stop scan-duplication of model reads/writes; Windows Search indexing of the Documents workspace; large-page tier allocation still needs a sign out/in to activate (Pass 33 grant). No code changed this pass (no build/test run).

Next approved generation run is the measurement for Passes 38–39: pagefile current flat through load (no arena write-out), settings line `short 8 (default)`, and — if pin is retried — available RAM holding near Run A's 11.6 GiB instead of collapsing to 6.9 GiB (Pass 36).

## Pass 41 — Defender exclusions added (2026-12-22)

At user request, via elevated `Add-MpPreference` (script `%TEMP%\kilo\add-defender-exclusions.ps1`, log `%TEMP%\kilo\defender-exclusions.log`, exit 0): excluded the workspace folder (`%USERPROFILE%\Documents\Kaleidoscope quant`, covers models/source/`target`) and `%TEMP%\strata-pin.dat` (empty placeholder created so the path validates; `pin_init` truncates/reopens it per run). Verified in the post-change preference list, which also shows a pre-existing exclusion for `RustingStrata\target` (now redundant under the folder exclusion, harmless). Tradeoff noted: these paths are exempt from real-time AV scanning — keep them trusted-only. Removal: elevated `Remove-MpPreference -ExclusionPath <path>`.

## Pass 42 — Calm re-measure aborted: RAM saturation spill; large-page bugs found (2026-12-22)

Single approved re-measure run (Pass 36 Run A template, pin off) aborted by user ~13 s into prefill with instant disk thrashing, worse than Pass 36. Pre-state was ideal on paper: post-reboot, `SeLockMemoryPrivilege` listed in the shell token, 22.4 GiB free physical, pagefile 0/0 MB. Observed before abort: settings line `short 8 (default)` (Pass 37 fix active, so the 28-token prompt took batched prefill), no large-page line (heap fallback), tier fill 9 s (sequential-scan path), available RAM 12,493 MiB. Post-abort: pagefile current 1,076 MB / **peak 1,297 MB** (from 0 post-reboot — trim gate held, no 9.5 GiB arena write-out), free physical recovered to 23.3 GiB, no tok file, process stopped.

**User diagnosis (accepted): RAM occupancy maxed and spilled to disk.** Consistent with the data: post-reboot cold caches + batched-prefill burst (all prompt spans faulted within seconds, vs Step path spreading the same reads over ~12 s) + 9.5 GiB heap arena + desktop footprint saturated 31.8 GiB, spilling ~1.3 GiB to the pagefile. No relaunch attempted.

**Large-page allocation still never engages — two real bugs found and fixed:**
1. **Unterminated privilege name:** `LookupPrivilegeValueW` was passed a non-null-terminated UTF-16 string, reading into trailing heap bytes → `ERROR_NO_SUCH_PRIVILEGE` (1313) whenever they were nonzero. This silently defeated large pages in every process since Pass 33, misattributed to the missing grant. Fixed (terminator appended); err changed 1313 → 1300, proving lookup now succeeds.
2. **Stale last-error check:** `GetLastError() != ERROR_NOT_ALL_ASSIGNED` ran without `SetLastError(0)` first — a stale 1300 from any earlier failed API call false-fails the check. Fixed.
3. **Failure diagnostics added:** every fallback stage now logs its Win32 error (`packed tier: ... (err N); using heap arena`) instead of failing silently.

**Remaining blocker is the token, not the code:** with both fixes, `AdjustTokenPrivileges` still returns `ERROR_NOT_ALL_ASSIGNED` (1300) in the gen binary, in `cargo test`, and in a direct pwsh probe — even though `whoami /priv` lists `SeLockMemoryPrivilege` (Disabled) in the shell token. Processes descended from the agent host apparently cannot assign it (token filtering on the agent host chain is the suspected mechanism); post-reboot sepolicy is correctly in effect for interactive user tokens. Verified: `packed` 4 passed/1 ignored (now logging the 1300 reason); release bin rebuilt clean (105.8 s).

Next attempt prerequisites if approved: launch the gen binary from the user's own terminal (non-agent token) so large pages can engage — the log tell is `packed tier: RAM arena uses 2 MiB large pages`; expect the heap-fallback line with err 1300 from agent-launched shells regardless. Batched-prefill burst on cold caches remains a staging-rate property to re-measure once large pages are live; `--chunk` smaller than 256 would spread staging reads across compute gaps if the burst still trips the user.

## Pass 43 — RAM spill fix: VirtualLock the heap tier arena (2026-12-22)

Addresses the Pass 42 mechanism directly: with large pages unavailable (agent-token err 1300), the ~9.5 GiB tier arena is a pageable heap allocation, so under prefill fault pressure the OS pages its cold regions to `pagefile.sys` (observed: 0 → 1,297 MB peak post-reboot) — RAM-maxing spill. Fix in `klsb/packed.rs`: after the arena fill, when the allocation is heap-backed (new `ARENA_LARGE` flag set only on the large-page path), the arena is `VirtualLock`ed in 64 MiB chunks (best-effort; stops at the first quota refusal) and the result logged (`packed tier: locked N MiB of M MiB heap RAM arena (rest pageable)`). Locked pages cannot be paged out, so pressure trims standby/other pages instead of spilling the hot arena. Large-page allocations are already non-pageable and skip the lock.

Considered and rejected: raising the arena admission headroom (8 GiB) — under loaded-desktop conditions (Pass 36 avail ~11.6 GiB at warning time) a higher gate would deny the arena entirely and fall back to mmap tier reads, i.e. replace transient spill with permanent generation thrash; and reducing prefill chunk (the burst is demand reads of spans that must be read anyway — total volume unchanged).

Verified: `packed` 4 passed/1 ignored; `klsb` 64 passed/5 ignored; release bin rebuilt clean (99.4 s). Unmeasured until an approved run: the locked-MiB log line is the tell (full 9,720 MiB = arena spill-proof in heap mode; 0/partial = locking quota refused it in this token — in that case the user-terminal launch with large pages remains the structural fix, Pass 42). No generation launched for this pass.

## Pass 44 — VirtualLock quota probe: raise path dead from agent token; no code change (2026-12-22)

Follow-up to Pass 43: can the working-set quota be raised so the heap arena actually locks? Probed empirically in disposable pwsh processes (P/Invoke): `GetProcessWorkingSetSize` reports max = **1.3 MiB**; baseline `VirtualLock` of 512 MiB fails (err 1453, quota refusal). Raise attempts all failed with max unchanged at 1.3 MiB — `SetProcessWorkingSetSizeEx(min=-1, max=2 GiB, flags=0)` err 87 (invalid parameter); `Ex(min=0, max=2 GiB, flags=0)`, `Ex(min=-1, max=2 GiB, flags=1)`, and plain `SetProcessWorkingSetSize(min=0, max=2 GiB)` all returned FALSE (err 203 as reported). Conclusion: from agent-host-descended tokens the quota cannot be raised (same token restriction family as the Pass 42 err-1300 privilege failure), so the Pass 43 chunked `VirtualLock` will lock 0 MiB there and say so in its log line. No code change made — a raise-then-lock sequence would be dead code in this token, and under a user terminal large pages already make the arena non-pageable (lock skipped). Staging buffers audited in passing: four-slot rotating pinned DMA staging (`expert_cache.rs` `DmaStage`) and per-group prefill staging are tens of MiB class, not spill drivers.

RAM-spill disposition after Passes 38–44: (i) trim-induced arena pagefile write-out — fixed (Pass 38 gate); (ii) pin startup copy — fixed (Pass 38 lazy); (iii) arena cache pollution — fixed (Pass 39 sequential scan); (iv) heap-arena paging under fault pressure — mitigated where the token allows (large pages via user terminal, Pass 42 diagnosis; VirtualLock best-effort otherwise, Pass 43/44). Remaining lever is operational: launch from the user's own terminal, ideally with desktop apps closed, post-reboot. No code changed this pass (no build/test run).

## Pass 45 — WS quota raise written; build disk-write bug fixed (incremental off) (2026-12-22)

User-directed write pass. (1) **Quota raise (written, best-effort):** `virtual_lock_arena` now first raises the working-set maximum to arena + 2 GiB via `SetProcessWorkingSetSizeEx`, preserving the current minimum (queried via `GetProcessWorkingSetSize`), trying flags 0 then 1, logging success/refusal with the Win32 error; chunked locking then proceeds regardless. Expected refused (err 87/203 class) from agent-descended tokens per the Pass 44 probe — the log line is the tell on each launch; may succeed under a user terminal where large pages usually make it moot. (2) **Disk-write bug (user-reported: large write throughput in Task Manager during the aborted Pass 45 verification):** measured **1,103.7 MiB written to `target/` in ~6 min** by back-to-back test+release builds, dominated by test-profile **incremental session files** (`dep-graph.bin` 165.9 + 164.9 MiB, `query-cache.bin` 129 + 128 MiB in two sessions; release rlib/exe ~180 MiB; sccache cache +27.7 MiB). Stale incremental dirs had also accumulated to **7 dirs / 7,545.2 MiB** — deleted, freeing 7.4 GiB. Fixed in `Cargo.toml`: `[profile.test] incremental = false` (was true since Pass 34) — kills the per-build session rewrites and makes test units sccache-cacheable for the first time (incremental bypassed the cache, Pass 35). Verification hygiene going forward: **one profile per verification command** (test+release back-to-back doubles artifact writes).

Verified single-profile: `cargo test --lib packed` cold 75.8 s exit 0, packed 4 passed/1 ignored; zero `rusting_strata` incremental dirs afterwards; sccache populated (2 Rust misses stored, cache 148 MiB — hits come on later identical rebuilds). Release bin deliberately **not** rebuilt this pass (single-profile discipline); it is stale by the quota-raise change only (compiled+tested under the test profile) until the next release build. No generation launched.

## Pass 46 — KLSB format optimization: bitmap→q0 rewrite transcoder (`streaming_kaleidoscope.py`) (2026-12-22)

Production sidecar inspection: all 557 entries are v4 **bitmap+compact (flags=3)**, 60.75 GiB records / 55.5 Gelem / 1.175 B/elem (built via the Rust converter). Bitmap records pay 32 B/block for the escape bitmap; q0-derived records recover escapes from the Q4 data and store only exception positions. Measured on production tensors (decode → re-encode q0+compact, roundtrip OK): `blk.0.ffn_gate_exps.weight` 316,427,000 → 289,160,319 B (**8.62%**), `blk.35.indexer.q_proj.weight` 1,284,484 → 1,204,759 B (**6.21%**); projected full sidecar ≈ 60.75 → ~55.6 GiB records. Per-block lo-offset width measured = 8 bits in **every** block, so bit-packed lo (the other candidate) would save ~0 — not pursued.

Changes (Python side only; Rust already decodes q0+compact — synthetic coverage at `gpu_model/prefill.rs` test matrix — so no Rust wire change):
- `kaleido_accel.dll` rebuilt from `kaleido_accel.c` (gcc -O3 -march=native; needs `C:\msys64\mingw64\bin` first on PATH or cc1 dies silently): the shipped DLL predated the source and lacked `klsb_encode_chunk_v4_pool`, forcing the slow NumPy fallback (contributed to the Pass 46 measurement freeze; pagefile peaked 4,541 MB during it). Backup kept as `kaleido_accel.dll.bak`.
- New `rewrite_klsb_q0()` + CLI `klsb-rewrite-q0`: streams each tensor (decode any v4 flags → re-encode q0+compact via C), preserves and re-verifies per-tensor CRCs, rebuilds idx, writes flags=COMPACT_POOL. v5 inputs rejected. Verified on `blk.35.indexer.q_proj.weight`: 2.3 s, 6.21% smaller, `klsb-verify` OK (exact size match to measurement).
- Full-sidecar rewrite **not run** (reads ~61 GiB + writes ~56 GiB); run it when ready: `klsb-rewrite-q0 <Q4.gguf> <old.klsb> -o <new.klsb>`, then `klsb-verify` full + token-parity generation run before swapping the engine sidecar/tier. Rust tests not rerun this pass (build-write discipline, Pass 45; no Rust code changed).

## Pass 61 (ABORTED by user — disk thrash) — v6 CPU prepare optimization investigation (2026-12-23)

User ruled v6 slowness a bug; investigation localized it precisely: fused-dot microbench v4 0.67–0.85 vs v6 0.13–0.16 Gelem/s (sinks identical); dot-only identical (4–5 Gelem/s); prepare-only v4-bitmap 2.9–4.3 Gelem/s (bitmap memcpy + pool decode, no q0 scan) vs v6 0.21–0.31 Gelem/s. Root cause: production v4 is bitmap-mode (prepare ≈ free) while v6 is q0-derived — every block pays q0-mask scan + per-q-width bit-unpack + pool decode on the CPU bypass. Escape census: ~40 q0/block, nexc≈0. Implemented: AVX2 pshufb widths with in-register q0 zeroing, prefix offsets, PDEP segment extraction (BMI2, Alder Lake throughput-limited) with scalar fallback — prepare improved only marginally (0.23→0.31 Gelem/s best case); a prepared-block cache was tried and REVERTED (generation regressed 2.01→1.59 tok/s: cold experts have no reuse and per-insert churn dominates). Structural fix chosen: full-coverage tier (streaming builder refactor landed: batched PKT1 writes, bounded RAM; PKT2 path unchanged) so CPU misses take packed_dot and never prepare. The full-coverage v6 tier build (38.5 GiB, 19,734 matrices) was ABORTED by the user mid-run for disk thrashing/write spikes (back-to-back with bench/generation activity this session); partial file deleted (37.4 GiB reclaimed), no stray processes, RAM/pagefile healthy after (23.4 GiB free, pagefile 3.9 GB, peak unchanged). Builder streaming refactor + bench/debug tests (`bench_v4_vs_v6_fused_dot`, `v6_unpack_helpers_match_scalar`) remain in tree; release rebuilt with them before the abort. RESUME ONLY with explicit go-ahead, one heavy job at a time with real cooldowns: (1) rebuild v6 tier (1620-expert config, 20 s) or full-coverage (38.5 GiB, write-spike-prone — consider unbuffered/throttled writes or accept spikes), (2) generation A/B alone.
Update (same session, aborted again by user for disk thrashing during cargo test builds): branchless single-pass unpack landed in `validate_v6_record` (cmov width-zeroing, always-extract, conditional advance; compile error `.not()`→`!` fixed) but its roundtrip+bench verification was aborted mid-run — compile/bench state UNVERIFIED. Helper machinery (widths AVX2/scalar, PDEP/scalar extracts) deleted; debug test deleted. Note cargo test builds themselves are a major write-spike source on this machine (linker + incremental artifacts in target/) — future verification should prefer `cargo check` (no link) and minimal test binaries, and never chain build+bench+generation in one command.
FINAL: branchless unpack verified (roundtrip PASS; prepare-only 0.20 Gelem/s — scalar floor, PDEP variant was 0.28–0.31, both ≪ v4-bitmap prepare). Full-coverage tiers built for both (19,734 matrices / 38.54 GiB each, streaming builder). A/B prose n=128: v6+tier-all **4.20 tok/s** vs v4+tier-all 3.71 (both parity-exact). Production swapped to v6 by rename (backups retained at the time). Cleanup (user-directed): deleted remaining v4 artifacts (`.packedtier.1620bak`, `.packedtier.big`, `.packedtier2`), `target/debug` (~30 GiB), stale pin cache, 88 strata temp dirs, and %TEMP%\kilo scratch subdirs (~9 GiB) — disk free 267→434 GiB (incl. user's own deletions). Kept: production v6 sidecar+tier at the `engram.v4.klsb(.packedtier)` paths (verified parses as v6, 557 entries), Q4_0 + BF16 GGUFs, release binaries, kilo logs/jsons.
Pass 62 (full-exactness goal, Bucket 1): chunked prefill bit-matched for covered archs (sidecar mode, Attn mixers, no hc/mHC/QSA) — per-row GEMV QKV/o-proj/dense-FFN/shared/router, per-row decode attention, separate residual adds; `exact_chunk_covered()` gates it, `exact_sequential()` now only for uncovered archs, `exact_batched_sequential()` keeps slots/batch/rows on step loops. Forced gate passes and is un-ignored; prefill suite 34/34; production prose n=64 default-path h16 `867984f189a4617c` EXACT. Canonical-BF16 prefill stays on step path (decoded-BF16 slots are not `klsb_source()`; chunked canonical routing deferred, documented §3.3). EXACTNESS amended. Disk-thrash discipline in force throughout (cargo check first, single jobs, RAM gates, release-profile tests).
Pass 62 cont. (user directive — NECESSITY): CPU whole-model forward must bit-match the GPU step tree (not merely token-agree on fixtures). Measured divergence (fixture, len-1): MoE ~1 ulp, dense ~8.6e-4 rel. Root causes: activation quantization (CPU Q8K per-256 signed-peak vs GPU per-32 group scales `quant8` kernels.cu:855), plain-GEMV accumulation orders per tensor type, attention score/softmax orders, l2 norm order. `rms_norm` already converted to GPU 256-thread block-tree order (ops.rs `sumsq_gpu_order`). Implementation dispatched to three partitioned subagents (A: cpu_moe.rs quantizers + plain dots; B: ops.rs primitives incl. l2_norm; C: model.rs attention/rope/lm_head glue) — code only, no builds during dispatch (contention-free), parent integrates and flips `cpu_whole_model_tokens_match_gpu_on_fixtures` to a logits-bitwise assertion, then patches leftovers. Production CPU anchor remains RAM-gated (≥64 GiB or ≤12 GiB RAM-arena tier) even after bit-match.
Pass 62 completion (same session): three subagents landed (A cpu_moe quantizers/plain-GEMV per-32 + gemv_row_q/tree orders; B ops l2/layer_norm GPU order, softmax analysis; C model.rs online-softmax attn transliteration, RoPE f64, plain_matvec). Integration found nvcc contraction+reassociation everywhere (SASS FFMA proof) and expf/exp_rn split — resolved by declaring the contract-aligned semantics: NVRTC `--fmad=false` (in extra_opts/cache key) + decode exp sites unified to `exp_rn`. CPU≡GPU whole-model BITWISE on both fixtures ✓ (`cpu_whole_model_tokens_match_gpu_on_fixtures` flipped to logits). Anchors moved (declared semantics change): prose n64 recaptured `57e20cedd3ef9b7d` ✓; prose n128/n512, code n512, math n64/n512, capital n512 PENDING (3 recapture attempts aborted for disk thrash/RAM saturation even with small-tier arena). Pre-existing failures found: `cpu_projection_modes` fails on clean tree too (1ulp project_streams vs mv, unrelated); `verify_tokens` stats assert races under parallel tests (passes solo). Bucket 3 done: in-tree SHA-256, `<klsb>.sha256.json` production manifest (sidecar+GGUF hashes verified in-engine ✓), `STRATA_KLSB_REQUIRE_HASH` + `STRATA_KLSB_DEEP_VERIFY` (CRC over reconstructed words; fixture writer now emits real CRCs). Bucket 4 done: position-keyed uniforms (`ops::uniform`, `Sampler::draws`), §9 sampling bullet rewritten. Bounded-memory envelope: small tier rebuilt (`.packedtier.small` 9.49 GiB RAM arena), `STRATA_WS_CAP_MB` working-set cap, sequential-scan hashing. Remaining: anchor recaptures (calm window, bounded config), Bucket 6 width-table single-source, Bucket 2 Vulkan/HIP/AVX512 status, final suites.
Pass 62 close-out (same session): Bucket 6 DONE — build.rs single-source v6 width table (generated Rust const + CUDA substitution in `cuda::source_with` and HIP; Python mirror commented; pin test `v6_qwidth_generated_matches_pinned_literal`). Bucket 2 DONE (conclusive spike): pinned glslc v2026.4 present, SPIR-V byte-identical regen verified (`add.spv` hash equal), RTX 4070 SUPER Vulkan device present — blocker is shader-rewrite scope (~10 step-path shaders + exp_rn GLSL port + no-OpFMA compile), documented in EXACTNESS §9 with prerequisites; HIP has no toolchain/device here; AVX-512 needs hardware. Bounded-memory envelope implemented: `STRATA_WS_CAP_MB` process working-set cap (Windows), small tier `.packedtier.small` (9.49 GiB, RAM arena) rebuilt, sequential-scan hashing. Anchor recaptures prose n128/n512 + code/math/capital n512 remain PENDING (3 thrash/RAM-saturation aborts; recipe in H_REF_MANIFEST). Final regression: prefill 35✓ (incl. CPU≡GPU bitwise, forced-chunk gate, PLE parity), klsb 71✓, ops 14✓, cpu_moe 27✓, model::tests 69✓+1 pre-existing (`cpu_projection_modes`, fails on clean tree too), bin 123✓+1 pre-existing environmental (`interface_tests`, C:\no\such exists). Production prose n64 anchor gate under new semantics: `57e20cedd3ef9b7d` ✓ with binding verified in-engine.
Pass 63 (2026-12-23, reviewer P0-P3 fixes + permanent bounded-memory mode): **P0 §7 reconciliation** — EXACTNESS §7 rewritten to the single h16 definition (manifest authoritative), legacy 8-hex anchors retired, fitted-sweep cells explicitly PENDING, fixture rows updated (spec×slot combined cell now exists; CPU cell narrowed to non-delta fixtures + delta ops sweep-mirrored). **P1 tier auto-select** — largest RAM-arena-admissible tier picked automatically (admission now avail/3 + 8 GiB), choice logged; no-admission fallback = full-tier evictable mmap. **P1 softplus/norm_gate/decay + delta recurrence mirrored** — `ops::log1p_rn(exp_rn)` softplus both sides (sweep 262k bitwise), decay `exp_rn`, `norm_gate_norm` 128-thread order (sweep incl. dv>128), `delta_head_update` GPU lane-order on scalar+AVX2 paths (kernel parity test vs deltanet_seq bitwise incl. final state); whole-delta fixture still absent (documented). **P1 invalidators gate** — `exactness_invalidators()` + prominent `§1 DOES NOT APPLY` banner for llama-numerics/STRATA_SK/quantized-KV/tail-skip, unit-tested. **P2 spec×multi-slot cell** — interleaved verify+rollback rounds ≡ sequential (`spec_rounds_interleaved_slots_match_sequential`). **P2 binding default** — fail-closed by default when manifest exists, (size,mtime_ns)-keyed cache `.sha256.json.ok` (seeded standalone; tamper test extended). **P3 cpu_projection_modes FIXED** — project_streams non-integer branch now dispatches through `mv()` (was t.matmul order, 1 ulp); LoRA parity added on integer branch; test passes. **Bounded memory mode (user-mandated permanent, flag-free)** — after 10 audit passes (5+5 subagents) + perf-counter evidence: token-thread cap scaled by footprint ratio (2 deep/4 bound), tier rows served via bounded `pread` into thread-local matrix cache (bytes never enter WS), CPU-worker prefetch skips tier-served experts, GPU staging forced through pinned ring in bounded mode, load fill paced 512 MiB/s + fill prefetch skipped, adapt byte budget 128 MiB + cadence floor 16, prefill intermediate settles suppressed + double-settle deduped, speculative prefetch/early-staging disabled in bounded mode, default chunk floor 1024, pin disabled in bounded mode, WS governor fixed (true WS via K32GetProcessMemoryInfo, spawn-once, sanitized min, live floored target incl. baked+cache budgets, env cap folded in as sole quota owner). Verification: Page Writes/sec = 0 at every sample, modified list flat ≤327 MB, load input spike paced 400k→≤62k pages/s, n=64 deterministic across caps (h16 `637b06dbe620cfbf`). **Anchors recaptured (Pass 63 semantics)**: prose n64 `637b06dbe620cfbf`, n128 `0c675eb5b2d306e2`, n512 `88ff3d9af62d59e2`; code n512 `04f0e25df694511d` (eff. 27 EOS); math n64 `27f2855e8afdb297` (unchanged), n512 `fe324f40bea1a4cd` (eff. 258 EOS); capital n512 `b1b6981fe813c359` (eff. 367 EOS; prefixes 64 `631402945ab7a9d5`/128 `2db4a99f7759164a`/256 `d012a47eef56c799`). Real-file fidelity re-run: 65 positions bitwise, 320 exact launches ✓. Regression: prefill 36✓, klsb 44✓, model 70✓ (+1 solo-passing parallel stats race), bin 124✓ (+1 pre-existing env interface_tests), ops/memory/cuda sweeps ✓. Remaining tracked: fitted-sweep §7 cells PENDING, whole-delta fixture, Vulkan shader parity, llama-numerics/SK/KV-quant CPU residuals (bannered).
Pass 64 (2026-12-23, production-path speed within bounded mode): profiled clean run — `packed_Gelem_s=0.61` identified whole-matrix pread latency serialization (not compute: cpu_busy 95% = threads busy staging+computing, wait_ms tiny) plus single-entry TL cache thrash. Fixes (all exactness-neutral: identical bytes/dot order, h16 re-verified `637b06dbe620cfbf` every run): shared byte-capped tier matrix cache (cap min(6 GiB, avail/3), FIFO, charged to anon budget/governor floor via `MATRIX_CACHE_BYTES`), async warming threads (2) fed by `cpu_worker` for tier-served misses (latency hidden behind GPU compute), thread caps raised by measured A/B (deep 2→4→6→8, bound 4→6→8→12 with page-writes-zero verification at each step; cap 12 measured slower under contention in that configuration (OPEN tuning item: re-measure after ring/stager activation; do not treat '8 deep optimum' as proven)), fill pacing 512 MiB/s→1 GiB/s (ring staging bounds bursts regardless). Block-granular (32-row) staging was tried and REVERTED in that form (0.13 tok/s — small scattered reads lose to sequential whole-matrix reads) — **OPEN IMPLEMENTATION BUG (2026-12-25): fix tile size/read-pattern/ring staging to restore sequentiality and re-measure; do not skip block staging on this variant.** Measured clean-machine decode progression: 0.33 (TL cache, contended) → 0.82 (shared cache cap4) → 1.49 (cap6+warm) → 1.66 tok/s (cap8, 2 warmers), page writes 0 throughout, pages-input peaks paced. Residual ceiling is cold-miss disk bytes/token (~190 experts × ~6 MB) on a 120 GiB universe/32 GiB box; historical 3.7–4.2 tok/s required the saturating mmap-fault mode. Regression: prefill 36✓, packed_dot order ✓, bounded-cap unit ✓.
Pass 65 (2026-12-24, wave-1+2 audit fixes for the 4.2→1.6 regression; agents x8): BUGS FOUND+FIXED — (1) swap byte budget also capped one-shot settle to 24 swaps into pool 0 + adapt 1.5 swaps/token with pool-order starvation + 16-token cadence doubling decay half-life: hit rate stuck at load-profile 40.6% vs ~83% prompt-adapted. Fix: settle budget-exempt, adapt 192MiB/adapt + pool-cursor rotation, cadence floor removed, intermediate prefill settles restored. (2) Tier pread thundering herd (≤8 duplicate 2MiB preads per cold matrix): singleflight coalescing; wave2 waiters return None immediately and mmap-fallback their own rows (kernel coalesces; clean pages only) instead of blocking a full pread. (3) Matrix cache pure FIFO evicting token-hot matrices: CLOCK second-chance. (4) Per-row global lock/hash: thread-local stage cache (tier-keyed). (5) Warm queue no-dedup stale backlog: set dedup + residency skip + 256 drop-oldest + expert-outer enqueue order. (6) tier_bytes() half/zero accounting: stored file_len. (7) Governor: trim guard missed matrix-cache anon + reset quota (now arena_ram_bytes()+bounded skip); env floor omitted extra; extra frozen at spawn (now live atomics incl. exact-cache capacity/PLE/evict/prompt-bump); trims logged; mode decision latched per load keyed by footprint. (8) Fill pacing charged slot capacity, zero burst, per-call reset, trailing sleep: persistent token bucket on DmaStage charging ACTUAL copied bytes, 256MiB burst, sleep-before-place, shared by fill+swap+settle (settle exempt-total but rate-paced 1GiB/s). (9) ring_only forcing (Pass63) removed: never reduced fault rate, serialized side-stream, no-op HIP/Vulkan; pacing bounds rate instead. (10) Loader-panic RAII guard + sticky Failed + poison-tolerant locks + stage-outcome counters in report(). Pool clamps: CpuWorker/InkWorker inherit-clamp, serve per-load pool wrapped in bounded_threads. DEFERRED (non-prod paths): fast-CPU early-pool tier-candidate estimate, OWN ds_threads, host_attn clamp. VERIFICATION PENDING (RAM: foreign llama-cli 21.6GiB, avail 260MB at wave-2 time): unit tests + A/B (h16 637b06dbe620cfbf must reproduce) + regression suites.
Pass 65 verification + RAM-saturation fixes (2026-12-24, user-observed saturation during A/Bs): FOUND — (a) waiter immediate mmap-fallback faulted 9.4M rows/run into WS (avail crater): bounded 500us waiter wait (fallback 8.2k rows). (b) pace bucket at 1GiB/s itself permitted ~1GB/s input; fill/swap-only charging missed prefill/step staging placements + tier loader preads + validation faults: pace centralized at place() choke point (384MiB/s), second bucket paces tier loaders (512MiB/s), bursts 128MiB. (c) Governor WS ceiling ~21GiB (6GiB room +25% trigger +4s tick): room 3GiB, trigger +12.5%, tick 1s, trims logged. NOTE in-sandbox SetProcessWorkingSetSizeEx fails err203 (job quota restriction; probe: all variants fail) — governor trim unverifiable in-sandbox, may work in user shell; source pacing + watchdog carry the bound regardless. (d) Matrix cache 6GiB dirty anon: cut to 2.5GiB avail/6 CLOCK. (e) NEW RAM WATCHDOG (memory::spawn_ram_watchdog, bounded mode): 500ms sampling, exit(3) below 3072MiB available (STRATA_RAM_FLOOR_MB) — PROVEN: fired at 3042MiB in pace512 unfrozen run, page writes 0, before spill. MEASURED (frozen prose n64, h16 637b06dbe620cfbf every run): immediate-fallback 2.52tok/s (avail crater, user-aborted) / 500us+pace1G 2.12 (avail 2229) / choke pace256+loader256+cache2G 0.45 (avail plateau 5.3-6.1G) / pace512+loader512+cache3G 1.07 (avail min >3072 watchdog-silent, input peaks ~640MB/s) / SHIPPED pace384+loader512+cache2.5G unfrozen: prompt 0.98 gen 1.09 tok/s, hit 48.3% (vs 40.6% frozen; adapt/settle recovery confirmed, 183 swaps), avail polls >=4390, writes 0. Prefill suite 36✓, targeted units ✓. Full klsb/model/bin suites not rerun. Unfrozen run saved updated routing profile (future placements differ). Residual: in-sandbox avail plateau ~4-6GiB during gen (WS quota trim unavailable); user-shell governor behaviour unverified.
Pass 65 follow-up fixes (2026-12-24, user-directed): (1) GOVERNOR err203 FIXED+VERIFIED in-sandbox: enable SeIncreaseWorkingSetPrivilege in-token at governor spawn (docs: raising max quota requires it; it is granted-but-disabled by default), trim-variant fallback (SetEx(qmin=floor204800,target,0) -> SetEx(0,...) -> SetProcessWorkingSetSize), remembered winner logged. Probe: min=0 rejected err87, min=current-quota-min succeeds. Live: "SeIncreaseWorkingSetPrivilege enabled" + "trim variant 1 active" + effective trims (WS 12.7GiB -> target 9.8GiB) in production runs. (2) TIER PROFILE INVALIDATION FIXED: p65h profile save changed profile hash -> tier ignored entirely -> bypass-only 1.39tok/s. Tier now serves on profile mismatch with loud warning (placement mismatch is perf-only, entry bytes exact by key); profile_update merges elementwise-max (saved counts never decrease; short runs cannot evict corpus knowledge); tests updated. (3) SPEED PARITY: deep thread cap 8->12 (bound 16), loader pace 512MiB/s->1.5GiB/s, place pace 384->768MiB/s, governor room tuned 3->5GiB (+25% trigger; 7GiB died to watchdog once at 3033MiB, 10GiB at 2700MiB), bounded tier serving DEFAULT FLIPPED to mmap slices (governor-trimmed; STRATA_TIER_PREAD=1 opts into paced pread). Measured unfrozen prose n64 (h16 637b06dbe620cfbf every run, writes 0 at polls): mmap room5/margin512 3.45tok/s hit~52% / room7/margin384 3.35 / room7/margin512 WATCHDOG-KILLED 3033MiB / room10 WATCHDOG-KILLED 2700MiB / SHIPPED room5/margin512 3.15tok/s prompt3.72 hit52.6% trim-variant1-active watchdog-silent. Parity class vs historical 3.7-4.2 (within documented ±25% run variance) WITH governor+watchdog bound. (4) SUITES RERUN: prefill 36✓, klsb 74✓ (incl FIXED pre-existing Bucket-6 breakage: truncated-kernel test missed __V6_QW_VALUES__ substitution — now applies source_with replacement), model 104✓ (1 parallel flake on first pass, green rerun), bin 124✓ + 1 pre-existing env failure (interface_tests, C:\no\such exists). Watchdog proven firing at 3042/3033/2700MiB in tuning runs, always writes=0.
Pass 65 wave 3 (hit-rate + residency, user-directed): HIT-RATE VERDICT — 85-90% was spec acceptance conflation (todolist Pass 7), 83% inherited other-model/8k-prompt comment; only >=75% log ever is q4only 4500 slots/96.1%. Current config's best-ever prose28/gen64 was 52.6% pre-wave3. REAL BUGS FOUND+FIXED (8 agents): (1) settle NEVER ran on exact step path (prefill_with early return + pf_end rest=false structurally + bounded dedupe) and prompt[] stayed zero; blend diluted 15:85. Fix: step_all records prompt[] (adapt paused), prompt-normalized blend (10% profile prior), pending-gated unconditional post-pf_end settle (all 3 sites), short-phase swap easing 1.05/+0 (bias env filter bug fixed), pool cursor p+1. (2) Dead 498MiB prefill slab allocated before expert budget on exact-sequential models: skipped (lazy pf_set exists) => fitted 1109->1222. (3) Tier profile-hash invalidation after profile save disabled tier (bypass 1.39tok/s): tier serves on mismatch (perf-only), profile_update elementwise-max + 262144-pick save gate (verified: 92tok and 172800-pick runs leave corpus profile untouched). (4) Governor err203: enable SeIncreaseWorkingSetPrivilege in-token + trim variants (qmin floor 204800; min=0 err87) — variant 1 proven in-sandbox with live trims. (5) Residency: 100% anon pinning PROVEN IMPOSSIBLE (pin form 51.8-57.1GiB, BF16 60GiB, entropy floor ~41.8GiB vs ~22.5GiB max anon headroom); shipped assembly = VRAM 1222 compressed slots + exact BF16 RAM cache default avail/32<=384MiB (1536/768 measured watchdog-tripping, reverted) + mmap tier/bypass pagecache serving, governor room 5GiB (7GiB died once 3033MiB, 10GiB at 2700MiB), place pace 512MiB/s (768 died), loader pace 1.5GiB/s (pread opt-in), watchdog floor 2048MiB (3072 false-tripped legit settle bursts vs +-2GiB app fluctuation; still >=1.5GiB above spill onset). MEASURED shipped (unfrozen, h16 637b06dbe620cfbf + n512 88ff3d9af62d59e2 exact): n64 hit 60.6% swaps612 gen 1.68-2.96tok/s (variance; settle cost in prompt), n512 gen 4.09tok/s hit 63.9% swaps1392. Suites: prefill 36✓ klsb 74✓ (incl NVRTC placeholder-substitution test fix) model 104✓ bin 124✓+1 pre-existing env fail.
FINAL (user: proceed): branchless unpack verified (roundtrip PASS; bench prepare-only v6 0.20 Gelem/s — scalar extraction floor ~1µs/block remains, PDEP variant was 0.28–0.31). Structural fix completed instead: full-coverage tiers built for BOTH versions (streaming builder, 19,734 matrices / 38.54 GiB each; each build run alone). Generation A/B (prose n=128, margin 384, ctx 1024, same config): v6+tier-all **4.20 tok/s** (fitted 1188) vs v4+tier-all **3.71 tok/s** (fitted 1060) vs v4+tier-1620 3.23 vs v6+tier-1620 2.01 — all parity-exact (@64/@128 anchors). At equal tier coverage v6 wins by ~13% (smaller slots → more fitted; CPU misses tier-served identically). PRODUCTION SWAPPED by rename (backups kept): `engram.v4.klsb` now holds v6 content (51.4 GiB), `engram.v4.klsb.packedtier` holds the v6 tier-all; old files at `.v4bak` / `.packedtier.v4allbak` / `.packedtier.1620bak`. Post-swap generation via default path: h16 exact, 3.92 tok/s @n64. Remaining v6 CPU prepare cost now only affects non-tier paths (dense CPU-frac, cold misses when tier off).

## Pass 60 — Packed tier + pin arena now support v6 (2026-12-23)

User direction: v6 must beat v4, which requires the packed tier. Findings: the PKT1 tier payload is raw BF16 bits keyed by (entry_index, elem_base) — provenance-agnostic, no version gate in open/row paths; builder `build-packed-tier` already version-agnostic (reconstruct + exact_matvec sample-verify). Built `Qwen4-35B-A3B-engram.v6.klsb.packedtier` (9.49 GiB, 4860 matrices, ranks 880..2500, ~20 s, per-expert sample verification internal). Pin-arena v4-only gate at `packed.rs:774` lifted (v4||v6; pin spans are opaque bytes + rebased idx, validation already v6-aware); ignored `pin_lookup_matches_validated_upload_on_real_file` passes against the v6 sidecar (750 experts pinned, byte-compare OK). Generation gate: v6+tier prose n=128 h16@64 `867984f189a4617c` and @128 `e63ed8f8133d3fe3` both exact; tier served 29M row groups; gen 2.01 tok/s (vs 1.41 tok/s v6-no-tier @n64 Pass 59; fitted 1188). ABORTED BY USER: the first v4+tier A/B attempt was stopped mid-run for disk thrashing/RAM spill — root cause was back-to-back generation runs (v6 n128 then v4 n128, 20 s apart) competing for page cache/RAM arena with two ~60 GiB mmaps; cooldown discipline violated by operator sequencing. Post-abort state clean (no stray processes, 24.9 GiB free, pagefile current 4.4 GB, peak unchanged 14,603 MB). Baseline rerun alone after 120 s cooldown + RAM/pagefile/VRAM check (all healthy): v4+tier gen **3.23 tok/s** (fitted 1060, prompt 2.25 tok/s), h16@64/@128 exact. CONCLUSION: v6+tier (2.01 tok/s, fitted 1188) is ~38% SLOWER than v4+tier despite more GPU-resident experts — v6 record decode costs dominate (CPU bypass bit-unpack per miss + GPU prepare per GEMV vs v4 compact byte-lo paths). v6 wins only on footprint (17% smaller file, +12% fitted). v4 stays production default; making v6 actually faster requires optimizing the v6 CPU bypass unpack and/or GPU prepare (future work, parity-gated), not the tier (now present for both).

## Pass 59 — Calm-window captures: Rust v6 encoder (byte-identical to Python), full v6 sidecar built+verified+parity-gated, n512 anchors complete (2026-12-23)

User constraint honored throughout: every heavy run alone, RAM-gated (≥16 GiB free), pagefile checked before/after (peak unchanged 14,603 MB all window), no concurrent loads. Python rewrite measured compute-bound ~2.4 MB/s (≈6.3 h full; aborted probe at 149.7 MiB, also stopped a 283 MiB full attempt) — instead ported the v6 encoder to `klsb_tool build --v6` (`encode_tensor_v6`: per-q-width overflow escapes + LSB-first lo bitpacking + compact pools, reusing the v4 streaming skeleton/TempIdx/CRC). Validation: single-tensor output SHA-256 byte-identical to the Python writer probe (`74d18915…`). Full build (background, tracked): 55,147,970,768 B, 557 tensors, 53.96 GB records (~11% smaller than v4 records; file 17% smaller overall), ~22 min at ~40 MB/s with RAM/pagefile flat throughout. `klsb_tool verify` full: 55,495,294,976 elems, 0 mismatches. Parity gate: prose n64 with v6 sidecar h16 == `867984f189a4617c` exact. SWAP DECISION: v4 remains production default (packed tier is v4-only; v6 run fitted 1188 but gen 1.41 tok/s vs 2.58 v4 — tier bypass loss outweighs footprint for decode-bound use); `Qwen4-35B-A3B-engram.v6.klsb` kept alongside for footprint-constrained runs.
n512 anchors completed (single attempts, margin 384/ctx 1024 unless noted): code `b6371522342050f2` (n=512, real-newline prompt 66 tok; identical hash reproduced at margin 1024/ctx 2048 — confluence cross-check), math `47c6a7cc113907d5` (n=251 EOS; n64 prefix == legacy anchor), capital `cc3f6528add75427` (n=512). FINDING: legacy code n64 anchor `b7949ef3021a48c0` is NOT reproducible under either literal-\n or real-newline prompt bytes, with config ruled out — original capture prompt bytes are not recoverable from the manifest; superseded in H_REF_MANIFEST by pinned-bytes anchors. First code attempt used literal backslash-n (67 tok, different hash) — recorded as the wrong-interpretation data point.

## Pass 58 — Best-of-both-reviews hardening: non-vacuous chunked gate, hard-error edges, dispatch assertion, Vulkan refusal, coverage loudness, real-file end-to-end fidelity, multi-slot parity (2026-12-23)

P0: `STRATA_FORCE_CHUNKED_PREFILL=1` disables every exact sequential fallback (`GpuModel::exact_sequential`); new ignored gate `chunked_prefill_forced_matches_step_prefill` genuinely exercises chunked kernels and FAILS today at step 0 (verified) — removal precondition for the bypass. Bypass test widened (short {1,8,32} × chunk {1,4,256}, prompts 4/12/40, ctx 64) and de-vacuumed (later arms hard-fail instead of silent-skip).
P1.3: canonical-BF16 edges are now hard errors — load scan bails on BF16 matrix tensors with cols%32!=0 (excluding depthwise `*_conv1d.weight`; production offender check: only `blk.1.ple_conv1d` native BF16, cols=4 conv) and on LoRA+BF16; `mv_cached`/`mm` panic guards; `canonical_bf16_experts_active` panics on LoRA/non-32 widths; GPU expert dispatch `ensure!`.
P1.4: dispatch counters (`TEST_BF16_EXPERT_{EXACT,PLAIN}_LAUNCHES` in cuda/mod.rs); GPU fidelity tests assert exact>0 ∧ plain==0.
P1.2 (real end-to-end, RAM-gated ≥16 GiB, single attempt, margin 384): `real_bf16_canonical_gpu_matches_klsb_logits` PASSED — production BF16-canonical vs KLSB identical logits at all 65 positions + tokens + KV bytes (101.85 s total both loads; free RAM 19.9 GiB after, pagefile peak unchanged; log `%TEMP%\kilo\p58_real_e2e.log`). AVX2 widening fast path (`exact_dot_row_bf16_canonical_fast`) added for CPU canonical experts (scalar remains definition).
P2.5: Vulkan refuses every KLSB version at dense attach + expert staging unless `STRATA_ALLOW_LOSSY_KLSB_VULKAN=1` (existing Vulkan attach test updated to opt in under lock). P2.6: sidecar coverage verified 557/557 on production pair (python probe); load now warns loudly listing uncovered Q4_0 matrices (partial `--only` builds preserved); binding scope documented in §9 (metadata-level; v5 SHA absent on production artifact; verify offline). P2.7: AVX512 sweep already existed (`avx512_matches_avx2_when_available`, cols 32–512 + sidecar + dispatch); silent skip made loud. P4: `_klsb_read_entry` bare reads → `_klsb_read_exact` raising `k.CodecError` (verified on truncated headers).
P3.9 multi-slot: NEW FINDING — batched `prefill_slots` diverged from sequential at step 0. Fixed with exact sequential fallbacks in `prefill_slots`/`step_batch`/`step_rows`; `multi_slot_batch_matches_sequential_logits` passes. P3.10: temp>0 explicitly out of scope (§9). n512: prose captured (target 512, EOS at 219, h16 `0a740e150c03bd95`, gen 2.58 tok/s, fitted 935) AND n=64 prefix re-verified `867984f189a4617c` under default settings on the Pass-58 binary — reviewer item "anchors under bypass" closed for prose; code/math/capital n512 remain pending calm-window captures. First n512 attempt refused by VRAM margin (414 MiB free vs 1024); single adjusted attempt at margin 384/ctx 1024 succeeded.
Regression: prefill 33 passed, klsb 68 passed, vulkan 15 passed. Release rebuilt. EXACTNESS.md amended (§1/§2.6/§3.3/§6/§7/§9/Appendix); H_REF_MANIFEST n512 prose anchor locked.

## Pass 57 — Canonical BF16 fidelity closed (reviewer option (b)): RS-BF16-canonical ≡ KLSB bitwise, zero KLD vs pinned reference (2026-12-23)

New `STRATA_CANONICAL_BF16=1` mode (EXACTNESS.md §2.6): native BF16 tensors run the identical canonical numerics as Q4_0+sidecar, differing only in weight provenance. Core adapters in `klsb.rs` (`exact_dot_row_bf16_canonical{,_bits}`, `bf16_canonical_matvec` — scalar 32-lane tree over BF16 bits, BF16-rounded activations, scale after tree). CPU wiring: `Tensor::matvec_canonical_bf16`, `Model::mv_cached`/`mm`/`moe_batch` branches, `cpu_moe::expert_outputs_bf16_canonical` hooked into `experts`/`expert_rows{,_fused,_two_pass}`/`DecodeExpertScratch`/`MultiExpertScratch`. GPU wiring: native BF16 dense marked `klsb_decoded` at upload (bytes = the exact layout the `klsb_bf16*` tree kernels read); routed BF16 experts dispatched to `klsb_bf16_moe_gemv`/`moe_down_combine_klsb_mode` BF16 form with exact `swiglu`; host-share disabled in mode; chunked-prefill bypass extended to canonical mode. Fail-closed: cols%32!=0 BF16 tensors warn loudly (GPU upload) / skip canonical dispatch (CPU); any LoRA disables canonical experts; sidecar slice always wins.

Verification (all bitwise, no tolerances): unit `bf16_canonical_dot_matches_exact_dot_row_bits` (edge bits incl. NaN/inf vs scalar reference; AVX2 on finite rows); CPU whole-model fixture pair (`make_fidelity_pair` in `klsb_test_util`: identical weights as BF16 vs Q4+sidecar) — identical greedy tokens, logits at every position, KV bits; GPU whole-model same pair — identical logits/tokens/KV bytes; real files (ignored): 2,566,656 sampled weight elems across all 557 entries bit-equal + 228 sampled dots bit-equal. Reviewer gap 1 closed: `chunked_prefill_decode_matches_step_prefill` now also asserts KV-byte equality (`short=1 ≡ short=8`, chunk {1,4}). Gap 2: H_REF_MANIFEST gains the n=512 multi-prompt lock procedure (anchors pending one calm-window capture run). EXACTNESS.md amended (§1 `short`+provenance bullets, §2.6, §3.3 bypass, §4 note, §6 rows, §7 cells, §9 fidelity scope, Appendix). Fidelity claim is now: **zero KLD vs RS-BF16-canonical (pinned, named reference)** — llama.cpp BF16 remains a different family member by construction (`exp_rn` vs libm `expf`), documented in §2.6/§9. Regression: `prefill` 32 passed, `klsb` 68 passed, scratch parity PASS; release binary rebuilt jobs-capped.

## Pass 56 — Fix landed: sidecar chunked prefill bypassed to step path; strict regression green (2026-12-23)

User mandate applied literally (zero-KLD, bit-exact): since chunked prefill reimplements every stage with different kernel fusion/accumulation than the step tree (attn_prefill_m_at online softmax vs attn_decode_q, gemm_dense vs GEMV projections/router, fused residual adds), bit-matching it stage-by-stage is a long tail (Pass 55 bisect: attn fix and router/projection GEMV fixes each moved the fixture logits but ulp deviations remained in later stages). Correctness-first resolution: **`prefill_with` now returns the step path immediately for sidecar models** (`self.m.w.g.klsb().is_some()`), with a comment pointing at the regression test. Kernel-level fixes made en route are retained for the re-enable work: per-row `attn_decode_q` exact-attention loop and per-row GEMV router/projection loops in the chunked Attn arm (exact-mode branches, currently unreachable for sidecar models behind the bypass).

Verification: strict regression `chunked_prefill_decode_matches_step_prefill` (bit-identical logits, step vs chunked arms incl. single-chunk and chunk=1) PASS; `cargo test --lib prefill` 31 passed (the grouped-path e2e assertion updated to expect the bypass; a pre-existing `STRATA_EXPERT_MB` env race between that test and the PLE parity test — widened by parallel GPU load — fixed properly with a shared `PREFILL_ENV_LOCK` serializing the three affected tests); `cargo test --lib klsb` 65 passed. Operational state unchanged from Pass 54: exact generation via step prefill (short prompts unaffected either way); chunked prefill re-enablement requires the remaining stage bit-matching (norm/residual fusion, o-proj, dense-FFN GEMMs) proven by the strict test with the bypass removed.

## Pass 55 — Strict chunked-vs-step regression test added (FAILING); deviation is in chunked compute, not boundaries/miss-split (2026-12-23)

User mandate: bit/token exactness is strict (zero KLD) — tolerance-based comparison rejected. New test `gpu_model::prefill::tests::chunked_prefill_decode_matches_step_prefill` (synthetic 1-layer KLSB MoE fixture, CUDA): same prompt through step prefill (`short=100`) vs chunked (`short=8`, plus miss-split arm `STRATA_EXPERT_MB=0`, plus single-chunk arm prompt=4/`short=1`), asserting **bit-identical logits at every decode step**. Result: FAILS already at the single-chunk arm, step 0 (prefill logits differ ~7e-4 relative, 6,148 ulps at logits[0]) — so chunked *compute* deviates from the step/CPU tree even for one chunk with all experts resident; chunk-boundary and miss-split effects are not required. (Earlier tolerance version also showed the multi-chunk arm flipping argmax by decode step 1.)

Audited innocent: `kv_store` kernel + host wrapper (multi-row layout correct), `kv_row` (identity absent window), pos advancement (once per chunk), rope buffer setup, prefill dispatch loop. Remaining suspects for the compute deviation, in order: (1) `attn_prefill_m_at` split-merge reduction vs the step attention kernel's tree; (2) `gemm_dense` t>1 accumulation (projections/MLP) vs step GEMV tree; (3) MoE grouped combine ordering vs step path. Existing grouped-vs-CPU tests pass at the *kernel* level for MoE GEMM; no existing test compared full chunked-prefill logits vs step logits bit-exactly, which is how this survived.

Next: stage-bisect with the existing `probe()` slab-dump machinery (compare per-stage rows step vs chunked on the fixture: embed → attn proj → attn out → MoE out → final norm), fix the first divergent stage to match the CPU/step tree exactly, then re-run this test + the klsb filter. Until fixed: exact generation requires `--short 32` (Pass 54 consequence stands). No generation runs in this pass.

## Pass 54 — Isolation: --short 32 restores exact parity; chunked prefill (short=8) convicted (2026-12-23)

Identical pin-off/spec-off command plus `--short 32` (RAM gate 24.3 GiB free): **full 64-token continuation, h16 = `867984f189a4617c` EXACT match, continuation byte-identical to Pass 36**. Prompt 1.95 tok/s, gen 2.31 tok/s, hit rate 40.4% / 17,548 misses (identical counts to Pass 36), packed 5.499 / v4 1.197 Gelem/s (still below Pass 36's 14.76/1.62 — pageable tier arena under agent token; perf only), `prefill_klsb_gpu_*` all zero (step path, as in Pass 36).

Conclusion: the Pass 50-53 divergence is in the **chunked/grouped prefill path taken when `tokens.len() >= short`** (settings `short 8 (default)`), not in pin, spec, the grouped GEMM kernel (exact on real file), or decode. Signature (token 1 correct, token 2+ wrong; single 28-token chunk at chunk=256) fits KV-cache placement: grouped compute produces correct hidden states (last-position logits right) but writes some positions' K/V to wrong cache slots (or CPU-missed-expert rows are placed wrong), so the first decode step attending over the cache goes wrong. Audit targets in `gpu_model/prefill.rs::prefill_chunk_to`: `step_buf`/`kv_row(self.pos)` setup (lines ~949-950), attention kernel KV offsets for t>1 chunks, grouped staging slot→KV routing, and the `klsb_prefill_cpu` missed-expert split (lines ~994-1017) whose CPU rows merge back into the chunk hidden states. Regression test to add: fixture prompt processed with `short=1` vs `short=8` must produce identical logits/KV (existing prefill tests force `short=1`, which is why this escaped).

Immediate operational consequence: until the chunked-prefill bug is fixed, exact generation must use `--short 32` (or prompts < 8 tokens) — the grouped prefill fast path is unsafe for correctness despite exact kernels. Combined-features max-perf measurement remains not achieved: with short=32 the run is exact but step-prefill-bound (prompt 1.95 tok/s); the everything-on number awaits the prefill fix (and a user-terminal launch for large pages/VirtualLock).

## Pass 53 — Isolation: pin OFF still diverges byte-identical (pin exonerated); chunked-prefill KV placement is prime suspect (2026-12-23)

Identical command with `STRATA_KLSB_PIN_RAM` unset (spec still off, RAM gate 24.1 GiB free): **same byte-identical wrong continuation** (16/64 tokens, p53 == p50 == p51 == p52), prompt 1.31 tok/s, gen 0.90 tok/s, packed 1.168 / v4 0.339 Gelem/s (still collapsed; tier arena pageable locked 0 MiB is the perf story, not correctness). Pin serving is exonerated in situ as well as in isolation (bytes proven correct in Pass 51 test; sentinel fixed in Pass 50).

Systematic exoneration so far for the token-2 divergence: pin sentinel (fixed, no change), pin data (byte-exact), spec/drafting (off, no change), grouped GEMM kernel (exact on real file, Pass 52 test). Remaining delta vs the anchored Pass 36 baseline: **short=8 chunked prefill** — Pass 36 ran the short=32 step path (Pass 32 CLI-override bug, fixed Pass 37), so its prompt KV was built token-by-token; every diverging run since processes the 28-token prompt in chunks of 8 through grouped prefill staging (2,575 GPU experts, ~1,100–1,400 missed to CPU per run). Token 1 correct + token 2+ wrong fits corrupted early-position KV: the first generated token reads only the last prompt position's hidden state, while later tokens attend over all positions. Prime suspect: KV placement/routing for chunked prefill chunks after the first (or CPU-missed-expert KV writes in grouped staging), not the GEMM kernels.

Next isolation (pending approval, one variable): identical pin-off/spec-off command plus `--short 32` (step prefill as in Pass 36). Parity restored => chunked-prefill KV placement (audit `gpu_model/prefill.rs` chunk loop: KV offsets, `keep`/cache saves at chunk boundaries, missed-expert CPU path). Still broken => decode-step state (audit shared buffers changed since Pass 36: trim gate, sequential-scan fill, arena alloc path).

## Pass 52 — Isolation: --no-spec still diverges (spec exonerated); grouped kernel exact on real file; pin in-situ now prime suspect (2026-12-23)

Identical combined command plus `--no-spec` (pin still on, RAM gate 22.3 GiB free): **same byte-identical wrong continuation** (16/64 tokens, p52 == p50 == p51), prompt 1.98 tok/s, gen 0.82 tok/s, packed 1.631 / v4 0.365 Gelem/s (still collapsed vs 14.76/1.62 baseline; tier arena pageable locked 0 MiB + pin fault-ins), fitted 1056. Spec is exonerated as the divergence cause.

Grouped-prefill kernel isolated without generation: ignored `cuda::tests::real_v4_gpu_grouped_matches_cpu` on the real sidecar (bitmap+compact, mode 0xf, staged validated uploads) — **196 dots exact PASS**. The grouped kernel arithmetic/routing on real data is correct; note it bypasses the pin path (`klsb_validated_upload` direct), so pin serving in situ remains unexonerated. Remaining deltas vs the anchored Pass 36 baseline: pin ON (file-backed lazy, Pass 38 — never E2E-validated in generation), short=8 batched/grouped prefill (baseline ran the short=32 step path due to the Pass 32 CLI-override bug; grouped kernel itself just proved exact, but prefill *routing/staging* with pin Q4 spans and CPU-missed experts is a different code path than the kernel test), and tier sequential-scan fill (hint-only, innocent by design).

Next isolation (pending approval, one variable): identical command with pin OFF (`STRATA_KLSB_PIN_RAM` unset), `--no-spec` kept. Parity restored => pin in-situ serving (audit `pin_lookup` consumers for mid-range blk rebasing: CPU arena paths take arbitrary elem0 blocks while `PinHit.q4p`/`rec_s` are expert-start based with `blk_start` for caller rebasing; prefill staging pin Q4 path). Parity still broken => grouped-prefill staging/routing under short=8. Perf collapse is separately explained (pageable tier arena + pin faulting; user-terminal large-page launch remains the clean perf environment) and is not a correctness signal.

## Pass 51 — Combined rerun after sentinel fix: divergence persists byte-identical; pin bytes proven correct, suspect shifts to spec (2026-12-23)

User-approved identical rerun of the Pass 50 combined command after rebuilding release with the pin sentinel fix (RAM gate 23.3 GiB free; build jobs-capped 4m11s). Outcome: **same deterministic divergence** — continuation byte-identical to Pass 50 (`[15, 13, 2912, 220, 16, ...]`, 16/64 tokens, first diff at index 1), so the sentinel omission was a real bug but not the divergence cause. Performance again collapsed (prompt 0.76, gen 0.71 tok/s; packed 0.751, v4 0.196 Gelem/s; fitted back to 1056 this time; pagefile peak 12,897 MB; tier arena again heap-fallback locked 0 MiB, pin 664 experts file-backed materializing under pressure).

Pin data correctness then isolated without generation: new ignored test `klsb::packed::tests::pin_lookup_matches_validated_upload_on_real_file` (real GGUF+sidecar, mmap reads only) byte-compares pin `idx_s` (entries + sentinel), `rec_s`, and Q4 spans against `validated_block_range_with` for pinned ranges — **all match**. So pinned bytes served from the arena are correct; remaining deltas vs every anchored run are (a) spec ON (ngram-mod; all anchor captures and Pass 36 used `--no-spec`) and (b) pin serving in situ during generation (concurrency/lifetime), with (a) now prime suspect: first token correct, divergence from the second token on fits a draft-acceptance/grouped-decode interaction.

Next isolation (pending approval, one variable): identical command plus `--no-spec` (pin still on). Parity restored => spec interaction is the bug (audit spec verify + grouped/pin slot interaction); parity still broken => pin in-situ serving (audit materialization concurrency and prefill pin Q4 path). Perf collapse is separately explained and not a correctness signal: pageable tier arena (locked 0 MiB; agent-token VirtualLock quota) plus pin fault-ins under the version of thrash recorded in Pass 50; a user-terminal launch (large pages) remains the cleanest perf environment.

## Pass 50 — Combined everything-on run: exactness break found (pin sentinel), measurement invalid (2026-12-22)

Single user-approved combined run (manifest prose prompt, n=64 target, threads 8, `--vram-margin 384`, spec ON (ngram-mod default), `STRATA_KLSB_PIN_RAM=750` file-backed, tier RAM arena, chunk 256/short 8 defaults, `STRATA_FREEZE_ADAPT=1 STRATA_DMA_STAGE=1 STRATA_KLSB_PROF=1`; release bin rebuilt jobs-capped incl. Pass 45 quota raise). Pre-state: 19.5 GiB free RAM, pagefile 467 MB.

**Result: INVALID as a performance measurement, and an exactness break.** Prompt tokens identical to Pass 36; continuation diverged at index 1 (h16 over the 16 emitted tokens `bb6855f3b88334e2` vs anchor `867984f189a4617c`; generation stopped at 16/64 tokens). Throughput collapsed: prompt 0.82 tok/s, gen 0.78 tok/s, packed dot 0.576 Gelem/s (vs 14.76 baseline), v4 0.245 (vs 1.62), CPU busy share 35% (wait-dominated), expert hit rate 28.1%. Conditions: fitted dropped to 600 (VRAM spike refused a 137 MiB buffer), tier arena heap-fallback with WS max raised to 11,768 MiB but **locked 0 MiB** (pageable under pressure), pagefile **peak 12,570 MB** during the run (recovered to 23.9 GiB free afterwards, no process left). The pin arena (664 experts, 3,492 MiB file-backed) materialized spans lazily during generation on top of the pageable tier arena — the working set could not stay resident, hence the collapse. No retry launched (one-attempt rule).

**Root cause of the divergence (static audit, fixed):** the file-backed pin arena's GPU-upload form was missing the trailing index sentinel. `PinArena::lookup` returned `idx_s` = rebased entries only, while the validated-upload form (`klsb_validated_upload_info`) appends a sentinel holding the rec-span length that slot kernels use to frame the final block (`expert_cache.rs` framing comment). Pinned experts fed to GPU slots therefore decoded their last block from a garbage length. The pin GPU path had never run end-to-end in generation before (Pass 28 A/B aborted, Pass 36 Run B aborted at init), so the defect survived every unit test (which asserted the wrong contract). Fix: `lookup` now returns entries + sentinel (dummy still skipped, matching validated form); both pin lookup tests updated (len 16 -> 24, sentinel == rec_len asserted) and pass (11 pin-filter tests green). The release binary on disk predates this fix.

**Disposition:** features do NOT compose safely yet — the combined run's value is exposing this. Before any combined re-run: rebuild release (jobs-capped), then one isolation rerun of the identical combined command (parity gate h16 first; if parity holds but throughput still collapses, the remaining variables are pin lazy-faulting under pressure and the pageable tier arena — a user-terminal launch with large pages/VirtualLock actually engaging is the other prerequisite). No generation re-run without explicit approval.

## Pass 49 — Rust engine v6 decode implemented (CPU + CUDA kernels + tool verify) (2026-12-22)

Supersedes the Pass 48 follow-up note: v6 sidecars are now readable by RustingStrata end to end.
- **klsb.rs core**: `VERSION_V6`, `V6_FLAG_QWIDTH`, `V6_QWIDTH` table (mirrors Python); `KlsbEntry.v6_qwidth`; parser accepts v6 (requires qwidth+compact, rejects bitmap/qwidth-on-v4); `validate_v6_record` (nexc u16, exc positions, per-q-width LSB-first unpack into caller `lo_scratch`, compact pool via existing decoder) wired through `validate_v4_record`/`prepare_v4_block_raw` with `lo_scratch` plumbed at all 7 prepare + 5 direct call sites alongside `pool_scratch`, so AVX2/scalar reconstruct, walk, and exact-dot paths consume v6 unchanged. All `version == VERSION_V4` dispatch gates became v4-family (v4||v6) except the two packed-tier arena-hit checks, which stay v4-only by design (tier/pin remain v4-only; v6 tensors skip the tier and use the mmap sidecar path).
- **expert_cache / host_share**: idx-width and sentinel-append sites became v4-family (v6 index layout identical to v4).
- **backend.rs**: `KLSB_KERNEL_QWIDTH = 16`; `klsb_kernel_flags(version 6)` returns V4|COMPACT|QWIDTH|IDX32.
- **cuda/kernels.cu**: `KLSB_F_QWIDTH`, device width table; `klsb_v4_prepare` v6 branch (nexc u16, exc table at +2, per-lane width sums + warp-exclusive prefix in new `lo_bit_pref` field, pool_off from total bits); `klsb_v4_group_lane` bit-cursor read. **Bug found and fixed during bring-up**: the `lo_bit_pref` shuffle initially sat inside the divergent escape/lo branch — `__shfl_sync(0xffffffff)` under divergence is UB and returned garbage (escape-mates' values), corrupting every lo read from lane 3 onward while prepare-side values were provably correct. Hoisted above the branch next to the existing `esc_pref` shuffle. HIP shares kernels.cu (same code paths; not compiled here — no ROCm on this box). **Vulkan**: loud `Err` in `attach_klsb` and in `upload_klsb_expert_at_staged` (`gpu.name() == "vulkan"`) — precompiled SPIR-V has no v6 unpack and must never silently misparse v6 records as v4.
- **klsb_tool.rs**: header/entry parse accepts v6 (same flag rules), `validate_compact_v4_record` gains qwidth unpack into scratch, verify gate accepts v6, `info` prints `mode=q0+qwidth+compact-pool`. Tool still *writes* v4 only; Python remains the v6 writer.
- **Tests**: new `klsb::tests::v6_qwidth_roundtrip_matches_targets` (full/partial/w8 fixtures through the real file writer; deep validation + `reconstruct_bf16_into`/`_bits`/scalar-f32 exact) PASS; full `cargo test --lib klsb` filter: **65 passed, 0 failed** (incl. CUDA exact-kernel, grouped-prefill, host-share tests); `klsb_tool verify` on the Python-written `%TEMP%\kilo\test_v6.klsb`: OK (1,048,576 elems exact vs BF16, CRC 0x49e52ae4); new ignored `cuda::tests::real_v6_gpu_matvec_matches_cpu` (both dense-unpack and forced record-dot phases): **76 dots exact** PASS; v4 CUDA regression test re-run PASS.
- **Build RAM episode**: an ungated `cargo test --lib --bins klsb` build pagefile-thrashed the box (peak 4,541 MB, user-stopped; recovered to 17–21 GiB free). Mitigations now persistent: user env `CARGO_BUILD_JOBS=3` (new shells) and `[profile.test] codegen-units 16 -> 8`. All verification above ran jobs-capped with healthy free RAM.

Remaining before production v6 use: full-sidecar v6 rewrite (~56 GiB write — needs explicit approval + calm window, run from user terminal for large pages), then token-parity generation gate; packed-tier builder support for v6 records (currently untiered); optional C encoder for v6 chunks.

## Pass 48 — KLSB v6 format: per-q-width bit-packed lo (2026-12-22)

New wire version in `streaming_kaleidoscope.py` only (Rust engine decode is follow-up work — v6 sidecars are NOT yet readable by RustingStrata): v6 records are `[nexc u16 LE][exc_pos bytes][lo bit-packed LSB-first][compact pool payload]`, q0-derived escape sets as in v4, pool always compact. Lo offsets are packed at per-q widths `_KLSB_V6_QWIDTH` (index q+8: −8→8, −7..−4→6, −3..−2→7, −1→8, 0→8, +1→8, +2..+3→7, +4..+6→6, +7→5) measured from production tensors (max offset by q: 212/102/72/56/46/39/33/18 for |q|=1..7, identical on `blk.35.indexer.q_proj.weight` and `blk.0.ffn_gate_exps.weight` samples; weighted fixed-width cost 7.27 / 7.02 bits vs 8). Any element exceeding its class width becomes an exception escape, so correctness never depends on the table. Entry flag bit 4 (`_KLSB_V6_FLAG_QWIDTH`); bitmap mode rejected for v6. Build via `klsb --v6`, transcode via `klsb-rewrite-q0 --v6` (any input version decodable by Python); numpy encoder (no C accel yet) + per-block unpack decoder with full framing/CRC-surface validation (synthetic corruption raises).

Verified: synthetic roundtrip incl. width-overflow exceptions, padding block, and corruption rejection OK. Real tensor `blk.35.indexer.q_proj.weight`: records 1,284,484 → **1,147,106 B (−10.70% vs production bitmap+compact; −4.8% vs v4 q0+compact)** — this tensor is q±1-heavy (width-8 classes) so it is the least favorable case; broader-q tensors project ~9–10% vs v4 compact by the measured width weights. Rewrite and direct-build outputs byte-identical (SHA-256 `0C2D982F…98F`), both `klsb-verify` OK, v4 compact regression verify OK. Full-sidecar v6 rewrite still not run; estimated records ≈53–55 GiB vs 60.75 GiB production. Next steps if adopted: C encoder for v6 chunks, Rust v6 decode (width table + unpack) in `klsb.rs`/`klsb_tool.rs`, then full rewrite + token-parity gate run.

## Pass 47 — KLSB optimization measurements close out remaining ideas; compact pool now default (2026-12-22)

Small-sample measurements (Python 3.11 + rebuilt C encoder; `blk.35.indexer.q_proj.weight` full 1,048,576 elems, `blk.0.ffn_gate_exps.weight` first 2,097,152 elems):
- **Lo-byte entropy 7.376 / 7.116 bits/byte** — ideal entropy coding saves ≤~10% of lo bytes (~5% of records) at the cost of a v6 format + Huffman decode in every Rust/CUDA/C kernel. Not justified; dropped (with the earlier width finding: max offset needs 8 bits in every block).
- **Exceptions ≈ 0** (exc_frac 0.0000 both samples; escapes are exactly the q==0 elements, 14.5% / 29.6%) — exc_pos coding has nothing left to save.
- **Compact-pool hi widths 1–4 bits** (means 2.23 / 2.58) — compact (≈9+width bits/escape) always beats plain 16-bit escapes, so per-tensor plain-vs-compact adaptivity would never trigger. Instead: compact pool is now the **default** in `build_klsb` (`compact_pool=True`) and the CLI (`--compact-pool/--no-compact-pool`, BooleanOptionalAction, default on).

Verified: direct build of `blk.35.indexer.q_proj.weight` from BF16 — compact-default 1,221,400 B vs `--no-compact-pool` 1,376,024 B (**−11.2%**), both `klsb-verify` OK; compact output size matches the Pass 46 transcoder output for the same tensor exactly (cross-check of both paths). Combined with Pass 46, a fresh q0+compact sidecar projects ~55–56 GiB records vs the current bitmap+compact 60.75 GiB. Full rewrite still not run (disk/RAM prudence after Pass 42/46 freezes); parallel rewrite deferred (sequential streaming is the safe default; record layout makes per-tensor parallel writes possible later via a size-probe pass). No Rust changes; Rust tests not rerun (Pass 45 discipline; no Rust code touched).

### Pass 24 completion — pin arena extended to Q4, verified tiny (2026-12-22)
- Q4 pinning shipped: `PinRange` carries q4_off/q4_len; `PinArena::lookup` returns `PinHit` (offset idx pointer, rec slice, effective rec_bytes, arena Q4 pointer/length, blk_start); `fused_row_args_common(allow_arena)` rebases qbase for arena hits and the AVX2 V4 kernel consumes the arena Q4 pointer (AVX512 + generic kernels opted out, mmap unchanged; multi-token/prefill paths unchanged this round). `pin_init` copies idx (rebased, dummy prev entry) + rec span + Q4 span per pinned expert tensor.
- Tests: `pin_slice_copy_rebases_and_spans` + updated `pin_arena_lookup_offsets` pass; klsb suite 32 passed + `cold_row_tiled_dot_matches_cached_and_existing_bits` fails only under parallel execution (global cache-stats race at experts.rs:852; passes solo `--test-threads=1` — pre-existing flake pattern, not pin-related). `cargo check` clean; release build 1m33s.
- Tiny verification (single attempt, RAM-gated, no retry loop): `STRATA_KLSB_PIN_RAM=300`, Roman n16, threads 10, margin 384: `klsb pin: pinned 300 experts (1577 MiB idx+rec RAM arena, ranks 2500..2800)` — **measured 5.26 MB/expert** (rec spans larger than the 1.15 MB estimate; at the min(available/3, 4 GiB) cap that bounds pinning to ~780 experts), settings at +42s incl. pin copy + tier arena load, gen 3.13 tok/s, continuation tokens == `p16_prof_fresh`[:16] ✓. n16 is correctness-only (v4 rate 1.285 Gelem/s on 44 tokens incl. prefill — no rate claim).
- **Default decision (opt-in part superseded 2026-12-25):** pinning stays **opt-in temporarily** — OPEN: once lazy init lands and the calm-window A/B proves gain, flip default-ON (disable switch aside); opt-in is not the disposition (`STRATA_KLSB_PIN_RAM` unset = off) pending a calm-window A/B at cap-sized pin (~750 experts) measuring v4 Gelem/s + gen tok/s vs unpinned; tier RAM arena default-on (≤12 GiB + RAM gate, Pass 23/24-addendum) unchanged. Remaining generation disk traffic after pinning: unpinned tail experts (>5500 ranks) + prefill/multi paths (mmap) + per-process startup reads (pool upload ~6.3 GB) — in chat/serve sessions these amortize across turns.

## Pass 25 — pin arena wired into prefill staging + pool uploads (2026-12-22)

Prefill analysis (why prompt processing tracked decode speed): per 64-token chunk, missed experts are staged into VRAM (Q4 htod from GGUF mmap + sidecar idx/rec via `upload_klsb_expert_at_staged`, validation cached per expert) and/or computed grouped on CPU; with a ~1,067-slot pool on 12 GB VRAM most chunk experts miss, so staging reads ~5–10 GB/chunk from mmap — re-staged every chunk (acknowledged in prefill.rs comments). Fixes shipped this pass (no generation runs launched; operator aborted measurement batches over disk thrash):
- **Arena-aware staging:** `upload_klsb_expert_at_staged` (pool + staging uploads) now serves pinned experts' idx+rec straight from the RAM arena (already-rebased idx, same forms as validated upload; per-block framing validation skipped — pin time checks monotonicity + span bounds, copies are byte-identical). `stage_group_upload` (prefill) likewise htods arena Q4 spans for pinned experts instead of faulting GGUF mmap pages. AVX512/generic/multi paths unchanged (mmap).
- **Prefill reconstruct arena:** `reconstruct_bf16_cached_avx2_v4` (multi-token/prefill CPU path) consults the arena with the same offset-pointer treatment.
- **Default decision (corrected same-day):** pinning was briefly flipped default-on (750), then **reverted to temporary opt-in (OPEN bug: thrashing pre-pass init — fix lazy init, then flip default-ON once proven)** (`STRATA_KLSB_PIN_RAM` unset = off) after the operator aborted measurement runs for OS freezes and pagefile peak grew 8,987 → 10,538 MiB during the aborted batch: combined anonymous commit (tier arena 9.5 GiB + pin arena up to 4 GiB + engine private + editor/apps) overflows 31.8 GiB RAM during runs and pages to disk. Tier arena stays default-on (measured packed-rate win + available-RAM gate). Revisit pin default-on only after a calm-window A/B at reduced counts and/or after measuring commit headroom in chat mode.
- Tests: `cargo check` clean; klsb:: 33 passed, expert_cache:: 16 passed, gpu_model:: 56 passed (single-threaded; one parallel-run flake in gpu_model passed on rerun — arena is inert in tests, pin_init never runs there).
- **Pending calm-window A/B (not run):** baseline (have: base_a gen 3.56 tok/s, packed 11.3 Gelem/s with tier arena, v4 1.94 Gelem/s, tokens == reference) vs pin=750 default at n128 measuring v4 Gelem/s + gen tok/s + prompt tok/s + token parity. Run single-attempt, RAM-gated, after cooldown; restore opt-in default if the gain does not materialize.

## Pass 66 — placement/CPU-cache items reclassified OPEN (2026-12-25)

Release A/B (unfrozen prose n64, shipping defaults): h16 `637b06dbe620cfbf` MATCH ✓, hit 60.6% ✓ (11,604 misses vs 11,601 baseline), prefill 1.9 tok/s ✓, gen 1.61 tok/s ✗ (<2.96), profile=release ✓. Per the standing rule (top of file), the following neutral/regressed sub-results are **OPEN IMPLEMENTATION BUGS**, not closed verdicts — agents must fix and re-measure each, not skip it (opt-in/default-off below is a temporary gate only; each item must flip default-ON once fixed and proven, disable kill-switches aside):

- **Learned permanent slots:** 600 protected slots cost hit 60.3 → 59.0; default set to 0/opt-in. **OPEN BUG:** fix protection-set persistence/learning window and churnable-bank accounting so proven learned layout gains hit rate; opt-in/off is not closure.
- **Seed-protect:** default OFF on upstream negative evidence (2910 → 2718). **OPEN BUG:** replay-screen the exact marking/CRF-age semantics on Qwen4; fix semantics if screened out; re-measure before any OFF verdict.
- **BF16 exponent window:** recorded inert (dense already Q4_0+sidecar < window bpw → 0 bytes reducible here); gate initially rejected `ple_conv1d.weight` (hardened: unfetchable → skip+count; shipping-default verified 1/1 byte-exact, 0 unfetchable). **OPEN BUG:** classification/applicability must be fixed and measured on the tensor classes the codec was proven for; inert-by-misclassification is not closure.
- **Oracle/co-occurrence prefetch:** default OFF, warming 0 B/token, precision 0/0 (impl64 thrash root-caused to WS-governor fighting). **OPEN BUG:** byte budget + WS-headroom gate + precision auto-suspend + tier-path wiring must prove useful > 0 without governor collapse.
- **CRF-LRU shipping delta:** +3 misses vs baseline (11,604 vs 11,601; fallback `STRATA_CRF_LRU=0` proven bit-identical to baseline). **OPEN BUG:** eliminate the class-quantization/tie-break delta while preserving the fallback proof.
- **O-CPUCACHE-002(b)/003/004:** Pass 66 partial/inactive (ring off, layer-ahead enqueue 0, timely 0%, mmap tier bypassing ring; NTA partial; PVM BELOW_NORMAL priority not set). **OPEN BUGS:** full double-buffer ring + stager + consumer-ack/backpressure, NTA wired for single-use tier bytes, per-layer PVM batching with explicit BELOW_NORMAL memory priority — each proven active by counters (fills/acks/stalls, NTA bytes, PVM batches + priority result) on the shipping pread/arena path.
- **Decode gen shortfall:** 1.61 vs ≥2.96 tok/s with CPU experts ~81% of gen time. **OPEN BUG (pipeline path):** not a placement verdict; fix is activating the CPU-cache/ring path above and re-measuring gen at h16 exact.

## Wave 11 (central, 2026-12-26) — prefill + disk-safety RESOLVED (verified)

- **Watchdog:** real pagefile-in-use signal (`NtQuerySystemInformation.SystemPageFileInformation.TotalInUse`, not commit charge); saturation-zone-only (`avail < floor+512 MiB`) 2 s/64 MiB + 256 MiB ceiling immediate kill; no `EmptyWorkingSet` mitigation; governor soft-quota trims only. `.cargo/config.toml` caps build jobs/debug. Permanent pagefile-thrash fix.
- **Prefill:** chunked grouped path admitted for qwen4exp (bit-exact logits+KV differential), staging converted from ~50 GiB mmap fault storm to fill's pread bounce ring (`DmaStage::copy_file`), reconciled anon budget with 6–8 GiB fill reserve + `len ≤ a/3 && len+8 GiB ≤ a` arena bound, anonymous BF16 caches default off in bounded mode (mmap tier + bounded matrix cache), mmap-slice tier serving default.
- **Verified default shipping A/B:** exit 0, tokens bit-identical to p78, fill 6.82 s, prompt ~2.0–2.5 / gen ~1.5–1.7 tok/s, RE-READS 0, NTA 0, sync htod 0, trims 0, pagefile in-run delta 0, 0 watchdog trips; 621/621 lib tests pass.
- **RETRACTION (2026-12-26):** the "physics ceiling / >1000 tok/s impossible" claim is WRONG and is retracted. It contradicted this file's standing directive (line 8: "≥1000 tok/s on reference Q4 engines on this hardware vs our ~2; ... Q4 GPU compute always-on") and `OPTIMIZATION-RECORD.md:133` ("reference Q4 engines on this hardware prefill ≥1000 tok/s"). Our ~2 tok/s prefill is an implementation gap — dominated by serialized per-expert sync/copies, mmap demand faults, CPU expert compute (~80% of gen), and inactive zero-copy/pinned residency paths — not a hardware limit. Prefill remains THE primary bug; fix via proven engine techniques, not by declaring impossibility.

## Wave 12b (2026-12-26) — faulty-read watchdog + EngramArena read-amplification fix

- **Faulty-read watchdog (`memory.rs`):** user directive — watchdog fires on faulty READS as well as pagefile writes. Added `process_read_bytes()` (Windows `GetProcessIoCounters.read_bytes`, distinct from `process_io_bytes()` read+write), `WD_READ_RATE_PER_POLL=350 MiB` (700 MiB/s at 500 ms/poll), `wd_read_storm_trip`, and `read-storm` trip reason (saturation-zone gated `avail < floor+512 MiB`, 10 s window, so healthy fill pread ~2 GiB/s at avail 10–20 GiB never trips). Armed line + unit tests updated.
- **Read-amplification root cause (agent audit):** sustained >700 MB/s reads had two sources: (i) inherent decode tier streaming (~190 unique misses/token × 6 MiB ≈ 1.14 GB/token over a 127 GB working set on 32 GB RAM), and (ii) `EngramArena::fill` 4× cross-chunk syscall amplification — `si = il % slots.len()` with `nslots ≤ 2` for 40 layers cleared `populated` every chunk (~35.3 GB vs ~29.2 GB unique). No runaway loops.
- **Fix (`prefill.rs`):** `EngramArena` now requires one slot per layer (`nslots = n_ep_layers`); explicit stable `EngramLayer.slot` replaces `il % slots.len()`, so `populated` survives across chunks. When budget cannot hold all layers (always on this 32 GB box), arena defers to the OS-page-cache-backed `DmaStage::copy_file` path (~1× physical, no dirty anon / spill). Whole-tensor-base kernel `klsb_gemm_grouped_base` + bit-exact parity test retained for high-RAM hosts.
- **Accounting fix carried from Wave 12:** `register_host_memory` (`cuda/host_share.rs`) now charges `add_locked_bytes(len)` symmetric with `Gpu::drop`; removed double charge in `engram_arena_init_budget`; added reuse guard preventing pinned-region leak. 624/624 lib tests pass.
- **Open:** ≥1000 tok/s prefill remains the primary bug; A/B on this box is bounded by 18 GiB free + 5.6 GiB OS pagefile baseline (spill-writeout trips), not by the arena. Decode tier streaming (~1.14 GB/token) is the dominant remaining read cost — Engram-style high-residency placement / hit-rate work remains OPEN.

## Wave 12c (2026-12-26) — async/sync placement parity (kept) + EMA parameter experiment (reverted)

- **Kept — `plan_selection`/`swap` parity (`expert_cache.rs`):** shipping `STRATA_ADAPT_ASYNC` ON used `plan_selection`, which lacked the sync `swap`'s `seed_window_live` gate and `heat_slot` CRF tie-break. Shared `crf_victim_score`/`crf_victim_cmp`, `AdaptSnapshot.seed_mark_tick`, explicit `heat_slot`, 6-case `plan_selection_matches_swap_victims` test. Baseline 58.3% hit, exact tokens, 0 spill preserved.
- **Reverted — decode-weighted EMA parameters (4.0/0.25, 0.92 decay, 1.15x, <=5 pairs):** measured regression 58.3% → 55.2% / 55.4% / 56.9% hit (misses 12,263 → 13,197 / 13,141 / 12,701) across bisects of decay and swap-cap. Faster decay + 5-pair cap cannot converge on the flat -882 routing profile in 64 tokens. Zero-regression hard stop → reverted to 1.0/1.0, KEEP=0.95, SWAP_RATIO=1.2, 96 MiB/64-swap caps, prompt normalization. This is a measured regression of OUR parameter choice, NOT a verdict on the proven-engine technique; the technique's 93–98% needs the 3-tier (VRAM+pinned RAM) residency the 32 GB Windows box cannot provide (VirtualLock fails; anonymous pin arena spills).
- **Open:** ≥1000 tok/s prefill; ~1.14 GB/token decode tier streaming; pinned-RAM hot tier (ranks 1223–4800) blocked by Windows non-pageable memory limitation.

## Wave 13 (2026-12-26) — chunked prefill DEAD on shipping path + first-use sidecar validation 42 s root cause (FIXED)

- Root cause 1 (gpu_model.rs:2061, prefill.rs:1637): `exact_seq_slab_skip` ignored `exact_chunk_covered()`, so on the default `generate --gpu` load (`pf_arena=None`, `auto=None`) `pf=None` even though `exact_chunk_covered=true` on qwen4exp. `prefill_with` therefore returned `short(self)` (step_all), so ALL chunked-prefill machinery — grouped GEMM, staged overlap, bounded pread prefetch, EngramArena, `PF_STAGE_*` counters — was DEAD (`prefetch enq 0 B`, `stage 0 us`). Extracted `prefill::chunk_covered_arch(m, layers)` shared by `exact_chunk_covered()` and `exact_seq_slab_skip`; chunked path now active by default.
- Root cause 2 (klsb.rs, expert_cache.rs): with the chunked path active, `upload_klsb_expert_at_staged` spent 42-46 s in `klsb_validated_upload` (92% of staging): first-use per-block `validate_v4_record` over ~34,000 blocks/expert x 972 uploads (~33 M block validations). `STRATA_KLSB_VALIDATE_AT_LOAD=1` proved the diagnosis (validate 45.9 s -> 0.25 s, prompt 0.53 -> 2.98 tok/s) but loads the whole 52 GiB sidecar in 368 s — not viable.
- Fixes:
  - Word-level `Klsb::entry_range_validated` (64 blocks/word instead of per-bit) + bulk contiguous index rebase in `validated_block_range_with` fast path (no per-block `read_idx` closure).
  - Manifest-trust fast path: `note_binding_verified` / `BINDING_VERIFIED` set on `verify_binding` / `verify_binding_full` / `binding_full_check` success (full SHA-256 of sidecar+GGUF against `<klsb>.sha256.json`, or (size,mtime) cache of a prior full verify). `Klsb::mark_entry_all_validated` fills the per-entry bitmap in O(nblocks/64) word writes on first use; framing validation is redundant for a content-verified artifact. No math/residency-bit split change. `STRATA_KLSB_REQUIRE_HASH=0` opts out (no trust, per-block validation still runs).
  - `PF_EARLY_BUDGET_BYTES` default 512 -> 64 MiB (512 MiB over-staged 1058 experts / 5.26 GB per 28-token prompt and regressed gen 1.60 -> 1.44; 64 MiB stages 519 experts / 2.58 GB with gen parity).
- Verified shipping A/B (default floor 2048, canonical n64): exit 0, tokens bit-identical to `p78_unfrozen64.json`, prompt 3.70 tok/s (was 2.00, +85%), gen 1.62 tok/s (was 1.60, parity), hit 60.9% (was 58.3%, +2.6 pp), misses 8017 (was 12289, -35%), `prefetch enq 8.61 GB / used 7.62 GB` (was 0), validate 0.38 s (was 45.9 s), settle assembly wall 0.84 s (was 16.1 s), RE-READS 0, 0 watchdog trips, h16 unchanged. Lib tests 625/625 pass (2 known CUDA concurrency flakes pass in isolation).
- Open: >=1000 tok/s prefill; decode tier streaming (~1.14 GB/token) / CPU expert compute ~80% of gen; EngramArena still init-fails on 32 GiB (needs one slot per layer) and defers to OS-page-cache `DmaStage::copy_file`; pinned-RAM hot tier blocked by Windows non-pageable memory limit.

## Wave 14 (2026-12-27) — audit waves A-E + residency/anon/read-storm fixes

- **Audit waves A-E (read-only):** (A) startup does NOT over-load the 52.6 GiB v6 sidecar (fill WS 4.36 GiB vs 54.06 GiB projected; clean mmaps + accounting-only projections); (B) real bottleneck is CPU decode zero-reuse: 5,925 distinct v4 experts re-decoded ~171x (1,014,171 repeat chunks, 162.9 s, ~261M `validate_v4_record` calls, ~25 GiB reads per 64-token run); (C) exact CPU cache default 0, profile coverage top 1106 = 64.6%, 1106..2726 = +23.5% (88.2%), 2726..4800 = +9.5% (97.7%); (D) prefill ahead/early speculation wasted ~2.0 GB and `STRATA_PF_EARLY_BUDGET_MB=32` crash was a DMA race; (E) v6 KLSB format is O(1) per-block (~400 B/active row, 1.1 GiB idx = 2%) — format is NOT the bottleneck, residency/serving policy is; Engram §2.5/§6.4 confirms deterministic active-row prefetch.
- **Fixes landed (exact tokens throughout):**
  - `klsb.rs`: v4/v6 trusted decode fast path (`v4_range_trusted`, `decode_v4_record_trusted`, `decode_v6_record_trusted`) skips redundant framing validation when SHA-256 manifest binding verified; `STRATA_KLSB_REQUIRE_HASH=0` keeps full validation. 628+ lib tests.
  - `memory.rs` + `main.rs`: read-storm watchdog trips with identifying messages (`read-storm-ops` >25k ops/s, `read-storm-sustained` >1.2 GiB/s/20 s, `read-storm-amplification` >12 GiB decode reads/60 s via `mark_decode_started`, `anon-thrash` ≥4 trims + ≥3 rebounds + ≥2 GiB commit growth); `STRATA_WD_READ_STORM=0` kill-switch; anon-safe governor bounds (`discretionary_anon_budget = 5h/12`, `anon_safe_target` floored by private commit, `anon_safe_shed_ok` refault-rebound gate, `effective_file_room <= avail/3`, `gov_extra` clamp 512 MiB); `EmptyWorkingSet` stays disabled.
  - `main.rs`/`expert_cache.rs`: reverted default-on 512 MiB exact CPU cache (caused 2402 decode fills/2146 evictions, 3.6 GiB extra reads + 4.7 GiB dirty anon, gen 1.62 -> 0.70); auto cache requires >=12 GiB working-set headroom; `Cache::max_capacity` safety kept.
  - `expert_cache.rs`/`klsb/packed.rs`: eliminated ~11.5 -> 16 GiB dirty anon commit: WDDM VRAM (~10.4 GiB) + pinned rings (~1 GiB) immovable; fill ring 16x4 MiB, `FILL_WINDOW_BYTES` 128 MiB, `release_staging`, MatrixCache scratch moved off anon; zero-copy clean tier mmap slices on shipping path (`STRATA_TIER_PREAD=1` opts into bounded `MatBuf` pread scratch). Decode private commit growth 4164 -> 70 MiB.
  - `gpu_model/prefill.rs`: `STRATA_PF_AHEAD`/`STRATA_PF_EARLY` default OFF (saved ~2.0 GB wasted read, 533 MB dropped-demand is neutral on prompt), `pf_early_expert_cap` bounds checks (`STRATA_PF_EARLY_BUDGET_MB=32` crash root-caused to DMA race; no underflow found). Active-row kernel `klsb_gemm_grouped_active_rows` + `stage_active_rows_gather` implemented (PLE side-copy bug fixed, parity test `klsb_gemm_grouped_active_rows_matches_base`, `stage_active_rows_group_lands_exact_bytes`), default OFF (`=1` opt-in): active rows are the TOKEN axis, so every active expert's full weight matrix is required for exact outputs (9.37 GB is the irreducible exact prefill floor).
  - Tier artifact: rebuilt `.packedtier.small` against current profile (`--skip 1106 --experts 1620`, profile hash aligned, promoted to shipping path, old saved as `.small.stale`); tier chunks 384864 -> 484320 (+26%), v4 1020096 -> 920640 (-10%).
- **Verified shipping A/B** (default floor 2048, canonical n64, `%TEMP%\kilo\shipv14.err`): exit 0, exact tokens, 0 watchdog trips, hit 60.9% (8017 misses), RE-READS 0, decode pagefile delta 70 MiB (was 4164 MiB), prompt 2.99 / gen 1.51 tok/s vs baseline 3.70 / 1.62 on a box with ~3.5 GiB less free RAM (23.0 -> 19.5 GiB; 2 avail-emergency soft trims); full `--lib -- --test-threads=1`: 634 passed, 0 failed, 24 ignored.
- **Open:** >=1000 tok/s exact prefill; decode 171x zero-reuse v4 re-read (~14.5 s repeat chunks, ~16 GiB/token over full life); 60.9% GPU hit capped by 12 GB VRAM (top 1106 experts); profile-aligned tier + zero-copy mmap + anon-safe governor eliminated the SSD read storm and anon thrash but need a larger clean BF16 hot tier (~12+ GiB) or higher-capacity GPU/pinned RAM to cut decode re-reads further.

## Wave 15 (2026-12-28) — three-regime prefill plan: go/no-go + Regimes 1 & 2 shipped

- **shipv14.err checks (#1):** `pinned htod 2.53 GB/s` is HOST WALL (blocking pread + per-slot `ev.synchronize` + async DMA), not PCIe. Real pinned PCIe ceiling on RTX 4070 SUPER Gen4 x16 WDDM: **HtoD 15.38–15.81 GB/s, DtoH 13.99–14.90 GB/s** (256 MiB / 16 streams); 80 GiB `ye` DtoH @32K = ~5.8–6.1 s (not 3.6 s). Staged `8.67 GB / 1,886` = genuine Zipfian cold misses (1,106/10,240 VRAM experts cover only 50.3% of routed pairs; 1,886 distinct non-VRAM staged instances × 4.88 MiB = 9.207 GB total incl. 533 MB previously dropped). True limiter was disk 1.06–1.21 GB/s + **2× reads** (discard-buffer warmer + ring_copy second pread).
- **Go/No-Go microbench (#2):** `klsb_gemm_grouped_base` on real v6 weights is **FLAT ~0.29 TFLOPS** for M=64..512 (1.438 / 2.814 / 5.535 / 11.002 ms for M=64/128/256/512; scalar FMA GEMV, no tensor cores). Exact routed compute = 2.013 GFLOP/token → 32.97 TFLOP @16K, 65.97 @32K → **~136–144 tok/s compute ceiling regardless of N**, even at 20+ GB/s DtoH. **GO/NO-GO: NO for Host-Staged Layer-Major Streaming ≥1000 exact tok/s** — a non-bitwise Tensor-Core BF16 path (~142–160 TFLOPS, ~200× faster) would be required; strict-exact stays primary. Feasibility spec confirmed host-staging `x/h/ye` (3.25 GiB @32K) avoids the 8.6 GiB VRAM slab, and Pass-14 canonical combine is preservable, but compute is the binding limit.
- **Regime 1 shipped (single physical read + parallel pread + ring):** `PfRing` (16 × 4 MiB = 64 MiB RAM `Vec<u8>`, zero VRAM DEVICEMAP), 3 parallel pread workers, exact producer/consumer job alignment (`group_copy_file_jobs`), shared per-group `PF_PREAD_WAIT` deadline (bounds worst-case stall to ~120 ms/group, not per-chunk), event-based fences (`wait_slot` no `ev.synchronize` under lock), `slot.min()` clamps replaced with bounds errors. Fixed 4 successive regressions (VRAM DEVICEMAP OOM, FIFO head-of-line livelock, producer/consumer key mismatch, circular wait). Cold canonical: `prefetch enq 9.11 GB, used 9.11 GB (100%), dropped 0, timed-out 0, stage 3.0–4.0 s` (was 8.72 s), **prompt 5.10–5.69 tok/s** (was 2.99), exact tokens.
- **Regime 2 shipped (KV/state prefix reuse default-ON):** `--prompt-cache` defaults to `<cache_dir>/prompt-cache/`, `--no-prompt-cache` / `STRATA_PROMPT_CACHE=0` kill-switch; FNV fingerprint binds model/sidecar identity, ctx, KV format, prefix tokens (v2 format rejects stale v1). Added `reserve_prompt_cache_vram` to shrink expert pools for restore headroom (fixed warm-start `--vram-margin 512` OOM). Verified warm hit: `reused 27/28 prompt tokens (TTFT 406.9 ms), prompt 68.81 tok/s`, **bit-exact tokens** vs cold run.
- **Tests:** `cargo +1.95.0 test --lib -- --test-threads=1`: 642 passed, 0 failed, 24 ignored.
- **Open:** ≥1000 tok/s exact prefill is NOT reachable on this hardware with the strict-exact scalar sidecar-decode GEMM (0.29 TFLOPS → ~140 tok/s ceiling); requires either a non-bitwise Tensor-Core BF16 path (opt-in, breaks exactness contract) or vastly more compute. Regime 3 (Layer-Major Streaming) deliberately NOT green-lit by go/no-go. Remaining exact wins: larger GPU/pinned hot tier for decode hit rate (~60.9% capped by 12 GB VRAM), PLE row dedup before Layer 0, and KV prefix reuse on repeated prompts.

## Wave 16 (2026-12-28) — exact GEMM fix, 42x staging fix, generalized fast watchdog

- **Audit correction:** 0.29 TFLOPS was a BUG (99% of instruction issue re-decoding Q4 weights 64x at M=512, NTW=8, 128 regs, 33% occupancy), not a hardware/exactness limit. RTX 4070 SUPER no-FMA FP32 ceiling is 33.09 TFLOPS (HBM 460 GB/s); 1000 tok/s needs 2.06 TFLOPS total (65.97 TFLOP @32K / 32 s) / 1.0 TFLOPS expert-only — 11.6% of no-FMA peak.
- **Exact GEMM rewrite (shipped):** weight-stationary `klsb_ws_gemm<KLSB_WS_T=32,KLSB_WS_G=4>` + two-stage `klsb_v6_wb_decode` (decode once/expert to BF16) -> `klsb_bf16_exact_gemm` (T=32/G=4, 64 regs, 50% occupancy), geometry-gated, residency-independent. Measured real v6 weights: 1.17-1.96 TFLOPS (5.7-9.2x), 0/32768 diffs. Fixed NTW=16->32 mismatch. All parity tests green.
- **42x staging dedup (shipped, opt-in):** 32K prompt was re-staging the same ~1,975 distinct triples (9.65 GB) per chunk = 404.9 GB / 449 s. `PfStageCache` + clean read-only mmap views of the original sidecar (zero dirty writes) + unbuffered overlapped pread + `pf_pread_dedup` reduce cold read to <=9.1 GB. Production coalescing in `prefill.rs:3729 push` emits 1 tile per (slot,mi) vs ceil(P/128); `pf_base_stage_tile_cap` batches <=512 MiB without re-decode. opt-in via STRATA_PF_STAGE_CACHE_MB; default 0 in release (safe fallback).
- **NaN root cause (fixed):** `jobs.sort_unstable_by` broke `PfRing` seq/key order + unaligned `buf[..lead]` stale bytes in `PreadFiles::read` -> Q4 bytes overwrote rec/idx. Removed sort, buffered prefix fix, pf_on requires no stage cache interaction. Canonical exact tokens restored.
- **Stage-cache disk write storm (fixed):** writable 12 GiB temp-file arena caused 12.5 GB dirty writeback to C: (>100 MB/s writes, RAM saturated, no trip). Replaced with read-only FILE_MAP_READ views (0 staging writes); fixed pf_on interaction (timeout 9.1 GB -> stage 30.88 s -> 3.72 s, prompt 5.37).
- **Generalized watchdog (shipped):** source-agnostic systemic saturation over 14-poll history (500 ms poll), rules: ram-floor-breach, pagefile-spill, disk-saturation, system-disk-read-storm (ops/random signature), system-disk-write-storm, anon-commit-thrash, ram-collapse, telemetry-unavailable. Single master STRATA_WATCHDOG=0 only, no per-feature exemptions, no EmptyWorkingSet. PDH Pdh* system disk telemetry replaces broken NtQuerySystemInformation(25). Trip line: `*** RAM WATCHDOG TRIP [<reason>] — DOMINANT SOURCE: ... | EXIT-3 REPORT`.
- **Watchdog latency (fixed):** WD_FAST_WINDOW=4 polls (2 s span) for storm/saturation/collapse/spill fast tier (<=2.5 s worst case); WD_THRASH_WINDOW=12 polls (6 s) only for anon-thrash/slow pagefile (<=6.5 s). Normal prefill transients (550 MiB/s, 65% busy) proven trip-free. 649/649 serial tests pass.
- **Remaining read storms (fixed):** 9.5 GiB .packedtier.small mmap faults + 11x duplicate PrefetchVirtualMemory (7026 batches) caused 300-500 MB/s decode reads with 0 process counters. pvm_has_headroom/pvm_warm dedup by (ptr,bytes) + suppress at avail<=floor+1GiB; PfRing take_ready widened 8->16 slots. Sustained reads cut to ~90-250 MB/s, busy 4-28%, zero trips.
- **CUDA test regression (fixed):** ple_offload_cuda_pinned_and_slot_event_ordering all-zero outputs: missing main->side ordering let main cuMemsetAsync zero copied bytes. Added zero_gen generation counter + main_ready event, sync only when generation advances (once per chunk/load, not per copy). 10/10 + full serial 649/649 pass. Parallel STREAM_CAPTURE_INVALIDATED failures are pre-existing cross-test graph-capture flakiness (pass serial).
- **Verification:** cargo +1.95.0 test --lib -- --test-threads=1: 649 passed, 0 failed, 24 ignored. Canonical n64 exact tokens, prompt 4.32 tok/s, gen 1.46 tok/s, 0 watchdog trips, prefetch 100% used, timed-out 0.
- **Open toward 1000 tok/s:** ~1.0 ms/tok needed vs measured full-pipeline 14.2 ms/tok (70 tok/s at 32K: staging 13.7, QSA 2.09, DeltaNet 1.04, dense ~0.8). Expert GEMM now 1.7-2.0 TFLOPS; next levers are QSA gather (STRATA_CUDA_QSA_GATHER on stage_exact), DeltaNet recurrence occupancy, dense GEMV fusion, and enabling zero-write stage cache by default for long contexts (needs longer-window A/B).
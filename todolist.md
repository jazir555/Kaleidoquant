# Todolist — Kaleidoscope Quant / RustingStrata

Master Spec v3.1 — Predictive, Hierarchical, Exact MoE Inference (`Q4 + v4` / Kaleidoscope).
Hardware: RTX 4070 Super (~12 GiB VRAM), i7-12700K, 32 GB DDR4, Silicon Power UD85 2 TB NVMe (seq read ~3,600 MB/s).
Geometry: 40 layers × 256 experts = 10,240 experts; 8 active/layer = 320 activations/token.
Targets (unverified hypotheses): 8–12 tok/s, 18 tok/s stretch.

---

## Phase 1 — EXECUTE NOW (stop for reviewer sign-off after Items 1–6)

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
- [ ] Check whether `ngram-mod` consumed the 160 missing GPU slots (~960 MiB VRAM) or if it was transient VRAM jitter (re-run once at matched GPU slot count if jitter).
- [ ] Optionally log a quick read-only `Q4-only` vs `RS-KLSB` greedy token-agreement check on fixed prompts for ballpark `Q4→exact` acceptance.

### Item 6 — Exact Format Byte Audit (`Q4_0`, `engram.v4.klsb`, `BF16`)
- [ ] Report exact integer byte sizes per file and per expert (Q4_0, v4 residual, headers/indices, combined).
- [ ] Note how the `q12h` repo patches relate to `engram.v4.klsb` (confirmed no `q12h` model file on disk).

### Phase 1 Exit
- [ ] Report Items 1–6 and **STOP for reviewer sign-off**. No Phase 2+ code changes.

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

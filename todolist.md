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

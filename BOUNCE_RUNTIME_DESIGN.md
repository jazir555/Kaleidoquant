# Kaleidoscope Progressive-Bounce Runtime — Design & Feasibility (v2)

**Status:** Phase 0/1 planning. Definitive plan for **bit-exact (SHA-256
token-identical, zero KLD)** inference at maximum speed on **12 GB VRAM +
32 GB RAM**. Incorporates the reviewer's 5-phase plan, validated against this
repo's code + measurements, with every caveat named and a concrete elimination
for each. Supersedes the v1 sketch; complements `ENGRAM_DESIGN.md` and
`RustingStrata/docs/KLSB.md`.

## 1. Goal (the commitment)

- **Bit-exact:** SHA-256-identical greedy tokens to the BF16 reference,
  token-for-token, across prompts.
- **Zero KLD:** output distribution identical (for greedy this *is* token
  identity).
- **No perf loss vs. the current exact path:** 3.4 → **~20–28 tok/s** (PCIe 4.0
  physics ceiling), *without* trading exactness for speed.
- True parity with lossy Q4 (34 tok/s) on this box is information-theoretically
  out of reach; only the hardware path (§7) reaches it. We commit to attempting
  the ceiling and documenting the gap honestly.

## 2. Confirmed model geometry (hard numbers, not estimates)

Qwen4-35B-A3B (`qwen4exp`), from `tools/prompts.json` + `docs/datacenter-nvidia-results.md`:

- **40** transformer layers (+1 MTP `nextn`).
- MoE: **256 experts/layer, top-8**, expert ff = 512, hidden = 2048, +1 shared expert/layer.
- **10,240 routed experts total** (40 × 256); 10,496 resident when MTP is on.
- Per expert = gate/up (512×2048) + down (2048×512) = **3 × 1M elems = 3M elems**.
- Per-expert bytes: Q4_0 **1.69 MB** · BF16 **6.0 MB** · Q12H **4.83 MB** (12.875 bpw).
- Per token: 40 layers × 8 = **320 expert activations**.
- Full Q12H expert set = 10,240 × 4.83 MB = **49.5 GB** → exceeds 12+32 GB, so
  **tiering is mandatory**; the full set only fits on the §7 hardware path.

> Correction to the earlier blueprint: the working-set number is **10,240**,
> not 4,560. "4,560" was the *hot* subset that gave lossy-Q4 its 96.9% hit.
> Access is strongly skewed (top ~4,560 of 10,240 ≈ 96.9%), which is what makes
> a ~4,500-expert VRAM+RAM tier reach ~96–97% — but this **must be measured
> against the real routing profile**, not assumed.

## P0 Measured Results (this machine, 2026-12-18)

Hard measurements replacing estimates. RTX 4070 SUPER 12 GB · i7-12700KF ·
32 GB RAM · NVMe (C:).

### PCIe under load — Gen4 ×16 confirmed, ~22 GB/s at expert size
- Idle `nvidia-smi` reads **Gen2 ×16** (power-state downclock); under sustained
  H2D load it **boosts to Gen 4 ×16** (12/12 samples, util 100%). The Gen2 idle
  reading is *not* a cap.
- Sustained pinned `cudaMemcpyAsync` H2D: **1 MB 22.0 · 4 MB 23.5 · 6 MB 22.3 ·
  32 MB 22.1 · 256 MB 20.1 GB/s**.
- **Expert-sized (6 MB) H2D = 22.3 GB/s** — the real streaming budget for the
  RAM→VRAM tier. The reviewer's Gen4 assumption holds.

### Routing hit-rate curve — discrepancy RESOLVED (size from `-882`)
Three profiles exist on disk; the long-context tool's seed is **not** the
benchmark distribution. Hit = cumulative routing mass of the top-N experts:

| Profile | zero-heat | 880 | 1,200 | 3,200 | 99%-mass @ |
|---|---|---|---|---|---|
| `-912` tool/longctx seed (Dec16) | 85.5% | 82.8% | 91.9% | 100% | 1,451 |
| `-912` cache copy (Dec16) | 75.3% | 82.7% | 90.2% | 100% | 2,308 |
| **`-882` cache, benchmark-generated (Dec17)** | **36.5%** | **62.2%** | **70.8%** | **94.2%** | **4,836** |

- The benchmark-generated `-882` profile's **880 → 62.2% matches the measured
  runtime 59.2%**. The gap was a **workload mismatch**: the tool seed is far
  more concentrated (85.5% zero-heat) than real general inference (36.5%).
- **The real distribution is much flatter — size from `-882`:** 99% of routing
  mass needs **~4,836 experts** (not 1,451).
- **Revised sizing (Q12H 4.83 MB/expert):** VRAM ~1,600 experts (~7.7 GB) →
  ~77% hit; pinned-RAM ~3,300 (~16 GB) → combined ~4,900 → **~99% hit**; NVMe
  tail ~2% (~6 experts/token).
- Per-token RAM→VRAM stream ≈ **~325–357 MB** (reviewer's 350–450 MB was right;
  the hit-rate *path* differs: ~77% VRAM + ~21% RAM + ~2% NVMe, not 92/5/3).
  At the measured 22.3 GB/s that is ~15–16 ms/token → ~62 tok/s PCIe-only;
  **~25–40 tok/s realistic** (reviewer's 20–28 is conservative).
- **Format size matters more than assumed:** the flatter distribution needs
  ~4,900 experts cached, so a smaller exact format stretches the RAM tier —
  but only ~15–20% (v4) / ~20% (Q12H), not 50–70%.
- **Zero-copy head start:** `klsb_moe_gemv_host` / `map_experts` already read
  experts in place from host memory, so the warm tier can be read directly from
  pinned RAM during compute (better overlap than discrete H2D copies).

### KLSB GPU VRAM/staging — compressed path exists; correct the "50–70%" claim
- **Yes, the GPU reconstructs from Q4+v4 compressed with no BF16
  materialization:** `STRATA_KLSB_EXPERT_BF16=0` keeps compressed exact slots;
  `place_in`→`upload_klsb_expert` uploads Q4 + index + records; `klsb_moe_gemv`
  reconstructs in registers.
- **Slot sizes (per expert = 3 × 1,048,576-elem matrices = 4096 blocks each):**
  BF16 **6.0 MB** · Q12H **4.83 MB** · v4 compressed ≈ Q4 1.7 + records ~3.4 ≈
  **~5.1 MB** (sized to `rec_cap`, the *worst* expert, so possibly a bit more).
- **Correction:** a *full* compressed expert (Q4+records) is only **~15–20%
  smaller** than BF16, not 50–70% — the Q4 base must travel with the records.
  "50–70% more experts" holds only if storing records alone (~3.4 MB) with Q4
  sourced separately, which isn't the simple case (Q4 is NVMe-backed here too).
- **Bit-exact compact floor ≈ 11.6–12.875 bpw (Q11B/Q12H ≈ 4.4–4.83 MB)** vs
  BF16 6 MB → **max ~20–27% savings**, physics-bounded. Q12H is the best single
  compact format but needs a net-new GPU kernel.

### Refined ceiling picture
At 22.3 GB/s expert H2D, the bit-exact ceiling is set by bytes/token over PCIe.
A ~90%+ combined (VRAM+pinned-RAM) hit rate drops the stream to ~100–300
MB/token → ~30–60 tok/s PCIe-only; with overlap inefficiency + the NVMe tail,
the reviewer's **~20–28 tok/s** band is consistent. Final sizing waits on the
target-workload hit-rate measurement (discrepancy above).

## 3. The SHA-256 numerical contract (lock this before any speed work)

Bit-identity is an **accumulation-order** property, not just a weight property.
Two independent conditions must hold (`ENGRAM_DESIGN.md`): exact weights
**and** identical kernel numerics. Same weights through a different reduction
order still flips near-tie logits.

### 3.1 Decide the reference target — CRITICAL, do this first

Bit-identity to one reference does **not** imply bit-identity to another:

- **Target A — parent llama.cpp CPU BF16.** Canonical hash
  `7ee39a5190278751d34798a89e8d6e21ca7cb97db697da5af76682d0ae030ef3`
  ("The capital of France is", 64 greedy tok). Matching it *from GPU* requires
  emulating CPU reduction order → costs speed.
- **Target B — RustingStrata GPU BF16 kernel family.** Fast (tensor cores,
  native order), but a **different** hash than A.

**Recommendation:** target **B** for the speed goal, keep **A** as a stretch
parity check. This is an explicit decision, because it *defines* what
"SHA-256 token-identical" means and bounds the achievable speed. The reviewer's
own note concedes the tension: "a GPU run will not match a CPU BF16 SHA-256
unless you emulate CPU reduction order, which destroys GPU speed."

**Decision (reviewer-confirmed): Target B.** Canonical Target B golden hash,
captured by running unmodified BF16 weights through the RS exact GPU pipeline
(`rustingstrata generate --model Qwen4-35B-A3B-BF16.gguf --prompt "The capital
of France is" -n 256 --temp 0 --gpu`, rc=0, 84.1 s, gen 3.78 tok/s, 49.4%
expert hit, 680/10240 experts on GPU):

> **`cd71839502bb2a62e994b0acc9b82950d9bd62adadc43e2b1ae2390da4f8d6ae`**
> (continuation begins *" Paris. The capital of France is not London.
> Therefore…"*, 1069 bytes)

Target A (`7ee39a51…`, llama.cpp CPU) stays an **optional parity check only**;
B ≠ A by design (different reduction order). **Disk-thrash caveat:** a full-BF16
run mmaps + page-cache-preloads the 103 GB file against 32 GB RAM → 100% disk
for ~84 s/prompt. The `read_anon`/`--arena` path (`gguf.rs:1199`,
`POSIX_FADV_DONTNEED`) avoids the double-hold but needs the model to fit RAM
(n/a at 103 GB). So multi-prompt BF16 gates must be **batched** (one `serve`
load → thrash once) or **scoped**; prefer validating the chain by running the
KLSB path against this canonical hash.

### 3.2 Numerics every op must match — not just MoE

The documented divergences are **not only MoE**:

- **Batched verification (K>1)** reorders reductions → near-tie flips
  (`KLSB.md`:509–511, "diverged at a near tie from batched verification").
  → **Use batch=1 row reduction** on the exact path; this also bounds Phase 5.
- **Non-Q4 op order (attention / DeltaNet)** CPU-vs-CUDA diverged at ~tok 10
  (`Lyon` vs `London`, `KLSB.md`:592–596). → The fused MoE kernel alone does
  **not** fix this; the **whole pipeline** (attn, norms, router, lm_head) must
  match the reference family. This is the biggest under-scoped item in the
  reviewer plan.
- **Activation rounding:** BF16 RNE + quiet-NaN (`klsb_round_f32_to_bf16`)
  before the dot, matching ggml `vec_dot_type=BF16`. Already required + present
  for the reference-order path (`KLSB.md`:167–171).
- **Accumulation:** F32 tree / warp reduction, offsets 16,8,4,2,1 (`KLSB.md`:178).

### 3.3 The gate

**256+ token greedy SHA-256 equality across multiple prompts** for *every*
phase. 64-token single-prompt checks miss late near-tie flips. Tooling exists:
`tools/klsb_parity.py` (`--expect-sha256`, `--ref-model`/`--ref-cmd`).

## 4. Reviewer's 5-phase plan — validated, annotated

| Phase | Reviewer proposal | Verdict vs. repo facts |
|---|---|---|
| 1 | Lock SHA-256 contract; batch=1; 256-tok gate | **Correct & essential.** Add: reference-target decision (§3.1) + all-ops scope (§3.2). |
| 2 | KLSB v4 + Q12H in memory, zero CPU scratch; v4→Q12H fallback if warp-divergent | **Sound.** But Q12H *GPU* kernel is net-new (§6); "proven" is CPU-only. |
| 3 | Unbuffered I/O + strict 2-tier cache + lookahead prefetch | **Sound,** but 20–22 GB pinned on 32 GB is over-committed (§5.2). |
| 4 | Async PCIe overlap; staging ring; zero host sync | **Sound.** Existing `moe_prefetch`/`klsb_moe_gemv_host` are a head start. |
| 5 | Q4-draft→Q12H-verify only if Phase 4 trails; batch=1 caveat | **Correctly gated.** Acceptance is the unknown; measure before investing. |

## 5. Caveats & bottlenecks to eliminate (the "play with it" list)

1. **Expert count / tier arithmetic.** 10,240 total, not 4,560. Hit-rate math
   must use the **measured access skew** (routing profile
   `tools/qwen4_long_context/profile-qwen4exp-40x256-912.f32`), not a guess.
2. **20–22 GB pinned RAM on 32 GB is over-committed.** Datacenter runs show
   13.5–20 GB *working set* on a 64 GB box. On 32 GB, realistic pinned budget is
   **~14–18 GB** after OS/process/staging/KV/margin. That shrinks tier-2 and
   raises NVMe misses vs. the reviewer's ~97% claim → re-derive the ceiling with
   the real budget. Large `cudaHostAlloc` may also need a pre-sized arena.
3. **PCIe link unverified.** The 20–28 tok/s ceiling assumes **Gen4 x16**.
   Confirm the negotiated link (gen × width) before trusting it; x8/Gen3 drops
   it to ~14–20 or lower. *(Phase 0 action — running now.)*
4. **SHA-256 scope is all-ops + an unresolved reference target.** §3. The MoE
   kernel is necessary but not sufficient; the `Lyon/London` divergence was
   attention-order, not MoE.
5. **Q12H GPU kernel is net-new.** "Proven O(1) Q12H register-unpack on GPU" is
   not true yet — Q12H ran CPU-only (`ENGRAM_DESIGN.md`:169). And CPU fused
   unpack was *slower* than scratch there. GPU may differ, but it is build +
   validate work, not a given.

## 6. Key decision: expert-cache format (resolve in Phase 2 by measurement)

| Option | Size/expert | GPU kernel | Risk |
|---|---|---|---|
| BF16 slots (current) | 6.0 MB | exists (`klsb_bf16_moe_gemv_multi`) | lowest; but fewest experts/GB |
| KLSB v4 fused (Q4+delta → registers) | ~4.7 MB | extend existing KLSB kernels | var-length escape pool → warp divergence |
| Q12H (fixed-stride O(1)) | 4.83 MB | **net-new** fused kernel | cleanest layout; most new code |

The **tiered cache is the primary win** (hit 59% → ~96%); the format is
secondary (experts/GB, PCIe bytes/miss). Recommended: start from what is already
bit-exact (BF16 slots or v4-fused) + tiered cache, measure, and only invest in
the Q12H fused kernel if VRAM capacity / PCIe bytes are the binding constraint.

## 7. Hardware path to true 34 tok/s parity (the only route)

- **64 GB RAM:** holds all 10,240 Q12H experts (~49.5 GB) → 0 NVMe misses post-warmup.
- **24–32 GB VRAM:** fits ~4,200–5,800 Q12H experts → 96–98%+ VRAM hit, removes
  the PCIe bottleneck → bit-exact at ~Q4 speed.
- On the current 12+32 GB box the honest bit-exact ceiling is **~20–28 tok/s**.

## 8. Refined execution plan (first steps)

- **P0 (now):** lock §3 contract (decide reference target A vs B); verify PCIe
  link; measure I/O-vs-compute split + access skew from the routing profile.
- **P1:** adopt KLSB v4 (sidecar 73.8 → ~58–60 GB); verify bit-exact; measure.
- **P2:** expert-cache format decision (§6) + build/validate the GPU exact
  kernel against the **256-tok multi-prompt SHA-256 gate**.
- **P3:** tiered cache — VRAM hot + **budgeted** pinned-RAM warm + unbuffered
  sidecar I/O; measure hit %, NVMe misses/tok, tok/s.
- **P4:** async PCIe overlap — staging ring, copy stream, router-ahead prefetch.
- **P5:** optional speculation (batch=1, SHA-256 gated) only if P4 trails.
- **Throughout:** every phase passes the 256-tok SHA-256 gate before merging.
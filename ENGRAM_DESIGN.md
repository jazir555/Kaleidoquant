# Kaleidoscope Engram Store — 100% Lossless Inference Design

> For the end-to-end explanation of how running a Kaleidoscope Q4
> lossless quant works (fast path, exact bounce path, restore path),
> see [`HOW_IT_WORKS.md`](HOW_IT_WORKS.md). This document covers the
> engram-store design and empirical results behind it.

Goal: run inference with **bit-exact BF16 weights** (hence BF16-identical
tokens) directly from the lossless Q4 quant pair
(`*-Q4_0.gguf` + `*.kal7`), without materializing a 111 GB BF16 file.

## Relationship to q12h: adaptation and backward extension

This design is an **adaptation of, and backward extension to, the `q12h`
project** — not a separate or competing scheme. `q12h` is the upstream
exact format: `12.875 bpw`, fixed-stride `O(1)` blocks whose lanes
reconstruct IEEE-754 BF16 bits (`sign | exp8 | mantissa[7]`, with
`exp8 = e_ref ± delta` plus an exception pool) **inside GPU registers
mid-matmul** — zero scratch buffer, zero CPU decode.

Kaleidoscope **adapts** that block framing and **extends it backwards**
down the precision ladder so the *lossy fast* path and the *exact* path
share one representation instead of two disjoint files:

- **Plane 0 — `Q4` base (`~4.5 bpw`):** the fast lossy representation;
  hot experts fit in VRAM and run at Q4 speed.
- **Bounce 1 — `Q4 → Q8` (`+4.0 bpw`, `~8.5 bpw` total):** a
  fixed-stride block delta supplying the next 4 precision bits.
- **Bounce 2 — `Q8 → Q12H` (`+4.375 bpw`, `12.875 bpw` total):** the
  `q12h` exponent-delta, fine mantissa bits, and exception pool that
  promote to **0-bit-difference BF16** in registers.

Each promotion is a fixed-stride `O(1)` block-index gather + bit-shift/OR
in registers, so `Q4 → Q8 → Q12H` needs no materialized BF16 copy and no
CPU decode. The sidecar stores only the plane deltas (`~8.375 bpw`),
which is roughly `q12h`'s own bit budget — versus the
`Q4 + large KLSB → materialized 16 bpw BF16` pipeline this replaces.

Two clean `O(1)` layouts support this backward extension:

1. **Bit-sliced `Q12H` (cleanest):** treat `q12h`'s `QK = 256` framing as
   the single underlying representation and slice it into the three
   fixed-stride planes above; promotion is pure bit-shift/OR.
2. **Stock `Q4_0` base + `Q12H`-space delta:** keep stock `Q4_0` GGUF for
   the fast base path and store `Q4_0 → Q8` and `Q8 → exact BF16`
   residuals, still `O(1)` per 256-element block.

Naive float residuals (`Q4 + r1 + r2`) are deliberately **not** used:
they do not bit-align to `q12h`'s `sign | exp8 | mantissa[7]` layout and
would force slow FP arithmetic plus extra repair bits.

## What "100% lossless inference" requires

Two independent conditions:

1. **Exact weights** — every value fed to a matvec must be the original
   BF16 bit pattern.
2. **Identical kernel numerics** — floating-point accumulation order in
   the reference BF16 run vs. the lossless run. Same weights through a
   different kernel can still flip near-tie logits.

Verified baseline: restored-BF16 file + stock llama.cpp satisfied both
(same SHA-256, same greedy tokens, measured earlier).

## Research grounding

- **Engram (DeepSeek, arXiv:2601.07372)** — conditional memory as a
  complementary sparsity axis: hashed N-gram → `O(1)` lookup into a
  massive static table, context-gated fusion. The systems-relevant
  lesson: **deterministic addressing enables runtime prefetching from
  host memory with negligible overhead**. Our sidecar already has
  deterministic addressing (tensor + element offset → segment); the
  engram store turns that into a tile-addressed materialization cache.
- **Weight-space programming** (WeightCode arXiv:2611.25476;
  WeightBench arXiv:2611.18553; WEBench arXiv:2611.37841) — LLMs can
  *write* executable weight programs/edits that install new behavior
  into frozen networks. For Kaleidoscope, the sidecar is the natural
  home for such programs (deltas, adapters), but any program that
  changes weights breaks the "bit-exact BF16" claim unless it is
  hash-chained and verified. Exactness first; programmable deltas are
  an opt-in layer on top.
- **Weight Space Learning survey (arXiv:2603.10090)** — weights form a
  structured, learnable domain (hypernetworks/generative models). Not
  needed for exactness; noted for future sidecar-resident weight
  generation.

## Candidate inference paths

| Path | Weights exact? | Kernels = stock BF16? | Speed class | Status |
|---|---|---|---|---|
| Q4_0 base alone | No (lossy Q4) | n/a | Q4 native (3.5 t/s CPU gen) | Shipped |
| Restored BF16 file | Yes | Yes | BF16 (1.4 t/s) | Proven token-identical |
| Tier-3 Q12H/Q11B + q12h-patched llama.cpp | Yes (blocks reconstruct BF16 bits exactly) | No (fused dequant kernels, F32 accumulate) | ~12.875/11.625 bpw bandwidth | Needs empirical token test |
| **Engram lazy materializer + stock BF16 kernels** | **Yes** | **Yes** | BF16-class warm; cold misses pay sidecar decode | Prototype below |

## EngramStore prototype (this repo: `engram_store.py`)

Lazy, cached, exact tile materialization from Q4+sidecar:

- `get_range(tensor, start, length)` → exact BF16 `uint16` tile
  (LRU byte-budget cache; verified against the original BF16 file).
- `prefetch(...)` → async materialization (deterministic addressing).
- Measured on Qwen4-35B-A3B (single worker):
  - tile at segment start: **7.4 Melem/s** cold, ~1 ms cached;
  - MoE expert tile (1M elems, offset 7M): 0.78 s cold (prefix decode);
  - tile at 100M offset inside a 512M-elem segment: **9.3 s** —
    prefix decode dominates.

### Key bottleneck → sidecar v2 re-segmentation

KAL7 bitstreams are sequential per segment, so random-access cost is
`O(tile offset within segment)`. The engram store needs
**tile-granular segments** (1M–4M elements):

- quantize-time knob: `--segment-elems` (already supported by
  `streaming_kaleidoscope.py`);
- entry overhead ~60 B/segment → 55k segments at 1M elems ≈ 3.3 MB;
- bounded prefix decode ≤ segment size; prefetch granularity = tile.

## Runtime architecture (target)

1. **Loader**: memory-map Q4_0 GGUF + sidecar index; no 111 GB file.
2. **Engram cache**: LRU of materialized BF16 tiles in RAM
   (budget-sized, e.g. 8–24 GB), optionally pinned-upload to VRAM.
3. **Prefetch scheduler**: router/expert-affinity prediction per layer
   issues tile prefetches one layer ahead; dense tensors (attn, norms)
   pinned after first touch. MoE sparsity means only active experts
   are ever materialized per token.
4. **Kernels**: stock BF16 ggml kernels consume materialized tiles →
   same numerics as reference BF16 run → token-identical by
   construction (given identical batching/threading determinism).
5. **Verification hooks**: per-segment CRCs (present today), optional
   whole-model binding digest (present today).

Performance model (this machine): single-worker decode ≈ 11 Melem/s,
20-worker aggregate ≈ 55 Melem/s measured on full restore. Steady-state
generation cost approaches BF16-mmap speed once the working set
(hot experts + dense weights) is cached; cold-start cost is one
materialization pass over the *accessed* weights only — for MoE that
is a fraction of the 111 GB.

## Roadmap

1. **Re-segment sidecar at tile granularity** (quantize option; keep
   v1 compatibility via `name#i` entries — already supported).
2. **Empirically test tier-3 Q12H kernels** (q12h patches 0006/0008/
   0011: exact dequant, F32 accumulation) vs BF16 tokens — decides
   whether the fused-kernel path is token-exact in practice.
3. **llama.cpp engram backend**: replace tensor mmap loads with
   EngramStore tile fetches; expert-aware prefetch from the router.
4. **Weight-space programs (optional, opt-in)**: sidecar-resident,
   hash-chained delta programs applied after exact materialization;
   exactness claim then applies to `BF16 + program`, verified by hash.

## Empirical results (measured on Qwen4-35B-A3B, this machine)

### Tier-3 Q12H fused kernels: first NOT token-exact, then fixed

Ported q12h patches 0006+0009 (CPU parts) onto llama.cpp b13098
(type-id collision worked around: F8_E4M3 moved 43→44).

**Old kernel** (scalar F32 accumulation, F32 activations): diverged
from BF16 at ~token 28 and ran 0.4 t/s. Root causes: (1) activations
not BF16-rounded as in the stock BF16 path (vec_dot_type was F32),
(2) accumulation order differed from ggml_vec_dot_bf16.

**Fixed kernel** (`ggml_vec_dot_q12h_f32` rewritten): vec_dot_type =
BF16 (activations BF16-rounded by the stock machinery, exactly as
for BF16 weights); each row dequantizes to exact BF16 bits in a
thread-local scratch buffer; accumulation via stock
`ggml_vec_dot_bf16`. Result — greedy 64-token completions identical
(hash `7ee39a51…`) across stock prebuilt BF16, patched BF16 (ubatch
1), and patched Q12H (ubatch 1 and 128):

| Run (patched binary) | Prompt | Generation |
|---|---|---|
| BF16 ubatch 128 | 2.2 t/s | 1.2 t/s |
| Q12H ubatch 128 | 1.6 t/s | 1.0 t/s |
| BF16 ubatch 1 | 1.0 t/s | 1.1 t/s |
| Q12H ubatch 1 | 0.8 t/s | 0.8 t/s |

Caveat: patched-BF16 with ubatch 128 (tiled prompt kernels) diverges
at token ~55 ("located" vs "sitting") — tiled SGEMM accumulation
differs; Q12H doesn't take the tiled path and matched stock BF16.
For guaranteed token-exactness use ubatch 1 (or accept tiled-path
variance, which also exists between stock builds). Q12H generation
is ~0.73–0.83× BF16 speed; SIMD dequant is the remaining headroom.

**Fused single-pass AVX2 kernel** (replicating ggml_vec_dot_bf16's
c1..c4/mul+add/reduction exactly, unpacking on the fly): token-exact
(hash `7ee39a51…` at ub1) but **slower** — 0.6 t/s gen vs scratch
path's 0.8 t/s (ub1). Scalar sub-chunk tmp[] builds lose to the simple
sequential dequant loop. Disabled (`#if 0`) in quants.c.

**Vectorized scratch dequant** (AVX2 shuffle-expanded nibbles, LUT via
VPSHUFB, shift via vector add; output bits identical): token-exact
(hash `7ee39a51…` at ub1), **0.9 t/s gen ub1** (vs scalar scratch 0.8,
BF16 ub1 1.1). This is the active kernel. (An initial version had a
nibble-expansion bug via `_mm256_cvtepu8_epi64` lane layout — caught
by hash mismatch, fixed via 128-bit-lane shuffle.)

**Q11B tier-3: infeasible for this model.** Row-slice escape counts on
real weights overflow the 8-escapes/block pool on 33% of
`ffn_gate_exps` rows (mean escape rate ≈ the 3.125% cap) and 8% of
`token_embd` rows. The Q11B ggml port (types/traits/ref kernels) is in
the patched tree and builds, but no Q11B file was emitted; Q12H
remains the exact tier-3 format.

**Vulkan/GPU:** no Vulkan SDK on this machine and a 97 GB Q12H model
cannot fit 12 GB VRAM (partial offload only). Left as future work;
CPU kernel above is the measured exact path.

**Cold-cache mitigation (post-reboot page-fault storms):** a cold
97 GB mmap prompt pass previously stalled 55+ min on demand faults.
Eliminated in-runtime, no manual warming needed: (1) per-slice
`PrefetchVirtualMemory` in `mul_mat`/`mul_mat_id` (patched
ggml-cpu.c); (2) a background sequential streamer thread in
`llama-mmap.cpp` (Windows impl) that ReadFiles the model file once,
in order, starting at mmap creation — pages arrive ahead of compute
instead of faulting randomly under 20 threads. Measured on a fresh
cold file copy with NO external warming: load+prompt+64 tokens
completed in ~91 s (ub128, Prompt 1.6 t/s / Generation 1.1 t/s),
completion hash `7ee39a51…` (token-exact). `warm_cache.py` remains
as an optional manual override; it is no longer required.

## Head-to-head vs Unsloth UD-Q4_K_M (reference quant, same machine)

Greedy 64-token runs, llama.cpp b13098 stock binary, CPU, warm cache:

| Quant | Size | Prompt | Generation | Tokens vs BF16 |
|---|---|---|---|---|
| Unsloth UD-Q4_K_M (Q4_K) | 35.2 GB | 4.5 t/s | 4.4 t/s | divergent (lossy) |
| **Kaleidoscope Q4_0 base** | **31.3 GB** | **15.3 t/s** | **7.3 t/s** | divergent (lossy) |
| Kaleidoscope Q12H exact | 97.4 GB | 1.6 t/s | 1.0–1.2 t/s | **identical** |

Our Q4_0 base is smaller and ~1.7× faster in generation than
Unsloth's Q4_K_M (Q4_0's simple 18 B/32-elem blocks vs K-quant
superblocks); prompt figures are noisy at 8 tokens. Note: the
patched MSYS build crashes in the Q4_0 repack GEMV
(`--no-repack` works, 6.3 t/s gen); the stock binary runs our Q4_0
at full speed. The patched binary is only required for Q12H.

**Bandwidth bound (why exact ≠ Q4 speed):** CPU decode is bandwidth
bound. Exact BF16 values must stream ≥ ~11.6 bits/elem in this scheme
(Q11B 11.625 bpw is the tier-3 floor; Q12H 12.875) vs Q4_0's 4.5.
Measured gen speeds (this machine): Q4_0 3.5 t/s, BF16 1.2–1.4 t/s,
Q12H exact 1.0 t/s. Token-exact inference at Q4 speed is information-
theoretically impossible here; the achievable exact target is
BF16-class speed. Remaining levers: SIMD-vectorized dequant loop,
Q11B tier-3 (10% less bandwidth than Q12H), GPU offload.

### Engram v2 sidecar (tile = 4M elems): built and validated

`resegment_sidecar` produced `Qwen4-35B-A3B-engram.kal7`
(48,954,093,354 bytes, 13,464 entries) from the v1 sidecar + BF16 +
Q4_0 in 774 s (20 workers). EngramStore tile latency on v2:

- arbitrary-offset tile (100M into tensor): **0.12 s cold** (was 9.3 s
  on 512M segments — 77×), exact; ~1 ms cached.
- full restore from v2 verified by SHA-256 against the original BF16.
- Restore performance: unbatched v2 restore projected ~48 min
  (per-tile task overhead + scattered IO). Batched restore (64
  consecutive tiles/worker, persistent handles) measured **915 s**
  total (60.7 Melem/s) including a since-optimized 385 s setup phase
  (blob-header re-reads; index scan now captures headers inline,
  6.2 s). Projected optimized total ≈ 540 s, vs 5,648 s for the
  original sequential restore (~10×).

### Engram runtime in llama.cpp (Q4 file + sidecar, no tier-3 file)

> Solution plan for the first-token latency blocker below:
> [`ENGRAM_NEXT_STEPS.md`](ENGRAM_NEXT_STEPS.md).

Implemented in the patched tree (`ggml/src/ggml-cpu/engram.c`), gated
by `KALEIDOSCOPE_ENGRAM=<engram.kal7>`: Q4_0 tensors stay in the mmap;
matmul `vec_dot` reconstructs exact BF16 rows from (Q4 block + sidecar
tile) via a pinned LRU tile cache (hash lookup, generation-guarded
lock-free hit path, decode outside the lock, wait-for-inflight
dedup), accumulating with stock `ggml_vec_dot_bf16`; `get_rows`
(embedding) intercepted likewise; tiled/llamafile/repack bypassed
when active (activations BF16-rounded exactly as in the BF16 path).

Status: **mechanically functional, not yet token-proven.** No crashes
or FATALs in 35+ min of 20-thread running after protocol fixes
(eviction ordering race found via gdb and fixed; decode-dedup added),
but first-token materialization is far too slow (thousands of tile
decodes at ~0.5–2 s each, cache thrash at 2048 slots/16 GiB) — the
test run was stopped before completing the prompt. Steady-state
speed after warm cache is unmeasured. The tier-3 Q12H path remains
the only proven token-exact inference route; engram runtime needs
async prefetch scheduling + faster tile decode to be viable.

## Non-goals

- Learned/predictive weight reconstruction (breaks bit-exactness).
- Decompressing the whole sidecar at inference start (that is just
  the 17-minute restore under another name).

# Engram Runtime — Next-Step Solution

## Status update 2026-12-15 (KLSB v2 + kernel opts landed)

- **KLSB v2 interleaved records** are now the runtime format (`version=2`):
  per-tensor single record stream `[bmp32|lo256|pool]` + u64 idx (u64 because
  `per_layer_token_embd.weight` records are 26.4 GB). Producers:
  `streaming_kaleidoscope.py klsb --v2` and `klsb_convert` (v1→v2 streaming
  rewrite). Full-model proof: C `klsb_bench --verify` — all 55,495,294,976
  elems bit-exact vs BF16. Runtime (`quants.c`/`engram.c`) rejects v1.
  Converted sidecar: `Qwen4-35B-A3B-engram.v2.klsb` (73.8 GB).
- **Kernel**: split byte-LUT ll gather (2 pshufb/16 elems), srai/sub/blendv
  unlex, in-register one-hot blendv escapes (tmp16 patch path deleted),
  32-block-ahead prefetch on sidecar+Q4 streams. Output byte-identical to
  the v1-stream kernel. Measured greedy `-t 12`: prompt 1.4–1.5 t/s,
  generation 1.3–1.4 t/s (BF16 tiled ref 1.7/2.0; Unsloth Q4_K_M lossy 3.3).
- **Q12H single-stream is faster but is NOT the runtime format**
  (fused kernel measured prompt 2.4 / generation 2.8 t/s, tokens
  identical; artifact deleted at user direction, 97 GB). The intended
  architecture is Q4-primary: GGUF loaded, sidecar expands to exactness.
  Recoding experiments measured and reverted: bits-space Δ from the
  window-bottom anchor (57% escapes — sign-split deltas), affine anchor
  `llm8+(q+8)*step` (lex steps vary 16→512 across binades; escapes
  ballooned the sidecar past 100 GB), Q8-progressive anchors (two
  mixed-radix decode stages at 83–121 Melem/s/thread lose to byte
  savings). v2 lex-Δ coding stands as the pair-format runtime. Bits-space
  *reconstruction* (LUT stores anchor bits; kernel bits = anchor+(Δ^mask)-mask)
  is now live: identical tokens, 1.6 t/s gen (vs 1.5). Per-q anchors are
  structurally required: a Q4 block spans q=-8..7, so any single per-group
  anchor has ~31,400 lex span (100% escapes); bits-space/inner/center
  anchors measured 57%/14%/14% escapes.
- **Expert segment cache: proven harmful, default OFF**
  (`g_seg_budget=0`, env `KLSB_SEG_CACHE_MB` opt-in). At 8 GiB it
  thrashes (0.8 t/s); at 20 GiB earlier variants caused lock convoys,
  fill storms and machine-wide lag. Do not re-enable without a redesign
  (background fills, no in-compute memcpy). Dense pinning likewise
  measured zero gen gain.
  Sampled profile: lookup 1.4%, reconstruct ~34%+prologue, FMA 32%,
  remainder fault/TLB stalls — residual gap to BF16 is fault latency over
  the 102 GB footprint on 32 GB RAM, not ALU (ALU cuts measured ≈0).
- Superseded below: defrag programme D1–D7 items that assumed v1 streams
  now apply to the v2 record stream (single-stream prefetch/tile order).

## GPU component (built 2026-12-15)

CUDA 13.2 backend now builds in-tree (MSVC 19.44 host, sm_89, ninja):
`build-cuda/bin/llama-cli.exe`. The exact runtime (KLSB/KAL7/accel,
GCC-only `__int128`/`__atomic_*`) is swapped for `engram_stub.c` under
MSVC; `ggml-cpu` gets `WINDOWS_EXPORT_ALL_SYMBOLS`; backends link
statically (`GGML_BACKEND_DL=OFF`). Measured on the Q4_0 GGUF
(4070 SUPER, 12 GB, 64-token greedy):

| Path | Prompt | Generation |
|---|---|---|
| CPU fast (MSVC) | 1.8 t/s | 2.7 t/s |
| **GPU -ngl 99** | **16.3 t/s** | **9.5 t/s** |
| CPU exact KLSB | 1.5 | 1.6 |
| BF16 reference | 1.7 | 1.7 |

GPU offload of Q4_0 gives ~10× BF16 on prompt and ~5.6× on generation.
**This is the lossy Q4 fast path** (sidecar unused).

**Exact kernels built and verified on GPU** (nvcc sm_89):
- `kl_sb_gpu.cu` — pure reconstruction to BF16 buffers: **BIT-EXACT** on
  `output.weight` and `blk.0.ffn_up_exps.weight` (routed expert),
  **14.3 Gelem/s** (~83× the CPU scalar decoder).
- `kl_sb_mv.cu` — **fused exact matvec** (`dst = Σ exact_bf16(w)·x`,
  one thread per 32-group, escape rank via prefix popcount): **138.8
  Gelem/s, 277.5 GFLOP/s**, numerically verified against a CPU reference
  (rows 0–3 match to f32 reduction-order rounding). Compute-bound, so
  3B active elems/token ≈ 0.022 s ≈ 46 t/s before the memory cap
  (~267 Gelem/s at 504 GB/s × 1.89 B/elem) — i.e. the exact path's 10×+
  headroom is real once data is VRAM-channelled.

**Integration landed (`klsb-cuda.cuh`, included by `ggml-cuda.cu`):**
- Sidecar registry reads `KALEIDOSCOPE_KLSB`, **mmaps** it (demand-paged;
  not loaded wholesale), parses v2 entries by tensor name.
- On the first `mul_mat` for an offloaded Q4_0 tensor, its record+idx
  slices are copied to VRAM once (cached per entry).
- `klsb_cuda::try_mul_mat` intercepts `ggml_cuda_mul_mat` for the decode
  shape (Q4_0, contiguous, ne11==1) and runs the fused exact kernel;
  everything else falls through. Verified: with `-ub 1`
  (`-ngl 6`, experts/embeddings on CPU), **zero fallbacks** — every Q4_0
  GPU matmul used the exact kernel. Output matches the reference through
  ~158 chars, then a single token flips — the known **f32
  reduction-order near-tie** (GPU tree reduction ≠ `ggml_vec_dot_bf16`
  lane order), not a weight error (weights proven bit-exact; fused
  matvec verified to reduction rounding).

**Batched exact kernel + speculation wiring (2026-12-15):**
- `klsb_mm_kernel` handles `ne11>1` with **column chunking** (any batch
  size) and graph-split name normalization (`CUDA0#name#0`), so a full
  **speculative decode run** (`--spec-ngram-cache-n-draft 4`, prompt+
  prefill+verify) executes with **zero fallbacks** — every Q4_0 GPU
  matmul is exact. This is the mechanism for "tokens land instantly":
  k draft tokens (ngram cache) are verified in one batched pass that
  reconstructs the weights once, amortizing the per-token weight read
  by k.

Remaining for the big decode win: the expert path. Experts are 32.2G of
55.5G elems and still run on CPU here, so decode is CPU-bound (~0.9
t/s). Needed: a `mul_mat_id` KLSB kernel (routed experts, one slab per
active expert) plus the VRAM hot-expert cache (92% sticky routing in
~1 GB) so experts reconstruct on GPU from VRAM. Then exact decode reads
VRAM at ~504 GB/s and speculation multiplies it by the accepted-draft
count. Also still open: replicate the reference accumulation order for
token-identity vs the CPU/BF16 oracle.

## The hidden inversion: compute follows data

The cold-first-token bound (touched bytes ÷ arrival bandwidth) looks
like a law of nature — until you flip the direction of scheduling.
Everything above assumed the conventional direction: **compute pulls
weights** (a matvec faults in whichever rows it needs, in whatever
order the math dictates — random access over a 97 GB mmap, cache
thrashing, fault storms). The inversion:

> **Data pushes, compute follows.** A streamer reads the model file
> strictly sequentially (the access pattern storage is fastest at)
> and the compute schedule is reordered to consume tiles in arrival
> order — layer-by-layer, tile-by-tile (tile-stationary scheduling).
> Weights are read exactly once per session phase, used, and may be
> dropped; nothing needs to stay resident, so a 97 GB model on a
> 32 GB machine stops thrashing because the working set at any
> instant is one tile batch, not the model.

Concretely, this changes three things:

1. **Prompt pass becomes a single sequential sweep.** Instead of
   ubatch matmuls faulting rows in math order, prefill processes
   tokens layer-by-layer while the streamer is already ahead
   decoding the next tiles. Cold cost collapses to one sequential
   read of the touched region at full NVMe bandwidth — measured
   tier-3 cold ub128: ~91 s total including load (vs 55+ min for
   demand-fault order). The streamer+prefetch mitigations already
   in the patched build are a half-step toward this; the full form
   also reorders op execution to match arrival order.
2. **Decode stops fighting the cache.** Per token, dense weights
   are re-read anyway (bandwidth-bound decode). Under the inversion
   they are *streamed* each token in order and discarded — no
   residency requirement, no eviction policy, no thrash. The page
   cache and the tile cache only need to cover **one token
   boundary** of lookahead, not the working set. Expert tiles are
   the exception: they are sparse and reused across tokens, so
   they stay in the LRU tile cache (change 3 in the plan below).
3. **The bound that remains is honest.** One sequential pass over
   the touched bytes at disk bandwidth is irreducible — but it is
   also the *minimum* any exact scheme pays, and it is paid once,
   overlapped with compute, instead of as random fault stalls.
   Tier-3 Q12H already largely exploits this (sequential mmap
   streaming at 1.6–2.6 t/s prompt); the engram runtime gets the
   same property once its prefetch scheduler (change 1 below)
   pushes tiles instead of reacting to misses.

Extension of the same inversion: **move the decode to the data** —
GPU-direct streaming (disk → VRAM) with on-GPU KQ48/KAL4 unpack
removes the CPU from the transfer path entirely; the CPU then only
schedules. That is the Vulkan/GPU variant noted as future work.

## Defragmentation programme

The compute-follows-data inversion is exactly a *schedule-side
defragmenter*: like a disk elevator (SCAN) sweep, it leaves bytes in
place and reorders compute to visit them contiguously. Pushing the
analogy across the whole storage → memory → register → batch
pipeline gives seven optimizations, mapped here to Kaleidoscope's
actual artifacts (Q4_0 GGUF + engram-kal7 sidecar, tier-3 Q12H file,
patched ggml). Ordered by (impact ÷ effort) for this codebase:

### D1. Batch-side queue defragmentation (do first — pure scheduling)

Before any format change: in the engram runtime, front-run each
ubatch's router decisions, take the **union of expert/engram tiles**
the batch will touch, sort by **disk offset**, merge adjacent
requests, and prefetch that merged extent list (Change 1's
scheduler consumes this list). Tokens sharing an expert tile are
computed against the resident tile in one pass instead of each
faulting it in. *Kaleidoscope mapping:* tiles are already
4M-element extents in one file; the union+sort is a small addition
to the prefetch scheduler (router output is available in
`llama-graph` before `mul_mat_id` executes). Cold prefill is the
biggest winner: 6–512 prompt tokens currently trigger interleaved
tile fetches; coalesced, they become a handful of sequential runs.

### D2. Cross-tensor extent packing ("super-tiles" per layer)

Today a layer's `attn_q/k/v/o`, `ffn_gate/up/down(+shexp)`, norms
and the corresponding KQ48/KAL4 blobs sit at unrelated offsets in
two files. Rewrite the **sidecar** (and optionally the tier-3 file)
so everything one layer consumes is one contiguous extent:
`[layer L: Q4 blocks | KQ48 tiles | KAL4 tiles | norms]` with a
manifest of (offset, len) per tensor inside the extent — the
SSD-LLaMA "expert-pack" pattern, applied per layer. One sequential
read (or one `PrefetchVirtualMemory` burst) delivers the whole
layer. *Implementation:* offline re-pack tool next to
`resegment_sidecar.py` (same streaming machinery, writes extents +
manifest); runtime reads extents via the existing tile cache
(segments already addressed by offset).

### D3. Alignment & buffer pools (kill fault storms at the source)

Pad every extent/tile to 4 KB (NVMe block) boundaries, and
super-tiles to 2 MB (hugepage) boundaries; land streamed tiles in a
fixed pool of pre-registered, locked buffers instead of malloc per
decode. On Windows the equivalent of `io_uring + O_DIRECT` is
overlapped `ReadFile` with `FILE_FLAG_NO_BUFFERING` into aligned
pool buffers — this bypasses the page cache entirely, making cold
behavior identical to warm behavior (no dependence on cache state,
which is the actual user requirement). Q12H's 412-byte blocks
straddling pages are the current fault-storm source on the tier-3
path; extent padding fixes read amplification there too.

### D4. Heat- & co-activation-guided repacking ("online defrag")

MoE routing is Zipfian and experts co-fire. Profile per-session
router decisions (expert × layer counts + co-occurrence), then
rewrite a compact **hot shadow sidecar**: tiles for hot experts and
their co-activated partners packed adjacently, cold experts left in
the slow tail. The 2048-slot LRU then evicts along workload-cluster
boundaries instead of arbitrary tiles. *Implementation:* background
job fed by counters in the engram runtime (router hook); output is
an alternate `.kal7` the loader can hot-swap between sessions.
Payoff grows with session length; also shrinks the effective
cold-start working set for repeat workloads (coding, chat personas).

### D5. Bit-plane / progressive-precision extents

Kaleidoscope already has a natural precision ladder stored as
separate extents: Q4_0 blocks (draft) → KQ48 (Q8 refinement) →
KAL4 (BF16 refinement), and tier-3 Q12H is the packed endpoint.
Exploit it explicitly: **speculative mode** — run the Q4 base at
native speed (7.3 t/s measured) to draft tokens, stream/verify with
the exact path (Q12H kernel or engram tiles) only for verification
and for layers where draft confidence is low. Draft reads only the
small Q4 extent (31 GB, fits page cache → cold cost collapses);
verification reads refinement extents on demand. This is the
Any-Precision/AnyBCQ bit-plane idea with our KQ48/KAL4 streams as
the planes. *Prerequisite:* D1 (batched union of verification
tiles) to make verification passes sequential.

### D6. Pre-swizzled register-order tiles

Store tier-3 Q12H (or engram tile) payloads already permuted into
the exact lane order the AVX2 dequant/dot consumes (nibbles
pre-expanded to bytes, sm bytes pre-interleaved by 8-lane groups),
so streaming goes DMA → registers with no runtime unpack spikes.
Today's vectorized dequant (~0.9 t/s ub1 vs BF16 1.1) pays its cost
in unpack; pre-swizzling at **emit time** (offline, in
`streaming_kaleidoscope.py tier3`) moves that cost off the inference
path entirely. Requires a new block-format variant (flag in block
header) — do after D2/D3 so it rides the extent layout.

### D7. KV-cache compaction (adjacent, later)

llama.cpp's KV cache is already contiguous per sequence; the
fragmentation risk appears only with long-context eviction/offload
(sparse-attention token eviction punching holes, KV swap paging).
When/if KV offload to NVMe lands (swa-full / disk KV), apply the
same rules: coalesced multi-MB extents for swap, periodic logical
repacking of survivors into dense blocks. Explicitly out of scope
for the current 512–4096-token serving profile; revisit with
long-context work.

### Sequencing

| Phase | Item | Why first/last |
|---|---|---|
| 1 | D1 batch queue defrag + prefetch scheduler (change 1) | pure scheduling, no format change, biggest cold-start win |
| 2 | Faster tile decode (change 2) | multiplies every later phase |
| 3 | D2 extent packing + D3 alignment/buffer pools | format rewrite (new sidecar/tier-3), kills fault storms structurally |
| 4 | D4 hot-shadow repacking | needs profile data from phases 1–3 running |
| 5 | D5 speculative bit-plane mode | needs D1; attractive but optional |
| 6 | D6 pre-swizzled tiles | format variant; ride on D2 layout |
| — | D7 KV compaction | defer until long-context/offload work exists |

Acceptance gates unchanged from below (ub1 hash `7ee39a51…`,
generation ≥0.8 t/s, cold first-token ≤ ~60 s), plus: D2/D3 gate =
cold ub128 completes in ≤ ~2 min with no external warming on a
fresh file copy; D4 gate = second-session cold start ≥2× faster
than first on the same workload.

## Status: implemented (2026-12-13)

Reframed conclusion, measurements-driven: dense working set is 5,784
tiles (~45 GB BF16) and can never fit a 32 GB machine's cache, so
engram generation must re-decode every dense tile per token
(~300 s/token decode-bound floor at ~19 tiles/s). Prefetch cannot fix
generation; it only overlaps the one-time prompt sweep. Production
answer is therefore **materialize once, stream forever**:

- **D1 queue defrag + prefetch scheduler** — implemented in
  `engram.c` (condvar worker pool, dedup'd tile queue, lookahead on
  miss, dense-only activation enqueue in layer order, expert-first
  two-class eviction). Experts stay demand-driven.
- **Change 2 decode speedups** — slicing-by-8 CRC (verified vs zlib),
  per-thread sidecar handles, hoisted chunk scratch, per-block
  `half_to_double` hoisting in `decode_kq48_chunk`/`decode_kal4_chunk`,
  power-of-two radix fast path in `unpack_mixed`, CRC-skip env.
- **D5 progressive precision** — `KALEIDOSCOPE_ENGRAM_TIER=q8` draft
  tier (KQ48-only BF16 approximation) implemented in `decode_tile`.
- **D6 register-order consumption** — AVX2 nibble→int32-lane unpack in
  `decode_tile` (runtime side); format-side pre-swizzle deferred.
- **D2/D3 extent packing + alignment** — `repack_sidecar.py repack`
  (layer-grouped entries, 4 KiB blob padding, CRC recomputed);
  parse-verified, full repack not rerun after disk cleanup.
- **D4 hot-shadow** — runtime profile counters
  (`KALEIDOSCOPE_ENGRAM_PROFILE`, atexit TSV dump) + `hot_shadow.py`.
- **First-run materialization (the usable path)** — `run_llama.ps1`:
  if the BF16 cache file for the sidecar is missing, runs the proven
  `streaming_kaleidoscope.py restore` once, then launches against the
  cache (exact tokens, tier-3-class streaming speed). Cache currently
  present as a hardlink to the SHA-verified restored BF16 file.
  `KALEIDOSCOPE_NO_MATERIALIZE=1` forces pure on-demand engram.
- **Orphan-proofing** — two independent mitigations, both tested:
  (1) patched `llama-cli` parent-death watchdog
  (`KALEIDOSCOPE_PARENT_WATCH=1`: Toolhelp parent lookup — MSYS2 zeroed
  the NtQueryInformationProcess field — polls parent exit code, `_exit`s
  when the launcher dies); (2) `run_llama.ps1` sweeps any pre-existing
  `llama-cli.exe` instance for the same model before launch. Root cause
  of earlier "mystery slowness": background-tool stop killed only the
  PowerShell wrapper, leaving orphaned `llama-cli` processes competing
  for CPU across subsequent runs.
- **D7 KV compaction** — still deferred (no KV offload).
- **DLL toolchain fix**: `kaleido_accel.dll` was built with the
  Cygwin-target GCC (imports `msys-2.0.dll`) and loaded into native
  Windows Python — nondeterministic AV/hang on ~1/3 of loads. Rebuilt
  with MinGW-w64 GCC (`C:\msys64\mingw64\bin\gcc.exe`, install via
  `pacman -S mingw-w64-x86_64-gcc`; needs `mingw64\bin` on PATH for
  `cc1` at build time and in `_load_lib` search dirs at runtime).
  Imports now `msvcrt.dll` + `libgcc_s_seh-1.dll` only; 10/10 stability
  loop (import + EngramStore decode) passes. The ggml-cpu copy inside
  llama-q12b remains Cygwin-target, consistent with llama-cli.
- **Decoder 3x**: reciprocal-magic division + magic flush thresholds in
  `unpack_mixed`/`pack_mixed` (was a 128-bit software division per symbol),
  clzll bitlen, per-block reciprocal + cast floor/ceil bounds, bulk bit/byte
  readers, AVX2-vectorized kq48 bounds and kal4 BF16-floor bounds (scalar
  fallback for invalid/edge lanes), skip-bounds for q==0 / non-inb elements.
  Measured: kq48 35→121 Melem/s, kal4 33→83 Melem/s, bit-exact (self-test).
  Emit remains I/O-bound (~565 s at 177 GB traffic); CPU floor ~180 s.
  Storage measurements (bounded, via timed_run): sequential write
  0.45 GB/s single-stream, 0.76 GB/s 4-stream (32 GB, SLC-assisted),
  random-into-sparse 0.15-0.22 GB/s, parallel zero-fill preallocation
  97 GB in 627 s (0.16 GB/s long-run sustained). The drive's sustained
  write rate at 97 GB scale caps emit at ~565-650 s regardless of
  software (ordered-collect ~1200 s and temp-file ~900 s variants were
  measured slower and reverted; direct-write sparse is the shipping
  configuration). A sub-120 s emit requires a drive sustaining
  >=0.8 GB/s writes at 100 GB scale.
- **Timeout policy (all future runs)**: `run_llama.ps1 -TimeoutSec N`
  (or `$env:KALEIDOSCOPE_TIMEOUT_SEC`) auto-kills via job stop + parent
  watchdog, exit 124. Python jobs (emit/restore/repack) run under
  `timed_run.py <seconds> -- <cmd>` (tree-kill on expiry, exit 124);
  pool workers additionally self-exit via the `_hb_pool` heartbeat when
  the main process dies. Set budgets before launching; never let a run
  sit unbounded.
- **Virtual emit (sub-60s emit)**: `virtual_emit.py` writes a ~102 MB
  header-only Q12V GGUF (557 matmul tensors virtualized into the existing
  BF16 file via `kaleidoscope.virtual_bf16`/`virtual_map` KVs; 325 small
  copy tensors embedded packed at the front) in **~5 s**, vs 565 s
  materialized. Patched runtime (`ggml_engram_activate_virtual`): BF16
  file mmap'd once, `acquire_row` serves rows by pointer arithmetic with
  a thread-local hint (no decode, no lock on hits); Q12H/BF16 vec_dot and
  get_rows intercepted; non-virtual BF16 falls back to stock kernel.
  Loader skips data reads/streamer for virtual tensors. First-token
  verified BF16-identical ("The"); generation speed = BF16 mmap
  streaming (cold ~disk-bound, warm = BF16 direct speed). Requires the
  BF16 source file present; materialized tier-3 remains the portable
  single-file artifact.
- **Fused Q12H kernel enabled**: AVX2 single-pass vec_dot (vectorized
  unpack + PSHUFB LUT, c1..c4 accumulation identical to stock BF16 dot)
  replaced the scratch dequantize path in quants.c. Sustained bench
  (n=32, same session conditions): Unsloth UD-Q4_K_M gen 2.7 t/s,
  BF16 1.5 t/s, Q12H fused **2.0 t/s** -- tokens bit-identical to BF16
  (32/32). Remaining gap to Unsloth is bytes/token + cache residency
  (97 GB file vs 35 GB; gen is streaming-bound, kernel no longer the
  bottleneck). Next lever if pursued: router-aware expert prefetch.
- Acceptance: engram tokens proven BF16-identical (smoke2 generated
  "The user has given…" matching BF16 reference; CRC-verify clean over
  3,472 tiles). Generation-speed gate (≥0.8 t/s) is met via the
  materialized path, not on-demand decode — by design after the reframe.

## Decision (2026-12-14): runtime path = restored BF16 mmap; tiered n-gram speculation

### Runtime-path decision

Measured fixed-stride expansion cost of the sidecar (all sampled tensors,
4M elems each, k4 offsets ≤ 8 bits for 100% of in-bounds elements, ~0.7-1.0%
non-finite/zero-q8/zero-window escapes):

| layout | bytes/elem | file size |
|---|---|---|
| q8 raw (1 B) + KAL4 offset (1 B) + d8 (0.0625 B) + bitmap/exceptions (~0.15 B) | ~2.2 | ~114 GB |
| packed 5-bit q8-off + 8-bit KAL4-off, 416 B per 256-elem block | ~1.7 | ~88 GB |
| existing restored BF16 (2 B/elem, mmap, tokenization-proven) | 2.0 | 103.5 GB |

No exact fixed-stride layout beats the existing BF16 file by more than ~15%,
and the simple one exceeds it. Decision: the runtime is the **restored
`Qwen4-35B-A3B-BF16.gguf` via mmap + stock kernels** (token-exact, zero new
code, on-disk artifact already present and SHA-verified). Q12V/Q12H are
retired from the runtime path; Q4_0+KAL7 remains the distribution/archival
format and the thing `streaming_kaleidoscope.py restore` regenerates BF16
from (~5-15 min, parallel C decoder, bit-verified). KAL7 decode stays the
ceiling on nobody's critical path; no expanded sidecar will be built.

### Speculative decoding — 3-tier n-gram self-speculation (implemented)

`common/ngram-cache.*` in the patched llama.cpp was extended from a 2-tier
context/static-cache drafter into a 3-tier PPM-style scheme (all greedy,
target-verified, so output is whatever the target's argmax produces):

- **Tier 1 (context)**: chained lookup with confidence gating — the draft
  chain stops when the dominant candidate's empirical share falls below
  `--spec-ngram-cache-p-min <F>` (default 0.5; 0 disables). Absence of
  evidence is used as evidence of absence: novel text yields short/no drafts
  instead of wasted verify passes.
- **Tier 2 (dynamic file)**: `-lcd <path>` — cache persisted across runs;
  tier for cross-session repetition (writes a file at exit; opt-in).
- **Tier 3 (static corpus)**: `-lcs <path>` — prebuilt static cache
  (`llama-lookup-create` from a text corpus) as last-resort fallback tier.
- **Adaptive chain budget**: AIMD on a per-sequence cap — grow by 2 on
  ≥50% acceptance, halve on full rejection (floor 2, ceiling
  `--spec-ngram-cache-n-draft`, default 16, was hard-coded 8).
- longest-order-first backoff was already the behavior (verified in code:
  the primary lookup iterates orders descending).

Numbers (BF16, this machine, greedy, 64-token completion of "The capital of
France is"):

| config | gen t/s | output vs baseline |
|---|---|---|
| plain BF16 (baseline) | 1.7 | — |
| ngram-map-k | 1.8 | **byte-identical** |
| ngram-cache tiered (n-draft 16, p-min 0.5) | 1.6-1.7 | 1-token near-tie flip ("located"→"sitting") |
| ngram-cache, deterministic across reruns | 1.7 | byte-identical to itself |
| ngram-cache + `-lcd` dynamic cache, 1st run | 1.9 | 1-token near-tie flip (same spot) |
| ngram-cache + `-lcd` dynamic cache, 2nd run | 2.0 | byte-identical to pass 1 |
| repetitive prompt, tiered ngram-cache | **3.2** | byte-identical to baseline (2.0 t/s) |

CLI access: `-lcs/-lcd` (lookup cache files) and the new
`--spec-ngram-cache-n-draft N` / `--spec-ngram-cache-p-min F` flags are now
registered for llama-cli (previously lookup flags were server/lookup-tool
only). Dynamic cache is opt-in: it writes the merged context cache to the
`-lcd` path at exit.

**Token-exactness status (hard requirement — read before shipping)**: greedy
spec decode emits the target's argmax under the *batched verify forward
pass*, not under the baseline's per-token forward. On this CPU backend the two
differ on rare near-tie logits: byte-identical output is NOT guaranteed
across configs (observed 1 flip / 64 tokens for ngram-cache; 0 flips for
ngram-map-k and on the repetitive prompt; baseline runs are byte-identical
run-to-run). `-fa off` does not change this (verified). Options: (a) accept
near-tie flips (standard llama.cpp spec-decode semantics), (b) disable spec
for certified-exact runs, or (c) batch-invariant kernel work (large,
unscoped). Spec-decode acceptance itself is always exact w.r.t. the verify
forward — drafts can never inject a token the model's argmax forbids there.

**Memory warning**: BF16 (103.5 GB, mmap) + Q4_0 draft (29 GB) thrashed a
32 GB box into UI-level lag; the draft never got past loading. n-gram
drafts are the only viable draft mechanism on this machine. The Q4_0
repack-GEMV crash (aligned YMM spill in `ggml_gemv_q4_0_8x8_q8_0`) is also
fixed (static-const LUTs instead of by-value `__m256i` parameters) — Q4_0
now runs standalone, but it is not the speculation path.

### Structural bounce sidecar (`.klsb`) — implemented 2026-12-14

Follows the Q12H reference mechanism (fixed-stride blocks, escape pools,
integer-only in-register reconstruction — see `q12h/SPEC.md`) applied to the
correction layer instead of raw BF16. **One tier suffices** (measured on
100M+ elements across dense/expert/embedding tensors):

- Almost every element satisfies `lw ∈ [ll, lh]`, the lex-quantization windows
  anchored at the Q4 block; rare boundary elements fall a few lex units
  outside (fp16-rounded stored `d4` vs quantize-time scale) and are handled
  by the absolute-value escape pool (Q12H `eval[]` pattern — the first full
  build aborted on one such element, which is exactly why the pool stores
  absolute BF16 bits rather than offset high-bytes).
- The in-window offset `lw − ll` fits 8 bits for ~90 %, otherwise ≤ 16 bits;
  max observed 32,130. A single 8-bit code + absolute escape pool covers
  everything: per 256-elem block ≈ 338–350 B (**~1.32 B/elem**, full-model
  sidecar built: **72.9 GB / 55,495,294,976 elems**, pool 9.62 GB,
  out-of-window elements **74 total** — all in `ssm_beta_alpha`, all handled
  by construction) vs KAL7's 45.6 GB entropy-coded at ~83–121 Melem/s decode.
- Reconstruction is pure integer math (fp16 widen + exact f32 products +
  sign-magnitude floor/ceil bit tricks + one add) — no FP delta, no codec.
  Format spec: `KLSB_FORMAT.md`; encoder/decoder/verifier/benchmark live in
  `streaming_kaleidoscope.py` (`klsb`, `klsb-verify`, `klsb-bench`).
- Verified so far: integer bounds == f64 bounds (self-test on 8192 groups);
  full-model build in **694.5 s** (C hot loop in `kaleido_accel.dll`,
  `klsb_encode_chunk` — first numpy build aborted on an out-of-window
  boundary element, which is what the absolute escapes now cover); full
  `--exact` decode vs the BF16 reference: **all 55,495,294,976 elements
  BIT-EXACT** (independent C decoder, byte-compared).
  Standalone scalar C decode: **173 Melem/s (0.35 GB/s decoded)** ≈ 1.7×
  the KAL7 entropy path; the full win needs the fused ggml kernel
  (follow-up, mirrors the in-tree Q12H AVX2 kernels' shape).
- The 325 non-Q4_0 tensors (F32 norms/gates/SSM params, 91 MB) are
  byte-identical in both GGUFs and ~72% of their values are not
  BF16-representable — they cannot be losslessly shrunk and stay as-is.
- Runtime kernel integrated (2026-12-15): `KALEIDOSCOPE_KLSB=<file>` patches
  Q4_0 `vec_dot` to `ggml_vec_dot_q4_0_klsb` (`quants.c`, Q12H-identical
  c1..c4 accumulation, scalar reconstruct into 16-wide tmp) with
  materialize+stock fallback for batched/ragged rows; loader forces
  no-repack in this mode (`use_extra_bufts` off — a repacked buffer breaks
  the raw-block assumption and was the cause of a silent wrong-output bug
  caught by exactness diffing). Loader gotcha found en route: the loader
  instantiates twice — activation must set `engram_owner` unconditionally,
  not only on first activation, or registration never fires on the real load.
- Head-to-head (same binary/flags, greedy, "The capital of France is", n=64):

  | path | gen t/s | prompt t/s | exact? |
  |---|---|---|---|
  | BF16 file, tiled (reference) | 1.7 | 2.0 | reference |
  | BF16 file, generic vec path | ~1.6 | 1.8 | values exact; 1 near-tie flip @char305 |
  | **Q4 + .klsb fused kernel** | **1.3** | 1.2 | values exact; same char-305 flip only |
  | Unsloth UD-Q4_K_M (lossy) | 3.3 | 4.4 | **no** (diverges @token ~5) |

  Kernel history: scalar reconstruct 0.7 t/s → AVX2 float-ll path 1.2 t/s →
  integer LUT anchor (65536×16 lex table built at activation, split-table
  byte-shuffle gather, zero floats in the hot loop) 1.3 t/s, output
  byte-identical at every step. Correctness bugs caught by diffing/unit
  tests en route: (1) loader repacking silently changes the weight layout
  the kernel assumes — forced off in klsb mode; (2) sign-test inversion in
  the vectorized ceil; (3) `packus` lane order; (4) shuffle-gather hi-byte
  index construction (vpgather was tried and is 2× slower on this CPU —
  microcoded — hence the split-table shuffle).
  Cycle profile (sampled rdtsc, 106M calls): lookup 1.3%, reconstruct
  ~37% (+ group prologue in the unaccounted ~32%), FMA ~30%, fallback 0 calls.
  No lock/contention pathology (scales linearly 0.1→1.2 t/s from 1→12
  threads); the residual cost is reconstruct ALU + multi-stream page faults
  (5 streams vs BF16's 1). Ceiling check: at ~3B active elems/token and
  ~30 GB/s DRAM, an in-RAM exact path caps near ~5 t/s on this box; a 10x
  BF16 figure (17 t/s) would need ~100 GB/s effective — physically out of
  reach here regardless of kernel quality (it is the GPU-resident regime
  the Q12H reference measured on Arc B60). Remaining levers, in order:
  (a) branchless escape blend (kill tmp round-trip, ~78% of halves),
  (b) v2 interleaved records (5 streams → 2), (c) tile-stationary
  scheduling from the defrag programme above.
  Exactness note: generic-path vs tiled-path accumulation flips rare
  near-ties (char 305 here) even with pure BF16 values — this is a
  backend numerics property, not a sidecar defect.

## Problem statement

The in-runtime engram path (run `Qwen4-35B-A3B-Q4_0.gguf` with
`KALEIDOSCOPE_ENGRAM=Qwen4-35B-A3B-engram.kal7` on the patched
llama.cpp) is mechanically correct — no crashes, no FATALs after the
eviction-protocol and lock-convoy fixes — but **first-token latency
is minutes-scale**: the prompt forward pass must materialize every
dense tile it touches (thousands of 4M-element tiles), each requiring
a sequential KQ48+KAL4 decode under barrier synchronization, while
19 of 20 threads idle at per-op barriers waiting for the straggler
thread's chunk.

Steady-state generation speed after warm cache is unmeasured.
Token-exactness of this path is not yet demonstrated end-to-end.
The tier-3 Q12H file remains the proven exact path meanwhile.

## Root causes (ranked)

1. **No read-ahead.** Tiles are decoded only when a `vec_dot` row
   first needs them, inside the critical path of that op, and the
   graph barrier after the op waits for the slowest thread. Decode
   latency is exposed, never overlapped with useful compute.
2. **Tile decode cost.** One 4M-element tile = two sequential
   mixed-radix unpacks (KQ48 + KAL4) built on `__int128`
   division/modulo per element, per-element double bounds
   computation in `q4_to_q8_bounds_one`, byte-wise CRC-32 passes,
   and two cold `fread`s of ~14 MB of sidecar blobs. Measured
   order: ~0.5–2 s/tile single-threaded.
3. **Cache sizing vs working set.** 2048 slots × 8 MiB = 16 GiB cap,
   but the per-token working set (all dense weights every token +
   rotating MoE experts) is of the same order, so expert tiles
   churn through eviction and re-decode during generation.
4. **Cold sidecar reads.** Blob `fread`s compete with mmap page
   faults for the same NVMe and the same 32 GiB of page cache.

## Solution: three changes, in order

### 1. Async prefetch scheduler (biggest win, do first)

Overlap tile decode with compute so the barrier never waits on IO:

- Add a dedicated **prefetch thread pool** (e.g. 4 threads) inside
  `engram.c`, fed by a bounded priority queue of
  `(tensor_idx, seg_idx)` decode jobs.
- **Enqueue sources:**
  - On any acquire for segment *i* of tensor *T*, enqueue segments
    *i+1 … i+4* of *T* (matmul row order is sequential per tensor;
    the next rows a thread computes are in the next tile).
  - At activation, enqueue all *dense* tensors' segments in layer
    order (attn projections, shared experts, norms are F32 and
    skipped) — these are touched by every token, in a fixed order,
    before any MoE routing happens.
- **Dedup:** the existing hash table already publishes reservations
  (`data == NULL` = in-flight); prefetch jobs check-and-reserve
  under the lock exactly like the miss path, so compute threads and
  prefetch threads never decode the same tile twice. Waiters keep
  the current spin/sleep retry (upgrade to a condition variable
  signalled at install time — `CRITICAL_SECTION` +
  `CONDITION_VARIABLE` on Windows, `pthread_cond` elsewhere — to
  remove the 1 ms polling).
- **Backpressure:** queue depth cap (e.g. 256 jobs); producers drop
  prefetch hints when full (correctness unaffected — misses still
  decode synchronously on demand).

Expected effect: cold-tile decode latency hides behind the current
op's compute; first-token time drops from "sum of all decodes" to
"slowest tile decode + queue drain", i.e. roughly the sequential
read+decode bandwidth of the working set (~2,000 tiles × ~0.5 s /
(20 compute + 4 prefetch threads) ≈ 40–80 s worst case, less with
change 2).

### 2. Faster tile decode

Attack the per-tile cost directly:

- **Avoid `__int128` division in unpack.** The mixed-radix unpack
  divides a ≤64-bit accumulator by each radix (≤ ~2^17). Splitting
  accumulators at 32-bit boundaries (two-level radix grouping with
  32-bit intermediates) replaces software `__int128` div/mod with
  hardware 32-bit div. Must stay bit-identical to the current
  encoder — this is decode-side only, wire format unchanged.
- **Vectorize bounds/dequant:** `q4_to_q8_bounds_one` is per-element
  double arithmetic (floor/ceil/div). Precompute per-block (32
  weights share d4/d8) reciprocal multipliers and use
  multiply-by-reciprocal with identical rounding — or precompute
  the per-(q4,d4,d8) bound table per block (only 16 q4 values ×
  32 lanes). Validate bit-exactly against current output (CRC per
  tile already catches any drift).
- **CRC:** replace byte-wise CRC-32 with a slicing-by-8 table or
  hardware CRC32 (`_mm_crc32_u64` is CRC-32C, not IEEE — do not use;
  slicing-by-8 IEEE is ~4× byte-wise). CRC is verification only;
  alternatively drop per-tile payload CRC in runtime when the
  binding digest + container CRC already passed at load (keep
  container CRC check in the index parse).
- **Blob reads:** one `pread` per blob into a reusable per-thread
  buffer (no `fopen` per tile — open one fd per prefetch thread at
  init, `lseek`+`read` or overlapped reads; threads currently
  `fopen`/`fclose` per decode).

Target: 3–5× per-tile decode speedup → ~0.1–0.4 s/tile.

### 3. Cache policy for MoE churn

- **Pin dense tiles**: tensors touched by every token (attn
  Q/K/V/O, shared experts, output head) should be marked
  non-evictable once decoded. Adds a `pinned` flag set at
  registration time from the tensor name class
  (`attn_*`, `ffn_*_shexp`, `output.weight`, `token_embd` excluded —
  embedding goes through `get_rows`, also engram-backed, keep it
  evictable but it is touched once per token for 1 row).
- **Size by tiers**: raise slot count to 4096 (32 GiB worst case is
  too much with a 97 GB mmap competing for the same 32 GiB RAM —
  instead make slot count env-tunable
  (`KALEIDOSCOPE_ENGRAM_CACHE_MB`, already parsed for sizing intent)
  defaulting to ~8 GiB, and let pinned dense tiles occupy their
  share first.
- **Expert affinity prefetch**: MoE router decisions for layer *L*
  are known only after layer *L* computes; the prefetch scheduler
  can enqueue the selected experts' *next-layer* tiles one layer
  ahead from the router output hook. This is the DeepSeek-Engram-
  style deterministic-addressing prefetch applied to experts.
  (Phase 2; change 1's sequential prefetch covers dense weights,
  which dominate first-token latency.)

## Implementation steps

1. `engram.c`: condition-variable signalling on install/fail;
   convert spin-wait to `cond_wait` with 5 s timeout fallback.
2. `engram.c`: prefetch thread pool + job queue + enqueue-on-acquire
   (next 4 segments) and enqueue-dense-at-activate.
3. `kaleido_accel.c`: 32-bit two-level unpack; reciprocal bounds;
   slicing-by-8 CRC (or drop payload CRC in runtime path).
4. `engram.c`: pinned flag + env-tunable slot count; expert-affinity
   hook (phase 2, optional).
5. Rebuild patched llama-cli; re-run the ub1 64-token test:
   **acceptance = completion hash `7ee39a51…030ef3`** (identical to
   BF16) **and** generation ≥ 0.8 t/s, first-token latency
   ≤ ~60 s cold.
6. Re-run ub128 variant; record prompt/generation rates vs the
   tier-3 Q12H numbers (1.6/1.0 t/s) in `ENGRAM_DESIGN.md`.

## Risks / non-goals

- Prefetch threads must never hold `g_lock` during decode (existing
  reservation protocol already ensures this); all new paths follow
  the same discipline — decode outside lock, install under lock.
- Memory ceiling: cache slots are lazily allocated; worst-case RAM
  = slots × 8 MiB + mmap working set. Keep the env cap and default
  conservative (8 GiB).
- This does not change the wire format, the Q4 file, or the sidecar;
  existing artifacts stay valid. If decode internals change, the
  per-tile payload CRCs in the sidecar remain the ground truth —
  any drift fails loudly at install time.
- Even with all three changes, cold first-token latency is bounded
  below by reading+decoding the touched working set once
  (~thousands of tiles). The tier-3 Q12H path (streaming 12.875 bpw
  blocks at memory bandwidth, no decode) remains the lower-latency
  exact option; the engram runtime's advantage is a single
  31 GB Q4 file + 49 GB sidecar instead of a separate 97 GB file,
  and zero materialization for sparse-access workloads.

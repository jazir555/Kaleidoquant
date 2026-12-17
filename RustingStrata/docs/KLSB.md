# Kaleidoscope KLSB sidecar (lossless Q4)

A Q4_0 GGUF can be paired with a KLSB sidecar (v2 or the current v4 default;
v1 is conversion input only) to get bit-exact BF16 weights and llama.cpp-exact
dot products without changing the primary model file. The Q4_0 file stays the
loaded model; the sidecar is mmap'd read-only.

Full on-disk format, reconstruction math, reference-order dot rules and design
history: [KLSB_FORMAT.md](KLSB_FORMAT.md). Documentation index:
[README.md](README.md).

```
rustingstrata generate --model Qwen4-35B-A3B-Q4_0.gguf \
  --klsb Qwen4-35B-A3B-engram.v2.klsb --prompt "The capital of France is" -n 64 --temp 0
```

`KALEIDOSCOPE_KLSB=<path>` does the same as `--klsb`. Default load-time
validation is O(entries) and metadata/structural only: every sidecar entry must
name a Q4_0 tensor with matching dims, element count, block count and byte
length, with in-bounds, overflow-checked index/record ranges. It does not scan
records or index entries and completes in milliseconds even on the full 73.8 GB
Qwen4 sidecar. Subset sidecars are accepted (unlisted Q4_0 tensors keep their
ordinary kernels), so `klsb_tool build --only` output loads and validates
directly.

Malformed per-block data cannot produce wrong values silently: on CPU every
block actually accessed validates exact v2 index consistency/contiguity, bounds
and record framing (`record_len == 288 + 2 * popcount(bmp)`) and panics with
tensor/block/offset context instead of falling back to zeros; on GPU the exact
block range being uploaded is validated from the bytes already being copied
(dense `attach_klsb`/`klsb_host_side` and expert pool/staging uploads), failing
with context before any kernel can read it. Only genuinely unsupported
shapes/architectures take the scalar fallback. `Klsb::validate_metadata_against`
is the metadata-only helper.

Complete eager validation remains available explicitly: `klsb_tool verify`
streams full Q4/BF16/sidecar verification, `Klsb::validate_deep_against`
streams every `u64` index entry (strict v2 contiguous layout: `idx[0] == 0`,
`idx[b+1] == idx[b] + record_len`, final end `== rec_bytes`) and every record
bitmap, and `KLSB_FULL_VALIDATE=1` selects that eager full scan at load. The
full scan is optional and costs about 106 s cold on the 73.8 GB Qwen4 sidecar
on the development machine; it is not run by default.
`rustingstrata generate` has no `--greedy` flag; `--temp 0` is greedy.

## Semantics

- Every Q4_0 tensor in the sidecar is reconstructed as its exact BF16 values:
  per 256-element record `bmp[32] | lo[256] | pool[u16*]`, per 32-element Q4_0
  group anchor `bf16_ceil((q-8-0.5)*d)`, lex delta, escape bitmap/pool, and a
  per-tensor `u64` block index. Details and formulas: [KLSB_FORMAT.md](KLSB_FORMAT.md).
- Tensor sub-views (row splits such as `attn_qkv_gate` or
  `hc_*_down_inject`, and expert slices) resolve their `elem_base` via
  `Klsb::match_slice`.
- Dot products use the reference order: activations are rounded to BF16 (RNE,
  quiet NaN) before the dot; 32 lane accumulators are summed sequentially over
  ascending 32-element groups with separate round-to-nearest multiply and add
  (no FMA contraction); the final tree is
  `c(k) = (acc[k]+acc[16+k]) + (acc[8+k]+acc[24+k])`,
  `g0..g3 = c[0..4]+c[4..8]`, result `(g0+g2)+(g1+g3)`; tensor `scale` is applied
  once at the end.
- Tensors without a sidecar entry keep the existing kernels (mixed layers work).

## Paths

- CPU (`src/klsb.rs`, `src/model.rs`, `src/cpu_moe.rs`): exact dot for dense
  matvec/matmul and prefill, exact rows for `token_embd` and
  `per_layer_token_embd` (embedding/PLE), exact MoE paths for all CPU expert
  wrappers (`experts`, `expert_rows*`, `DecodeExpertScratch`,
  `MultiExpertScratch`). This overrides the Q8_K/FMA `--fast-cpu` kernels when
  a sidecar entry is present. Fused single/batched row-dot helpers decode each
  row once across tokens without a row-buffer round trip.
- CUDA/HIP/Vulkan (`src/cuda/kernels.cu`, `cuda/mod.rs`, `hip/mod.rs`,
  `vulkan/mod.rs`, `vulkan/shaders/klsb*.comp`, `expert_cache.rs`,
  `gpu_model.rs`, `gpu_model/prefill.rs`):   `klsb_matvec` (dense GEMV/GEMM and
  `act` 0/1/2), `klsb_gemv_rows` (indexed/shortlist rows), `klsb_moe_gemv`
  (compressed expert decode with per-slot sidecar index/record sections in the
  expert pools; on CUDA, decoded BF16 slots are the default and use the
  `klsb_bf16_moe_gemv`/`klsb_bf16_moe_gemv_multi` exact kernels),
  `klsb_gemm_grouped` (exact grouped MoE prefill), `klsb_dequant`. Dense sidecar buffers are uploaded per tensor
  (mapped host fallback if VRAM/margin refuses them); unaligned v4 q0 dense
  uploads carry a block-aligned Q4_0 auxiliary buffer. Sidecar-backed dense
  SwiGLU writes f32 activations instead of quantized ones. `STRATA_MAP_EXPERTS`
  is disabled for KLSB (the Q4/record/index mapping needs a sidecar mapping
  registration API); `--host-share` has a KLSB exact pinned-staging path
  (`STRATA_KLSB_HOST_SHARE` / `STRATA_KLSB_HOST_SHARE_MB`).
- **GPU v4 support (completed)**: CUDA/HIP kernels consume v4 records across
  q0-aware compact records, explicit-bitmap records, raw and compact escape
  pools, and per-tensor `u32`/`u64` index widths in `klsb_unpack`,
  `klsb_matvec`, `klsb_moe_gemv`, `klsb_gemv_rows`, `klsb_dequant`,
  `klsb_gemm_grouped` and the host-share kernel. Vulkan GLSL shaders, shared
  `klsb.glsl`, push constants and committed SPIR-V were updated for the same
  v4 modes and regenerated with the pinned `glslc`. Host-side upload validation
  uses `validated_block_range_with(Some(q4))`, including the q0 sentinel and
  the native index width, before any device copy. CUDA/HIP compile the KLSB
  kernels from `kernels.cu` (`STRATA_HIP` guards); Vulkan uses dedicated GLSL
  compute shaders with `NoContraction` and committed SPIR-V. Vulkan exact
  kernels were validated bit-exactly on NVIDIA Vulkan and, as a second
  implementation, on Mesa lavapipe (llvmpipe CPU, Mesa 26.3.2) with
  `STRATA_VK_ALLOW_CPU=1` and `LP_NATIVE_VECTOR_WIDTH=1024` (subgroup size 32;
  the default 256-bit llvmpipe config reports subgroup size 8 and is rejected
  like any other non-32/64 device; SwiftShader reports subgroup size 4).
  lavapipe validation exposed two driver-sensitive shader issues now fixed:
  `klsb_gemm_grouped` avoids a null `PhysicalStorageBuffer` pointer path when
  `xrow` is absent, and `klsb_dequant` processes 8 rows per 256-thread
  workgroup instead of a 32/64-thread workgroup, which intermittently crashed
  llvmpipe. Current limitations: HIP runtime is unvalidated (no ROCm device on
  the development machine), KLSB host-share is unavailable on Vulkan, and the
  lavapipe ICD is not present on the current machine, so lavapipe was not
  re-run in this validation pass. AMD/Intel hardware driver behavior remains
  untested.
- Non-CUDA/HIP/Vulkan backends fall back to the ordinary Q4_0 kernels and warn
  once when a KLSB sidecar is attached.

## CPU speculation and batched verify

- `Runner::Cpu` now reuses `NgramDrafter` for CPU n-gram speculative decoding
  (`--spec-type`/ngram flags or `--spec-default`) when greedy/free and
  `--parallel <= 1`; MTP/DFlash stay GPU-only. Greedy verification uses the
  normal `Sampler::pick_mut` per row and sampled verification uses
  `accept_mut`; drafts are capped by remaining request tokens and rollback uses
  `StateSnapshot` + `Model::rollback_after_verify` (restore recurrent/PLE,
  truncate attention/QSA to `start_pos`, replay the accepted prefix through
  `step`). Output is token-identical to non-spec greedy decode; drafts are
  reported like GPU drafts in finish/bench/serve.
- When KLSB exact mode is active (a sidecar attached on the CPU exact runner or
  a KLSB-capable GPU backend), `ngram-mod` speculation is enabled by default
  with the parent defaults (`n_match=24`, `n_min=48`, `n_max=64`) so a
  multi-token verify shares CPU expert weight reads across the draft window.
  The default applies only when no `--spec-type` was given and no MTP/DFlash
  or standalone draft model is configured; `--no-spec` (or
  `STRATA_NO_SPEC=1` / `STRATA_SPEC=0`) opts out. Explicit `--spec-type`,
  `--spec-default` and `--spec-ngram-*` flags still override it, and
  MTP/DFlash behavior is unchanged. Greedy and sampled token distributions
  remain exact. The default corresponds to the q12h-derived parent default;
  on a novel prompt it can be slower than `--no-spec` (see the final
  real-model measurements below), so `--no-spec` or prompt-specific tuning is
  recommended when output does not repeat the context.
- `Model::verify_tokens` returns per-token logits and advances state exactly as
  sequential `step`. For `qwen4exp` models with multiple PLE layers the shared
  `ple_hist` ring taps are push-offset based (`id-9/id-6/id-3`), giving exact
  dependency-safe batching windows (`P=2` two-token blocks, `P=3` full chunk,
  `P>=4` singletons): heavy layers inside the span run through
  `hc_layer_batch` with ring taps computed from per-chunk norms + the saved
  initial ring and the final ring rebuilt from the last 9 token-major pushes.
  `sensenova_loop` mHC routers are batched with exact per-token merge order.
- Synthetic-fixture numbers (test profile, 30×32 tokens): 2-PLE verify
  19.75 → 13.54 ms (1.66× → 2.48×, `token_major_layers` 960 → 0,
  `batched_mm_calls` 1080 → 8550); 3-PLE verify ~38.6–49.7 → 10.3–13.2 ms
  (~3.78×, `token_major_layers=0`); mHC verify 21.5 → 4.46 ms (4.83×); CPU
  n-gram speculation 10.6 → 6.83 ms on a repetitive prompt (40/40 drafts
  accepted, 1.55×). For `P=2` inner layers get 2-token reuse (max exact
  window); `P>=4` inner span remains singleton due to ring semantics.

## Canonical validation reference

Parent Kaleidoscope quant / llama.cpp runtime results (not RustingStrata
benchmarks):

- Prompt `"The capital of France is"`, 64 greedy tokens: BF16 reference
  completion hash
  `7ee39a5190278751d34798a89e8d6e21ca7cb97db697da5af76682d0ae030ef3`.
- Reference-order GPU exact path (`-ngl 14`, cache 2 GB, `token_embd`/PLE on
  CPU, zero fallbacks): **276/276 characters identical** to the CPU oracle
  (`klsb_vec6.md`), 64 greedy tokens, 1.5 prompt / 1.5 gen t/s; standalone
  `kl_sb_ref.cu` matched the scalar CPU order bit-exactly on
  `blk.27.hc_ffn_up` (`ne0=256`) and `blk.27.attn_v` (`ne0=2048`).
- The last mismatch was not another op's reduction order: the CPU
  `vec_dot_type` is BF16, so ggml-cpu rounds activations to BF16 (ggml RNE)
  before the dot, while the CUDA kernel read raw F32 activations. Adding
  identical RNE + quiet-NaN rounding (`klsb_round_f32_to_bf16`) made GPU output
  match char-for-char (see parent `ENGRAM_NEXT_STEPS.md`).

`tools/klsb_parity.py` checks RustingStrata against a reference BF16 run or a
recorded SHA-256 (see Tooling below).

## Exact decode performance

The GPU kernels in `cuda/kernels.cu` carry each record's escape count across
its eight Q4 groups. Warp shuffles with offsets 16, 8, 4, 2 and 1 implement
the same reduction tree as the CPU. Single-token aligned rows read the
record index once per block.

CUDA unpacks dense KLSB tensors into unscaled BF16 on the device at upload.
Once conversion completes, it releases the Q4 and record/index buffers for
that tensor. A dedicated kernel still handles activation rounding, separate
multiply/add, the reduction tree and final scaling. If the temporary
allocation fails, the compressed exact path remains active. Set
`STRATA_KLSB_DENSE=0` to keep all dense tensors compressed. CUDA exact expert
slots also decode to BF16 by default (see the GPU exact path section below);
compressed exact slots remain available with `STRATA_KLSB_EXPERT_BF16=0` and as
the fallback for mixed/subset sidecar models.

For CPU expert work, the CLI can cache decoded BF16 matrices. Each decoded
matrix still validates the records, and cached weights are reused across
tokens and prompts in the same process. The CPU cache is separate from the
conversation state cache. The exact BF16 experts are ~6.29 MB each, slightly
larger than the paired Q4+sidecar bytes (~5.95 MB), and a large anonymous
cache competes with the OS page cache that serves the 105 GB Q4+sidecar pair.
An explicit budget is capped by the remaining `--max-ram` or `--ram-margin`
room after model allocations and `--cache-ram`.

- **Default policy**: with no saved routing profile the cache stays off
  (`0` MiB): a cold expert's dot is computed row-wise from the sidecar/Q4
  through the row-rounded exact path, never materializing its full 2 MiB
  BF16 matrix. A one-off expert therefore reads nothing extra into anonymous
  RAM. When a `profile-{arch}-{n_layer}x{n_expert}-{n_tensors}.f32` routing
  profile exists, the default budget is conservative: `min(available RAM / 8,
  1024 MiB)`, further capped by the host RAM room, and `0` when less than
  4 GiB of RAM is available. The profile's hottest nonresident experts are
  preloaded and pinned in descending count order until that budget is full,
  trading bounded startup time for fewer cold reads during generation. This
  default has no effect with `--fixed-experts` (also `STRATA_FIXED_EXPERTS=1`).
- **Explicit flags**: `--klsb-cache-mb MB` or `STRATA_KLSB_CACHE_MB=N` sets
  the CPU weight budget in MiB within the host cap (the flag wins; `0`
  disables the cache even with a profile). A 1-2 GiB explicit budget holds a
  useful hot set without starving the page cache; the earlier largest-fit
  default (~available RAM - 6 GiB, ~3000 experts on a 32 GB machine) was
  mostly counterproductive. Explicit budget with no profile enables lazy
  caching: the first touch of a cold matrix is deferred (bypass/streaming
  path), and a second touch admits it into the cache, so one-off experts do
  not allocate or materialize a full matrix.
- **Pinning and eviction**: profile-hot preloaded entries are pinned and
  skipped by the clock eviction; unpinned reuse entries use second-chance
  (referenced) eviction and heat is bumped on hits. A matrix evicted or too
  large streams through the same row-wise exact path; a matrix that cannot
  fit never fills.
- **Preload control**: `STRATA_KLSB_PRELOAD=0` disables the default profile
  preload (useful for startup-sensitive runs); `STRATA_KLSB_PRELOAD=1` keeps
  the earlier explicit opt-in behavior and also preloads when a budget was
  explicitly set. Preloading requires a profile and a nonzero cache budget.
- When the sidecar file is larger than available RAM, the loader prints a
  warning: page-cache thrash is expected, so keeping the BF16 cache off (or
  small) is usually better.
- **Materialization and statistics**: admitted matrices are decoded directly
  into `u16` BF16 bit patterns via the cached exact reconstruction API; cold
  bypass dots reconstruct only a row tile into thread-local scratch. The
  cache exposes hits, misses, evictions, admissions/deferred/rejected
  admissions, preloaded matrices/bytes, matrix fills/bytes, bypass rows/calls,
  resident/pinned bytes and capacity under `STRATA_KLSB_PROF=1`.

### Runtime defaults and profiling (this machine and general)

- **Prefill chunk**: KLSB exact runs default to `--chunk 64` when the flag is
  absent (calibrated chunk used only when 64 or smaller); an explicit
  `--chunk N` or `dynamic` always wins. On the 12 GB card the old 4096-token
  prefill scratch was 1347 MB and left 760 expert slots; `--chunk 64` leaves
  room for 960 slots (hit rate 54.2% -> 64.8%, about +5-11% decode) while
  producing the same full prompt result.
- **Threads and affinity**: memory-bound CPU exact/GPU expert work defaults to
  physical cores, and on hybrid Windows CPUs topology detection selects the
  performance cores (`8` on the i7-12700KF instead of `12` including the 4
  E-cores). The dedicated Windows Rayon expert pool pins its workers to those
  P-cores and raises them to above-normal priority when the requested thread
  count fits the P-cores; `--threads 8` pins the count explicitly and a count
  above the P-cores is left unpinned instead of being shrunk. Non-hybrid
  Windows uses affinity only with `--pin`; `--pin` remains opt-in on Linux
  (reserving the first core for the GPU driver thread) and macOS keeps its
  existing behavior. Other CPU reference runs keep logical cores.
- **Speculation**: see the CPU speculation section above; exact KLSB enables
  `ngram-mod` by default, `--no-spec` (or `STRATA_NO_SPEC=1`) disables it,
  and MTP/DFlash behavior is unchanged.
- **Profiling**: with `STRATA_KLSB_PROF=1`, `generate`/`bench`/`serve` runner
  finish prints the `klsb_prof` dump (the existing `dense_mv`, `dense_mm`,
  `moe`, and `reconstruct` counters plus `fill` calls/elems/time, dot time,
  reconstruct time, sidecar/cache-budget sizes, CPU busy/wait split, and the
  CPU expert cache's `cache_hits`/`cache_misses`/`cache_evictions`/`preloads`/
  `matrix_fills`/`bypass`/resident/pinned stats) and a `KLSB CPU exact
  profile` line with the CPU exact share, alongside the existing
  `klsb_gpu_prof` output on GPU runs. Worker busy/wait is included in the
  `cpu wall_ms/busy_ms/wait_ms` fields.

## Latest exact-path optimizations and knobs

Status snapshot for the CPU/GPU exact-path work in the working tree. Earlier
test numbers in the notes below are implementation-pass records; final
merged-tree verification on the same RTX 4070 SUPER observed `cargo test --lib
klsb` **55 passed / 3 ignored**, `cpu_moe` **19 passed / 2 ignored**,
`expert_cache` **15**, `--test backend` **20 passed / 1 ignored** (CUDA +
Vulkan including `spirv_is_fresh`), `weights` **17**, and a clean
`cargo check --lib --bin rustingstrata`. The final measurements are in the next
section.

### CPU exact path (Wave 2a + CPU fallback)

- **Profile-aware BF16 cache by default**: with a saved routing profile the
  default exact CPU BF16 cache budget is `min(available RAM / 8, 1024 MiB)`
  (0 when less than 4 GiB is available), capped by the `--max-ram` /
  `--ram-margin` room after model allocations and `--cache-ram`. Without a
  profile the default is off; `--fixed-experts` / `STRATA_FIXED_EXPERTS`
  disables the profile-aware default. `STRATA_KLSB_PRELOAD=0` opts out of the
  automatic profile preload (startup-sensitive runs); `=1` keeps explicit
  preload behavior and also preloads when a budget was explicitly set.
- **Cache budget knobs / bypass**: `--klsb-cache-mb MB` (flag wins) or
  `STRATA_KLSB_CACHE_MB=N` overrides the budget; `0` disables the cache
  (bypass) even with a profile. Explicit budgets admit lazily: first touch of a
  cold matrix is deferred to the row-wise/bypass exact path and a second touch
  admits it. Bypass dots reconstruct only a row tile into thread-local scratch;
  admitted matrices decode directly to `u16` BF16 bits (`Matrix::new_pinned`
  entries are pinned and skipped by eviction; reuse entries use second-chance
  eviction). A matrix that cannot fit never fills.
- **Sidecar record/index prefetch**: missed experts queue record/index byte
  ranges (`KlsbSlice::expert_sidecar_ranges`, including framing neighbours)
  through `weights::will_need`; on Windows `PrefetchVirtualMemory` runs on a
  shared background `weights::Prefetch` thread instead of stalling an expert
  worker, avoiding the measured 25-30% MTP 2/3 regression. Cached BF16
  matrices skip the Q4 range.
- **Windows P-core worker affinity / priority**: hybrid topology detection
  selects P-cores (8 on the i7-12700KF instead of 12 physical including
  E-cores); the dedicated Windows Rayon expert pool pins workers to P-cores
  and raises them to above-normal priority when the requested count fits the
  P-cores. `--threads 8` sets the count explicitly; a count above the P-cores
  is left unpinned rather than shrunk. Non-hybrid Windows uses affinity only
  with `--pin`.
- **Profiler cache stats**: `STRATA_KLSB_PROF=1` prints cache hits/misses/
  evictions, admissions deferred/rejected, preloads/MiB, matrix fills/MiB,
  bypass rows/calls, resident/pinned MiB and capacity in `klsb_prof`
  (`KlsbCacheStats`; `src/model.rs`, `src/klsb/experts.rs`).
- **Fused/dispatch work**: single on-pool work-claim gate/up/down dispatch
  with inline SwiGLU, multi-token row reuse, direct cached `u16` reconstruct,
  and deferred/bypass admission are wired; `--no-fused` forces the two-pass
  path.
- **Wave 2c q12h CPU hot-loop parity**: v4 decode patches escapes with a
  branchless one-hot `vpblendvb` against broadcast absolute pool entries
  (16-bit lanes), prefetches 32 blocks ahead across Q4/record/index streams,
  uses a row/block-level plain `mul_ps`/`add_ps` fast path when values are
  ordinary (subnormal/tiny/zero-scale/NaN cases keep the exact safe
  accumulator), and adds a runtime-gated AVX-512 v4 dot (same per-lane order
  as AVX2; AVX-512 NaN-payload caveat applies). Earlier CPU-follow-up record:
  `klsb` **60 pass / 3 ignored**; final merged tree observed **55 pass / 3
  ignored** (and `cpu_moe` 19/2 ignored, `expert_cache` 15, `weights` 17).
- **GPU-ready v4 host helpers**: `validated_block_range*`
  (`validated_block_range_q4` for q0-mode records), span/record geometry
  helpers, and rebased `u32`/`u64` index emission prepare v2/v4 ranges for
  upload with context-rich validation before any device copy. GPU uploads use
  `validated_block_range_with(Some(q4))` with the q0 sentinel and native index
  width; CUDA/HIP/Vulkan kernels now consume these v4 paths (see below).
- **Optional exact compact pool (`--compact-pool`, v4 flag bit1)**: compresses
  the v4 escape pool losslessly; default v4 stays raw. On the measured real
  slice: pool **-24.0%** (47,634 -> 36,190 B), q0 record stream **-7.4%**
  (154,907 -> 143,463 B), sidecar **145,768 B** vs raw v4 **157,216 B** vs v2
  **181,832 B** (-7.3% vs raw v4, -19.8% vs v2); tool/Python/C byte parity and
  `verify` reported 0 mismatches.

### GPU exact path (Wave 2b follow-up, CUDA/HIP/Vulkan)

- **Decoded BF16 CUDA expert slots by default**: on CUDA with the exact
  grouped path available, expert slots are decoded into BF16 regions (no
  per-slot sidecar record/index sections), enabling the BF16 exact kernels.
  `STRATA_KLSB_EXPERT_BF16=0` opts out and keeps compressed exact slots. Mixed
  or subset sidecar models keep compressed slots. Dense KLSB tensors also
  decode to BF16 by default (`STRATA_KLSB_DENSE=0` keeps them compressed).
- **Dense BF16 kernels**: `klsb_bf16` pre-rounds `x` to BF16 once per
  block/chunk in shared memory and reuses it across rows, with two rows per
  warp (`KLSB_BF16_RPW=2`), separate `__fadd_rn`/`__fmul_rn` and the exact
  reduction tree; `del`/`act` 0/1/2 match the exact modes. `klsb_bf16_pair`
  serves exact paired gate/up `gemvq2` and fused `gemvq2_silu`.
- **Verify reuse and fusions**: multi-position verify uses
  `klsb_bf16_moe_gemv_multi` so positions hitting the same decoded slot share
  one weight read (output/order/reduction identical to the per-position
  kernel); `swiglu2` fuses shared + routed SwiGLU in one launch (bit-identical
  to two `swiglu` calls); `klsb_bf16_down_combine` fuses exact BF16 down GEMV
  and weighted combine (fallback runs the two exact launches with identical
  bits).
- **Prefill upload-validation cache**: `KlsbUploadCache` caches per-expert/
  range sidecar validation and its rebased index (bounded LRU,
  `STRATA_KLSB_UPLOAD_CACHE_MB`, default 64 MiB), reused by prefill staging
  and slot uploads; `upload_klsb_expert_at` records sidecar upload bytes in
  `klsb_gpu_prof`.
- **CPU-exact prefill miss split**: for sidecar models on the exact grouped
  GPU path, misses are split by default between GPU staging and the CPU exact
  worker (adaptive `cpu_frac`, seeded by `STRATA_KLSB_PREFILL_CPU_FRAC`,
  default 0.5 for KLSB) so not every missed expert's Q4/record/index stream
  is staged over PCIe; experts already decoded in the KLSB CPU cache route to
  the CPU first. `STRATA_KLSB_PREFILL_CPU=0` disables the split. Mixed/subset
  sidecar layers stay on the CPU exact fallback.
- **Long-prompt chunk adaptation**: exact KLSB runs keep the default prefill
  chunk of 64 (`--chunk N`/`dynamic` still wins). For long exact sidecar
  prompts (`nchunks > 1`), hot-expert placement adapts between chunks by
  default via `STRATA_PF_ADAPT` (every chunk for up to 4 chunks, otherwise
  every 4), because re-staging the sidecar stream every chunk dominates;
  `STRATA_PF_ADAPT=N` overrides it and `0` disables.
- **KLSB host-share pinned staging**: `--host-share` / `STRATA_KLSB_HOST_SHARE`
  (threshold override; 0 disables the KLSB share) with `--arena`/anonymous
  model spans copies host-shared layers' sidecar record and index slices into
  a bounded pinned staging buffer (`STRATA_KLSB_HOST_SHARE_MB`, default
  512 MiB), registers it with the device, and runs the exact
  `klsb_moe_gemv_host` kernel over Q4 + pinned sidecar streams in place over
  PCIe. Layers whose sidecar is not staged or whose budget is exhausted stay
  on the CPU exact worker. Supports v2 and v4 (q0/bitmap/raw+compact pool with
  `u32`/`u64` index) on CUDA/HIP; unavailable on Vulkan.
- **Adaptive cache thresholds / prefetch**: swap promotion uses
  `swap_wins(hot, cold, ratio, bias)` with `STRATA_ADAPT_RATIO` (default 1.2)
  and `STRATA_ADAPT_BIAS` (default 1.0); `STRATA_ADAPT_PREFETCH=0` disables
  the swapped-in slot L2 prefetch (on by default where supported). Related
  knobs: `STRATA_ADAPT_EVERY` (default 8; serve 16), `STRATA_ADAPT_SWAPS`
  (default 64; serve 16).
- **Slot accounting log**: load/prefill/VRAM logs report resident experts and
  slot bytes/MiB (`GPU memory: ... plus N of M experts on the GPU in X MB`),
  `expert traffic: ... N slots at X MB/slot` at detail level, and prefill
  buffer resizes report `expert slots N -> M` and free VRAM; `vram` resizes
  report `expert cache A -> B MB (N of M slots)`.
- **Why `STRATA_MAP_EXPERTS` is disabled for KLSB**: KLSB experts cannot be
  read in place through the raw Q4 file mapping because exact reconstruction
  needs the sidecar record/index streams, which are a separate mmap not
  exposed as registerable ranges by `klsb.rs`. Supporting mapped experts
  needs a sidecar-mapping registration API; until then KLSB logs that
  `STRATA_MAP_EXPERTS` is ignored and uses device pools (or host-share
  staging).
- **GPU v4 (completed)**: CUDA/HIP/Vulkan kernels now consume v4 q0/bitmap
  records, raw and compact pools, and mixed `u32`/`u64` index widths across
  unpack/matvec/MoE/gemv_rows/dequant/grouped prefill/host-share; Vulkan GLSL,
  push constants and committed SPIR-V were regenerated with the pinned
  `glslc`. Upload validation uses `validated_block_range_with(Some(q4))` with
  sentinel index/native index widths, and dense unaligned Q4 tensors carry a
  block-aligned aux buffer. Limitations: HIP runtime is unvalidated (no ROCm
  device), Vulkan host-share is unavailable, and the lavapipe ICD is not
  present on the current machine.

### KLSB v4 summary

- **Layout**: v4 uses q==0-aware compact records by default (Q4 `q==0` is the
  base escape set derived from the paired Q4_0 GGUF; the 32-byte bitmap and
  duplicated `lo` bytes are removed; sparse exception table + compact `lo` +
  absolute `u16` pool). Explicit-bitmap compact records support sidecar-only
  conversion (`--compact-pool` optionally compresses the v4 escape pool; flag
  bit1).
- **Index**: per-tensor mixed width — `u32` offsets when the tensor's record
  stream fits in 4 GiB, `u64` fallback (e.g. `per_layer_token_embd.weight`).
- **Tooling**: `klsb_tool build` defaults to v4 (`--v2` writes v2);
  `klsb_tool convert` defaults to v4 explicit-bitmap compact records (`--v2`
  keeps v1->v2); `verify`/`info` accept v2 and v4 (including bitmap mode and
  compact pool).
- **Measured real slice**: v4 record size is 12.7% smaller and GPU slot size
  13.5% smaller on the measured slice than v2. Optional exact `--compact-pool`
  cuts the pool 24.0% and q0 records 7.4%, giving a 145,768 B sidecar vs
  157,216 B raw v4 and 181,832 B v2. CPU hot paths read v2 and v4
  bit-identically; GPU v4 support is completed across CUDA/HIP/Vulkan (see
  above).
- **Status**: v4 core, the Wave 2c CPU follow-up (q12h hot-loop parity,
  GPU-ready host helpers, exact compact pool) and Wave 2c-GPU-v4
  (CUDA/HIP/Vulkan v4 kernels, Vulkan SPIR-V regenerated) are implemented.
  Final post-change real-model measurements are recorded above and in
  [BENCHMARKS.md](BENCHMARKS.md); paired compact-pool decode A/B and
  PLE-offload/tree-v4 benchmarks were not separately measured. Format details:
  [KLSB_FORMAT.md](KLSB_FORMAT.md).

### Comparing with Unsloth

Run from the RustingStrata directory after a native release build. Pass the
first shard of the reference GGUF. The benchmark starts with empty routing
profiles, then reruns each model with its learned profile. These are fresh
processes, so the in-memory caches start empty on each invocation. The
operating system can retain file pages between runs. Wall time includes
model load and any first-run CUDA compilation.

```
python tools/klsb_speed.py --q4 ../Qwen4-35B-A3B-Q4_0.gguf \
  --klsb ../Qwen4-35B-A3B-engram.v2.klsb \
  --reference "../Unsloth reference quant/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
```

Use `--before-bin PATH` to include an earlier RustingStrata build and
`--profiles DIR` to seed every run from a snapshot of `profile-*.f32`.
Compare the actual generated token counts as well as tokens/s. The
reference quant is lossy and can produce different continuations. A change
in available VRAM can also change the CPU/GPU expert split and hence
the order in which their contributions are added.

## Final real-model measurements (2026-12-17)

Machine: RTX 4070 SUPER 12 GB, i7-12700KF, 32 GB RAM. Build: native release,
`RUSTFLAGS="-C target-cpu=native"`. Files: `Qwen4-35B-A3B-Q4_0.gguf` (31.3 GB)
+ `Qwen4-35B-A3B-engram.v2.klsb` (73.8 GB). Decoding was greedy (`--temp 0`);
timings are from these recorded runs. Unless noted, each row is one run
under the stated conditions; page-cache and thermal variance was not swept.

| run | prompt | gen |
|---|---:|---:|
| GPU exact KLSB, `--gpu --klsb --prompt "The capital of France is" -n 64 --temp 0 --no-spec` | 5 tok, 2.64 tok/s | 64 tok, **3.38 tok/s** |
| GPU exact KLSB, same prompt, default auto `ngram-mod` speculation (no `--no-spec`) | 8.39 tok/s | 64 tok, **2.90 tok/s** |
| GPU lossy Q4 baseline (no `--klsb`), greedy 64 | 24.53 tok/s | 64 tok, **34.05 tok/s** |
| CPU exact KLSB, no `--gpu`, `--no-spec`, `-n 16` | 5 tok, 0.53 tok/s | **1.07 tok/s** |
| Long prompt GPU exact KLSB, `--no-spec`, 32-token sky prompt, `-n 4` | 32 tok, **1.75 tok/s** | 2.94 tok/s |
| GPU TreeGraft n-gram, `--spec-tree -n 8 --temp 0` (same model/device) | 2.90 tok/s | 8 tok, **3.57 tok/s** |

### GPU exact KLSB (`--no-spec`)

- **3.38 tok/s** generate for 64 tokens; prompt 5 tokens at 2.64 tok/s.
- 880 experts resident in 5280 MB (decoded BF16 slots, ~6 MiB/slot); expert hit
  rate 59.2% (9008 misses), 75 swaps; CPU experts accounted for 83.0% of
  generate time.
- Output begins: `" Paris. The capital of France is not London. Therefore, the
  capital of France is not London. This argument is an example of which type of
  reasoning?..."`

### Default auto n-gram speculation

- Same command without `--no-spec`: prompt 8.39 tok/s, generate **2.90 tok/s**,
  slower than `--no-spec` (3.38 tok/s) on this novel prompt. 720 experts in
  4320 MB; hit rate 56.9% (9512 misses), 80 swaps; expert CPU time 84.2% of
  generate time. The automatic default corresponds to the q12h-derived parent
  default; use `--no-spec` or tune `--spec-ngram-mod-*` for novel prompts.
- CPU exact profile from that run: wall 22680.6 ms, busy 19097.7 ms, wait
  3582.9 ms, CPU exact share 81.0% from timers; cache budget 1024 MiB, hits
  3216 / misses 40479 / preloads 510 / evictions 3588 / deferred 30744 /
  rejected 6145; fill 4100 matrices (4.10 GB); dot 18380.9 ms; reconstruct
  77899.4 ms (multi-position/repeated); fill 5275.8 ms. Sidecar upload
  6.504 GB.
- The speculative output matched the `--no-spec` output through character 123,
  then diverged at a near tie from batched verification (the documented
  near-tie caveat; not a KLSB reconstruction error).

### GPU lossy Q4 baseline and gap

- Lossy Q4 (no `--klsb`) greedy 64: prompt 24.53 tok/s, generate **34.05 tok/s**,
  hit rate 96.9% (691 misses), CPU experts 51.4% of time. An earlier run
  measured 27.35 tok/s; the difference is attributed to run variance / warm
  cache (not a code comparison).
- Exact-vs-lossy gap is now about **10x** (34.05 vs 3.38 tok/s), down from
  **13.3x** at the earlier baseline (27.35 vs 2.05 tok/s). The CPU exact
  fallback still dominates exact generation (~83-84% of time); lookups and
  misses are driven by the sidecar plus the 32 GB RAM / 73.8 GB sidecar
  working set.

### CPU exact KLSB (`--no-gpu --no-spec`)

- `-n 16`: prompt 5 tokens at 0.53 tok/s, generate **1.07 tok/s**. This is a
  cold-ish short sample similar to the earlier 1.10 tok/s and is not
  representative of a long large run.

### Long-prompt GPU exact KLSB

- `--no-spec`, 32-token sky prompt, `-n 4`: prompt **1.75 tok/s** (was 1.37
  tok/s at baseline, about +28%), generate 2.94 tok/s.
- Sidecar upload 10.58 GB (was 16.38 GB). `prefill_klsb_gpu_layers=40`,
  `gpu_experts=2825`, `gpu_missed=832`, `cpu_layers=40`, `cpu_experts=1463`:
  the miss split, cached experts and smaller chunk reduced uploads.

### GPU TreeGraft n-gram

- `--spec-tree -n 8 --temp 0`: prompt 2.90 tok/s, generate **3.57 tok/s**;
  capacity 33 rows; output `" Paris. The capital of France is not"` matches the
  greedy prefix. Native/per-path fallback was logged. Real-model SoloSpec draft
  lane, PLE-offload and tree-v4 benchmarks were not measured.

### Final integration smoke fixes

- GPU decoded BF16 slots initially crashed the real model with a CUDA illegal
  address: `moe_down_combine_klsb_mode` was called with the original `Q4_0`
  `Mat.ty` even when slots decoded to BF16, launching compressed
  `klsb_moe_gemv` with `rec/index=0`. Fixed by passing `GgmlType::BF16` when
  `dec_d`; also added a stream sync after decoded expert `klsb_unpack_into`
  before transient buffers drop.
- `klsb_bf16_moe_gemv_multi` chunk scan `if (m == 0) break;` changed to
  `continue;` so expert positions beyond the first chunk are not skipped.
- The NVRTC truncated KLSB test failed on `INFINITY` in the new
  `solospec_lt_none_qcf` kernel (macro defined outside the truncated section);
  replaced with `__int_as_float(0x7f800000)`.

## Earlier RustingStrata real-model measurements

These are historical **pre-change** measurements from before the Wave
2a/2b/2c, v4 and Wave 3a-gpu work; see the final measurements above for the
current binary.

Machine: i7-12700KF (20 threads), 32 GB RAM, RTX 4070 SUPER 12 GB, release
binary built with `RUSTFLAGS="-C target-cpu=native"` (a generic release build
warns that CPU work is ~10x slower). Model files:
`Qwen4-35B-A3B-Q4_0.gguf` (31.3 GB) + `Qwen4-35B-A3B-engram.v2.klsb`
(73.8 GB). Commands used `tools/timed_run.py 900 --max-io-gb 400 -- ...`
and `--temp 0` (greedy).

| run (`generate --prompt "The capital of France is" -n 64 --temp 0`) | prompt | gen |
|---|---:|---:|
| GPU exact KLSB (`--gpu --klsb ...`) | 5 tok 1.11 tok/s | 64 tok **2.05 tok/s** |
| CPU exact KLSB (no `--gpu`) | 5 tok 0.45 tok/s | 64 tok **1.10 tok/s** |
| GPU lossy Q4 baseline (no `--klsb`) | 5 tok 48.44 tok/s | 64 tok 27.35 tok/s |

- GPU exact profiling: 760 of 10240 experts resident on GPU in 4409 MB
  (5.9 GB weights/state); expert hit rate 54.2% (10106 misses, 10 swaps);
  experts on CPU account for 69.7% of gen time; `sidecar_upload_bytes=6.38 GB`,
  `mapped_host_fallback_bytes=0`, `exact_launches=1390`,
  `exact_elems=19.8 G`. Lossy baseline caches 4560 experts (90.7% hit rate) —
  the per-slot sidecar record/index sections (~3x slot bytes) are the main
  speed limiter vs lossy Q4.
- Long-prompt GPU prefill check (32-token prompt, `-n 4 --temp 0 --gpu`):
  prompt 32 tok 1.37 tok/s, gen 1.56 tok/s;
  `prefill_klsb_gpu_layers=40 prefill_klsb_gpu_experts=2830
  prefill_klsb_gpu_missed=2386 prefill_klsb_cpu_layers=0`, sidecar upload
  16.38 GB, no mapped-host fallback — real-model GPU exact grouped prefill and
  CPU-exact misses both exercised.
- Correctness: GPU and CPU greedy runs are deterministic individually and
  identical for the first 8 tokens; at `-n 64` they diverge after ~10 tokens
  (`Lyon` vs `London`) from pre-existing CPU-vs-CUDA non-Q4 op reduction-order
  differences (the same caveat as other quant types; not a KLSB weight error —
  KLSB reconstruction and reference-order dot are bit-exact in tests and
  validated against the parent oracle). A RustingStrata BF16 reference run was
  not measured (111 GB file, disk I/O bound); the parent llama.cpp KLSB
  reference measured ~1.5 tok/s gen on the same class of hardware.

## Tests

```
cargo test --lib klsb                 # format, decode, exact dot, CPU/GPU exact kernels
cargo test --lib cpu_moe::tests       # CPU MoE wrappers incl. KLSB mixed path
cargo test --lib expert_cache
cargo test --lib gpu_model::prefill::tests
cargo test --lib gpu_model::host_share::tests
cargo test --test backend
```

Earlier implementation-pass results (RTX 4070 SUPER): Wave 2b/CPU `klsb` 46
passed / 3 ignored, `expert_cache` 13, `prefill` 13, `backend` 17 passed / 1
ignored, `gpu_model` 23, `host_share` 3; Wave 2c follow-up `klsb` 60 passed / 3
ignored; tool/Python/C byte parity and `verify` reported 0 mismatches for
v4/compact-pool; Wave 2c-GPU-v4 `backend` 20 passed / 1 ignored, `klsb` 54
passed / 3 ignored, `expert_cache` 14, `prefill` 14.

Final merged-tree verification observed: `cargo test --lib klsb` **55 passed /
3 ignored**, `cpu_moe` **19 passed / 2 ignored**, `expert_cache` **15**,
`--test backend` **20 passed / 1 ignored** (CUDA + Vulkan including
`spirv_is_fresh`), `tree_runtime` 6, `solospec_runtime` 11, `spec_tree` 25,
`solospec` 9, tests/solospec 21, bin `tree` 9, bin `spec` 28 passed / 1
ignored, `weights` 17, and `cargo check --lib --bin rustingstrata` clean.
Limitations remain: HIP runtime unvalidated (no ROCm device), Vulkan
host-share unavailable, and lavapipe ICD not present on the current machine.
The full model test run may be added separately; the pre-existing full bin
suite has an unrelated environment-specific
`answers_become_the_arguments_of_the_command` failure because `C:\no\such`
exists on this machine (filtered suites above pass).

Vulkan exact-path checks:

```
cargo test --test backend spirv_is_fresh
cargo test --test backend shared_memory_matches_the_committed_spirv
cargo test --test backend vulkan_klsb -- --test-threads=1
cargo test --lib vulkan::spv_smem
```

To run the Vulkan KLSB tests on the CPU lavapipe ICD (without changing the
NVIDIA default), point the Vulkan loader at the MSYS2 lavapipe JSON and set the
software-driver hooks:

```
VK_DRIVER_FILES=C:/msys64/ucrt64/share/vulkan/icd.d/lvp_icd.x86_64.json \
VK_LOADER_DRIVERS_SELECT=lvp_icd.x86_64.json \
STRATA_VK_ALLOW_CPU=1 LP_NATIVE_VECTOR_WIDTH=1024 \
cargo test --test backend vulkan_klsb -- --nocapture --test-threads=1
```

(`STRATA_VK_ALLOW_CPU=1` also bypasses CUDA UUID device pairing so device 0 is
the software device, and treats the CPU device's unified memory like an iGPU
heap. C:/msys64/ucrt64/bin must be on PATH for lavapipe's DLLs; keep the pinned
`glslc` first on PATH when also running `spirv_is_fresh`.) In the earlier
lavapipe validation all three Vulkan KLSB tests passed bit-identically on
NVIDIA and lavapipe, including repeated runs (10/10 each); the lavapipe ICD is
not present on the current machine, so the Wave 2c-GPU-v4 pass validated
Vulkan on NVIDIA only. `spirv_is_fresh` is included in the reported `backend`
20 passed / 1 ignored result.

Avoid unfiltered `cargo test --lib`: pre-existing CUDA/NVRTC/GPU tests are slow
(a full NVRTC source compile test can take minutes).

The real-sidecar test (`KLSB_PATH=...`) calls default `validate_against` and
asserts it completes quickly (milliseconds, no deep scan); set
`KLSB_FULL_VALIDATE=1` to opt into the complete deep validation there (and for
load-time eager full validation generally).

AVX-512 runtime coverage: the AVX-512 kernels (fused single-token sidecar dot,
plain/flags single- and two-token row dots, safe accumulate, and batched/
indexed/stride matvec/matmul dispatch) are exercised on non-AVX-512 hosts
under Intel SDE 10.13.1 (Windows kit `sde.exe`, no install needed):

```
KLSB_REQUIRE_AVX512=1 sde.exe -spr -- <test-exe> klsb::tests:: --test-threads=1
```

(`<test-exe>` is the `cargo test --lib klsb --no-run` binary; the test prints
`KLSB AVX-512 runtime path active` and checks AVX-512 results bit-identically
against AVX2/scalar, with the existing NaN-payload caveat. `-spr` emulates an
AVX-512-capable CPU; the requirement env makes the test fail rather than skip
if feature detection is false.)

## Costs / limits

- Validation: default load is O(entries) metadata only (milliseconds on the
  73.8 GB Qwen4 sidecar). CPU block checks and GPU upload-range validation are
  lazy and piggyback on bytes already read/copied; eager full scan is explicit
  (`KLSB_FULL_VALIDATE=1` or `validate_deep_against`, ~106 s cold on 73.8 GB),
  and `klsb_tool verify` remains the full streaming verifier.
- Expert sidecar pool per slot adds the record slice (~2.3x record bytes) plus
  8 B per 256 elements of index, so fewer experts fit in VRAM.
- Expert matrices need a positive multiple of 256 elements.
- Exact CPU path: on x86_64 it uses AVX2 fast paths (split anchor LUT,
  branchless one-hot `vpblendvb` escape patch, fused decode-and-dot, batched
  multi-token fused helpers, plain fast path with subnormal-safe fallback,
  BF16 activation rounding, 32-block prefetch over Q4/record/index) with scalar
  fallbacks, and a runtime-gated AVX-512 path including the v4 dot
  (AVX2/AVX-512 bit-parity exercised under Intel SDE on this non-AVX-512
  host; existing NaN-payload caveat applies). Other targets use scalar. See
  the final real-model measurements above; parent C/llama.cpp measurements are
  attributed in [KLSB_FORMAT.md](KLSB_FORMAT.md) §6.
- KLSB routed-expert prefill runs on GPU with the exact grouped kernel when
  `supports_klsb_grouped()` holds (CUDA/HIP/Vulkan); mixed sidecar layers,
  grouped backends not supporting it, or low-VRAM cases fall back to the CPU
  exact path. Early GPU staging of sidecar sections is enabled where the
  backend overlaps copies.
- Vulkan SPIR-V: all 95 committed `.spv` files (the 90 pre-existing plus the 5
  KLSB kernels) are byte-for-byte reproducible with the pinned upstream
  toolchain: shaderc v2026.4 with its pinned glslang 16.6.0
  (`e1b562a8bed273a02f30b59b66a5d499793cede5`), spirv-tools v2026.4
  (`ef96ed763b43b59b33b31b362f09a02b729fa1c9`) and spirv-headers
  `04fd3caa1e8267e4d95c806cad901181728e1006`, as shipped in Vulkan SDK
  1.4.363.0 `glslc` (verified by building tag v2026.4 with MSVC; the 90
  pre-existing SPVs matched unchanged and the 5 new KLSB SPVs were regenerated
  with it). Put that `glslc` on PATH (or set `STRATA_GLSC`) and run
  `sh tools/gen_spirv.sh`; `cargo test --test backend spirv_is_fresh` rewrites
  all outputs to a temp directory and compares them. `tools/gen_spirv.sh` compiles with
  `--target-env=vulkan1.3 -O` (and `-DNO_FP64` for the 11 `_nofp64` variants),
  warns if `glslc --version` is not 2026.4, and honors
  `STRATA_GLSC=/path/to/glslc`. The `glslc` on PATH must be that toolchain:
  MSYS2/distro packages pair shaderc with other glslang/spirv-tools revisions
  and emit byte-different SPIR-V (MSYS2 shaderc 2026.5/glslang 16.7 also
  switches to `VulkanMemoryModel`). `tests/backend.rs::spirv_is_fresh` runs the
  script via `sh` and compares all bytes; all 95 outputs pass
  `spirv-val --target-env vulkan1.3`.
- Sidecar format is v2 or v4 at runtime (`Klsb::open` accepts both and rejects
  other versions). `klsb_tool build` and `convert` default to v4; pass `--v2`
  for the legacy v2 layout. The parent `kaleido_accel.c` currently contains
  experimental v3 magnitude/bits-space delta code; its artifacts are not
  accepted by RustingStrata. Convert v1 sidecars with `klsb_tool convert`.
  GPU kernels support v2 and v4 layouts on CUDA/HIP/Vulkan; HIP runtime is
  unvalidated (no ROCm device on the development machine), Vulkan host-share
  is unavailable, and the lavapipe ICD is not present on the current machine.
- Alternate forward engines that upload `GpuTensor` outside `GpuModel`
  (DeepSeek/Inkling/Vision helpers) do not attach dense sidecars.

## Tooling (`klsb_tool`)

`src/bin/klsb_tool.rs` is a standalone streaming tool for building and checking
sidecars without Python (`cargo build --release --bin klsb_tool`):

```
klsb_tool build   --q4 <q4.gguf> --bf16 <bf16.gguf> --out <path.klsb> [--only <name>[,<name>...]]... [--v2] [--compact-pool]
klsb_tool verify  --q4 <q4.gguf> --bf16 <bf16.gguf> --klsb <sidecar.klsb> [--only <name>[,<name>...]]...
klsb_tool convert --in <v1.klsb> --out <v4.klsb> [--only <name>[,<name>...]]... [--v2] [--compact-pool]
klsb_tool info    --klsb <path.klsb>
```

- `build` defaults to v4 q==0-aware compact records (Q4_0 tensors in GGUF file
  order, 256-element records, per-tensor `u32`/`u64` index, zlib CRC-32 over
  the raw BF16 tensor bytes); `--v2` writes v2 bit-for-bit (u64 relative idx)
  and `--compact-pool` compresses v4 escape pools. `--only` builds a partial
  sidecar for spot checks.
- `verify` streams Q4 + sidecar, reconstructs exact BF16 bits, compares against
  the BF16 GGUF, validates idx monotonicity/bounds/record framing and CRC;
  accepts v2 and v4 (including bitmap mode and compact pool).
- `convert` defaults to v4 explicit-bitmap compact records (u32 index when the
  tensor record stream fits in 4 GiB) without recomputing windows; `--v2`
  keeps the historical v1->v2 rewrite. Input must be v1.
- `info` prints version, entries, dims, offsets, record/index byte counts and
  totals for v1, v2 or v4 sidecars.
- No full tensor is loaded: work is done in bounded 256-block chunks and the
  per-tensor index is staged in a temporary file while records are written.

Tooling validation from the port: `klsb_tool build --only` records/idx matched
the real parent v2 sidecar bit-for-bit on `blk.27.hc_ffn_up.weight`,
`blk.27.attn_k.weight` and `blk.27.attn_v.weight`; `verify` on 4,194,304
elements reported 0 mismatches; `convert` of a v1 subset to v2 was
bit-identical to the reference conversion; full header: 557 entries,
55,495,294,976 elements, rec 72,050,896,014 B, idx 1,734,227,968 B.

### Timed wrapper

`tools/timed_run.py` adds a hard timeout (exit 124) and optional Windows I/O
budgets (`--max-io-gb`, `--max-write-gb`, exit 125), killing the whole process
tree on expiry:

```
python tools/timed_run.py 7200 --max-io-gb 250 -- target/release/klsb_tool build --q4 Q4.gguf --bf16 BF16.gguf --out model.v2.klsb
python tools/timed_run.py 7200 --max-io-gb 250 -- target/release/klsb_tool verify --q4 Q4.gguf --bf16 BF16.gguf --klsb model.v2.klsb
python tools/timed_run.py 1800 --max-io-gb 120 -- target/release/rustingstrata generate --model Q4.gguf --klsb model.v2.klsb --prompt "The capital of France is" -n 64 --temp 0
```

### Parity / hash checker

`tools/klsb_parity.py` (Python 3 stdlib only) runs `rustingstrata generate` with
the sidecar and compares the continuation with a reference BF16 run
(`--ref-model` or `--ref-cmd`) or `--expect-sha256`:

```
python tools/klsb_parity.py --q4 Qwen4-35B-A3B-Q4_0.gguf \
  --klsb Qwen4-35B-A3B-engram.v2.klsb \
  --ref-model Qwen4-35B-A3B.bf16.gguf --n 64 --timeout 1800 \
  --json target/klsb-parity.json
python tools/klsb_parity.py --q4 Q4.gguf --klsb model.v2.klsb \
  --expect-sha256 7ee39a5190278751d34798a89e8d6e21ca7cb97db697da5af76682d0ae030ef3
```

- Builds `<bin> generate --model <q4> --klsb <sidecar> --prompt <prompt> -n <N>
  --temp 0 [--extra ...]`; use `--bin` for a non-default binary, `--extra`
  for flags such as `"--gpu --threads 12"`. `--ref-extra` applies only to the
  `--ref-model` run (the reference omits `--klsb`).
- Payload: stdout bytes of the generate command (progress/timing goes to
  stderr). A leading exact copy of the prompt is stripped by default
  (`--keep-prompt-echo` disables); `--stop-marker` truncates at the first
  occurrence. SHA-256 is over the remaining raw bytes with no whitespace or
  newline normalization.
- Reports `continuation_sha256`, raw stdout hash, and `token_ids_sha256` if a
  future command prints token ids (current `generate` does not; field is
  `null`). Nonzero exit on mismatch, command failure or timeout; `--json PATH`
  writes a summary (`--json -` prints JSON only).
- Timeout/kill uses `tools/timed_run.py` when present, else a subprocess
  timeout with a process-tree kill fallback.

### `tools/parity.py` with KLSB

`tools/parity.py` already forwards extra arguments to `strata score` via
`--extra` (`*a.extra.split()`), so KLSB works without editing it. Quote the
whole value and keep paths free of spaces (the script splits on whitespace):

```
python -I tools/parity.py Qwen4-35B-A3B-Q4_0.gguf \
  --extra="--klsb /path/to/Qwen4-35B-A3B-engram.v2.klsb"
```

The reference cache (`target/parity-ref.json`) must come from a llama.cpp
server running the BF16 model.

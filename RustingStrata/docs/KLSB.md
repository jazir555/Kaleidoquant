# Kaleidoscope KLSB sidecar (lossless Q4)

A Q4_0 GGUF can be paired with a KLSB v2 sidecar to get bit-exact BF16 weights and
llama.cpp-exact dot products without changing the primary model file. The Q4_0
file stays the loaded model; the sidecar is mmap'd read-only.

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
  `gpu_model.rs`, `gpu_model/prefill.rs`): `klsb_matvec` (dense GEMV/GEMM and
  `act` 0/1/2), `klsb_gemv_rows` (indexed/shortlist rows), `klsb_moe_gemv`
  (expert decode, slot-addressed with per-slot sidecar index and record
  sections in the expert pools), `klsb_gemm_grouped` (exact grouped MoE
  prefill), `klsb_dequant`. Dense sidecar buffers are uploaded per tensor
  (mapped host fallback if VRAM/margin refuses them). Sidecar-backed dense
  SwiGLU writes f32 activations instead of quantized ones. Mapped experts /
  host-share are disabled when KLSB is active. CUDA/HIP compile the KLSB
  kernels from `kernels.cu` (`STRATA_HIP` guards); Vulkan uses dedicated
  GLSL compute shaders with `NoContraction` and committed SPIR-V. HIP runtime
  is not exercised on NVIDIA-only machines. Vulkan exact kernels are validated
  bit-exactly on NVIDIA Vulkan and, as a second implementation, on Mesa
  lavapipe (llvmpipe CPU, Mesa 26.3.2) with `STRATA_VK_ALLOW_CPU=1` and
  `LP_NATIVE_VECTOR_WIDTH=1024` (subgroup size 32; the default 256-bit
  llvmpipe config reports subgroup size 8 and is rejected like any other
  non-32/64 device; SwiftShader reports subgroup size 4). lavapipe validation
  exposed two driver-sensitive shader issues now fixed: `klsb_gemm_grouped`
  avoids a null `PhysicalStorageBuffer` pointer path when `xrow` is absent,
  and `klsb_dequant` processes 8 rows per 256-thread workgroup instead of a
  32/64-thread workgroup, which intermittently crashed llvmpipe. AMD/Intel
  hardware driver behavior remains untested.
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
  remain exact.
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
`STRATA_KLSB_DENSE=0` to keep all dense tensors compressed. Expert slots on
the GPU retain their compressed representation.

For CPU expert work, the CLI can cache decoded BF16 matrices on demand. Each
miss still validates the records as it decodes. Cached weights can be used
across tokens and prompts in the same process. The CPU cache is separate
from the conversation state cache. The exact BF16 experts are ~6.29 MB each,
slightly larger than the paired Q4+sidecar bytes (~5.95 MB), and a large
anonymous cache competes with the OS page cache that serves the 105 GB
Q4+sidecar pair. It is therefore opt-in/off by default (`0` MiB); an explicit
budget is capped by the remaining `--max-ram` or `--ram-margin` room after
model allocations and `--cache-ram`. The cache grows as matrices are used; a
matrix that cannot fit takes the streaming exact path.

- `--klsb-cache-mb MB` or `STRATA_KLSB_CACHE_MB` sets the CPU weight budget
  in MiB within the host cap (the flag wins; set either to `0` to disable the
  cache, which is also the default). A 1-2 GiB explicit budget holds a useful
  hot set without starving the page cache; the earlier largest-fit default
  (~available RAM - 6 GiB, ~3000 experts on a 32 GB machine) was mostly
  counterproductive.
- When the sidecar file is larger than available RAM, the loader prints a
  warning: page-cache thrash is expected, so leaving the BF16 cache off (or
  small) is usually better. The profile line also reports the sidecar size.
- `STRATA_KLSB_PRELOAD=1` fills an explicitly enabled CPU cache at GPU model
  load using the saved routing profile, skipping experts already on the GPU.
  This trades startup time for fewer cold reads during generation. It requires
  a profile and has no effect with `--fixed-experts`.

### Runtime defaults and profiling (this machine and general)

- **Prefill chunk**: KLSB exact runs default to `--chunk 64` when the flag is
  absent (calibrated chunk used only when 64 or smaller); an explicit
  `--chunk N` or `dynamic` always wins. On the 12 GB card the old 4096-token
  prefill scratch was 1347 MB and left 760 expert slots; `--chunk 64` leaves
  room for 960 slots (hit rate 54.2% -> 64.8%, about +5-11% decode) while
  producing the same full prompt result.
- **Threads**: memory-bound CPU exact/GPU expert work defaults to physical
  cores, and on hybrid Windows CPUs topology detection selects the
  performance cores (`8` on the i7-12700KF instead of `12` including the 4
  E-cores). `--threads 8` pins it explicitly; other CPU reference runs keep
  logical cores. Linux/macOS keep their existing physical-core detection.
- **Speculation**: see the CPU speculation section above; exact KLSB enables
  `ngram-mod` by default, `--no-spec` (or `STRATA_NO_SPEC=1`) disables it,
  and MTP/DFlash behavior is unchanged.
- **Profiling**: with `STRATA_KLSB_PROF=1`, `generate`/`bench`/`serve` runner
  finish prints the `klsb_prof` dump (the existing `dense_mv`, `dense_mm`,
  `moe`, and `reconstruct` counters plus `fill` calls/elems/time, dot time,
  reconstruct time, sidecar/cache-budget sizes and CPU busy/wait split) and a
  `KLSB CPU exact profile` line with the CPU exact share, alongside the
  existing `klsb_gpu_prof` output on GPU runs. Cache hit/miss stats are owned
  by the sidecar expert cache and are not exposed by its current API; the
  dump marks them `na`.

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

## Earlier RustingStrata real-model measurements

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
```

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
`glslc` first on PATH when also running `spirv_is_fresh`.) All three Vulkan
KLSB tests pass bit-identically on NVIDIA and lavapipe, including repeated runs
(10/10 each).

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
  branchless escape gather, fused decode-and-dot, batched multi-token fused
  helpers, subnormal-safe accumulation, BF16 activation rounding, 32-block
  prefetch) with scalar fallbacks, and a runtime-gated AVX-512 path
  (AVX2/AVX-512 bit-parity exercised under Intel SDE on this non-AVX-512
  host). Other targets use scalar. No RustingStrata speed numbers are claimed
  here; parent C/llama.cpp measurements are attributed in
  [KLSB_FORMAT.md](KLSB_FORMAT.md) §6.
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
- Sidecar format is v2 only at runtime (`Klsb::open` rejects other versions).
  The parent `kaleido_accel.c` currently contains experimental v3
  magnitude/bits-space delta code; its artifacts are not accepted by
  RustingStrata. Convert v1 sidecars with `klsb_tool convert`.
- Alternate forward engines that upload `GpuTensor` outside `GpuModel`
  (DeepSeek/Inkling/Vision helpers) do not attach dense sidecars.

## Tooling (`klsb_tool`)

`src/bin/klsb_tool.rs` is a standalone streaming tool for building and checking
sidecars without Python (`cargo build --release --bin klsb_tool`):

```
klsb_tool build   --q4 <q4.gguf> --bf16 <bf16.gguf> --out <path.klsb> [--only <name>[,<name>...]]...
klsb_tool verify  --q4 <q4.gguf> --bf16 <bf16.gguf> --klsb <sidecar.klsb> [--only <name>[,<name>...]]...
klsb_tool convert --in <v1.klsb> --out <v2.klsb> [--only <name>[,<name>...]]...
klsb_tool info    --klsb <path.klsb>
```

- `build` reproduces the Python `klsb --v2` encoder byte-for-byte (Q4_0 tensors
  in GGUF file order, 256-element records, u64 relative idx, zlib CRC-32 over
  the raw BF16 tensor bytes). `--only` builds a partial sidecar for spot checks.
- `verify` streams Q4 + sidecar, reconstructs exact BF16 bits, compares against
  the BF16 GGUF, validates idx monotonicity/bounds/record framing and CRC.
- `convert` rewrites v1 streams into v2 interleaved records without
  recomputing windows; `--only` selects entries. Input must be v1.
- `info` prints version, entries, dims, offsets, record/index byte counts and
  totals for v1 or v2 sidecars.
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

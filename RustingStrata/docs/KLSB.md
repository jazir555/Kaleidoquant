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
  is not exercised on NVIDIA-only machines; Vulkan exact kernels are validated
  on NVIDIA Vulkan, with AMD/Intel driver behavior untested.
- Non-CUDA/HIP/Vulkan backends fall back to the ordinary Q4_0 kernels and warn
  once when a KLSB sidecar is attached.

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

## Tests

```
cargo test --lib klsb                 # format, decode, exact dot, CPU/GPU exact kernels
cargo test --lib cpu_moe::tests       # CPU MoE wrappers incl. KLSB mixed path
cargo test --lib expert_cache
cargo test --lib gpu_model::prefill::tests
```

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
- Vulkan KLSB SPIR-V was generated with a newer `glslc` (MSYS2 shaderc) than
  the pre-existing 84 committed SPVs, which were left untouched;
  `tests/backend.rs` `spirv_is_fresh` requires matching the original
  project glslc version for a clean byte-for-byte regeneration.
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

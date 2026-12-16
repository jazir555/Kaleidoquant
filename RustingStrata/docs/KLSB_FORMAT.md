# Kaleidoscope KLSB `.klsb` sidecar format

Precision-exact, random-accessible companion to a Q4_0 GGUF. Given the same
Q4_0 file, the sidecar reconstructs the original BF16 weights bit-for-bit with
integer arithmetic only. The BF16 GGUF is the proof artifact (hash/CRC
comparison), never read at runtime.

See [KLSB.md](KLSB.md) for the RustingStrata runtime integration, `klsb_tool`
usage, tests and current limits. This file is the format and math
specification.

## 1. Version status

- **v1 (historical):** four separate per-tensor streams (`lo`, bitmap, `u32`
  index, escape pool). Kept for reading and conversion only.
- **v2 (current):** interleaves those streams into one 256-element record
  stream plus a `u64` index. RustingStrata requires v2: `Klsb::open` rejects
  any other version, `klsb_tool build` writes v2, `klsb_tool verify` requires
  v2, and `klsb_tool convert` rewrites v1 to v2 without recomputing windows.
- **Experimental v3 note:** the parent Kaleidoscope quant prototype's
  `kaleido_accel.c` currently contains experimental v3 magnitude/bits-space
  delta code (marked `Magnitude bits-space delta (v3)`). Do not feed artifacts
  from that path to RustingStrata. A runtime may reconstruct a v2 lex-delta
  sidecar with bits-space arithmetic (see [KLSB.md](KLSB.md)), but that does
  not change the on-disk v2 format; RustingStrata still accepts only v2.

All multi-byte fields are little-endian. All tensor offsets are byte offsets
from the start of the `.klsb` file.

## 2. Reconstruction math (integer-only)

Each 32-element Q4_0 group stores an fp16 scale `d4` and 16 packed bytes of
4-bit values. For local index `p` in `0..32`:

```
qn   = (p < 16) ? (qbytes[p] & 0x0f) : (qbytes[p - 16] >> 4)   // 0..15
q    = qn - 8                                                   // -8..7
lo   = (q - 0.5) * d4
hi   = (q + 0.5) * d4            // both products exact in float32
ll   = lex(bf16_ceil(lo))        // smallest BF16 >= lo (lex space)
lh   = lex(bf16_floor(hi))       // largest BF16 <= hi (encode stats only)
lw   = lex(bf16(w))              // exact original BF16 weight
off  = lw - ll                   // in-window: 0..65535; can be negative outside
```

`bf16_ceil` / `bf16_floor` are bit operations on the sign-magnitude float32
bits (matching `_bf16_floor_f32bits` / `_bf16_ceil_f32bits` in the parent
Python encoder and `bf16_floor_f32bits` / `bf16_ceil_f32bits` in
`src/bin/klsb_tool.rs`):

```
sign = u & 0x80000000
mag  = u & 0x7fffffff
frac = mag & 0xffff

floor: trunc = mag & 0xffff0000
       if sign != 0 and frac != 0: trunc += 0x10000
       result = (trunc | sign) >> 16

ceil:  trunc = mag & 0xffff0000
       if sign == 0 and frac != 0: trunc += 0x10000
       result = (trunc | sign) >> 16
```

The lex map is the order-preserving 16-bit sign-magnitude transform that
round-trips all 65,536 BF16 bit patterns:

```
lex16(u16):    if u & 0x8000: -1 - (u & 0x7fff)   else (u & 0x7fff)
lex_to_u16(l): if l < 0: 0x8000 | (-1 - l)        else l
```

So lex values run from `-32768` to `32767` and preserve numeric BF16 order.
The product `(q +/- 0.5) * d4` is exact in float32 (at most 16 significant
bits), so there is no rounding ambiguity in the bound calculation.

### Escape policy

The encoder marks an element **escaped** iff `off` is outside `[0, 255]`:

- `off < 0` (the fp16-rounded stored `d4` shifts the window by a few lex
  units, so a rare boundary element falls below `ll`), or
- `off > 255` (wide in-window offset).

Escaped elements store their **absolute BF16 bits** (`u16`) in the record's
pool, in element order. There is no sentinel value: the bitmap bit plus the
pool rank fully select escaped elements. `lh` is used only for encode-time
statistics (counting out-of-window elements); correctness relies only on the
escape mechanism being total.

For padded elements past `n_elems`, encoders write `lo = 0` and clear the
bitmap bits; decoders must not consume them.

### Decode (v2 record)

For a 256-element block `b` (records are variable length):

```
bmp  = rec[0..32]                 // 256 bits, MSB-first per byte (numpy packbits)
lo   = rec[32..288]               // low byte of lex delta, indexed by local elem
pool = rec[288..]                 // absolute BF16 u16 for escaped elems

esc_bits[i] = (bmp[i >> 3] >> (7 - (i & 7))) & 1
for local i in 0..256:
    if esc_bits[i]:
        rank = popcount(esc_bits[0..i])      // rank among escapes before i
        bf16 = pool_u16[rank]
    else:
        lw   = ll[256*b + i] + lo[i]
        bf16 = lex_to_u16(lw)
```

`ll` is recomputed from the paired Q4_0 GGUF block with the same bounds math
as the encoder. Every element is O(1) random-accessible; no floating-point
arithmetic is required on decode except widening the fp16 scale to float32
(equivalently integer bit operations). The canonical runtime hot path keeps
`ll` in split-byte LUTs indexed by the fp16 scale bits and the 16 nibble
values.

## 3. File layout

### Header and entries (v1 and v2)

```
offset 0:  "KLSB"            4 bytes
           version           u32       (1 = v1 historical, 2 = v2 current)
           n_tensors         u32
           data_off          u64
```

The header is 20 bytes (`<4sIIQ`). Then `n_tensors` variable-size entries:

```
u16  name_len
u8   ndim
u8   flags                    (= 0)
u64  n_elems
u64  dims[ndim]               (GGUF dimension order)
u64  field0 .. field5         (version-specific interpretation below)
u8   name[name_len]           (UTF-8)
```

Entry size is `60 + 8*ndim + len(name)` bytes. `data_off` is
`align_up(20 + total_entry_bytes, 256)`. The header area through `data_off`
is zero-padded.

### v1 data layout (historical)

Per tensor, starting at `lo_off` (tensors back-to-back, 8-byte aligned):

```
lo[n_elems]                u8 each    low byte of delta (meaningless if escaped)
bitmap[32 * n_blocks]      u8 each    per-256-block bitmap, MSB-first packbits;
                                      bit set <=> escaped (off not in [0, 255])
index[4 * n_blocks]        u32 each   byte offset relative to hi_off of the
                                      block's escape pool slice
hi[hi_bytes]               u16 each   absolute BF16 bits of escaped elements,
                                      in element order (hi_bytes = 2 * escapes)
```

`n_blocks = ceil(n_elems / 256)`; the final block may be short. Entry fields
for v1 are `lo_off, bmp_off, idx_off, hi_off, hi_bytes, crc` (the last as a
`u64` whose low 32 bits are the CRC-32). Padding to 4-byte alignment precedes
`index` as needed. The `u32` pool index caps a tensor's pool at 4 GiB.

### v2 data layout (current)

Same header/entry framing (`version = 2`), but per tensor the streams are
interleaved into one record stream plus a `u64` index:

```
record[b] = bmp[32] | lo[256] | pool[u16 * popcount(bmp)]   (variable size)
idx[b]    = u64 byte offset of record[b] relative to rec_off
```

Entry fields for v2 are reinterpreted as:

```
field0 = rec_off      field3 = 0
field1 = idx_off      field4 = rec_bytes
field2 = 0            field5 = crc32 (low 32 bits of the u64 field)
```

Record average is about 334 B (288 fixed + ~46 pool). The `u64` index is
required: the largest tensor (`per_layer_token_embd.weight`, 20.48 Gelem) has
a ~26.4 GB record stream. A record's length is
`idx[b+1] - idx[b]` (or `rec_bytes - idx[b]` for the last block), so it must
equal `288 + 2 * popcount(bmp)`. `idx[0] = 0`, offsets are monotonic, and
`idx[n_blocks]` is implicitly `rec_bytes`. Because records are tightly packed
with no padding inside the stream, validation enforces the stronger contiguous
form: `idx[b+1] == idx[b] + record_len(b)` for every block and the last record
ends exactly at `rec_bytes`.

Validation is lazy and zero-cost by default. Load-time `validate_against` is
O(entries) metadata/structural only (header/entries, Q4_0 tensor name/dims/
element/block/byte-length match, index/record ranges, bounds and overflow;
subset sidecars allowed), completing in milliseconds on the 73.8 GB Qwen4
sidecar. Runtime CPU access resolves each accessed block with the same exact
index/contiguity/bounds/framing checks and panics with tensor/block/offset
context on malformed data instead of falling back to zero reconstruction. GPU
host uploads validate each exact block range they slice (dense `attach_klsb`/
`klsb_host_side` and expert pool/staging uploads) on the bytes already being
read, returning a clear error before any kernel can use malformed records. The
complete eager scan of every block is explicit only:
`Klsb::validate_deep_against` / `KLSB_FULL_VALIDATE=1` (about 106 s cold on the
73.8 GB sidecar; optional), and `klsb_tool verify` streams full verification.
`Klsb::validate_metadata_against` exposes the metadata-only check for tests and
tools.

Alignment and ordering rules used by the writer (`src/bin/klsb_tool.rs`):

- Tensors are encoded in Q4_0 GGUF file order (or selection order for
  `--only`).
- Each tensor's record stream starts at `rec_off = align_up(cursor, 8)`.
- Its index stream starts at `idx_off = align_up(rec_off + rec_bytes, 8)`;
  padding between records and index is zero.
- The next tensor starts at `idx_off + 8 * n_blocks` (no trailing pad after
  the index; its record start is 8-aligned).
- Blocks are 256 elements; `n_elems` is a positive multiple of 32 (Q4_0
  group). The final block may be short (`n_elems % 256 != 0`); bits past
  `n_elems` are zero and records still carry the fixed 288-byte prefix.

### Per-tensor CRC-32

`crc32` is IEEE CRC-32 (zlib polynomial `0xEDB88320`, initial and final
XOR `0xFFFFFFFF`) over the raw decoded BF16 **byte stream** of the tensor in
little-endian element order (2 bytes per element, `n_elems * 2` bytes) —
exactly the bytes of that tensor in the reference BF16 GGUF. Padding
elements past `n_elems` are not included.

### Full-model reference header

Header totals from the parent model as validated by the RustingStrata tooling
port (see §5): **557 entries**, **55,495,294,976 elements**, record streams
**72,050,896,014 B**, index streams **1,734,227,968 B**.

## 4. Reference-order BF16 dot semantics

The lossless claim is not only that weights reconstruct bit-exactly, but that
the runtime reproduces the BF16 reference dot product in a fixed operation
order. RustingStrata's CPU and CUDA exact paths implement this order:

1. **Activation rounding.** Every activation element `x` is rounded to BF16
   with ggml's round-to-nearest-even rule, then widened back to `f32` for the
   multiply. This is `bf16_round_f32` / `bf16_round_vec` in `src/klsb.rs`:
   for finite values add `0x7fff + ((u >> 16) & 1)` to the float32 bits and
   keep the upper 16 bits; NaN is quieted to `(u >> 16) | 64`. The same RNE
   and quiet-NaN semantics are required on CUDA (`klsb_round_f32_to_bf16`).
2. **Weight values.** Weights are reconstructed exact BF16 bit patterns and
   widened to `f32` (`f32::from_bits(bits << 16)`), never rounded again.
3. **Accumulation order.** There are **32 lane accumulators**
   `acc[0..32]`. Groups of 32 elements are processed in ascending flat order;
   for each group `g` and lane `p`:

   ```
   m      = w[32*g + p] * x[32*g + p]     // separate multiply, round-to-nearest
   acc[p] = acc[p] + m                     // separate add, round-to-nearest
   ```

   No FMA contraction is allowed. Vectorized implementations (the x86_64 AVX2
   path in `src/klsb.rs` and the CUDA reference-order kernel) keep the same
   32 lane accumulators and separate `mul`/`add` rounding so results are
   bit-identical to the scalar order.
4. **Fixed binomial tree.** After all groups:

   ```
   for k in 0..8:  c[k] = (acc[k] + acc[16 + k]) + (acc[8 + k] + acc[24 + k])
   g0 = c[0] + c[4];  g1 = c[1] + c[5];  g2 = c[2] + c[6];  g3 = c[3] + c[7]
   dot = (g0 + g2) + (g1 + g3)
   ```

5. **Scale last.** The tensor `scale` (GGUF display scale, default 1.0) is
   applied once at the very end: `y = dot * scale`.

Rows must be a multiple of 32 elements; the embedding/PLE tables reconstruct
rows as exact BF16-widened `f32` values. Any parallelization splits output
rows (or independent dot products), not the lane accumulation order.

## 5. Verification protocol and validation record

The lossless claim is checked at three levels:

1. **Encoder self-test (parent Python).** The integer bounds path is compared
   against a float64 reference on 8192 random groups on every build.
2. **Encode-time statistics (parent).** Out-of-window elements are counted and
   routed to the absolute pool; correctness does not require them to be zero,
   only that the escape mechanism is total. All 74 out-of-window elements on
   the reference model occur in `ssm_beta_alpha` tensors and are handled by
   absolute escapes.
3. **Full decode verification.** Decode every element from `.klsb` + Q4_0
   GGUF, compare bytes against the BF16 GGUF, and check the per-tensor CRC-32.
   Parent result: all 55,495,294,976 elements bit-exact (Python `--exact`
   subset + C `klsb_bench --verify` full model, 0 mismatches).
4. **RustingStrata tooling validation (tooling port).** `klsb_tool build
   --only` produced records and index bytes **bit-for-bit identical** to the
   real parent v2 sidecar on `blk.27.hc_ffn_up.weight`,
   `blk.27.attn_k.weight` and `blk.27.attn_v.weight`; `klsb_tool verify`
   checked 4,194,304 elements with 0 mismatches; `klsb_tool convert` on a v1
   subset produced a v2 file bit-identical to the reference conversion; the
   full header reports the 557-entry totals in §3.
5. **Canonical generation reference (parent runtime).** Prompt
   `"The capital of France is"`, 64 greedy tokens, BF16 reference completion
   hash `7ee39a5190278751d34798a89e8d6e21ca7cb97db697da5af76682d0ae030ef3`.
   On the parent CUDA exact path (`-ngl 14`), the output was 276/276 chars
   identical to the CPU oracle. The last fixed mismatch was BF16 rounding of
   activations before the dot: the CPU `vec_dot_type` is BF16, so ggml-cpu
   rounds activations with RNE first; the GPU kernel originally read raw F32
   activations. Adding identical RNE + quiet-NaN rounding (`klsb_round_f32_to_bf16`)
   made the output char-identical. See [KLSB.md](KLSB.md) for the
   `tools/klsb_parity.py` harness that compares continuation hashes.

## 6. Sizes and throughput (parent measurements, attributed)

These numbers were measured by the Kaleidoscope quant parent prototype (C
encoder/decoder and patched llama.cpp), **not** by RustingStrata; they are
kept as the format's design baseline.

- Per 256-element record: `lo` 256 B + bitmap 32 B + pool ~46–58 B (2 B per
  escaped element at ~9–11 % escape rate), plus 8 B/block of v2 `u64` index and
  alignment: about **1.32–1.37 B/elem**. The v1 layout's `u32` index is 4 B per
  block; v1 full-model sidecar as built was **72.9 GB for 55,495,294,976
  elements (1.31 B/elem)**, of which the escape pool was 9.62 GB (4.81 Gelem
  escaped).
- v2 sidecar as converted: **73,785,183,640 B** (1.33 B/elem including `u64`
  index and alignment padding). Header totals from the RustingStrata tooling
  validation: rec 72,050,896,014 B + idx 1,734,227,968 B.
- Comparison points: raw BF16 **103.5 GB**; entropy-coded KAL7 **45.6 GB**
  (decoding ~83–121 Melem/s). The structural sidecar trades ~27 GB for O(1),
  integer-only, random-access decode with no entropy state machine.
- Parent standalone scalar C decode: **173 Melem/s** (0.35 GB/s decoded,
  0.23 GB/s sidecar-read) with v1 per-group `ll` tables; **166 Melem/s**
  (0.33 GB/s decoded) for v2 records. Parent full-model build time: **694.5 s**
  (C hot loop).
- Parent llama.cpp runtime (greedy, 64-token generation, `-t 12`): v1-stream
  kernel **1.3–1.5 t/s**; v2 lex-unlex kernel **Prompt 1.4 / Generation 1.5
  t/s**; bits-space reconstruction of the same v2 sidecar **Prompt 1.5 /
  Generation 1.6 t/s**. These are parent machine numbers with the caveat in
  its `KLSB_FORMAT.md` about page-fault/TLB stalls over the ~102 GB Q4+sidecar
  footprint.

## 7. Design history: rejected coding experiments

The v2 lex-delta encoding is retained after several measured alternatives
were tried and reverted in the parent:

- **Bits-space delta from the window-bottom anchor:** sign-split deltas
  produced ~57 % escapes.
- **Affine anchor `llm8 + (q+8)*step`:** lex steps vary 16→512 across binades
  within a group, causing escape blowup past 100 GB.
- **Per-32-group midpoint anchor:** a Q4 group spans `q=-8..7`, lex span
  ~31,400, so ~100 % escapes.
- **Inner-edge anchor:** ~14 % escapes (`q=0` spans both signs).
- **Center anchor:** ~14 % escapes (same zero crossing). The lex gap at zero
  makes per-element q-indexed anchors mandatory.
- **Q8-progressive anchors:** add a second mixed-radix decode stage
  (83–121 Melem/s/thread) that erases their byte savings.
- **Single-stream Q12H blocks** measured Prompt 2.4 / Generation 2.8 t/s with
  identical tokens, but that format does not keep the Q4 file as the loaded
  primary, so it was rejected for this runtime.

Bits-space *reconstruction* of an existing v2 lex-delta sidecar is a kernel
optimization only: the LUT stores BF16 anchor bits and the kernel computes
`bits = anchor + (delta ^ mask) - mask` with `mask = anchor >> 15` for the
same lex delta and escape bitmap. It produces identical output without
changing the format. The experimental v3 coder in `kaleido_accel.c` is the
unaccepted on-disk variant mentioned in §1.

## 8. Runtime integration notes (RustingStrata)

- **CPU** (`src/klsb.rs`, `src/model.rs`, `src/cpu_moe.rs`): exact dot for
  dense matvec/matmul and prefill, exact rows for `token_embd` and
  `per_layer_token_embd` (embedding/PLE), and exact MoE expert wrappers
  (`experts`, `expert_rows*`, `DecodeExpertScratch`, `MultiExpertScratch`).
  This overrides the Q8_K/FMA `--fast-cpu` kernels when a sidecar entry is
  present. x86_64 has AVX2 fast paths (split-byte anchor LUT, cached record
  reconstruction, fused decode-and-dot, BF16 activation rounding) with scalar
  fallbacks; other targets use the scalar path. Mixed layers work: tensors
  without a sidecar entry keep the ordinary kernels.
- **Tensor slices:** row sub-views (`attn_qkv_gate`, `hc_*_down_inject`,
  expert slices) resolve their flat `elem_base` through `Klsb::match_slice`;
  slice boundaries must align to Q4_0 rows.
- **CUDA/HIP/Vulkan** (`src/cuda/kernels.cu`, `cuda/mod.rs`, `hip/mod.rs`,
  `vulkan/mod.rs`, `vulkan/shaders/klsb*.comp`, `expert_cache.rs`,
  `gpu_model.rs`, `gpu_model/prefill.rs`): `klsb_matvec` for dense GEMV/GEMM
  (`act` 0/1/2), `klsb_gemv_rows` for indexed/shortlist rows, `klsb_moe_gemv`
  for expert decode (slot-addressed with per-slot sidecar index and record
  sections in the expert pools), `klsb_gemm_grouped` for exact grouped MoE
  prefill, and `klsb_dequant`. Dense sidecar buffers are uploaded per tensor
  (mapped host fallback if VRAM/margin refuses them). Sidecar-backed dense
  SwiGLU writes f32 activations. Routed KLSB expert prefill runs on GPU exact
  when `supports_klsb_grouped()` holds (CUDA/HIP/Vulkan); mixed layers,
  non-grouped backends, or low-VRAM cases fall back to CPU exact. Mapped
  experts / host-share are disabled while KLSB is active. Vulkan's committed
  SPIR-V is pinned to shaderc v2026.4 / glslang 16.6.0 / spirv-tools v2026.4
  (Vulkan SDK 1.4.363.0; `tools/gen_spirv.sh`), and the Vulkan exact kernels
  are validated bit-exactly on NVIDIA and Mesa lavapipe (see KLSB.md).
- **Other backends** warn once when a sidecar is attached and continue with
  the ordinary Q4_0 kernels. Alternate forward engines that upload `GpuTensor`
  outside `GpuModel` (DeepSeek/Inkling/Vision helpers) do not attach dense
  sidecars.
- **Parent runtime (historical):** the patched llama.cpp runtime swaps
  `GGML_TYPE_Q4_0` `vec_dot` for `ggml_vec_dot_q4_0_klsb` when
  `KALEIDOSCOPE_KLSB=<file>` is set, forces repacking off (raw Q4 blocks are
  read), and falls back to materialize+stock for batched/ragged rows and
  `get_rows`. Generic OS-level caching on top of KLSB measured
  neutral-to-harmful and is off by default.

## 9. Cross-links

- [KLSB.md](KLSB.md): RustingStrata commands, CLI flags, `klsb_tool`, tests,
  parity harness and current limits.
- [USAGE.md](USAGE.md): general `rustingstrata` command and flag reference.
- [README.md](README.md): documentation index.

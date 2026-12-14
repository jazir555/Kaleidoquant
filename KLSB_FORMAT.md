# Kaleidoscope Structural Bounce — `.klsb` format (v1)

Precision-exact, random-accessible companion to a Q4_0 GGUF that reconstructs
the original BF16 weights **bit-for-bit** using integer arithmetic only.
Companion to `Qwen4-35B-A3B-Q4_0.gguf`; the BF16 file is the *proof artifact*
(SHA/CRC comparison), never read at runtime. Produced and verified by
`streaming_kaleidoscope.py klsb` / `klsb-verify`.

## 1. Why this exists

The bounce (Q4 → lex window → +offset → BF16) is *structural*: each BF16
value is **identified**, never computed. The KAL7 sidecar carries the same
information through an entropy-coded bitstream (7 bits/elem, ~120 Melem/s
decode). That decode cost is an artifact of the codec, not of the information.
This format stores the same reconstruction with direct addressing:

- Every sampled element (100M+ across expert/embedding/dense tensors)
  satisfies `lw ∈ [ll, lh]` (lexicographic bounds from the Q4 block).
- The offset `Δ = lw − ll` fits in 16 bits always (lex space is 16-bit), in
  8 bits for ~89–92 % of elements.
- Given the Q4 GGUF a decoder derives the window on the fly (~6 integer ops);
  the only stored correction is that offset.

## 2. Reconstruction (integer-only, mandatory math)

For each 32-element Q4 group: `d4` (fp16 scale), `q ∈ [-8, 7]`.

```
lo = (q - 0.5) * d4        hi = (q + 0.5) * d4        (exact in float32)
ll  = lex(bf16_ceil(lo))    // smallest BF16 >= lo
lh  = lex(bf16_floor(hi))   // largest  BF16 <= hi    (encode-time check only)
lw  = lex(bf16(w))          // exact original value
off = lw - ll               // 0..65535
```

`bf16_ceil`/`bf16_floor` of a float32 `x` are pure bit operations on the
sign-magnitude representation (`_bf16_floor_f32bits` / `_bf16_ceil_f32bits` in
`streaming_kaleidoscope.py`):

- magnitude `mag = bits & 0x7FFFFFFF`, `frac = mag & 0xFFFF`
- floor: truncate; if sign=1 and frac≠0, bump magnitude by `0x10000`
- ceil: truncate; if sign=0 and frac≠0, bump magnitude by `0x10000`

The lex map is the order-preserving sign-magnitude transform
(`kaleidoscope_quant.py:bf16_to_lex` / `lex_to_bf16`, round-trips all 65536
values). The product `(q ± 0.5) * d4` is exact in float32 (≤16 significant
bits), so no rounding ambiguity exists anywhere in the chain. A built-in
self-test compares this integer path against the f64 reference on every build.

## 3. Layout (v1, little-endian)

```
offset 0:  "KLSB" u32 version(=1) u32 n_tensors u64 data_off
           header is 20 bytes ("<4sIIQ")
then n_tensors entries (variable size):
  u16 name_len
  u8  ndim
  u8  flags (= 0)
  u64 n_elems
  u64 dims[ndim]
  u64 lo_off, bmp_off, idx_off, hi_off, hi_bytes, crc32
  u8  name[name_len]
data_off = align_up(20 + total_entry_bytes, 256)
```

Per tensor, starting at `lo_off` (tensors back to back, 8-byte aligned):

```
lo[n_elems]                u8 each   low byte of Δ
bitmap[32 * n_blocks]      u8 each   per 256-block bitmask; bit i (MSB-first
                                     within each byte, numpy packbits order) is
                                     set <=> Δ_i > 0xFF
index[4 * n_blocks]        u32 each byte offset (relative to hi_off) of the
                                     block's hi slice; padding to 4 B before it
hi[...]                    u8 each   high byte of Δ for escaped elements, in
                                     element order, exactly hi_bytes of them
```

Blocks are 256 elements (a multiple of the 32-element Q4 group and of SIMD
widths). The final block may be short (`n_elems % 256 != 0`); bits beyond
`n_elems` are zero. `crc32` is over the decoded BF16 byte stream of this
tensor (zlib CRC-32).

Entry size = `60 + 8*ndim + len(name)`.

## 4. Decode

```
for each 256-block b:
    esc_bits = unpackbits(bitmap[b])                    // 256 bits MSB-first
    for i in 0..255:
        off = lo[256*b+i] | (esc_bits[i] ? hi[index[b] + rank(i)] << 8 : 0)
            where rank(i) = popcount(esc_bits[:i])
        lw  = ll[256*b+i] + off
        bf16 = lex_to_bf16(lw)
```

`ll` is recomputed from the paired Q4 GGUF (same `_klsb_bounds` math as the
encoder). Every element is O(1) random-accessible: `lo` at `lo_off + i`,
bitmap at `bmp_off + 32*(i/256)`, hi slice located by one index lookup.
No FP arithmetic is required anywhere except widening fp16 `d4` to float32 on
decode (also integer bit ops if desired); the product `(q±0.5)*d4` is exact in
float32. The reconstruction is a handful of integer ops per element — cheap
enough to fuse into a matmul kernel exactly the way the Q12H reference design
fuses its exponent decode (that is the intended runtime integration; v0 ships
format + converter + verifier + standalone decoder benchmark).

## 5. What is stored / not stored

Stored (this sidecar): only Q4_0-typed tensors of the GGUF (the 557 that
matter; ~51.4 Gelem here). All other tensors (F32 norms/gates/SSM params, ~325
tensors, 91 MB) are byte-identical between the Q4 GGUF and the BF16 reference
file (verified): modifying them cannot be done losslessly-quantized further
(their values are genuinely float32; 72% are not BF16-representable), so they
stay in the GGUF and are read by the runtime as usual. The BF16 file serves
only as the proof artifact for bit-exactness (delete after SHA/CRC verification
if desired — the `.klsb` + Q4_0 GGUF pair is self-contained).

## 6. Sizes (measured)

Per 256-elem block: `lo` 256 B + bitmap 32 B + index 4 B + hi ≈ 23–29 B
≈ 315–321 B/block ≈ **1.23–1.25 B/elem**. Projected full-model sidecar:
**~62–66 GB** (plus the 29 GB Q4_0 GGUF), vs 103.5 GB for raw BF16 and
45.6 GB for the entropy-coded KAL7 (which decodes at ~83–121 Melem/s). The
structural sidecar trades ~18 GB for memcpy-class, O(1), integer-only decode.

## 7. Verification protocol (the lossless claim)

1. `klsb` build self-test: integer bounds == f64 bounds on 8192 random groups.
2. Encode-time assert: every element satisfies `lw ∈ [ll, lh]` (aborts loudly
   otherwise — this bound is a theorem for nearest-Q4 quantization, and the
   encoder *proves* it per element rather than assuming it).
3. `klsb-verify --exact`: full decode from `.klsb` + Q4 GGUF, byte-compare
   every element against the BF16 reference file; per-tensor CRC-32 recorded
   in the header must match as well.

## 8. Non-goals (v0)

- No ggml kernel integration yet (`vec_dot` reading `.klsb` regions directly).
  v0 ships format reference encoder/decoder (`streaming_kaleidoscope.py klsb`,
  `klsb-verify`, `klsb-bench`) and the C `klsb_bench` microbenchmark to prove
  the decode rate; kernel fusion is a follow-up.

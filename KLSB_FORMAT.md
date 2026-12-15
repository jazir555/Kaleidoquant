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

- Almost every element satisfies `lw ∈ [ll, lh]` (lexicographic bounds from
  the Q4 block). Rare boundary elements fall *outside* by a few lex units
  (the fp16-rounded stored scale shifts the window vs quantize-time); those
  are handled by the absolute-value escape pool below, Q12H `eval[]`-style.
- The in-window offset `Δ = lw − ll` fits in 16 bits always (lex space is
  16-bit), in 8 bits for ~89–92 % of elements.
- Given the Q4 GGUF a decoder derives the window on the fly (~6 integer ops);
  the only stored correction is that offset.

## 2. Reconstruction (integer-only, mandatory math)

For each 32-element Q4 group: `d4` (fp16 scale), `q ∈ [-8, 7]`.

```
lo = (q - 0.5) * d4        hi = (q + 0.5) * d4        (exact in float32)
ll  = lex(bf16_ceil(lo))    // smallest BF16 >= lo
lh  = lex(bf16_floor(hi))   // largest  BF16 <= hi    (encode-time statistics only)
lw  = lex(bf16(w))          // exact original value
off = lw - ll               // in-window: 0..65535; rare boundary elements: negative
```

Escape rule (encoder): an element is **escaped** iff `off ∉ [0, 255]`.
Escaped elements store their **absolute BF16 bits** (u16) in the pool — this
covers both wide in-window offsets and the rare out-of-window elements
(off < 0 or off > window width) uniformly, with no sentinel ambiguity.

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
lo[n_elems]                u8 each   low byte of Δ (meaningless for escaped elems)
bitmap[32 * n_blocks]      u8 each   per 256-block bitmask; bit i (MSB-first
                                     within each byte, numpy packbits order) is
                                     set <=> element i is escaped (Δ ∉ [0,255])
index[4 * n_blocks]        u32 each byte offset (relative to hi_off) of the
                                     block's hi slice; padding to 4 B before it
hi[...]                    u16 each  absolute BF16 bits of escaped elements, in
                                     element order, exactly hi_bytes/2 of them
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
        if esc_bits[i]:
            bf16 = hi_u16[index[b]/2 + rank(i)]          // absolute value (pool)
                where rank(i) = popcount(esc_bits[:i])
        else:
            lw  = ll[256*b+i] + lo[256*b+i]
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

Per 256-elem block: `lo` 256 B + bitmap 32 B + index 4 B + pool ≈ 46–58 B
(2 B per escaped element, ~9–11 % escape rate)
≈ 338–350 B/block ≈ **1.32–1.37 B/elem**. Full-model sidecar as built:
**72.9 GB for 55,495,294,976 elements (1.31 B/elem)**, of which the escape
pool is 9.62 GB (4.81 Gelems escaped) and out-of-window elements total 74
(across all `ssm_beta_alpha` tensors — all handled by absolute escapes).
Vs 103.5 GB for raw BF16 and 45.6 GB for the entropy-coded KAL7 (which
decodes at ~83–121 Melem/s). Standalone scalar C decode measured at
**173 Melem/s (0.35 GB/s decoded, 0.23 GB/s sidecar-read)** with per-group
ll tables — ~1.7× the entropy path; not memcpy-class standalone: the
remaining hot cost is the escape gather, which is exactly what a fused
ggml kernel hides under the matmul, and the O(1) random access / no-state
property is what the runtime needs (see §8). The structural sidecar trades
~27 GB for O(1), integer-only decode with no entropy state machine in the
hot path. Build time for the full sidecar: 694.5 s (C hot loop).

## 7. Verification protocol (the lossless claim)

1. `klsb` build self-test: integer bounds == f64 bounds on 8192 random groups.
2. Encode-time statistics: out-of-window elements (rare; fp16-rounded `d4`
   shifts the window by a few lex units) are counted and reported per tensor
   and routed to the absolute pool — correctness does not depend on them
   being absent, only on the escape mechanism being total.
3. `klsb-verify --exact`: full decode from `.klsb` + Q4 GGUF, byte-compare
   every element against the BF16 reference file; per-tensor CRC-32 recorded
   in the header must match as well. (Verified on the model: 0 mismatches.)

## 8. Runtime integration (implemented)

`vec_dot` for `GGML_TYPE_Q4_0` is patched to `ggml_vec_dot_q4_0_klsb` in
`quants.c` when `KALEIDOSCOPE_KLSB=<file>` is set (activated in
`llama-model-loader.cpp` next to the engram/virtual hooks; `vec_dot_type`
patched to BF16 like engram mode). The kernel reconstructs exact BF16
values on the fly (per-group ll tables + lo/escape assembly into a 16-wide
tmp, then the Q12H-identical c1..c4 FMA tail) — bit-identical logits to
stock BF16 accumulation. `nrc>1` (batched) and ragged rows use the
materialize+stock fallback (`klsb_decode_range` via `acquire_row`);
`get_rows` (embeddings) likewise materializes. **Caveat:** repacking must
be disabled in this mode (`use_extra_bufts` forced off when
`KALEIDOSCOPE_KLSB` is set, `common.cpp`) — the kernel reads raw Q4 blocks.
Measured (this machine, greedy, 64-token gen): **1.3 t/s gen** (ll from a
precomputed global lex-anchor LUT (65536 scales × 16 q values, built at
activation) gathered via split-table byte shuffles — pure integer hot loop,
no floats; Q12H-style scalar escape patch over set bits only, next-block
prefetch). Output byte-identical to the scalar reference kernel. Cycle
profile (sampled rdtsc): lookup 1.3%, reconstruct ~37% + group prologue,
FMA ~30%, fallback never taken, remainder = memory stalls. Token output
matches the BF16 reference except one generic-path near-tie flip (same flip
seen with pure BF16 values through the generic path — accumulation-path
numerics, not value errors). Standalone scalar decode measured separately
at 173 Melem/s (0.35 GB/s decoded) with the C `klsb_bench` tool
(`--verify` byte-compare included).

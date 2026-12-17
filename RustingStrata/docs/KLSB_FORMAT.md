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
- **v2 (legacy, fully readable):** interleaves those streams into one
  256-element record stream plus a `u64` index. `klsb_tool build --v2` and
  `klsb_tool convert --v2` still emit v2 bit-for-bit as before; `verify`,
  `info`, `Klsb::open`, and CPU decode keep supporting v2.
- **v4 (current default):** q==0-aware compact records. Q4 q nibbles == 0
  (centered `qn == 8`, i.e. `q == 0`) are the base escape set and are derived
  from the paired Q4_0 GGUF at decode time; the 32-byte bitmap and duplicated
  `lo` bytes for q==0 escapes are removed. A sparse exception table carries
  the rare non-q==0 out-of-window/cross-sign escapes. Records are packed as
  `exc_pos[u8] | lo_compact[i8] | pool[u16]` (or the explicit-bitmap compact
  mode for sidecar-only conversions). Entry flag bit1 selects an optional
  deterministic compact escape-pool payload (`--compact-pool` in the Rust tool
  and parent Python encoder; default v4 remains raw `u16` and all readers
  auto-detect the flag). `klsb_tool build` and the parent Python
  encoder default to v4; v4 indexes choose per-tensor `u32` offsets when the
  record stream fits in 4 GiB and fall back to `u64` for tensors such as
  `per_layer_token_embd.weight`. `klsb_tool verify`/`info`, `Klsb::open`, and
  all CPU hot paths read both v2 and v4 (including compact-pool/bitmap
  variants). GPU kernels still consume v2 record layouts; the host-side v4
  upload helpers and expected GPU layout are documented in §8 as a
  kernel-side follow-up.
- **Experimental v3 note:** the historical v3 magnitude/bits-space prototype
  in `kaleido_accel.c` was replaced by the v2-compatible lex-delta encoder and
  the v4 q==0-aware encoder (`klsb_encode_chunk_v4`). Do not use stale v3
  artifacts; `Klsb::open` accepts only v2 and v4.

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

**v2 encoder:** an element is **escaped** iff `off` is outside `[0, 255]`:

- `off < 0` (the fp16-rounded stored `d4` shifts the window by a few lex
  units, so a rare boundary element falls below `ll`), or
- `off > 255` (wide in-window offset).

**v4 encoder:** the base escape set is every real element whose Q4 nibble is
`qn == 8` (i.e. `q == 0`, the centered zero bucket; `q=qn-8`). These elements
almost always have `off > 255` because the q==0 window crosses the lex gap at
zero, which is why v2's 8.67% escapes were almost exactly the q==0 set. v4
additionally escapes any non-q==0 element whose `off` is outside `[0, 255]`
**or** whose anchor-signed reconstruction would cross the sign boundary
(`anchor >= 0x8000` signed BF16 and `off > (anchor & 0x7fff)`), storing those
positions in the sparse exception table and their absolute `u16` in the pool.
Escaped elements always store their **absolute BF16 bits** (`u16`), in
ascending element order over the combined `q0 ∪ exception` escape set. There
is no sentinel value: the derived Q4 escape mask, exception positions, and
pool rank fully select escaped elements. `lh` is used only for encode-time
statistics; correctness relies only on the escape mechanism being total.
q==0 elements whose offset happens to be in `[0,255]` (tiny/zero scales) are
still escaped and stored absolutely in v4, which keeps reconstruction exact.

For padded elements past `n_elems`, v4 writes a zero compact-`lo` slot (the
element is non-escaped and consumes one `lo` slot in the 256-position block);
v2 writes `lo = 0` and clears bitmap bits; decoders must not consume padded
outputs.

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

### Decode (v4 q==0 compact mode)

For block `b`, derive `q0_mask` from the paired Q4_0 nibbles: real local
elements with `qn == 8` are marked escaped; padded positions are non-escaped.
With `n_q0 = popcount(q0_mask)` and record length `L`:

```
Δ = L - 256 - n_q0
require Δ >= 0 and Δ even
n_exc = Δ / 2
require n_q0 + n_exc <= 256
rec = exc_pos[n_exc] | lo[256 - n_q0 - n_exc] | pool[2 * (n_q0 + n_exc)]
exc_pos: strictly ascending u8 local residues, all qn != 8 and < real_in_block
esc_bits = q0_mask | bits(exc_pos)
for local i in 0..real_in_block:
    escaped = bit(esc_bits, i)
    if escaped:
        bf16 = pool_u16[next escape rank]      // absolute bits, ascending escapes
    else:
        delta = lo[next non-escaped rank]      // compact u8
        anchor = bf16_ceil_bits((q - 0.5) * d4)
        mask = -(anchor >> 15)
        bf16 = anchor + ((delta ^ mask) - mask)
```

The decoder hot path expands compact `lo` per 16-lane half with a 256-entry
`pshufb` plan indexed by the two escape-mask bytes and patches escape values
with the q12h reference one-hot `vpblendvb` loop (each set bitmap bit
broadcasts its absolute `u16` pool entry against a one-hot 256-bit mask; no
shuffle-plan density branch or scalar fallback); a zero-mask half skips the
patch. No per-block bitmap is stored in q0 mode.

### Compact escape-pool payload (entry flag bit1)

When `field3 & 2` is set, each non-empty pool is replaced by a deterministic
lossless split sign/high-7/low payload:

```
hdr[u24 le] = n_esc (9 bits, 1..256)
            | width (3 bits, 0..7) << 9
            | base_hi7 (7 bits, 0..127) << 12
            | reserved (5 bits, 0)
sign_bits[ceil(n_esc/8)]          // bit i = (pool[i] >> 15) & 1, LSB-first
hi7_delta_bits[ceil(n_esc*width/8)] // delta_i = hi7_i - base_hi7, width bits LSB-first
low_bytes[n_esc]                  // pool[i] & 0xff verbatim
```

`hi7_i = (pool[i] >> 8) & 0x7f`, `base_hi7 = min(hi7)`, and
`width = bit_length(max(hi7) - base_hi7)` (0 when all equal); decode
`pool[i] = (sign_i << 15) | ((base_hi7 + delta_i) << 8) | low_i`. A zero-escape
pool emits zero payload bytes (no header). In q0 mode the pool begins at the
fixed prefix offset `256 - n_q0`, so `n_esc` in the header recovers
`n_exc = n_esc - n_q0`; record length is
`(256 - n_q0) + compact_pool_len(n_esc)`. In bitmap mode `n_esc` must equal
the bitmap popcount; pool starts at `288 - esc` and record length is
`(288 - esc) + compact_pool_len(esc)` (0 payload bytes when `esc == 0`).
`compact_pool_len(n, w) = 0 if n == 0 else 3 + ceil(n/8) + ceil(n*w/8) + n`.
Validation rejects reserved bits, `n_esc` outside `1..=256`, mismatches with
q0/bitmap counts, non-canonical/truncated payload lengths, `base_hi7 + delta >
127`, and non-empty payloads for zero escapes. All Rust, parent Python, and C
encoders/decoders share this exact layout; default v4 (bit1 clear) is
unchanged and files are auto-detected from entry flags.

### Decode (v4 explicit-bitmap compact mode)

Entry flag bit 0 (`field3 & 1`) selects the sidecar-only conversion mode, where
the escape set cannot be derived from Q4 because the converter only had the
old v1/v2 sidecar. Each record is:

```
rec = bmp[32] | lo[256 - esc] | pool[2 * esc]      // length 288 + esc
```

`bmp` is the 256-bit MSB-first escape bitmap (`esc = popcount(bmp)`), all
bits beyond `real_in_block` are zero, `lo` contains only non-escaped bytes in
ascending local order, and `pool` contains absolute `u16` values in ascending
escape order. Decode uses the same compact-lo/escape-patch kernel as q0 mode;
`klsb_tool convert` defaults to this mode (with `u32` index where safe).

`ll` is recomputed from the paired Q4_0 GGUF block with the same bounds math
as the encoder. Every element is O(1) random-accessible; no floating-point
arithmetic is required on decode except widening the fp16 scale to float32
(equivalently integer bit operations). The canonical runtime hot path keeps
`ll` in split-byte LUTs indexed by the fp16 scale bits and the 16 nibble
values.

## 3. File layout

### Header and entries (v1, v2, v4)

```
offset 0:  "KLSB"            4 bytes
           version           u32       (1 = v1 historical, 2 = v2 legacy, 4 = v4 current)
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

### v4 data layout (current default)

Same header/entry framing (`version = 4`), with per-tensor index width and
record mode in the previously reserved entry fields:

```
field0 = rec_off
field1 = idx_off
field2 = idx_width          (4 or 8; u32 when rec_bytes <= 0xFFFF_FFFF, else u64)
field3 = flags              (bit0: 0 = q0-derived compact records,
                                    1 = explicit-bitmap compact records;
                              bit1: 0 = raw u16 escape pool,
                                    1 = compact escape-pool payload)
field4 = rec_bytes
field5 = crc32 (low 32 bits)
idx[b] = u32 or u64 byte offset of record[b] relative to rec_off
```

Record modes (both tightly packed, descending/ascending rules as above):

```
q0 mode:      exc_pos[n_exc] | lo[256 - n_q0 - n_exc] | pool
              raw pool:      u16[n_q0+n_exc];  record_len = 256 + n_q0 + 2*n_exc
              compact pool:  compact_pool(n_q0+n_exc); record_len = (256 - n_q0) + plen
bitmap mode:  bmp[32] | lo[256 - esc] | pool
              raw pool:      u16[esc];         record_len = 288 + esc
              compact pool:  compact_pool(esc); record_len = (288 - esc) + plen
```

`plen` is the compact payload length from the decode section above (0 for
empty pools). `n_q0` is derived from Q4 q nibbles == 0 over real elements;
raw-pool `n_exc` is recovered from the record length and `n_q0`, while
compact-pool `n_exc = n_esc - n_q0` comes from the 3-byte pool header. Compact
and raw records share the same prefix before the pool (`256 - n_q0` in q0
mode, `288 - esc` in bitmap mode). The record stream must be
contiguous (`idx[0] == 0`, `idx[b+1] == idx[b] + record_len(b)`, final end ==
`rec_bytes`). For typical weights `n_q0 ≈ 8.67%` of elements, `n_exc` is
negligible (~tens of elements model-wide), giving about **278 B/block** vs
**332 B/block** for v2 (-16% record); with `u32` index on tensors below 4 GiB
the index drops from 8 to 4 B/block (-11% slot), while tensors whose stream
exceeds 4 GiB (`per_layer_token_embd.weight`) stay on `u64` per-tensor.
`klsb_tool build`/parent encoder write q0 mode; `klsb_tool convert` writes
bitmap mode (it has only the old sidecar, not Q4) and keeps `--v2` for the
historical v1->v2 rewrite. `--compact-pool` opts into flag bit1 for q0 build
or bitmap convert. Alignment/order rules use `idx_off + idx_width * n_blocks`
for the next tensor cursor.

### v2 data layout (legacy, fully readable)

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
O(entries) metadata/structural only (header/entries, version/index-width/frame
flags, Q4_0 tensor name/dims/element/block/byte-length match, index/record
ranges, bounds and overflow; subset sidecars allowed), completing in
milliseconds on the 73.8 GB Qwen4 sidecar. Runtime CPU access resolves each
v2 block with index/contiguity/bounds/framing checks and caches that exact
block as validated in an atomic per-entry bitset so repeated decode/dot calls
skip repeated popcount/bounds work; v4 records are validated against the Q4
q==0 derivation (or bitmap framing in bitmap mode) and panics with
tensor/block/offset context on malformed data instead of falling back to zero
reconstruction. Host upload helpers (`Klsb::validated_block_range`,
`validated_block_range_with`, `validated_block_range_q4`,
`validated_block_spans`, `validated_block_record`, `KlsbSlice::block_geometry`
/ `Klsb::slice_geometry`) validate v2 and v4 q0/bitmap/compact-pool records
and can rebuild the rebased per-block index at u32 or u64 width (u32 only for
v4 and only when every rebased offset fits); v2 and v4 q0-mode record
validation require the paired Q4_0 slice for q0 records. The existing GPU
backends are not yet wired to the v4 helpers and still upload v2 layouts (see
§8).
`Klsb::validate_deep_against` / `KLSB_FULL_VALIDATE=1` (about 106 s cold on the
73.8 GB v2 sidecar; optional) streams every index/record framing, and
`klsb_tool verify` streams full verification for both v2 and v4 (including
bitmap-mode v4). `Klsb::validate_metadata_against` exposes the metadata-only
check for tests and tools.

Alignment and ordering rules used by the writer (`src/bin/klsb_tool.rs`):

- Tensors are encoded in Q4_0 GGUF file order (or selection order for
  `--only`).
- Each tensor's record stream starts at `rec_off = align_up(cursor, 8)`.
- Its index stream starts at `idx_off = align_up(rec_off + rec_bytes, 8)`;
  padding between records and index is zero.
- The next tensor starts at `idx_off + idx_width * n_blocks` (no trailing pad
  after the index; its record start is 8-aligned). `idx_width` is 8 for v2
  and 4 or 8 for v4.
- Blocks are 256 elements; `n_elems` is a positive multiple of 32 (Q4_0
  group). The final block may be short (`n_elems % 256 != 0`); v2 records
  carry the fixed 288-byte prefix with zero padding, while v4 records include
  one zero compact-`lo` slot per padded position so the block still has 256
  logical positions.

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

- Per 256-element record: v2 has `lo` 256 B + bitmap 32 B + pool ~44.4 B (at
  the measured 8.67 % escape rate ≈ the q==0 set) = **~332.4 B/block**, plus
  8 B/block of `u64` index and alignment: about **1.32–1.37 B/elem**. The v1
  layout's `u32` index is 4 B per block; v1 full-model sidecar as built was
  **72.9 GB for 55,495,294,976 elements (1.31 B/elem)**, of which the escape
  pool was 9.62 GB (4.81 Gelem escaped).
- v4 q0-aware compact target: `lo` 256 − ~22.2 = ~233.8 B + pool ~44.4 B =
  **~278 B/block** (no bitmap; -16 % record), with a sparse exception table for
  the ~74 out-of-window non-q0 elements model-wide and cross-sign edge escapes.
  Per-tensor `u32` index (4 B/block on tensors whose record stream ≤ 4 GiB;
  `per_layer_token_embd.weight` falls back to `u64`) gives ~**-11 % slot** on
  ordinary tensors. Byte-estimate on the reference model: ~60–62 GB records +
  ~0.6–0.9 GB mixed index vs 73.8 GB v2, before alignment.
- Compact escape pool (v4 flag bit1, `--compact-pool`), measured on real slice
  `blk.0.ssm_beta_alpha.weight` (131,072 elems, 512 blocks, 23,817 escapes,
  raw pool 47,634 B): compact pool **36,190 B (-24.0 % pool)**, q0 record
  stream 154,907 → **143,463 B (-7.4 %)**, sidecar 157,216 → **145,768 B
  (-7.3 %)** vs raw v4 and 181,832 B v2 (**-19.8 %**). Rust-tool and parent
  Python compact outputs were byte-identical (SHA-256 match) on this slice and
  each verified the other's file exact; C vs numpy compact encoder outputs are
  byte-identical. Recommendation: keep default v4 raw for maximum decode
  simplicity, opt into bit1 when record bytes matter; compact decode costs a
  per-block pool split (~n*10 integer ops) and decodes into a u16 scratch
  before the same branchless escape patch.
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

Bits-space *reconstruction* of an existing v2/v4 lex-delta sidecar is a
kernel optimization only: the LUT stores BF16 anchor bits and the kernel
computes `bits = anchor + (delta ^ mask) - mask` with `mask = anchor >> 15`
for the same lex delta and escape mask. It produces identical output without
changing the format. The experimental v3 coder in `kaleido_accel.c` was
replaced by a v2-compatible `klsb_encode_chunk` and `klsb_encode_chunk_v4`
(despite the historical comment in §1); RustingStrata still accepts only v2
and v4.

## 8. Runtime integration notes (RustingStrata)

- **CPU** (`src/klsb.rs`, `src/model.rs`, `src/cpu_moe.rs`): exact dot for
  dense matvec/matmul and prefill, exact rows for `token_embd` and
  `per_layer_token_embd` (embedding/PLE), and exact MoE expert wrappers
  (`experts`, `expert_rows*`, `DecodeExpertScratch`, `MultiExpertScratch`).
  This overrides the Q8_K/FMA `--fast-cpu` kernels when a sidecar entry is
  present. x86_64 has AVX2 fast paths (split-byte anchor LUT, cached record
  reconstruction, fused decode-and-dot, BF16 activation rounding) with scalar
  fallbacks; other targets use the scalar path. v4 has AVX2 reconstruction and
  fused-dot paths using a 256-entry compact-`lo` shuffle plan plus the q12h
  reference one-hot `vpblendvb` escape patch, and a direct
  `Klsb::reconstruct_bf16_into` API that writes BF16 `u16` bits without an
  intermediate f32 row. Records, Q4 groups, and index entries are prefetched
  32 blocks ahead (`_mm_prefetch`). Aligned fused-dot kernels detect a
  provably-safe plain path per block (all Q4 scales normal finite ≥ `0x0400`,
  escape pool values zero or normal finite ≥ `0x0100`, activations zero or
  normal finite ≥ `2^-109` so products cannot be subnormal/NaN) and run plain
  `mul_ps`/`add_ps`; zero/subnormal/Inf/NaN scales, escapes, or activations
  fall back to the existing exact `accum8_safe_avx2`/`accum16_safe_avx512`
  path, preserving bit-exact subnormal/sign/NaN behavior (tested fast vs safe
  vs scalar for v2/v4 normal, subnormal-escape, and zero-scale blocks). v2
  per-block validation is cached in an atomic bitset after first exact
  validation so repeated token decode/dot calls skip redundant
  bounds/popcount framing work. Mixed layers work: tensors without a sidecar
  entry keep the ordinary kernels.
- **Sidecar mmap policy:** `Klsb::open` maps the sidecar read-only, advises
  Linux mappings with `madvise` huge-page/random/dont-dump hints (no-op on
  other platforms), and registers the mapping bytes with
  `weights::sidecar_mapped_add` / `weights::sidecar_mapped_bytes` so
  `weights::fits_ram` and preload policy account for the ~74 GB sidecar
  alongside GGUF model mappings; `Klsb::drop` releases the count.
- **Tensor slices:** row sub-views (`attn_qkv_gate`, `hc_*_down_inject`,
  expert slices) resolve their flat `elem_base` through `Klsb::match_slice`;
  slice boundaries must align to Q4_0 rows.
- **CUDA/HIP/Vulkan** (`src/cuda/kernels.cu`, `cuda/mod.rs`, `hip/mod.rs`,
  `vulkan/mod.rs`, `vulkan/shaders/klsb*.comp`, `expert_cache.rs`,
  `gpu_model.rs`, `gpu_model/prefill.rs`): current kernels still consume v2
  record layouts, and the GPU backends are not yet wired to the new v4 host
  helpers. The host-side helpers now accept v4 so the kernel-side follow-up
  can consume q0/bitmap/compact-pool records and mixed u32/u64 indexes:
  `Klsb::validated_block_range_with` / `validated_block_range_q4` validate a
  block range (passing the paired Q4_0 slice for q0 mode), return the record
  slice/bounds (`rec_start`, `rec_end`, `rec`), original `idx_width`,
  `out_idx_width`, version/mode flags, and a rebased index rebuilt at u32 or
  u64 width; `validated_block_spans` / `validated_block_record` expose
  per-block record offsets and borrowed slices; `Klsb::slice_geometry` /
  `KlsbSlice::block_geometry` compute dense slice `(block_base, block_count)`
  for both versions. **Expected v4 device layout:** each device row's blocks
  are located by the uploaded rebased index of width `out_idx_width` (u32 or
  u64) into the uploaded record stream; q0 mode derives the base escape mask
  from Q4 nibbles `qn==8` and reads `exc_pos[n_exc] | lo[256-n_q0-n_exc] |
  pool`, bitmap mode reads `bmp[32] | lo[256-esc] | pool`, and compact-pool
  (flag bit1) decodes the 3-byte header plus sign/hi7/low planes into u16 pool
  words before applying the same bits-space `anchor + ((delta^mask)-mask)` and
  escape patch as CPU. Record bounds/spans are per-block variable-length, not
  fixed 288-byte frames; device kernels must use the uploaded index (and
  `KlsbBlockRange.version/idx_width/v4_*` metadata) to distinguish layouts.
  v2: `klsb_matvec` for
  dense GEMV/GEMM (`act` 0/1/2), `klsb_gemv_rows` for indexed/shortlist rows,
  `klsb_moe_gemv`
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

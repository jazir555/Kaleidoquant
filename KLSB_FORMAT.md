# Kaleidoscope Structural Bounce — `.klsb` format (v1/v2/v4/v5)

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

## 3. Layout (v1 historical, v2 legacy, v4 current; little-endian)

Header version is 1 (historical streams), 2 (legacy interleaved records),
4 (current q==0-aware compact records; per-tensor `u32`/`u64` index and
flags in entry fields 2/3 as documented below), or 5 (opt-in exact-restore
wrapper: v4 records plus original-header/binding/SHA-256 metadata, see
below; Python `klsb --v5` only).

```
offset 0:  "KLSB" u32 version(=1|2|4) u32 n_tensors u64 data_off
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

### v4 layout (current default; q==0-aware compact records)

Same header/entry framing (`version = 4`). Entry fields:
`rec_off, idx_off, idx_width (4|8), flags (bit0: 0=q0-compact, 1=explicit-bitmap compact; bit1: 1=compact escape-pool payload), rec_bytes, crc32`.
The Q4 q nibbles == 0 positions (`qn == 8`, centered zero bucket) form the
base escape set and are derived from the paired Q4_0 file at decode time, so
the 32-byte v2 bitmap and the duplicated `lo` bytes of q==0 escapes are gone.
A sparse exception table records the rare non-q==0 escapes (out-of-window or
anchor-sign-crossing), and the pool holds absolute `u16` bits for every escape
in ascending element order:

```
q0 record[b]     = exc_pos[u8; nexc] | lo[256 - nq0 - nexc] | pool
                   raw pool:  u16[nq0+nexc];  record_len = 256 + nq0 + 2*nexc
                   compact:   compact_pool(nq0+nexc) (see below)
bitmap record[b] = bmp[32] | lo[256 - esc] | pool      // convert mode
                   raw pool:  u16[esc];       record_len = 288 + esc
                   compact:   compact_pool(esc) or no bytes when esc == 0
idx[b]           = u32 or u64 byte offset of record[b] relative to rec_off
```

### v4 optional compact escape pool (flag bit1)

Entry flag bit 1 (`field3 & 2`) selects the deterministic lossless compact
pool payload emitted by `--compact-pool` (klsb_tool build/convert and Python
`klsb`). Default v4 leaves bit 1 clear and stores the raw little-endian `u16`
pool above. In compact mode, a non-empty pool is encoded per block as:

```
hdr[u24 le] = n_esc (9 bits, 1..256)
            | width (3 bits, 0..7) << 9
            | base_hi7 (7 bits, 0..127) << 12
            | reserved (5 bits, must be zero)
sign_bits[ceil(n_esc/8)]      // bit i = (bf16_i >> 15) & 1, LSB-first per byte
hi7_delta_bits[ceil(n_esc*width/8)]  // LSB-first bitstream, width bits per escape
low_bytes[n_esc]              // bf16_i & 0xff verbatim
```

For each escape `i`, `hi7_i = (bf16_i >> 8) & 0x7f`, `base_hi7 = min(hi7)`,
`width = bit_length(max(hi7) - base_hi7)` (0 when constant), so
`delta_i = hi7_i - base_hi7` fits `width` bits. Reconstruct
`bf16_i = (sign_i << 15) | ((base_hi7 + delta_i) << 8) | low_i`. An empty pool
(`n_esc == 0`) emits zero payload bytes. In q0 mode the pool always begins at
`record_len_prefix = 256 - n_q0`, so the header's `n_esc` recovers
`n_exc = n_esc - n_q0`; in bitmap mode `n_esc` must equal the bitmap popcount.
Record lengths become `(256 - n_q0) + compact_pool_len(n_q0 + n_exc)` (q0) and
`(288 - esc) + compact_pool_len(esc)` (bitmap, `0` payload when `esc == 0`).
Validation rejects reserved header bits, `n_esc` outside `1..=256`, count
mismatches against Q4 q0/bitmap, truncated/non-canonical payload lengths,
`base_hi7 + delta > 127`, and any non-canonical empty payload.

Measured on real slice `blk.0.ssm_beta_alpha.weight` (131,072 elems, 512
blocks, 23,817 escapes, raw pool 47,634 B): compact pool 36,190 B
(**-24.0% pool**), q0 record stream 154,907 → 143,463 B (-7.4%), whole sidecar
157,216 → 145,768 B (**-7.3%**; -19.8% vs v2 181,832 B). Default v4 remains
fully readable; bit-1 files are auto-detected from entry flags.

`idx_width` is selected per tensor: **u32** when the tensor's record stream is
≤ 4 GiB, else **u64** (e.g. `per_layer_token_embd.weight`, 20.48 Gelem, ~22 GB
stream). Sparse exceptions/out-of-window count: only ~74 non-q0 out-of-window
elements model-wide; measured v2 escapes 8.67% were almost exactly the q==0
set. Target size: **~278 B/block** vs **332.4 B/block** for v2 (-16% record),
plus index reduction 8→4 B/block on ordinary tensors (~-11% slot). v2 remains
fully readable (`klsb_tool build --v2` / `convert --v2`, Python `--v2`);
`klsb_tool build` and the Python encoder default to v4. Producers:
`streaming_kaleidoscope.py klsb` (q0 mode, default; `--v2` legacy;
`--compact-pool` opt-in bit1), `klsb_tool build` (q0 mode, default; `--v2`;
`--compact-pool`), `klsb_tool convert` (bitmap compact mode, default; `--v2`
historical v1→v2 rewrite; `--compact-pool` opt-in bit1). Verified on v2:
python `--exact` subset + C `klsb_bench --verify` full model (**all
55,495,294,976 elems bit-exact**); v4 is covered by bit-exact Rust unit tests
for all q values, q==0 escapes, non-q0 exception table, zero-escape blocks,
partial blocks, u32/u64 index paths, compact-pool q0/bitmap/u32/u64 paths,
and v2 dot parity; real-slice Rust tool and Python compact outputs are
byte-identical and cross-verified bit-exact, as are C and numpy compact
encoders.

### v5 exact-restore metadata (opt-in; Python `klsb --v5`)

v5 keeps the v4 record/entry layout byte-for-byte and replaces the 20-byte
header with a 124-byte one plus a metadata block, so the original BF16 GGUF
can be reconstructed bit-for-bit from `Q4_0 GGUF + .klsb` alone (the BF16
file is never read at restore time):

```
offset 0:   "KLSB" u32 version(=5) u32 n_entries u64 data_off
            u8 q4_binding[32]         // SHA-256 structural binding of the Q4
                                      // GGUF (name/type/dims + all tensor data,
                                      // header-order walk; same as the KAL7
                                      // binding but full 32 bytes)
            u8 orig_bf16_sha256[32]   // SHA-256 of the entire original BF16 file
            u64 orig_hdr_len          // raw bytes of the original GGUF header
            u64 orig_data_start       // original header's aligned data start
            u64 pad_manifest_len
            u64 orig_file_size        // original file length (post-tensor tail)
            u32 flags, u32 reserved   // both 0
then:       orig_hdr_bytes[orig_hdr_len]        // verbatim [0, header_end)
then:       pad manifest: u32 count, then count × (u64 offset, u32 len, bytes)
            of every non-zero run in header pad / inter-tensor alignment gaps /
            trailing bytes (empty in practice — alignment padding is zero)
then:       n_entries v4-format entries; records start at data_off (256-aligned)
EOF:        u8 sidecar_sha256[32]      // SHA-256 over [0, records_end), KAL7-style
```

`streaming_kaleidoscope.py klsb-restore Q4 GGUF v5.klsb -o out.gguf` verifies
the sidecar trailer, the Q4 binding (fail-fast before any decode), per-tensor
CRCs, and the restored whole-file SHA-256 against `orig_bf16_sha256`, then
reports byte-identity. Ineligible tensors (1-D norms, non-BF16, `dims[0] % 32
!= 0`) are copied verbatim from the Q4 file at their original offsets; the
original header bytes are replayed as-is, so metadata ordering and
`general.file_type` are preserved exactly. The build validates name order,
dims, per-tensor type/size agreement between the BF16 and Q4 files, and
non-overlapping monotonic tensor offsets, all fail-fast before any bulk I/O. v5 requires full tensor coverage (no `--only`); v1–v4 files are
unaffected and `klsb-verify`/`klsb-bench` auto-detect v5. Build cost: the
BF16 SHA-256/pad walk is folded into the encode loop as one in-order pass
(the emitted records are byte-identical to the v4 writer); only the Q4
binding pass is extra. Restore hashes inline while writing when the output
is strictly sequential (no pad patches); otherwise it falls back to a
read-back pass.

## 4. Decode

v2 records:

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

v4 q0 mode derives `esc_bits` as `q0_mask | bits(exc_pos)`; raw-pool
`n_exc = (record_len - 256 - nq0)/2` is recovered from the record length, and
non-escaped bytes are consumed from the compact `lo` stream in ascending
element order. With flag bit1, the pool header at `256 - nq0` supplies
`n_esc` (so `n_exc = n_esc - nq0`) and decodes the split sign/hi7/low payload
into the same absolute `u16` escape sequence before element decode. Escaped
elements take absolute `u16` values from the pool in ascending escape order.
v4 bitmap mode reads `bmp[32]` and uses the same compact-lo/pool tail. The CPU
hot path reconstructs with the anchor-bit formula
`bits = anchor + ((delta ^ mask) - mask)`, `mask = anchor >> 15`, expanding
compact `lo` via a 256-entry `pshufb` plan and patching escapes with one-hot
`vpblendvb` masks per set bitmap bit (no shuffle-plan density split/scalar
fallback); provably-normal blocks (normal scales/pool values/activations) take
a plain multiply/add fast path while subnormal/zero/NaN/Inf inputs keep the
existing exact safe-accumulation path (verified bit-identical on both v2 and
v4). Records/Q4/index are prefetched 32 blocks ahead.

`ll` (and anchor bits) are recomputed from the paired Q4 GGUF (same
`_klsb_bounds` math as the encoder). Every element is O(1) random-accessible:
v2 `lo` at `lo_off + i`, bitmap at `bmp_off + 32*(i/256)`, hi slice located by
one index lookup; v4 uses the block start from the u32/u64 index plus the
compact streams described above.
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

Per 256-elem block: v2 `lo` 256 B + bitmap 32 B + pool ~44.4 B at the measured
8.67% escape rate (the q==0 set) = **332.4 B/block**; v4 removes the 32-byte
bitmap and the ~22.2 redundant `lo` bytes for q==0 escapes, leaving
**~278 B/block** plus negligible sparse exception entries (-16% record); mixed
u32/u64 index adds 4 B/block on ordinary tensors (-11% slot) and 8 B/block
only for >4 GiB streams. Optional compact pool (flag bit1): measured on real
slice `blk.0.ssm_beta_alpha.weight` pool 47,634 → 36,190 B (-24.0%), record
154,907 → 143,463 B (-7.4%), sidecar 157,216 → 145,768 B (-7.3%; v2 slice
181,832 B). v1 per 256-elem block: `lo` 256 B + bitmap 32 B +
index 4 B + pool ≈ 46–58 B (2 B per escaped element, ~9–11 % escape rate)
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
Measured (this machine, greedy, 64-token gen, `-t 12`): **1.3–1.5 t/s**
(prompt/gen; v1 kernel 1.3/1.2). Current kernel (v2 records): ll from
precomputed **split byte LUTs** (65536 scales × 16 q, lo/hi bytes built at
activation) gathered with 2 pshufb per 16 elems; lex→bf16 via
srai/sub/blendv; escapes patched **in-register** with one-hot blendv masks
(no tmp store/patch/reload); records prefetched **32 blocks ahead** on both
remaining streams (sidecar + Q4). Sampled rdtsc profile (v1-stream kernel):
lookup 1.4%, reconstruct ~34% + group prologue, FMA 32%, fallback never
taken, remainder = page-fault/TLB stalls — after the ALU cuts above
(measured ≈0 gain from gather/blend alone), the residual cost is fault
latency across the 102 GB Q4+sidecar footprint on 32 GB RAM, which is why
v2 collapses 5 fault streams to 2. Output byte-identical to the v1-stream
kernel (`klsb_vec6.log`); matches the BF16 reference except one
generic-path near-tie flip (same flip seen with pure BF16 values through
the generic path — accumulation-path numerics, not value errors).
Standalone scalar decode (`klsb_bench`, v2): **166 Melem/s (0.33 GB/s
decoded)**, full-model `--verify` bit-exact as above.

**Bits-space reconstruction (current kernel, v2 sidecar unchanged):** the
LUT stores bf16 anchor *bits* rather than lex anchors, and the fused kernel
reconstructs exact BF16 bits with `bits = anchor + (Δ^mask) - mask`,
`mask = anchor>>15` (Δ is still v2's lex-space Δ, 9% escapes). This removes
the srai/sub/blendv lex→bits unlex chain; output is IDENTICAL. Measured
**Prompt 1.5 / Generation 1.6 t/s** vs 1.4/1.5 for the lex-unlex kernel.
Anchor experiments that did NOT work (measured, reverted): bits-space Δ
from window-bottom anchor (57% escapes — sign-split), inner-edge anchor
(14% — q=0 spans both signs), center anchor (14% — same zero crossing),
per-32-group midpoint anchor (100% — a Q4 block spans q=-8..7, lex span
~31,400). The lex gap at zero makes per-element q-indexed anchors
mandatory; progressive-Q8 anchors add a second mixed-radix decode stage
(83–121 Melem/s/thread) that erases their byte savings.

**Cross-check (deleted artifact):** packing the same weights as
single-stream Q12H blocks measured Prompt 2.4 / Generation 2.8 t/s with
identical tokens — but that format does not use the Q4 file as the loaded
primary, so it was rejected for this runtime (artifact removed). Within
the pair architecture, two recodings were measured and reverted:
bits-space Δ from the window-bottom anchor (sign-split deltas → 57%
escapes) and an affine anchor `llm8+(q+8)*step` (lex steps vary 16→512
across binades within a group → escape blowup past 100 GB). The v2
lex-Δ coding above is retained. Generic OS-level caching on top of KLSB
(dense pinning, expert segment cache) measured neutral-to-harmful and
is off by default.

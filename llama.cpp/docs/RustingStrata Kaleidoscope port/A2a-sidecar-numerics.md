# A2a - KLSB sidecar format (v6), numerics contract, optimization inventory, llama.cpp portability

Audit of `RustingStrata` (read-only reference) against the inputs listed in the task.
Everything below is derived from code, not from `KLSB_FORMAT.md` (which is stale for v6, see §1.10).
Citations are `path:line` relative to the workspace root. No source was edited, nothing was built.

## 0. Inputs and evidence

Files actually read for this report:

- `EXACTNESS.md` (full), `KLSB_FORMAT.md` (full, treated as untrusted for v6).
- `RustingStrata/src/klsb.rs` (9,128 lines - the header says 8292 in the task, the file on disk is 9128), `klsb/packed.rs` (1252), `klsb/experts.rs` (1063), `klsb/ent.rs` (407), `quant/mod.rs`, `quant/tables.rs`, `quant/tq_lut.rs`, `ops.rs`, `weights.rs`, `config.rs`, `build.rs`.
- `RustingStrata/src/cuda/kernels.cu` (grep + targeted reads).
- `llama.cpp/ggml/src/ggml-cpu/engram.h`, `engram.c`, `engram_klsb_msvc.c`, `quants.c`, `ggml/src/ggml-cuda/klsb-cuda.cuh`.

Real-file cross-check (read-only byte read of `Qwen4-35B-A3B-engram.v4.klsb`, the name is historical):

```
magic=KLSB ver=6 nent=557 data_off=58112
entry0: name=blk.0.ffn_gate_exps.weight nd=3 flags=0 nelems=268435456 dims=2048,512,256
        f0=58112 f1=264385432 f2=4 f3=6 f4=264327316 crc=2927443019
entry1: name=blk.0.ffn_up_exps.weight   ... f2=4 f3=6 f4=263280079
entry2: name=per_layer_token_embd.weight nd=2 nelems=20480458752 dims=128,160003584
        f0=536054120 f1=20358925920 f2=8 f3=6 f4=19822871793
```

This matches the code exactly: version 6 (`klsb.rs:240`, `klsb.rs:2504`), `f2` = index width 4 for the 264 MB record streams and 8 for the 19.8 GB PLE stream (`klsb.rs:259-261`), `f3 = 6` = compact-pool bit1 | q-width bit2 (`klsb.rs:247-249`, `klsb.rs:2541-2544`).

---

# 1. Complete v6 sidecar format spec (derived from code)

All integers little-endian. A file is a 20-byte header followed by `n_tensors` variable-size entries, followed by the per-tensor record and index streams at absolute offsets given by the entries (`klsb.rs:2493-2588`).

## 1.1 File header (20 bytes)

| off | type | field | rules | source |
|---|---|---|---|---|
| 0 | `[u8;4]` | magic `"KLSB"` | exact match required | `klsb.rs:237`, `klsb.rs:2500-2502` |
| 4 | `u32` | version | one of 2, 4, 6 | `klsb.rs:238-240`, `klsb.rs:2503-2505` |
| 8 | `u32` | n_tensors | entry count; capacity clamp 4096 | `klsb.rs:2506`, `klsb.rs:2510` |
| 12 | `u64` | data_off | must be `<= mmap.len()` (only an upper bound; entries carry absolute offsets) | `klsb.rs:2507-2508` |

`HEADER_BYTES = 20` (`klsb.rs:241`).

## 1.2 Entry table

Each entry is variable size (`klsb.rs:2513-2532`):

```
u16 name_len
u8  ndim
u8  flags            -- ignored by the reader (`let _flags = ...`, klsb.rs:2516)
u64 n_elems
u64 dims[ndim]
u64 f0, f1, f2, f3, f4
u64 crc32            -- stored u64, used as u32 (`crc32: crc as u32`, klsb.rs:2571)
u8  name[name_len]   -- UTF-8, must be unique (`klsb.rs:2529-2532`)
```

Entry size = `60 + 8*ndim + name_len` (4 + 8 + 8*ndim + 6*8 + name).

Field meanings (`klsb.rs:2564-2581`):

| field | v2 | v4 / v6 | evidence |
|---|---|---|---|
| `f0` | `rec_off` (record stream) | `rec_off` | `klsb.rs:2568` |
| `f1` | `idx_off` (index array) | `idx_off` | `klsb.rs:2569` |
| `f2` | must be 0 | index width, 4 or 8 | `klsb.rs:2533-2535`, `klsb.rs:2549-2551`; v2 rejection `engram_klsb_msvc.c:113` |
| `f3` | must be 0 | flags: bit0 bitmap mode, bit1 compact pool, bit2 v6 q-width | `klsb.rs:247-249`, `klsb.rs:2536-2548` |
| `f4` | `rec_bytes` | `rec_bytes` | `klsb.rs:2570` |
| crc | CRC-32 of reconstructed BF16 bytes; 0 = absent | same | `klsb.rs:2571`, `klsb.rs:5788-5794` |

Derived per entry:

- `nblocks = ceil(n_elems / 256)` (`klsb.rs:242`, `klsb.rs:2556`).
- Index span `[f1, f1 + nblocks*idx_width)` (`klsb.rs:2557-2558`); record span `[f0, f0 + f4)` (`klsb.rs:2559`); both must lie inside the file (`klsb.rs:2560-2563`).
- v2 index is always 8 bytes (`klsb.rs:2641`); v4/v6 use `f2`, and a u32 index requires `f4 <= u32::MAX` (`klsb.rs:2552-2554`). The encoder picks `4` when `rec_bytes <= u32::MAX`, else `8` (`v4_idx_width_for`, `klsb.rs:259-261`).

Version-specific flag rules (`klsb.rs:2533-2548`):

- Unknown flag bits are rejected; the error text documents bit0/bit1/bit2 (`klsb.rs:2538-2539`).
- v6: bit2 **must** be set, bit0 **must** be clear, bit1 **must** be set (`klsb.rs:2541-2544`) - i.e. `f3 == 6` in practice (any other bit is already rejected).
- v4: bit2 must be clear (`klsb.rs:2546`).
- v2: `(idx_width, bitmap, compact, qwidth) = (8, false, false, false)` (`klsb.rs:2549-2551`).

## 1.3 Per-block index and record spans

- The index is an array of `nblocks` unsigned entries (`u32` or `u64` per entry) at `idx_off`; `idx[b]` is the byte offset of block `b`'s record **relative to `rec_off`** (`idx_at`, `klsb.rs:2715-2717`; read helpers `klsb.rs:1766-1776`, `klsb.rs:902-910`).
- `idx[0] == 0` is mandatory (`klsb.rs:3111-3116`, `klsb.rs:937-942`; deep walk `klsb.rs:2453-2457`).
- Monotone non-decreasing: `prev <= cur` and `cur <= next` (`klsb.rs:3117-3131`, `klsb.rs:943-957`); the deep walk additionally requires `idx[b] == running cur`, i.e. records back to back with no gaps or overlaps (`klsb.rs:2451-2457`).
- For the last block, `next = rec_bytes` (`klsb.rs:3110`, `klsb.rs:932-936`, `klsb.rs:880`); `next <= rec_bytes`, and the end must be inside the record slice (`klsb.rs:800-852`, `klsb.rs:948-970`).
- Every record is validated when its span is resolved lazily; the result is memoized per block (`klsb.rs:2736-2759`, `klsb.rs:2766-2805`).

## 1.4 Record layouts by mode

One record always covers 256 elements (the last block may be short: `real_in_block = min(256, n_elems - 256*b)`, a multiple of 32 - `klsb.rs:1804-1813`, `klsb.rs:1013-1018`). Elements are local positions 0..255; the escape bitmap is MSB-first within each byte: local `i` -> byte `i>>3`, bit `7-(i&7)` (`klsb.rs:1779-1786`).

### v2 (`klsb.rs:243`, `klsb.rs:485-491`, `klsb.rs:1037-1041`)

```
[ escape bitmap 32 B ][ lo bytes 256-esc ][ pool u16 LE; esc ]
length = 288 + 2*esc = REC_FIXED + 2*esc          (REC_FIXED = 32+256, klsb.rs:243)
pool[rank] in ascending local order
```

Record framing is checked against bitmap popcount (`klsb.rs:833-852`).

### v4, explicit-bitmap mode (flag bit0; Q4 not consulted)

```
[ bitmap 32 B ][ lo bytes 256-esc ][ pool ]
```

- Raw pool: `pool u16; esc`, total `32 + (256-esc) + 2*esc` (`klsb.rs:2195-2217`).
- Compact pool (flag bit1): pool payload is the compact encoding of §1.5, zero bytes when `esc == 0` (`klsb.rs:2156-2193`).
- Escape bits beyond `real_in_block` are rejected (`klsb.rs:2178-2186`, `klsb.rs:2202-2210`).

### v4, q0 mode (default; flag bit0 clear)

Base escapes are derived from the paired Q4_0 bytes: nibble `== 8` (the centered zero bucket, `qn == 8`) at low nibble position `g*32+j` and high nibble position `g*32+16+j` (`klsb.rs:1804-1839`). A sparse exception table lists the other escapes.

Raw pool (`klsb.rs:2294-2358`):

```
[ exc_pos u8; n_exc ][ lo bytes 256-q0-n_exc ][ pool u16; q0+n_exc ]
n_exc = (len - 256 - q0) / 2          (klsb.rs:2300-2307)
len   = n_exc + (256-q0-n_exc) + 2*(q0+n_exc)
```

Compact pool (`klsb.rs:2227-2292`):

```
[ exc_pos u8; n_exc ][ lo bytes 256-q0-n_exc ][ compact payload ]
pool payload starts at 256 - q0 = V4_REC_FIXED - q0   (klsb.rs:244, klsb.rs:2228)
n_esc is read from the compact header; n_exc = n_esc - q0    (klsb.rs:2238-2247)
```

Exception positions must be strictly ascending, inside `real_in_block`, and must not duplicate a q0 escape; they are OR-ed into the escape bitmap (`klsb.rs:2263-2286`, `klsb.rs:2315-2338`).

### v6 (flag bit2; always q0 mode + compact pool)

Definition (`klsb.rs:1957-1960`, validation `klsb.rs:1962-2113`):

```
[ nexc u16 LE ][ exc_pos u8; nexc ][ lo packed LSB-first, per-q widths ][ compact pool ]
```

- `nexc <= 256 - q0` (`klsb.rs:1983-1986`); positions strictly ascending, `< real_in_block`, no q0 duplicate (`klsb.rs:1990-2005`).
- `esc_count = q0 + nexc` (`klsb.rs:2006`).
- lo stream: for each group `g` in 0..8 and position `p` in 0..32, width `w = V6_QWIDTH[nibble]` for real groups, `8` for padding positions of a short final block (`klsb.rs:2059-2074`); escape elements consume **0** bits and do not advance the lo write cursor (`klsb.rs:2053-2088`); bits are consumed LSB-first within bytes via a 64-bit accumulator (`klsb.rs:2076-2089`). Non-escape lo bytes are written in ascending local order into `lo_scratch` (`klsb.rs:2085-2086`).
- `pool_start = 2 + nexc + ceil(bitpos/8)` (`klsb.rs:2092`).
- If `esc_count == 0`, `rec.len()` must equal `pool_start` exactly (`klsb.rs:2097-2102`); otherwise the pool is the compact payload and must decode exactly `esc_count` u16 words (`klsb.rs:2103-2106`, `klsb.rs:1903-1945`).

### Length summary

| version/mode | record bytes |
|---|---|
| v2 | `288 + 2*esc` |
| v4 bitmap, raw pool | `32 + (256-esc) + 2*esc` |
| v4 bitmap, compact pool | `32 + (256-esc) + compact_len(esc)` |
| v4 q0, raw pool | `256 - q0 + 2*(q0+exc)` |
| v4 q0, compact pool | `256 - q0 + compact_len(q0+exc)` |
| v6 | `2 + nexc + ceil(sum(widths of non-escapes)/8) + compact_len(q0+nexc)` |

## 1.5 Compact pool payload (v4 flag bit1 and always in v6)

Documented at `klsb.rs:1841-1853`, parsed at `klsb.rs:1855-1945`:

```
hdr[u24 LE] = n_esc (9 bits, 0..256) | width (3 bits, 0..7) << 9 | base_hi7 (7 bits, 0..127) << 12
then: sign_bits[ceil(n_esc/8)]      LSB-first per byte
      hi7_delta_bits[ceil(n_esc*width/8)]  width-bit values, LSB-first
      low_bytes[n_esc]
```

Word reconstruction (`klsb.rs:1933-1943`): `word = sign<<15 | hi7<<8 | low`, `hi7 = base_hi7 + delta` must stay `<= 0x7f`. `n_esc` is the total escape count of the block (q0 + exceptions). Zero escapes = zero payload bytes (`klsb.rs:1848-1849`, `klsb.rs:1855-1858`).

Validation: reserved header bits must be zero (`klsb.rs:1876-1878`), `n_esc` in 1..=256 (`klsb.rs:1882-1883`), `hi7` overflow rejected (`klsb.rs:1937-1940`), payload length must equal the canonical `3 + ceil(n/8) + ceil(n*width/8) + n` (`klsb.rs:1921-1928`), and the decoded count must match the expected escape count (`klsb.rs:1916-1919`).

## 1.6 Per-q lo widths (v6)

`V6_QWIDTH` is indexed by the Q4 nibble `qn` (0..15, i.e. `q+8`), single-sourced in `build.rs:5-18` and included into `klsb.rs:255`:

```
qn:      0  1  2  3  4  5  6  7  8  9 10 11 12 13 14 15
width:   8  6  6  6  6  7  7  8  8  8  7  7  6  6  6  5
```

Pinned literal: `klsb.rs:5828-5833`; CUDA mirror string: `klsb.rs:5832`, `kernels.cu` substitution via `build.rs:17-18`. The Python mirror `_KLSB_V6_QWIDTH` in `streaming_kaleidoscope.py` is golden-checked (`build.rs:7-9`).

## 1.7 v6 decode algorithm, step by step

1. **Resolve entry and block.** From the entry (`rec_off`, `idx_off`, `idx_width`, `nblocks`, `rec_bytes`) read `cur = idx[b]`, `next = b+1 < nblocks ? idx[b+1] : rec_bytes`; the record is `rec[cur..next]` (`klsb.rs:3110`, `klsb.rs:3096-3151`). Validate `idx[0]==0`, monotonicity and bounds (`klsb.rs:3111-3131`).
2. **Derive the q0 escape mask from Q4.** For each real 32-group, for `j` in 0..16: low nibble `== 8` sets bit `g*32+j`, high nibble `== 8` sets bit `g*32+16+j`; `q0_count` is the popcount (`klsb.rs:1804-1839`).
3. **Read exceptions.** `nexc = u16 LE` at rec[0..2]; validate; OR each `exc_pos` into the escape bitmap; `esc_count = q0 + nexc` (`klsb.rs:1983-2006`).
4. **Unpack lo values.** Walk groups/positions in order; width from `V6_QWIDTH[nibble]` (padding: 8); escapes width 0; refill a u64 accumulator byte-by-byte LSB-first; write `lo[lo_off]` and advance `lo_off` only on non-escapes (`klsb.rs:2041-2091`).
5. **Expand the pool.** `pool_start = 2 + nexc + ceil(bitpos/8)`; decode the compact payload into a 256-u16 scratch (§1.5) or require an empty tail when there are no escapes (`klsb.rs:2092-2106`).
6. **Reconstruct each element in ascending local order** (`walk_v4_block_bits`, `klsb.rs:1006-1054`):
   - escape: `bits = pool[rank++]` (u16 LE);
   - otherwise: `delta = lo[lo_off++]`, `anchor = bf16_ceil_bits(((qn-8)-0.5) * d)` (`klsb.rs:1029-1033`, `klsb.rs:5046-5052`), `mask = (anchor >> 15) != 0 ? -1 : 0`, `bits = anchor + ((delta ^ mask) - mask)` (`klsb.rs:1043-1048`).
7. **Widen.** `f32 = f32::from_bits((bits as u32) << 16)` (`bf16_bits_to_f32`, `klsb.rs:5063-5065`); or keep u16 for a BF16 row.
8. **Dot (optional).** The fused AVX2/AVX-512 path does steps 1-6 per block and accumulates 32 lanes in ascending group order, then applies the fixed tree (§2, `klsb.rs:4370-4544`, dispatch `klsb.rs:4045-4064`).

Semantics of `lo`: it is the lex-space offset `Delta = lex(target) - lex(anchor)` for in-window elements; the reconstruction is done in BF16-bits space, which is why the sign mask is needed (`EXACTNESS.md:43-54`, `KLSB_FORMAT.md:30-41`). The v6 encoder marks an element as an escape iff `is_q0 || off < 0 || off > 255 || (anchor negative && off > anchor magnitude) || off >= 2^width` (`klsb.rs:7214-7231`).

## 1.8 Validation rules

**Load-time metadata** (`validate_metadata_against`, `klsb.rs:2627-2669`; always run):

- every entry name exists in the GGUF and is Q4_0 (type id 2) (`klsb.rs:2632-2634`); dims equal (`klsb.rs:2635`); `prod(dims) == n_elems` (`klsb.rs:2636-2638`);
- entry version equals file version (`klsb.rs:2639`); index width 4/8 (`klsb.rs:2640`); v2 must use an 8-byte index (`klsb.rs:2641`);
- `nblocks` equals `ceil(n_elems/256)` (`klsb.rs:2642-2643`); index/record ranges inside the mmap (`klsb.rs:2644-2650`);
- `dims[0] % 32 == 0` and `n_elems % 32 == 0` (`klsb.rs:2651-2653`); GGUF byte length equals `dims[0]/32*18 * rest` (`klsb.rs:2654-2659`);
- subsets are allowed: unlisted Q4_0 GGUF tensors keep their ordinary kernels (`klsb.rs:2628-2629`).

**Lazy default vs deep opt-in** (`klsb.rs:2612-2624`): by default only the metadata checks run; malformed per-block data is rejected when a block is first accessed (runtime panic with tensor/block/offset context, `klsb.rs:3094-3150`). `KLSB_FULL_VALIDATE=1` (`klsb.rs:1754-1764`) runs `validate_deep_against` (`klsb.rs:2671-2691`) which streams every block through `validate_entry_deep` (`klsb.rs:2368-2490`): index length `== nblocks*idx_width` (`klsb.rs:2377-2382`), record slice length `== rec_bytes` (`klsb.rs:2383-2387`), per-block framing, and the final `cur == rec_bytes` (no trailing bytes, no missing records) (`klsb.rs:2436-2440`, `klsb.rs:2481-2485`).

**Per-block runtime rules** (lazy): the rules of §1.3 plus the per-mode record checks of §1.4/§1.5/§1.6. Notable strict points for v6: strictly ascending exception positions, no q0 duplicates, packed stream truncation check (`klsb.rs:2077-2078`), exact pool length, exact no-escape length.

**Binding / integrity** (opt-in at engine start): `<sidecar>.sha256.json` manifest verified by SHA-256 (`klsb.rs:5731`, paths `klsb.rs:5622-5636`), amortized by a `(size, mtime)`-keyed `<sidecar>.sha256.json.ok` cache (`klsb.rs:5647-5665`, `klsb.rs:5638-5645`); `STRATA_KLSB_REQUIRE_HASH=1` forces, `=0` opts out (`klsb.rs:5494-5498`). Streaming hash uses `FILE_FLAG_SEQUENTIAL_SCAN` on Windows to avoid standby-page thrash (`klsb.rs:5598-5620`). Deep CRC verification of every entry is `STRATA_KLSB_DEEP_VERIFY=1` (`klsb.rs:5787-5815`).

## 1.9 v4 (and v2) differences, briefly

| | v2 | v4 | v6 |
|---|---|---|---|
| header version | 2 (`klsb.rs:238`) | 4 (`klsb.rs:239`) | 6 (`klsb.rs:240`) |
| index width | 8 only (`klsb.rs:2641`) | 4 or 8 per entry (`f2`, `klsb.rs:2533-2535`) | 4 or 8 per entry |
| entry flags | none (f2/f3 must be 0, `engram_klsb_msvc.c:113`) | bit0 bitmap mode, bit1 compact pool (`klsb.rs:247-248`) | bit1+bit2 required, bit0 forbidden (`klsb.rs:2541-2544`) |
| escape base set | stored 32-byte bitmap | bitmap **or** q0-derived from Q4 (`klsb.rs:1804-1839`) | q0-derived only |
| exception table | none | sparse `exc_pos` in q0 mode (`klsb.rs:2262`) | `nexc u16` + `exc_pos` (`klsb.rs:1983-1990`) |
| lo stream | 256-esc bytes, 8-bit | 256-q0-exc bytes, 8-bit | per-q bit-packed, widths 5..8 (§1.6) |
| pool | raw u16 only | raw u16 or compact (`klsb.rs:2156`, `klsb.rs:2227`) | compact only |
| pool starts at | `288` (`klsb.rs:243`) | `32` (bitmap) / `256-q0` (q0) | after the packed lo stream (`klsb.rs:2092`) |

v4 can also mix: bitmap+compact, q0+raw, q0+compact (`klsb.rs:2156`, `klsb.rs:2227`, `klsb.rs:2294`).

## 1.10 `KLSB_FORMAT.md` staleness

It documents v1/v2/v4/v5 only (`KLSB_FORMAT.md:1`, `KLSB_FORMAT.md:57-63`) and names the entry fields `lo_off, bmp_off, idx_off, hi_off, hi_bytes, crc32` (`KLSB_FORMAT.md:74`), which does not match the code's `f0..f4 = rec_off, idx_off, idx-width/flags, flags, rec_bytes` (`klsb.rs:2564-2581`). It has no q0-mode, exception-table, per-tensor flags, compact-pool or v6 description. Its header framing and entry-size formula (`KLSB_FORMAT.md:65-77`, `KLSB_FORMAT.md:97`) are still correct. Do not use it for v6 layout.

---

# 2. Numerics contract from `EXACTNESS.md` §2, rule by rule

18 rules; one line each with the RS implementation site.

| # | § | Rule (as fixed by the contract) | RS implementation site |
|---|---|---|---|
| N1 | 2.1 | Anchor per element: `bf16_ceil_bits(((qn-8)-0.5)*d)`, `d` = f16 group scale widened to f32 | `RustingStrata/src/klsb.rs:5046-5052` (`bf16_ceil_bits`), applied `klsb.rs:1030-1033`, `klsb.rs:7214` |
| N2 | 2.1 | Same anchor formula on GPU | `RustingStrata/src/cuda/kernels.cu:9412-9416` (`klsb_bf16_ceil_bits`), used `kernels.cu:9443`, `kernels.cu:9687` |
| N3 | 2.1 | Non-escape: `mask = anchor>>15 ? -1 : 0`, `bits = anchor + ((delta ^ mask) - mask)` (sign-extended delta) | `klsb.rs:1043-1048` (scalar walk), `klsb.rs:490-491` (AVX2), `kernels.cu:9687-9698` |
| N4 | 2.1 | Raw pool word = u16 LE at `288 + 2*rank` in element order | `klsb.rs:243` (`REC_FIXED=288`), `klsb.rs:1037-1041`; `quants.c:532` |
| N5 | 2.1 | Compact pool word `(sign<<15)|((base_hi7+delta)<<8)|low`, sign/hi packed LSB-first | `klsb.rs:1841-1853`, `klsb.rs:1903-1945`; GPU `kernels.cu:9662` (`klsb_v4_pool_word`) |
| N6 | 2.1 | Rank of an escape = order among escapes; base set = 32-bitmap (v2/v4 bitmap) or qn==8 nibbles + sparse exceptions | `klsb.rs:1789-1800` (`esc_before`), `klsb.rs:1804-1839`, `klsb.rs:1991-2005` |
| N7 | 2.2 | Activations into expert dots are BF16 RNE rounded, NaN canonicalized | `klsb.rs:5054-5061` (`bf16_round_f32_bits`), `klsb.rs:5067-5091`; AVX2 `klsb.rs:1145` |
| N8 | 2.2 | GPU rounds internally per element, including post-SwiGLU before the down dot | `kernels.cu:9419-9425` (`klsb_round_f32_to_bf16`), used e.g. `kernels.cu:9762`, `kernels.cu:10559-10560` |
| N9 | 2.3 | 32 partial accumulators; lane p sums products at columns p, p+32, ... in ascending group order | `klsb.rs:5105-5114` (`exact_dot_row_scalar`), `klsb.rs:1183` (AVX2); GPU `kernels.cu:9753-9766` |
| N10 | 2.3 | Final tree `c[k]=(acc[k]+acc[16+k])+(acc[8+k]+acc[24+k])`, `(g0+g2)+(g1+g3)` | `klsb.rs:1624-1634` (`exact_tree`); GPU butterfly `kernels.cu:9744-9749` (xor-shuffle d=16,8,4,2,1, provably the same association) |
| N11 | 2.3 | No FMA contraction anywhere (mul and add separately rounded) | Rust plain ops `klsb.rs:5108-5110`; CUDA `__fmul_rn`/`__fadd_rn` `kernels.cu:9763`, `klsb-cuda.cuh:352` |
| N12 | 2.3 | Scale applied as a separate rounded multiply after the tree | `klsb.rs:4054`, `klsb.rs:4061`, `klsb.rs:4069` (`dot * scale`) |
| N13 | 2.4 | `exp_rn`: clamp `x>88 -> inf`, `x<-87 -> 0`; `kf = round_ties_even(x*log2e)` f32; f64 residual; degree-8 Horner f32; scale by bit-built `2^kf` | `RustingStrata/src/ops.rs:106-121` |
| N14 | 2.4 | GPU `exp_rn` mirror | `kernels.cu:24-40` (`rintf`, `__dmul_rn`/`__dsub_rn`, `__fmul_rn`/`__fadd_rn`) |
| N15 | 2.4 | `silu(x)=x/(1+exp_rn(-x))`, `sigmoid(x)=1/(1+exp_rn(-x))` | `ops.rs:123-124`; GPU `kernels.cu:41-42` |
| N16 | 2.5 | Combine: one routed-order summation, `y = rn(y + rn(w[j]*out[j]))` per pick, shared term last, `x = rn(x+y)` | `kernels.cu:7919-7928` (`moe_combine`), `kernels.cu:7932` (`moe_combine_seq`) |
| N17 | 2.5 | CPU reference combine is the same sequence (plain, non-contracted ops) | `RustingStrata/src/cpu_moe.rs:5384`, `cpu_moe.rs:5392`, `cpu_moe.rs:5519` (`combined += w * oo`) |
| N18 | 2.6 | Canonical BF16 provenance: native BF16 bits widened exactly, same rounding/tree/silu/combine | `klsb.rs:5063-5065` (`bf16_bits_to_f32`), `klsb.rs:5121-5148`, `klsb.rs:5155-5165` (`bf16_canonical_matvec`); `cpu_moe.rs:4746` |

---

# 3. Inventory of sidecar-related optimizations in RS

| # | Area | Entry point | Mechanism |
|---|---|---|---|
| O1 | Mapping | `klsb.rs:2493-2495` | Read-only `memmap2::Mmap` of the whole sidecar, accounted in `Drop` (`klsb.rs:1680-1683`). |
| O2 | mmap advice | `weights.rs:590-606` (called `klsb.rs:2583`) | Linux `MADV_HUGEPAGE` + `MADV_RANDOM` (block-addressed records) + `MADV_DONTDUMP`; no-op elsewhere. |
| O3 | Readahead hint | `weights.rs:554-579` | `MADV_WILLNEED` in 128 KiB windows on Unix; `PrefetchVirtualMemory` on Windows. |
| O4 | Background prefetch | `weights.rs:1649-1679` | Bounded (64) channel to a below-normal-priority thread that issues `will_need` in order; drops on overflow (hint only). |
| O5 | In-kernel prefetch | `klsb.rs:1059`, `klsb.rs:1102`, used `klsb.rs:3643-3646`; llama.cpp `quants.c:614-628` | Prefetch 32 blocks ahead on the record, index and Q4 streams (page-fault latency > one block of work). |
| O6 | Expert readahead | `experts.rs:350-372`, `experts.rs:672`, `experts.rs:693` | Compute exact (rec, idx) byte ranges for an expert matrix (incl. neighbour blocks needed by prev/next validation) and prefetch them. |
| O7 | Lazy validation memo | `klsb.rs:2736-2759`, `klsb.rs:2766-2805` | Atomic per-block bitmap: a block's bounds/framing is validated once, then skipped. |
| O8 | Validation modes | `klsb.rs:1754-1764`, `klsb.rs:2618-2624`, `klsb.rs:2671-2691` | Default lazy metadata-only; `KLSB_FULL_VALIDATE=1` streams the whole file; runtime validation on access. |
| O9 | Hash binding cache | `klsb.rs:5622-5636`, `klsb.rs:5647-5665`, `klsb.rs:5731` | SHA-256 manifest verified at start, skipped on a `(size, mtime)` match recorded in `.sha256.json.ok`; sequential-scan flag avoids standby-page bloat (`klsb.rs:5598-5620`). |
| O10 | Deep CRC | `klsb.rs:5790-5815` | Opt-in streaming CRC-32 over reconstructed BF16 words per entry (`STRATA_KLSB_DEEP_VERIFY=1`). |
| O11 | Pin arena | `klsb.rs:53-191`, `klsb.rs:223-225`; `packed.rs:830-876`, `packed.rs:891-915`, `packed.rs:927-1100` | Hot experts' idx+rec+Q4 spans copied into a pre-sized arena; default storage is a writable mmap cache file (`%TEMP%\strata-pin.dat`) so pages stay clean/evictable; idx rebased at init, rec/Q4 materialized lazily on first lookup (`klsb.rs:142-190`, `packed.rs:1066-1079`); consult path `klsb.rs:4111-4126`. |
| O12 | Expert cache | `experts.rs:120-308`, `experts.rs:312-328`, `experts.rs:436-528` | CLOCK ring + probation admission (a miss must be seen twice), pinning, heat, per-slice `Arc<OnceLock<Box<[u16]>>>` slots (`experts.rs:13-14`), profile-driven preload of the hottest experts. |
| O13 | Packed BF16 tier | `packed.rs:20-30`, `packed.rs:105-160`, `packed.rs:339-499`, `packed.rs:501-610` | Pre-decoded BF16 rows in a PKT1/PKT2 file keyed by `(entry, elem_base)`, validated against a routing-profile hash; serves `tier_row{,_with}` before the sidecar path. |
| O14 | Entropy codec (PKT2) | `ent.rs:1-16`, `ent.rs:20-57`, `ent.rs:85-117`, `ent.rs:276-291`, `ent.rs:326-346` | Sign plane + exponent stream with RUN3 + length-limited (<=12) canonical Huffman (package-merge) + 7-bit mantissas + raw Inf/NaN pool; per-256-block seeking, flat 12-bit LUT decode. |
| O15 | RAM arena / large pages | `packed.rs:77-104`, `packed.rs:183-192`, `packed.rs:209-248`, `packed.rs:256-337` | Admission bounded by 12 GiB and avail/3 (+8 GiB headroom), large-page allocation when the privilege is available, best-effort `VirtualLock` with working-set raise. |
| O16 | `pread` bounded mode | `packed.rs:559-584`; `weights.rs:984-1007` | Rows read into a thread-local matrix buffer with `pread` instead of faulting mmap pages into the process working set; capped at 32 MiB per matrix. |
| O17 | Zero-copy slices | `klsb.rs:1694-1712`, `klsb.rs:2693-2712`, `klsb.rs:2715-2733`, `klsb.rs:5176-5183` | Borrowed record/index slices into the mmap; pointer-range registry maps a Q4 tensor slice to `(entry, elem_base)` without copying. |
| O18 | SIMD fused decode+dot | `klsb.rs:4045-4064`, `klsb.rs:4191`, `klsb.rs:4370`, `klsb.rs:4550`, `klsb.rs:4649` | AVX2 / AVX-512 kernels decode a block and accumulate 32 lanes, with a "plain vs safe" escape/subnormal split (`klsb.rs:577-771`); runtime feature detection (`klsb.rs:366-383`). |
| O19 | Anchor LUT | `klsb.rs:327-364`, `klsb.rs:310-324` | 65536 f16 scales x 16 q values precomputed to 32-byte rows (lo+hi anchor bytes), plus one-hot blend masks and shuffle plans. |
| O20 | Thread-local scratch | `klsb.rs:283-291` | Reused row/round/out/flags buffers, no per-call heap allocation. |
| O21 | GPU-upload rebase | `klsb.rs:2840-3006` | Validates a block range and rebuilds a compact rebased index at 4 or 8 bytes for device upload. |
| O22 | Tier as u16 view | `packed.rs:476-489` | The packed tier file is viewed directly as `u16` BF16 bits (alignment checked), no decode. |

---

# 4. Portability to llama.cpp

## 4.1 Current C surface (what exists today)

- `ggml_klsb_view` (`llama.cpp/ggml/src/ggml-cpu/engram.h:37-46`): `rec`, `idx`, `qbase`, `ne0`, `nelems`, `elem0_base`, `seg`. It is a v2 view: no index width, no flags, no record version.
- Registry/init: `engram.c:536-643` and `engram_klsb_msvc.c:91-154` parse the sidecar and **require `ver == 2`** (`engram.c:552`, `engram_klsb_msvc.c:100`); the CUDA mirror also rejects anything but v2 (`klsb-cuda.cuh:154`). Entry fields `f2`/`f3` must be 0 and the index is `u64` (`engram_klsb_msvc.c:110-114`, `engram.c:584`).
- CPU fused dot: `quants.c:570-729` (`ggml_vec_dot_q4_0_klsb`) with v2 record layout (`quants.c:529-532`: bitmap at recp, lo at +32, pool at +288) and 32-block-ahead prefetch (`quants.c:614-628`). Its 32-lane accumulation and final fold (`quants.c:708-713`) match `exact_tree` (`klsb.rs:1624-1634`) exactly; activations arrive BF16 (`quants.c:589`).
- Scalar materialization: `quants.c:521-568` (`klsb_decode_range`, v2 layout, rank-before scan `quants.c:534-537`).
- GPU: `klsb-cuda.cuh` has a v2-only registry (`klsb-cuda.cuh:143-182`), per-tensor and per-expert VRAM slab caches (`klsb-cuda.cuh:102-107`, `klsb-cuda.cuh:450-479`), pair descriptors passed by kernel params (`klsb-cuda.cuh:222-234`), a fast kernel with non-canonical reduction (`klsb-cuda.cuh:40-98`, `klsb-cuda.cuh:392-448`) and an exact reference-order kernel (`klsb-cuda.cuh:322-386`) whose lane dot uses `__fmul_rn`/`__fadd_rn` (`klsb-cuda.cuh:352`) and whose butterfly equals the canonical tree (`klsb-cuda.cuh:374-384`).
- Runtime-side conveniences already present: expert segment cache (CLOCK, pinned, TLS hold) (`engram.c:672-825`), lazy dense pinning (`engram.c:855-905`), routing trace (`engram.c:660-670`).

## 4.2 What maps cleanly

- The 32-lane no-FMA tree and final fold: already bit-matching in `quants.c:708-713` and `klsb-cuda.cuh:374-384` against `klsb.rs:1624-1634`. Port as-is.
- Anchor LUT approach: `engram.c:599-626` and `engram_klsb_msvc.c:134-149` already build the same 65536x16 `bf16_ceil` table as `klsb.rs:327-364`; just keep it.
- The v2 record layout is structurally the same in RS (`klsb.rs:243`) and llama.cpp (`quants.c:529-532`), so v2 files load unchanged.
- Bounded-mmap + expert segment cache + pin-dense map directly onto RS's PinArena/expert cache ideas (different code, same design).
- The PKT2 entropy codec (`ent.rs`) is a pure u16-in/u16-out codec independent of the sidecar format; it is straightforward C (byte streams, canonical Huffman LUT, package-merge at build time only).
- The eager/lazy validation split maps to the existing `KLSB_SEG_CACHE_MB`-style env toggles.

## 4.3 What needs redesign

1. **Header/entry parser and view struct.** `engram.h:37-46` must gain `idx_width`, record version/flags, per-entry `n_elems`/`nblocks`, and a Q4 pointer usable in q0 mode. `engram.c:536-590`, `engram_klsb_msvc.c:91-131` and `klsb-cuda.cuh:143-182` must accept versions 4 and 6, parse `f2/f3/f4` semantics (`klsb.rs:2533-2563`), and stop requiring `f2 == f3 == 0`. Without this, the real v6 sidecar is rejected at the first check (`ver != 2`).
2. **Record decode.** All three current decoders hardcode `[32 B bitmap][lo][pool at 288]` (`quants.c:529-532`, `engram.c:...`, `klsb-cuda.cuh:55-58`). v6 needs: q0 mask derived from Q4 nibbles (`klsb.rs:1804-1839`), `nexc u16` + exception positions (`klsb.rs:1983-2005`), per-q-width LSB-first lo unpack (`klsb.rs:2041-2091`, `V6_QWIDTH` table), compact pool expansion (`klsb.rs:1903-1945`), then the existing anchor/bits reconstruction. The v4 modes (bitmap/raw/compact variants) are additional branches (`klsb.rs:2124-2358`).
3. **Per-block validation.** llama.cpp currently assumes a fixed v2 record framing; it needs span/monotonic checks and per-mode record validation (`klsb.rs:790-974`, `klsb.rs:1962-2113`) before trusting bytes in the hot kernel.
4. **Index width.** `idx` is `const uint64_t *` everywhere (`engram.h:39`, `engram.c:584`, `klsb-cuda.cuh:174`); v4/v6 may be `u32` (`klsb.rs:259-261`). Either normalize to u64 on load (memory cost) or template the kernels on width.
4. **Pool rank / escape rank.** Existing code recomputes rank from the bitmap prefix (`quants.c:534-537`, `klsb-cuda.cuh:58-60`); v6's escape set is the union of the q0 mask and the exception table, so the rank prefix must be computed over the merged bitmap (`klsb.rs:1789-1800`).
5. **Canonical numerics.** llama.cpp has no `exp_rn` mirror (`ops.rs:106-121`), no canonical-BF16 mode, and no routed-order combine contract; these are model-level numerics beyond the sidecar and would need their own port (§2 N13-N18).
6. **FMA hazards.** The C fused kernel writes `_mm256_add_ps(_mm256_mul_ps(...), c)` (`quants.cpp` equivalent at `quants.c:698-702`); a compiler with FP contraction enabled (e.g. Clang `-ffp-contract=fast`) can fuse these into FMA and silently break N11. RS avoids the issue by using plain Rust ops and CUDA intrinsics; the C port needs explicit `-ffp-contract=off` or `_mm256_fmadd_ps`-free barriers.
7. **Batched/ragged shapes.** `ggml_vec_dot_q4_0_klsb` falls back to materialize + stock BF16 for `nrc != 1` or `n % 256 != 0` (`quants.c:572-580`); RS handles arbitrary 32-multiples through the fused row kernel (`klsb.rs:4088`). A v6 port should keep the exact fallback until the kernel is generalized.

---

# Summary

- v6 essentials: 20-byte header `"KLSB", u32 ver=6, u32 nent, u64 data_off`; entries `u16 name_len, u8 ndim, u8 flags(ignored), u64 n_elems, dims[], f0=rec_off, f1=idx_off, f2=idx width 4|8, f3=flags (v6 = 6: compact pool|q-width), f4=rec_bytes, u64 crc, name`; `nblocks=ceil(n/256)`; `idx[0]=0`, monotone, last ends at `rec_bytes`.
- v6 record: `[nexc u16][exc_pos][lo packed LSB-first at per-q widths][compact pool]`; base escapes are Q4 nibbles == 8; `V6_QWIDTH=[8,6,6,6,6,7,7,8,8,8,7,7,6,6,6,5]`; padding positions cost 8 bits; escapes cost 0 lo bits.
- Reconstruction: `anchor=bf16_ceil(((q)-0.5)*d)`, `bits=anchor+((delta^mask)-mask)`, `mask=anchor>>15`; compact pool word `sign|hi7<<8|low`; real file confirms ver=6, 557 tensors, data_off=58112.
- 18 numerics rules itemized from EXACTNESS §2, each mapped to RS sites (tree at `klsb.rs:1624`, exp_rn at `ops.rs:106`, combine at `kernels.cu:7919`, canonical BF16 at `klsb.rs:5121`).
- Top optimization items: PKT2 entropy tier (`ent.rs`/`packed.rs`), file-backed lazy pin arena (`packed.rs:927`), CLOCK expert cache (`experts.rs:120`), AVX2/AVX-512 fused decode+dot (`klsb.rs:4045`), 32-block prefetch (`klsb.rs:1059`), lazy per-block validation memo (`klsb.rs:2736`).
- Portability headline: llama.cpp's KLSB stack (`engram.h`, `engram.c`, `engram_klsb_msvc.c`, `quants.c`, `klsb-cuda.cuh`) is v2-only today and rejects the real v6 file at header parse; the exact reduction tree already matches, the format/decode/validation layers need the redesign of §4.3.

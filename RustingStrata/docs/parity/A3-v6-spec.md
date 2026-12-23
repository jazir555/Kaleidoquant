# A3 audit: KLSB v6 runtime parity spec for llama.cpp

- Program: parity audit, agent A3.
- Workspace: `C:\Users\mmeadow\Documents\Kaleidoscope quant`, baseline `6545e81` (read-only git).
- Reference engine: `RustingStrata` (read-only, owned by another agent).
- Target runtime: `llama.cpp/ggml/src/ggml-cpu/*` (CPU) and `llama.cpp/ggml/src/ggml-cuda/klsb-cuda.cuh` (GPU).
- Real sidecar inspected (first 64 KiB only): `Qwen4-35B-A3B-engram.v4.klsb` (header `ver=6`, `nent=557`, `data_off=58112`).
- No source was edited; this document is the only output.

Notation: `K` = `RustingStrata/src/klsb.rs` (9128 lines in this checkout), `Q` = `llama.cpp/ggml/src/ggml-cpu/quants.c`, `E` = `llama.cpp/ggml/src/ggml-cpu/engram.c`, `M` = `llama.cpp/ggml/src/ggml-cpu/engram_klsb_msvc.c`, `H` = `llama.cpp/ggml/src/ggml-cpu/engram.h`, `CU` = `llama.cpp/ggml/src/ggml-cuda/klsb-cuda.cuh`, `P` = `streaming_kaleidoscope.py`.

---

## 0. Verdict

The C runtime currently accepts **v2 only** and hard-codes the v2 record layout in three places: the sidecar parsers (`E:551-554`, `M:100`, `CU:154`), `klsb_decode_range` (`Q:521-568`), and the fused AVX2 kernel (`Q:608-706`). The real production sidecar is **v6**, so the runtime today either refuses to load (`E`/`M`) or would silently fall back to lossy stock kernels (CUDA, `CU:154`).

v6 is not a new container: it is the v4 container (u32/u64 per-tensor index, q0-derived escape mask, exception table, compact escape pool) with the lo-offset stream bit-packed at per-q widths and an explicit `u16` exception count. The Rust reference decodes v4 and v6 through **one** shared path: `validate_v4_record(...)` dispatches to `validate_v6_record` on the `v6_qwidth` entry flag (`K:2222-2226`), and the block walk is the shared `walk_v4_block_bits` (`K:1006-1054`). The C port should mirror that structure.

---

## 1. Integration surface in the C runtime

### 1.1 Which runtime is actually compiled

- MSVC builds compile **only** `engram_klsb_msvc.c` (`llama.cpp/ggml/src/ggml-cpu/CMakeLists.txt:31-32`); non-MSVC builds compile `engram.c` + `kaleido_accel.c` (`CMakeLists.txt:34-35`).
- Therefore both parsers must learn v6; fixing only `engram.c` does nothing on Windows.
- `quants.c` (decode_range + fused kernel) is shared by both.

### 1.2 `ggml_klsb_view` (H:37-46) — every field

| field | type | meaning today | used by |
|---|---|---|---|
| `rec` | `const uint8_t *` | interleaved per-256-block records (v2 layout documented at H:35-36) | `Q:610,619`, `Q:529` |
| `idx` | `const uint64_t *` | per-block byte offsets into `rec` (u64 only) | `Q:610,619,626`, `Q:529` |
| `qbase` | `const uint8_t *` | Q4_0 tensor data base (`reg_base`) | `Q:547,557,631`, `E:820` |
| `ne0` | `int64_t` | row length in elements | `Q:590`, `E:891,916,923` |
| `nelems` | `int64_t` | total tensor elements | `E:891` |
| `elem0_base` | `int64_t` | global elem offset of the view origin (0 for tensor views) | `Q:522,526,538,542-543,590` |
| `seg` | `void *` | pinned segment-cache slot, released via `ggml_klsb_release_view` | `E:736-737,750-752,820-822,827-833` |

`ggml_klsb_release_view` is declared at H:50; `ggml_klsb_lookup` at H:54. LUT getters at H:58-63.

### 1.3 Functions that read the view / records (file:line + signature)

- `int ggml_klsb_lookup(const void * vx, ggml_klsb_view * out, int64_t * row_out)` — H:54; implementations `E:835-906`, `M:178-203`.
- `void ggml_klsb_release_view(ggml_klsb_view * v)` — H:50; `E:827-833` (pins segment), `M:223` (no-op).
- `void klsb_decode_range(const ggml_klsb_view * v, int64_t elem0, int n, uint16_t * out)` — `Q:521-568`; forward declarations `E:910`, `M:205`.
- `void ggml_vec_dot_q4_0_klsb(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc)` — `Q:570-729`; declaration `quants.h:48`.
- `const uint16_t * ggml_engram_acquire_row(const void * vx, int n)` — H:30; `E:1382-1386` (klsb branch calls `klsb_materialize_row`), `M:210-221`.
- `int ggml_engram_init_klsb(const char * klsb_path)` / `int ggml_engram_activate_klsb(const char *)` — H:19-20; `E:536-645`, `M:91-154`, `llama.cpp/ggml/src/ggml-cpu/ggml-cpu.c:1300-1305`.
- `void ggml_engram_register(const void * base, const char * name, int64_t ne0, size_t row_bytes, size_t span_bytes)` — H:26; `E:950-963`, `M:156-164`; called from `llama.cpp/src/llama-model-loader.cpp:1981,1997,2081`.
- Segment cache: `klsb_seg_acquire(int tidx, EngramTensor * t, int64_t row_elem, ggml_klsb_view * v)` `E:728-825` (reads `t->klsb_idx[first_blk]` at `E:764-766`, memcpy u64 idx at `E:803`, rebases at `E:804`).
- Row materializer: `klsb_materialize_row(const uint8_t * p, int n)` `E:908-926`.

### 1.4 Activation / init / dispatch

- Loader calls `ggml_engram_activate_klsb(klsb_path)` when `KALEIDOSCOPE_KLSB` is set (`llama-model-loader.cpp:1634-1643`); failure throws and aborts model load (`1636-1638`).
- `ggml_engram_activate_klsb` patches **all** Q4_0 vec_dot dispatch to `ggml_vec_dot_q4_0_klsb` and sets `vec_dot_type = BF16` (`ggml-cpu.c:1300-1305`).
- Tensor data pointers are registered per tensor (`llama-model-loader.cpp:1981,1997,2081`).
- Engram mode disables the tiled/repack matmul paths (`ggml-cpu.c:1473,1516,1594,1957`).
- `get_rows` dequantization intercepts Q4_0/Q12H and materializes exact rows (`llama.cpp/ggml/src/ggml-cpu/ops.cpp:5447-5459`).
- LUTs (`lex-anchor lo/hi`, `onehot`) are built at activation (`E:596-627`, `M:133-149`) and exported to the fused kernel (`H:56-63`, `Q:591-593`).

### 1.5 decode_range, fused kernel, CUDA hooks

- `klsb_decode_range` (`Q:521-568`) assumes the v2 record: `[bmp32 | lo256 | pool u16]` (`Q:530-532`), lo indexed by local position (`Q:564`), pool rank = popcount of bitmap prefix (`Q:534-537`), fixed pool base `recp+288` (`Q:532`).
- Fused AVX2 kernel in `ggml_vec_dot_q4_0_klsb` (`Q:588-716`): per 256-block `recp = v.rec + v.idx[blk]` (`Q:610`), bitmap at `recp` and pool at `recp+288` (`Q:611-612`), lo at `recp+32+local` (`Q:645`), patch loop `pool[rank++]` (`Q:669-688`), 4×8-lane accumulation (`Q:697-703`), fixed binomial tree (`Q:708-713`). Non-AVX2 and `nrc!=1 || n%256!=0` route through `ggml_engram_acquire_row` + `ggml_vec_dot_bf16` (`Q:572-581`, `Q:717-728`).
- `ggml_vec_dot_bf16` (`llama.cpp/ggml/src/ggml-cpu/vec.cpp:139-195`): AVX512/BF16 path uses two 16-lane accumulators + `_mm512_reduce_add_ps` (`vec.cpp:148-170`) which does **not** match the reference tree; the AVX2 path (`vec.cpp:172-195`) does match it.
- CUDA: `klsb-cuda.cuh` included at `ggml-cuda.cu:39`; `try_mul_mat` called at `ggml-cuda.cu:2231`, `try_mul_mat_id` at `ggml-cuda.cu:2355`. Registry init is v2-only and silently disables itself for any other version (`CU:143-182`, gate at `CU:154`). Exact per-lane reference kernel `CU:317-386` (32 lane accumulators, same binomial tree at `CU:374-385`); expert kernel `CU:392-448` (lossy order: `part += wv*xv` then block reduction `CU:440-446`); slabs upload u64 idx (`CU:454-479`).

---

## 2. On-disk format (v2 / v4 / v6)

### 2.1 Header (20 bytes)

`MAGIC "KLSB"` + `u32 version` + `u32 n_tensors` + `u64 data_off` (`K:237-241`, parse `K:2496-2508`). `data_off` is validated only against file length (`K:2508`) and is otherwise informational; entry offsets are absolute file offsets (confirmed on the real file: entry 0 `rec_off == data_off == 58112`). The filename is irrelevant: `Qwen4-35B-A3B-engram.v4.klsb` has header `ver=6`.

### 2.2 Entry table

Per entry (`K:2513-2531`): `u16 name_len`, `u8 ndim`, `u8 flags` (ignored by Rust, `K:2516`), `u64 n_elems`, `ndim × u64 dims`, then six `u64` words `f0..f4 + crc`:

- `f0 = rec_off`, `f1 = idx_off`, `f4 = rec_bytes`, `f5 = crc32` (`K:2522-2527`, `K:2564-2571`).
- v2: `f2 == f3 == 0` required by the C parsers (`E:570`, `M:113`, `CU:160-166`); Rust stores `idx_width=8`, flags false (`K:2549-2551`).
- v4/v6: `f2` = index width (4 or 8), `f3` = entry flags, `f4` = record bytes (`K:2533-2548`).
- Flag bits: `V4_FLAG_BITMAP_MODE = 1`, `V4_FLAG_COMPACT_POOL = 2`, `V6_FLAG_QWIDTH = 4` (`K:247-249`). Allowed set per version: v4 `1|2`, v6 `1|2|4` (`K:2536-2537`).
- v6 constraints: qwidth flag **required**, bitmap mode **forbidden**, compact pool **required** (`K:2541-2544`); qwidth flag forbidden on v4 (`K:2545-2547`).
- `f2 == 4` requires `f4 <= u32::MAX` (`K:2552-2555`).
- `nblocks = ceil(n_elems/256)` (`K:2556`); `idx_end = f1 + nblocks*idx_width <= file_len`; `rec_end = f0 + f4 <= file_len` (`K:2557-2563`).
- Names are UTF-8 and unique (`K:2529-2532`).

Metadata validation (`K:2627-2669`): entry tensor must exist in the GGUF as Q4_0 (`K:2634`), dims must equal (`K:2635`), product of dims == `n_elems` (`K:2636-2638`), entry version == sidecar version (`K:2639`), idx width 4/8 and v2 must be 8 (`K:2640-2641`), `nblocks` consistent (`K:2642-2643`), ranges in bounds (`K:2644-2650`), `dims[0] % 32 == 0` (`K:2651`), `n_elems % 32 == 0` (`K:2653`), Q4 byte length (`K:2654-2659`).

### 2.3 Per-tensor index stream

- `nblocks` entries of `idx_width` bytes, little-endian (`K:1767-1776`, `K:2901-2915`).
- `idx[b]` is the start of record `b` relative to `rec_off`; record `b` spans `idx[b] .. idx[b+1]`, last record ends at `rec_bytes` (`K:931-936`, `K:3109-3110`).
- Enforced: `idx[0] == 0` (`K:937-942`, `K:3111-3116`), non-decreasing (`K:943-951`, `K:3117-3131`), `next <= rec_bytes` (`K:952-957`), `end <= rec_len` (`K:966-971`).
- u32 is chosen per tensor only when the whole record stream fits 4 GiB (`K:257-261`); otherwise u64 for that tensor only (`K:259-261`).

### 2.4 Record layouts

**v2** (`K:243`, `K:5014-5032`): `[esc bitmap 32 B][lo 256 B][pool u16 × popcount(bitmap)]`. Fixed prefix 288. Deep validation: `rec_bytes >= 288`, contiguous index, record length exactly `288 + 2*esc` (`K:2396-2440`). lo is indexed by local position for every element (escape or not); escapes take `pool[rank]`.

**v4 bitmap mode** (`K:2137-2217`): `[bitmap 32][lo (256-esc)][pool]`; pool raw (`2*esc` bytes) or compact payload (`K:2156-2193`). Escape bits beyond `real_in_block` are rejected (`K:2178-2187`, `K:2202-2211`).

**v4 q0 mode** (`K:2219-2359`), escapes = Q4 `q==0` plus exception positions:

- raw pool (`K:2294-2358`): layout `[exc_pos u8 × n_exc][lo (256-q0-n_exc)][pool u16 × (q0+n_exc)]`; `n_exc = (rec_len - 256 - q0)/2` (`K:2300-2307`); `q0+n_exc <= 256` (`K:2308-2313`); length identity checked (`K:2344-2349`).
- compact pool (`K:2227-2292`): fixed pool start `256 - q0` (`K:2228`); the 3-byte header at that offset yields `n_esc`; `n_exc = n_esc - q0` (`K:2238-2257`); special case `q0==0 && rec.len()==256` means no pool (`K:2229-2230`).
- Exception positions: strictly ascending (`K:2315-2322`), `< real_in_block` (`K:2323-2328`), must not duplicate a q0 escape (`K:2329-2337`).

**v6** (`K:1962-2113`): `[n_exc u16 LE][exc_pos u8 × n_exc][lo packed LSB-first][compact pool]`.

- `n_exc <= 256 - q0` (`K:1983-1986`); positions strictly ascending (`K:1991-1995`), `< real_in_block` (`K:1996-1998`), not duplicating q0 (`K:1999-2004`).
- `esc_count = q0 + n_exc` (`K:2006`).
- Q4 block slice bounds-checked for `real_groups` groups (`K:2013-2022`).
- Lo unpack over **all 256 positions** (`K:2041-2090`): per position, escape ⇒ width 0 and no lo consumption (`K:2075`, `K:2086`); real non-escape ⇒ `width = V6_QWIDTH[nibble]` (`K:2059-2071`); padding (`g >= real_groups`) ⇒ width 8 (`K:2072-2074`). Bit reader is LSB-first with a u64 accumulator refilled bytewise (`K:2076-2088`); truncation is an error (`K:2077-2079`).
- `pool_start = 2 + n_exc + ceil(bitpos/8)` (`K:2092`), `rec.len() >= pool_start` (`K:2093-2095`).
- `esc_count == 0`: `rec.len()` must equal `pool_start` (`K:2097-2102`). Otherwise `decode_compact_pool(rec[pool_start..], expected = esc_count)` (`K:2103-2106`).

### 2.5 Q4_0 nibble geometry and the q0 mask

Q4_0 group = 18 bytes: `d` (f16, 2 B) + 16 quant bytes (`K:245-246`). Element `j<16` of a group is the low nibble of `qs[j]`; element `16+j` is the high nibble (`K:2062-2070`, `Q:641-642`).

`v4_q0_mask_count` (`K:1804-1839`):

1. `real_in_block = clamp(n_elems - blk*256, 0, 256)`; must be a multiple of 32 (`K:1806-1813`).
2. Q4 bytes needed: `blk*8*18 + real_groups*18`, bounds-checked (`K:1815-1820`).
3. For each real group `g`, each `j` in 0..16: stored nibble `== 8` sets bit `g*32+j` (low) or `g*32+16+j` (high) (`K:1823-1837`).
4. Padding elements past `n_elems` are never q0 escapes (`K:1802-1803`, `K:1806-1810`).

Stored nibble 8 ⇔ centered `q == 0` ⇔ `qn == 8` in the anchor formula.

### 2.6 Per-q lo bit widths (v6)

Single source: `const QW: [u32; 16] = [8, 6, 6, 6, 6, 7, 7, 8, 8, 8, 7, 7, 6, 6, 6, 5]` (`RustingStrata/build.rs:10`), generated into `V6_QWIDTH` indexed by `q+8` (`build.rs:12-16`, consumed at `K:251-255`), mirrored in `P:550-551` as `_KLSB_V6_QWIDTH`.

| q | -8 | -7 | -6 | -5 | -4 | -3 | -2 | -1 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| width | 8 | 6 | 6 | 6 | 6 | 7 | 7 | 8 | 8 | 8 | 7 | 7 | 6 | 6 | 6 | 5 |

The table is a compression choice only: any offset that does not fit its width is stored as an exception escape by the encoder (`P:546-549`, `P:821-822`), so correctness never depends on the table values.

### 2.7 Compact escape pool

Payload (`K:1841-1851`): `hdr[u24 LE] = n_esc (9 bits) | width (3 bits) << 9 | base_hi7 (7 bits) << 12`, then `sign_bits[ceil(n_esc/8)]`, `hi7_delta_bits[ceil(n_esc*width/8)]`, `low_bytes[n_esc]`; both bit streams are little-endian within byte and value (`K:1843-1845`, `K:1892-1901`).

- Header validation: reserved bits 19..23 zero (`K:1876-1878`), `1 <= n_esc <= 256` (`K:1882-1884`), `base_hi7 <= 0x7f` (`K:1885-1887`).
- Expected count must match the bitmap/q0+exc count when supplied (`K:1916-1919`).
- Payload length must be exactly `3 + ceil(n/8) + ceil(n*w/8) + n` (`K:1921-1929`).
- Value = `(sign << 15) | (hi7 << 8) | low`, `hi7 = base_hi7 + delta` must stay `<= 0x7f` (`K:1933-1942`).
- Zero escapes ⇒ zero-byte payload (`K:1848-1849`).

### 2.8 Anchor, lex mapping, reconstruction

- `d = f16_to_f32(qb[0..2])` (`K:1029`, `Q:548-549`); C `klsb_half_to_f32` (`Q:475-495`) is IEEE-identical to `half::f16::to_f32`.
- `anchor(qn, d) = bf16_ceil(((qn - 8) - 0.5) * d)` computed in f32, evaluated in that exact association (`K:1032`, `K:5046-5052`; `Q:551-553`).
- `mask = -1 if anchor sign bit set else 0`; `bits = anchor + ((delta ^ mask) - mask)` (`K:1047-1048`, `Q:661-663`, `CU:339-340`). The AVX2 form uses `vpsignw` with `anchor|1` (`K:488-491`), equivalent including the `anchor == 0` case.
- Lex mapping: `t_lex16(u) = (u & 0x8000) ? -1 - (u & 0x7fff) : (u & 0x7fff)` (`K:6850-6852`), inverse `t_lex_to_u16` (`K:6854-6856`); C mirrors at `Q:511-517`.
- BF16 to f32 is a 16-bit left shift (`K:5063-5065`, `Q:690-693`).

### 2.9 Exact dot accumulation (the semantics to match bit-for-bit)

- 32 lane accumulators, one per element position modulo 32, accumulated in ascending 32-group order with **separate** round-to-nearest multiply and add (no FMA) (`K:5093-5114`, `K:1181-1230`).
- Final fixed binomial tree: `c[k] = (acc[k]+acc[16+k]) + (acc[8+k]+acc[24+k])`, `g0..g3 = c[k]+c[k+4]`, result `(g0+g2)+(g1+g3)` (`K:1624-1634`).
- The C fused kernel implements exactly this order with `c1..c4` 8-lane vectors (`Q:697-703`, `Q:708-713`); stock AVX2 `ggml_vec_dot_bf16` also matches (`vec.cpp:172-195`), but the AVX512 path does not (`vec.cpp:148-170`).
- The Rust reference additionally selects a subnormal-safe accumulation (`accum8_safe_avx2`, `K:577-631`) when a block is not "plain" (`K:660-746`). The safe path is designed to be value-preserving; it changes only performance and NaN/subnormal edge behavior. The C fused kernel has no equivalent and always does plain mul/add (`Q:697-703`).
- CUDA exact kernel matches the tree (`CU:317-386`); CUDA expert kernel does not (`CU:392-448`, reduction at `CU:440-446`).

---

## 3. v6 runtime spec for the C side

### 3.1 Header / entry parse rules (both `E` and `M`, and `CU`)

1. Accept `ver ∈ {2, 4, 6}` (`K:2504-2505`); reject others.
2. `size >= 20`, magic `KLSB`, `data_off <= size` (`K:2496-2508`).
3. Per entry: bounds-check `4 + 8 + 8*ndim + 48 + name_len` before reading (`E:558-562`, `M:103-107`); `ndim <= 8`; do not reject a nonzero entry `flags` byte (`K:2516` ignores it; C rejects at `E:561`, `M:106`, `CU:160`).
4. For ver 4/6: `idx_width = f2 ∈ {4,8}`; `flags = f3` with the per-version allowed set and v6 constraints above (`K:2533-2547`); `rec_bytes = f4`; if `idx_width == 4`, require `rec_bytes <= UINT32_MAX` (`K:2552-2555`).
5. `nblocks = ceil(n_elems/256)`; bounds with overflow-checked arithmetic: `rec_off + rec_bytes <= size`, `idx_off + nblocks*idx_width <= size` (`K:2557-2563`; C today `E:571`, `M:114` without overflow checks).
6. Per-entry version must equal the header version (`K:2639`).
7. Validate `dims` product == `n_elems`, `dims[0] % 32 == 0`, `n_elems % 32 == 0` (`K:2636-2653`).
8. Reject duplicate names (`K:2532`).

### 3.2 Per-block span resolution

For v4/v6 (Rust `resolve_block_v4_span_raw`, `K:913-974`; C target `Q:608-628`):

- `blk < nblocks` (`K:925-930`).
- `cur = idx[blk]`, `next = (blk+1 < nblocks) ? idx[blk+1] : rec_bytes`, read at `idx_width` (`K:902-910`, `K:931-936`).
- `blk == 0 ⇒ cur == 0` (`K:937-942`); optional previous-entry monotonicity check (`K:943-951`).
- `cur <= next <= rec_bytes` (`K:952-957`); `next <= rec_len` (`K:966-971`).
- Record slice = `rec_base + cur`, length `next - cur`.

Segment-cache variant: the segment copies only `blk_cnt` index entries rebased to the slab start (`E:764-804`), so the last block of a segment has no `idx[blk+1]`. The view must carry an effective end (`rec_len` of the segment) or the segment must copy one extra index entry.

### 3.4 Block prepare (shared v4/v6) — the core new C function

Mirror of `validate_v4_record` (`K:2124-2359`). Inputs: `view`, `blk`, record span `rec/rec_len`, Q4 block pointer `q4blk = v->qbase + blk*8*18`. Outputs: `esc_bmp[32]`, unpacked `lo[256]`, decoded `pool[256]`, `pool_count`.

```
real = clamp(v->nelems - blk*256, 0, 256)            // K:1806-1810
if real % 32 != 0 -> error                            // K:1811-1813
q4 need = (real/32)*18 bytes from q4blk -> bounds error if short   // K:1815-1820

if bitmap_mode (v4 only):
    rec_len >= 32; esc_bmp = rec[0..32]; rec += 32    // K:2144-2151
    esc_count = popcount(esc_bmp);                    // K:2152
    reject escape bits >= real                       // K:2178-2187, 2202-2211
else:
    esc_bmp, q0, real = q0_mask(q4blk, real)          // K:1804-1839

if version == 6:                                     // K:1962-2113
    nexc = u16le(rec[0..2]); require nexc <= 256 - q0  // K:1980-1986
    merge exc_pos = rec[2..2+nexc]: strictly ascending, < real, not already set  // K:1991-2005
    esc_count = q0 + nexc
    bit-reader LSB-first over rec[2+nexc..]:
      for local in 0..256:
        esc = bit(esc_bmp, local)
        w = esc ? 0 : (local < real ? V6_QWIDTH[nibble(local)] : 8)   // K:2059-2074
        if !esc: lo[lo_off++] = read_bits(w)                          // K:2076-2088
    pool_start = 2 + nexc + ceil(bits/8)                              // K:2092
    require rec_len >= pool_start                                    // K:2093-2095
    if esc_count == 0: require rec_len == pool_start                 // K:2097-2102
    else: decode_compact_pool(rec[pool_start..], expected=esc_count, pool)  // K:2103-2106
elif version == 4:
    raw pool:  nexc = (rec_len - 256 - q0)/2 (compact: n_esc from header at 256-q0)  // K:2228-2307
    merge exc_pos; lo = rec[..nexc .. nexc + 256-q0-nexc]; pool from tail
else: v2: esc_bmp = rec[0..32]; lo = rec+32 (256 bytes); pool = rec+288   // Q:530-532
```

Element decode (Rust `walk_v4_block_bits`, `K:1006-1054`; `reconstruct_one_rec`, `K:4979-5033`):

```
rank = 0; lo_off = 0
for local in 0..real:
    if bit(esc_bmp, local): bits = pool[rank++]
    else:                   bits = anchor(qn(local)) + ((lo[lo_off] ^ mask) - mask); lo_off++
```

### 3.4 `klsb_decode_range` algorithm (scalar, exact semantics)

Rewrite `Q:521-568` to:

1. Resolve `blk` from `elem0 - v->elem0_base` (`Q:526-528`) and iterate whole blocks.
2. For each block: resolve the span (§3.2), prepare the block (§3.4), then decode all `real` elements ascending and copy the intersection with `[elem0, elem0+n)` (Rust does exactly this filtering in `reconstruct_*_scalar_v4`, `K:3259-3289`, `K:3291-3321`). Whole-block decode avoids implementing the v6 width prefix sum for mid-block starts; `n <= ne0` and rows are 32-aligned, so at most 255 skipped elements per call.
3. Output bits as BF16 `u16`; the `get_rows` intercept converts to f32 by `<<16` (`ops.cpp:5451-5455`).
4. v2 keeps its existing behavior; v4/v6 must never read `recp+288` or index `lo` by position.

### 3.5 Fused AVX2 kernel requirements (Phase 2)

In `Q:588-716`:

- Replace `recp = v.rec + v.idx[blk]` (`Q:610`) with the width-aware index read + span resolution.
- Keep the existing `c1..c4` accumulation and tree (`Q:697-713`) unchanged; it already equals `exact_tree` (`K:1624-1634`).
- Consume lo **sequentially** per non-escape (v4: one byte; v6: unpack first, then one byte per non-escape), instead of `lob = recp + 32 + local` (`Q:645`).
- Patch escapes from the merged `esc_bmp` and the prepared pool (`Q:669-688` already has the right rank order: MSB-first within each bitmap byte, byte 0 then byte 1, lanes 0..15).
- Per-block scratch (`esc_bmp`, `lo[256]`, `pool[256]`) must be stack-local per call: the kernel runs concurrently on worker threads.
- Add the same `plain`/safe-path decision if subnormal-heavy rows must match Rust on those edges (`K:726-746`, `K:577-631`); plain arithmetic is bit-equal whenever the safe path's skip conditions are truly value-preserving.

### 3.6 What must be added to `ggml_klsb_view`

```c
typedef struct {
    const uint8_t  * rec;
    const uint8_t  * idx;       // raw index bytes (u32 or u64 LE per entry)
    const uint8_t  * qbase;
    int64_t ne0;
    int64_t nelems;
    uint64_t rec_bytes;        // tensor rec_bytes, or segment rec length
    int64_t elem0_base;
    uint8_t idx_width;         // 4 or 8 (8 after segment rebase)
    uint8_t version;           // 2, 4 or 6
    uint8_t flags;             // bit0 bitmap, bit1 compact pool, bit2 qwidth
    void * seg;
} ggml_klsb_view;
```

Rationale: `idx` must stay a byte pointer (u32 entries cannot be cast to `u64*`: `M:127,194`, `Q:610`, `E:764`); `rec_bytes` is needed for the last block's end (`K:933-936`); `version/flags` select the record layout. `nelems` already exists and equals `n_elems` (`E:891`).

### 3.7 Guards: never silently fall through to a lossy kernel

- **CUDA (must fix first, it is silent today).** `CU:154` sets `g_state = -1` for any non-v2 sidecar, so `try_mul_mat` returns false (`CU:289`) and the stock Q4_0 mul_mat runs with no diagnostic. Until the device decode supports v6, when `KALEIDOSCOPE_KLSB` names a v4/v6 sidecar and a Q4_0 mul_mat reaches `try_mul_mat`, abort with a clear message (same posture as the CPU's `FATAL ... abort()` at `Q:573-577`). Same for `try_mul_mat_id` (`CU:482`, `ggml-cuda.cu:2355`).
- **CPU fused kernel.** During Phase 1, `ggml_vec_dot_q4_0_klsb` must route v4/v6 through `ggml_engram_acquire_row` + `ggml_vec_dot_bf16` (already the shape of `Q:572-581`) or abort; it must never fall through to the default Q4_0 kernel.
- **Exactness guard.** On AVX512 builds the fallback `ggml_vec_dot_bf16` reduction differs from the reference tree (`vec.cpp:148-170` vs `K:1624-1634`). If bit-parity is required on such hosts, the fallback must be a reference-order dot, not stock bf16.

---

## 4. Differences v2 → v4 → v6 that the C code must handle

| aspect | v2 | v4 | v6 |
|---|---|---|---|
| index entry | u64 only (`K:2641`) | u32 or u64 per tensor (`K:2533-2535`) | same as v4 |
| u32 index limit | n/a | rec_bytes <= 4 GiB (`K:2552-2555`) | same |
| entry flags `f3` | must be 0 (`E:570`) | bitmap (1), compact pool (2) (`K:2536-2539`) | must have 4, must have 2, must not have 1 (`K:2541-2544`) |
| escape set | explicit bitmap in record | bitmap mode or Q4 q0 + exceptions (`K:2137-2226`) | Q4 q0 + exceptions only (`K:2543`) |
| exception count | none | derived from length or pool header (`K:2247`, `K:2307`) | explicit `u16` at rec[0..2] (`K:1983`) |
| lo stream | 256 B, per position | compact, 1 B per non-escape (`K:2218-2359`) | bit-packed at per-q widths (`K:2059-2071`) |
| padding elements | part of 256 lo bytes | consume 1 lo byte each | consume 8-bit lo field each (`K:2072-2074`, `K:7204-7207`) |
| pool | raw u16, popcount entries | raw or compact (`K:2156-2193`, `K:2227-2292`) | compact only, count = q0+exc (`K:2103-2106`) |
| record prefix | fixed 288 (`Q:530-532`) | variable | variable, `2 + nexc + ceil(bits/8)` |
| real_in_block | not enforced | enforced (`K:1806-1813`) | enforced |
| Q4 needed for decode | only for `d` | yes in q0 mode (`K:2219`) | yes (`K:2667-2686`) |

---

## 5. Validation checks the C side should enforce

Per entry at load:

1. Version in {2,4,6}; entry version equals header version (`K:2504`, `K:2639`).
2. `idx_width ∈ {4,8}`; v2 ⇒ 8; u32 ⇒ rec_bytes <= 4 GiB (`K:2640-2641`, `K:2552-2555`).
3. Flag combinations per §2.2 (`K:2536-2547`).
4. Overflow-checked `rec_off+rec_bytes` and `idx_off+nblocks*idx_width` within file (`K:2557-2563`).
5. `dims` product == n_elems; `dims[0] % 32 == 0`; `n_elems % 32 == 0` (`K:2636-2653`).
6. Duplicate names rejected (`K:2532`).
7. `data_off <= size` (`K:2508`).

Per block at access:

8. `blk < nblocks`; index monotonic, `idx[0]==0`, `cur<=next<=rec_bytes`, `next<=rec_len` (`K:925-971`, `K:3109-3131`).
9. `real_in_block % 32 == 0`; Q4 block slice covers `real_groups*18` bytes (`K:1811-1820`).
10. v6: `nexc <= 256-q0`; exc positions strictly ascending, `< real`, no q0 duplicates (`K:1983-2004`).
11. v6: packed lo stream not truncated; pool_start <= rec_len; exact pool payload length; pool n_esc == q0+nexc; header reserved bits zero; hi7 <= 0x7f (`K:2076-2106`, `K:1874-1944`).
12. v4 bitmap: no escape bits beyond real (`K:2178-2211`).
13. Pool reads bounded by `2*pool_count`; lo reads bounded by `256-esc_count`.

---

## 6. Phased implementation plan

### Phase 1 — scalar CPU v6 (+ v4), fail-loud everywhere

Files/functions:

- `H:37-46`: extend `ggml_klsb_view` per §3.6; add `KLSB_VER_*`, `KLSB_FLAG_*` constants and an inline `klsb_read_idx(const ggml_klsb_view *, int64_t blk)`.
- `E:536-645` (`ggml_engram_init_klsb`) and `M:91-154`: parse v4/v6 per §3.1; store raw idx, width, version, flags, rec_bytes in `EngramTensor`/`KlTensor` (`E:160-165`, `M:25-36`).
- `E:728-825` (`klsb_seg_acquire`): widen u32 idx to u64 while copying (`E:803-804`), set view `idx_width = 8` and effective `rec_bytes = rec_len`; keep `elem0_base` semantics (`E:736-737`, `E:820-822`).
- `E:835-906`, `M:178-203`: fill new view fields; no functional change otherwise.
- `Q:521-568` (`klsb_decode_range`): rewrite per §3.4 with a shared block-prepare helper (also usable by the fused kernel in Phase 2).
- `Q:570-729`: for `v->version != 2`, take the materialize fallback branch (never the v2 layout loop); keep the abort-on-lookup-failure behavior.
- `CU:154`: replace silent disable with an explicit abort when a v4/v6 sidecar is configured (or a loud one-time error if abort is too aggressive for the loader path).

Verification: decode the real `Qwen4-35B-A3B-engram.v4.klsb` rows and compare against RustingStrata `reconstruct_bf16_into` (`K:3187-3213`) output for sampled rows; validate all 557 entries' metadata against the GGUF (`K:2627-2669`).

### Phase 2 — fused AVX2 v6 (+ v4)

- `Q:588-716`: span resolution (§3.2), block prepare (§3.4), sequential lo consumption, merged bitmap + prepared pool patching; keep `c1..c4`/tree exactly as-is (`Q:697-713`).
- Add a per-block prepare helper with stack scratch; optionally a 256-entry `lo_idx`-style shuffle table like `K:320-323` for speed, or a scalar 16-lane expansion.
- Consider the `plain` fast-path test (`K:726-746`) and the safe accumulator (`K:577-631`) only if profiling or subnormal parity requires it.
- Keep the `nrc != 1 || n % 256 != 0` fallback (`Q:572-581`); ensure the fallback dot is reference-order on AVX512 hosts.

Verification: bit-compare `ggml_vec_dot_q4_0_klsb` against RustingStrata `exact_dot_bf16` (`K:4034-4071`) for sampled rows across all record shapes (full/partial blocks, zero escapes, max escapes, exceptions, compact-pool widths 0..7).

### Phase 3 — CUDA v6 + exactness guard

- `CU:143-182`: parse v4/v6 (idx width, flags, rec_bytes); `CU:109-122` Entry needs idx width + flags.
- `CU:203-209` `ensure_device` / `CU:454-479` `upload_slab`: widen u32 idx to u64 device-side (the kernels index u64), or template the width.
- `CU:322-355` `klsb_dot_lane` and `CU:392-448` `klsb_mmid_kernel`: port the block prepare (q0 mask, exc merge, v6 width unpack, compact pool). Prefer host-side prepare or a small device helper shared by both kernels.
- `CU:392-448`: the expert kernel's accumulation order is not the reference tree; if bit-parity is required for MoE, replace with the 32-lane reference order used at `CU:317-386`.
- Until complete: abort on v4/v6 instead of `g_state = -1` (`CU:154`).

---

## 7. Risks

1. **Silent lossy fallback (highest).** `CU:154` disables the exact CUDA path for v6 without a message; stock Q4_0 kernels then produce wrong logits. Also `Q:717-728` and `Q:572-581` rely on `acquire_row` succeeding.
2. **Wrong runtime file fixed.** On MSVC only `engram_klsb_msvc.c` is compiled (`CMakeLists.txt:31-32`); it must receive the v6 parser.
3. **u32 index misuse.** Any `(const uint64_t *)` cast of the index (`M:127`, `M:194`, `Q:610`, `E:764`) misreads u32 entries.
4. **Last-block span.** Without `rec_bytes` (or `idx[blk+1]`) in the segment view, the final record length is unknown (`K:933-936`; segment copies only `blk_cnt` entries, `E:768`, `E:803`).
5. **Partial blocks.** Padding positions consume 8-bit lo fields (`K:2072-2074`). The real sidecar has none today (all 557 entries have `n_elems % 256 == 0`), so a test fixture is required.
10. **Pool ordering.** Pool entries are ascending over the *merged* escape set; patching must follow bitmap rank order, not exception order.
6. **Exactness on fallback.** AVX512 `ggml_vec_dot_bf16` (`vec.cpp:148-170`) is not the reference tree (`K:1624-1634`). The CPU fused path itself is AVX2-only (`Q:588`).
7. **Subnormal/FTZ.** Compiling with FTZ/DAZ (or fast-math) would break both the safe-path equivalence (`K:577-631`) and plain-path parity on tiny weights.
8. **Out-of-bounds reads.** v6 records are variable length: every read must be bounded by `rec_len` (packed stream `K:2077-2079`, pool `K:1924-1929`).
9. **Thread safety.** Prepare scratch must be per-call; static buffers would race across worker threads.
10. **Two parsers drift.** `E` (GCC) and `M` (MSVC) duplicate logic; a shared helper header would prevent divergence.
11. **nrc > 1 fallback.** `ggml_vec_dot_bf16` asserts `nrc == 1` (`vec.cpp:140`), while `ggml_vec_dot_q4_0_klsb` forwards `nrc` in its fallback (`Q:578`).
12. **Version trust.** The filename says `v4`, the header says 6; always go by the header (`K:2503-2505`).

---

## 8. Real sidecar evidence (first 64 KiB only)

`Qwen4-35B-A3B-engram.v4.klsb`:

- Header: magic `KLSB`, `ver=6`, `nent=557`, `data_off=58112`.
- All 557 entries: `f3=6` (compact pool + qwidth), consistent with v6 requiring both (`K:2541-2544`).
- Index width: 556 entries u32, 1 entry u64 (`per_layer_token_embd.weight`, `rec_bytes=19,822,871,793 > 4 GiB`, matching `K:2552-2555` and `v4_idx_width_for`, `K:259-261`).
- No duplicate names; every entry has `n_elems % 256 == 0` (no partial blocks today).
- Entry table ends at byte 57,925 of 58,112 (187 bytes of padding before `data_off`).
- Entry 0 `blk.0.ffn_gate_exps.weight`: dims 2048×512×256, `rec_off=58112=data_off`, `rec_bytes=264,327,316`, `idx_off=264,385,432 = rec_off + rec_bytes`.
- First v6 record bytes at `data_off`: `00 00 ...` ⇒ `n_exc = 0` for block 0 (q0 escapes only, compact pool follows the packed lo stream).

---

## 9. Summary (≤15 lines)

- Integration: `ggml_klsb_view` (`H:37-46`) is consumed by `Q:521-568` and `Q:570-729`, produced by `E:835-906`/`M:178-203`; activation at `ggml-cpu.c:1300-1305`; Q4_0 vec_dot patched globally; CUDA at `CU:154,279,482`.
- The C runtime is v2-only in all three parsers plus both decode paths; the real sidecar is v6.
- v6 = v4 container + explicit `u16` exception count + per-q-width bit-packed lo + always-compact pool; shared v4/v6 walk in Rust (`K:1006-1054`, `K:1962-2113`).
- Essentials: q0 mask from Q4 nibble==8 (`K:1804-1839`); widths `[8,6,6,6,6,7,7,8,8,8,7,7,6,6,6,5]` by q+8 (`build.rs:10`); padding fields are 8 bits; pool hdr u24 (`K:1874-1889`); `bits = anchor ± delta` (`K:1047-1048`).
- `ggml_klsb_view` must gain `idx` as raw bytes + `idx_width`, `version`, `flags`, `rec_bytes`.
- Index is u32 for 556 of 557 entries: never cast to `u64*`.
- Phase 1: parsers + scalar `klsb_decode_range` (v6/v4), fused path routes v4/v6 to materialize; Phase 2: fused AVX2 with block prepare; Phase 3: CUDA port plus abort guard replacing the silent `ver != 2` disable.
- Biggest risks: silent lossy CUDA fallback (`CU:154`), MSVC-only runtime, u32 idx, segment last-block end, AVX512 fallback reduction order.

//! Kaleidoscope KLSB v2 sidecar reader over a read-only memory map.

use anyhow::{Context, bail, ensure};
use memmap2::Mmap;
use rayon::prelude::*;
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::sync::OnceLock;

use crate::gguf::Gguf;

pub(crate) mod ent;
pub(crate) mod experts;
pub mod packed;

/// CLI/generate facade for the packed tier (the module itself stays internal to the crate).
pub fn packed_init(m: &crate::model::Model) {
    packed::init(m)
}

/// Whether `packed_init` activated a packed tier for this process.
pub fn packed_active() -> bool {
    packed::active()
}

/// Anonymous RAM committed by the packed-tier RAM arena plus a RAM pin arena
/// plus the bounded-mode tier matrix cache plus the O-CPUCACHE-002b staging ring
/// (0 when those are mmap/file-backed or off) — the floor for any working-set cap,
/// so trimming never spills resident arena pages to the pagefile (Pass 63/64). The
/// ring's slots are anonymous and reused forever (never freed: anon trim would
/// pagefile), so its live bytes join this floor (Pass 66).
pub fn arena_ram_bytes() -> u64 {
    packed::arena_bytes() + pin_ram_bytes()
        + packed::MATRIX_CACHE_BYTES.load(std::sync::atomic::Ordering::Relaxed)
        + packed::ring_bytes()
}

/// Active packed-tier file size in bytes (0 when off) — mapped-footprint input
/// to the bounded-memory mode (Pass 63).
pub fn packed_tier_bytes() -> u64 {
    packed::tier_bytes()
}

/// Pin hot v4 idx+rec sections into a resident arena (see `packed::pin_init`); consulted only by the
/// AVX2 fused path in `fused_row_args_common`. Arena idx entries are rebased to the copied rec
/// span; the returned idx pointer is offset so the kernels' absolute block indexing is unchanged.
///
/// Storage is either an anonymous RAM copy (`Ram`, opt-in) or a writable mmap of the cache file
/// (`File`, `%TEMP%\strata-pin.dat` by default). File pages are clean and OS-evictable: under RAM
/// pressure the OS trims cold pinned experts back to the cache file instead of paging anonymous
/// memory to `pagefile.sys`, which is what froze the box when the anon arena grew (Pass 25/28).
/// `pin_init` writes only the small rebased idx regions; each expert's rec/Q4 spans materialize
/// on first lookup (Pass 38) — the eager full copy at startup faulted ~3.9 GiB of scattered
/// sidecar spans and wrote a 3.9 GiB file while the tier arena was resident (Pass 36 abort).
pub(crate) enum PinStorage {
    Ram(Vec<u8>),
    File(&'static [u8]),
}

impl PinStorage {
    fn bytes(&self) -> &[u8] {
        match self {
            PinStorage::Ram(v) => v,
            PinStorage::File(b) => b,
        }
    }

    /// Mutable view for init-time idx writes and lazy span materialization (always under the
    /// arena state lock). SAFETY contract for `File`: the slice backs a leaked `MmapMut`
    /// exclusively owned by this arena, sized at init and never resized or aliased.
    pub(crate) fn bytes_mut(&mut self) -> &mut [u8] {
        match self {
            PinStorage::Ram(v) => v.as_mut_slice(),
            PinStorage::File(b) => unsafe { std::slice::from_raw_parts_mut(b.as_ptr() as *mut u8, b.len()) },
        }
    }
}

pub(crate) struct PinArena {
    pub(crate) index: std::collections::HashMap<usize, Vec<PinRange>>,
    state: std::sync::Mutex<PinState>,
}

struct PinState {
    storage: PinStorage,
    ready: std::collections::HashSet<(usize, u64)>,
}

impl PinArena {
    pub(crate) fn new(storage: PinStorage, index: std::collections::HashMap<usize, Vec<PinRange>>) -> Self {
        PinArena { index, state: std::sync::Mutex::new(PinState { storage, ready: std::collections::HashSet::new() }) }
    }

    /// Anonymous bytes committed by a RAM-backed arena (0 for file-backed/off) — for the
    /// working-set trim gate (Pass 38).
    pub(crate) fn ram_bytes(&self) -> u64 {
        match &self.state.lock().unwrap().storage {
            PinStorage::Ram(v) => v.len() as u64,
            PinStorage::File(_) => 0,
        }
    }
}

/// Process-lifetime source pointer into the sidecar/GGUF mmaps. Sync/Send because the pointee
/// mmaps are read-only and outlive the arena (published once via `OnceLock`, never unmapped
/// while pinned ranges exist); all writes go to the arena slots under the state lock.
#[derive(Clone, Copy)]
pub(crate) struct SrcPtr(pub(crate) *const u8);
// SAFETY: see type doc — pointee mmaps are read-only process-lifetime allocations.
unsafe impl Send for SrcPtr {}
// SAFETY: see type doc — pointee mmaps are read-only process-lifetime allocations.
unsafe impl Sync for SrcPtr {}

#[derive(Clone, Copy)]
pub(crate) struct PinRange {
    pub(crate) blk_start: u64,
    pub(crate) blk_end: u64,
    pub(crate) idx_off: u32,
    pub(crate) rec_off: u32,
    pub(crate) rec_len: u32,
    pub(crate) q4_off: u32,
    pub(crate) q4_len: u32,
    pub(crate) idx_width: u8,
    /// Source spans in the sidecar rec stream / GGUF Q4 mmap, copied into the arena lazily on
    /// first lookup (Pass 38). Both mmaps are process-lifetime (owned by the loaded `Model`).
    pub(crate) rec_src: SrcPtr,
    pub(crate) q4_src: SrcPtr,
}

pub(crate) struct PinHit<'a> {
    pub idxp: *const u8,
    pub idx_s: &'a [u8],
    pub rec_s: &'a [u8],
    pub rec_bytes: u64,
    pub q4p: *const u8,
    pub q4_len: usize,
    pub blk_start: u64,
}

impl PinArena {
    /// Arena hit for a row whose first block is `blk` in tensor entry `entry_index`: idx pointer
    /// for absolute block indexing, rec slice, effective rec_bytes, Q4 arena pointer/length, and
    /// the pinned expert's first block (for Q4 base rebasing in the caller).
    fn lookup(&self, entry_index: usize, blk: u64) -> Option<PinHit<'_>> {
        let ranges = self.index.get(&entry_index)?;
        let i = ranges.partition_point(|r| r.blk_start <= blk);
        if i == 0 {
            return None;
        }
        let r = ranges[i - 1];
        if blk >= r.blk_end {
            return None;
        }
        let mut st = self.state.lock().unwrap();
        let key = (entry_index, r.blk_start);
        if !st.ready.contains(&key) {
            // SAFETY: rec_src/q4_src name validated spans in process-lifetime mmaps; the arena
            // slots are pre-sized disjoint ranges written only here, under the lock, before the
            // ready flag publishes them to other lookups.
            unsafe {
                let rec = std::slice::from_raw_parts(r.rec_src.0, r.rec_len as usize);
                let q4 = std::slice::from_raw_parts(r.q4_src.0, r.q4_len as usize);
                let b = st.storage.bytes_mut();
                b[r.rec_off as usize..(r.rec_off + r.rec_len) as usize].copy_from_slice(rec);
                b[r.q4_off as usize..(r.q4_off + r.q4_len) as usize].copy_from_slice(q4);
            }
            st.ready.insert(key);
        }
        // SAFETY: the storage allocation is fixed-size from init and never moved or resized after
        // the arena is published, so slices into it outlive this lock for `&self`'s lifetime.
        let bytes: &[u8] = unsafe { std::slice::from_raw_parts(st.storage.bytes().as_ptr(), st.storage.bytes().len()) };
        let prepend = usize::from(r.blk_start > 0);
        let region = unsafe { bytes.as_ptr().add(r.idx_off as usize) };
        let idxp = region.wrapping_sub(((r.blk_start as usize - prepend) * r.idx_width as usize));
        let rec_s = bytes.get(r.rec_off as usize..(r.rec_off + r.rec_len) as usize)?;
        let q4p = unsafe { bytes.as_ptr().add(r.q4_off as usize) };
        let idx_base = r.idx_off as usize + prepend * r.idx_width as usize;
        // GPU-upload form (mirrors klsb_validated_upload_info): rebased entries plus the
        // trailing sentinel holding the rec span length the slot kernels frame the last
        // block with. Omitting it (the original Pass 28 form) fed pinned experts a garbage
        // final-block length on device — generation diverged from token 2 (Pass 50).
        let idx_s = bytes.get(idx_base..idx_base + ((r.blk_end - r.blk_start) as usize + 1) * r.idx_width as usize)?;
        Some(PinHit {
            idxp,
            idx_s,
            rec_s,
            rec_bytes: r.rec_len as u64,
            q4p,
            q4_len: r.q4_len as usize,
            blk_start: r.blk_start,
        })
    }
}

static PIN_ARENA: OnceLock<Option<PinArena>> = OnceLock::new();

pub(crate) fn pin_arena() -> Option<&'static PinArena> {
    PIN_ARENA.get().and_then(|o| o.as_ref())
}

/// Anonymous bytes committed by a RAM-backed pin arena (0 when off or file-backed) — for the
/// working-set trim gate (Pass 38).
pub(crate) fn pin_ram_bytes() -> u64 {
    pin_arena().map_or(0, |a| a.ram_bytes())
}

/// Arena hit for (tensor entry, first block), if that expert span is pinned.
pub(crate) fn pin_lookup(entry_index: usize, blk: u64) -> Option<PinHit<'static>> {
    pin_arena().and_then(|a| a.lookup(entry_index, blk).map(|h| PinHit {
        idxp: h.idxp,
        idx_s: unsafe { std::slice::from_raw_parts(h.idx_s.as_ptr(), h.idx_s.len()) },
        rec_s: unsafe { std::slice::from_raw_parts(h.rec_s.as_ptr(), h.rec_s.len()) },
        rec_bytes: h.rec_bytes,
        q4p: h.q4p,
        q4_len: h.q4_len,
        blk_start: h.blk_start,
    }))
}

pub(crate) fn set_pin_arena(a: PinArena) {
    let _ = PIN_ARENA.set(Some(a));
}

/// Pin hot v4 records into a RAM arena (env `STRATA_KLSB_PIN_RAM`); see `packed::pin_init`.
pub fn pin_init(m: &crate::model::Model) {
    packed::pin_init(m);
}

/// End-of-run packed-tier summary; silent when the tier is off or served nothing.
pub fn packed_report() {
    packed::report()
}

/// `build-packed-tier`: see `klsb::packed::build_cmd`.
pub fn packed_build_cmd(model: &Path, klsb: Option<&Path>, skip: usize, experts: usize, out: Option<PathBuf>, entropy: bool) -> anyhow::Result<()> {
    packed::build_cmd(model, klsb, skip, experts, out, entropy)
}

const MAGIC: &[u8; 4] = b"KLSB";
const VERSION: u32 = 2;
pub(crate) const VERSION_V4: u32 = 4;
pub(crate) const VERSION_V6: u32 = 6;

/// V4-family sidecar versions (`4` and `6`) share the 4/8-byte rebased index and record
/// framing, so pin-arena placement and serving gates treat them identically. Residency
/// never influences kernel selection or math (EXACTNESS §1, §2.1, §2.3).
#[inline]
pub(crate) fn is_v4_family(version: u32) -> bool {
    version == VERSION_V4 || version == VERSION_V6
}
const HEADER_BYTES: usize = 20;
const BLOCK_ELEMS: u64 = 256;
const REC_FIXED: usize = 32 + 256;
const V4_REC_FIXED: usize = 256;
const Q4_0_BLOCK_BYTES: usize = 18;
const Q4_0_ELEMS: u64 = 32;
const V4_FLAG_BITMAP_MODE: u64 = 1;
const V4_FLAG_COMPACT_POOL: u64 = 2;
const V6_FLAG_QWIDTH: u64 = 4;

/// v6 per-q lo bit widths, indexed by nibble (q + 8), generated by build.rs
/// (single source shared with the CUDA table; Python mirror in
/// streaming_kaleidoscope.py `_KLSB_V6_QWIDTH`); any offset that does not
/// fit its class width is stored as an exception escape by the encoder.
include!(concat!(env!("OUT_DIR"), "/v6_qwidth.rs"));

/// Per-tensor v4 index width choice: u32 offsets when the whole record stream fits in 4 GiB,
/// otherwise fall back to u64 for that tensor only.
pub fn v4_idx_width_for(rec_bytes: u64) -> u8 {
    if rec_bytes <= u32::MAX as u64 { 4 } else { 8 }
}

/// A validated v4 record view for one 256-element block.
#[derive(Clone, Copy)]
struct V4BlockCtx {
    esc_bmp: [u8; 32],
    lo_ptr: *const u8,
    pool_ptr: *const u8,
    pool_len: usize,
}

impl V4BlockCtx {
    #[inline]
    fn has_escape_range(&self, byte_start: usize, byte_count: usize) -> bool {
        let mut v = 0u32;
        for i in 0..byte_count {
            v |= self.esc_bmp[byte_start + i] as u32;
        }
        v != 0
    }
}

thread_local! {
    /// Reused fallback row reconstruction and BF16-rounding buffers (no per-row heap allocation).
    static KLSB_ROW_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static KLSB_ROUND_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static KLSB_OUT_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static KLSB_FLAGS_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    #[cfg(test)]
    static KLSB_TEST_FORCE_SAFE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

struct SendMutPtr(*mut f32);
// SAFETY: callers only write disjoint indices through independent copies of the pointer.
unsafe impl Send for SendMutPtr {}
unsafe impl Sync for SendMutPtr {}
impl Clone for SendMutPtr { fn clone(&self) -> Self { *self } }
impl Copy for SendMutPtr {}
impl SendMutPtr {
    #[inline]
    unsafe fn write_at(&self, i: usize, v: f32) { unsafe { *self.0.add(i) = v; } }
}

#[cfg(target_arch = "x86_64")]
#[repr(align(32))]
#[derive(Clone, Copy)]
struct LutRow([u8; 32]);

#[cfg(target_arch = "x86_64")]
#[repr(align(64))]
struct AnchorLut {
    /// One 32-byte row per f16 scale: 16 low anchor bytes then 16 high anchor bytes,
    /// 32-byte aligned so each scale touches a single cache line with one load.
    rows: Box<[LutRow]>,
    onehot: Box<[u8]>,
    /// Per-bitmap-byte escape gather plan: 16 bytes = 8 lanes x (lo byte index, hi byte index)
    /// into a broadcast 16-byte pool load. Non-escaped lanes carry 0x80 so `pshufb` zeroes them
    /// and `cmpgt(idx, -1)` yields their escape mask.
    shuf: Box<[[u8; 16]]>,
    /// v4 compact-lo expansion plan indexed by an 8-lane MSB-first escape mask byte:
    /// the low 8 bytes give each lane's compact-lo source index (0x80 for escaped lanes),
    /// the high 8 bytes are zero. Two rows combined with `punpcklqdq` expand 16 lanes.
    lo_idx: Box<[[u8; 16]]>,
}

#[cfg(target_arch = "x86_64")]
fn anchor_lut() -> &'static AnchorLut {
    static LUT: OnceLock<AnchorLut> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut rows = vec![LutRow([0u8; 32]); 65536].into_boxed_slice();
        for db in 0..65536usize {
            let d = half::f16::from_bits(db as u16).to_f32();
            for qq in 0..16usize {
                let lo_f = ((qq as f32 - 8.0) - 0.5) * d;
                let ab = bf16_ceil_bits(lo_f);
                rows[db].0[qq] = ab as u8;
                rows[db].0[16 + qq] = (ab >> 8) as u8;
            }
        }
        let mut onehot = vec![0u8; 16 * 32].into_boxed_slice();
        for lane in 0..16usize {
            onehot[lane * 32 + 2 * lane] = 0xFF;
            onehot[lane * 32 + 2 * lane + 1] = 0xFF;
        }
        let mut shuf = vec![[0x80u8; 16]; 256].into_boxed_slice();
        let mut lo_idx = vec![[0u8; 16]; 256].into_boxed_slice();
        for b in 0..256usize {
            let mut rank = 0u8;
            let mut nonrank = 0u8;
            for lane in 0..8usize {
                if (b >> (7 - lane)) & 1 != 0 {
                    shuf[b][2 * lane] = rank * 2;
                    shuf[b][2 * lane + 1] = rank * 2 + 1;
                    lo_idx[b][lane] = 0x80;
                    rank += 1;
                } else {
                    lo_idx[b][lane] = nonrank;
                    nonrank += 1;
                }
            }
        }
        AnchorLut { rows, onehot, shuf, lo_idx }
    })
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_klsb_avx2() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| is_x86_feature_detected!("avx2") && is_x86_feature_detected!("popcnt"))
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_klsb_avx512() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| {
        has_klsb_avx2()
            && is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl")
    })
}


/// Patch escaped 16-bit lanes of one 16-element half from the record's escape pool.
///
/// `rank` is the running escape rank within the block and is advanced by the escape count of
/// this half. Mirrors the q12h reference kernel: each set bitmap bit broadcasts its absolute
/// u16 pool entry and patches its 16-bit lane with one branchless `vpblendvb` against a
/// one-hot 256-bit mask. No shuffle-plan density split or scalar fallback is needed.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
#[inline]
unsafe fn patch_escapes_masks_avx2(
    bits: __m256i,
    mm0: u32,
    mm1: u32,
    poolp: *const u8,
    rank: &mut usize,
    _pool_len: usize,
    _lut_shuf: *const [u8; 16],
    onehot: *const u8,
) -> __m256i {
    unsafe {
        if (mm0 | mm1) == 0 {
            return bits;
        }
        let mut bits = bits;
        let mut mm0 = mm0;
        let mut mm1 = mm1;
        while mm0 != 0 {
            let lz = (mm0 as u8).leading_zeros() as usize;
            let off = 2 * *rank;
            let val = u16::from_le_bytes([*poolp.add(off), *poolp.add(off + 1)]);
            *rank += 1;
            let mask = _mm256_loadu_si256(onehot.add(lz * 32) as *const __m256i);
            bits = _mm256_blendv_epi8(bits, _mm256_set1_epi16(val as i16), mask);
            mm0 &= !(1u32 << (7 - lz));
        }
        while mm1 != 0 {
            let lz = (mm1 as u8).leading_zeros() as usize;
            let off = 2 * *rank;
            let val = u16::from_le_bytes([*poolp.add(off), *poolp.add(off + 1)]);
            *rank += 1;
            let mask = _mm256_loadu_si256(onehot.add((8 + lz) * 32) as *const __m256i);
            bits = _mm256_blendv_epi8(bits, _mm256_set1_epi16(val as i16), mask);
            mm1 &= !(1u32 << (7 - lz));
        }
        bits
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
#[inline]
unsafe fn patch_escapes_avx2(
    bits: __m256i,
    recp: *const u8,
    local_half: usize,
    rank: &mut usize,
    pool_room: usize,
    lut_shuf: *const [u8; 16],
    onehot: *const u8,
) -> __m256i {
    unsafe {
        let bbyte = local_half >> 3;
        let mm0 = *recp.add(bbyte) as u32;
        let mm1 = *recp.add(bbyte + 1) as u32;
        if (mm0 | mm1) == 0 {
            return bits;
        }
        patch_escapes_masks_avx2(
            bits, mm0, mm1, recp.add(REC_FIXED), rank, pool_room, lut_shuf, onehot,
        )
    }
}

/// Reconstruct 16 exact BF16 bit patterns for one 16-element half of a 32-group.
///
/// `idx_bytes` holds the 16 Q4 nibble indices (0..15) as bytes, `tlo`/`thi` are the scale's
/// 16-entry anchor LUT rows, `local_half` is the 16-aligned position in the 256-element block,
/// and `rank` is the running escape rank within that block.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
#[inline]
unsafe fn decode_half_avx2(
    recp: *const u8,
    idx_bytes: __m128i,
    tlo: __m128i,
    thi: __m128i,
    local_half: usize,
    rank: &mut usize,
    pool_room: usize,
    lut_shuf: *const [u8; 16],
    onehot: *const u8,
) -> __m256i {
    unsafe {
        let lo_b = _mm_shuffle_epi8(tlo, idx_bytes);
        let hi_b = _mm_shuffle_epi8(thi, idx_bytes);
        let anchor = _mm256_or_si256(
            _mm256_cvtepu8_epi16(lo_b),
            _mm256_slli_epi16(_mm256_cvtepu8_epi16(hi_b), 8),
        );
        let off16 = _mm256_cvtepu8_epi16(_mm_loadu_si128(
            recp.add(32 + local_half) as *const __m128i
        ));
        // bits = anchor + (delta if anchor >= 0 else -delta); `| 1` keeps the sign of a +0 anchor
        // positive so vpsignw does not zero delta (vpsignw maps a zero sign operand to zero).
        let sign_op = _mm256_or_si256(anchor, _mm256_set1_epi16(1));
        let bits = _mm256_add_epi16(anchor, _mm256_sign_epi16(off16, sign_op));
        patch_escapes_avx2(bits, recp, local_half, rank, pool_room, lut_shuf, onehot)
    }
}

/// Decode 16 exact BF16 bit patterns of one 16-element half from a validated v4 block view.
///
/// Escapes come from the Q4 q==0 base mask plus the sparse exception table collapsed into
/// `esc_bmp`; non-escaped deltas are expanded from the compact lo stream with a 256-entry
/// shufflection budget, then escape values are patched from the absolute u16 pool.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
#[inline]
unsafe fn decode_half_v4_avx2(
    ctx: &V4BlockCtx,
    idx_bytes: __m128i,
    tlo: __m128i,
    thi: __m128i,
    local_half: usize,
    lo_off: &mut usize,
    rank: &mut usize,
    lo_shuf: *const [u8; 16],
    lut_shuf: *const [u8; 16],
    onehot: *const u8,
) -> __m256i {
    unsafe {
        let bbyte = local_half >> 3;
        let m0 = ctx.esc_bmp[bbyte] as u32;
        let m1 = ctx.esc_bmp[bbyte + 1] as u32;
        let pop0 = m0.count_ones();
        let pop1 = m1.count_ones();
        let k0 = 8u32 - pop0;
        let k1 = 8u32 - pop1;
        let ia = _mm_loadu_si128(lo_shuf.add(m0 as usize) as *const __m128i);
        let ib = _mm_loadu_si128(lo_shuf.add(m1 as usize) as *const __m128i);
        let idxv = _mm_unpacklo_epi64(ia, ib);
        let add = _mm_and_si128(
            _mm_set1_epi8(k0 as i8),
            _mm_set_epi64x(-1, 0),
        );
        let idxv = _mm_add_epi8(idxv, add);
        let lo_raw = _mm_loadu_si128(ctx.lo_ptr.add(*lo_off) as *const __m128i);
        let lo_b = _mm_shuffle_epi8(lo_raw, idxv);
        *lo_off += (k0 + k1) as usize;

        let lo_anchor = _mm_shuffle_epi8(tlo, idx_bytes);
        let hi_anchor = _mm_shuffle_epi8(thi, idx_bytes);
        let anchor = _mm256_or_si256(
            _mm256_cvtepu8_epi16(lo_anchor),
            _mm256_slli_epi16(_mm256_cvtepu8_epi16(hi_anchor), 8),
        );
        let off16 = _mm256_cvtepu8_epi16(lo_b);
        let sign_op = _mm256_or_si256(anchor, _mm256_set1_epi16(1));
        let bits = _mm256_add_epi16(anchor, _mm256_sign_epi16(off16, sign_op));
        patch_escapes_masks_avx2(
            bits, m0, m1, ctx.pool_ptr, rank, ctx.pool_len, lut_shuf, onehot,
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
#[inline]
unsafe fn widen_bits16(bits: __m256i) -> (__m256, __m256) {
    let lo = _mm256_castsi256_si128(bits);
    let hi = _mm256_extracti128_si256(bits, 1);
    let v0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(lo), 16));
    let v1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(hi), 16));
    (v0, v1)
}

/// Accumulate one 8-lane product `acc + w * x` without paying the x86 subnormal
/// multiply/add assist when a lane's product is provably too small to change a normal
/// accumulator (or the accumulator is already Inf/NaN).
///
/// A subnormal result or operand makes `vmulps`/`vaddps` take a microcoded slow path on
/// Intel (tens of cycles per instruction). When the exact bound `|w*x| < ulp(acc)/2`
/// holds, IEEE round-to-nearest leaves `acc` unchanged, so the lane is masked to zero
/// before the multiply. `black_box` keeps LLVM from hoisting the multiply above the mask
/// (`and(w,m)*and(x,m)` would otherwise be rewritten to `and(w*x,m)`, executing the slow
/// multiply on the subnormal operands anyway). Masked lanes with a zero product are
/// skipped only when the sign/NaN payload of `acc` is provably preserved.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
#[allow(unused_unsafe)]
#[inline]
unsafe fn accum8_safe_avx2(acc: __m256, w: __m256, x: __m256) -> __m256 {
    unsafe {
        let zero = _mm256_setzero_si256();
        let absmask = _mm256_set1_epi32(0x7fff_ffffu32 as i32);
        let effmask = _mm256_set1_epi32(0xff);
        let c255 = _mm256_set1_epi32(255);
        let wabs = _mm256_and_si256(_mm256_castps_si256(w), absmask);
        let xabs = _mm256_and_si256(_mm256_castps_si256(x), absmask);
        let aabs = _mm256_and_si256(_mm256_castps_si256(acc), absmask);
        let wzero = _mm256_cmpeq_epi32(wabs, zero);
        let xzero = _mm256_cmpeq_epi32(xabs, zero);
        let wexp = _mm256_and_si256(_mm256_srli_epi32(wabs, 23), effmask);
        let xexp = _mm256_and_si256(_mm256_srli_epi32(xabs, 23), effmask);
        let aexp = _mm256_and_si256(_mm256_srli_epi32(aabs, 23), effmask);
        let wfin = _mm256_cmpgt_epi32(c255, wexp);
        let xfin = _mm256_cmpgt_epi32(c255, xexp);
        let anorm = _mm256_and_si256(
            _mm256_cmpgt_epi32(aexp, zero),
            _mm256_cmpgt_epi32(c255, aexp),
        );
        let expsum = _mm256_add_epi32(wexp, xexp);
        // |w| < 2^(wexp-126), |x| < 2^(xexp-126); half ulp(acc) >= 2^(aexp-151).
        // Strictly below half ulp iff wexp + xexp - 252 < aexp - 151, i.e. aexp > expsum - 101.
        let cond = _mm256_cmpgt_epi32(aexp, _mm256_sub_epi32(expsum, _mm256_set1_epi32(101)));
        let skip_zero = _mm256_or_si256(
            _mm256_and_si256(wzero, xfin),
            _mm256_and_si256(xzero, wfin),
        );
        // NaN accumulator: finite product leaves the quiet NaN payload unchanged.
        // Inf accumulator: any finite product below overflow leaves +/-Inf unchanged.
        let acc_ext = _mm256_cmpeq_epi32(aexp, c255);
        let acc_inf = _mm256_and_si256(
            acc_ext,
            _mm256_cmpeq_epi32(aabs, _mm256_set1_epi32(0x7f80_0000u32 as i32)),
        );
        let acc_nan = _mm256_andnot_si256(acc_inf, acc_ext);
        let no_ovf = _mm256_cmpgt_epi32(_mm256_set1_epi32(380), expsum);
        let acc_extreme = _mm256_or_si256(acc_nan, _mm256_and_si256(acc_inf, no_ovf));
        let skip_tiny = _mm256_and_si256(
            wfin,
            _mm256_and_si256(
                xfin,
                _mm256_or_si256(_mm256_and_si256(anorm, cond), acc_extreme),
            ),
        );
        let skip = _mm256_or_si256(skip_zero, skip_tiny);
        if _mm256_testz_si256(skip, skip) != 0 {
            return _mm256_add_ps(acc, _mm256_mul_ps(w, x));
        }
        let keep = _mm256_castsi256_ps(_mm256_andnot_si256(skip, _mm256_set1_epi32(-1)));
        let w_safe = std::hint::black_box(_mm256_and_ps(w, keep));
        let x_safe = std::hint::black_box(_mm256_and_ps(x, keep));
        _mm256_add_ps(acc, _mm256_mul_ps(w_safe, x_safe))
    }
}

/// True when either 16-lane decoded half contains a weight magnitude below `2^-125`
/// (BF16 abs bits < 0x0100: zero, subnormal, or tiny normal). Those groups take the
/// subnormal-safe accumulation path so tiny escaped/decoded values in nonzero-scale
/// groups do not pay the x86 subnormal multiply/add assist.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn group_needs_safe_avx2(bits0: __m256i, bits1: __m256i) -> bool {
    let absmask = _mm256_set1_epi16(0x7fff);
    let a0 = _mm256_and_si256(bits0, absmask);
    let a1 = _mm256_and_si256(bits1, absmask);
    let minabs = _mm256_min_epu16(a0, a1);
    let tiny = _mm256_cmpgt_epi16(_mm256_set1_epi16(0x0100), minabs);
    _mm256_testz_si256(tiny, tiny) == 0
}

/// Row-level fast-path precondition for plain `mul_ps` + `add_ps` (no per-group safe masking).
///
/// When every Q4 scale in the block is a normal finite f16 at or above `0x0400`, every decoded
/// non-escaped anchor has BF16 magnitude >= ~`2^-17` even after its 8-bit delta; when every pool
/// u16 is zero or a normal finite BF16 magnitude >= `0x0100` and every activation lane is zero or
/// a normal finite f32 >= `2^-109`, all products are normal finite (or exact zero), so no x86
/// subnormal multiply/add assist can hit `accum8_safe_avx2`'s slow path. Anything else (zero /
/// subnormal scales, tiny/subnormal/NaN/Inf escapes or activations) selects the exact safe path.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn pool_plain_ok_avx2(poolp: *const u8, pool_bytes: usize) -> bool {
    unsafe {
        let words = pool_bytes / 2;
        let absmask = _mm256_set1_epi16(0x7fff);
        let zero = _mm256_setzero_si256();
        let min = _mm256_set1_epi16(0x0100);
        let ge_inf = _mm256_set1_epi16(0x7f7f);
        let mut i = 0usize;
        while i + 16 <= words {
            let v = _mm256_loadu_si256(poolp.add(2 * i) as *const __m256i);
            let a = _mm256_and_si256(v, absmask);
            let is_zero = _mm256_cmpeq_epi16(a, zero);
            let too_small = _mm256_cmpgt_epi16(min, a);
            let non_finite = _mm256_cmpgt_epi16(a, ge_inf);
            let bad = _mm256_andnot_si256(is_zero, _mm256_or_si256(too_small, non_finite));
            if _mm256_testz_si256(bad, bad) == 0 {
                return false;
            }
            i += 16;
        }
        while i < words {
            let a = u16::from_le_bytes([*poolp.add(2 * i), *poolp.add(2 * i + 1)]) & 0x7fff;
            if a != 0 && (a < 0x0100 || a >= 0x7f80) {
                return false;
            }
            i += 1;
        }
        true
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn activations_plain_ok_avx2(xp: *const f32, n: usize) -> bool {
    unsafe {
        let absmask = _mm256_set1_epi32(0x7fff_ffffu32 as i32);
        let min_bits = _mm256_set1_epi32(0x08ff_ffff);
        let max_bits = _mm256_set1_epi32(0x7f80_0000);
        let mut i = 0usize;
        while i + 8 <= n {
            let u = _mm256_castps_si256(_mm256_loadu_ps(xp.add(i)));
            let a = _mm256_and_si256(u, absmask);
            let is_zero = _mm256_cmpeq_epi32(a, _mm256_setzero_si256());
            let big_enough = _mm256_cmpgt_epi32(a, min_bits);
            let finite = _mm256_cmpgt_epi32(max_bits, a);
            let ok = _mm256_or_si256(is_zero, _mm256_and_si256(big_enough, finite));
            if _mm256_movemask_ps(_mm256_castsi256_ps(ok)) != 0xff {
                return false;
            }
            i += 8;
        }
        while i < n {
            let a = xp.add(i).read_unaligned().to_bits() & 0x7fff_ffff;
            if a != 0 && (a < 0x0900_0000 || a >= 0x7f80_0000) {
                return false;
            }
            i += 1;
        }
        true
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn block_dot_plain_ok_avx2_x(
    qb: *const u8,
    poolp: *const u8,
    pool_bytes: usize,
    x_plain: bool,
) -> bool {
    unsafe {
        #[cfg(test)]
        if KLSB_TEST_FORCE_SAFE.with(|c| c.get()) {
            return false;
        }
        if !x_plain {
            return false;
        }
        for gi in 0..8usize {
            let d = u16::from_le_bytes([*qb.add(gi * Q4_0_BLOCK_BYTES), *qb.add(gi * Q4_0_BLOCK_BYTES + 1)])
                & 0x7fff;
            if !(0x0400..=0x7bff).contains(&d) {
                return false;
            }
        }
        pool_plain_ok_avx2(poolp, pool_bytes)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn block_dot_plain_ok_avx2(
    qb: *const u8,
    poolp: *const u8,
    pool_bytes: usize,
    xp: *const f32,
) -> bool {
    unsafe { block_dot_plain_ok_avx2_x(qb, poolp, pool_bytes, activations_plain_ok_avx2(xp, 256)) }
}

/// AVX-512 helper for zero-scale groups: delegate each 16-lane half to the AVX2
/// subnormal-safe accumulator so the lane order and skip rules are identical.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt,avx512f")]
#[inline]
unsafe fn accum16_safe_avx512(acc: __m512, bits: __m256i, xp: *const f32) -> __m512 {
    unsafe {
        let mut a = [0f32; 16];
        _mm512_storeu_ps(a.as_mut_ptr(), acc);
        let (w0, w1) = widen_bits16(bits);
        let r0 = accum8_safe_avx2(_mm256_loadu_ps(a.as_ptr()), w0, _mm256_loadu_ps(xp));
        let r1 = accum8_safe_avx2(
            _mm256_loadu_ps(a.as_ptr().add(8)),
            w1,
            _mm256_loadu_ps(xp.add(8)),
        );
        _mm256_storeu_ps(a.as_mut_ptr(), r0);
        _mm256_storeu_ps(a.as_mut_ptr().add(8), r1);
        _mm512_loadu_ps(a.as_ptr())
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
#[inline]
unsafe fn rank_before_avx2(bmp: *const u8, local: usize) -> usize {
    unsafe {
        let full = local / 8;
        let mut rank = 0usize;
        for j in 0..full {
            rank += (*bmp.add(j)).count_ones() as usize;
        }
        let rem = local % 8;
        if rem > 0 {
            let b = *bmp.add(full);
            rank += (b & (0xffu8 << (8 - rem))).count_ones() as usize;
        }
        rank
    }
}

#[inline]
unsafe fn validate_record_span_raw(
    path: &Path,
    name: &str,
    block: u64,
    cur: u64,
    next: u64,
    rec_bytes: u64,
    rec_base: *const u8,
    rec_len: usize,
) -> Result<(usize, usize), String> {
    unsafe {
        if cur > next || next > rec_bytes {
            return Err(format!(
                "KLSB sidecar {}: tensor {}: malformed record index at block {block} (idx {cur}..{next}, rec_bytes {rec_bytes})",
                path.display(), name
            ));
        }
        let next_usize = match usize::try_from(next) {
            Ok(v) => v,
            Err(_) => return Err(format!(
                "KLSB sidecar {}: tensor {}: record end {next} overflows usize at block {block}",
                path.display(), name
            )),
        };
        if next_usize > rec_len {
            return Err(format!(
                "KLSB sidecar {}: tensor {}: record end {next} past record slice length {rec_len} at block {block} (rec_bytes {rec_bytes})",
                path.display(), name
            ));
        }
        let start = match usize::try_from(cur) {
            Ok(v) => v,
            Err(_) => return Err(format!(
                "KLSB sidecar {}: tensor {}: record offset {cur} overflows usize at block {block}",
                path.display(), name
            )),
        };
        let Some(rlen) = next_usize.checked_sub(start) else {
            return Err(format!(
                "KLSB sidecar {}: tensor {}: malformed record range {cur}..{next} at block {block}",
                path.display(), name
            ));
        };
        if rlen < REC_FIXED || rlen > REC_FIXED + 512 || rlen % 2 != 0 {
            return Err(format!(
                "KLSB sidecar {}: tensor {}: malformed record framing at block {block}: length {rlen} (idx {cur}..{next}, rec_bytes {rec_bytes})",
                path.display(), name
            ));
        }
        // `rlen >= REC_FIXED` and `next <= rec_len` make the 32-byte bitmap read in bounds.
        let rp = rec_base.add(start);
        let mut total = 0usize;
        for j in 0..4 {
            let w = (rp.add(j * 8) as *const u64).read_unaligned();
            total += w.count_ones() as usize;
        }
        let expected = REC_FIXED + total * 2;
        if rlen != expected {
            return Err(format!(
                "KLSB sidecar {}: tensor {}: malformed record framing at block {block}: length {rlen}, bitmap escapes {total}, expected {expected} (idx {cur}..{next}, rec_bytes {rec_bytes})",
                path.display(), name
            ));
        }
        Ok((start, next_usize))
    }
}

#[inline]
unsafe fn validate_block_span_raw(
    path: &Path,
    name: &str,
    idxp: *const u8,
    rec_base: *const u8,
    rec_len: usize,
    rec_bytes: u64,
    nblocks: u64,
    blk: u64,
    check_prev: bool,
) -> Result<(usize, usize), String> {
    unsafe {
        if blk >= nblocks {
            return Err(format!(
                "KLSB sidecar {}: tensor {}: block {blk} out of range (nblocks {nblocks})",
                path.display(), name
            ));
        }
        let read_idx = |b: u64| -> u64 {
            (idxp.add((b as usize) * 8) as *const u64).read_unaligned()
        };
        let cur = read_idx(blk);
        let next = if blk + 1 < nblocks { read_idx(blk + 1) } else { rec_bytes };
        if check_prev {
            if blk == 0 {
                if cur != 0 {
                    return Err(format!(
                        "KLSB sidecar {}: tensor {}: malformed record index at block 0 (idx {cur}, expected 0, rec_bytes {rec_bytes})",
                        path.display(), name
                    ));
                }
            } else {
                let prev = read_idx(blk - 1);
                validate_record_span_raw(path, name, blk - 1, prev, cur, rec_bytes, rec_base, rec_len)?;
            }
        }
        validate_record_span_raw(path, name, blk, cur, next, rec_bytes, rec_base, rec_len)
    }
}

/// Resolve one 256-element record with exact v2 index/contiguity/framing checks.
/// Panics with tensor/block/offset context on malformed sidecar data.
/// Resolve the raw record span of a v4 block from its per-tensor (u32 or u64) index.
#[inline]
unsafe fn read_raw_idx_width(idxp: *const u8, blk: u64, width: u8) -> u64 {
    unsafe {
        let p = idxp.add((blk as usize) * width as usize);
        match width {
            4 => (p as *const u32).read_unaligned() as u64,
            _ => (p as *const u64).read_unaligned(),
        }
    }
}

#[inline]
unsafe fn resolve_block_v4_span_raw(
    path: &Path,
    e: &KlsbEntry,
    idxp: *const u8,
    rec_base: *const u8,
    rec_len: usize,
    rec_bytes: u64,
    nblocks: u64,
    blk: u64,
    check_prev: bool,
) -> (*const u8, usize) {
    unsafe {
        if blk >= nblocks {
            panic!(
                "KLSB sidecar {}: tensor {}: block {blk} out of range (nblocks {nblocks})",
                path.display(), e.name
            );
        }
        let cur = read_raw_idx_width(idxp, blk, e.idx_width);
        let next = if blk + 1 < nblocks {
            read_raw_idx_width(idxp, blk + 1, e.idx_width)
        } else {
            rec_bytes
        };
        if blk == 0 && cur != 0 {
            panic!(
                "KLSB sidecar {}: tensor {}: malformed record index at block 0 (idx {cur}, expected 0, rec_bytes {rec_bytes})",
                path.display(), e.name
            );
        }
        if check_prev && blk > 0 {
            let prev = read_raw_idx_width(idxp, blk - 1, e.idx_width);
            if prev > cur {
                panic!(
                    "KLSB sidecar {}: tensor {}: malformed record index at block {blk} (idx {cur}, prev {prev}, rec_bytes {rec_bytes})",
                    path.display(), e.name
                );
            }
        }
        if cur > next || next > rec_bytes {
            panic!(
                "KLSB sidecar {}: tensor {}: malformed record index at block {blk} (idx {cur}..{next}, rec_bytes {rec_bytes})",
                path.display(), e.name
            );
        }
        let start = usize::try_from(cur).unwrap_or_else(|_| panic!(
            "KLSB sidecar {}: tensor {}: record offset {cur} overflows usize at block {blk}",
            path.display(), e.name
        ));
        let end = usize::try_from(next).unwrap_or_else(|_| panic!(
            "KLSB sidecar {}: tensor {}: record end {next} overflows usize at block {blk}",
            path.display(), e.name
        ));
        if end > rec_len {
            panic!(
                "KLSB sidecar {}: tensor {}: record end {next} past record slice length {rec_len} at block {blk} (rec_bytes {rec_bytes})",
                path.display(), e.name
            );
        }
        (rec_base.add(start), end - start)
    }
}

#[inline]
fn prepare_v4_block_raw(
    k: &Klsb,
    e: &KlsbEntry,
    q4: &[u8],
    blk: u64,
    rec_ptr: *const u8,
    rec_len: usize,
    pool_scratch: &mut [u16; 256],
    lo_scratch: &mut [u8; 256],
    trusted: bool,
) -> V4BlockCtx {
    // SAFETY: callers resolved `rec_ptr..rec_ptr+rec_len` inside the mapped record slice.
    let rec = unsafe { std::slice::from_raw_parts(rec_ptr, rec_len) };
    k.decode_v4_block(e, q4, blk, rec, pool_scratch, lo_scratch, trusted)
}

#[inline]
fn v4_rank_lo_before(ctx: &V4BlockCtx, local: usize) -> (usize, usize) {
    let rank = esc_before(&ctx.esc_bmp, local);
    (rank, local - rank)
}

/// Walk all real elements of one validated v4 block in ascending order, invoking `cb(local, bits)`.
/// Returns false only if the supplied Q4_0 tensor slice is too short for the block.
fn walk_v4_block_bits<F: FnMut(usize, u16)>(
    q4: &[u8],
    n_elems: u64,
    blk: u64,
    ctx: &V4BlockCtx,
    mut cb: F,
) -> bool {
    let Some(block_start) = blk.checked_mul(BLOCK_ELEMS) else { return false; };
    let real_in_block = if block_start >= n_elems {
        0usize
    } else {
        (n_elems - block_start).min(BLOCK_ELEMS) as usize
    };
    let Some(base_u64) = blk.checked_mul(8 * Q4_0_BLOCK_BYTES as u64) else { return false; };
    let Ok(base) = usize::try_from(base_u64) else { return false; };
    let groups = real_in_block / 32;
    if base.checked_add(groups * Q4_0_BLOCK_BYTES).is_none_or(|need| need > q4.len()) {
        return false;
    }
    let mut rank = 0usize;
    let mut lo_off = 0usize;
    for g in 0..groups {
        let qb = &q4[base + g * Q4_0_BLOCK_BYTES..base + (g + 1) * Q4_0_BLOCK_BYTES];
        let d = half::f16::from_le_bytes([qb[0], qb[1]]).to_f32();
        let mut anchors = [0u16; 16];
        for (qq, a) in anchors.iter_mut().enumerate() {
            *a = bf16_ceil_bits(((qq as f32 - 8.0) - 0.5) * d);
        }
        let qs = &qb[2..18];
        for p in 0..32usize {
            let local = g * 32 + p;
            let bits = if esc_bit(&ctx.esc_bmp, local) {
                let off = 2 * rank;
                rank += 1;
                // SAFETY: validated record framing guarantees `off + 2 <= ctx.pool_len`.
                unsafe { u16::from_le_bytes([*ctx.pool_ptr.add(off), *ctx.pool_ptr.add(off + 1)]) }
            } else {
                let delta = unsafe { *ctx.lo_ptr.add(lo_off) } as i32;
                lo_off += 1;
                let qn = if p < 16 { qs[p] & 0x0f } else { qs[p - 16] >> 4 };
                let anchor = anchors[qn as usize];
                let mask: i32 = if anchor >> 15 != 0 { -1 } else { 0 };
                (anchor as i32 + ((delta ^ mask) - mask)) as u16
            };
            cb(local, bits);
        }
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
#[inline]
unsafe fn prefetch_klsb_avx2(
    idxp: *const u8,
    rec_base: *const u8,
    rec_len: usize,
    rec_bytes: u64,
    nblocks: u64,
    pb: u64,
    q4p: *const u8,
    q4_len: usize,
    q4_ahead: usize,
) {
    unsafe {
        if pb < nblocks {
            let ib = (pb as usize) * 8;
            _mm_prefetch(idxp.add(ib) as *const i8, _MM_HINT_T0);
            let off = (idxp.add(ib) as *const u64).read_unaligned();
            if off < rec_bytes {
                let start = off as usize;
                if start < rec_len {
                    let rp = rec_base.add(start);
                    for k in [0usize, 64, 128, 192, 256, 320, 384, 448] {
                        if start.saturating_add(k) < rec_len {
                            _mm_prefetch(rp.add(k) as *const i8, _MM_HINT_T0);
                        }
                    }
                }
            }
        }
        if q4_ahead.saturating_add(Q4_0_BLOCK_BYTES) <= q4_len {
            _mm_prefetch(q4p.add(q4_ahead) as *const i8, _MM_HINT_T0);
            if q4_ahead.saturating_add(64) <= q4_len {
                _mm_prefetch(q4p.add(q4_ahead + 64) as *const i8, _MM_HINT_T0);
            }
            if q4_ahead.saturating_add(128) <= q4_len {
                _mm_prefetch(q4p.add(q4_ahead + 128) as *const i8, _MM_HINT_T0);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
#[inline]
unsafe fn prefetch_klsb_v4_avx2(
    idxp: *const u8,
    idx_width: u8,
    rec_base: *const u8,
    rec_len: usize,
    rec_bytes: u64,
    nblocks: u64,
    pb: u64,
    q4p: *const u8,
    q4_len: usize,
    q4_ahead: usize,
) {
    unsafe {
        if pb < nblocks {
            let ib = (pb as usize) * idx_width as usize;
            _mm_prefetch(idxp.add(ib) as *const i8, _MM_HINT_T0);
            let off = read_raw_idx_width(idxp, pb, idx_width);
            if off < rec_bytes {
                let start = off as usize;
                if start < rec_len {
                    let rp = rec_base.add(start);
                    for k in [0usize, 64, 128, 192, 256, 320, 384] {
                        if start.saturating_add(k) < rec_len {
                            _mm_prefetch(rp.add(k) as *const i8, _MM_HINT_T0);
                        }
                    }
                }
            }
        }
        if q4_ahead.saturating_add(Q4_0_BLOCK_BYTES) <= q4_len {
            _mm_prefetch(q4p.add(q4_ahead) as *const i8, _MM_HINT_T0);
            if q4_ahead.saturating_add(64) <= q4_len {
                _mm_prefetch(q4p.add(q4_ahead + 64) as *const i8, _MM_HINT_T0);
            }
            if q4_ahead.saturating_add(128) <= q4_len {
                _mm_prefetch(q4p.add(q4_ahead + 128) as *const i8, _MM_HINT_T0);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn bf16_round_vec_avx2(x: &[f32], out: &mut [f32]) {
    unsafe {
        let n = x.len();
        let xp = x.as_ptr();
        let op = out.as_mut_ptr();
        let vmag = _mm256_set1_epi32(0x7fff_ffffu32 as i32);
        let vinf = _mm256_set1_epi32(0x7f80_0000u32 as i32);
        let v7fff = _mm256_set1_epi32(0x7fff);
        let vone = _mm256_set1_epi32(1);
        let v64 = _mm256_set1_epi32(64);
        let vmask = _mm256_set1_epi32(0xffff_0000u32 as i32);
        let mut i = 0usize;
        while i + 8 <= n {
            let u = _mm256_loadu_si256(xp.add(i) as *const __m256i);
            let mag = _mm256_and_si256(u, vmag);
            let is_nan = _mm256_cmpgt_epi32(mag, vinf);
            let lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), vone);
            let rounded = _mm256_and_si256(
                _mm256_add_epi32(u, _mm256_add_epi32(v7fff, lsb)),
                vmask,
            );
            let qnan = _mm256_slli_epi32(
                _mm256_or_si256(_mm256_srli_epi32(u, 16), v64),
                16,
            );
            let res = _mm256_blendv_epi8(rounded, qnan, is_nan);
            _mm256_storeu_si256(op.add(i) as *mut __m256i, res);
            i += 8;
        }
        while i < n {
            *op.add(i) = bf16_round_f32(*xp.add(i));
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn exact_dot_row_avx2(row: &[f32], x: &[f32]) -> f32 {
    unsafe {
        let n = row.len();
        let rp = row.as_ptr();
        let xp = x.as_ptr();
        let mut c1 = _mm256_setzero_ps();
        let mut c2 = _mm256_setzero_ps();
        let mut c3 = _mm256_setzero_ps();
        let mut c4 = _mm256_setzero_ps();
        let absmask = _mm256_set1_epi32(0x7fff_ffffu32 as i32);
        let tiny_thresh = _mm256_set1_epi32(0x0100_0000u32 as i32);
        let mut g = 0usize;
        while g < n {
            let r = rp.add(g);
            let xr = xp.add(g);
            let w0 = _mm256_loadu_ps(r);
            let w1 = _mm256_loadu_ps(r.add(8));
            let w2 = _mm256_loadu_ps(r.add(16));
            let w3 = _mm256_loadu_ps(r.add(24));
            let m0 = _mm256_and_si256(_mm256_castps_si256(w0), absmask);
            let m1 = _mm256_and_si256(_mm256_castps_si256(w1), absmask);
            let m2 = _mm256_and_si256(_mm256_castps_si256(w2), absmask);
            let m3 = _mm256_and_si256(_mm256_castps_si256(w3), absmask);
            let m01 = _mm256_min_epu32(m0, m1);
            let m23 = _mm256_min_epu32(m2, m3);
            let minmag = _mm256_min_epu32(m01, m23);
            let tiny = _mm256_cmpgt_epi32(tiny_thresh, minmag);
            if _mm256_testz_si256(tiny, tiny) != 0 {
                c1 = _mm256_add_ps(c1, _mm256_mul_ps(w0, _mm256_loadu_ps(xr)));
                c2 = _mm256_add_ps(c2, _mm256_mul_ps(w1, _mm256_loadu_ps(xr.add(8))));
                c3 = _mm256_add_ps(c3, _mm256_mul_ps(w2, _mm256_loadu_ps(xr.add(16))));
                c4 = _mm256_add_ps(c4, _mm256_mul_ps(w3, _mm256_loadu_ps(xr.add(24))));
            } else {
                c1 = accum8_safe_avx2(c1, w0, _mm256_loadu_ps(xr));
                c2 = accum8_safe_avx2(c2, w1, _mm256_loadu_ps(xr.add(8)));
                c3 = accum8_safe_avx2(c3, w2, _mm256_loadu_ps(xr.add(16)));
                c4 = accum8_safe_avx2(c4, w3, _mm256_loadu_ps(xr.add(24)));
            }
            g += 32;
        }
        let mut acc = [0f32; 32];
        _mm256_storeu_ps(acc.as_mut_ptr(), c1);
        _mm256_storeu_ps(acc.as_mut_ptr().add(8), c2);
        _mm256_storeu_ps(acc.as_mut_ptr().add(16), c3);
        _mm256_storeu_ps(acc.as_mut_ptr().add(24), c4);
        exact_tree(&acc)
    }
}

/// Precompute one subnormal-safe flag per 32-element group of a reconstructed f32 row.
/// Shared across tokens in the batched multi-token helper so the tiny-value check is paid
/// once per weight group instead of once per token.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn row_group_safe_flags_avx2(row: &[f32], flags: &mut [u8]) -> bool {
    let groups = row.len() / 32;
    let rp = row.as_ptr();
    let fp = flags.as_mut_ptr();
    let absmask = _mm256_set1_epi32(0x7fff_ffffu32 as i32);
    let tiny_thresh = _mm256_set1_epi32(0x0100_0000u32 as i32);
    let mut any = false;
    for g in 0..groups {
        let r = unsafe { rp.add(g * 32) };
        let w0 = unsafe { _mm256_loadu_ps(r) };
        let w1 = unsafe { _mm256_loadu_ps(r.add(8)) };
        let w2 = unsafe { _mm256_loadu_ps(r.add(16)) };
        let w3 = unsafe { _mm256_loadu_ps(r.add(24)) };
        let m0 = _mm256_and_si256(_mm256_castps_si256(w0), absmask);
        let m1 = _mm256_and_si256(_mm256_castps_si256(w1), absmask);
        let m2 = _mm256_and_si256(_mm256_castps_si256(w2), absmask);
        let m3 = _mm256_and_si256(_mm256_castps_si256(w3), absmask);
        let m01 = _mm256_min_epu32(m0, m1);
        let m23 = _mm256_min_epu32(m2, m3);
        let minmag = _mm256_min_epu32(m01, m23);
        let tiny = _mm256_cmpgt_epi32(tiny_thresh, minmag);
        let safe = _mm256_testz_si256(tiny, tiny) == 0;
        any |= safe;
        unsafe { *fp.add(g) = u8::from(safe); }
    }
    any
}

/// AVX2 row dot for rows with no subnormal/tiny weight groups: no per-group tiny check.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn exact_dot_row_avx2_plain(row: &[f32], x: &[f32]) -> f32 {
    unsafe {
        let n = row.len();
        let rp = row.as_ptr();
        let xp = x.as_ptr();
        let mut c1 = _mm256_setzero_ps();
        let mut c2 = _mm256_setzero_ps();
        let mut c3 = _mm256_setzero_ps();
        let mut c4 = _mm256_setzero_ps();
        let mut g = 0usize;
        while g < n {
            let r = rp.add(g);
            let xr = xp.add(g);
            c1 = _mm256_add_ps(c1, _mm256_mul_ps(_mm256_loadu_ps(r), _mm256_loadu_ps(xr)));
            c2 = _mm256_add_ps(c2, _mm256_mul_ps(_mm256_loadu_ps(r.add(8)), _mm256_loadu_ps(xr.add(8))));
            c3 = _mm256_add_ps(c3, _mm256_mul_ps(_mm256_loadu_ps(r.add(16)), _mm256_loadu_ps(xr.add(16))));
            c4 = _mm256_add_ps(c4, _mm256_mul_ps(_mm256_loadu_ps(r.add(24)), _mm256_loadu_ps(xr.add(24))));
            g += 32;
        }
        let mut acc = [0f32; 32];
        _mm256_storeu_ps(acc.as_mut_ptr(), c1);
        _mm256_storeu_ps(acc.as_mut_ptr().add(8), c2);
        _mm256_storeu_ps(acc.as_mut_ptr().add(16), c3);
        _mm256_storeu_ps(acc.as_mut_ptr().add(24), c4);
        exact_tree(&acc)
    }
}

/// Two-token AVX2 plain row dot: interleaves two independent 32-lane accumulator sets so the
/// separate round-to-nearest multiply/add chains can saturate both FP pipes. Each token keeps
/// the exact same ascending 32-element accumulation order and reference tree as the single dot.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn exact_dot_row_avx2_plain_pair(row: &[f32], x0: &[f32], x1: &[f32]) -> (f32, f32) {
    unsafe {
        let n = row.len();
        let rp = row.as_ptr();
        let p0 = x0.as_ptr();
        let p1 = x1.as_ptr();
        let (mut a0, mut a1, mut a2, mut a3) = (
            _mm256_setzero_ps(), _mm256_setzero_ps(),
            _mm256_setzero_ps(), _mm256_setzero_ps(),
        );
        let (mut b0, mut b1, mut b2, mut b3) = (
            _mm256_setzero_ps(), _mm256_setzero_ps(),
            _mm256_setzero_ps(), _mm256_setzero_ps(),
        );
        let mut g = 0usize;
        while g < n {
            let r = rp.add(g);
            let e0 = p0.add(g);
            let e1 = p1.add(g);
            let w0 = _mm256_loadu_ps(r);
            let w1 = _mm256_loadu_ps(r.add(8));
            let w2 = _mm256_loadu_ps(r.add(16));
            let w3 = _mm256_loadu_ps(r.add(24));
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(w0, _mm256_loadu_ps(e0)));
            b0 = _mm256_add_ps(b0, _mm256_mul_ps(w0, _mm256_loadu_ps(e1)));
            a1 = _mm256_add_ps(a1, _mm256_mul_ps(w1, _mm256_loadu_ps(e0.add(8))));
            b1 = _mm256_add_ps(b1, _mm256_mul_ps(w1, _mm256_loadu_ps(e1.add(8))));
            a2 = _mm256_add_ps(a2, _mm256_mul_ps(w2, _mm256_loadu_ps(e0.add(16))));
            b2 = _mm256_add_ps(b2, _mm256_mul_ps(w2, _mm256_loadu_ps(e1.add(16))));
            a3 = _mm256_add_ps(a3, _mm256_mul_ps(w3, _mm256_loadu_ps(e0.add(24))));
            b3 = _mm256_add_ps(b3, _mm256_mul_ps(w3, _mm256_loadu_ps(e1.add(24))));
            g += 32;
        }
        let mut aa = [0f32; 32];
        let mut ba = [0f32; 32];
        _mm256_storeu_ps(aa.as_mut_ptr(), a0);
        _mm256_storeu_ps(aa.as_mut_ptr().add(8), a1);
        _mm256_storeu_ps(aa.as_mut_ptr().add(16), a2);
        _mm256_storeu_ps(aa.as_mut_ptr().add(24), a3);
        _mm256_storeu_ps(ba.as_mut_ptr(), b0);
        _mm256_storeu_ps(ba.as_mut_ptr().add(8), b1);
        _mm256_storeu_ps(ba.as_mut_ptr().add(16), b2);
        _mm256_storeu_ps(ba.as_mut_ptr().add(24), b3);
        (exact_tree(&aa), exact_tree(&ba))
    }
}

/// Two-token AVX2 flag-driven row dot (for rows containing tiny/subnormal groups).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn exact_dot_row_avx2_flags_pair(
    row: &[f32], x0: &[f32], x1: &[f32], flags: &[u8],
) -> (f32, f32) {
    unsafe {
        let n = row.len();
        let rp = row.as_ptr();
        let p0 = x0.as_ptr();
        let p1 = x1.as_ptr();
        let fp = flags.as_ptr();
        let (mut a0, mut a1, mut a2, mut a3) = (
            _mm256_setzero_ps(), _mm256_setzero_ps(),
            _mm256_setzero_ps(), _mm256_setzero_ps(),
        );
        let (mut b0, mut b1, mut b2, mut b3) = (
            _mm256_setzero_ps(), _mm256_setzero_ps(),
            _mm256_setzero_ps(), _mm256_setzero_ps(),
        );
        let mut g = 0usize;
        let mut gi = 0usize;
        while g < n {
            let r = rp.add(g);
            let e0 = p0.add(g);
            let e1 = p1.add(g);
            let w0 = _mm256_loadu_ps(r);
            let w1 = _mm256_loadu_ps(r.add(8));
            let w2 = _mm256_loadu_ps(r.add(16));
            let w3 = _mm256_loadu_ps(r.add(24));
            if *fp.add(gi) == 0 {
                a0 = _mm256_add_ps(a0, _mm256_mul_ps(w0, _mm256_loadu_ps(e0)));
                b0 = _mm256_add_ps(b0, _mm256_mul_ps(w0, _mm256_loadu_ps(e1)));
                a1 = _mm256_add_ps(a1, _mm256_mul_ps(w1, _mm256_loadu_ps(e0.add(8))));
                b1 = _mm256_add_ps(b1, _mm256_mul_ps(w1, _mm256_loadu_ps(e1.add(8))));
                a2 = _mm256_add_ps(a2, _mm256_mul_ps(w2, _mm256_loadu_ps(e0.add(16))));
                b2 = _mm256_add_ps(b2, _mm256_mul_ps(w2, _mm256_loadu_ps(e1.add(16))));
                a3 = _mm256_add_ps(a3, _mm256_mul_ps(w3, _mm256_loadu_ps(e0.add(24))));
                b3 = _mm256_add_ps(b3, _mm256_mul_ps(w3, _mm256_loadu_ps(e1.add(24))));
            } else {
                a0 = accum8_safe_avx2(a0, w0, _mm256_loadu_ps(e0));
                b0 = accum8_safe_avx2(b0, w0, _mm256_loadu_ps(e1));
                a1 = accum8_safe_avx2(a1, w1, _mm256_loadu_ps(e0.add(8)));
                b1 = accum8_safe_avx2(b1, w1, _mm256_loadu_ps(e1.add(8)));
                a2 = accum8_safe_avx2(a2, w2, _mm256_loadu_ps(e0.add(16)));
                b2 = accum8_safe_avx2(b2, w2, _mm256_loadu_ps(e1.add(16)));
                a3 = accum8_safe_avx2(a3, w3, _mm256_loadu_ps(e0.add(24)));
                b3 = accum8_safe_avx2(b3, w3, _mm256_loadu_ps(e1.add(24)));
            }
            g += 32;
            gi += 1;
        }
        let mut aa = [0f32; 32];
        let mut ba = [0f32; 32];
        _mm256_storeu_ps(aa.as_mut_ptr(), a0);
        _mm256_storeu_ps(aa.as_mut_ptr().add(8), a1);
        _mm256_storeu_ps(aa.as_mut_ptr().add(16), a2);
        _mm256_storeu_ps(aa.as_mut_ptr().add(24), a3);
        _mm256_storeu_ps(ba.as_mut_ptr(), b0);
        _mm256_storeu_ps(ba.as_mut_ptr().add(8), b1);
        _mm256_storeu_ps(ba.as_mut_ptr().add(16), b2);
        _mm256_storeu_ps(ba.as_mut_ptr().add(24), b3);
        (exact_tree(&aa), exact_tree(&ba))
    }
}

/// Two-token AVX-512 plain row dot.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt,avx512f,avx512bw,avx512vl")]
unsafe fn exact_dot_row_avx512_plain_pair(row: &[f32], x0: &[f32], x1: &[f32]) -> (f32, f32) {
    unsafe {
        let n = row.len();
        let rp = row.as_ptr();
        let p0 = x0.as_ptr();
        let p1 = x1.as_ptr();
        let (mut a0, mut a1) = (_mm512_setzero_ps(), _mm512_setzero_ps());
        let (mut b0, mut b1) = (_mm512_setzero_ps(), _mm512_setzero_ps());
        let mut g = 0usize;
        while g < n {
            let r = rp.add(g);
            let e0 = p0.add(g);
            let e1 = p1.add(g);
            let w0 = _mm512_loadu_ps(r);
            let w1 = _mm512_loadu_ps(r.add(16));
            a0 = _mm512_add_ps(a0, _mm512_mul_ps(w0, _mm512_loadu_ps(e0)));
            b0 = _mm512_add_ps(b0, _mm512_mul_ps(w0, _mm512_loadu_ps(e1)));
            a1 = _mm512_add_ps(a1, _mm512_mul_ps(w1, _mm512_loadu_ps(e0.add(16))));
            b1 = _mm512_add_ps(b1, _mm512_mul_ps(w1, _mm512_loadu_ps(e1.add(16))));
            g += 32;
        }
        let mut aa = [0f32; 32];
        let mut ba = [0f32; 32];
        _mm512_storeu_ps(aa.as_mut_ptr(), a0);
        _mm512_storeu_ps(aa.as_mut_ptr().add(16), a1);
        _mm512_storeu_ps(ba.as_mut_ptr(), b0);
        _mm512_storeu_ps(ba.as_mut_ptr().add(16), b1);
        (exact_tree(&aa), exact_tree(&ba))
    }
}

/// Two-token AVX-512 flag-driven row dot.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt,avx512f,avx512bw,avx512vl")]
unsafe fn exact_dot_row_avx512_flags_pair(
    row: &[f32], x0: &[f32], x1: &[f32], flags: &[u8],
) -> (f32, f32) {
    unsafe {
        let n = row.len();
        let rp = row.as_ptr();
        let p0 = x0.as_ptr();
        let p1 = x1.as_ptr();
        let fp = flags.as_ptr();
        let (mut a0, mut a1) = (_mm512_setzero_ps(), _mm512_setzero_ps());
        let (mut b0, mut b1) = (_mm512_setzero_ps(), _mm512_setzero_ps());
        let mut g = 0usize;
        let mut gi = 0usize;
        while g < n {
            let r = rp.add(g);
            let e0 = p0.add(g);
            let e1 = p1.add(g);
            let w0 = _mm512_loadu_ps(r);
            let w1 = _mm512_loadu_ps(r.add(16));
            if *fp.add(gi) == 0 {
                a0 = _mm512_add_ps(a0, _mm512_mul_ps(w0, _mm512_loadu_ps(e0)));
                b0 = _mm512_add_ps(b0, _mm512_mul_ps(w0, _mm512_loadu_ps(e1)));
                a1 = _mm512_add_ps(a1, _mm512_mul_ps(w1, _mm512_loadu_ps(e0.add(16))));
                b1 = _mm512_add_ps(b1, _mm512_mul_ps(w1, _mm512_loadu_ps(e1.add(16))));
            } else {
                a0 = accum16_safe_f32_avx512(a0, w0, e0);
                b0 = accum16_safe_f32_avx512(b0, w0, e1);
                a1 = accum16_safe_f32_avx512(a1, w1, e0.add(16));
                b1 = accum16_safe_f32_avx512(b1, w1, e1.add(16));
            }
            g += 32;
            gi += 1;
        }
        let mut aa = [0f32; 32];
        let mut ba = [0f32; 32];
        _mm512_storeu_ps(aa.as_mut_ptr(), a0);
        _mm512_storeu_ps(aa.as_mut_ptr().add(16), a1);
        _mm512_storeu_ps(ba.as_mut_ptr(), b0);
        _mm512_storeu_ps(ba.as_mut_ptr().add(16), b1);
        (exact_tree(&aa), exact_tree(&ba))
    }
}

/// AVX-512 row dot for rows with no subnormal/tiny weight groups.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt,avx512f,avx512bw,avx512vl")]
unsafe fn exact_dot_row_avx512_plain(row: &[f32], x: &[f32]) -> f32 {
    unsafe {
        let n = row.len();
        let rp = row.as_ptr();
        let xp = x.as_ptr();
        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut g = 0usize;
        while g < n {
            let r = rp.add(g);
            let xr = xp.add(g);
            a0 = _mm512_add_ps(a0, _mm512_mul_ps(_mm512_loadu_ps(r), _mm512_loadu_ps(xr)));
            a1 = _mm512_add_ps(a1, _mm512_mul_ps(_mm512_loadu_ps(r.add(16)), _mm512_loadu_ps(xr.add(16))));
            g += 32;
        }
        let mut acc = [0f32; 32];
        _mm512_storeu_ps(acc.as_mut_ptr(), a0);
        _mm512_storeu_ps(acc.as_mut_ptr().add(16), a1);
        exact_tree(&acc)
    }
}

/// Reference-order AVX2 row dot using precomputed per-group safe flags (identical bits to
/// `exact_dot_row_avx2`; the flag only selects the same subnormal-safe accumulator path).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn exact_dot_row_avx2_flags(row: &[f32], x: &[f32], flags: &[u8]) -> f32 {
    unsafe {
        let n = row.len();
        let rp = row.as_ptr();
        let xp = x.as_ptr();
        let fp = flags.as_ptr();
        let mut c1 = _mm256_setzero_ps();
        let mut c2 = _mm256_setzero_ps();
        let mut c3 = _mm256_setzero_ps();
        let mut c4 = _mm256_setzero_ps();
        let mut g = 0usize;
        let mut gi = 0usize;
        while g < n {
            let r = rp.add(g);
            let xr = xp.add(g);
            let w0 = _mm256_loadu_ps(r);
            let w1 = _mm256_loadu_ps(r.add(8));
            let w2 = _mm256_loadu_ps(r.add(16));
            let w3 = _mm256_loadu_ps(r.add(24));
            if *fp.add(gi) == 0 {
                c1 = _mm256_add_ps(c1, _mm256_mul_ps(w0, _mm256_loadu_ps(xr)));
                c2 = _mm256_add_ps(c2, _mm256_mul_ps(w1, _mm256_loadu_ps(xr.add(8))));
                c3 = _mm256_add_ps(c3, _mm256_mul_ps(w2, _mm256_loadu_ps(xr.add(16))));
                c4 = _mm256_add_ps(c4, _mm256_mul_ps(w3, _mm256_loadu_ps(xr.add(24))));
            } else {
                c1 = accum8_safe_avx2(c1, w0, _mm256_loadu_ps(xr));
                c2 = accum8_safe_avx2(c2, w1, _mm256_loadu_ps(xr.add(8)));
                c3 = accum8_safe_avx2(c3, w2, _mm256_loadu_ps(xr.add(16)));
                c4 = accum8_safe_avx2(c4, w3, _mm256_loadu_ps(xr.add(24)));
            }
            g += 32;
            gi += 1;
        }
        let mut acc = [0f32; 32];
        _mm256_storeu_ps(acc.as_mut_ptr(), c1);
        _mm256_storeu_ps(acc.as_mut_ptr().add(8), c2);
        _mm256_storeu_ps(acc.as_mut_ptr().add(16), c3);
        _mm256_storeu_ps(acc.as_mut_ptr().add(24), c4);
        exact_tree(&acc)
    }
}

/// Subnormal-safe 16-lane accumulator for an already-widened f32 weight vector (rare path).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt,avx512f,avx512bw,avx512vl")]
unsafe fn accum16_safe_f32_avx512(acc: __m512, w: __m512, xp: *const f32) -> __m512 {
    unsafe {
        let mut aa = [0f32; 16];
        let mut wa = [0f32; 16];
        _mm512_storeu_ps(aa.as_mut_ptr(), acc);
        _mm512_storeu_ps(wa.as_mut_ptr(), w);
        let lo = accum8_safe_avx2(
            _mm256_loadu_ps(aa.as_ptr()), _mm256_loadu_ps(wa.as_ptr()),
            _mm256_loadu_ps(xp),
        );
        let hi = accum8_safe_avx2(
            _mm256_loadu_ps(aa.as_ptr().add(8)), _mm256_loadu_ps(wa.as_ptr().add(8)),
            _mm256_loadu_ps(xp.add(8)),
        );
        _mm256_storeu_ps(aa.as_mut_ptr(), lo);
        _mm256_storeu_ps(aa.as_mut_ptr().add(8), hi);
        _mm512_loadu_ps(aa.as_ptr())
    }
}

/// AVX-512 reference-order row dot using precomputed per-group safe flags (16-lane accumulators).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt,avx512f,avx512bw,avx512vl")]
unsafe fn exact_dot_row_avx512_flags(row: &[f32], x: &[f32], flags: &[u8]) -> f32 {
    unsafe {
        let n = row.len();
        let rp = row.as_ptr();
        let xp = x.as_ptr();
        let fp = flags.as_ptr();
        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut g = 0usize;
        let mut gi = 0usize;
        while g < n {
            let r = rp.add(g);
            let xr = xp.add(g);
            let w0 = _mm512_loadu_ps(r);
            let w1 = _mm512_loadu_ps(r.add(16));
            if *fp.add(gi) == 0 {
                a0 = _mm512_add_ps(a0, _mm512_mul_ps(w0, _mm512_loadu_ps(xr)));
                a1 = _mm512_add_ps(a1, _mm512_mul_ps(w1, _mm512_loadu_ps(xr.add(16))));
            } else {
                a0 = accum16_safe_f32_avx512(a0, w0, xr);
                a1 = accum16_safe_f32_avx512(a1, w1, xr.add(16));
            }
            g += 32;
            gi += 1;
        }
        let mut acc = [0f32; 32];
        _mm512_storeu_ps(acc.as_mut_ptr(), a0);
        _mm512_storeu_ps(acc.as_mut_ptr().add(16), a1);
        exact_tree(&acc)
    }
}

#[inline(never)]
fn exact_tree(acc: &[f32; 32]) -> f32 {
    let mut c = [0f32; 8];
    for k in 0..8 {
        c[k] = (acc[k] + acc[16 + k]) + (acc[8 + k] + acc[24 + k]);
    }
    let g0 = c[0] + c[4];
    let g1 = c[1] + c[5];
    let g2 = c[2] + c[6];
    let g3 = c[3] + c[7];
    (g0 + g2) + (g1 + g3)
}

#[derive(Clone, Debug)]
pub struct KlsbEntry {
    pub name: String,
    pub dims: Vec<u64>,
    pub n_elems: u64,
    pub rec_off: u64,
    pub idx_off: u64,
    pub rec_bytes: u64,
    pub crc32: u32,
    pub nblocks: u64,
    /// On-disk sidecar format version (2 or 4).
    pub version: u32,
    /// Per-tensor index entry width in bytes (8 for v2; 4 or 8 for v4).
    pub idx_width: u8,
    /// v4 record mode: true = explicit-bitmap compact records (sidecar-only conversions);
    /// false = q==0-derived compact records (build/encoder output).
    pub v4_bitmap_mode: bool,
    /// v4 entry flag bit1: per-block compact escape pool payload instead of raw u16 LE values.
    pub v4_compact_pool: bool,
    /// v6 entry flag bit2: records carry per-q-width bit-packed lo offsets
    /// (`[nexc u16][exc_pos][lo packed][compact pool]`); always with compact pools.
    pub v6_qwidth: bool,
    /// Position of this entry in `Klsb::entries`.
    pub entry_index: usize,
}

struct SliceRange {
    start: usize,
    end: usize,
    entry: usize,
    row_bytes: u64,
}

pub struct Klsb {
    mmap: Mmap,
    version: u32,
    entries: Vec<KlsbEntry>,
    by_name: HashMap<String, usize>,
    path: PathBuf,
    path_key: OnceLock<PathBuf>,
    binding_ok: std::sync::atomic::AtomicBool,
    slices: std::sync::RwLock<Vec<SliceRange>>,
    validated: Vec<OnceLock<Box<[std::sync::atomic::AtomicU64]>>>,
    experts: OnceLock<std::sync::Mutex<experts::Cache>>,
}

static BINDING_VERIFIED: OnceLock<std::sync::Mutex<std::collections::HashSet<PathBuf>>> = OnceLock::new();

pub fn note_binding_verified(path: &Path) {
    let key = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let set = BINDING_VERIFIED.get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()));
    if let Ok(mut g) = set.lock() { g.insert(key); }
}

fn binding_verified_for(path: &Path) -> bool {
    let key = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    BINDING_VERIFIED.get().is_some_and(|s| s.lock().map_or(false, |g| g.contains(&key)))
}

impl Drop for Klsb {
    fn drop(&mut self) {
        crate::weights::sidecar_mapped_sub(self.mmap.len());
    }
}

/// Validated-range fast-path hits (bitmap-covered ranges uploaded with bounds+rebasing only,
/// no per-block framing walk and no Q4 re-touch) and slow-path validations (first-use full
/// walks that populated the bitmap). Fill/load logging reports the deltas over a run phase.
pub(crate) static VALIDATED_RANGE_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static VALIDATED_RANGE_MISSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `(fast-path hits, slow validations)` process-lifetime counters for the validated bitmap.
pub(crate) fn validated_range_counters() -> (u64, u64) {
    (VALIDATED_RANGE_HITS.load(std::sync::atomic::Ordering::Relaxed),
     VALIDATED_RANGE_MISSES.load(std::sync::atomic::Ordering::Relaxed))
}

impl Klsb {
    /// The sidecar file's own path (the packed tier derives `<klsb>.packedtier` from it).
    pub(crate) fn file_path(&self) -> &Path {
        &self.path
    }
}

#[derive(Debug)]
pub struct KlsbBlockRange<'a> {
    pub block_start: u64,
    pub block_count: u64,
    pub rec_start: u64,
    pub rec_end: u64,
    pub rec: &'a [u8],
    /// Rebased record offsets (relative to `rec_start`) at `out_idx_width` bytes each.
    pub idx: Vec<u8>,
    /// On-disk sidecar format version (2 or 4) of the validated entry.
    pub version: u32,
    /// Original on-disk index entry width in bytes (8 for v2; 4 or 8 for v4).
    pub idx_width: u8,
    /// Width in bytes of `idx` (4 or 8).
    pub out_idx_width: u8,
    /// v4 explicit-bitmap record mode flag (false for v2/q0 mode).
    pub v4_bitmap_mode: bool,
    /// v4 compact escape-pool flag.
    pub v4_compact_pool: bool,
}

/// Per-block validated record span of a sidecar entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KlsbBlockSpan {
    pub block: u64,
    /// Record offset relative to `entry.rec_off`.
    pub rec_start: u64,
    /// Record end offset relative to `entry.rec_off` (exclusive).
    pub rec_end: u64,
}

struct Reader<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> anyhow::Result<&'a [u8]> {
        let end = self.p.checked_add(n).context("KLSB truncated")?;
        let s = self.b.get(self.p..end).context("KLSB truncated")?;
        self.p = end;
        Ok(s)
    }

    fn u8(&mut self) -> anyhow::Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> anyhow::Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into()?))
    }

    fn u32(&mut self) -> anyhow::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }

    fn u64(&mut self) -> anyhow::Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }
}

fn full_validation_requested_by_env() -> bool {
    std::env::var("KLSB_FULL_VALIDATE")
        .map(|v| {
            let v = v.trim();
            !v.is_empty()
                && v != "0"
                && !v.eq_ignore_ascii_case("false")
                && !v.eq_ignore_ascii_case("no")
        })
        .unwrap_or(false)
}

#[inline]
fn read_idx_entry(idx_s: &[u8], b: u64, width: u8) -> Option<u64> {
    let w = width as usize;
    let off = usize::try_from(b).ok()?.checked_mul(w)?;
    let raw = idx_s.get(off..off.checked_add(w)?)?;
    match width {
        4 => Some(u32::from_le_bytes(raw.try_into().ok()?) as u64),
        8 => Some(u64::from_le_bytes(raw.try_into().ok()?)),
        _ => None,
    }
}

#[inline]
fn set_esc_bit(bmp: &mut [u8; 32], local: usize) {
    bmp[local >> 3] |= 1u8 << (7 - (local & 7));
}

#[inline]
fn esc_bit(bmp: &[u8; 32], local: usize) -> bool {
    (bmp[local >> 3] >> (7 - (local & 7))) & 1 != 0
}

#[inline]
fn esc_before(bmp: &[u8; 32], local: usize) -> usize {
    let full = local >> 3;
    let mut n = 0usize;
    for b in &bmp[..full] {
        n += b.count_ones() as usize;
    }
    let rem = local & 7;
    if rem != 0 {
        n += (bmp[full] & (0xffu8 << (8 - rem))).count_ones() as usize;
    }
    n
}

/// Derive the v4 base escape set (Q4 q nibble == 0, i.e. centered qn == 8) for one 256-element
/// block from the paired Q4_0 tensor bytes. Padded elements past `n_elems` are not q==0.
fn v4_q0_mask_count(q4: &[u8], n_elems: u64, blk: u64) -> Result<([u8; 32], usize, usize), String> {
    let block_start = blk.checked_mul(BLOCK_ELEMS).ok_or_else(|| "block offset overflow".to_owned())?;
    let real_in_block = if block_start >= n_elems {
        0usize
    } else {
        (n_elems - block_start).min(BLOCK_ELEMS) as usize
    };
    if real_in_block % 32 != 0 {
        return Err(format!("element count is not a multiple of 32 (block {blk})"));
    }
    let real_groups = real_in_block / 32;
    let base = usize::try_from(blk.checked_mul(8 * Q4_0_BLOCK_BYTES as u64).ok_or("q4 offset overflow")?)
        .map_err(|_| "q4 offset overflow".to_owned())?;
    let need = base.checked_add(real_groups * Q4_0_BLOCK_BYTES).ok_or("q4 range overflow")?;
    if need > q4.len() {
        return Err(format!("Q4_0 data too short (need {need} bytes, have {})", q4.len()));
    }
    #[cfg(target_arch = "x86_64")]
    if v6_fast() && is_x86_feature_detected!("avx2") {
        let (bmp, count) = unsafe { v4_q0_mask_count_avx2(q4, base, real_groups) };
        return Ok((bmp, count, real_in_block));
    }
    let mut bmp = [0u8; 32];
    let mut count = 0usize;
    for g in 0..real_groups {
        let qb = base + g * Q4_0_BLOCK_BYTES;
        let qs = &q4[qb + 2..qb + 18];
        for j in 0..16usize {
            let b = qs[j];
            if b & 0x0f == 8 {
                set_esc_bit(&mut bmp, g * 32 + j);
                count += 1;
            }
            if b >> 4 == 8 {
                set_esc_bit(&mut bmp, g * 32 + 16 + j);
                count += 1;
            }
        }
    }
    Ok((bmp, count, real_in_block))
}

static V6_FAST: OnceLock<bool> = OnceLock::new();

#[inline]
fn v6_fast() -> bool {
    *V6_FAST.get_or_init(|| std::env::var_os("STRATA_V6_FAST").map_or(true, |v| v != "0"))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn v4_q0_mask_count_avx2(q4: &[u8], base: usize, real_groups: usize) -> ([u8; 32], usize) {
    use std::arch::x86_64::*;
    unsafe {
        let mut bmp = [0u8; 32];
        let msk = _mm_set1_epi8(0x0f);
        let eight = _mm_set1_epi8(8);
        let mut count = 0usize;
        for g in 0..real_groups {
            let qb = base + g * Q4_0_BLOCK_BYTES;
            let v = _mm_loadu_si128(q4.as_ptr().add(qb + 2) as *const __m128i);
            let lo = _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_and_si128(v, msk), eight)) as u32;
            let hi = _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_and_si128(_mm_srli_epi16(v, 4), msk), eight)) as u32;
            let word = lo | (hi << 16);
            count += word.count_ones() as usize;
            let rev = word.reverse_bits();
            std::ptr::copy_nonoverlapping(rev.to_be_bytes().as_ptr(), bmp.as_mut_ptr().add(g * 4), 4);
        }
        (bmp, count)
    }
}

#[cfg(target_arch = "x86_64")]
static BMP_SPREAD: OnceLock<[[u8; 8]; 256]> = OnceLock::new();

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn v6_widths_avx2(qblk: *const u8, esc_bmp: *const u8, widths: &mut [u8; 256]) {
    use std::arch::x86_64::*;
    unsafe {
        let qw: [u8; 16] = std::array::from_fn(|i| V6_QWIDTH[i] as u8);
        let tbl = _mm_loadu_si128(qw.as_ptr() as *const __m128i);
        let spread = BMP_SPREAD.get_or_init(|| {
            let mut t = [[0u8; 8]; 256];
            for (v, row) in t.iter_mut().enumerate() {
                for j in 0..8usize {
                    row[j] = if (v >> (7 - j)) & 1 != 0 { 0xff } else { 0 };
                }
            }
            t
        });
        let msk = _mm_set1_epi8(0x0f);
        for g in 0..8usize {
            let v = _mm_loadu_si128(qblk.add(g * Q4_0_BLOCK_BYTES + 2) as *const __m128i);
            let lo = _mm_and_si128(v, msk);
            let hi = _mm_and_si128(_mm_srli_epi16(v, 4), msk);
            let wv = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_shuffle_epi8(tbl, lo)),
                _mm_shuffle_epi8(tbl, hi),
                1,
            );
            let e = esc_bmp.add(g * 4);
            let b0 = _mm_loadl_epi64(spread[*e as usize].as_ptr() as *const __m128i);
            let b1 = _mm_loadl_epi64(spread[*e.add(1) as usize].as_ptr() as *const __m128i);
            let b2 = _mm_loadl_epi64(spread[*e.add(2) as usize].as_ptr() as *const __m128i);
            let b3 = _mm_loadl_epi64(spread[*e.add(3) as usize].as_ptr() as *const __m128i);
            let lo128 = _mm_unpacklo_epi64(b0, b1);
            let hi128 = _mm_unpacklo_epi64(b2, b3);
            let mask = _mm256_inserti128_si256(_mm256_castsi128_si256(lo128), hi128, 1);
            let wv = _mm256_andnot_si256(mask, wv);
            _mm256_storeu_si256(widths.as_mut_ptr().add(g * 32) as *mut __m256i, wv);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn v6_unpack8_avx2(
    packed_ptr: *const u8,
    widths: &[u8; 8],
    bit_in: u32,
    out: *mut u8,
) -> (usize, u32) {
    use std::arch::x86_64::*;
    unsafe {
        let mut idx = [0u8; 8];
        let mut sh = [0u32; 8];
        let mut mask = [0u32; 8];
        let mut off = bit_in;
        let mut cnt = 0usize;
        for i in 0..8usize {
            let w = widths[i] as u32;
            idx[i] = (off >> 3) as u8;
            sh[i] = off & 7;
            mask[i] = (1u32 << w) - 1;
            cnt += (w != 0) as usize;
            off += w;
        }
        let win = _mm_loadu_si128(packed_ptr as *const __m128i);
        let idxv = _mm_loadl_epi64(idx.as_ptr() as *const __m128i);
        let g0 = _mm_shuffle_epi8(win, idxv);
        let g1 = _mm_shuffle_epi8(win, _mm_add_epi8(idxv, _mm_set1_epi8(1)));
        let w16 = _mm_or_si128(_mm_cvtepu8_epi16(g0), _mm_slli_epi16(_mm_cvtepu8_epi16(g1), 8));
        let b32 = _mm256_cvtepu16_epi32(w16);
        let vals = _mm256_and_si256(
            _mm256_srlv_epi32(b32, _mm256_loadu_si256(sh.as_ptr() as *const __m256i)),
            _mm256_loadu_si256(mask.as_ptr() as *const __m256i),
        );
        let p16 = _mm_packs_epi32(
            _mm256_castsi256_si128(vals),
            _mm256_extracti128_si256(vals, 1),
        );
        let bytes = _mm_packus_epi16(p16, p16);
        let mut tmp = [0u8; 16];
        _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, bytes);
        let mut k = 0usize;
        for i in 0..8usize {
            if widths[i] != 0 {
                *out.add(k) = tmp[i];
                k += 1;
            }
        }
        (cnt, off - bit_in)
    }
}

/// Compact v4 escape-pool payload (entry flag bit1), deterministic and lossless.
///
/// Non-empty layout:
/// `hdr[u24 le] = n_esc(9 bits 0..256) | width(3 bits 0..7) << 9 | base_hi7(7 bits 0..127) << 12`
/// `| sign_bits[ceil(n_esc/8)] | hi7_delta_bits[ceil(n_esc*width/8)] | low_bytes[n_esc]`
/// where bit order in both packed streams is little-endian within each byte and each packed value;
/// `hi7 = base_hi7 + delta` is `(bf16_bits >> 8) & 0x7f`, `sign = bf16_bits >> 15`, and `low =
/// bf16_bits & 0xff`. A zero-escape pool is encoded as zero bytes (no header). The 3-byte header
/// stores escape count so q0-mode records can recover the exception-table length from the fixed
/// pool start `256 - n_q0`; bitmap mode additionally requires it to equal the bitmap popcount.
const COMPACT_POOL_HDR_BYTES: usize = 3;

#[allow(dead_code)]
#[inline]
fn compact_pool_payload_len(n_esc: usize, width: usize) -> usize {
    if n_esc == 0 {
        return 0;
    }
    COMPACT_POOL_HDR_BYTES
        + n_esc.div_ceil(8)
        + (n_esc * width).div_ceil(8)
        + n_esc
}

#[allow(dead_code)]
#[inline]
fn compact_pool_header(n_esc: usize, width: usize, base_hi7: u8) -> [u8; COMPACT_POOL_HDR_BYTES] {
    let v = ((n_esc as u32) & 0x1ff)
        | (((width as u32) & 0x7) << 9)
        | (((base_hi7 as u32) & 0x7f) << 12);
    [v as u8, (v >> 8) as u8, (v >> 16) as u8]
}

fn parse_compact_pool_header(hdr: [u8; COMPACT_POOL_HDR_BYTES]) -> Result<(usize, usize, u8), String> {
    let v = u32::from_le_bytes([hdr[0], hdr[1], hdr[2], 0]);
    if v >> 19 != 0 {
        return Err(format!("compact pool header reserved bits set (0x{v:x})"));
    }
    let n_esc = (v & 0x1ff) as usize;
    let width = ((v >> 9) & 0x7) as usize;
    let base_hi7 = ((v >> 12) & 0x7f) as u8;
    if n_esc == 0 || n_esc > 256 {
        return Err(format!("compact pool escape count {n_esc} out of range 1..=256"));
    }
    if base_hi7 > 0x7f {
        return Err(format!("compact pool base hi7 {base_hi7} out of range"));
    }
    Ok((n_esc, width, base_hi7))
}

#[inline]
fn bitpack_get_le(src: &[u8], bit_off: usize, width: usize) -> u32 {
    debug_assert!(width <= 7);
    let byte = bit_off >> 3;
    let shift = bit_off & 7;
    let mut v = src[byte] as u32;
    if shift + width > 8 {
        v |= (src[byte + 1] as u32) << 8;
    }
    (v >> shift) & ((1u32 << width) - 1)
}

fn decode_compact_pool(
    payload: &[u8],
    expected_n: Option<usize>,
    scratch: &mut [u16; 256],
) -> Result<usize, String> {
    if payload.len() < COMPACT_POOL_HDR_BYTES {
        return Err(format!(
            "compact pool payload too short ({} bytes, need at least {COMPACT_POOL_HDR_BYTES})",
            payload.len()
        ));
    }
    let hdr = [payload[0], payload[1], payload[2]];
    let (n_esc, width, base_hi7) = parse_compact_pool_header(hdr)?;
    if let Some(want) = expected_n {
        if n_esc != want {
            return Err(format!("compact pool escape count {n_esc} != expected {want}"));
        }
    }
    let sign_len = n_esc.div_ceil(8);
    let hi_len = (n_esc * width).div_ceil(8);
    let total = COMPACT_POOL_HDR_BYTES + sign_len + hi_len + n_esc;
    if payload.len() != total {
        return Err(format!(
            "compact pool payload length {} != expected {total} (n_esc {n_esc}, width {width})",
            payload.len()
        ));
    }
    let sign = &payload[COMPACT_POOL_HDR_BYTES..COMPACT_POOL_HDR_BYTES + sign_len];
    let hi = &payload[COMPACT_POOL_HDR_BYTES + sign_len..COMPACT_POOL_HDR_BYTES + sign_len + hi_len];
    let low = &payload[COMPACT_POOL_HDR_BYTES + sign_len + hi_len..];
    #[cfg(target_arch = "x86_64")]
    if v6_fast() && width > 0 && hi_len >= 2 && is_x86_feature_detected!("avx2") {
        let e = unsafe { decode_compact_pool_avx2(hi.as_ptr(), sign.as_ptr(), low.as_ptr(), n_esc, width, base_hi7, scratch) };
        if let Err(msg) = e { return Err(msg); }
        return Ok(n_esc);
    }
    for i in 0..n_esc {
        let s = ((sign[i >> 3] >> (i & 7)) & 1) as u16;
        let delta = if width == 0 { 0 } else { bitpack_get_le(hi, i * width, width) };
        let hi7 = base_hi7 as u32 + delta;
        if hi7 > 0x7f {
            return Err(format!(
                "compact pool decoded hi7 {hi7} out of range at escape {i} (base {base_hi7}, delta {delta})"
            ));
        }
        scratch[i] = (s << 15) | ((hi7 as u16) << 8) | low[i] as u16;
    }
    Ok(n_esc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_compact_pool_avx2(
    hi: *const u8,
    sign: *const u8,
    low: *const u8,
    n_esc: usize,
    width: usize,
    base_hi7: u8,
    scratch: &mut [u16; 256],
) -> Result<(), String> {
    unsafe {
        let w8 = [width as u8; 8];
        let mut deltas = [0u8; 8];
        let mut bit_in = 0u32;
        let mut bytepos = 0usize;
        let mut i = 0usize;
        while i + 8 <= n_esc {
            let (_, consumed) = v6_unpack8_avx2(hi.add(bytepos), &w8, bit_in, deltas.as_mut_ptr());
            let sb = *sign.add(i >> 3);
            for k in 0..8usize {
                let delta = deltas[k] as u32;
                let hi7 = base_hi7 as u32 + delta;
                if hi7 > 0x7f {
                    return Err(format!("compact pool decoded hi7 {hi7} out of range at escape {}", i + k));
                }
                let s = ((sb >> k) & 1) as u16;
                *scratch.get_unchecked_mut(i + k) = (s << 15) | ((hi7 as u16) << 8) | (*low.add(i + k) as u16);
            }
            let total = bit_in + consumed;
            bytepos += (total >> 3) as usize;
            bit_in = total & 7;
            i += 8;
        }
        while i < n_esc {
            let delta = if width == 0 { 0 } else { bitpack_get_le(std::slice::from_raw_parts(hi, (n_esc * width).div_ceil(8)), i * width, width) };
            let hi7 = base_hi7 as u32 + delta;
            if hi7 > 0x7f {
                return Err(format!("compact pool decoded hi7 {hi7} out of range at escape {i}"));
            }
            let s = ((*sign.add(i >> 3) >> (i & 7)) & 1) as u16;
            *scratch.get_unchecked_mut(i) = (s << 15) | ((hi7 as u16) << 8) | (*low.add(i) as u16);
            i += 1;
        }
        Ok(())
    }
}

/// Per-q lo bit width for one element of a real (non-padding) block position.
#[inline]
fn v6_width_at(q4: &[u8], block: u64, local: usize) -> usize {
    let g = local >> 5;
    let p = local & 31;
    let base = block as usize * (8 * Q4_0_BLOCK_BYTES) + g * Q4_0_BLOCK_BYTES + 2 + (p & 15);
    let nib = (q4[base] >> ((p >> 4) * 4)) & 0x0f;
    V6_QWIDTH[nib as usize]
}

/// Validate one v6 record (q0-derived escapes, compact pool always) and unpack
/// its per-q-width bit-packed lo offsets into `lo_scratch` (256 - n_esc bytes
/// in ascending non-escape order), so downstream kernels see the same ctx
/// shape as v4. Layout: `[nexc u16 LE][exc_pos][lo packed LSB-first][pool]`.
#[allow(clippy::too_many_arguments)]
fn validate_v6_record(
    path: &Path,
    name: &str,
    block: u64,
    q4: &[u8],
    mut esc_bmp: [u8; 32],
    q0_count: usize,
    real_in_block: usize,
    rec: &[u8],
    pool_scratch: &mut [u16; 256],
    lo_scratch: &mut [u8; 256],
) -> Result<V4BlockCtx, String> {
    let err = |m: String| {
        format!(
            "{}: KLSB tensor {name}: malformed record framing at block {block} (v6: {m})",
            path.display()
        )
    };
    if rec.len() < 2 {
        return Err(err(format!("len {} too short for exception count", rec.len())));
    }
    let exc_count = u16::from_le_bytes([rec[0], rec[1]]) as usize;
    if exc_count > 256 - q0_count {
        return Err(err(format!("exception count {exc_count} + q0 escapes {q0_count} exceed block")));
    }
    if rec.len() < 2 + exc_count {
        return Err(err(format!("len {} too short for {exc_count} exception positions", rec.len())));
    }
    let exc_pos = &rec[2..2 + exc_count];
    for (i, &p) in exc_pos.iter().enumerate() {
        let pl = p as usize;
        if i > 0 && p <= exc_pos[i - 1] {
            return Err(err("exception positions not strictly ascending".to_owned()));
        }
        if pl >= real_in_block {
            return Err(err(format!("exception position {pl} >= real elements {real_in_block}")));
        }
        let byte = pl >> 3;
        let bit = 1u8 << (7 - (pl & 7));
        if esc_bmp[byte] & bit != 0 {
            return Err(err(format!("exception position {pl} duplicates a q==0 escape")));
        }
        esc_bmp[byte] |= bit;
    }
    let esc_count = q0_count + exc_count;
    let packed = &rec[2 + exc_count..];
    // Fast unpack (Pass 61): widths precomputed for the block (AVX2 shuffle where available,
    // scalar otherwise; escapes zeroed), bit offsets prefix-summed, then fields extracted in
    // segments (BMI2 PDEP deposit into byte lanes where available, else per-field
    // word-parallel extracts). Replaces the per-element width-at + serial bit-accumulator
    // loop that measured 5-6x slower than the v4 prepare.
    let qbase = block as usize * (8 * Q4_0_BLOCK_BYTES);
    let qblk: &[u8] = if real_in_block > 0 {
        let need = qbase.checked_add((real_in_block / 32) * Q4_0_BLOCK_BYTES);
        match need {
            Some(end) if end <= q4.len() => &q4[qbase..end],
            _ => return Err(err("Q4_0 data too short for block".to_owned())),
        }
    } else {
        &[]
    };
    let mut esc_words = [0u32; 8];
    for (i, w) in esc_words.iter_mut().enumerate() {
        *w = u32::from_le_bytes(esc_bmp[i * 4..i * 4 + 4].try_into().unwrap());
    }
    let real_groups = real_in_block / 32;
    let packed_ptr = packed.as_ptr();
    let packed_len = packed.len();
    let lo_ptr = lo_scratch.as_mut_ptr();
    let mut acc: u64 = 0;
    let mut acc_bits: u32 = 0;
    let mut bytepos = 0usize;
    let mut lo_off = 0usize;
    let mut bitpos = 0usize;
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = v6_fast() && is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;
    let mut widths = [8u8; 256];
    if use_avx2 && real_groups == 8 {
        unsafe { v6_widths_avx2(qblk.as_ptr(), esc_bmp.as_ptr(), &mut widths) };
    } else {
        if real_groups < 8 {
            for g in 0..real_groups {
                let qb = &qblk[g * Q4_0_BLOCK_BYTES + 2..g * Q4_0_BLOCK_BYTES + 18];
                for j in 0..16usize {
                    widths[g * 32 + j] = V6_QWIDTH[(qb[j] & 0x0f) as usize] as u8;
                    widths[g * 32 + 16 + j] = V6_QWIDTH[(qb[j] >> 4) as usize] as u8;
                }
            }
        }
        for g in 0..8usize {
            let esc_word = esc_words[g];
            for p in 0..32usize {
                if (esc_word >> (8 * (p >> 3) + (7 - (p & 7)))) & 1 != 0 {
                    widths[g * 32 + p] = 0;
                }
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        let mut bit_in: u32 = 0;
        let mut p = 0usize;
        while p + 8 <= 256 && bytepos + 16 <= packed_len {
            let w8: [u8; 8] = widths[p..p + 8].try_into().unwrap();
            let (cnt, consumed) = unsafe {
                v6_unpack8_avx2(packed_ptr.add(bytepos), &w8, bit_in, lo_ptr.add(lo_off))
            };
            lo_off += cnt;
            let total = bit_in + consumed;
            bytepos += (total >> 3) as usize;
            bit_in = total & 7;
            bitpos += consumed as usize;
            p += 8;
        }
        if p < 256 && bytepos < packed_len {
            acc = (unsafe { *packed_ptr.add(bytepos) } >> bit_in) as u64;
            acc_bits = 8 - bit_in;
        }
        while p < 256 {
            let w = widths[p] as u32;
            if acc_bits < w {
                if bytepos >= packed_len {
                    return Err(err(format!("packed lo stream truncated at element {p}")));
                }
                acc |= (unsafe { *packed_ptr.add(bytepos) } as u64) << acc_bits;
                bytepos += 1;
                acc_bits += 8;
            }
            unsafe { *lo_ptr.add(lo_off) = (acc & ((1u64 << w) - 1)) as u8; }
            lo_off += (w != 0) as usize;
            acc >>= w;
            acc_bits -= w;
            bitpos += w as usize;
            p += 1;
        }
    } else {
        for &w8 in &widths {
            let w = w8 as u32;
            if acc_bits < w {
                if bytepos >= packed_len {
                    return Err(err(format!("packed lo stream truncated")));
                }
                acc |= (unsafe { *packed_ptr.add(bytepos) } as u64) << acc_bits;
                bytepos += 1;
                acc_bits += 8;
            }
            unsafe { *lo_ptr.add(lo_off) = (acc & ((1u64 << w) - 1)) as u8; }
            lo_off += (w != 0) as usize;
            acc >>= w;
            acc_bits -= w;
            bitpos += w as usize;
        }
    }
    let pool_start = 2 + exc_count + bitpos.div_ceil(8);
    if rec.len() < pool_start {
        return Err(err(format!("len {} shorter than prefix {pool_start}", rec.len())));
    }
    let base = rec.as_ptr();
    let (pool_ptr, pool_len) = if esc_count == 0 {
        if rec.len() != pool_start {
            return Err(err(format!("len {} != {} with no escapes", rec.len(), pool_start)));
        }
        // SAFETY: pool_start <= rec.len() checked above.
        (unsafe { base.add(pool_start) }, 0usize)
    } else {
        decode_compact_pool(&rec[pool_start..], Some(esc_count), pool_scratch).map_err(err)?;
        (pool_scratch.as_ptr() as *const u8, 2 * esc_count)
    };
    Ok(V4BlockCtx {
        esc_bmp,
        lo_ptr: lo_scratch.as_ptr(),
        pool_ptr,
        pool_len,
    })
}

#[inline]
fn decode_v6_record_trusted(
    path: &Path,
    name: &str,
    block: u64,
    q4: &[u8],
    mut esc_bmp: [u8; 32],
    q0_count: usize,
    real_in_block: usize,
    rec: &[u8],
    pool_scratch: &mut [u16; 256],
    lo_scratch: &mut [u8; 256],
) -> V4BlockCtx {
    let exc_count = u16::from_le_bytes([rec[0], rec[1]]) as usize;
    for &p in &rec[2..2 + exc_count] {
        let pl = p as usize;
        esc_bmp[pl >> 3] |= 1u8 << (7 - (pl & 7));
    }
    let esc_count = q0_count + exc_count;
    let packed = &rec[2 + exc_count..];
    let qbase = block as usize * (8 * Q4_0_BLOCK_BYTES);
    let qblk = if real_in_block > 0 {
        &q4[qbase..qbase + (real_in_block / 32) * Q4_0_BLOCK_BYTES]
    } else {
        &[]
    };
    let mut esc_words = [0u32; 8];
    for (i, w) in esc_words.iter_mut().enumerate() {
        *w = u32::from_le_bytes(esc_bmp[i * 4..i * 4 + 4].try_into().unwrap());
    }
    let real_groups = real_in_block / 32;
    let packed_ptr = packed.as_ptr();
    let lo_ptr = lo_scratch.as_mut_ptr();
    let mut acc: u64 = 0;
    let mut acc_bits: u32 = 0;
    let mut bytepos = 0usize;
    let mut lo_off = 0usize;
    let mut bitpos = 0usize;
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = v6_fast() && is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;
    let mut widths = [8u8; 256];
    if use_avx2 && real_groups == 8 {
        unsafe { v6_widths_avx2(qblk.as_ptr(), esc_bmp.as_ptr(), &mut widths) };
    } else {
        if real_groups < 8 {
            for g in 0..real_groups {
                let qb = &qblk[g * Q4_0_BLOCK_BYTES + 2..g * Q4_0_BLOCK_BYTES + 18];
                for j in 0..16usize {
                    widths[g * 32 + j] = V6_QWIDTH[(qb[j] & 0x0f) as usize] as u8;
                    widths[g * 32 + 16 + j] = V6_QWIDTH[(qb[j] >> 4) as usize] as u8;
                }
            }
        }
        for g in 0..8usize {
            let esc_word = esc_words[g];
            for p in 0..32usize {
                if (esc_word >> (8 * (p >> 3) + (7 - (p & 7)))) & 1 != 0 {
                    widths[g * 32 + p] = 0;
                }
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        let mut bit_in: u32 = 0;
        let mut p = 0usize;
        while p + 8 <= 256 && bytepos + 16 <= packed.len() {
            let w8: [u8; 8] = widths[p..p + 8].try_into().unwrap();
            let (cnt, consumed) = unsafe {
                v6_unpack8_avx2(packed_ptr.add(bytepos), &w8, bit_in, lo_ptr.add(lo_off))
            };
            lo_off += cnt;
            let total = bit_in + consumed;
            bytepos += (total >> 3) as usize;
            bit_in = total & 7;
            bitpos += consumed as usize;
            p += 8;
        }
        if p < 256 && bytepos < packed.len() {
            acc = (unsafe { *packed_ptr.add(bytepos) } >> bit_in) as u64;
            acc_bits = 8 - bit_in;
        }
        while p < 256 {
            let w = widths[p] as u32;
            if acc_bits < w {
                acc |= (unsafe { *packed_ptr.add(bytepos) } as u64) << acc_bits;
                bytepos += 1;
                acc_bits += 8;
            }
            unsafe { *lo_ptr.add(lo_off) = (acc & ((1u64 << w) - 1)) as u8; }
            lo_off += (w != 0) as usize;
            acc >>= w;
            acc_bits -= w;
            bitpos += w as usize;
            p += 1;
        }
    } else {
        for &w8 in &widths {
            let w = w8 as u32;
            if acc_bits < w {
                acc |= (unsafe { *packed_ptr.add(bytepos) } as u64) << acc_bits;
                bytepos += 1;
                acc_bits += 8;
            }
            unsafe { *lo_ptr.add(lo_off) = (acc & ((1u64 << w) - 1)) as u8; }
            lo_off += (w != 0) as usize;
            acc >>= w;
            acc_bits -= w;
            bitpos += w as usize;
        }
    }
    let pool_start = 2 + exc_count + bitpos.div_ceil(8);
    let base = rec.as_ptr();
    let (pool_ptr, pool_len) = if esc_count == 0 {
        (unsafe { base.add(pool_start) }, 0usize)
    } else {
        decode_compact_pool(&rec[pool_start..], Some(esc_count), pool_scratch).unwrap_or_else(|e| {
            panic!("{}: KLSB tensor {name}: malformed record framing at block {block} (v6: {e})", path.display())
        });
        (pool_scratch.as_ptr() as *const u8, 2 * esc_count)
    };
    V4BlockCtx {
        esc_bmp,
        lo_ptr: lo_scratch.as_ptr(),
        pool_ptr,
        pool_len,
    }
}

/// Validate one v4 record against its Q4 block and return a decode view.
///
/// Layout (`n_q0` base escapes from Q4 q==0, `n_exc` sparse non-q0 exceptions):
/// raw pool: `exc_pos[u8; n_exc] | lo_compact[256 - n_q0 - n_exc] | pool[u16; n_q0 + n_exc]`
/// with record length `256 + n_q0 + 2 * n_exc`. `n_exc` is recovered from the length and
/// `n_q0`; exception positions are strictly ascending non-q0 positions; pool values are in
/// ascending local order over all escapes. With `compact_pool`, the trailing `pool` is the
/// compact payload above (from `n_esc`); `pool_scratch` holds the decoded u16 values and the
/// returned `pool_ptr` points into it for the lifetime of the caller's scratch buffer.
fn validate_v4_record(
    path: &Path,
    name: &str,
    block: u64,
    n_elems: u64,
    q4: &[u8],
    bitmap_mode: bool,
    compact_pool: bool,
    qwidth_pack: bool,
    rec: &[u8],
    pool_scratch: &mut [u16; 256],
    lo_scratch: &mut [u8; 256],
) -> Result<V4BlockCtx, String> {
    if bitmap_mode {
        let block_start = block.checked_mul(BLOCK_ELEMS).ok_or_else(|| "block offset overflow".to_owned())?;
        let real_in_block = if block_start >= n_elems {
            0usize
        } else {
            (n_elems - block_start).min(BLOCK_ELEMS) as usize
        };
        if rec.len() < 32 {
            return Err(format!(
                "{}: KLSB tensor {name}: malformed record framing at block {block} (len {}, too short for bitmap)",
                path.display(), rec.len()
            ));
        }
        let mut esc_bmp = [0u8; 32];
        esc_bmp.copy_from_slice(&rec[..32]);
        let esc_count: usize = esc_bmp.iter().map(|b| b.count_ones() as usize).sum();
        let lo_len = 256 - esc_count;
        let prefix = 32 + lo_len;
        let base = rec.as_ptr();
        if compact_pool {
            if rec.len() < prefix {
                return Err(format!(
                    "{}: KLSB tensor {name}: malformed record framing at block {block} (len {}, prefix {prefix})",
                    path.display(), rec.len()
                ));
            }
            let pool_payload = &rec[prefix..];
            let (pool_ptr, pool_len) = if esc_count == 0 {
                if !pool_payload.is_empty() {
                    return Err(format!(
                        "{}: KLSB tensor {name}: malformed compact pool at block {block} (len {}, expected 0 for zero escapes)",
                        path.display(), pool_payload.len()
                    ));
                }
                (unsafe { base.add(prefix) }, 0usize)
            } else {
                let n = decode_compact_pool(pool_payload, Some(esc_count), pool_scratch)
                    .map_err(|e| format!("{}: KLSB tensor {name}: malformed compact pool at block {block}: {e}", path.display()))?;
                debug_assert_eq!(n, esc_count);
                (pool_scratch.as_ptr() as *const u8, 2 * esc_count)
            };
            if real_in_block < 256 {
                for local in real_in_block..256 {
                    if (esc_bmp[local >> 3] >> (7 - (local & 7))) & 1 != 0 {
                        return Err(format!(
                            "{}: KLSB tensor {name}: malformed record framing at block {block} (escape bit {local} beyond real elements {real_in_block})",
                            path.display()
                        ));
                    }
                }
            }
            return Ok(V4BlockCtx {
                esc_bmp,
                lo_ptr: unsafe { base.add(32) },
                pool_ptr,
                pool_len,
            });
        }
        let pool_len = 2 * esc_count;
        if rec.len() != prefix + pool_len {
            return Err(format!(
                "{}: KLSB tensor {name}: malformed record framing at block {block} (len {} != {})",
                path.display(), rec.len(), prefix + pool_len
            ));
        }
        if real_in_block < 256 {
            for local in real_in_block..256 {
                if (esc_bmp[local >> 3] >> (7 - (local & 7))) & 1 != 0 {
                    return Err(format!(
                        "{}: KLSB tensor {name}: malformed record framing at block {block} (escape bit {local} beyond real elements {real_in_block})",
                        path.display()
                    ));
                }
            }
        }
        return Ok(V4BlockCtx {
            esc_bmp,
            lo_ptr: unsafe { base.add(32) },
            pool_ptr: unsafe { base.add(prefix) },
            pool_len,
        });
    }
    let (mut esc_bmp, q0_count, real_in_block) = v4_q0_mask_count(q4, n_elems, block)
        .map_err(|e| format!("{}: KLSB tensor {name}: block {block}: {e}", path.display()))?;
    let base = rec.as_ptr();
    if qwidth_pack {
        return validate_v6_record(
            path, name, block, q4, esc_bmp, q0_count, real_in_block, rec, pool_scratch, lo_scratch,
        );
    }
    if compact_pool {
        let pool_start = V4_REC_FIXED - q0_count;
        let (exc_count, pool_ptr, pool_len) = if q0_count == 0 && rec.len() == V4_REC_FIXED {
            (0usize, unsafe { base.add(pool_start) }, 0usize)
        } else {
            if rec.len() < pool_start + COMPACT_POOL_HDR_BYTES {
                return Err(format!(
                    "{}: KLSB tensor {name}: malformed compact pool at block {block} (len {}, q0 escapes {q0_count})",
                    path.display(), rec.len()
                ));
            }
            let hdr = [rec[pool_start], rec[pool_start + 1], rec[pool_start + 2]];
            let (n_esc, _width, _base) = parse_compact_pool_header(hdr)
                .map_err(|e| format!("{}: KLSB tensor {name}: malformed compact pool at block {block}: {e}", path.display()))?;
            if n_esc < q0_count {
                return Err(format!(
                    "{}: KLSB tensor {name}: malformed compact pool at block {block} (escapes {n_esc} < q0 escapes {q0_count})",
                    path.display()
                ));
            }
            let exc_count = n_esc - q0_count;
            if n_esc > 256 {
                return Err(format!(
                    "{}: KLSB tensor {name}: malformed compact pool at block {block} (escapes {n_esc} > 256)",
                    path.display()
                ));
            }
            let payload = &rec[pool_start..];
            decode_compact_pool(payload, Some(n_esc), pool_scratch)
                .map_err(|e| format!("{}: KLSB tensor {name}: malformed compact pool at block {block}: {e}", path.display()))?;
            (exc_count, pool_scratch.as_ptr() as *const u8, 2 * n_esc)
        };
        // decode_compact_pool validated rec.len() == pool_start + canonical payload length, and the
        // exception table + compact lo bytes always sum to `256 - q0_count == pool_start`.
        let _lo_len = V4_REC_FIXED - q0_count - exc_count;
        let exc_pos = &rec[..exc_count];
        for (i, &p) in exc_pos.iter().enumerate() {
            let pl = p as usize;
            if i > 0 && p <= exc_pos[i - 1] {
                return Err(format!(
                    "{}: KLSB tensor {name}: malformed record framing at block {block} (exception positions not strictly ascending)",
                    path.display()
                ));
            }
            if pl >= real_in_block {
                return Err(format!(
                    "{}: KLSB tensor {name}: malformed record framing at block {block} (exception position {pl} >= real elements {real_in_block})",
                    path.display()
                ));
            }
            let byte = pl >> 3;
            let bit = 1u8 << (7 - (pl & 7));
            if esc_bmp[byte] & bit != 0 {
                return Err(format!(
                    "{}: KLSB tensor {name}: malformed record framing at block {block} (exception position {pl} duplicates a q==0 escape)",
                    path.display()
                ));
            }
            esc_bmp[byte] |= bit;
        }
        return Ok(V4BlockCtx {
            esc_bmp,
            lo_ptr: unsafe { base.add(exc_count) },
            pool_ptr,
            pool_len,
        });
    }
    if rec.len() < V4_REC_FIXED + q0_count {
        return Err(format!(
            "{}: KLSB tensor {name}: malformed record framing at block {block} (len {}, q0 escapes {q0_count}, real elements {real_in_block})",
            path.display(), rec.len()
        ));
    }
    let rem = rec.len() - V4_REC_FIXED - q0_count;
    if rem % 2 != 0 {
        return Err(format!(
            "{}: KLSB tensor {name}: malformed record framing at block {block} (len {}, q0 escapes {q0_count})",
            path.display(), rec.len()
        ));
    }
    let exc_count = rem / 2;
    if q0_count + exc_count > 256 {
        return Err(format!(
            "{}: KLSB tensor {name}: malformed record framing at block {block} (escapes {} > 256)",
            path.display(), q0_count + exc_count
        ));
    }
    let exc_pos = &rec[..exc_count];
    for (i, &p) in exc_pos.iter().enumerate() {
        let pl = p as usize;
        if i > 0 && p <= exc_pos[i - 1] {
            return Err(format!(
                "{}: KLSB tensor {name}: malformed record framing at block {block} (exception positions not strictly ascending)",
                path.display()
            ));
        }
        if pl >= real_in_block {
            return Err(format!(
                "{}: KLSB tensor {name}: malformed record framing at block {block} (exception position {pl} >= real elements {real_in_block})",
                path.display()
            ));
        }
        let byte = pl >> 3;
        let bit = 1u8 << (7 - (pl & 7));
        if esc_bmp[byte] & bit != 0 {
            return Err(format!(
                "{}: KLSB tensor {name}: malformed record framing at block {block} (exception position {pl} duplicates a q==0 escape)",
                path.display()
            ));
        }
        esc_bmp[byte] |= bit;
    }
    let lo_len = 256 - q0_count - exc_count;
    let pool_count = q0_count + exc_count;
    let pool_len = pool_count
        .checked_mul(2)
        .ok_or_else(|| "KLSB pool length overflow".to_owned())?;
    if rec.len() != exc_count + lo_len + pool_len {
        return Err(format!(
            "{}: KLSB tensor {name}: malformed record framing at block {block} (len {} != {})",
            path.display(), rec.len(), exc_count + lo_len + pool_len
        ));
    }
    let base = rec.as_ptr();
    let lo_ptr = unsafe { base.add(exc_count) };
    let pool_ptr = unsafe { base.add(exc_count + lo_len) };
    Ok(V4BlockCtx {
        esc_bmp,
        lo_ptr,
        pool_ptr,
        pool_len,
    })
}

#[inline]
fn decode_v4_record_trusted(
    path: &Path,
    name: &str,
    block: u64,
    n_elems: u64,
    q4: &[u8],
    bitmap_mode: bool,
    compact_pool: bool,
    qwidth_pack: bool,
    rec: &[u8],
    pool_scratch: &mut [u16; 256],
    lo_scratch: &mut [u8; 256],
) -> V4BlockCtx {
    if bitmap_mode {
        let mut esc_bmp = [0u8; 32];
        esc_bmp.copy_from_slice(&rec[..32]);
        let esc_count: usize = esc_bmp.iter().map(|b| b.count_ones() as usize).sum();
        let prefix = 32 + 256 - esc_count;
        let base = rec.as_ptr();
        let (pool_ptr, pool_len) = if compact_pool {
            let pool_payload = &rec[prefix..];
            if esc_count == 0 {
                (unsafe { base.add(prefix) }, 0usize)
            } else {
                decode_compact_pool(pool_payload, Some(esc_count), pool_scratch).unwrap_or_else(|e| {
                    panic!("{}: KLSB tensor {name}: malformed compact pool at block {block}: {e}", path.display())
                });
                (pool_scratch.as_ptr() as *const u8, 2 * esc_count)
            }
        } else {
            (unsafe { base.add(prefix) }, 2 * esc_count)
        };
        return V4BlockCtx {
            esc_bmp,
            lo_ptr: unsafe { base.add(32) },
            pool_ptr,
            pool_len,
        };
    }
    let (mut esc_bmp, q0_count, real_in_block) = v4_q0_mask_count(q4, n_elems, block)
        .unwrap_or_else(|e| panic!("{}: KLSB tensor {name}: block {block}: {e}", path.display()));
    if qwidth_pack {
        return decode_v6_record_trusted(
            path, name, block, q4, esc_bmp, q0_count, real_in_block, rec, pool_scratch, lo_scratch,
        );
    }
    let base = rec.as_ptr();
    let (exc_count, pool_ptr, pool_len) = if compact_pool {
        let pool_start = V4_REC_FIXED - q0_count;
        if q0_count == 0 && rec.len() == V4_REC_FIXED {
            (0usize, unsafe { base.add(pool_start) }, 0usize)
        } else {
            let payload = &rec[pool_start..];
            let hdr = [payload[0], payload[1], payload[2]];
            let (n_esc, _width, _base_hi7) = parse_compact_pool_header(hdr).unwrap_or_else(|e| {
                panic!("{}: KLSB tensor {name}: malformed compact pool at block {block}: {e}", path.display())
            });
            decode_compact_pool(payload, Some(n_esc), pool_scratch).unwrap_or_else(|e| {
                panic!("{}: KLSB tensor {name}: malformed compact pool at block {block}: {e}", path.display())
            });
            (n_esc - q0_count, pool_scratch.as_ptr() as *const u8, 2 * n_esc)
        }
    } else {
        let exc_count = (rec.len() - V4_REC_FIXED - q0_count) / 2;
        let lo_len = 256 - q0_count - exc_count;
        (exc_count, unsafe { base.add(exc_count + lo_len) }, (q0_count + exc_count) * 2)
    };
    for &p in &rec[..exc_count] {
        let pl = p as usize;
        esc_bmp[pl >> 3] |= 1u8 << (7 - (pl & 7));
    }
    V4BlockCtx {
        esc_bmp,
        lo_ptr: unsafe { base.add(exc_count) },
        pool_ptr,
        pool_len,
    }
}

/// Complete streaming validation of one entry's index and record framing.
///
/// v2 records are tightly packed from offset 0 to `rec_bytes` (no padding inside the stream),
/// so `idx[b]` is both the start of record `b` and the end of record `b-1`; the walk below
/// therefore checks every index entry (`idx == cur`), every bitmap popcount/length pair and
/// that the last record ends exactly at `rec_bytes`. Bounds/overflow are checked before each read.
/// v4 uses the same contiguous walk, validating each record against the Q4 q==0 escape mask.
fn validate_entry_deep(
    path: &Path,
    e: &KlsbEntry,
    idx_s: &[u8],
    rec_s: &[u8],
    q4: Option<&[u8]>,
) -> anyhow::Result<()> {
    let nblocks = usize::try_from(e.nblocks).context("KLSB block count overflow")?;
    let idx_width = e.idx_width as usize;
    ensure!(idx_width == 4 || idx_width == 8, "{}: KLSB tensor {}: invalid index width {}", path.display(), e.name, idx_width);
    ensure!(
        idx_s.len() == nblocks.checked_mul(idx_width).context("KLSB index size overflow")?,
        "{}: KLSB tensor {}: index slice length {} != nblocks * {idx_width} ({})",
        path.display(), e.name, idx_s.len(), nblocks
    );
    ensure!(
        u64::try_from(rec_s.len()).ok() == Some(e.rec_bytes),
        "{}: KLSB tensor {}: record slice length {} != rec_bytes {}",
        path.display(), e.name, rec_s.len(), e.rec_bytes
    );
    if e.nblocks == 0 {
        ensure!(
            e.rec_bytes == 0,
            "{}: KLSB tensor {}: empty tensor has rec_bytes {} (expected 0)",
            path.display(), e.name, e.rec_bytes
        );
        return Ok(());
    }
    match e.version {
        VERSION => {
            ensure!(
                e.rec_bytes >= REC_FIXED as u64,
                "{}: KLSB tensor {}: rec_bytes {} is smaller than one record ({REC_FIXED})",
                path.display(), e.name, e.rec_bytes
            );
            let rec_ptr = rec_s.as_ptr();
            let mut cur: u64 = 0;
            for b in 0..nblocks {
                let idx = read_idx_entry(idx_s, b as u64, e.idx_width)
                    .with_context(|| format!("{}: KLSB tensor {}: index entry for block {b} out of range", path.display(), e.name))?;
                ensure!(
                    idx == cur,
                    "{}: KLSB tensor {}: malformed record index at block {b} (idx {idx}, expected {cur}, rec_bytes {})",
                    path.display(), e.name, e.rec_bytes
                );
                ensure!(
                    cur <= e.rec_bytes - REC_FIXED as u64,
                    "{}: KLSB tensor {}: record at block {b} truncated at offset {cur} (rec_bytes {})",
                    path.display(), e.name, e.rec_bytes
                );
                let start = usize::try_from(cur).context("KLSB record offset overflow")?;
                // `cur <= rec_bytes - REC_FIXED` and `rec_s.len() == rec_bytes`, so the 32-byte bitmap
                // read at `start` is in bounds.
                let p = unsafe { rec_ptr.add(start) };
                let mut esc = 0usize;
                for j in 0..4 {
                    let w = unsafe { (p.add(j * 8) as *const u64).read_unaligned() };
                    esc += u64::from_le(w).count_ones() as usize;
                }
                let len = REC_FIXED + 2 * esc;
                let next = cur.checked_add(len as u64).context("KLSB record offset overflow")?;
                ensure!(
                    next <= e.rec_bytes,
                    "{}: KLSB tensor {}: record framing at block {b} exceeds rec_bytes (offset {cur}, len {len}, escapes {esc}, rec_bytes {})",
                    path.display(), e.name, e.rec_bytes
                );
                cur = next;
            }
            ensure!(
                cur == e.rec_bytes,
                "{}: KLSB tensor {}: record stream ends at {cur}, rec_bytes {} (trailing bytes or missing records)",
                path.display(), e.name, e.rec_bytes
            );
        }
        VERSION_V4 | VERSION_V6 => {
            let q4 = if e.v4_bitmap_mode {
                &[][..]
            } else {
                q4.with_context(|| format!("{}: KLSB tensor {}: v4 deep validation requires Q4_0 tensor bytes", path.display(), e.name))?
            };
            let mut cur: u64 = 0;
            let mut pool_scratch = [0u16; 256]; let mut lo_scratch = [0u8; 256];
            for b in 0..nblocks {
                let idx = read_idx_entry(idx_s, b as u64, e.idx_width)
                    .with_context(|| format!("{}: KLSB tensor {}: index entry for block {b} out of range", path.display(), e.name))?;
                ensure!(
                    idx == cur,
                    "{}: KLSB tensor {}: malformed record index at block {b} (idx {idx}, expected {cur}, rec_bytes {})",
                    path.display(), e.name, e.rec_bytes
                );
                let next = if b + 1 < nblocks {
                    read_idx_entry(idx_s, (b + 1) as u64, e.idx_width)
                        .with_context(|| format!("{}: KLSB tensor {}: index entry for block {} out of range", path.display(), e.name, b + 1))?
                } else {
                    e.rec_bytes
                };
                ensure!(
                    cur <= next && next <= e.rec_bytes,
                    "{}: KLSB tensor {}: malformed record index at block {b} (idx {cur}, next {next}, rec_bytes {})",
                    path.display(), e.name, e.rec_bytes
                );
                let rs = usize::try_from(cur).context("KLSB record offset overflow")?;
                let re = usize::try_from(next).context("KLSB record offset overflow")?;
                let rec = rec_s.get(rs..re).with_context(|| format!(
                    "{}: KLSB tensor {}: record at block {b} out of bounds", path.display(), e.name
                ))?;
                validate_v4_record(
                    path, &e.name, b as u64, e.n_elems, q4, e.v4_bitmap_mode,
                    e.v4_compact_pool, e.v6_qwidth, rec, &mut pool_scratch, &mut lo_scratch,
                )
                .map_err(|msg| anyhow::anyhow!(msg))?;
                cur = next;
            }
            ensure!(
                cur == e.rec_bytes,
                "{}: KLSB tensor {}: record stream ends at {cur}, rec_bytes {} (trailing bytes or missing records)",
                path.display(), e.name, e.rec_bytes
            );
        }
        other => bail!("{}: KLSB tensor {}: unsupported version {other}", path.display(), e.name),
    }
    Ok(())
}

impl Klsb {
    pub fn open(path: &Path) -> anyhow::Result<Self> {
        let file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file) }.with_context(|| format!("mmap {}", path.display()))?;
        if mmap.len() < HEADER_BYTES {
            bail!("{}: truncated KLSB header", path.display());
        }
        let mut r = Reader { b: &mmap, p: 0 };
        if r.take(4)? != MAGIC {
            bail!("{}: not a KLSB file", path.display());
        }
        let ver = r.u32()?;
        ensure!(ver == VERSION || ver == VERSION_V4 || ver == VERSION_V6,
            "{}: unsupported KLSB version {ver} (only v2, v4 and v6 are supported)", path.display());
        let n_tensors = r.u32()?;
        let data_off = r.u64()?;
        ensure!(usize::try_from(data_off).is_ok_and(|o| o <= mmap.len()), "{}: KLSB data offset {data_off} past EOF", path.display());

        let cap = usize::try_from(n_tensors).unwrap_or(usize::MAX).min(4096);
        let mut entries = Vec::with_capacity(cap);
        let mut by_name = HashMap::with_capacity(cap);
        for i in 0..n_tensors {
            let name_len = usize::from(r.u16()?);
            let ndim = usize::from(r.u8()?);
            let _flags = r.u8()?;
            let n_elems = r.u64()?;
            let mut dims = Vec::with_capacity(ndim.min(64));
            for _ in 0..ndim {
                dims.push(r.u64()?);
            }
            let f0 = r.u64()?;
            let f1 = r.u64()?;
            let f2 = r.u64()?;
            let f3 = r.u64()?;
            let f4 = r.u64()?;
            let crc = r.u64()?;
            let name_bytes = r.take(name_len)?;
            let name = std::str::from_utf8(name_bytes)
                .with_context(|| format!("{}: KLSB entry {i}: invalid UTF-8 name", path.display()))?
                .to_owned();
            ensure!(!by_name.contains_key(&name), "{}: duplicate KLSB tensor {name}", path.display());
            let (idx_width, v4_bitmap_mode, v4_compact_pool, v6_qwidth) = if ver == VERSION_V4 || ver == VERSION_V6 {
                ensure!(f2 == 4 || f2 == 8,
                    "{}: KLSB tensor {name}: invalid v4 index width {f2} (expected 4 or 8)", path.display());
                let allowed = V4_FLAG_BITMAP_MODE | V4_FLAG_COMPACT_POOL
                    | if ver == VERSION_V6 { V6_FLAG_QWIDTH } else { 0 };
                ensure!(f3 & !allowed == 0,
                    "{}: KLSB tensor {name}: unsupported v4 entry flags 0x{f3:x} (known: bit0 = explicit-bitmap compact records, bit1 = compact escape pool, bit2 = v6 per-q-width lo packing)", path.display());
                let v6_qwidth = f3 & V6_FLAG_QWIDTH != 0;
                if ver == VERSION_V6 {
                    ensure!(v6_qwidth, "{}: KLSB tensor {name}: v6 entry without the per-q-width flag", path.display());
                    ensure!(f3 & V4_FLAG_BITMAP_MODE == 0, "{}: KLSB tensor {name}: v6 bitmap mode unsupported", path.display());
                    ensure!(f3 & V4_FLAG_COMPACT_POOL != 0, "{}: KLSB tensor {name}: v6 requires compact escape pools", path.display());
                } else {
                    ensure!(!v6_qwidth, "{}: KLSB tensor {name}: per-q-width flag on a v4 entry", path.display());
                }
                (f2 as u8, f3 & V4_FLAG_BITMAP_MODE != 0, f3 & V4_FLAG_COMPACT_POOL != 0, v6_qwidth)
            } else {
                (8u8, false, false, false)
            };
            if (ver == VERSION_V4 || ver == VERSION_V6) && idx_width == 4 {
                ensure!(f4 <= u32::MAX as u64,
                    "{}: KLSB tensor {name}: u32 index record stream {f4} bytes exceeds 4 GiB", path.display());
            }
            let nblocks = (n_elems / BLOCK_ELEMS) + u64::from(n_elems % BLOCK_ELEMS != 0);
            let idx_bytes = nblocks.checked_mul(idx_width as u64).context("KLSB index size overflow")?;
            let idx_end = f1.checked_add(idx_bytes).context("KLSB index offset overflow")?;
            let rec_end = f0.checked_add(f4).context("KLSB record offset overflow")?;
            ensure!(usize::try_from(idx_end).is_ok_and(|e| e <= mmap.len()),
                "{}: KLSB tensor {name}: index range past EOF", path.display());
            ensure!(usize::try_from(rec_end).is_ok_and(|e| e <= mmap.len()),
                "{}: KLSB tensor {name}: record range past EOF", path.display());
            let entry = KlsbEntry {
                name,
                dims,
                n_elems,
                rec_off: f0,
                idx_off: f1,
                rec_bytes: f4,
                crc32: crc as u32,
                nblocks,
                version: ver,
                idx_width,
                v4_bitmap_mode,
                v4_compact_pool,
                v6_qwidth,
                entry_index: entries.len(),
            };
            by_name.insert(entry.name.clone(), entries.len());
            entries.push(entry);
        }
        crate::weights::advise_sidecar_mapping(&mmap);
        crate::weights::sidecar_mapped_add(mmap.len());
        let validated = (0..entries.len()).map(|_| OnceLock::new()).collect();
        Ok(Self { mmap, version: ver, entries, by_name, path: path.to_path_buf(), path_key: OnceLock::new(),
            binding_ok: std::sync::atomic::AtomicBool::new(false), slices: std::sync::RwLock::new(Vec::new()),
            validated, experts: OnceLock::new() })
    }

    /// On-disk KLSB version of this sidecar (2 or 4).
    pub fn format_version(&self) -> u32 {
        self.version
    }

    /// Size of the read-only sidecar mapping in bytes.
    pub fn mapped_bytes(&self) -> usize {
        self.mmap.len()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn get(&self, name: &str) -> Option<&KlsbEntry> {
        self.by_name.get(name).map(|&i| &self.entries[i])
    }

    pub fn entries(&self) -> impl Iterator<Item = &KlsbEntry> {
        self.entries.iter()
    }

    /// Default load-time validation: O(entries) metadata and structural checks only.
    ///
    /// Malformed per-block index/record data is rejected lazily with context when the CPU accesses
    /// a block or a GPU host upload validates the exact block range it copies. Set
    /// `KLSB_FULL_VALIDATE=1` to run the eager complete streaming scan at load via
    /// [`Self::validate_deep_against`].
    pub fn validate_against(&self, g: &Gguf) -> anyhow::Result<()> {
        if full_validation_requested_by_env() {
            self.validate_deep_against(g)
        } else {
            self.validate_metadata_against(g)
        }
    }

    /// Validate metadata only (entry/tensor mapping, dims, bounds) without scanning records or index entries.
    pub fn validate_metadata_against(&self, g: &Gguf) -> anyhow::Result<()> {
        // Sidecars may be subsets (`klsb_tool build --only`): every listed entry must match a
        // Q4_0 tensor in the GGUF, while unlisted Q4_0 tensors keep their ordinary kernels.
        let mut slices = Vec::with_capacity(self.entries.len());
        for (ei, e) in self.entries.iter().enumerate() {
            let t = g.tensors.get(&e.name)
                .with_context(|| format!("{}: KLSB tensor {} is not in the GGUF", self.path.display(), e.name))?;
            ensure!(t.ty == 2, "{}: KLSB tensor {}: GGUF type {} is not Q4_0 (2)", self.path.display(), e.name, t.ty);
            ensure!(t.dims == e.dims, "{}: KLSB tensor {}: dims {:?} != GGUF {:?}", self.path.display(), e.name, e.dims, t.dims);
            let prod = e.dims.iter().try_fold(1u64, |a, &d| a.checked_mul(d))
                .with_context(|| format!("{}: KLSB tensor {}: dims overflow", self.path.display(), e.name))?;
            ensure!(prod == e.n_elems, "{}: KLSB tensor {}: n_elems {} != product of dims {prod}", self.path.display(), e.name, e.n_elems);
            ensure!(e.version == self.version, "{}: KLSB tensor {}: entry version {} != sidecar version {}", self.path.display(), e.name, e.version, self.version);
            ensure!(e.idx_width == 4 || e.idx_width == 8, "{}: KLSB tensor {}: invalid index width {}", self.path.display(), e.name, e.idx_width);
            ensure!(e.version == VERSION_V4 || e.version == VERSION_V6 || e.idx_width == 8, "{}: KLSB tensor {}: v2 entry must use an 8-byte index", self.path.display(), e.name);
            let want_blocks = (e.n_elems / BLOCK_ELEMS) + u64::from(e.n_elems % BLOCK_ELEMS != 0);
            ensure!(want_blocks == e.nblocks, "{}: KLSB tensor {}: nblocks {} != {want_blocks}", self.path.display(), e.name, e.nblocks);
            let idx_bytes = e.nblocks.checked_mul(e.idx_width as u64).context("KLSB index size overflow")?;
            let idx_end = e.idx_off.checked_add(idx_bytes).context("KLSB index offset overflow")?;
            let rec_end = e.rec_off.checked_add(e.rec_bytes).context("KLSB record offset overflow")?;
            ensure!(usize::try_from(idx_end).is_ok_and(|x| x <= self.mmap.len()),
                "{}: KLSB tensor {}: index range out of bounds", self.path.display(), e.name);
            ensure!(usize::try_from(rec_end).is_ok_and(|x| x <= self.mmap.len()),
                "{}: KLSB tensor {}: record range out of bounds", self.path.display(), e.name);
            ensure!(e.dims.first().is_some_and(|d| d % Q4_0_ELEMS == 0),
                "{}: KLSB tensor {}: row width is not a multiple of 32", self.path.display(), e.name);
            ensure!(e.n_elems % Q4_0_ELEMS == 0, "{}: KLSB tensor {}: element count is not a multiple of 32", self.path.display(), e.name);
            let bytes = g.bytes(t);
            let want_bytes = (e.dims[0] / Q4_0_ELEMS).checked_mul(Q4_0_BLOCK_BYTES as u64)
                .and_then(|row| row.checked_mul(e.dims.iter().skip(1).try_fold(1u64, |a, &d| a.checked_mul(d))?))
                .context("KLSB tensor byte size overflow")?;
            ensure!(bytes.len() as u64 == want_bytes,
                "{}: KLSB tensor {}: GGUF byte length {} != {want_bytes}", self.path.display(), e.name, bytes.len());
            let row_bytes = (e.dims[0] / Q4_0_ELEMS) * Q4_0_BLOCK_BYTES as u64;
            let start = bytes.as_ptr() as usize;
            let end = start.checked_add(bytes.len()).context("KLSB tensor address overflow")?;
            slices.push(SliceRange { start, end, entry: ei, row_bytes });
        }
        slices.sort_by_key(|s| s.start);
        // The pointer ranges were built from the borrowed Gguf's mmap; they remain valid for its lifetime.
        *self.slices.write().unwrap_or_else(|e| e.into_inner()) = slices;
        Ok(())
    }

    /// Complete eager validation: metadata checks plus a streaming scan of every entry's `u64`
    /// index and record framing (strict contiguous v2 layout). Optional and not run by default;
    /// `KLSB_FULL_VALIDATE=1` also selects it from [`Self::validate_against`].
    pub fn validate_deep_against(&self, g: &Gguf) -> anyhow::Result<()> {
        self.validate_metadata_against(g)?;
        for e in &self.entries {
            let idx_s = self.idx_slice(e)
                .with_context(|| format!("{}: KLSB tensor {}: missing index slice", self.path.display(), e.name))?;
            let rec_s = self.rec_slice(e)
                .with_context(|| format!("{}: KLSB tensor {}: missing record slice", self.path.display(), e.name))?;
            let q4 = if (e.version == VERSION_V4 || e.version == VERSION_V6) && !e.v4_bitmap_mode {
                let t = g.tensors.get(&e.name)
                    .with_context(|| format!("{}: KLSB tensor {} is not in the GGUF", self.path.display(), e.name))?;
                Some(g.bytes(t))
            } else {
                None
            };
            validate_entry_deep(&self.path, e, idx_s, rec_s, q4)?;
            VALIDATED_RANGE_MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.mark_validated_range(e, 0, e.nblocks);
        }
        Ok(())
    }

    /// Load-time once-per-entry validation in file order: metadata checks, then a sequential
    /// deep scan of every entry (`validate_entry_deep`) that sets the per-entry validated
    /// bitmap. Afterwards GPU uploads of those ranges ([`Self::validated_block_range_with`])
    /// reuse the bitmap and do bounds + rebasing arithmetic only — no per-expert re-walk of
    /// record framing and no second touch of rec+Q4 pages. Entries left unvalidated (this
    /// call skipped via `STRATA_KLSB_VALIDATE_AT_LOAD=0`, or a partially validated range)
    /// still validate fully on first use. Returns blocks newly validated by this call.
    pub fn validate_entries_sequential(&self, g: &Gguf) -> anyhow::Result<u64> {
        self.validate_metadata_against(g)?;
        let mut blocks = 0u64;
        for e in &self.entries {
            if self.entry_range_validated(e, 0, e.nblocks) {
                VALIDATED_RANGE_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                continue;
            }
            let idx_s = self.idx_slice(e)
                .with_context(|| format!("{}: KLSB tensor {}: missing index slice", self.path.display(), e.name))?;
            let rec_s = self.rec_slice(e)
                .with_context(|| format!("{}: KLSB tensor {}: missing record slice", self.path.display(), e.name))?;
            let q4 = if (e.version == VERSION_V4 || e.version == VERSION_V6) && !e.v4_bitmap_mode {
                let t = g.tensors.get(&e.name)
                    .with_context(|| format!("{}: KLSB tensor {} is not in the GGUF", self.path.display(), e.name))?;
                Some(g.bytes(t))
            } else {
                None
            };
            validate_entry_deep(&self.path, e, idx_s, rec_s, q4)?;
            VALIDATED_RANGE_MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.mark_validated_range(e, 0, e.nblocks);
            blocks = blocks.saturating_add(e.nblocks);
        }
        Ok(blocks)
    }

    pub fn match_slice(&self, data: &[u8]) -> Option<(&KlsbEntry, u64)> {
        let start = data.as_ptr() as usize;
        let end = start.checked_add(data.len())?;
        let slices = self.slices.read().unwrap_or_else(|e| e.into_inner());
        let at = slices.partition_point(|r| r.start <= start);
        let r = slices.get(at.checked_sub(1)?)?;
        if start < r.start || end > r.end {
            return None;
        }
        let byte_off = start - r.start;
        let row_bytes = usize::try_from(r.row_bytes).ok()?;
        if row_bytes == 0 {
            if byte_off != 0 || !data.is_empty() { return None; }
        } else if byte_off % row_bytes != 0 || data.len() % row_bytes != 0 {
            return None;
        }
        let blocks = byte_off / Q4_0_BLOCK_BYTES;
        let elem0 = (blocks as u64).checked_mul(Q4_0_ELEMS)?;
        Some((&self.entries[r.entry], elem0))
    }

    /// Raw u64 index value of `block` in entry `e`.
    pub fn idx_u64(&self, e: &KlsbEntry, block: u64) -> Option<u64> {
        self.idx_at(e, block)
    }

    /// Raw little-endian index array of entry `e` (`nblocks * idx_width` bytes).
    pub fn idx_slice(&self, e: &KlsbEntry) -> Option<&[u8]> {
        let len = usize::try_from(e.nblocks.checked_mul(e.idx_width as u64)?).ok()?;
        let start = usize::try_from(e.idx_off).ok()?;
        let end = start.checked_add(len)?;
        self.mmap.get(start..end)
    }

    /// Raw v2 record stream of entry `e` (`rec_bytes` bytes, offsets relative to `rec_off`).
    pub fn rec_slice(&self, e: &KlsbEntry) -> Option<&[u8]> {
        let len = usize::try_from(e.rec_bytes).ok()?;
        let start = usize::try_from(e.rec_off).ok()?;
        let end = start.checked_add(len)?;
        self.mmap.get(start..end)
    }

    #[inline]
    fn block_is_validated(&self, e: &KlsbEntry, blk: u64) -> bool {
        let Some(slot) = self.validated.get(e.entry_index) else { return false; };
        let Some(bits) = slot.get() else { return false; };
        let idx = match usize::try_from(blk) { Ok(v) => v, Err(_) => return false };
        let Some(w) = bits.get(idx >> 6) else { return false; };
        (w.load(std::sync::atomic::Ordering::Relaxed) >> (idx & 63)) & 1 != 0
    }

    #[inline]
    fn mark_block_validated(&self, e: &KlsbEntry, blk: u64) {
        let Some(slot) = self.validated.get(e.entry_index) else { return; };
        let bits = slot.get_or_init(|| {
            let n = usize::try_from(e.nblocks).ok().map_or(0, |n| n.div_ceil(64));
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(std::sync::atomic::AtomicU64::new(0));
            }
            v.into_boxed_slice()
        });
        let idx = match usize::try_from(blk) { Ok(v) => v, Err(_) => return };
        if let Some(w) = bits.get(idx >> 6) {
            w.fetch_or(1u64 << (idx & 63), std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Whether every block of `start..start+count` in entry `e` has already passed full
    /// framing validation (load-time sequential scan, a prior validated range, or the AVX2
    /// block resolver). The validated bitmap is per-`Klsb`-instance: it is only set after the
    /// entry's records were checked against the GGUF paired at validation time, and the
    /// sidecar/GGUF mmaps are read-only for the instance's lifetime, so a set bit never goes
    /// stale. Callers on the fast path must still do bounds + rebasing arithmetic themselves.
    pub(crate) fn entry_range_validated(&self, e: &KlsbEntry, start: u64, count: u64) -> bool {
        if count == 0 { return false; }
        let Some(slot) = self.validated.get(e.entry_index) else { return false };
        let Some(bits) = slot.get() else {
            return self.mark_entry_all_validated(e).is_some();
        };
        let Ok(lo) = usize::try_from(start) else { return false };
        let Some(end) = start.checked_add(count).and_then(|v| usize::try_from(v).ok()) else { return false };
        let mut w = lo >> 6;
        let wend = end.div_ceil(64);
        while w < wend {
            let Some(word) = bits.get(w) else { return false };
            let v = word.load(std::sync::atomic::Ordering::Relaxed);
            let bit_lo = if w == (lo >> 6) { lo & 63 } else { 0 };
            let bit_hi = if (w + 1) == wend { (end - 1) & 63 } else { 63 };
            let mask = u64::MAX.checked_shl(bit_lo as u32).unwrap_or(0)
                & u64::MAX.checked_shr((63 - bit_hi) as u32).unwrap_or(0);
            if v & mask != mask {
                return self.mark_entry_all_validated(e).is_some();
            }
            w += 1;
        }
        true
    }

    #[inline]
    fn binding_verified_cached(&self) -> bool {
        let key = self.path_key.get_or_init(|| self.path.canonicalize().unwrap_or_else(|_| self.path.clone()));
        BINDING_VERIFIED.get().is_some_and(|s| s.lock().map_or(false, |g| g.contains(key)))
    }

    fn mark_entry_all_validated(&self, e: &KlsbEntry) -> Option<usize> {
        if !self.binding_verified_cached() { return None; }
        let Some(slot) = self.validated.get(e.entry_index) else { return None };
        let n = usize::try_from(e.nblocks).ok()?.div_ceil(64);
        let words = slot.get_or_init(|| {
            let mut v = Vec::with_capacity(n);
            for i in 0..n {
                let rem = (usize::try_from(e.nblocks).unwrap_or(0)).saturating_sub(i * 64);
                let w = if rem >= 64 { u64::MAX } else { (1u64 << rem) - 1 };
                v.push(std::sync::atomic::AtomicU64::new(w));
            }
            v.into_boxed_slice()
        });
        Some(words.len())
    }

    #[inline]
    fn v4_range_trusted(&self, e: &KlsbEntry, elem0: u64, elems: u64) -> bool {
        if elems == 0 { return false; }
        if self.binding_ok.load(std::sync::atomic::Ordering::Relaxed) { return true; }
        if self.binding_verified_cached() {
            self.binding_ok.store(true, std::sync::atomic::Ordering::Relaxed);
            return true;
        }
        let lo = elem0 >> 8;
        let hi = elem0.saturating_add(elems - 1) >> 8;
        self.entry_range_validated(e, lo, hi - lo + 1)
    }

    #[inline]
    fn decode_v4_block(
        &self,
        e: &KlsbEntry,
        q4: &[u8],
        blk: u64,
        rec: &[u8],
        pool_scratch: &mut [u16; 256],
        lo_scratch: &mut [u8; 256],
        trusted: bool,
    ) -> V4BlockCtx {
        if trusted {
            return decode_v4_record_trusted(
                &self.path, &e.name, blk, e.n_elems, q4, e.v4_bitmap_mode,
                e.v4_compact_pool, e.v6_qwidth, rec, pool_scratch, lo_scratch,
            );
        }
        match validate_v4_record(
            &self.path, &e.name, blk, e.n_elems, q4, e.v4_bitmap_mode,
            e.v4_compact_pool, e.v6_qwidth, rec, pool_scratch, lo_scratch,
        ) {
            Ok(ctx) => ctx,
            Err(msg) => panic!("{msg}"),
        }
    }

    fn mark_validated_range(&self, e: &KlsbEntry, start: u64, count: u64) {
        let mut b = start;
        while b < start.saturating_add(count) {
            self.mark_block_validated(e, b);
            b += 1;
        }
    }

    /// Resolve a v2 block record span once per block; later calls for the same immutable
    /// sidecar block skip the repeated bounds/popcount/framing validation.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,popcnt")]
    #[inline]
    unsafe fn resolve_block_avx2_cached(
        &self,
        e: &KlsbEntry,
        idxp: *const u8,
        rec_base: *const u8,
        rec_len: usize,
        rec_bytes: u64,
        nblocks: u64,
        blk: u64,
        check_prev: bool,
    ) -> (*const u8, usize) {
        unsafe {
            if blk >= nblocks {
                panic!(
                    "KLSB sidecar {}: tensor {}: block {blk} out of range (nblocks {nblocks})",
                    self.path.display(), e.name
                );
            }
            if self.block_is_validated(e, blk) {
                let cur = (idxp.add((blk as usize) * 8) as *const u64).read_unaligned();
                let next = if blk + 1 < nblocks {
                    (idxp.add(((blk + 1) as usize) * 8) as *const u64).read_unaligned()
                } else {
                    rec_bytes
                };
                return (
                    rec_base.add(cur as usize),
                    (next - cur) as usize - REC_FIXED,
                );
            }
            let out = match validate_block_span_raw(
                &self.path, &e.name, idxp, rec_base, rec_len, rec_bytes, nblocks, blk, check_prev,
            ) {
                Ok((start, end)) => (rec_base.add(start), end - start - REC_FIXED),
                Err(msg) => panic!("{msg}"),
            };
            self.mark_block_validated(e, blk);
            out
        }
    }

    pub(crate) fn entry_slices_strict(&self, e: &KlsbEntry) -> (&[u8], &[u8]) {
        let idx_s = self.idx_slice(e).unwrap_or_else(|| {
            panic!(
                "KLSB sidecar {}: tensor {}: index range out of bounds (idx_off {}, nblocks {}, file len {})",
                self.path.display(), e.name, e.idx_off, e.nblocks, self.mmap.len()
            )
        });
        let rec_s = self.rec_slice(e).unwrap_or_else(|| {
            panic!(
                "KLSB sidecar {}: tensor {}: record range out of bounds (rec_off {}, rec_bytes {}, file len {})",
                self.path.display(), e.name, e.rec_off, e.rec_bytes, self.mmap.len()
            )
        });
        (idx_s, rec_s)
    }

    /// Validate the exact blocks `block_start .. block_start + block_count` and return the
    /// record slice plus rebased u64 index that a GPU may upload. Rejects index/framing/range
    /// corruption with context before any device copy. Accepts v2 and v4 bitmap-mode entries;
    /// v4 q0-mode entries need the paired Q4_0 bytes via [`Self::validated_block_range_with`].
    pub fn validated_block_range(
        &self,
        e: &KlsbEntry,
        block_start: u64,
        block_count: u64,
    ) -> anyhow::Result<KlsbBlockRange<'_>> {
        self.validated_block_range_with(e, None, block_start, block_count, None)
    }

    /// Validate a block range for any supported entry version and rebuild its rebased index at
    /// the requested output width (`None` => 8-byte u64 for backward compatibility; v4 also
    /// accepts `Some(4)`; v2 requires 8). `q4` is the paired Q4_0 tensor slice and is required
    /// for v4 q0-mode records and ignored otherwise.
    pub fn validated_block_range_with(
        &self,
        e: &KlsbEntry,
        q4: Option<&[u8]>,
        block_start: u64,
        block_count: u64,
        out_idx_width: Option<u8>,
    ) -> anyhow::Result<KlsbBlockRange<'_>> {
        ensure!(
            e.version == VERSION || e.version == VERSION_V4 || e.version == VERSION_V6,
            "{}: KLSB tensor {}: KLSB v{} GPU sidecar upload is not supported by this build",
            self.path.display(), e.name, e.version
        );
        ensure!(
            block_count > 0,
            "{}: KLSB tensor {}: empty block range at block {block_start}",
            self.path.display(), e.name
        );
        let out_width = out_idx_width.unwrap_or(8);
        ensure!(
            out_width == 8 || ((e.version == VERSION_V4 || e.version == VERSION_V6) && out_width == 4),
            "{}: KLSB tensor {}: unsupported rebased index width {out_width} for KLSB v{}",
            self.path.display(), e.name, e.version
        );
        if (e.version == VERSION_V4 || e.version == VERSION_V6) && !e.v4_bitmap_mode {
            ensure!(
                q4.is_some(),
                "{}: KLSB tensor {}: v4 q0 compact block validation requires the paired Q4_0 tensor bytes",
                self.path.display(), e.name
            );
        }
        let end_block = block_start.checked_add(block_count).with_context(|| format!(
            "{}: KLSB tensor {}: block range {block_start}+{block_count} overflows",
            self.path.display(), e.name
        ))?;
        ensure!(
            block_start < e.nblocks && end_block <= e.nblocks,
            "{}: KLSB tensor {}: block range {block_start}..{end_block} outside entry ({} blocks)",
            self.path.display(), e.name, e.nblocks
        );
        let idx_s = self.idx_slice(e).with_context(|| format!(
            "{}: KLSB tensor {}: index slice unavailable (idx_off {}, nblocks {}, file len {})",
            self.path.display(), e.name, e.idx_off, e.nblocks, self.mmap.len()
        ))?;
        let rec_s = self.rec_slice(e).with_context(|| format!(
            "{}: KLSB tensor {}: record slice unavailable (rec_off {}, rec_bytes {}, file len {})",
            self.path.display(), e.name, e.rec_off, e.rec_bytes, self.mmap.len()
        ))?;
        let want_idx = usize::try_from(e.nblocks.checked_mul(e.idx_width as u64).context("KLSB index size overflow")?)
            .context("KLSB index size overflow")?;
        ensure!(
            idx_s.len() == want_idx,
            "{}: KLSB tensor {}: index slice length {} != nblocks * {} ({want_idx})",
            self.path.display(), e.name, idx_s.len(), e.idx_width
        );
        ensure!(
            u64::try_from(rec_s.len()).ok() == Some(e.rec_bytes),
            "{}: KLSB tensor {}: record slice length {} != rec_bytes {}",
            self.path.display(), e.name, rec_s.len(), e.rec_bytes
        );
        let width = e.idx_width as usize;
        let read_idx = |b: u64| -> anyhow::Result<u64> {
            let at = usize::try_from(b).ok().and_then(|b| b.checked_mul(width)).with_context(|| {
                format!("{}: KLSB tensor {}: index offset overflow at block {b}", self.path.display(), e.name)
            })?;
            let raw = idx_s.get(at..at.checked_add(width).context("KLSB index offset overflow")?).with_context(|| {
                format!(
                    "{}: KLSB tensor {}: index entry for block {b} out of range (index slice {} bytes, nblocks {})",
                    self.path.display(), e.name, idx_s.len(), e.nblocks
                )
            })?;
            Ok(match e.idx_width {
                4 => u32::from_le_bytes(raw.try_into().unwrap()) as u64,
                _ => u64::from_le_bytes(raw.try_into().unwrap()),
            })
        };
        // Validated fast path: every block in range already passed full framing validation
        // (load-time sequential scan or a prior slow walk), so reuse bounds + rebasing
        // arithmetic only — identical rec slice and rebased index bytes (incl. the caller's
        // sentinel, which is appended outside this fn), with no per-block framing re-walk
        // and no re-touch of rec/Q4 payload pages. The q4-presence ensure above still
        // applies, preserving the v4 q0-mode error contract for unvalidated callers.
        if self.entry_range_validated(e, block_start, block_count) {
            VALIDATED_RANGE_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let rec_start = read_idx(block_start)?;
            if block_start == 0 {
                ensure!(
                    rec_start == 0,
                    "{}: KLSB tensor {}: malformed record index at block 0 (idx {rec_start}, expected 0, rec_bytes {})",
                    self.path.display(), e.name, e.rec_bytes
                );
            }
            let rec_end = if end_block < e.nblocks { read_idx(end_block)? } else { e.rec_bytes };
            let cap = usize::try_from(block_count).ok().and_then(|n| n.checked_mul(out_width as usize))
                .context("KLSB index size overflow")?;
            let idx_bytes = cap / (out_width as usize) * width;
            let idx_at = usize::try_from(block_start).ok()
                .and_then(|v| v.checked_mul(width))
                .and_then(|v| idx_s.get(v..v.checked_add(idx_bytes)?))
                .with_context(|| format!("{}: KLSB tensor {}: index range {block_start}..{end_block} out of bounds",
                    self.path.display(), e.name))?;
            let mut idx = Vec::with_capacity(cap);
            if width == 4 && out_width == 4 {
                let base = u32::try_from(rec_start).with_context(|| format!(
                    "{}: KLSB tensor {}: record base {rec_start} exceeds u32", self.path.display(), e.name))?;
                for chunk in idx_at.chunks_exact(4) {
                    let cur = u32::from_le_bytes(chunk.try_into().unwrap());
                    let v = cur.checked_sub(base).with_context(|| format!(
                        "{}: KLSB tensor {}: index below range base {rec_start}", self.path.display(), e.name))?;
                    idx.extend_from_slice(&v.to_le_bytes());
                }
            } else {
                for (b, chunk) in idx_at.chunks_exact(width).enumerate() {
                    let cur = match width {
                        4 => u32::from_le_bytes(chunk.try_into().unwrap()) as u64,
                        _ => u64::from_le_bytes(chunk.try_into().unwrap()),
                    };
                    let rebased = cur.checked_sub(rec_start).with_context(|| format!(
                        "{}: KLSB tensor {}: index at block {} below range base {rec_start}",
                        self.path.display(), e.name, block_start + b as u64))?;
                    if out_width == 4 {
                        let v = u32::try_from(rebased).with_context(|| format!(
                            "{}: KLSB tensor {}: rebased index offset {rebased} exceeds u32",
                            self.path.display(), e.name))?;
                        idx.extend_from_slice(&v.to_le_bytes());
                    } else {
                        idx.extend_from_slice(&rebased.to_le_bytes());
                    }
                }
            }
            let rs = usize::try_from(rec_start).context("KLSB record offset overflow")?;
            let re = usize::try_from(rec_end).context("KLSB record end overflow")?;
            ensure!(
                rs <= re && re <= rec_s.len(),
                "{}: KLSB tensor {}: record range {rec_start}..{rec_end} out of bounds (record slice {} bytes)",
                self.path.display(), e.name, rec_s.len()
            );
            let rec = &rec_s[rs..re];
            return Ok(KlsbBlockRange {
                block_start,
                block_count,
                rec_start,
                rec_end,
                rec,
                idx,
                version: e.version,
                idx_width: e.idx_width,
                out_idx_width: out_width,
                v4_bitmap_mode: e.v4_bitmap_mode,
                v4_compact_pool: e.v4_compact_pool,
            });
        }
        VALIDATED_RANGE_MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut pool_scratch = [0u16; 256]; let mut lo_scratch = [0u8; 256];
        let mut check = |block: u64, cur: u64, next: u64| -> anyhow::Result<(usize, usize)> {
            if e.version == VERSION_V4 || e.version == VERSION_V6 {
                if cur > next || next > e.rec_bytes {
                    bail!(
                        "{}: KLSB tensor {}: malformed record index at block {block} (idx {cur}..{next}, rec_bytes {})",
                        self.path.display(), e.name, e.rec_bytes
                    );
                }
                let rs = usize::try_from(cur).with_context(|| format!(
                    "{}: KLSB tensor {}: record offset overflow at block {block}", self.path.display(), e.name
                ))?;
                let re = usize::try_from(next).with_context(|| format!(
                    "{}: KLSB tensor {}: record end overflow at block {block}", self.path.display(), e.name
                ))?;
                if rs > re || re > rec_s.len() {
                    bail!(
                        "{}: KLSB tensor {}: record range {cur}..{next} out of bounds at block {block} (record slice {} bytes)",
                        self.path.display(), e.name, rec_s.len()
                    );
                }
                let vq4 = if e.v4_bitmap_mode { &[][..] } else { q4.unwrap() };
                validate_v4_record(
                    &self.path, &e.name, block, e.n_elems, vq4, e.v4_bitmap_mode,
                    e.v4_compact_pool, e.v6_qwidth, &rec_s[rs..re], &mut pool_scratch, &mut lo_scratch,
                )
                .map_err(|msg| anyhow::anyhow!(msg))?;
                Ok((rs, re))
            } else {
                unsafe {
                    validate_record_span_raw(
                        &self.path, &e.name, block, cur, next, e.rec_bytes, rec_s.as_ptr(), rec_s.len(),
                    )
                }.map_err(|msg| anyhow::anyhow!(msg))
            }
        };
        let rec_start = read_idx(block_start)?;
        if block_start == 0 {
            ensure!(
                rec_start == 0,
                "{}: KLSB tensor {}: malformed record index at block 0 (idx {rec_start}, expected 0, rec_bytes {})",
                self.path.display(), e.name, e.rec_bytes
            );
        } else {
            let prev_idx = read_idx(block_start - 1)?;
            check(block_start - 1, prev_idx, rec_start)?;
        }
        let rec_end = if end_block < e.nblocks { read_idx(end_block)? } else { e.rec_bytes };
        let cap = usize::try_from(block_count).ok().and_then(|n| n.checked_mul(out_width as usize))
            .context("KLSB index size overflow")?;
        let mut idx = Vec::with_capacity(cap);
        for b in block_start..end_block {
            let cur = read_idx(b)?;
            let next = if b + 1 < e.nblocks { read_idx(b + 1)? } else { e.rec_bytes };
            check(b, cur, next)?;
            let rebased = cur.checked_sub(rec_start).with_context(|| format!(
                "{}: KLSB tensor {}: index at block {b} below range base {rec_start}",
                self.path.display(), e.name
            ))?;
            if out_width == 4 {
                let v = u32::try_from(rebased).with_context(|| format!(
                    "{}: KLSB tensor {}: rebased index offset {rebased} at block {b} exceeds u32",
                    self.path.display(), e.name
                ))?;
                idx.extend_from_slice(&v.to_le_bytes());
            } else {
                idx.extend_from_slice(&rebased.to_le_bytes());
            }
        }
        let rs = usize::try_from(rec_start).context("KLSB record offset overflow")?;
        let re = usize::try_from(rec_end).context("KLSB record end overflow")?;
        ensure!(
            rs <= re && re <= rec_s.len(),
            "{}: KLSB tensor {}: record range {rec_start}..{rec_end} out of bounds (record slice {} bytes)",
            self.path.display(), e.name, rec_s.len()
        );
        let rec = &rec_s[rs..re];
        // Full range (plus the prev block checked above) passed framing validation: publish
        // it in the bitmap so later uploads of overlapping ranges take the fast path.
        if block_start > 0 {
            self.mark_validated_range(e, block_start - 1, block_count + 1);
        } else {
            self.mark_validated_range(e, block_start, block_count);
        }
        Ok(KlsbBlockRange {
            block_start,
            block_count,
            rec_start,
            rec_end,
            rec,
            idx,
            version: e.version,
            idx_width: e.idx_width,
            out_idx_width: out_width,
            v4_bitmap_mode: e.v4_bitmap_mode,
            v4_compact_pool: e.v4_compact_pool,
        })
    }

    /// Convenience wrapper: validate a v2 or v4 block range with optional paired Q4_0 bytes and
    /// rebuild its rebased index at `out_idx_width` (4 for v4/u32, 8 for u64/v2).
    pub fn validated_block_range_q4(
        &self,
        e: &KlsbEntry,
        q4: Option<&[u8]>,
        block_start: u64,
        block_count: u64,
        out_idx_width: Option<u8>,
    ) -> anyhow::Result<KlsbBlockRange<'_>> {
        self.validated_block_range_with(e, q4, block_start, block_count, out_idx_width)
    }

    /// Validate and return per-block record spans (offsets relative to `rec_off`) for a v2/v4
    /// block range; `q4` is required for v4 q0 mode. Slices can be obtained from [`Self::rec_slice`].
    pub fn validated_block_spans(
        &self,
        e: &KlsbEntry,
        q4: Option<&[u8]>,
        block_start: u64,
        block_count: u64,
    ) -> anyhow::Result<Vec<KlsbBlockSpan>> {
        let range = self.validated_block_range_with(e, q4, block_start, block_count, Some(8))?;
        let mut spans = Vec::with_capacity(usize::try_from(block_count).unwrap_or(0));
        let total = usize::try_from(block_count).context("KLSB block count overflow")?;
        for i in 0..total {
            let off = i * 8;
            let rebased = u64::from_le_bytes(
                range.idx[off..off + 8].try_into().unwrap(),
            );
            let rec_start = range.rec_start.checked_add(rebased).context("KLSB span offset overflow")?;
            let rec_end = if i + 1 < total {
                let off2 = (i + 1) * 8;
                let next = u64::from_le_bytes(range.idx[off2..off2 + 8].try_into().unwrap());
                range.rec_start.checked_add(next).context("KLSB span offset overflow")?
            } else {
                range.rec_end
            };
            spans.push(KlsbBlockSpan { block: block_start + i as u64, rec_start, rec_end });
        }
        Ok(spans)
    }

    /// Validate one block and return its record span offsets plus a borrowed slice.
    pub fn validated_block_record<'a>(
        &'a self,
        e: &KlsbEntry,
        q4: Option<&[u8]>,
        block: u64,
    ) -> anyhow::Result<(u64, u64, &'a [u8])> {
        let range = self.validated_block_range_with(e, q4, block, 1, Some(8))?;
        let rec_s = self.rec_slice(e).context("KLSB record slice unavailable")?;
        let rs = usize::try_from(range.rec_start).context("KLSB record offset overflow")?;
        let re = usize::try_from(range.rec_end).context("KLSB record end overflow")?;
        Ok((range.rec_start, range.rec_end, &rec_s[rs..re]))
    }

    /// Compute `(block_base, block_count)` for a dense KLSB slice geometry, checking element/block
    /// alignment and bounds for v2 and v4 entries. Version-agnostic mirror of the backend helper.
    pub fn slice_geometry(
        &self,
        ks: &KlsbSlice<'_>,
        rows: usize,
        cols: usize,
    ) -> anyhow::Result<(u64, u64)> {
        let e = ks.entry;
        let elems = (rows as u64).checked_mul(cols as u64).context("KLSB tensor element count overflow")?;
        ensure!(elems > 0, "klsb: tensor slice is empty");
        ensure!(elems % 32 == 0, "klsb: tensor slice has {elems} elements, not a multiple of 32");
        ensure!(ks.elem_base % 32 == 0, "klsb: sidecar slice base {} is not a multiple of 32", ks.elem_base);
        let last_elem = ks.elem_base.checked_add(elems - 1).context("klsb: sidecar slice range overflow")?;
        ensure!(
            last_elem < e.n_elems,
            "klsb: tensor slice elements {}..={last_elem} outside entry {} ({} elements)",
            ks.elem_base, e.name, e.n_elems
        );
        let block_base = ks.elem_base / 256;
        let last_block = last_elem / 256;
        ensure!(
            last_block < e.nblocks,
            "klsb: tensor slice blocks {block_base}..={last_block} outside entry {} ({} blocks)",
            e.name, e.nblocks
        );
        Ok((block_base, last_block - block_base + 1))
    }

    /// Resolve block `block` with exact v2 index/contiguity/framing checks; panic loudly on malformed
    /// sidecar data instead of silently returning zeros via a fallback.
    fn block_offset_checked(&self, e: &KlsbEntry, block: u64) -> &[u8] {
        self.block_offset_checked_neighbor(e, block, true)
    }

    fn block_offset_checked_neighbor(&self, e: &KlsbEntry, block: u64, check_prev: bool) -> &[u8] {
        let (idx_s, rec_s) = self.entry_slices_strict(e);
        if e.version == VERSION_V4 || e.version == VERSION_V6 {
            let raw_idx = |b: u64| -> u64 {
                read_idx_entry(idx_s, b, e.idx_width).unwrap_or_else(|| panic!(
                    "KLSB sidecar {}: tensor {}: malformed record index at block {b} (index entry out of range, nblocks {})",
                    self.path.display(), e.name, e.nblocks
                ))
            };
            let cur = raw_idx(block);
            let next = if block + 1 < e.nblocks { raw_idx(block + 1) } else { e.rec_bytes };
            if block == 0 && cur != 0 {
                panic!(
                    "KLSB sidecar {}: tensor {}: malformed record index at block 0 (idx {cur}, expected 0, rec_bytes {})",
                    self.path.display(), e.name, e.rec_bytes
                );
            }
            if cur > next || next > e.rec_bytes {
                panic!(
                    "KLSB sidecar {}: tensor {}: malformed record index at block {block} (idx {cur}, next {next}, rec_bytes {})",
                    self.path.display(), e.name, e.rec_bytes
                );
            }
            if check_prev && block > 0 {
                let prev = raw_idx(block - 1);
                if prev > cur {
                    panic!(
                        "KLSB sidecar {}: tensor {}: malformed record index at block {block} (idx {cur}, prev {prev})",
                        self.path.display(), e.name
                    );
                }
            }
            let rs = usize::try_from(cur).unwrap_or_else(|_| panic!(
                "KLSB sidecar {}: tensor {}: malformed record index at block {block} (offset overflow)",
                self.path.display(), e.name
            ));
            let re = usize::try_from(next).unwrap_or_else(|_| panic!(
                "KLSB sidecar {}: tensor {}: malformed record index at block {block} (offset overflow)",
                self.path.display(), e.name
            ));
            return &rec_s[rs..re];
        }
        match unsafe {
            validate_block_span_raw(
                &self.path, &e.name, idx_s.as_ptr(), rec_s.as_ptr(), rec_s.len(),
                e.rec_bytes, e.nblocks, block, check_prev,
            )
        } {
            Ok((start, end)) => &rec_s[start..end],
            Err(msg) => panic!("{msg}"),
        }
    }

    pub fn block_offset(&self, e: &KlsbEntry, block: u64) -> Option<&[u8]> {
        if block >= e.nblocks {
            return None;
        }
        Some(self.block_offset_checked(e, block))
    }

    pub fn reconstruct_bf16_bits(&self, e: &KlsbEntry, q4: &[u8], elem0: u64, out: &mut [u16]) {
        let len = match u64::try_from(out.len()) { Ok(n) => n, Err(_) => { out.fill(0); return; } };
        let Some(end) = elem0.checked_add(len) else { out.fill(0); return; };
        if end > e.n_elems {
            out.fill(0);
            return;
        }
        if out.is_empty() {
            return;
        }
        // Fast block-wise direct BF16 path when the supplied Q4_0 slice covers the whole range.
        let need = end.div_ceil(Q4_0_ELEMS)
            .checked_mul(Q4_0_BLOCK_BYTES as u64)
            .and_then(|n| usize::try_from(n).ok());
        if need.is_some_and(|need| q4.len() >= need) {
            self.reconstruct_bf16_into(e, q4, elem0, out);
            return;
        }
        // Historical short-Q4 fallback: out-of-range/missing groups decode as zero.
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = self.reconstruct_one(e, q4, elem0 + i as u64).unwrap_or(0);
        }
    }

    /// Reconstruct `out.len()` exact BF16 bit patterns starting at flat element `elem0` directly
    /// into `out` (no intermediate f32 row conversion). Out-of-range requests fill zeros; malformed
    /// sidecar data panics with tensor/block context.
    pub fn reconstruct_bf16_into(&self, e: &KlsbEntry, q4: &[u8], elem0: u64, out: &mut [u16]) {
        let len = match u64::try_from(out.len()) { Ok(n) => n, Err(_) => { out.fill(0); return; } };
        let Some(end) = elem0.checked_add(len) else { out.fill(0); return; };
        if end > e.n_elems {
            out.fill(0);
            return;
        }
        if out.is_empty() {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if elem0 % 32 == 0 && out.len() >= 32 && has_klsb_avx2() {
            unsafe {
                if self.version == VERSION_V4 || self.version == VERSION_V6 {
                    self.reconstruct_bf16_cached_avx2_v4(e, q4, elem0, out);
                } else {
                    self.reconstruct_bf16_cached_avx2_v2(e, q4, elem0, out);
                }
            }
            return;
        }
        if self.version == VERSION_V4 || self.version == VERSION_V6 {
            self.reconstruct_bf16_cached_scalar_v4(e, q4, elem0, out);
        } else {
            self.reconstruct_bf16_cached_scalar_v2(e, q4, elem0, out);
        }
    }

    pub fn reconstruct_f32(&self, e: &KlsbEntry, q4: &[u8], elem0: u64, out: &mut [f32]) {
        self.reconstruct_f32_cached(e, q4, elem0, out);
    }

    /// `reconstruct_f32` with the 256-element sidecar record resolved once per block instead of once per element.
    pub fn reconstruct_f32_cached(&self, e: &KlsbEntry, q4: &[u8], elem0: u64, out: &mut [f32]) {
        let len = match u64::try_from(out.len()) { Ok(n) => n, Err(_) => { out.fill(0.0); return; } };
        let Some(end) = elem0.checked_add(len) else { out.fill(0.0); return; };
        if end > e.n_elems {
            out.fill(0.0);
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if elem0 % 32 == 0 && out.len() >= 32 && has_klsb_avx2() {
            unsafe { self.reconstruct_f32_cached_avx2(e, q4, elem0, out); }
            return;
        }
        if self.version == VERSION_V4 || self.version == VERSION_V6 {
            self.reconstruct_f32_cached_scalar_v4(e, q4, elem0, out);
        } else {
            self.reconstruct_f32_cached_scalar(e, q4, elem0, out);
        }
    }

    fn reconstruct_bf16_cached_scalar_v2(&self, e: &KlsbEntry, q4: &[u8], elem0: u64, out: &mut [u16]) {
        let mut cached_blk = u64::MAX;
        let mut rec: &[u8] = &[];
        for (i, slot) in out.iter_mut().enumerate() {
            let elem = elem0 + i as u64;
            let blk = elem / BLOCK_ELEMS;
            if blk != cached_blk {
                let neighbor_checked = cached_blk != u64::MAX && cached_blk + 1 == blk;
                cached_blk = blk;
                rec = self.block_offset_checked_neighbor(e, blk, !neighbor_checked);
            }
            *slot = self.reconstruct_one_rec(e, q4, elem, rec).unwrap_or_else(|| {
                panic!(
                    "KLSB sidecar {}: tensor {}: element {elem} (block {blk}) cannot be decoded: Q4_0 data too short or malformed",
                    self.path.display(), e.name
                )
            });
        }
    }

    fn reconstruct_f32_cached_scalar_v4(&self, e: &KlsbEntry, q4: &[u8], elem0: u64, out: &mut [f32]) {
        let end = elem0 + out.len() as u64;
        let trusted = self.v4_range_trusted(e, elem0, out.len() as u64);
        let mut cur = elem0;
        let mut pool_scratch = [0u16; 256]; let mut lo_scratch = [0u8; 256];
        while cur < end {
            let blk = cur / BLOCK_ELEMS;
            let blk_start = blk * BLOCK_ELEMS;
            let blk_end = (blk_start + BLOCK_ELEMS).min(end);
            let rec = self.block_offset_checked_neighbor(e, blk, cur == blk_start);
            let ctx = self.decode_v4_block(e, q4, blk, rec, &mut pool_scratch, &mut lo_scratch, trusted);
            let ok = walk_v4_block_bits(q4, e.n_elems, blk, &ctx, |local, bits| {
                let g = blk_start + local as u64;
                if g >= cur && g < blk_end {
                    out[(g - elem0) as usize] = bf16_bits_to_f32(bits);
                }
            });
            if !ok {
                panic!(
                    "KLSB sidecar {}: tensor {}: element {cur} (block {blk}) cannot be decoded: Q4_0 data too short or malformed",
                    self.path.display(), e.name
                );
            }
            cur = blk_end;
        }
    }

    fn reconstruct_bf16_cached_scalar_v4(&self, e: &KlsbEntry, q4: &[u8], elem0: u64, out: &mut [u16]) {
        let end = elem0 + out.len() as u64;
        let trusted = self.v4_range_trusted(e, elem0, out.len() as u64);
        let mut cur = elem0;
        let mut pool_scratch = [0u16; 256]; let mut lo_scratch = [0u8; 256];
        while cur < end {
            let blk = cur / BLOCK_ELEMS;
            let blk_start = blk * BLOCK_ELEMS;
            let blk_end = (blk_start + BLOCK_ELEMS).min(end);
            let rec = self.block_offset_checked_neighbor(e, blk, cur == blk_start);
            let ctx = self.decode_v4_block(e, q4, blk, rec, &mut pool_scratch, &mut lo_scratch, trusted);
            let ok = walk_v4_block_bits(q4, e.n_elems, blk, &ctx, |local, bits| {
                let g = blk_start + local as u64;
                if g >= cur && g < blk_end {
                    out[(g - elem0) as usize] = bits;
                }
            });
            if !ok {
                panic!(
                    "KLSB sidecar {}: tensor {}: element {cur} (block {blk}) cannot be decoded: Q4_0 data too short or malformed",
                    self.path.display(), e.name
                );
            }
            cur = blk_end;
        }
    }

    fn reconstruct_f32_cached_scalar(&self, e: &KlsbEntry, q4: &[u8], elem0: u64, out: &mut [f32]) {
        let mut cached_blk = u64::MAX;
        let mut rec: &[u8] = &[];
        for (i, slot) in out.iter_mut().enumerate() {
            let elem = elem0 + i as u64;
            let blk = elem / BLOCK_ELEMS;
            if blk != cached_blk {
                let neighbor_checked = cached_blk != u64::MAX && cached_blk + 1 == blk;
                cached_blk = blk;
                rec = self.block_offset_checked_neighbor(e, blk, !neighbor_checked);
            }
            let bits = self.reconstruct_one_rec(e, q4, elem, rec).unwrap_or_else(|| {
                panic!(
                    "KLSB sidecar {}: tensor {}: element {elem} (block {blk}) cannot be decoded: Q4_0 data too short or malformed",
                    self.path.display(), e.name
                )
            });
            *slot = bf16_bits_to_f32(bits);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,popcnt")]
    unsafe fn reconstruct_f32_cached_avx2(&self, e: &KlsbEntry, q4: &[u8], elem0: u64, out: &mut [f32]) {
        unsafe {
            if self.version == VERSION_V4 || self.version == VERSION_V6 {
                self.reconstruct_f32_cached_avx2_v4(e, q4, elem0, out);
                return;
            }
            let len = out.len();
            let (idx_s, rec_s) = self.entry_slices_strict(e);
            let idx_need = usize::try_from(e.nblocks.checked_mul(8).unwrap_or_else(|| {
                panic!(
                    "KLSB sidecar {}: tensor {}: index size overflows at block count {}",
                    self.path.display(), e.name, e.nblocks
                )
            })).unwrap_or_else(|_| {
                panic!(
                    "KLSB sidecar {}: tensor {}: index size {} bytes overflows usize",
                    self.path.display(), e.name, e.nblocks
                )
            });
            if idx_s.len() < idx_need {
                panic!(
                    "KLSB sidecar {}: tensor {}: index slice is {} bytes but {} bytes are required",
                    self.path.display(), e.name, idx_s.len(), idx_need
                );
            }
            let ng_full = len / 32;
            let qbase = (elem0 / 32).checked_mul(Q4_0_BLOCK_BYTES as u64).unwrap_or_else(|| {
                panic!(
                    "KLSB sidecar {}: tensor {}: Q4_0 byte offset overflows for element {elem0}",
                    self.path.display(), e.name
                )
            });
            let qend = (ng_full as u64).checked_mul(Q4_0_BLOCK_BYTES as u64)
                .and_then(|n| qbase.checked_add(n))
                .unwrap_or_else(|| {
                    panic!(
                        "KLSB sidecar {}: tensor {}: Q4_0 byte range overflows for element {elem0} (len {len})",
                        self.path.display(), e.name
                    )
                });
            if qend > q4.len() as u64 {
                panic!(
                    "KLSB sidecar {}: tensor {}: Q4_0 data too short for element {elem0}..{} (need {qend} bytes, have {})",
                    self.path.display(), e.name, elem0 + len as u64, q4.len()
                );
            }
            let lut = anchor_lut();
            let lut_rows = lut.rows.as_ptr();
            let lut_shuf = lut.shuf.as_ptr();
            let onehot = lut.onehot.as_ptr();
            let outp = out.as_mut_ptr();
            let q4p = q4.as_ptr();
            let idxp = idx_s.as_ptr();
            let rec_base = rec_s.as_ptr();
            let rec_len = rec_s.len();
            let rec_bytes = e.rec_bytes;
            let nblocks = e.nblocks;
            let qbase = qbase as usize;
            let mut i = 0usize;
            let mut cur_blk = u64::MAX;
            let mut rec_p: *const u8 = core::ptr::null();
            let mut pool_room = 0usize;
            let mut rank = 0usize;
            let msk = _mm_set1_epi8(0x0f);
            let aligned = elem0 % 256 == 0 && len % 256 == 0;
            if aligned {
                let blocks = len / 256;
                let blk0 = elem0 >> 8;
                for bi in 0..blocks {
                    let blk = blk0 + bi as u64;
                    let (rp, room) = self.resolve_block_avx2_cached(
                        e, idxp, rec_base, rec_len, rec_bytes, nblocks, blk, bi == 0,
                    );
                    if let Some(pb) = blk.checked_add(32) {
                        let qahead = qbase.saturating_add(
                            (bi * 8 + 256).saturating_mul(Q4_0_BLOCK_BYTES),
                        );
                        prefetch_klsb_avx2(
                            idxp, rec_base, rec_len, rec_bytes, nblocks, pb,
                            q4p, q4.len(), qahead,
                        );
                    }
                    let mut rank = 0usize;
                    let mut qb = q4p.add(qbase + bi * 8 * Q4_0_BLOCK_BYTES);
                    let xoff = bi * 256;
                    for gi in 0..8usize {
                        let loc = gi * 32;
                        let d4 = u16::from_le_bytes([*qb, *qb.add(1)]);
                        let lrow = _mm256_loadu_si256(lut_rows.add(d4 as usize) as *const __m256i);
                        let tlo = _mm256_castsi256_si128(lrow);
                        let thi = _mm256_extracti128_si256(lrow, 1);
                        let qbytes = _mm_loadu_si128(qb.add(2) as *const __m128i);
                        let idx0 = _mm_and_si128(qbytes, msk);
                        let idx1 = _mm_and_si128(_mm_srli_epi16(qbytes, 4), msk);
                        let bits0 = decode_half_avx2(
                            rp, idx0, tlo, thi, loc, &mut rank, room, lut_shuf, onehot,
                        );
                        let (v0, v1) = widen_bits16(bits0);
                        _mm256_storeu_ps(outp.add(xoff + gi * 32), v0);
                        _mm256_storeu_ps(outp.add(xoff + gi * 32 + 8), v1);
                        let bits1 = decode_half_avx2(
                            rp, idx1, tlo, thi, loc + 16, &mut rank, room, lut_shuf, onehot,
                        );
                        let (v2, v3) = widen_bits16(bits1);
                        _mm256_storeu_ps(outp.add(xoff + gi * 32 + 16), v2);
                        _mm256_storeu_ps(outp.add(xoff + gi * 32 + 24), v3);
                        qb = qb.add(Q4_0_BLOCK_BYTES);
                    }
                }
                i = blocks * 256;
            } else {
                while i < ng_full * 32 {
                    let elem = elem0 + i as u64;
                    let blk = elem >> 8;
                    let loc = (elem & 255) as usize;
                    if blk != cur_blk {
                        let neighbor_checked = cur_blk != u64::MAX && cur_blk + 1 == blk;
                        let (rp, room) = self.resolve_block_avx2_cached(
                            e, idxp, rec_base, rec_len, rec_bytes, nblocks, blk, !neighbor_checked,
                        );
                        rec_p = rp;
                        pool_room = room;
                        cur_blk = blk;
                        rank = if loc == 0 { 0 } else { rank_before_avx2(rp, loc) };
                        if let Some(pb) = blk.checked_add(32) {
                            let qahead = qbase.saturating_add(
                                ((i / 32) + 256).saturating_mul(Q4_0_BLOCK_BYTES),
                            );
                            prefetch_klsb_avx2(
                                idxp, rec_base, rec_len, rec_bytes, nblocks, pb,
                                q4p, q4.len(), qahead,
                            );
                        }
                    }
                    let qb = q4p.add(qbase + (i / 32) * Q4_0_BLOCK_BYTES);
                    let d4 = u16::from_le_bytes([*qb, *qb.add(1)]);
                    let lrow = _mm256_loadu_si256(lut_rows.add(d4 as usize) as *const __m256i);
                    let tlo = _mm256_castsi256_si128(lrow);
                    let thi = _mm256_extracti128_si256(lrow, 1);
                    let qbytes = _mm_loadu_si128(qb.add(2) as *const __m128i);
                    let idx0 = _mm_and_si128(qbytes, msk);
                    let idx1 = _mm_and_si128(_mm_srli_epi16(qbytes, 4), msk);
                    let bits0 = decode_half_avx2(
                        rec_p, idx0, tlo, thi, loc, &mut rank, pool_room, lut_shuf, onehot,
                    );
                    let (v0, v1) = widen_bits16(bits0);
                    _mm256_storeu_ps(outp.add(i), v0);
                    _mm256_storeu_ps(outp.add(i + 8), v1);
                    let bits1 = decode_half_avx2(
                        rec_p, idx1, tlo, thi, loc + 16, &mut rank, pool_room, lut_shuf, onehot,
                    );
                    let (v2, v3) = widen_bits16(bits1);
                    _mm256_storeu_ps(outp.add(i + 16), v2);
                    _mm256_storeu_ps(outp.add(i + 24), v3);
                    i += 32;
                }
            }
            if i < len {
                self.reconstruct_f32_cached_scalar(e, q4, elem0 + i as u64, &mut out[i..]);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,popcnt")]
    unsafe fn reconstruct_f32_cached_avx2_v4(&self, e: &KlsbEntry, q4: &[u8], elem0: u64, out: &mut [f32]) {
        unsafe {
            let len = out.len();
            let (idx_s, rec_s) = self.entry_slices_strict(e);
            let idx_need = usize::try_from(e.nblocks.checked_mul(e.idx_width as u64).unwrap_or_else(|| {
                panic!(
                    "KLSB sidecar {}: tensor {}: index size overflows at block count {}",
                    self.path.display(), e.name, e.nblocks
                )
            })).unwrap_or_else(|_| {
                panic!(
                    "KLSB sidecar {}: tensor {}: index size {} bytes overflows usize",
                    self.path.display(), e.name, e.nblocks
                )
            });
            if idx_s.len() < idx_need {
                panic!(
                    "KLSB sidecar {}: tensor {}: index slice is {} bytes but {} bytes are required",
                    self.path.display(), e.name, idx_s.len(), idx_need
                );
            }
            let ng_full = len / 32;
            let qbase = (elem0 / 32).checked_mul(Q4_0_BLOCK_BYTES as u64).unwrap_or_else(|| {
                panic!(
                    "KLSB sidecar {}: tensor {}: Q4_0 byte offset overflows for element {elem0}",
                    self.path.display(), e.name
                )
            });
            let qend = (ng_full as u64).checked_mul(Q4_0_BLOCK_BYTES as u64)
                .and_then(|n| qbase.checked_add(n))
                .unwrap_or_else(|| {
                    panic!(
                        "KLSB sidecar {}: tensor {}: Q4_0 byte range overflows for element {elem0} (len {len})",
                        self.path.display(), e.name
                    )
                });
            if qend > q4.len() as u64 {
                panic!(
                    "KLSB sidecar {}: tensor {}: Q4_0 data too short for element {elem0}..{} (need {qend} bytes, have {})",
                    self.path.display(), e.name, elem0 + len as u64, q4.len()
                );
            }
            let lut = anchor_lut();
            let lut_rows = lut.rows.as_ptr();
            let lut_shuf = lut.shuf.as_ptr();
            let lo_shuf = lut.lo_idx.as_ptr();
            let onehot = lut.onehot.as_ptr();
            let outp = out.as_mut_ptr();
            let q4p = q4.as_ptr();
            let idxp = idx_s.as_ptr();
            let rec_base = rec_s.as_ptr();
            let rec_len = rec_s.len();
            let rec_bytes = e.rec_bytes;
            let nblocks = e.nblocks;
            let qbase = qbase as usize;
            let msk = _mm_set1_epi8(0x0f);
            let mut i = 0usize;
            let mut pool_scratch = [0u16; 256]; let mut lo_scratch = [0u8; 256];
            let trusted = self.v4_range_trusted(e, elem0, (ng_full * 32) as u64);
            let aligned = elem0 % 256 == 0 && len % 256 == 0;
            if aligned {
                let blocks = len / 256;
                let blk0 = elem0 >> 8;
                for bi in 0..blocks {
                    let blk = blk0 + bi as u64;
                    let (rp, rlen) = resolve_block_v4_span_raw(
                        &self.path, e, idxp, rec_base, rec_len, rec_bytes, nblocks, blk, bi == 0,
                    );
                    let ctx = prepare_v4_block_raw(self, e, q4, blk, rp, rlen, &mut pool_scratch, &mut lo_scratch, trusted);
                    if let Some(pb) = blk.checked_add(32) {
                        let qahead = qbase.saturating_add(
                            (bi * 8 + 256).saturating_mul(Q4_0_BLOCK_BYTES),
                        );
                        prefetch_klsb_v4_avx2(
                            idxp, e.idx_width, rec_base, rec_len, rec_bytes, nblocks, pb,
                            q4p, q4.len(), qahead,
                        );
                    }
                    let mut rank = 0usize;
                    let mut lo_off = 0usize;
                    let mut qb = q4p.add(qbase + bi * 8 * Q4_0_BLOCK_BYTES);
                    let xoff = bi * 256;
                    for gi in 0..8usize {
                        let loc = gi * 32;
                        let d4 = u16::from_le_bytes([*qb, *qb.add(1)]);
                        let lrow = _mm256_loadu_si256(lut_rows.add(d4 as usize) as *const __m256i);
                        let tlo = _mm256_castsi256_si128(lrow);
                        let thi = _mm256_extracti128_si256(lrow, 1);
                        let qbytes = _mm_loadu_si128(qb.add(2) as *const __m128i);
                        let idx0 = _mm_and_si128(qbytes, msk);
                        let idx1 = _mm_and_si128(_mm_srli_epi16(qbytes, 4), msk);
                        let bits0 = decode_half_v4_avx2(
                            &ctx, idx0, tlo, thi, loc, &mut lo_off, &mut rank,
                            lo_shuf, lut_shuf, onehot,
                        );
                        let (v0, v1) = widen_bits16(bits0);
                        _mm256_storeu_ps(outp.add(xoff + gi * 32), v0);
                        _mm256_storeu_ps(outp.add(xoff + gi * 32 + 8), v1);
                        let bits1 = decode_half_v4_avx2(
                            &ctx, idx1, tlo, thi, loc + 16, &mut lo_off, &mut rank,
                            lo_shuf, lut_shuf, onehot,
                        );
                        let (v2, v3) = widen_bits16(bits1);
                        _mm256_storeu_ps(outp.add(xoff + gi * 32 + 16), v2);
                        _mm256_storeu_ps(outp.add(xoff + gi * 32 + 24), v3);
                        qb = qb.add(Q4_0_BLOCK_BYTES);
                    }
                }
                i = blocks * 256;
            } else {
                let mut cur_blk = u64::MAX;
                let mut ctx: Option<V4BlockCtx> = None;
                let mut rank = 0usize;
                let mut lo_off = 0usize;
                while i < ng_full * 32 {
                    let elem = elem0 + i as u64;
                    let blk = elem >> 8;
                    let loc = (elem & 255) as usize;
                    if blk != cur_blk {
                        let neighbor_checked = cur_blk != u64::MAX && cur_blk + 1 == blk;
                        let (rp, rlen) = resolve_block_v4_span_raw(
                            &self.path, e, idxp, rec_base, rec_len, rec_bytes, nblocks, blk, !neighbor_checked,
                        );
                        let c = prepare_v4_block_raw(self, e, q4, blk, rp, rlen, &mut pool_scratch, &mut lo_scratch, trusted);
                        let (r, lo) = if loc == 0 { (0usize, 0usize) } else { v4_rank_lo_before(&c, loc) };
                        rank = r;
                        lo_off = lo;
                        ctx = Some(c);
                        cur_blk = blk;
                        if let Some(pb) = blk.checked_add(32) {
                            let qahead = qbase.saturating_add(
                                ((i / 32) + 256).saturating_mul(Q4_0_BLOCK_BYTES),
                            );
                            prefetch_klsb_v4_avx2(
                                idxp, e.idx_width, rec_base, rec_len, rec_bytes, nblocks, pb,
                                q4p, q4.len(), qahead,
                            );
                        }
                    }
                    let c = ctx.as_ref().unwrap();
                    let qb = q4p.add(qbase + (i / 32) * Q4_0_BLOCK_BYTES);
                    let d4 = u16::from_le_bytes([*qb, *qb.add(1)]);
                    let lrow = _mm256_loadu_si256(lut_rows.add(d4 as usize) as *const __m256i);
                    let tlo = _mm256_castsi256_si128(lrow);
                    let thi = _mm256_extracti128_si256(lrow, 1);
                    let qbytes = _mm_loadu_si128(qb.add(2) as *const __m128i);
                    let idx0 = _mm_and_si128(qbytes, msk);
                    let idx1 = _mm_and_si128(_mm_srli_epi16(qbytes, 4), msk);
                    let bits0 = decode_half_v4_avx2(
                        c, idx0, tlo, thi, loc, &mut lo_off, &mut rank, lo_shuf, lut_shuf, onehot,
                    );
                    let (v0, v1) = widen_bits16(bits0);
                    _mm256_storeu_ps(outp.add(i), v0);
                    _mm256_storeu_ps(outp.add(i + 8), v1);
                    let bits1 = decode_half_v4_avx2(
                        c, idx1, tlo, thi, loc + 16, &mut lo_off, &mut rank, lo_shuf, lut_shuf, onehot,
                    );
                    let (v2, v3) = widen_bits16(bits1);
                    _mm256_storeu_ps(outp.add(i + 16), v2);
                    _mm256_storeu_ps(outp.add(i + 24), v3);
                    i += 32;
                }
            }
            if i < len {
                self.reconstruct_f32_cached_scalar_v4(e, q4, elem0 + i as u64, &mut out[i..]);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,popcnt")]
    unsafe fn reconstruct_bf16_cached_avx2_v2(&self, e: &KlsbEntry, q4: &[u8], elem0: u64, out: &mut [u16]) {
        unsafe {
            let len = out.len();
            let (idx_s, rec_s) = self.entry_slices_strict(e);
            let idx_need = usize::try_from(e.nblocks.checked_mul(8).unwrap_or_else(|| {
                panic!(
                    "KLSB sidecar {}: tensor {}: index size overflows at block count {}",
                    self.path.display(), e.name, e.nblocks
                )
            })).unwrap_or_else(|_| {
                panic!(
                    "KLSB sidecar {}: tensor {}: index size {} bytes overflows usize",
                    self.path.display(), e.name, e.nblocks
                )
            });
            if idx_s.len() < idx_need {
                panic!(
                    "KLSB sidecar {}: tensor {}: index slice is {} bytes but {} bytes are required",
                    self.path.display(), e.name, idx_s.len(), idx_need
                );
            }
            let ng_full = len / 32;
            let qbase = (elem0 / 32).checked_mul(Q4_0_BLOCK_BYTES as u64).unwrap_or_else(|| {
                panic!(
                    "KLSB sidecar {}: tensor {}: Q4_0 byte offset overflows for element {elem0}",
                    self.path.display(), e.name
                )
            });
            let qend = (ng_full as u64).checked_mul(Q4_0_BLOCK_BYTES as u64)
                .and_then(|n| qbase.checked_add(n))
                .unwrap_or_else(|| {
                    panic!(
                        "KLSB sidecar {}: tensor {}: Q4_0 byte range overflows for element {elem0} (len {len})",
                        self.path.display(), e.name
                    )
                });
            if qend > q4.len() as u64 {
                panic!(
                    "KLSB sidecar {}: tensor {}: Q4_0 data too short for element {elem0}..{} (need {qend} bytes, have {})",
                    self.path.display(), e.name, elem0 + len as u64, q4.len()
                );
            }
            let lut = anchor_lut();
            let lut_rows = lut.rows.as_ptr();
            let lut_shuf = lut.shuf.as_ptr();
            let onehot = lut.onehot.as_ptr();
            let outp = out.as_mut_ptr();
            let q4p = q4.as_ptr();
            let idxp = idx_s.as_ptr();
            let rec_base = rec_s.as_ptr();
            let rec_len = rec_s.len();
            let rec_bytes = e.rec_bytes;
            let nblocks = e.nblocks;
            let qbase = qbase as usize;
            let msk = _mm_set1_epi8(0x0f);
            let mut i = 0usize;
            let aligned = elem0 % 256 == 0 && len % 256 == 0;
            if aligned {
                let blocks = len / 256;
                let blk0 = elem0 >> 8;
                for bi in 0..blocks {
                    let blk = blk0 + bi as u64;
                    let (rp, room) = self.resolve_block_avx2_cached(
                        e, idxp, rec_base, rec_len, rec_bytes, nblocks, blk, bi == 0,
                    );
                    if let Some(pb) = blk.checked_add(32) {
                        let qahead = qbase.saturating_add(
                            (bi * 8 + 256).saturating_mul(Q4_0_BLOCK_BYTES),
                        );
                        prefetch_klsb_avx2(
                            idxp, rec_base, rec_len, rec_bytes, nblocks, pb,
                            q4p, q4.len(), qahead,
                        );
                    }
                    let mut rank = 0usize;
                    let mut qb = q4p.add(qbase + bi * 8 * Q4_0_BLOCK_BYTES);
                    let xoff = bi * 256;
                    for gi in 0..8usize {
                        let loc = gi * 32;
                        let d4 = u16::from_le_bytes([*qb, *qb.add(1)]);
                        let lrow = _mm256_loadu_si256(lut_rows.add(d4 as usize) as *const __m256i);
                        let tlo = _mm256_castsi256_si128(lrow);
                        let thi = _mm256_extracti128_si256(lrow, 1);
                        let qbytes = _mm_loadu_si128(qb.add(2) as *const __m128i);
                        let idx0 = _mm_and_si128(qbytes, msk);
                        let idx1 = _mm_and_si128(_mm_srli_epi16(qbytes, 4), msk);
                        let bits0 = decode_half_avx2(
                            rp, idx0, tlo, thi, loc, &mut rank, room, lut_shuf, onehot,
                        );
                        _mm256_storeu_si256(outp.add(xoff + gi * 32) as *mut __m256i, bits0);
                        let bits1 = decode_half_avx2(
                            rp, idx1, tlo, thi, loc + 16, &mut rank, room, lut_shuf, onehot,
                        );
                        _mm256_storeu_si256(outp.add(xoff + gi * 32 + 16) as *mut __m256i, bits1);
                        qb = qb.add(Q4_0_BLOCK_BYTES);
                    }
                }
                i = blocks * 256;
            } else {
                let mut cur_blk = u64::MAX;
                let mut rec_p: *const u8 = core::ptr::null();
                let mut pool_room = 0usize;
                let mut rank = 0usize;
                while i < ng_full * 32 {
                    let elem = elem0 + i as u64;
                    let blk = elem >> 8;
                    let loc = (elem & 255) as usize;
                    if blk != cur_blk {
                        let neighbor_checked = cur_blk != u64::MAX && cur_blk + 1 == blk;
                        let (rp, room) = self.resolve_block_avx2_cached(
                            e, idxp, rec_base, rec_len, rec_bytes, nblocks, blk, !neighbor_checked,
                        );
                        rec_p = rp;
                        pool_room = room;
                        cur_blk = blk;
                        rank = if loc == 0 { 0 } else { rank_before_avx2(rp, loc) };
                        if let Some(pb) = blk.checked_add(32) {
                            let qahead = qbase.saturating_add(
                                ((i / 32) + 256).saturating_mul(Q4_0_BLOCK_BYTES),
                            );
                            prefetch_klsb_avx2(
                                idxp, rec_base, rec_len, rec_bytes, nblocks, pb,
                                q4p, q4.len(), qahead,
                            );
                        }
                    }
                    let qb = q4p.add(qbase + (i / 32) * Q4_0_BLOCK_BYTES);
                    let d4 = u16::from_le_bytes([*qb, *qb.add(1)]);
                    let lrow = _mm256_loadu_si256(lut_rows.add(d4 as usize) as *const __m256i);
                    let tlo = _mm256_castsi256_si128(lrow);
                    let thi = _mm256_extracti128_si256(lrow, 1);
                    let qbytes = _mm_loadu_si128(qb.add(2) as *const __m128i);
                    let idx0 = _mm_and_si128(qbytes, msk);
                    let idx1 = _mm_and_si128(_mm_srli_epi16(qbytes, 4), msk);
                    let bits0 = decode_half_avx2(
                        rec_p, idx0, tlo, thi, loc, &mut rank, pool_room, lut_shuf, onehot,
                    );
                    _mm256_storeu_si256(outp.add(i) as *mut __m256i, bits0);
                    let bits1 = decode_half_avx2(
                        rec_p, idx1, tlo, thi, loc + 16, &mut rank, pool_room, lut_shuf, onehot,
                    );
                    _mm256_storeu_si256(outp.add(i + 16) as *mut __m256i, bits1);
                    i += 32;
                }
            }
            if i < len {
                self.reconstruct_bf16_cached_scalar_v2(e, q4, elem0 + i as u64, &mut out[i..]);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,popcnt")]
    unsafe fn reconstruct_bf16_cached_avx2_v4(&self, e: &KlsbEntry, q4: &[u8], elem0: u64, out: &mut [u16]) {
        unsafe {
            let len = out.len();
            let ng_full0 = len / 32;
            let blk_row = elem0 >> 8;
            let arena_hit = if is_v4_family(e.version) {
                pin_arena().and_then(|a| a.lookup(e.entry_index, blk_row))
            } else {
                None
            };
            let (idxp, rec_s, q4p, qbase, rec_bytes, q4_avail): (*const u8, &[u8], *const u8, usize, u64, usize) =
                if let Some(hit) = arena_hit {
                    let qbase = ((elem0 - hit.blk_start * 256) / 32)
                        .checked_mul(Q4_0_BLOCK_BYTES as u64)
                        .unwrap_or_else(|| {
                            panic!(
                                "KLSB sidecar {}: tensor {}: Q4_0 byte offset overflows for element {elem0}",
                                self.path.display(), e.name
                            )
                        });
                    (hit.idxp, hit.rec_s, hit.q4p, qbase as usize, hit.rec_bytes, hit.q4_len)
                } else {
                    let (idx_s, rec_s) = self.entry_slices_strict(e);
            let idx_need = usize::try_from(e.nblocks.checked_mul(e.idx_width as u64).unwrap_or_else(|| {
                panic!(
                    "KLSB sidecar {}: tensor {}: index size overflows at block count {}",
                    self.path.display(), e.name, e.nblocks
                )
            })).unwrap_or_else(|_| {
                panic!(
                    "KLSB sidecar {}: tensor {}: index size {} bytes overflows usize",
                    self.path.display(), e.name, e.nblocks
                )
            });
            if idx_s.len() < idx_need {
                panic!(
                    "KLSB sidecar {}: tensor {}: index slice is {} bytes but {} bytes are required",
                    self.path.display(), e.name, idx_s.len(), idx_need
                );
            }
            let qbase = (elem0 / 32).checked_mul(Q4_0_BLOCK_BYTES as u64).unwrap_or_else(|| {
                panic!(
                    "KLSB sidecar {}: tensor {}: Q4_0 byte offset overflows for element {elem0}",
                    self.path.display(), e.name
                )
            });
            (idx_s.as_ptr(), rec_s, q4.as_ptr(), qbase as usize, e.rec_bytes, q4.len())
                };
            let ng_full = ng_full0;
            let qend = (ng_full as u64).checked_mul(Q4_0_BLOCK_BYTES as u64)
                .and_then(|n| (qbase as u64).checked_add(n))
                .unwrap_or_else(|| {
                    panic!(
                        "KLSB sidecar {}: tensor {}: Q4_0 byte range overflows for element {elem0} (len {len})",
                        self.path.display(), e.name
                    )
                });
            if qend > q4_avail as u64 {
                panic!(
                    "KLSB sidecar {}: tensor {}: Q4_0 data too short for element {elem0}..{} (need {qend} bytes, have {})",
                    self.path.display(), e.name, elem0 + len as u64, q4_avail
                );
            }
            let lut = anchor_lut();
            let lut_rows = lut.rows.as_ptr();
            let lut_shuf = lut.shuf.as_ptr();
            let lo_shuf = lut.lo_idx.as_ptr();
            let onehot = lut.onehot.as_ptr();
            let outp = out.as_mut_ptr();
            let rec_base = rec_s.as_ptr();
            let rec_len = rec_s.len();
            let nblocks = e.nblocks;
            let msk = _mm_set1_epi8(0x0f);
            let mut i = 0usize;
            let mut pool_scratch = [0u16; 256]; let mut lo_scratch = [0u8; 256];
            let trusted = self.v4_range_trusted(e, elem0, (ng_full * 32) as u64);
            let aligned = elem0 % 256 == 0 && len % 256 == 0;
            if aligned {
                let blocks = len / 256;
                let blk0 = elem0 >> 8;
                for bi in 0..blocks {
                    let blk = blk0 + bi as u64;
                    let (rp, rlen) = resolve_block_v4_span_raw(
                        &self.path, e, idxp, rec_base, rec_len, rec_bytes, nblocks, blk, bi == 0,
                    );
                    let ctx = prepare_v4_block_raw(self, e, q4, blk, rp, rlen, &mut pool_scratch, &mut lo_scratch, trusted);
                    if let Some(pb) = blk.checked_add(32) {
                        let qahead = qbase.saturating_add(
                            (bi * 8 + 256).saturating_mul(Q4_0_BLOCK_BYTES),
                        );
                        prefetch_klsb_v4_avx2(
                            idxp, e.idx_width, rec_base, rec_len, rec_bytes, nblocks, pb,
                            q4p, q4.len(), qahead,
                        );
                    }
                    let mut rank = 0usize;
                    let mut lo_off = 0usize;
                    let mut qb = q4p.add(qbase + bi * 8 * Q4_0_BLOCK_BYTES);
                    let xoff = bi * 256;
                    for gi in 0..8usize {
                        let loc = gi * 32;
                        let d4 = u16::from_le_bytes([*qb, *qb.add(1)]);
                        let lrow = _mm256_loadu_si256(lut_rows.add(d4 as usize) as *const __m256i);
                        let tlo = _mm256_castsi256_si128(lrow);
                        let thi = _mm256_extracti128_si256(lrow, 1);
                        let qbytes = _mm_loadu_si128(qb.add(2) as *const __m128i);
                        let idx0 = _mm_and_si128(qbytes, msk);
                        let idx1 = _mm_and_si128(_mm_srli_epi16(qbytes, 4), msk);
                        let bits0 = decode_half_v4_avx2(
                            &ctx, idx0, tlo, thi, loc, &mut lo_off, &mut rank,
                            lo_shuf, lut_shuf, onehot,
                        );
                        _mm256_storeu_si256(outp.add(xoff + gi * 32) as *mut __m256i, bits0);
                        let bits1 = decode_half_v4_avx2(
                            &ctx, idx1, tlo, thi, loc + 16, &mut lo_off, &mut rank,
                            lo_shuf, lut_shuf, onehot,
                        );
                        _mm256_storeu_si256(outp.add(xoff + gi * 32 + 16) as *mut __m256i, bits1);
                        qb = qb.add(Q4_0_BLOCK_BYTES);
                    }
                }
                i = blocks * 256;
            } else {
                let mut cur_blk = u64::MAX;
                let mut ctx: Option<V4BlockCtx> = None;
                let mut rank = 0usize;
                let mut lo_off = 0usize;
                while i < ng_full * 32 {
                    let elem = elem0 + i as u64;
                    let blk = elem >> 8;
                    let loc = (elem & 255) as usize;
                    if blk != cur_blk {
                        let neighbor_checked = cur_blk != u64::MAX && cur_blk + 1 == blk;
                        let (rp, rlen) = resolve_block_v4_span_raw(
                            &self.path, e, idxp, rec_base, rec_len, rec_bytes, nblocks, blk, !neighbor_checked,
                        );
                        let c = prepare_v4_block_raw(self, e, q4, blk, rp, rlen, &mut pool_scratch, &mut lo_scratch, trusted);
                        let (r, lo) = if loc == 0 { (0usize, 0usize) } else { v4_rank_lo_before(&c, loc) };
                        rank = r;
                        lo_off = lo;
                        ctx = Some(c);
                        cur_blk = blk;
                        if let Some(pb) = blk.checked_add(32) {
                            let qahead = qbase.saturating_add(
                                ((i / 32) + 256).saturating_mul(Q4_0_BLOCK_BYTES),
                            );
                            prefetch_klsb_v4_avx2(
                                idxp, e.idx_width, rec_base, rec_len, rec_bytes, nblocks, pb,
                                q4p, q4.len(), qahead,
                            );
                        }
                    }
                    let c = ctx.as_ref().unwrap();
                    let qb = q4p.add(qbase + (i / 32) * Q4_0_BLOCK_BYTES);
                    let d4 = u16::from_le_bytes([*qb, *qb.add(1)]);
                    let lrow = _mm256_loadu_si256(lut_rows.add(d4 as usize) as *const __m256i);
                    let tlo = _mm256_castsi256_si128(lrow);
                    let thi = _mm256_extracti128_si256(lrow, 1);
                    let qbytes = _mm_loadu_si128(qb.add(2) as *const __m128i);
                    let idx0 = _mm_and_si128(qbytes, msk);
                    let idx1 = _mm_and_si128(_mm_srli_epi16(qbytes, 4), msk);
                    let bits0 = decode_half_v4_avx2(
                        c, idx0, tlo, thi, loc, &mut lo_off, &mut rank, lo_shuf, lut_shuf, onehot,
                    );
                    _mm256_storeu_si256(outp.add(i) as *mut __m256i, bits0);
                    let bits1 = decode_half_v4_avx2(
                        c, idx1, tlo, thi, loc + 16, &mut lo_off, &mut rank, lo_shuf, lut_shuf, onehot,
                    );
                    _mm256_storeu_si256(outp.add(i + 16) as *mut __m256i, bits1);
                    i += 32;
                }
            }
            if i < len {
                self.reconstruct_bf16_cached_scalar_v4(e, q4, elem0 + i as u64, &mut out[i..]);
            }
        }
    }

    /// Exact KLSB dot of the row at flat element `elem0` with activation `x`: BF16-round `x`,
    /// dot directly over the sidecar via the fused AVX2/AVX-512 kernel when available (scalar
    /// reconstruction fallback otherwise), and apply `scale` once at the end.
    #[allow(clippy::too_many_arguments)]
    pub fn exact_dot_f32(
        &self,
        entry: &KlsbEntry,
        q4_tensor: &[u8],
        elem0: u64,
        cols: usize,
        x: &[f32],
        scale: f32,
    ) -> f32 {
        assert_eq!(x.len(), cols);
        let xr = bf16_round_vec(x);
        self.exact_dot_bf16(entry, q4_tensor, elem0, cols, &xr, scale)
    }

    /// Exact KLSB dot of the row at flat element `elem0` with an already BF16-rounded activation
    /// (`x_bf16`), applying `scale` once. Uses the fused sidecar kernel directly with no row buffer;
    /// falls back to exact reconstruction + reference-order dot on non-x86 or unsupported shapes;
    /// malformed sidecar index/framing panics with tensor/block/offset context.
    #[allow(clippy::too_many_arguments)]
    pub fn exact_dot_bf16(
        &self,
        entry: &KlsbEntry,
        q4_tensor: &[u8],
        elem0: u64,
        cols: usize,
        x_bf16: &[f32],
        scale: f32,
    ) -> f32 {
        assert_eq!(x_bf16.len(), cols);
        assert!(cols % 32 == 0, "KLSB row length must be a multiple of 32");
        #[cfg(target_arch = "x86_64")]
        {
            if cols == 0 {
                return 0.0f32 * scale;
            }
            if has_klsb_avx512() {
                if let Some(dot) = unsafe {
                    self.exact_dot_row_sidecar_avx512(entry, q4_tensor, elem0, cols, x_bf16)
                } {
                    return dot * scale;
                }
            }
            if has_klsb_avx2() {
                if let Some(dot) = unsafe {
                    self.exact_dot_row_sidecar_avx2(entry, q4_tensor, elem0, cols, x_bf16)
                } {
                    return dot * scale;
                }
            }
        }
        KLSB_ROW_SCRATCH.with(|cell| {
            let mut row = cell.borrow_mut();
            row.resize(cols, 0.0);
            self.reconstruct_f32_cached(entry, q4_tensor, elem0, &mut row);
            exact_dot_row(&row, x_bf16) * scale
        })
    }

    /// Shared validation for the fused sidecar kernels: returns
    /// `(idxp, rec_s, qbase, ng, rec_bytes_eff)` after bounds checks. `idxp` is the raw index
    /// pointer the kernels index by absolute block; arena-pinned entries return an offset pointer
    /// into the RAM arena so that indexing is unchanged (see `PinArena::lookup`).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,popcnt")]
    #[inline]
    unsafe fn fused_row_args_common(
        &self,
        e: &KlsbEntry,
        q4: &[u8],
        elem0: u64,
        cols: usize,
        allow_arena: bool,
    ) -> Option<(*const u8, &[u8], *const u8, usize, usize, u64)> {
        if cols == 0 || cols % 32 != 0 || elem0 % 32 != 0 {
            return None;
        }
        let end = elem0.checked_add(cols as u64).unwrap_or_else(|| {
            panic!(
                "KLSB sidecar {}: tensor {}: row element range overflows (elem0 {elem0}, cols {cols})",
                self.path.display(), e.name
            )
        });
        if end > e.n_elems {
            panic!(
                "KLSB sidecar {}: tensor {}: row range {elem0}..{end} exceeds n_elems {}",
                self.path.display(), e.name, e.n_elems
            );
        }
        let ng = cols / 32;
        let qbase_abs = (elem0 / 32).checked_mul(Q4_0_BLOCK_BYTES as u64).unwrap_or_else(|| {
            panic!(
                "KLSB sidecar {}: tensor {}: Q4_0 byte offset overflows for element {elem0}",
                self.path.display(), e.name
            )
        });
        let blk_row = elem0 >> 8;
        let arena_hit = if allow_arena && is_v4_family(e.version) {
            pin_arena().and_then(|a| a.lookup(e.entry_index, blk_row))
        } else {
            None
        };
        let (idxp, rec_s, q4p, qbase, rec_bytes_eff, q4_avail): (*const u8, &[u8], *const u8, u64, u64, usize) =
            if let Some(hit) = arena_hit {
                let qbase = ((elem0 - hit.blk_start * 256) / 32)
                    .checked_mul(Q4_0_BLOCK_BYTES as u64)
                    .unwrap_or_else(|| {
                        panic!(
                            "KLSB sidecar {}: tensor {}: Q4_0 byte offset overflows for element {elem0}",
                            self.path.display(), e.name
                        )
                    });
                (hit.idxp, hit.rec_s, hit.q4p, qbase, hit.rec_bytes, hit.q4_len)
            } else {
            let (idx_s, rec_s) = self.entry_slices_strict(e);
            let idx_need = usize::try_from(e.nblocks.checked_mul(e.idx_width as u64).unwrap_or_else(|| {
                panic!(
                    "KLSB sidecar {}: tensor {}: index size overflows at block count {}",
                    self.path.display(), e.name, e.nblocks
                )
            })).unwrap_or_else(|_| {
                panic!(
                    "KLSB sidecar {}: tensor {}: index size {} bytes overflows usize",
                    self.path.display(), e.name, e.nblocks
                )
            });
            if idx_s.len() < idx_need {
                panic!(
                    "KLSB sidecar {}: tensor {}: index slice is {} bytes but {} bytes are required",
                    self.path.display(), e.name, idx_s.len(), idx_need
                );
            }
            (idx_s.as_ptr(), rec_s, q4.as_ptr(), qbase_abs, e.rec_bytes, q4.len())
        };
        let qend = (ng as u64)
            .checked_mul(Q4_0_BLOCK_BYTES as u64)
            .and_then(|n| qbase.checked_add(n))
            .unwrap_or_else(|| {
                panic!(
                    "KLSB sidecar {}: tensor {}: Q4_0 byte range overflows for element {elem0} (cols {cols})",
                    self.path.display(), e.name
                )
            });
        if qend > q4_avail as u64 {
            panic!(
                "KLSB sidecar {}: tensor {}: Q4_0 data too short for element {elem0}..{end} (need {qend} bytes, have {})",
                self.path.display(), e.name, q4_avail
            );
        }
        Some((idxp, rec_s, q4p, qbase as usize, ng, rec_bytes_eff))
    }

    /// Shared validation for the fused sidecar kernels: returns
    /// `(idx_s, rec_s, qbase, ng)` after bounds checks.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,popcnt")]
    #[inline]
    unsafe fn fused_row_args(
        &self,
        e: &KlsbEntry,
        q4: &[u8],
        elem0: u64,
        cols: usize,
        x: &[f32],
        allow_arena: bool,
    ) -> Option<(*const u8, &[u8], *const u8, usize, usize, u64)> {
        if x.len() != cols {
            return None;
        }
        unsafe { self.fused_row_args_common(e, q4, elem0, cols, allow_arena) }
    }

    /// Fused decode-and-dot over a sidecar-backed row; returns `None` only for unsupported shapes
    /// (unaligned element start / non-multiple-of-32 cols) to trigger scalar reconstruction.
    /// Malformed sidecar index/framing panics with tensor/block/offset context.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,popcnt")]
    unsafe fn exact_dot_row_sidecar_avx2(
        &self,
        e: &KlsbEntry,
        q4: &[u8],
        elem0: u64,
        cols: usize,
        x: &[f32],
    ) -> Option<f32> {
        unsafe {
            if cols == 0 {
                if x.is_empty() {
                    return Some(0.0);
                }
                return None;
            }
            if self.version == VERSION_V4 || self.version == VERSION_V6 {
                return self.exact_dot_row_sidecar_v4_avx2(e, q4, elem0, cols, x);
            }
            let (idxp, rec_s, q4p, qbase, ng, _rec_bytes_eff) = self.fused_row_args(e, q4, elem0, cols, x, false)?;
            let lut = anchor_lut();
            let lut_rows = lut.rows.as_ptr();
            let lut_shuf = lut.shuf.as_ptr();
            let onehot = lut.onehot.as_ptr();
            let xp = x.as_ptr();
            let rec_base = rec_s.as_ptr();
            let rec_len = rec_s.len();
            let rec_bytes = e.rec_bytes;
            let nblocks = e.nblocks;
            let msk = _mm_set1_epi8(0x0f);
            let mut c1 = _mm256_setzero_ps();
            let mut c2 = _mm256_setzero_ps();
            let mut c3 = _mm256_setzero_ps();
            let mut c4 = _mm256_setzero_ps();
            if elem0 % 256 == 0 && cols % 256 == 0 {
                let blocks = cols / 256;
                let blk0 = elem0 >> 8;
                for bi in 0..blocks {
                    let blk = blk0 + bi as u64;
                    let (rp, room) = self.resolve_block_avx2_cached(
                        e, idxp, rec_base, rec_len, rec_bytes, nblocks, blk, bi == 0,
                    );
                    if let Some(pb) = blk.checked_add(32) {
                        let qahead = qbase.saturating_add(
                            (bi * 8 + 256).saturating_mul(Q4_0_BLOCK_BYTES),
                        );
                        prefetch_klsb_avx2(
                            idxp, rec_base, rec_len, rec_bytes, nblocks, pb,
                            q4p, q4.len(), qahead,
                        );
                    }
                    let mut rank = 0usize;
                    let qb0 = q4p.add(qbase + bi * 8 * Q4_0_BLOCK_BYTES);
                    let mut qb = qb0;
                    let xg = xp.add(bi * 256);
                    let plain = block_dot_plain_ok_avx2(qb0, rp.add(REC_FIXED), room, xg);
                    for gi in 0..8usize {
                        let loc = gi * 32;
                        let d4 = u16::from_le_bytes([*qb, *qb.add(1)]);
                        let lrow = _mm256_loadu_si256(lut_rows.add(d4 as usize) as *const __m256i);
                        let tlo = _mm256_castsi256_si128(lrow);
                        let thi = _mm256_extracti128_si256(lrow, 1);
                        let qbytes = _mm_loadu_si128(qb.add(2) as *const __m128i);
                        let idx0 = _mm_and_si128(qbytes, msk);
                        let idx1 = _mm_and_si128(_mm_srli_epi16(qbytes, 4), msk);
                        let x0 = xg.add(gi * 32);
                        let bits0 = decode_half_avx2(
                            rp, idx0, tlo, thi, loc, &mut rank, room, lut_shuf, onehot,
                        );
                        let bits1 = decode_half_avx2(
                            rp, idx1, tlo, thi, loc + 16, &mut rank, room, lut_shuf, onehot,
                        );
                        let safe = if plain { false } else {
                            let zero_scale = (d4 & 0x7fff) == 0;
                            let has_escape = core::ptr::read_unaligned(
                                rp.add(gi * 4) as *const u32,
                            ) != 0;
                            zero_scale || (has_escape && group_needs_safe_avx2(bits0, bits1))
                        };
                        let (w0, w1) = widen_bits16(bits0);
                        if safe {
                            c1 = accum8_safe_avx2(c1, w0, _mm256_loadu_ps(x0));
                            c2 = accum8_safe_avx2(c2, w1, _mm256_loadu_ps(x0.add(8)));
                        } else {
                            c1 = _mm256_add_ps(c1, _mm256_mul_ps(w0, _mm256_loadu_ps(x0)));
                            c2 = _mm256_add_ps(c2, _mm256_mul_ps(w1, _mm256_loadu_ps(x0.add(8))));
                        }
                        let (w2, w3) = widen_bits16(bits1);
                        if safe {
                            c3 = accum8_safe_avx2(c3, w2, _mm256_loadu_ps(x0.add(16)));
                            c4 = accum8_safe_avx2(c4, w3, _mm256_loadu_ps(x0.add(24)));
                        } else {
                            c3 = _mm256_add_ps(c3, _mm256_mul_ps(w2, _mm256_loadu_ps(x0.add(16))));
                            c4 = _mm256_add_ps(c4, _mm256_mul_ps(w3, _mm256_loadu_ps(x0.add(24))));
                        }
                        qb = qb.add(Q4_0_BLOCK_BYTES);
                    }
                }
            } else {
                let mut cur_blk = u64::MAX;
                let mut rec_p: *const u8 = core::ptr::null();
                let mut pool_room = 0usize;
                let mut rank = 0usize;
                let mut g = 0usize;
                while g < ng {
                    let elem = elem0 + (g as u64) * 32;
                    let blk = elem >> 8;
                    let loc = (elem & 255) as usize;
                    if blk != cur_blk {
                        let neighbor_checked = cur_blk != u64::MAX && cur_blk + 1 == blk;
                        let (rp, room) = self.resolve_block_avx2_cached(
                            e, idxp, rec_base, rec_len, rec_bytes, nblocks, blk, !neighbor_checked,
                        );
                        rec_p = rp;
                        pool_room = room;
                        cur_blk = blk;
                        rank = if loc == 0 { 0 } else { rank_before_avx2(rp, loc) };
                        if let Some(pb) = blk.checked_add(32) {
                            let qahead = qbase.saturating_add(
                                (g + 256).saturating_mul(Q4_0_BLOCK_BYTES),
                            );
                            prefetch_klsb_avx2(
                                idxp, rec_base, rec_len, rec_bytes, nblocks, pb,
                                q4p, q4.len(), qahead,
                            );
                        }
                    }
                    let qb = q4p.add(qbase + g * Q4_0_BLOCK_BYTES);
                    let d4 = u16::from_le_bytes([*qb, *qb.add(1)]);
                    let lrow = _mm256_loadu_si256(lut_rows.add(d4 as usize) as *const __m256i);
                    let tlo = _mm256_castsi256_si128(lrow);
                    let thi = _mm256_extracti128_si256(lrow, 1);
                    let qbytes = _mm_loadu_si128(qb.add(2) as *const __m128i);
                    let idx0 = _mm_and_si128(qbytes, msk);
                    let idx1 = _mm_and_si128(_mm_srli_epi16(qbytes, 4), msk);
                    let x0 = xp.add(g * 32);
                    let bits0 = decode_half_avx2(
                        rec_p, idx0, tlo, thi, loc, &mut rank, pool_room, lut_shuf, onehot,
                    );
                    let bits1 = decode_half_avx2(
                        rec_p, idx1, tlo, thi, loc + 16, &mut rank, pool_room, lut_shuf, onehot,
                    );
                    let zero_scale = (d4 & 0x7fff) == 0;
                    let has_escape = core::ptr::read_unaligned(
                        rec_p.add((loc >> 5) * 4) as *const u32,
                    ) != 0;
                    let safe = zero_scale
                        || (has_escape && group_needs_safe_avx2(bits0, bits1));
                    let (w0, w1) = widen_bits16(bits0);
                    if safe {
                        c1 = accum8_safe_avx2(c1, w0, _mm256_loadu_ps(x0));
                        c2 = accum8_safe_avx2(c2, w1, _mm256_loadu_ps(x0.add(8)));
                    } else {
                        c1 = _mm256_add_ps(c1, _mm256_mul_ps(w0, _mm256_loadu_ps(x0)));
                        c2 = _mm256_add_ps(c2, _mm256_mul_ps(w1, _mm256_loadu_ps(x0.add(8))));
                    }
                    let (w2, w3) = widen_bits16(bits1);
                    if safe {
                        c3 = accum8_safe_avx2(c3, w2, _mm256_loadu_ps(x0.add(16)));
                        c4 = accum8_safe_avx2(c4, w3, _mm256_loadu_ps(x0.add(24)));
                    } else {
                        c3 = _mm256_add_ps(c3, _mm256_mul_ps(w2, _mm256_loadu_ps(x0.add(16))));
                        c4 = _mm256_add_ps(c4, _mm256_mul_ps(w3, _mm256_loadu_ps(x0.add(24))));
                    }
                    g += 1;
                }
            }
            let mut acc = [0f32; 32];
            _mm256_storeu_ps(acc.as_mut_ptr(), c1);
            _mm256_storeu_ps(acc.as_mut_ptr().add(8), c2);
            _mm256_storeu_ps(acc.as_mut_ptr().add(16), c3);
            _mm256_storeu_ps(acc.as_mut_ptr().add(24), c4);
            Some(exact_tree(&acc))
        }
    }

    /// Fused decode-and-dot for v4 q==0-aware records (AVX2). Uses the same 32-lane
    /// accumulator order and safe-accumulation rules as the v2 kernels.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,popcnt")]
    unsafe fn exact_dot_row_sidecar_v4_avx2(
        &self,
        e: &KlsbEntry,
        q4: &[u8],
        elem0: u64,
        cols: usize,
        x: &[f32],
    ) -> Option<f32> {
        unsafe {
            if cols == 0 {
                if x.is_empty() {
                    return Some(0.0);
                }
                return None;
            }
            let (idxp, rec_s, q4p, qbase, ng, rec_bytes) = self.fused_row_args(e, q4, elem0, cols, x, true)?;
            let lut = anchor_lut();
            let lut_rows = lut.rows.as_ptr();
            let lut_shuf = lut.shuf.as_ptr();
            let lo_shuf = lut.lo_idx.as_ptr();
            let onehot = lut.onehot.as_ptr();
            let xp = x.as_ptr();
            let rec_base = rec_s.as_ptr();
            let rec_len = rec_s.len();
            let nblocks = e.nblocks;
            let msk = _mm_set1_epi8(0x0f);
            let mut c1 = _mm256_setzero_ps();
            let mut c2 = _mm256_setzero_ps();
            let mut c3 = _mm256_setzero_ps();
            let mut c4 = _mm256_setzero_ps();
            let mut pool_scratch = [0u16; 256]; let mut lo_scratch = [0u8; 256];
            let trusted = self.v4_range_trusted(e, elem0, cols as u64);
            if elem0 % 256 == 0 && cols % 256 == 0 {
                let blocks = cols / 256;
                let blk0 = elem0 >> 8;
                for bi in 0..blocks {
                    let blk = blk0 + bi as u64;
                    let (rp, rlen) = resolve_block_v4_span_raw(
                        &self.path, e, idxp, rec_base, rec_len, rec_bytes, nblocks, blk, bi == 0,
                    );
                    let ctx = prepare_v4_block_raw(self, e, q4, blk, rp, rlen, &mut pool_scratch, &mut lo_scratch, trusted);
                    if let Some(pb) = blk.checked_add(32) {
                        let qahead = qbase.saturating_add(
                            (bi * 8 + 256).saturating_mul(Q4_0_BLOCK_BYTES),
                        );
                        prefetch_klsb_v4_avx2(
                            idxp, e.idx_width, rec_base, rec_len, rec_bytes, nblocks, pb,
                            q4p, q4.len(), qahead,
                        );
                    }
                    let mut rank = 0usize;
                    let mut lo_off = 0usize;
                    let qb0 = q4p.add(qbase + bi * 8 * Q4_0_BLOCK_BYTES);
                    let mut qb = qb0;
                    let xg = xp.add(bi * 256);
                    let plain = block_dot_plain_ok_avx2(qb0, ctx.pool_ptr, ctx.pool_len, xg);
                    for gi in 0..8usize {
                        let loc = gi * 32;
                        let d4 = u16::from_le_bytes([*qb, *qb.add(1)]);
                        let lrow = _mm256_loadu_si256(lut_rows.add(d4 as usize) as *const __m256i);
                        let tlo = _mm256_castsi256_si128(lrow);
                        let thi = _mm256_extracti128_si256(lrow, 1);
                        let qbytes = _mm_loadu_si128(qb.add(2) as *const __m128i);
                        let idx0 = _mm_and_si128(qbytes, msk);
                        let idx1 = _mm_and_si128(_mm_srli_epi16(qbytes, 4), msk);
                        let x0 = xg.add(gi * 32);
                        let bits0 = decode_half_v4_avx2(
                            &ctx, idx0, tlo, thi, loc, &mut lo_off, &mut rank,
                            lo_shuf, lut_shuf, onehot,
                        );
                        let bits1 = decode_half_v4_avx2(
                            &ctx, idx1, tlo, thi, loc + 16, &mut lo_off, &mut rank,
                            lo_shuf, lut_shuf, onehot,
                        );
                        let safe = if plain { false } else {
                            let zero_scale = (d4 & 0x7fff) == 0;
                            let has_escape = ctx.has_escape_range(gi * 4, 4);
                            zero_scale || (has_escape && group_needs_safe_avx2(bits0, bits1))
                        };
                        let (w0, w1) = widen_bits16(bits0);
                        if safe {
                            c1 = accum8_safe_avx2(c1, w0, _mm256_loadu_ps(x0));
                            c2 = accum8_safe_avx2(c2, w1, _mm256_loadu_ps(x0.add(8)));
                        } else {
                            c1 = _mm256_add_ps(c1, _mm256_mul_ps(w0, _mm256_loadu_ps(x0)));
                            c2 = _mm256_add_ps(c2, _mm256_mul_ps(w1, _mm256_loadu_ps(x0.add(8))));
                        }
                        let (w2, w3) = widen_bits16(bits1);
                        if safe {
                            c3 = accum8_safe_avx2(c3, w2, _mm256_loadu_ps(x0.add(16)));
                            c4 = accum8_safe_avx2(c4, w3, _mm256_loadu_ps(x0.add(24)));
                        } else {
                            c3 = _mm256_add_ps(c3, _mm256_mul_ps(w2, _mm256_loadu_ps(x0.add(16))));
                            c4 = _mm256_add_ps(c4, _mm256_mul_ps(w3, _mm256_loadu_ps(x0.add(24))));
                        }
                        qb = qb.add(Q4_0_BLOCK_BYTES);
                    }
                }
            } else {
                let mut cur_blk = u64::MAX;
                let mut ctx: Option<V4BlockCtx> = None;
                let mut rank = 0usize;
                let mut lo_off = 0usize;
                let mut g = 0usize;
                while g < ng {
                    let elem = elem0 + (g as u64) * 32;
                    let blk = elem >> 8;
                    let loc = (elem & 255) as usize;
                    if blk != cur_blk {
                        let neighbor_checked = cur_blk != u64::MAX && cur_blk + 1 == blk;
                        let (rp, rlen) = resolve_block_v4_span_raw(
                            &self.path, e, idxp, rec_base, rec_len, rec_bytes, nblocks, blk, !neighbor_checked,
                        );
                        let c = prepare_v4_block_raw(self, e, q4, blk, rp, rlen, &mut pool_scratch, &mut lo_scratch, trusted);
                        let (r, lo) = if loc == 0 { (0usize, 0usize) } else { v4_rank_lo_before(&c, loc) };
                        rank = r;
                        lo_off = lo;
                        ctx = Some(c);
                        cur_blk = blk;
                        if let Some(pb) = blk.checked_add(32) {
                            let qahead = qbase.saturating_add(
                                (g + 256).saturating_mul(Q4_0_BLOCK_BYTES),
                            );
                            prefetch_klsb_v4_avx2(
                                idxp, e.idx_width, rec_base, rec_len, rec_bytes, nblocks, pb,
                                q4p, q4.len(), qahead,
                            );
                        }
                    }
                    let c = ctx.as_ref().unwrap();
                    let qb = q4p.add(qbase + g * Q4_0_BLOCK_BYTES);
                    let d4 = u16::from_le_bytes([*qb, *qb.add(1)]);
                    let lrow = _mm256_loadu_si256(lut_rows.add(d4 as usize) as *const __m256i);
                    let tlo = _mm256_castsi256_si128(lrow);
                    let thi = _mm256_extracti128_si256(lrow, 1);
                    let qbytes = _mm_loadu_si128(qb.add(2) as *const __m128i);
                    let idx0 = _mm_and_si128(qbytes, msk);
                    let idx1 = _mm_and_si128(_mm_srli_epi16(qbytes, 4), msk);
                    let x0 = xp.add(g * 32);
                    let bits0 = decode_half_v4_avx2(
                        c, idx0, tlo, thi, loc, &mut lo_off, &mut rank, lo_shuf, lut_shuf, onehot,
                    );
                    let bits1 = decode_half_v4_avx2(
                        c, idx1, tlo, thi, loc + 16, &mut lo_off, &mut rank, lo_shuf, lut_shuf, onehot,
                    );
                    let zero_scale = (d4 & 0x7fff) == 0;
                    let has_escape = c.has_escape_range(loc >> 3, 4);
                    let safe = zero_scale
                        || (has_escape && group_needs_safe_avx2(bits0, bits1));
                    let (w0, w1) = widen_bits16(bits0);
                    if safe {
                        c1 = accum8_safe_avx2(c1, w0, _mm256_loadu_ps(x0));
                        c2 = accum8_safe_avx2(c2, w1, _mm256_loadu_ps(x0.add(8)));
                    } else {
                        c1 = _mm256_add_ps(c1, _mm256_mul_ps(w0, _mm256_loadu_ps(x0)));
                        c2 = _mm256_add_ps(c2, _mm256_mul_ps(w1, _mm256_loadu_ps(x0.add(8))));
                    }
                    let (w2, w3) = widen_bits16(bits1);
                    if safe {
                        c3 = accum8_safe_avx2(c3, w2, _mm256_loadu_ps(x0.add(16)));
                        c4 = accum8_safe_avx2(c4, w3, _mm256_loadu_ps(x0.add(24)));
                    } else {
                        c3 = _mm256_add_ps(c3, _mm256_mul_ps(w2, _mm256_loadu_ps(x0.add(16))));
                        c4 = _mm256_add_ps(c4, _mm256_mul_ps(w3, _mm256_loadu_ps(x0.add(24))));
                    }
                    g += 1;
                }
            }
            let mut acc = [0f32; 32];
            _mm256_storeu_ps(acc.as_mut_ptr(), c1);
            _mm256_storeu_ps(acc.as_mut_ptr().add(8), c2);
            _mm256_storeu_ps(acc.as_mut_ptr().add(16), c3);
            _mm256_storeu_ps(acc.as_mut_ptr().add(24), c4);
            Some(exact_tree(&acc))
        }
    }

    /// Fused v4 decode-and-dot over 256-aligned rows using 16-lane AVX-512 accumulators; the
    /// per-lane accumulation order and the plain/safe precondition split match the AVX2 v4 kernel.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,popcnt,avx512f,avx512bw,avx512vl")]
    unsafe fn exact_dot_row_sidecar_v4_avx512(
        &self,
        e: &KlsbEntry,
        q4: &[u8],
        elem0: u64,
        cols: usize,
        x: &[f32],
    ) -> Option<f32> {
        unsafe {
            if cols == 0 || elem0 % 256 != 0 || cols % 256 != 0 {
                return None;
            }
            let (idxp, rec_s, q4p, qbase, _ng, _rec_bytes_eff) = self.fused_row_args(e, q4, elem0, cols, x, false)?;
            let lut = anchor_lut();
            let lut_rows = lut.rows.as_ptr();
            let lut_shuf = lut.shuf.as_ptr();
            let lo_shuf = lut.lo_idx.as_ptr();
            let onehot = lut.onehot.as_ptr();
            let xp = x.as_ptr();
            let rec_base = rec_s.as_ptr();
            let rec_len = rec_s.len();
            let rec_bytes = e.rec_bytes;
            let nblocks = e.nblocks;
            let msk = _mm_set1_epi8(0x0f);
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut pool_scratch = [0u16; 256]; let mut lo_scratch = [0u8; 256];
            let trusted = self.v4_range_trusted(e, elem0, cols as u64);
            let blocks = cols / 256;
            let blk0 = elem0 >> 8;
            for bi in 0..blocks {
                let blk = blk0 + bi as u64;
                let (rp, rlen) = resolve_block_v4_span_raw(
                    &self.path, e, idxp, rec_base, rec_len, rec_bytes, nblocks, blk, bi == 0,
                );
                let ctx = prepare_v4_block_raw(self, e, q4, blk, rp, rlen, &mut pool_scratch, &mut lo_scratch, trusted);
                if let Some(pb) = blk.checked_add(32) {
                    let qahead = qbase.saturating_add(
                        (bi * 8 + 256).saturating_mul(Q4_0_BLOCK_BYTES),
                    );
                    prefetch_klsb_v4_avx2(
                        idxp, e.idx_width, rec_base, rec_len, rec_bytes, nblocks, pb,
                        q4p, q4.len(), qahead,
                    );
                }
                let mut rank = 0usize;
                let mut lo_off = 0usize;
                let qb0 = q4p.add(qbase + bi * 8 * Q4_0_BLOCK_BYTES);
                let mut qb = qb0;
                let xg = xp.add(bi * 256);
                let plain = block_dot_plain_ok_avx2(qb0, ctx.pool_ptr, ctx.pool_len, xg);
                for gi in 0..8usize {
                    let loc = gi * 32;
                    let d4 = u16::from_le_bytes([*qb, *qb.add(1)]);
                    let lrow = _mm256_loadu_si256(lut_rows.add(d4 as usize) as *const __m256i);
                    let tlo = _mm256_castsi256_si128(lrow);
                    let thi = _mm256_extracti128_si256(lrow, 1);
                    let qbytes = _mm_loadu_si128(qb.add(2) as *const __m128i);
                    let idx0 = _mm_and_si128(qbytes, msk);
                    let idx1 = _mm_and_si128(_mm_srli_epi16(qbytes, 4), msk);
                    let x0 = xg.add(gi * 32);
                    let bits0 = decode_half_v4_avx2(
                        &ctx, idx0, tlo, thi, loc, &mut lo_off, &mut rank,
                        lo_shuf, lut_shuf, onehot,
                    );
                    let bits1 = decode_half_v4_avx2(
                        &ctx, idx1, tlo, thi, loc + 16, &mut lo_off, &mut rank,
                        lo_shuf, lut_shuf, onehot,
                    );
                    let safe = if plain { false } else {
                        let zero_scale = (d4 & 0x7fff) == 0;
                        let has_escape = ctx.has_escape_range(gi * 4, 4);
                        zero_scale || (has_escape && group_needs_safe_avx2(bits0, bits1))
                    };
                    if safe {
                        a0 = accum16_safe_avx512(a0, bits0, x0);
                        a1 = accum16_safe_avx512(a1, bits1, x0.add(16));
                    } else {
                        let w0 = _mm512_castsi512_ps(_mm512_slli_epi32(
                            _mm512_cvtepu16_epi32(bits0), 16,
                        ));
                        a0 = _mm512_add_ps(a0, _mm512_mul_ps(w0, _mm512_loadu_ps(x0)));
                        let w1 = _mm512_castsi512_ps(_mm512_slli_epi32(
                            _mm512_cvtepu16_epi32(bits1), 16,
                        ));
                        a1 = _mm512_add_ps(a1, _mm512_mul_ps(w1, _mm512_loadu_ps(x0.add(16))));
                    }
                    qb = qb.add(Q4_0_BLOCK_BYTES);
                }
            }
            let mut acc = [0f32; 32];
            _mm512_storeu_ps(acc.as_mut_ptr(), a0);
            _mm512_storeu_ps(acc.as_mut_ptr().add(16), a1);
            Some(exact_tree(&acc))
        }
    }

    /// AVX-512 variant: same reconstruction and per-lane accumulation order, widened to 16 lanes.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,popcnt,avx512f,avx512bw,avx512vl")]
    unsafe fn exact_dot_row_sidecar_avx512(
        &self,
        e: &KlsbEntry,
        q4: &[u8],
        elem0: u64,
        cols: usize,
        x: &[f32],
    ) -> Option<f32> {
        unsafe {
            if cols == 0 {
                if x.is_empty() {
                    return Some(0.0);
                }
                return None;
            }
            if self.version == VERSION_V4 || self.version == VERSION_V6 {
                if elem0 % 256 == 0 && cols % 256 == 0 {
                    if let Some(dot) = self.exact_dot_row_sidecar_v4_avx512(e, q4, elem0, cols, x) {
                        return Some(dot);
                    }
                }
                return self.exact_dot_row_sidecar_v4_avx2(e, q4, elem0, cols, x);
            }
            let (idxp, rec_s, q4p, qbase, ng, _rec_bytes_eff) = self.fused_row_args(e, q4, elem0, cols, x, false)?;
            let lut = anchor_lut();
            let lut_rows = lut.rows.as_ptr();
            let lut_shuf = lut.shuf.as_ptr();
            let onehot = lut.onehot.as_ptr();
            let xp = x.as_ptr();
            let rec_base = rec_s.as_ptr();
            let rec_len = rec_s.len();
            let rec_bytes = e.rec_bytes;
            let nblocks = e.nblocks;
            let msk = _mm_set1_epi8(0x0f);
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            if elem0 % 256 == 0 && cols % 256 == 0 {
                let blocks = cols / 256;
                let blk0 = elem0 >> 8;
                for bi in 0..blocks {
                    let blk = blk0 + bi as u64;
                    let (rp, room) = self.resolve_block_avx2_cached(
                        e, idxp, rec_base, rec_len, rec_bytes, nblocks, blk, bi == 0,
                    );
                    if let Some(pb) = blk.checked_add(32) {
                        let qahead = qbase.saturating_add(
                            (bi * 8 + 256).saturating_mul(Q4_0_BLOCK_BYTES),
                        );
                        prefetch_klsb_avx2(
                            idxp, rec_base, rec_len, rec_bytes, nblocks, pb,
                            q4p, q4.len(), qahead,
                        );
                    }
                    let mut rank = 0usize;
                    let qb0 = q4p.add(qbase + bi * 8 * Q4_0_BLOCK_BYTES);
                    let mut qb = qb0;
                    let xg = xp.add(bi * 256);
                    let plain = block_dot_plain_ok_avx2(qb0, rp.add(REC_FIXED), room, xg);
                    for gi in 0..8usize {
                        let loc = gi * 32;
                        let d4 = u16::from_le_bytes([*qb, *qb.add(1)]);
                        let lrow = _mm256_loadu_si256(lut_rows.add(d4 as usize) as *const __m256i);
                        let tlo = _mm256_castsi256_si128(lrow);
                        let thi = _mm256_extracti128_si256(lrow, 1);
                        let qbytes = _mm_loadu_si128(qb.add(2) as *const __m128i);
                        let idx0 = _mm_and_si128(qbytes, msk);
                        let idx1 = _mm_and_si128(_mm_srli_epi16(qbytes, 4), msk);
                        let x0 = xg.add(gi * 32);
                        let bits0 = decode_half_avx2(
                            rp, idx0, tlo, thi, loc, &mut rank, room, lut_shuf, onehot,
                        );
                        let bits1 = decode_half_avx2(
                            rp, idx1, tlo, thi, loc + 16, &mut rank, room, lut_shuf, onehot,
                        );
                        let safe = if plain { false } else {
                            let zero_scale = (d4 & 0x7fff) == 0;
                            let has_escape = core::ptr::read_unaligned(
                                rp.add(gi * 4) as *const u32,
                            ) != 0;
                            zero_scale || (has_escape && group_needs_safe_avx2(bits0, bits1))
                        };
                        if safe {
                            a0 = accum16_safe_avx512(a0, bits0, x0);
                        } else {
                            let w0 = _mm512_castsi512_ps(_mm512_slli_epi32(
                                _mm512_cvtepu16_epi32(bits0), 16,
                            ));
                            a0 = _mm512_add_ps(a0, _mm512_mul_ps(w0, _mm512_loadu_ps(x0)));
                        }
                        if safe {
                            a1 = accum16_safe_avx512(a1, bits1, x0.add(16));
                        } else {
                            let w1 = _mm512_castsi512_ps(_mm512_slli_epi32(
                                _mm512_cvtepu16_epi32(bits1), 16,
                            ));
                            a1 = _mm512_add_ps(a1, _mm512_mul_ps(w1, _mm512_loadu_ps(x0.add(16))));
                        }
                        qb = qb.add(Q4_0_BLOCK_BYTES);
                    }
                }
            } else {
                let mut cur_blk = u64::MAX;
                let mut rec_p: *const u8 = core::ptr::null();
                let mut pool_room = 0usize;
                let mut rank = 0usize;
                let mut g = 0usize;
                while g < ng {
                    let elem = elem0 + (g as u64) * 32;
                    let blk = elem >> 8;
                    let loc = (elem & 255) as usize;
                    if blk != cur_blk {
                        let neighbor_checked = cur_blk != u64::MAX && cur_blk + 1 == blk;
                        let (rp, room) = self.resolve_block_avx2_cached(
                            e, idxp, rec_base, rec_len, rec_bytes, nblocks, blk, !neighbor_checked,
                        );
                        rec_p = rp;
                        pool_room = room;
                        cur_blk = blk;
                        rank = if loc == 0 { 0 } else { rank_before_avx2(rp, loc) };
                        if let Some(pb) = blk.checked_add(32) {
                            let qahead = qbase.saturating_add(
                                (g + 256).saturating_mul(Q4_0_BLOCK_BYTES),
                            );
                            prefetch_klsb_avx2(
                                idxp, rec_base, rec_len, rec_bytes, nblocks, pb,
                                q4p, q4.len(), qahead,
                            );
                        }
                    }
                    let qb = q4p.add(qbase + g * Q4_0_BLOCK_BYTES);
                    let d4 = u16::from_le_bytes([*qb, *qb.add(1)]);
                    let lrow = _mm256_loadu_si256(lut_rows.add(d4 as usize) as *const __m256i);
                    let tlo = _mm256_castsi256_si128(lrow);
                    let thi = _mm256_extracti128_si256(lrow, 1);
                    let qbytes = _mm_loadu_si128(qb.add(2) as *const __m128i);
                    let idx0 = _mm_and_si128(qbytes, msk);
                    let idx1 = _mm_and_si128(_mm_srli_epi16(qbytes, 4), msk);
                    let x0 = xp.add(g * 32);
                    let bits0 = decode_half_avx2(
                        rec_p, idx0, tlo, thi, loc, &mut rank, pool_room, lut_shuf, onehot,
                    );
                    let bits1 = decode_half_avx2(
                        rec_p, idx1, tlo, thi, loc + 16, &mut rank, pool_room, lut_shuf, onehot,
                    );
                    let zero_scale = (d4 & 0x7fff) == 0;
                    let has_escape = core::ptr::read_unaligned(
                        rec_p.add((loc >> 5) * 4) as *const u32,
                    ) != 0;
                    let safe = zero_scale
                        || (has_escape && group_needs_safe_avx2(bits0, bits1));
                    if safe {
                        a0 = accum16_safe_avx512(a0, bits0, x0);
                    } else {
                        let w0 = _mm512_castsi512_ps(_mm512_slli_epi32(
                            _mm512_cvtepu16_epi32(bits0), 16,
                        ));
                        a0 = _mm512_add_ps(a0, _mm512_mul_ps(w0, _mm512_loadu_ps(x0)));
                    }
                    if safe {
                        a1 = accum16_safe_avx512(a1, bits1, x0.add(16));
                    } else {
                        let w1 = _mm512_castsi512_ps(_mm512_slli_epi32(
                            _mm512_cvtepu16_epi32(bits1), 16,
                        ));
                        a1 = _mm512_add_ps(a1, _mm512_mul_ps(w1, _mm512_loadu_ps(x0.add(16))));
                    }
                    g += 1;
                }
            }
            let mut acc = [0f32; 32];
            _mm512_storeu_ps(acc.as_mut_ptr(), a0);
            _mm512_storeu_ps(acc.as_mut_ptr().add(16), a1);
            Some(exact_tree(&acc))
        }
    }

    /// Batched KLSB row dot API over activation slices: decodes the row's 256-element blocks
    /// once and dots against every pre-rounded token vector, preserving per-token exact bits.
    /// `out.len()` must equal `xs_bf16.len()`; `scale` is applied once per token.
    #[allow(clippy::too_many_arguments)]
    pub fn exact_dot_row_multi_bf16(
        &self,
        entry: &KlsbEntry,
        q4: &[u8],
        elem0: u64,
        cols: usize,
        xs_bf16: &[&[f32]],
        out: &mut [f32],
        scale: f32,
    ) {
        assert_eq!(out.len(), xs_bf16.len());
        self.exact_dot_row_multi_generic(
            entry, q4, elem0, cols, xs_bf16.len(), out, scale,
            |j| xs_bf16[j],
        );
    }

    /// Batched KLSB row dot API with pre-rounded activations packed `[token][cols]`.
    #[allow(clippy::too_many_arguments)]
    pub fn exact_dot_row_multi_bf16_flat(
        &self,
        entry: &KlsbEntry,
        q4: &[u8],
        elem0: u64,
        cols: usize,
        xs_bf16_flat: &[f32],
        n_tokens: usize,
        out: &mut [f32],
        scale: f32,
    ) {
        assert_eq!(out.len(), n_tokens);
        assert_eq!(xs_bf16_flat.len(), n_tokens * cols);
        self.exact_dot_row_multi_generic(
            entry, q4, elem0, cols, n_tokens, out, scale,
            |j| &xs_bf16_flat[j * cols..(j + 1) * cols],
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn exact_dot_row_multi_generic<'x, F>(
        &self,
        entry: &KlsbEntry,
        q4: &[u8],
        elem0: u64,
        cols: usize,
        n: usize,
        out: &mut [f32],
        scale: f32,
        get_x: F,
    ) where
        F: Fn(usize) -> &'x [f32],
    {
        assert_eq!(out.len(), n);
        assert!(cols % 32 == 0, "KLSB row length must be a multiple of 32");
        if n == 0 { return; }
        if n == 1 {
            let x = get_x(0);
            assert_eq!(x.len(), cols);
            out[0] = self.exact_dot_bf16(entry, q4, elem0, cols, x, scale);
            return;
        }
        for j in 0..n {
            assert_eq!(get_x(j).len(), cols);
        }
        if cols == 0 {
            out.fill(0.0f32 * scale);
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if has_klsb_avx2() {
            let use_avx512 = has_klsb_avx512();
            KLSB_ROW_SCRATCH.with(|rcell| {
                let mut row = rcell.borrow_mut();
                row.resize(cols, 0.0);
                self.reconstruct_f32_cached(entry, q4, elem0, &mut row);
                KLSB_FLAGS_SCRATCH.with(|fcell| {
                    let mut flags = fcell.borrow_mut();
                    flags.resize(cols / 32, 0);
                    let any_safe = unsafe { row_group_safe_flags_avx2(&row, &mut flags) };
                    let mut j = 0usize;
                    while j + 1 < n {
                        let x0 = get_x(j);
                        let x1 = get_x(j + 1);
                        let (d0, d1) = unsafe {
                            if any_safe {
                                if use_avx512 {
                                    exact_dot_row_avx512_flags_pair(&row, x0, x1, &flags)
                                } else {
                                    exact_dot_row_avx2_flags_pair(&row, x0, x1, &flags)
                                }
                            } else if use_avx512 {
                                exact_dot_row_avx512_plain_pair(&row, x0, x1)
                            } else {
                                exact_dot_row_avx2_plain_pair(&row, x0, x1)
                            }
                        };
                        out[j] = d0 * scale;
                        out[j + 1] = d1 * scale;
                        j += 2;
                    }
                    if j < n {
                        let x = get_x(j);
                        let dot = unsafe {
                            if any_safe {
                                if use_avx512 {
                                    exact_dot_row_avx512_flags(&row, x, &flags)
                                } else {
                                    exact_dot_row_avx2_flags(&row, x, &flags)
                                }
                            } else if use_avx512 {
                                exact_dot_row_avx512_plain(&row, x)
                            } else {
                                exact_dot_row_avx2_plain(&row, x)
                            }
                        };
                        out[j] = dot * scale;
                    }
                });
            });
            return;
        }
        KLSB_ROW_SCRATCH.with(|rcell| {
            let mut row = rcell.borrow_mut();
            row.resize(cols, 0.0);
            self.reconstruct_f32_cached(entry, q4, elem0, &mut row);
            for j in 0..n {
                out[j] = exact_dot_row(&row, get_x(j)) * scale;
            }
        });
    }

    fn idx_at(&self, e: &KlsbEntry, block: u64) -> Option<u64> {
        if block >= e.nblocks { return None; }
        let off = e.idx_off.checked_add(block.checked_mul(e.idx_width as u64)?)?;
        let off = usize::try_from(off).ok()?;
        let end = off.checked_add(e.idx_width as usize)?;
        let b = self.mmap.get(off..end)?;
        Some(match e.idx_width {
            4 => u32::from_le_bytes(b.try_into().ok()?) as u64,
            _ => u64::from_le_bytes(b.try_into().ok()?),
        })
    }

    fn reconstruct_one(&self, e: &KlsbEntry, q4: &[u8], elem: u64) -> Option<u16> {
        let blk = elem / BLOCK_ELEMS;
        // Malformed index/framing panics here; `None` remains only for a short Q4_0 data slice.
        let rec = self.block_offset_checked(e, blk);
        self.reconstruct_one_rec(e, q4, elem, rec)
    }

    fn reconstruct_one_rec(&self, e: &KlsbEntry, q4: &[u8], elem: u64, rec: &[u8]) -> Option<u16> {
        let within = (elem % BLOCK_ELEMS) as usize;
        let gi = within / 32;
        let p = within % 32;
        let qblk = elem / Q4_0_ELEMS;
        let qoff = usize::try_from(qblk.checked_mul(Q4_0_BLOCK_BYTES as u64)?).ok()?;
        let qb = q4.get(qoff..qoff.checked_add(Q4_0_BLOCK_BYTES)?)?;
        if e.version == VERSION_V4 || e.version == VERSION_V6 {
            let blk = elem / BLOCK_ELEMS;
            if !e.v4_bitmap_mode && v4_q0_mask_count(q4, e.n_elems, blk).is_err() {
                return None;
            }
            let mut pool_scratch = [0u16; 256]; let mut lo_scratch = [0u8; 256];
            let ctx = match validate_v4_record(
                &self.path, &e.name, blk, e.n_elems, q4, e.v4_bitmap_mode,
                e.v4_compact_pool, e.v6_qwidth, rec, &mut pool_scratch, &mut lo_scratch,
            ) {
                Ok(c) => c,
                Err(msg) => panic!("{msg}"),
            };
            let rank = esc_before(&ctx.esc_bmp, within);
            if (ctx.esc_bmp[within >> 3] >> (7 - (within & 7))) & 1 != 0 {
                let off = 2 * rank;
                // SAFETY: validated framing guarantees `off + 2 <= ctx.pool_len`.
                let entry = unsafe { std::slice::from_raw_parts(ctx.pool_ptr.add(off), 2) };
                return Some(u16::from_le_bytes([entry[0], entry[1]]));
            }
            let lo_off = within - rank;
            let delta = unsafe { *ctx.lo_ptr.add(lo_off) } as i32;
            let d = half::f16::from_le_bytes([qb[0], qb[1]]).to_f32();
            let qn = if p < 16 { qb[2 + p] & 0x0f } else { qb[2 + p - 16] >> 4 };
            let anchor = bf16_ceil_bits(((qn as f32 - 8.0) - 0.5) * d);
            let mask: i32 = if anchor >> 15 != 0 { -1 } else { 0 };
            return Some((anchor as i32 + ((delta ^ mask) - mask)) as u16);
        }
        let d = half::f16::from_le_bytes([qb[0], qb[1]]).to_f32();
        let qn = if p < 16 { qb[2 + p] & 0x0f } else { qb[2 + p - 16] >> 4 };
        let anchor = bf16_ceil_bits(((qn as f32 - 8.0) - 0.5) * d);
        if rec.len() < REC_FIXED { return None; }
        let bmp = rec.get(..32)?;
        let lo = rec.get(32..REC_FIXED)?;
        let pool = rec.get(REC_FIXED..)?;
        let local = gi * 32 + p;
        let delta = lo[local] as i32;
        let mask: i32 = if anchor >> 15 != 0 { -1 } else { 0 };
        let mut bits = (anchor as i32 + ((delta ^ mask) - mask)) as u16;
        let set = (bmp[local >> 3] >> (7 - (local & 7))) & 1;
        if set != 0 {
            let rank = rank_before(bmp, local);
            let poff = rank.checked_mul(2)?;
            let entry = pool.get(poff..poff.checked_add(2)?)?;
            bits = u16::from_le_bytes([entry[0], entry[1]]);
        }
        Some(bits)
    }
}

fn rank_before(bmp: &[u8], local: usize) -> usize {
    let full = local / 8;
    let mut rank: usize = bmp.iter().take(full).map(|b| b.count_ones() as usize).sum();
    let rem = local % 8;
    if rem > 0 && let Some(&b) = bmp.get(full) {
        rank += (b & (0xffu8 << (8 - rem))).count_ones() as usize;
    }
    rank
}

pub fn bf16_ceil_bits(x: f32) -> u16 {
    let u = x.to_bits();
    let sign = u & 0x8000_0000;
    let mag = u & 0x7fff_ffff;
    let bump = if sign == 0 && (mag & 0xffff) != 0 { 0x1_0000 } else { 0 };
    ((((mag & 0xffff_0000) + bump) | sign) >> 16) as u16
}

pub fn bf16_round_f32_bits(x: f32) -> u16 {
    let u = x.to_bits();
    if (u & 0x7fff_ffff) > 0x7f80_0000 {
        ((u >> 16) | 64) as u16
    } else {
        ((u.wrapping_add(0x7fff + ((u >> 16) & 1))) >> 16) as u16
    }
}

pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Round one activation to BF16 (RNE) and widen back to f32.
#[inline]
pub fn bf16_round_f32(x: f32) -> f32 {
    bf16_bits_to_f32(bf16_round_f32_bits(x))
}

/// Round every activation to BF16 (RNE) and widen back to f32 into a caller buffer.
pub fn bf16_round_into(x: &[f32], out: &mut [f32]) {
    assert_eq!(x.len(), out.len());
    #[cfg(target_arch = "x86_64")]
    if x.len() >= 8 && is_x86_feature_detected!("avx2") {
        unsafe { bf16_round_vec_avx2(x, out); }
        return;
    }
    for (o, &v) in out.iter_mut().zip(x) {
        *o = bf16_round_f32(v);
    }
}

/// Round every activation to BF16 (RNE) and widen back to f32.
pub fn bf16_round_vec(x: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    bf16_round_into(x, &mut out);
    out
}

/// Exact KLSB dot of one reconstructed BF16 weight row (f32-widened) with an already BF16-rounded activation.
/// 32 lane accumulators in ascending 32-element group order, then the fixed reference tree; no FMA.
pub fn exact_dot_row(row: &[f32], x_bf16: &[f32]) -> f32 {
    assert_eq!(row.len(), x_bf16.len());
    assert_eq!(row.len() % 32, 0, "KLSB rows are a multiple of 32 elements");
    #[cfg(target_arch = "x86_64")]
    if has_klsb_avx2() {
        return unsafe { exact_dot_row_avx2(row, x_bf16) };
    }
    exact_dot_row_scalar(row, x_bf16)
}

fn exact_dot_row_scalar(row: &[f32], x_bf16: &[f32]) -> f32 {
    let mut acc = [0f32; 32];
    for (wg, xg) in row.chunks_exact(32).zip(x_bf16.chunks_exact(32)) {
        for p in 0..32 {
            let m = wg[p] * xg[p];
            acc[p] = acc[p] + m;
        }
    }
    exact_tree(&acc)
}

/// Canonical BF16-source dot (EXACTNESS.md §2.6): a native BF16 weight row (u16 bits, row-major)
/// dotted with an already BF16-rounded activation through the identical 32-lane tree as
/// [`exact_dot_row`] — the source adapter that lets a BF16 GGUF run through the canonical
/// numerics differing from the KLSB path only in weight provenance. Bit-identical to
/// `exact_dot_row(&row.iter().map(|&b| bf16_bits_to_f32(b)).collect::<Vec<_>>(), x_bf16)`.
pub fn exact_dot_row_bf16_canonical_bits(row: &[u16], x_bf16: &[f32]) -> f32 {
    assert_eq!(row.len(), x_bf16.len());
    assert_eq!(row.len() % 32, 0, "canonical BF16 rows are a multiple of 32 elements");
    let mut acc = [0f32; 32];
    for (wg, xg) in row.chunks_exact(32).zip(x_bf16.chunks_exact(32)) {
        for p in 0..32 {
            let m = bf16_bits_to_f32(wg[p]) * xg[p];
            acc[p] = acc[p] + m;
        }
    }
    exact_tree(&acc)
}

/// [`exact_dot_row_bf16_canonical_bits`] over little-endian BF16 bytes
/// (`row.len() == 2 * x_bf16.len()`), as stored in a BF16 GGUF tensor.
pub fn exact_dot_row_bf16_canonical(row: &[u8], x_bf16: &[f32]) -> f32 {
    assert_eq!(row.len(), 2 * x_bf16.len(), "canonical BF16 row byte length");
    assert_eq!(x_bf16.len() % 32, 0, "canonical BF16 rows are a multiple of 32 elements");
    let mut acc = [0f32; 32];
    for (gb, xg) in row.chunks_exact(64).zip(x_bf16.chunks_exact(32)) {
        for p in 0..32 {
            let w = bf16_bits_to_f32(u16::from_le_bytes([gb[2 * p], gb[2 * p + 1]]));
            let m = w * xg[p];
            acc[p] = acc[p] + m;
        }
    }
    exact_tree(&acc)
}

/// Fast form of [`exact_dot_row_bf16_canonical`]: widen the BF16 row into `wbuf` (reused across
/// calls) and run the production `exact_dot_row` (AVX2/AVX-512 when present). Bit-equal to the
/// scalar definition on finite rows — the domain of real weights/activations; the scalar fn
/// above remains the definition (NaN payload propagation can differ between packed and scalar
/// ops, which is why the scalar reference exists).
pub fn exact_dot_row_bf16_canonical_fast(row: &[u8], x_bf16: &[f32], wbuf: &mut Vec<f32>) -> f32 {
    assert_eq!(row.len(), 2 * x_bf16.len(), "canonical BF16 row byte length");
    wbuf.clear();
    wbuf.extend(row.chunks_exact(2).map(|b| bf16_bits_to_f32(u16::from_le_bytes([b[0], b[1]]))));
    exact_dot_row(wbuf, x_bf16)
}

/// Canonical BF16 matvec over a whole tensor's little-endian BF16 bytes (`rows x cols`, row-major):
/// BF16-rounds `x` (§2.2), dots each row through the canonical tree, applies `scale` as a separate
/// rounded multiply after the tree (§2.3) — the exact mirror of the KLSB dense/expert matvecs.
pub fn bf16_canonical_matvec(data: &[u8], rows: usize, cols: usize, x: &[f32], scale: f32, out: &mut [f32]) {
    assert_eq!(x.len(), cols);
    assert_eq!(out.len(), rows);
    assert_eq!(data.len(), rows * cols * 2, "canonical BF16 tensor byte length");
    let xr = bf16_round_vec(x);
    let rb = cols * 2;
    for r in 0..rows {
        out[r] = exact_dot_row_bf16_canonical(&data[r * rb..(r + 1) * rb], &xr) * scale;
    }
}

/// A row-aligned tensor slice backed by a KLSB sidecar entry, plus the whole-tensor Q4 bytes and flat element base.
#[derive(Clone, Copy)]
pub struct KlsbSlice<'a> {
    pub klsb: &'a Klsb,
    pub entry: &'a KlsbEntry,
    pub q4: &'a [u8],
    pub elem_base: u64,
}

/// Version-agnostic dense slice geometry mirror of `backend::klsb_slice_geometry`.
pub fn slice_geometry(
    ks: &KlsbSlice<'_>,
    rows: usize,
    cols: usize,
) -> anyhow::Result<(u64, u64)> {
    ks.block_geometry(rows, cols)
}

impl<'a> KlsbSlice<'a> {
    pub fn resolve(klsb: &'a Klsb, g: &'a Gguf, data: &[u8]) -> Option<KlsbSlice<'a>> {
        let (entry, elem_base) = klsb.match_slice(data)?;
        let ti = g.tensors.get(&entry.name)?;
        let q4 = g.bytes(ti);
        Some(KlsbSlice { klsb, entry, q4, elem_base })
    }

    /// Block geometry `(block_base, block_count)` covered by a dense `rows x cols` slice of this
    /// entry, checking 32-element alignment and entry bounds for both v2 and v4 entries.
    pub fn block_geometry(&self, rows: usize, cols: usize) -> anyhow::Result<(u64, u64)> {
        self.klsb.slice_geometry(self, rows, cols)
    }

    /// Reconstruct row `r` (0-based within this slice) of `cols` elements as exact BF16-widened f32 values.
    pub fn reconstruct_row_f32(&self, r: usize, cols: usize, out: &mut [f32]) {
        assert_eq!(out.len(), cols);
        let elem0 = self.elem_base + (r as u64) * (cols as u64);
        self.klsb.reconstruct_f32_cached(self.entry, self.q4, elem0, out);
    }

    /// Exact dot of row `r` with an activation already rounded to BF16. Keeps the historical
    /// `wbuf` contract: `wbuf` receives the reconstructed row (so fallback/scalar callers can reuse it).
    pub fn exact_dot_row_bf16(&self, r: usize, cols: usize, x_bf16: &[f32], scale: f32, wbuf: &mut [f32]) -> f32 {
        self.reconstruct_row_f32(r, cols, wbuf);
        exact_dot_row(wbuf, x_bf16) * scale
    }

    /// Exact dot of row `r` directly from sidecar+Q4 with an activation already rounded to BF16,
    /// without reconstructing the row into a buffer.
    pub fn exact_dot_row_bf16_fused(&self, r: usize, cols: usize, x_bf16: &[f32], scale: f32) -> f32 {
        assert_eq!(x_bf16.len(), cols);
        // Packed-tier serving (Pass 62): the tier's mmap rows replace random sidecar file
        // reads on every CPU exact path (CpuRunner, GPU CPU-fallback) — without this the
        // CPU-only runner thrashes the page cache over the full sidecar (51 GiB vs 32 GiB RAM).
        if let Some(v) = packed::tier_row_with(self, r, cols, |row| experts::packed_dot(row, x_bf16) * scale) {
            packed::add_rows(1);
            return v;
        }
        let elem0 = self.elem_base + (r as u64) * (cols as u64);
        self.klsb.exact_dot_bf16(self.entry, self.q4, elem0, cols, x_bf16, scale)
    }

    /// Exact dot of row `r` with raw f32 activations: rounds `x` to BF16 internally (no per-row
    /// allocation; reuses a thread-local scratch) and uses the fused sidecar kernel.
    pub fn exact_dot_row_f32(&self, r: usize, cols: usize, x: &[f32], scale: f32) -> f32 {
        assert_eq!(x.len(), cols);
        assert!(cols % 32 == 0, "KLSB row length must be a multiple of 32");
        KLSB_ROUND_SCRATCH.with(|cell| {
            let mut xr = cell.borrow_mut();
            xr.resize(cols, 0.0);
            bf16_round_into(x, &mut xr);
            self.exact_dot_row_bf16_fused(r, cols, &xr, scale)
        })
    }

    /// Exact dot of row `r` against multiple pre-rounded BF16 token vectors in one pass over the
    /// row's sidecar/Q4 blocks: `out[t] = dot(row r, xs_bf16[t]) * scale`, preserving per-token bits.
    pub fn exact_dot_row_multi_bf16(
        &self,
        r: usize,
        cols: usize,
        xs_bf16: &[&[f32]],
        out: &mut [f32],
        scale: f32,
    ) {
        assert_eq!(out.len(), xs_bf16.len());
        if packed::tier_row_with(self, r, cols, |row| {
            for (v, x) in out.iter_mut().zip(xs_bf16.iter()) {
                *v = experts::packed_dot(row, x) * scale;
            }
        }).is_some() {
            packed::add_rows(xs_bf16.len());
            return;
        }
        let elem0 = self.elem_base + (r as u64) * (cols as u64);
        self.klsb.exact_dot_row_multi_bf16(self.entry, self.q4, elem0, cols, xs_bf16, out, scale);
    }

    /// Batched row dot with pre-rounded activations packed `[token][cols]` in one flat buffer.
    pub fn exact_dot_row_multi_bf16_flat(
        &self,
        r: usize,
        cols: usize,
        xs_bf16_flat: &[f32],
        n_tokens: usize,
        out: &mut [f32],
        scale: f32,
    ) {
        assert_eq!(out.len(), n_tokens);
        if packed::tier_row_with(self, r, cols, |row| {
            for (v, x) in out.iter_mut().zip(xs_bf16_flat.chunks_exact(cols)) {
                *v = experts::packed_dot(row, x) * scale;
            }
        }).is_some() {
            packed::add_rows(n_tokens);
            return;
        }
        let elem0 = self.elem_base + (r as u64) * (cols as u64);
        self.klsb.exact_dot_row_multi_bf16_flat(
            self.entry, self.q4, elem0, cols, xs_bf16_flat, n_tokens, out, scale,
        );
    }

    /// Batched row dot with pre-rounded activations packed `[token][cols]` and an index list:
    /// token slot `j` uses row `token_indices[j]` of `xs_bf16_flat`.
    pub fn exact_dot_row_multi_bf16_indexed(
        &self,
        r: usize,
        cols: usize,
        xs_bf16_flat: &[f32],
        token_indices: &[usize],
        out: &mut [f32],
        scale: f32,
    ) {
        self.exact_dot_row_multi_bf16_indexed_stride(
            r, cols, xs_bf16_flat, cols, token_indices, out, scale,
        );
    }

    /// `exact_dot_row_multi_bf16_indexed` with an explicit activation row stride (`>= cols`),
    /// e.g. MoE buffers where each token activation occupies a wider row than the weight row.
    #[allow(clippy::too_many_arguments)]
    pub fn exact_dot_row_multi_bf16_indexed_stride(
        &self,
        r: usize,
        cols: usize,
        xs_bf16_flat: &[f32],
        stride: usize,
        token_indices: &[usize],
        out: &mut [f32],
        scale: f32,
    ) {
        let n = token_indices.len();
        assert_eq!(out.len(), n);
        assert!(stride >= cols, "activation stride {stride} < row cols {cols}");
        for &idx in token_indices {
            let end = idx.checked_mul(stride).and_then(|o| o.checked_add(cols));
            assert!(
                end.is_some_and(|e| e <= xs_bf16_flat.len()),
                "token index {idx} out of range for flat activations"
            );
        }
        if n == 1 {
            let start = token_indices[0] * stride;
            out[0] = self.exact_dot_row_bf16_fused(
                r, cols, &xs_bf16_flat[start..start + cols], scale,
            );
            return;
        }
        if packed::tier_row_with(self, r, cols, |row| {
            for (v, &idx) in out.iter_mut().zip(token_indices.iter()) {
                let start = idx * stride;
                *v = experts::packed_dot(row, &xs_bf16_flat[start..start + cols]) * scale;
            }
        }).is_some() {
            packed::add_rows(n);
            return;
        }
        let elem0 = self.elem_base + (r as u64) * (cols as u64);
        self.klsb.exact_dot_row_multi_generic(
            self.entry, self.q4, elem0, cols, n, out, scale,
            |j| {
                let start = token_indices[j] * stride;
                &xs_bf16_flat[start..start + cols]
            },
        );
    }

    fn exact_matvec_bf16_into_impl(&self, rows: usize, cols: usize, xr: &[f32], y: &mut [f32], scale: f32) {
        assert_eq!((xr.len(), y.len()), (cols, rows));
        assert!(cols % 32 == 0, "KLSB row length must be a multiple of 32");
        if rows == 0 { return; }
        #[cfg(target_arch = "x86_64")]
        let (use_avx512, use_avx2) = (has_klsb_avx512(), has_klsb_avx2());
        y.par_chunks_mut(16).enumerate().for_each(|(ci, ys)| {
            for (k, yv) in ys.iter_mut().enumerate() {
                let r = ci * 16 + k;
                let elem0 = self.elem_base + (r as u64) * (cols as u64);
                #[cfg(target_arch = "x86_64")]
                if use_avx512 || use_avx2 {
                    let dot = unsafe {
                        if use_avx512 {
                            self.klsb.exact_dot_row_sidecar_avx512(
                                self.entry, self.q4, elem0, cols, xr,
                            )
                        } else {
                            self.klsb.exact_dot_row_sidecar_avx2(
                                self.entry, self.q4, elem0, cols, xr,
                            )
                        }
                    };
                    if let Some(dot) = dot {
                        *yv = dot * scale;
                        continue;
                    }
                }
                *yv = KLSB_ROW_SCRATCH.with(|rcell| {
                    let mut row = rcell.borrow_mut();
                    row.resize(cols, 0.0);
                    self.klsb.reconstruct_f32_cached(self.entry, self.q4, elem0, &mut row);
                    exact_dot_row(&row, xr) * scale
                });
            }
        });
    }

    /// y[r] = exact_dot(row r, BF16-rounded x) * scale, writing directly into `y`.
    pub fn exact_matvec_into(&self, rows: usize, cols: usize, x: &[f32], y: &mut [f32], scale: f32) {
        assert_eq!((x.len(), y.len()), (cols, rows));
        assert!(cols % 32 == 0, "KLSB row length must be a multiple of 32");
        if rows == 0 { return; }
        let xr = bf16_round_vec(x);
        self.exact_matvec_bf16_into_impl(rows, cols, &xr, y, scale);
    }

    /// y[r] = exact_dot(row r, pre-rounded x_bf16) * scale, writing directly into `y`.
    pub fn exact_matvec_bf16_into(&self, rows: usize, cols: usize, x_bf16: &[f32], y: &mut [f32], scale: f32) {
        self.exact_matvec_bf16_into_impl(rows, cols, x_bf16, y, scale);
    }

    /// y[r] = exact_dot(row r, BF16-rounded x) * scale.
    pub fn exact_matvec(&self, rows: usize, cols: usize, x: &[f32], y: &mut [f32], scale: f32) {
        self.exact_matvec_into(rows, cols, x, y, scale);
    }

    /// Exact matmul writing token-major into `out` (`out[t * rows + r] = dot(row r, xs[t]) * scale`),
    /// with pre-rounded activations packed `[token][cols]`. Each weight row's blocks are decoded once.
    pub fn exact_matmul_bf16_into(
        &self,
        rows: usize,
        cols: usize,
        x_bf16_flat: &[f32],
        n_tokens: usize,
        out: &mut [f32],
        scale: f32,
    ) {
        assert_eq!(out.len(), n_tokens * rows);
        assert_eq!(x_bf16_flat.len(), n_tokens * cols);
        assert!(cols % 32 == 0, "KLSB row length must be a multiple of 32");
        if rows == 0 || n_tokens == 0 { return; }
        if cols == 0 {
            out.fill(0.0f32 * scale);
            return;
        }
        if n_tokens == 1 {
            self.exact_matvec_bf16_into_impl(rows, cols, x_bf16_flat, out, scale);
            return;
        }
        let op = SendMutPtr(out.as_mut_ptr());
        (0..rows).into_par_iter().for_each(|r| {
            KLSB_OUT_SCRATCH.with(|ocell| {
                let mut res = ocell.borrow_mut();
                res.resize(n_tokens, 0.0);
                self.exact_dot_row_multi_bf16_flat(
                    r, cols, x_bf16_flat, n_tokens, &mut res[..], scale,
                );
                for t in 0..n_tokens {
                    unsafe { op.write_at(t * rows + r, res[t]); }
                }
            });
        });
    }

    /// Exact matmul writing token-major into `out` (`out[t * rows + r] = dot(row r, x) * scale`).
    /// Activations are BF16-rounded internally, each weight row's blocks are decoded once per token batch.
    pub fn exact_matmul_into(
        &self,
        rows: usize,
        cols: usize,
        xs: &[&[f32]],
        out: &mut [f32],
        scale: f32,
    ) {
        let n = xs.len();
        for x in xs { assert_eq!(x.len(), cols); }
        assert_eq!(out.len(), n * rows);
        assert!(cols % 32 == 0, "KLSB row length must be a multiple of 32");
        if rows == 0 || n == 0 { return; }
        let mut xr_flat = vec![0f32; n * cols];
        for (t, x) in xs.iter().enumerate() {
            bf16_round_into(x, &mut xr_flat[t * cols..(t + 1) * cols]);
        }
        self.exact_matmul_bf16_into(rows, cols, &xr_flat, n, out, scale);
    }

    /// Exact matmul: out[t][r] = exact_dot(row r, BF16-rounded xs[t]) * scale; each weight row is decoded once.
    pub fn exact_matmul(&self, rows: usize, cols: usize, xs: &[&[f32]], scale: f32) -> Vec<Vec<f32>> {
        let n = xs.len();
        for x in xs { assert_eq!(x.len(), cols); }
        if n == 0 { return Vec::new(); }
        if rows == 0 { return vec![Vec::new(); n]; }
        let mut flat = vec![0f32; n * rows];
        self.exact_matmul_into(rows, cols, xs, &mut flat, scale);
        flat.chunks_exact(rows).map(<[f32]>::to_vec).collect()
    }
}

// ---------------------------------------------------------------------------
// Content binding (Pass 62, Bucket 3; fail-closed default Pass 63): `<klsb>.sha256.json`
// manifest pinning the sidecar (and optionally its GGUF) by SHA-256. At load,
// `verify_binding` checks structure synchronously (manifest present/parses, entries
// present, sha256 fields well-formed, file sizes match) — the sidecar header+index+
// per-entry framing itself is already validated by `Klsb::open`/`validate_against` —
// and defers the ~86 GiB full-file hash to a background thread (fail-closed only on
// structural mismatch at load; a full-hash mismatch is surfaced loudly and exits the
// process when the background check completes). `STRATA_KLSB_REQUIRE_HASH=1` forces
// the check (hard error when the manifest is missing), `=0` opts out in the caller,
// unset verifies when a manifest exists beside the sidecar. `STRATA_KLSB_HASH_SYNC=1`
// restores the synchronous full hash at load (kill-switch). A `(size, mtime)` cache
// keyed to the last successful full verify still amortizes repeat runs to zero.
// `Klsb::verify_all_crc` deep-verifies every entry's CRC-32 over reconstructed BF16
// words (`STRATA_KLSB_DEEP_VERIFY=1`, opt-in: it reconstructs every entry).
// ---------------------------------------------------------------------------

struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buflen: usize,
    total: u64,
}

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

impl Sha256 {
    fn new() -> Self {
        Sha256 {
            h: [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19],
            buf: [0; 64],
            buflen: 0,
            total: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([block[i * 4], block[i * 4 + 1], block[i * 4 + 2], block[i * 4 + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (self.h[0], self.h[1], self.h[2], self.h[3], self.h[4], self.h[5], self.h[6], self.h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(SHA256_K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        self.h = [
            self.h[0].wrapping_add(a), self.h[1].wrapping_add(b), self.h[2].wrapping_add(c), self.h[3].wrapping_add(d),
            self.h[4].wrapping_add(e), self.h[5].wrapping_add(f), self.h[6].wrapping_add(g), self.h[7].wrapping_add(hh),
        ];
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total = self.total.wrapping_add(data.len() as u64);
        if self.buflen > 0 {
            let take = (64 - self.buflen).min(data.len());
            self.buf[self.buflen..self.buflen + take].copy_from_slice(&data[..take]);
            self.buflen += take;
            data = &data[take..];
            if self.buflen == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buflen = 0;
            }
        }
        while data.len() >= 64 {
            let block: &[u8; 64] = data[..64].try_into().unwrap();
            self.compress(block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buflen = data.len();
        }
    }

    fn finalize(mut self) -> String {
        let bitlen = self.total.wrapping_mul(8);
        self.update(&[0x80]);
        while self.buflen != 56 {
            self.update(&[0]);
        }
        self.update(&bitlen.to_be_bytes());
        self.h.iter().map(|x| format!("{x:08x}")).collect()
    }
}

/// Streaming SHA-256 (hex) of a file, read sequentially in 8 MiB chunks with
/// `FILE_FLAG_SEQUENTIAL_SCAN` on Windows: pages are evicted behind the read stream,
/// so hashing an 80 GiB artifact pair does not leave standby RAM full of hash-stream
/// pages for the next run to fight (Pass 62 thrash incident).
pub fn sha256_file(path: &Path) -> anyhow::Result<String> {
    use std::io::Read;
    #[cfg(windows)]
    let mut f = {
        use std::os::windows::fs::OpenOptionsExt;
        std::fs::OpenOptions::new().read(true).custom_flags(0x0800_0000).open(path)
            .with_context(|| format!("open {} for hashing", path.display()))?
    };
    #[cfg(not(windows))]
    let mut f = std::fs::File::open(path).with_context(|| format!("open {} for hashing", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 8 << 20];
    loop {
        let n = f.read(&mut buf).with_context(|| format!("read {}", path.display()))?;
        if n == 0 { break; }
        h.update(&buf[..n]);
    }
    Ok(h.finalize())
}

/// `<sidecar>.sha256.json` beside the sidecar (tier-style suffix derivation).
pub fn binding_manifest_path(klsb_path: &Path) -> PathBuf {
    let mut p = klsb_path.as_os_str().to_owned();
    p.push(".sha256.json");
    PathBuf::from(p)
}

/// `<sidecar>.sha256.json.ok`: (size, mtime)-keyed record that the manifest's hashes
/// verified against the files as they then stood (Pass 63). A hit skips the full
/// re-hash; any size/mtime change (rewrite, replace, truncate) re-verifies fully.
pub fn binding_cache_path(klsb_path: &Path) -> PathBuf {
    let mut p = klsb_path.as_os_str().to_owned();
    p.push(".sha256.json.ok");
    PathBuf::from(p)
}

fn file_key(path: &Path) -> Option<(u64, u64)> {
    let md = std::fs::metadata(path).ok()?;
    let mtime_ns = md.modified().ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos().min(u64::MAX as u128) as u64)
        .unwrap_or(0);
    Some((md.len(), mtime_ns))
}

fn binding_cache_hit(klsb_path: &Path, gguf_path: Option<&Path>, doc: &serde_json::Value) -> bool {
    let text = match std::fs::read_to_string(binding_cache_path(klsb_path)) {
        Ok(t) => t,
        Err(_) => return false,
    };
    let cache: serde_json::Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(_) => return false,
    };
    let hit = |key: &str, path: &Path| -> bool {
        let sha = cache.get(format!("{key}_sha256")).and_then(|v| v.as_str());
        let want = doc.get(key).and_then(|e| e.get("sha256")).and_then(|v| v.as_str());
        let (bytes, mtime_ns) = match file_key(path) { Some(k) => k, None => return false };
        sha == want
            && cache.get(format!("{key}_bytes")).and_then(|v| v.as_u64()) == Some(bytes)
            && cache.get(format!("{key}_mtime_ns")).and_then(|v| v.as_u64()) == Some(mtime_ns)
    };
    hit("klsb", klsb_path) && gguf_path.is_none_or(|g| hit("gguf", g))
}

fn write_binding_cache(klsb_path: &Path, gguf_path: Option<&Path>, doc: &serde_json::Value) {
    let mut cache = serde_json::Map::new();
    let mut put = |key: &str, path: &Path| {
        if let Some((bytes, mtime_ns)) = file_key(path) {
            cache.insert(format!("{key}_bytes"), bytes.into());
            cache.insert(format!("{key}_mtime_ns"), mtime_ns.into());
        }
        if let Some(sha) = doc.get(key).and_then(|e| e.get("sha256")).and_then(|v| v.as_str()) {
            cache.insert(format!("{key}_sha256"), sha.into());
        }
    };
    put("klsb", klsb_path);
    if let Some(g) = gguf_path {
        put("gguf", g);
    }
    let out = binding_cache_path(klsb_path);
    let _ = std::fs::write(&out, serde_json::to_string_pretty(&serde_json::Value::Object(cache)).unwrap_or_default());
}

fn manifest_entry(path: &Path) -> anyhow::Result<serde_json::Value> {
    let bytes = std::fs::metadata(path)
        .with_context(|| format!("stat {}", path.display()))?
        .len();
    Ok(serde_json::json!({
        "file": path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        "bytes": bytes,
        "sha256": sha256_file(path)?,
    }))
}

/// Hash `klsb` (and `gguf` when given) and write `<klsb>.sha256.json`.
pub fn write_hash_manifest(klsb_path: &Path, gguf_path: Option<&Path>) -> anyhow::Result<PathBuf> {
    let mut doc = serde_json::json!({ "format": 1, "klsb": manifest_entry(klsb_path)? });
    if let Some(g) = gguf_path {
        doc["gguf"] = manifest_entry(g)?;
    }
    let out = binding_manifest_path(klsb_path);
    std::fs::write(&out, serde_json::to_string_pretty(&doc)?)
        .with_context(|| format!("write {}", out.display()))?;
    write_binding_cache(klsb_path, gguf_path, &doc);
    Ok(out)
}

fn check_manifest_entry(doc: &serde_json::Value, key: &str, path: &Path) -> anyhow::Result<()> {
    let e = doc.get(key).ok_or_else(|| anyhow::anyhow!("binding manifest {} has no '{key}' entry", doc))?;
    let want_sha = e.get("sha256").and_then(|v| v.as_str())
        .ok_or_else(|| anyhow::anyhow!("binding manifest '{key}' entry lacks sha256"))?;
    let want_bytes = e.get("bytes").and_then(|v| v.as_u64());
    let got_bytes = std::fs::metadata(path)
        .with_context(|| format!("stat {} for binding check", path.display()))?
        .len();
    anyhow::ensure!(want_bytes.is_none_or(|w| w == got_bytes),
        "binding mismatch for {}: manifest bytes {want_bytes:?} != file {got_bytes} (file corrupted or replaced?)", path.display());
    let got = sha256_file(path)?;
    anyhow::ensure!(got == want_sha,
        "binding mismatch for {}: sha256 {got} != manifest {want_sha} (file corrupted or replaced?)", path.display());
    Ok(())
}

/// Structural (cheap, synchronous) manifest check: format gate, required entries
/// present, sha256 fields well-formed (64 hex chars), and file sizes equal the
/// manifest's. Any failure is a hard error at load (fail-closed). The sidecar's own
/// header/index/framing structure is validated separately by `Klsb::open` +
/// `validate_against`/`validate_deep_against` before any weight is consumed.
fn structural_manifest_check(doc: &serde_json::Value, klsb_path: &Path, gguf_path: Option<&Path>) -> anyhow::Result<()> {
    anyhow::ensure!(doc.get("format").and_then(|v| v.as_u64()) == Some(1),
        "binding manifest has unsupported format {:?} (expected 1)", doc.get("format"));
    for (key, path) in [("klsb", Some(klsb_path)), ("gguf", gguf_path)] {
        let Some(path) = path else { continue };
        let e = doc.get(key)
            .ok_or_else(|| anyhow::anyhow!("binding manifest has no '{key}' entry"))?;
        let sha = e.get("sha256").and_then(|v| v.as_str())
            .ok_or_else(|| anyhow::anyhow!("binding manifest '{key}' entry lacks sha256"))?;
        anyhow::ensure!(sha.len() == 64 && sha.bytes().all(|b| b.is_ascii_hexdigit()),
            "binding manifest '{key}' entry has malformed sha256 {sha:?} (expected 64 hex chars)");
        let want_bytes = e.get("bytes").and_then(|v| v.as_u64());
        let got_bytes = std::fs::metadata(path)
            .with_context(|| format!("stat {} for binding check", path.display()))?
            .len();
        anyhow::ensure!(want_bytes.is_none_or(|w| w == got_bytes),
            "binding mismatch for {}: manifest bytes {want_bytes:?} != file {got_bytes} (file corrupted or replaced?)", path.display());
    }
    Ok(())
}

/// Full streaming SHA-256 check of both files against the manifest (the ~86 GiB walk).
/// On success the `(size, mtime)` cache is (re)written so repeat runs are free.
fn binding_full_check(doc: &serde_json::Value, klsb_path: &Path, gguf_path: Option<&Path>) -> anyhow::Result<()> {
    structural_manifest_check(doc, klsb_path, gguf_path)?;
    check_manifest_entry(doc, "klsb", klsb_path)?;
    if let Some(g) = gguf_path {
        check_manifest_entry(doc, "gguf", g)?;
    }
    write_binding_cache(klsb_path, gguf_path, doc);
    note_binding_verified(klsb_path);
    Ok(())
}

fn read_binding_manifest(klsb_path: &Path) -> anyhow::Result<serde_json::Value> {
    let mpath = binding_manifest_path(klsb_path);
    let text = std::fs::read_to_string(&mpath)
        .with_context(|| format!("STRATA_KLSB_REQUIRE_HASH: cannot read binding manifest {} (generate it with klsb_tool hash-manifest)", mpath.display()))?;
    serde_json::from_str(&text)
        .with_context(|| format!("parse binding manifest {}", mpath.display()))
}

/// Verify `klsb_path` (and `gguf_path` when given) against `<klsb>.sha256.json` with the
/// full hash synchronously at load. Hard error on missing manifest, missing entry, size
/// or hash mismatch; the `(size, mtime)` cache skips the re-hash only when both files are
/// exactly as they stood at the last successful verify. Retained for `klsb_tool`, tests,
/// and the `STRATA_KLSB_HASH_SYNC=1` kill-switch path in [`verify_binding`].
pub fn verify_binding_full(klsb_path: &Path, gguf_path: Option<&Path>) -> anyhow::Result<()> {
    let doc = read_binding_manifest(klsb_path)?;
    if binding_cache_hit(klsb_path, gguf_path, &doc) {
        eprintln!("KLSB binding: cached (size, mtime) verification hit for {}", klsb_path.display());
        note_binding_verified(klsb_path);
        return Ok(());
    }
    binding_full_check(&doc, klsb_path, gguf_path)
}

/// Verify `klsb_path` (and `gguf_path` when given) against `<klsb>.sha256.json` without
/// blocking load on the full-file hash. `STRATA_KLSB_REQUIRE_HASH` semantics (enforced by
/// the caller in `main`): `1` forces this check (hard error when the manifest is missing),
/// unset verifies when a manifest exists beside the sidecar, `0` opts out entirely.
/// Fail-closed at load on any structural mismatch (missing/unparseable manifest, missing
/// entry, malformed sha256, size mismatch); those return `Err` synchronously. On a
/// `(size, mtime)` cache hit the last successful full verify stands and nothing spawns.
/// Otherwise the full SHA-256 runs on a background thread: success writes the cache;
/// mismatch is surfaced loudly (`KLSB BINDING FAILURE`) and exits the process with code
/// 74 when it completes — load is not blocked, but a tampered artifact cannot silently
/// serve. `STRATA_KLSB_HASH_SYNC=1` restores the synchronous full hash.
pub fn verify_binding(klsb_path: &Path, gguf_path: Option<&Path>) -> anyhow::Result<()> {
    let doc = read_binding_manifest(klsb_path)?;
    structural_manifest_check(&doc, klsb_path, gguf_path)?;
    if binding_cache_hit(klsb_path, gguf_path, &doc) {
        eprintln!("KLSB binding: cached (size, mtime) verification hit for {}", klsb_path.display());
        note_binding_verified(klsb_path);
        return Ok(());
    }
    if std::env::var_os("STRATA_KLSB_HASH_SYNC").is_some_and(|v| v != "0") {
        return binding_full_check(&doc, klsb_path, gguf_path);
    }
    let klsb_owned = klsb_path.to_path_buf();
    let gguf_owned = gguf_path.map(|p| p.to_path_buf());
    let display = klsb_path.display().to_string();
    std::thread::Builder::new().name("strata-klsb-binding".into()).spawn(move || {
        let t0 = std::time::Instant::now();
        match binding_full_check(&doc, &klsb_owned, gguf_owned.as_deref()) {
            Ok(()) => eprintln!("KLSB binding: background sha256 verified for {display} in {:.1}s", t0.elapsed().as_secs_f64()),
            Err(e) => {
                eprintln!("KLSB BINDING FAILURE: sha256 manifest mismatch for {display}: {e:#} — sidecar/GGUF corrupted or replaced; exiting (fail-closed). Regenerate the manifest with `klsb_tool hash-manifest` only for a known-good artifact pair.");
                crate::say!("KLSB BINDING FAILURE: sha256 manifest mismatch for {display}: {e:#}");
                // Fail closed in production; in unit-test builds just be loud (tests assert
                // `binding_full_check` errors directly and must not lose the test process
                // to a detached background thread).
                #[cfg(not(test))]
                std::process::exit(74);
                #[cfg(test)]
                let _ = &e;
            }
        }
    }).with_context(|| format!("spawn background binding verification for {}", klsb_path.display()))?;
    eprintln!("KLSB binding: structural manifest check passed for {}; full sha256 deferred to background thread (STRATA_KLSB_HASH_SYNC=1 verifies synchronously)", klsb_path.display());
    Ok(())
}

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

pub(crate) struct Crc32(u32);

pub(crate) fn crc32_ieee(data: &[u8]) -> u32 {
    let mut c = Crc32(0xFFFF_FFFF);
    c.update(data);
    c.0 ^ 0xFFFF_FFFF
}

impl Crc32 {
    fn update(&mut self, data: &[u8]) {
        let mut c = self.0;
        for &b in data {
            c = CRC32_TABLE[((c ^ b as u32) & 0xff) as usize] ^ (c >> 8);
        }
        self.0 = c;
    }
}

impl Klsb {
    /// Deep verify (Pass 62): reconstruct every entry from sidecar+Q4 and check its
    /// CRC-32 over the reconstructed BF16 words. Sequential per entry (bounded churn);
    /// opt-in via `STRATA_KLSB_DEEP_VERIFY=1` at engine start. Entries with crc32 == 0
    /// carry no recorded CRC (some builders write 0) and are skipped.
    pub fn verify_all_crc(&self, g: &Gguf) -> anyhow::Result<()> {
        let mut words = vec![0u16; 65536];
        let mut bytes = Vec::with_capacity(65536 * 2);
        for e in self.entries() {
            if e.crc32 == 0 { continue; }
            let info = g.tensors.get(&e.name)
                .ok_or_else(|| anyhow::anyhow!("deep verify: entry {} not in GGUF", e.name))?;
            let q4 = g.bytes(info);
            let mut crc = Crc32(0xFFFF_FFFF);
            let mut elem0 = 0u64;
            while elem0 < e.n_elems {
                let m = ((e.n_elems - elem0) as usize).min(words.len());
                self.reconstruct_bf16_bits(e, q4, elem0, &mut words[..m]);
                bytes.clear();
                for w in &words[..m] {
                    bytes.extend_from_slice(&w.to_le_bytes());
                }
                crc.update(&bytes);
                elem0 += m as u64;
            }
            let got = crc.0 ^ 0xFFFF_FFFF;
            anyhow::ensure!(got == e.crc32,
                "deep verify: entry {} CRC mismatch (got {got:#010x}, want {:#010x}) — sidecar record corrupt", e.name, e.crc32);
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::io::Write;

    /// Write a valid v6 sidecar for the named Q4_0 tensors of `g` (`idx_width` 4 or 8).
    /// Non-escape elements carry target == anchor (delta 0 fits every qwidth); q0 nibbles
    /// escape into the compact pool. Cross-module pin/serving tests use this fixture.
    pub(crate) fn write_v6_sidecar_for_q4(
        path: &std::path::Path,
        g: &crate::gguf::Gguf,
        names: &[&str],
        idx_width: u8,
    ) {
        assert!(idx_width == 4 || idx_width == 8);
        struct T {
            name: String,
            dims: Vec<u64>,
            n_elems: u64,
            recs: Vec<Vec<u8>>,
            rec_off: u64,
            idx_off: u64,
            rec_bytes: u64,
        }
        let mut ts = Vec::new();
        for &name in names {
            let ti = g.tensors.get(name).expect("named tensor");
            assert_eq!(crate::quant::GgmlType::from_u32(ti.ty).unwrap(), crate::quant::GgmlType::Q4_0);
            let q4 = g.bytes(ti);
            let dims = ti.dims.clone();
            let n_elems: u64 = dims.iter().product();
            let targets: Vec<u16> = (0..n_elems as usize).map(|global| {
                let qb = &q4[(global / 32) * 18..(global / 32 + 1) * 18];
                let p = global % 32;
                let qn = if p < 16 { qb[2 + p] & 0x0f } else { qb[2 + p - 16] >> 4 };
                if qn == 8 {
                    0x3c00u16
                } else {
                    let d = half::f16::from_le_bytes([qb[0], qb[1]]).to_f32();
                    bf16_ceil_bits(((qn as f32 - 8.0) - 0.5) * d)
                }
            }).collect();
            let recs = v6_encode_records(q4, n_elems as usize, &targets);
            let rec_bytes: u64 = recs.iter().map(|r| r.len() as u64).sum();
            ts.push(T { name: name.to_string(), dims, n_elems, recs, rec_off: 0, idx_off: 0, rec_bytes });
        }
        let entry_bytes: usize = ts.iter().map(|t| 4 + 8 + 8 * t.dims.len() + 48 + t.name.len()).sum();
        let data_off = align_up(HEADER_BYTES + entry_bytes, 256);
        let mut cur = align_up(data_off, 8);
        for t in &mut ts {
            t.rec_off = cur as u64;
            cur = align_up(cur + t.rec_bytes as usize, 8);
        }
        for t in &mut ts {
            t.idx_off = cur as u64;
            cur = align_up(cur + t.recs.len() * idx_width as usize, 8);
        }
        let total = align_up(cur, 8);
        let mut file = vec![0u8; total];
        {
            let mut w = &mut file[..];
            w.write_all(MAGIC).unwrap();
            w.write_all(&VERSION_V6.to_le_bytes()).unwrap();
            w.write_all(&(ts.len() as u32).to_le_bytes()).unwrap();
            w.write_all(&(data_off as u64).to_le_bytes()).unwrap();
            for t in &ts {
                w.write_all(&(t.name.len() as u16).to_le_bytes()).unwrap();
                w.write_all(&[t.dims.len() as u8, 0]).unwrap();
                w.write_all(&t.n_elems.to_le_bytes()).unwrap();
                for &d in &t.dims { w.write_all(&d.to_le_bytes()).unwrap(); }
                w.write_all(&t.rec_off.to_le_bytes()).unwrap();
                w.write_all(&t.idx_off.to_le_bytes()).unwrap();
                w.write_all(&(idx_width as u64).to_le_bytes()).unwrap();
                w.write_all(&(V4_FLAG_COMPACT_POOL | V6_FLAG_QWIDTH).to_le_bytes()).unwrap();
                w.write_all(&t.rec_bytes.to_le_bytes()).unwrap();
                w.write_all(&0u64.to_le_bytes()).unwrap();
                w.write_all(t.name.as_bytes()).unwrap();
            }
        }
        for t in &ts {
            let ro = t.rec_off as usize;
            let mut off = 0usize;
            for (b, rec) in t.recs.iter().enumerate() {
                file[ro + off..ro + off + rec.len()].copy_from_slice(rec);
                let io = t.idx_off as usize + b * idx_width as usize;
                if idx_width == 4 { file[io..io + 4].copy_from_slice(&(off as u32).to_le_bytes()); }
                else { file[io..io + 8].copy_from_slice(&(off as u64).to_le_bytes()); }
                off += rec.len();
            }
        }
        std::fs::write(path, &file).unwrap();
    }

    fn align_up(v: usize, a: usize) -> usize {
        v.div_ceil(a) * a
    }

    #[test]
    fn v6_qwidth_generated_matches_pinned_literal() {
        // build.rs is the single source; pin its generated output against the literal
        // (Python mirror golden-checked by byte-identical builds).
        assert_eq!(V6_QWIDTH, [8, 6, 6, 6, 6, 7, 7, 8, 8, 8, 7, 7, 6, 6, 6, 5]);
        assert_eq!(crate::cuda::V6_QW_CUDA_VALUES, "8u, 6u, 6u, 6u, 6u, 7u, 7u, 8u, 8u, 8u, 7u, 7u, 6u, 6u, 6u, 5u");
    }

    #[test]
    fn sha256_matches_known_vectors() {
        let h = |data: &[u8]| {
            let mut s = Sha256::new();
            s.update(data);
            s.finalize()
        };
        assert_eq!(h(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(h(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        // Streaming in odd chunks == one-shot (padding boundary at 55/56/64 bytes).
        let data: Vec<u8> = (0..1000u32).map(|i| (i.wrapping_mul(2654435761) >> 24) as u8).collect();
        let want = h(&data);
        for chunk in [1usize, 3, 63, 64, 65, 127] {
            let mut s = Sha256::new();
            for c in data.chunks(chunk) {
                s.update(c);
            }
            assert_eq!(s.finalize(), want, "chunk {chunk}");
        }
    }

    #[test]
    fn binding_manifest_roundtrip_and_tamper() {
        let dir = std::env::temp_dir().join(format!("strata_binding_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let kpath = dir.join("model.klsb");
        let gpath = dir.join("model.gguf");
        std::fs::write(&kpath, b"sidecar-bytes").unwrap();
        std::fs::write(&gpath, b"gguf-bytes").unwrap();
        // Missing manifest is a hard error under the binding contract (structural, sync).
        assert!(verify_binding(&kpath, Some(&gpath)).is_err());
        assert!(verify_binding_full(&kpath, Some(&gpath)).is_err());
        write_hash_manifest(&kpath, Some(&gpath)).unwrap();
        // The manifest write seeds the (size, mtime) verification cache.
        assert!(binding_cache_path(&kpath).exists(), "hash-manifest must seed the binding cache");
        verify_binding(&kpath, Some(&gpath)).unwrap();
        verify_binding_full(&kpath, Some(&gpath)).unwrap();
        verify_binding(&kpath, None).unwrap();
        // Tamper with the GGUF (same size, fresh mtime): the cache must miss. The deferred
        // load path passes structurally (size/format unchanged) and defers the full hash;
        // the full/background check must fail closed on the tampered bytes.
        let orig = std::fs::read(&gpath).unwrap();
        let mut v = orig.clone();
        v[0] ^= 1;
        std::fs::write(&gpath, &v).unwrap();
        verify_binding(&kpath, Some(&gpath)).unwrap();
        assert!(verify_binding_full(&kpath, Some(&gpath)).is_err(), "tampered gguf must fail full binding");
        let doc: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(binding_manifest_path(&kpath)).unwrap()).unwrap();
        assert!(binding_full_check(&doc, &kpath, Some(&gpath)).is_err(), "background full check must fail on tampered gguf");
        verify_binding(&kpath, None).unwrap();
        // A size-changing tamper fails closed synchronously (structural mismatch).
        std::fs::write(&gpath, b"short").unwrap();
        assert!(verify_binding(&kpath, Some(&gpath)).is_err(), "size mismatch must fail structural binding");
        // Restoring the bytes re-verifies fully (mtime changed again) and passes.
        std::fs::write(&gpath, &orig).unwrap();
        verify_binding_full(&kpath, Some(&gpath)).unwrap();
        verify_binding(&kpath, Some(&gpath)).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn deep_verify_crc_on_fidelity_pair_and_tamper() {
        let dir = std::env::temp_dir().join(format!("strata_deepverify_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (_bf16, q4path, kpath) = crate::cpu_moe::klsb_test_util::make_fidelity_pair(&dir);
        let mut g = crate::gguf::Gguf::open_plain(&q4path).unwrap();
        g.attach_klsb(&kpath).unwrap();
        g.klsb().unwrap().verify_all_crc(&g).expect("fixture sidecar CRCs must verify");
        // Tampered copy: flip a byte inside a CRC-recorded entry's record area.
        let tampered = dir.join("tampered.klsb");
        let mut bytes = std::fs::read(&kpath).unwrap();
        let target = g.klsb().unwrap().entries().find(|e| e.crc32 != 0 && e.rec_bytes > 64)
            .expect("fixture must have a CRC-recorded entry")
            .rec_off as usize + 100;
        assert!(target < bytes.len());
        bytes[target] ^= 0xff;
        std::fs::write(&tampered, &bytes).unwrap();
        let mut g2 = crate::gguf::Gguf::open_plain(&q4path).unwrap();
        g2.attach_klsb(&tampered).unwrap();
        assert!(g2.klsb().unwrap().verify_all_crc(&g2).is_err(), "tampered sidecar must fail deep verify");
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn bf16_floor_bits(x: f32) -> u16 {
        let u = x.to_bits();
        let sign = u & 0x8000_0000;
        let mag = u & 0x7fff_ffff;
        let bump = if sign != 0 && (mag & 0xffff) != 0 { 0x1_0000 } else { 0 };
        ((((mag & 0xffff_0000) + bump) | sign) >> 16) as u16
    }

    fn write_test_gguf(path: &Path, name: &str, dims: &[u64], q4: &[u8]) {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        b.extend_from_slice(&(name.len() as u64).to_le_bytes());
        b.extend_from_slice(name.as_bytes());
        b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            b.extend_from_slice(&d.to_le_bytes());
        }
        b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        while b.len() % 32 != 0 {
            b.push(0);
        }
        b.extend_from_slice(q4);
        std::fs::write(path, b).unwrap();
    }

    fn write_test_gguf_multi(path: &Path, tensors: &[(&str, &[u64], &[u8])]) {
        let align = |v: usize| v.next_multiple_of(32);
        let mut offsets = Vec::with_capacity(tensors.len());
        let mut cur = 0usize;
        for &(_, _, q4) in tensors {
            offsets.push(cur);
            cur = align(cur + q4.len());
        }
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes());
        for (i, &(name, dims, _)) in tensors.iter().enumerate() {
            b.extend_from_slice(&(name.len() as u64).to_le_bytes());
            b.extend_from_slice(name.as_bytes());
            b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims { b.extend_from_slice(&d.to_le_bytes()); }
            b.extend_from_slice(&2u32.to_le_bytes());
            b.extend_from_slice(&(offsets[i] as u64).to_le_bytes());
        }
        while b.len() % 32 != 0 { b.push(0); }
        let data_start = b.len();
        b.resize(data_start + cur, 0);
        for (i, &(_, _, q4)) in tensors.iter().enumerate() {
            let at = data_start + offsets[i];
            b[at..at + q4.len()].copy_from_slice(q4);
        }
        std::fs::write(path, b).unwrap();
    }

    struct Synthetic {
        klsb_path: PathBuf,
        gguf_path: PathBuf,
        name: &'static str,
        q4: Vec<u8>,
        targets: Vec<u16>,
        rec0: Vec<u8>,
        rec1: Vec<u8>,
    }

    fn build_synthetic(tag: &str) -> Synthetic {
        build_synthetic_dims(tag, &[256, 2])
    }

    fn build_synthetic_dims(tag: &str, dims: &[u64]) -> Synthetic {
        let name = "blk.0.test.weight";
        let n_elems = 512usize;
        assert_eq!(dims.iter().product::<u64>() as usize, n_elems);
        let nq4 = n_elems / 32;
        let mut q4 = vec![0u8; nq4 * 18];
        for b in 0..nq4 {
            q4[b * 18..b * 18 + 2].copy_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
            for j in 0..16 {
                let qn0 = ((b * 32 + j) % 16) as u8;
                let qn1 = ((b * 32 + 16 + j) % 16) as u8;
                q4[b * 18 + 2 + j] = qn0 | (qn1 << 4);
            }
        }
        let escapes: &[usize] = &[0, 5, 100, 255, 256, 259, 400];
        let mut targets = vec![0u16; n_elems];
        let mut recs = Vec::new();
        for blk in 0..2usize {
            let mut bmp = [0u8; 32];
            let mut lo = [0u8; 256];
            let mut pool = Vec::new();
            for local in 0..256usize {
                let global = blk * 256 + local;
                let qblk = global / 32;
                let p = global % 32;
                let qb = &q4[qblk * 18..(qblk + 1) * 18];
                let qn = if p < 16 { qb[2 + p] & 0x0f } else { qb[2 + p - 16] >> 4 };
                let d = half::f16::from_le_bytes([qb[0], qb[1]]).to_f32();
                let anchor = bf16_ceil_bits((qn as f32 - 8.0 - 0.5) * d);
                if escapes.contains(&global) {
                    bmp[local >> 3] |= 1 << (7 - (local & 7));
                    let target = 0x3e00u16.wrapping_add(((global * 197) % 0x0100) as u16);
                    targets[global] = target;
                    pool.extend_from_slice(&target.to_le_bytes());
                } else {
                    let mag = (global * 37) % 180;
                    let target = if anchor & 0x8000 == 0 { anchor + mag as u16 } else { anchor - mag as u16 };
                    let delta = if anchor & 0x8000 == 0 { (target - anchor) as u8 } else { (anchor - target) as u8 };
                    let mask: i32 = if anchor >> 15 != 0 { -1 } else { 0 };
                    let bits = (anchor as i32 + ((delta as i32 ^ mask) - mask)) as u16;
                    assert_eq!(bits, target);
                    lo[local] = delta;
                    targets[global] = target;
                }
            }
            let mut rec = Vec::with_capacity(288 + pool.len());
            rec.extend_from_slice(&bmp);
            rec.extend_from_slice(&lo);
            rec.extend_from_slice(&pool);
            recs.push(rec);
        }
        let (rec0, rec1) = (recs[0].clone(), recs[1].clone());
        let mut rec_stream = Vec::new();
        rec_stream.extend_from_slice(&rec0);
        rec_stream.extend_from_slice(&rec1);
        let idx0 = 0u64;
        let idx1 = rec0.len() as u64;
        let rec_bytes = rec_stream.len() as u64;

        let entry_len = 4 + 8 + 8 * dims.len() + 48 + name.len();
        let data_off = align_up(HEADER_BYTES + entry_len, 256);
        let rec_off = align_up(data_off, 8);
        let idx_off = align_up(rec_off + rec_stream.len(), 8);
        let total = idx_off + 16;
        let mut file = vec![0u8; total];
        {
            let mut w = &mut file[..];
            w.write_all(MAGIC).unwrap();
            w.write_all(&VERSION.to_le_bytes()).unwrap();
            w.write_all(&1u32.to_le_bytes()).unwrap();
            w.write_all(&(data_off as u64).to_le_bytes()).unwrap();
            w.write_all(&(name.len() as u16).to_le_bytes()).unwrap();
            w.write_all(&[dims.len() as u8, 0]).unwrap();
            w.write_all(&(n_elems as u64).to_le_bytes()).unwrap();
            for &d in dims {
                w.write_all(&d.to_le_bytes()).unwrap();
            }
            w.write_all(&(rec_off as u64).to_le_bytes()).unwrap();
            w.write_all(&(idx_off as u64).to_le_bytes()).unwrap();
            w.write_all(&0u64.to_le_bytes()).unwrap();
            w.write_all(&0u64.to_le_bytes()).unwrap();
            w.write_all(&rec_bytes.to_le_bytes()).unwrap();
            w.write_all(&0u64.to_le_bytes()).unwrap();
            w.write_all(name.as_bytes()).unwrap();
        }
        file[rec_off..rec_off + rec_stream.len()].copy_from_slice(&rec_stream);
        file[idx_off..idx_off + 8].copy_from_slice(&idx0.to_le_bytes());
        file[idx_off + 8..idx_off + 16].copy_from_slice(&idx1.to_le_bytes());

        let dir = std::env::temp_dir();
        let klsb_path = dir.join(format!("strata-{}-{tag}.klsb", std::process::id()));
        let gguf_path = dir.join(format!("strata-{}-{tag}.gguf", std::process::id()));
        std::fs::write(&klsb_path, &file).unwrap();
        write_test_gguf(&gguf_path, name, dims, &q4);
        Synthetic { klsb_path, gguf_path, name, q4, targets, rec0, rec1 }
    }

    #[test]
    fn pin_arena_lookup_offsets() {
        // Entry 7, expert blocks [2,4): idx region = dummy + 2 rebased entries + end entry (width 8).
        let mut bytes = vec![0xAAu8; 16];
        let idx_off = bytes.len() as u32;
        for v in [0u64, 0, 160, 800] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let rec_off = bytes.len() as u32;
        bytes.extend_from_slice(&[0u8; 800]); // rec/Q4 land here lazily on first lookup (Pass 38)
        let q4_off = bytes.len() as u32;
        bytes.extend_from_slice(&[0u8; 100]);
        let rec_src: &'static [u8] = Box::leak(vec![7u8; 800].into_boxed_slice());
        let q4_src: &'static [u8] = Box::leak(vec![9u8; 100].into_boxed_slice());
        let arena = PinArena::new(
            PinStorage::Ram(bytes),
            std::collections::HashMap::from([(
                7usize,
                vec![PinRange { blk_start: 2, blk_end: 4, idx_off, rec_off, rec_len: 800, q4_off, q4_len: 100, idx_width: 8, rec_src: SrcPtr(rec_src.as_ptr()), q4_src: SrcPtr(q4_src.as_ptr()) }],
            )]),
        );
        let read_idx = |idxp: *const u8, blk: u64| -> u64 {
            let at = unsafe { idxp.add((blk as usize) * 8) };
            u64::from_le_bytes(unsafe { std::slice::from_raw_parts(at, 8) }.try_into().unwrap())
        };
        let hit = arena.lookup(7, 2).unwrap();
        let (idxp, rec_s, rec_bytes) = (hit.idxp, hit.rec_s, hit.rec_bytes);
        assert_eq!(rec_s.len(), 800);
        assert_eq!(rec_bytes, 800);
        assert_eq!(hit.blk_start, 2);
        assert_eq!(hit.q4_len, 100);
        assert_eq!(unsafe { std::slice::from_raw_parts(hit.q4p, 100) }, &[9u8; 100]);
        assert_eq!(hit.idx_s.len(), 24); // 2 rebased entries + sentinel (validated-upload form)
        assert_eq!(u64::from_le_bytes(hit.idx_s[0..8].try_into().unwrap()), 0);
        assert_eq!(u64::from_le_bytes(hit.idx_s[8..16].try_into().unwrap()), 160);
        assert_eq!(u64::from_le_bytes(hit.idx_s[16..24].try_into().unwrap()), 800); // sentinel = rec span len
        assert_eq!(read_idx(idxp, 1), 0); // dummy prev entry
        assert_eq!(read_idx(idxp, 2), 0); // first pinned block rebased
        assert_eq!(read_idx(idxp, 3), 160);
        assert_eq!(read_idx(idxp, 4), 800); // end entry
        assert!(arena.lookup(7, 4).is_none());
        assert!(arena.lookup(7, 1).is_none());
        assert!(arena.lookup(8, 2).is_none());
    }

    #[test]
    fn v6_pin_arena_matches_validated_upload_and_gate_accepts_v6() {
        assert!(is_v4_family(VERSION_V4) && is_v4_family(VERSION_V6));
        assert!(!is_v4_family(VERSION));
        let (q4, targets) = v4_make_q4_and_targets(&[256, 12], 0x2468);
        let n_elems = targets.len();
        let recs = v6_encode_records(&q4, n_elems, &targets);
        let fx = write_v4_files("v6-pin-arena", "blk.0.test.weight", &[256, 12], q4, targets, recs,
                                false, Some(4), true, VERSION_V6,
                                V4_FLAG_COMPACT_POOL | V6_FLAG_QWIDTH);
        let k = Klsb::open(&fx.klsb_path).unwrap();
        let e = k.get(fx.name).unwrap();
        assert_eq!(e.version, VERSION_V6);
        assert_eq!(e.idx_width, 4);
        assert!(is_v4_family(e.version));
        let (blk_start, blk_end) = (4u64, 8u64);
        let idx_s = k.idx_slice(e).unwrap();
        let rec_s = k.rec_slice(e).unwrap();
        let w = e.idx_width as usize;
        let read = |b: u64| -> u64 {
            u32::from_le_bytes(idx_s[b as usize * w..b as usize * w + 4].try_into().unwrap()) as u64
        };
        let base = read(blk_start);
        let span_end = if blk_end * (w as u64) < idx_s.len() as u64 { read(blk_end) } else { e.rec_bytes };
        let mut arena_bytes = vec![0xAAu8; 16];
        let idx_off = arena_bytes.len() as u32;
        arena_bytes.extend_from_slice(&vec![0u8; w]);
        for b in blk_start..blk_end {
            arena_bytes.extend_from_slice(&(read(b) - base).to_le_bytes()[..w]);
        }
        arena_bytes.extend_from_slice(&(span_end - base).to_le_bytes()[..w]);
        let rec_off = arena_bytes.len() as u32;
        let rec_len = (span_end - base) as usize;
        arena_bytes.extend_from_slice(&vec![0u8; rec_len]);
        let q4_off = arena_bytes.len() as u32;
        let q4_len = (blk_end - blk_start) as usize * 144;
        arena_bytes.extend_from_slice(&vec![0u8; q4_len]);
        let rec_span: &'static [u8] = Box::leak(rec_s[base as usize..span_end as usize].to_vec().into_boxed_slice());
        let q4_span: &'static [u8] = Box::leak(fx.q4[(blk_start as usize) * 144..(blk_end as usize) * 144].to_vec().into_boxed_slice());
        let arena = PinArena::new(
            PinStorage::Ram(arena_bytes),
            std::collections::HashMap::from([(e.entry_index, vec![PinRange {
                blk_start, blk_end, idx_off, rec_off, rec_len: rec_len as u32,
                q4_off, q4_len: q4_len as u32, idx_width: e.idx_width,
                rec_src: SrcPtr(rec_span.as_ptr()), q4_src: SrcPtr(q4_span.as_ptr()),
            }])]),
        );
        let hit = arena.lookup(e.entry_index, blk_start).unwrap();
        let range = k.validated_block_range_with(e, Some(fx.q4.as_slice()), blk_start, blk_end - blk_start, Some(e.idx_width)).unwrap();
        assert_eq!(hit.rec_s, range.rec);
        assert_eq!(hit.idx_s.len(), range.idx.len() + w);
        assert_eq!(&hit.idx_s[..range.idx.len()], &range.idx[..]);
        let sent = &hit.idx_s[range.idx.len()..];
        assert_eq!(u32::from_le_bytes(sent.try_into().unwrap()) as u64, hit.rec_s.len() as u64);
        assert_eq!(hit.q4_len, q4_len);
        assert_eq!(unsafe { std::slice::from_raw_parts(hit.q4p, hit.q4_len) }, q4_span);
        for blk in blk_start..blk_end {
            assert_eq!(unsafe { read_raw_idx_width(hit.idxp, blk, e.idx_width) }, read(blk) - base, "blk {blk}");
        }
        assert_eq!(unsafe { read_raw_idx_width(hit.idxp, blk_end, e.idx_width) }, span_end - base);
        assert!(arena.lookup(e.entry_index, blk_end).is_none());
        assert!(arena.lookup(e.entry_index, blk_start - 1).is_none());
    }

    #[test]
    fn pin_arena_file_storage_lookup_matches_ram() {
        // Same ranges over the file-backed storage variant must resolve identically (Pass 28).
        let mut bytes = vec![0xAAu8; 16];
        let idx_off = bytes.len() as u32;
        for v in [0u64, 0, 160, 800] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let rec_off = bytes.len() as u32;
        bytes.extend_from_slice(&[0u8; 800]); // rec/Q4 land here lazily on first lookup (Pass 38)
        let q4_off = bytes.len() as u32;
        bytes.extend_from_slice(&[0u8; 100]);
        let rec_src: &'static [u8] = Box::leak(vec![7u8; 800].into_boxed_slice());
        let q4_src: &'static [u8] = Box::leak(vec![9u8; 100].into_boxed_slice());
        let leaked: &'static [u8] = Box::leak(bytes.into_boxed_slice());
        let arena = PinArena::new(
            PinStorage::File(leaked),
            std::collections::HashMap::from([(
                7usize,
                vec![PinRange { blk_start: 2, blk_end: 4, idx_off, rec_off, rec_len: 800, q4_off, q4_len: 100, idx_width: 8, rec_src: SrcPtr(rec_src.as_ptr()), q4_src: SrcPtr(q4_src.as_ptr()) }],
            )]),
        );
        let hit = arena.lookup(7, 3).unwrap();
        assert_eq!(hit.rec_s, &[7u8; 800]);
        assert_eq!(hit.idx_s.len(), 24); // entries + sentinel, as in RAM storage
        assert_eq!(unsafe { std::slice::from_raw_parts(hit.q4p, hit.q4_len) }, &[9u8; 100]);
        assert!(arena.lookup(7, 4).is_none());
        assert!(arena.lookup(9, 2).is_none());
    }

    #[test]
    fn bf16_helpers_match_ggml_semantics() {
        assert_eq!(bf16_ceil_bits(1.0), 0x3f80);
        assert_eq!(bf16_ceil_bits(f32::from_bits(0x3f80_0001)), 0x3f81);
        assert_eq!(bf16_ceil_bits(-1.0), 0xbf80);
        assert_eq!(bf16_ceil_bits(f32::from_bits(0xbf80_0001)), 0xbf80);
        assert_eq!(bf16_bits_to_f32(0x3f80), 1.0);
        assert_eq!(bf16_bits_to_f32(0xbf80), -1.0);

        assert_eq!(bf16_round_f32_bits(1.0), 0x3f80);
        assert_eq!(bf16_round_f32_bits(f32::from_bits(0x3f80_8000)), 0x3f80);
        assert_eq!(bf16_round_f32_bits(f32::from_bits(0x3f80_8001)), 0x3f81);
        assert_eq!(bf16_round_f32_bits(f32::from_bits(0x3f81_8000)), 0x3f82);
        assert_eq!(bf16_round_f32_bits(f32::from_bits(0xbf80_8000)), 0xbf80);
        assert_eq!(bf16_round_f32_bits(f32::from_bits(0xbf80_8001)), 0xbf81);
        assert_eq!(bf16_round_f32_bits(f32::INFINITY), 0x7f80);
        assert_eq!(bf16_round_f32_bits(f32::NEG_INFINITY), 0xff80);
        assert_eq!(bf16_round_f32_bits(f32::from_bits(0x7f80_0001)), 0x7fc0);
        assert_eq!(bf16_round_f32_bits(f32::from_bits(0xffc0_0001)), 0xffc0);
    }

    #[test]
    fn synthetic_sidecar_round_trips_through_gguf() {
        let s = build_synthetic("roundtrip");
        let k = Klsb::open(&s.klsb_path).unwrap();
        assert_eq!(k.len(), 1);
        let e = k.get(s.name).unwrap();
        assert_eq!(e.dims, vec![256, 2]);
        assert_eq!(e.n_elems, 512);
        assert_eq!(e.nblocks, 2);
        assert_eq!(k.block_offset(e, 0).unwrap(), &s.rec0[..]);
        assert_eq!(k.block_offset(e, 1).unwrap(), &s.rec1[..]);
        assert!(k.block_offset(e, 2).is_none());

        let mut bits = vec![0u16; 512];
        k.reconstruct_bf16_bits(e, &s.q4, 0, &mut bits);
        assert_eq!(bits, s.targets);
        let mut f = vec![0f32; 512];
        k.reconstruct_f32(e, &s.q4, 0, &mut f);
        for (i, &t) in s.targets.iter().enumerate() {
            assert_eq!(f[i], bf16_bits_to_f32(t), "element {i}");
        }

        let mut cross = vec![0u16; 100];
        k.reconstruct_bf16_bits(e, &s.q4, 200, &mut cross);
        assert_eq!(&cross[..], &s.targets[200..300]);
        let mut unaligned = vec![0u16; 45];
        k.reconstruct_bf16_bits(e, &s.q4, 17, &mut unaligned);
        assert_eq!(&unaligned[..], &s.targets[17..62]);

        let mut short = [0xffffu16; 4];
        k.reconstruct_bf16_bits(e, &s.q4, 510, &mut short);
        assert_eq!(short, [0; 4]);
        let mut overflow = [0xffffu16; 4];
        k.reconstruct_bf16_bits(e, &s.q4, u64::MAX, &mut overflow);
        assert_eq!(overflow, [0; 4]);
        let mut short_q4 = [0xffffu16; 4];
        k.reconstruct_bf16_bits(e, &s.q4[..10], 0, &mut short_q4);
        assert_eq!(short_q4, [0; 4]);

        let g = Gguf::head(&s.gguf_path).unwrap();
        k.validate_against(&g).unwrap();
        let t = g.tensors.get(s.name).unwrap();
        let bytes = g.bytes(t);
        let (me, off) = k.match_slice(bytes).unwrap();
        assert_eq!((me.name.as_str(), off), (s.name, 0));
        let row_bytes = 144;
        let (_, off) = k.match_slice(&bytes[..row_bytes]).unwrap();
        assert_eq!(off, 0);
        let (_, off) = k.match_slice(&bytes[row_bytes..]).unwrap();
        assert_eq!(off, 256);
        assert!(k.match_slice(&bytes[18..]).is_none());
        assert!(k.match_slice(&bytes[..row_bytes - 1]).is_none());

        drop(g);
        let _ = std::fs::remove_file(&s.klsb_path);
        let _ = std::fs::remove_file(&s.gguf_path);
    }

    #[test]
    fn malformed_header_and_duplicate_names_are_rejected() {
        let s = build_synthetic("malformed");
        let raw = std::fs::read(&s.klsb_path).unwrap();
        let bad_ver = std::env::temp_dir().join(format!("strata-{}-badver.klsb", std::process::id()));
        let mut b = raw.clone();
        b[4..8].copy_from_slice(&1u32.to_le_bytes());
        std::fs::write(&bad_ver, &b).unwrap();
        assert!(Klsb::open(&bad_ver).is_err());
        let _ = std::fs::remove_file(&bad_ver);

        let dup = std::env::temp_dir().join(format!("strata-{}-dup.klsb", std::process::id()));
        let entry_len = 4 + 8 + 16 + 48 + s.name.len();
        let data_off = align_up(HEADER_BYTES + entry_len * 2, 256);
        let mut b = raw.clone();
        b[8..12].copy_from_slice(&2u32.to_le_bytes());
        b[12..20].copy_from_slice(&(data_off as u64).to_le_bytes());
        let entry = &raw[HEADER_BYTES..HEADER_BYTES + entry_len];
        let at = HEADER_BYTES + entry_len;
        if at + entry_len <= b.len() {
            b[at..at + entry_len].copy_from_slice(entry);
            std::fs::write(&dup, &b).unwrap();
            assert!(Klsb::open(&dup).is_err());
        }
        let _ = std::fs::remove_file(&dup);
        let _ = std::fs::remove_file(&s.klsb_path);
        let _ = std::fs::remove_file(&s.gguf_path);
    }

    fn catch_panic_message<R>(f: impl FnOnce() -> R) -> String {
        let payload = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
            .err()
            .expect("expected panic");
        if let Some(s) = payload.downcast_ref::<String>() {
            s.clone()
        } else if let Some(s) = payload.downcast_ref::<&str>() {
            (*s).to_owned()
        } else {
            String::new()
        }
    }

    #[test]
    fn deep_validation_rejects_late_block_framing_and_index_corruption() {
        let base = build_varied("deep-late", &[256, 8], 0x5eed);
        let g = Gguf::head(&base.gguf_path).unwrap();
        let k = Klsb::open(&base.klsb_path).unwrap();
        k.validate_against(&g).unwrap();
        let e = k.get(base.name).unwrap();
        assert_eq!(e.nblocks, 8);
        let nblocks = e.nblocks;
        let (rec_off, idx_off, rec_bytes) = (e.rec_off, e.idx_off, e.rec_bytes);
        let last_start = k.idx_at(e, nblocks - 1).unwrap();
        drop(k);
        let raw = std::fs::read(&base.klsb_path).unwrap();

        for (tag, add_escape) in [("undersized", true), ("oversized", false)] {
            let mut b = raw.clone();
            let mut changed = false;
            for j in 0..32usize {
                let at = rec_off as usize + last_start as usize + j;
                let v = b[at];
                if add_escape && v != 0xff {
                    let bit = (!v).trailing_zeros();
                    b[at] = v | (1u8 << bit);
                    changed = true;
                    break;
                }
                if !add_escape && v != 0 {
                    let bit = v.trailing_zeros();
                    b[at] = v & !(1u8 << bit);
                    changed = true;
                    break;
                }
            }
            assert!(changed, "last block bitmap must contain both set and clear bits");
            let path = std::env::temp_dir().join(format!("strata-deep-{}-{tag}.klsb", std::process::id()));
            std::fs::write(&path, &b).unwrap();
            let kk = Klsb::open(&path).unwrap();
            let ee = kk.get(base.name).unwrap();
            kk.validate_metadata_against(&g).unwrap();
            if std::env::var_os("KLSB_FULL_VALIDATE").is_none() {
                kk.validate_against(&g).expect("default validate_against is metadata-only");
            }
            let err = kk.validate_deep_against(&g).unwrap_err().to_string();
            assert!(
                err.contains("malformed record framing") || err.contains("rec_bytes"),
                "{tag}: unexpected validation error: {err}"
            );
            let last_elem = (ee.nblocks - 1) * BLOCK_ELEMS;
            let mut out = vec![0f32; 256];
            let msg = catch_panic_message(|| kk.reconstruct_f32(ee, &base.q4, last_elem, &mut out));
            assert!(
                msg.contains("malformed record framing") && msg.contains(base.name),
                "{tag} reconstruct panic: {msg}"
            );
            let mut out_scalar = vec![0f32; 256];
            let msg = catch_panic_message(|| kk.reconstruct_f32_cached_scalar(ee, &base.q4, last_elem, &mut out_scalar));
            assert!(
                msg.contains("malformed record framing") && msg.contains(base.name),
                "{tag} scalar reconstruct panic: {msg}"
            );
            let mut bits = vec![0u16; 256];
            let msg = catch_panic_message(|| kk.reconstruct_bf16_bits(ee, &base.q4, last_elem, &mut bits));
            assert!(
                msg.contains("malformed record framing") && msg.contains(base.name),
                "{tag} reconstruct_bf16_bits panic: {msg}"
            );
            let x = vec![0f32; 256];
            let msg = catch_panic_message(|| {
                let _ = kk.exact_dot_bf16(ee, &base.q4, last_elem, 256, &x, 1.0);
            });
            assert!(
                msg.contains("malformed record framing") && msg.contains(base.name),
                "{tag} fused dot panic: {msg}"
            );
            let _ = std::fs::remove_file(&path);
        }

        // Index corruption inside rec_bytes: last block's start is shifted to rec_bytes (zero-length range).
        let mut b = raw.clone();
        let at = idx_off as usize + (nblocks - 1) as usize * 8;
        b[at..at + 8].copy_from_slice(&rec_bytes.to_le_bytes());
        let path = std::env::temp_dir().join(format!("strata-deep-{}-idx.klsb", std::process::id()));
        std::fs::write(&path, &b).unwrap();
        let kk = Klsb::open(&path).unwrap();
        let ee = kk.get(base.name).unwrap();
        kk.validate_metadata_against(&g).unwrap();
        if std::env::var_os("KLSB_FULL_VALIDATE").is_none() {
            kk.validate_against(&g).expect("default validate_against is metadata-only");
        }
        let err = kk.validate_deep_against(&g).unwrap_err().to_string();
        assert!(err.contains("malformed record index"), "unexpected index error: {err}");
        let mut out = vec![0f32; 256];
        let msg = catch_panic_message(|| kk.reconstruct_f32(ee, &base.q4, (ee.nblocks - 1) * BLOCK_ELEMS, &mut out));
        assert!(msg.contains("malformed") && msg.contains(base.name), "index panic: {msg}");
        let _ = std::fs::remove_file(&path);

        // idx[0] must be zero (records start at offset 0, no leading gap).
        let mut b = raw.clone();
        b[idx_off as usize..idx_off as usize + 8].copy_from_slice(&8u64.to_le_bytes());
        let path = std::env::temp_dir().join(format!("strata-deep-{}-idx0.klsb", std::process::id()));
        std::fs::write(&path, &b).unwrap();
        let kk = Klsb::open(&path).unwrap();
        let ee = kk.get(base.name).unwrap();
        kk.validate_metadata_against(&g).unwrap();
        if std::env::var_os("KLSB_FULL_VALIDATE").is_none() {
            kk.validate_against(&g).expect("default validate_against is metadata-only");
        }
        let err = kk.validate_deep_against(&g).unwrap_err().to_string();
        assert!(err.contains("malformed record index"), "unexpected idx0 error: {err}");
        let mut out = vec![0f32; 256];
        let msg = catch_panic_message(|| kk.reconstruct_f32(ee, &base.q4, 0, &mut out));
        assert!(
            msg.contains("malformed record index at block 0") && msg.contains(base.name),
            "idx0 runtime panic: {msg}"
        );
        let _ = std::fs::remove_file(&path);

        // Non-contiguous middle index entry.
        let mut b = raw.clone();
        let mid = 2u64;
        let mut off_bytes = [0u8; 8];
        let mid_at = idx_off as usize + mid as usize * 8;
        off_bytes.copy_from_slice(&b[mid_at..mid_at + 8]);
        let shifted = u64::from_le_bytes(off_bytes) + 8;
        b[mid_at..mid_at + 8].copy_from_slice(&shifted.to_le_bytes());
        let path = std::env::temp_dir().join(format!("strata-deep-{}-noncontig.klsb", std::process::id()));
        std::fs::write(&path, &b).unwrap();
        let kk = Klsb::open(&path).unwrap();
        let ee = kk.get(base.name).unwrap();
        kk.validate_metadata_against(&g).unwrap();
        if std::env::var_os("KLSB_FULL_VALIDATE").is_none() {
            kk.validate_against(&g).expect("default validate_against is metadata-only");
        }
        let err = kk.validate_deep_against(&g).unwrap_err().to_string();
        assert!(err.contains("malformed record index"), "unexpected non-contiguous error: {err}");
        let mut out = vec![0f32; 256];
        let msg = catch_panic_message(|| kk.reconstruct_f32(ee, &base.q4, mid * BLOCK_ELEMS, &mut out));
        assert!(msg.contains("malformed") && msg.contains(base.name), "non-contiguous runtime panic: {msg}");
        let _ = std::fs::remove_file(&path);

        // rec_bytes that does not match the framed record stream.
        let mut b = raw;
        let rec_bytes_at = HEADER_BYTES + 2 + 1 + 1 + 8 + 2 * 8 + 4 * 8;
        b[rec_bytes_at..rec_bytes_at + 8].copy_from_slice(&(rec_bytes - 1).to_le_bytes());
        let path = std::env::temp_dir().join(format!("strata-deep-{}-recbytes.klsb", std::process::id()));
        std::fs::write(&path, &b).unwrap();
        let kk = Klsb::open(&path).unwrap();
        let ee = kk.get(base.name).unwrap();
        kk.validate_metadata_against(&g).unwrap();
        if std::env::var_os("KLSB_FULL_VALIDATE").is_none() {
            kk.validate_against(&g).expect("default validate_against is metadata-only");
        }
        let err = kk.validate_deep_against(&g).unwrap_err().to_string();
        assert!(err.contains("rec_bytes") || err.contains("framing"), "unexpected rec_bytes error: {err}");
        let mut out = vec![0f32; 256];
        let msg = catch_panic_message(|| kk.reconstruct_f32(ee, &base.q4, (ee.nblocks - 1) * BLOCK_ELEMS, &mut out));
        assert!(msg.contains("malformed") && msg.contains(base.name), "rec_bytes runtime panic: {msg}");
        let _ = std::fs::remove_file(&path);

        let _ = std::fs::remove_file(&base.klsb_path);
        let _ = std::fs::remove_file(&base.gguf_path);
    }

    #[test]
    fn validated_block_range_rebases_valid_ranges_and_rejects_malformed() {
        let base = build_varied("range", &[256, 8], 0x1234);
        let g = Gguf::open(&base.gguf_path).unwrap();
        let k = Klsb::open(&base.klsb_path).unwrap();
        k.validate_against(&g).unwrap();
        k.validate_deep_against(&g).unwrap();
        let e = k.get(base.name).unwrap();
        let nblocks = e.nblocks;
        assert_eq!(nblocks, 8);

        let full = k.validated_block_range(e, 0, nblocks).unwrap();
        assert_eq!((full.block_start, full.block_count), (0, nblocks));
        assert_eq!((full.rec_start, full.rec_end), (0, e.rec_bytes));
        assert_eq!(full.rec, k.rec_slice(e).unwrap());
        assert_eq!(full.idx, k.idx_slice(e).unwrap());

        let (start, count) = (2u64, 3u64);
        let r = k.validated_block_range(e, start, count).unwrap();
        let idx_at = |b: u64| k.idx_u64(e, b).unwrap();
        assert_eq!((r.rec_start, r.rec_end), (idx_at(start), idx_at(start + count)));
        let rec_all = k.rec_slice(e).unwrap();
        assert_eq!(r.rec, &rec_all[r.rec_start as usize..r.rec_end as usize]);
        let mut want_idx = Vec::new();
        for b in start..start + count {
            want_idx.extend_from_slice(&(idx_at(b) - r.rec_start).to_le_bytes());
        }
        assert_eq!(r.idx, want_idx);

        let bytes = g.bytes(g.tensors.get(base.name).unwrap());
        let ks = KlsbSlice::resolve(&k, &g, bytes).unwrap();
        assert_eq!(crate::backend::klsb_slice_geometry(&ks, 8, 256).unwrap(), (0, nblocks));
        assert!(crate::backend::klsb_slice_geometry(&ks, 1, 30).is_err());
        assert!(crate::backend::klsb_slice_geometry(&ks, 64, 256).is_err());
        assert!(k.validated_block_range(e, 0, 0).is_err());
        assert!(k.validated_block_range(e, nblocks, 1).is_err());

        let raw = std::fs::read(&base.klsb_path).unwrap();
        let rec_off = e.rec_off as usize;
        let b3 = idx_at(3) as usize;
        let mut bad = raw;
        bad[rec_off + b3] ^= 1;
        let path = std::env::temp_dir().join(format!("strata-range-{}-bad.klsb", std::process::id()));
        std::fs::write(&path, &bad).unwrap();
        let kb = Klsb::open(&path).unwrap();
        kb.validate_metadata_against(&g).unwrap();
        let eb = kb.get(base.name).unwrap();
        let err = kb.validated_block_range(eb, 2, 3).unwrap_err().to_string();
        assert!(err.contains("malformed record framing") && err.contains(base.name), "{err}");
        let err = kb.validated_block_range(eb, 4, 2).unwrap_err().to_string();
        assert!(err.contains("malformed record framing") && err.contains(base.name), "neighbor check: {err}");
        assert!(kb.validated_block_range(eb, 0, nblocks).is_err());
        let msg = catch_panic_message(|| { let _ = kb.block_offset(eb, 3); });
        assert!(msg.contains("malformed record framing") && msg.contains(base.name), "block_offset panic: {msg}");
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&base.klsb_path);
        let _ = std::fs::remove_file(&base.gguf_path);
    }

    #[test]
    fn real_sidecar_decodes_bounded_rows() {
        let Ok(p) = std::env::var("KLSB_PATH") else { return };
        if p.is_empty() { return; }
        let klsb_path = PathBuf::from(p);
        let k = Klsb::open(&klsb_path).unwrap();
        assert!(k.len() > 0);
        let e = k.get("blk.27.hc_ffn_up.weight").expect("entry blk.27.hc_ffn_up.weight");
        assert_eq!(e.dims, vec![256, 8192]);
        assert_eq!(e.nblocks, 8192);

        let dir = klsb_path.parent().unwrap_or(Path::new("."));
        let mut guess = klsb_path.file_name().and_then(|s| s.to_str()).unwrap_or("").to_owned();
        guess = guess.replace("engram.v2.klsb", "Q4_0.gguf");
        let gguf_path = [dir.join(&guess), dir.join("Qwen4-35B-A3B-Q4_0.gguf")]
            .into_iter().find(|p| p.exists());
        let Some(gguf_path) = gguf_path else { return };
        let g = Gguf::head(&gguf_path).unwrap();
        let t = std::time::Instant::now();
        k.validate_against(&g).unwrap();
        let dt = t.elapsed();
        if std::env::var_os("KLSB_FULL_VALIDATE").is_some() {
            eprintln!("KLSB_FULL_VALIDATE=1: full validation of {} took {dt:?}", klsb_path.display());
        } else {
            assert!(
                dt < std::time::Duration::from_secs(2),
                "default metadata validation of {} took {dt:?} (expected milliseconds, no deep scan)",
                klsb_path.display()
            );
            eprintln!("default metadata validation of {} took {dt:?}", klsb_path.display());
        }
        let t = g.tensors.get(&e.name).unwrap();
        let q4 = g.bytes(t);

        let base = k.mmap.as_ptr() as usize;
        let map_end = base + k.mmap.len();
        let mut prev = 0u64;
        for b in 0..e.nblocks {
            let off = k.idx_at(e, b).expect("idx in range");
            assert!(off >= prev, "record offset {b} not monotonic: {off} < {prev}");
            assert!(off <= e.rec_bytes);
            let rec = k.block_offset(e, b).expect("record in bounds");
            assert!(rec.len() >= REC_FIXED);
            let start = rec.as_ptr() as usize;
            let end = start + rec.len();
            assert!(start >= base && end <= map_end);
            prev = off;
        }

        let row_elems = e.dims[0] as usize;
        let row_bytes = row_elems / 32 * 18;
        let mut bits = vec![0u16; row_elems];
        let mut f32s = vec![0f32; row_elems];
        for row in [0u64, 1, 4096, 8191] {
            let elem0 = row * row_elems as u64;
            k.reconstruct_bf16_bits(e, q4, elem0, &mut bits);
            k.reconstruct_f32(e, q4, elem0, &mut f32s);
            let rq = &q4[row as usize * row_bytes..(row as usize + 1) * row_bytes];
            for p in 0..row_elems {
                let gi = p / 32;
                let pp = p % 32;
                let qb = &rq[gi * 18..(gi + 1) * 18];
                let d = half::f16::from_le_bytes([qb[0], qb[1]]).to_f32();
                let qn = if pp < 16 { qb[2 + pp] & 0x0f } else { qb[2 + pp - 16] >> 4 };
                let q = qn as f32 - 8.0;
                let lo = bf16_bits_to_f32(bf16_ceil_bits((q - 0.5) * d));
                let hi = bf16_bits_to_f32(bf16_floor_bits((q + 0.5) * d));
                let v = bf16_bits_to_f32(bits[p]);
                assert_eq!(f32s[p], v);
                assert!(v >= lo && v <= hi, "row {row} elem {p}: {v} not in [{lo}, {hi}] (bits {:#06x})", bits[p]);
            }
        }
    }

    fn brute_exact(row: &[f32], x: &[f32], scale: f32) -> f32 {
        let xr: Vec<f32> = x.iter().map(|&v| bf16_bits_to_f32(bf16_round_f32_bits(v))).collect();
        let acc: Vec<f32> = (0..32).map(|p| {
            let mut a = 0f32;
            for g in 0..row.len() / 32 {
                let m = row[g * 32 + p] * xr[g * 32 + p];
                a = a + m;
            }
            a
        }).collect();
        let c: Vec<f32> = (0..8).map(|k| (acc[k] + acc[16 + k]) + (acc[8 + k] + acc[24 + k])).collect();
        let (g0, g1, g2, g3) = (c[0] + c[4], c[1] + c[5], c[2] + c[6], c[3] + c[7]);
        ((g0 + g2) + (g1 + g3)) * scale
    }

    #[test]
    fn exact_dot_matches_brute_and_rounds_activations() {
        let s = build_synthetic("exact_dot");
        let k = Klsb::open(&s.klsb_path).unwrap();
        let g = Gguf::open(&s.gguf_path).unwrap();
        let entry = k.get(s.name).unwrap();
        let q4 = g.bytes(g.tensors.get(s.name).unwrap());
        let cols = 256usize;
        let x: Vec<f32> = (0..cols).map(|i| ((i * 37 % 211) as f32 - 105.0) * 0.0137).collect();
        let scale = 0.75f32;

        // Activation rounding follows ggml_compute_fp32_to_bf16 (RNE).
        let xr = bf16_round_vec(&x);
        for (i, (&raw, &got)) in x.iter().zip(&xr).enumerate() {
            let want = bf16_bits_to_f32(bf16_round_f32_bits(raw));
            assert_eq!(got.to_bits(), want.to_bits(), "activation {i}");
        }

        for row in 0..2usize {
            let w: Vec<f32> = s.targets[row * cols..(row + 1) * cols].iter().map(|&b| bf16_bits_to_f32(b)).collect();
            let elem0 = (row * cols) as u64;
            let got = k.exact_dot_f32(entry, q4, elem0, cols, &x, scale);
            let want = brute_exact(&w, &x, scale);
            assert_eq!(got.to_bits(), want.to_bits(), "row {row}: {got} vs {want}");
            // Direct row dot helper matches too, and a non-BF16-rounded activation would differ.
            let unscaled = exact_dot_row(&w, &xr);
            assert_eq!(unscaled.to_bits(), brute_exact(&w, &x, 1.0).to_bits());
            assert_eq!(got.to_bits(), (unscaled * scale).to_bits());
            let unrounded = exact_dot_row(&w, &x) * scale;
            assert_ne!(unrounded.to_bits(), got.to_bits(), "expected BF16 rounding of x to matter");
        }

        // The lossy Q8_K / Q4_0 path over the same bytes and activations must differ.
        let row_bytes = cols / 32 * 18;
        let dot = crate::cpu_moe::int_dot(crate::quant::GgmlType::Q4_0).unwrap();
        let xq = crate::cpu_moe::quantize_q8k(&x);
        let lossy = dot(&q4[..row_bytes], &xq) * scale;
        let exact = k.exact_dot_f32(entry, q4, 0, cols, &x, scale);
        assert_ne!(lossy.to_bits(), exact.to_bits(), "lossy and exact dots unexpectedly equal");

        let mut full = vec![0f32; cols];
        let mut cached = vec![0f32; cols];
        k.reconstruct_f32(entry, q4, 0, &mut full);
        k.reconstruct_f32_cached(entry, q4, 0, &mut cached);
        assert_eq!(cached, full);

        let _ = std::fs::remove_file(&s.klsb_path);
        let _ = std::fs::remove_file(&s.gguf_path);
    }

    #[test]
    fn exact_dot_tree_order_is_the_reference_tree() {
        let mut row = vec![0f32; 32];
        row[0] = 16777216.0; // 2^24
        row[1] = 9.5367431640625e-7; // 2^-20
        row[2] = -16777216.0;
        let x = vec![1f32; 32];
        let got = exact_dot_row(&row, &x);
        assert_eq!(got.to_bits(), (9.5367431640625e-7f32).to_bits());
        let sequential: f32 = row.iter().zip(&x).fold(0f32, |a, (&w, &xv)| a + w * xv);
        assert_eq!(sequential.to_bits(), 0f32.to_bits());
        assert_ne!(got.to_bits(), sequential.to_bits());
    }

    #[test]
    fn subview_offsets_and_non_256_rows_are_exact() {
        let s = build_synthetic_dims("exact_view", &[128, 4]);
        let k = Klsb::open(&s.klsb_path).unwrap();
        let g = Gguf::open(&s.gguf_path).unwrap();
        k.validate_against(&g).unwrap();
        let entry = k.get(s.name).unwrap();
        assert_eq!(entry.dims, vec![128, 4]);
        let bytes = g.bytes(g.tensors.get(s.name).unwrap());
        let cols = 128usize;
        let row_bytes = cols / 32 * 18; // 72: two rows per 256-element sidecar block
        let view_bytes = &bytes[row_bytes..]; // rows 1..4 of the tensor
        let ks = KlsbSlice::resolve(&k, &g, view_bytes).expect("row-aligned subview matches");
        assert_eq!(ks.elem_base, cols as u64);

        // Reconstruction of the view's rows uses elem0 = 128 + r * 128.
        let mut buf = vec![0f32; cols];
        for r in 0..3usize {
            ks.reconstruct_row_f32(r, cols, &mut buf);
            let base = (1 + r) * cols;
            let want: Vec<f32> = s.targets[base..base + cols].iter().map(|&b| bf16_bits_to_f32(b)).collect();
            assert_eq!(buf, want, "view row {r}");
        }

        let xs: Vec<Vec<f32>> = (0..3).map(|t| {
            (0..cols).map(|i| ((i * 29 + t * 17) % 101) as f32 * 0.021 - 1.0).collect()
        }).collect();
        let scale = 1.25f32;
        let mut y = vec![0f32; 3];
        ks.exact_matvec(3, cols, &xs[0], &mut y, scale);
        for r in 0..3usize {
            let base = (1 + r) * cols;
            let w: Vec<f32> = s.targets[base..base + cols].iter().map(|&b| bf16_bits_to_f32(b)).collect();
            let want = brute_exact(&w, &xs[0], scale);
            assert_eq!(y[r].to_bits(), want.to_bits(), "matvec row {r}");
            let want_k = k.exact_dot_f32(entry, bytes, base as u64, cols, &xs[0], scale);
            assert_eq!(y[r].to_bits(), want_k.to_bits(), "exact_dot_f32 row {r}");
        }

        let xrefs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
        let ys = ks.exact_matmul(3, cols, &xrefs, scale);
        for (t, x) in xs.iter().enumerate() {
            let mut yt = vec![0f32; 3];
            ks.exact_matvec(3, cols, x, &mut yt, scale);
            for (r, (&got, &want)) in ys[t].iter().zip(&yt).enumerate() {
                assert_eq!(got.to_bits(), want.to_bits(), "matmul t={t} r={r}");
            }
        }

        let _ = std::fs::remove_file(&s.klsb_path);
        let _ = std::fs::remove_file(&s.gguf_path);
    }

    fn mix64(mut z: u64) -> u64 {
        z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    struct Varied {
        klsb_path: PathBuf,
        gguf_path: PathBuf,
        name: &'static str,
        q4: Vec<u8>,
        targets: Vec<u16>,
    }

    fn build_varied(tag: &str, dims: &[u64], seed: u64) -> Varied {
        let name = "blk.0.test.weight";
        let n_elems = dims.iter().product::<u64>() as usize;
        assert_eq!(n_elems % 32, 0);
        let nq4 = n_elems / 32;
        let scales: [u16; 16] = [
            0x3c00, 0xbc00, 0x3e00, 0xbe00, 0x0000, 0x8000, 0x0001, 0x8001,
            0x03ff, 0x0400, 0x8400, 0x7bff, 0xfbff, 0x3800, 0xb800, 0x3c01,
        ];
        let mut q4 = vec![0u8; nq4 * 18];
        let mut rng = seed.wrapping_mul(0x9e37_79b9) | 1;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for b in 0..nq4 {
            let s = scales[(b * 7 + seed as usize) % scales.len()];
            q4[b * 18..b * 18 + 2].copy_from_slice(&s.to_le_bytes());
            for j in 0..16 {
                q4[b * 18 + 2 + j] = (next() & 0xff) as u8;
            }
        }
        let nblocks = n_elems.div_ceil(256);
        let specials: [u16; 12] = [
            0x0000, 0x8000, 0x0001, 0x807f, 0x7f80, 0xff80,
            0x7fc0, 0xffc1, 0x7f81, 0x3f80, 0xbf80, 0x03ff,
        ];
        let mut targets = vec![0u16; n_elems];
        let mut recs = Vec::with_capacity(nblocks);
        for blk in 0..nblocks {
            let blk_start = blk * 256;
            let blk_len = (n_elems - blk_start).min(256);
            let mut bmp = [0u8; 32];
            let mut lo = [0u8; 256];
            let mut pool = Vec::new();
            for local in 0..blk_len {
                let global = blk_start + local;
                let qblk = global / 32;
                let p = global % 32;
                let qb = &q4[qblk * 18..qblk * 18 + 18];
                let d = half::f16::from_le_bytes([qb[0], qb[1]]).to_f32();
                let qn = if p < 16 { qb[2 + p] & 0x0f } else { qb[2 + p - 16] >> 4 };
                let anchor = bf16_ceil_bits(((qn as f32 - 8.0) - 0.5) * d);
                let h = mix64((global as u64) ^ seed ^ 0x1234_5678_9abc_def0);
                let forced = local == 0 || local == blk_len - 1 || (local % 16 == 0 && local != 0);
                let escaped = forced || (h % 100) < 12;
                if escaped {
                    bmp[local >> 3] |= 1 << (7 - (local & 7));
                    let target = if global % 29 == 0 {
                        specials[(global / 29) % specials.len()]
                    } else {
                        let r = (h >> 32) as u16;
                        if (h >> 16) & 1 != 0 { r | 0x8000 } else { r & 0x7fff }
                    };
                    pool.extend_from_slice(&target.to_le_bytes());
                    targets[global] = target;
                } else {
                    let delta = ((h >> 8) % 220) as u8;
                    lo[local] = delta;
                    let mask: i32 = if anchor >> 15 != 0 { -1 } else { 0 };
                    let bits = (anchor as i32 + ((delta as i32 ^ mask) - mask)) as u16;
                    targets[global] = bits;
                }
            }
            let mut rec = Vec::with_capacity(REC_FIXED + pool.len());
            rec.extend_from_slice(&bmp);
            rec.extend_from_slice(&lo);
            rec.extend_from_slice(&pool);
            recs.push(rec);
        }
        write_varied_files(tag, name, dims, q4, targets, &recs)
    }

    fn write_varied_files(
        tag: &str,
        name: &'static str,
        dims: &[u64],
        q4: Vec<u8>,
        targets: Vec<u16>,
        recs: &[Vec<u8>],
    ) -> Varied {
        let n_elems = dims.iter().product::<u64>() as usize;
        let nblocks = recs.len();
        let mut rec_stream = Vec::new();
        let mut idx = Vec::with_capacity(nblocks);
        for rec in recs {
            idx.push(rec_stream.len() as u64);
            rec_stream.extend_from_slice(rec);
        }
        let rec_bytes = rec_stream.len() as u64;
        let entry_len = 4 + 8 + 8 * dims.len() + 48 + name.len();
        let data_off = align_up(HEADER_BYTES + entry_len, 256);
        let rec_off = align_up(data_off, 8);
        let idx_off = align_up(rec_off + rec_stream.len(), 8);
        let total = idx_off + nblocks * 8;
        let mut file = vec![0u8; total];
        {
            let mut w = &mut file[..];
            w.write_all(MAGIC).unwrap();
            w.write_all(&VERSION.to_le_bytes()).unwrap();
            w.write_all(&1u32.to_le_bytes()).unwrap();
            w.write_all(&(data_off as u64).to_le_bytes()).unwrap();
            w.write_all(&(name.len() as u16).to_le_bytes()).unwrap();
            w.write_all(&[dims.len() as u8, 0]).unwrap();
            w.write_all(&(n_elems as u64).to_le_bytes()).unwrap();
            for &d in dims {
                w.write_all(&d.to_le_bytes()).unwrap();
            }
            w.write_all(&(rec_off as u64).to_le_bytes()).unwrap();
            w.write_all(&(idx_off as u64).to_le_bytes()).unwrap();
            w.write_all(&0u64.to_le_bytes()).unwrap();
            w.write_all(&0u64.to_le_bytes()).unwrap();
            w.write_all(&rec_bytes.to_le_bytes()).unwrap();
            w.write_all(&0u64.to_le_bytes()).unwrap();
            w.write_all(name.as_bytes()).unwrap();
        }
        file[rec_off..rec_off + rec_stream.len()].copy_from_slice(&rec_stream);
        for (b, off) in idx.iter().enumerate() {
            file[idx_off + b * 8..idx_off + b * 8 + 8].copy_from_slice(&off.to_le_bytes());
        }
        let dir = std::env::temp_dir();
        let klsb_path = dir.join(format!("strata-varied-{}-{tag}.klsb", std::process::id()));
        let gguf_path = dir.join(format!("strata-varied-{}-{tag}.gguf", std::process::id()));
        std::fs::write(&klsb_path, &file).unwrap();
        write_test_gguf(&gguf_path, name, dims, &q4);
        Varied { klsb_path, gguf_path, name, q4, targets }
    }

    fn t_lex16(u: u16) -> i32 {
        if u & 0x8000 != 0 { -1 - (u & 0x7fff) as i32 } else { (u & 0x7fff) as i32 }
    }

    fn t_lex_to_u16(l: i32) -> u16 {
        if l < 0 { 0x8000 | (-1 - l) as u16 } else { l as u16 }
    }

    fn out_of_window_target(ll: i32, local: usize) -> u16 {
        let mut cand = ll - 1 - (local as i32 % 7);
        if cand < -32768 {
            cand = ll + 300 + (local as i32 % 7);
        }
        if cand > 32767 {
            cand = ll - 300 - (local as i32 % 7);
        }
        t_lex_to_u16(cand)
    }

    pub(crate) fn v4_make_q4_and_targets(dims: &[u64], seed: u64) -> (Vec<u8>, Vec<u16>) {
        let n_elems = dims.iter().product::<u64>() as usize;
        assert_eq!(n_elems % 32, 0);
        let nq4 = n_elems / 32;
        let scales: [u16; 16] = [
            0x3c00, 0xbc00, 0x3e00, 0xbe00, 0x0000, 0x8000, 0x0001, 0x8001,
            0x3800, 0xb800, 0x3c01, 0x0400, 0x8400, 0x3f00, 0xbf00, 0x2c00,
        ];
        let specials: [u16; 14] = [
            0x0000, 0x8000, 0x0001, 0x807f, 0x7f80, 0xff80,
            0x7fc0, 0xffc1, 0x7f81, 0x3f80, 0xbf80, 0x03ff, 0x007f, 0xffff,
        ];
        let mut q4 = vec![0u8; nq4 * 18];
        let mut rng = seed.wrapping_mul(0x9e37_79b9) | 1;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut targets = vec![0u16; n_elems];
        for gidx in 0..nq4 {
            let block = gidx / 8;
            let pattern = block % 4;
            let s = if pattern == 0 { 0x3c00 } else { scales[(gidx * 5 + seed as usize) % scales.len()] };
            q4[gidx * 18..gidx * 18 + 2].copy_from_slice(&s.to_le_bytes());
            let mut qns = [0u8; 32];
            for local32 in 0..32usize {
                let local = (gidx * 32 + local32) % 256;
                let qn = match pattern {
                    0 => {
                        let mut v = (gidx * 7 + local32 * 3 + seed as usize) % 15;
                        if v >= 8 { v += 1; }
                        v as u8
                    }
                    1 => 8u8,
                    2 => ((local32 + gidx * 3) % 16) as u8,
                    _ => (next() % 16) as u8,
                };
                qns[local32] = qn;
                if local32 < 16 {
                    q4[gidx * 18 + 2 + local32] = (q4[gidx * 18 + 2 + local32] & 0xf0) | qn;
                } else {
                    q4[gidx * 18 + 2 + local32 - 16] = (q4[gidx * 18 + 2 + local32 - 16] & 0x0f) | (qn << 4);
                }
                let q = qn as i32 - 8;
                let global = gidx * 32 + local32;
                let h = mix64((global as u64) ^ seed ^ 0x5117_c0de);
                let d = half::f16::from_le_bytes([q4[gidx * 18], q4[gidx * 18 + 1]]).to_f32();
                let ll = t_lex16(bf16_ceil_bits(((qn as f32 - 8.0) - 0.5) * d));
                let target = if q == 0 {
                    if (pattern == 1 || pattern == 2) && local % 5 == 0 {
                        let delta = ((local * 11) % 200) as i32;
                        t_lex_to_u16(ll.saturating_add(delta).min(32767))
                    } else if (h & 3) == 0 {
                        specials[(h as usize >> 4) % specials.len()]
                    } else {
                        let r = (h >> 32) as u16;
                        if (h >> 16) & 1 != 0 { r | 0x8000 } else { r & 0x7fff }
                    }
                } else if pattern == 0 {
                    let mut delta = ((local * 13 + gidx * 7) % 240) as i32;
                    if ll.saturating_add(delta) > 32767 { delta = (32767 - ll).max(0); }
                    t_lex_to_u16(ll + delta)
                } else if pattern == 2 && local % 4 == 0 {
                    out_of_window_target(ll, local)
                } else if pattern == 3 && (h & 7) == 0 {
                    out_of_window_target(ll, local)
                } else {
                    let mut delta = ((h >> 8) % 235) as i32;
                    if ll.saturating_add(delta) > 32767 { delta = (32767 - ll).max(0); }
                    t_lex_to_u16(ll + delta)
                };
                targets[global] = target;
            }
        }
        (q4, targets)
    }

    fn compact_pool_bytes(values: &[u16]) -> Vec<u8> {
        if values.is_empty() {
            return Vec::new();
        }
        let n = values.len();
        let mut base = 0x7fu32;
        let mut max_hi = 0u32;
        for &v in values {
            let hi7 = ((v >> 8) & 0x7f) as u32;
            base = base.min(hi7);
            max_hi = max_hi.max(hi7);
        }
        let width = if max_hi == base { 0 } else { (max_hi - base).ilog2() as usize + 1 };
        let base = base as u8;
        let sign_len = n.div_ceil(8);
        let hi_len = (n * width).div_ceil(8);
        debug_assert_eq!(compact_pool_payload_len(n, width), 3 + sign_len + hi_len + n);
        let mut out = Vec::with_capacity(compact_pool_payload_len(n, width));
        out.extend_from_slice(&compact_pool_header(n, width, base));
        let mut signs = vec![0u8; sign_len];
        for (i, &v) in values.iter().enumerate() {
            if (v >> 15) & 1 != 0 {
                signs[i >> 3] |= 1u8 << (i & 7);
            }
        }
        out.extend_from_slice(&signs);
        let mut hi = vec![0u8; hi_len];
        if width > 0 {
            for (i, &v) in values.iter().enumerate() {
                let delta = (((v >> 8) & 0x7f) as u32 - base as u32) as u32;
                let bit = i * width;
                let mut shifted = delta << (bit & 7);
                let mut b = bit >> 3;
                while shifted != 0 {
                    hi[b] |= shifted as u8;
                    shifted >>= 8;
                    b += 1;
                }
            }
        }
        out.extend_from_slice(&hi);
        out.extend(values.iter().map(|&v| (v & 0xff) as u8));
        out
    }

    pub(crate) fn v4_encode_records(
        q4: &[u8],
        n_elems: usize,
        targets: &[u16],
        bitmap_mode: bool,
        compact_pool: bool,
    ) -> Vec<Vec<u8>> {
        let nblocks = n_elems.div_ceil(256);
        let mut recs = Vec::with_capacity(nblocks);
        for blk in 0..nblocks {
            let blk_start = blk * 256;
            let real = (n_elems - blk_start).min(256);
            let mut esc_bmp = [0u8; 32];
            let mut exc_pos = Vec::new();
            let mut lo_compact = Vec::new();
            let mut pool_vals = Vec::new();
            for local in 0..256usize {
                if local >= real {
                    lo_compact.push(0);
                    continue;
                }
                let global = blk_start + local;
                let qblk = global / 32;
                let p = global % 32;
                let qb = &q4[qblk * 18..(qblk + 1) * 18];
                let qn = if p < 16 { qb[2 + p] & 0x0f } else { qb[2 + p - 16] >> 4 };
                let d = half::f16::from_le_bytes([qb[0], qb[1]]).to_f32();
                let anchor = bf16_ceil_bits(((qn as f32 - 8.0) - 0.5) * d);
                let ll = t_lex16(anchor);
                let target = targets[global];
                let off = t_lex16(target) - ll;
                let is_q0 = qn == 8;
                let out = off < 0 || off > 255;
                let cross = (anchor >> 15) != 0 && (off as u32 > (anchor & 0x7fff) as u32);
                let bad = out || cross;
                let esc = if bitmap_mode { bad } else { is_q0 || bad };
                if esc {
                    esc_bmp[local >> 3] |= 1u8 << (7 - (local & 7));
                    if !bitmap_mode && !is_q0 && bad {
                        exc_pos.push(local as u8);
                    }
                    pool_vals.push(target);
                } else {
                    lo_compact.push((off & 0xff) as u8);
                }
            }
            let mut rec = Vec::new();
            if bitmap_mode {
                rec.extend_from_slice(&esc_bmp);
                rec.extend_from_slice(&lo_compact);
            } else {
                rec.extend_from_slice(&exc_pos);
                rec.extend_from_slice(&lo_compact);
            }
            if compact_pool {
                rec.extend_from_slice(&compact_pool_bytes(&pool_vals));
            } else {
                for v in &pool_vals {
                    rec.extend_from_slice(&v.to_le_bytes());
                }
            }
            recs.push(rec);
        }
        recs
    }

    fn v2_encode_records(q4: &[u8], n_elems: usize, targets: &[u16]) -> Vec<Vec<u8>> {
        let nblocks = n_elems.div_ceil(256);
        let mut recs = Vec::with_capacity(nblocks);
        for blk in 0..nblocks {
            let blk_start = blk * 256;
            let real = (n_elems - blk_start).min(256);
            let mut bmp = [0u8; 32];
            let mut lo = [0u8; 256];
            let mut pool = Vec::new();
            for local in 0..real {
                let global = blk_start + local;
                let qblk = global / 32;
                let p = global % 32;
                let qb = &q4[qblk * 18..(qblk + 1) * 18];
                let qn = if p < 16 { qb[2 + p] & 0x0f } else { qb[2 + p - 16] >> 4 };
                let d = half::f16::from_le_bytes([qb[0], qb[1]]).to_f32();
                let anchor = bf16_ceil_bits(((qn as f32 - 8.0) - 0.5) * d);
                let ll = t_lex16(anchor);
                let target = targets[global];
                let off = t_lex16(target) - ll;
                let out = off < 0 || off > 255;
                let cross = (anchor >> 15) != 0 && (off as u32 > (anchor & 0x7fff) as u32);
                lo[local] = (off & 0xff) as u8;
                if out || cross {
                    bmp[local >> 3] |= 1u8 << (7 - (local & 7));
                    pool.extend_from_slice(&target.to_le_bytes());
                }
            }
            let mut rec = Vec::with_capacity(REC_FIXED + pool.len());
            rec.extend_from_slice(&bmp);
            rec.extend_from_slice(&lo);
            rec.extend_from_slice(&pool);
            recs.push(rec);
        }
        recs
    }

    pub(crate) struct V4Fixture {
        pub(crate) klsb_path: PathBuf,
        pub(crate) gguf_path: PathBuf,
        pub(crate) name: &'static str,
        pub(crate) q4: Vec<u8>,
        pub(crate) targets: Vec<u16>,
        pub(crate) recs: Vec<Vec<u8>>,
        pub(crate) idx_width: u8,
        pub(crate) bitmap_mode: bool,
        pub(crate) compact_pool: bool,
    }

    fn build_v4_fixture(
        tag: &str,
        dims: &[u64],
        seed: u64,
        bitmap_mode: bool,
        force_idx_width: Option<u8>,
        compact_pool: bool,
    ) -> V4Fixture {
        let (q4, targets) = v4_make_q4_and_targets(dims, seed);
        let n_elems = dims.iter().product::<u64>() as usize;
        let recs = v4_encode_records(&q4, n_elems, &targets, bitmap_mode, compact_pool);
        write_v4_files(tag, "blk.0.test.weight", dims, q4, targets, recs,
                       bitmap_mode, force_idx_width, compact_pool, VERSION_V4,
                       u64::from(bitmap_mode) | if compact_pool { V4_FLAG_COMPACT_POOL } else { 0 })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn write_v4_files(
        tag: &str,
        name: &'static str,
        dims: &[u64],
        q4: Vec<u8>,
        targets: Vec<u16>,
        recs: Vec<Vec<u8>>,
        bitmap_mode: bool,
        force_idx_width: Option<u8>,
        compact_pool: bool,
        version: u32,
        entry_flags: u64,
    ) -> V4Fixture {
        let n_elems = dims.iter().product::<u64>() as usize;
        let nblocks = recs.len();
        let mut rec_stream = Vec::new();
        let mut idx = Vec::with_capacity(nblocks);
        for rec in &recs {
            idx.push(rec_stream.len() as u64);
            rec_stream.extend_from_slice(rec);
        }
        let rec_bytes = rec_stream.len() as u64;
        let idx_width = force_idx_width.unwrap_or_else(|| v4_idx_width_for(rec_bytes));
        assert!(idx_width == 4 || idx_width == 8);
        let entry_len = 4 + 8 + 8 * dims.len() + 48 + name.len();
        let data_off = align_up(HEADER_BYTES + entry_len, 256);
        let rec_off = align_up(data_off, 8);
        let idx_off = align_up(rec_off + rec_stream.len(), 8);
        let total = idx_off + nblocks * idx_width as usize;
        let mut file = vec![0u8; total];
        let flags = entry_flags;
        {
            let mut w = &mut file[..];
            w.write_all(MAGIC).unwrap();
            w.write_all(&version.to_le_bytes()).unwrap();
            w.write_all(&1u32.to_le_bytes()).unwrap();
            w.write_all(&(data_off as u64).to_le_bytes()).unwrap();
            w.write_all(&(name.len() as u16).to_le_bytes()).unwrap();
            w.write_all(&[dims.len() as u8, 0]).unwrap();
            w.write_all(&(n_elems as u64).to_le_bytes()).unwrap();
            for &d in dims { w.write_all(&d.to_le_bytes()).unwrap(); }
            w.write_all(&(rec_off as u64).to_le_bytes()).unwrap();
            w.write_all(&(idx_off as u64).to_le_bytes()).unwrap();
            w.write_all(&(idx_width as u64).to_le_bytes()).unwrap();
            w.write_all(&flags.to_le_bytes()).unwrap();
            w.write_all(&rec_bytes.to_le_bytes()).unwrap();
            w.write_all(&0u64.to_le_bytes()).unwrap();
            w.write_all(name.as_bytes()).unwrap();
        }
        file[rec_off..rec_off + rec_stream.len()].copy_from_slice(&rec_stream);
        for (b, &off) in idx.iter().enumerate() {
            let at = idx_off + b * idx_width as usize;
            if idx_width == 4 {
                file[at..at + 4].copy_from_slice(&(off as u32).to_le_bytes());
            } else {
                file[at..at + 8].copy_from_slice(&off.to_le_bytes());
            }
        }
        let dir = std::env::temp_dir();
        let klsb_path = dir.join(format!("strata-v4-{}-{tag}.klsb", std::process::id()));
        let gguf_path = dir.join(format!("strata-v4-{}-{tag}.gguf", std::process::id()));
        std::fs::write(&klsb_path, &file).unwrap();
        write_test_gguf(&gguf_path, name, dims, &q4);
        V4Fixture {
            klsb_path, gguf_path, name, q4, targets, recs, idx_width,
            bitmap_mode, compact_pool,
        }
    }

    fn v6_encode_records(q4: &[u8], n_elems: usize, targets: &[u16]) -> Vec<Vec<u8>> {
        let nblocks = n_elems.div_ceil(256);
        let mut recs = Vec::with_capacity(nblocks);
        for blk in 0..nblocks {
            let blk_start = blk * 256;
            let real = (n_elems - blk_start).min(256);
            let mut exc_pos = Vec::new();
            let mut lo_bits: Vec<(u32, usize)> = Vec::new();
            let mut pool_vals = Vec::new();
            for local in 0..256usize {
                if local >= real {
                    lo_bits.push((0, 8));
                    continue;
                }
                let global = blk_start + local;
                let qblk = global / 32;
                let p = global % 32;
                let qb = &q4[qblk * 18..(qblk + 1) * 18];
                let qn = if p < 16 { qb[2 + p] & 0x0f } else { qb[2 + p - 16] >> 4 };
                let d = half::f16::from_le_bytes([qb[0], qb[1]]).to_f32();
                let anchor = bf16_ceil_bits(((qn as f32 - 8.0) - 0.5) * d);
                let ll = t_lex16(anchor);
                let target = targets[global];
                let off = t_lex16(target) - ll;
                let is_q0 = qn == 8;
                let w = V6_QWIDTH[qn as usize];
                let out = off < 0 || off > 255;
                let cross = (anchor >> 15) != 0 && (off as u32 > (anchor & 0x7fff) as u32);
                let overflow = !is_q0 && off >= (1i32 << w);
                let esc = is_q0 || out || cross || overflow;
                if esc {
                    if !is_q0 {
                        exc_pos.push(local as u8);
                    }
                    pool_vals.push(target);
                } else {
                    lo_bits.push(((off & 0xff) as u32, w));
                }
            }
            let total_bits: usize = lo_bits.iter().map(|b| b.1).sum();
            let mut packed = vec![0u8; total_bits.div_ceil(8)];
            let mut bitpos = 0usize;
            for &(v, w) in &lo_bits {
                for j in 0..w {
                    if (v >> j) & 1 == 1 {
                        packed[bitpos >> 3] |= 1u8 << (bitpos & 7);
                    }
                    bitpos += 1;
                }
            }
            let mut rec = Vec::new();
            rec.extend_from_slice(&(exc_pos.len() as u16).to_le_bytes());
            rec.extend_from_slice(&exc_pos);
            rec.extend_from_slice(&packed);
            rec.extend_from_slice(&compact_pool_bytes(&pool_vals));
            recs.push(rec);
        }
        recs
    }

    /// Canonical BF16 source adapter (§2.6): native BF16 bits through
    /// `exact_dot_row_bf16_canonical{,_bits}` are bit-identical to the f32-widened row through
    /// `exact_dot_row`, on random rows and on BF16 edge bits (subnormals, ±0, infinities,
    /// NaNs — both sides widen identically and run the identical op sequence).
    #[test]
    fn bf16_canonical_dot_matches_exact_dot_row_bits() {
        let mut seed = 0x2545_f491u64;
        let mut next = move || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (seed >> 33) as u32 };
        let edge: [u16; 12] = [0x0000, 0x8000, 0x0001, 0x8001, 0x007f, 0x3f80, 0xbf80, 0x7f80, 0xff80, 0x7fc0, 0xffc0, 0x3d00];
        for rows in [32usize, 256, 2048] {
            for trial in 0..8 {
                let bits: Vec<u16> = (0..rows).map(|i| if trial == 7 { edge[i % edge.len()] } else { (next() >> 8) as u16 }).collect();
                let xraw: Vec<f32> = (0..rows).map(|i| ((next() % 2000) as f32) / 500.0 - 2.0 + (i % 5) as f32 * 0.001).collect();
                let xb: Vec<f32> = xraw.iter().map(|&v| bf16_bits_to_f32(bf16_round_f32_bits(v))).collect();
                let wide: Vec<f32> = bits.iter().map(|&b| bf16_bits_to_f32(b)).collect();
                // Scalar reference: the canonical adapter is defined by the scalar op sequence.
                // (`exact_dot_row`'s AVX2 path is separately proven bit-equal on finite rows —
                // NaN payload propagation between packed/scalar ops is platform behavior, not
                // adapter behavior, so it is not compared here.)
                let want = exact_dot_row_scalar(&wide, &xb);
                let got_bits = exact_dot_row_bf16_canonical_bits(&bits, &xb);
                assert_eq!(got_bits.to_bits(), want.to_bits(), "bits rows={rows} trial={trial}");
                let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
                let got_bytes = exact_dot_row_bf16_canonical(&bytes, &xb);
                assert_eq!(got_bytes.to_bits(), want.to_bits(), "bytes rows={rows} trial={trial}");
                if trial < 7 {
                    // Finite-valued rows (no inf/NaN bit patterns): AVX2 path must agree too.
                    let finite: Vec<u16> = bits.iter().map(|b| b & 0x007f | (b & 0x8000) | ((((b >> 7) & 0x7f).min(0xfe)) << 7)).collect();
                    let wide_f: Vec<f32> = finite.iter().map(|&b| bf16_bits_to_f32(b)).collect();
                    assert_eq!(exact_dot_row_bf16_canonical_bits(&finite, &xb).to_bits(), exact_dot_row(&wide_f, &xb).to_bits(), "avx2 finite rows={rows} trial={trial}");
                }
            }
        }
        // Whole-tensor matvec: canonical BF16 == per-row exact_dot_row over widened rows, scale after tree.
        let (rows, cols) = (5usize, 256usize);
        let bits: Vec<u16> = (0..rows * cols).map(|_| (next() >> 8) as u16).collect();
        let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        let x: Vec<f32> = (0..cols).map(|i| ((next() % 1600) as f32) / 400.0 - 2.0 + (i % 3) as f32 * 0.01).collect();
        let xb: Vec<f32> = x.iter().map(|&v| bf16_bits_to_f32(bf16_round_f32_bits(v))).collect();
        let mut out = vec![0f32; rows];
        bf16_canonical_matvec(&bytes, rows, cols, &x, 0.75, &mut out);
        for r in 0..rows {
            let wide: Vec<f32> = bits[r * cols..(r + 1) * cols].iter().map(|&b| bf16_bits_to_f32(b)).collect();
            assert_eq!(out[r].to_bits(), (exact_dot_row_scalar(&wide, &xb) * 0.75).to_bits(), "matvec row {r}");
        }
    }

    #[test]
    fn v6_qwidth_roundtrip_matches_targets() {
        for (tag, dims, seed, force_w) in [
            ("v6-full", &[256u64, 12][..], 0x1234u64, None),
            ("v6-partial", &[544u64][..], 0x5678u64, None),
            ("v6-w8", &[256u64, 4][..], 0xfeedu64, Some(8)),
        ] {
            let (q4, targets) = v4_make_q4_and_targets(dims, seed);
            let n_elems = targets.len();
            let recs = v6_encode_records(&q4, n_elems, &targets);
            let fx = write_v4_files(tag, "blk.0.test.weight", dims, q4, targets, recs,
                                    false, force_w, true, VERSION_V6,
                                    V4_FLAG_COMPACT_POOL | V6_FLAG_QWIDTH);
            let k = Klsb::open(&fx.klsb_path).unwrap();
            assert_eq!(k.format_version(), VERSION_V6);
            let e = k.get(fx.name).unwrap();
            assert_eq!(e.version, VERSION_V6);
            assert!(e.v6_qwidth && e.v4_compact_pool && !e.v4_bitmap_mode);
            let g = Gguf::head(&fx.gguf_path).unwrap();
            k.validate_metadata_against(&g).unwrap();
            k.validate_deep_against(&g).unwrap();
            let n = fx.targets.len();
            let mut bits = vec![0u16; n];
            k.reconstruct_bf16_into(e, &fx.q4, 0, &mut bits);
            assert_eq!(bits, fx.targets, "{tag}: reconstruct_bf16_into");
            let mut bits_old = vec![0u16; n];
            k.reconstruct_bf16_bits(e, &fx.q4, 0, &mut bits_old);
            assert_eq!(bits_old, fx.targets, "{tag}: reconstruct_bf16_bits");
            let mut fs = vec![0f32; n];
            k.reconstruct_f32_cached_scalar(e, &fx.q4, 0, &mut fs);
            for (i, &t) in fx.targets.iter().enumerate() {
                assert_eq!(fs[i].to_bits(), bf16_bits_to_f32(t).to_bits(), "{tag}: scalar f32 {i}");
            }
        }
    }

    #[test]
    fn v4_q0_compact_roundtrip_matches_v2_bit_exactly() {
        for (tag, dims, seed, bitmap, force_w) in [
            ("q0-full", &[256u64, 12][..], 0x1234u64, false, None),
            ("q0-partial", &[544u64][..], 0x5678u64, false, None),
            ("bitmap-full", &[256u64, 8][..], 0x9abcu64, true, None),
            ("bitmap-partial-w8", &[544u64][..], 0xdef0u64, true, Some(8)),
            ("q0-w8", &[256u64, 4][..], 0xfeedu64, false, Some(8)),
        ] {
            let fx = build_v4_fixture(tag, dims, seed, bitmap, force_w, false);
            let k = Klsb::open(&fx.klsb_path).unwrap();
            assert_eq!(k.format_version(), VERSION_V4);
            let e = k.get(fx.name).unwrap();
            assert_eq!(e.version, VERSION_V4);
            assert_eq!(e.idx_width, fx.idx_width);
            assert_eq!(e.v4_bitmap_mode, bitmap);
            assert_eq!(fx.bitmap_mode, bitmap);
            assert_eq!(k.idx_slice(e).unwrap().len(), e.nblocks as usize * e.idx_width as usize);
            assert_eq!(k.idx_u64(e, 0), Some(0));
            if !bitmap {
                for (b, rec) in fx.recs.iter().enumerate() {
                    if b % 4 == 0 && (b + 1) * 256 <= fx.targets.len() {
                        assert_eq!(rec.len(), 256, "{tag}: zero-escape block {b} must be 256 B");
                    }
                    if b % 4 == 1 && (b + 1) * 256 <= fx.targets.len() {
                        assert_eq!(rec.len(), 512, "{tag}: all-q0 block {b} must be 256+256 B");
                    }
                }
            }
            let g = Gguf::head(&fx.gguf_path).unwrap();
            k.validate_metadata_against(&g).unwrap();
            k.validate_deep_against(&g).unwrap();

            let n = fx.targets.len();
            let mut bits = vec![0u16; n];
            k.reconstruct_bf16_into(e, &fx.q4, 0, &mut bits);
            assert_eq!(bits, fx.targets, "{tag}: reconstruct_bf16_into");
            let mut bits_old = vec![0u16; n];
            k.reconstruct_bf16_bits(e, &fx.q4, 0, &mut bits_old);
            assert_eq!(bits_old, fx.targets, "{tag}: reconstruct_bf16_bits");
            let mut f = vec![0f32; n];
            k.reconstruct_f32_cached(e, &fx.q4, 0, &mut f);
            for (i, &t) in fx.targets.iter().enumerate() {
                assert_eq!(f[i].to_bits(), bf16_bits_to_f32(t).to_bits(), "{tag}: f32 {i}");
            }
            let mut fs = vec![0f32; n];
            k.reconstruct_f32_cached_scalar(e, &fx.q4, 0, &mut fs);
            for (i, &t) in fx.targets.iter().enumerate() {
                assert_eq!(fs[i].to_bits(), bf16_bits_to_f32(t).to_bits(), "{tag}: scalar f32 {i}");
            }
            // unaligned / sub-block slices through the v4 fast and scalar paths
            for (start, len) in [(17usize, 45usize), (200, 100), (n.saturating_sub(70), 70.min(n))] {
                if start + len <= n {
                    let mut got = vec![0u16; len];
                    k.reconstruct_bf16_into(e, &fx.q4, start as u64, &mut got);
                    assert_eq!(&got[..], &fx.targets[start..start + len], "{tag}: slice {start}+{len}");
                    let mut gotf = vec![0f32; len];
                    k.reconstruct_f32_cached(e, &fx.q4, start as u64, &mut gotf);
                    for (j, &t) in fx.targets[start..start + len].iter().enumerate() {
                        assert_eq!(gotf[j].to_bits(), bf16_bits_to_f32(t).to_bits());
                    }
                }
            }

            // Dot parity with v2 for the same Q4+targets.
            let v2_recs = v2_encode_records(&fx.q4, n, &fx.targets);
            let v2fx = write_varied_files(&format!("{tag}-v2"), fx.name, dims, fx.q4.clone(), fx.targets.clone(), &v2_recs);
            let k2 = Klsb::open(&v2fx.klsb_path).unwrap();
            let e2 = k2.get(v2fx.name).unwrap();
            let cols = dims[0] as usize;
            if cols % 32 == 0 && cols > 0 && n >= cols {
                for kind in 0..3usize {
                    let xraw = varied_activations(cols, kind);
                    let xr = bf16_round_vec(&xraw);
                    let scale = 0.75f32;
                    for r in 0..(n / cols).min(3) {
                        let elem0 = (r * cols) as u64;
                        let d4 = k.exact_dot_bf16(e, &fx.q4, elem0, cols, &xr, scale);
                        let d2 = k2.exact_dot_bf16(e2, &v2fx.q4, elem0, cols, &xr, scale);
                        assert_eq!(d4.to_bits(), d2.to_bits(), "{tag}: dot parity r={r} kind={kind}");
                        let d4s = k.exact_dot_f32(e, &fx.q4, elem0, cols, &xraw, scale);
                        let d2s = k2.exact_dot_f32(e2, &v2fx.q4, elem0, cols, &xraw, scale);
                        assert_eq!(d4s.to_bits(), d2s.to_bits(), "{tag}: dot f32 parity r={r} kind={kind}");
                    }
                }
                let xrs: Vec<Vec<f32>> = (0..2).map(|t| {
                    let x = varied_activations(cols, t + 1);
                    bf16_round_vec(&x)
                }).collect();
                let xrefs: Vec<&[f32]> = xrs.iter().map(Vec::as_slice).collect();
                let rows = (n / cols).min(3);
                for r in 0..rows {
                    let mut o4 = vec![0f32; 2];
                    let mut o2 = vec![0f32; 2];
                    k.exact_dot_row_multi_bf16(e, &fx.q4, (r * cols) as u64, cols, &xrefs, &mut o4, 1.25);
                    k2.exact_dot_row_multi_bf16(e2, &v2fx.q4, (r * cols) as u64, cols, &xrefs, &mut o2, 1.25);
                    for t in 0..2 {
                        assert_eq!(o4[t].to_bits(), o2[t].to_bits(), "{tag}: multi parity r={r} t={t}");
                    }
                }
                for r in 0..rows {
                    let x = varied_activations(cols, 3);
                    let d4 = k.exact_dot_f32(e, &fx.q4, (r * cols) as u64, cols, &x, 0.5);
                    let d2 = k2.exact_dot_f32(e2, &v2fx.q4, (r * cols) as u64, cols, &x, 0.5);
                    assert_eq!(d4.to_bits(), d2.to_bits(), "{tag}: matvec-style parity r={r}");
                }
            }
            let _ = std::fs::remove_file(&v2fx.klsb_path);
            let _ = std::fs::remove_file(&v2fx.gguf_path);
            let _ = std::fs::remove_file(&fx.klsb_path);
            let _ = std::fs::remove_file(&fx.gguf_path);
        }
    }

    #[test]
    fn v4_index_width_selection_and_validation_failures() {
        assert_eq!(v4_idx_width_for(0), 4);
        assert_eq!(v4_idx_width_for(u32::MAX as u64), 4);
        assert_eq!(v4_idx_width_for(u32::MAX as u64 + 1), 8);
        let fx = build_v4_fixture("v4-bad", &[256, 4], 0x4242, false, Some(4), false);
        let raw = std::fs::read(&fx.klsb_path).unwrap();
        let k = Klsb::open(&fx.klsb_path).unwrap();
        let e = k.get(fx.name).unwrap();
        let (rec_off, idx_off, rec_bytes) = (e.rec_off, e.idx_off, e.rec_bytes);
        let g = Gguf::head(&fx.gguf_path).unwrap();
        drop(k);

        // Corrupt a middle block record framing: drop one byte from the block span by shifting idx.
        let mut b = raw.clone();
        let mid = 2usize;
        let at = idx_off as usize + mid * 4;
        let orig = u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        b[at..at + 4].copy_from_slice(&(orig + 1).to_le_bytes());
        let p = std::env::temp_dir().join(format!("strata-v4-bad-idx-{}.klsb", std::process::id()));
        std::fs::write(&p, &b).unwrap();
        let kk = Klsb::open(&p).unwrap();
        let ee = kk.get(fx.name).unwrap();
        let err = kk.validate_deep_against(&g).unwrap_err().to_string();
        assert!(err.contains("malformed") || err.contains("rec_bytes"), "idx err: {err}");
        let mut out = vec![0u16; 256];
        let msg = catch_panic_message(|| kk.reconstruct_bf16_into(ee, &fx.q4, (mid * 256) as u64, &mut out));
        assert!(msg.contains("malformed") && msg.contains(fx.name), "idx panic: {msg}");
        let _ = std::fs::remove_file(&p);

        // Corrupt a non-q0 exception position into a duplicate of the previous exception.
        // Block 2 of the fixture (pattern 2) has >=2 exceptions.
        let blk2_off = {
            let k0 = Klsb::open(&fx.klsb_path).unwrap();
            let e0 = k0.get(fx.name).unwrap();
            k0.idx_u64(e0, 2).unwrap() as usize
        };
        let mut b = raw.clone();
        let at_rec = rec_off as usize + blk2_off;
        assert!(rec_bytes > 0);
        // Make first/second exception position invalid/duplicate.
        b[at_rec + 1] = b[at_rec];
        let p = std::env::temp_dir().join(format!("strata-v4-bad-exc-{}.klsb", std::process::id()));
        std::fs::write(&p, &b).unwrap();
        let kk = Klsb::open(&p).unwrap();
        let ee = kk.get(fx.name).unwrap();
        let err = kk.validate_deep_against(&g).unwrap_err().to_string();
        assert!(err.contains("malformed record framing"), "exc err: {err}");
        let mut out = vec![0u16; 256];
        let msg = catch_panic_message(|| kk.reconstruct_bf16_into(ee, &fx.q4, (2 * 256) as u64, &mut out));
        assert!(msg.contains("malformed record framing") && msg.contains(fx.name), "exc panic: {msg}");
        let _ = std::fs::remove_file(&p);

        // Header v4 index width > 4GiB cannot use u32 index.
        let mut b = raw.clone();
        let field4_at = HEADER_BYTES + 2 + 1 + 1 + 8 + 8 * 2 + 4 * 8;
        b[field4_at..field4_at + 8].copy_from_slice(&(u32::MAX as u64 + 1).to_le_bytes());
        let p = std::env::temp_dir().join(format!("strata-v4-bad-width-{}.klsb", std::process::id()));
        std::fs::write(&p, &b).unwrap();
        assert!(Klsb::open(&p).is_err(), "4 GiB stream with u32 index must be rejected");
        let _ = std::fs::remove_file(&p);

        let _ = std::fs::remove_file(&fx.klsb_path);
        let _ = std::fs::remove_file(&fx.gguf_path);
    }

    /// Sidecar whose first blocks force every dense-escape regime of the AVX2 escape path:
    /// all 256 escaped, exactly 8 escapes per half, one escape at the very end of the pool,
    /// 9 escapes per half (fallback loop), then random 15% escapes.
    fn build_pattern_escapes(tag: &str, dims: &[u64], seed: u64) -> Varied {
        let name = "blk.0.test.weight";
        let n_elems = dims.iter().product::<u64>() as usize;
        assert_eq!(n_elems % 32, 0);
        let nq4 = n_elems / 32;
        let scales: [u16; 16] = [
            0x3c00, 0xbc00, 0x3e00, 0xbe00, 0x0000, 0x8000, 0x0001, 0x8001,
            0x03ff, 0x0400, 0x8400, 0x7bff, 0xfbff, 0x3800, 0xb800, 0x3c01,
        ];
        let mut q4 = vec![0u8; nq4 * 18];
        let mut rng = seed.wrapping_mul(0x9e37_79b9) | 1;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for b in 0..nq4 {
            let s = scales[(b * 7 + seed as usize) % scales.len()];
            q4[b * 18..b * 18 + 2].copy_from_slice(&s.to_le_bytes());
            for j in 0..16 {
                q4[b * 18 + 2 + j] = (next() & 0xff) as u8;
            }
        }
        let specials: [u16; 14] = [
            0x0000, 0x8000, 0x0001, 0x807f, 0x7f80, 0xff80,
            0x7fc0, 0xffc1, 0x7f81, 0x3f80, 0xbf80, 0x03ff, 0x007f, 0xffff,
        ];
        let nblocks = n_elems.div_ceil(256);
        let mut targets = vec![0u16; n_elems];
        let mut recs = Vec::with_capacity(nblocks);
        for blk in 0..nblocks {
            let blk_start = blk * 256;
            let blk_len = (n_elems - blk_start).min(256);
            let mut bmp = [0u8; 32];
            let mut lo = [0u8; 256];
            let mut pool = Vec::new();
            for local in 0..blk_len {
                let global = blk_start + local;
                let qblk = global / 32;
                let p = global % 32;
                let qb = &q4[qblk * 18..qblk * 18 + 18];
                let d = half::f16::from_le_bytes([qb[0], qb[1]]).to_f32();
                let qn = if p < 16 { qb[2 + p] & 0x0f } else { qb[2 + p - 16] >> 4 };
                let anchor = bf16_ceil_bits(((qn as f32 - 8.0) - 0.5) * d);
                let h = mix64((global as u64) ^ seed ^ 0x1234_5678_9abc_def0);
                let escaped = match blk {
                    0 => true,
                    1 => local % 16 < 8,
                    2 => local == blk_len - 1,
                    3 => local % 16 < 9,
                    _ => (h % 100) < 15,
                };
                if escaped {
                    bmp[local >> 3] |= 1 << (7 - (local & 7));
                    let target = if global % 7 == 0 {
                        specials[(global / 7) % specials.len()]
                    } else {
                        (h >> 32) as u16
                    };
                    pool.extend_from_slice(&target.to_le_bytes());
                    targets[global] = target;
                } else {
                    let delta = ((h >> 8) % 220) as u8;
                    lo[local] = delta;
                    let mask: i32 = if anchor >> 15 != 0 { -1 } else { 0 };
                    targets[global] = (anchor as i32 + ((delta as i32 ^ mask) - mask)) as u16;
                }
            }
            let mut rec = Vec::with_capacity(REC_FIXED + pool.len());
            rec.extend_from_slice(&bmp);
            rec.extend_from_slice(&lo);
            rec.extend_from_slice(&pool);
            recs.push(rec);
        }
        write_varied_files(tag, name, dims, q4, targets, &recs)
    }

    fn varied_activations(cols: usize, kind: usize) -> Vec<f32> {
        let edge_bits: [u32; 18] = [
            0x0000_0001, 0x8000_0001, 0x007f_ffff, 0x0000_0000, 0x8000_0000,
            0x7f80_0000, 0xff80_0000, 0x7f80_0001, 0xffc0_0001, 0x7fff_ffff,
            0xff80_0002, 0x3f80_8000, 0xbf80_8000, 0x3f81_8000, 0x7f7f_ffff,
            0xff7f_ffff, 0x0040_0000, 0x8040_0000,
        ];
        (0..cols).map(|i| {
            if kind == 0 {
                ((i * 37 % 211) as f32 - 105.0) * 0.0137
            } else if i % 3 == 0 {
                f32::from_bits(edge_bits[(i / 3) % edge_bits.len()])
            } else {
                let h = mix64((i as u64) ^ ((kind as u64) << 32) ^ 0xdead_beef);
                let bits = (h as u32) & 0xffff_ffff;
                f32::from_bits(bits)
            }
        }).collect()
    }

    fn assert_bits_eq(a: f32, b: f32, ctx: &str) {
        assert_eq!(
            a.to_bits(), b.to_bits(),
            "{ctx}: got {:#010x} ({a:e}) want {:#010x} ({b:e})", a.to_bits(), b.to_bits()
        );
    }

    /// u32 bit equality, except that when both sides are NaN any NaN payload matches
    /// (IEEE leaves the payload choice of commutative mul/add with two NaN operands unspecified).
    fn assert_result_eq(a: f32, b: f32, ctx: &str) {
        if a.to_bits() != b.to_bits() {
            assert!(
                a.is_nan() && b.is_nan(),
                "{ctx}: got {:#010x} ({a:e}) want {:#010x} ({b:e})", a.to_bits(), b.to_bits()
            );
        }
    }

    #[test]
    fn avx2_fast_paths_match_scalar_for_all_shapes() {
        for &cols in &[32usize, 64, 128, 256, 512, 2048] {
            let rows = 3usize;
            let dims = [cols as u64, rows as u64];
            let tag = format!("shape-{cols}");
            let s = build_varied(&tag, &dims, 0x51ed + cols as u64);
            let k = Klsb::open(&s.klsb_path).unwrap();
            let g = Gguf::open(&s.gguf_path).unwrap();
            k.validate_against(&g).unwrap();
            let e = k.get(s.name).unwrap();
            let bytes = g.bytes(g.tensors.get(s.name).unwrap());
            let n = s.targets.len();

            // Full-range vector reconstruction must match scalar bit-for-bit.
            let mut got = vec![0f32; n];
            let mut want = vec![0f32; n];
            k.reconstruct_f32_cached(e, &s.q4, 0, &mut got);
            k.reconstruct_f32_cached_scalar(e, &s.q4, 0, &mut want);
            for i in 0..n {
                assert_bits_eq(got[i], want[i], &format!("cols={cols} reconstruct[{i}]"));
                assert_bits_eq(
                    got[i], bf16_bits_to_f32(s.targets[i]),
                    &format!("cols={cols} target[{i}]"),
                );
            }

            for kind in 0..3 {
                let x = varied_activations(cols, kind);
                let xr = bf16_round_vec(&x);
                let xr_scalar: Vec<f32> = x.iter().map(|&v| bf16_round_f32(v)).collect();
                for i in 0..cols {
                    assert_bits_eq(
                        xr[i], xr_scalar[i],
                        &format!("cols={cols} kind={kind} bf16_round[{i}]"),
                    );
                }
                for r in 0..rows {
                    let elem0 = (r * cols) as u64;
                    let mut row_got = vec![0f32; cols];
                    let mut row_want = vec![0f32; cols];
                    k.reconstruct_f32_cached(e, &s.q4, elem0, &mut row_got);
                    k.reconstruct_f32_cached_scalar(e, &s.q4, elem0, &mut row_want);
                    for i in 0..cols {
                        assert_bits_eq(
                            row_got[i], row_want[i],
                            &format!("cols={cols} r={r} reconstruct[{i}]"),
                        );
                    }
                    let scale = match r { 0 => 0.75, 1 => -1.25, _ => 1.0 / 3.0 };
                    let want_row = exact_dot_row_scalar(&row_want, &xr_scalar);
                    let got_row = exact_dot_row(&row_got, &xr);
                    assert_result_eq(
                        got_row, want_row,
                        &format!("cols={cols} r={r} kind={kind} exact_dot_row"),
                    );
                    let want_dot = want_row * scale;
                    let got_dot = k.exact_dot_f32(e, &s.q4, elem0, cols, &x, scale);
                    assert_result_eq(
                        got_dot, want_dot,
                        &format!("cols={cols} r={r} kind={kind} exact_dot_f32"),
                    );
                }
            }

            // Row-aligned sub-view with nonzero, often non-256-aligned, elem_base.
            let row_bytes = cols / 32 * 18;
            let skip_rows = 1usize;
            let view_bytes = &bytes[skip_rows * row_bytes..];
            let ks = KlsbSlice::resolve(&k, &g, view_bytes).expect("row-aligned view");
            assert_eq!(ks.elem_base, (skip_rows * cols) as u64);
            let vrows = rows - skip_rows;
            let x = varied_activations(cols, 1);
            let xr = bf16_round_vec(&x);
            let xr_scalar: Vec<f32> = x.iter().map(|&v| bf16_round_f32(v)).collect();
            let scale = 1.25f32;
            let mut y = vec![0f32; vrows];
            ks.exact_matvec(vrows, cols, &x, &mut y, scale);
            let mut wbuf = vec![0f32; cols];
            for r in 0..vrows {
                let elem0 = ks.elem_base + (r as u64) * (cols as u64);
                let mut row_want = vec![0f32; cols];
                k.reconstruct_f32_cached_scalar(e, &s.q4, elem0, &mut row_want);
                let want = exact_dot_row_scalar(&row_want, &xr_scalar) * scale;
                assert_result_eq(y[r], want, &format!("cols={cols} view matvec r={r}"));
                let got_db = ks.exact_dot_row_bf16(r, cols, &xr, scale, &mut wbuf);
                assert_result_eq(got_db, want, &format!("cols={cols} view dot_row_bf16 r={r}"));
                for i in 0..cols {
                    assert_bits_eq(
                        wbuf[i], row_want[i],
                        &format!("cols={cols} view wbuf r={r} i={i}"),
                    );
                }
            }
            let xs: Vec<Vec<f32>> = (0..3).map(|t| varied_activations(cols, t)).collect();
            let xrefs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
            let ys = ks.exact_matmul(vrows, cols, &xrefs, scale);
            for (t, x) in xs.iter().enumerate() {
                let xrs: Vec<f32> = x.iter().map(|&v| bf16_round_f32(v)).collect();
                for r in 0..vrows {
                    let elem0 = ks.elem_base + (r as u64) * (cols as u64);
                    let mut row_want = vec![0f32; cols];
                    k.reconstruct_f32_cached_scalar(e, &s.q4, elem0, &mut row_want);
                    let want = exact_dot_row_scalar(&row_want, &xrs) * scale;
                    assert_result_eq(
                        ys[t][r], want,
                        &format!("cols={cols} view matmul t={t} r={r}"),
                    );
                }
            }
            let _ = std::fs::remove_file(&s.klsb_path);
            let _ = std::fs::remove_file(&s.gguf_path);
        }
    }

    #[test]
    fn avx2_escape_fallback_patterns_are_bit_exact() {
        let cols = 2048usize;
        let rows = 2usize;
        let s = build_pattern_escapes("dense-pattern", &[cols as u64, rows as u64], 0x51ed);
        let k = Klsb::open(&s.klsb_path).unwrap();
        let g = Gguf::open(&s.gguf_path).unwrap();
        k.validate_against(&g).unwrap();
        let e = k.get(s.name).unwrap();
        let bytes = g.bytes(g.tensors.get(s.name).unwrap());

        let mut got = vec![0f32; cols * rows];
        let mut want = vec![0f32; cols * rows];
        k.reconstruct_f32_cached(e, &s.q4, 0, &mut got);
        k.reconstruct_f32_cached_scalar(e, &s.q4, 0, &mut want);
        for i in 0..got.len() {
            assert_bits_eq(got[i], want[i], &format!("pattern reconstruct[{i}]"));
        }
        let mut got_mid = vec![0f32; 256];
        let mut want_mid = vec![0f32; 256];
        k.reconstruct_f32_cached(e, &s.q4, 32, &mut got_mid);
        k.reconstruct_f32_cached_scalar(e, &s.q4, 32, &mut want_mid);
        for i in 0..got_mid.len() {
            assert_bits_eq(got_mid[i], want_mid[i], &format!("pattern reconstruct mid[{i}]"));
        }

        let scale = 0.75f32;
        let x0 = varied_activations(cols, 0);
        let x1 = varied_activations(cols, 1);
        for (ti, x) in [&x0, &x1].into_iter().enumerate() {
            let xr: Vec<f32> = x.iter().map(|&v| bf16_round_f32(v)).collect();
            let mut y = vec![0f32; rows];
            let ks = KlsbSlice { klsb: &k, entry: e, q4: bytes, elem_base: 0 };
            ks.exact_matvec(rows, cols, x, &mut y, scale);
            for r in 0..rows {
                let elem0 = (r * cols) as u64;
                let mut row_want = vec![0f32; cols];
                k.reconstruct_f32_cached_scalar(e, &s.q4, elem0, &mut row_want);
                let want_dot = exact_dot_row_scalar(&row_want, &xr) * scale;
                assert_result_eq(y[r], want_dot, &format!("pattern matvec t={ti} r={r}"));
                let got_dot = k.exact_dot_f32(e, &s.q4, elem0, cols, x, scale);
                assert_result_eq(got_dot, want_dot, &format!("pattern exact_dot_f32 t={ti} r={r}"));
            }
        }
        let xrefs: Vec<&[f32]> = vec![&x0, &x1];
        let ys = KlsbSlice { klsb: &k, entry: e, q4: bytes, elem_base: 0 }
            .exact_matmul(rows, cols, &xrefs, scale);
        for (ti, x) in [&x0, &x1].into_iter().enumerate() {
            let xr: Vec<f32> = x.iter().map(|&v| bf16_round_f32(v)).collect();
            for r in 0..rows {
                let elem0 = (r * cols) as u64;
                let mut row_want = vec![0f32; cols];
                k.reconstruct_f32_cached_scalar(e, &s.q4, elem0, &mut row_want);
                let want_dot = exact_dot_row_scalar(&row_want, &xr) * scale;
                assert_result_eq(ys[ti][r], want_dot, &format!("pattern matmul t={ti} r={r}"));
            }
        }
        let _ = std::fs::remove_file(&s.klsb_path);
        let _ = std::fs::remove_file(&s.gguf_path);
    }

    fn scalar_row(k: &Klsb, e: &KlsbEntry, q4: &[u8], elem0: u64, cols: usize) -> Vec<f32> {
        let mut row = vec![0f32; cols];
        k.reconstruct_f32_cached_scalar(e, q4, elem0, &mut row);
        row
    }

    #[test]
    fn fused_single_and_multi_helpers_match_scalar() {
        for &cols in &[32usize, 64, 128, 192, 256, 512] {
            let rows = 3usize;
            let dims = [cols as u64, rows as u64];
            let tag = format!("fused-multi-{cols}");
            let s = build_varied(&tag, &dims, 0x9a11 + cols as u64);
            let k = Klsb::open(&s.klsb_path).unwrap();
            let g = Gguf::open(&s.gguf_path).unwrap();
            k.validate_against(&g).unwrap();
            let e = k.get(s.name).unwrap();
            let bytes = g.bytes(g.tensors.get(s.name).unwrap());
            let ks = KlsbSlice { klsb: &k, entry: e, q4: bytes, elem_base: 0 };

            let nt = 3usize;
            let xs: Vec<Vec<f32>> = (0..nt).map(|t| varied_activations(cols, t)).collect();
            let xrs_pre: Vec<Vec<f32>> = xs.iter().map(|x| bf16_round_vec(x)).collect();
            let xrs_scalar: Vec<Vec<f32>> = xs.iter().map(|x| {
                x.iter().map(|&v| bf16_round_f32(v)).collect()
            }).collect();
            for t in 0..nt {
                for i in 0..cols {
                    assert_bits_eq(
                        xrs_pre[t][i], xrs_scalar[t][i],
                        &format!("cols={cols} t={t} round[{i}]"),
                    );
                }
            }
            let xrefs_pre: Vec<&[f32]> = xrs_pre.iter().map(Vec::as_slice).collect();
            let xrefs_raw: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
            let mut xr_flat = Vec::with_capacity(nt * cols);
            for x in &xrs_pre { xr_flat.extend_from_slice(x); }

            let mut y_full = vec![0f32; rows];
            let mut y_full_bf16 = vec![0f32; rows];
            ks.exact_matvec(rows, cols, &xs[0], &mut y_full, 0.75);
            ks.exact_matvec_bf16_into(rows, cols, &xrs_pre[0], &mut y_full_bf16, 0.75);
            let mut y_into = vec![0f32; rows];
            ks.exact_matvec_into(rows, cols, &xs[0], &mut y_into, 0.75);

            let mut mm_raw = vec![0f32; nt * rows];
            ks.exact_matmul_into(rows, cols, &xrefs_raw, &mut mm_raw, 1.25);
            let mut mm_pre = vec![0f32; nt * rows];
            ks.exact_matmul_bf16_into(rows, cols, &xr_flat, nt, &mut mm_pre, -0.75);
            let mm_vec = ks.exact_matmul(rows, cols, &xrefs_raw, 1.25);
            assert_eq!(mm_vec.len(), nt);

            for r in 0..rows {
                let scale = match r { 0 => 0.75, 1 => -1.25, _ => 1.0 / 3.0 };
                let elem0 = (r * cols) as u64;
                let row_want = scalar_row(&k, e, &s.q4, elem0, cols);
                let mut want_pre = Vec::with_capacity(nt);
                let mut want_raw = Vec::with_capacity(nt);
                for t in 0..nt {
                    let wp = exact_dot_row_scalar(&row_want, &xrs_scalar[t]) * scale;
                    want_pre.push(wp);
                    let wr = exact_dot_row_scalar(&row_want, &xrs_scalar[t]) * 1.25;
                    want_raw.push(wr);

                    assert_result_eq(
                        k.exact_dot_bf16(e, &s.q4, elem0, cols, &xrs_pre[t], scale),
                        wp, &format!("cols={cols} r={r} t={t} k.exact_dot_bf16"),
                    );
                    assert_result_eq(
                        ks.exact_dot_row_bf16_fused(r, cols, &xrs_pre[t], scale),
                        wp, &format!("cols={cols} r={r} t={t} slice fused"),
                    );
                    assert_result_eq(
                        ks.exact_dot_row_f32(r, cols, &xs[t], scale),
                        wp, &format!("cols={cols} r={r} t={t} slice f32"),
                    );
                    assert_result_eq(
                        k.exact_dot_f32(e, &s.q4, elem0, cols, &xs[t], scale),
                        wp, &format!("cols={cols} r={r} t={t} exact_dot_f32"),
                    );
                    assert_result_eq(
                        ks.exact_dot_row_bf16(r, cols, &xrs_pre[t], scale, &mut vec![0f32; cols]),
                        wp, &format!("cols={cols} r={r} t={t} legacy wbuf"),
                    );
                }

                let mut out_k = vec![0f32; nt];
                k.exact_dot_row_multi_bf16(e, &s.q4, elem0, cols, &xrefs_pre, &mut out_k, scale);
                let mut out_ks = vec![0f32; nt];
                ks.exact_dot_row_multi_bf16(r, cols, &xrefs_pre, &mut out_ks, scale);
                let mut out_flat = vec![0f32; nt];
                ks.exact_dot_row_multi_bf16_flat(r, cols, &xr_flat, nt, &mut out_flat, scale);
                let mut out_flat_k = vec![0f32; nt];
                k.exact_dot_row_multi_bf16_flat(e, &s.q4, elem0, cols, &xr_flat, nt, &mut out_flat_k, scale);
                for t in 0..nt {
                    assert_result_eq(out_k[t], want_pre[t], &format!("cols={cols} r={r} t={t} multi k"));
                    assert_result_eq(out_ks[t], want_pre[t], &format!("cols={cols} r={r} t={t} multi slice"));
                    assert_result_eq(out_flat[t], want_pre[t], &format!("cols={cols} r={r} t={t} multi flat"));
                    assert_result_eq(out_flat_k[t], want_pre[t], &format!("cols={cols} r={r} t={t} multi flat k"));
                }
                let order = [2usize, 0usize];
                let mut out_idx = vec![0f32; order.len()];
                ks.exact_dot_row_multi_bf16_indexed(r, cols, &xr_flat, &order, &mut out_idx, scale);
                for (j, &t) in order.iter().enumerate() {
                    assert_result_eq(
                        out_idx[j], want_pre[t],
                        &format!("cols={cols} r={r} j={j} multi indexed"),
                    );
                }
                let stride = cols + 32;
                let mut padded = vec![0f32; nt * stride];
                for t in 0..nt {
                    padded[t * stride..t * stride + cols].copy_from_slice(&xrs_pre[t]);
                }
                let mut out_stride = vec![0f32; order.len()];
                ks.exact_dot_row_multi_bf16_indexed_stride(
                    r, cols, &padded, stride, &order, &mut out_stride, scale,
                );
                for (j, &t) in order.iter().enumerate() {
                    assert_result_eq(
                        out_stride[j], want_pre[t],
                        &format!("cols={cols} r={r} j={j} multi indexed stride"),
                    );
                }
                let mut one = [0f32; 1];
                ks.exact_dot_row_multi_bf16_flat(r, cols, &xr_flat[..cols], 1, &mut one, scale);
                assert_result_eq(one[0], want_pre[0], &format!("cols={cols} r={r} multi n=1"));

                let want_mv = exact_dot_row_scalar(&row_want, &xrs_scalar[0]) * 0.75;
                assert_result_eq(y_full[r], want_mv, &format!("cols={cols} r={r} matvec"));
                assert_result_eq(y_into[r], want_mv, &format!("cols={cols} r={r} matvec_into"));
                assert_result_eq(y_full_bf16[r], want_mv, &format!("cols={cols} r={r} matvec_bf16"));
                for t in 0..nt {
                    assert_result_eq(
                        mm_raw[t * rows + r], want_raw[t],
                        &format!("cols={cols} r={r} t={t} matmul_into"),
                    );
                    let want_pre_mm = exact_dot_row_scalar(&row_want, &xrs_scalar[t]) * -0.75;
                    assert_result_eq(
                        mm_pre[t * rows + r], want_pre_mm,
                        &format!("cols={cols} r={r} t={t} matmul_bf16_into"),
                    );
                    assert_result_eq(
                        mm_vec[t][r], want_raw[t],
                        &format!("cols={cols} r={r} t={t} exact_matmul"),
                    );
                }
            }
            let _ = std::fs::remove_file(&s.klsb_path);
            let _ = std::fs::remove_file(&s.gguf_path);
        }
    }

    #[test]
    fn fused_multi_handles_subview_unusual_escapes_and_tiny_scales() {
        // Dense/all-escape regimes, 8/9-escape halves, special values and tiny/zero scales.
        let cols = 512usize;
        let rows = 2usize;
        let s = build_pattern_escapes("multi-pattern", &[cols as u64, rows as u64], 0x51ed);
        let k = Klsb::open(&s.klsb_path).unwrap();
        let g = Gguf::open(&s.gguf_path).unwrap();
        k.validate_against(&g).unwrap();
        let e = k.get(s.name).unwrap();
        let bytes = g.bytes(g.tensors.get(s.name).unwrap());
        let ks = KlsbSlice { klsb: &k, entry: e, q4: bytes, elem_base: 0 };
        let xs: Vec<Vec<f32>> = (0..3).map(|t| varied_activations(cols, t + 1)).collect();
        let xrs_pre: Vec<Vec<f32>> = xs.iter().map(|x| bf16_round_vec(x)).collect();
        let xrs_scalar: Vec<Vec<f32>> = xs.iter().map(|x| {
            x.iter().map(|&v| bf16_round_f32(v)).collect()
        }).collect();
        let xrefs: Vec<&[f32]> = xrs_pre.iter().map(Vec::as_slice).collect();
        let mut xr_flat = Vec::with_capacity(xs.len() * cols);
        for x in &xrs_pre { xr_flat.extend_from_slice(x); }
        for r in 0..rows {
            let elem0 = (r * cols) as u64;
            let row_want = scalar_row(&k, e, &s.q4, elem0, cols);
            let mut out = vec![0f32; xs.len()];
            ks.exact_dot_row_multi_bf16_flat(r, cols, &xr_flat, xs.len(), &mut out, 0.875);
            let order = [1usize, 0, 2];
            let mut out_idx = vec![0f32; order.len()];
            ks.exact_dot_row_multi_bf16_indexed(r, cols, &xr_flat, &order, &mut out_idx, -1.5);
            let mut mm = vec![0f32; order.len() * rows];
            let pre_order: Vec<&[f32]> = order.iter().map(|&i| xrefs[i]).collect();
            ks.exact_matmul_bf16_into(rows, cols, &xr_flat, order.len(), &mut mm, 0.5);
            for t in 0..xs.len() {
                let want = exact_dot_row_scalar(&row_want, &xrs_scalar[t]) * 0.875;
                assert_result_eq(out[t], want, &format!("pattern multi t={t} r={r}"));
                assert_result_eq(
                    ks.exact_dot_row_bf16_fused(r, cols, &xrs_pre[t], 0.875),
                    want, &format!("pattern fused t={t} r={r}"),
                );
            }
            for (j, &t) in order.iter().enumerate() {
                let want_idx = exact_dot_row_scalar(&row_want, &xrs_scalar[t]) * -1.5;
                assert_result_eq(out_idx[j], want_idx, &format!("pattern indexed j={j} r={r}"));
                let want_mm = exact_dot_row_scalar(&row_want, &xrs_scalar[t]) * 0.5;
                assert_result_eq(
                    mm[j * rows + r], want_mm,
                    &format!("pattern matmul j={j} r={r}"),
                );
                let mut one = [0f32; 1];
                ks.exact_dot_row_multi_bf16(r, cols, &pre_order[j..j + 1], &mut one, -1.5);
                assert_result_eq(one[0], want_idx, &format!("pattern single-list j={j} r={r}"));
            }
        }
        let _ = std::fs::remove_file(&s.klsb_path);
        let _ = std::fs::remove_file(&s.gguf_path);

        // Non-256-aligned cols and sub-view elem_base (192 elements into the tensor).
        let cols = 192usize;
        let rows = 4usize;
        let s = build_varied("fused-subview", &[cols as u64, rows as u64], 0x5b0b);
        let k = Klsb::open(&s.klsb_path).unwrap();
        let g = Gguf::open(&s.gguf_path).unwrap();
        k.validate_against(&g).unwrap();
        let e = k.get(s.name).unwrap();
        let bytes = g.bytes(g.tensors.get(s.name).unwrap());
        let row_bytes = cols / 32 * 18;
        let ks = KlsbSlice::resolve(&k, &g, &bytes[row_bytes..]).unwrap();
        assert_eq!(ks.elem_base, cols as u64);
        let vrows = rows - 1;
        let xs: Vec<Vec<f32>> = (0..2).map(|t| varied_activations(cols, t + 1)).collect();
        let xrs_pre: Vec<Vec<f32>> = xs.iter().map(|x| bf16_round_vec(x)).collect();
        let xrs_scalar: Vec<Vec<f32>> = xs.iter().map(|x| {
            x.iter().map(|&v| bf16_round_f32(v)).collect()
        }).collect();
        let mut xr_flat = Vec::with_capacity(xs.len() * cols);
        for x in &xrs_pre { xr_flat.extend_from_slice(x); }
        let xrefs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
        let mut mm = vec![0f32; xs.len() * vrows];
        ks.exact_matmul_into(vrows, cols, &xrefs, &mut mm, 0.625);
        for r in 0..vrows {
            let elem0 = ks.elem_base + (r as u64) * cols as u64;
            let row_want = scalar_row(&k, e, &s.q4, elem0, cols);
            let mut out = vec![0f32; xs.len()];
            ks.exact_dot_row_multi_bf16_flat(r, cols, &xr_flat, xs.len(), &mut out, 0.625);
            for t in 0..xs.len() {
                let want = exact_dot_row_scalar(&row_want, &xrs_scalar[t]) * 0.625;
                assert_result_eq(out[t], want, &format!("subview multi r={r} t={t}"));
                assert_result_eq(
                    mm[t * vrows + r], want,
                    &format!("subview matmul_into r={r} t={t}"),
                );
            }
        }
        let _ = std::fs::remove_file(&s.klsb_path);
        let _ = std::fs::remove_file(&s.gguf_path);
    }

    #[test]
    fn subset_sidecar_validation_rejects_bad_entries_but_allows_extra_q4() {
        let s = build_varied("subset-val", &[128, 4], 0x7117);
        let k = Klsb::open(&s.klsb_path).unwrap();
        let e = k.get(s.name).unwrap();
        let extra_dims = [64u64, 2];
        let mut extra_q4 = vec![0u8; 128 / 32 * 18];
        for b in extra_q4.chunks_exact_mut(18) {
            b[0..2].copy_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
        }
        let dir = std::env::temp_dir();
        let multi = dir.join(format!("strata-subset-{}-multi.gguf", std::process::id()));
        write_test_gguf_multi(&multi, &[
            (s.name, &[128, 4], &s.q4),
            ("blk.1.extra.weight", &extra_dims, &extra_q4),
        ]);
        let mut g = Gguf::open(&multi).unwrap();
        g.attach_klsb(&s.klsb_path).unwrap();
        assert!(g.klsb().is_some());
        assert!(g.klsb().unwrap().get("blk.1.extra.weight").is_none());
        let g2 = Gguf::open(&multi).unwrap();
        k.validate_against(&g2).unwrap();
        let listed = KlsbSlice::resolve(&k, &g2, g2.bytes(g2.tensors.get(s.name).unwrap()));
        assert!(listed.is_some());
        let extra = KlsbSlice::resolve(&k, &g2, g2.bytes(g2.tensors.get("blk.1.extra.weight").unwrap()));
        assert!(extra.is_none(), "unlisted Q4_0 tensor must resolve as non-KLSB");

        // Unknown sidecar names are still rejected.
        let unknown = dir.join(format!("strata-subset-{}-unknown.gguf", std::process::id()));
        write_test_gguf_multi(&unknown, &[("blk.9.other.weight", &[128, 4], &s.q4)]);
        let gu = Gguf::open(&unknown).unwrap();
        assert!(k.validate_against(&gu).is_err());
        let _ = std::fs::remove_file(&unknown);

        // Dimension mismatches are rejected.
        let mismatch = dir.join(format!("strata-subset-{}-dims.gguf", std::process::id()));
        write_test_gguf_multi(&mismatch, &[(s.name, &[64, 8], &s.q4)]);
        let gm = Gguf::open(&mismatch).unwrap();
        assert!(k.validate_against(&gm).is_err());
        let _ = std::fs::remove_file(&mismatch);

        // Malformed index (descending / too-short record gap) is rejected by validation.
        let raw = std::fs::read(&s.klsb_path).unwrap();
        let mut bad_idx = raw.clone();
        let off1 = e.idx_off as usize + 8;
        bad_idx[off1..off1 + 8].copy_from_slice(&32u64.to_le_bytes());
        let bad_idx_path = dir.join(format!("strata-subset-{}-badidx.klsb", std::process::id()));
        std::fs::write(&bad_idx_path, &bad_idx).unwrap();
        let kb = Klsb::open(&bad_idx_path).unwrap();
        kb.validate_metadata_against(&g2).unwrap();
        assert!(kb.validate_deep_against(&g2).is_err());
        let abe = kb.get(s.name).unwrap();
        let mut rout = vec![0f32; 128];
        let msg = catch_panic_message(|| kb.reconstruct_f32(abe, &s.q4, 0, &mut rout));
        assert!(msg.contains("malformed") && msg.contains(s.name), "bad idx runtime panic: {msg}");
        let _ = std::fs::remove_file(&bad_idx_path);

        // Malformed record framing (bitmap claims more escapes than the record holds) is rejected.
        let mut bad_rec = raw.clone();
        let rec0 = e.rec_off as usize;
        bad_rec[rec0] = 0xff;
        let bad_rec_path = dir.join(format!("strata-subset-{}-badrec.klsb", std::process::id()));
        std::fs::write(&bad_rec_path, &bad_rec).unwrap();
        let kr = Klsb::open(&bad_rec_path).unwrap();
        kr.validate_metadata_against(&g2).unwrap();
        assert!(kr.validate_deep_against(&g2).is_err());
        let re_ee = kr.get(s.name).unwrap();
        let mut rout = vec![0f32; 128];
        let msg = catch_panic_message(|| kr.reconstruct_f32(re_ee, &s.q4, 0, &mut rout));
        assert!(msg.contains("malformed record framing") && msg.contains(s.name), "bad rec runtime panic: {msg}");
        let _ = std::fs::remove_file(&bad_rec_path);

        let _ = std::fs::remove_file(&multi);
        let _ = std::fs::remove_file(&s.klsb_path);
        let _ = std::fs::remove_file(&s.gguf_path);
    }

    #[test]
    fn avx2_dot_row_subnormal_skip_and_extreme_edges_are_exact() {
        // Normal accumulator + subnormal/tiny products: skipped products must leave acc unchanged.
        let mut row = vec![0f32; 96];
        let mut x = vec![0f32; 96];
        for i in 0..32 {
            row[i] = 1.0;
            x[i] = 0.5;
        }
        for i in 32..64 {
            row[i] = f32::from_bits(0x0001_0000); // subnormal
            x[i] = 0.75;
        }
        for i in 64..96 {
            row[i] = f32::from_bits(0x007f_ffff); // tiny normal, product subnormal
            x[i] = 0.75;
        }
        assert_bits_eq(
            exact_dot_row(&row, &x),
            exact_dot_row_scalar(&row, &x),
            "subnormal skip normal acc",
        );

        // Zero accumulator + subnormal products must not be skipped away.
        let mut row0 = vec![0f32; 96];
        let mut x0 = vec![1.0f32; 96];
        row0[5] = f32::from_bits(0x0001_0000);
        row0[70] = -f32::from_bits(0x007f_ffff);
        assert_bits_eq(
            exact_dot_row(&row0, &x0),
            exact_dot_row_scalar(&row0, &x0),
            "subnormal zero acc",
        );
        x0[5] = 0.0;
        x0[70] = f32::INFINITY; // 0 * Inf must stay NaN
        assert_result_eq(
            exact_dot_row(&row0, &x0),
            exact_dot_row_scalar(&row0, &x0),
            "zero times inf",
        );

        // +Inf accumulator followed by a finite product that overflows to -Inf must yield NaN.
        let mut row_inf = vec![0f32; 96];
        let mut x_inf = vec![1.0f32; 96];
        row_inf[0] = f32::MAX;
        x_inf[0] = 2.0;
        row_inf[32] = -f32::MAX;
        x_inf[32] = 2.0;
        row_inf[64] = f32::from_bits(0x0001_0000);
        x_inf[64] = 0.5;
        assert_result_eq(
            exact_dot_row(&row_inf, &x_inf),
            exact_dot_row_scalar(&row_inf, &x_inf),
            "inf plus overflow",
        );
        // Same-sign overflow keeps Inf; NaN payload matches via result comparison.
        x_inf[32] = -2.0;
        assert_result_eq(
            exact_dot_row(&row_inf, &x_inf),
            exact_dot_row_scalar(&row_inf, &x_inf),
            "inf plus inf",
        );
    }

    #[test]
    fn avx512_matches_avx2_when_available() {
        #[cfg(target_arch = "x86_64")]
        {
            if !has_klsb_avx512() {
                assert!(
                    std::env::var_os("KLSB_REQUIRE_AVX512").is_none(),
                    "KLSB_REQUIRE_AVX512 is set but has_klsb_avx512() reports false"
                );
                // Loud skip (Pass 58): the sweep below is skipped, not passed, on AVX512-less CPUs.
                crate::say!("skipping avx512_matches_avx2_when_available: no AVX-512 on this CPU (set KLSB_REQUIRE_AVX512=1 to hard-fail)");
                return;
            }
            println!("KLSB AVX-512 runtime path active");

            // Direct single-token and two-token kernels: plain and tiny/subnormal-safe flag variants.
            for &len in &[32usize, 64, 96, 128, 256, 512] {
                let mut row = vec![0f32; len];
                for i in 0..len {
                    row[i] = match i % 16 {
                        0 => bf16_bits_to_f32(0x0001),
                        1 => bf16_bits_to_f32(0x8001),
                        2 => bf16_bits_to_f32(0x3f80),
                        3 => bf16_bits_to_f32(0xbf80),
                        4 => bf16_bits_to_f32(0x03ff),
                        5 => bf16_bits_to_f32(0x0000),
                        6 => bf16_bits_to_f32(0x8000),
                        _ => {
                            let h = mix64((i as u64) ^ 0x5125 ^ len as u64);
                            bf16_bits_to_f32((((h >> 16) as u16) & 0x1fff) | 0x3c00)
                        }
                    };
                }
                let mkx = |seed: u64| -> Vec<f32> {
                    (0..len).map(|i| {
                        let h = mix64((i as u64) ^ seed ^ len as u64);
                        bf16_bits_to_f32((((h >> 8) as u16) & 0x3fff) | 0x3800)
                    }).collect()
                };
                let x0 = mkx(0x1111);
                let x1 = mkx(0x2222);
                let mut flags = vec![0u8; len / 32];
                let _any_safe = unsafe { row_group_safe_flags_avx2(&row, &mut flags) };
                let w0 = exact_dot_row_scalar(&row, &x0);
                let w1 = exact_dot_row_scalar(&row, &x1);
                assert_bits_eq(
                    unsafe { exact_dot_row_avx2(&row, &x0) },
                    w0, &format!("avx2 row len={len}"),
                );
                assert_bits_eq(
                    unsafe { exact_dot_row_avx2_plain(&row, &x0) },
                    w0, &format!("avx2 plain row len={len}"),
                );
                assert_bits_eq(
                    unsafe { exact_dot_row_avx512_plain(&row, &x0) },
                    w0, &format!("avx512 plain row len={len}"),
                );
                assert_bits_eq(
                    unsafe { exact_dot_row_avx512_flags(&row, &x0, &flags) },
                    w0, &format!("avx512 flags row len={len}"),
                );
                let (a2, b2) = unsafe { exact_dot_row_avx2_plain_pair(&row, &x0, &x1) };
                assert_bits_eq(a2, w0, &format!("avx2 plain pair a len={len}"));
                assert_bits_eq(b2, w1, &format!("avx2 plain pair b len={len}"));
                let (a5, b5) = unsafe { exact_dot_row_avx512_plain_pair(&row, &x0, &x1) };
                assert_bits_eq(a5, w0, &format!("avx512 plain pair a len={len}"));
                assert_bits_eq(b5, w1, &format!("avx512 plain pair b len={len}"));
                let (a5, b5) = unsafe { exact_dot_row_avx512_flags_pair(&row, &x0, &x1, &flags) };
                assert_bits_eq(a5, w0, &format!("avx512 flags pair a len={len}"));
                assert_bits_eq(b5, w1, &format!("avx512 flags pair b len={len}"));
            }

            // Fused single-token sidecar kernel, including aligned (cols % 256 == 0) and
            // partial-block shapes (32..512) plus tiny/zero scales from build_varied.
            for &cols in &[32usize, 64, 192, 256, 384, 512] {
                let rows = 2usize;
                let s = build_varied(
                    &format!("avx512-side-{cols}"), &[cols as u64, rows as u64],
                    0x7a11 + cols as u64,
                );
                let k = Klsb::open(&s.klsb_path).unwrap();
                let e = k.get(s.name).unwrap();
                let xr0 = bf16_round_vec(&varied_activations(cols, 1));
                let xr1 = bf16_round_vec(&varied_activations(cols, 2));
                for r in 0..rows {
                    let elem0 = (r * cols) as u64;
                    for (ti, xr) in [&xr0, &xr1].into_iter().enumerate() {
                        let a2 = unsafe {
                            k.exact_dot_row_sidecar_avx2(e, &s.q4, elem0, cols, xr)
                        }.unwrap();
                        let a5 = unsafe {
                            k.exact_dot_row_sidecar_avx512(e, &s.q4, elem0, cols, xr)
                        }.unwrap();
                        let row_want = scalar_row(&k, e, &s.q4, elem0, cols);
                        let want = exact_dot_row_scalar(&row_want, xr);
                        assert_result_eq(
                            a5, a2,
                            &format!("avx512 vs avx2 sidecar cols={cols} row={r} tok={ti}"),
                        );
                        assert_result_eq(
                            a5, want,
                            &format!("avx512 vs scalar sidecar cols={cols} row={r} tok={ti}"),
                        );
                    }
                }
                let _ = std::fs::remove_file(&s.klsb_path);
                let _ = std::fs::remove_file(&s.gguf_path);
            }

            // Dense-escape patterns: all-escaped, 8/9 escapes per half, pool-edge, random escapes.
            {
                let cols = 512usize;
                let rows = 2usize;
                let s = build_pattern_escapes("avx512", &[cols as u64, rows as u64], 0x7a11);
                let k = Klsb::open(&s.klsb_path).unwrap();
                let e = k.get(s.name).unwrap();
                for tok in 1..=3 {
                    let xr = bf16_round_vec(&varied_activations(cols, tok));
                    for r in 0..rows {
                        let elem0 = (r * cols) as u64;
                        let a2 = unsafe {
                            k.exact_dot_row_sidecar_avx2(e, &s.q4, elem0, cols, &xr)
                        }.unwrap();
                        let a5 = unsafe {
                            k.exact_dot_row_sidecar_avx512(e, &s.q4, elem0, cols, &xr)
                        }.unwrap();
                        assert_result_eq(
                            a5, a2,
                            &format!("avx512 vs avx2 patterns row={r} tok={tok}"),
                        );
                    }
                }
                let _ = std::fs::remove_file(&s.klsb_path);
                let _ = std::fs::remove_file(&s.gguf_path);
            }

            // Batched/multi-token/indexed/stride and matvec/matmul dispatch through has_klsb_avx512().
            {
                let cols = 512usize;
                let rows = 2usize;
                let s = build_varied("avx512-dispatch", &[cols as u64, rows as u64], 0x0d15);
                let k = Klsb::open(&s.klsb_path).unwrap();
                let g = Gguf::open(&s.gguf_path).unwrap();
                k.validate_against(&g).unwrap();
                let e = k.get(s.name).unwrap();
                let bytes = g.bytes(g.tensors.get(s.name).unwrap());
                let ks = KlsbSlice { klsb: &k, entry: e, q4: bytes, elem_base: 0 };
                let xs: Vec<Vec<f32>> = (0..3)
                    .map(|t| bf16_round_vec(&varied_activations(cols, t + 1)))
                    .collect();
                let xrefs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
                let mut xflat = Vec::with_capacity(3 * cols);
                for x in &xs { xflat.extend_from_slice(x); }
                let raw = varied_activations(cols, 0);
                let raw_r = bf16_round_vec(&raw);
                let stride = cols + 32;
                let mut padded = vec![0f32; 3 * stride];
                for t in 0..3 {
                    padded[t * stride..t * stride + cols].copy_from_slice(&xs[t]);
                }
                let order = [2usize, 0usize, 1usize];
                let mut y = vec![0f32; rows];
                ks.exact_matvec(rows, cols, &raw, &mut y, 0.5);
                let mut y_bf = vec![0f32; rows];
                ks.exact_matvec_bf16_into(rows, cols, &raw_r, &mut y_bf, 0.5);
                let mut mm = vec![0f32; 3 * rows];
                ks.exact_matmul_bf16_into(rows, cols, &xflat, 3, &mut mm, -0.75);
                for r in 0..rows {
                    let elem0 = (r * cols) as u64;
                    let row_want = scalar_row(&k, e, &s.q4, elem0, cols);
                    for n in [2usize, 3] {
                        let mut out = vec![0f32; n];
                        ks.exact_dot_row_multi_bf16(r, cols, &xrefs[..n], &mut out, 1.25);
                        for t in 0..n {
                            let want = exact_dot_row_scalar(&row_want, &xs[t]) * 1.25;
                            assert_result_eq(
                                out[t], want,
                                &format!("avx512 multi n={n} r={r} t={t}"),
                            );
                        }
                    }
                    let mut out_idx = vec![0f32; order.len()];
                    ks.exact_dot_row_multi_bf16_indexed(
                        r, cols, &xflat, &order, &mut out_idx, -0.75,
                    );
                    let mut out_stride = vec![0f32; order.len()];
                    ks.exact_dot_row_multi_bf16_indexed_stride(
                        r, cols, &padded, stride, &order, &mut out_stride, -0.75,
                    );
                    for (j, &t) in order.iter().enumerate() {
                        let want = exact_dot_row_scalar(&row_want, &xs[t]) * -0.75;
                        assert_result_eq(
                            out_idx[j], want,
                            &format!("avx512 indexed r={r} j={j}"),
                        );
                        assert_result_eq(
                            out_stride[j], want,
                            &format!("avx512 indexed stride r={r} j={j}"),
                        );
                    }
                    let want_mv = exact_dot_row_scalar(&row_want, &raw_r) * 0.5;
                    assert_result_eq(y[r], want_mv, &format!("avx512 matvec r={r}"));
                    assert_result_eq(y_bf[r], want_mv, &format!("avx512 matvec bf16 r={r}"));
                    for t in 0..3 {
                        let want = exact_dot_row_scalar(&row_want, &xs[t]) * -0.75;
                        assert_result_eq(
                            mm[t * rows + r], want,
                            &format!("avx512 matmul bf16 r={r} t={t}"),
                        );
                    }
                }
                let _ = std::fs::remove_file(&s.klsb_path);
                let _ = std::fs::remove_file(&s.gguf_path);
            }
        }
    }

    #[test]
    fn avx2_dot_row_matches_scalar_for_arbitrary_nan_bits() {
        let edge_bits: [u32; 14] = [
            0x0000_0001, 0x8000_0001, 0x7f80_0000, 0xff80_0000,
            0x7f80_0001, 0xffc0_0001, 0x7fff_ffff, 0xffff_ffff,
            0x7fc0_0001, 0xffc1_2345, 0x0000_0000, 0x8000_0000,
            0x3f80_0000, 0xbf80_0000,
        ];
        for &len in &[32usize, 64, 96, 256] {
            let mut row = vec![0f32; len];
            let mut x = vec![0f32; len];
            for i in 0..len {
                let h = mix64((i as u64) ^ 0xabcd_ef01);
                row[i] = if i % 2 == 0 {
                    bf16_bits_to_f32(edge_bits[(i / 2 + (h as usize)) % edge_bits.len()] as u16)
                } else {
                    f32::from_bits(edge_bits[(i / 2 + (h as usize)) % edge_bits.len()])
                };
                x[i] = if i % 3 == 0 {
                    f32::from_bits(edge_bits[(i + 3 + (h >> 32) as usize) % edge_bits.len()])
                } else {
                    let v = f32::from_bits((h >> 8) as u32);
                    if v.is_finite() { v } else { f32::from_bits(edge_bits[i % edge_bits.len()]) }
                };
            }
            let want = exact_dot_row_scalar(&row, &x);
            let got = exact_dot_row(&row, &x);
            assert_result_eq(got, want, &format!("arbitrary dot len={len}"));
        }
    }

    #[test]
    #[ignore = "microbenchmark; run explicitly with --ignored --nocapture"]
    fn bench_klsb_dot_scalar_vs_avx2() {
        const COLS: usize = 2048;
        const ROWS: usize = 128;
        const ITERS: usize = 64;
        let dims = [COLS as u64, ROWS as u64];
        let s = build_varied("bench", &dims, 0x00c0_ffee);
        let k = Klsb::open(&s.klsb_path).unwrap();
        let g = Gguf::open(&s.gguf_path).unwrap();
        k.validate_against(&g).unwrap();
        let e = k.get(s.name).unwrap();
        let x = varied_activations(COLS, 0);
        let xr = bf16_round_vec(&x);
        let scale = 0.75f32;
        let elems_iter = (COLS * ROWS) as f64;
        let total_elems = elems_iter * ITERS as f64;
        let bytes_iter = (e.rec_bytes + e.nblocks * 8 + s.q4.len() as u64) as f64;
        let mut buf = vec![0f32; COLS];

        // Warm up the AVX2 LUT and caches.
        for r in 0..4usize {
            let mut b = vec![0f32; COLS];
            k.reconstruct_f32_cached_scalar(e, &s.q4, (r * COLS) as u64, &mut b);
            let _ = unsafe { k.exact_dot_row_sidecar_avx2(e, &s.q4, (r * COLS) as u64, COLS, &xr) };
            k.reconstruct_f32_cached(e, &s.q4, (r * COLS) as u64, &mut b);
        }

        let mut sink = 0f32;
        let t = std::time::Instant::now();
        for _ in 0..ITERS {
            for r in 0..ROWS {
                let elem0 = (r * COLS) as u64;
                k.reconstruct_f32_cached_scalar(e, &s.q4, elem0, &mut buf);
                sink += exact_dot_row_scalar(&buf, &xr) * scale;
            }
        }
        let dt_scalar = t.elapsed().as_secs_f64();
        std::hint::black_box(sink);

        let mut sink = 0f32;
        let t = std::time::Instant::now();
        for _ in 0..ITERS {
            for r in 0..ROWS {
                let elem0 = (r * COLS) as u64;
                k.reconstruct_f32_cached(e, &s.q4, elem0, &mut buf);
                sink += exact_dot_row(&buf, &xr) * scale;
            }
        }
        let dt_vec = t.elapsed().as_secs_f64();
        std::hint::black_box(sink);

        let mut sink = 0f32;
        let t = std::time::Instant::now();
        for _ in 0..ITERS {
            for r in 0..ROWS {
                let elem0 = (r * COLS) as u64;
                let dot = unsafe {
                    k.exact_dot_row_sidecar_avx2(e, &s.q4, elem0, COLS, &xr).unwrap()
                };
                sink += dot * scale;
            }
        }
        let dt_fused = t.elapsed().as_secs_f64();
        std::hint::black_box(sink);

        #[cfg(target_arch = "x86_64")]
        let dt_avx512 = if has_klsb_avx512() {
            for r in 0..4usize {
                let _ = unsafe {
                    k.exact_dot_row_sidecar_avx512(e, &s.q4, (r * COLS) as u64, COLS, &xr)
                };
            }
            let mut sink = 0f32;
            let t = std::time::Instant::now();
            for _ in 0..ITERS {
                for r in 0..ROWS {
                    let elem0 = (r * COLS) as u64;
                    let dot = unsafe {
                        k.exact_dot_row_sidecar_avx512(e, &s.q4, elem0, COLS, &xr).unwrap()
                    };
                    sink += dot * scale;
                }
            }
            let dt = t.elapsed().as_secs_f64();
            std::hint::black_box(sink);
            Some(dt)
        } else {
            None
        };

        let report = |name: &str, dt: f64| {
            let gelem = total_elems / dt / 1e9;
            let gbs = bytes_iter * ITERS as f64 / dt / 1e9;
            println!("{name:>22}: {dt:.4}s  {gelem:.3} Gelem/s  {gbs:.2} GB/s");
        };
        println!("benchmark: {ROWS} rows x {COLS} cols x {ITERS} iters = {total_elems:.0} elems");
        report("scalar decode+dot", dt_scalar);
        report("avx2 decode+dot", dt_vec);
        report("avx2 fused dot", dt_fused);
        #[cfg(target_arch = "x86_64")]
        if let Some(dt) = dt_avx512 {
            report("avx512 fused dot", dt);
        }
        println!(
            "speedup: reconstruct+dot {:.2}x, fused {:.2}x",
            dt_scalar / dt_vec, dt_scalar / dt_fused
        );
        let _ = std::fs::remove_file(&s.klsb_path);
        let _ = std::fs::remove_file(&s.gguf_path);
    }

    #[test]
    fn avx2_dot_single_nan_payload_and_non_nan_edges_are_bit_exact() {
        // Finite weight rows, plus one NaN source at most per lane: payload propagation must be exact.
        let w_bits: [u16; 12] = [
            0x0000, 0x8000, 0x0001, 0x807f, 0x7f80, 0xff80,
            0x3f80, 0xbf80, 0x7f7f, 0xff7f, 0x0002, 0x8002,
        ];
        let x_bits: [u32; 12] = [
            0x0000_0000, 0x8000_0000, 0x0000_0001, 0x8000_0001,
            0x7f80_0000, 0xff80_0000, 0x3f80_0000, 0xbf80_0000,
            0x7f7f_ffff, 0xff7f_ffff, 0x007f_ffff, 0x807f_ffff,
        ];
        for &len in &[32usize, 64, 512] {
            // Case A: one signaling/quiet NaN weight in the first group only.
            let mut row_f = vec![0f32; len];
            let mut x_f = vec![0f32; len];
            for i in 0..len {
                row_f[i] = bf16_bits_to_f32(w_bits[(i * 7 + 3) % w_bits.len()]);
                x_f[i] = f32::from_bits(x_bits[(i * 5 + 1) % x_bits.len()]);
            }
            row_f[0] = bf16_bits_to_f32(0x7fc1);
            row_f[9] = bf16_bits_to_f32(0x7f81);
            row_f[31] = bf16_bits_to_f32(0xffc3);
            let xr: Vec<f32> = (0..len).map(|i| bf16_bits_to_f32(
                if i % 4 == 0 { 0x3f80 } else if i % 4 == 1 { 0xbf80 } else if i % 4 == 2 { 0x0001 } else { 0x7f80 }
            )).collect();
            assert_bits_eq(
                exact_dot_row(&row_f, &xr),
                exact_dot_row_scalar(&row_f, &xr),
                &format!("one-NaN-weight len={len}"),
            );

            // Case B: finite weights, one NaN activation in the first group only.
            let row_f2: Vec<f32> = (0..len).map(|i| bf16_bits_to_f32(w_bits[(i * 3 + 5) % w_bits.len()])).collect();
            let mut xr2 = xr.clone();
            for v in xr2.iter_mut() { *v = bf16_round_f32(*v); }
            xr2[2] = bf16_round_f32(f32::from_bits(0x7f80_0001));
            xr2[17] = bf16_round_f32(f32::from_bits(0xffc0_0001));
            assert_bits_eq(
                exact_dot_row(&row_f2, &xr2),
                exact_dot_row_scalar(&row_f2, &xr2),
                &format!("one-NaN-x len={len}"),
            );

            // Case C: no NaN operands at all (includes Inf, subnormals, signed zeros, 0*Inf NaN).
            let row_f3: Vec<f32> = (0..len).map(|i| bf16_bits_to_f32(w_bits[(i * 11 + 2) % w_bits.len()])).collect();
            let xr3: Vec<f32> = (0..len).map(|i| f32::from_bits(x_bits[(i * 13 + 4) % x_bits.len()])).collect();
            assert_bits_eq(
                exact_dot_row(&row_f3, &xr3),
                exact_dot_row_scalar(&row_f3, &xr3),
                &format!("non-NaN-operands len={len}"),
            );
        }
    }

    fn with_force_safe<R>(force: bool, f: impl FnOnce() -> R) -> R {
        KLSB_TEST_FORCE_SAFE.with(|c| c.set(force));
        let r = f();
        KLSB_TEST_FORCE_SAFE.with(|c| c.set(false));
        r
    }

    fn edge_q4_and_targets(dims: &[u64], mode: &str) -> (Vec<u8>, Vec<u16>) {
        let n_elems = dims.iter().product::<u64>() as usize;
        assert_eq!(n_elems % 32, 0);
        let nq4 = n_elems / 32;
        let mut q4 = vec![0u8; nq4 * 18];
        let mut targets = vec![0u16; n_elems];
        for gidx in 0..nq4 {
            let blk = gidx / 8;
            let d_bits = if mode == "zero_block" && blk == 0 { 0x0000u16 } else { 0x3c00u16 };
            q4[gidx * 18..gidx * 18 + 2].copy_from_slice(&d_bits.to_le_bytes());
            let d = half::f16::from_bits(d_bits).to_f32();
            let mut qns = [0u8; 32];
            for local32 in 0..32usize {
                let qn = if local32 % 8 == 0 {
                    8u8
                } else {
                    ((gidx * 3 + local32 * 5) % 15) as u8
                };
                qns[local32] = qn;
            }
            for local32 in 0..32usize {
                let qn = qns[local32];
                aux_q4_byte(&mut q4, gidx, local32, qn);
                let global = gidx * 32 + local32;
                let q = qn as i32 - 8;
                let anchor = bf16_ceil_bits(((qn as f32 - 8.0) - 0.5) * d);
                let ll = t_lex16(anchor);
                let target = if qn == 8 {
                    if mode == "subnormal_escape" {
                        0x0001u16
                    } else if q == 0 && (local32 & 1) == 0 {
                        0x3f80u16
                    } else {
                        0xbf80u16
                    }
                } else {
                    let delta = if d == 0.0 {
                        0i32
                    } else {
                        32 + ((global as i32 * 5) % 64)
                    };
                    t_lex_to_u16(ll.saturating_add(delta).min(32767).max(-32768))
                };
                targets[global] = target;
            }
        }
        (q4, targets)
    }

    fn aux_q4_byte(q4: &mut [u8], gidx: usize, local32: usize, qn: u8) {
        let base = gidx * 18 + 2;
        if local32 < 16 {
            q4[base + local32] = (q4[base + local32] & 0xf0) | qn;
        } else {
            q4[base + local32 - 16] = (q4[base + local32 - 16] & 0x0f) | (qn << 4);
        }
    }

    #[test]
    fn cpu_fast_safe_and_scalar_match_on_normal_subnormal_zero_blocks_v2_v4() {
        let dims = [256u64, 2];
        let cols = 256usize;
        let n = 512usize;
        let modes = ["normal", "subnormal_escape", "zero_block"];
        if !has_klsb_avx2() {
            return;
        }
        let xraw: Vec<f32> = (0..cols)
            .map(|i| if i % 3 == 0 { 0.5 } else if i % 3 == 1 { -1.25 } else { 0.75 })
            .collect();
        let xr = bf16_round_vec(&xraw);
        let normal_q4 = edge_q4_and_targets(&dims, "normal").0;
        {
            let qb = &normal_q4[..8 * Q4_0_BLOCK_BYTES];
            let ok = unsafe { block_dot_plain_ok_avx2(qb.as_ptr(), [].as_ptr(), 0, xr.as_ptr()) };
            assert!(ok, "normal fixture must select the plain fast path");
            let zero_q4 = edge_q4_and_targets(&dims, "zero_block").0;
            let zqb = &zero_q4[..8 * Q4_0_BLOCK_BYTES];
            let zok = unsafe { block_dot_plain_ok_avx2(zqb.as_ptr(), [].as_ptr(), 0, xr.as_ptr()) };
            assert!(!zok, "zero-scale block must select the safe path");
            let subpool = [0x0001u16];
            let pok = unsafe { pool_plain_ok_avx2(subpool.as_ptr() as *const u8, 2) };
            assert!(!pok, "subnormal escape pool must select the safe path");
        }
        for mode in modes {
            let (q4, targets) = edge_q4_and_targets(&dims, mode);
            let v2_recs = v2_encode_records(&q4, n, &targets);
            let v2fx = write_varied_files(&format!("edge-v2-{mode}"), "blk.0.test.weight",
                                           &dims, q4.clone(), targets.clone(), &v2_recs);
            let v4_recs = v4_encode_records(&q4, n, &targets, false, false);
            let v4fx = write_v4_files(&format!("edge-v4-{mode}"), "blk.0.test.weight",
                                      &dims, q4.clone(), targets.clone(), v4_recs,
                                      false, Some(4), false, VERSION_V4, 0);
            let k2 = Klsb::open(&v2fx.klsb_path).unwrap();
            let e2 = k2.get(v2fx.name).unwrap();
            let k4 = Klsb::open(&v4fx.klsb_path).unwrap();
            let e4 = k4.get(v4fx.name).unwrap();
            let scale = 0.75f32;
            for r in 0..2usize {
                let elem0 = (r * cols) as u64;
                let row_w: Vec<f32> = targets[r * cols..(r + 1) * cols]
                    .iter().map(|&b| bf16_bits_to_f32(b)).collect();
                let want = exact_dot_row_scalar(&row_w, &xr) * scale;
                for (tag, k, e) in [("v2", &k2, e2), ("v4", &k4, e4)] {
                    let got_fast = with_force_safe(false, || {
                        k.exact_dot_bf16(e, &q4, elem0, cols, &xr, scale)
                    });
                    let got_safe = with_force_safe(true, || {
                        k.exact_dot_bf16(e, &q4, elem0, cols, &xr, scale)
                    });
                    assert_eq!(got_fast.to_bits(), want.to_bits(), "{mode} {tag} fast r={r}");
                    assert_eq!(got_safe.to_bits(), want.to_bits(), "{mode} {tag} safe r={r}");
                }
            }
            let _ = std::fs::remove_file(&v2fx.klsb_path);
            let _ = std::fs::remove_file(&v2fx.gguf_path);
            let _ = std::fs::remove_file(&v4fx.klsb_path);
            let _ = std::fs::remove_file(&v4fx.gguf_path);
        }
    }

    /// Real-file fidelity (§2.6, Pass 57): on the production files, (a) KLSB-reconstructed BF16
    /// bits equal the native BF16 GGUF bits on sampled blocks of every sidecar entry, and
    /// (b) the canonical BF16 dot over native BF16 rows is bit-identical to the KLSB exact dot
    /// on sampled dense/expert rows. Together with the fixture end-to-end logits tests this
    /// closes fidelity transitively on the real weights: same bits + same ops ⇒ same logits.
    /// Ignored unless the real files are present (RS_REAL_GGUF / RS_REAL_KLSB / RS_REAL_BF16).
    #[test]
    #[ignore = "needs real Q4_0 + BF16 GGUFs + engram.v4.klsb (RS_REAL_GGUF / RS_REAL_KLSB / RS_REAL_BF16)"]
    fn real_bf16_canonical_matches_klsb_weights_and_dots() {
        let gguf_path = std::env::var("RS_REAL_GGUF").unwrap_or_else(|_| "../Qwen4-35B-A3B-Q4_0.gguf".to_owned());
        let klsb_path = std::env::var("RS_REAL_KLSB").unwrap_or_else(|_| "../Qwen4-35B-A3B-engram.v4.klsb".to_owned());
        let bf16_path = std::env::var("RS_REAL_BF16").unwrap_or_else(|_| "../Qwen4-35B-A3B-BF16.gguf".to_owned());
        let Ok(k) = Klsb::open(std::path::Path::new(&klsb_path)) else { crate::say!("skipping: no klsb at {klsb_path}"); return; };
        let Ok(g) = Gguf::open(std::path::Path::new(&gguf_path)) else { crate::say!("skipping: no gguf at {gguf_path}"); return; };
        let Ok(gb) = Gguf::open(std::path::Path::new(&bf16_path)) else { crate::say!("skipping: no bf16 gguf at {bf16_path}"); return; };
        if let Err(e) = k.validate_against(&g) { crate::say!("skipping: validate_against: {e:#}"); return; }
        // (a) weight bits on sampled blocks of every entry.
        let mut checked_elems = 0usize;
        let mut buf = vec![0u16; 256];
        for e in &k.entries {
            let Some(ti) = g.tensors.get(&e.name) else { continue };
            let Some(bti) = gb.tensors.get(&e.name) else { panic!("BF16 GGUF lacks sidecar tensor {}", e.name) };
            assert_eq!(bti.dims, ti.dims, "dims diverge for {}", e.name);
            assert_eq!(crate::quant::GgmlType::from_u32(bti.ty).unwrap(), crate::quant::GgmlType::BF16, "BF16 GGUF tensor {} is not BF16", e.name);
            let q4 = g.bytes(ti);
            let bf = gb.bytes(bti);
            let nblocks = e.nblocks as usize;
            let stride = (nblocks / 16).max(1);
            let mut blocks: Vec<usize> = (0..nblocks).step_by(stride).collect();
            blocks.extend([0, 1, nblocks.saturating_sub(1)]);
            blocks.sort_unstable();
            blocks.dedup();
            for blk in blocks {
                let elem0 = blk as u64 * 256;
                let n = ((e.n_elems - elem0).min(256)) as usize;
                k.reconstruct_bf16_bits(e, q4, elem0, &mut buf[..n]);
                for i in 0..n {
                    let got = u16::from_le_bytes([bf[(elem0 as usize + i) * 2], bf[(elem0 as usize + i) * 2 + 1]]);
                    assert_eq!(buf[i], got, "{} elem {}: klsb {:#06x} vs bf16 {:#06x}", e.name, elem0 as usize + i, buf[i], got);
                }
                checked_elems += n;
            }
        }
        crate::say!("real fidelity weight elems checked: {checked_elems}");
        assert!(checked_elems > 1_000_000, "too few weight elems checked: {checked_elems}");
        // (b) dots on sampled dense/expert rows.
        let mut seed = 0x2545_F491u32;
        let mut rnd = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        let mut checked_dots = 0usize;
        let pick = |needle: &str| k.entries.iter().find(|e| e.name.contains(needle)).map(|e| (e.name.clone(), e.dims[0] as usize));
        let dot_tensors: Vec<(String, usize)> = [
            pick("blk.0.attn_q"), pick("blk.0.attn_output"), pick("blk.0.ffn_gate_exps"),
            pick("blk.0.ffn_up_exps"), pick("blk.0.ffn_down_exps"),
            pick("blk.35.ffn_gate_exps"), pick("blk.35.ffn_down_exps"), pick("output.weight")
                .filter(|(n, _)| n == "output.weight"),
        ].into_iter().flatten().collect();
        for (name, cols) in &dot_tensors {
            let name = name.as_str();
            let cols = *cols;
            let ti = g.tensors.get(name).unwrap_or_else(|| panic!("no tensor {name}"));
            let bti = gb.tensors.get(name).unwrap_or_else(|| panic!("no bf16 tensor {name}"));
            let q4 = g.bytes(ti);
            let bf = gb.bytes(bti);
            let ks = KlsbSlice::resolve(&k, &g, q4).unwrap_or_else(|| panic!("resolve None for {name}"));
            let n_rows = (ks.entry.n_elems / cols as u64) as usize;
            let mut rows: Vec<usize> = (0..16).map(|_| (rnd() as usize) % n_rows).collect();
            rows.extend([0, 1, n_rows - 1]);
            for &r in &rows {
                for kind in 0..2 {
                    let x: Vec<f32> = (0..cols).map(|i| match kind {
                        0 => (((rnd() % 2001) as i32 - 1000) as f32) * 0.004,
                        _ => (((i * 17 + r * 31) % 89) as f32) / 44.0 - 1.0,
                    }).collect();
                    let xb = bf16_round_vec(&x);
                    let want = ks.exact_dot_row_bf16_fused(r, cols, &xb, 1.0);
                    let row_bytes = &bf[r * cols * 2..(r + 1) * cols * 2];
                    let got = exact_dot_row_bf16_canonical(row_bytes, &xb) * 1.0;
                    assert_eq!(got.to_bits(), want.to_bits(), "{name} r={r} kind={kind}: bf16={got} klsb={want}");
                    checked_dots += 1;
                }
            }
        }
        crate::say!("real fidelity dots checked: {checked_dots}");
        assert!(checked_dots > 200, "too few dots checked: {checked_dots}");
    }

    /// Perf probe (Pass 61): fused-dot throughput per sidecar version on the same tensor/rows.
    /// Ignored; needs RS_REAL_GGUF + RS_REAL_KLSB (v4) and RS_REAL_KLSB_V6 (defaults to the
    /// sibling engram.v6.klsb). Prints Gelem/s for v4 vs v6 fused dots over identical rows.
    #[test]
    #[ignore = "needs RS_REAL_GGUF / RS_REAL_KLSB / RS_REAL_KLSB_V6 real files"]
    fn bench_v4_vs_v6_fused_dot() {
        let gguf_path = std::env::var("RS_REAL_GGUF").unwrap_or_else(|_| "../Qwen4-35B-A3B-Q4_0.gguf".to_owned());
        let v4_path = std::env::var("RS_REAL_KLSB").unwrap_or_else(|_| "../Qwen4-35B-A3B-engram.v4.klsb".to_owned());
        let v6_path = std::env::var("RS_REAL_KLSB_V6").unwrap_or_else(|_| "../Qwen4-35B-A3B-engram.v6.klsb".to_owned());
        let (Ok(k4), Ok(k6), Ok(g)) = (Klsb::open(std::path::Path::new(&v4_path)), Klsb::open(std::path::Path::new(&v6_path)), Gguf::open(std::path::Path::new(&gguf_path))) else {
            crate::say!("skipping v4/v6 dot bench: files missing");
            return;
        };
        if k4.validate_against(&g).is_err() || k6.validate_against(&g).is_err() {
            crate::say!("skipping v4/v6 dot bench: validate_against failed");
            return;
        }
        for (name, cols) in [("blk.0.ffn_gate_exps.weight", 2048usize), ("blk.0.ffn_down_exps.weight", 512)] {
            let ti = g.tensors.get(name).unwrap();
            let bytes = g.bytes(ti);
            let ks4 = KlsbSlice::resolve(&k4, &g, bytes).unwrap();
            let ks6 = KlsbSlice::resolve(&k6, &g, bytes).unwrap();
            assert!(ks6.entry.v6_qwidth && !ks4.entry.v6_qwidth);
            let x: Vec<f32> = (0..cols).map(|i| bf16_bits_to_f32(bf16_round_f32_bits(((i * 37 % 211) as f32) / 53.0 - 2.0))).collect();
            let n_rows = 64usize;
            let iters = 30usize;
            for (tag, ks) in [("v4", &ks4), ("v6", &ks6)] {
                // warmup (page faults)
                let mut sink = 0f32;
                for r in 0..n_rows { sink += ks.exact_dot_row_bf16_fused(r, cols, &x, 1.0); }
                let t = std::time::Instant::now();
                for _ in 0..iters {
                    for r in 0..n_rows { sink += ks.exact_dot_row_bf16_fused(r, cols, &x, 1.0); }
                }
                let dt = t.elapsed().as_secs_f64();
                let elems = (n_rows * iters * cols) as f64;
                println!("{tag} {name}: {:.2} Gelem/s ({:.1} ms/dot-row-set, sink={sink})", elems / dt / 1e9, dt * 1e3 / iters as f64);
                // Split: reconstruct-only (prepare + walk, no dot) and dot-only (pre-widened rows).
                let k = ks.klsb;
                let mut buf = vec![0u16; 256];
                for blk in 0..256u64 { k.reconstruct_bf16_bits(ks.entry, ks.q4, blk * 256, &mut buf); }
                let t = std::time::Instant::now();
                let mut acc2 = 0u64;
                for _ in 0..iters {
                    for blk in 0..(n_rows * cols / 256) as u64 {
                        k.reconstruct_bf16_bits(ks.entry, ks.q4, blk * 256, &mut buf);
                        acc2 += buf[0] as u64 + buf[255] as u64;
                    }
                }
                let dt = t.elapsed().as_secs_f64();
                println!("{tag} {name} reconstruct: {:.2} Gelem/s (acc={acc2})", (n_rows * iters * cols) as f64 / dt / 1e9);
                // Sub-phase timings: q0 mask alone, compact-pool decode alone.
                {
                    let e = ks.entry;
                    let rec_s = k.rec_slice(e).unwrap();
                    let idx_s = k.idx_slice(e).unwrap();
                    let iw = e.idx_width as usize;
                    let get_idx = |b: u64| -> u64 {
                        let at = b as usize * iw;
                        if iw == 4 { u32::from_le_bytes(idx_s[at..at + 4].try_into().unwrap()) as u64 } else { u64::from_le_bytes(idx_s[at..at + 8].try_into().unwrap()) }
                    };
                    let total_blocks = (iters * n_rows * cols / 256) as u64;
                    let t = std::time::Instant::now();
                    let mut acc3 = 0usize;
                    for it in 0..total_blocks {
                        let blk = it % 64;
                        let (_bmp, c, _) = v4_q0_mask_count(ks.q4, e.n_elems, blk).unwrap();
                        acc3 += c;
                    }
                    println!("{tag} {name} q0mask-only: {:.2} Gelem/s (acc={acc3})", (total_blocks * 256) as f64 / t.elapsed().as_secs_f64() / 1e9);
                    let mut pool_s2 = [0u16; 256];
                    let t = std::time::Instant::now();
                    let mut acc4 = 0usize;
                    for it in 0..total_blocks {
                        let blk = it % 64;
                        let (s, e2) = (get_idx(blk) as usize, get_idx(blk + 1) as usize);
                        let rec = &rec_s[s..e2];
                        // pool payload = trailing bytes after lo stream; approximate with last 128B for timing shape
                        let take = rec.len().min(160);
                        let n_esc = (rec.len().saturating_sub(200)) / 2;
                        if n_esc > 0 && n_esc <= 256 {
                            let _ = decode_compact_pool(&rec[rec.len() - take.min(rec.len())..], Some(n_esc), &mut pool_s2);
                        }
                        acc4 += pool_s2[0] as usize;
                    }
                    println!("{tag} {name} pooldecode-approx: {:.2} Gelem/s (acc={acc4})", (total_blocks * 256) as f64 / t.elapsed().as_secs_f64() / 1e9);
                }
                // Prepare-only timing (validate_v4_record incl. q0 mask, unpack, pool decode).
                {
                    let mut pool_s = [0u16; 256];
                    let mut lo_s = [0u8; 256];
                    let e = ks.entry;
                    let rec_s = k.rec_slice(e).unwrap();
                    let idx_s = k.idx_slice(e).unwrap();
                    let iw = e.idx_width as usize;
                    let get_idx = |b: u64| -> u64 {
                        let at = b as usize * iw;
                        if iw == 4 { u32::from_le_bytes(idx_s[at..at + 4].try_into().unwrap()) as u64 } else { u64::from_le_bytes(idx_s[at..at + 8].try_into().unwrap()) }
                    };
                    let t = std::time::Instant::now();
                    let mut ok = 0usize;
                    for it in 0..(iters * n_rows * cols / 256) {
                        let blk = (it % 64) as u64;
                        let (s, e2) = (get_idx(blk) as usize, get_idx(blk + 1) as usize);
                        let ctx = validate_v4_record(&k.path, &e.name, blk, e.n_elems, ks.q4, e.v4_bitmap_mode, e.v4_compact_pool, e.v6_qwidth, &rec_s[s..e2], &mut pool_s, &mut lo_s).unwrap();
                        ok += ctx.pool_len;
                    }
                    let dt = t.elapsed().as_secs_f64();
                    println!("{tag} {name} prepare-only: {:.2} Gelem/s (ok={ok})", (iters * n_rows * cols) as f64 / dt / 1e9);
                }
                let wide: Vec<f32> = buf.iter().map(|&b| bf16_bits_to_f32(b)).collect();
                let t = std::time::Instant::now();
                let mut s2 = 0f32;
                for _ in 0..iters * n_rows { s2 += exact_dot_row(&wide, &x[..256.min(cols)]); }
                let dt = t.elapsed().as_secs_f64();
                println!("{tag} {name} dot256-only: {:.2} Gelem/s (sink={s2})", (iters * n_rows * 256) as f64 / dt / 1e9);
            }
        }
    }

    /// Real-sidecar parity: production fused AVX2 v4 dot (`exact_dot_row_bf16_fused`, the CPU prefill/decode
    /// bypass) vs the scalar walk dot on the actual engram.v4.klsb at real expert widths. Fixture tests only
    /// cover cols=256 for v4; a tree/order divergence at 2048/512 would split CPU-bypass from GPU-grouped
    /// experts in prefill. Ignored unless the real files are present (RS_REAL_GGUF / RS_REAL_KLSB override).
    #[test]
    #[ignore = "needs the real Qwen4 GGUF + engram.v4.klsb (RS_REAL_GGUF / RS_REAL_KLSB)"]
    fn real_v4_fused_dot_matches_scalar() {
        let gguf_path = std::env::var("RS_REAL_GGUF").unwrap_or_else(|_| "../Qwen4-35B-A3B-Q4_0.gguf".to_owned());
        let klsb_path = std::env::var("RS_REAL_KLSB").unwrap_or_else(|_| "../Qwen4-35B-A3B-engram.v4.klsb".to_owned());
        let Ok(k) = Klsb::open(std::path::Path::new(&klsb_path)) else { crate::say!("skipping: no klsb at {klsb_path}"); return; };
        let Ok(g) = Gguf::open(std::path::Path::new(&gguf_path)) else { crate::say!("skipping: no gguf at {gguf_path}"); return; };
        if let Err(e) = k.validate_against(&g) { crate::say!("skipping: validate_against: {e:#}"); return; }
        let mut seed = 0x2545_F491u32;
        let mut rnd = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        let mut checked = 0usize;
        for (name, cols) in [("blk.0.ffn_gate_exps.weight", 2048usize), ("blk.0.ffn_up_exps.weight", 2048), ("blk.0.ffn_down_exps.weight", 512), ("blk.7.ffn_gate_exps.weight", 2048), ("blk.7.ffn_down_exps.weight", 512)] {
            let Some(t) = g.tensors.get(name) else { crate::say!("no tensor {name}"); continue };
            let bytes = g.bytes(t);
            let Some(ks) = KlsbSlice::resolve(&k, &g, bytes) else { crate::say!("resolve None for {name} ({} bytes)", bytes.len()); continue };
            let n_rows = (bytes.len() / 18 * 32) / cols;
            let sample: Vec<usize> = (0..24).map(|i| ((rnd() as usize) % n_rows.max(1)).min(n_rows - 1) + if i == 0 { 0 } else { 0 }).collect();
            let mut rows: Vec<usize> = sample;
            rows.extend([0, 1, 2, 511 % n_rows.max(1), n_rows - 1]);
            for &r in &rows {
                let elem0 = ks.elem_base + r as u64 * cols as u64;
                let mut row = vec![0f32; cols];
                k.reconstruct_f32_cached_scalar_v4(ks.entry, ks.q4, elem0, &mut row);
                for kind in 0..3 {
                    let x: Vec<f32> = (0..cols).map(|i| match kind {
                        0 => (((i * 37 + r * 13) % 101) as f32 - 50.0) * 0.013,
                        1 => (((rnd() % 2001) as i32 - 1000) as f32) * 0.004,
                        _ => if i % 3 == 0 { 2.5 } else { -0.75 },
                    }).collect();
                    let xr = bf16_round_vec(&x);
                    let want = exact_dot_row_scalar(&row, &xr);
                    let got = ks.exact_dot_row_bf16_fused(r, cols, &xr, 1.0);
                    assert_eq!(got.to_bits(), want.to_bits(), "real v4 fused vs scalar {name} r={r} kind={kind} got={got:?} want={want:?}");
                    let mut wbuf = vec![0f32; cols];
                    let got2 = ks.exact_dot_row_bf16(r, cols, &xr, 1.0, &mut wbuf);
                    assert_eq!(got2.to_bits(), want.to_bits(), "real v4 reconstruct-dot vs scalar {name} r={r} kind={kind}");
                    checked += 1;
                }
            }
        }
        crate::say!("real v4 fused-vs-scalar dots checked: {checked}");
    }

    #[test]
    fn v4_compact_pool_roundtrip_and_gpu_host_helpers() {
        let dims = [256u64, 3];
        let n_elems = 768usize;
        for (tag, bitmap, idx_width) in [
            ("q0-cp-u32", false, 4u8),
            ("bitmap-cp-u64", true, 8u8),
        ] {
            let fx = build_v4_fixture(tag, &dims, 0x7c0f, bitmap, Some(idx_width), true);
            let g = Gguf::open(&fx.gguf_path).unwrap();
            let k = Klsb::open(&fx.klsb_path).unwrap();
            k.validate_against(&g).unwrap();
            k.validate_deep_against(&g).unwrap();
            let e = k.get(fx.name).unwrap();
            assert!(e.v4_compact_pool);
            assert!(fx.compact_pool);
            assert_eq!(e.v4_bitmap_mode, bitmap);
            assert_eq!(e.idx_width, idx_width);
            assert_eq!(e.nblocks, 3);
            let mut got = vec![0u16; n_elems];
            k.reconstruct_bf16_into(e, &fx.q4, 0, &mut got);
            assert_eq!(got, fx.targets);
            let mut gotf = vec![0f32; 300];
            k.reconstruct_f32_cached(e, &fx.q4, 128, &mut gotf);
            for (j, &t) in fx.targets[128..428].iter().enumerate() {
                assert_eq!(gotf[j].to_bits(), bf16_bits_to_f32(t).to_bits());
            }
            let xraw = varied_activations(256, 1);
            let xr = bf16_round_vec(&xraw);
            let row_w: Vec<f32> = fx.targets[..256].iter().map(|&b| bf16_bits_to_f32(b)).collect();
            let want = exact_dot_row_scalar(&row_w, &xr) * 0.5;
            assert_eq!(k.exact_dot_bf16(e, &fx.q4, 0, 256, &xr, 0.5).to_bits(), want.to_bits());

            // GPU host helpers: full and partial ranges, rebased u32/u64, per-block spans.
            let full4 = k.validated_block_range_q4(e, Some(&fx.q4), 0, 3, Some(4)).unwrap();
            assert_eq!((full4.rec_start, full4.rec_end), (0, e.rec_bytes));
            assert_eq!(full4.rec.len() as u64, e.rec_bytes);
            assert_eq!(full4.version, VERSION_V4);
            assert_eq!(full4.idx_width, idx_width);
            assert_eq!(full4.out_idx_width, 4);
            assert!(full4.v4_compact_pool);
            assert_eq!(full4.idx.len(), 3 * 4);
            let offs: Vec<u64> = (0..3).map(|b| k.idx_u64(e, b).unwrap()).collect();
            assert_eq!(offs[0], 0);
            for b in 0..3 {
                let v = u32::from_le_bytes(full4.idx[b * 4..b * 4 + 4].try_into().unwrap()) as u64;
                assert_eq!(v, offs[b]);
            }
            let partial8 = k.validated_block_range_q4(e, Some(&fx.q4), 1, 2, Some(8)).unwrap();
            assert_eq!((partial8.rec_start, partial8.rec_end), (offs[1], e.rec_bytes));
            assert_eq!(partial8.out_idx_width, 8);
            assert_eq!(partial8.idx.len(), 2 * 8);
            assert_eq!(u64::from_le_bytes(partial8.idx[..8].try_into().unwrap()), 0);
            assert_eq!(u64::from_le_bytes(partial8.idx[8..16].try_into().unwrap()), offs[2] - offs[1]);
            assert_eq!(partial8.rec, &k.rec_slice(e).unwrap()[offs[1] as usize..e.rec_bytes as usize]);
            let spans = k.validated_block_spans(e, Some(&fx.q4), 0, 3).unwrap();
            assert_eq!(spans.len(), 3);
            for (b, sp) in spans.iter().enumerate() {
                assert_eq!(sp.rec_start, offs[b]);
                assert_eq!(sp.rec_end, if b < 2 { offs[b + 1] } else { e.rec_bytes });
            }
            let (rs, re, rec1) = k.validated_block_record(e, Some(&fx.q4), 1).unwrap();
            assert_eq!((rs, re), (offs[1], offs[2]));
            let rec_all = k.rec_slice(e).unwrap();
            assert_eq!(rec1, &rec_all[rs as usize..re as usize]);
            assert_eq!(rec1.len() as u64, re - rs);
            let bytes = g.bytes(g.tensors.get(fx.name).unwrap());
            let ks = KlsbSlice::resolve(&k, &g, bytes).unwrap();
            assert_eq!(ks.block_geometry(3, 256).unwrap(), (0, 3));
            assert_eq!(k.slice_geometry(&ks, 3, 256).unwrap(), (0, 3));
            assert!(k.validated_block_range_q4(e, Some(&fx.q4), 0, 0, Some(4)).is_err());
            assert!(k.validated_block_range_q4(e, Some(&fx.q4), 3, 1, Some(4)).is_err());
            if !bitmap {
                assert!(k.validated_block_range_with(e, None, 0, 3, Some(4)).is_err(),
                        "q0 compact validation requires paired Q4 bytes");
            }
            let raw = std::fs::read(&fx.klsb_path).unwrap();
            let rec_off = e.rec_off as usize;
            let mut corrupt_block = None;
            for b in 0..3usize {
                let b_start = offs[b] as usize;
                let b_len = (if b < 2 { offs[b + 1] } else { e.rec_bytes } - offs[b]) as usize;
                let prefix = if bitmap {
                    let bmp = &raw[rec_off + b_start..rec_off + b_start + 32];
                    let esc: usize = bmp.iter().map(|x| x.count_ones() as usize).sum();
                    32 + (256 - esc)
                } else {
                    let (_, q0_count, _) = v4_q0_mask_count(&fx.q4, n_elems as u64, b as u64).unwrap();
                    256 - q0_count
                };
                if b_len > prefix {
                    corrupt_block = Some((b, b_start, prefix));
                    break;
                }
            }
            let (corrupt_block_idx, b_start, prefix) = corrupt_block.expect("fixture needs a non-empty compact pool");
            // Reserved header bits must be rejected by both deep validation and decoding.
            let mut bad = raw.clone();
            let at = rec_off + b_start + prefix + 2;
            bad[at] |= 0x08;
            let p = std::env::temp_dir().join(format!("strata-v4-cp-bad-{}-{tag}.klsb", std::process::id()));
            std::fs::write(&p, &bad).unwrap();
            let kb = Klsb::open(&p).unwrap();
            assert!(kb.validate_deep_against(&g).is_err());
            let eb = kb.get(fx.name).unwrap();
            let mut out = vec![0u16; n_elems];
            let msg = catch_panic_message(|| kb.reconstruct_bf16_into(eb, &fx.q4, 0, &mut out));
            assert!(msg.contains("compact pool") && msg.contains(fx.name), "compact pool panic: {msg}");
            assert_eq!(corrupt_block_idx < 3, true);
            let _ = std::fs::remove_file(&p);
            // Malformed index range must be rejected by the upload helper.
            let mut bad = raw.clone();
            let idx_at = e.idx_off as usize + e.idx_width as usize; // block 1
            if idx_width == 4 {
                bad[idx_at..idx_at + 4].copy_from_slice(&(0u32).to_le_bytes());
            } else {
                bad[idx_at..idx_at + 8].copy_from_slice(&(0u64).to_le_bytes());
            }
            let p = std::env::temp_dir().join(format!("strata-v4-cp-badidx-{}-{tag}.klsb", std::process::id()));
            std::fs::write(&p, &bad).unwrap();
            let kb = Klsb::open(&p).unwrap();
            let eb = kb.get(fx.name).unwrap();
            assert!(kb.validated_block_range_q4(eb, Some(&fx.q4), 0, 3, Some(8)).is_err());
            assert!(kb.validated_block_range_q4(eb, Some(&fx.q4), 1, 1, Some(8)).is_err());
            let _ = std::fs::remove_file(&p);
            let _ = std::fs::remove_file(&fx.klsb_path);
            let _ = std::fs::remove_file(&fx.gguf_path);
        }
    }

    #[test]
    fn v4_trusted_fast_path_matches_full_validation_and_rejects_corrupt() {
        for &(bitmap_mode, compact_pool) in &[(false, true), (false, false), (true, true), (true, false)] {
            let tag = format!("trustedfast-{bitmap_mode}-{compact_pool}");
            let fx = build_v4_fixture(&tag, &[256, 4], 0x1357, bitmap_mode, Some(4), compact_pool);
            let k = Klsb::open(&fx.klsb_path).unwrap();
            let e = k.get(fx.name).unwrap();
            let n = fx.targets.len();
            assert!(!k.v4_range_trusted(e, 0, n as u64));
            let mut expected = vec![0u16; n];
            k.reconstruct_bf16_into(e, &fx.q4, 0, &mut expected);
            assert_eq!(expected, fx.targets);

            note_binding_verified(&fx.klsb_path);
            assert!(k.v4_range_trusted(e, 0, n as u64));
            let mut got = vec![0u16; n];
            k.reconstruct_bf16_into(e, &fx.q4, 0, &mut got);
            assert_eq!(got, expected);

            let mut pool_scratch = [0u16; 256];
            let mut lo_scratch = [0u8; 256];
            let mut bits_full = Vec::new();
            {
                let ctx = validate_v4_record(&k.path, &e.name, 0, e.n_elems, &fx.q4,
                    e.v4_bitmap_mode, e.v4_compact_pool, e.v6_qwidth, &fx.recs[0],
                    &mut pool_scratch, &mut lo_scratch).unwrap();
                walk_v4_block_bits(&fx.q4, e.n_elems, 0, &ctx, |_, b| bits_full.push(b));
            }
            let mut bits_fast = Vec::new();
            {
                let ctx = decode_v4_record_trusted(&k.path, &e.name, 0, e.n_elems, &fx.q4,
                    e.v4_bitmap_mode, e.v4_compact_pool, e.v6_qwidth, &fx.recs[0],
                    &mut pool_scratch, &mut lo_scratch);
                walk_v4_block_bits(&fx.q4, e.n_elems, 0, &ctx, |_, b| bits_fast.push(b));
            }
            assert_eq!(bits_fast, bits_full);

            let mut corrupt = fx.recs[0].clone();
            corrupt.truncate(corrupt.len() - 1);
            assert!(validate_v4_record(&k.path, &e.name, 0, e.n_elems, &fx.q4,
                e.v4_bitmap_mode, e.v4_compact_pool, e.v6_qwidth, &corrupt,
                &mut pool_scratch, &mut lo_scratch).is_err());
            let msg = catch_panic_message(|| k.decode_v4_block(e, &fx.q4, 0, &corrupt,
                &mut pool_scratch, &mut lo_scratch, false));
            assert!(msg.contains("malformed record framing") || msg.contains("compact pool"), "{msg}");

            let _ = std::fs::remove_file(&fx.klsb_path);
            let _ = std::fs::remove_file(&fx.gguf_path);
        }
    }

    #[test]
    fn v6_trusted_fast_path_matches_full_validation() {
        for (tag, dims, seed, force_w) in [
            ("v6-trusted-full", &[256u64, 12][..], 0x1234u64, None),
            ("v6-trusted-partial", &[544u64][..], 0x5678u64, None),
            ("v6-trusted-w8", &[256u64, 4][..], 0xfeedu64, Some(8)),
        ] {
            let (q4, targets) = v4_make_q4_and_targets(dims, seed);
            let n = targets.len();
            let recs = v6_encode_records(&q4, n, &targets);
            let fx = write_v4_files(tag, "blk.0.test.weight", dims, q4, targets, recs,
                                    false, force_w, true, VERSION_V6,
                                    V4_FLAG_COMPACT_POOL | V6_FLAG_QWIDTH);
            let k = Klsb::open(&fx.klsb_path).unwrap();
            let e = k.get(fx.name).unwrap();
            assert!(!k.v4_range_trusted(e, 0, n as u64));
            let mut expected = vec![0u16; n];
            k.reconstruct_bf16_into(e, &fx.q4, 0, &mut expected);
            assert_eq!(expected, fx.targets);

            note_binding_verified(&fx.klsb_path);
            assert!(k.v4_range_trusted(e, 0, n as u64));
            assert!(k.validated[e.entry_index].get().is_none());
            let mut got = vec![0u16; n];
            k.reconstruct_bf16_into(e, &fx.q4, 0, &mut got);
            assert_eq!(got, expected);

            let mut pool_full = [0u16; 256];
            let mut lo_full = [0u8; 256];
            let mut pool_fast = [0u16; 256];
            let mut lo_fast = [0u8; 256];
            for (blk, rec) in fx.recs.iter().enumerate() {
                let blk = blk as u64;
                let (bmp_full, pool_len_full, bits_full, pool_bytes_full, lo_len_full, lo_bytes_full) = {
                    let ctx = validate_v4_record(&k.path, &e.name, blk, e.n_elems, &fx.q4,
                        e.v4_bitmap_mode, e.v4_compact_pool, e.v6_qwidth, rec,
                        &mut pool_full, &mut lo_full).unwrap();
                    let mut bits = Vec::new();
                    walk_v4_block_bits(&fx.q4, e.n_elems, blk, &ctx, |_, b| bits.push(b));
                    let esc_count: usize = ctx.esc_bmp.iter().map(|b| b.count_ones() as usize).sum();
                    let pool_bytes = unsafe { std::slice::from_raw_parts(ctx.pool_ptr, ctx.pool_len) }.to_vec();
                    let lo_bytes = lo_full[..256 - esc_count].to_vec();
                    (ctx.esc_bmp, ctx.pool_len, bits, pool_bytes, 256 - esc_count, lo_bytes)
                };
                let (bmp_fast, pool_len_fast, bits_fast, pool_bytes_fast, lo_len_fast, lo_bytes_fast) = {
                    let ctx = decode_v4_record_trusted(&k.path, &e.name, blk, e.n_elems, &fx.q4,
                        e.v4_bitmap_mode, e.v4_compact_pool, e.v6_qwidth, rec,
                        &mut pool_fast, &mut lo_fast);
                    let mut bits = Vec::new();
                    walk_v4_block_bits(&fx.q4, e.n_elems, blk, &ctx, |_, b| bits.push(b));
                    let esc_count: usize = ctx.esc_bmp.iter().map(|b| b.count_ones() as usize).sum();
                    let pool_bytes = unsafe { std::slice::from_raw_parts(ctx.pool_ptr, ctx.pool_len) }.to_vec();
                    let lo_bytes = lo_fast[..256 - esc_count].to_vec();
                    (ctx.esc_bmp, ctx.pool_len, bits, pool_bytes, 256 - esc_count, lo_bytes)
                };
                assert_eq!(bmp_fast, bmp_full, "{tag} block {blk} esc_bmp");
                assert_eq!(pool_len_fast, pool_len_full, "{tag} block {blk} pool_len");
                assert_eq!(lo_len_fast, lo_len_full, "{tag} block {blk} lo_len");
                assert_eq!(lo_bytes_fast, lo_bytes_full, "{tag} block {blk} lo");
                assert_eq!(pool_bytes_fast, pool_bytes_full, "{tag} block {blk} pool");
                assert_eq!(bits_fast, bits_full, "{tag} block {blk} bits");
            }

            let mut corrupt = fx.recs[0].clone();
            corrupt.truncate(corrupt.len() - 1);
            assert!(validate_v4_record(&k.path, &e.name, 0, e.n_elems, &fx.q4,
                e.v4_bitmap_mode, e.v4_compact_pool, e.v6_qwidth, &corrupt,
                &mut pool_full, &mut lo_full).is_err());

            let _ = std::fs::remove_file(&fx.klsb_path);
            let _ = std::fs::remove_file(&fx.gguf_path);
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn v6_unpack8_matches_scalar() {
        if !is_x86_feature_detected!("avx2") { return; }
        for bit_in in 0..8u32 {
            for seed in 0..20u64 {
                let mut packed = [0u8; 32];
                for (i, b) in packed.iter_mut().enumerate() {
                    *b = ((i as u64 * 37 + seed * 13 + 7) & 0xff) as u8;
                }
                let mut widths = [0u8; 8];
                let mut want = [0u8; 8];
                let mut off = bit_in;
                for i in 0..8usize {
                    let w = (((seed + i as u64 * 3) % 4) + 5) as u32;
                    widths[i] = if i == 3 { 0 } else { w as u8 };
                }
                let mut wcnt = 0usize;
                for i in 0..8usize {
                    let w = widths[i] as u32;
                    if w == 0 { continue; }
                    let start = off as usize;
                    let mut bits = 0u64;
                    for k in 0..((start % 8 + w as usize + 7) / 8) {
                        bits |= (packed[start / 8 + k] as u64) << (8 * k);
                    }
                    want[wcnt] = ((bits >> (start % 8)) & ((1u64 << w) - 1)) as u8;
                    wcnt += 1;
                    off += w;
                }
                let mut got = [0u8; 8];
                let (cnt, consumed) = unsafe { super::v6_unpack8_avx2(packed.as_ptr(), &widths, bit_in, got.as_mut_ptr()) };
                assert_eq!(cnt, wcnt, "bit_in {bit_in} seed {seed}");
                assert_eq!(consumed, off - bit_in, "consumed bit_in {bit_in} seed {seed}");
                assert_eq!(&got[..cnt], &want[..cnt], "vals bit_in {bit_in} seed {seed} widths {widths:?} packed {:?}", &packed[..16]);
            }
        }
    }
}

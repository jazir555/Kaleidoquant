//! Per-expert VRAM cache for routed experts. Experts of equal byte size share a pool of slots; each slot holds one
//! expert's gate, up and down matrices back to back. A per-layer table maps expert id to slot (-1 = on the CPU).
//! Routing counts decay over time; `adapt` swaps the coldest resident experts for the hottest missed ones.

use crate::backend::{Backend, Buf, GpuTensor, KlsbSide, PinnedHost, PleOffload, PLE_OFFLOAD_SLOTS};
use crate::model::Model;
use crate::quant::GgmlType;
use anyhow::Context;
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, LazyLock, Mutex};

/// Share of each count kept per `adapt` (every 8 tokens by default): `counts` and `long`.
const KEEP: f32 = 0.95;
const LONG_KEEP: f32 = 0.999;

pub const MATS: [&str; 3] = ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"];

#[derive(Clone, Copy)]
pub struct Mat {
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
    pub off: usize,
    pub bytes: usize,
    pub scale: f32,
    /// KLSB sidecar layout in a pool slot (side_idx_bytes == 0: none).
    pub side_idx_off: usize,
    pub side_rec_off: usize,
    pub side_idx_bytes: usize,
    pub side_rec_cap: usize,
    pub side_blocks: usize,
    /// Source sidecar kernel metadata (kept even for decoded BF16 slots for prefill staging).
    pub side_version: u32,
    pub side_idx_width: u8,
    pub side_v4_bitmap_mode: bool,
    pub side_v4_compact_pool: bool,
    /// Decoded BF16 layout in the slot (when nonzero): offset and bytes of this matrix.
    pub bf16_off: usize,
    pub bf16_bytes: usize,
    /// Whether the source tensor is sidecar-backed even when the slot layout is decoded BF16 (no record/index
    /// sections in the slot; prefill staging still uploads the source sidecar for missed experts).
    pub klsb_src: bool,
}

pub(crate) const MAT_EMPTY: Mat = Mat {
    ty: GgmlType::F32, rows: 0, cols: 0, off: 0, bytes: 0, scale: 1.0,
    side_idx_off: 0, side_rec_off: 0, side_idx_bytes: 0, side_rec_cap: 0, side_blocks: 0,
    side_version: 2, side_idx_width: 8, side_v4_bitmap_mode: false, side_v4_compact_pool: false,
    bf16_off: 0, bf16_bytes: 0, klsb_src: false,
};

impl Mat {
    pub fn has_klsb_side(&self) -> bool { self.side_idx_bytes != 0 }
    pub fn klsb_source(&self) -> bool { self.klsb_src || self.has_klsb_side() }
    pub fn decoded_bf16(&self) -> bool { self.bf16_bytes != 0 }
    pub fn klsb_kernel_flags(&self) -> u32 {
        crate::backend::klsb_kernel_flags(self.side_version, self.side_idx_width, self.side_v4_bitmap_mode, self.side_v4_compact_pool)
    }
}

#[derive(Clone, Copy)]
struct SideNeed {
    blocks: usize,
    idx_bytes: usize,
    rec_cap: usize,
    version: u32,
    idx_width: u8,
    v4_bitmap: bool,
    v4_compact: bool,
}

/// Slot stride of a pool: q4 matrices [0, base), then per-matrix sidecar index + record sections.
fn pooled_slot_bytes(base: usize, idx: &[usize; 3], cap: &[usize; 3]) -> usize {
    let mut o = base;
    for i in 0..3 {
        if idx[i] != 0 {
            o = o.next_multiple_of(8);
            o += idx[i];
            o += cap[i];
        }
    }
    o.next_multiple_of(16)
}

fn klsb_idx_at(idx: &[u8], block: u64, width: u8) -> anyhow::Result<u64> {
    let w = width as usize;
    anyhow::ensure!(w == 4 || w == 8, "klsb: invalid index width {width}");
    let at = usize::try_from(block).ok().and_then(|b| b.checked_mul(w)).context("klsb: index offset overflow")?;
    let bytes = idx.get(at..at.checked_add(w).context("klsb: index offset overflow")?).context("klsb: index block out of range")?;
    Ok(match width { 4 => u32::from_le_bytes(bytes.try_into().unwrap()) as u64, _ => u64::from_le_bytes(bytes.try_into().unwrap()) })
}

/// Per-expert sidecar need of an expert matrix when `whole` is KLSB-backed. Requires the pool layout assumption:
/// every expert is a whole number of 256-element sidecar blocks starting at the tensor's block 0.
fn klsb_side_need(m: &Model, il: usize, name: &str, mat: &Mat, n_expert: usize) -> anyhow::Result<Option<SideNeed>> {
    let whole = m.w.layer(il, name)?;
    let Some(ks) = m.klsb_slice(&whole) else { return Ok(None) };
    anyhow::ensure!(mat.ty == GgmlType::Q4_0, "klsb: expert tensor blk.{il}.{name} is {} but matches a sidecar entry", mat.ty.name());
    anyhow::ensure!(ks.elem_base == 0, "klsb: expert tensor blk.{il}.{name} is a sidecar slice at {} (expected the whole tensor)", ks.elem_base);
    let elems = (mat.rows as u64).checked_mul(mat.cols as u64).context("klsb: expert matrix size overflow")?;
    anyhow::ensure!(elems > 0 && elems % 256 == 0,
        "klsb: expert matrix blk.{il}.{name} has {elems} elements, not a positive multiple of 256 (sidecar pools need 256-element experts)");
    let total = elems.checked_mul(n_expert as u64).context("klsb: expert tensor size overflow")?;
    let blocks = elems / 256;
    anyhow::ensure!(ks.entry.nblocks == total / 256,
        "klsb: expert tensor blk.{il}.{name} has {} sidecar blocks, expected {}", ks.entry.nblocks, total / 256);
    let idx = ks.klsb.idx_slice(ks.entry).context("klsb: expert index slice unavailable")?;
    let idx_width = if ks.entry.version == 4 || ks.entry.version == 6 { ks.entry.idx_width } else { 8 };
    anyhow::ensure!(idx_width == 4 || idx_width == 8, "klsb: expert tensor blk.{il}.{name}: invalid index width {idx_width}");
    let mut rec_cap = 0usize;
    for e in 0..n_expert {
        let b0 = e as u64 * blocks;
        let b1 = b0 + blocks;
        let start = klsb_idx_at(idx, b0, ks.entry.idx_width)?;
        let end = if b1 < ks.entry.nblocks { klsb_idx_at(idx, b1, ks.entry.idx_width)? } else { ks.entry.rec_bytes };
        anyhow::ensure!(start <= end && end <= ks.entry.rec_bytes,
            "klsb: expert {e} of blk.{il}.{name}: record range {start}..{end} outside rec_bytes {}", ks.entry.rec_bytes);
        rec_cap = rec_cap.max(usize::try_from(end - start).context("klsb: expert record length overflow")?);
    }
    let idx_bytes = (blocks as usize)
        .checked_mul(idx_width as usize)
        .and_then(|n| n.checked_add(if ks.entry.version == 4 || ks.entry.version == 6 { idx_width as usize } else { 0 }))
        .context("klsb: expert index size overflow")?;
    Ok(Some(SideNeed {
        blocks: blocks as usize, idx_bytes, rec_cap,
        version: ks.entry.version, idx_width,
        v4_bitmap: ks.entry.v4_bitmap_mode, v4_compact: ks.entry.v4_compact_pool,
    }))
}

/// Per-matrix expert sidecar need of layer `il` (index bytes, maximum record bytes, sidecar blocks): a non-fallible
/// view of the geometry `ExpertCache::new_in` validates, for sizing prefill staging without a device or cache.
pub(crate) fn klsb_layer_side_needs(m: &Model, il: usize) -> [Option<(usize, usize, usize)>; 3] {
    let n = m.cfg.n_expert;
    let mut out = [None; 3];
    for (i, name) in MATS.iter().enumerate() {
        let Ok(whole) = m.w.layer(il, name) else { continue };
        let t = whole.expert(0, n);
        if t.ty != GgmlType::Q4_0 { continue; }
        let mat = Mat { ty: t.ty, rows: t.rows, cols: t.cols, off: 0, bytes: t.data.len(), scale: t.scale, ..MAT_EMPTY };
        if let Ok(Some(s)) = klsb_side_need(m, il, name, &mat, n) {
            out[i] = Some((s.idx_bytes, s.rec_cap, s.blocks));
        }
    }
    out
}

/// Per-expert sidecar validation result and its rebased index. Validating all blocks of a sidecar entry and
/// rebuilding the rebased u64 index is done once per expert/range and reused by later staging uploads.
#[derive(Clone, PartialEq, Eq, Hash)]
struct KlsbRangeKey {
    idx_ptr: usize,
    idx_len: usize,
    rec_ptr: usize,
    rec_len: usize,
    q4_ptr: usize,
    q4_len: usize,
    rec_off: u64,
    idx_off: u64,
    rec_bytes: u64,
    nblocks: u64,
    block_start: u64,
    block_count: u64,
    version: u32,
    idx_width: u8,
    v4_bitmap: bool,
    v4_compact: bool,
    fingerprint: u64,
}

struct CachedKlsbRange {
    rec_start: usize,
    rec_end: usize,
    idx: Arc<[u8]>,
    tick: u64,
}

struct KlsbUploadCache {
    map: HashMap<KlsbRangeKey, CachedKlsbRange>,
    order: VecDeque<(KlsbRangeKey, u64)>,
    bytes: usize,
    tick: u64,
    cap: usize,
}

impl KlsbUploadCache {
    fn new() -> Self {
        let cap = std::env::var("STRATA_KLSB_UPLOAD_CACHE_MB").ok().and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(64usize << 20, |mb| mb << 20);
        Self { map: HashMap::new(), order: VecDeque::new(), bytes: 0, tick: 0, cap }
    }

    fn evict_to(&mut self, extra: usize) {
        while self.bytes.saturating_add(extra) > self.cap {
            let Some((key, tick)) = self.order.pop_front() else { break };
            if self.map.get(&key).is_some_and(|v| v.tick == tick) {
                if let Some(old) = self.map.remove(&key) {
                    self.bytes = self.bytes.saturating_sub(old.idx.len());
                }
            }
        }
    }
}

static KLSB_UPLOAD_CACHE: LazyLock<Mutex<KlsbUploadCache>> = LazyLock::new(|| Mutex::new(KlsbUploadCache::new()));

fn klsb_range_fingerprint(ks: &crate::klsb::KlsbSlice<'_>, idx_s: &[u8], rec_s: &[u8]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    ks.entry.name.hash(&mut h);
    ks.entry.n_elems.hash(&mut h);
    for s in [idx_s, rec_s] {
        s.len().hash(&mut h);
        let head = s.len().min(64);
        s[..head].hash(&mut h);
        let tail = s.len().min(64);
        s[s.len() - tail..].hash(&mut h);
    }
    // v4 q0 validation consumes the paired Q4_0 bytes, so distinguish the slice contents too.
    let q = ks.q4;
    q.len().hash(&mut h);
    let head = q.len().min(64);
    q[..head].hash(&mut h);
    let tail = q.len().min(64);
    q[q.len() - tail..].hash(&mut h);
    h.finish()
}

/// Validated and rebased upload streams for one KLSB block range (record slice bounds + device index bytes).
pub(crate) struct KlsbUpload {
    pub rec_start: usize,
    pub rec_end: usize,
    pub idx: Arc<[u8]>,
    pub version: u32,
    pub idx_width: u8,
    pub v4_bitmap_mode: bool,
    pub v4_compact_pool: bool,
}

/// Validate (and cache) one expert matrix's sidecar block range: returns the record bounds and the rebased index
/// stream at the device index width (v2: u64, v4: the entry's u32/u64 width). v4 streams append one sentinel entry
/// holding the record slice byte length so kernels can frame the final block without an extra length argument.
pub(crate) fn klsb_validated_upload_info(
    ks: &crate::klsb::KlsbSlice<'_>,
    block_start: u64,
    block_count: u64,
) -> anyhow::Result<KlsbUpload> {
    let e = ks.entry;
    let idx_s = ks.klsb.idx_slice(e).with_context(|| format!("klsb: index slice unavailable for {}", e.name))?;
    let rec_s = ks.klsb.rec_slice(e).with_context(|| format!("klsb: record slice unavailable for {}", e.name))?;
    let out_width = if e.version == 4 || e.version == 6 { e.idx_width } else { 8 };
    // Validated-bitmap fast path: the entry was deep-validated once at load (or on first
    // use), so skip the fingerprint + upload cache entirely — fingerprinting re-touches
    // rec/Q4 head/tail pages, which is exactly the double-touch this path exists to avoid.
    // `validated_block_range_with` then does bounds + rebasing arithmetic only and returns
    // byte-identical rec/idx (v4/v6 sentinel appended here, identical to the slow path).
    if ks.klsb.entry_range_validated(e, block_start, block_count) {
        let range = ks.klsb.validated_block_range_with(e, Some(ks.q4), block_start, block_count, Some(out_width))?;
        let rec_start = usize::try_from(range.rec_start).context("klsb: record start offset overflow")?;
        let rec_end = usize::try_from(range.rec_end).context("klsb: record end offset overflow")?;
        anyhow::ensure!(rec_start <= rec_end && rec_end <= rec_s.len(), "klsb: validated record range out of bounds");
        anyhow::ensure!(range.idx_width == e.idx_width && range.out_idx_width == out_width, "klsb: validated index width mismatch");
        let mut raw_idx = range.idx;
        if e.version == 4 || e.version == 6 {
            let rec_len = (rec_end - rec_start) as u64;
            if out_width == 4 {
                let v = u32::try_from(rec_len).context("klsb: v4 u32 index record slice exceeds u32")?;
                raw_idx.extend_from_slice(&v.to_le_bytes());
            } else {
                raw_idx.extend_from_slice(&rec_len.to_le_bytes());
            }
        }
        return Ok(KlsbUpload {
            rec_start,
            rec_end,
            idx: Arc::from(raw_idx),
            version: e.version,
            idx_width: out_width,
            v4_bitmap_mode: e.v4_bitmap_mode,
            v4_compact_pool: e.v4_compact_pool,
        });
    }
    let key = KlsbRangeKey {
        idx_ptr: idx_s.as_ptr() as usize,
        idx_len: idx_s.len(),
        rec_ptr: rec_s.as_ptr() as usize,
        rec_len: rec_s.len(),
        q4_ptr: ks.q4.as_ptr() as usize,
        q4_len: ks.q4.len(),
        rec_off: e.rec_off,
        idx_off: e.idx_off,
        rec_bytes: e.rec_bytes,
        nblocks: e.nblocks,
        block_start,
        block_count,
        version: e.version,
        idx_width: out_width,
        v4_bitmap: e.v4_bitmap_mode,
        v4_compact: e.v4_compact_pool,
        fingerprint: klsb_range_fingerprint(ks, idx_s, rec_s),
    };
    let make = |rec_start: usize, rec_end: usize, idx: Arc<[u8]>| KlsbUpload {
        rec_start, rec_end, idx, version: e.version, idx_width: out_width,
        v4_bitmap_mode: e.v4_bitmap_mode, v4_compact_pool: e.v4_compact_pool,
    };
    if let Some((rec_start, rec_end, idx)) = {
        let mut cache = KLSB_UPLOAD_CACHE.lock().unwrap();
        let tick = cache.tick.wrapping_add(1);
        let hit = cache.map.get_mut(&key).map(|hit| {
            hit.tick = tick;
            (hit.rec_start, hit.rec_end, hit.idx.clone())
        });
        if hit.is_some() {
            cache.tick = tick;
            cache.order.push_back((key.clone(), tick));
        }
        hit
    } {
        return Ok(make(rec_start, rec_end, idx));
    }
    let range = ks.klsb.validated_block_range_with(e, Some(ks.q4), block_start, block_count, Some(out_width))?;
    let rec_start = usize::try_from(range.rec_start).context("klsb: record start offset overflow")?;
    let rec_end = usize::try_from(range.rec_end).context("klsb: record end offset overflow")?;
    anyhow::ensure!(rec_start <= rec_end && rec_end <= rec_s.len(), "klsb: validated record range out of bounds");
    anyhow::ensure!(range.idx_width == e.idx_width && range.out_idx_width == out_width, "klsb: validated index width mismatch");
    let mut raw_idx = range.idx;
    if e.version == 4 || e.version == 6 {
        let rec_len = (rec_end - rec_start) as u64;
        if out_width == 4 {
            let v = u32::try_from(rec_len).context("klsb: v4 u32 index record slice exceeds u32")?;
            raw_idx.extend_from_slice(&v.to_le_bytes());
        } else {
            raw_idx.extend_from_slice(&rec_len.to_le_bytes());
        }
    }
    let idx: Arc<[u8]> = Arc::from(raw_idx);
    if idx.len() <= KLSB_UPLOAD_CACHE.lock().unwrap().cap {
        let mut cache = KLSB_UPLOAD_CACHE.lock().unwrap();
        if !cache.map.contains_key(&key) {
            cache.evict_to(idx.len());
            cache.tick = cache.tick.wrapping_add(1);
            let tick = cache.tick;
            cache.bytes += idx.len();
            cache.map.insert(key.clone(), CachedKlsbRange { rec_start, rec_end, idx: idx.clone(), tick });
            cache.order.push_back((key, tick));
            // Governor accounting (wave-3 charge): publish live upload-cache bytes.
            crate::memory::set_upload_cache_bytes(cache.bytes as u64);
        }
    }
    Ok(make(rec_start, rec_end, idx))
}

/// Backward-compatible tuple view of `klsb_validated_upload_info`.
pub(crate) fn klsb_validated_upload(
    ks: &crate::klsb::KlsbSlice<'_>,
    block_start: u64,
    block_count: u64,
) -> anyhow::Result<(usize, usize, Arc<[u8]>)> {
    let u = klsb_validated_upload_info(ks, block_start, block_count)?;
    Ok((u.rec_start, u.rec_end, u.idx))
}

/// Dense GPU upload metadata for one tensor slice: record slice bounds, rebased index, version flags and the
/// auxiliary block-aligned Q4_0 bytes when a v4 q==0 slice does not cover whole sidecar blocks.
pub(crate) struct KlsbDenseRange {
    pub rec_start: usize,
    pub rec_end: usize,
    pub idx: Arc<[u8]>,
    pub elem_base: u64,
    pub block_base: u64,
    pub n_elems: u64,
    pub version: u32,
    pub idx_width: u8,
    pub v4_bitmap_mode: bool,
    pub v4_compact_pool: bool,
    pub q4_blocks: Option<Vec<u8>>,
}

pub(crate) fn klsb_dense_range(
    ks: &crate::klsb::KlsbSlice<'_>,
    rows: usize,
    cols: usize,
) -> anyhow::Result<KlsbDenseRange> {
    let (block_base, nblocks) = crate::backend::klsb_slice_geometry(ks, rows, cols)?;
    let up = klsb_validated_upload_info(ks, block_base, nblocks)?;
    let e = ks.entry;
    let elems = (rows as u64).checked_mul(cols as u64).context("KLSB tensor element count overflow")?;
    let mut q4_blocks = None;
    if (e.version == 4 || e.version == 6) && !e.v4_bitmap_mode {
        let end = ks.elem_base.checked_add(elems).context("KLSB slice end overflow")?;
        let aligned_start = ks.elem_base % 256 == 0;
        let aligned_end = end % 256 == 0 || end == e.n_elems;
        if !(aligned_start && aligned_end) {
            let start = usize::try_from(block_base.checked_mul(144).context("KLSB q4 block offset overflow")?)
                .context("KLSB q4 block offset overflow")?;
            let end_b = nblocks
                .checked_mul(144)
                .and_then(|n| usize::try_from(n).ok())
                .and_then(|n| start.checked_add(n))
                .context("KLSB q4 block size overflow")?;
            let end_b = end_b.min(ks.q4.len());
            anyhow::ensure!(start < end_b, "klsb: block-aligned Q4_0 bytes unavailable for v4 dense upload (range {start}..{end_b}, q4 {})", ks.q4.len());
            q4_blocks = Some(ks.q4[start..end_b].to_vec());
        }
    }
    Ok(KlsbDenseRange {
        rec_start: up.rec_start, rec_end: up.rec_end, idx: up.idx,
        elem_base: ks.elem_base, block_base, n_elems: e.n_elems,
        version: up.version, idx_width: up.idx_width,
        v4_bitmap_mode: up.v4_bitmap_mode, v4_compact_pool: up.v4_compact_pool,
        q4_blocks,
    })
}

/// Upload one expert's KLSB record slice and rebased index at explicit destination offsets (pool slots or prefill
/// staging sections). Validation and index rebasing are cached per entry/expert range.
pub(crate) fn upload_klsb_expert_at(m: &Model, gpu: &dyn Backend, il: usize, name: &str, mat: &Mat, e: usize,
                                    n_expert: usize, dst: &Buf, idx_off: usize, rec_off: usize) -> anyhow::Result<()> {
    upload_klsb_expert_at_staged(m, gpu, il, name, mat, e, n_expert, dst, idx_off, rec_off, &mut DmaStage::disabled())
}

pub(crate) fn upload_klsb_expert_at_staged(m: &Model, gpu: &dyn Backend, il: usize, name: &str, mat: &Mat, e: usize,
                                           n_expert: usize, dst: &Buf, idx_off: usize, rec_off: usize,
                                           stage: &mut DmaStage) -> anyhow::Result<()> {
    let whole = m.w.layer(il, name)?;
    let ks = m.klsb_slice(&whole).with_context(|| format!("klsb: sidecar slice missing for blk.{il}.{name}"))?;
    // Fail loud (Pass 58, reviewer P2.5): every sidecar version is refused on Vulkan by
    // default (FMA/partial-sum combine is never canonical); opt in explicitly when lossy is OK.
    anyhow::ensure!(gpu.name() != "vulkan" || std::env::var_os("STRATA_ALLOW_LOSSY_KLSB_VULKAN").is_some_and(|v| v != "0"),
        "klsb: sidecar experts on Vulkan are refused by default (combine semantics are FMA/partial-sum, never canonical — EXACTNESS §9); use the CUDA/HIP backend, or set STRATA_ALLOW_LOSSY_KLSB_VULKAN=1 to run lossy");
    let elems = (mat.rows as u64).checked_mul(mat.cols as u64).context("klsb: expert matrix size overflow")?;
    anyhow::ensure!(elems > 0 && elems % 256 == 0 && ks.elem_base == 0,
        "klsb: expert {} of blk.{il}.{name} geometry mismatch (elems {elems}, sidecar base {})", e, ks.elem_base);
    let blocks = elems / 256;
    let b0 = e as u64 * blocks;
    anyhow::ensure!(e < n_expert && mat.side_blocks as u64 == blocks, "klsb: expert {e} geometry mismatch");
    if ks.entry.version == crate::klsb::VERSION_V4 {
        if let Some(hit) = crate::klsb::pin_lookup(ks.entry.entry_index, b0) {
            // Arena copies are byte-identical idx+rec spans checked (bounds + idx monotonicity)
            // at pin time; idx entries are already rebased to this span, matching the validated
            // upload form, so staging copies straight from RAM with no mmap faults/revalidation.
            anyhow::ensure!(hit.rec_s.len() <= mat.side_rec_cap, "klsb: expert record {} bytes exceeds capacity {}", hit.rec_s.len(), mat.side_rec_cap);
            anyhow::ensure!(hit.idx_s.len() <= mat.side_idx_bytes, "klsb: expert index exceeds capacity");
            anyhow::ensure!(rec_off.checked_add(hit.rec_s.len()).is_some_and(|e| e <= dst.len()), "klsb: expert record exceeds destination buffer");
            anyhow::ensure!(idx_off.checked_add(hit.idx_s.len()).is_some_and(|e| e <= dst.len()), "klsb: expert index exceeds destination buffer");
            stage.copy(gpu, hit.rec_s, dst, rec_off)?;
            stage.copy(gpu, hit.idx_s, dst, idx_off)?;
            crate::backend::klsb_gpu_prof::add_sidecar_upload(hit.rec_s.len() + hit.idx_s.len());
            return Ok(());
        }
    }
    let (rec_start, rec_end, idx_buf) = klsb_validated_upload(&ks, b0, blocks)
        .with_context(|| format!("klsb: malformed sidecar for expert {e} of blk.{il}.{name} (blocks {b0}..{})", b0 + blocks))?;
    let rec_s = ks.klsb.rec_slice(ks.entry).context("klsb: record slice unavailable after validation")?;
    let rec = &rec_s[rec_start..rec_end];
    anyhow::ensure!(rec.len() <= mat.side_rec_cap, "klsb: expert record {} bytes exceeds capacity {}", rec.len(), mat.side_rec_cap);
    anyhow::ensure!(idx_buf.len() <= mat.side_idx_bytes, "klsb: expert index exceeds capacity");
    anyhow::ensure!(rec_off.checked_add(rec.len()).is_some_and(|e| e <= dst.len()), "klsb: expert record exceeds destination buffer");
    anyhow::ensure!(idx_off.checked_add(idx_buf.len()).is_some_and(|e| e <= dst.len()), "klsb: expert index exceeds destination buffer");
    // Rec bytes live in the sidecar mmap: source them via pread into the pinned bounce ring
    // (fill anti-fault path; `STRATA_FILL_PREAD=0` / disabled stage restore the direct copy).
    // Idx bytes are the rebased heap buffer (RAM) and keep the direct copy path unchanged.
    let rec_file_off = ks.entry.rec_off.checked_add(rec_start as u64).context("klsb: record file offset overflow")?;
    stage.copy_file(gpu, rec, Some(ks.klsb.file_path()), rec_file_off, dst, rec_off)?;
    stage.copy(gpu, &idx_buf, dst, idx_off)?;
    crate::backend::klsb_gpu_prof::add_sidecar_upload(rec.len() + idx_buf.len());
    Ok(())
}

/// Upload one expert's KLSB record slice and rebased index into the sidecar sections of its pool slot.
fn upload_klsb_expert(m: &Model, gpu: &dyn Backend, il: usize, name: &str, mat: &Mat, e: usize,
                      n_expert: usize, dst: &Buf, dst_off: usize, stage: &mut DmaStage) -> anyhow::Result<()> {
    upload_klsb_expert_at_staged(m, gpu, il, name, mat, e, n_expert, dst, dst_off + mat.side_idx_off, dst_off + mat.side_rec_off, stage)
}

/// Whether all three sidecar-backed matrices of expert `e` are already decoded in the KLSB CPU exact BF16 cache.
/// Prefill may route such a missed expert to the CPU exact worker instead of staging its Q4/sidecar streams.
pub(crate) fn klsb_expert_cached(m: &Model, il: usize, e: usize, n_expert: usize) -> bool {
    for name in MATS {
        let Ok(whole) = m.w.layer(il, name) else { return false };
        let Some(ks) = m.klsb_slice(&whole) else { return false };
        let t = whole.expert(e, n_expert);
        if !ks.expert_cached(t.rows * t.cols) { return false; }
    }
    true
}

/// Reconstruct one expert matrix as exact BF16 bits on the host (fallback when no transient Q4 buffer fits in VRAM).
fn decode_klsb_expert_cpu(ks: &crate::klsb::KlsbSlice<'_>, rows: usize, cols: usize) -> Vec<u8> {
    let mut bits = vec![0u16; rows * cols];
    ks.klsb.reconstruct_bf16_bits(ks.entry, ks.q4, ks.elem_base, &mut bits);
    bits.iter().flat_map(|b| b.to_le_bytes()).collect()
}

/// Decode one expert matrix from its KLSB sidecar and Q4_0 bytes directly into the slot's BF16 region.
fn place_decoded_expert(m: &Model, gpu: &dyn Backend, il: usize, name: &str, mat: &Mat, e: usize,
                        n_expert: usize, dst: &Buf, dst_off: usize) -> anyhow::Result<()> {
    let whole = m.w.layer(il, name)?;
    let t = whole.expert(e, n_expert);
    anyhow::ensure!(dst_off.checked_add(mat.bf16_bytes).is_some_and(|o| o <= dst.len()),
        "klsb: expert {e} BF16 matrix exceeds destination slot");
    let ks = m.klsb_slice(&t).with_context(|| format!("klsb: sidecar slice missing for expert {e} of blk.{il}.{name}"))?;
    match gpu.alloc(t.data.len()) {
        Ok(q4) => {
            gpu.htod(t.data, &q4, 0)?;
            let view = Buf::new(dst.addr() + dst_off as u64, mat.bf16_bytes, dst.clone());
            let mut gt = GpuTensor::new(GgmlType::Q4_0, mat.rows, mat.cols, q4).with_scale(mat.scale);
            gt.klsb = Some(KlsbSide {
                rec: view, idx: Buf::new(0, 0, ()), elem_base: 0, block_base: 0,
                version: ks.entry.version, idx_width: if ks.entry.version == 4 || ks.entry.version == 6 { ks.entry.idx_width } else { 8 },
                v4_bitmap_mode: ks.entry.v4_bitmap_mode, v4_compact_pool: ks.entry.v4_compact_pool,
                n_elems: 0, q4_blocks: None,
            });
            gt.klsb_decoded = true;
            gpu.attach_klsb(&mut gt, &ks)
        }
        Err(_) => {
        let (bb, nb) = crate::backend::klsb_slice_geometry(&ks, mat.rows, mat.cols)?;
        klsb_validated_upload(&ks, bb, nb)?;
        let bytes = decode_klsb_expert_cpu(&ks, mat.rows, mat.cols);
            anyhow::ensure!(bytes.len() == mat.bf16_bytes, "klsb: decoded BF16 size mismatch");
            gpu.htod(&bytes, dst, dst_off)
        }
    }
}

/// Pread bounce-ring geometry: 4 slots × 16 MiB (64 MiB governor-charged total), one side-stream
/// event slot per ring slot (`PLE_OFFLOAD_SLOTS == 4`). The host blocks only when the ring wraps.
const FILL_RING_SLOTS: usize = 4;
const FILL_RING_SLOT_BYTES: usize = 16 << 20;
/// Grouped-fill in-flight window: staged DMA is joined at least every ~256 MiB of issued bytes.
const FILL_WINDOW_BYTES: u64 = 256 << 20;

enum BounceSlot {
    Pinned(Box<dyn PinnedHost>),
    Ram(Vec<u8>),
}

impl BounceSlot {
    fn as_mut_buf(&mut self) -> &mut [u8] {
        match self {
            BounceSlot::Pinned(h) => h.as_mut_slice(),
            BounceSlot::Ram(v) => v.as_mut_slice(),
        }
    }
    fn as_buf(&self) -> &[u8] {
        match self {
            BounceSlot::Pinned(h) => h.as_slice(),
            BounceSlot::Ram(v) => v.as_slice(),
        }
    }
}

/// Async four-slot DMA staging for pool-slot fills (Pulsar-style): uploads queue on a dedicated side stream
/// (`Backend::dma_staging`, never the PLE offload instance, so event slots cannot alias) under rotating event
/// slots. `mark` orders fills after queued main-stream reads; `join` at the table-sync choke point orders
/// consumers after fills. `STRATA_DMA_STAGE=0` disables; backends without staging and graph capture keep the
/// synchronous `htod` path. Placement decisions are untouched — staging changes only how bytes move.
pub(crate) struct DmaStage {
    enabled: bool,
    offload: Option<Arc<dyn PleOffload>>,
    next: usize,
    used: u32,
    /// Fill anti-fault path (`STRATA_FILL_PREAD=0` restores the direct copies):
    /// mmap-sourced fill/place copies are `pread` into a fixed pinned bounce ring
    /// (4×16 MiB, governor-charged) and DMA'd pinned→slot on the side stream, so
    /// the driver never stages pageable-mmap memcpy synchronously in-call and
    /// faulted file pages never enter this process's working set (Windows `cold`
    /// is a no-op, so direct-copy faults used to accumulate unbounded). Host
    /// blocks only when the ring wraps (fence before slot reuse); RAM sources
    /// (pin arena, heap idx, evict buffer) keep the direct path unchanged.
    /// Backends without pinned staging bounce through resident RAM + sync htod:
    /// still no mmap faults, just no async overlap.
    pread_on: bool,
    ring: Option<Vec<BounceSlot>>,
    ring_next: usize,
    ring_used: [bool; FILL_RING_SLOTS],
    files: HashMap<PathBuf, Arc<std::fs::File>>,
    /// Verification counters (fill wall breakdown): pread bytes/calls/wall time,
    /// direct-path bytes, ring reuse fences, pace sleep time.
    pread_bytes: u64,
    pread_calls: u64,
    pread_ns: u128,
    direct_bytes: u64,
    ring_fences: u64,
    pace_sleep_ns: u128,
    /// Actual bytes driven through `copy` (pace charge source, wave 2).
    copied: u64,
    /// Token-bucket pacing state (wave 2): persists across fill/swap calls so
    /// bursts are bounded globally, not per call. Tokens may go negative
    /// (debt); `pace_wait` sleeps the debt off before the next placement.
    pace_tokens: f64,
    pace_last: std::time::Instant,
}

/// Pace-bucket burst allowance: 512 MiB of placements may run ahead of the
/// sustained rate before `pace_wait` sleeps (raised from 128 MiB in the
/// 2026-12-25 root-cause fix so a single settle burst is not slept off).
const PACE_BURST: f64 = 512.0 * 1024.0 * 1024.0;

impl DmaStage {
    pub(crate) fn new() -> Self {
        Self {
            enabled: std::env::var_os("STRATA_DMA_STAGE").is_none_or(|v| v != "0"),
            offload: None, next: 0, used: 0,
            pread_on: std::env::var_os("STRATA_FILL_PREAD").is_none_or(|v| v != "0"),
            ring: None, ring_next: 0, ring_used: [false; FILL_RING_SLOTS],
            files: HashMap::new(),
            pread_bytes: 0, pread_calls: 0, pread_ns: 0, direct_bytes: 0, ring_fences: 0, pace_sleep_ns: 0,
            copied: 0,
            pace_tokens: PACE_BURST,
            pace_last: std::time::Instant::now(),
        }
    }

    pub(crate) fn disabled() -> Self {
        Self {
            enabled: false, offload: None, next: 0, used: 0, pread_on: false,
            ring: None, ring_next: 0, ring_used: [false; FILL_RING_SLOTS],
            files: HashMap::new(),
            pread_bytes: 0, pread_calls: 0, pread_ns: 0, direct_bytes: 0, ring_fences: 0, pace_sleep_ns: 0,
            copied: 0, pace_tokens: PACE_BURST, pace_last: std::time::Instant::now(),
        }
    }

    /// Sleep until the token bucket covers the next placement (wave 2).
    /// `rate` bytes/sec; non-finite rate (unbounded mode) is a no-op besides
    /// refreshing the refill timestamp. Sleep-before-place: no trailing sleep
    /// after the last placement of a fill/settle.
    fn pace_wait(&mut self, rate: f64) {
        if !rate.is_finite() {
            self.pace_last = std::time::Instant::now();
            return;
        }
        // Pressure-aware bucket (root-cause fix 2026-12-25): the burst cap shrinks
        // as available RAM falls toward the watchdog floor, and debt is slept off in
        // <=250 ms slices that re-check headroom. A fixed 512 MiB burst at a high
        // sustained rate raced the load-time fill ahead of governor trims and the
        // watchdog aborted (avail 2009 MiB < 2048 floor); with headroom the full
        // burst still absorbs a settle's first placements without sleeping.
        loop {
            let now = std::time::Instant::now();
            let elapsed = now.duration_since(self.pace_last).as_secs_f64();
            self.pace_last = now;
            let avail = crate::memory::available_ram().unwrap_or(u64::MAX);
            let cap = if avail > (10u64 << 30) {
                PACE_BURST
            } else if avail > (6u64 << 30) {
                PACE_BURST / 2.0
            } else if avail > (4u64 << 30) {
                PACE_BURST / 4.0
            } else {
                32.0 * 1024.0 * 1024.0
            };
            self.pace_tokens = (self.pace_tokens + elapsed * rate).min(cap);
            if self.pace_tokens >= 0.0 {
                break;
            }
            let debt = -self.pace_tokens / rate;
            let nap = std::time::Duration::from_secs_f64(debt.min(0.25));
            self.pace_sleep_ns += nap.as_nanos();
            std::thread::sleep(nap);
        }
    }

    /// Charge one placement's actual copied bytes against the bucket (wave 2).
    fn pace_charge(&mut self, bytes: u64) {
        self.pace_tokens -= bytes as f64;
    }

    fn resolve(&mut self, gpu: &dyn Backend) -> anyhow::Result<()> {
        if self.enabled && self.offload.is_none() && !gpu.capturing() {
            self.offload = gpu.dma_staging()?;
        }
        Ok(())
    }

    /// Direct copy path (RAM sources, kill-switch off, graph capture): side-stream staged
    /// when the backend offers it, else synchronous `htod`. Counts pace bytes exactly once.
    pub(crate) fn copy(&mut self, gpu: &dyn Backend, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()> {
        self.copied += src.len() as u64;
        self.copy_direct(gpu, src, dst, off)
    }

    fn copy_direct(&mut self, gpu: &dyn Backend, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()> {
        if self.enabled && !gpu.capturing() {
            self.resolve(gpu)?;
            if let Some(p) = &self.offload {
                let s = self.next % PLE_OFFLOAD_SLOTS;
                if p.copy_host_to_slot(src, dst, off, s)? {
                    self.next += 1;
                    self.used |= 1 << s;
                    return Ok(());
                }
            }
        }
        gpu.htod(src, dst, off)
    }

    /// Copy `src` (a slice of the mmap of `path` at `file_off`, byte-identical) into the
    /// slot. With `STRATA_FILL_PREAD` on (default) and a resolved file span, bytes are
    /// `pread` into the pinned bounce ring and DMA'd pinned→slot async; otherwise this is
    /// exactly [`Self::copy`] (kill-switch / unresolved span / graph capture).
    pub(crate) fn copy_file(&mut self, gpu: &dyn Backend, src: &[u8], path: Option<&Path>, file_off: u64,
                            dst: &Buf, off: usize) -> anyhow::Result<()> {
        self.copied += src.len() as u64;
        if self.pread_on && !gpu.capturing() && !src.is_empty() {
            if let Some(path) = path {
                let file = self.file_for(path)?;
                return self.ring_copy(gpu, &file, path, file_off, src.len(), dst, off);
            }
        }
        self.direct_bytes += src.len() as u64;
        self.copy_direct(gpu, src, dst, off)
    }

    fn file_for(&mut self, path: &Path) -> anyhow::Result<Arc<std::fs::File>> {
        if let Some(f) = self.files.get(path) {
            return Ok(f.clone());
        }
        let f = Arc::new(std::fs::File::open(path).with_context(|| format!("open {} for pread fill", path.display()))?);
        self.files.insert(path.to_path_buf(), f.clone());
        Ok(f)
    }

    /// Lazily allocate the bounce ring once: four pinned slots via the staging backend's
    /// `alloc_pinned` when available, else four resident RAM buffers. The full 64 MiB is
    /// charged to the working-set governor (the additive pinned-host pool) so trims never
    /// spill the ring to the pagefile while fills are in flight.
    fn ensure_ring(&mut self, gpu: &dyn Backend) -> anyhow::Result<()> {
        if self.ring.is_some() {
            return Ok(());
        }
        self.resolve(gpu)?;
        let mut slots: Vec<BounceSlot> = Vec::with_capacity(FILL_RING_SLOTS);
        let mut pinned_ok = self.offload.is_some();
        if pinned_ok {
            for _ in 0..FILL_RING_SLOTS {
                match self.offload.as_ref().unwrap().alloc_pinned(FILL_RING_SLOT_BYTES)? {
                    Some(h) => slots.push(BounceSlot::Pinned(h)),
                    None => { pinned_ok = false; break; }
                }
            }
        }
        if !pinned_ok {
            slots.clear();
            for _ in 0..FILL_RING_SLOTS {
                let mut v: Vec<u8> = Vec::new();
                v.try_reserve_exact(FILL_RING_SLOT_BYTES)
                    .with_context(|| format!("allocate {} MiB fill bounce buffer", FILL_RING_SLOT_BYTES >> 20))?;
                v.resize(FILL_RING_SLOT_BYTES, 0);
                slots.push(BounceSlot::Ram(v));
            }
            crate::say!("fill pread ring: pinned staging unavailable, bouncing through {} MiB of resident RAM (STRATA_FILL_PREAD=0 restores direct copies)", (FILL_RING_SLOTS * FILL_RING_SLOT_BYTES) >> 20);
        }
        crate::memory::add_host_share_pinned((FILL_RING_SLOTS * FILL_RING_SLOT_BYTES) as u64);
        self.ring = Some(slots);
        Ok(())
    }

    /// `pread` `len` bytes from `file` at `file_off` through the ring into `dst[off..]`,
    /// chunked to ring-slot size. Before a used slot is rewritten, `fence_host_write`
    /// waits out device reads of its previous chunk — the only host block in the path.
    /// Pinned slots DMA async on the side stream (event slot == ring slot); RAM slots use
    /// sync `htod` because a pageable async copy would not be fenced by `fence_host_write`.
    fn ring_copy(&mut self, gpu: &dyn Backend, file: &Arc<std::fs::File>, path: &Path, file_off: u64,
                 len: usize, dst: &Buf, off: usize) -> anyhow::Result<()> {
        self.ensure_ring(gpu)?;
        let mut done = 0usize;
        while done < len {
            let idx = self.ring_next % FILL_RING_SLOTS;
            self.ring_next += 1;
            let chunk = (len - done).min(FILL_RING_SLOT_BYTES);
            if self.ring_used[idx] {
                if let Some(p) = &self.offload {
                    p.fence_host_write();
                }
                self.ring_fences += 1;
            }
            let t0 = std::time::Instant::now();
            {
                let ring = self.ring.as_mut().unwrap();
                let buf = &mut ring[idx].as_mut_buf()[..chunk];
                pread_into(file, file_off + done as u64, buf).with_context(|| format!(
                    "pread fill: read {} bytes at {}+{} from {} failed", chunk, file_off, done, path.display()))?;
            }
            self.pread_ns += t0.elapsed().as_nanos();
            self.pread_bytes += chunk as u64;
            self.pread_calls += 1;
            self.ring_used[idx] = true;
            let offload = self.offload.clone();
            let queued = {
                let ring = self.ring.as_mut().unwrap();
                match &mut ring[idx] {
                    BounceSlot::Pinned(h) => {
                        let queued = match offload.as_ref() {
                            Some(p) => p.copy_pinned_to_slot(h.as_ref(), 0, chunk, dst, off + done, idx)?,
                            None => false,
                        };
                        if !queued {
                            gpu.htod(h.as_slice(), dst, off + done)?;
                        }
                        queued
                    }
                    BounceSlot::Ram(v) => {
                        gpu.htod(&v[..chunk], dst, off + done)?;
                        false
                    }
                }
            };
            if queued {
                self.used |= 1 << idx;
            }
            done += chunk;
        }
        Ok(())
    }

    /// Record main-queue events on every event slot: staged fills wait them on the side stream, so a fill can
    /// never overwrite a pool slot the main queue is still reading.
    pub(crate) fn mark(&mut self, gpu: &dyn Backend) -> anyhow::Result<()> {
        if self.enabled && !gpu.capturing() {
            self.resolve(gpu)?;
            if let Some(p) = &self.offload {
                for s in 0..PLE_OFFLOAD_SLOTS { p.mark_slot_read(s)?; }
            }
        }
        Ok(())
    }

    /// Make the main queue wait for every staged fill queued since the last join.
    pub(crate) fn join(&mut self, gpu: &dyn Backend) -> anyhow::Result<()> {
        if self.used != 0 && !gpu.capturing() {
            if let Some(p) = &self.offload {
                for s in 0..PLE_OFFLOAD_SLOTS {
                    if self.used & (1 << s) != 0 { p.wait_slot(s)?; }
                }
            }
            self.used = 0;
        }
        Ok(())
    }
}

/// Positional read of exactly `buf.len()` bytes at `off` (no shared file cursor, so grouped
/// fill jobs may issue in file-offset order from one handle per file). Short read is an error.
fn pread_into(file: &std::fs::File, mut off: u64, buf: &mut [u8]) -> std::io::Result<()> {
    let mut done = 0usize;
    while done < buf.len() {
        let n = {
            #[cfg(unix)]
            {
                use std::os::unix::fs::FileExt;
                file.read_at(&mut buf[done..], off)
            }
            #[cfg(windows)]
            {
                use std::os::windows::fs::FileExt;
                file.seek_read(&mut buf[done..], off)
            }
            #[cfg(not(any(unix, windows)))]
            {
                Err::<usize, std::io::Error>(std::io::Error::new(std::io::ErrorKind::Unsupported, "pread unsupported on this platform"))
            }
        }?;
        if n == 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "pread hit EOF before filling the bounce chunk"));
        }
        done += n;
        off += n as u64;
    }
    Ok(())
}

/// Resolve a GGUF-mmap slice to `(file, byte offset)` for pread sourcing, or `None` when the
/// bytes are RAM-resident (anonymous arena copy, built/LoRA tensor) and must use the direct
/// copy path. Pointer containment against each tensor's mapped span.
fn gguf_span_file(m: &Model, data: &[u8]) -> Option<(PathBuf, u64)> {
    let start = data.as_ptr() as usize;
    let end = start.checked_add(data.len())?;
    if m.w.g.anon_spans().iter().any(|&(s, l)| start >= s && end <= s + l) {
        return None;
    }
    for info in m.w.g.tensors.values() {
        let b = m.w.g.bytes(info);
        let s = b.as_ptr() as usize;
        if start >= s && end <= s + b.len() {
            let (p, off) = m.w.g.file_of(info);
            return Some((p.to_path_buf(), off + (start - s) as u64));
        }
    }
    None
}

pub struct LayerExperts {
    pub pool: usize,
    pub mats: [Mat; 3],
    table: Vec<i32>,
    pub table_dev: Buf,
    /// Mapped mode: the device address of each matrix's tensor in the registered model file.
    host: Option<[u64; 3]>,
}

struct Pool { buf: Buf, slot_bytes: usize, owner: Vec<(usize, usize)> }

#[derive(Clone, Copy, PartialEq)]
enum Pages { Drop, Cold }

/// One expert prefill staged into a staging buffer during the last chunk(s):
/// device offsets of its Q4 blocks and (when sidecar-backed) idx/rec spans in
/// `src`, plus the pool-side matrix geometry it was staged from (`mats` =
/// `LayerExperts::mats` at staging time, so settle can dtod into the identical
/// pool-slot layout and verify geometry before trusting it). `slot_key`
/// (src addr, staging section offset, position in section) identifies the
/// physical staging slot: a later group staged over the same slot evicts this
/// entry, so a live entry's bytes are never silently overwritten underneath it.
#[derive(Clone)]
pub(crate) struct StagedExpert {
    pub il: usize,
    pub e: usize,
    pub src: Buf,
    pub slot_key: (u64, usize, usize),
    pub w: [usize; 3],
    pub idx: [usize; 3],
    pub rec: [usize; 3],
    pub len_w: [usize; 3],
    pub len_idx: [usize; 3],
    pub len_rec: [usize; 3],
    pub mats: [Mat; 3],
}

/// Settle dtod kill-switch: `STRATA_SETTLE_DTOD=0` restores host re-place.
pub(crate) static SETTLE_DTOD_ON: LazyLock<bool> = LazyLock::new(|| {
    std::env::var("STRATA_SETTLE_DTOD").map_or(true, |v| v.trim() != "0")
});

/// Live staged-expert map (slot_key -> entry), recorded by prefill staging
/// (`stage_group_upload`, its only writer; owners keep the `Buf` clone alive).
static STAGED_DTOD: std::sync::LazyLock<Mutex<HashMap<(u64, usize, usize), StagedExpert>>> = std::sync::LazyLock::new(|| Mutex::new(HashMap::new()));
static DTOD_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DTOD_MISSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DTOD_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `(hits, misses, dtod_bytes)` process counters for the settle dtod path:
/// a hit is a settle placement copied staging->pool device-to-device, a miss
/// is a settle placement that fell back to the host place (no live staged
/// entry, geometry mismatch, decoded-BF16 slot, or dtod error).
pub(crate) fn dtod_counters() -> (u64, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (DTOD_HITS.load(Relaxed), DTOD_MISSES.load(Relaxed), DTOD_BYTES.load(Relaxed))
}

/// Record freshly staged experts (prefill staging hook). Same-slot entries are
/// replaced, which is exactly the physical overwrite of the staging bytes.
pub(crate) fn note_staged_experts(entries: Vec<StagedExpert>) {
    if !*SETTLE_DTOD_ON || entries.is_empty() { return; }
    let Ok(mut map) = STAGED_DTOD.lock() else { return };
    if map.len() + entries.len() > 16384 { map.clear(); }
    for ent in entries {
        map.insert(ent.slot_key, ent);
    }
}

/// Take (remove) the live staged entry for `(il, e)`, if any. Entries for
/// layers this cache does not hold are left in place (another split part's
/// staging); the caller removes geometry-mismatched entries itself via
/// `drop_staged`.
fn peek_staged(il: usize, e: usize) -> Option<StagedExpert> {
    let map = STAGED_DTOD.lock().ok()?;
    map.values().find(|s| s.il == il && s.e == e).cloned()
}

fn drop_staged(slot_key: (u64, usize, usize)) {
    if let Ok(mut map) = STAGED_DTOD.lock() {
        map.remove(&slot_key);
    }
}

/// Place one matrix of one expert into its slot (the unit fill groups/orders by file offset).
/// `span` is the pre-resolved `(file, offset)` of this expert's Q4 bytes for the pread bounce
/// path (grouped fill computes it once for sorting); `None` resolves here or stays direct.
#[allow(clippy::too_many_arguments)]
fn place_mat(layers: &mut [Option<LayerExperts>], pools: &mut [Pool], n_expert: usize, m: &Model, gpu: &dyn Backend,
             il: usize, e: usize, slot: usize, mat_idx: usize, pages: Pages, stage: &mut DmaStage,
             span: Option<&(PathBuf, u64)>) -> anyhow::Result<()> {
    let lx = layers[il].as_mut().unwrap();
    let mat = lx.mats[mat_idx];
    let pool = &mut pools[lx.pool];
    let base = slot * pool.slot_bytes;
    let name = MATS[mat_idx];
    let whole = m.w.layer(il, name)?;
    let t = whole.expert(e, n_expert);
    debug_assert_eq!(t.data.len(), mat.bytes);
    if mat.decoded_bf16() {
        place_decoded_expert(m, gpu, il, name, &mat, e, n_expert, &pool.buf, base + mat.bf16_off)?;
    } else {
        let o = base + mat.off;
        // Q4 bytes may be mmap-resident: pread through the bounce ring when a file span is
        // known (identical bytes); RAM/anon/built sources keep the direct copy unchanged.
        match span {
            Some((path, file_off)) => stage.copy_file(gpu, t.data, Some(path), *file_off, &pool.buf, o)?,
            None => match gguf_span_file(m, t.data) {
                Some((path, file_off)) => stage.copy_file(gpu, t.data, Some(&path), file_off, &pool.buf, o)?,
                None => stage.copy(gpu, t.data, &pool.buf, o)?,
            },
        }
        if mat.has_klsb_side() {
            upload_klsb_expert(m, gpu, il, name, &mat, e, n_expert, &pool.buf, base, stage)?;
        }
    }
    match pages {
        Pages::Drop => crate::weights::drop_cached(t.data),
        Pages::Cold => crate::weights::cold(t.data),
    }
    Ok(())
}

fn place_in(layers: &mut [Option<LayerExperts>], pools: &mut [Pool], n_expert: usize, m: &Model, gpu: &dyn Backend,
            il: usize, e: usize, slot: usize, pages: Pages, stage: &mut DmaStage) -> anyhow::Result<()> {
    for mat_idx in 0..3 {
        place_mat(layers, pools, n_expert, m, gpu, il, e, slot, mat_idx, pages, stage, None)?;
    }
    layers[il].as_mut().unwrap().table[e] = slot as i32;
    Ok(())
}

fn sync_table_at(layers: &[Option<LayerExperts>], gpu: &dyn Backend, il: usize) -> anyhow::Result<()> {
    if let Some(lx) = layers[il].as_ref() { gpu.put(&lx.table, &lx.table_dev, 0)?; }
    Ok(())
}

fn rate(bytes: u64, secs: f64) -> f64 { bytes as f64 / secs.max(1e-6) / 1e9 }

/// Slots for `frac` of a pool's `k` experts, at least `min` and at most `k`.
fn pool_slots(frac: f64, k: usize, min: usize) -> usize { ((frac * k as f64) as usize).max(min).min(k) }

/// Slot counts per pool for `frac` of the total expert bytes: floor per pool, then the leftover whole
/// slots go to the pools with the largest fractional remainders (a plain per-pool floor strands up to one
/// slot per pool — at small pinned budgets that was ~12% of the expert pool).
fn pool_slot_counts(specs: &[(usize, usize)], frac: f64, min: usize) -> Vec<usize> {
    let mut slots: Vec<usize> = specs.iter().map(|&(_, k)| pool_slots(frac, k, min)).collect();
    let total: usize = specs.iter().map(|(b, k)| b * k).sum();
    let spent: usize = slots.iter().zip(specs).map(|(s, (b, _))| s * b).sum();
    let mut left = (frac * total as f64) as usize;
    if spent >= left { return slots; }
    left -= spent;
    let mut order: Vec<usize> = (0..specs.len()).collect();
    order.sort_by(|&a, &b| {
        let ra = frac * specs[a].1 as f64 - (frac * specs[a].1 as f64).floor();
        let rb = frac * specs[b].1 as f64 - (frac * specs[b].1 as f64).floor();
        rb.total_cmp(&ra)
    });
    for &i in &order {
        let (b, k) = specs[i];
        if slots[i] < k && left >= b {
            slots[i] += 1;
            left -= b;
        }
    }
    slots
}

#[test]
fn pool_slot_counts_distribute_leftover_by_remainder() {
    // 4 pools of 256 experts x 1000 B slots; frac 0.1 -> 25.6/pool: floor 25 each (100000 B spent of
    // 102400 B), leftover 2400 B buys two more slots for the first pools in remainder order.
    let specs = vec![(1000usize, 256usize); 4];
    assert_eq!(pool_slot_counts(&specs, 0.1, 0), vec![26, 26, 25, 25]);
    // A min above the frac share spends past the budget: nothing more is distributed.
    assert_eq!(pool_slot_counts(&specs, 0.1, 30), vec![30, 30, 30, 30]);
    // Full and empty extremes.
    assert_eq!(pool_slot_counts(&specs, 1.0, 0), vec![256, 256, 256, 256]);
    assert_eq!(pool_slot_counts(&specs, 0.0, 0), vec![0, 0, 0, 0]);
}

/// Pools for `frac` of each spec's experts, at least `min` slots each. The budget comes from the driver's free-memory
/// estimate, which can be more than it will allocate (AMD's Windows driver), and the backend refuses a pool that would
/// cut into `margin`, the `--vram-margin`. A failed attempt drops its pools (each `Pool` owns its buffer), which frees
/// the room it took before the next attempt. The refusal came before hipMalloc, so one retry costs no VRAM work, and a
/// flat tenth off the old size left up to a tenth of the room unused (0.7 GiB at --vram-margin 1024): each retry now
/// shrinks by 2%, when `--vram-margin` is given (without it the step stays a tenth). Using the free figure alone does not work here: after the drop HIP reports roughly the old free
/// again, so free minus margin came back at the failed size and a rule that must shrink steps twice would still stop
/// after one. The figure is used only when it is more than 2% below the failed size, which is the case where it has
/// something to say.
fn alloc_pools(gpu: &dyn Backend, specs: &[(usize, usize)], mut frac: f64, min: usize, margin: usize) -> anyhow::Result<Vec<Pool>> {
    let total: usize = specs.iter().map(|(b, k)| b * k).sum();
    loop {
        let counts = pool_slot_counts(specs, frac, min);
        let r = specs.iter().zip(&counts).map(|(&(slot_bytes, _), &slots)| {
            Ok(Pool { buf: gpu.zeros::<u8>(slots * slot_bytes)?, slot_bytes, owner: Vec::with_capacity(slots) })
        }).collect::<anyhow::Result<Vec<_>>>();
        match r {
            Ok(p) => return Ok(p),
            Err(e) if frac > 0.01 => {
                // Without `--vram-margin` the retry is the old flat tenth, so a run without the flag sizes as before.
                frac = if crate::backend::margin_floor() { retry_frac(frac, gpu.mem_info().ok().map(|(free, _)| free), margin, total) } else { frac * 0.9 };
                crate::say!("expert slots: {e:#}; trying {:.0} MB", frac * total as f64 / 1048576.0);
            }
            Err(e) => return Err(e),
        }
    }
}

struct Evicted { buf: Vec<u8>, cap: usize, used: usize, blocks: Vec<(usize, usize)>, at: std::collections::HashMap<(usize, usize), (usize, usize)> }

impl Evicted {
    fn room(&mut self, len: usize) -> Option<usize> {
        if let Some(off) = self.take(len) { return Some(off) }
        self.coalesce();
        self.take(len)
    }

    fn take(&mut self, len: usize) -> Option<usize> {
        if let Some(i) = self.blocks.iter().position(|&(_, b)| b >= len) {
            let (off, block) = self.blocks.swap_remove(i);
            if block > len { self.blocks.push((off + len, block - len)); }
            return Some(off);
        }
        if self.used + len > self.buf.len() { return None }
        let off = self.used;
        self.used += len;
        Some(off)
    }

    fn live(&self) -> usize { self.used.saturating_sub(self.blocks.iter().map(|b| b.1).sum::<usize>()) }

    fn give(&mut self, off: usize, len: usize) {
        self.blocks.push((off, len));
        if self.blocks.len() < 32 { return }
        self.coalesce();
    }

    fn coalesce(&mut self) {
        self.blocks.sort_unstable();
        let mut w = 0;
        for r in 1..self.blocks.len() {
            if self.blocks[w].0 + self.blocks[w].1 == self.blocks[r].0 {
                self.blocks[w].1 += self.blocks[r].1;
            } else {
                w += 1;
                self.blocks[w] = self.blocks[r];
            }
        }
        self.blocks.truncate(w + 1);
    }
}

pub struct ExpertCache {
    pools: Vec<Pool>,
    /// (slot bytes, experts) of each pool, to allocate it again in `resize`.
    specs: Vec<(usize, usize)>,
    /// The `--vram-margin` of the device, which `resize` keeps free as the load did.
    margin: usize,
    /// Bytes and slots of the pools at the load: `resize` never grows past them.
    full: (usize, usize),
    layers: Vec<Option<LayerExperts>>,
    n_expert: usize,
    evict: Option<Evicted>,
    /// Decayed routing counts, [layer * n_expert + expert]: they forget in a few hundred tokens, for `adapt`.
    counts: Vec<f32>,
    /// The same counts with a memory of some ten thousand tokens: the saved profile and the initial placement. A
    /// profile of the last reply alone made the next run's placement fit that reply only, and where the placement
    /// changes the greedy text (CPU and GPU experts round differently), runs alternated between two placements.
    long: Vec<f32>,
    /// Routing of the prompt being prefilled, until `settle` folds it into `counts`. Not part of `long`: a prompt has
    /// thousands of tokens for a reply's hundreds, and a profile made of prompts placed the prompt's experts while
    /// decode, the only phase that pays for a miss, routed elsewhere (issue #44).
    prompt: Vec<f32>,
    /// Sum of one layer's `counts` in steady state (k experts per token, an adapt every 8 tokens).
    steady: f32,
    /// None under `STRATA_FIXED_EXPERTS`: placement ignores and keeps the saved profile and never adapts.
    profile: Option<PathBuf>,
    /// Whether `record` ran since the load: a fully resident run records nothing and must not rewrite the profile.
    recorded: bool,
    /// Total routed picks recorded since load (wave 3): profile saves require
    /// >= 262144 picks (~819 tokens) so tiny samples cannot ratchet-churn the
    /// corpus profile's borderline placements.
    recorded_picks: u64,
    pub swaps: usize,
    /// Settle dtod gate: true only inside `settle`'s swap (see `place`).
    dtod_settle: bool,
    /// Settle dtod counters (mirrored in `dtod_counters()`): hits / host
    /// fallbacks / device-to-device bytes during settle placements.
    pub dtod_hits: u64,
    pub dtod_misses: u64,
    pub dtod_bytes: u64,
    /// Round-robin pool cursor (Pass 65): budgeted `swap` passes start here so a
    /// tight byte budget rotates across pools instead of starving all but pool 0.
    pool_cursor: usize,
    /// The experts are read in place from the mapped model file (`map_experts`): no pools, every expert resident.
    mapped: bool,
    arena: bool,
    /// Small device buffer for prefetching swapped-in experts' slots into L2 while the next work queues.
    prefetch_ids: Option<Buf>,
    /// Async DMA staging for slot fills (`STRATA_DMA_STAGE`); see `DmaStage`.
    dma: DmaStage,
    // ---- Betelgeuse A2 placement stack (O-BET-A2-002/003/004/007, wave-2 basalt O-004/O-006 machinery) ----
    // Every field below is placement- or residency-only: it moves which experts are resident or warms host
    // reads, never how a token is computed, so the bitwise contract (h16 == 637b06dbe620cfbf) is untouched.
    // The CPU exact worker and the GPU KLSB tree are tree-identical (host_share.rs:52-53,78; gpu_model.rs:1066),
    // which is what makes a placement change token-preserving (the O-BET-A2-006 verification note).
    /// O-BET-A2-003 learned fixed layout: per `[il*n_expert+e]`, true = a permanent (never-evict) slot. The top
    /// `perm_hot` experts of each layer by load-time heat are protected; `adapt`/`swap`/`fit_below` victim choice
    /// skips them. Seeded from the saved routing profile at load, hottest-first as before, now pinned.
    perm: Vec<bool>,
    /// O-BET-A2-003: permanent experts per layer (`STRATA_PERM_HOT_PER_LAYER`, default `min(30, fitted/n_layer)`
    /// so perm+dyn fits the fitted count). 0 disables the permanent bank (everything dynamic, pre-A2 behavior).
    perm_hot: usize,
    /// O-BET-A2-002 CRF-LRU: decayed use-count per expert (128-token half-life), the frequency class source.
    crf: Vec<f32>,
    /// O-BET-A2-002: `tick` at which each expert was last routed, for the effective-age victim term.
    last_use: Vec<u32>,
    /// O-BET-A2-002: token clock advanced by `note_token`; the age reference for CRF victims.
    tick: u32,
    /// O-BET-A2-002: CRF-LRU victim policy on. `STRATA_CRF_LRU=0` falls back to the prior heat-coldest victim.
    crf_on: bool,
    /// O-BET-A2-002/basalt O-005: seed-protect on. DEFAULT OFF (`STRATA_SEED_PROTECT=1` opts in): Betelgeuse
    /// measured it negative (hits 2910->2718), so prompt-seeded experts only halve their CRF age when opted in.
    seed_protect: bool,
    /// O-BET-A2-002: per-expert prompt-seed flag (routed >=2x during the prompt), set at `settle`.
    seeded: Vec<bool>,
    /// O-BET-A2-002: swaps whose victim was chosen by CRF (counter, for the [ts] report).
    pub crf_swaps: u64,
    /// O-BET-A2-004 elastic dynamic bank: last logged dynamic-target recomputation (load + prompt boundaries).
    dyn_note: String,
    // ---- O-BET-A2-007 oracle-style prefetch (online co-occurrence, residency-only) ----
    /// Online cross-layer co-occurrence: `[il*n_expert+a]*n_expert+b` = times expert `b` of layer `il+1` was routed
    /// given expert `a` of layer `il` in the same token. Learned from observed routing (no offline corpus), u16
    /// saturating. Only allocated when oracle prefetch is on.
    cooc: Vec<u16>,
    /// Previous token's per-layer routing (`[il*n_expert_used + j]`), the same-layer history signal (b).
    prev_route: Vec<i32>,
    /// Experts predicted+warm-queued for the current token, checked against its actual routing for precision.
    pred_pending: Vec<(usize, usize)>,
    /// O-BET-A2-007 precision: predicted-and-routed (`useful`) over predicted (`total`) picks, for the [ts] report.
    pub pf_useful: u64,
    pub pf_total: u64,
    /// O-BET-A2-007/R3: speculative bytes actually queued for page-cache warming (the budget-enforced Q4+sidecar
    /// ranges; tier-served matrices go through the tier's own warm queue and are not byte-charged here).
    pub pf_bytes: u64,
    /// O-BET-A2-007: speculative prefetch byte cap per token (`STRATA_PREFETCH_MAX`, default 16 MiB; R3).
    pf_max_bytes: usize,
    /// O-BET-A2-007: opt-in via `STRATA_ORACLE_PREFETCH=1` (R3: default OFF — the first impl64 A/B regressed
    /// prefill with it on). Residency-only: warms host reads (tier/pread), never VRAM.
    oracle_on: bool,
    /// R3 WS-headroom gate: the governor trim count observed at the previous `oracle_step`. The counter moving
    /// means the governor is trimming *now* (no headroom) — stand down that token. A one-shot load-time trim must
    /// not disable prefetch for the whole run, so this compares against the last observation, not against zero.
    last_trims_seen: u64,
    /// Background page-cache prefetch thread for predicted experts (Some when oracle prefetch is on).
    pf_thread: Option<crate::weights::Prefetch>,
    // ---- Background adapt/settle staging (decode audit items 1-2) ----
    // The decode thread snapshots the routing state and hands it to `strata-adapt-stage`, which computes the
    // swap plan and assembles each victim slot's image (pread/fault/pace sleeps all happen there, off the
    // decode thread). The plan is published once at a token boundary (the existing `sync_table` choke point):
    // only then does the staging thread DMA into pool slots, and only then do the host tables move. The
    // placement generation guards the hand-off: any synchronous placement (sync settle / resize / fit_below)
    // bumps it, and a staged plan from an older generation is discarded before it ever DMAs.
    // Kill-switch: `STRATA_ADAPT_ASYNC=0` restores the synchronous `adapt`/`settle` paths exactly.
    adapt_tx: Option<std::sync::mpsc::Sender<AdaptJob>>,
    adapt_shared: Option<Arc<AdaptShared>>,
    adapt_thread: Option<std::thread::JoinHandle<()>>,
    /// A staged job is with the background thread and has not been published or discarded yet.
    adapt_inflight: bool,
    /// The background path failed once (share/spawn/build error): every later adapt/settle runs synchronously.
    adapt_bg_off: bool,
    /// Bumped by every synchronous placement mutation; staged plans carry the generation they snapshot.
    placement_gen: u64,
    /// Background staging counters (verification): jobs dispatched, published, summed publish lag in tokens,
    /// stale-generation discards, dispatches skipped while one was in flight, synchronous fallbacks.
    pub adapt_bg_jobs: u64,
    pub adapt_bg_published: u64,
    pub adapt_bg_lag_tokens: u64,
    pub adapt_bg_stale: u64,
    pub adapt_bg_skipped: u64,
    pub adapt_sync_fallbacks: u64,
    /// Deferred settles dispatched/published through the background thread at the first decode step.
    pub settle_bg_dispatched: u64,
    pub settle_bg_published: u64,
}

/// One staged adapt/settle job: a snapshot of the placement inputs (the decode thread clones ~200 KiB of
/// counts/tables per dispatch -- microseconds against the faults/copies/sleeps it removes from its path).
struct AdaptJob {
    kind: AdaptKind,
    snap: AdaptSnapshot,
    /// Per-layer matrix layouts (`None` for layers this cache does not hold), for slot-image assembly.
    mats: Vec<Option<[Mat; 3]>>,
    /// Clone handles of the pool buffers (shared ownership), the staging DMA destinations.
    pool_bufs: Vec<Buf>,
    /// Token position (`count`) at dispatch; publish lag is measured against it.
    pos: u64,
    generation: u64,
    max_swaps: usize,
    byte_budget: u64,
    ease: bool,
    pace_rate: f64,
}

#[derive(Clone, Copy)]
enum AdaptKind {
    Adapt,
    /// `protect` blends gently (settle's mode); `restore` keeps the pre-blend counts/CRF (serve's kept state).
    Settle { protect: bool, restore: bool },
}

struct AdaptSnapshot {
    counts: Vec<f32>,
    long: Vec<f32>,
    crf: Vec<f32>,
    last_use: Vec<u32>,
    tick: u32,
    perm: Vec<bool>,
    seeded: Vec<bool>,
    seed_protect: bool,
    crf_on: bool,
    steady: f32,
    prompt: Vec<f32>,
    pool_cursor: usize,
    n_expert: usize,
    /// Per-layer expert->slot tables (absolute layer index; `None` where this cache holds no layer).
    tables: Vec<Option<Vec<i32>>>,
    layer_pool: Vec<Option<usize>>,
    pools: Vec<AdaptPoolSnap>,
}

struct AdaptPoolSnap {
    slot_bytes: usize,
    owner: Vec<(usize, usize)>,
}

struct StagedSwap {
    il: usize,
    e: usize,
    slot: usize,
    oil: usize,
    oe: usize,
    pool: usize,
}

struct StagedPlan {
    swaps: Vec<StagedSwap>,
    /// Host slot images, parallel to `swaps` (assembled on the staging thread: faults happen there).
    images: Vec<Vec<u8>>,
    pool_bufs: Vec<Buf>,
    pool_slot_bytes: Vec<usize>,
    pos: u64,
    generation: u64,
    settle: bool,
    next_cursor: usize,
    crf_swaps: u64,
    /// Settle with `restore` off: the blended counts/CRF the publish applies (protect/restore keeps decode's).
    blended: Option<(Vec<f32>, Vec<f32>)>,
}

struct AdaptInner {
    stop: bool,
    go: bool,
    cancel: bool,
    dma_ready: bool,
    staged: Option<StagedPlan>,
    error: Option<String>,
}

impl AdaptInner {
    fn empty() -> Self {
        AdaptInner { stop: false, go: false, cancel: false, dma_ready: false, staged: None, error: None }
    }
}

/// Hand-off state between the decode thread (owner of every table/pool mutation) and the staging thread
/// (owner of plan computation, slot-image assembly and the publish DMA). See the field docs on `ExpertCache`.
struct AdaptShared {
    inner: Mutex<AdaptInner>,
    cv: Condvar,
}

fn adapt_shared_lock(shared: &AdaptShared) -> std::sync::MutexGuard<'_, AdaptInner> {
    shared.inner.lock().unwrap_or_else(|e| e.into_inner())
}

/// `STRATA_ADAPT_ASYNC=0` restores the synchronous adapt/settle paths (kill-switch for the background staging).
fn adapt_async_on() -> bool {
    std::env::var_os("STRATA_ADAPT_ASYNC").is_none_or(|v| v != "0")
}

impl Drop for ExpertCache {
    fn drop(&mut self) {
        // Stop and join the staging thread: drop the channel, raise stop for a go-wait, then join.
        self.adapt_tx = None;
        if let Some(sh) = &self.adapt_shared {
            let mut g = adapt_shared_lock(sh);
            g.stop = true;
            g.cancel = true;
            drop(g);
            sh.cv.notify_all();
        }
        if let Some(h) = self.adapt_thread.take() {
            let _ = h.join();
        }
    }
}

/// A missed expert must be clearly hotter than a resident to take its slot. The older 1.5x + 2 bias left short
/// generations stuck with their load-time placement; a lower score promotes routing-heat changes sooner while the
/// tie bias still avoids churn from noise.
const SWAP_RATIO_DEFAULT: f32 = 1.2;
const SWAP_BIAS_DEFAULT: f32 = 1.0;

fn swap_wins(hot: f32, cold: f32, ratio: f32, bias: f32) -> bool {
    hot.is_finite() && cold.is_finite() && hot >= ratio * cold + bias
}

fn swap_thresholds(ease: bool) -> (f32, f32) {
    fn get(name: &str, default: f32, min: f32) -> f32 {
        std::env::var(name).ok().and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= min).unwrap_or(default)
    }
    // Short-generation easing (wave 3): while pos < 64 a newly-hot expert cannot
    // reach the standard 1.2x+1.0 threshold before the run ends; defaults drop
    // to 1.05/+0.0 (explicit env overrides still win). The bias filter now
    // admits 0.0 (wave 3 fix: >= 1.0 silently ignored STRATA_ADAPT_BIAS<1).
    let rd = if ease { 1.05 } else { SWAP_RATIO_DEFAULT };
    let bd = if ease { 0.0 } else { SWAP_BIAS_DEFAULT };
    (get("STRATA_ADAPT_RATIO", rd, 1.0), get("STRATA_ADAPT_BIAS", bd, 0.0))
}

/// Where routing profiles and calibration files live: `$XDG_CACHE_HOME`, `%LOCALAPPDATA%` on Windows, else
/// `~/.cache`.
pub fn cache_dir() -> PathBuf {
    // An empty variable is unset, not the working folder.
    let env = |k| std::env::var_os(k).filter(|v| !v.is_empty());
    env("XDG_CACHE_HOME").or_else(|| env("LOCALAPPDATA")).map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env("HOME").unwrap_or_default()).join(".cache"))
        .join("rusting_strata")
}

fn profile_path(m: &Model) -> PathBuf {
    let (c, n) = (&m.cfg, m.w.g.tensors.len());
    cache_dir().join(format!("profile-{}-{}x{}-{n}.f32", c.arch, c.n_layer, c.n_expert))
}

/// `STRATA_MAP_EXPERTS=1`, for an integrated GPU (unified memory): register the expert tensors' pages of the mapped
/// model file with the device and return, per layer, the device address of each of its three tensors. The kernels
/// then read every expert in place: no copy into device memory, and the CPU and the GPU share the page cache.
/// None (the pools are used) when the model does not fit RAM (registered pages cannot be reclaimed, so nothing else
/// can use the room), the backend registers no host memory, or a tensor is not readable in place. A registration
/// that fails partway, or a tensor lookup after all of them, releases what it took.
fn map_experts(m: &Model, gpu: &dyn Backend, layers: &[Option<(usize, [Mat; 3])>], fits_ram: bool) -> anyhow::Result<Option<Vec<[u64; 3]>>> {
    if !fits_ram {
        crate::say!("expert pages: the model does not fit in RAM, and its expert pages could not be reclaimed once the GPU holds them; the experts go to device memory (STRATA_MAP_EXPERTS)");
        return Ok(None);
    }
    // CUDA registers a read-only mapping by copying its pages into RAM, and reads nothing in place.
    if gpu.pin_cold_only() {
        crate::say!("expert pages: this backend cannot read the mapped file in place, the experts go to device memory (STRATA_MAP_EXPERTS)");
        return Ok(None);
    }
    let t0 = std::time::Instant::now();
    // Whole merged ranges: the page-rounded ranges of two neighbouring tensors share a page, and the runtime refuses
    // a range that overlaps a registered one. A `--device` split registers the whole expert region on each part.
    let ranges = m.w.g.expert_ranges();
    let unregistered = std::cell::Cell::new(0usize);
    let give_back = || for &(_, start, len) in &ranges[..unregistered.get()] { gpu.unpin_host(unsafe { std::slice::from_raw_parts(start as *const u8, len) }) };
    let mut bytes = 0;
    for (i, &(_, start, len)) in ranges.iter().enumerate() {
        let slice = unsafe { std::slice::from_raw_parts(start as *const u8, len) };
        match gpu.pin_host(slice) {
            Ok(true) => { bytes += len; unregistered.set(i + 1); }
            Ok(false) => {
                give_back();
                crate::say!("expert pages: this backend maps no host memory, the experts go to device memory (STRATA_MAP_EXPERTS)");
                return Ok(None);
            }
            Err(e) => {
                give_back();
                crate::say!("expert pages: registering the mapped file failed ({e:#}); the experts go to device memory (STRATA_MAP_EXPERTS)");
                return Ok(None);
            }
        }
    }
    let mut out = vec![[0u64; 3]; layers.len()];
    for (il, l) in layers.iter().enumerate() {
        let Some((_, mats)) = l else { continue };
        for (i, name) in MATS.iter().enumerate() {
            let Ok(w) = m.w.layer(il, name) else {
                give_back();
                crate::say!("expert pages: layer {il} has no {name} tensor to read in place, the experts go to device memory (STRATA_MAP_EXPERTS)");
                return Ok(None);
            };
            // A slot starts on an 8-byte word and is a whole number of them; F32 and BF16 rows are read as 16-byte
            // vectors, so the GEMV of such a tensor needs 16. Q4_K checks its own 16-byte load.
            let align = if matches!(w.ty, GgmlType::F32 | GgmlType::BF16) { 16 } else { 8 };
            let ok = w.data.len() == mats[i].bytes * m.cfg.n_expert && mats[i].bytes % align == 0;
            match gpu.host_ptr(w.data).filter(|a| ok && a % align as u64 == 0) {
                Some(a) => out[il][i] = a,
                None => {
                    give_back();
                    crate::say!("expert pages: layer {il} {name} cannot be read in place, the experts go to device memory (STRATA_MAP_EXPERTS)");
                    return Ok(None);
                }
            }
        }
    }
    crate::say!("expert pages: {} MB of the model file mapped for the GPU in {:.1} s, every expert is read in place (STRATA_MAP_EXPERTS)", bytes >> 20, t0.elapsed().as_secs_f64());
    Ok(Some(out))
}

/// Whether the experts are read in place: `STRATA_MAP_EXPERTS=1`, unless a LoRA rewrites the weights after the load
/// or `STRATA_EXPERT_MB` asks for the pools with an explicit slot budget.
pub(crate) fn map_wanted(m: &Model) -> bool {
    if !std::env::var_os("STRATA_MAP_EXPERTS").is_some_and(|v| v != "0") || !m.loras.is_empty() { return false; }
    if std::env::var_os("STRATA_EXPERT_MB").is_some() {
        crate::say!("expert pages: STRATA_EXPERT_MB sets an explicit slot budget, so the experts go to the pools (STRATA_MAP_EXPERTS ignored)");
        return false;
    }
    true
}

impl ExpertCache {
    /// Allocate slots worth at most `budget` bytes for the layers in `range` (up to n_layer, or n_layer + 1 with the
    /// MTP layer) and fill them from the saved routing profile, or in layer order. `margin` is the `--vram-margin` of
    /// this device: the budget is built from free VRAM minus it, and a retry after a failed allocation sizes the
    /// slots the same way again. `arena`: `(allocation, bytes)` the one pool lives in instead, at its start
    /// (`--chunk dynamic` shares that allocation with the prefill buffer).
    pub fn new(m: &Model, gpu: &dyn Backend, budget: usize, margin: usize, range: std::ops::Range<usize>) -> anyhow::Result<ExpertCache> {
        Self::new_in(m, gpu, budget, margin, range, None)
    }

    pub fn new_in(m: &Model, gpu: &dyn Backend, budget: usize, margin: usize, range: std::ops::Range<usize>, arena: Option<(&Buf, usize)>)
        -> anyhow::Result<ExpertCache> {
        let n_layers = range.end;
        let c = &m.cfg;
        let n = c.n_expert;
        const MAX_POOL_FULL_BYTES: usize = 2048 << 20;
        struct PoolProto { key: (usize, [usize; 3]), cap: [usize; 3], count: usize, slot_bytes: usize }
        struct LayerProto { pid: usize, base_off: usize, mats: [Mat; 3], sides: [Option<SideNeed>; 3] }
        let klsb_on = gpu.supports_klsb() && m.w.g.klsb().is_some();
        // Raw compressed slots always: smaller (5.29 MB vs 6.0 MiB) so more experts fit the same VRAM, and the
        // grouped klsb kernels are proven bitwise against the CPU exact_dot_row reference
        // (cuda::tests::klsb_exact_kernels_match_cpu_reference + the real-file tests). Decoded BF16 slots read
        // through tensor-core GEMV whose reduction order differs from the CPU tree, so they cannot satisfy the
        // bit-exactness mandate at any fit and are no longer selectable.
        let decoded_requested = false;
        let mut pool_protos: Vec<PoolProto> = Vec::new();
        let mut protos: Vec<Option<LayerProto>> = Vec::with_capacity(n_layers);
        for il in 0..n_layers {
            if !c.is_moe_layer(il) || !range.contains(&il) { protos.push(None); continue; }
            let mut off = 0;
            let mut mats = [MAT_EMPTY; 3];
            for (i, name) in MATS.iter().enumerate() {
                let t = m.w.layer(il, name)?.expert(0, n);
                mats[i] = Mat { ty: t.ty, rows: t.rows, cols: t.cols, off, bytes: t.data.len(), scale: t.scale, ..MAT_EMPTY };
                off = (off + t.data.len()).next_multiple_of(16);  // GEMV kernels read 8-byte words
            }
            let base_off = off;
            let mut sides = [None; 3];
            if klsb_on {
                for i in 0..3 {
                    if mats[i].ty == GgmlType::Q4_0 {
                        sides[i] = klsb_side_need(m, il, MATS[i], &mats[i], n)?;
                    }
                }
            }
            // Decoded BF16 slots carry only BF16 matrices (no sidecar): decode only when all three matrices are
            // sidecar-backed Q4_0. A mixed/subset sidecar model keeps the compressed exact slot layout below.
            let decoded = decoded_requested && sides.iter().all(Option::is_some);
            let mut bf16_base = 0usize;
            if decoded {
                for i in 0..3 {
                    let bytes = mats[i].rows.checked_mul(mats[i].cols).and_then(|e| e.checked_mul(2))
                        .context("klsb: expert BF16 matrix size overflow")?;
                    mats[i].bf16_off = bf16_base;
                    mats[i].bf16_bytes = bytes;
                    bf16_base = (bf16_base + bytes).next_multiple_of(16);
                }
            }
            // Layout of a decoded slot is just the three BF16 matrices: no record/index sections and no side capacity.
            let key = (if decoded { bf16_base } else { base_off },
                       if decoded { [0; 3] } else { sides.map(|s| s.map_or(0, |x| x.idx_bytes)) });
            let pid = pool_protos.iter().position(|p| {
                if p.key != key { return false; }
                let mut cap = p.cap;
                for i in 0..3 { if let Some(s) = sides[i] { cap[i] = cap[i].max(s.rec_cap); } }
                let slot = if decoded { bf16_base } else { pooled_slot_bytes(base_off, &key.1, &cap) };
                (p.count + n) * slot <= MAX_POOL_FULL_BYTES
            }).unwrap_or_else(|| {
                pool_protos.push(PoolProto { key, cap: [0; 3], count: 0, slot_bytes: 0 });
                pool_protos.len() - 1
            });
            for i in 0..3 {
                if let Some(s) = sides[i] { pool_protos[pid].cap[i] = pool_protos[pid].cap[i].max(s.rec_cap); }
            }
            pool_protos[pid].count += n;
            pool_protos[pid].slot_bytes = if decoded { bf16_base } else {
                pooled_slot_bytes(base_off, &pool_protos[pid].key.1, &pool_protos[pid].cap)
            };
            protos.push(Some(LayerProto { pid, base_off, mats, sides }));
        }
        let mut layers: Vec<Option<(usize, [Mat; 3])>> = Vec::with_capacity(n_layers);
        for p in &protos {
            let Some(p) = p else { layers.push(None); continue; };
            let pool = &pool_protos[p.pid];
            let mut mats = p.mats;
            if p.mats[0].decoded_bf16() {
                // Decoded slots have no record/index sections; `klsb_src` records that the source tensors are
                // sidecar-backed so prefill staging still uploads the source sidecar for missed experts.
                for i in 0..3 {
                    mats[i].klsb_src = p.sides[i].is_some();
                    if let Some(s) = p.sides[i] {
                        mats[i].side_version = s.version;
                        mats[i].side_idx_width = s.idx_width;
                        mats[i].side_v4_bitmap_mode = s.v4_bitmap;
                        mats[i].side_v4_compact_pool = s.v4_compact;
                        mats[i].side_blocks = s.blocks;
                    }
                }
            } else {
                let mut o = p.base_off;
                for i in 0..3 {
                    if let Some(s) = p.sides[i] {
                        o = o.next_multiple_of(8);
                        let idx_off = o;
                        o += s.idx_bytes;
                        let rec_off = o;
                        o += pool.cap[i];
                        mats[i].side_idx_off = idx_off;
                        mats[i].side_rec_off = rec_off;
                        mats[i].side_idx_bytes = s.idx_bytes;
                        mats[i].side_rec_cap = pool.cap[i];
                        mats[i].side_blocks = s.blocks;
                        mats[i].side_version = s.version;
                        mats[i].side_idx_width = s.idx_width;
                        mats[i].side_v4_bitmap_mode = s.v4_bitmap;
                        mats[i].side_v4_compact_pool = s.v4_compact;
                        mats[i].klsb_src = true;
                    }
                }
                debug_assert_eq!(o.next_multiple_of(16), pool.slot_bytes);
            }
            layers.push(Some((p.pid, mats)));
        }
        let mut pool_specs: Vec<(usize, usize)> = pool_protos.iter().map(|p| (p.slot_bytes, p.count)).collect();
        let total: usize = pool_specs.iter().map(|(b, k)| b * k).sum();
        let frac = (budget as f64 / total.max(1) as f64).min(1.0);
        let profile = std::env::var_os("STRATA_FIXED_EXPERTS").is_none().then(|| profile_path(m));
        let counts = profile.as_ref().and_then(|p| std::fs::read(p).ok())
            .filter(|b| b.len() >= 4 * c.n_layer * n)
            .map(|b| b.chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect::<Vec<_>>())
            .unwrap_or_default();
        if let Some(p) = profile.as_ref().filter(|_| frac < 1.0) {
            crate::say!("expert profile: {}{}", p.display(), if counts.is_empty() { " (none yet: written when the run ends)" } else { "" });
        }
        let mut long = counts;
        long.resize(n_layers * n, 0.0);
        // `counts` start from the profile at the size routing gives them in steady state (k experts per token, an
        // adapt every 8 tokens), so the first tokens of a run do not move the placement more than later ones.
        let steady = (c.n_expert_used * 8) as f32 / (1.0 - KEEP);
        let counts: Vec<f32> = long.chunks(n.max(1)).flat_map(|l| { let s = l.iter().sum::<f32>(); l.iter().map(move |x| if s > 0.0 { x * steady / s } else { 0.0 }) }).collect();

        let host = if map_wanted(m) {
            if klsb_on {
                // KLSB experts cannot be read in place through the raw Q4 file mapping: their exact BF16
                // reconstruction needs the sidecar record/index streams, which are a separate mmap not exposed as
                // registerable ranges by `klsb.rs`. They stay in exact decoded-BF16 device pools (with CPU exact
                // miss routing); supporting `STRATA_MAP_EXPERTS` here needs a sidecar-mapping registration API.
                crate::say!("expert pages: KLSB sidecar active, the experts use device pools with their decoded BF16 slots (STRATA_MAP_EXPERTS ignored)");
                None
            } else {
                map_experts(m, gpu, &layers, crate::weights::fits_ram())?
            }
        } else { None };
        let mapped = host.is_some();
        if mapped { pool_specs.clear(); }
        let pools = match arena.filter(|_| !mapped) {
            Some((a, bytes)) => {
                let bytes = bytes.min(a.len());
                let total: usize = pool_specs.iter().map(|&(b, k)| b * k).sum();
                let frac = (bytes as f64 / total.max(1) as f64).min(1.0);
                let mut at = a.addr();
                let mut left = bytes;
                let mut out = Vec::with_capacity(pool_specs.len());
                for &(stride, k) in &pool_specs {
                    let cap = left / stride.max(1);
                    let slots = pool_slots(frac, k, 1).min(cap).max((cap > 0) as usize);
                    left -= slots * stride;
                    out.push(Pool { buf: Buf::new(at, slots * stride, a.clone()), slot_bytes: stride, owner: Vec::with_capacity(slots) });
                    at += (slots * stride) as u64;
                }
                out
            }
            None => alloc_pools(gpu, &pool_specs, frac, 0, margin)?,
        };
        let mut out: Vec<Option<LayerExperts>> = Vec::new();
        for (il, l) in layers.iter().enumerate() {
            out.push(match l {
                None => None,
                Some((pid, mats)) => {
                    // Mapped: slot = expert id, in the file's own layout.
                    let table: Vec<i32> = if mapped { (0..n as i32).collect() } else { vec![-1; n] };
                    let table_dev = { let b = gpu.zeros::<i32>(n)?; gpu.put(&table, &b, 0)?; b };
                    Some(LayerExperts { pool: *pid, mats: *mats, table, table_dev, host: host.as_ref().map(|h| h[il]) })
                }
            });
        }
        let prompt = vec![0.0; counts.len()];
        let prefetch_ids = if gpu.moe_prefetch_supported() && std::env::var("STRATA_ADAPT_PREFETCH").as_deref() != Ok("0") {
            Some(gpu.zeros::<i32>(n.max(1))?)
        } else { None };
        // Betelgeuse A2 placement stack: env knobs resolved once at load. Every one is a kill-switch back to the
        // pre-A2 policy; none touches numerics.
        let crf_on = std::env::var("STRATA_CRF_LRU").map_or(true, |v| v != "0");
        let seed_protect = std::env::var("STRATA_SEED_PROTECT").is_ok_and(|v| v == "1");
        // R3 (regression review): the oracle prefetch is DEFAULT OFF — opt in with `STRATA_ORACLE_PREFETCH=1`. The
        // first impl64 A/B (default-on, 64 MiB/token) regressed prefill to 0.1 tok/s: speculative page-cache
        // warming fights the working-set governor's trims in bounded mode. It also self-suspends on measured
        // precision and stands down while the governor is trimming (see `oracle_step`).
        let oracle_on = std::env::var("STRATA_ORACLE_PREFETCH").is_ok_and(|v| v == "1") && !mapped;
        // R3: per-token speculative byte budget, default 16 MiB (was 64); `STRATA_PREFETCH_MAX` overrides in MiB.
        let pf_max_bytes = std::env::var("STRATA_PREFETCH_MAX").ok().and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(16) .saturating_mul(1 << 20);
        // O-BET-A2-003: `usize::MAX` = resolve from the fitted count in `fill` (default min(30, fitted/n_layer)).
        let perm_hot = std::env::var("STRATA_PERM_HOT_PER_LAYER").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(usize::MAX);
        let ne_len = n_layers * n;
        // O-BET-A2-002: seed the CRF from the saved routing profile (`counts`, the steady-state-scaled profile
        // heat). An all-zero CRF leaves every victim tied at settle time (no decode signal yet), so eviction
        // degenerates to slot order; the profile-seeded classes give victim choice signal from token 0 and decay
        // to observed routing over ~hundreds of tokens (128-token half-life). Placement-only.
        let crf_seed = counts.clone();
        let mut cache = ExpertCache { pools, specs: pool_specs, margin, full: (0, 0), layers: out, n_expert: n, evict: None, counts, long, prompt, steady, profile, recorded: false, recorded_picks: 0, swaps: 0, dtod_settle: false, dtod_hits: 0, dtod_misses: 0, dtod_bytes: 0, pool_cursor: 0, mapped,
            arena: arena.is_some() && !mapped, prefetch_ids, dma: DmaStage::new(),
            perm: vec![false; ne_len], perm_hot, crf: crf_seed, last_use: vec![0; ne_len], tick: 0, crf_on, seed_protect,
            seeded: vec![false; ne_len], crf_swaps: 0, dyn_note: String::new(),
            cooc: if oracle_on { vec![0u16; n_layers * n * n] } else { Vec::new() },
            prev_route: if oracle_on { vec![-1i32; n_layers * c.n_expert_used.max(1)] } else { Vec::new() },
            pred_pending: Vec::new(), pf_useful: 0, pf_total: 0, pf_bytes: 0, pf_max_bytes, oracle_on, last_trims_seen: 0,
            pf_thread: if oracle_on { Some(crate::weights::Prefetch::start()) } else { None },
            adapt_tx: None, adapt_shared: None, adapt_thread: None, adapt_inflight: false, adapt_bg_off: false,
            placement_gen: 0, adapt_bg_jobs: 0, adapt_bg_published: 0, adapt_bg_lag_tokens: 0, adapt_bg_stale: 0,
            adapt_bg_skipped: 0, adapt_sync_fallbacks: 0, settle_bg_dispatched: 0, settle_bg_published: 0 };
        if mapped { return Ok(cache); }
        // Load-time once-per-entry sidecar validation is OPT-IN ONLY
        // (`STRATA_KLSB_VALIDATE_AT_LOAD=1`): walking every entry at load streams the
        // whole 55 GiB sidecar through the page cache before a single token runs,
        // violating the on-demand streaming design (Q4 always-needed base, sidecar
        // corrective slices only for experts actually computed). Default validates
        // per entry on first use (bitmap fast path then applies per entry).
        let (vh0, vm0) = crate::klsb::validated_range_counters();
        if klsb_on && std::env::var_os("STRATA_KLSB_VALIDATE_AT_LOAD").is_some_and(|v| v == "1") {
            if let Some(side) = m.w.g.klsb() {
                let t_val = std::time::Instant::now();
                let blocks = side.validate_entries_sequential(&m.w.g)?;
                crate::say!("KLSB load validation: {blocks} blocks validated sequentially at load in {:.2}s (opt-in STRATA_KLSB_VALIDATE_AT_LOAD=1; default is first-use validation)", t_val.elapsed().as_secs_f64());
            }
        }
        cache.fill(m, gpu, true)?;
        let (vh1, vm1) = crate::klsb::validated_range_counters();
        crate::say!("KLSB validated ranges during cache construction: {} bitmap hits, {} first-use validations", vh1 - vh0, vm1 - vm0);
        cache.full = (cache.slot_bytes_total(), cache.slots());
        // O-BET-A2-004: surface the elastic dynamic-bank picture at load (prompt boundaries re-probe in `settle`).
        cache.dyn_policy(gpu);
        // O-BET-A2-016: BF16 exponent-window dense gate — fail-closed at load. The Q4_0 A2 stack has no BF16
        // dense tensors (every projection is already Q4_0+sidecar, denser than the window), so this verifies
        // nothing and reports the finding; a BF16 dense model would be refused unless its window is byte-exact.
        // `STRATA_BF16WIN=0` disables. Read-only: it never changes the upload path.
        if std::env::var("STRATA_BF16WIN").map_or(true, |v| v != "0") {
            let (n, ok, saved, skipped) = crate::bf16win::verify_dense(m)?;
            if n == 0 {
                crate::say!("O-BET-A2-016 bf16win: no BF16 dense tensors (dense is Q4_0+sidecar, < the 11.33bpw window); exponent window inert here [STRATA_BF16WIN]");
            } else {
                crate::say!("O-BET-A2-016 bf16win: {ok}/{n} BF16 dense tensors byte-exact, {saved} bytes reducible, {skipped} unfetchable (out of window scope; never fatal) [STRATA_BF16WIN]");
            }
        }
        Ok(cache)
    }

    /// Fill the empty pools, hottest expert first by `counts` (the profile at the load); ties (and no profile) keep
    fn fill(&mut self, m: &Model, gpu: &dyn Backend, load: bool) -> anyhow::Result<()> {
        debug_assert!(!self.mapped, "a mapped cache has no pools to fill");
        let n = self.n_expert;
        let heat = |i: usize, me: &Self| me.counts[i] + 0.01 * me.long[i];
        let mut order: Vec<usize> = (0..self.layers.len() * n).filter(|&i| self.layers[i / n].is_some()).collect();
        order.sort_by(|&a, &b| heat(b, self).total_cmp(&heat(a, self)).then(a.cmp(&b)));
        // The experts that fit, read ahead in upload order.
        let mut room: Vec<usize> = self.pools.iter().map(|p| p.buf.len() / p.slot_bytes).collect();
        let order: Vec<usize> = order.into_iter().filter(|&i| { let r = &mut room[self.layers[i / n].as_ref().unwrap().pool]; *r > 0 && { *r -= 1; true } }).collect();
        {
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for &i in &order {
                for part in [i / n, i % n] {
                    let b = part as u64;
                    for k in 0..8 { h = (h ^ ((b >> (8 * k)) & 0xff)).wrapping_mul(0x0000_0100_0000_01b3); }
                }
            }
            eprintln!("EXPERT_SLOTS layers={} n_expert={} fitted={} hash={h:016x}", self.layers.len(), n, order.len());
        }
        // O-BET-A2-003 learned fixed layout: resolve the permanent-bank size and pin the hottest `perm_hot` placed
        // experts of each layer. `order` is hottest-first by the load-time profile heat, so the first `perm_hot`
        // entries of each layer in it are that layer's learned hot set. Placement-only: this changes which experts
        // `adapt`/`swap`/`fit_below` may evict, never how a token is computed.
        {
            let fitted = order.len();
            let nl = self.layers.len().max(1);
            // R4 (regression review): the permanent bank is capped at 50% of the fitted count so the dynamic
            // (CRF-managed, settle-placeable) bank always keeps half the slots. The first impl64 A/B ran
            // perm=1200/1222 (98%), which starved `settle`'s promotion path (only 22 churnable slots).
            let cap = (fitted / 2) / nl;
            if self.perm_hot == usize::MAX {
                // Measured default: 0 — the permanent bank is OPT-IN via STRATA_PERM_HOT_PER_LAYER. On the
                // acceptance workload (unfrozen prose n64, deterministic), protecting the profile's top 15/layer
                // (600 of 1222 slots) cost 1.3 hit pts (60.3% -> 59.0%): the learned hot set does not persist
                // across a 64-token run, and protection halves the churnable dynamic bank (swaps 506 -> 455).
                // The mechanism, the R4 <=50% cap on any override, and the env knob all remain for
                // longer-horizon conversations where profile persistence can pay.
                self.perm_hot = 0;
            }
            let before = self.perm_hot;
            self.perm_hot = self.perm_hot.min(cap).min(fitted);
            if before > self.perm_hot {
                crate::say!("expert layout: STRATA_PERM_HOT_PER_LAYER={before} capped to {} (R4: perm <= 50% of fitted {fitted})", self.perm_hot);
            }
            self.perm.fill(false);
            let mut per_layer = vec![0usize; self.layers.len()];
            let mut perm_n = 0usize;
            for &i in &order {
                let l = i / n;
                if per_layer[l] < self.perm_hot {
                    self.perm[i] = true;
                    per_layer[l] += 1;
                    perm_n += 1;
                }
            }
            self.dyn_note = format!("perm {perm_n} + dyn {} (top {} /layer)", fitted.saturating_sub(perm_n), self.perm_hot);
            crate::say!("expert layout: {} [O-BET-A2-003/004, STRATA_PERM_HOT_PER_LAYER]", self.dyn_note);
        }
        // Grouped pread fill (below) supersedes the whole-fill prefetch batch in every mode:
        // copies issue in (tensor, file-offset) order through the bounce ring, so a separate
        // fault-in batch would only re-touch the same pages into the working set. Bounded
        // mode (Pass 63) already skipped it for racing demand faults; the batch returns
        // only with the kill-switch (`STRATA_FILL_PREAD=0` restores direct copies).
        let bounded = crate::memory::bounded_mode(crate::weights::total_mapped_bytes() + crate::klsb::packed_tier_bytes());
        if !bounded && !self.dma.pread_on {
            let pre = crate::weights::Prefetch::start();
            let mut rs = Vec::new();
            for &i in &order {
                for name in MATS {
                    let t = m.w.layer(i / n, name)?.expert(i % n, n);
                    rs.push((t.data.as_ptr() as usize, t.data.len()));
                    if let Some(ks) = m.klsb_slice(&t)
                        && let Some(rec) = ks.expert_records(t.rows * t.cols)
                    {
                        rs.push((rec.as_ptr() as usize, rec.len()));
                    }
                }
            }
            pre.send(rs);
        }
        // The hottest two thirds leave the page cache once on the card (`drop_cached`): loading a model larger than
        // RAM otherwise pushes out the experts the last prompt read, and the next prompt reads them from disk again.
        // The coldest third stays cached, since `swap` moves those off the card and decode then misses on them.
        // Gyro-S 54.5 GB, 30 GB RAM, second process after a cold one: first pp512 5.5 s -> 1.6 s, decode unchanged.
        let hot = order.len() * 2 / 3;
        self.dma.mark(gpu)?;
        // Slot assignment is unchanged (heat order, pool room filter above, owner order and
        // the EXPERT_SLOTS hash all identical); only the copy *issue* order changes: jobs are
        // grouped by (tensor, file-offset) so pread streams each tensor sequentially instead
        // of scattering faults in heat order (which defeated readahead). In-flight staged DMA
        // is joined at least every `FILL_WINDOW_BYTES` issued, bounding the pread window.
        struct Assign { il: usize, e: usize, slot: usize, pages: Pages }
        struct Job { ai: usize, mi: usize, span: Option<(PathBuf, u64)> }
        let t_fill = std::time::Instant::now();
        let (pread0, calls0, pns0, direct0, fences0, psleep0) =
            (self.dma.pread_bytes, self.dma.pread_calls, self.dma.pread_ns, self.dma.direct_bytes, self.dma.ring_fences, self.dma.pace_sleep_ns);
        let mut assigns: Vec<Assign> = Vec::with_capacity(order.len());
        let mut pool_sel: Vec<usize> = self.pools.iter().map(|p| p.owner.len()).collect();
        for (k, &i) in order.iter().enumerate() {
            let p = self.layers[i / n].as_ref().unwrap().pool;
            let slot = pool_sel[p];
            pool_sel[p] += 1;
            self.pools[p].owner.push((i / n, i % n));
            assigns.push(Assign { il: i / n, e: i % n, slot, pages: if load && k < hot { Pages::Drop } else { Pages::Cold } });
        }
        let mut jobs: Vec<Job> = Vec::with_capacity(assigns.len() * 3);
        for (ai, a) in assigns.iter().enumerate() {
            for mi in 0..3 {
                let t = m.w.layer(a.il, MATS[mi])?.expert(a.e, n);
                jobs.push(Job { ai, mi, span: gguf_span_file(m, &t.data) });
            }
        }
        jobs.sort_by(|a, b| a.span.cmp(&b.span).then_with(|| a.ai.cmp(&b.ai)).then_with(|| a.mi.cmp(&b.mi)));
        let mut remaining = vec![3usize; assigns.len()];
        let mut issued_since_join: u64 = 0;
        for job in &jobs {
            let a = &assigns[job.ai];
            self.dma.pace_wait(self.pace_rate_bounded());
            let copied0 = self.dma.copied;
            place_mat(&mut self.layers, &mut self.pools, n, m, gpu, a.il, a.e, a.slot, job.mi, a.pages, &mut self.dma, job.span.as_ref())?;
            let driven = self.dma.copied - copied0;
            self.dma.pace_charge(driven);
            issued_since_join += driven;
            remaining[job.ai] -= 1;
            if remaining[job.ai] == 0 {
                self.layers[a.il].as_mut().unwrap().table[a.e] = a.slot as i32;
            }
            if issued_since_join >= FILL_WINDOW_BYTES {
                self.dma.join(gpu)?;
                issued_since_join = 0;
            }
        }
        for il in 0..self.layers.len() { self.sync_table(gpu, il)?; }
        crate::say!("expert fill: {:.2}s wall (pread {:.2}s / {} MiB in {} calls, direct {} MiB, ring fences {}, pace sleep {:.2}s, {} experts) [STRATA_FILL_PREAD=0 restores direct copies]",
            t_fill.elapsed().as_secs_f64(),
            (self.dma.pread_ns - pns0) as f64 / 1.0e9,
            (self.dma.pread_bytes - pread0) >> 20,
            self.dma.pread_calls - calls0,
            (self.dma.direct_bytes - direct0) >> 20,
            self.dma.ring_fences - fences0,
            (self.dma.pace_sleep_ns - psleep0) as f64 / 1.0e9,
            assigns.len());
        if load && std::env::var("STRATA_KLSB_PRELOAD").as_deref() != Ok("0")
            && let Some(side) = m.w.g.klsb()
            && side.expert_cache_free() > 0
        {
            // With a saved routing profile, warm the CPU tier in descending
            // frequency, excluding the matrices already served from VRAM.
            let mut ids: Vec<_> = (0..self.layers.len() * n).filter(|&i| {
                self.counts[i] > 0.0 && self.layers[i / n].as_ref().is_some_and(|l| l.table[i % n] < 0)
            }).collect();
            ids.sort_by(|&a, &b| self.counts[b].total_cmp(&self.counts[a]));
            let mut hot = Vec::new();
            let before = side.expert_cache_free();
            'experts: for i in ids {
                for name in MATS {
                    let t = m.w.layer(i / n, name)?.expert(i % n, n);
                    let Some(ks) = m.klsb_slice(&t) else { continue };
                    if t.rows * t.cols * 2 > side.expert_cache_free() { break 'experts; }
                    hot.push(crate::klsb::experts::Matrix::new(ks, t.rows * t.cols));
                }
            }
            crate::say!("KLSB: loading {} MiB of CPU expert weights from the routing profile", (before - side.expert_cache_free()) >> 20);
            crate::klsb::experts::fill_missing(hot.iter());
        }
        Ok(())
    }

    /// Give the pools `budget` bytes, between one slot a pool and their size at the load, and fill them again with
    /// the hottest experts by the routing counts; the others run on the CPU. The old pools are freed before the new
    /// ones are allocated, so another program can have their VRAM. Graphs captured before hold the old addresses: the
    /// caller clears them. Returns whether the slots changed.
    pub fn resize(&mut self, m: &Model, gpu: &dyn Backend, budget: usize) -> anyhow::Result<bool> {
        if self.mapped || self.arena { return Ok(false); }
        let total: usize = self.specs.iter().map(|(b, k)| b * k).sum();
        let frac = (budget.min(self.full.0) as f64 / total.max(1) as f64).min(1.0);
        let want: Vec<usize> = self.specs.iter().map(|&(_, k)| pool_slots(frac, k, 1)).collect();
        if want.iter().zip(&self.pools).all(|(&w, p)| w == p.buf.len() / p.slot_bytes) { return Ok(false); }
        for l in self.layers.iter_mut().flatten() { l.table.fill(-1); }
        self.pools.clear();
        // Queued work may still read the old pools; the backend frees them for good at this sync.
        gpu.sync_freed()?;
        self.pools = alloc_pools(gpu, &self.specs, frac, 1, self.margin)?;
        self.placement_gen = self.placement_gen.wrapping_add(1);
        self.fill(m, gpu, false)?;
        Ok(true)
    }

    /// Slots in the pools now, and their bytes and slots at the load.
    pub fn slots(&self) -> usize { self.pools.iter().map(|p| p.buf.len() / p.slot_bytes).sum() }
    pub fn full(&self) -> (usize, usize) { self.full }

    pub fn keep_evicted(&mut self, gpu: &dyn Backend, bytes: usize) -> bool {
        debug_assert!(self.arena && !self.mapped, "a host cache belongs to the pools of one arena");
        if self.evict.is_some() {
            crate::say!("prefill host cache: already reserved; the second request for {bytes} MB is ignored");
            return false;
        }
        if bytes == 0 { return false }
        let t = std::time::Instant::now();
        let mut buf = Vec::new();
        if buf.try_reserve_exact(bytes).is_err() { return false }
        buf.resize(bytes, 0);
        let pinned = match gpu.pin_host_rw(&buf) {
            Ok(p) => p,
            Err(e) => { crate::say!("prefill host cache: {e:#}; the copies stay through pageable memory"); false }
        };
        crate::say!("prefill host cache: {} MB of RAM reserved{p} ({:.1} s)", bytes >> 20, t.elapsed().as_secs_f64(),
            p = if pinned { ", page-locked" } else { "" });
        self.evict = Some(Evicted { buf, cap: bytes, used: 0, blocks: Vec::new(), at: std::collections::HashMap::new() });
        // Wave 2: publish the evict-cache reservation to the WS governor's live
        // extra (its floor must never trim these anon pages into the pagefile).
        crate::memory::set_ws_governor_evict(bytes as u64);
        true
    }

    fn pools_end(&self) -> u64 {
        self.pools.first().map_or(0, |p| p.buf.addr() + self.pools.iter().map(|q| q.buf.len()).sum::<usize>() as u64)
    }

    pub(crate) fn fit_below(&mut self, gpu: &dyn Backend, limit: u64) -> anyhow::Result<(u64, bool)> {
        anyhow::ensure!(!gpu.beside_active(), "fit_below runs outside a block that splits the queues (beside, batch, a copy block), so its copies share one");
        anyhow::ensure!(self.arena, "fit_below moves the pools of one arena, not separately allocated ones");
        self.placement_gen = self.placement_gen.wrapping_add(1);
        let Some(base) = self.pools.first().map(|p| p.buf.addr()) else { return Ok((limit, false)) };
        let mut changed = false;
        let (mut out, mut back) = (0, 0);
        let (mut out_bytes, mut back_bytes) = (0u64, 0u64);
        let mut dirty = vec![false; self.layers.len()];
        gpu.sync()?;
        let t = std::time::Instant::now();
        let mut guard: usize = self.pools.iter().map(|p| p.owner.len()).sum::<usize>() + 1;
        let mut out_why = "the slab is covered";
        while self.pools_end() > limit && guard > 0 {
            guard -= 1;
            let Some(p) = self.pools.iter().rposition(|q| !q.owner.is_empty()) else { out_why = "no pool with slots"; break };
            let stride = self.pools[p].slot_bytes;
            let last = self.pools[p].owner.len() - 1;
            let victim = self.coldest_slot(p).unwrap_or(last);
            let (il, e) = self.pools[p].owner[victim];
            let put = match self.evict_put(gpu, p, il, e, victim) {
                Ok(v) => v,
                Err(err) => { let _ = gpu.sync(); self.sync_dirty(gpu, &dirty)?; return Err(err) }
            };
            if !put {
                out_why = "host memory full";
                break;
            }
            let mut moved = None;
            if victim != last {
                let (tl, te) = self.pools[p].owner[last];
                if let Err(err) = gpu.dtod(&self.pools[p].buf, last * stride, &self.pools[p].buf, victim * stride, stride) {
                    if let Some(ev) = self.evict.as_mut() {
                        if let Some((o, b)) = ev.at.remove(&(il, e)) { ev.give(o, b); }
                    }
                    let _ = gpu.sync();
                    self.sync_dirty(gpu, &dirty)?;
                    return Err(err);
                }
                self.pools[p].owner[victim] = (tl, te);
                self.layers[tl].as_mut().unwrap().table[te] = victim as i32;
                moved = Some(tl);
            }
            self.layers[il].as_mut().unwrap().table[e] = -1;
            self.pools[p].owner.pop();
            let base = self.pools[p].buf.addr();
            let view = Buf::new(base, last * stride, self.pools[p].buf.clone());
            self.pools[p].buf = view;
            dirty[il] = true;
            if let Some(tl) = moved { dirty[tl] = true; }
            changed = true;
            out += 1;
            out_bytes += stride as u64;
            out_why = "the slab is covered";
        }
        gpu.sync()?;
        let out_time = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let min_stride = self.pools.iter().map(|p| p.slot_bytes).min().unwrap_or(1);
        let mut guard: usize = ((limit.saturating_sub(self.pools_end().max(base))) as usize / min_stride.max(1)) + 1;
        let back_why;
        loop {
            if guard == 0 { back_why = "guard"; break }
            guard -= 1;
            let end = self.pools_end();
            let Some(p) = self.pools.iter().rposition(|q| q.buf.addr() + q.buf.len() as u64 == end) else { back_why = "no pool at the end"; break };
            let stride = self.pools[p].slot_bytes;
            let bound = self.pools.get(p + 1).map_or(limit, |q| q.buf.addr().min(limit));
            if end + stride as u64 > bound { back_why = "the pool strip is full"; break }
            let restored = match self.restore_slot(gpu, p, end, stride) {
                Ok(v) => v,
                Err(e) => { let _ = gpu.sync(); self.sync_dirty(gpu, &dirty)?; return Err(e) }
            };
            let Some(il) = restored else { back_why = "no host copy for that pool"; break };
            dirty[il] = true;
            back += 1;
            back_bytes += stride as u64;
            changed = true;
        }
        gpu.sync()?;
        let back_time = t.elapsed().as_secs_f64();
        for il in 0..dirty.len() {
            if dirty[il] { self.sync_table(gpu, il)?; }
        }
        let left = self.evict.as_ref().map_or((0, 0), |e| (e.live() >> 20, e.cap >> 20));
        if out + back > 0 {
            crate::say!("expert slots for the prefill buffer: {out} out ({out_why}) at {:.1} GB/s, {back} back ({back_why}) at {:.1} GB/s; {} of {} MB of host copies in use; pools end {} MB {} the slab",
                rate(out_bytes, out_time), rate(back_bytes, back_time),
                left.0, left.1, self.pools_end().abs_diff(limit) >> 20, if self.pools_end() > limit { "above" } else { "below" });
        }
        Ok((self.pools_end(), changed))
    }

    fn coldest_slot(&self, p: usize) -> Option<usize> {
        let n = self.n_expert;
        let score = |s: usize| { let (il, e) = self.pools[p].owner[s]; self.counts[il * n + e] + 0.01 * self.long[il * n + e] };
        // O-BET-A2-003: never evict a permanent slot; the caller's `unwrap_or(last)` keeps `fit_below` functional
        // in the degenerate all-perm pool.
        (0..self.pools[p].owner.len())
            .filter(|&s| { let (il, e) = self.pools[p].owner[s]; !self.perm[il * n + e] })
            .min_by(|&a, &b| score(a).total_cmp(&score(b)))
    }

    fn evict_put(&mut self, gpu: &dyn Backend, p: usize, il: usize, e: usize, slot: usize) -> anyhow::Result<bool> {
        let Some(ev) = self.evict.as_mut() else { return Ok(false) };
        let stride = self.pools[p].slot_bytes;
        let Some(off) = ev.room(stride) else { return Ok(false) };
        if let Err(e) = gpu.dtoh_async(&self.pools[p].buf, slot * stride, &mut ev.buf[off..off + stride]) {
            ev.give(off, stride);
            return Err(e);
        }
        if let Some((o, b)) = ev.at.insert((il, e), (off, stride)) { ev.give(o, b); }
        Ok(true)
    }

    fn restore_slot(&mut self, gpu: &dyn Backend, p: usize, end: u64, stride: usize) -> anyhow::Result<Option<usize>> {
        let Some(ev) = self.evict.as_mut() else { return Ok(None) };
        let n = self.n_expert;
        let hot = |il: usize, e: usize| self.counts[il * n + e] + 0.01 * self.long[il * n + e];
        let Some((il, e)) = ev.at.keys().copied()
            .filter(|&(il, e)| self.layers[il].as_ref().is_some_and(|l| l.pool == p && l.table[e] < 0))
            .max_by(|&a, &b| hot(a.0, a.1).total_cmp(&hot(b.0, b.1))) else { return Ok(None) };
        let Some(&(off, len)) = ev.at.get(&(il, e)) else { return Ok(None) };
        let at = (end - self.pools[p].buf.addr()) as usize;
        let view = Buf::new(self.pools[p].buf.addr(), at + stride, self.pools[p].buf.clone());
        gpu.htod(&ev.buf[off..off + len], &view, at)?;
        ev.at.remove(&(il, e));
        ev.give(off, len);
        self.layers[il].as_mut().unwrap().table[e] = (at / stride) as i32;
        self.pools[p].owner.push((il, e));
        self.pools[p].buf = view;
        Ok(Some(il))
    }

    pub fn uncap(&mut self) {
        self.full = (self.specs.iter().map(|&(b, k)| b * k).sum(), self.specs.iter().map(|&(_, k)| k).sum());
    }

    /// Bounded pace rate for placements. Root-cause fix (2026-12-25): 512 MiB/s
    /// of actually-copied bytes put a ~6 s floor under every post-prefill settle
    /// (~600 swaps ≈ 3 GiB) and throttled decode adapt rounds the same way —
    /// TTFT and hit-rate both paid for a rate chosen when the WS governor could
    /// not yet hold its quota (Pass 65 locked accounting + hard trim + watchdog
    /// floor now bound the burst instead). Default is 768 MiB/s bounded
    /// (`STRATA_PACE_MIBPS` overrides; 0 = unpaced), burst up to 512 MiB scaled by
    /// available RAM in `pace_wait`. Latched-mode
    /// lookup keeps this cheap per call.
    fn pace_rate_bounded(&self) -> f64 {
        static PACE_MIBPS: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
        if crate::memory::bounded_mode(crate::weights::total_mapped_bytes() + crate::klsb::packed_tier_bytes()) {
            let mibps = PACE_MIBPS.get_or_init(|| {
                std::env::var("STRATA_PACE_MIBPS").ok().and_then(|v| v.trim().parse::<f64>().ok()).filter(|v| *v >= 0.0).unwrap_or(768.0)
            });
            if *mibps > 0.0 { *mibps * 1024.0 * 1024.0 } else { f64::INFINITY }
        } else {
            f64::INFINITY
        }
    }

    /// Settle dtod: when the expert this placement installs is still live in
    /// prefill staging (`peek_staged`), copy staging -> pool slot
    /// device-to-device instead of re-placing from host (identical bytes: the
    /// staged Q4 runs and idx spans are byte-identical to the host place, and
    /// the rec span copied is the staged per-layer rec cap, of which only the
    /// idx-defined rec range is ever read — the pool cap is >= it by pool
    /// construction). Any miss (no entry, geometry/decoded mismatch, out of
    /// range, dtod error) returns Ok(false) and the caller falls through to
    /// the host `place_in` unchanged. Settle-only (`dtod_settle`, set by
    /// `settle` around its swap); `STRATA_SETTLE_DTOD=0` disables.
    fn try_place_dtod(&mut self, gpu: &dyn Backend, il: usize, e: usize, slot: usize, sync: bool) -> anyhow::Result<bool> {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(st) = peek_staged(il, e) else {
            self.dtod_misses += 1;
            DTOD_MISSES.fetch_add(1, Relaxed);
            return Ok(false);
        };
        // A layer this cache does not hold belongs to another split part:
        // leave its entry alone and count a miss (host place follows).
        let Some(lx) = self.layers.get(il).and_then(|l| l.as_ref()) else {
            self.dtod_misses += 1;
            DTOD_MISSES.fetch_add(1, Relaxed);
            return Ok(false);
        };
        let pool = lx.pool;
        let stride = self.pools[pool].slot_bytes;
        let base = slot.saturating_mul(stride);
        let mut ok = base.checked_add(stride).is_some_and(|end| end <= self.pools[pool].buf.len());
        let mut ranges: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(9); // (src_off, dst_off, len, _)
        if ok {
            for mi in 0..3 {
                let (sm, dm) = (st.mats[mi], lx.mats[mi]);
                ok &= !sm.decoded_bf16() && !dm.decoded_bf16()
                    && sm.bytes == dm.bytes && sm.off == dm.off
                    && sm.side_idx_off == dm.side_idx_off && sm.side_rec_off == dm.side_rec_off
                    && sm.side_idx_bytes == dm.side_idx_bytes && sm.side_rec_cap == dm.side_rec_cap
                    && st.len_w[mi] == dm.bytes;
                if dm.bytes > 0 {
                    ok &= st.w[mi].checked_add(st.len_w[mi]).is_some_and(|x| x <= st.src.len())
                        && base.checked_add(dm.off).and_then(|d| d.checked_add(dm.bytes)).is_some_and(|x| x <= self.pools[pool].buf.len());
                    ranges.push((st.w[mi], base.saturating_add(dm.off), dm.bytes, 0));
                }
                if dm.has_klsb_side() {
                    // Idx/rec geometry must match the pool layout exactly; the
                    // staged rec cap must fit the pool rec cap.
                    ok &= st.len_idx[mi] == dm.side_idx_bytes && st.len_rec[mi] <= dm.side_rec_cap;
                    if dm.side_idx_bytes > 0 {
                        ok &= st.idx[mi].checked_add(st.len_idx[mi]).is_some_and(|x| x <= st.src.len())
                            && base.checked_add(dm.side_idx_off).and_then(|d| d.checked_add(dm.side_idx_bytes)).is_some_and(|x| x <= self.pools[pool].buf.len());
                        ranges.push((st.idx[mi], base.saturating_add(dm.side_idx_off), dm.side_idx_bytes, 0));
                    }
                    if st.len_rec[mi] > 0 {
                        ok &= st.rec[mi].checked_add(st.len_rec[mi]).is_some_and(|x| x <= st.src.len())
                            && base.checked_add(dm.side_rec_off).and_then(|d| d.checked_add(st.len_rec[mi])).is_some_and(|x| x <= self.pools[pool].buf.len());
                        ranges.push((st.rec[mi], base.saturating_add(dm.side_rec_off), st.len_rec[mi], 0));
                    }
                }
            }
        }
        if !ok {
            drop_staged(st.slot_key);
            self.dtod_misses += 1;
            DTOD_MISSES.fetch_add(1, Relaxed);
            return Ok(false);
        }
        // Staging uploads queue beside prefill compute; make sure any queued
        // side-stream work has landed before the dtod reads the staging bytes.
        if self.dma.join(gpu).is_err() {
            drop_staged(st.slot_key);
            self.dtod_misses += 1;
            DTOD_MISSES.fetch_add(1, Relaxed);
            return Ok(false);
        }
        let mut copied = 0u64;
        let dst = &self.pools[pool].buf;
        for (so, doff, len, _) in &ranges {
            if gpu.dtod(&st.src, *so, dst, *doff, *len).is_err() {
                // Partial copies are harmless: the host place below rewrites
                // every valid range of the slot.
                drop_staged(st.slot_key);
                self.dtod_misses += 1;
                DTOD_MISSES.fetch_add(1, Relaxed);
                return Ok(false);
            }
            copied += *len as u64;
        }
        drop_staged(st.slot_key);
        self.layers[il].as_mut().unwrap().table[e] = slot as i32;
        self.dtod_hits += 1;
        self.dtod_bytes += copied;
        DTOD_HITS.fetch_add(1, Relaxed);
        DTOD_BYTES.fetch_add(copied, Relaxed);
        if sync { self.sync_table(gpu, il)?; }
        Ok(true)
    }

    /// Copy expert `e` of layer `il` into `slot` of its pool and point the table at it.
    /// Wave 2 refined: EVERY placement (fill, settle, adapt, prefill/step
    /// staging) is charged to the shared pace bucket here — the choke point.
    /// The RAM evict-hit path copies host RAM (no disk fault) and stays
    /// uncharged. Validation-pass fault reads inside `place_in` are not
    /// byte-charged (they re-read cache-warm pages in steady state); the
    /// copied-bytes charge bounds the dominant stream. Settle placements first
    /// try the staging->pool dtod (`try_place_dtod`, uncharged: device copy,
    /// no host fault stream), falling back to the host place on any miss.
    fn place(&mut self, m: &Model, gpu: &dyn Backend, il: usize, e: usize, slot: usize, sync: bool, pages: Pages) -> anyhow::Result<()> {
        debug_assert!(!self.mapped, "a mapped cache reads every expert in place");
        if let Some(ev) = self.evict.as_mut() {
            if let Some(&(off, len)) = ev.at.get(&(il, e)) {
                let p = self.layers[il].as_ref().unwrap().pool;
                let stride = self.pools[p].slot_bytes;
                self.dma.copy(gpu, &ev.buf[off..off + len], &self.pools[p].buf, slot * stride)?;
                self.layers[il].as_mut().unwrap().table[e] = slot as i32;
                ev.at.remove(&(il, e));
                ev.give(off, len);
                if sync { self.sync_table(gpu, il)?; }
                return Ok(());
            }
        }
        if self.dtod_settle && *SETTLE_DTOD_ON {
            if self.try_place_dtod(gpu, il, e, slot, sync)? { return Ok(()); }
        }
        let n = self.n_expert;
        self.dma.pace_wait(self.pace_rate_bounded());
        let copied0 = self.dma.copied;
        place_in(&mut self.layers, &mut self.pools, n, m, gpu, il, e, slot, pages, &mut self.dma)?;
        let placed = self.dma.copied - copied0;
        self.dma.pace_charge(placed);
        if sync { self.sync_table(gpu, il)?; }
        Ok(())
    }

    fn sync_table(&mut self, gpu: &dyn Backend, il: usize) -> anyhow::Result<()> {
        // Single choke point: no table may point at a slot whose staged fill has not landed yet.
        self.dma.join(gpu)?;
        sync_table_at(&self.layers, gpu, il)
    }

    fn sync_dirty(&mut self, gpu: &dyn Backend, dirty: &[bool]) -> anyhow::Result<()> {
        for il in 0..dirty.len() {
            if dirty[il] { self.sync_table(gpu, il)?; }
        }
        Ok(())
    }

    // A part of a --device split holds layers up to the end of its range only; later layers have no experts here.
    pub fn layer(&self, il: usize) -> Option<&LayerExperts> { self.layers.get(il)?.as_ref() }
    /// (address of slot 0, bytes from one slot to the next) of the gate, up and down matrices of a layer. In a pool
    /// the three share the slot stride. Mapped, each is its tensor in the model file with that tensor's own stride.
    pub fn mat_addrs(&self, lx: &LayerExperts) -> [(u64, usize); 3] {
        match lx.host {
            Some(h) => [0, 1, 2].map(|i| (h[i], lx.mats[i].bytes)),
            None => { let p = &self.pools[lx.pool]; lx.mats.map(|m| (p.buf.addr() + (if m.decoded_bf16() { m.bf16_off } else { m.off }) as u64, p.slot_bytes)) }
        }
    }
    /// (record slot-0 address, index slot-0 address, slot stride) of each matrix's KLSB sidecar in the pool.
    /// Zeros where the matrix has no sidecar (or in mapped/decoded-BF16 slots).
    pub fn side_addrs(&self, lx: &LayerExperts) -> [(u64, u64, usize); 3] {
        if lx.host.is_some() { return [(0, 0, 0); 3]; }
        let p = &self.pools[lx.pool];
        lx.mats.map(|m| if m.has_klsb_side() && !m.decoded_bf16() {
            (p.buf.addr() + m.side_rec_off as u64, p.buf.addr() + m.side_idx_off as u64, p.slot_bytes)
        } else { (0, 0, 0) })
    }
    pub fn mapped(&self) -> bool { self.mapped }
    /// Bytes the mapped experts hold in the model file: every expert's three tensors, in place. 0 with pools.
    pub fn mapped_bytes(&self) -> usize {
        if self.mapped { self.layers.iter().flatten().map(|l| l.mats.iter().map(|m| m.bytes).sum::<usize>()).sum::<usize>() * self.n_expert } else { 0 }
    }
    /// Cache slot of expert `e` in layer `il`, or -1.
    pub fn slot(&self, il: usize, e: usize) -> i32 { self.layers[il].as_ref().map_or(-1, |l| l.table[e]) }
    pub fn resident(&self, il: usize, e: usize) -> bool { self.layers[il].as_ref().is_some_and(|l| l.table[e] >= 0) }
    pub fn resident_count(&self) -> usize {
        if self.mapped { self.total_experts() } else { self.pools.iter().map(|p| p.owner.len()).sum() }
    }
    pub fn slot_bytes_total(&self) -> usize { self.pools.iter().map(|p| p.buf.len()).sum() }
    pub fn total_experts(&self) -> usize { self.layers.iter().flatten().count() * self.n_expert }

    /// Every expert of every layer of this cache is in VRAM: no routing can miss, so the CPU worker, the mailbox and
    /// `adapt` can all be skipped (the fast path of issue #34 R2).
    pub fn fully_resident(&self) -> bool { self.total_experts() > 0 && self.resident_count() == self.total_experts() }

    /// Layers this cache holds (the model's, up to the MTP layer with a draft head).
    pub fn layers_len(&self) -> usize { self.layers.len() }

    /// Bytes the active experts of layer `il` read per token (`k` slots of the layer's pool): the layer's working
    /// set, logged at load and against `L2` in the prefetch decision.
    pub fn active_set_bytes(&self, il: usize, k: usize) -> usize {
        self.layers.get(il).and_then(|l| l.as_ref()).map_or(0, |l| k * if self.mapped { l.mats.iter().map(|m| m.bytes).sum() } else { self.pools[l.pool].slot_bytes })
    }

    /// Bytes one token reads from its routed experts: `active_set_bytes` over the layers of this cache.
    pub fn token_bytes(&self, k: usize) -> usize { (0..self.layers.len()).map(|il| self.active_set_bytes(il, k)).sum() }

    /// (expert table, slot base, slot stride, slot bytes) of layer `il`, for the prefetch kernel.
    pub fn prefetch_geom(&self, il: usize) -> Option<(u64, u64, usize, usize)> {
        let lx = self.layer(il).filter(|_| !self.mapped)?;
        let p = &self.pools[lx.pool];
        Some((lx.table_dev.addr(), p.buf.addr(), p.slot_bytes, p.slot_bytes))
    }

    pub fn record(&mut self, il: usize, ids: &[i32]) {
        self.recorded = true;
        self.recorded_picks += ids.len() as u64;
        for &e in ids {
            let i = il * self.n_expert + e as usize;
            self.counts[i] += 1.0;
            self.long[i] += 1.0;
            // O-BET-A2-002: CRF use-count and last-use tick (the frequency class and age source for victims).
            self.crf[i] += 1.0;
            self.last_use[i] = self.tick;
        }
    }

    /// O-BET-A2-002: advance the token clock and decay every CRF by the 128-token half-life. Called once per
    /// forward from `after_experts`, before the `record` loop, so a just-routed expert has `last_use == tick`
    /// (effective age 0) and the decay applies to the previous token's counts.
    pub fn note_token(&mut self, nt: usize) {
        if !self.crf_on { self.tick = self.tick.saturating_add(nt as u32); return; }
        self.tick = self.tick.saturating_add(nt as u32);
        // 0.5^(nt/128): the Betelgeuse CRF half-life, applied once per forward.
        let f = (0.5f32).powf(nt as f32 / 128.0);
        for c in &mut self.crf { *c *= f; }
    }

    /// Routing of a prefill chunk, for `settle`.
    pub fn record_prompt(&mut self, il: usize, ids: &[i32]) {
        self.recorded_picks += ids.len() as u64;
        for &e in ids { self.prompt[il * self.n_expert + e as usize] += 1.0; }
    }

    /// Whether any prompt routing is waiting for a settle (wave 3 gate:
    /// post-prefill settle runs iff pending — chunked prefills already settled
    /// and cleared the accumulator, step prefills have not).
    pub fn prompt_pending(&self) -> bool {
        self.prompt.iter().any(|&x| x > 0.0)
    }

    /// After a prefill: the prompt's routing joins `counts`, scaled back to steady-state size, and the placement
    /// follows. A long prompt still decides the placement the reply starts with.
    ///
    /// `keep_decode` (serve): the prompt blends in gently (25% of steady state) and swaps at most 10% of each pool's
    /// slots, then `counts` go back to what decode had learned, so a turn's tool output neither flushes the last
    /// reply's hot set nor erases its counts (#139). `STRATA_PREFILL_PROTECT=1` turns the gentle blend on elsewhere,
    /// `=0` off, `strict` swaps nothing. Not the default outside serve: on Qwen3.6-35B-A3B (8k prompt, 128-token
    /// reply, cold start) it lowered the reply's expert hit rate from 83% to 76%.
    pub fn settle(&mut self, m: &Model, gpu: &dyn Backend, keep_decode: bool) -> anyhow::Result<()> {
        if self.mapped { self.prompt.fill(0.0); return Ok(()); }
        // O-BET-A2-004: prompt boundary re-probes the elastic dynamic-bank target (policy surface + log only).
        self.dyn_policy(gpu);
        // O-BET-A2-002 / basalt O-005 seed-protect (DEFAULT OFF, `STRATA_SEED_PROTECT=1` opts in): experts routed
        // >=2x during the prompt are "seeded"; when on they halve their CRF effective age in victim choice. Betelgeuse
        // measured this negative (hits 2910->2718), so it is opt-in. Placement-only.
        if self.seed_protect {
            for i in 0..self.prompt.len() { self.seeded[i] = self.prompt[i] >= 2.0; }
        }
        let mode = std::env::var("STRATA_PREFILL_PROTECT").unwrap_or_default();
        if self.profile.is_some() && !mode.eq_ignore_ascii_case("strict") {
            let protect = if mode.is_empty() { keep_decode } else { mode != "0" };
            // keep_decode restores what settle blended (counts AND the CRF, which `blend_prompt` folds the
            // prompt into): a serve turn's tool output must not erase the decode-learned state of either.
            let kept = keep_decode.then(|| (self.counts.clone(), self.crf.clone()));
            self.blend_prompt(protect);
            let max_swaps = if protect {
                let min_pool = self.pools.iter().map(|p| p.owner.len()).filter(|&l| l > 0).min().unwrap_or(0);
                (min_pool / 10).max(1)
            } else {
                usize::MAX
            };
            // Pass 65: settle is EXEMPT from the bounded byte budget (Pass 63 capped
            // it at 128 MiB = 24 swaps into pool 0 only, so the prompt's hot set was
            // never placed — hit rate stayed at the load-profile 40% instead of the
            // prompt-adapted ~83%). The protect cap above already bounds serve;
            // non-protect settle places up to resident-count swaps per pool, as
            // pre-Pass-63: one-shot placement, not a recurring fault rate.
            // Settle dtod: placements in this swap first try staging->pool
            // device-to-device (prefill already uploaded these experts for the
            // chunk GEMMs); host re-place on any miss. Flag resets on error too.
            self.dtod_settle = true;
            let swapped = self.swap(m, gpu, max_swaps, u64::MAX, false);
            self.dtod_settle = false;
            swapped?;
            if let Some((k, kc)) = kept { self.counts = k; self.crf = kc; }
        }
        self.prompt.fill(0.0);
        Ok(())
    }

    /// `settle`'s blend: per layer, fold the prompt's routing into `counts` and scale the layer back
    /// to steady-state size. Protect mode caps the prompt at 25% of steady state. Non-protect mode
    /// (wave 3) NORMALIZES the prompt distribution to steady state with a 10% load-profile prior,
    /// instead of adding raw counts (a 28-token prompt otherwise blends 15:85 against the profile
    /// and cannot move placement; long prompts were already prompt-dominated, so this generalizes
    /// the mechanism the cited 83% relied on).
    fn blend_prompt(&mut self, protect: bool) {
        blend_prompt_into(&mut self.counts, &mut self.crf, &self.prompt, self.steady, protect, self.layers.len(), self.n_expert);
    }

    pub fn cold_experts(&self, il: usize) -> Vec<usize> {
        let Some(lx) = self.layer(il) else { return Vec::new(); };
        let base = il * self.n_expert;
        let score = |e: usize| self.counts[base + e] + 0.01 * self.long[base + e];
        let mut ids: Vec<_> = (0..self.n_expert).filter(|&e| lx.table[e] < 0).collect();
        ids.sort_unstable_by(|&a, &b| score(b).total_cmp(&score(a)).then(a.cmp(&b)));
        ids
    }

    /// Top `top_k` hottest non-resident experts of `next_il` (by short-term `counts`, falling back to `long`),
    /// returned as `(ptr, len)` mmap byte ranges for asynchronous NVMe read-ahead (`Prefetch::send`) while layer
    /// `il` computes on the GPU.
    pub fn cold_ranges_for_next(&self, m: &Model, next_il: usize, top_k: usize) -> Vec<(usize, usize)> {
        let Some(lx) = self.layers.get(next_il).and_then(|l| l.as_ref()) else { return Vec::new() };
        let n = self.n_expert;
        let base = next_il * n;
        let mut cands: Vec<usize> = (0..n).filter(|&e| lx.table[e] < 0).collect();
        if cands.is_empty() { return Vec::new(); }
        let score = |e: usize| self.counts[base + e] + 0.01 * self.long[base + e];
        smallest(&mut cands, top_k, |&a, &b| score(b).total_cmp(&score(a)));
        let mut rs = Vec::with_capacity(cands.len() * 3);
        for (name, mat) in MATS.iter().zip(&lx.mats) {
            let Ok(w) = m.w.layer(next_il, name) else { continue };
            for &e in &cands {
                rs.push((w.data.as_ptr() as usize + e * mat.bytes, mat.bytes));
            }
        }
        rs
    }

    /// Decay counts, then per pool swap up to `max_swaps` cold residents for clearly hotter missed experts.
    pub fn adapt(&mut self, m: &Model, gpu: &dyn Backend, max_swaps: usize, pos: u64) -> anyhow::Result<()> {
        if self.mapped { return Ok(()); }
        if std::env::var_os("STRATA_FREEZE_ADAPT").is_some() { return Ok(()); }
        if self.profile.is_none() { return Ok(()); }
        for c in &mut self.counts { *c *= KEEP; }
        for c in &mut self.long { *c *= LONG_KEEP; }
        // Bounded mode (Pass 63, retuned Pass 65): cap staged bytes per adapt —
        // each place() faults a whole slot across GGUF+sidecar (validation pass
        // included), and 64 swaps/pool every few tokens is a multi-hundred-MB
        // read burst. 192 MiB per adapt at the default 8-token cadence bounds
        // sustained fault traffic to ~4.5 swaps/token while the pool cursor
        // rotation in `swap` guarantees every pool is served within a few
        // adapts. Settle passes u64::MAX (one-shot placement, exempt).
        let byte_budget = self.adapt_byte_budget();
        self.swap(m, gpu, max_swaps, byte_budget, pos < 64)
    }

    /// The bounded-mode staged-byte cap per adapt (192 MiB bounded, unbounded otherwise; settle passes MAX).
    fn adapt_byte_budget(&self) -> u64 {
        if crate::memory::bounded_mode(crate::weights::total_mapped_bytes() + crate::klsb::packed_tier_bytes()) {
            192 << 20
        } else {
            u64::MAX
        }
    }

    fn swap(&mut self, m: &Model, gpu: &dyn Backend, max_swaps: usize, byte_budget: u64, ease: bool) -> anyhow::Result<()> {
        // Any synchronous placement invalidates a background-staged plan snapshot (see `publish_staged`).
        self.placement_gen = self.placement_gen.wrapping_add(1);
        let n = self.n_expert;
        let (ratio, bias) = swap_thresholds(ease);
        let mut spent: u64 = 0;
        let mut swapped: Vec<Vec<i32>> = vec![Vec::new(); self.layers.len()];
        // Staged fills below wait these main-queue events on the side stream: they cannot overwrite pool
        // slots the in-flight step is still reading, and they DMA beside the step's remaining layers.
        self.dma.mark(gpu)?;
        // Pass 65: rotate pool service from the cursor — the Pass 63 global
        // budget with a fixed 0..n loop starved every pool after the first
        // whenever its hot candidates won (always, at cold start).
        let npools = self.pools.len();
        let start = if npools > 0 { self.pool_cursor % npools } else { 0 };
        let mut exhausted = false;
        for pi in 0..npools {
            let p = (start + pi) % npools;
            let heat = |i: usize, me: &Self| me.counts[i] + 0.01 * me.long[i];
            let mut hot: Vec<usize> = (0..self.counts.len())
                .filter(|&i| self.layers[i / n].as_ref().is_some_and(|l| l.pool == p && l.table[i % n] < 0)).collect();
            smallest(&mut hot, max_swaps, |&a, &b| heat(b, self).total_cmp(&heat(a, self)));
            let heat_slot = |s: usize, me: &Self| { let (il, e) = me.pools[p].owner[s]; me.counts[il * n + e] + 0.01 * me.long[il * n + e] };
            // O-BET-A2-003: a permanent slot is never a victim. O-BET-A2-002 CRF-LRU: with the policy on, victims
            // are the max effective-age / 2^class (oldest among the least-frequent, the Betelgeuse rule); seed-protect
            // (default off) halves a seeded expert's age. Promotions-in (`hot`) keep the heat ranking and the
            // `swap_wins` gate + easing are untouched, so settle/easing gains do not regress — CRF only governs
            // victims-out. `STRATA_CRF_LRU=0` falls back to the prior heat-coldest victim.
            let mut cold: Vec<usize> = (0..self.pools[p].owner.len())
                .filter(|&s| { let (il, e) = self.pools[p].owner[s]; !self.perm[il * n + e] })
                .collect();
            if self.crf_on {
                let crf_score = |s: usize, me: &Self| -> f32 {
                    let (il, e) = me.pools[p].owner[s];
                    let i = il * n + e;
                    let class = if me.crf[i] > 1.0 { (me.crf[i].log2() as usize).min(7) } else { 0 };
                    let mut age = me.tick.saturating_sub(me.last_use[i]) as f32;
                    if me.seed_protect && me.seeded[i] { age /= 2.0; }
                    age / (1u32 << class) as f32
                };
                // Within one CRF class the score ties; break ties by the same blended heat the `swap_wins`
                // gate uses (coldest first) instead of the arbitrary slot order — the class quantisation
                // (8 buckets) would otherwise discard the baseline victim ordering's resolution (measured:
                // 14 extra misses vs the heat path on the acceptance A/B before this tie-break).
                smallest(&mut cold, max_swaps, |&a, &b| crf_score(b, self).total_cmp(&crf_score(a, self))
                    .then(heat_slot(a, self).total_cmp(&heat_slot(b, self))));
            } else {
                smallest(&mut cold, max_swaps, |&a, &b| heat_slot(a, self).total_cmp(&heat_slot(b, self)));
            }
            let mut touched = Vec::new();
            let slot_cost = self.pools[p].slot_bytes as u64;
            for (&h, &slot) in hot.iter().zip(&cold).take(max_swaps) {
                // Wave 2: evaluate swap_wins BEFORE the budget — a losing
                // candidate is not a budget event and must not stick the pool
                // cursor on this pool.
                // O-BET-A2-002: under CRF victim order a gate loss is NOT terminal — CRF ranks victims by
                // age/class, so a stale-but-currently-hot resident can sit ahead of evictable ones; `break`
                // there stalled the churn (measured on the acceptance A/B: 506 vs the heat path's 612 swaps,
                // -0.3 hit pts). Skip to the next pair instead. The heat path (STRATA_CRF_LRU=0) keeps the
                // original `break`, byte-for-byte baseline-identical.
                if !swap_wins(heat(h, self), heat_slot(slot, self), ratio, bias) {
                    if self.crf_on { continue; }
                    break;
                }
                if spent.saturating_add(slot_cost) > byte_budget { exhausted = true; break; }
                spent += slot_cost;
                let (oil, oe) = self.pools[p].owner[slot];
                self.layers[oil].as_mut().unwrap().table[oe] = -1;
                self.pools[p].owner[slot] = (h / n, h % n);
                // place() charges the shared pace bucket (wave 2 choke point):
                // settle/adapt placements stream at the bounded rate.
                self.place(m, gpu, h / n, h % n, slot, false, Pages::Cold)?;
                touched.extend([oil, h / n]);
                swapped[h / n].push((h % n) as i32);
                self.swaps += 1;
                if self.crf_on { self.crf_swaps += 1; }
            }
            touched.sort();
            touched.dedup();
            for &il in &touched {
                self.sync_table(gpu, il)?;
            }
            // Slot prefetch for the swapped-in experts (performance only): once the tables are synced, hint their
            // lines into L2 so the first token that routes them reads from cache instead of cold slots.
            if let Some(buf) = &self.prefetch_ids {
                for &il in &touched {
                    let ids = &mut swapped[il];
                    if ids.is_empty() || ids.len() * 4 > buf.len() { continue; }
                    if let Some((table, base, stride, bytes)) = self.prefetch_geom(il) {
                        gpu.put(ids, buf, 0)?;
                        gpu.moe_prefetch(buf.addr(), ids.len(), table, base, stride, bytes)?;
                    }
                    ids.clear();
                }
            }
            if exhausted { self.pool_cursor = p + 1; break; }
        }
        if !exhausted && npools > 0 { self.pool_cursor = (start + 1) % npools; }
        Ok(())
    }

    // ---- Background adapt/settle staging (decode audit items 1-2) ----

    /// Snapshot the placement inputs for the staging thread. Cheap against the decode token: ~200 KiB of
    /// counts/tables cloned, no faults, no copies, no sleeps on the decode thread.
    fn adapt_snapshot(&self, prompt: bool) -> AdaptSnapshot {
        AdaptSnapshot {
            counts: self.counts.clone(),
            long: self.long.clone(),
            crf: self.crf.clone(),
            last_use: self.last_use.clone(),
            tick: self.tick,
            perm: self.perm.clone(),
            seeded: self.seeded.clone(),
            seed_protect: self.seed_protect,
            crf_on: self.crf_on,
            steady: self.steady,
            prompt: if prompt { self.prompt.clone() } else { Vec::new() },
            pool_cursor: self.pool_cursor,
            n_expert: self.n_expert,
            tables: self.layers.iter().map(|l| l.as_ref().map(|x| x.table.clone())).collect(),
            layer_pool: self.layers.iter().map(|l| l.as_ref().map(|x| x.pool)).collect(),
            pools: self.pools.iter().map(|p| AdaptPoolSnap { slot_bytes: p.slot_bytes, owner: p.owner.clone() }).collect(),
        }
    }

    fn adapt_job(&self, kind: AdaptKind, pos: u64, max_swaps: usize, byte_budget: u64, ease: bool) -> AdaptJob {
        AdaptJob {
            kind,
            snap: self.adapt_snapshot(matches!(kind, AdaptKind::Settle { .. })),
            mats: self.layers.iter().map(|l| l.as_ref().map(|x| x.mats)).collect(),
            pool_bufs: self.pools.iter().map(|p| p.buf.clone()).collect(),
            pos,
            generation: self.placement_gen,
            max_swaps,
            byte_budget,
            ease,
            pace_rate: self.pace_rate_bounded(),
        }
    }

    /// Start the staging thread on first use. False when it cannot run (backend without `share`, spawn
    /// failure, or a previous build failure): the caller then runs the synchronous path it would have run.
    fn ensure_adapt_bg(&mut self, m: &Model, gpu: &dyn Backend) -> bool {
        if self.adapt_tx.is_some() { return true; }
        if self.adapt_bg_off { return false; }
        let (tx, rx) = std::sync::mpsc::channel::<AdaptJob>();
        let shared = Arc::new(AdaptShared { inner: Mutex::new(AdaptInner::empty()), cv: Condvar::new() });
        let bg_gpu = match gpu.share() {
            Ok(b) => b,
            Err(e) => {
                self.adapt_bg_off = true;
                self.adapt_sync_fallbacks += 1;
                crate::say!("async adapt staging: backend share failed ({e:#}); adapt stays synchronous [STRATA_ADAPT_ASYNC]");
                return false;
            }
        };
        let mp = m as *const Model as usize;
        let sh = shared.clone();
        match std::thread::Builder::new().name("strata-adapt-stage".into()).spawn(move || adapt_bg_loop(mp, bg_gpu, rx, sh)) {
            Ok(h) => {
                self.adapt_tx = Some(tx);
                self.adapt_shared = Some(shared);
                self.adapt_thread = Some(h);
                true
            }
            Err(e) => {
                self.adapt_bg_off = true;
                self.adapt_sync_fallbacks += 1;
                crate::say!("async adapt staging: thread spawn failed ({e}); adapt stays synchronous");
                false
            }
        }
    }

    fn disable_adapt_bg(&mut self, err: &str) {
        crate::say!("async adapt staging disabled ({err}); adapt falls back to synchronous [STRATA_ADAPT_ASYNC=0 restores it directly]");
        self.adapt_bg_off = true;
        self.adapt_inflight = false;
        self.adapt_sync_fallbacks += 1;
        self.adapt_tx = None;
        if let Some(sh) = &self.adapt_shared {
            let mut g = adapt_shared_lock(sh);
            g.stop = true;
            g.cancel = true;
            g.go = false;
            drop(g);
            sh.cv.notify_all();
        }
    }

    fn send_adapt_job(&mut self, job: AdaptJob) -> bool {
        let Some(tx) = &self.adapt_tx else { return false };
        match tx.send(job) {
            Ok(()) => {
                self.adapt_inflight = true;
                self.adapt_bg_jobs += 1;
                true
            }
            Err(_) => false,
        }
    }

    /// `adapt` without the decode-thread stall (decode audit item 1): decay on the decode thread (a 10k-float
    /// multiply, exactly as `adapt`), then snapshot+dispatch; the plan computation, slot-image assembly,
    /// pread faults and pace sleeps all run on the staging thread, and `publish_staged` lands the placement
    /// at the next token boundary. `STRATA_ADAPT_ASYNC=0` (or no staging thread) runs `adapt` synchronously.
    pub fn adapt_async(&mut self, m: &Model, gpu: &dyn Backend, max_swaps: usize, pos: u64) -> anyhow::Result<()> {
        if self.mapped || self.profile.is_none() || std::env::var_os("STRATA_FREEZE_ADAPT").is_some() { return Ok(()); }
        if !adapt_async_on() { return self.adapt(m, gpu, max_swaps, pos); }
        for c in &mut self.counts { *c *= KEEP; }
        for c in &mut self.long { *c *= LONG_KEEP; }
        if self.adapt_inflight {
            self.adapt_bg_skipped += 1;
            return Ok(());
        }
        if !self.ensure_adapt_bg(m, gpu) {
            return self.swap(m, gpu, max_swaps, self.adapt_byte_budget(), pos < 64);
        }
        let job = self.adapt_job(AdaptKind::Adapt, pos, max_swaps, self.adapt_byte_budget(), pos < 64);
        if self.send_adapt_job(job) { return Ok(()); }
        self.disable_adapt_bg("staging thread channel closed");
        self.swap(m, gpu, max_swaps, self.adapt_byte_budget(), pos < 64)
    }

    /// Consume a deferred post-prefill settle at the first decode step (wave-1 regression fix, item 2):
    /// the prompt routing blends and places exactly as `settle`, but on the staging thread and without TTFT
    /// cost -- dispatched at decode entry, published at that token's boundary (`publish_staged`), so the
    /// placement lands before token ~2 instead of the next prefill. `STRATA_ADAPT_ASYNC=0` runs `settle`
    /// synchronously. Prefill-entry consumption (`settle_at_entry`) is unchanged.
    pub fn settle_at_decode(&mut self, m: &Model, gpu: &dyn Backend, keep_decode: bool, pos: u64) -> anyhow::Result<()> {
        if self.mapped {
            self.prompt.fill(0.0);
            return Ok(());
        }
        if !self.prompt_pending() { return Ok(()); }
        if !adapt_async_on() { return self.settle(m, gpu, keep_decode); }
        let mode = std::env::var("STRATA_PREFILL_PROTECT").unwrap_or_default();
        if self.profile.is_none() || mode.eq_ignore_ascii_case("strict") {
            // `settle` only re-probes, seeds and clears in this branch: keep those cheap parts synchronous.
            self.dyn_policy(gpu);
            if self.seed_protect {
                for i in 0..self.prompt.len() { self.seeded[i] = self.prompt[i] >= 2.0; }
            }
            self.prompt.fill(0.0);
            return Ok(());
        }
        let protect = if mode.is_empty() { keep_decode } else { mode != "0" };
        if self.adapt_inflight {
            self.adapt_bg_skipped += 1;
            return Ok(());
        }
        self.dyn_policy(gpu);
        if self.seed_protect {
            for i in 0..self.prompt.len() { self.seeded[i] = self.prompt[i] >= 2.0; }
        }
        if !self.ensure_adapt_bg(m, gpu) { return self.settle(m, gpu, keep_decode); }
        let max_swaps = if protect {
            let min_pool = self.pools.iter().map(|p| p.owner.len()).filter(|&l| l > 0).min().unwrap_or(0);
            (min_pool / 10).max(1)
        } else {
            usize::MAX
        };
        let job = self.adapt_job(AdaptKind::Settle { protect, restore: keep_decode }, pos, max_swaps, u64::MAX, false);
        if self.send_adapt_job(job) {
            self.settle_bg_dispatched += 1;
            return Ok(());
        }
        self.disable_adapt_bg("staging thread channel closed");
        self.settle(m, gpu, keep_decode)
    }

    /// Publish a staged plan once at a token boundary -- the existing table-sync point. Called from
    /// `after_experts` after every decode token (one flag check when nothing is in flight). When a plan is
    /// staged and generation-current, this authorizes the staging thread's side-stream DMA (the slots are
    /// written only while this thread blocks here, with no token in flight), waits at this sync point for
    /// that DMA -- the only wait the decode thread ever takes for staging -- then moves the host tables and
    /// runs `sync_table` per touched layer exactly as `swap` does. No plan staged: returns at once.
    pub fn publish_staged(&mut self, gpu: &dyn Backend, pos: u64) -> anyhow::Result<()> {
        if self.adapt_tx.is_none() || !self.adapt_inflight { return Ok(()); }
        let Some(shared) = self.adapt_shared.clone() else {
            self.adapt_inflight = false;
            return Ok(());
        };
        let plan = {
            let mut g = adapt_shared_lock(&shared);
            if let Some(err) = g.error.take() {
                g.staged = None;
                g.dma_ready = false;
                g.go = false;
                g.cancel = true;
                drop(g);
                shared.cv.notify_all();
                self.disable_adapt_bg(&err);
                return Ok(());
            }
            if g.dma_ready {
                g.dma_ready = false;
                g.staged.take()
            } else if g.staged.is_some() {
                if g.staged.as_ref().is_some_and(|p| p.generation != self.placement_gen) {
                    // A synchronous placement moved first: discard before any DMA touched a slot.
                    g.staged = None;
                    g.cancel = true;
                    drop(g);
                    shared.cv.notify_all();
                    self.adapt_inflight = false;
                    self.adapt_bg_stale += 1;
                    return Ok(());
                }
                g.go = true;
                drop(g);
                shared.cv.notify_all();
                let mut g = adapt_shared_lock(&shared);
                while !g.dma_ready && g.error.is_none() && !g.stop {
                    g = shared.cv.wait(g).unwrap_or_else(|e| e.into_inner());
                }
                if let Some(err) = g.error.take() {
                    g.staged = None;
                    g.dma_ready = false;
                    g.cancel = true;
                    drop(g);
                    shared.cv.notify_all();
                    self.disable_adapt_bg(&err);
                    return Ok(());
                }
                g.dma_ready = false;
                g.staged.take()
            } else {
                None
            }
        };
        let Some(plan) = plan else { return Ok(()) };
        self.adapt_inflight = false;
        let lag = pos.saturating_sub(plan.pos);
        let mut touched: Vec<usize> = Vec::new();
        for sw in &plan.swaps {
            if let Some(lx) = self.layers[sw.oil].as_mut() { lx.table[sw.oe] = -1; }
            if let Some(lx) = self.layers[sw.il].as_mut() { lx.table[sw.e] = sw.slot as i32; }
            self.pools[sw.pool].owner[sw.slot] = (sw.il, sw.e);
            touched.push(sw.il);
            touched.push(sw.oil);
        }
        self.swaps += plan.swaps.len();
        if self.crf_on { self.crf_swaps += plan.crf_swaps; }
        self.pool_cursor = plan.next_cursor;
        self.placement_gen = self.placement_gen.wrapping_add(1);
        if let Some((counts, crf)) = plan.blended {
            self.counts = counts;
            self.crf = crf;
        }
        if plan.settle {
            self.prompt.fill(0.0);
            self.settle_bg_published += 1;
        }
        touched.sort_unstable();
        touched.dedup();
        for &il in &touched {
            self.sync_table(gpu, il)?;
        }
        // Same L2 slot prefetch hint `swap` issues after its table sync.
        if let Some(buf) = &self.prefetch_ids {
            for &il in &touched {
                let ids: Vec<i32> = plan.swaps.iter().filter(|s| s.il == il).map(|s| s.slot as i32).collect();
                if !ids.is_empty() && ids.len() * 4 <= buf.len() {
                    gpu.put(&ids, buf, 0)?;
                    if let (Some(lx), Some(p)) = (self.layers[il].as_ref(), self.pools.get(self.layers[il].as_ref().map_or(usize::MAX, |x| x.pool))) {
                        let _ = gpu.moe_prefetch(buf.addr(), ids.len(), lx.table_dev.addr(), p.buf.addr(), p.slot_bytes, p.slot_bytes);
                    }
                }
            }
        }
        self.adapt_bg_published += 1;
        self.adapt_bg_lag_tokens += lag;
        Ok(())
    }

    /// O-BET-A2-007 oracle-style prefetch, adapted (no offline corpus): an online co-occurrence/history predictor.
    /// `obs` is this token's observed per-layer routing (decode only). It (1) accounts the previous step's
    /// prediction precision, (2) learns cross-layer co-occurrence (expert `b` of layer `il+1` given expert `a` of
    /// layer `il`, same token) plus same-layer history, (3) predicts the next token's per-layer experts and warms
    /// the non-resident ones through the same host-read paths the demand worker uses — the tier warm queue for
    /// tier-served experts, page-cache read-ahead for Q4+sidecar. RESIDENCY-ONLY: it warms host reads, never VRAM
    /// residency and never numerics, so no token moves. `STRATA_ORACLE_PREFETCH=0` disables; `STRATA_PREFETCH_MAX`
    /// (MiB) caps the speculative bytes per token. The pipeline agent's fetch scratch (mark_gap/fetch_stream) does
    /// not exist yet, so this targets `tier_warm_enqueue` + `Prefetch` per the task's fallback; reconcile if a
    /// dedicated scratch appears.
    pub fn oracle_step(&mut self, m: &Model, obs: &[(usize, &[i32])]) {
        if !self.oracle_on || obs.is_empty() { return; }
        let n = self.n_expert;
        let nl = self.layers.len();
        let k = (self.prev_route.len() / nl.max(1)).max(1);
        // (1) Precision of the prediction queued for THIS token: useful = predicted-and-actually-routed.
        if !self.pred_pending.is_empty() {
            self.pf_total += self.pred_pending.len() as u64;
            for &(il, e) in &self.pred_pending {
                if obs.iter().any(|&(l, ids)| l == il && ids.contains(&(e as i32))) { self.pf_useful += 1; }
            }
            self.pred_pending.clear();
            // R3 precision auto-suspend: once enough predictions are measured, a predictor below 25% recall is
            // spending page-cache bytes on experts the next token will not route — stand it down for the run.
            // (`oracle_on=false` makes every later call early-return, so this logs exactly once.)
            if self.pf_total >= 256 && (self.pf_useful as f64) / (self.pf_total as f64) < 0.25 {
                self.oracle_on = false;
                crate::say!("O-BET-A2-007 oracle prefetch auto-suspended: precision {:.1}% ({} of {}) below 25% over {} tokens [STRATA_ORACLE_PREFETCH]",
                    100.0 * self.pf_useful as f64 / self.pf_total as f64, self.pf_useful, self.pf_total, self.pf_total);
                return;
            }
        }
        // (2) Learn cross-layer co-occurrence over adjacent MoE layer pairs of this token.
        for w in obs.windows(2) {
            let (il_a, ids_a) = w[0];
            let (il_b, ids_b) = w[1];
            if il_b != il_a + 1 { continue; }
            for &a in ids_a {
                if a < 0 { continue; }
                for &b in ids_b {
                    if b < 0 { continue; }
                    let i = (il_a * n + a as usize) * n + b as usize;
                    if i < self.cooc.len() { self.cooc[i] = self.cooc[i].saturating_add(1); }
                }
            }
        }
        // (3) Predict the next token's experts and warm the non-resident ones, byte-capped.
        let mut budget = self.pf_max_bytes;
        let mut predicted: Vec<(usize, usize)> = Vec::new();
        for &(il, _ids) in obs {
            // Candidates: same-layer history (last token's routing of `il`), then the top co-occurrence partner of
            // each expert this token routed at layer `il-1`. Dedup, keep the first two (selective: the byte cap
            // only funds ~a dozen experts a token, so spread them across layers rather than flooding one).
            let mut cand: Vec<usize> = Vec::new();
            let hb = il * k;
            for j in 0..k.min(self.prev_route.len().saturating_sub(hb)) {
                let e = self.prev_route[hb + j];
                if e >= 0 && (e as usize) < n && !cand.contains(&(e as usize)) { cand.push(e as usize); }
            }
            if let Some(&(_, prev_ids)) = obs.iter().find(|&&(l, _)| l + 1 == il) {
                for &a in prev_ids {
                    if a < 0 { continue; }
                    let base = ((il - 1) * n + a as usize) * n;
                    // best partner b by co-occurrence count for this source expert
                    let mut best = (0u16, usize::MAX);
                    for b in 0..n {
                        let c = self.cooc[base + b];
                        if c > best.0 { best = (c, b); }
                    }
                    if best.0 > 0 && best.1 < n && !cand.contains(&best.1) { cand.push(best.1); }
                }
            }
            for &e in cand.iter().take(2) {
                if self.layers[il].as_ref().is_some_and(|l| l.table[e] >= 0) { continue; } // resident: nothing to warm
                predicted.push((il, e));
            }
        }
        // R3 WS-headroom gate: stand down while the governor is trimming *now* (page-cache pressure in bounded
        // mode) — speculative warming only feeds the trim storm. Detected by the trim counter moving since the
        // previous step (a one-shot load-time trim must not disable prefetch run-long). Learning (2) and the
        // history roll-forward (4) still run, so the predictor stays warm for when headroom returns.
        let trims = crate::memory::ws_trim_count();
        let ws_headroom = trims == self.last_trims_seen;
        self.last_trims_seen = trims;
        // Warm, in layer order, until the byte cap; record what we warmed for the precision counter.
        for &(il, e) in &predicted {
            if budget == 0 || !ws_headroom { break; }
            let mut ranges: Vec<(usize, usize)> = Vec::new();
            let mut tier_keys: Vec<(usize, u64)> = Vec::new();
            let mut ok = true;
            for name in MATS {
                let Ok(whole) = m.w.layer(il, name) else { ok = false; continue };
                let t = whole.expert(e, n);
                let n_elems = t.rows * t.cols;
                match m.klsb_slice(&t) {
                    Some(ks) => {
                        if ks.expert_cached(n_elems) { continue; }
                        if crate::klsb::packed::tier_serves(ks.entry.entry_index, ks.elem_base) {
                            tier_keys.push((ks.entry.entry_index, ks.elem_base));
                            continue;
                        }
                        ranges.push((t.data.as_ptr() as usize, t.data.len()));
                        if let Some(((rp, rl), (ip, il2))) = ks.expert_sidecar_ranges(n_elems) {
                            if rl > 0 { ranges.push((rp, rl)); }
                            if il2 > 0 { ranges.push((ip, il2)); }
                        }
                    }
                    None => ranges.push((t.data.as_ptr() as usize, t.data.len())),
                }
            }
            if !ok { continue; }
            if !tier_keys.is_empty() {
                // Tier-served: hand the expert's tier matrices to the warm queue (a no-op when pread serving is off,
                // exactly as the demand path does); do not double-fault their Q4+sidecar spans.
                for &(ei, eb) in &tier_keys { crate::klsb::packed::tier_warm_enqueue(ei, eb); }
                self.pred_pending.push((il, e));
                continue;
            }
            let bytes: usize = ranges.iter().map(|&(_, l)| l).sum();
            if bytes == 0 || bytes > budget { continue; }
            budget -= bytes;
            if let Some(pf) = &self.pf_thread { pf.send(ranges); }
            self.pf_bytes += bytes as u64;
            self.pred_pending.push((il, e));
        }
        // (4) Roll the same-layer history forward for the next token.
        for &(il, ids) in obs {
            let hb = il * k;
            for j in 0..k.min(self.prev_route.len().saturating_sub(hb)) {
                self.prev_route[hb + j] = ids.get(j).copied().unwrap_or(-1);
            }
        }
    }

    /// O-BET-A2-004 elastic dynamic bank policy surface: probe free VRAM and log the dynamic-bank tension at load
    /// and prompt boundaries. The pools are preallocated, so a true grow/shrink needs a pool rebuild — forbidden
    /// mid-run — and the elasticity is applied through victim churn instead (CRF governs which dynamic experts are
    /// resident). This surfaces the free-VRAM picture; governor accounting is untouched.
    pub fn dyn_policy(&mut self, gpu: &dyn Backend) {
        if self.mapped { return; }
        let Ok((free, _total)) = gpu.mem_info() else { return };
        let fitted = self.slots();
        let perm_n = self.perm.iter().filter(|&&b| b).count();
        let dyn_n = fitted.saturating_sub(perm_n);
        let slot = self.pools.iter().map(|p| p.slot_bytes).min().unwrap_or(1);
        // Dynamic slots the free VRAM above the load margin could host, if the pools could be rebuilt to that size.
        let roomy = free.saturating_sub(self.margin) / slot.max(1);
        crate::say!("expert layout: dyn {dyn_n} (perm {perm_n}, fitted {fitted}); free-VRAM room ~{roomy} slots [O-BET-A2-004 elastic policy, applied via victim churn — pools are preallocated, no mid-run rebuild]");
    }

    /// O-BET-A2-002/007 counters and gates for the [ts] report and the decode hook.
    pub fn crf_swaps(&self) -> u64 { self.crf_swaps }
    pub fn prefetch_precision(&self) -> (u64, u64) { (self.pf_useful, self.pf_total) }
    pub fn prefetch_bytes(&self) -> u64 { self.pf_bytes }
    pub fn oracle_enabled(&self) -> bool { self.oracle_on }

    pub fn save_profile(&self) -> anyhow::Result<()> {
        let Some(profile) = &self.profile else { return Ok(()) };
        // A run that recorded nothing (a fully resident cache skips `record`) leaves the saved profile alone: writing
        // it back would at best repeat what was loaded and, on a first run without one, replace it with zeros (R2b).
        if !self.recorded { return Ok(()); }
        // Wave 3 (B3 ratchet guard): tiny samples don't rewrite the corpus
        // profile — borderline placements cannot churn on a single short run
        // (262144 picks ≈ 819 tokens at k=8 x 40 layers).
        if self.recorded_picks < 262144 { return Ok(()); }
        // STRATA_FREEZE_ADAPT also freezes the profile write: a run that saves its routing counts changes the next
        // run's 880 VRAM slots, which moves layers between the GPU and CPU expert kernels and flips output bits.
        if std::env::var("STRATA_FREEZE_ADAPT").as_deref() == Ok("1") { return Ok(()); }
        std::fs::create_dir_all(profile.parent().unwrap())?;
        // Layers of other caches (a model split over devices) keep the counts their caches saved.
        let existing: Vec<f32> = std::fs::read(profile).unwrap_or_default().chunks_exact(4)
            .map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect();
        let moe: Vec<bool> = self.layers.iter().map(|l| l.is_some()).collect();
        let all = profile_update(&existing, self.n_expert, &self.long, &moe);
        std::fs::write(profile, all.iter().flat_map(|c| c.to_le_bytes()).collect::<Vec<u8>>())?;
        Ok(())
    }
}

/// `settle`'s blend over plain slices (decode-owned method and the staging thread plan share it):
/// per layer, fold the prompt's routing into `counts` and the CRF and scale both back to steady-state
/// size. Protect mode caps the prompt at 25% of steady state; otherwise the prompt distribution is
/// normalized to steady state with a 10% load-profile prior (`blend_prompt`'s doc).
fn blend_prompt_into(counts: &mut [f32], crf: &mut [f32], prompt: &[f32], steady: f32, protect: bool, n_layers: usize, n_expert: usize) {
    let n = n_expert;
    let prompt_cap = if protect { 0.25 * steady } else { f32::INFINITY };
    for il in 0..n_layers {
        let r = il * n..(il + 1) * n;
        let psum: f32 = prompt[r.clone()].iter().sum();
        if protect {
            let pscale = if psum > prompt_cap { prompt_cap / psum } else { 1.0 };
            for i in r.clone() { counts[i] += prompt[i] * pscale; crf[i] += prompt[i] * pscale; }
        } else if psum > 0.0 {
            let scale = steady / psum;
            for i in r.clone() {
                counts[i] = counts[i] * 0.1 + prompt[i] * scale;
                crf[i] = crf[i] * 0.1 + prompt[i] * scale;
            }
        }
        let sum = counts[r.clone()].iter().sum::<f32>();
        if sum > steady { for i in r.clone() { counts[i] *= steady / sum; } }
        let csum = crf[r.clone()].iter().sum::<f32>();
        if csum > steady { for i in r { crf[i] *= steady / csum; } }
    }
}

/// The staging thread (`strata-adapt-stage`): owns plan computation + slot-image assembly for one job,
/// then waits for the decode thread's token-boundary `go` before its side-stream DMA touches any pool
/// slot -- so no token kernel can ever read a slot being overwritten (the decode thread blocks at the
/// table-sync point until `dma_ready`, exactly the wait `swap`'s `sync_table` already took). `m` is the
/// model the cache was dispatched against (raw pointer, joined on cache drop like the CPU worker's).
fn adapt_bg_loop(mp: usize, gpu: Box<dyn Backend>, rx: std::sync::mpsc::Receiver<AdaptJob>, shared: Arc<AdaptShared>) {
    let m = unsafe { &*(mp as *const Model) };
    let mut stage = DmaStage::new();
    while let Ok(job) = rx.recv() {
        let plan = match build_staged_plan(m, &*gpu, &mut stage, job) {
            Ok(p) => p,
            Err(e) => {
                {
                    let mut g = adapt_shared_lock(&shared);
                    g.error = Some(format!("{e:#}"));
                }
                shared.cv.notify_all();
                continue;
            }
        };
        {
            let mut g = adapt_shared_lock(&shared);
            g.staged = Some(plan);
            g.dma_ready = false;
            g.go = false;
            g.cancel = false;
        }
        shared.cv.notify_all();
        // Wait for the token-boundary go (or a stale-generation cancel / shutdown).
        let action: u8 = {
            let mut g = adapt_shared_lock(&shared);
            loop {
                if g.stop { break 0; }
                if g.cancel { g.cancel = false; break 1; }
                if g.go { g.go = false; break 2; }
                g = shared.cv.wait(g).unwrap_or_else(|e| e.into_inner());
            }
        };
        if action == 0 { break; }
        if action == 1 {
            let mut g = adapt_shared_lock(&shared);
            g.staged = None;
            drop(g);
            shared.cv.notify_all();
            continue;
        }
        let plan = {
            let mut g = adapt_shared_lock(&shared);
            g.staged.take()
        };
        let Some(plan) = plan else { continue };
        // Publish DMA on the side stream, ordered after the main queue point recorded by `mark`.
        let _ = stage.mark(&*gpu);
        let mut dma_err: Option<String> = None;
        for (sw, img) in plan.swaps.iter().zip(plan.images.iter()) {
            let dst = &plan.pool_bufs[sw.pool];
            if let Err(e) = stage.copy(&*gpu, img, dst, sw.slot * plan.pool_slot_bytes[sw.pool]) {
                dma_err = Some(format!("{e:#}"));
                break;
            }
        }
        if dma_err.is_none() {
            if let Err(e) = stage.join(&*gpu) {
                dma_err = Some(format!("{e:#}"));
            }
        }
        {
            let mut g = adapt_shared_lock(&shared);
            if let Some(e) = dma_err {
                // The bytes may be half-landed: surface the error, but still hand the plan back so the
                // decode thread publishes its tables rather than leaving them pointing at torn slots.
                g.error = Some(e);
            }
            g.staged = Some(plan);
            g.dma_ready = true;
        }
        shared.cv.notify_all();
    }
}

/// Compute one job's staged plan on the staging thread: settle blending (on the snapshot clones), the
/// `swap`-identical selection (`plan_selection`), then slot-image assembly under the pace bucket --
/// every fault, copy and sleep of the old synchronous path happens here, never on the decode thread.
fn build_staged_plan(m: &Model, gpu: &dyn Backend, stage: &mut DmaStage, job: AdaptJob) -> anyhow::Result<StagedPlan> {
    let AdaptJob { kind, mut snap, mats, pool_bufs, pos, generation, max_swaps, byte_budget, ease, pace_rate } = job;
    let (settle, blended) = match kind {
        AdaptKind::Adapt => (false, None),
        AdaptKind::Settle { protect, restore } => {
            blend_prompt_into(&mut snap.counts, &mut snap.crf, &snap.prompt, snap.steady, protect, snap.tables.len(), snap.n_expert);
            let blended = if restore { None } else { Some((snap.counts.clone(), snap.crf.clone())) };
            (true, blended)
        }
    };
    let pool_slot_bytes: Vec<usize> = snap.pools.iter().map(|p| p.slot_bytes).collect();
    let (swaps, next_cursor, crf_swaps) = plan_selection(&mut snap, max_swaps, byte_budget, ease);
    let mut images: Vec<Vec<u8>> = Vec::with_capacity(swaps.len());
    for sw in &swaps {
        stage.pace_wait(pace_rate);
        let mats = mats[sw.il].as_ref().context("klsb: staged layer lost its matrix layouts")?;
        let image = assemble_slot_image(m, sw.il, sw.e, mats, snap.n_expert, pool_slot_bytes[sw.pool])?;
        stage.pace_charge(image.len() as u64);
        images.push(image);
        let _ = gpu;
    }
    Ok(StagedPlan { swaps, images, pool_bufs, pool_slot_bytes, pos, generation, settle, next_cursor, crf_swaps, blended })
}

/// `swap`'s selection over a snapshot, simulating its table/owner mutations on the snapshot clones so
/// later pools and pairs see the same state `swap` would. Returns (swaps, next pool cursor, CRF swaps).
fn plan_selection(snap: &mut AdaptSnapshot, max_swaps: usize, byte_budget: u64, ease: bool) -> (Vec<StagedSwap>, usize, u64) {
    let n = snap.n_expert;
    let (ratio, bias) = swap_thresholds(ease);
    let mut spent: u64 = 0;
    let mut out: Vec<StagedSwap> = Vec::new();
    let mut crf_swaps: u64 = 0;
    let npools = snap.pools.len();
    let start = if npools > 0 { snap.pool_cursor % npools } else { 0 };
    let mut exhausted = false;
    let mut next_cursor = snap.pool_cursor;
    'pools: for pi in 0..npools {
        let p = (start + pi) % npools;
        let heat = |i: usize, s: &AdaptSnapshot| s.counts[i] + 0.01 * s.long[i];
        let mut hot: Vec<usize> = (0..snap.counts.len())
            .filter(|&i| snap.layer_pool[i / n] == Some(p) && snap.tables[i / n].as_ref().is_some_and(|t| t[i % n] < 0))
            .collect();
        smallest(&mut hot, max_swaps, |&a, &b| heat(b, snap).total_cmp(&heat(a, snap)));
        let mut cold: Vec<usize> = (0..snap.pools[p].owner.len())
            .filter(|&s| {
                let (il, e) = snap.pools[p].owner[s];
                !snap.perm[il * n + e]
            })
            .collect();
        if snap.crf_on {
            let rank = |s: usize, sn: &AdaptSnapshot| -> (usize, f32) {
                let (il, e) = sn.pools[p].owner[s];
                let i = il * n + e;
                let class = if sn.crf[i] > 1.0 { (sn.crf[i].log2() as usize).min(7) } else { 0 };
                let mut age = sn.tick.saturating_sub(sn.last_use[i]) as f32;
                if sn.seed_protect && sn.seeded[i] { age /= 2.0; }
                (class, age / (1u32 << class) as f32)
            };
            smallest(&mut cold, max_swaps, |&a, &b| {
                let (ca, ea) = rank(a, snap);
                let (cb, eb) = rank(b, snap);
                ca.cmp(&cb).then(ea.total_cmp(&eb))
            });
        } else {
            smallest(&mut cold, max_swaps, |&a, &b| {
                let (ia, ea) = snap.pools[p].owner[a];
                let (ib, eb) = snap.pools[p].owner[b];
                heat(ia * n + ea, snap).total_cmp(&heat(ib * n + eb, snap))
            });
        }
        for (&h, &slot) in hot.iter().zip(&cold).take(max_swaps) {
            let hot_heat = heat(h, snap);
            let (oil, oe) = snap.pools[p].owner[slot];
            let cold_heat = heat(oil * n + oe, snap);
            if !swap_wins(hot_heat, cold_heat, ratio, bias) {
                if snap.crf_on { continue; }
                break;
            }
            let slot_cost = snap.pools[p].slot_bytes as u64;
            if spent.saturating_add(slot_cost) > byte_budget {
                exhausted = true;
                break;
            }
            spent += slot_cost;
            let (il2, e2) = (h / n, h % n);
            if let Some(t) = snap.tables[oil].as_mut() { t[oe] = -1; }
            if let Some(t) = snap.tables[il2].as_mut() { t[e2] = slot as i32; }
            snap.pools[p].owner[slot] = (il2, e2);
            out.push(StagedSwap { il: il2, e: e2, slot, oil, oe, pool: p });
            if snap.crf_on { crf_swaps += 1; }
        }
        if exhausted {
            next_cursor = p + 1;
            break 'pools;
        }
    }
    if !exhausted && npools > 0 { next_cursor = (start + 1) % npools; }
    (out, next_cursor, crf_swaps)
}

fn img_put(image: &mut [u8], off: usize, src: &[u8]) -> anyhow::Result<()> {
    anyhow::ensure!(off.checked_add(src.len()).is_some_and(|e| e <= image.len()), "klsb: staged expert overflows its slot image");
    image[off..off + src.len()].copy_from_slice(src);
    Ok(())
}

/// Assemble one expert's whole pool-slot image on the host: the same bytes `place_mat` +
/// `upload_klsb_expert` would DMA (Q4 matrix at `mat.off`, sidecar idx/rec at their offsets, decoded
/// BF16 at `bf16_off`, identical validation), followed by the same page drop `place_mat` applies.
fn assemble_slot_image(m: &Model, il: usize, e: usize, mats: &[Mat; 3], n_expert: usize, slot_bytes: usize) -> anyhow::Result<Vec<u8>> {
    let mut image = vec![0u8; slot_bytes];
    for (mat_idx, mat) in mats.iter().enumerate() {
        let name = MATS[mat_idx];
        let whole = m.w.layer(il, name)?;
        let t = whole.expert(e, n_expert);
        if mat.decoded_bf16() {
            let ks = m.klsb_slice(&t).with_context(|| format!("klsb: sidecar slice missing for expert {e} of blk.{il}.{name}"))?;
            let (bb, nb) = crate::backend::klsb_slice_geometry(&ks, mat.rows, mat.cols)?;
            klsb_validated_upload(&ks, bb, nb)?;
            let bytes = decode_klsb_expert_cpu(&ks, mat.rows, mat.cols);
            anyhow::ensure!(bytes.len() == mat.bf16_bytes, "klsb: decoded BF16 size mismatch");
            img_put(&mut image, mat.bf16_off, &bytes)?;
        } else {
            img_put(&mut image, mat.off, t.data)?;
            if mat.has_klsb_side() {
                let ks = m.klsb_slice(&whole).with_context(|| format!("klsb: sidecar slice missing for blk.{il}.{name}"))?;
                let elems = (mat.rows as u64).checked_mul(mat.cols as u64).context("klsb: expert matrix size overflow")?;
                anyhow::ensure!(elems > 0 && elems % 256 == 0 && ks.elem_base == 0,
                    "klsb: expert {e} of blk.{il}.{name} geometry mismatch (elems {elems}, sidecar base {})", ks.elem_base);
                let blocks = elems / 256;
                let b0 = e as u64 * blocks;
                anyhow::ensure!(e < n_expert && mat.side_blocks as u64 == blocks, "klsb: expert {e} geometry mismatch");
                let mut side_done = false;
                if ks.entry.version == crate::klsb::VERSION_V4
                    && let Some(hit) = crate::klsb::pin_lookup(ks.entry.entry_index, b0)
                {
                    anyhow::ensure!(hit.rec_s.len() <= mat.side_rec_cap, "klsb: expert record {} bytes exceeds capacity {}", hit.rec_s.len(), mat.side_rec_cap);
                    anyhow::ensure!(hit.idx_s.len() <= mat.side_idx_bytes, "klsb: expert index exceeds capacity");
                    img_put(&mut image, mat.side_rec_off, hit.rec_s)?;
                    img_put(&mut image, mat.side_idx_off, hit.idx_s)?;
                    side_done = true;
                }
                if !side_done {
                    let (rec_start, rec_end, idx_buf) = klsb_validated_upload(&ks, b0, blocks)
                        .with_context(|| format!("klsb: malformed sidecar for expert {e} of blk.{il}.{name} (blocks {b0}..{})", b0 + blocks))?;
                    let rec_s = ks.klsb.rec_slice(ks.entry).context("klsb: record slice unavailable after validation")?;
                    let rec = &rec_s[rec_start..rec_end];
                    anyhow::ensure!(rec.len() <= mat.side_rec_cap, "klsb: expert record {} bytes exceeds capacity {}", rec.len(), mat.side_rec_cap);
                    anyhow::ensure!(idx_buf.len() <= mat.side_idx_bytes, "klsb: expert index exceeds capacity");
                    img_put(&mut image, mat.side_rec_off, rec)?;
                    img_put(&mut image, mat.side_idx_off, &idx_buf)?;
                }
            }
        }
        crate::weights::cold(t.data);
    }
    Ok(image)
}

/// The counts to save: `existing` (the file's, other caches' layers included) with every layer this
/// cache holds merged elementwise-max against its `long` counts (wave 2: a short run can only ADD
/// hot experts — saved counts never decrease, so small samples cannot evict corpus knowledge or
/// churn borderline placements/hash the way wholesale replacement did). Pure, so the
/// "do not clobber the profile" rule is tested without a device.
fn profile_update(existing: &[f32], n_expert: usize, long: &[f32], moe: &[bool]) -> Vec<f32> {
    let mut all = existing.to_vec();
    all.resize(all.len().max(long.len()), 0.0);
    for (il, &held) in moe.iter().enumerate() {
        if held {
            for i in il * n_expert..(il + 1) * n_expert {
                if long[i] > all[i] { all[i] = long[i]; }
            }
        }
    }
    all
}

/// The 2% a refused slot set gives up per retry. Small enough to leave a few percent of the room unused at worst, and
/// the refusal comes before any allocation, so the retries cost no VRAM work.
const RETRY_STEP: f64 = 0.98;

/// Share of the pools one slot set of `total` bytes asks for, from a failed attempt at `failed`, the backend's free
/// VRAM now (`free`) and `margin`, the `--vram-margin` the budget leaves free. The step is `RETRY_STEP` unless the
/// free figure is more than that below the failed size, which is where it adds something. Pure, so the retry rule is
/// tested without a device.
fn retry_frac(failed: f64, free: Option<usize>, margin: usize, total: usize) -> f64 {
    let step = failed * RETRY_STEP;
    let sized = free.map_or(step, |f| f.saturating_sub(margin) as f64 / total.max(1) as f64);
    // The freed pools leave more room than the failed attempt had, so a size above the step is the free figure lagging
    // our own frees (HIP adds recent frees back to sysfs) or another process taking the room: the step still shrinks.
    if sized < step { sized } else { step }
}

/// Keeps the `k` first elements of `v` in the order a stable sort by `cmp` gives, without sorting all of `v`.
fn smallest(v: &mut Vec<usize>, k: usize, cmp: impl Fn(&usize, &usize) -> std::cmp::Ordering) {
    let cmp = |a: &usize, b: &usize| cmp(a, b).then(a.cmp(b));
    if k < v.len() {
        v.select_nth_unstable_by(k, cmp);
        v.truncate(k);
    }
    v.sort_by(cmp);
}

#[cfg(test)]
#[cfg(test)]
pub(crate) mod klsb_v4_test {
    use std::io::Write;

    fn align_up(v: usize, a: usize) -> usize { v.div_ceil(a) * a }

    fn compact_pool_append(rec: &mut Vec<u8>, pool: &[u16]) {
        if pool.is_empty() { return; }
        let n = pool.len();
        let mut base = 0x7fu32;
        let mut max_hi = 0u32;
        for &v in pool {
            let hi7 = ((v >> 8) & 0x7f) as u32;
            base = base.min(hi7);
            max_hi = max_hi.max(hi7);
        }
        let width = if max_hi == base { 0 } else { (max_hi - base).ilog2() as usize + 1 };
        let base = base as u8;
        let sign_len = n.div_ceil(8);
        let hi_len = (n * width).div_ceil(8);
        let hdr = ((n as u32) & 0x1ff) | (((width as u32) & 7) << 9) | (((base as u32) & 0x7f) << 12);
        rec.extend_from_slice(&hdr.to_le_bytes()[..3]);
        let mut signs = vec![0u8; sign_len];
        for (i, &v) in pool.iter().enumerate() {
            if (v >> 15) & 1 != 0 { signs[i >> 3] |= 1u8 << (i & 7); }
        }
        rec.extend_from_slice(&signs);
        let mut hi = vec![0u8; hi_len];
        if width > 0 {
            for (i, &v) in pool.iter().enumerate() {
                let delta = (((v >> 8) & 0x7f) as u32).wrapping_sub(base as u32) as u32;
                let bit = i * width;
                let mut shifted = delta << (bit & 7);
                let mut by = bit >> 3;
                while shifted != 0 {
                    hi[by] |= shifted as u8;
                    shifted >>= 8;
                    by += 1;
                }
            }
        }
        rec.extend_from_slice(&hi);
        rec.extend(pool.iter().map(|&v| (v & 0xff) as u8));
    }

    /// Write a deterministic KLSB v4 sidecar for the named Q4_0 tensors of `g` (whole-tensor entries).
    pub(crate) fn write_klsb_v4_for_q4(
        path: &std::path::Path,
        g: &crate::gguf::Gguf,
        names: &[&str],
        bitmap: bool,
        compact: bool,
        force_idx_width: Option<u8>,
    ) {
        use crate::quant::GgmlType;
        struct T {
            name: String, dims: Vec<u64>, n_elems: u64, nblocks: u64,
            recs: Vec<Vec<u8>>, rec_off: u64, idx_off: u64, rec_bytes: u64,
            idx_width: u8, flags: u64,
        }
        let mut ts: Vec<T> = names.iter().map(|&name| {
            let ti = g.tensors.get(name).expect("named tensor");
            assert_eq!(GgmlType::from_u32(ti.ty).unwrap(), GgmlType::Q4_0, "KLSB v4 fixture needs Q4_0");
            let q4 = g.bytes(ti);
            let dims = ti.dims.clone();
            let n_elems: u64 = dims.iter().product();
            let nblocks = n_elems.div_ceil(256);
            let mut recs = Vec::with_capacity(nblocks as usize);
            for blk in 0..nblocks {
                let blk_start = blk * 256;
                let real = (n_elems - blk_start).min(256) as usize;
                let mut esc_bmp = [0u8; 32];
                let mut exc_pos: Vec<u8> = Vec::new();
                let mut lo: Vec<u8> = Vec::new();
                let mut pool: Vec<u16> = Vec::new();
                for local in 0..256usize {
                    if local >= real {
                        lo.push(0);
                        continue;
                    }
                    let global = blk_start as usize + local;
                    let group = global / 32;
                    let p = global % 32;
                    let qb = &q4[group * 18..group * 18 + 18];
                    let qn = if p < 16 { qb[2 + p] & 0x0f } else { qb[2 + p - 16] >> 4 };
                    let is_q0 = qn == 8;
                    let esc = if bitmap {
                        (global.wrapping_mul(37).wrapping_add(13)) % 13 == 0
                    } else {
                        is_q0 || (global.wrapping_mul(53).wrapping_add(7)) % 97 == 0
                    };
                    if esc {
                        esc_bmp[local >> 3] |= 1u8 << (7 - (local & 7));
                        if !bitmap && !is_q0 { exc_pos.push(local as u8); }
                        pool.push(0x3c00u16.wrapping_add(((global.wrapping_mul(17).wrapping_add(3)) % 0x800) as u16));
                    } else {
                        lo.push(((global.wrapping_mul(29).wrapping_add(5)) & 0xff) as u8);
                    }
                }
                let mut rec = Vec::new();
                if bitmap { rec.extend_from_slice(&esc_bmp); } else { rec.extend_from_slice(&exc_pos); }
                rec.extend_from_slice(&lo);
                if compact { compact_pool_append(&mut rec, &pool); }
                else { for v in &pool { rec.extend_from_slice(&v.to_le_bytes()); } }
                recs.push(rec);
            }
            let rec_bytes: u64 = recs.iter().map(|r| r.len() as u64).sum();
            let idx_width = force_idx_width.unwrap_or_else(|| crate::klsb::v4_idx_width_for(rec_bytes));
            let flags = u64::from(bitmap) | if compact { 2 } else { 0 };
            T {
                name: name.to_string(), dims, n_elems, nblocks, recs,
                rec_off: 0, idx_off: 0, rec_bytes, idx_width, flags,
            }
        }).collect();
        let entry_bytes: usize = ts.iter().map(|t| 4 + 8 + 8 * t.dims.len() + 48 + t.name.len()).sum();
        let data_off = align_up(20 + entry_bytes, 256);
        let mut cur = align_up(data_off, 8);
        for t in &mut ts { t.rec_off = cur as u64; cur = align_up(cur + t.rec_bytes as usize, 8); }
        for t in &mut ts {
            t.idx_off = cur as u64;
            cur = align_up(cur + t.nblocks as usize * t.idx_width as usize, 8);
        }
        let total = align_up(cur, 8);
        let mut file = vec![0u8; total];
        {
            let mut w = &mut file[..];
            w.write_all(b"KLSB").unwrap();
            w.write_all(&4u32.to_le_bytes()).unwrap();
            w.write_all(&(ts.len() as u32).to_le_bytes()).unwrap();
            w.write_all(&(data_off as u64).to_le_bytes()).unwrap();
            for t in &ts {
                w.write_all(&(t.name.len() as u16).to_le_bytes()).unwrap();
                w.write_all(&[t.dims.len() as u8, 0]).unwrap();
                w.write_all(&t.n_elems.to_le_bytes()).unwrap();
                for &d in &t.dims { w.write_all(&d.to_le_bytes()).unwrap(); }
                w.write_all(&t.rec_off.to_le_bytes()).unwrap();
                w.write_all(&t.idx_off.to_le_bytes()).unwrap();
                w.write_all(&(t.idx_width as u64).to_le_bytes()).unwrap();
                w.write_all(&t.flags.to_le_bytes()).unwrap();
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
                let io = t.idx_off as usize + b * t.idx_width as usize;
                if t.idx_width == 4 { file[io..io + 4].copy_from_slice(&(off as u32).to_le_bytes()); }
                else { file[io..io + 8].copy_from_slice(&(off as u64).to_le_bytes()); }
                off += rec.len();
            }
        }
        std::fs::write(path, &file).unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_host_cache_hands_out_its_blocks_and_takes_them_back() {
        let mut ev = Evicted { buf: vec![0; 1024], cap: 1024, used: 0, blocks: Vec::new(), at: Default::default() };
        let (a, b) = (ev.room(400).unwrap(), ev.room(400).unwrap());
        assert_eq!((a, b), (0, 400), "two live blocks, back to back");
        assert_eq!(ev.room(400), None, "the buffer is full");
        ev.give(a, 400);
        assert_eq!(ev.live(), 400, "the given block is free again");
        assert_eq!(ev.room(200), Some(0), "a smaller block takes the free room");
        assert_eq!(ev.room(200), Some(200), "and gives back what it does not need");
        assert_eq!(ev.live(), 800, "both halves are handed out, nothing is free");
        let mut ev = Evicted { buf: vec![0; 4096], cap: 4096, used: 0, blocks: Vec::new(), at: Default::default() };
        ev.give(0, 200);
        ev.give(200, 200);
        assert_eq!(ev.room(400), Some(0), "the free list is merged before it refuses");
    }

    /// A backend that only records what `map_experts` asks of it: `pin` says how each `pin_host` call answers, and
    /// `under` maps a host pointer to the device address `host_ptr` hands out (a `None` hides the range).
    struct StubPin {
        pin: Box<dyn Fn(usize) -> anyhow::Result<bool> + Send + Sync>,
        under: Vec<(usize, usize, u64)>,
        pinned: std::sync::Mutex<Vec<(usize, usize)>>,
        unpinned: std::sync::Mutex<usize>,
    }
    impl StubPin {
        fn new(pin: impl Fn(usize) -> anyhow::Result<bool> + Send + Sync + 'static, under: Vec<(usize, usize, u64)>) -> StubPin {
            StubPin { pin: Box::new(pin), under, pinned: Default::default(), unpinned: Default::default() }
        }
        fn left_pinned(&self) -> usize { self.pinned.lock().unwrap().len() - *self.unpinned.lock().unwrap() }
    }
    impl Backend for StubPin {
        fn name(&self) -> &'static str { "stub-pin" }
        fn device(&self) -> String { "stub pin".into() }
        fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> { Ok(Buf::new(0x1000, bytes.max(1), ())) }
        fn htod(&self, _src: &[u8], _dst: &Buf, _off: usize) -> anyhow::Result<()> { Ok(()) }
        fn dtoh(&self, _src: &Buf, _off: usize, _dst: &mut [u8]) -> anyhow::Result<()> { Ok(()) }
        fn dtod(&self, _a: &Buf, _b: usize, _c: &Buf, _d: usize, _e: usize) -> anyhow::Result<()> { Ok(()) }
        fn memset(&self, _dst: &Buf) -> anyhow::Result<()> { Ok(()) }
        fn mem_info(&self) -> anyhow::Result<(usize, usize)> { Ok((1 << 30, 2 << 30)) }
        fn sync(&self) -> anyhow::Result<()> { Ok(()) }
        fn host_mailbox(&self, words: usize) -> anyhow::Result<(Buf, *mut u32)> {
            let v = vec![0u32; words.max(1)].into_boxed_slice();
            Ok((Buf::new(0x2000, words.max(1) * 4, ()), Box::into_raw(v).cast::<u32>()))
        }
        fn kv_words(&self, n: usize, hd: usize) -> usize { n * hd }
        fn kv_rows(&self) -> bool { true }
        fn int8_gemm(&self, _ty: GgmlType) -> bool { false }
        fn pin_host(&self, data: &[u8]) -> anyhow::Result<bool> {
            let ok = (self.pin)(data.as_ptr() as usize)?;
            if ok { self.pinned.lock().unwrap().push((data.as_ptr() as usize, data.len())); }
            Ok(ok)
        }
        fn unpin_host(&self, data: &[u8]) {
            let mut u = self.unpinned.lock().unwrap();
            *u += self.pinned.lock().unwrap().iter().filter(|&&(s, n)| s == data.as_ptr() as usize && n == data.len()).count();
        }
        fn host_ptr(&self, data: &[u8]) -> Option<u64> {
            let (a, b) = (data.as_ptr() as usize, data.as_ptr() as usize + data.len());
            self.under.iter().find(|&&(s, e, _)| s <= a && b <= e).map(|&(s, _, d)| d + (a - s) as u64)
        }
        // The kernels this stub never runs.
        fn graph(&self, _k: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { f() }
        fn gemm(&self, _ty: GgmlType, _r: usize, _c: usize, _t: u64, _nt: usize, _x: u64, _xs: usize, _nx: usize, _xr: u64, _y: u64, _ys: usize, _a: i32) -> anyhow::Result<()> { Ok(()) }
        fn gemm_dense(&self, _w: &crate::backend::GpuTensor, _n: usize, _x: u64, _xs: usize, _y: u64, _ys: usize, _a: i32) -> anyhow::Result<()> { Ok(()) }
        fn gemv(&self, _w: &crate::backend::GpuTensor, _x: u64, _y: u64) -> anyhow::Result<()> { Ok(()) }
        fn gemvn(&self, _w: &crate::backend::GpuTensor, _x: u64, _xs: usize, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> { Ok(()) }
        fn gemvq(&self, _w: &crate::backend::GpuTensor, _x: u64, _xs: usize, _xq: u64, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> { Ok(()) }
        fn moe_gemv(&self, _ty: GgmlType, _r: usize, _c: usize, _w: u64, _s: usize, _ids: u64, _k: usize, _x: u64, _xs: usize, _xg: usize, _y: u64, _pair: Option<(i64, i64)>, _xq: u64) -> anyhow::Result<()> { Ok(()) }
        fn dequant(&self, _w: &crate::backend::GpuTensor, _r: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
        fn quant_xq(&self, _x: u64, _xs: usize, _n: usize, _nt: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
        fn rms_norm(&self, _x: u64, _xs: usize, _w: u64, _o: u64, _os: usize, _n: usize, _r: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
        fn rms_norm_q(&self, _x: u64, _xs: usize, _w: u64, _o: u64, _os: usize, _n: usize, _r: usize, _e: f32, _xq: u64, _res: u64) -> anyhow::Result<()> { Ok(()) }
        fn argmax_rows(&self, _x: u64, _n: usize, _r: usize, _o: u64) -> anyhow::Result<()> { Ok(()) }
        fn l2_norm(&self, _x: u64, _n: usize, _p: usize, _s: usize, _r: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
        fn rope_pairs(&self, _x: u64, _s: usize, _h: usize, _p: usize, _nr: usize, _st: u64, _b: f32, _lo: usize, _hi: usize) -> anyhow::Result<()> { Ok(()) }
        fn rms_norm_rope_kv(&self, _x: u64, _xs: usize, _w: u64, _o: u64, _n: usize, _r: usize, _e: f32, _p: usize, _nr: usize, _st: u64, _b: f32, _v: u64, _kc: u64, _vc: u64) -> anyhow::Result<()> { Ok(()) }
        fn add(&self, _x: u64, _y: u64, _n: usize) -> anyhow::Result<()> { Ok(()) }
        fn swiglu(&self, _g: u64, _u: u64, _n: usize) -> anyhow::Result<()> { Ok(()) }
        fn ssm_gates(&self, _b: u64, _g: u64, _d: u64, _a: u64, _n: usize, _nv: usize) -> anyhow::Result<()> { Ok(()) }
        fn conv_silu(&self, _q: u64, _s: u64, _w: u64, _y: u64, _ch: usize, _kw: usize, _nn: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
        fn deltanet(&self, y: u64, s: u64, b: u64, g: u64, d: u64, a: u64, o: u64, nk: usize, nv: usize, i: bool, dk: usize, dv: usize, sc: f32, t: usize, ych: usize, snap: u64, nsnap: usize) -> anyhow::Result<()> {
            let _ = (y, s, b, g, d, a, o, nk, nv, i, dk, dv, sc, t, ych, snap, nsnap);
            Ok(())
        }
        fn conv_seq(&self, _q: u64, _s: u64, _w: u64, _y: u64, _c: usize, _k: usize, _t: usize, _snap: u64, _ns: usize) -> anyhow::Result<()> { Ok(()) }
        fn dflash2_conv(&self, _x: u64, _dw: u64, _b: u64, _o: u64, _h: usize, _gs: usize, _k: usize, _t: usize, _p: usize) -> anyhow::Result<()> { Ok(()) }
        fn attn_prefill_m(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _o: u64, _st: u64, _t: usize, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _qm: u64, _mw: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { Ok(()) }
        fn moe_combine_seq(&self, _x: u64, _ye: u64, _wt: u64, _inv: u64, _k: usize, _sh: u64, _sg: u64, _n: usize, _t: usize) -> anyhow::Result<()> { Ok(()) }
        fn norm_gate(&self, _o: u64, _w: u64, _z: u64, _n: usize, _h: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
        fn kv_store(&self, _k: u64, _v: u64, _kc: u64, _vc: u64, _n: usize, _t: usize, _st: u64, _hd: usize) -> anyhow::Result<()> { Ok(()) }
        fn attn_decode_gq(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _o: u64, _p: u64, _st: u64, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _gq: i32, _nt: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { Ok(()) }
        fn router_topk(&self, _p: u64, _n: usize, _k: usize, _es: f32, _ids: u64, _wt: u64, _t: usize, _sig: bool) -> anyhow::Result<()> { Ok(()) }
        fn moe_route(&self, _p: u64, _n: usize, _k: usize, _es: f32, _tbl: u64, _ids: u64, _wt: u64, _sl: u64, _wh: u64, _h: u64, _mb: u64, _nh: usize, _ho: usize, _st: u64, _t: usize, _pid: u64, _sig: bool, _hid: u64, _hmin: i32) -> anyhow::Result<()> { Ok(()) }
        fn moe_combine(&self, _x: u64, _ye: u64, _w: u64, _k: usize, _sh: u64, _sg: u64, _mb: u64, _yo: usize, _cap: usize, _st: u64, _sl: u64, _n: usize, _t: usize) -> anyhow::Result<()> { Ok(()) }
    }

    /// Every way `map_experts` gives up ends in the pools and not in a half-registered file: no host mapping, a
    /// register error, a register that fails partway, and a model that does not fit in RAM. A success returns the
    /// tensors' device addresses. The switch and the fit answer are parameters, so no process-wide state moves here.
    #[test]
    fn map_experts_falls_back_cleanly() {
        let p = std::env::temp_dir().join(format!("strata-{}-map-experts.gguf", std::process::id()));
        crate::testutil::make_qwen3moe(&p);
        let g = crate::gguf::Gguf::open(&p).unwrap();
        let m = Model::load(&g).unwrap();
        let mut layers = vec![None; m.cfg.n_layer];
        for (il, slot) in layers.iter_mut().enumerate() {
            if !m.cfg.is_moe_layer(il) { continue }
            let mut off = 0;
            let mut mats = [MAT_EMPTY; 3];
            for (i, name) in MATS.iter().enumerate() {
                let t = m.w.layer(il, name).unwrap().expert(0, m.cfg.n_expert);
                mats[i] = Mat { ty: t.ty, rows: t.rows, cols: t.cols, off, bytes: t.data.len(), scale: t.scale, ..MAT_EMPTY };
                off = (off + t.data.len()).next_multiple_of(16);
            }
            *slot = Some((0, mats));
        }
        let under: Vec<(usize, usize, u64)> = g.expert_ranges().iter().map(|&(_, s, l)| (s, s + l, 0x1_0000_0000 + s as u64)).collect();

        let no_map = StubPin::new(|_| Ok(false), under.clone());
        assert!(map_experts(&m, &no_map, &layers, true).unwrap().is_none(), "a backend without mapped host memory falls back");
        assert_eq!(no_map.left_pinned(), 0);

        let err = StubPin::new(|_| Err(anyhow::anyhow!("hipHostRegister: out of resources")), under.clone());
        assert!(map_experts(&m, &err, &layers, true).unwrap().is_none(), "a register error falls back instead of ending the load");

        let big = StubPin::new(|_| Ok(true), under.clone());
        assert!(map_experts(&m, &big, &layers, false).unwrap().is_none(), "a model that does not fit RAM is not pinned");
        assert_eq!(big.left_pinned(), 0, "nothing is registered when the fit check fails");

        let ok = StubPin::new(|_| Ok(true), under.clone());
        let addr = map_experts(&m, &ok, &layers, true).unwrap().expect("every tensor is readable in place");
        let lx = layers.iter().position(Option::is_some).unwrap();
        let w = m.w.layer(lx, MATS[0]).unwrap();
        assert_eq!(addr[lx][0], ok.host_ptr(w.data).unwrap());
        assert_eq!(ok.left_pinned(), ok.pinned.lock().unwrap().len(), "a mapped file stays registered");

        // A register that fails partway releases what it took: the second range fails here.
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let half = StubPin::new(move |_| Ok(calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0), under.clone());
        assert!(map_experts(&m, &half, &layers, true).unwrap().is_none());
        assert_eq!(half.left_pinned(), 0, "the range the failed attempt registered is released again");

        // A layer past the model's tensors: the lookup fails, and the fallback releases what it registered.
        let mut gone = layers.clone();
        gone.push(gone.iter().find(|l| l.is_some()).unwrap().clone());
        let no_tensor = StubPin::new(|_| Ok(true), under.clone());
        assert!(map_experts(&m, &no_tensor, &gone, true).unwrap().is_none(), "a missing tensor cannot be read in place");
        assert_eq!(no_tensor.left_pinned(), 0, "the layers registered before the lookup are released");

        std::fs::remove_file(&p).ok();
    }

    /// `STRATA_EXPERT_MB` is an explicit choice of the pools, so it wins over the switch; a LoRA rewrites the
    /// weights after the load, so mapping them would read the file instead of the adapter.
    #[test]
    fn the_switch_yields_to_an_explicit_budget_and_to_lora() {
        let p = std::env::temp_dir().join(format!("strata-{}-map-wanted.gguf", std::process::id()));
        crate::testutil::make_qwen3moe(&p);
        let g = crate::gguf::Gguf::open(&p).unwrap();
        let mut m = Model::load(&g).unwrap();
        let had = (std::env::var_os("STRATA_MAP_EXPERTS"), std::env::var_os("STRATA_EXPERT_MB"));
        unsafe {
            std::env::set_var("STRATA_MAP_EXPERTS", "1");
            std::env::remove_var("STRATA_EXPERT_MB");
        }
        assert!(map_wanted(&m));
        unsafe { std::env::set_var("STRATA_EXPERT_MB", "0") };
        assert!(!map_wanted(&m), "STRATA_EXPERT_MB=0 asks for every expert on the CPU");
        unsafe { std::env::remove_var("STRATA_EXPERT_MB") };
        m.loras.push(crate::model::Lora { scale: 1.0, alpha: 1.0, entries: Default::default() });
        assert!(!map_wanted(&m), "a LoRA's weights are not in the file");
        unsafe {
            match had.0 { Some(v) => std::env::set_var("STRATA_MAP_EXPERTS", v), None => std::env::remove_var("STRATA_MAP_EXPERTS") }
            if let Some(v) = had.1 { std::env::set_var("STRATA_EXPERT_MB", v) }
        }
        std::fs::remove_file(&p).ok();
    }

    /// `resize` keeps one slot a pool however small the budget (`min` 1), and the load never goes past a pool's
    /// experts; `new` (`min` 0) rounds down as before.
    #[test]
    fn pool_slots_keep_the_floor_and_the_ceiling() {
        assert_eq!(pool_slots(0.0, 256, 1), 1);
        assert_eq!(pool_slots(0.0, 256, 0), 0);
        assert_eq!(pool_slots(0.5, 255, 1), 127);
        assert_eq!(pool_slots(1.0, 256, 1), 256);
        assert_eq!(pool_slots(2.0, 256, 1), 256);
    }

    /// A cache over `layers` MoE layers of `n` experts with one pool of `layers * n` slots of 128 bytes; the first
    /// `resident` experts of every layer are placed. No model and no device: the placement flags are the whole state
    /// the fast path and `save_profile` read.
    fn fake(layers: usize, n: usize, resident: usize, profile: Option<PathBuf>) -> ExpertCache {
        let pool = Pool { buf: Buf::new(0, layers * n * 128, ()), slot_bytes: 128, owner: Vec::new() };
        let ls = (0..layers).map(|_| Some(LayerExperts {
            pool: 0,
            mats: [Mat { bytes: 128, ..MAT_EMPTY }; 3],
            table: vec![-1; n],
            table_dev: Buf::new(0, 4 * n, ()),
            host: None,
        })).collect();
        let mut c = ExpertCache { pools: vec![pool], specs: vec![(128, layers * n)], margin: 0, full: (layers * n * 128, layers * n), layers: ls, n_expert: n, evict: None, counts: vec![0.0; layers * n],
            long: vec![0.0; layers * n], prompt: vec![0.0; layers * n], steady: 1.0, profile, recorded: false, recorded_picks: 0, swaps: 0, dtod_settle: false, dtod_hits: 0, dtod_misses: 0, dtod_bytes: 0, pool_cursor: 0, mapped: false,             arena: false, prefetch_ids: None, dma: DmaStage::disabled(),
            // Betelgeuse A2 fields, inert for these placement-flag tests: no permanent slots, CRF off, prefetch off.
            perm: vec![false; layers * n], perm_hot: 0, crf: vec![0.0; layers * n], last_use: vec![0; layers * n], tick: 0, crf_on: false,
            seed_protect: false, seeded: vec![false; layers * n], crf_swaps: 0, dyn_note: String::new(),
            cooc: Vec::new(), prev_route: Vec::new(), pred_pending: Vec::new(), pf_useful: 0, pf_total: 0, pf_bytes: 0, pf_max_bytes: 0, oracle_on: false, last_trims_seen: 0, pf_thread: None,
            adapt_tx: None, adapt_shared: None, adapt_thread: None, adapt_inflight: false, adapt_bg_off: false,
            placement_gen: 0, adapt_bg_jobs: 0, adapt_bg_published: 0, adapt_bg_lag_tokens: 0, adapt_bg_stale: 0,
            adapt_bg_skipped: 0, adapt_sync_fallbacks: 0, settle_bg_dispatched: 0, settle_bg_published: 0 };
        for il in 0..layers {
            for e in 0..resident {
                c.pools[0].owner.push((il, e));
                c.layers[il].as_mut().unwrap().table[e] = e as i32;
            }
        }
        c
    }

    /// R2: the fast path needs *every* slot used; one expert left on the CPU keeps the mailbox path on.
    #[test]
    fn fully_resident_only_when_every_expert_is_placed() {
        assert!(fake(2, 4, 4, None).fully_resident());
        assert!(!fake(2, 4, 3, None).fully_resident());
        let empty = fake(0, 4, 0, None);
        assert_eq!(empty.total_experts(), 0);
        assert!(!empty.fully_resident(), "a cache without layers has nothing to be resident");
    }

    /// `STRATA_MAP_EXPERTS`: every expert resident, the table is the expert id, the matrices' addresses are the
    /// file's own tensors with their own strides, there is no prefetch geometry, and nothing can be resized.
    #[test]
    fn mapped_cache_has_no_pools_and_reads_each_tensor_where_it_lies() {
        let hosts = [[0x10000u64, 0x20000, 0x30000], [0x40000, 0x50000, 0x60000]];
        let layers = hosts.iter().map(|h| Some(LayerExperts {
            pool: 0,
            mats: [Mat { bytes: 128, ..MAT_EMPTY }; 3],
            table: (0..4).collect(),
            table_dev: Buf::new(0, 16, ()),
            host: Some(*h),
        })).collect();
        let mut c = ExpertCache {
            pools: vec![], specs: vec![], margin: 0, full: (0, 0), layers, n_expert: 4, counts: vec![0.0; 8], long: vec![0.0; 8],
            prompt: vec![0.0; 8], steady: 1.0, profile: None, recorded: false, recorded_picks: 0, swaps: 0, dtod_settle: false, dtod_hits: 0, dtod_misses: 0, dtod_bytes: 0, pool_cursor: 0, mapped: true, evict: None, arena: false, prefetch_ids: None, dma: DmaStage::disabled(),
            perm: vec![false; 8], perm_hot: 0, crf: vec![0.0; 8], last_use: vec![0; 8], tick: 0, crf_on: false,
            seed_protect: false, seeded: vec![false; 8], crf_swaps: 0, dyn_note: String::new(),
            cooc: Vec::new(), prev_route: Vec::new(), pred_pending: Vec::new(), pf_useful: 0, pf_total: 0, pf_bytes: 0, pf_max_bytes: 0, oracle_on: false, last_trims_seen: 0, pf_thread: None,
            adapt_tx: None, adapt_shared: None, adapt_thread: None, adapt_inflight: false, adapt_bg_off: false,
            placement_gen: 0, adapt_bg_jobs: 0, adapt_bg_published: 0, adapt_bg_lag_tokens: 0, adapt_bg_stale: 0,
            adapt_bg_skipped: 0, adapt_sync_fallbacks: 0, settle_bg_dispatched: 0, settle_bg_published: 0,
        };
        assert!(c.mapped());
        assert!(c.fully_resident());
        assert_eq!(c.resident_count(), 8);
        assert_eq!(c.slot_bytes_total(), 0);
        assert_eq!(c.mapped_bytes(), 2 * 3 * 4 * 128);
        // Each matrix keeps its tensor's stride: 4 experts of 128 bytes.
        let lx = c.layer(1).unwrap();
        assert_eq!(c.mat_addrs(lx), [(0x40000, 128), (0x50000, 128), (0x60000, 128)]);
        assert_eq!(c.slot(1, 3), 3);
        assert_eq!(c.prefetch_geom(0), None, "nothing to prefetch into L2");
        assert_eq!(c.active_set_bytes(0, 2), 2 * 3 * 128);
        assert_eq!(c.token_bytes(2), 2 * 2 * 3 * 128);
        // No expert is ever cold, so nothing is prefetched or swapped.
        c.record_prompt(0, &[1, 1]);
        assert_eq!(c.cold_experts(0), Vec::<usize>::new(), "every expert is already read in place");
    }

    /// R1/R3: the working set logged at load is `k` slots per layer, summed per token.
    #[test]
    fn active_set_is_k_slots_per_layer() {
        let c = fake(3, 4, 2, None);
        assert_eq!(c.active_set_bytes(0, 8), 8 * 128);
        assert_eq!(c.active_set_bytes(9, 8), 0, "a layer outside the cache reads nothing");
        assert_eq!(c.token_bytes(8), 3 * 8 * 128);
    }

    /// R2b: a fully resident run records nothing, so `save_profile` must leave the file as it was (no zeroing of a
    /// saved profile, no creation of one).
    #[test]
    fn full_residency_does_not_clobber_the_saved_profile() {
        let d = std::env::temp_dir().join(format!("strata_profile_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let f = d.join("profile.f32");
        let before: Vec<u8> = [1.0f32; 8].iter().flat_map(|c| c.to_le_bytes()).collect();
        std::fs::write(&f, &before).unwrap();

        // Two layers in the file, one held by this cache: the other one is another device's.
        let mut c = fake(1, 4, 4, Some(f.clone()));
        assert!(c.fully_resident());
        c.save_profile().unwrap();
        assert_eq!(std::fs::read(&f).unwrap(), before, "a run without a record must not rewrite the profile");

        // A run that did record does write, and only for the layers this cache holds.
        c.record(0, &[1, 3]);
        c.save_profile().unwrap();
        let after: Vec<f32> = std::fs::read(&f).unwrap().chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect();
        assert_eq!(&after[..4], &[1.0, 1.0, 1.0, 1.0], "elementwise max: saved counts never decrease");
        assert_eq!(&after[4..], &[1.0; 4], "the other layer still holds its saved counts");
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// R2b: the merge keeps the counts of layers owned by another cache (a model split over devices),
    /// and held layers merge elementwise-max (wave 2: saved counts never decrease).
    #[test]
    fn profile_update_keeps_other_caches_layers() {
        let existing = [9.0f32; 8];
        let long = [1.0f32; 8];
        let all = profile_update(&existing, 4, &long, &[true, false]);
        assert_eq!(&all[..4], &[9.0; 4], "held layer: elementwise max keeps the larger saved count");
        assert_eq!(&all[4..], &[9.0; 4]);
        let longer = profile_update(&existing, 4, &[1.0; 12], &[true, false, true]);
        assert_eq!(longer.len(), 12, "a longer profile grows without losing the file's counts");
    }

    /// A refused slot set gives up 2% per retry, and uses the free figure only when it is clearly lower. The run
    /// that measured the first version: after the drop HIP reports the old free again, so the figure says the failed
    /// size still fits and a rule that must shrink would stop after one 10% step, 0.7 GiB unused at margin 1024.
    #[test]
    fn retry_frac_steps_two_percent_unless_free_is_lower() {
        let total = 8 << 30;
        // 6 GiB free with a 1 GiB margin: 5/8 of the pool fits, further below the 2% step of 0.882.
        assert!((retry_frac(0.9, Some(6 << 30), 1 << 30, total) - 5.0 / 8.0).abs() < 1e-9);
        // Free below the margin asks for nothing.
        assert_eq!(retry_frac(0.5, Some(1 << 29), 1 << 30, total), 0.0);
        // A free figure that would grow the size, or only shrink it inside the 2% step, still gives up 2%.
        assert!((retry_frac(0.5, Some(8 << 30), 1 << 30, total) - 0.49).abs() < 1e-9);
        assert!((retry_frac(0.5, Some(5 << 30), 1 << 30, total) - 0.49).abs() < 1e-9);
        // No figure from the backend: the 2% step.
        assert!((retry_frac(0.5, None, 1 << 30, total) - 0.49).abs() < 1e-9);
    }

    #[test]
    fn swap_threshold_promotes_heat_sooner_but_still_needs_a_gain() {
        let (r, b) = (SWAP_RATIO_DEFAULT, SWAP_BIAS_DEFAULT);
        assert!(swap_wins(10.0, 6.0, r, b), "hot vs cold clear win");
        assert!(!swap_wins(6.0, 6.0, r, b), "equal heat does not churn");
        assert!(!swap_wins(7.0, 6.0, r, b), "small noisy gain stays below threshold");
        assert!(swap_wins(10.0, f32::NAN, r, b) == false, "non-finite scores never swap");
    }

    #[test]
    fn prefill_protect_blends_gently_and_preserves_hot_decode_counts() {
        let mut c = fake(1, 4, 2, None);
        // Hot decode experts 0 and 1, then a huge prompt hitting cold experts 2 and 3.
        c.counts = vec![40.0, 40.0, 0.0, 0.0];
        c.steady = 80.0;
        c.record_prompt(0, &[2, 2, 2, 2, 3, 3, 3, 3]);
        // Protected, the prompt adds at most 0.25 * steady; the layer is scaled back to steady, the decode set stays hotter.
        c.blend_prompt(true);
        let s: f32 = c.counts.iter().sum();
        assert!((s - 80.0).abs() < 1e-3 && c.counts[0] > 8.0 * c.counts[2] && c.counts[2] > 0.0, "{:?}", c.counts);
    }

    #[test]
    fn upload_klsb_expert_validates_slab_range_and_rejects_malformed_sidecar() {
        let dir = std::env::temp_dir().join(format!("strata-ec-klsb-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.gguf");
        let kpath = dir.join("model.klsb");
        crate::cpu_moe::klsb_test_util::make_moe_gguf(&path, 128, 128, 2, GgmlType::Q4_0, 2, GgmlType::Q4_0, 2);
        let mut g = crate::gguf::Gguf::open_plain(&path).unwrap();
        crate::cpu_moe::klsb_test_util::write_klsb_for_q4(
            &kpath, &g, &["blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"],
        );
        g.attach_klsb(&kpath).unwrap();
        let m = Model::load(&g).unwrap();
        let name = MATS[0];
        let entry_name = "blk.0.ffn_gate_exps.weight";
        let t = m.w.layer(0, name).unwrap().expert(0, 2);
        assert_eq!(t.ty, GgmlType::Q4_0);
        let mut mat = Mat { ty: t.ty, rows: t.rows, cols: t.cols, off: 0, bytes: t.data.len(), scale: t.scale, ..MAT_EMPTY };
        let need = klsb_side_need(&m, 0, name, &mat, 2).unwrap().expect("sidecar-backed experts");
        mat.side_idx_bytes = need.idx_bytes;
        mat.side_rec_cap = need.rec_cap;
        mat.side_blocks = need.blocks;
        mat.side_idx_off = 0;
        mat.side_rec_off = need.idx_bytes;
        let dst = Buf::new(0x10000, 1 << 20, ());
        let stub = StubPin::new(|_| Ok(false), vec![]);
        upload_klsb_expert_at(&m, &stub, 0, name, &mat, 0, 2, &dst, 0, need.idx_bytes).unwrap();
        upload_klsb_expert_at(&m, &stub, 0, name, &mat, 1, 2, &dst, 0, need.idx_bytes).unwrap();
        {
            let whole = m.w.layer(0, name).unwrap();
            let ks = m.klsb_slice(&whole).unwrap();
            let blocks = need.blocks as u64;
            KLSB_UPLOAD_CACHE.lock().unwrap().map.clear();
            let (a0, a1, idx0) = klsb_validated_upload(&ks, 0, blocks).unwrap();
            let (b0, b1, idx1) = klsb_validated_upload(&ks, 0, blocks).unwrap();
            assert_eq!((a0, a1), (b0, b1));
            assert!(Arc::ptr_eq(&idx0, &idx1), "second validation reuses the cached rebased index");
            assert_eq!(KLSB_UPLOAD_CACHE.lock().unwrap().map.len(), 1, "range cached once per expert");
        }

        let raw = std::fs::read(&kpath).unwrap();
        let k = g.klsb().unwrap();
        let e = k.get(entry_name).unwrap();
        let blocks = need.blocks as u64;
        let idx_at = |b: u64| {
            let off = e.idx_off as usize + b as usize * 8;
            u64::from_le_bytes(raw[off..off + 8].try_into().unwrap())
        };

        let mut bad = raw.clone();
        bad[e.rec_off as usize] ^= 1;
        let bad_path = dir.join("bad-framing.klsb");
        std::fs::write(&bad_path, &bad).unwrap();
        let mut gb = crate::gguf::Gguf::open_plain(&path).unwrap();
        gb.attach_klsb(&bad_path).unwrap();
        let mb = Model::load(&gb).unwrap();
        let err = upload_klsb_expert_at(&mb, &stub, 0, name, &mat, 0, 2, &dst, 0, need.idx_bytes).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("malformed record framing") && msg.contains(entry_name), "{msg}");

        let first_idx = idx_at(blocks);
        let mut bad = raw;
        let at = e.idx_off as usize + (blocks + 1) as usize * 8;
        bad[at..at + 8].copy_from_slice(&first_idx.to_le_bytes());
        let bad_path = dir.join("bad-index.klsb");
        std::fs::write(&bad_path, &bad).unwrap();
        let mut gb2 = crate::gguf::Gguf::open_plain(&path).unwrap();
        gb2.attach_klsb(&bad_path).unwrap();
        let mb2 = Model::load(&gb2).unwrap();
        let err = upload_klsb_expert_at(&mb2, &stub, 0, name, &mat, 1, 2, &dst, 0, need.idx_bytes).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("malformed") && msg.contains(entry_name), "{msg}");

        drop(mb2);
        drop(gb2);
        drop(mb);
        drop(gb);
        drop(m);
        drop(g);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn upload_klsb_v4_expert_and_dense_ranges_support_modes_and_reject_malformed() {
        let dir = std::env::temp_dir().join(format!("strata-ec-klsb-v4-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let name = MATS[0];
        let entry_name = "blk.0.ffn_gate_exps.weight";
        let dst = Buf::new(0x10000, 1 << 20, ());
        let stub = StubPin::new(|_| Ok(false), vec![]);
        for (ci, (bitmap, compact, force_w)) in [
            (false, false, Some(4u8)),
            (false, true, Some(4u8)),
            (true, false, Some(8u8)),
            (true, true, Some(4u8)),
        ].into_iter().enumerate() {
            let path = dir.join(format!("model-{ci}.gguf"));
            let kpath = dir.join(format!("model-{ci}.klsb"));
            crate::cpu_moe::klsb_test_util::make_moe_gguf(&path, 128, 128, 2, GgmlType::Q4_0, 2, GgmlType::Q4_0, 2);
            let mut g = crate::gguf::Gguf::open_plain(&path).unwrap();
            let names = ["blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"];
            super::klsb_v4_test::write_klsb_v4_for_q4(&kpath, &g, &names, bitmap, compact, force_w);
            g.attach_klsb(&kpath).unwrap();
            let m = Model::load(&g).unwrap();
            let t = m.w.layer(0, name).unwrap().expert(0, 2);
            let mut mat = Mat { ty: t.ty, rows: t.rows, cols: t.cols, off: 0, bytes: t.data.len(), scale: t.scale, ..MAT_EMPTY };
            let need = klsb_side_need(&m, 0, name, &mat, 2).unwrap().expect("v4 sidecar-backed experts");
            assert_eq!(need.version, 4);
            assert_eq!(need.idx_width, force_w.unwrap());
            assert_eq!(need.v4_bitmap, bitmap);
            assert_eq!(need.v4_compact, compact);
            let blocks = need.blocks;
            let width = need.idx_width as usize;
            assert_eq!(need.idx_bytes, blocks * width + width, "v4 upload index includes one sentinel entry");
            mat.side_idx_bytes = need.idx_bytes;
            mat.side_rec_cap = need.rec_cap;
            mat.side_blocks = need.blocks;
            mat.side_idx_off = 0;
            mat.side_rec_off = need.idx_bytes;
            upload_klsb_expert_at(&m, &stub, 0, name, &mat, 0, 2, &dst, 0, need.idx_bytes).unwrap();
            upload_klsb_expert_at(&m, &stub, 0, name, &mat, 1, 2, &dst, 0, need.idx_bytes).unwrap();

            // Whole-entry and unaligned block-crossing dense upload metadata.
            let whole = m.w.layer(0, name).unwrap();
            let ks = m.klsb_slice(&whole).unwrap();
            let dr = crate::expert_cache::klsb_dense_range(&ks, whole.rows, whole.cols).unwrap();
            assert_eq!(dr.version, 4);
            assert_eq!(dr.idx_width, need.idx_width);
            assert_eq!(dr.v4_bitmap_mode, bitmap);
            assert_eq!(dr.v4_compact_pool, compact);
            assert_eq!(dr.idx.len(), (ks.entry.nblocks as usize + 1) * width, "dense v4 idx carries sentinel");
            assert!(dr.q4_blocks.is_none(), "whole aligned entry uses the tensor Q4 buffer");
            let sub = crate::klsb::KlsbSlice {
                klsb: ks.klsb, entry: ks.entry, q4: ks.q4,
                elem_base: 3 * 128, // mid-block start, unaligned for v4 q0 derivation
            };
            let sr = crate::expert_cache::klsb_dense_range(&sub, 2, 128).unwrap();
            assert_eq!(sr.block_base, 1);
            assert_eq!(sr.n_elems, ks.entry.n_elems);
            if !bitmap {
                assert!(sr.q4_blocks.is_some(), "unaligned v4 q0 dense upload uploads block-aligned Q4_0 bytes");
            }

            // Corrupt an index entry inside expert 1's range: host validation rejects with context.
            let raw = std::fs::read(&kpath).unwrap();
            let k = g.klsb().unwrap();
            let e = k.get(entry_name).unwrap();
            let w = e.idx_width as usize;
            let idx_at = |b: u64| {
                let off = e.idx_off as usize + b as usize * w;
                if w == 4 { u32::from_le_bytes(raw[off..off + 4].try_into().unwrap()) as u64 }
                else { u64::from_le_bytes(raw[off..off + 8].try_into().unwrap()) }
            };
            let dup = idx_at(blocks as u64);
            let bad_at = e.idx_off as usize + (blocks + 1) * w;
            let mut bad = raw;
            if w == 4 { bad[bad_at..bad_at + 4].copy_from_slice(&(dup as u32).to_le_bytes()); }
            else { bad[bad_at..bad_at + 8].copy_from_slice(&dup.to_le_bytes()); }
            let bad_path = dir.join(format!("bad-{ci}.klsb"));
            std::fs::write(&bad_path, &bad).unwrap();
            let mut gb = crate::gguf::Gguf::open_plain(&path).unwrap();
            gb.attach_klsb(&bad_path).unwrap();
            let mb = Model::load(&gb).unwrap();
            let err = upload_klsb_expert_at(&mb, &stub, 0, name, &mat, 1, 2, &dst, 0, need.idx_bytes).unwrap_err();
            let msg = format!("{err:#}");
            assert!(msg.contains("malformed") && msg.contains(entry_name), "{msg}");
            drop(mb); drop(gb); drop(m); drop(g);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn klsb_v4_dense_attach_unaligned_slice_uses_block_aligned_q4_and_matches_cpu() {
        use crate::backend::{Backend, GpuTensor};
        // Vulkan sidecar attach is refused by default (Pass 58); this test exercises the
        // kernel bits directly, so opt into the lossy path explicitly for its duration.
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap();
        let had_lossy = std::env::var_os("STRATA_ALLOW_LOSSY_KLSB_VULKAN");
        // SAFETY: serialized by PREFILL_ENV_LOCK; restored at test end below.
        unsafe { std::env::set_var("STRATA_ALLOW_LOSSY_KLSB_VULKAN", "1") }
        let dir = std::env::temp_dir().join(format!("strata-ec-klsb-v4-dense-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.gguf");
        let kpath = dir.join("model.klsb");
        crate::cpu_moe::klsb_test_util::make_moe_gguf(&path, 128, 128, 2, GgmlType::Q4_0, 2, GgmlType::Q4_0, 2);
        let mut g = crate::gguf::Gguf::open_plain(&path).unwrap();
        let names = ["blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"];
        super::klsb_v4_test::write_klsb_v4_for_q4(&kpath, &g, &names, false, true, Some(4));
        g.attach_klsb(&kpath).unwrap();
        let m = Model::load(&g).unwrap();
        let whole = m.w.layer(0, MATS[0]).unwrap();
        let ks = m.klsb_slice(&whole).unwrap();
        let (elem_base, rows, cols) = (3 * 128u64, 2usize, 128usize);
        let elems = (rows * cols) as u64;
        let g0 = (elem_base / 32) as usize;
        let gn = (elems / 32) as usize;
        let q4_sub = ks.q4[g0 * 18..(g0 + gn) * 18].to_vec();
        let sub = crate::klsb::KlsbSlice { klsb: ks.klsb, entry: ks.entry, q4: ks.q4, elem_base };
        let up = crate::expert_cache::klsb_dense_range(&sub, rows, cols).unwrap();
        let rec_s = ks.klsb.rec_slice(ks.entry).unwrap();
        let rec = rec_s[up.rec_start..up.rec_end].to_vec();
        let mut bits = vec![0u16; elems as usize];
        ks.klsb.reconstruct_bf16_bits(ks.entry, ks.q4, elem_base, &mut bits);
        let weights: Vec<f32> = bits.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
        let scale = 0.5f32;
        let nt = 2usize;
        let x: Vec<f32> = (0..nt * cols).map(|i| ((i * 41 % 97) as f32 - 48.0) * 0.017).collect();
        let xr = crate::klsb::bf16_round_vec(&x[..cols]);
        let want: Vec<f32> = (0..rows).map(|r| crate::klsb::exact_dot_row(&weights[r * cols..(r + 1) * cols], &xr) * scale).collect();

        let mut tried = 0;
        let gpus: Vec<Box<dyn Backend>> = [
            crate::cuda::Gpu::new(0).ok().map(|x| Box::new(x) as Box<dyn Backend>),
            crate::vulkan::Vk::new(0).ok().map(|x| Box::new(x) as Box<dyn Backend>),
        ].into_iter().flatten().collect();
        for b in &gpus {
            tried += 1;
            assert!(b.supports_klsb());
            // Compressed dense matvec path with the uploaded block-aligned Q4_0 auxiliary buffer.
            let q4b = b.alloc(q4_sub.len()).unwrap(); b.htod(&q4_sub, &q4b, 0).unwrap();
            let recb = b.alloc(rec.len()).unwrap(); b.htod(&rec, &recb, 0).unwrap();
            let idxb = b.alloc(up.idx.len()).unwrap(); b.htod(&up.idx, &idxb, 0).unwrap();
            let q4a = b.alloc(up.q4_blocks.as_ref().unwrap().len()).unwrap();
            b.htod(up.q4_blocks.as_ref().unwrap(), &q4a, 0).unwrap();
            let mut gt = GpuTensor::new(GgmlType::Q4_0, rows, cols, q4b).with_scale(scale);
            gt.klsb = Some(KlsbSide {
                rec: recb, idx: idxb, elem_base: up.elem_base, block_base: up.block_base,
                version: up.version, idx_width: up.idx_width,
                v4_bitmap_mode: up.v4_bitmap_mode, v4_compact_pool: up.v4_compact_pool,
                n_elems: up.n_elems, q4_blocks: Some(q4a),
            });
            let xb = b.zeros::<f32>(nt * cols).unwrap(); b.put(&x, &xb, 0).unwrap();
            let yb = b.zeros::<f32>(nt * rows).unwrap();
            b.gemm_dense(&gt, nt, xb.addr(), cols, yb.addr(), rows, 0).unwrap();
            b.sync().unwrap();
            let got = b.get::<f32>(&yb, 0, nt * rows).unwrap();
            for t in 0..nt {
                let xt = crate::klsb::bf16_round_vec(&x[t * cols..(t + 1) * cols]);
                for r in 0..rows {
                    let w = crate::klsb::exact_dot_row(&weights[r * cols..(r + 1) * cols], &xt) * scale;
                    assert_eq!(got[t * rows + r].to_bits(), w.to_bits(), "{} v4 unaligned dense t={t} r={r}", b.name());
                }
            }
            let _ = &want;
            // Attach path (pure Q4_0 tensor, KS slice): uploads Q4 blocks and decodes when BF16 fits.
            let q4c = b.alloc(q4_sub.len()).unwrap(); b.htod(&q4_sub, &q4c, 0).unwrap();
            let mut gt2 = GpuTensor::new(GgmlType::Q4_0, rows, cols, q4c).with_scale(scale);
            b.attach_klsb(&mut gt2, &sub).unwrap();
            let xb2 = b.zeros::<f32>(nt * cols).unwrap(); b.put(&x, &xb2, 0).unwrap();
            let yb2 = b.zeros::<f32>(nt * rows).unwrap();
            b.gemm_dense(&gt2, nt, xb2.addr(), cols, yb2.addr(), rows, 0).unwrap();
            b.sync().unwrap();
            let got2 = b.get::<f32>(&yb2, 0, nt * rows).unwrap();
            for t in 0..nt {
                let xt = crate::klsb::bf16_round_vec(&x[t * cols..(t + 1) * cols]);
                for r in 0..rows {
                    let w = crate::klsb::exact_dot_row(&weights[r * cols..(r + 1) * cols], &xt) * scale;
                    assert_eq!(got2[t * rows + r].to_bits(), w.to_bits(), "{} v4 attached dense t={t} r={r}", b.name());
                }
            }
        }
        if tried == 0 { crate::say!("skipping KLSB v4 dense attach test: no GPU backend"); }
        match had_lossy {
            Some(v) => unsafe { std::env::set_var("STRATA_ALLOW_LOSSY_KLSB_VULKAN", v) },
            None => unsafe { std::env::remove_var("STRATA_ALLOW_LOSSY_KLSB_VULKAN") },
        }
        drop(gpus);
        drop(m); drop(g);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

//! Reuse exact BF16 weights for routed experts that miss the GPU. The cache belongs
//! to a single sidecar and stores unscaled bits, never activations or dot products.

use super::{Klsb, KlsbSlice, bf16_bits_to_f32, exact_tree};
use crate::model::Model;
use rayon::prelude::*;
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};
use std::time::Instant;

type Key = (usize, u64, usize);
type Slot = Arc<OnceLock<Box<[u16]>>>;

static FORCE_PRELOAD: LazyLock<bool> = LazyLock::new(|| {
    std::env::var("STRATA_KLSB_PRELOAD").as_deref() == Ok("1")
});

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub capacity_bytes: u64,
    pub resident_bytes: u64,
    pub pinned_bytes: u64,
    pub pinned_matrices: u64,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub admissions: u64,
    pub admission_deferred: u64,
    pub admission_rejected: u64,
    pub preloads: u64,
    pub preload_bytes: u64,
    pub matrix_fills: u64,
    pub matrix_fill_bytes: u64,
    pub bypass_rows: u64,
    pub bypass_calls: u64,
}

static G_CAPACITY: AtomicU64 = AtomicU64::new(0);
static G_RESIDENT: AtomicU64 = AtomicU64::new(0);
static G_PINNED_BYTES: AtomicU64 = AtomicU64::new(0);
static G_PINNED_MATRICES: AtomicU64 = AtomicU64::new(0);
static G_HITS: AtomicU64 = AtomicU64::new(0);
static G_MISSES: AtomicU64 = AtomicU64::new(0);
static G_EVICTIONS: AtomicU64 = AtomicU64::new(0);
static G_ADMISSIONS: AtomicU64 = AtomicU64::new(0);
static G_ADMISSION_DEFERRED: AtomicU64 = AtomicU64::new(0);
static G_ADMISSION_REJECTED: AtomicU64 = AtomicU64::new(0);
static G_PRELOADS: AtomicU64 = AtomicU64::new(0);
static G_PRELOAD_BYTES: AtomicU64 = AtomicU64::new(0);
static G_MATRIX_FILLS: AtomicU64 = AtomicU64::new(0);
static G_MATRIX_FILL_BYTES: AtomicU64 = AtomicU64::new(0);
static G_BYPASS_ROWS: AtomicU64 = AtomicU64::new(0);
static G_BYPASS_CALLS: AtomicU64 = AtomicU64::new(0);

#[inline]
fn bump(counter: &AtomicU64, n: u64) {
    if n != 0 {
        counter.fetch_add(n, Relaxed);
    }
}

#[inline]
fn drop_global(counter: &AtomicU64, n: u64) {
    if n != 0 {
        counter.fetch_sub(n, Relaxed);
    }
}

fn reset_global(capacity: u64) {
    for c in [
        &G_RESIDENT, &G_PINNED_BYTES, &G_PINNED_MATRICES, &G_HITS, &G_MISSES, &G_EVICTIONS,
        &G_ADMISSIONS, &G_ADMISSION_DEFERRED, &G_ADMISSION_REJECTED, &G_PRELOADS, &G_PRELOAD_BYTES,
        &G_MATRIX_FILLS, &G_MATRIX_FILL_BYTES, &G_BYPASS_ROWS, &G_BYPASS_CALLS,
    ] {
        c.store(0, Relaxed);
    }
    G_CAPACITY.store(capacity, Relaxed);
}

pub(crate) fn reset_cache_counters() {
    for c in [
        &G_HITS, &G_MISSES, &G_EVICTIONS, &G_ADMISSIONS, &G_ADMISSION_DEFERRED, &G_ADMISSION_REJECTED,
        &G_PRELOADS, &G_PRELOAD_BYTES, &G_MATRIX_FILLS, &G_MATRIX_FILL_BYTES, &G_BYPASS_ROWS,
        &G_BYPASS_CALLS,
    ] {
        c.store(0, Relaxed);
    }
}

pub(crate) fn cache_stats() -> CacheStats {
    CacheStats {
        capacity_bytes: G_CAPACITY.load(Relaxed),
        resident_bytes: G_RESIDENT.load(Relaxed),
        pinned_bytes: G_PINNED_BYTES.load(Relaxed),
        pinned_matrices: G_PINNED_MATRICES.load(Relaxed),
        hits: G_HITS.load(Relaxed),
        misses: G_MISSES.load(Relaxed),
        evictions: G_EVICTIONS.load(Relaxed),
        admissions: G_ADMISSIONS.load(Relaxed),
        admission_deferred: G_ADMISSION_DEFERRED.load(Relaxed),
        admission_rejected: G_ADMISSION_REJECTED.load(Relaxed),
        preloads: G_PRELOADS.load(Relaxed),
        preload_bytes: G_PRELOAD_BYTES.load(Relaxed),
        matrix_fills: G_MATRIX_FILLS.load(Relaxed),
        matrix_fill_bytes: G_MATRIX_FILL_BYTES.load(Relaxed),
        bypass_rows: G_BYPASS_ROWS.load(Relaxed),
        bypass_calls: G_BYPASS_CALLS.load(Relaxed),
    }
}

struct Entry {
    slot: Slot,
    referenced: bool,
    pinned: bool,
    heat: f32,
}

pub(super) struct Cache {
    capacity: usize,
    free: usize,
    slots: HashMap<Key, Entry>,
    clock: VecDeque<Key>,
    probation: HashMap<Key, u8>,
    stats: CacheStats,
}

impl Cache {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            free: capacity,
            slots: HashMap::new(),
            clock: VecDeque::new(),
            probation: HashMap::new(),
            stats: CacheStats { capacity_bytes: capacity as u64, ..CacheStats::default() },
        }
    }

    fn clear_probation(&mut self) {
        self.probation.clear();
    }

    fn clear_slots(&mut self) {
        self.slots.clear();
        self.clock.clear();
        self.probation.clear();
    }

    fn reconfigure(&mut self, capacity: usize) {
        self.clear_slots();
        self.capacity = capacity;
        self.free = capacity;
        self.stats = CacheStats { capacity_bytes: capacity as u64, ..CacheStats::default() };
        reset_global(capacity as u64);
    }

    fn disable(&mut self) {
        self.clear_slots();
        self.capacity = 0;
        self.free = 0;
        self.stats = CacheStats::default();
        reset_global(0);
    }

    #[inline]
    fn hit(&mut self, key: &Key) {
        self.stats.hits += 1;
        bump(&G_HITS, 1);
        if let Some(e) = self.slots.get_mut(key) {
            e.referenced = true;
            e.heat = (e.heat + 1.0).min(f32::MAX);
        }
    }

    #[inline]
    fn miss(&mut self) {
        self.stats.misses += 1;
        bump(&G_MISSES, 1);
    }

    #[inline]
    fn deferred(&mut self) {
        self.stats.admission_deferred += 1;
        bump(&G_ADMISSION_DEFERRED, 1);
    }

    #[inline]
    fn rejected(&mut self) {
        self.stats.admission_rejected += 1;
        bump(&G_ADMISSION_REJECTED, 1);
    }

    fn make_room(&mut self, bytes: usize) -> bool {
        if bytes > self.capacity {
            return false;
        }
        let mut tries = self.slots.len().saturating_mul(2).saturating_add(2);
        while self.free < bytes {
            if tries == 0 {
                return false;
            }
            tries -= 1;
            let Some(old) = self.clock.pop_front() else { return false };
            let Some(entry) = self.slots.get_mut(&old) else { continue };
            if entry.pinned {
                self.clock.push_back(old);
                continue;
            }
            if std::mem::take(&mut entry.referenced) || Arc::strong_count(&entry.slot) > 1 {
                self.clock.push_back(old);
            } else {
                let old_bytes = old.2.saturating_mul(2);
                self.slots.remove(&old);
                self.free += old_bytes;
                self.stats.evictions += 1;
                self.stats.resident_bytes = self.stats.resident_bytes.saturating_sub(old_bytes as u64);
                bump(&G_EVICTIONS, 1);
                drop_global(&G_RESIDENT, old_bytes as u64);
            }
        }
        true
    }

    fn insert(&mut self, key: Key, bytes: usize, pinned: bool, heat: f32, preload: bool) -> Slot {
        self.free -= bytes;
        self.clock.push_back(key);
        let slot = Arc::new(OnceLock::new());
        self.slots.insert(key, Entry { slot: slot.clone(), referenced: false, pinned, heat });
        self.stats.resident_bytes += bytes as u64;
        bump(&G_RESIDENT, bytes as u64);
        if pinned {
            self.stats.pinned_bytes += bytes as u64;
            self.stats.pinned_matrices += 1;
            bump(&G_PINNED_BYTES, bytes as u64);
            bump(&G_PINNED_MATRICES, 1);
        }
        if preload {
            self.stats.preloads += 1;
            self.stats.preload_bytes += bytes as u64;
            bump(&G_PRELOADS, 1);
            bump(&G_PRELOAD_BYTES, bytes as u64);
        } else {
            self.stats.admissions += 1;
            bump(&G_ADMISSIONS, 1);
        }
        slot
    }

    fn reserve(&mut self, key: Key) -> Option<Slot> {
        if self.capacity == 0 {
            return None;
        }
        if self.slots.contains_key(&key) {
            self.hit(&key);
            return self.slots.get(&key).map(|e| e.slot.clone());
        }
        self.miss();
        let bytes = key.2.checked_mul(2)?;
        if bytes > self.capacity {
            self.rejected();
            return None;
        }
        if self.probation.remove(&key).is_none() {
            self.probation.insert(key, 1);
            self.deferred();
            return None;
        }
        if !self.make_room(bytes) {
            self.rejected();
            return None;
        }
        Some(self.insert(key, bytes, false, 1.0, false))
    }

    fn preload_reserve(&mut self, key: Key, heat: f32) -> Option<Slot> {
        if self.capacity == 0 {
            return None;
        }
        if self.slots.contains_key(&key) {
            let bytes = key.2.saturating_mul(2) as u64;
            let entry = self.slots.get_mut(&key).unwrap();
            entry.referenced = true;
            entry.heat = entry.heat.max(heat);
            let slot = entry.slot.clone();
            if !entry.pinned {
                entry.pinned = true;
                self.stats.pinned_bytes += bytes;
                self.stats.pinned_matrices += 1;
                bump(&G_PINNED_BYTES, bytes);
                bump(&G_PINNED_MATRICES, 1);
            }
            return Some(slot);
        }
        let bytes = key.2.checked_mul(2)?;
        if bytes > self.capacity || !self.make_room(bytes) {
            self.rejected();
            return None;
        }
        Some(self.insert(key, bytes, true, heat, true))
    }

    #[cfg(test)]
    fn heat(&self, key: Key) -> Option<f32> {
        self.slots.get(&key).map(|e| e.heat)
    }
}

impl Klsb {
    /// Set once, before running the model. Zero keeps streaming all CPU rows.
    pub fn set_expert_cache(&self, bytes: usize) {
        if bytes > 0 {
            if let Some(cache) = self.experts.get() {
                cache.lock().unwrap().reconfigure(bytes);
            } else {
                reset_global(bytes as u64);
                let _ = self.experts.set(Mutex::new(Cache::new(bytes)));
            }
        } else if let Some(cache) = self.experts.get() {
            cache.lock().unwrap().disable();
        }
    }

    pub(crate) fn expert_cache_free(&self) -> usize {
        self.experts.get().map_or(0, |c| c.lock().unwrap().free)
    }
}

impl KlsbSlice<'_> {
    /// Read-ahead hint only. The decode/upload still validates every record.
    pub(crate) fn expert_records(&self, len: usize) -> Option<&[u8]> {
        let b0 = self.elem_base / 256;
        let b1 = self.elem_base.checked_add(len as u64)?.div_ceil(256);
        let start = self.klsb.idx_at(self.entry, b0)?;
        let end = if b1 == self.entry.nblocks { self.entry.rec_bytes }
            else { self.klsb.idx_at(self.entry, b1)? };
        if end.checked_sub(start)? > (b1 - b0).checked_mul(800)? { return None; }
        self.klsb.rec_slice(self.entry)?.get(usize::try_from(start).ok()?..usize::try_from(end).ok()?)
    }

    pub(crate) fn expert_cached(&self, len: usize) -> bool {
        let key = (self.q4.as_ptr() as usize, self.elem_base, len);
        self.klsb.experts.get().is_some_and(|c| c.lock().unwrap().slots.contains_key(&key))
    }

    /// `(ptr, len)` byte ranges of the sidecar record stream and index entries an expert matrix of `len`
    /// elements reads, for disk read-ahead. Both ranges include their neighbour on each side because
    /// validation checks the previous record at the first block and the next index entry at the last.
    pub(crate) fn expert_sidecar_ranges(&self, len: usize) -> Option<((usize, usize), (usize, usize))> {
        let rec = self.expert_records(len)?;
        let b0 = self.elem_base / 256;
        let b1 = self.elem_base.checked_add(len as u64)?.div_ceil(256);
        let idx = self.klsb.idx_slice(self.entry)?;
        let lo = b0.saturating_sub(1);
        let hi = b1.checked_add(1)?.min(self.entry.nblocks);
        let start = usize::try_from(lo.checked_mul(8)?).ok()?;
        let end = usize::try_from(hi.checked_mul(8)?).ok()?;
        let idx_s = idx.get(start..end)?;
        let mut rec_range = (rec.as_ptr() as usize, rec.len());
        if b0 > 0
            && let (Some(first), Some(prev)) = (self.klsb.idx_u64(self.entry, b0), self.klsb.idx_u64(self.entry, b0 - 1))
            && first.checked_sub(prev).is_some_and(|n| n <= 800)
            && let Some(end) = first.checked_add(rec.len() as u64)
            && let (Ok(a), Ok(b)) = (usize::try_from(prev), usize::try_from(end))
            && let Some(s) = self.klsb.rec_slice(self.entry)
            && let Some(r) = s.get(a..b)
        {
            rec_range = (r.as_ptr() as usize, r.len());
        }
        Some((rec_range, (idx_s.as_ptr() as usize, idx_s.len())))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RoutingProfile {
    pub n_layer: usize,
    pub n_expert: usize,
    pub counts: Vec<f32>,
}

impl RoutingProfile {
    pub(crate) fn parse(bytes: &[u8], n_layer: usize, n_expert: usize) -> Option<Self> {
        let count = n_layer.checked_mul(n_expert)?;
        if n_layer == 0 || n_expert == 0 || bytes.len() < count.checked_mul(4)? {
            return None;
        }
        let counts = bytes.chunks_exact(4).take(count)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        Some(Self { n_layer, n_expert, counts })
    }

    pub(crate) fn ranked(&self) -> Vec<(usize, usize, f32)> {
        let mut out = Vec::new();
        for il in 0..self.n_layer {
            for e in 0..self.n_expert {
                let count = self.counts[il * self.n_expert + e];
                if count.is_finite() && count > 0.0 {
                    out.push((il, e, count));
                }
            }
        }
        out.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)).then(a.1.cmp(&b.1)));
        out
    }
}

pub(crate) fn profile_path(m: &Model) -> PathBuf {
    let c = &m.cfg;
    crate::expert_cache::cache_dir().join(format!(
        "profile-{}-{}x{}-{n}.f32", c.arch, c.n_layer, c.n_expert, n = m.w.g.tensors.len()
    ))
}

pub(crate) fn profile_has_routing(m: &Model) -> bool {
    if std::env::var_os("STRATA_FIXED_EXPERTS").is_some() {
        return false;
    }
    let count = match m.cfg.n_layer.checked_mul(m.cfg.n_expert).and_then(|n| n.checked_mul(4)) {
        Some(n) => n,
        None => return false,
    };
    let Ok(bytes) = std::fs::read(profile_path(m)) else { return false };
    if bytes.len() < count { return false; }
    bytes.chunks_exact(4).take(m.cfg.n_layer * m.cfg.n_expert)
        .any(|b| { let v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]); v.is_finite() && v > 0.0 })
}

pub(crate) struct PreloadReport {
    pub path: PathBuf,
    pub experts: usize,
    pub matrices: usize,
    pub bytes: u64,
}

pub(crate) fn preload_from_profile(
    m: &Model,
    resident: Option<&dyn Fn(usize, usize) -> bool>,
) -> anyhow::Result<Option<PreloadReport>> {
    if std::env::var_os("STRATA_FIXED_EXPERTS").is_some() {
        return Ok(None);
    }
    let path = profile_path(m);
    let Ok(bytes) = std::fs::read(&path) else { return Ok(None) };
    let Some(profile) = RoutingProfile::parse(&bytes, m.cfg.n_layer, m.cfg.n_expert) else { return Ok(None) };
    preload_with_profile(m, &profile, path, resident)
}

pub(crate) fn preload_with_profile(
    m: &Model,
    profile: &RoutingProfile,
    path: PathBuf,
    resident: Option<&dyn Fn(usize, usize) -> bool>,
) -> anyhow::Result<Option<PreloadReport>> {
    let Some(side) = m.w.g.klsb() else { return Ok(None) };
    if side.expert_cache_free() == 0 {
        return Ok(None);
    }
    if let Some(cache) = side.experts.get() {
        cache.lock().unwrap().clear_probation();
    }
    let n_expert = m.cfg.n_expert;
    let before = side.expert_cache_free();
    // Cap the profile preload to a fraction of the cache. Pinning the hottest experts into 100% of
    // the cache leaves zero room for the second-touch dynamic admission path, so mid-tier experts
    // observed during the run can never be cached and every touch reconstructs from the sidecar.
    // STRATA_KLSB_PRELOAD_FRAC (0..=100, default 60) reserves the remainder for dynamic admission.
    let preload_frac: usize = std::env::var("STRATA_KLSB_PRELOAD_FRAC").ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(60)
        .clamp(0, 100);
    let preload_cap = before.saturating_mul(preload_frac) / 100;
    let mut mats = Vec::new();
    let mut experts = 0usize;
    'experts: for (il, e, heat) in profile.ranked() {
        if il >= m.cfg.n_layer || e >= n_expert || !m.cfg.is_moe_layer(il) {
            continue;
        }
        if resident.is_some_and(|f| f(il, e)) {
            continue;
        }
        let mut need = 0usize;
        let mut desc = Vec::new();
        for name in ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"] {
            let Ok(whole) = m.w.layer(il, name) else { continue };
            let t = whole.expert(e, n_expert);
            let Some(ks) = m.klsb_slice(&t) else { continue };
            let Some(len) = t.rows.checked_mul(t.cols) else { continue };
            if len == 0 {
                continue;
            }
            let Some(bytes) = len.checked_mul(2) else { continue };
            if !ks.expert_cached(len) {
                need = need.saturating_add(bytes);
            }
            desc.push((ks, len));
        }
        if desc.is_empty() {
            continue;
        }
        let used = before.saturating_sub(side.expert_cache_free());
        if need > side.expert_cache_free() || used.saturating_add(need) > preload_cap {
            break 'experts;
        }
        for (ks, len) in desc {
            let mat = Matrix::new_pinned(ks, len, heat);
            if !mat.admitted() {
                break 'experts;
            }
            mats.push(mat);
        }
        experts += 1;
    }
    let matrices = mats.len();
    if mats.is_empty() {
        return Ok(None);
    }
    fill_missing(mats.iter());
    let after = side.expert_cache_free();
    Ok(Some(PreloadReport { path, experts, matrices, bytes: before.saturating_sub(after) as u64 }))
}

pub(crate) struct Matrix<'a> {
    slice: KlsbSlice<'a>,
    len: usize,
    slot: Option<Slot>,
}

impl<'a> Matrix<'a> {
    pub(crate) fn new(slice: KlsbSlice<'a>, len: usize) -> Self {
        let key = (slice.q4.as_ptr() as usize, slice.elem_base, len);
        let slot = slice.klsb.experts.get().and_then(|cache| {
            let mut cache = cache.lock().unwrap();
            if *FORCE_PRELOAD && !cache.slots.contains_key(&key) {
                cache.preload_reserve(key, 0.0)
            } else {
                cache.reserve(key)
            }
        });
        Self { slice, len, slot }
    }

    pub(crate) fn new_pinned(slice: KlsbSlice<'a>, len: usize, heat: f32) -> Self {
        let key = (slice.q4.as_ptr() as usize, slice.elem_base, len);
        let slot = slice.klsb.experts.get().and_then(|cache| cache.lock().unwrap().preload_reserve(key, heat));
        Self { slice, len, slot }
    }

    pub(crate) fn admitted(&self) -> bool {
        self.slot.is_some()
    }

    pub(crate) fn cold(&self) -> bool {
        self.slot.as_ref().is_some_and(|s| s.get().is_none())
    }

    pub(crate) fn fill(&self) {
        let Some(slot) = &self.slot else { return };
        slot.get_or_init(|| {
            let s = &self.slice;
            assert!(s.elem_base.checked_add(self.len as u64).is_some_and(|e| e <= s.entry.n_elems));
            prefetch_expert(s, self.len);
            let t0 = Instant::now();
            let mut bits = vec![0u16; self.len];
            const CHUNK: usize = 4096;
            for (i, dst) in bits.chunks_mut(CHUNK).enumerate() {
                let base = s.elem_base + (i * CHUNK) as u64;
                s.klsb.reconstruct_bf16_bits(s.entry, s.q4, base, dst);
            }
            let elapsed = t0.elapsed();
            crate::model::klsb_prof::add_fill(self.len, elapsed);
            bump(&G_MATRIX_FILLS, 1);
            bump(&G_MATRIX_FILL_BYTES, self.len as u64);
            if let Some(cache) = s.klsb.experts.get() {
                let mut c = cache.lock().unwrap();
                c.stats.matrix_fills += 1;
                c.stats.matrix_fill_bytes += self.len as u64;
            }
            bits.into_boxed_slice()
        });
    }

    pub(crate) fn dot(&self, r: usize, cols: usize, xs: &[f32], stride: usize,
                      tokens: &[usize], out: &mut [f32], scale: f32) {
        self.dot_chunk(r, r + 1, cols, xs, stride, tokens, out, scale);
    }

    /// Rows r0..r1 of this matrix against the indexed tokens, resolving the tier matrix
    /// once for the whole chunk (tier audit #3/#5): the (Arc<Vec<u16>>, off) handle from
    /// tier_resolve is taken before the row loop and every row slices the identical
    /// resolved bytes; the bypass counters and the tier add_rows charge are bumped once
    /// per chunk, not per row. Row order, token order and per-dot bits are unchanged.
    /// out is [row][token], (r1 - r0) * tokens.len() long.
    pub(crate) fn dot_chunk(&self, r0: usize, r1: usize, cols: usize, xs: &[f32], stride: usize,
                            tokens: &[usize], out: &mut [f32], scale: f32) {
        let nrows = r1 - r0;
        assert_eq!(out.len(), nrows * tokens.len());
        let prof_t0 = crate::model::klsb_prof::enabled().then(std::time::Instant::now);
        let prof_elems = cols * tokens.len() * nrows;
        // Indexed access keeps the per-token bounds check; chunks_exact over the flat
        // range is the same slice when token indices are consecutive (the common case).
        let apply = |row: &[u16], out: &mut [f32]| {
            let first = tokens.first().copied().unwrap_or(0);
            let last = tokens.last().copied().unwrap_or(0);
            if last == first + tokens.len().saturating_sub(1) {
                for (v, x) in out.iter_mut().zip(xs[first * stride..].chunks_exact(stride).take(tokens.len())) {
                    *v = packed_dot(row, &x[..cols]) * scale;
                }
            } else {
                for (v, &t) in out.iter_mut().zip(tokens) {
                    *v = packed_dot(row, &xs[t * stride..t * stride + cols]) * scale;
                }
            }
        };
        if let Some(bits) = self.slot.as_ref().and_then(|s| s.get()) {
            for (i, r) in (r0..r1).enumerate() {
                apply(&bits[r * cols..(r + 1) * cols], &mut out[i * tokens.len()..(i + 1) * tokens.len()]);
            }
            if let Some(t0) = prof_t0 { crate::model::klsb_prof::add_moe_dot_packed(prof_elems, t0.elapsed()); }
            return;
        }
        bump(&G_BYPASS_ROWS, nrows as u64);
        bump(&G_BYPASS_CALLS, 1);
        if let Some(handle) = super::packed::tier_resolve(&self.slice, cols) {
            super::packed::add_rows(nrows * tokens.len());
            let gl = tokens.len();
            for (i, r) in (r0..r1).enumerate() {
                let out_i = &mut out[i * gl..(i + 1) * gl];
                if handle.with_row(r, cols, |row| apply(row, out_i)).is_none() {
                    self.slice.exact_dot_row_multi_bf16_indexed_stride(r, cols, xs, stride, tokens, out_i, scale);
                }
            }
            if let Some(t0) = prof_t0 { crate::model::klsb_prof::add_moe_dot_packed(prof_elems, t0.elapsed()); }
            return;
        }
        let gl = tokens.len();
        for (i, r) in (r0..r1).enumerate() {
            self.slice.exact_dot_row_multi_bf16_indexed_stride(r, cols, xs, stride, tokens, &mut out[i * gl..(i + 1) * gl], scale);
        }
        if let Some(t0) = prof_t0 { crate::model::klsb_prof::add_moe_dot_v4(prof_elems, t0.elapsed()); }
    }

    pub(crate) fn dot_flat(&self, r: usize, cols: usize, xs: &[f32], out: &mut [f32], scale: f32) {
        assert_eq!(xs.len(), out.len() * cols);
        self.dot_flat_chunk(r, r + 1, cols, xs, out, scale);
    }

    /// Rows r0..r1 against the flat [token][cols] activations, resolving the tier
    /// matrix once for the chunk (see dot_chunk). out is [row][token].
    pub(crate) fn dot_flat_chunk(&self, r0: usize, r1: usize, cols: usize, xs: &[f32], out: &mut [f32], scale: f32) {
        let nrows = r1 - r0;
        let ntok = xs.len() / cols;
        assert_eq!(out.len(), nrows * ntok);
        let prof_t0 = crate::model::klsb_prof::enabled().then(std::time::Instant::now);
        let prof_elems = cols * ntok * nrows;
        let apply = |row: &[u16], out: &mut [f32]| {
            for (v, x) in out.iter_mut().zip(xs.chunks_exact(cols)) {
                *v = packed_dot(row, x) * scale;
            }
        };
        if let Some(bits) = self.slot.as_ref().and_then(|s| s.get()) {
            for (i, r) in (r0..r1).enumerate() {
                apply(&bits[r * cols..(r + 1) * cols], &mut out[i * ntok..(i + 1) * ntok]);
            }
            if let Some(t0) = prof_t0 { crate::model::klsb_prof::add_moe_dot_packed(prof_elems, t0.elapsed()); }
            return;
        }
        bump(&G_BYPASS_ROWS, nrows as u64);
        bump(&G_BYPASS_CALLS, 1);
        if let Some(handle) = super::packed::tier_resolve(&self.slice, cols) {
            super::packed::add_rows(nrows * ntok);
            for (i, r) in (r0..r1).enumerate() {
                let out_i = &mut out[i * ntok..(i + 1) * ntok];
                if handle.with_row(r, cols, |row| apply(row, out_i)).is_none() {
                    self.slice.exact_dot_row_multi_bf16_flat(r, cols, xs, ntok, out_i, scale);
                }
            }
            if let Some(t0) = prof_t0 { crate::model::klsb_prof::add_moe_dot_packed(prof_elems, t0.elapsed()); }
            return;
        }
        for (i, r) in (r0..r1).enumerate() {
            self.slice.exact_dot_row_multi_bf16_flat(r, cols, xs, ntok, &mut out[i * ntok..(i + 1) * ntok], scale);
        }
        if let Some(t0) = prof_t0 { crate::model::klsb_prof::add_moe_dot_v4(prof_elems, t0.elapsed()); }
    }

    /// Deterministic probe of the reconstructed BF16 slot (the reconstruct / validated-cache path): hashes the
    /// first 8192 reconstructed words. `u64::MAX` when the slot is cold (not filled, e.g. the `--klsb-cache-mb 0`
    /// bypass path never populates it).
    pub(crate) fn probe_slot_hash(&self) -> u64 {
        let Some(bits) = self.slot.as_ref().and_then(|s| s.get()) else { return u64::MAX };
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &w in bits.iter().take(8192) {
            for i in 0..2 { h = (h ^ (((w as u64) >> (8 * i)) & 0xff)).wrapping_mul(0x0000_0100_0000_01b3); }
        }
        h
    }
}

/// Queue read-ahead ranges `(address, bytes)` to the shared background thread. PrefetchVirtualMemory stalls
/// the calling thread even for resident pages, so it stays off expert/staging workers; the bounded queue drops
/// batches when behind (hint semantics). Ranges must name bytes the caller is about to read, so the issued
/// reads are never wasted work.
pub(crate) fn prefetch_ranges(ranges: Vec<(usize, usize)>) {
    #[cfg(windows)]
    {
        use std::sync::{Mutex, OnceLock};
        if ranges.is_empty() { return; }
        static QUEUE: OnceLock<Mutex<crate::weights::Prefetch>> = OnceLock::new();
        let q = QUEUE.get_or_init(|| Mutex::new(crate::weights::Prefetch::start()));
        q.lock().unwrap().send(ranges);
    }
    #[cfg(not(windows))]
    {
        for (p, n) in ranges {
            if n > 0 {
                crate::weights::will_need(p, n);
            }
        }
    }
}

/// Completion-tracked background prefetch (decode audit #3): the CPU worker previously issued
/// `pre.send` with no completion signal and then faulted the same pages inline on the demand
/// path, racing its own prefetch. Tracked batches carry a ready flag the demand path waits on
/// (bounded, short) instead of faulting: the background thread issues the `will_need` reads and
/// flips the flag only after every range of the batch was issued. Demand batches are never
/// dropped; prediction batches share a bounded queue (32) that drops the OLDEST prediction
/// only (its flag flips to `dropped`, and a demand wait on it falls through immediately).
/// Read-ahead is a pure residency hint: identical bytes either way, timing only.
pub(crate) struct TrackedPrefetch {
    flag: std::sync::Arc<(std::sync::Mutex<u8>, std::sync::Condvar)>, // 0 pending, 1 ready, 2 dropped
}

static TRACKED_WAITS: AtomicU64 = AtomicU64::new(0);
static TRACKED_WAIT_US: AtomicU64 = AtomicU64::new(0);
static TRACKED_DROPPED_PRED: AtomicU64 = AtomicU64::new(0);
static TRACKED_ENQ_DEMAND: AtomicU64 = AtomicU64::new(0);
static TRACKED_ENQ_PRED: AtomicU64 = AtomicU64::new(0);

/// (waits that actually blocked, average blocked wait in us, predictions dropped-oldest,
/// demand batches enqueued, prediction batches enqueued).
pub(crate) fn tracked_prefetch_stats() -> (u64, u64, u64, u64, u64) {
    let waits = TRACKED_WAITS.load(Relaxed);
    (waits, TRACKED_WAIT_US.load(Relaxed) / waits.max(1), TRACKED_DROPPED_PRED.load(Relaxed),
     TRACKED_ENQ_DEMAND.load(Relaxed), TRACKED_ENQ_PRED.load(Relaxed))
}

impl TrackedPrefetch {
    /// Wait (bounded by `max`) for the background thread to issue this batch's reads.
    /// Returns true when ready; false on timeout or when the prediction was dropped,
    /// in which case the caller simply faults inline as before. Time actually blocked
    /// is charged to the ready-wait counters (only waits that observed `pending`).
    pub(crate) fn wait_tracked(&self, max: std::time::Duration) -> bool {
        let t0 = Instant::now();
        let mut waited = false;
        let mut st = self.flag.0.lock().unwrap_or_else(|e| e.into_inner());
        let ready = loop {
            match *st {
                1 => break true,
                2 => break false,
                _ => {}
            }
            let elapsed = t0.elapsed();
            if elapsed >= max { break false; }
            waited = true;
            let (g, _) = self.flag.1.wait_timeout(st, max - elapsed).unwrap_or_else(|e| e.into_inner());
            st = g;
        };
        if waited {
            TRACKED_WAITS.fetch_add(1, Relaxed);
            TRACKED_WAIT_US.fetch_add(t0.elapsed().as_micros() as u64, Relaxed);
        }
        ready
    }

    fn mark(&self, v: u8) {
        *self.flag.0.lock().unwrap_or_else(|e| e.into_inner()) = v;
        self.flag.1.notify_all();
    }
}

struct TrackedBatch {
    ranges: Vec<(usize, usize)>,
    token: TrackedPrefetch,
}

struct TrackedQueue {
    demand: VecDeque<TrackedBatch>,
    pred: VecDeque<TrackedBatch>,
}

static TRACKED_QUEUE: OnceLock<(Mutex<TrackedQueue>, std::sync::Condvar)> = OnceLock::new();

fn tracked_queue() -> &'static (Mutex<TrackedQueue>, std::sync::Condvar) {
    TRACKED_QUEUE.get_or_init(|| {
        // Dedicated read-ahead thread at BELOW_NORMAL priority: its `will_need` calls
        // (PrefetchVirtualMemory on Windows stalls the caller even for resident pages)
        // must never steal a core from the expert pool.
        let _ = std::thread::Builder::new().name("strata-tracked-prefetch".into()).spawn(|| {
            #[cfg(windows)]
            unsafe {
                #[link(name = "kernel32")]
                unsafe extern "system" {
                    fn GetCurrentThread() -> *mut core::ffi::c_void;
                    fn SetThreadPriority(thread: *mut core::ffi::c_void, priority: i32) -> i32;
                }
                let _ = SetThreadPriority(GetCurrentThread(), -1);
            }
            let (lock, cv) = tracked_queue();
            loop {
                let batch = {
                    let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
                    loop {
                        if let Some(b) = q.demand.pop_front() { break b; }
                        if let Some(b) = q.pred.pop_front() { break b; }
                        q = cv.wait(q).unwrap_or_else(|e| e.into_inner());
                    }
                };
                if crate::klsb::packed::pvm_enabled() {
                    for (p, n) in &batch.ranges {
                        if *n > 0 {
                            crate::weights::will_need(*p, *n);
                        }
                    }
                }
                batch.token.mark(1);
                crate::klsb::packed::note_pvm_batch(batch.ranges.len());
            }
        });
        (Mutex::new(TrackedQueue { demand: VecDeque::new(), pred: VecDeque::new() }), std::sync::Condvar::new())
    })
}

/// Enqueue a read-ahead batch with completion tracking. `demand` batches are never dropped
/// (they head the queue); prediction batches are bounded at 32 pending with drop-oldest.
pub(crate) fn tracked_prefetch_enqueue(ranges: Vec<(usize, usize)>, demand: bool) -> TrackedPrefetch {
    let token = TrackedPrefetch {
        flag: std::sync::Arc::new((std::sync::Mutex::new(if ranges.is_empty() { 1 } else { 0 }), std::sync::Condvar::new())),
    };
    if ranges.is_empty() {
        return token;
    }
    if demand {
        TRACKED_ENQ_DEMAND.fetch_add(1, Relaxed);
    } else {
        TRACKED_ENQ_PRED.fetch_add(1, Relaxed);
    }
    let (lock, cv) = tracked_queue();
    let mut dropped: Vec<TrackedPrefetch> = Vec::new();
    {
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        if demand {
            q.demand.push_back(TrackedBatch { ranges, token: TrackedPrefetch { flag: token.flag.clone() } });
        } else {
            while q.pred.len() >= 32 {
                match q.pred.pop_front() {
                    Some(old) => dropped.push(old.token),
                    None => break,
                }
            }
            q.pred.push_back(TrackedBatch { ranges, token: TrackedPrefetch { flag: token.flag.clone() } });
        }
    }
    for d in dropped {
        TRACKED_DROPPED_PRED.fetch_add(1, Relaxed);
        d.mark(2);
    }
    cv.notify_one();
    token
}

/// Warm idx+rec+Q4 for one expert matrix about to be reconstructed by `fill` (was rec-only: the idx and Q4
/// faults stayed on the reconstruction path, Pass 30).
fn prefetch_expert(s: &KlsbSlice<'_>, len: usize) {
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(3);
    if let Some(rec) = s.expert_records(len) {
        if !rec.is_empty() {
            ranges.push((rec.as_ptr() as usize, rec.len()));
        }
    }
    let (idx_s, _) = s.klsb.entry_slices_strict(s.entry);
    let wdt = s.entry.idx_width as usize;
    let blk0 = (s.elem_base / 256) as usize;
    let nblk = len / 256;
    if let Some(idx) = idx_s.get(blk0 * wdt..(blk0 + nblk) * wdt) {
        if !idx.is_empty() {
            ranges.push((idx.as_ptr() as usize, idx.len()));
        }
    }
    let q4_lo = ((s.elem_base / 32) * 18) as usize;
    let q4_hi = (((s.elem_base + len as u64) / 32) * 18) as usize;
    if let Some(q4) = s.q4.get(q4_lo..q4_hi) {
        if !q4.is_empty() {
            ranges.push((q4.as_ptr() as usize, q4.len()));
        }
    }
    prefetch_ranges(ranges);
}

pub(crate) fn fill_missing<'a, 'b: 'a>(matrices: impl Iterator<Item = &'a Matrix<'b>>) {
    let missing: Vec<_> = matrices.filter(|m| m.cold()).collect();
    if missing.len() == 1 {
        missing[0].fill();
    } else if !missing.is_empty() {
        missing.par_iter().for_each(|m| m.fill());
    }
}

pub(crate) fn packed_dot(row: &[u16], x: &[f32]) -> f32 {
    assert_eq!(row.len(), x.len());
    assert_eq!(row.len() % 32, 0);
    #[cfg(target_arch = "x86_64")]
    if super::has_klsb_avx2() {
        // SAFETY: lengths and CPU features checked above.
        return unsafe { packed_dot_avx2(row, x) };
    }
    let mut acc = [0f32; 32];
    for (w, a) in row.chunks_exact(32).zip(x.chunks_exact(32)) {
        for i in 0..32 { acc[i] += bf16_bits_to_f32(w[i]) * a[i]; }
    }
    exact_tree(&acc)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn packed_dot_avx2(row: &[u16], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let mut acc = [_mm256_setzero_ps(); 4];
        // O-CPUCACHE-002c (Pass 66): tile-ahead software prefetch of the weight stream a few 64 B lines ahead hides
        // the sequential-read latency of the row. A prefetch (`prefetcht1`) is a pure hint — it loads no register,
        // writes no memory, and branches nothing — so the accumulation tree, the lane order and the result bits are
        // byte-identical with or without it (F-LAM-A4-4: residency/state never selects math). The distance is a
        // compile-time constant (a per-call env read here would cost more than it saves on a per-row kernel);
        // out-of-range addresses are harmless (prefetch never faults).
        const AHEAD: usize = 512;
        for (w, a) in row.chunks_exact(32).zip(x.chunks_exact(32)) {
            _mm_prefetch(w.as_ptr().cast::<i8>().add(AHEAD), _MM_HINT_T1);
            let (w0, w1) = super::widen_bits16(_mm256_loadu_si256(w.as_ptr().cast()));
            let (w2, w3) = super::widen_bits16(_mm256_loadu_si256(w.as_ptr().add(16).cast()));
            for (i, v) in [w0, w1, w2, w3].into_iter().enumerate() {
                let product = _mm256_mul_ps(v, _mm256_loadu_ps(a.as_ptr().add(8 * i)));
                acc[i] = _mm256_add_ps(acc[i], product);
            }
        }
        let mut lanes = [0f32; 32];
        for (i, v) in acc.into_iter().enumerate() {
            _mm256_storeu_ps(lanes.as_mut_ptr().add(8 * i), v);
        }
        exact_tree(&lanes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_cache_keeps_in_flight_weights_and_reuses_hits() {
        let mut c = Cache::new(128);
        assert!(c.reserve((1, 0, 32)).is_none());
        assert_eq!(c.stats.admission_deferred, 1);
        let a = c.reserve((1, 0, 32)).unwrap();
        assert!(c.reserve((1, 0, 32)).is_some());
        assert_eq!(c.stats.hits, 1);
        assert_eq!(c.stats.admissions, 1);
        assert!(c.reserve((1, 32, 32)).is_none());
        assert_eq!(c.stats.admission_deferred, 2);
        let b = c.reserve((1, 32, 32)).unwrap();
        assert!(Arc::ptr_eq(&b, &c.reserve((1, 32, 32)).unwrap()));
        assert_eq!(c.stats.admissions, 2);
        assert_eq!(c.free, 0);
        assert!(c.reserve((2, 0, 32)).is_none());
        assert_eq!(c.stats.admission_deferred, 3);
        drop(b);
        let c2 = c.reserve((2, 0, 32)).unwrap();
        assert_eq!(c.stats.evictions, 1);
        assert_eq!(c.stats.resident_bytes, 128);
        assert_eq!(c.stats.admissions, 3);
        assert_eq!(c.free, 0);
        assert_eq!(c.slots.len(), 2);
        assert!(Arc::ptr_eq(&a, &c.reserve((1, 0, 32)).unwrap()));
        assert!(c.reserve((1, 0, 65)).is_none());
        assert!(c.stats.admission_rejected >= 1);
        assert_eq!(c.stats.resident_bytes, 128);
        assert!(c.heat((1, 0, 32)).unwrap() >= 2.0);
        assert!(Arc::ptr_eq(&c2, &c.reserve((2, 0, 32)).unwrap()));
    }

    #[test]
    fn probation_bypass_and_zero_capacity_do_not_materialize_once_off() {
        let mut c = Cache::new(256);
        assert!(c.reserve((9, 0, 32)).is_none());
        assert_eq!(c.stats.misses, 1);
        assert_eq!(c.stats.admission_deferred, 1);
        assert!(c.slots.is_empty());
        assert_eq!(c.stats.matrix_fills, 0);
        let mut off = Cache::new(0);
        assert!(off.reserve((9, 0, 32)).is_none());
        assert_eq!(off.stats.misses, 0);
        assert_eq!(off.free, 0);
    }

    #[test]
    fn pinned_profile_entries_are_not_evicted_and_preload_counts_bytes() {
        let mut c = Cache::new(128);
        let p = c.preload_reserve((1, 0, 32), 10.0).unwrap();
        assert!(c.reserve((1, 32, 32)).is_none());
        let a = c.reserve((1, 32, 32)).unwrap();
        assert_eq!(c.stats.preloads, 1);
        assert_eq!(c.stats.preload_bytes, 64);
        assert_eq!(c.stats.pinned_bytes, 64);
        assert_eq!(c.stats.admission_deferred, 1);
        assert!(c.reserve((2, 0, 32)).is_none());
        drop(a);
        let b = c.reserve((2, 0, 32)).unwrap();
        assert!(c.slots.contains_key(&(1, 0, 32)));
        assert!(!c.slots.contains_key(&(1, 32, 32)));
        assert!(c.slots.contains_key(&(2, 0, 32)));
        assert!(Arc::ptr_eq(&p, &c.preload_reserve((1, 0, 32), 5.0).unwrap()));
        assert_eq!(c.stats.preloads, 1);
        assert_eq!(c.stats.pinned_bytes, 64);
        assert_eq!(c.stats.hits, 0);
        assert_eq!(c.slots.len(), 2);
        assert_eq!(c.free, 0);
        drop(b);
    }

    #[test]
    fn routing_profile_orders_positive_counts_and_handles_bad_files() {
        let mut raw = Vec::new();
        for v in [0.0f32, 2.5, 10.0, 2.5, f32::NAN, -1.0] {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let p = RoutingProfile::parse(&raw, 2, 3).unwrap();
        let ranked = p.ranked();
        assert_eq!(ranked, vec![(0, 2, 10.0), (0, 1, 2.5), (1, 0, 2.5)]);
        assert!(RoutingProfile::parse(&raw[..20], 2, 3).is_none());
        assert!(RoutingProfile::parse(&raw, 0, 3).is_none());
    }

    fn test_model(tag: &str) -> (std::path::PathBuf, std::path::PathBuf, std::path::PathBuf, crate::gguf::Gguf) {
        use crate::cpu_moe::klsb_test_util;
        use crate::quant::GgmlType;
        let dir = std::env::temp_dir().join(format!("strata-klsb-experts-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.gguf");
        let kpath = dir.join("m.klsb");
        klsb_test_util::make_moe_gguf(&path, 256, 128, 4, GgmlType::Q4_0, 2, GgmlType::Q4_0, 2);
        let mut g = crate::gguf::Gguf::open(&path).unwrap();
        klsb_test_util::write_klsb_for_q4(&kpath, &g, &["blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"]);
        g.attach_klsb(&kpath).unwrap();
        (dir, path, kpath, g)
    }

    #[test]
    fn cold_row_tiled_dot_matches_cached_and_existing_bits() {
        let (dir, path, kpath, g) = test_model("parity");
        let m = Model::load(&g).unwrap();
        let t = m.w.layer(0, "ffn_gate_exps.weight").unwrap();
        let e = t.expert(2, 4);
        let Some(ks) = m.klsb_slice(&e) else { panic!("no klsb gate slice") };
        let cols = e.cols;
        let rows = e.rows;
        let len = rows * cols;
        let x0: Vec<f32> = (0..cols).map(|i| ((i * 17 + 3) % 89) as f32 / 44.0 - 1.0).collect();
        let x1: Vec<f32> = (0..cols).map(|i| ((i * 29 + 11) % 79) as f32 / 39.0 - 1.0).collect();
        let mut xb = vec![0f32; cols];
        let mut xb1 = vec![0f32; cols];
        crate::klsb::bf16_round_into(&x0, &mut xb);
        crate::klsb::bf16_round_into(&x1, &mut xb1);
        let mut want_single = vec![0f32; 1];
        ks.exact_dot_row_multi_bf16(0, cols, &[&xb], &mut want_single, e.scale);
        let mut want_pair = vec![0f32; 2];
        ks.exact_dot_row_multi_bf16(0, cols, &[&xb, &xb1], &mut want_pair, e.scale);
        let xflat = [xb.as_slice(), xb1.as_slice()].concat();

        reset_global(0);
        let cold = Matrix::new(ks, len);
        assert!(!cold.admitted());
        fill_missing(std::iter::once(&cold));
        assert_eq!(cache_stats().matrix_fills, 0);
        let mut out1 = vec![0f32; 1];
        cold.dot(0, cols, &xb, cols, &[0], &mut out1, e.scale);
        assert_eq!(out1[0].to_bits(), want_single[0].to_bits());
        let mut out2 = vec![0f32; 2];
        cold.dot_flat(0, cols, &xflat, &mut out2, e.scale);
        assert_eq!(out2[0].to_bits(), want_pair[0].to_bits());
        assert_eq!(out2[1].to_bits(), want_pair[1].to_bits());
        assert_eq!(cache_stats().matrix_fills, 0);
        assert_eq!(cache_stats().bypass_rows, 2);
        assert_eq!(cache_stats().resident_bytes, 0);

        g.klsb().unwrap().set_expert_cache(len * 2);
        let warm1 = Matrix::new(ks, len);
        assert!(!warm1.admitted());
        let warm2 = Matrix::new(ks, len);
        assert!(warm2.admitted());
        fill_missing(std::iter::once(&warm2));
        assert_eq!(cache_stats().matrix_fills, 1);
        assert_eq!(cache_stats().matrix_fill_bytes, len as u64);
        let _warm3 = Matrix::new(ks, len);
        let _warm4 = Matrix::new(ks, len);
        let mut got1 = vec![0f32; 1];
        warm2.dot(0, cols, &xb, cols, &[0], &mut got1, e.scale);
        assert_eq!(got1[0].to_bits(), want_single[0].to_bits());
        let mut got2 = vec![0f32; 2];
        warm2.dot_flat(0, cols, &xflat, &mut got2, e.scale);
        assert_eq!(got2[0].to_bits(), want_pair[0].to_bits());
        assert_eq!(got2[1].to_bits(), want_pair[1].to_bits());
        assert_eq!(cache_stats().admission_deferred, 1);
        assert_eq!(cache_stats().hits, 2);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&kpath);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn preload_profile_pins_hottest_fitting_experts() {
        let (dir, path, kpath, g) = test_model("preload");
        let m = Model::load(&g).unwrap();
        g.klsb().unwrap().set_expert_cache(256 * 128 * 2 * 3);
        let raw = [1.0f32, 0.0, 0.0, 9.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let profile = RoutingProfile::parse(&raw.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(), 1, 4).unwrap();
        let had_frac = std::env::var_os("STRATA_KLSB_PRELOAD_FRAC");
        unsafe { std::env::set_var("STRATA_KLSB_PRELOAD_FRAC", "100") };
        let report = preload_with_profile(&m, &profile, PathBuf::new(), None).unwrap().unwrap();
        match had_frac { Some(v) => unsafe { std::env::set_var("STRATA_KLSB_PRELOAD_FRAC", v) }, None => unsafe { std::env::remove_var("STRATA_KLSB_PRELOAD_FRAC") } }
        assert_eq!(report.experts, 1);
        assert_eq!(report.matrices, 3);
        let s = cache_stats();
        assert_eq!(s.preloads, 3);
        assert_eq!(s.pinned_matrices, 3);
        assert_eq!(s.matrix_fills, 3);
        assert_eq!(s.resident_bytes, (256 * 128 * 2 * 3) as u64);
        assert_eq!(s.pinned_bytes, s.resident_bytes);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&kpath);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn packed_dot_preserves_reference_order() {
        for cols in [32, 128, 256, 512, 2048, 8192] {
            let w: Vec<_> = (0..cols).map(|i| [0x3f80, 0xc232, 1, 0x8000, 0x5323, 0x807f, 0x3f81][i % 7]).collect();
            let wide: Vec<_> = w.iter().copied().map(bf16_bits_to_f32).collect();
            let x: Vec<_> = (0..cols).map(|i| super::super::bf16_round_f32((i as f32 - 73.0) * 0.0107)).collect();
            let reference = super::super::exact_dot_row_scalar(&wide, &x);
            assert_eq!(packed_dot(&w, &x).to_bits(), reference.to_bits());
        }
    }
}

#[cfg(test)]
mod expert_ram_bench {
    use super::*;
    use crate::gguf::Gguf;
    use std::time::Instant;

    /// Reviewer check 3: real v4 expert weights vs pure-RAM packed rows, cold-L3 working set
    /// (>25 MB), no per-row barriers. `STRATA_BENCH_KLSB`/`STRATA_BENCH_GGUF` required; `_IL`
    /// (default 20), `_EXPERTS` (default 16), `_REPS` (default 6) optional. Run the test exe
    /// directly with a process affinity mask to pin to P-cores.
    #[test]
    #[ignore]
    fn v4_vs_packed_ram() {
        let klsb_path = std::env::var("STRATA_BENCH_KLSB").expect("STRATA_BENCH_KLSB");
        let gguf_path = std::env::var("STRATA_BENCH_GGUF").expect("STRATA_BENCH_GGUF");
        let il: usize = std::env::var("STRATA_BENCH_IL").ok().and_then(|s| s.parse().ok()).unwrap_or(20);
        let n_exp: usize = std::env::var("STRATA_BENCH_EXPERTS").ok().and_then(|s| s.parse().ok()).unwrap_or(16);
        let reps: usize = std::env::var("STRATA_BENCH_REPS").ok().and_then(|s| s.parse().ok()).unwrap_or(6);
        let cols = 2048usize;
        let rows = 512usize;
        let name = format!("blk.{il}.ffn_gate_exps.weight");

        let k = Klsb::open(std::path::Path::new(&klsb_path)).unwrap();
        let g = Gguf::open(std::path::Path::new(&gguf_path)).unwrap();
        k.validate_against(&g).unwrap();
        let tensor = g.tensors.get(name.as_str()).unwrap_or_else(|| panic!("tensor {name} not found"));
        let q4 = g.bytes(tensor);
        let ks = KlsbSlice::resolve(&k, &g, q4).unwrap();

        let experts: Vec<usize> = (0..n_exp).map(|i| (37 + i * 97) % 256).collect();
        let subs: Vec<KlsbSlice> = experts.iter()
            .map(|&e| KlsbSlice { klsb: ks.klsb, entry: ks.entry, q4: ks.q4, elem_base: (e * rows * cols) as u64 })
            .collect();
        // Pure-RAM packed rows: reconstruct once (untimed); the timed loop never touches the mmap.
        let packed: Vec<Vec<u16>> = experts.iter().map(|&e| {
            let mut bits = vec![0u16; rows * cols];
            ks.klsb.reconstruct_bf16_bits(ks.entry, ks.q4, (e * rows * cols) as u64, &mut bits);
            bits
        }).collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i as u64).wrapping_mul(0x9e37_79b9) >> 40) as f32 / 1e6 - 500.0).collect();

        // Kernel-level parity on the first expert: the v4 fused kernel and packed_dot must agree bitwise.
        {
            let mut y = vec![0f32; rows];
            subs[0].exact_matvec(rows, cols, &x, &mut y, 1.0);
            for r in 0..rows {
                let p = packed_dot(&packed[0][r * cols..(r + 1) * cols], &x);
                assert_eq!(p.to_bits(), y[r].to_bits(), "v4 vs packed row {r}");
            }
            println!("parity: v4 == packed bitwise on {rows} rows");
        }

        println!(
            "bench ffn_gate_exps il={il} experts={n_exp} elems/expert={} packed {:.2} MB/expert reps={reps}",
            rows * cols,
            (rows * cols) as f64 * 2.0 / 1e6
        );
        for &t in &[1usize, 8, 12, 16, 20] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(t).build().unwrap();
            pool.install(|| {
                for s in &subs {
                    let mut y = vec![0f32; rows];
                    s.exact_matvec(rows, cols, &x, &mut y, 1.0);
                }
                for bits in &packed {
                    let mut acc = 0f32;
                    for r in 0..rows { acc += packed_dot(&bits[r * cols..(r + 1) * cols], &x); }
                    std::hint::black_box(acc);
                }
                let t0 = Instant::now();
                for _ in 0..reps {
                    subs.par_iter().for_each(|s| {
                        let mut y = vec![0f32; rows];
                        s.exact_matvec(rows, cols, &x, &mut y, 1.0);
                        std::hint::black_box(&y);
                    });
                }
                let v4 = t0.elapsed().as_secs_f64() / reps as f64 * 1e3;
                let t0 = Instant::now();
                for _ in 0..reps {
                    packed.par_iter().for_each(|bits| {
                        let mut acc = 0f32;
                        for r in 0..rows { acc += packed_dot(&bits[r * cols..(r + 1) * cols], &x); }
                        std::hint::black_box(acc);
                    });
                }
                let pk = t0.elapsed().as_secs_f64() / reps as f64 * 1e3;
                let elems = (n_exp * rows * cols) as f64;
                let v4_gs = elems / (v4 / 1e3) / 1e9;
                let pk_gs = elems / (pk / 1e3) / 1e9;
                println!(
                    "t={t:2}  v4! {v4:8.2} ms/rep {v4_gs:6.3} Gelem/s | packed {pk:8.2} ms/rep {pk_gs:6.3} Gelem/s {:5.1} GB/s(BF16) | packed {:.2}x faster",
                    pk_gs * 2.0,
                    v4 / pk
                );
            });
        }
    }
}

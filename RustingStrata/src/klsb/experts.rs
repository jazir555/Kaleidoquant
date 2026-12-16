//! Reuse exact BF16 weights for routed experts that miss the GPU. The cache belongs
//! to a single sidecar and stores unscaled bits, never activations or dot products.

use super::{Klsb, KlsbSlice, bf16_bits_to_f32, exact_tree};
use rayon::prelude::*;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, OnceLock};

// Whole Q4 tensor address, element offset within it, element count. The attached
// GGUF owns the mapping for the lifetime of this cache.
type Key = (usize, u64, usize);
type Slot = Arc<OnceLock<Box<[u16]>>>;

pub(super) struct Cache {
    capacity: usize,
    free: usize,
    slots: HashMap<Key, (Slot, bool)>,
    clock: VecDeque<Key>,
}

impl Cache {
    fn reserve(&mut self, key: Key) -> Option<Slot> {
        if let Some((slot, referenced)) = self.slots.get_mut(&key) {
            *referenced = true;
            return Some(slot.clone());
        }
        let bytes = key.2.checked_mul(2)?;
        if bytes > self.capacity { return None; }
        // Second chance. A matrix in a live batch cannot be evicted or counted
        // as free. If the batch is larger than the cache, stream the remainder.
        let mut tries = self.clock.len() * 2;
        while self.free < bytes {
            if tries == 0 { return None; }
            tries -= 1;
            let old = self.clock.pop_front()?;
            let (slot, referenced) = self.slots.get_mut(&old).unwrap();
            if std::mem::take(referenced) || Arc::strong_count(slot) > 1 {
                self.clock.push_back(old);
            } else {
                self.slots.remove(&old);
                self.free += old.2 * 2;
            }
        }
        self.free -= bytes;
        self.clock.push_back(key);
        let slot = Arc::new(OnceLock::new());
        self.slots.insert(key, (slot.clone(), false));
        Some(slot)
    }
}

impl Klsb {
    /// Set once, before running the model. Zero keeps streaming all CPU rows.
    pub fn set_expert_cache(&self, bytes: usize) {
        if bytes > 0 {
            self.experts.get_or_init(|| Mutex::new(Cache {
                capacity: bytes, free: bytes, slots: HashMap::new(), clock: VecDeque::new(),
            }));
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

pub(crate) struct Matrix<'a> {
    slice: KlsbSlice<'a>,
    len: usize,
    slot: Option<Slot>,
}

impl<'a> Matrix<'a> {
    pub(crate) fn new(slice: KlsbSlice<'a>, len: usize) -> Self {
        let key = (slice.q4.as_ptr() as usize, slice.elem_base, len);
        let slot = slice.klsb.experts.get().and_then(|cache| cache.lock().unwrap().reserve(key));
        Self { slice, len, slot }
    }

    pub(crate) fn cold(&self) -> bool {
        self.slot.as_ref().is_some_and(|s| s.get().is_none())
    }

    // Called before the broadcast to the row workers. Decode distinct matrices
    // concurrently, outside the cache lock. The existing decoder checks record
    // boundaries and bitmap lengths before the slot becomes visible.
    pub(crate) fn fill(&self) {
        let Some(slot) = &self.slot else { return };
        slot.get_or_init(|| {
            let s = &self.slice;
            assert!(s.elem_base.checked_add(self.len as u64).is_some_and(|e| e <= s.entry.n_elems));
            if let Some(rec) = s.expert_records(self.len) {
                prefetch_records(rec);
            }
            let mut bits = vec![0u16; self.len];
            const CHUNK: usize = 4096;
            let mut row = [0f32; CHUNK];
            for (i, dst) in bits.chunks_mut(CHUNK).enumerate() {
                let base = s.elem_base + (i * CHUNK) as u64;
                s.klsb.reconstruct_f32_cached(s.entry, s.q4, base, &mut row[..dst.len()]);
                for (d, a) in dst.iter_mut().zip(&row) { *d = (a.to_bits() >> 16) as u16; }
            }
            bits.into_boxed_slice()
        });
    }

    pub(crate) fn dot(&self, r: usize, cols: usize, xs: &[f32], stride: usize,
                      tokens: &[usize], out: &mut [f32], scale: f32) {
        let Some(bits) = self.slot.as_ref().and_then(|s| s.get()) else {
            return self.slice.exact_dot_row_multi_bf16_indexed_stride(r, cols, xs, stride, tokens, out, scale);
        };
        let row = &bits[r * cols..(r + 1) * cols];
        for (v, &t) in out.iter_mut().zip(tokens) {
            *v = packed_dot(row, &xs[t * stride..t * stride + cols]) * scale;
        }
    }

    pub(crate) fn dot_flat(&self, r: usize, cols: usize, xs: &[f32], out: &mut [f32], scale: f32) {
        assert_eq!(xs.len(), out.len() * cols);
        let Some(bits) = self.slot.as_ref().and_then(|s| s.get()) else {
            return self.slice.exact_dot_row_multi_bf16_flat(r, cols, xs, out.len(), out, scale);
        };
        let row = &bits[r * cols..(r + 1) * cols];
        for (v, x) in out.iter_mut().zip(xs.chunks_exact(cols)) {
            *v = packed_dot(row, x) * scale;
        }
    }
}

#[cfg(not(windows))]
fn prefetch_records(rec: &[u8]) {
    if !rec.is_empty() {
        crate::weights::will_need(rec.as_ptr() as usize, rec.len());
    }
}

#[cfg(windows)]
fn prefetch_records(rec: &[u8]) {
    use std::sync::{Mutex, OnceLock};
    if rec.is_empty() { return; }
    // PrefetchVirtualMemory stalls the calling thread even for resident pages, so keep it off the
    // expert worker: queue the record range to the shared background read-ahead thread instead.
    static QUEUE: OnceLock<Mutex<crate::weights::Prefetch>> = OnceLock::new();
    let q = QUEUE.get_or_init(|| Mutex::new(crate::weights::Prefetch::start()));
    q.lock().unwrap().send(vec![(rec.as_ptr() as usize, rec.len())]);
}

pub(crate) fn fill_missing<'a, 'b: 'a>(matrices: impl Iterator<Item = &'a Matrix<'b>>) {
    let missing: Vec<_> = matrices.filter(|m| m.cold()).collect();
    if missing.len() == 1 {
        missing[0].fill();
    } else if !missing.is_empty() {
        missing.par_iter().for_each(|m| m.fill());
    }
}

fn packed_dot(row: &[u16], x: &[f32]) -> f32 {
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
        for (w, a) in row.chunks_exact(32).zip(x.chunks_exact(32)) {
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
        let mut c = Cache { capacity: 128, free: 128, slots: HashMap::new(), clock: VecDeque::new() };
        let a = c.reserve((1, 0, 32)).unwrap();
        let b = c.reserve((1, 32, 32)).unwrap();
        assert!(Arc::ptr_eq(&a, &c.reserve((1, 0, 32)).unwrap()));
        assert!(c.reserve((2, 0, 32)).is_none());
        drop(b);
        assert!(c.reserve((2, 0, 32)).is_some());
        assert!(c.reserve((1, 0, 65)).is_none());
        assert_eq!(c.free, 0);
        assert_eq!(c.slots.len(), 2);
        assert!(Arc::ptr_eq(&a, &c.reserve((1, 0, 32)).unwrap()));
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

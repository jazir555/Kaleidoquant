//! Kaleidoscope KLSB v2 sidecar reader over a read-only memory map.

use anyhow::{Context, bail, ensure};
use memmap2::Mmap;
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::gguf::Gguf;

const MAGIC: &[u8; 4] = b"KLSB";
const VERSION: u32 = 2;
const HEADER_BYTES: usize = 20;
const BLOCK_ELEMS: u64 = 256;
const REC_FIXED: usize = 32 + 256;
const Q4_0_BLOCK_BYTES: usize = 18;
const Q4_0_ELEMS: u64 = 32;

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
}

struct SliceRange {
    start: usize,
    end: usize,
    entry: usize,
    row_bytes: u64,
}

pub struct Klsb {
    mmap: Mmap,
    entries: Vec<KlsbEntry>,
    by_name: HashMap<String, usize>,
    path: PathBuf,
    slices: std::sync::RwLock<Vec<SliceRange>>,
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

impl Klsb {
    pub fn open(path: &Path) -> anyhow::Result<Self> {
        let file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
        // Read-only map; the sidecar is not counted in `weights::MAPPED`.
        let mmap = unsafe { Mmap::map(&file) }.with_context(|| format!("mmap {}", path.display()))?;
        if mmap.len() < HEADER_BYTES {
            bail!("{}: truncated KLSB header", path.display());
        }
        let mut r = Reader { b: &mmap, p: 0 };
        if r.take(4)? != MAGIC {
            bail!("{}: not a KLSB file", path.display());
        }
        let ver = r.u32()?;
        ensure!(ver == VERSION, "{}: unsupported KLSB version {ver} (only v2 is supported)", path.display());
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
            let _f2 = r.u64()?;
            let _f3 = r.u64()?;
            let f4 = r.u64()?;
            let crc = r.u64()?;
            let name_bytes = r.take(name_len)?;
            let name = std::str::from_utf8(name_bytes)
                .with_context(|| format!("{}: KLSB entry {i}: invalid UTF-8 name", path.display()))?
                .to_owned();
            ensure!(!by_name.contains_key(&name), "{}: duplicate KLSB tensor {name}", path.display());
            let nblocks = (n_elems / BLOCK_ELEMS) + u64::from(n_elems % BLOCK_ELEMS != 0);
            let idx_bytes = nblocks.checked_mul(8).context("KLSB index size overflow")?;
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
            };
            by_name.insert(entry.name.clone(), entries.len());
            entries.push(entry);
        }
        Ok(Self { mmap, entries, by_name, path: path.to_path_buf(), slices: std::sync::RwLock::new(Vec::new()) })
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

    pub fn validate_against(&self, g: &Gguf) -> anyhow::Result<()> {
        let q4_count = g.tensors.values().filter(|t| t.ty == 2).count();
        ensure!(q4_count == self.entries.len(),
            "{}: KLSB has {} entries but the GGUF has {q4_count} Q4_0 tensors",
            self.path.display(), self.entries.len());
        let mut slices = Vec::with_capacity(self.entries.len());
        for (ei, e) in self.entries.iter().enumerate() {
            let t = g.tensors.get(&e.name)
                .with_context(|| format!("{}: KLSB tensor {} is not in the GGUF", self.path.display(), e.name))?;
            ensure!(t.ty == 2, "{}: KLSB tensor {}: GGUF type {} is not Q4_0 (2)", self.path.display(), e.name, t.ty);
            ensure!(t.dims == e.dims, "{}: KLSB tensor {}: dims {:?} != GGUF {:?}", self.path.display(), e.name, e.dims, t.dims);
            let prod = e.dims.iter().try_fold(1u64, |a, &d| a.checked_mul(d))
                .with_context(|| format!("{}: KLSB tensor {}: dims overflow", self.path.display(), e.name))?;
            ensure!(prod == e.n_elems, "{}: KLSB tensor {}: n_elems {} != product of dims {prod}", self.path.display(), e.name, e.n_elems);
            let want_blocks = (e.n_elems / BLOCK_ELEMS) + u64::from(e.n_elems % BLOCK_ELEMS != 0);
            ensure!(want_blocks == e.nblocks, "{}: KLSB tensor {}: nblocks {} != {want_blocks}", self.path.display(), e.name, e.nblocks);
            let idx_bytes = e.nblocks.checked_mul(8).context("KLSB index size overflow")?;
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

    /// Raw little-endian u64 index array of entry `e` (`nblocks * 8` bytes).
    pub fn idx_slice(&self, e: &KlsbEntry) -> Option<&[u8]> {
        let len = usize::try_from(e.nblocks.checked_mul(8)?).ok()?;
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

    pub fn block_offset(&self, e: &KlsbEntry, block: u64) -> Option<&[u8]> {
        if block >= e.nblocks {
            return None;
        }
        let cur = self.idx_at(e, block)?;
        let next = match block.checked_add(1) {
            Some(n) if n < e.nblocks => self.idx_at(e, n)?,
            _ => e.rec_bytes,
        };
        if cur > next || next > e.rec_bytes {
            return None;
        }
        let start = e.rec_off.checked_add(cur)?;
        let end = e.rec_off.checked_add(next)?;
        let start = usize::try_from(start).ok()?;
        let end = usize::try_from(end).ok()?;
        self.mmap.get(start..end)
    }

    pub fn reconstruct_bf16_bits(&self, e: &KlsbEntry, q4: &[u8], elem0: u64, out: &mut [u16]) {
        let len = match u64::try_from(out.len()) { Ok(n) => n, Err(_) => { out.fill(0); return; } };
        let Some(end) = elem0.checked_add(len) else { out.fill(0); return; };
        if end > e.n_elems {
            out.fill(0);
            return;
        }
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = self.reconstruct_one(e, q4, elem0 + i as u64).unwrap_or(0);
        }
    }

    pub fn reconstruct_f32(&self, e: &KlsbEntry, q4: &[u8], elem0: u64, out: &mut [f32]) {
        let len = match u64::try_from(out.len()) { Ok(n) => n, Err(_) => { out.fill(0.0); return; } };
        let Some(end) = elem0.checked_add(len) else { out.fill(0.0); return; };
        if end > e.n_elems {
            out.fill(0.0);
            return;
        }
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = bf16_bits_to_f32(self.reconstruct_one(e, q4, elem0 + i as u64).unwrap_or(0));
        }
    }

    /// `reconstruct_f32` with the 256-element sidecar record resolved once per block instead of once per element.
    pub fn reconstruct_f32_cached(&self, e: &KlsbEntry, q4: &[u8], elem0: u64, out: &mut [f32]) {
        let len = match u64::try_from(out.len()) { Ok(n) => n, Err(_) => { out.fill(0.0); return; } };
        let Some(end) = elem0.checked_add(len) else { out.fill(0.0); return; };
        if end > e.n_elems {
            out.fill(0.0);
            return;
        }
        let mut cached_blk = u64::MAX;
        let mut rec: &[u8] = &[];
        for (i, slot) in out.iter_mut().enumerate() {
            let elem = elem0 + i as u64;
            let blk = elem / BLOCK_ELEMS;
            if blk != cached_blk {
                cached_blk = blk;
                rec = self.block_offset(e, blk).unwrap_or(&[]);
            }
            *slot = bf16_bits_to_f32(self.reconstruct_one_rec(e, q4, elem, rec).unwrap_or(0));
        }
    }

    /// Exact scalar KLSB dot of the row at flat element `elem0` with activation `x`: BF16-round `x`,
    /// reconstruct the row's BF16 weights, accumulate in ascending 32-element lane order, and scale.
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
        let mut row = vec![0f32; cols];
        self.reconstruct_f32_cached(entry, q4_tensor, elem0, &mut row);
        let xr = bf16_round_vec(x);
        exact_dot_row(&row, &xr) * scale
    }

    fn idx_at(&self, e: &KlsbEntry, block: u64) -> Option<u64> {
        if block >= e.nblocks { return None; }
        let off = e.idx_off.checked_add(block.checked_mul(8)?)?;
        let off = usize::try_from(off).ok()?;
        let end = off.checked_add(8)?;
        let b = self.mmap.get(off..end)?;
        Some(u64::from_le_bytes(b.try_into().ok()?))
    }

    fn reconstruct_one(&self, e: &KlsbEntry, q4: &[u8], elem: u64) -> Option<u16> {
        let blk = elem / BLOCK_ELEMS;
        let rec = self.block_offset(e, blk)?;
        self.reconstruct_one_rec(e, q4, elem, rec)
    }

    fn reconstruct_one_rec(&self, _e: &KlsbEntry, q4: &[u8], elem: u64, rec: &[u8]) -> Option<u16> {
        let within = (elem % BLOCK_ELEMS) as usize;
        let gi = within / 32;
        let p = within % 32;
        let qblk = elem / Q4_0_ELEMS;
        let qoff = usize::try_from(qblk.checked_mul(Q4_0_BLOCK_BYTES as u64)?).ok()?;
        let qb = q4.get(qoff..qoff.checked_add(Q4_0_BLOCK_BYTES)?)?;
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

/// Round every activation to BF16 (RNE) and widen back to f32.
pub fn bf16_round_vec(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| bf16_round_f32(v)).collect()
}

/// Exact KLSB dot of one reconstructed BF16 weight row (f32-widened) with an already BF16-rounded activation.
/// 32 lane accumulators in ascending 32-element group order, then the fixed reference tree; no FMA.
pub fn exact_dot_row(row: &[f32], x_bf16: &[f32]) -> f32 {
    assert_eq!(row.len(), x_bf16.len());
    assert_eq!(row.len() % 32, 0, "KLSB rows are a multiple of 32 elements");
    let mut acc = [0f32; 32];
    for (wg, xg) in row.chunks_exact(32).zip(x_bf16.chunks_exact(32)) {
        for p in 0..32 {
            let m = wg[p] * xg[p];
            acc[p] = acc[p] + m;
        }
    }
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

/// A row-aligned tensor slice backed by a KLSB sidecar entry, plus the whole-tensor Q4 bytes and flat element base.
pub struct KlsbSlice<'a> {
    pub klsb: &'a Klsb,
    pub entry: &'a KlsbEntry,
    pub q4: &'a [u8],
    pub elem_base: u64,
}

impl<'a> KlsbSlice<'a> {
    pub fn resolve(klsb: &'a Klsb, g: &'a Gguf, data: &[u8]) -> Option<KlsbSlice<'a>> {
        let (entry, elem_base) = klsb.match_slice(data)?;
        let ti = g.tensors.get(&entry.name)?;
        let q4 = g.bytes(ti);
        Some(KlsbSlice { klsb, entry, q4, elem_base })
    }

    /// Reconstruct row `r` (0-based within this slice) of `cols` elements as exact BF16-widened f32 values.
    pub fn reconstruct_row_f32(&self, r: usize, cols: usize, out: &mut [f32]) {
        assert_eq!(out.len(), cols);
        let elem0 = self.elem_base + (r as u64) * (cols as u64);
        self.klsb.reconstruct_f32_cached(self.entry, self.q4, elem0, out);
    }

    /// Exact dot of row `r` with an activation already rounded to BF16.
    pub fn exact_dot_row_bf16(&self, r: usize, cols: usize, x_bf16: &[f32], scale: f32, wbuf: &mut [f32]) -> f32 {
        self.reconstruct_row_f32(r, cols, wbuf);
        exact_dot_row(wbuf, x_bf16) * scale
    }

    /// y[r] = exact_dot(row r, BF16-rounded x) * scale.
    pub fn exact_matvec(&self, rows: usize, cols: usize, x: &[f32], y: &mut [f32], scale: f32) {
        assert_eq!((x.len(), y.len()), (cols, rows));
        let xr = bf16_round_vec(x);
        y.par_chunks_mut(16).enumerate().for_each_init(|| vec![0f32; cols], |buf, (ci, ys)| {
            for (k, yv) in ys.iter_mut().enumerate() {
                let r = ci * 16 + k;
                self.reconstruct_row_f32(r, cols, buf);
                *yv = exact_dot_row(buf, &xr) * scale;
            }
        });
    }

    /// Exact matmul: out[t][r] = exact_dot(row r, BF16-rounded xs[t]) * scale; each weight row is reconstructed once.
    pub fn exact_matmul(&self, rows: usize, cols: usize, xs: &[&[f32]], scale: f32) -> Vec<Vec<f32>> {
        let n = xs.len();
        for x in xs { assert_eq!(x.len(), cols); }
        if n == 0 { return Vec::new(); }
        let xr: Vec<Vec<f32>> = xs.iter().map(|x| bf16_round_vec(x)).collect();
        let by_row: Vec<Vec<f32>> = (0..rows).into_par_iter().map_init(|| vec![0f32; cols], |buf, r| {
            self.reconstruct_row_f32(r, cols, buf);
            xr.iter().map(|x| exact_dot_row(buf, x) * scale).collect()
        }).collect();
        let mut ys = vec![vec![0f32; rows]; n];
        for (r, row) in by_row.iter().enumerate() {
            for t in 0..n { ys[t][r] = row[t]; }
        }
        ys
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn align_up(v: usize, a: usize) -> usize {
        v.div_ceil(a) * a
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
        k.validate_against(&g).unwrap();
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
}

//! Scalar CPU reference forward for the architectures in `config::arch`, one token at a time.
//! Mirrors llama.cpp `src/models/qwen35moe.cpp`; this is the correctness oracle, not the fast path.

use crate::config::{DFlashConfig, Eagle3Config, LayerKind, ModelConfig};
use crate::gguf::Gguf;
use crate::ops;
use crate::cpu_moe::{self, Q8K};

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod delta_avx2;
use std::cell::{OnceCell, RefCell};
use rayon::prelude::*;
use crate::weights::{Tensor, Weights};
use anyhow::Context;
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Lightweight exact-KLSB CPU profiling (`STRATA_KLSB_PROF=1`), off the hot path when disabled.
pub mod klsb_prof {
    use std::sync::LazyLock;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::time::Duration;

    static ENABLED: LazyLock<bool> = LazyLock::new(|| std::env::var("STRATA_KLSB_PROF").as_deref() == Ok("1"));
    #[inline]
    pub fn enabled() -> bool { *ENABLED }

    pub static DENSE_MV_CALLS: AtomicU64 = AtomicU64::new(0);
    pub static DENSE_MV_ROWS: AtomicU64 = AtomicU64::new(0);
    pub static DENSE_MV_ELEMS: AtomicU64 = AtomicU64::new(0);
    pub static DENSE_MV_NS: AtomicU64 = AtomicU64::new(0);
    pub static DENSE_MM_CALLS: AtomicU64 = AtomicU64::new(0);
    pub static DENSE_MM_TOKENS: AtomicU64 = AtomicU64::new(0);
    pub static DENSE_MM_ROWS: AtomicU64 = AtomicU64::new(0);
    pub static DENSE_MM_ELEMS: AtomicU64 = AtomicU64::new(0);
    pub static DENSE_MM_NS: AtomicU64 = AtomicU64::new(0);
    pub static RECONSTRUCT_ROWS: AtomicU64 = AtomicU64::new(0);
    pub static RECONSTRUCT_ELEMS: AtomicU64 = AtomicU64::new(0);
    pub static RECONSTRUCT_NS: AtomicU64 = AtomicU64::new(0);
    pub static MOE_CALLS: AtomicU64 = AtomicU64::new(0);
    pub static MOE_GROUPS: AtomicU64 = AtomicU64::new(0);
    pub static MOE_PAIRS: AtomicU64 = AtomicU64::new(0);
    pub static MOE_TOKENS: AtomicU64 = AtomicU64::new(0);
    pub static MOE_ROWS: AtomicU64 = AtomicU64::new(0);
    pub static MOE_ELEMS: AtomicU64 = AtomicU64::new(0);
    pub static MOE_NS: AtomicU64 = AtomicU64::new(0);
    pub static RECONSTRUCT_ROWS_MOE: AtomicU64 = AtomicU64::new(0);
    pub static RECONSTRUCT_ELEMS_MOE: AtomicU64 = AtomicU64::new(0);
    pub static RECONSTRUCT_NS_MOE: AtomicU64 = AtomicU64::new(0);
    pub static FILL_CALLS: AtomicU64 = AtomicU64::new(0);
    pub static FILL_ELEMS: AtomicU64 = AtomicU64::new(0);
    pub static FILL_NS: AtomicU64 = AtomicU64::new(0);
    pub static FILL_WALL_NS: AtomicU64 = AtomicU64::new(0);
    pub static MOE_DOT_NS: AtomicU64 = AtomicU64::new(0);
    pub static MOE_SPIN_NS: AtomicU64 = AtomicU64::new(0);
    pub static MOE_DOT_PACKED_NS: AtomicU64 = AtomicU64::new(0);
    pub static MOE_DOT_V4_NS: AtomicU64 = AtomicU64::new(0);
    pub static MOE_ELEMS_PACKED: AtomicU64 = AtomicU64::new(0);
    pub static MOE_ELEMS_V4: AtomicU64 = AtomicU64::new(0);
    pub static CPU_WALL_NS: AtomicU64 = AtomicU64::new(0);
    pub static CPU_BUSY_NS: AtomicU64 = AtomicU64::new(0);
    pub static SIDECAR_BYTES: AtomicU64 = AtomicU64::new(0);
    pub static CACHE_BUDGET_BYTES: AtomicU64 = AtomicU64::new(0);
    pub static THREADS_MAX: AtomicU64 = AtomicU64::new(0);

    #[inline] pub fn record_threads() { THREADS_MAX.fetch_max(rayon::current_num_threads().max(1) as u64, Relaxed); }
    #[inline] pub fn add_dense_mv(rows: usize, cols: usize, d: Duration) {
        DENSE_MV_CALLS.fetch_add(1, Relaxed);
        DENSE_MV_ROWS.fetch_add(rows as u64, Relaxed);
        DENSE_MV_ELEMS.fetch_add((rows * cols) as u64, Relaxed);
        DENSE_MV_NS.fetch_add(d.as_nanos() as u64, Relaxed);
        RECONSTRUCT_ROWS.fetch_add(rows as u64, Relaxed);
        RECONSTRUCT_ELEMS.fetch_add((rows * cols) as u64, Relaxed);
    }
    #[inline] pub fn add_dense_mm(rows: usize, cols: usize, tokens: usize, d: Duration) {
        DENSE_MM_CALLS.fetch_add(1, Relaxed);
        DENSE_MM_TOKENS.fetch_add(tokens as u64, Relaxed);
        DENSE_MM_ROWS.fetch_add(rows as u64, Relaxed);
        DENSE_MM_ELEMS.fetch_add((rows * cols * tokens) as u64, Relaxed);
        DENSE_MM_NS.fetch_add(d.as_nanos() as u64, Relaxed);
    }
    #[inline] pub fn add_reconstruct(rows: usize, elems: usize, d: Duration) {
        RECONSTRUCT_ROWS.fetch_add(rows as u64, Relaxed);
        RECONSTRUCT_ELEMS.fetch_add(elems as u64, Relaxed);
        RECONSTRUCT_NS.fetch_add(d.as_nanos() as u64, Relaxed);
    }
    #[inline] pub fn add_reconstruct_moe(rows: usize, elems: usize, d: Duration) {
        RECONSTRUCT_ROWS_MOE.fetch_add(rows as u64, Relaxed);
        RECONSTRUCT_ELEMS_MOE.fetch_add(elems as u64, Relaxed);
        RECONSTRUCT_NS_MOE.fetch_add(d.as_nanos() as u64, Relaxed);
    }
    #[inline] pub fn add_moe_call(groups: usize, pairs: usize, elems: u64, d: Duration) {
        MOE_CALLS.fetch_add(1, Relaxed);
        MOE_GROUPS.fetch_add(groups as u64, Relaxed);
        MOE_PAIRS.fetch_add(pairs as u64, Relaxed);
        MOE_TOKENS.fetch_add(pairs as u64, Relaxed);
        MOE_ELEMS.fetch_add(elems, Relaxed);
        MOE_NS.fetch_add(d.as_nanos() as u64, Relaxed);
    }
    #[inline] pub fn add_moe_rows(rows: usize) { MOE_ROWS.fetch_add(rows as u64, Relaxed); }
    #[inline] pub fn add_fill(elems: usize, d: Duration) {
        FILL_CALLS.fetch_add(1, Relaxed);
        FILL_ELEMS.fetch_add(elems as u64, Relaxed);
        FILL_NS.fetch_add(d.as_nanos() as u64, Relaxed);
    }
    #[inline] pub fn add_fill_wall(d: Duration) { FILL_WALL_NS.fetch_add(d.as_nanos() as u64, Relaxed); }
    #[inline] pub fn add_moe_dot(d: Duration) { MOE_DOT_NS.fetch_add(d.as_nanos() as u64, Relaxed); }
    #[inline] pub fn add_moe_spin(d: Duration) { MOE_SPIN_NS.fetch_add(d.as_nanos() as u64, Relaxed); }
    #[inline] pub fn add_moe_dot_packed(elems: usize, d: Duration) {
        MOE_DOT_PACKED_NS.fetch_add(d.as_nanos() as u64, Relaxed);
        MOE_ELEMS_PACKED.fetch_add(elems as u64, Relaxed);
    }
    #[inline] pub fn add_moe_dot_v4(elems: usize, d: Duration) {
        MOE_DOT_V4_NS.fetch_add(d.as_nanos() as u64, Relaxed);
        MOE_ELEMS_V4.fetch_add(elems as u64, Relaxed);
    }
    pub fn set_run(wall: Duration, busy: Duration) {
        CPU_WALL_NS.store(wall.as_nanos() as u64, Relaxed);
        CPU_BUSY_NS.store(busy.as_nanos() as u64, Relaxed);
    }
    pub fn set_klsb_context(sidecar_bytes: u64, cache_budget_bytes: u64) {
        SIDECAR_BYTES.store(sidecar_bytes, Relaxed);
        CACHE_BUDGET_BYTES.store(cache_budget_bytes, Relaxed);
    }
    fn shares() -> (f64, f64, f64) {
        let wall = CPU_WALL_NS.load(Relaxed);
        let exact = DENSE_MV_NS.load(Relaxed)
            .saturating_add(DENSE_MM_NS.load(Relaxed))
            .saturating_add(MOE_NS.load(Relaxed));
        let busy = CPU_BUSY_NS.load(Relaxed);
        if wall == 0 { return (0.0, 0.0, 0.0); }
        (exact as f64 / wall as f64, busy as f64 / wall as f64, wall as f64 / 1e6)
    }
    pub fn summary() -> String {
        let (exact_share, busy_share, wall_ms) = shares();
        let busy_ms = CPU_BUSY_NS.load(Relaxed) as f64 / 1e6;
        let wait_ms = (wall_ms - busy_ms).max(0.0);
        let cs = crate::klsb::experts::cache_stats();
        format!(
            "cpu_exact_share={:.1}% (dense+moe timers), cpu_busy_share={:.1}%, cpu wall_ms={:.1} busy_ms={:.1} wait_ms={:.1}, sidecar {} MiB, cache budget {} MiB, cache hits={} misses={} evictions={} preloads={}",
            100.0 * exact_share, 100.0 * busy_share, wall_ms, busy_ms, wait_ms,
            SIDECAR_BYTES.load(Relaxed) >> 20, CACHE_BUDGET_BYTES.load(Relaxed) >> 20,
            cs.hits, cs.misses, cs.evictions, cs.preloads,
        )
    }

    pub fn dump() -> String {
        let ms = |ns: u64| ns as f64 / 1e6;
        let wall_ms = CPU_WALL_NS.load(Relaxed) as f64 / 1e6;
        let busy_ms = CPU_BUSY_NS.load(Relaxed) as f64 / 1e6;
        let wait_ms = (wall_ms - busy_ms).max(0.0);
        let (exact_share, busy_share, _) = shares();
        let fill_ns = FILL_NS.load(Relaxed);
        let dense_mv_ns = DENSE_MV_NS.load(Relaxed);
        let dense_mm_ns = DENSE_MM_NS.load(Relaxed);
        let moe_ns = MOE_NS.load(Relaxed);
        let dot_ns = dense_mv_ns
            .saturating_add(dense_mm_ns.saturating_sub(fill_ns.min(dense_mm_ns)))
            .saturating_add(moe_ns);
        let reconstruct_ns = RECONSTRUCT_NS.load(Relaxed).saturating_add(RECONSTRUCT_NS_MOE.load(Relaxed));
        let cs = crate::klsb::experts::cache_stats();
        let threads_f = THREADS_MAX.load(Relaxed).max(1) as f64;
        let moe_dot_ms = ms(MOE_DOT_NS.load(Relaxed));
        let moe_spin_ms = ms(MOE_SPIN_NS.load(Relaxed));
        let moe_wall_ms = ms(moe_ns);
        let dot_pt = moe_dot_ms / threads_f;
        let spin_pt = moe_spin_ms / threads_f;
        let unaccounted_ms = moe_wall_ms - (dot_pt + spin_pt);
        let packed_ns = MOE_DOT_PACKED_NS.load(Relaxed);
        let v4_ns = MOE_DOT_V4_NS.load(Relaxed);
        let packed_elems = MOE_ELEMS_PACKED.load(Relaxed);
        let v4_elems = MOE_ELEMS_V4.load(Relaxed);
        let packed_gelem_s = if packed_ns > 0 { packed_elems as f64 / ((packed_ns as f64 / threads_f) / 1e9) / 1e9 } else { 0.0 };
        let v4_gelem_s = if v4_ns > 0 { v4_elems as f64 / ((v4_ns as f64 / threads_f) / 1e9) / 1e9 } else { 0.0 };
        let fill_wall_ms = ms(FILL_WALL_NS.load(Relaxed));
        let hit_rate = if cs.hits + cs.misses == 0 { 0.0 } else { cs.hits as f64 / (cs.hits + cs.misses) as f64 };
        format!(
            "klsb_prof enabled={} threads_max={}\n\
             dense_mv calls={} rows={} elems={} time_ms={:.3}\n\
             dense_mm calls={} tokens={} rows={} elems={} time_ms={:.3}\n\
             moe calls={} groups={} pairs={} rows={} elems={} time_ms={:.3}\n\
             reconstruct all_rows={} all_elems={} all_time_ms={:.3} | moe_rows={} moe_elems={} moe_time_ms={:.3}\n\
             fill calls={} elems={} time_ms={:.3}\n\
             moe busy-split dot_sum_ms={:.3} spin_sum_ms={:.3} dot_per_thread_ms={:.3} spin_per_thread_ms={:.3} unaccounted_ms={:.3}\n\
             moe dot-split packed_ns={} packed_elems={} packed_Gelem_s={:.3} | v4_ns={} v4_elems={} v4_Gelem_s={:.3}\n\
             fill wall_ms={:.3} fill_sum_ms={:.3} cache_hit_rate={:.4}\n\
             timers dot_ms={:.3} reconstruct_ms={:.3} fill_ms={:.3} exact_share={:.4} cpu_busy_share={:.4}\n\
             cpu wall_ms={:.3} busy_ms={:.3} wait_ms={:.3} sidecar_mb={} cache_budget_mb={} cache_hits={} cache_misses={}\n\
             cache evictions={} admissions={} admission_deferred={} admission_rejected={} preloads={} preload_mb={} matrix_fills={} fill_mb={} bypass_rows={} bypass_calls={} resident_mb={} pinned={} pinned_mb={} capacity_mb={}",
            *ENABLED, THREADS_MAX.load(Relaxed),
            DENSE_MV_CALLS.load(Relaxed), DENSE_MV_ROWS.load(Relaxed), DENSE_MV_ELEMS.load(Relaxed), ms(dense_mv_ns),
            DENSE_MM_CALLS.load(Relaxed), DENSE_MM_TOKENS.load(Relaxed), DENSE_MM_ROWS.load(Relaxed), DENSE_MM_ELEMS.load(Relaxed), ms(dense_mm_ns),
            MOE_CALLS.load(Relaxed), MOE_GROUPS.load(Relaxed), MOE_PAIRS.load(Relaxed), MOE_ROWS.load(Relaxed), MOE_ELEMS.load(Relaxed), ms(moe_ns),
            RECONSTRUCT_ROWS.load(Relaxed), RECONSTRUCT_ELEMS.load(Relaxed), ms(RECONSTRUCT_NS.load(Relaxed)),
            RECONSTRUCT_ROWS_MOE.load(Relaxed), RECONSTRUCT_ELEMS_MOE.load(Relaxed), ms(RECONSTRUCT_NS_MOE.load(Relaxed)),
            FILL_CALLS.load(Relaxed), FILL_ELEMS.load(Relaxed), ms(fill_ns),
            moe_dot_ms, moe_spin_ms, dot_pt, spin_pt, unaccounted_ms,
            packed_ns, packed_elems, packed_gelem_s, v4_ns, v4_elems, v4_gelem_s,
            fill_wall_ms, ms(fill_ns), hit_rate,
            ms(dot_ns), ms(reconstruct_ns), ms(fill_ns), exact_share, busy_share,
            wall_ms, busy_ms, wait_ms,
            SIDECAR_BYTES.load(Relaxed) >> 20, CACHE_BUDGET_BYTES.load(Relaxed) >> 20,
            cs.hits, cs.misses, cs.evictions, cs.admissions, cs.admission_deferred, cs.admission_rejected,
            cs.preloads, cs.preload_bytes >> 20, cs.matrix_fills, cs.matrix_fill_bytes >> 20, cs.bypass_rows,
            cs.bypass_calls, cs.resident_bytes >> 20, cs.pinned_matrices, cs.pinned_bytes >> 20, cs.capacity_bytes >> 20,
        )
    }
    pub fn print() { eprintln!("{}", dump()); }
    pub fn reset() {
        for c in [&DENSE_MV_CALLS, &DENSE_MV_ROWS, &DENSE_MV_ELEMS, &DENSE_MV_NS, &DENSE_MM_CALLS, &DENSE_MM_TOKENS,
                  &DENSE_MM_ROWS, &DENSE_MM_ELEMS, &DENSE_MM_NS, &RECONSTRUCT_ROWS, &RECONSTRUCT_ELEMS, &RECONSTRUCT_NS,
                  &MOE_CALLS, &MOE_GROUPS, &MOE_PAIRS, &MOE_TOKENS, &MOE_ROWS, &MOE_ELEMS, &MOE_NS,
                  &RECONSTRUCT_ROWS_MOE, &RECONSTRUCT_ELEMS_MOE, &RECONSTRUCT_NS_MOE, &FILL_CALLS, &FILL_ELEMS, &FILL_NS,
                  &FILL_WALL_NS, &MOE_DOT_NS, &MOE_SPIN_NS,
                  &MOE_DOT_PACKED_NS, &MOE_DOT_V4_NS, &MOE_ELEMS_PACKED, &MOE_ELEMS_V4,
                  &CPU_WALL_NS, &CPU_BUSY_NS, &SIDECAR_BYTES, &CACHE_BUDGET_BYTES, &THREADS_MAX] {
            c.store(0, Relaxed);
        }
        crate::klsb::experts::reset_cache_counters();
    }
}

pub fn klsb_prof_dump() -> String { klsb_prof::dump() }
pub fn klsb_prof_print() { klsb_prof::print(); }
pub fn klsb_prof_reset() { klsb_prof::reset(); }
pub fn klsb_prof_summary() -> String { klsb_prof::summary() }
pub fn klsb_prof_set_run(wall: std::time::Duration, busy: std::time::Duration) { klsb_prof::set_run(wall, busy); }
pub fn klsb_prof_set_klsb_context(sidecar_bytes: u64, cache_budget_bytes: u64) { klsb_prof::set_klsb_context(sidecar_bytes, cache_budget_bytes); }

pub use crate::klsb::experts::CacheStats as KlsbCacheStats;
pub fn klsb_cache_stats() -> KlsbCacheStats { crate::klsb::experts::cache_stats() }
pub fn klsb_cache_stats_reset() { crate::klsb::experts::reset_cache_counters(); }
pub fn klsb_profile_path(m: &Model) -> std::path::PathBuf { crate::klsb::experts::profile_path(m) }
pub fn klsb_profile_has_routing(m: &Model) -> bool { crate::klsb::experts::profile_has_routing(m) }
pub fn klsb_preload_profile(m: &Model, resident: Option<&dyn Fn(usize, usize) -> bool>) -> anyhow::Result<Option<String>> {
    let Some(report) = crate::klsb::experts::preload_from_profile(m, resident)? else { return Ok(None) };
    Ok(Some(format!(
        "KLSB: preloaded {} experts ({} matrices, {} MiB) from routing profile {}",
        report.experts, report.matrices, report.bytes >> 20, report.path.display()
    )))
}

#[inline]
fn bf16_round_into(src: &[f32], dst: &mut [f32]) {
    crate::klsb::bf16_round_into(src, dst);
}

struct SendPtr<T>(*mut T);
impl<T> Copy for SendPtr<T> {}
impl<T> Clone for SendPtr<T> { fn clone(&self) -> Self { *self } }
unsafe impl<T: Send> Send for SendPtr<T> {}
unsafe impl<T: Send> Sync for SendPtr<T> {}
impl<T> SendPtr<T> {
    #[inline]
    unsafe fn write_at(&self, i: usize, v: T) { unsafe { *self.0.add(i) = v; } }
}

struct OutPtrs(Vec<*mut f32>);
unsafe impl Send for OutPtrs {}
unsafe impl Sync for OutPtrs {}
impl OutPtrs {
    #[inline]
    unsafe fn write_at(&self, t: usize, r: usize, v: f32) { unsafe { *self.0[t].add(r) = v; } }
}

thread_local! {
    static KLSB_MM_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Exact KLSB matmul, each weight row's sidecar/Q4 blocks decoded once and dotted against every
/// token activation directly (no reconstructed row buffer). `fill_xr` fills n * cols BF16-rounded
/// token activations; `write(t, r, v)` stores the result.
fn klsb_matmul_core<F: FnOnce(&mut [f32]), W: Fn(usize, usize, f32) + Sync>(
    ks: &crate::klsb::KlsbSlice, rows: usize, cols: usize, n: usize, scale: f32, fill_xr: F, write: W,
) {
    if n == 0 || rows == 0 || cols == 0 { return; }
    assert!(n >= 2, "single-token exact matmul uses exact_matvec");
    let prof = klsb_prof::enabled();
    if prof { klsb_prof::record_threads(); }
    KLSB_MM_SCRATCH.with(|cell| {
        let mut xr_guard = cell.borrow_mut();
        xr_guard.resize(n * cols, 0.0);
        let fill_t0 = prof.then(std::time::Instant::now);
        fill_xr(&mut xr_guard[..]);
        if let Some(t0) = fill_t0 { klsb_prof::add_fill(n * cols, t0.elapsed()); }
        let xr: &[f32] = &xr_guard[..];
        let block = if n >= 8 { 16usize } else { 32usize };
        let nblocks = rows.div_ceil(block);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let threads = rayon::current_num_threads().max(1);
        let write = &write;
        (0..threads).into_par_iter().for_each(|_| {
            let mut row_out = vec![0f32; n];
            loop {
                let b = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if b >= nblocks { break; }
                let r0 = b * block;
                let r1 = (r0 + block).min(rows);
                if prof {
                    for r in r0..r1 {
                        let tr = std::time::Instant::now();
                        ks.exact_dot_row_multi_bf16_flat(r, cols, xr, n, &mut row_out, scale);
                        klsb_prof::add_reconstruct(1, cols, tr.elapsed());
                        for t in 0..n { write(t, r, row_out[t]); }
                    }
                } else {
                    for r in r0..r1 {
                        ks.exact_dot_row_multi_bf16_flat(r, cols, xr, n, &mut row_out, scale);
                        for t in 0..n { write(t, r, row_out[t]); }
                    }
                }
            }
        });
    });
}

/// Exact KLSB matmul into a flat token-major buffer `out[t * rows + r]`.
fn klsb_matmul_with<F: FnOnce(&mut [f32])>(
    ks: &crate::klsb::KlsbSlice, rows: usize, cols: usize, n: usize, scale: f32, out: &mut [f32], fill_xr: F,
) {
    assert_eq!(out.len(), n * rows);
    let op = SendPtr(out.as_mut_ptr());
    klsb_matmul_core(ks, rows, cols, n, scale, fill_xr, move |t, r, v| unsafe { op.write_at(t * rows + r, v) });
}

/// Exact KLSB matmul directly into token-major `Vec<Vec<f32>>` rows, without a flat temporary or transpose.
fn klsb_matmul_vecs<F: FnOnce(&mut [f32])>(
    ks: &crate::klsb::KlsbSlice, rows: usize, cols: usize, n: usize, scale: f32, out: &mut [Vec<f32>], fill_xr: F,
) {
    assert_eq!(out.len(), n);
    for o in out.iter() { assert_eq!(o.len(), rows); }
    let op = OutPtrs(out.iter_mut().map(|v| v.as_mut_ptr()).collect());
    klsb_matmul_core(ks, rows, cols, n, scale, fill_xr, move |t, r, v| unsafe { op.write_at(t, r, v) });
}

/// Canonical BF16 mode (EXACTNESS.md §2.6): native BF16 tensors run through the identical
/// canonical numerics as KLSB-sourced tensors (BF16-rounded activations, 32-lane tree, rn ops),
/// differing only in weight provenance. Opt-in via `STRATA_CANONICAL_BF16=1` (any value but
/// unset/`0`); read per call so tests can toggle it.
pub(crate) fn canonical_bf16_asked() -> bool {
    std::env::var_os("STRATA_CANONICAL_BF16").is_some_and(|v| v != "0")
}

fn klsb_matmul_flat(ks: &crate::klsb::KlsbSlice, rows: usize, cols: usize, xflat: &[f32], n: usize, scale: f32, out: &mut [f32]) {
    assert_eq!(xflat.len(), n * cols);
    assert_eq!(out.len(), n * rows);
    if n == 0 || rows == 0 || cols == 0 { return; }
    if n == 1 {
        ks.exact_matvec(rows, cols, xflat, out, scale);
        return;
    }
    klsb_matmul_with(ks, rows, cols, n, scale, out, |xr| {
        for t in 0..n { bf16_round_into(&xflat[t * cols..(t + 1) * cols], &mut xr[t * cols..(t + 1) * cols]); }
    });
}

#[derive(Clone)]
pub struct LoraEntry {
    pub rank: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    pub n_expert: usize,
    pub a: Vec<Vec<f32>>,
    pub b: Vec<Vec<f32>>,
}

#[derive(Clone)]
pub struct Lora {
    pub scale: f32,
    pub alpha: f32,
    pub entries: HashMap<String, LoraEntry>,
}

/// Bounded exact f32 row cache for the Qwen4Exp PLE table. KLSB rows are reconstructed as exact BF16-widened f32
/// and every backing format is cached by its exact output bits, so a cache hit is bit-identical to a fresh read.
pub mod ple_cache {
    use std::collections::{BTreeMap, HashMap};

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Stats {
        pub budget_bytes: usize,
        pub resident_bytes: usize,
        pub entries: usize,
        pub hits: u64,
        pub misses: u64,
        pub evictions: u64,
        pub inserts: u64,
        pub bypassed: u64,
        pub prefetch_calls: u64,
        pub prefetch_rows: u64,
        pub prefetch_hits: u64,
        pub prefetch_inserted: u64,
        pub prefetch_evictions: u64,
    }

    struct Entry { row: Vec<f32>, stamp: u64, bytes: usize }

    /// LRU row store keyed by `(table address, row index)`, bounded by `budget_bytes` of cached f32 payload.
    pub(super) struct RowCache {
        budget_bytes: usize,
        used_bytes: usize,
        entries: HashMap<(usize, u64), Entry>,
        order: BTreeMap<u64, (usize, u64)>,
        clock: u64,
        pub(super) stats: Stats,
    }

    impl RowCache {
        pub fn new(budget_bytes: usize) -> Self {
            Self {
                budget_bytes,
                used_bytes: 0,
                entries: HashMap::new(),
                order: BTreeMap::new(),
                clock: 0,
                stats: Stats { budget_bytes, ..Default::default() },
            }
        }

        pub fn stats(&self) -> Stats {
            Stats { resident_bytes: self.used_bytes, entries: self.entries.len(), ..self.stats }
        }

        pub fn set_budget(&mut self, budget_bytes: usize) {
            self.budget_bytes = budget_bytes;
            self.stats.budget_bytes = budget_bytes;
            while self.used_bytes > self.budget_bytes {
                let Some((&stamp, &key)) = self.order.iter().next() else { break; };
                self.order.remove(&stamp);
                if let Some(e) = self.entries.remove(&key) {
                    self.used_bytes = self.used_bytes.saturating_sub(e.bytes);
                    self.stats.evictions += 1;
                }
            }
        }

        pub fn is_cached(&self, table: usize, r: u64) -> bool {
            self.entries.contains_key(&(table, r))
        }

        /// Borrow a resident row without touching hit/miss counters (used to feed the pinned tier).
        pub fn peek(&self, table: usize, r: u64) -> Option<&[f32]> {
            self.entries.get(&(table, r)).map(|e| e.row.as_slice())
        }

        /// Snapshot resident rows in LRU order (oldest first) for migrating them into the pinned tier.
        pub fn snapshot_lru(&self) -> Vec<(usize, u64, Vec<f32>)> {
            self.order.values().filter_map(|&key| self.entries.get(&key).map(|e| (key.0, key.1, e.row.clone()))).collect()
        }

        /// Copy a resident row into `out`; returns false on a miss. Hits and misses are counted only when enabled.
        pub fn get(&mut self, table: usize, r: u64, out: &mut [f32]) -> bool {
            if self.budget_bytes == 0 { return false; }
            let key = (table, r);
            let Some(entry) = self.entries.get(&key) else {
                self.stats.misses += 1;
                return false;
            };
            if entry.row.len() != out.len() {
                self.stats.misses += 1;
                return false;
            }
            out.copy_from_slice(&entry.row);
            let old = entry.stamp;
            self.order.remove(&old);
            self.clock += 1;
            let stamp = self.clock;
            if let Some(entry) = self.entries.get_mut(&key) { entry.stamp = stamp; }
            self.order.insert(stamp, key);
            self.stats.hits += 1;
            true
        }

        /// Insert a row, evicting least-recently-used entries until it fits. Returns true when stored.
        pub fn insert(&mut self, table: usize, r: u64, row: &[f32]) -> bool {
            let bytes = row.len().saturating_mul(4);
            if self.budget_bytes == 0 || bytes == 0 || bytes > self.budget_bytes {
                self.stats.bypassed += 1;
                return false;
            }
            let key = (table, r);
            if let Some(old) = self.entries.remove(&key) {
                self.used_bytes = self.used_bytes.saturating_sub(old.bytes);
                self.order.remove(&old.stamp);
            }
            while self.used_bytes.saturating_add(bytes) > self.budget_bytes {
                let Some((&stamp, &old_key)) = self.order.iter().next() else { break; };
                self.order.remove(&stamp);
                if let Some(e) = self.entries.remove(&old_key) {
                    self.used_bytes = self.used_bytes.saturating_sub(e.bytes);
                    self.stats.evictions += 1;
                }
            }
            self.clock += 1;
            let stamp = self.clock;
            self.entries.insert(key, Entry { row: row.to_vec(), stamp, bytes });
            self.order.insert(stamp, key);
            self.used_bytes += bytes;
            self.stats.inserts += 1;
            true
        }
    }
}

/// Bounded pinned/UVA hot-row cache for the Qwen4Exp PLE table (CUDA: page-locked mapped host memory; other backends
/// leave it unavailable and fall back to the ordinary `ple_cache`/pageable path). It stores exact f32 row bits in a
/// fixed-size slab supplied by `Backend::ple_offload`; the slab is never larger than the configured budget and is
/// released (unregistered) when the cache is resized or dropped. Rows are fed by deterministic `prefetch_ple_rows` /
/// `prefetch_ple_tokens` hints and on-demand reads. KLSB sidecar rows are reconstructed through the exact BF16 path
/// once and cached here as exact bits (v2 and v4 share `KlsbSlice::reconstruct_row_f32`).
pub mod ple_pin {
    use std::collections::{BTreeMap, HashMap};
    use std::sync::Arc;
    use crate::backend::{PleOffload, PinnedHost};

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Stats {
        pub budget_bytes: usize,
        pub capacity_bytes: usize,
        pub capacity_rows: usize,
        pub resident_rows: usize,
        pub resident_bytes: usize,
        pub hits: u64,
        pub misses: u64,
        pub inserts: u64,
        pub evictions: u64,
        pub bypassed: u64,
        pub prefetch_inserted: u64,
        pub migrated: u64,
        pub configured: bool,
        pub available: bool,
    }

    struct Entry { slot: usize, stamp: u64 }

    struct Slab {
        host: Box<dyn PinnedHost>,
        device_addr: u64,
        slots: usize,
        entries: HashMap<(usize, u64), Entry>,
        order: BTreeMap<u64, (usize, u64)>,
        slot_key: Vec<Option<(usize, u64)>>,
        clock: u64,
        used: usize,
    }

    pub(super) struct Cache {
        budget_bytes: usize,
        row_bytes: usize,
        offload: Option<Arc<dyn PleOffload>>,
        slab: Option<Slab>,
        pub(super) stats: Stats,
    }

    impl Cache {
        pub fn new(budget_bytes: usize, row_bytes: usize) -> Self {
            Self {
                budget_bytes, row_bytes, offload: None, slab: None,
                stats: Stats { budget_bytes, ..Default::default() },
            }
        }

        pub fn stats(&self) -> Stats {
            let mut s = self.stats;
            if let Some(slab) = &self.slab {
                s.capacity_rows = slab.slots;
                s.capacity_bytes = slab.slots.saturating_mul(self.row_bytes);
                s.resident_rows = slab.used;
                s.resident_bytes = slab.used.saturating_mul(self.row_bytes);
            }
            s.available = self.active();
            s.configured = self.offload.is_some();
            s
        }

        pub fn active(&self) -> bool { self.slab.is_some() && self.row_bytes > 0 && self.budget_bytes >= self.row_bytes }
        pub fn capacity_rows(&self) -> usize { self.slab.as_ref().map_or(0, |s| s.slots) }

        pub fn configure(&mut self, offload: Arc<dyn PleOffload>, row_bytes: usize, budget_bytes: usize) {
            if self.offload.is_none() { self.offload = Some(offload); }
            self.row_bytes = row_bytes;
            self.set_budget(budget_bytes);
        }

        pub fn set_budget(&mut self, budget_bytes: usize) {
            let changed = self.budget_bytes != budget_bytes;
            self.budget_bytes = budget_bytes;
            self.stats.budget_bytes = budget_bytes;
            if !changed && self.slab.is_some() { return; }
            self.rebuild();
        }

        fn rebuild(&mut self) {
            if let Some(old) = self.slab.take() {
                if let Some(off) = &self.offload { let _ = off.sync(); }
                drop(old);
            }
            let slots = if self.row_bytes == 0 { 0 } else { self.budget_bytes / self.row_bytes };
            if let (Some(off), true) = (self.offload.clone(), slots > 0) {
                let bytes = slots.saturating_mul(self.row_bytes);
                match off.alloc_pinned(bytes) {
                    Ok(Some(host)) => {
                        let device_addr = host.device_addr();
                        self.slab = Some(Slab {
                            host, device_addr, slots, entries: HashMap::new(), order: BTreeMap::new(),
                            slot_key: vec![None; slots], clock: 0, used: 0,
                        });
                    }
                    Ok(None) => {}
                    Err(e) => crate::say!("PLE pinned cache: allocation of {} MiB failed ({e:#}); using ordinary host RAM", bytes >> 20),
                }
            }
        }

        pub fn is_cached(&self, table: usize, r: u64) -> bool {
            self.slab.as_ref().is_some_and(|s| s.entries.contains_key(&(table, r)))
        }

        pub fn get(&mut self, table: usize, r: u64, out: &mut [f32]) -> bool {
            let Some(slab) = self.slab.as_mut() else { return false; };
            if self.row_bytes == 0 || self.row_bytes != out.len().saturating_mul(4) { return false; }
            let key = (table, r);
            let Some(entry) = slab.entries.get(&key) else {
                self.stats.misses += 1;
                return false;
            };
            let slot = entry.slot;
            let old = entry.stamp;
            let off = slot * self.row_bytes;
            let bytes = &slab.host.as_slice()[off..off + self.row_bytes];
            for (dst, chunk) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                *dst = f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
            slab.order.remove(&old);
            slab.clock += 1;
            let stamp = slab.clock;
            if let Some(entry) = slab.entries.get_mut(&key) { entry.stamp = stamp; }
            slab.order.insert(stamp, key);
            self.stats.hits += 1;
            true
        }

        /// Insert exact row bits into the pinned slab, evicting least-recently-used tiles. Returns true when stored.
        pub fn insert(&mut self, table: usize, r: u64, row: &[f32]) -> bool {
            let row_bytes = row.len().saturating_mul(4);
            if row_bytes != self.row_bytes || self.row_bytes == 0 {
                self.stats.bypassed += 1;
                return false;
            }
            let Some(offload) = self.offload.clone() else {
                self.stats.bypassed += 1;
                return false;
            };
            let Some(slab) = self.slab.as_mut() else {
                self.stats.bypassed += 1;
                return false;
            };
            if row_bytes > self.budget_bytes || slab.slots == 0 {
                self.stats.bypassed += 1;
                return false;
            }
            let key = (table, r);
            if let Some(entry) = slab.entries.get_mut(&key) {
                slab.order.remove(&entry.stamp);
                slab.clock += 1;
                entry.stamp = slab.clock;
                let stamp = slab.clock;
                slab.order.insert(stamp, key);
                return true;
            }
            let slot = if slab.used < slab.slots {
                let s = slab.used;
                slab.used += 1;
                s
            } else {
                let Some((&stamp, &old_key)) = slab.order.iter().next() else { self.stats.bypassed += 1; return false; };
                slab.order.remove(&stamp);
                let Some(old) = slab.entries.remove(&old_key) else { self.stats.bypassed += 1; return false; };
                // The evicted tile may still be the source of an in-flight device read; finish those reads first.
                offload.fence_host_write();
                slab.slot_key[old.slot] = None;
                self.stats.evictions += 1;
                old.slot
            };
            let off = slot * row_bytes;
            let bytes = unsafe { std::slice::from_raw_parts(row.as_ptr().cast::<u8>(), row_bytes) };
            slab.host.as_mut_slice()[off..off + row_bytes].copy_from_slice(bytes);
            slab.clock += 1;
            let stamp = slab.clock;
            slab.entries.insert(key, Entry { slot, stamp });
            slab.order.insert(stamp, key);
            slab.slot_key[slot] = Some(key);
            self.stats.inserts += 1;
            true
        }

        /// Device address of the pinned slab (for the optional GPU gather path); None when unavailable.
        #[allow(dead_code)]
        pub fn device_addr(&self) -> Option<u64> { self.slab.as_ref().map(|s| s.device_addr) }

        /// Whether every row in `rows` is resident in the pinned slab.
        pub fn all_cached(&self, table: usize, rows: &[u64]) -> bool {
            self.slab.as_ref().is_some_and(|s| rows.iter().all(|&r| s.entries.contains_key(&(table, r))))
        }

        /// Look up exact byte offsets for every row in the pinned slab, touching LRU order and counting hits.
        /// Returns `(slab_device_addr, offsets)` only when all rows are resident; otherwise `None` with no stats change.
        pub fn gather_offsets(&mut self, table: usize, rows: &[u64]) -> Option<(u64, Vec<u64>)> {
            let row_bytes = self.row_bytes;
            let slab = self.slab.as_mut()?;
            if row_bytes == 0 || rows.is_empty() || rows.iter().any(|&r| !slab.entries.contains_key(&(table, r))) {
                return None;
            }
            let device_addr = slab.device_addr;
            let mut offsets = Vec::with_capacity(rows.len());
            for &r in rows {
                let key = (table, r);
                let (slot, old) = {
                    let e = slab.entries.get(&key)?;
                    (e.slot, e.stamp)
                };
                slab.order.remove(&old);
                slab.clock += 1;
                let stamp = slab.clock;
                if let Some(e) = slab.entries.get_mut(&key) { e.stamp = stamp; }
                slab.order.insert(stamp, key);
                offsets.push((slot * row_bytes) as u64);
                self.stats.hits += 1;
            }
            Some((device_addr, offsets))
        }
    }
}

/// Direct pinned/UVA PLE gather plan: byte offsets of each requested table row inside the mapped pinned slab.
#[derive(Clone, Debug)]
pub struct PlePinnedGather {
    pub slab_addr: u64,
    pub offsets: Vec<u64>,
    pub row_bytes: usize,
    /// Table row ids in request order (used only if the backend cannot gather and the host fallback must read them).
    pub rows: Vec<u64>,
}

/// Result of validating an opt-in Engram-Nine MPHF artifact for the Qwen4Exp host path. PLE row lookup remains on
/// the cold collision-preserving multi-head hash because the artifact maps one key to one row while Qwen4Exp PLE
/// needs all `(ngram order, head)` rows; the guard only validates/checksums and falls back fail-safely.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngramMphfStatus {
    pub path: std::path::PathBuf,
    pub artifact_valid: bool,
    pub applied: bool,
    pub invalid_reason: Option<String>,
    pub table_id: Option<u64>,
    pub layer_id: Option<u32>,
    pub ngram_order: Option<u32>,
    pub key_len: Option<u32>,
    pub key_count: Option<u32>,
    pub hot_row_start: Option<u64>,
    pub hot_row_count: Option<u64>,
}

impl EngramMphfStatus {
    pub fn summary(&self) -> String {
        if self.artifact_valid {
            format!(
                "Engram MPHF guard: {} validated (table {} layer {} order {} key_len {} keys {} hot rows {}..{}); \
                 not applied to Qwen4Exp PLE multi-head rows, cold collision-preserving rows remain active",
                self.path.display(), self.table_id.unwrap_or(0), self.layer_id.unwrap_or(0), self.ngram_order.unwrap_or(0),
                self.key_len.unwrap_or(0), self.key_count.unwrap_or(0), self.hot_row_start.unwrap_or(0),
                self.hot_row_start.unwrap_or(0).saturating_add(self.hot_row_count.unwrap_or(0) as u64),
            )
        } else {
            format!(
                "Engram MPHF guard: {} disabled fail-safely ({}); cold collision-preserving rows remain active",
                self.path.display(), self.invalid_reason.as_deref().unwrap_or("invalid artifact"),
            )
        }
    }
}

pub struct Model<'a> {
    pub cfg: ModelConfig,
    pub w: Weights<'a>,
    pub loras: Vec<Lora>,
    pub draft_model: Option<Box<Model<'a>>>,
    ple: Option<Ple>,
    fast_matvec: bool,
    /// Fast CPU path: LoRA deltas added at run time instead of baked, keyed by the base tensor's data address.
    lora_rt: HashMap<usize, Vec<RtLora>>,
    ple_cache: std::sync::Mutex<ple_cache::RowCache>,
    ple_cache_budget: AtomicUsize,
    ple_pin: std::sync::Mutex<ple_pin::Cache>,
    ple_pin_budget: AtomicUsize,
    ple_pin_ready: AtomicBool,
    ple_prefetch: AtomicBool,
    engram_diag: std::sync::Mutex<Option<crate::deepseek::engram::EngramDiagnostics>>,
    engram_diag_on: AtomicBool,
    engram_alpha_buckets: AtomicUsize,
    engram_mphf: std::sync::Mutex<Option<EngramMphfStatus>>,
}

/// One adapter on one matrix: y += mult * B (A x), with A `rank` x `in` and B `out` x `rank` (row-major).
struct RtLora { mult: f32, rank: usize, a: Vec<f32>, b: Vec<f32> }

/// Select with an optional ranking bias; the selected weights always use the unbiased probabilities.
fn select_experts(p: &[f32], bias: Option<&[f32]>, k: usize, extra_scale: f32) -> Vec<(usize, f32)> {
    let top = match bias {
        Some(bias) => {
            assert_eq!(bias.len(), p.len(), "router bias length");
            let selection: Vec<_> = p.iter().zip(bias).map(|(v, b)| v + b).collect();
            ops::top_k(&selection, k)
        }
        None => ops::top_k(p, k),
    };
    let sum = top.iter().map(|&e| p[e]).sum::<f32>().max(6.103515625e-5);
    let mut scale = 1.0 / sum;
    if extra_scale != 0.0 { scale *= extra_scale; }
    top.into_iter().map(|e| (e, p[e] * scale)).collect()
}

impl Model<'_> {
    /// Host memory this process owns outright: heap-owned baked tensors
    /// (`Weights::heap_owned_bytes`: LoRA F32 storage, PTQ repacks, leaked
    /// ssm re-splits) and LoRA factors. Split VIEWS into the mmapped GGUF/aux
    /// in `built` are evictable page cache and are NOT counted (wave 3: the
    /// old built-length sum charged mapped views as owned anon), so models
    /// larger than RAM still load.
    pub fn ram_estimate(&self) -> usize {
        let lora: usize = self.loras.iter().flat_map(|l| l.entries.values()).map(|e| (e.a.len() * e.in_dim + e.b.len() * e.out_dim) * 4).sum();
        let dm = self.draft_model.as_ref().map_or(0, |d| d.ram_estimate());
        self.w.heap_owned_bytes() + lora + dm
    }
}

/// qwen4exp per-layer embedding (PLE): n-gram hash constants from the GGUF.
struct Ple {
    mult: Vec<u64>,
    off: Vec<u64>,
    vocab: Vec<u64>,
    /// Raw EOS token id used by the shared mask policy's token class.
    eos: i64,
    /// Hash value used for EOS/start fills (the compressed EOS id when tokenizer compression is active).
    eos_hash: u64,
    token_ids: PleTokenIds,
    heads_per_ngram: usize,
    direct: Option<crate::weights::DirectRows>,
}

/// How raw token ids entering Qwen4Exp PLE hashing are mapped to the ids the hash sees.
enum PleTokenIds {
    /// No checkpoint compression metadata: the raw token id is the hash value (historical behavior).
    Raw,
    /// vLLM tokenizer compression map built from the checkpoint tokenizer and validated against declared size.
    Tokenizer(crate::tokenizer::EngramTokenMap),
    /// Stored checkpoint token map; negative entries mean unmapped (hash as the policy pad/EOS value).
    Stored(Vec<i64>),
}

impl PleTokenIds {
    fn value(&self, token: u32) -> Option<u64> {
        match self {
            Self::Raw => Some(token as u64),
            Self::Tokenizer(map) => map.compress_token(token).map(|v| v as u64),
            Self::Stored(map) => map.get(token as usize).copied().filter(|&v| v >= 0).map(|v| v as u64),
        }
    }
}

// PLE geometry, checked against the GGUF at load: n-grams up to 3 tokens, `heads_per_ngram` hash heads per n-gram order,
// a 4-tap causal conv dilated by the n-gram size, so it reads rows t-9, t-6, t-3, t.
const PLE_NGRAM: usize = 3;
const PLE_KERNEL: usize = 4;
const PLE_HIST: usize = (PLE_KERNEL - 1) * PLE_NGRAM;
/// Conservative default host budget for the exact PLE row cache (0 disables; env/CLI override).
const PLE_CACHE_DEFAULT_BYTES: usize = 64 << 20;
const ENGRAM_DEFAULT_ALPHA_BUCKETS: usize = 5;

fn env_truthy_name(name: &str) -> bool {
    std::env::var(name).ok().is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
}

fn env_ple_cache_bytes() -> usize {
    match std::env::var("STRATA_PLE_CACHE_MB") {
        Ok(v) => {
            let s = v.trim();
            if s.is_empty() { PLE_CACHE_DEFAULT_BYTES }
            else {
                match s.parse::<u64>() {
                    Ok(mb) => (mb as usize).saturating_mul(1 << 20),
                    Err(_) => {
                        crate::say!("warning: STRATA_PLE_CACHE_MB='{v}' is not a whole number of MiB; using the {PLE_CACHE_DEFAULT_BYTES} byte default");
                        PLE_CACHE_DEFAULT_BYTES
                    }
                }
            }
        }
        Err(_) => PLE_CACHE_DEFAULT_BYTES,
    }
}

fn env_ple_prefetch() -> bool {
    match std::env::var("STRATA_PLE_PREFETCH").ok().as_deref().map(str::trim) {
        Some(v) if matches!(v.to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no") => false,
        _ => true,
    }
}

/// Pinned/UVA PLE hot-row cache budget in bytes (`STRATA_PLE_PIN_MB`, default 0: off, preserving ordinary host RAM
/// behavior). `--ple-pin-mb` overrides this before the GPU backend configures the cache.
fn env_ple_pin_bytes() -> usize {
    match std::env::var("STRATA_PLE_PIN_MB").ok() {
        Some(v) => {
            let s = v.trim();
            if s.is_empty() { 0 }
            else {
                match s.parse::<u64>() {
                    Ok(mb) => (mb as usize).saturating_mul(1 << 20),
                    Err(_) => {
                        crate::say!("warning: STRATA_PLE_PIN_MB='{v}' is not a whole number of MiB; pinned PLE cache disabled");
                        0
                    }
                }
            }
        }
        None => 0,
    }
}

fn env_engram_alpha_buckets() -> Option<usize> {
    let raw = std::env::var("STRATA_ENGRAM_ALPHA_BUCKETS").ok()?;
    let s = raw.trim();
    if s.is_empty() { return None; }
    match s.parse::<usize>() {
        Ok(n) if (1..=64).contains(&n) => Some(n),
        _ => {
            crate::say!("warning: STRATA_ENGRAM_ALPHA_BUCKETS='{raw}' must be a whole number from 1 to 64; using {ENGRAM_DEFAULT_ALPHA_BUCKETS}");
            None
        }
    }
}

fn initial_engram_diagnostics() -> (Option<crate::deepseek::engram::EngramDiagnostics>, bool, usize) {
    let route = env_truthy_name("STRATA_ENGRAM_ROUTE_STRATA");
    let mut diag = crate::deepseek::engram::engram_diagnostics_from_env();
    if route && diag.is_none() { diag = Some(crate::deepseek::engram::EngramDiagnostics::new()); }
    let buckets = env_engram_alpha_buckets().unwrap_or(ENGRAM_DEFAULT_ALPHA_BUCKETS);
    if let Some(d) = &mut diag {
        if buckets != ENGRAM_DEFAULT_ALPHA_BUCKETS {
            d.alpha_hist = crate::deepseek::engram::AlphaHistogram::new(buckets);
            for l in d.layers.values_mut() { l.alpha_hist = crate::deepseek::engram::AlphaHistogram::new(buckets); }
        }
    }
    (diag, route, buckets)
}

fn fmt_opt(v: Option<f64>) -> String {
    v.map_or_else(|| "-".to_string(), |x| format!("{x:.4}"))
}

fn format_engram_ple_diagnostics(d: &crate::deepseek::engram::EngramDiagnostics) -> String {
    let delta = d.nll.hot_cold_delta();
    let alpha_delta = d.alpha.hot_minus_cold();
    let mut out = format!(
        "Engram PLE diagnostics: routes hot={} cold={} mixed={} none={}; lookups={} collisions={}; \
         nll hot={} cold={} mixed={} hot-cold={}; alpha/gate hot={} (n={}) cold={} (n={}) hot-cold={}",
        d.route_masks.hot, d.route_masks.cold, d.route_masks.mixed, d.route_masks.none,
        d.lookups.hash_lookups, d.lookups.hash_collisions,
        fmt_opt(d.nll.hot_mean()), fmt_opt(d.nll.cold_mean()), fmt_opt(d.nll.mixed.mean()), fmt_opt(delta),
        fmt_opt(d.alpha.hot_mean()), d.alpha.hot.count, fmt_opt(d.alpha.cold_mean()), d.alpha.cold.count, fmt_opt(alpha_delta),
    );
    out.push_str("; alpha buckets:");
    for (i, b) in d.alpha_hist.buckets().iter().enumerate() {
        out.push_str(&format!(" [{i}] {:.2}..{:.2} n={} hot={} cold={} mean_nll={}",
            b.lower, b.upper, b.count, b.hot_count, b.cold_count, fmt_opt(b.mean_loss())));
    }
    out
}

fn stored_engram_token_map(g: &Gguf, arch: &str) -> anyhow::Result<Option<Vec<i64>>> {
    let keys = [
        format!("{arch}.engram.token_map"),
        format!("{arch}.ple.engram.token_map"),
        format!("{arch}.ple.token_map"),
        "engram.token_map".to_string(),
        "tokenizer.ggml.engram.token_map".to_string(),
    ];
    for k in keys {
        let Some(v) = g.meta.get(&k) else { continue; };
        let arr = v.as_arr().with_context(|| format!("{k}: expected an array"))?;
        let mut out = Vec::with_capacity(arr.len());
        for (i, x) in arr.iter().enumerate() {
            let n = match x {
                crate::gguf::Value::I32(v) => *v as i64,
                crate::gguf::Value::I64(v) => *v,
                _ => x.as_u64().map(|v| v as i64).with_context(|| format!("{k}[{i}]: expected an integer"))?,
            };
            out.push(n);
        }
        return Ok(Some(out));
    }
    Ok(None)
}

/// Strict prime/disjoint head validation policy for Qwen4Exp PLE. Minimal synthetic fixtures (only
/// `ple.head_*` with `general.architecture`) keep the legacy non-prime `[8, 8]` fixture working; checkpoints
/// that declare a vLLM Engram layout (stored token map, `ple.layers`, `engram.pad_token_id`), real converted
/// GGUFs (`general.file_type`), or an explicit `STRATA_ENGRAM_STRICT_LAYOUT=1` opt-in get full shared validation.
fn engram_strict_layout_declared(g: &Gguf, arch: &str) -> bool {
    if env_truthy_name("STRATA_ENGRAM_STRICT_LAYOUT") { return true; }
    let keys = [
        format!("{arch}.engram.token_map"),
        format!("{arch}.ple.engram.token_map"),
        format!("{arch}.ple.token_map"),
        "engram.token_map".to_string(),
        "tokenizer.ggml.engram.token_map".to_string(),
        format!("{arch}.ple.layers"),
        "ple.layers".to_string(),
        format!("{arch}.engram.pad_token_id"),
        "engram.pad_token_id".to_string(),
        format!("{arch}.ple.engram.pad_token_id"),
    ];
    keys.iter().any(|k| g.meta.contains_key(k)) || g.meta.contains_key("general.file_type")
}
/// QSA: cells per pooled indexer key.
const QSA_POOL: usize = 4;

#[derive(Clone)]
pub enum LayerState {
    /// conv: last (ssm_conv - 1) inputs per channel, oldest first; s: dt_rank x head_v x head_k.
    Recurrent { conv: Vec<f32>, s: Vec<f32> },
    /// k, v: pos x n_head_kv x head_dim; ik: pos x idx_head_dim raw QSA indexer keys (empty without an indexer).
    Attn { k: Vec<f32>, v: Vec<f32>, ik: Vec<f32> },
}

#[derive(Clone)]
pub struct State {
    pub layers: Vec<LayerState>,
    pub pos: usize,
    /// M-RoPE positions for the next token: `[t, y, x, z]`. Text tokens use `pos` in all four slots.
    pub rope_pos: [i32; 4],
    /// qwen4exp PLE: the last PLE_HIST normalized rows (hc * n_embd each, oldest first), and the two previous
    /// tokens (newest first, -1 for none) for the n-gram hash.
    pub ple_hist: Vec<f32>,
    pub ple_prev: [i64; 2],
}

impl State {
    pub fn new(c: &ModelConfig) -> State {
        let channels = c.ssm_d_inner + 2 * c.ssm_n_group * c.ssm_d_state;
        let layers = c.layers.iter()
            .map(|k| match k {
                LayerKind::Delta => LayerState::Recurrent {
                    conv: vec![0.0; (c.ssm_conv - 1) * channels],
                    s: vec![0.0; c.ssm_dt_rank * c.ssm_dv() * c.ssm_d_state],
                },
                LayerKind::Attn => LayerState::Attn { k: Vec::new(), v: Vec::new(), ik: Vec::new() },
            })
            .collect();
        let ple = if c.n_embd_ple > 0 { PLE_HIST * c.hc_n * c.n_embd } else { 0 };
        State { layers, pos: 0, rope_pos: [0; 4], ple_hist: vec![0.0; ple], ple_prev: [-1, -1] }
    }

    /// Snapshot of the state that cannot be restored by trimming the append-only KV/QSA buffers: the recurrent
    /// DeltaNet states plus positions and the PLE history/context. Attention layers need no clone: their `k`/`v`/`ik`
    /// rows are appended in token order and are trimmed by [`State::truncate_attention`].
    pub fn snapshot_recurrent(&self) -> StateSnapshot {
        let layers = self.layers.iter().map(|ls| match ls {
            LayerState::Recurrent { conv, s } => Some((conv.clone(), s.clone())),
            LayerState::Attn { .. } => None,
        }).collect();
        StateSnapshot { layers, pos: self.pos, rope_pos: self.rope_pos, ple_hist: self.ple_hist.clone(), ple_prev: self.ple_prev }
    }

    /// Alias for [`State::snapshot_recurrent`].
    pub fn snapshot(&self) -> StateSnapshot { self.snapshot_recurrent() }

    /// Restore the snapshot's recurrent layers, positions and PLE state. Attention/QSA buffers are left untouched;
    /// call [`State::truncate_attention`] at the snapshot position after this when rolling back a verify.
    pub fn restore_recurrent(&mut self, snap: &StateSnapshot) {
        assert_eq!(self.layers.len(), snap.layers.len(), "state snapshot layer count");
        for (ls, snap_layer) in self.layers.iter_mut().zip(&snap.layers) {
            if let (LayerState::Recurrent { conv, s }, Some((sc, ss))) = (ls, snap_layer) {
                assert_eq!((conv.len(), s.len()), (sc.len(), ss.len()), "state snapshot recurrent shape");
                conv.copy_from_slice(sc);
                s.copy_from_slice(ss);
            }
        }
        self.pos = snap.pos;
        self.rope_pos = snap.rope_pos;
        self.ple_hist.clone_from(&snap.ple_hist);
        self.ple_prev = snap.ple_prev;
    }

    /// Trim the append-only attention caches of every layer to `end_pos` tokens: `k`/`v` rows are
    /// `n_head_kv * head_dim` floats per token and QSA raw indexer keys `idx_head_dim` floats per token.
    /// BOS and positional accounting are in `pos`: token positions `0..pos` occupy the first `pos` rows.
    pub fn truncate_attention(&mut self, cfg: &ModelConfig, end_pos: usize) {
        let kv_stride = cfg.n_head_kv * cfg.head_dim;
        let ik_stride = cfg.idx_head_dim;
        for ls in &mut self.layers {
            if let LayerState::Attn { k, v, ik } = ls {
                k.truncate((end_pos * kv_stride).min(k.len()));
                v.truncate((end_pos * kv_stride).min(v.len()));
                if ik_stride > 0 { ik.truncate((end_pos * ik_stride).min(ik.len())); } else { ik.clear(); }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HeadMode { None, Last, All }

/// Recurrent/PLE portion of a [`State`] for rolling back a multi-token verify; see [`State::snapshot_recurrent`].
#[derive(Clone, Debug, PartialEq)]
pub struct StateSnapshot {
    /// Per layer: `Some((conv, s))` for a DeltaNet layer, `None` for an attention layer.
    pub layers: Vec<Option<(Vec<f32>, Vec<f32>)>>,
    pub pos: usize,
    pub rope_pos: [i32; 4],
    pub ple_hist: Vec<f32>,
    pub ple_prev: [i64; 2],
}

/// Report from [`Model::tree_verify_self_test`].
#[derive(Clone, Debug, PartialEq)]
pub struct TreeExactnessReport {
    /// Live tree rows compared against sequential replay.
    pub rows_checked: usize,
    /// True when every live row's path logits matched sequential `step` bit for bit.
    pub logits_bitwise_equal: bool,
    /// Largest absolute logit difference observed (0 when bitwise equal).
    pub max_abs_diff: f32,
    /// Greedy tree verification tokens (accepted draft tokens followed by the bonus/next token).
    pub greedy_tree_tokens: Vec<u32>,
    /// Sequential greedy tokens following the same live tree edges from the root.
    pub greedy_sequential_tokens: Vec<u32>,
    /// True when the greedy tree tokens equal the sequential greedy tokens.
    pub greedy_match: bool,
}

fn greedy_argmax(logits: &[f32]) -> anyhow::Result<u32> {
    anyhow::ensure!(!logits.is_empty(), "tree layout produced an empty logits row");
    let token = ops::argmax(logits);
    anyhow::ensure!(
        logits[token].is_finite(),
        "tree layout produced non-finite greedy logits"
    );
    Ok(token as u32)
}

/// Greedy one-hot target distributions for each live layout row from its path logits.
pub fn tree_greedy_target_distributions(
    layout: &crate::spec_tree::TreeVerificationLayout,
    row_logits: &[Vec<f32>],
) -> anyhow::Result<Vec<Vec<(u32, f32)>>> {
    anyhow::ensure!(row_logits.len() == layout.len(), "tree row logits count {} does not match layout rows {}", row_logits.len(), layout.len());
    let mut out = Vec::with_capacity(layout.len());
    for row in 0..layout.len() {
        if !layout.is_live_row(row) {
            out.push(Vec::new());
            continue;
        }
        out.push(vec![(greedy_argmax(&row_logits[row])?, 1.0)]);
    }
    Ok(out)
}

/// Effective target distributions for each live layout row from its path logits using the sampler's
/// temperature/top-k/top-p/min-p truncation. Callers must validate eligibility with
/// [`crate::ops::tree_sampling_eligible`] first.
pub fn tree_sampled_target_distributions(
    layout: &crate::spec_tree::TreeVerificationLayout,
    row_logits: &[Vec<f32>],
    sampler: &crate::ops::Sampler,
) -> anyhow::Result<Vec<Vec<(u32, f32)>>> {
    anyhow::ensure!(row_logits.len() == layout.len(), "tree row logits count {} does not match layout rows {}", row_logits.len(), layout.len());
    let mut out = Vec::with_capacity(layout.len());
    for row in 0..layout.len() {
        if !layout.is_live_row(row) {
            out.push(Vec::new());
            continue;
        }
        out.push(sampler.tree_target_distribution(&row_logits[row])?);
    }
    Ok(out)
}

/// Map accepted draft tokens along a layout path to their layout rows (root row excluded).
pub fn tree_layout_rows_for_tokens(
    layout: &crate::spec_tree::TreeVerificationLayout,
    accepted_drafts: &[u32],
) -> anyhow::Result<Vec<usize>> {
    layout.validate().map_err(|e| anyhow::anyhow!("invalid tree verification layout: {e}"))?;
    let mut rows = Vec::with_capacity(accepted_drafts.len());
    let mut current = layout.root_row();
    for (i, &token) in accepted_drafts.iter().enumerate() {
        let child = layout.child_row_by_token(current, token).ok_or_else(|| {
            anyhow::anyhow!("tree accepted token {token} at step {i} has no live child from layout row {current}")
        })?;
        rows.push(child);
        current = child;
    }
    Ok(rows)
}

/// Test-visible CPU batched-forward instrumentation (`STRATA_KLSB_PROF` style counters, plus a small public API).
pub mod cpu_batch {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Stats {
        /// Forward chunks of two or more tokens run through the batched path.
        pub chunk_forwards: u64,
        /// Tokens in those chunks.
        pub batched_tokens: u64,
        /// Multi-row `mm` calls that took a batched implementation (weight rows read once for several tokens).
        pub batched_mm_calls: u64,
        /// Layer steps run in the token-major middle span of multi-PLE models (shared PLE ring order preserved).
        pub token_major_layers: u64,
    }
    static CHUNK_FORWARDS: AtomicU64 = AtomicU64::new(0);
    static BATCHED_TOKENS: AtomicU64 = AtomicU64::new(0);
    static BATCHED_MM_CALLS: AtomicU64 = AtomicU64::new(0);
    static TOKEN_MAJOR_LAYERS: AtomicU64 = AtomicU64::new(0);
    #[inline] pub(crate) fn record_chunk(n: usize) {
        CHUNK_FORWARDS.fetch_add(1, Relaxed);
        BATCHED_TOKENS.fetch_add(n as u64, Relaxed);
    }
    #[inline] pub(crate) fn record_mm() { BATCHED_MM_CALLS.fetch_add(1, Relaxed); }
    #[inline] pub(crate) fn record_token_major_layer() { TOKEN_MAJOR_LAYERS.fetch_add(1, Relaxed); }
    pub fn stats() -> Stats {
        Stats {
            chunk_forwards: CHUNK_FORWARDS.load(Relaxed),
            batched_tokens: BATCHED_TOKENS.load(Relaxed),
            batched_mm_calls: BATCHED_MM_CALLS.load(Relaxed),
            token_major_layers: TOKEN_MAJOR_LAYERS.load(Relaxed),
        }
    }
    pub fn reset() {
        CHUNK_FORWARDS.store(0, Relaxed);
        BATCHED_TOKENS.store(0, Relaxed);
        BATCHED_MM_CALLS.store(0, Relaxed);
        TOKEN_MAJOR_LAYERS.store(0, Relaxed);
    }
}
pub fn cpu_batch_stats() -> cpu_batch::Stats { cpu_batch::stats() }
pub fn cpu_batch_reset() { cpu_batch::reset(); }

/// MTP draft state: the KV cache of the nextn block.
pub struct Mtp { pub kv: LayerState, pub pos: usize }

impl Default for Mtp {
    fn default() -> Mtp { Mtp { kv: LayerState::Attn { k: Vec::new(), v: Vec::new(), ik: Vec::new() }, pos: 0 } }
}

/// Warp xor-shuffle tree sum (offsets 16, 8, 4, 2, 1) over 32 lane partials: the reduction
/// `warp_sum`/`warp_sum_scatter` perform in the CUDA decode kernels (`attn_decode_t`, `qsa_score`).
/// Every lane ends with the total; lane 0's is returned.
fn warp_sum32(v: &[f32; 32]) -> f32 {
    let mut cur = *v;
    for o in [16usize, 8, 4, 2, 1] {
        let mut next = cur;
        for lane in 0..32 { next[lane] = cur[lane] + cur[lane ^ o]; }
        cur = next;
    }
    cur[0]
}

/// One head's decode attention in the exact split/chunk/merge order of the CUDA `attn_decode_t` +
/// `attn_merge` kernels: per split (16 below `att_gqa_min` positions, 32 from it on) the positions
/// run in 32-wide chunks under an online softmax (running max/sum rescaled per chunk, per-warp V
/// partials summed warp-ascending at the split end), then the splits merge with a single trailing
/// division. Lane dots are 32-lane trees (`lane * (hd / 32)` dims each, ascending) scaled after
/// the dot, as the kernels do. All arithmetic is separate rounded ops: the NVRTC build runs
/// `--fmad=false` (Pass 62) so the kernels do not contract either, and both sides share
/// `exp_rn` semantics (§2.4).
fn attn_head_gpu_order(qh: &[f32], kc: &[f32], vc: &[f32], cells: &[usize], g: usize, hd: usize, nkv: usize,
                       scale: f32, sink: Option<f32>, pos: usize, oh: &mut [f32]) {
    let n_pos = cells.len();
    if n_pos == 0 { oh.fill(0.0); return; }
    let gq_min = crate::backend::att_gqa_min();
    let ns = if (pos as i64 + 1) < gq_min as i64 { crate::backend::ATT_SPLITS_1 } else { crate::backend::ATT_SPLITS };
    let per_s = ((n_pos + ns - 1) / ns).max(16);
    let per = hd / 32;
    let mut part_acc = vec![0f32; ns * hd];
    let mut part_m = vec![f32::NEG_INFINITY; ns];
    let mut part_l = vec![0f32; ns];
    for s in 0..ns {
        let p0 = s * per_s;
        if p0 >= n_pos { continue; }  // empty split: acc 0, m -inf, l 0, as the kernel writes it
        let p1 = (p0 + per_s).min(n_pos);
        let mut acc = vec![0f32; 8 * hd];  // per-warp partials, warp-major
        let (mut m, mut l) = (f32::NEG_INFINITY, 0.0f32);
        let mut c0 = p0;
        while c0 < p1 {
            let mut scores = [f32::NEG_INFINITY; 32];
            for slot in 0..32 {
                let p = c0 + slot;
                if p >= p1 { break; }
                let t = cells[p];
                let kt = &kc[(t * nkv + g) * hd..(t * nkv + g + 1) * hd];
                let mut lanes = [0f32; 32];
                for lane in 0..32 {
                    let b = lane * per;
                    let mut ssum = 0.0f32;
                    for d in 0..per { ssum += qh[b + d] * kt[b + d]; }
                    lanes[lane] = ssum;
                }
                scores[slot] = warp_sum32(&lanes) * scale;
            }
            let mn = scores.iter().copied().fold(m, f32::max);
            let mut e = [0f32; 32];
            for slot in 0..32 { e[slot] = ops::exp_rn(scores[slot] - mn); }
            let cs = ops::exp_rn(m - mn);
            l = l * cs + warp_sum32(&e);
            m = mn;
            for a in acc.iter_mut() { *a *= cs; }
            for slot in 0..32 {
                let p = c0 + slot;
                if p >= p1 { break; }
                let t = cells[p];
                let vt = &vc[(t * nkv + g) * hd..(t * nkv + g + 1) * hd];
                let aw = &mut acc[(slot / 4) * hd..(slot / 4 + 1) * hd];
                let ev = e[slot];
                for d in 0..hd { aw[d] += ev * vt[d]; }
            }
            c0 += 32;
        }
        for d in 0..hd {
            let mut o = 0.0f32;
            for w in 0..8 { o += acc[w * hd + d]; }
            part_acc[s * hd + d] = o;
        }
        part_m[s] = m;
        part_l[s] = l;
    }
    let mut big_m = f32::NEG_INFINITY;
    for s in 0..ns { big_m = big_m.max(part_m[s]); }
    if let Some(sk) = sink { big_m = big_m.max(sk); }
    let mut ws = vec![0f32; ns];
    for s in 0..ns { ws[s] = ops::exp_rn(part_m[s] - big_m); }
    let mut ltot = 0.0f32;
    for s in 0..ns { ltot += part_l[s] * ws[s]; }
    if let Some(sk) = sink { ltot += ops::exp_rn(sk - big_m); }
    for d in 0..hd {
        let mut o = 0.0f32;
        for s in 0..ns { o += part_acc[s * hd + d] * ws[s]; }
        oh[d] = o / ltot;
    }
}

/// Plain (unquantized-activation) GEMV row dot in the CUDA `gemv_row` order: 32 lanes of 8
/// consecutive elements per 256-wide super-block, lane partials accumulated super-block by
/// super-block, then the warp xor tree. Each 8-wide group sum is separate rounded ops
/// (NVRTC `--fmad=false`, Pass 62), subtotal added to the lane accumulator; elements past
/// `cols` contribute zero products.
fn gemv_row_dot(w: &[f32], x: &[f32]) -> f32 {
    let cols = w.len();
    let mut lanes = [0f32; 32];
    for lane in 0..32 {
        let mut acc = 0.0f32;
        let mut base = lane * 8;
        while base < cols {
            let n = (cols - base).min(8);
            let mut t = w[base] * x[base];
            for j in 1..n { t += w[base + j] * x[base + j]; }
            acc += t;
            base += 256;
        }
        lanes[lane] = acc;
    }
    warp_sum32(&lanes)
}

/// Whether tensor `t` takes the `gemv_row`-order plain dot: an unquantized type whose row decode
/// is exact widening (F32 in place, BF16/F16 widened) at scale 1 (the kernel applies a tensor
/// scale after the tree, this path has none to apply).
fn plain_gemv_row_ok(t: &Tensor) -> bool {
    t.scale == 1.0 && matches!(t.ty, crate::quant::GgmlType::F32 | crate::quant::GgmlType::BF16 | crate::quant::GgmlType::F16)
}

/// `y[r] = row_r . x` for every row in `gemv_row` order (see `gemv_row_dot`); rows independent.
fn plain_matvec(t: &Tensor, x: &[f32], y: &mut [f32]) {
    assert_eq!((x.len(), y.len()), (t.cols, t.rows));
    if let Some(w) = t.as_f32() {
        y.par_chunks_mut(16).enumerate().for_each(|(ci, ys)| {
            for (k, yv) in ys.iter_mut().enumerate() {
                let r = ci * 16 + k;
                *yv = gemv_row_dot(&w[r * t.cols..(r + 1) * t.cols], x);
            }
        });
        return;
    }
    y.par_chunks_mut(16).enumerate().for_each_init(|| vec![0f32; t.cols], |buf, (ci, ys)| {
        for (k, yv) in ys.iter_mut().enumerate() {
            t.row(ci * 16 + k, buf);
            *yv = gemv_row_dot(buf, x);
        }
    });
}

/// NEOX RoPE in the CUDA `rope_neox`/`rms_norm_rope` arithmetic: f64 angle
/// `pos * base^(-2i/n_rot)`, sin/cos rounded f64 -> f32, rotation `a * c - b * s` /
/// `a * s + b * c` as separate rounded ops (NVRTC `--fmad=false`, Pass 62).
fn rope_neox_gpu(x: &mut [f32], n_rot: usize, pos: i64, base: f32) {
    let half = n_rot / 2;
    for i in 0..half {
        let theta = pos as f64 * (base as f64).powf(-2.0 * i as f64 / n_rot as f64);
        let (s, c) = (theta.sin() as f32, theta.cos() as f32);
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}

/// M-RoPE twin of `rope_neox_gpu`: the section selects the position, the exponent stays global
/// in `i` (the `rope_neox` kernel's per-section form), unlike `ops::rope_mrope`'s f32 angles.
fn rope_mrope_gpu(x: &mut [f32], n_rot: usize, pos: [i32; 4], sections: [usize; 4], base: f32) {
    let half = n_rot / 2;
    let mut ends = [0usize; 4];
    let mut acc = 0;
    for i in 0..4 { acc += sections[i]; ends[i] = acc; }
    for i in 0..half {
        let sec = if i < ends[0] { 0 } else if i < ends[1] { 1 } else if i < ends[2] { 2 } else { 3 };
        let theta = pos[sec] as f64 * (base as f64).powf(-2.0 * i as f64 / n_rot as f64);
        let (s, c) = (theta.sin() as f32, theta.cos() as f32);
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}

/// One indexer head's q.k in the CUDA `qsa_score` order: 4 dims per lane (`qsa_dot4`), then
/// the warp xor tree. Other widths keep the plain serial sum.
fn qsa_head_dot(qh: &[f32], k: &[f32]) -> f32 {
    if qh.len() == 128 {
        let mut lanes = [0f32; 32];
        for lane in 0..32 {
            let b = lane * 4;
            let mut t = qh[b] * k[b];
            t += qh[b + 1] * k[b + 1];
            t += qh[b + 2] * k[b + 2];
            t += qh[b + 3] * k[b + 3];
            lanes[lane] = t;
        }
        warp_sum32(&lanes)
    } else {
        qh.iter().zip(k).map(|(a, b)| a * b).sum::<f32>()
    }
}

/// One state-row dot in the CUDA `deltanet_seq` kernel's exact accumulation order (Pass 63):
/// with `L = dk / 16` lane groups, group `s` sequentially sums columns `4*(s + L*i) + c`
/// (`i`, `c` ascending — the kernel's float4 register layout), then an xor-tree over the `L`
/// partials (offsets `L/2, L/4, ..., 1`, snapshot semantics like the warp shuffles). Widths
/// the kernel does not serve (`dk % 16 != 0` or non-power-of-two `L`) keep the sequential sum.
fn delta_dot_gpu_order(row: &[f32], x: &[f32], dk: usize) -> f32 {
    debug_assert_eq!(row.len(), dk);
    debug_assert_eq!(x.len(), dk);
    let l = dk / 16;
    if dk % 16 != 0 || l == 0 || !l.is_power_of_two() {
        return row.iter().zip(x).map(|(a, b)| a * b).sum();
    }
    let mut partials = vec![0f32; l];
    for (s, p) in partials.iter_mut().enumerate() {
        let mut acc = 0.0f32;
        for i in 0..4 {
            for c in 0..4 {
                let col = 4 * (s + l * i) + c;
                acc += row[col] * x[col];
            }
        }
        *p = acc;
    }
    let mut off = l / 2;
    while off > 0 {
        let snap = partials.clone();
        for s in 0..l {
            partials[s] = snap[s] + snap[s ^ off];
        }
        off >>= 1;
    }
    partials[0]
}

/// One DeltaNet head update in `deltanet_seq` order (Pass 63): decay every state element,
/// per row `sk` (GPU-order dot against `k`), `d = beta * (v[j] - sk)`, `state += d * k`
/// elementwise, `out[j] = (GPU-order dot against `q`) * scale`. The scalar CPU delta path
/// and `delta_avx2::update` both implement exactly this (their equivalence is tested);
/// the kernel-level parity against `deltanet_seq` is pinned by a CUDA test.
pub(crate) fn delta_head_update(state: &mut [f32], v: &[f32], k: &[f32], q: &[f32], decay: f32, beta: f32, scale: f32, dk: usize, dv: usize, out: &mut [f32]) {
    debug_assert_eq!(state.len(), dv * dk);
    for x in state.iter_mut() {
        *x *= decay;
    }
    for j in 0..dv {
        let row = &mut state[j * dk..(j + 1) * dk];
        let sk = delta_dot_gpu_order(row, k, dk);
        let d = beta * (v[j] - sk);
        for (r, kk) in row.iter_mut().zip(k) {
            *r += d * kk;
        }
        out[j] = delta_dot_gpu_order(row, q, dk) * scale;
    }
}

impl<'a> Model<'a> {
    pub(crate) fn klsb_slice<'b>(&'b self, t: &Tensor) -> Option<crate::klsb::KlsbSlice<'b>> {
        let g: &'b Gguf = self.w.g;
        let k = g.klsb()?;
        crate::klsb::KlsbSlice::resolve(k, g, t.data)
    }

    fn reconstruct_klsb_row(&self, t: &Tensor, r: usize, out: &mut [f32]) -> bool {
        let Some(ks) = self.klsb_slice(t) else { return false };
        ks.reconstruct_row_f32(r, t.cols, out);
        if t.scale != 1.0 {
            for v in out.iter_mut() { *v *= t.scale; }
        }
        true
    }

    fn integer_kernel(&self, t: &Tensor) -> Option<fn(&[u8], &[Q8K]) -> f32> {
        // GPU `gemv_cols` gate (Pass 62): decode-tree int kernels serve any cols multiple
        // of max(block_elems, 32); the old cols%256 gate pushed tail tensors to t.matmul.
        let block = t.ty.block_elems().max(32);
        if self.fast_matvec && t.cols % block == 0 { cpu_moe::int_dot(t.ty) } else { None }
    }

    fn mv(&self, t: &Tensor, x: &[f32]) -> Vec<f32> {
        self.mv_cached(t, x, &OnceCell::new())
    }

    /// Whether tensor `t` runs through the canonical BF16 source adapter (§2.6): mode asked,
    /// native BF16, and a 32-multiple row length the canonical tree requires.
    pub(crate) fn canonical_bf16_tensor(&self, t: &Tensor) -> bool {
        canonical_bf16_asked() && t.ty == crate::quant::GgmlType::BF16 && t.cols % 32 == 0
    }

    fn mv_cached(&self, t: &Tensor, x: &[f32], activation: &OnceCell<Vec<Q8K>>) -> Vec<f32> {
        assert_eq!(t.cols, x.len());
        // Fail-closed (§2.6): canonical mode must never silently fall back to other numerics
        // for a BF16 matrix the tree cannot serve (load scan normally rejects these first).
        assert!(!(canonical_bf16_asked() && t.ty == crate::quant::GgmlType::BF16 && t.cols % 32 != 0),
            "canonical BF16 mode: BF16 tensor with cols={} is not a multiple of 32 (fail-closed)", t.cols);
        let mut y = vec![0.0; t.rows];
        if self.canonical_bf16_tensor(t) && self.klsb_slice(t).is_none() {
            t.matvec_canonical_bf16(x, &mut y);
        } else if let Some(ks) = self.klsb_slice(t) {
            let prof = klsb_prof::enabled();
            let t0 = prof.then(std::time::Instant::now);
            ks.exact_matvec(t.rows, t.cols, x, &mut y, t.scale);
            if let Some(t0) = t0 { klsb_prof::record_threads(); klsb_prof::add_dense_mv(t.rows, t.cols, t0.elapsed()); }
        } else if let Some(dot) = self.integer_kernel(t) {
            cpu_moe::matvec_q8k(t, activation.get_or_init(|| cpu_moe::quantize_q8k(x)), &mut y, dot);
        } else if plain_gemv_row_ok(t) {
            plain_matvec(t, x, &mut y);
        } else if let Some(dot) = cpu_moe::float_dot(t.ty) {
            // GPU `gemv_row` tree for the remaining float types (F8/trellis, scale≠1):
            // `weights::dot` (16-partial) is a different accumulation order (Pass 62).
            let rb = t.row_bytes();
            y.par_chunks_mut(32).enumerate().for_each(|(c, ys)| {
                for (k, v) in ys.iter_mut().enumerate() {
                    let r = c * 32 + k;
                    *v = dot(&t.data[r * rb..(r + 1) * rb], x) * t.scale;
                }
            });
        } else if self.fast_matvec {
            t.matmul(x, 1, &mut y);
        } else {
            t.matvec(x, &mut y);
        }
        self.lora_add(t, x, &mut y);
        y
    }

    /// `mv` of each row of `xs`, with its bits; matrices on the same input share `xq`, its quantization.
    fn mm(&self, t: &Tensor, xs: &[Vec<f32>], xq: &OnceCell<Vec<Vec<Q8K>>>) -> Vec<Vec<f32>> {
        if let Some(ks) = self.klsb_slice(t) {
            let prof = klsb_prof::enabled();
            let t0 = prof.then(std::time::Instant::now);
            let mut ys = if xs.len() == 1 {
                let mut y = vec![0.0; t.rows];
                ks.exact_matvec(t.rows, t.cols, &xs[0], &mut y, t.scale);
                vec![y]
            } else {
                cpu_batch::record_mm();
                let mut ys: Vec<Vec<f32>> = (0..xs.len()).map(|_| vec![0.0; t.rows]).collect();
                klsb_matmul_vecs(&ks, t.rows, t.cols, xs.len(), t.scale, &mut ys, |xr| {
                    for (i, x) in xs.iter().enumerate() {
                        bf16_round_into(x, &mut xr[i * t.cols..(i + 1) * t.cols]);
                    }
                });
                ys
            };
            if let Some(t0) = t0 { klsb_prof::record_threads(); klsb_prof::add_dense_mm(t.rows, t.cols, xs.len(), t0.elapsed()); }
            for (x, y) in xs.iter().zip(&mut ys) { self.lora_add(t, x, y); }
            return ys;
        }
        assert!(!(canonical_bf16_asked() && t.ty == crate::quant::GgmlType::BF16 && t.cols % 32 != 0),
            "canonical BF16 mode: BF16 tensor with cols={} is not a multiple of 32 (fail-closed)", t.cols);
        if self.canonical_bf16_tensor(t) {
            // Canonical BF16 batch: per-token canonical matvec (identical bits to the KLSB
            // `klsb_matmul_vecs` path token-by-token; row grouping in the KLSB path exists only
            // to decode each weight row once, the dots themselves are independent per token).
            return xs.iter().map(|x| self.mv(t, x)).collect();
        }
        if !self.fast_matvec || xs.len() <= 1 {
            return xs.iter().map(|x| self.mv(t, x)).collect();
        }
        cpu_batch::record_mm();
        let mut ys = if let Some(dot) = self.integer_kernel(t) {
            cpu_moe::matmul_q8k(t, xq.get_or_init(|| xs.par_iter().map(|x| cpu_moe::quantize_q8k(x)).collect()), dot)
        } else if plain_gemv_row_ok(t) {
            // `gemv_row` order per token (the GPU `gemvn` sums each input the same way).
            xs.iter().map(|x| { let mut y = vec![0f32; t.rows]; plain_matvec(t, x, &mut y); y }).collect()
        } else {
            // Per-token decode-tree dispatch (Pass 62): batched `t.matmul` uses a different
            // accumulation order, and `cpu_moe::matvec`'s fallback differs from `mv_cached`
            // for some types. `mv` == `mv_cached` per token by construction (LoRA applied
            // inside), so return directly like the canonical branch above.
            return xs.iter().map(|x| self.mv(t, x)).collect();
        };
        for (x, y) in xs.iter().zip(&mut ys) { self.lora_add(t, x, y); }
        ys
    }

    fn cpu_chunk_size() -> usize {
        std::env::var("STRATA_CPU_PREFILL_CHUNK").ok().and_then(|v| v.parse().ok()).filter(|&n: &usize| n > 0).unwrap_or(32)
    }

    /// Batched CPU prefill is now exact for every model this forward supports, including multiple PLE layers and mHC.
    fn batched_prefill(&self) -> bool { true }

    /// Feed `tokens` as `step` would one at a time and return the logits after the last one, with the same bits and
    /// the same state. Chunks run every matrix once for the chunk (the `STRATA_CPU_PREFILL_CHUNK` size, default 32);
    /// the recurrence, attention over the cache, QSA and PLE history ring advance in token order. `done(n)` after
    /// every n tokens fed.
    pub fn prefill(&self, st: &mut State, tokens: &[u32], done: &mut dyn FnMut(usize)) -> Vec<f32> {
        if tokens.len() < 2 || !self.batched_prefill() {
            return tokens.iter().map(|&t| { let l = self.step(st, t); done(1); l }).last().unwrap_or_default();
        }
        let chunk = Self::cpu_chunk_size();
        let (mut last, total) = (Vec::new(), tokens.len());
        let mut off = 0;
        while off < total {
            let len = chunk.min(total - off);
            let ts = &tokens[off..off + len];
            let mode = if off + len == total { HeadMode::Last } else { HeadMode::None };
            let (mut ls, _) = self.forward_chunk(st, ts, mode);
            if mode == HeadMode::Last { last = ls.pop().unwrap_or_default(); }
            done(len);
            off += len;
        }
        last
    }

    /// Verify `tokens` from the current state: returns the logits of every fed token (row `i` predicts the token
    /// after `tokens[i]`) and advances the state exactly as sequential `step` calls would.
    pub fn verify_tokens(&self, st: &mut State, tokens: &[u32]) -> anyhow::Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(tokens.len());
        if tokens.is_empty() { return Ok(out); }
        if tokens.len() == 1 {
            out.push(self.step(st, tokens[0]));
            return Ok(out);
        }
        let chunk = Self::cpu_chunk_size();
        for ts in tokens.chunks(chunk) {
            let (mut ls, _) = self.forward_chunk(st, ts, HeadMode::All);
            out.append(&mut ls);
        }
        Ok(out)
    }

    /// Trim attention/QSA caches to `end_pos` tokens with this model's strides; see [`State::truncate_attention`].
    pub fn truncate_attention(&self, st: &mut State, end_pos: usize) { st.truncate_attention(&self.cfg, end_pos); }

    /// Roll back a verify started at `start_pos` from `snap` to the state after `tokens[..keep]` was fed: restore the
    /// recurrent/PLE snapshot, trim attention/QSA to `start_pos`, then replay the kept tokens with `step` so every
    /// recurrent state, PLE ring entry and cached row matches sequential processing bit for bit.
    pub fn rollback_after_verify(&self, st: &mut State, snap: &StateSnapshot, start_pos: usize, keep: usize, tokens: &[u32]) {
        debug_assert_eq!(snap.pos, start_pos, "snapshot position must match the verify start");
        let keep = keep.min(tokens.len());
        st.restore_recurrent(snap);
        st.pos = start_pos;
        st.truncate_attention(&self.cfg, start_pos);
        for &t in &tokens[..keep] { let _ = self.step(st, t); }
    }

    /// Restore the CPU state to the saved prefix at `start_pos` (recurrent/PLE snapshot plus attention/QSA trim).
    pub fn tree_restore_prefix(&self, st: &mut State, snap: &StateSnapshot, start_pos: usize) {
        debug_assert_eq!(snap.pos, start_pos, "snapshot position must match the tree prefix start");
        st.restore_recurrent(snap);
        st.pos = start_pos;
        st.truncate_attention(&self.cfg, start_pos);
    }

    /// Exact per-row target logits for a root-inclusive [`crate::spec_tree::TreeVerificationLayout`].
    ///
    /// Every live layout row is evaluated by restoring `snap` (the prefix state before the root token), trimming
    /// attention/QSA to `start_pos`, and replaying the root-to-row layout path with `step`. The result is therefore
    /// bit-identical to sequential token stepping for attention-only, DeltaNet, hyper-connection and PLE states.
    /// Non-live rows return an empty vector. `st` is left restored to the prefix at `start_pos`.
    pub fn tree_layout_logits(
        &self,
        st: &mut State,
        snap: &StateSnapshot,
        start_pos: usize,
        layout: &crate::spec_tree::TreeVerificationLayout,
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        layout.validate().map_err(|e| anyhow::anyhow!("invalid tree verification layout: {e}"))?;
        anyhow::ensure!(snap.layers.len() == st.layers.len(), "tree snapshot layer count does not match state");
        anyhow::ensure!(snap.pos == start_pos, "tree snapshot position {} does not match start_pos {}", snap.pos, start_pos);
        let result = (|| -> anyhow::Result<Vec<Vec<f32>>> {
            let mut out = Vec::with_capacity(layout.len());
            for row in 0..layout.len() {
                if !layout.is_live_row(row) {
                    out.push(Vec::new());
                    continue;
                }
                self.tree_restore_prefix(st, snap, start_pos);
                let rows = layout.path_rows(row)
                    .ok_or_else(|| anyhow::anyhow!("tree layout row {row} has no root-to-row path"))?;
                let mut logits = Vec::new();
                for r in rows {
                    let token = *layout.tokens.get(r)
                        .ok_or_else(|| anyhow::anyhow!("tree layout row {r} has no token"))?;
                    logits = self.step(st, token);
                }
                anyhow::ensure!(!logits.is_empty(), "tree layout row {row} produced empty logits");
                out.push(logits);
            }
            Ok(out)
        })();
        self.tree_restore_prefix(st, snap, start_pos);
        result
    }

    /// Greedy verification over a layout using the exact per-path CPU logits.
    pub fn tree_verify_greedy(
        &self,
        st: &mut State,
        snap: &StateSnapshot,
        start_pos: usize,
        layout: &crate::spec_tree::TreeVerificationLayout,
    ) -> anyhow::Result<(crate::spec_tree::GreedyVerification, Vec<Vec<f32>>)> {
        let row_logits = self.tree_layout_logits(st, snap, start_pos, layout)?;
        let targets = tree_greedy_target_distributions(layout, &row_logits)?;
        let verified = crate::spec_tree::verify_layout_greedy(layout, &targets)
            .map_err(|e| anyhow::anyhow!("tree greedy verification failed: {e}"))?;
        Ok((verified, row_logits))
    }

    /// Target-sampling-match verification over a layout using the exact per-path CPU logits.
    pub fn tree_verify_sampled_target<F: FnMut() -> f64>(
        &self,
        st: &mut State,
        snap: &StateSnapshot,
        start_pos: usize,
        layout: &crate::spec_tree::TreeVerificationLayout,
        sampler: &crate::ops::Sampler,
        rng: &mut F,
    ) -> anyhow::Result<(crate::spec_tree::TargetSampledVerification, Vec<Vec<f32>>)> {
        let row_logits = self.tree_layout_logits(st, snap, start_pos, layout)?;
        let targets = tree_sampled_target_distributions(layout, &row_logits, sampler)?;
        let verified = crate::spec_tree::verify_layout_sampled_target(layout, &targets, rng)
            .map_err(|e| anyhow::anyhow!("tree sampled-target verification failed: {e}"))?;
        Ok((verified, row_logits))
    }

    /// Commit a verified root-to-node path: restore the prefix snapshot, then replay `tokens` (root token
    /// included) with `step` so recurrent/PLE/attention state matches sequential processing bit for bit.
    pub fn tree_commit_path(
        &self,
        st: &mut State,
        snap: &StateSnapshot,
        start_pos: usize,
        tokens: &[u32],
    ) -> anyhow::Result<()> {
        anyhow::ensure!(snap.layers.len() == st.layers.len(), "tree snapshot layer count does not match state");
        anyhow::ensure!(snap.pos == start_pos, "tree snapshot position {} does not match start_pos {}", snap.pos, start_pos);
        self.tree_restore_prefix(st, snap, start_pos);
        for &t in tokens {
            let _ = self.step(st, t);
        }
        Ok(())
    }

    /// Commit accepted draft layout rows (ordered root child, grandchild, ...). The root row token
    /// is always committed first. Returns the committed path tokens including the root token.
    pub fn tree_commit_layout_rows(
        &self,
        st: &mut State,
        snap: &StateSnapshot,
        start_pos: usize,
        layout: &crate::spec_tree::TreeVerificationLayout,
        accepted_draft_rows: &[usize],
    ) -> anyhow::Result<Vec<u32>> {
        layout.validate().map_err(|e| anyhow::anyhow!("invalid tree verification layout: {e}"))?;
        let mut tokens = Vec::with_capacity(accepted_draft_rows.len() + 1);
        tokens.push(layout.root_token);
        let mut current = layout.root_row();
        for &row in accepted_draft_rows {
            anyhow::ensure!(row < layout.len(), "tree commit row {row} is out of range");
            anyhow::ensure!(layout.is_live_row(row), "tree commit row {row} is not live");
            anyhow::ensure!(
                layout.parent_of(row) == Some(current),
                "tree commit row {row} does not continue the accepted root-to-node path"
            );
            tokens.push(layout.tokens[row]);
            current = row;
        }
        self.tree_commit_path(st, snap, start_pos, &tokens)?;
        Ok(tokens)
    }

    /// Exactness self-test: compare every live layout row's path logits and the greedy accepted
    /// path against sequential `step` calls from the same prefix. Leaves `st` restored to the prefix.
    pub fn tree_verify_self_test(
        &self,
        st: &mut State,
        layout: &crate::spec_tree::TreeVerificationLayout,
    ) -> anyhow::Result<TreeExactnessReport> {
        layout.validate().map_err(|e| anyhow::anyhow!("invalid tree verification layout: {e}"))?;
        let snap = st.snapshot_recurrent();
        let start = st.pos;
        let row_logits = self.tree_layout_logits(st, &snap, start, layout)?;
        let mut rows_checked = 0usize;
        let mut logits_bitwise_equal = true;
        let mut max_abs_diff = 0.0f32;
        for row in layout.live_rows() {
            self.tree_restore_prefix(st, &snap, start);
            let rows = layout.path_rows(row)
                .ok_or_else(|| anyhow::anyhow!("tree layout row {row} has no root-to-row path"))?;
            let mut logits = Vec::new();
            for r in rows {
                logits = self.step(st, layout.tokens[r]);
            }
            let got = &row_logits[row];
            if got.len() != logits.len() || !got.iter().zip(&logits).all(|(a, b)| a.to_bits() == b.to_bits()) {
                logits_bitwise_equal = false;
            }
            if got.len() == logits.len() {
                for (a, b) in got.iter().zip(&logits) {
                    if a.is_finite() && b.is_finite() {
                        max_abs_diff = max_abs_diff.max((a - b).abs());
                    }
                }
            }
            rows_checked += 1;
        }
        let targets = tree_greedy_target_distributions(layout, &row_logits)?;
        let gv = crate::spec_tree::verify_layout_greedy(layout, &targets)
            .map_err(|e| anyhow::anyhow!("tree greedy verification failed: {e}"))?;
        let mut greedy_tree_tokens = gv.accepted_tokens.clone();
        greedy_tree_tokens.push(gv.next_token);

        self.tree_restore_prefix(st, &snap, start);
        let mut current = layout.root_row();
        let mut current_logits = self.step(st, layout.tokens[current]);
        let mut greedy_sequential_tokens = Vec::new();
        loop {
            let tok = greedy_argmax(&current_logits)?;
            greedy_sequential_tokens.push(tok);
            match layout.child_row_by_token(current, tok) {
                Some(child) => {
                    current = child;
                    current_logits = self.step(st, layout.tokens[child]);
                }
                None => break,
            }
            if greedy_sequential_tokens.len() > layout.len() {
                anyhow::bail!("tree sequential greedy simulation failed to terminate");
            }
        }
        self.tree_restore_prefix(st, &snap, start);
        Ok(TreeExactnessReport {
            rows_checked,
            logits_bitwise_equal,
            max_abs_diff,
            greedy_match: greedy_tree_tokens == greedy_sequential_tokens,
            greedy_tree_tokens,
            greedy_sequential_tokens,
        })
    }

    /// One batched forward chunk of `ts` (RoPE positions `rope`), returning logits according to `mode`.
    fn forward_chunk(&self, st: &mut State, ts: &[u32], mode: HeadMode) -> (Vec<Vec<f32>>, usize) {
        let n = ts.len();
        if n == 0 { return (Vec::new(), 0); }
        if n == 1 {
            let l = self.step(st, ts[0]);
            return (if mode == HeadMode::None { Vec::new() } else { vec![l] }, 1);
        }
        cpu_batch::record_chunk(n);
        let rope: Vec<[i32; 4]> = (0..n as i32).map(|i| if i == 0 { st.rope_pos } else { [st.rope_pos[0] + i; 4] }).collect();
        let pos = st.pos;
        let logits = if self.cfg.hc_n > 0 {
            self.forward_hc_chunk(st, ts, &rope, mode)
        } else if self.cfg.mhc_streams > 0 {
            self.forward_mhc_chunk(st, ts, &rope, mode)
        } else {
            self.forward_plain_chunk(st, ts, &rope, mode)
        };
        st.pos = pos + n;
        st.rope_pos = [rope[n - 1][0] + 1; 4];
        (logits, n)
    }

    fn forward_plain_chunk(&self, st: &mut State, ts: &[u32], rope: &[[i32; 4]], mode: HeadMode) -> Vec<Vec<f32>> {
        let pos = st.pos;
        let mut xs = self.embed_batch(ts);
        for il in 0..self.cfg.n_layer { self.block_batch(il, &mut xs, &mut st.layers[il], pos, rope); }
        self.head_rows(&xs, mode)
    }

    fn head_rows(&self, xs: &[Vec<f32>], mode: HeadMode) -> Vec<Vec<f32>> {
        let norm = self.w.get("output_norm.weight").unwrap().to_f32();
        match mode {
            HeadMode::None => Vec::new(),
            HeadMode::Last => xs.last().map(|x| vec![self.head(x, &norm)]).unwrap_or_default(),
            HeadMode::All => {
                let head = self.w.get("output.weight").or_else(|_| self.w.get("token_embd.weight")).unwrap();
                let hs: Vec<Vec<f32>> = xs.iter().map(|x| {
                    let mut h = vec![0f32; self.cfg.n_embd];
                    ops::rms_norm(x, &norm, self.cfg.eps, &mut h);
                    match self.cfg.hadamard.as_ref().filter(|r| r.dense) { Some(r) => r.rotated(&h), None => h }
                }).collect();
                self.mm(&head, &hs, &OnceCell::new())
            }
        }
    }

    fn hc_head_rows(&self, rs: &[Vec<f32>], mode: HeadMode) -> Vec<Vec<f32>> {
        let head = self.w.get("output.weight").unwrap();
        match mode {
            HeadMode::None => Vec::new(),
            HeadMode::Last => rs.last().map(|r| { let (h, _) = self.hc_read(r, "output_hc_"); vec![self.mv(&head, &h)] }).unwrap_or_default(),
            HeadMode::All => { let (hs, _) = self.hc_read_batch(rs, "output_hc_"); self.mm(&head, &hs, &OnceCell::new()) }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn hc_layer_batch(&self, il: usize, rs: &mut [Vec<f32>], ls: &mut LayerState, ple_hist: &mut [f32],
                      ple_kv: Option<(&[Vec<f32>], &[Vec<f32>])>, pos: usize, rope: &[[i32; 4]]) {
        if let Some((keys, values)) = ple_kv {
            for ((r, k), v) in rs.iter_mut().zip(keys).zip(values) { self.ple_mix(il, r, k, v, ple_hist); }
        }
        let (h, inj) = self.hc_read_batch(rs, &format!("blk.{il}.hc_attn_"));
        let mix = self.mixer_batch(il, &h, ls, pos, rope);
        for ((r, m), j) in rs.iter_mut().zip(&mix).zip(&inj) { Self::hc_write(r, m, j); }
        let (h, inj) = self.hc_read_batch(rs, &format!("blk.{il}.hc_ffn_"));
        let ffn = self.ffn_layer_batch(il, &h);
        for ((r, f), j) in rs.iter_mut().zip(&ffn).zip(&inj) { Self::hc_write(r, f, j); }
    }

    /// qwen4exp `prefill`/verify chunk. Zero or one PLE layer runs layer-major across the chunk (the single shared
    /// PLE ring advances token by token within that layer, matching `step`). With several PLE layers the shared ring
    /// interleaves layers inside every token; the span from the first to the last PLE layer runs in blocks whose width
    /// is the largest window that preserves exact ring dependency order (full chunk for 3 PLE layers, 2 tokens for 2,
    /// 1 for 4+), with every heavy matmul still batched across the block and the last PLE layer's heavy half run on
    /// the whole chunk. The ring's final rows are rebuilt from the exact token-major push order.
    fn forward_hc_chunk(&self, st: &mut State, ts: &[u32], rope: &[[i32; 4]], mode: HeadMode) -> Vec<Vec<f32>> {
        let c = &self.cfg;
        let (pos, n) = (st.pos, ts.len());
        let mut rs: Vec<Vec<f32>> = self.embed_batch(ts).into_iter().map(|x| x.repeat(c.hc_n)).collect();
        let embs: Vec<Vec<f32>> = if self.ple.is_none() {
            vec![Vec::new(); n]
        } else {
            self.ple_batch(&mut st.ple_prev, ts).chunks_exact(c.n_embd).map(<[f32]>::to_vec).collect()
        };
        let ple_layers: Vec<usize> = (0..c.n_layer).filter(|&il| self.w.layer(il, "ple_key.weight").is_ok()).collect();
        if ple_layers.len() <= 1 {
            for il in 0..c.n_layer {
                let (keys, values);
                let kv = if ple_layers.contains(&il) {
                    let q = OnceCell::new();
                    keys = self.mm(&self.t(il, "ple_key.weight"), &embs, &q);
                    values = self.mm(&self.t(il, "ple_value.weight"), &embs, &q);
                    Some((&keys[..], &values[..]))
                } else { None };
                self.hc_layer_batch(il, &mut rs, &mut st.layers[il], &mut st.ple_hist, kv, pos, rope);
            }
        } else {
            let first = ple_layers[0];
            let last = *ple_layers.last().unwrap();
            let p = ple_layers.len();
            let mut ple_rank = vec![usize::MAX; c.n_layer];
            let mut ple_kv: HashMap<usize, (Vec<Vec<f32>>, Vec<Vec<f32>>)> = HashMap::new();
            for (j, &il) in ple_layers.iter().enumerate() {
                let q = OnceCell::new();
                let keys = self.mm(&self.t(il, "ple_key.weight"), &embs, &q);
                let values = self.mm(&self.t(il, "ple_value.weight"), &embs, &q);
                ple_kv.insert(il, (keys, values));
                ple_rank[il] = j;
            }
            for il in 0..first {
                self.hc_layer_batch(il, &mut rs, &mut st.layers[il], &mut st.ple_hist, None, pos, rope);
            }
            let d = c.hc_n * c.n_embd;
            let init_hist = st.ple_hist.clone();
            let mut norms: Vec<Vec<f32>> = vec![Vec::new(); n * p];
            let width = Self::ple_block_width(p).min(n).max(1);
            let mut b0 = 0;
            while b0 < n {
                let b1 = (b0 + width).min(n);
                let token_major = b1 - b0 == 1;
                for il in first..=last {
                    if let Some((keys, values)) = ple_kv.get(&il) {
                        let j = ple_rank[il];
                        for t in b0..b1 {
                            let local = t * p + j;
                            let norm = {
                                let tap = |dep: isize| -> &[f32] {
                                    if dep >= 0 {
                                        &norms[dep as usize]
                                    } else {
                                        let row = (dep + PLE_HIST as isize) as usize;
                                        &init_hist[row * d..(row + 1) * d]
                                    }
                                };
                                let taps = [
                                    tap(local as isize - 9),
                                    tap(local as isize - 6),
                                    tap(local as isize - 3),
                                ];
                                self.ple_mix_taps(il, &mut rs[t], &keys[t], &values[t], taps)
                            };
                            norms[local] = norm;
                        }
                    }
                    if token_major { cpu_batch::record_token_major_layer(); }
                    if il == last { break; }
                    self.hc_layer_batch(il, &mut rs[b0..b1], &mut st.layers[il], &mut st.ple_hist, None, pos + b0, &rope[b0..b1]);
                }
                b0 = b1;
            }
            let total = n * p;
            for r in 0..PLE_HIST {
                let local = total as isize - PLE_HIST as isize + r as isize;
                let dst = &mut st.ple_hist[r * d..(r + 1) * d];
                if local >= 0 {
                    dst.copy_from_slice(&norms[local as usize]);
                } else {
                    let q = (local + PLE_HIST as isize) as usize;
                    dst.copy_from_slice(&init_hist[q * d..(q + 1) * d]);
                }
            }
            self.hc_layer_batch(last, &mut rs, &mut st.layers[last], &mut st.ple_hist, None, pos, rope);
            for il in last + 1..c.n_layer {
                self.hc_layer_batch(il, &mut rs, &mut st.layers[il], &mut st.ple_hist, None, pos, rope);
            }
        }
        self.hc_head_rows(&rs, mode)
    }

    fn ple_block_width(p: usize) -> usize {
        if p <= 1 { return usize::MAX; }
        let pi = p as isize;
        let mut w = usize::MAX;
        for j in 0..pi {
            for k in 1..=3isize {
                let delta = PLE_NGRAM as isize * k;
                let q = (delta + pi - 1 - j) / pi;
                let jp = j - delta + q * pi;
                if jp > j { w = w.min(q as usize); }
            }
        }
        w
    }

    /// SenseNova-Loop mHC chunk: the stream router projections run batched over the chunk (one weight read per
    /// projection), while the linear-normalization, Sinkhorn mixing, merge and mixer/FFN steps keep exact per-token
    /// order and bits.
    fn forward_mhc_chunk(&self, st: &mut State, ts: &[u32], rope: &[[i32; 4]], mode: HeadMode) -> Vec<Vec<f32>> {
        let c = &self.cfg;
        let (pos, n, s) = (st.pos, ts.len(), c.mhc_streams);
        let mut xs = self.embed_batch(ts);
        let mut rs: Vec<Vec<f32>> = vec![Vec::new(); n];
        for il in 0..c.n_layer {
            let mk = c.mhc_layer_kinds.get(il).copied().unwrap_or(0);
            if mk == 0 {
                self.block_batch(il, &mut xs, &mut st.layers[il], pos, rope);
                continue;
            }
            if mk & 1 != 0 { for t in 0..n { rs[t] = xs[t].repeat(s); } }
            let (branches, posts, mixes) = self.mhc_route_batch(il, "mhc_attn", &rs, s);
            let an = self.f(il, "attn_norm.weight");
            let hs: Vec<Vec<f32>> = branches.iter().map(|b| {
                let mut h = vec![0f32; c.n_embd];
                ops::rms_norm(b, &an, c.eps, &mut h);
                h
            }).collect();
            let attn_out = self.mixer_batch(il, &hs, &mut st.layers[il], pos, rope);
            for t in 0..n { Self::mhc_merge(&mut rs[t], &attn_out[t], &posts[t], &mixes[t], s); }
            let (branches_f, posts_f, mixes_f) = self.mhc_route_batch(il, "mhc_ffn", &rs, s);
            let pn = self.f(il, "post_attention_norm.weight");
            let hs_f: Vec<Vec<f32>> = branches_f.iter().map(|b| {
                let mut h = vec![0f32; c.n_embd];
                ops::rms_norm(b, &pn, c.eps, &mut h);
                h
            }).collect();
            let ffn_out = self.ffn_layer_batch(il, &hs_f);
            for t in 0..n { Self::mhc_merge(&mut rs[t], &ffn_out[t], &posts_f[t], &mixes_f[t], s); }
            if mk & 2 != 0 {
                let inv_s = 1.0 / s as f32;
                for t in 0..n {
                    for i in 0..c.n_embd {
                        let mut sum = 0.0f32;
                        for sc in 0..s { sum += rs[t][sc * c.n_embd + i]; }
                        xs[t][i] = sum * inv_s;
                    }
                }
            }
        }
        self.head_rows(&xs, mode)
    }

    /// `block` of the tokens `xs` at positions `pos`, `pos + 1`, ... (RoPE positions `rope`).
    fn block_batch(&self, il: usize, xs: &mut [Vec<f32>], ls: &mut LayerState, pos: usize, rope: &[[i32; 4]]) {
        let c = &self.cfg;
        let norm = |w: &str, xs: &[Vec<f32>]| {
            let w = self.f(il, w);
            xs.iter().map(|x| { let mut h = vec![0f32; c.n_embd]; ops::rms_norm(x, &w, c.eps, &mut h); h }).collect::<Vec<_>>()
        };
        let hs = norm("attn_norm.weight", xs);
        let mix = self.mixer_batch(il, &hs, ls, pos, rope);
        for (x, m) in xs.iter_mut().zip(&mix) { for (a, b) in x.iter_mut().zip(m) { *a += b; } }
        let hs = norm("post_attention_norm.weight", xs);
        let ffn = self.ffn_layer_batch(il, &hs);
        for (x, f) in xs.iter_mut().zip(&ffn) { for (a, b) in x.iter_mut().zip(f) { *a += b; } }
    }

    /// `deltanet` or `attention` of the normed inputs `hs` at positions `pos`, `pos + 1`, ...: the matrices once for
    /// the chunk, the recurrence, the QSA selection and the attention over the cache token by token.
    fn mixer_batch(&self, il: usize, hs: &[Vec<f32>], ls: &mut LayerState, pos: usize, rope: &[[i32; 4]]) -> Vec<Vec<f32>> {
        let rot = |xs: &[Vec<f32>]| xs.iter().map(|x| self.dense_rot(il, x).into_owned()).collect::<Vec<_>>();
        let hr = rot(hs);
        let (qh, qr) = (OnceCell::new(), OnceCell::new());
        match ls {
            LayerState::Recurrent { conv, s } => {
                let qkv = self.mm(&self.t(il, "attn_qkv.weight"), &hr, &qr);
                let z = self.mm(&self.t(il, "attn_gate.weight"), &hr, &qr);
                let beta = self.mm(&self.t(il, "ssm_beta.weight"), hs, &qh);
                let alpha = self.mm(&self.t(il, "ssm_alpha.weight"), hs, &qh);
                let out = self.deltanet_mix_batch(il, &qkv, &z, &beta, &alpha, conv, s);
                self.mm(&self.t(il, "ssm_out.weight"), &out, &OnceCell::new())
            }
            LayerState::Attn { k, v, ik } => {
                let sel = self.qsa_batch(il, hs, ik, pos, rope, &qh);
                let qg = self.mm(&self.t(il, "attn_q.weight"), &hr, &qr);
                let kraw = self.mm(&self.t(il, "attn_k.weight"), &hr, &qr);
                let vv = self.mm(&self.t(il, "attn_v.weight"), &hr, &qr);
                let mut out: Vec<_> = sel.into_iter().enumerate().map(|(t, cells)| {
                    let cells = cells.unwrap_or_else(|| self.cells(il, pos + t));
                    self.attn_mix(il, &qg[t], &kraw[t], &vv[t], k, v, &cells, pos + t, rope[t])
                }).collect();
                if self.cfg.arch == "minicpm5_moe" {
                    for (y, gate) in out.iter_mut().zip(self.mm(&self.t(il, "attn_gate.weight"), &hr, &qr)) {
                        for (v, g) in y.iter_mut().zip(gate) { *v *= ops::sigmoid(g); }
                    }
                }
                self.mm(&self.t(il, "attn_output.weight"), &rot(&out), &OnceCell::new())
            }
        }
    }

    /// The FFN half of a layer (`moe` or `dense_ffn`) for each of `hs`.
    fn ffn_layer_batch(&self, il: usize, hs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        if self.cfg.is_moe_layer(il) { return self.moe_batch(il, hs); }
        self.ffn_batch(il, &self.t(il, "ffn_gate.weight"), &self.t(il, "ffn_up.weight"), &self.t(il, "ffn_down.weight"), "ffn_down.weight", None, hs)
    }

    /// `ffn` of each of `hs`, every matrix read once for all of them.
    fn ffn_batch(&self, il: usize, gate: &Tensor, up: &Tensor, down: &Tensor, down_name: &str, expert: Option<usize>, hs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let rot = self.rot(il).filter(|r| r.dense || down_name == "ffn_down_exps.weight");
        let hr: Vec<Vec<f32>>;
        let hin = match rot { Some(r) => { hr = hs.iter().map(|h| r.rotated(h)).collect(); &hr[..] } None => hs };
        let q = OnceCell::new();
        let mut a = self.mm(gate, hin, &q);
        for (at, ut) in a.iter_mut().zip(self.mm(up, hin, &q)) {
            for (x, u) in at.iter_mut().zip(ut) { *x = ops::silu(*x) * u; }
        }
        let mut y = match rot {
            Some(r) => self.mm(down, &a.iter().map(|x| r.rotated(x)).collect::<Vec<_>>(), &OnceCell::new()),
            None => self.mm(down, &a, &OnceCell::new()),
        };
        if !self.loras.is_empty() && down_name == "ffn_down_exps.weight" {
            let name = format!("blk.{il}.{down_name}");
            for (at, yt) in a.iter().zip(&mut y) { self.lora_delta(&name, at, yt, expert); }
        }
        y
    }

    /// `moe` of each of `hs`. The tokens are grouped by expert, so an expert's rows are read once for every token of
    /// the chunk that routes to it; each token's sum keeps its route's order, so the bits are those of `moe`.
    fn moe_batch(&self, il: usize, hs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        if !self.fast_matvec || hs.len() <= 1 { return hs.iter().map(|h| self.moe(il, h)).collect(); }
        let c = &self.cfg;
        let q = OnceCell::new();
        let routes: Vec<Vec<(usize, f32)>> = self.mm(&self.t(il, "ffn_gate_inp.weight"), hs, &q).into_iter()
            .map(|p| self.route_layer_logits(il, p)).collect();
        let n = c.n_expert;
        let (gate, up, down) = (self.t(il, "ffn_gate_exps.weight"), self.t(il, "ffn_up_exps.weight"), self.t(il, "ffn_down_exps.weight"));
        // Exact KLSB routed experts (or canonical BF16 routed experts, §2.6 — `expert_rows`
        // dispatches either): one grouped dispatch computes every routed expert per token.
        if (self.cfg.hadamard.is_none() || self.rot(il).is_some())
            && ((self.klsb_slice(&gate).is_some() && self.klsb_slice(&up).is_some() && self.klsb_slice(&down).is_some())
                || cpu_moe::canonical_bf16_experts_active(self, &gate, &up, &down)) {
            let pairs: Vec<(usize, usize, f32)> = routes.iter().enumerate()
                .flat_map(|(t, route)| route.iter().map(move |&(e, w)| (t, e, w))).collect();
            let o = cpu_moe::expert_rows(self, il, hs, &pairs);
            let ne = c.n_embd;
            let mut ys: Vec<Vec<f32>> = (0..hs.len()).map(|_| vec![0f32; ne]).collect();
            let mut p = 0usize;
            for (t, route) in routes.iter().enumerate() {
                for &(_, weight) in route {
                    let src = &o[p * ne..(p + 1) * ne];
                    for (a, b) in ys[t].iter_mut().zip(src) { *a += weight * b; }
                    p += 1;
                }
            }
            if self.w.layer(il, "ffn_up_shexp.weight").is_ok() {
                let s: Vec<f32> = match self.w.layer(il, "ffn_gate_inp_shexp.weight") {
                    Ok(sg) => self.mm(&sg, hs, &OnceCell::new()).into_iter().map(|v| ops::sigmoid(v[0])).collect(),
                    Err(_) => vec![1.0; hs.len()],
                };
                let o = self.ffn_batch(il, &self.t(il, "ffn_gate_shexp.weight"), &self.t(il, "ffn_up_shexp.weight"), &self.t(il, "ffn_down_shexp.weight"), "ffn_down_shexp.weight", Some(0), hs);
                for ((y, s), o) in ys.iter_mut().zip(s).zip(o) { for (a, b) in y.iter_mut().zip(&o) { *a += s * b; } }
            }
            return ys;
        }
        let mut by_expert = vec![Vec::new(); n];
        // Record each token's row in its experts' batches, in the order used by the scalar reduction.
        let routes: Vec<Vec<_>> = routes.into_iter().enumerate().map(|(t, route)| {
            route.into_iter().map(|(e, weight)| {
                let row = by_expert[e].len();
                by_expert[e].push(t);
                (e, row, weight)
            }).collect()
        }).collect();
        let routed = || by_expert.par_iter().enumerate().map(|(e, ts)| {
            if ts.is_empty() { return Vec::new(); }
            let xs: Vec<Vec<f32>> = ts.iter().map(|&t| hs[t].clone()).collect();
            self.ffn_batch(il, &gate.expert(e, n), &up.expert(e, n), &down.expert(e, n), "ffn_down_exps.weight", Some(e), &xs)
        }).collect::<Vec<_>>();
        let shared = || self.w.layer(il, "ffn_up_shexp.weight").ok().map(|_| {
            let s: Vec<f32> = match self.w.layer(il, "ffn_gate_inp_shexp.weight") {
                Ok(sg) => self.mm(&sg, hs, &OnceCell::new()).into_iter().map(|v| ops::sigmoid(v[0])).collect(),
                Err(_) => vec![1.0; hs.len()],
            };
            (s, self.ffn_batch(il, &self.t(il, "ffn_gate_shexp.weight"), &self.t(il, "ffn_up_shexp.weight"), &self.t(il, "ffn_down_shexp.weight"), "ffn_down_shexp.weight", Some(0), hs))
        });
        let (outs, sh) = rayon::join(routed, shared);
        let mut ys: Vec<Vec<f32>> = routes.into_iter().map(|route| {
            let mut y = vec![0f32; c.n_embd];
            for (e, row, weight) in route {
                for (a, b) in y.iter_mut().zip(&outs[e][row]) { *a += weight * b; }
            }
            y
        }).collect();
        if let Some((s, o)) = sh {
            for ((y, s), o) in ys.iter_mut().zip(s).zip(o) { for (a, b) in y.iter_mut().zip(o) { *a += s * b; } }
        }
        ys
    }

    pub fn load(g: &'a Gguf) -> anyhow::Result<Model<'a>> { Self::load_with_lora(g, &[]) }
    pub fn load_with_lora(g: &'a Gguf, loras: &[(String, f32)]) -> anyhow::Result<Model<'a>> {
        Self::load_with_aux(g, None, loras)
    }
    pub fn load_with_aux(g: &'a Gguf, aux: Option<&'a Gguf>, loras: &[(String, f32)]) -> anyhow::Result<Model<'a>> {
        Self::load_with_matvec(g, aux, loras, false)
    }

    pub fn load_with_matvec(g: &'a Gguf, aux: Option<&'a Gguf>, loras: &[(String, f32)], fast_matvec: bool) -> anyhow::Result<Model<'a>> {
        let mut cfg = ModelConfig::from_gguf(g)?;
        // Canonical BF16 mode is fail-closed (EXACTNESS §2.6, Pass 58): a BF16 matrix tensor the
        // canonical tree cannot serve is a hard load error, never a silent fallback to other
        // numerics. Depthwise conv tensors (`*_conv1d.weight`, cols = kernel width) are not dot
        // matrices — identical native bytes in both provenances — and are excluded by name.
        if canonical_bf16_asked() {
            let bad: Vec<&str> = g.tensors.values()
                .filter(|t| t.ty == 30 && t.dims.len() >= 2 && t.dims[0] % 32 != 0 && !t.name.ends_with("_conv1d.weight"))
                .map(|t| t.name.as_str()).collect();
            anyhow::ensure!(bad.is_empty(),
                "STRATA_CANONICAL_BF16: BF16 tensors with cols not a multiple of 32 cannot run the canonical tree: {} ({} total)", bad[..bad.len().min(5)].join(", "), bad.len());
            let has_bf16_matrix = g.tensors.values().any(|t| t.ty == 30 && t.dims.len() >= 2);
            anyhow::ensure!(loras.is_empty() || !has_bf16_matrix,
                "STRATA_CANONICAL_BF16: LoRA deltas are outside the canonical semantics; refusing load with {} LoRA(s)", loras.len());
        }
        // Sidecar coverage is loud, never silent (Pass 58): partial sidecars (`--only` builds)
        // remain supported, but uncovered Q4_0 matrices run ordinary lossy kernels and the §1
        // exactness guarantee does not extend to them.
        if let Some(k) = g.klsb() {
            let covered: std::collections::HashSet<&str> = k.entries().map(|e| e.name.as_str()).collect();
            let uncovered: Vec<&str> = g.tensors.values()
                .filter(|t| t.ty == 2 && t.dims.len() >= 2 && !covered.contains(t.name.as_str()))
                .map(|t| t.name.as_str()).collect();
            if !uncovered.is_empty() {
                crate::say!("warning: KLSB sidecar does not cover {} Q4_0 tensor(s) ({}); those run lossy kernels and are outside the EXACTNESS §1 guarantee", uncovered.len(), uncovered[..uncovered.len().min(5)].join(", "));
            }
        }
        // A DFlash draft given on the command line replaces the target's own MTP head; without this the draft was
        // ignored without a word for a target GGUF that carries one.
        let is_dflash_gguf = aux.is_some_and(|ag| {
            ag.tensors.contains_key("dflash.fc.weight")
                || (ag.meta.get("general.architecture").and_then(|v| v.as_str()) == Some("dflash")
                    && ag.tensors.contains_key("fc.weight"))
        });
        if cfg.n_nextn > 0 && is_dflash_gguf {
            crate::say!("note: DFlash draft model given: the target's own MTP head is not used");
            cfg.n_nextn = 0;
        }
        let is_standalone_draft = aux.is_some_and(|ag| {
            !ag.tensors.contains_key("fc.weight")
                && !ag.tensors.contains_key("dflash.fc.weight")
                && !ag.tensors.contains_key(&format!("blk.{}.nextn.eh_proj.weight", cfg.n_layer))
                && ag.tensors.contains_key("token_embd.weight")
                && ModelConfig::from_gguf(ag).is_ok()
        });
        let mut w = Weights::new_with_aux(g, if is_standalone_draft { None } else { aux })?;
        // Tensor::scale is scalar. Ignoring a separate scale for each expert corrupts both CPU and GPU output.
        for file in std::iter::once(g).chain(w.aux_g) {
            for scale in file.tensors.values().filter(|t| t.name.ends_with("_exps.scale") && t.dims.iter().any(|&d| d > 1)) {
                let weight = format!("{}.weight", scale.name.trim_end_matches(".scale"));
                if file.tensors.get(&weight).is_some_and(|t| t.ty == 40) {
                    anyhow::bail!("unsupported NVFP4 per-expert scales in {} ({:?}). Use a different quantization for this model", scale.name, scale.dims);
                }
            }
        }
        // PTQ1_0 rows are copied to the 2-bit PTQ1_0R layout, whose AVX2 tiles decode Ternary Bonsai 27B at 1.7 tok/s
        // instead of 0.7 on an i5-8365U. The copy takes 34/28 of the file's bytes in RAM; STRATA_PTQ1_REPACK=0 keeps
        // the file's layout.
        if fast_matvec && cfg!(target_feature = "avx2") && std::env::var_os("STRATA_SCALAR").is_none()
            && std::env::var("STRATA_PTQ1_REPACK").as_deref() != Ok("0") {
            let t0 = std::time::Instant::now();
            let n = w.repack_ptq1_0();
            if n > 0 { crate::say!("ptq1_0: repacked {} MB for the CPU kernels in {:.1} s", n >> 20, t0.elapsed().as_secs_f32()); }
        }
        let mut draft_model = None;
        if is_standalone_draft {
            let ag = aux.unwrap();
            let dm = Self::load_with_matvec(ag, None, &[], fast_matvec)?;
            anyhow::ensure!(
                dm.cfg.n_vocab == cfg.n_vocab,
                "standalone draft model vocab ({}) != target vocab ({})",
                dm.cfg.n_vocab,
                cfg.n_vocab
            );
            crate::say!(
                "note: loaded standalone external draft model (arch={}, layers={}, embd={}, vocab={})",
                dm.cfg.arch, dm.cfg.n_layer, dm.cfg.n_embd, dm.cfg.n_vocab
            );
            draft_model = Some(Box::new(dm));
        } else if cfg.n_nextn == 0 {
            if let Some(ag) = aux.filter(|_| !is_dflash_gguf && w.layer(cfg.n_layer, "eagle3.fc.weight").is_ok()) {
                let il = cfg.n_layer;
                let wq = w.layer(il, "attn_q.weight")?;
                let wk = w.layer(il, "attn_k.weight")?;
                let gate = w.layer(il, "ffn_gate.weight")?;
                let out = w.layer(il, "eagle3.output.weight")?;
                let n_head = ag.meta.get("eagle3.attention.head_count").and_then(|v| v.as_u64()).map(|v| v as usize).unwrap_or(cfg.n_head);
                let head_dim = wq.rows / n_head.max(1);
                let n_head_kv = (wk.rows / head_dim.max(1)).max(1);
                let n_ff = gate.rows;
                let draft_vocab = out.rows;
                let n_rot = ag.meta.get("eagle3.rope.dimension_count").and_then(|v| v.as_u64()).map(|v| v as usize).unwrap_or(head_dim);
                let rope_base = ag.meta.get("eagle3.rope.freq_base").and_then(|v| v.as_f32()).unwrap_or(cfg.rope_base);
                let eps = ag.meta.get("eagle3.attention.layer_norm_rms_epsilon").and_then(|v| v.as_f32()).unwrap_or(cfg.eps);
                let norm_before_residual = matches!(ag.meta.get("eagle3.norm_before_residual"), Some(crate::gguf::Value::Bool(true)));
                let rope_neox = !matches!(ag.meta.get("eagle3.rope.neox"), Some(crate::gguf::Value::Bool(false)));
                let extract_layers = match ag.meta.get("eagle3.target_layers").or_else(|| ag.meta.get("eagle3.extract_layers")).and_then(|v| v.as_arr()) {
                    Some(arr) if arr.len() == 3 => {
                        let mut ls = [0usize; 3];
                        for (i, v) in arr.iter().enumerate() {
                            ls[i] = v.as_u64().context("bad eagle3 extract layer")? as usize;
                        }
                        ls
                    }
                    _ => [2, cfg.n_layer / 2, cfg.n_layer.saturating_sub(3)],
                };
                let d2t = if let Some(t) = ag.tensors.get("d2t") {
                    let n = t.dims[0] as usize;
                    anyhow::ensure!(n == draft_vocab, "d2t len {n} != draft_vocab {draft_vocab}");
                    let mut ids: Vec<i32> = match t.ty {
                        26 => ag.raw_bytes(t, 4 * n)?.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect(),
                        27 => ag.raw_bytes(t, 8 * n)?.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap()) as i32).collect(),
                        ty => anyhow::bail!("unsupported EAGLE3 d2t tensor type {ty}"),
                    };
                    if ids.windows(2).any(|w| w[0] >= w[1]) {
                        for (i, v) in ids.iter_mut().enumerate() { *v += i as i32; }
                    }
                    ids
                } else {
                    (0..draft_vocab as i32).collect()
                };
                cfg.n_nextn = 1;
                cfg.eagle3 = Some(Eagle3Config {
                    extract_layers, n_ff, n_head, n_head_kv, head_dim, n_rot, rope_base, eps,
                    draft_vocab, norm_before_residual, rope_neox, d2t,
                });
                crate::say!(
                    "note: loaded standalone EAGLE3 draft head (extract_layers={extract_layers:?}, heads={n_head}x{head_dim}, kv={n_head_kv}, ff={n_ff}, draft_vocab={draft_vocab})"
                );
            } else if is_dflash_gguf {
                let ag = aux.unwrap();
                let is_llamacpp_dflash = !ag.tensors.contains_key("dflash.fc.weight");
                let u = |k: &str| ag.meta.get(k).and_then(|v| v.as_u64()).map(|v| v as usize);
                let f = |k: &str| ag.meta.get(k).and_then(|v| v.as_f32());
                let n_layer = u("dflash.block_count").context("dflash.block_count")?;
                let block_size = u("dflash.block_size").unwrap_or(16).max(2);
                let mask_token_id = u("dflash.mask_token_id")
                    .or_else(|| u("tokenizer.ggml.mask_token_id"))
                    .context("dflash.mask_token_id")? as u32;
                let n_embd = u("dflash.embedding_length").unwrap_or(cfg.n_embd);
                let n_ff = u("dflash.feed_forward_length").context("dflash.feed_forward_length")?;
                let n_head = u("dflash.attention.head_count").unwrap_or(cfg.n_head);
                let n_head_kv = u("dflash.attention.head_count_kv").unwrap_or(cfg.n_head_kv);
                let head_dim = u("dflash.attention.key_length").unwrap_or(n_embd / n_head.max(1));
                let n_rot = u("dflash.rope.dimension_count").unwrap_or(head_dim);
                let rope_base = f("dflash.rope.freq_base").unwrap_or(cfg.rope_base);
                let eps = f("dflash.attention.layer_norm_rms_epsilon").unwrap_or(cfg.eps);
                let sliding_window = u("dflash.attention.sliding_window").unwrap_or(0);
                let input_embedding_scale = f("dflash.input_embedding_scale").unwrap_or(1.0);
                // llama.cpp's converter writes the same value as `dflash.logit_scale`.
                let output_multiplier = f("dflash.output_multiplier").or_else(|| f("dflash.logit_scale")).unwrap_or(1.0);
                let conv_kernel_size = u("dflash.conv_kernel_size").unwrap_or(0);
                let conv_group_size = u("dflash.conv_group_size").unwrap_or(0);
                let selector_rank = u("dflash.selector_rank").unwrap_or(0);
                let selector_top_k = u("dflash.selector_top_k").unwrap_or(0);
                let sample_from_anchor = !matches!(ag.meta.get("dflash.sample_from_anchor"), Some(crate::gguf::Value::Bool(false)));
                let target_layer_ids = ag.meta.get("dflash.target_layers").and_then(|v| v.as_arr())
                    .context("dflash.target_layers")?
                    .iter().map(|v| {
                        let x = v.as_u64().context("bad dflash target layer")? as usize;
                        Ok(if is_llamacpp_dflash { x.checked_sub(1).context("1-indexed dflash target layer 0")? } else { x })
                    }).collect::<anyhow::Result<Vec<_>>>()?;
                anyhow::ensure!(target_layer_ids.iter().all(|&id| id < cfg.n_layer), "dflash target_layer_ids out of range for {} layers: {target_layer_ids:?}", cfg.n_layer);
                let layer_swa = ag.meta.get("dflash.attention.sliding_window_pattern").and_then(|v| v.as_arr())
                    .filter(|a| a.len() >= n_layer)
                    .map(|a| a[..n_layer].iter().map(|v| v.as_u64().unwrap_or(0) != 0).collect())
                    .unwrap_or_else(|| vec![false; n_layer]);
                cfg.dflash = Some(DFlashConfig {
                    target_layer_ids: target_layer_ids.clone(),
                    block_size,
                    mask_token_id,
                    n_layer,
                    n_embd,
                    n_ff,
                    n_head,
                    n_head_kv,
                    head_dim,
                    n_rot,
                    rope_base,
                    eps,
                    sliding_window,
                    layer_swa,
                    input_embedding_scale,
                    output_multiplier,
                    conv_kernel_size,
                    conv_group_size,
                    selector_rank,
                    selector_top_k,
                    sample_from_anchor,
                });
                crate::say!(
                    "note: loaded standalone DFlash{} draft model (layers={n_layer}, block={block_size}, mask={mask_token_id}, target_layers={target_layer_ids:?}, heads={n_head}x{head_dim}, kv={n_head_kv}, ff={n_ff})",
                    if selector_rank > 0 { "2" } else { "" }
                );
            } else if aux.is_some_and(|ag| ag.tensors.contains_key(&format!("blk.{}.nextn.eh_proj.weight", cfg.n_layer))) {
                cfg.n_nextn = 1;
                crate::say!("note: loaded standalone MTP draft head from companion GGUF (layer {})", cfg.n_layer);
            }
        }
        if !w.validate(cfg.n_layer)? && cfg.n_nextn > 0 {
            crate::say!("note: the MTP (nextn) layer has a quant type this engine does not support; loading without MTP");
            cfg.n_nextn = 0;
        }
        // Validate the embedding table exists. Wave 3: NO whole-tensor
        // pre-touch (~1 GiB faulted at load to save one row's first fault) —
        // the first embed faults its single row (PVM single-row warming on
        // the demand path), and the background preload warms the table when
        // the model fits in RAM.
        let _emb_t = w.get("token_embd.weight")?;
        let ple = if cfg.n_embd_ple > 0 {
            let p = |k: &str| format!("{}.ple.{k}", cfg.arch);
            let arr = |k: &str| -> anyhow::Result<Vec<u64>> {
                g.get(&p(k))?.as_arr().with_context(|| p(k))?.iter().map(|v| v.as_u64().with_context(|| p(k))).collect()
            };
            let int = |k: &str| -> anyhow::Result<u64> { g.get(&p(k))?.as_u64().with_context(|| p(k)) };
            let heads_per_ngram = int("heads_per_ngram")? as usize;
            anyhow::ensure!(int("ngram_size")? == PLE_NGRAM as u64 && heads_per_ngram > 0
                && int("conv_kernel")? == PLE_KERNEL as u64, "unsupported PLE geometry");
            let t = w.get("per_layer_token_embd.weight")?;
            crate::weights::random_access(t.data);
            let direct = g.tensors.get("per_layer_token_embd.weight").and_then(|i| {
                let (f, at) = g.file_of(i);
                crate::weights::DirectRows::open(f, at, t.row_bytes())
            });
            // Stored checkpoint token maps remain authoritative; otherwise a declared compressed-vocab size builds
            // and validates the vLLM tokenizer compression map. Without either key hashing keeps using raw token ids.
            let token_ids = if let Some(map) = stored_engram_token_map(g, &cfg.arch)? {
                PleTokenIds::Stored(map)
            } else if let Some(expected) = crate::tokenizer::checkpoint_engram_compressed_vocab_size(g) {
                let tok = crate::tokenizer::Tokenizer::from_gguf(g)
                    .context("checkpoint declares Engram tokenizer compression but its tokenizer metadata could not be loaded")?;
                let map = tok.build_engram_token_map()
                    .with_context(|| format!("invalid Engram tokenizer compression map for declared compressed vocab size {expected}"))?;
                crate::say!("Engram tokenizer compression: {} compressed ids from tokenizer (declared compressed vocab size {expected})", map.compressed_vocab_size());
                PleTokenIds::Tokenizer(map)
            } else {
                PleTokenIds::Raw
            };
            let eos = int("eos_token_id")? as i64;
            let eos_hash = if eos >= 0 { token_ids.value(eos as u32).unwrap_or(eos as u64) } else { eos as u64 };
            let ple = Ple {
                mult: arr("layer_multipliers")?,
                off: arr("head_offsets")?,
                vocab: arr("head_vocab_sizes")?,
                eos,
                eos_hash,
                token_ids,
                heads_per_ngram,
                direct,
            };
            let heads = (PLE_NGRAM - 1) * heads_per_ngram;
            anyhow::ensure!(ple.mult.len() == PLE_NGRAM && ple.off.len() == heads && ple.vocab.len() == heads
                && ple.vocab.iter().all(|&v| v > 0) && heads * cfg.n_embd_ple == cfg.n_embd, "bad PLE metadata");
            if engram_strict_layout_declared(g, &cfg.arch) {
                crate::deepseek::engram::validate_head_layout(&ple.off, &ple.vocab, 1, heads, Some(t.rows as u64))
                    .context("Qwen4Exp PLE vLLM Engram head layout validation")?;
            }
            // A table from `--ple` can be made for another model: every row a token can ask for must be in it.
            let need = ple.off.iter().zip(&ple.vocab).map(|(o, v)| o.saturating_add(*v)).max().unwrap_or(0);
            anyhow::ensure!(t.cols == cfg.n_embd_ple && t.rows as u64 >= need,
                "the n-gram table is {} x {}, this model needs {} x {need} (wrong --ple file?)", t.cols, t.rows, cfg.n_embd_ple);
            Some(ple)
        } else {
            w.get("output_norm.weight")?;
            None
        };
        let cache_budget = env_ple_cache_bytes();
        let pin_budget = env_ple_pin_bytes();
        let ple_row_bytes = cfg.n_embd_ple.saturating_mul(4);
        let (engram_diag, _, engram_alpha_buckets) = initial_engram_diagnostics();
        let engram_diag_on = engram_diag.is_some();
        let mut m = Model {
            cfg, w, loras: Vec::new(), draft_model, ple, fast_matvec, lora_rt: HashMap::new(),
            ple_cache: std::sync::Mutex::new(ple_cache::RowCache::new(cache_budget)),
            ple_cache_budget: AtomicUsize::new(cache_budget),
            ple_pin: std::sync::Mutex::new(ple_pin::Cache::new(pin_budget, ple_row_bytes)),
            ple_pin_budget: AtomicUsize::new(pin_budget),
            ple_pin_ready: AtomicBool::new(false),
            ple_prefetch: AtomicBool::new(env_ple_prefetch()),
            engram_diag: std::sync::Mutex::new(engram_diag),
            engram_diag_on: AtomicBool::new(engram_diag_on),
            engram_alpha_buckets: AtomicUsize::new(engram_alpha_buckets),
            engram_mphf: std::sync::Mutex::new(None),
        };
        if let Ok(p) = std::env::var("STRATA_ENGRAM_MPHF_PATH") {
            let p = p.trim();
            if !p.is_empty() { m.configure_engram_mphf(Path::new(p)); }
        }
        m.apply_lora(loras)?;
        if let Ok(p) = std::env::var("STRATA_PLE_PREWARM") {
            let p = p.trim();
            if !p.is_empty() {
                match m.prewarm_ple_profile(Path::new(p)) {
                    Ok(n) => if n > 0 { crate::say!("PLE prewarm: {n} rows loaded into the exact row cache from {p}"); },
                    Err(e) => crate::say!("warning: STRATA_PLE_PREWARM='{p}' not used: {e:#}"),
                }
            }
        }
        Ok(m)
    }

    pub fn apply_lora(&mut self, specs: &[(String, f32)]) -> anyhow::Result<()> {
        // Load everything before touching the current overlays, so a bad adapter leaves the model unchanged.
        let loras: Vec<Lora> = specs.iter().map(|(path, scale)| load_lora(path, *scale)).collect::<anyhow::Result<_>>()?;
        // Routed-expert adapters are not baked (`bake_lora` checks the others): they index activations and the
        // residual row by their own dimensions at inference, so these must be the base tensor's.
        let ne = self.cfg.n_expert.max(1);
        for (name, e) in loras.iter().flat_map(|l| &l.entries).filter(|(n, _)| n.ends_with("ffn_down_exps.weight")) {
            let Ok(base) = self.w.get(name) else { continue };
            anyhow::ensure!(e.in_dim == base.cols && e.out_dim * ne == base.rows && (e.n_expert == 1 || e.n_expert == ne),
                "lora: target {name} is {}x{} with {ne} experts, adapter is {}x{} with {}", base.rows / ne, base.cols, e.out_dim, e.in_dim, e.n_expert);
        }
        self.w.clear_baked();
        self.lora_rt.clear();
        self.loras = loras;
        // Baking makes each target an F32 copy, which the fast CPU path then reads through the float kernel (Ternary
        // Bonsai with a 48-site rank-1 adapter: about 2 GB a token, 1 tok/s). There the delta is added at run time
        // to the quantized product instead; the reference path and the GPU upload keep the baked tensors.
        if !self.fast_matvec { return self.w.bake_lora(&self.loras); }
        for lora in &self.loras {
            for (name, e) in &lora.entries {
                if name.ends_with("ffn_down_exps.weight") { continue; }
                let Ok(base) = self.w.get(name) else { crate::say!("lora: target {name} not found, skipping"); continue };
                if e.n_expert != 1 || base.cols != e.in_dim || base.rows != e.out_dim {
                    crate::say!("lora: target {name} is {}x{}, adapter is {}x{} with {} experts; skipping", base.rows, base.cols, e.out_dim, e.in_dim, e.n_expert);
                    continue;
                }
                let mult = if lora.alpha > 0.0 { lora.scale * lora.alpha / e.rank as f32 } else { lora.scale };
                if let Some(prefix) = name.strip_suffix(".attn_qkv_gate.weight")
                    && let (Ok(qkv), Ok(gate)) = (self.w.get(&format!("{prefix}.attn_qkv.weight")), self.w.get(&format!("{prefix}.attn_gate.weight")))
                    && qkv.rows + gate.rows == e.out_dim
                {
                    let split = qkv.rows * e.rank;
                    self.lora_rt.entry(qkv.data.as_ptr() as usize).or_default()
                        .push(RtLora { mult, rank: e.rank, a: e.a[0].clone(), b: e.b[0][..split].to_vec() });
                    self.lora_rt.entry(gate.data.as_ptr() as usize).or_default()
                        .push(RtLora { mult, rank: e.rank, a: e.a[0].clone(), b: e.b[0][split..].to_vec() });
                } else {
                    self.lora_rt.entry(base.data.as_ptr() as usize).or_default()
                        .push(RtLora { mult, rank: e.rank, a: e.a[0].clone(), b: e.b[0].clone() });
                }
            }
        }
        if !self.lora_rt.is_empty() { crate::say!("lora: {} tensors take their deltas at run time", self.lora_rt.len()); }
        Ok(())
    }

    /// Adds the run-time LoRA deltas of `t` (`lora_rt`) for input `x` (the input `t` reads) to `y`. The same sums as
    /// the baked weights, W + mult B A, in another order.
    fn lora_add(&self, t: &Tensor, x: &[f32], y: &mut [f32]) {
        let Some(ls) = self.lora_rt.get(&(t.data.as_ptr() as usize)) else { return };
        for l in ls {
            for r in 0..l.rank {
                let s = l.mult * l.a[r * x.len()..(r + 1) * x.len()].iter().zip(x).map(|(a, b)| a * b).sum::<f32>();
                for (o, yv) in y.iter_mut().enumerate() { *yv += s * l.b[o * l.rank + r]; }
            }
        }
    }

    pub fn lora_delta(&self, name: &str, x: &[f32], y: &mut [f32], expert: Option<usize>) {
        for lora in &self.loras {
            if let Some(e) = lora.entries.get(name) {
                let ei = if e.n_expert == 1 { 0 } else { expert.unwrap_or(0) };
                if ei >= e.n_expert && e.n_expert > 1 { continue; }
                let a = &e.a[ei];
                let b = &e.b[ei];
                let rank = e.rank;
                let in_dim = e.in_dim;
                let out_dim = e.out_dim;
                for r in 0..rank {
                    let mut s = 0f32;
                    for i in 0..in_dim {
                        if i < x.len() { s += a[r * in_dim + i] * x[i]; }
                    }
                    let coef = if lora.alpha > 0.0 { lora.scale * lora.alpha / rank as f32 * s } else { lora.scale * s };
                    for o in 0..out_dim {
                        if o < y.len() { y[o] += coef * b[o * rank + r]; }
                    }
                }
            }
        }
    }

    fn t(&self, il: usize, suffix: &str) -> Tensor<'a> {
        self.w.layer(il, suffix).unwrap_or_else(|e| panic!("{e:#}"))
    }
    /// The tensor as floats: an F32 tensor in place (the mapped file aligns tensor data), others dequantized. Called
    /// per token and layer, so the in-place read matters (a copy of `ssm_conv1d` per token was 10% of a CPU prefill).
    fn f(&self, il: usize, suffix: &str) -> std::borrow::Cow<'a, [f32]> {
        let t = self.t(il, suffix);
        if let Some(values) = t.as_f32() { return values.into(); }
        if let Some(ks) = self.klsb_slice(&t) {
            let prof = klsb_prof::enabled();
            let t0 = prof.then(std::time::Instant::now);
            let mut v = vec![0f32; t.rows * t.cols];
            if t.rows > 16 && rayon::current_num_threads() > 1 {
                v.par_chunks_exact_mut(t.cols).enumerate().for_each(|(r, out)| {
                    ks.reconstruct_row_f32(r, t.cols, out);
                    if t.scale != 1.0 { for x in out.iter_mut() { *x *= t.scale; } }
                });
            } else {
                for (r, out) in v.chunks_exact_mut(t.cols).enumerate() {
                    ks.reconstruct_row_f32(r, t.cols, out);
                    if t.scale != 1.0 { for x in out.iter_mut() { *x *= t.scale; } }
                }
            }
            if let Some(t0) = t0 { klsb_prof::record_threads(); klsb_prof::add_reconstruct(t.rows, t.rows * t.cols, t0.elapsed()); }
            return v.into();
        }
        t.to_f32().into()
    }

    pub fn embed(&self, token: u32) -> Vec<f32> {
        let mut x = vec![0f32; self.cfg.n_embd];
        self.embed_into(token, &mut x);
        x
    }

    pub fn embed_into(&self, token: u32, out: &mut [f32]) {
        debug_assert_eq!(out.len(), self.cfg.n_embd);
        let idx = (token as usize).min(self.cfg.n_vocab.saturating_sub(1));
        let t = self.w.get("token_embd.weight").unwrap();
        if !self.reconstruct_klsb_row(&t, idx, out) { t.row(idx, out); }
        if let Some(r) = self.cfg.hadamard.as_ref().filter(|r| r.dense) { r.unrotate(out); }
    }

    /// `embed` for a batch: resolves the table's KLSB entry once and reconstructs rows in parallel.
    fn embed_batch(&self, tokens: &[u32]) -> Vec<Vec<f32>> {
        if tokens.len() <= 1 { return tokens.iter().map(|&t| self.embed(t)).collect(); }
        let t = self.w.get("token_embd.weight").unwrap();
        let ks = self.klsb_slice(&t);
        let (n, nv) = (self.cfg.n_embd, self.cfg.n_vocab);
        let had = self.cfg.hadamard.as_ref().filter(|r| r.dense);
        let one = |token: u32| -> Vec<f32> {
            let idx = (token as usize).min(nv.saturating_sub(1));
            let mut x = vec![0f32; n];
            if let Some(ks) = &ks {
                ks.reconstruct_row_f32(idx, t.cols, &mut x);
                if t.scale != 1.0 { for v in x.iter_mut() { *v *= t.scale; } }
            } else {
                t.row(idx, &mut x);
            }
            if let Some(r) = had { r.unrotate(&mut x); }
            x
        };
        let prof = klsb_prof::enabled();
        let t0 = prof.then(std::time::Instant::now);
        let out: Vec<Vec<f32>> = if ks.is_some() && rayon::current_num_threads() > 1 {
            tokens.par_iter().map(|&tk| one(tk)).collect()
        } else {
            tokens.iter().map(|&tk| one(tk)).collect()
        };
        if let Some(t0) = t0 {
            klsb_prof::record_threads();
            if ks.is_some() { klsb_prof::add_reconstruct(tokens.len(), tokens.len() * n, t0.elapsed()); }
        }
        out
    }

    /// Run one token; returns logits over the vocabulary.
    pub fn step(&self, st: &mut State, token: u32) -> Vec<f32> { self.step_h(st, token).0 }

    /// Run one token; returns logits and the last hidden state (before output_norm).
    pub fn step_h(&self, st: &mut State, token: u32) -> (Vec<f32>, Vec<f32>) {
        let rope_pos = st.rope_pos;
        self.step_embed_h(st, self.embed(token), rope_pos, token)
    }

    /// Feed a precomputed input embedding at explicit M-RoPE positions. `token` is used only by qwen4exp's PLE;
    /// pass the placeholder id for image tokens. The KV row still advances by one.
    pub fn step_embed(&self, st: &mut State, x: Vec<f32>, rope_pos: [i32; 4], token: u32) -> Vec<f32> {
        self.step_embed_h(st, x, rope_pos, token).0
    }

    pub fn step_embed_h(&self, st: &mut State, mut x: Vec<f32>, rope_pos: [i32; 4], token: u32) -> (Vec<f32>, Vec<f32>) {
        if self.cfg.hc_n > 0 { return self.step_embed_hc(st, x, rope_pos, token); }
        if self.cfg.mhc_streams > 0 { return self.step_embed_mhc(st, x, rope_pos); }
        let kv_pos = st.pos;
        for il in 0..self.cfg.n_layer { self.block(il, &mut x, &mut st.layers[il], kv_pos, rope_pos); }
        st.pos += 1;
        st.rope_pos = [rope_pos[0] + 1; 4];
        (self.head(&x, &self.w.get("output_norm.weight").unwrap().to_f32()), x)
    }

    /// SenseNova-Loop (`sensenova_loop`): shared-weight looped layers with manifold-constrained hyper-connections (mHC)
    /// and 20-step log-space Sinkhorn-Knopp doubly-stochastic stream mixing.
    fn step_embed_mhc(&self, st: &mut State, mut x: Vec<f32>, rope_pos: [i32; 4]) -> (Vec<f32>, Vec<f32>) {
        let c = &self.cfg;
        let kv_pos = st.pos;
        let s = c.mhc_streams;
        let mut r = Vec::new();
        for il in 0..c.n_layer {
            let mk = c.mhc_layer_kinds.get(il).copied().unwrap_or(0);
            if mk == 0 {
                self.block(il, &mut x, &mut st.layers[il], kv_pos, rope_pos);
                continue;
            }
            if mk & 1 != 0 {
                r = x.repeat(s);
            }
            let (mut branch, post, mix) = self.mhc_route(il, "mhc_attn", &r, s);
            let mut h = vec![0f32; c.n_embd];
            ops::rms_norm(&branch, &self.f(il, "attn_norm.weight"), c.eps, &mut h);
            let attn_out = match &mut st.layers[il] {
                LayerState::Recurrent { conv, s: dstate } => self.deltanet(il, &h, conv, dstate),
                LayerState::Attn { k, v, ik } => self.attention(il, &h, k, v, ik, kv_pos, rope_pos),
            };
            Self::mhc_merge(&mut r, &attn_out, &post, &mix, s);
            let (branch_f, post_f, mix_f) = self.mhc_route(il, "mhc_ffn", &r, s);
            branch = branch_f;
            ops::rms_norm(&branch, &self.f(il, "post_attention_norm.weight"), c.eps, &mut h);
            let ffn_out = if c.is_moe_layer(il) { self.moe(il, &h) } else { self.dense_ffn(il, &h) };
            Self::mhc_merge(&mut r, &ffn_out, &post_f, &mix_f, s);
            if mk & 2 != 0 {
                let inv_s = 1.0 / s as f32;
                for i in 0..c.n_embd {
                    let mut sum = 0.0f32;
                    for sc in 0..s { sum += r[sc * c.n_embd + i]; }
                    x[i] = sum * inv_s;
                }
            }
        }
        st.pos += 1;
        st.rope_pos = [rope_pos[0] + 1; 4];
        (self.head(&x, &self.w.get("output_norm.weight").unwrap().to_f32()), x)
    }

    fn mhc_route_parts(logits: &[f32], streams: usize, r: &[f32], n: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let pre: Vec<f32> = logits[..streams].iter().map(|&v| ops::sigmoid(v)).collect();
        let post: Vec<f32> = logits[streams..2 * streams].iter().map(|&v| 2.0 * ops::sigmoid(v)).collect();
        let mix = if logits.len() <= 2 * streams {
            let mut id = vec![0.0f32; streams * streams];
            for i in 0..streams { id[i * streams + i] = 1.0; }
            id
        } else {
            let mut m = logits[2 * streams..2 * streams + streams * streams].to_vec();
            for _ in 0..20 {
                for r0 in 0..streams {
                    let row = &mut m[r0 * streams..(r0 + 1) * streams];
                    let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let lse = mx + row.iter().map(|&v| (v - mx).exp()).sum::<f32>().ln();
                    for v in row.iter_mut() { *v -= lse; }
                }
                for c0 in 0..streams {
                    let mut mx = f32::NEG_INFINITY;
                    for r0 in 0..streams { mx = mx.max(m[r0 * streams + c0]); }
                    let mut se = 0.0f32;
                    for r0 in 0..streams { se += (m[r0 * streams + c0] - mx).exp(); }
                    let lse = mx + se.ln();
                    for r0 in 0..streams { m[r0 * streams + c0] -= lse; }
                }
            }
            m.into_iter().map(f32::exp).collect()
        };
        let mut branch = vec![0.0f32; n];
        for (sc, &p) in pre.iter().enumerate() {
            for (bi, &rv) in branch.iter_mut().zip(&r[sc * n..(sc + 1) * n]) {
                *bi += p * rv;
            }
        }
        (branch, post, mix)
    }

    fn mhc_route(&self, il: usize, prefix: &str, r: &[f32], streams: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let n = self.cfg.n_embd;
        let sq_mean = r.iter().map(|&v| v * v).sum::<f32>() / (r.len().max(1) as f32);
        let scale = 1.0 / (sq_mean + 1e-6).sqrt();
        let norm: Vec<f32> = r.iter().map(|&v| v * scale).collect();
        let w = self.t(il, &format!("{prefix}.weight"));
        let b = self.f(il, &format!("{prefix}.bias"));
        let mut logits = self.mv(&w, &norm);
        for (l, &bi) in logits.iter_mut().zip(b.iter()) { *l += bi; }
        Self::mhc_route_parts(&logits, streams, r, n)
    }

    fn mhc_route_batch(&self, il: usize, prefix: &str, rs: &[Vec<f32>], streams: usize) -> (Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let n = self.cfg.n_embd;
        let norms: Vec<Vec<f32>> = rs.iter().map(|r| {
            let sq_mean = r.iter().map(|&v| v * v).sum::<f32>() / (r.len().max(1) as f32);
            let scale = 1.0 / (sq_mean + 1e-6).sqrt();
            r.iter().map(|&v| v * scale).collect()
        }).collect();
        let w = self.t(il, &format!("{prefix}.weight"));
        let b = self.f(il, &format!("{prefix}.bias"));
        let logits = self.mm(&w, &norms, &OnceCell::new());
        let (mut branches, mut posts, mut mixes) = (Vec::with_capacity(rs.len()), Vec::with_capacity(rs.len()), Vec::with_capacity(rs.len()));
        for (r, mut l) in rs.iter().zip(logits) {
            for (x, &bi) in l.iter_mut().zip(b.iter()) { *x += bi; }
            let (branch, post, mix) = Self::mhc_route_parts(&l, streams, r, n);
            branches.push(branch); posts.push(post); mixes.push(mix);
        }
        (branches, posts, mixes)
    }

    fn mhc_merge(r: &mut [f32], branch: &[f32], post: &[f32], mix: &[f32], streams: usize) {
        let n = branch.len();
        let old = r.to_vec();
        for r0 in 0..streams {
            let p = post[r0];
            let dst = &mut r[r0 * n..(r0 + 1) * n];
            for i in 0..n {
                let mut acc = p * branch[i];
                for c0 in 0..streams {
                    acc += mix[r0 * streams + c0] * old[c0 * n + i];
                }
                dst[i] = acc;
            }
        }
    }

    /// qwen4exp: the residual is a stack of hc_n streams (hyper-connections). Every half-layer reads the stack
    /// down to one vector, runs its block and writes the output back into every stream with a per-stream weight.
    /// Layers holding `ple_key` first add the per-layer n-gram embedding (PLE) to the stack. Returns the logits
    /// and the stack before the head's read (the MTP draft input). Mirrors original Strata's `Engine::enqueue` (llama.cpp qwen4exp.cpp).
    fn step_embed_hc(&self, st: &mut State, x: Vec<f32>, rope_pos: [i32; 4], token: u32) -> (Vec<f32>, Vec<f32>) {
        let c = &self.cfg;
        let mut r = x.repeat(c.hc_n);
        let emb = self.ple_embed(&mut st.ple_prev, token);
        for il in 0..c.n_layer {
            if self.w.layer(il, "ple_key.weight").is_ok() { self.ple(il, &mut r, &emb, &mut st.ple_hist); }
            let (h, inj) = self.hc_read(&r, &format!("blk.{il}.hc_attn_"));
            let mix = match &mut st.layers[il] {
                LayerState::Recurrent { conv, s } => self.deltanet(il, &h, conv, s),
                LayerState::Attn { k, v, ik } => self.attention(il, &h, k, v, ik, st.pos, rope_pos),
            };
            Self::hc_write(&mut r, &mix, &inj);
            let (h, inj) = self.hc_read(&r, &format!("blk.{il}.hc_ffn_"));
            let ffn = if c.is_moe_layer(il) { self.moe(il, &h) } else { self.dense_ffn(il, &h) };
            Self::hc_write(&mut r, &ffn, &inj);
        }
        st.pos += 1;
        st.rope_pos = [rope_pos[0] + 1; 4];
        let (h, _) = self.hc_read(&r, "output_hc_");
        (self.mv(&self.w.get("output.weight").unwrap(), &h), r)
    }

    /// Hyper-connection read (`build_hc_mix`) of the stack `r` with the tensors `{p}norm/down/up/inject.weight`:
    /// xn = per-stream RMSNorm(r), lo = silu(down·xn / hc), mixed = mean over streams of xn ⊙ sigmoid(up·lo),
    /// inject = inject·xn (empty when there is no inject tensor, as in the head).
    fn hc_read(&self, r: &[f32], p: &str) -> (Vec<f32>, Vec<f32>) {
        let (n, hc_n) = (self.cfg.n_embd, self.cfg.hc_n);
        let hc = hc_n as f32;
        let t = |s: &str| self.w.get(&format!("{p}{s}.weight"));
        let mut xn = vec![0f32; r.len()];
        self.gnorm(r, &t("norm").unwrap().to_f32(), &mut xn);
        let q = OnceCell::new();
        let lo: Vec<f32> = self.mv_cached(&t("down").unwrap(), &xn, &q).into_iter().map(|v| ops::silu(v * (1.0 / hc))).collect();
        let up = self.mv(&t("up").unwrap(), &lo);
        let mut mixed = vec![0f32; n];
        // Each output lane j sums over streams 0..hc_n in the same order as the flat loop.
        mixed.par_chunks_mut(256).enumerate().for_each(|(c, dst)| {
            let (base, len) = (c * 256, dst.len());
            for s in 0..hc_n {
                let off = s * n + base;
                for (o, (&x, &g)) in dst.iter_mut().zip(xn[off..off + len].iter().zip(&up[off..off + len])) {
                    *o += x * ops::sigmoid(g) / hc;
                }
            }
        });
        (mixed, t("inject").map(|w| self.mv_cached(&w, &xn, &q)).unwrap_or_default())
    }

    /// `hc_read` of each stack of `rs`, every matrix read once for all of them.
    fn hc_read_batch(&self, rs: &[Vec<f32>], p: &str) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let (n, hc_n) = (self.cfg.n_embd, self.cfg.hc_n);
        let hc = hc_n as f32;
        let t = |s: &str| self.w.get(&format!("{p}{s}.weight"));
        let norm = t("norm").unwrap().to_f32();
        let xns: Vec<Vec<f32>> = rs.par_iter().map(|r| { let mut xn = vec![0f32; r.len()]; self.gnorm(r, &norm, &mut xn); xn }).collect();
        let q = OnceCell::new();
        let lo: Vec<Vec<f32>> = self.mm(&t("down").unwrap(), &xns, &q).into_iter()
            .map(|l| l.into_iter().map(|v| ops::silu(v * (1.0 / hc))).collect()).collect();
        let ups = self.mm(&t("up").unwrap(), &lo, &OnceCell::new());
        let mixed: Vec<Vec<f32>> = if rs.len() >= 4 {
            ups.into_par_iter().zip(&xns).map(|(up, xn)| {
                let mut mixed = vec![0f32; n];
                for s in 0..hc_n {
                    let off = s * n;
                    for (o, (&x, &g)) in mixed.iter_mut().zip(xn[off..off + n].iter().zip(&up[off..off + n])) {
                        *o += x * ops::sigmoid(g) / hc;
                    }
                }
                mixed
            }).collect()
        } else {
            ups.into_iter().zip(&xns).map(|(up, xn)| {
                let mut mixed = vec![0f32; n];
                mixed.par_chunks_mut(256).enumerate().for_each(|(c, dst)| {
                    let (base, len) = (c * 256, dst.len());
                    for s in 0..hc_n {
                        let off = s * n + base;
                        for (o, (&x, &g)) in dst.iter_mut().zip(xn[off..off + len].iter().zip(&up[off..off + len])) {
                            *o += x * ops::sigmoid(g) / hc;
                        }
                    }
                });
                mixed
            }).collect()
        };
        let inj = match t("inject") { Ok(w) => self.mm(&w, &xns, &q), Err(_) => vec![Vec::new(); rs.len()] };
        (mixed, inj)
    }

    /// Hyper-connection write (`build_hc_combine`): stream c += out * 2 sigmoid(inject[c] / hc).
    fn hc_write(r: &mut [f32], out: &[f32], inj: &[f32]) {
        let hc = inj.len() as f32;
        for (rc, &j) in r.chunks_exact_mut(out.len()).zip(inj) {
            let w = 2.0 * ops::sigmoid(j / hc);
            for (a, b) in rc.iter_mut().zip(out) { *a += b * w; }
        }
    }

    /// Per-stream RMSNorm of an hc_n x n_embd stack with an hc_n x n_embd gamma.
    fn gnorm(&self, x: &[f32], w: &[f32], out: &mut [f32]) {
        let n = self.cfg.n_embd;
        for ((xc, wc), oc) in x.chunks_exact(n).zip(w.chunks_exact(n)).zip(out.chunks_exact_mut(n)) {
            ops::rms_norm(xc, wc, self.cfg.eps, oc);
        }
    }

    // ---------------------------------------------------------------------------------------------------------
    // Qwen4Exp PLE host row-cache / prefetch / diagnostics configuration

    /// Current host-side PLE exact row-cache counters and resident bytes.
    pub fn ple_cache_stats(&self) -> ple_cache::Stats {
        self.ple_cache.lock().unwrap_or_else(|e| e.into_inner()).stats()
    }

    /// Set the PLE exact row-cache budget in bytes (`0` disables the cache and keeps the uncached read path).
    pub fn set_ple_cache_bytes(&mut self, bytes: usize) {
        self.ple_cache_budget.store(bytes, Ordering::Relaxed);
        self.ple_cache.lock().unwrap_or_else(|e| e.into_inner()).set_budget(bytes);
    }

    /// Current pinned/UVA PLE hot-row cache counters (capacity, hits/misses, inserts/evictions, availability).
    pub fn ple_pin_stats(&self) -> ple_pin::Stats {
        self.ple_pin.lock().unwrap_or_else(|e| e.into_inner()).stats()
    }

    /// Whether the pinned PLE hot-row tier is active.
    pub fn ple_pin_available(&self) -> bool { self.ple_pin_ready.load(Ordering::Relaxed) }

    /// One-line PLE cache/pin summary for diagnostics/CLI stats (`STRATA_PLE_STATS=1` or tests).
    pub fn ple_pin_summary(&self) -> String {
        let h = self.ple_cache_stats();
        let p = self.ple_pin_stats();
        format!(
            "PLE caches: host budget={} resident={} hits={} misses={} entries={}; pin budget={} capacity={} resident={} hits={} misses={} entries={} evictions={} available={}",
            h.budget_bytes, h.resident_bytes, h.hits, h.misses, h.entries,
            p.budget_bytes, p.capacity_rows, p.resident_rows, p.hits, p.misses, p.resident_rows, p.evictions, p.available,
        )
    }

    /// Set the bounded pinned/UVA PLE hot-row budget in bytes (`0` disables pinned tiles; safe fallback to the
    /// ordinary host row cache/pageable reads). When a backend offload handle is already configured, the slab is
    /// resized immediately (outside graph capture).
    pub fn set_ple_pin_bytes(&mut self, bytes: usize) {
        self.ple_pin_budget.store(bytes, Ordering::Relaxed);
        let active = {
            let mut cache = self.ple_pin.lock().unwrap_or_else(|e| e.into_inner());
            cache.set_budget(bytes);
            cache.active()
        };
        self.ple_pin_ready.store(active, Ordering::Relaxed);
    }

    /// Attach a backend PLE offload handle (CUDA) to the pinned cache and allocate up to the configured budget.
    /// Returns whether the pinned tier is active; unavailable/allocation failure/zero budget keeps the host path.
    /// Existing exact rows in the bounded host cache are migrated into the pinned tier (oldest/LRU first).
    pub fn configure_ple_offload(&self, offload: std::sync::Arc<dyn crate::backend::PleOffload>) -> bool {
        if self.ple.is_none() { return false; }
        let row_bytes = self.cfg.n_embd_ple.saturating_mul(4);
        let budget = self.ple_pin_budget.load(Ordering::Relaxed);
        let active = {
            let mut cache = self.ple_pin.lock().unwrap_or_else(|e| e.into_inner());
            cache.configure(offload, row_bytes, budget);
            cache.active()
        };
        self.ple_pin_ready.store(active, Ordering::Relaxed);
        if active {
            let snapshot = self.ple_cache.lock().unwrap_or_else(|e| e.into_inner()).snapshot_lru();
            if !snapshot.is_empty() {
                let mut cache = self.ple_pin.lock().unwrap_or_else(|e| e.into_inner());
                for (table, r, vals) in snapshot {
                    if cache.insert(table, r, &vals) { cache.stats.migrated += 1; }
                }
            }
            crate::say!("PLE pinned cache: {} MiB pinned host slab ({} rows x {} B)", budget >> 20, self.ple_pin_stats().capacity_rows, row_bytes);
        }
        active
    }

    /// Hint-only row-index precompute for a sequence: returns the flat `(ngram order, head)` table row ids for
    /// `tokens` from `prev` without mutating caller state, diagnostics or caches.
    pub fn precompute_ple_rows(&self, prev: [i64; 2], tokens: &[u32]) -> Vec<u64> {
        if self.ple.is_none() || tokens.is_empty() { return Vec::new(); }
        let mut p = prev;
        let mut rows = Vec::with_capacity(tokens.len() * self.cfg.n_embd / self.cfg.n_embd_ple.max(1));
        for &t in tokens { rows.extend(self.ple_rows_inner(&mut p, t, false)); }
        rows
    }

    /// Prewarm hot rows from a saved frequency profile file: each non-comment line holds `row_id [count]`
    /// (whitespace/comma separated; blank lines and `#` comments ignored). Rows are ordered by descending count then
    /// ascending id, validated against the PLE table row count, truncated to the configured cache capacity and
    /// prefetched into the host/pinned row cache. Hint only: never changes outputs or token history.
    pub fn prewarm_ple_profile(&self, path: &Path) -> anyhow::Result<usize> {
        if self.ple.is_none() { return Ok(0); }
        let text = std::fs::read_to_string(path).with_context(|| format!("reading PLE prewarm profile {}", path.display()))?;
        self.prewarm_ple_profile_text(&text)
    }

    /// As `prewarm_ple_profile` from profile text (embedded tests/hooks).
    pub(crate) fn prewarm_ple_profile_text(&self, text: &str) -> anyhow::Result<usize> {
        if self.ple.is_none() { return Ok(0); }
        let table = self.w.get("per_layer_token_embd.weight")?;
        let mut counts: HashMap<u64, u64> = HashMap::new();
        for (i, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() { continue; }
            let mut parts = line.split(|c: char| c.is_whitespace() || c == ',');
            let id_s = parts.next().unwrap_or("").trim();
            if id_s.is_empty() { continue; }
            let id: u64 = id_s.parse().with_context(|| format!("line {}: bad PLE row id '{id_s}'", i + 1))?;
            let count = match parts.next() {
                Some(s) if !s.trim().is_empty() => s.trim().parse::<u64>().with_context(|| format!("line {}: bad count '{s}'", i + 1))?,
                _ => 1,
            };
            if id >= table.rows as u64 { continue; }
            *counts.entry(id).or_insert(0) = counts.get(&id).copied().unwrap_or(0).saturating_add(count.max(1));
        }
        if counts.is_empty() { return Ok(0); }
        let mut ordered: Vec<(u64, u64)> = counts.into_iter().collect();
        ordered.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        let row_bytes = (self.cfg.n_embd_ple.saturating_mul(4)).max(1);
        let host_max = if self.ple_cache_budget.load(Ordering::Relaxed) > 0 { self.ple_cache_budget.load(Ordering::Relaxed) / row_bytes } else { 0 };
        let pin_max = if self.ple_pin_ready.load(Ordering::Relaxed) { self.ple_pin.lock().unwrap_or_else(|e| e.into_inner()).capacity_rows() } else { 0 };
        let max_rows = host_max.max(pin_max);
        if max_rows == 0 { return Ok(0); }
        let rows: Vec<u64> = ordered.into_iter().take(max_rows).map(|(r, _)| r).collect();
        Ok(self.prefetch_ple_rows(&rows))
    }

    /// Prewarm explicit PLE table row ids (bounded hint; identical to `prefetch_ple_rows`).
    pub fn prewarm_ple_rows(&self, rows: &[u64]) -> usize { self.prefetch_ple_rows(rows) }

    /// Enable/disable the deterministic prompt/candidate PLE prefetch hints (hints never alter output rows).
    pub fn set_ple_prefetch(&mut self, enabled: bool) {
        self.ple_prefetch.store(enabled, Ordering::Relaxed);
    }

    /// Whether deterministic PLE prefetch hints are enabled.
    pub fn ple_prefetch_enabled(&self) -> bool { self.ple_prefetch.load(Ordering::Relaxed) }

    /// Whether observation-only Qwen4 PLE diagnostics are enabled.
    pub fn engram_diagnostics_enabled(&self) -> bool { self.engram_diag_on.load(Ordering::Relaxed) }

    /// Enable or clear the observation-only shared Engram diagnostics for Qwen4 PLE hashing, route masks and
    /// alpha/gate statistics. Disabling never changes model outputs.
    pub fn set_engram_diagnostics(&mut self, enabled: bool) {
        if enabled {
            let buckets = self.engram_alpha_buckets.load(Ordering::Relaxed).max(1);
            let mut guard = self.engram_diag.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                let mut d = crate::deepseek::engram::EngramDiagnostics::new();
                if buckets != ENGRAM_DEFAULT_ALPHA_BUCKETS {
                    d.alpha_hist = crate::deepseek::engram::AlphaHistogram::new(buckets);
                }
                *guard = Some(d);
            }
            drop(guard);
            self.engram_diag_on.store(true, Ordering::Relaxed);
        } else {
            self.engram_diag_on.store(false, Ordering::Relaxed);
            *self.engram_diag.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
    }

    /// Set the number of alpha/gate histogram buckets (clamped to 1..=64); resets histogram counts.
    pub fn set_engram_alpha_buckets(&mut self, buckets: usize) {
        let n = buckets.clamp(1, 64);
        self.engram_alpha_buckets.store(n, Ordering::Relaxed);
        if let Some(d) = self.engram_diag.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            d.alpha_hist = crate::deepseek::engram::AlphaHistogram::new(n);
            for layer in d.layers.values_mut() { layer.alpha_hist = crate::deepseek::engram::AlphaHistogram::new(n); }
        }
    }

    /// Snapshot of the observation-only diagnostics (None when disabled).
    pub fn engram_diagnostics(&self) -> Option<crate::deepseek::engram::EngramDiagnostics> {
        self.engram_diag.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Format the optional route-stratified Qwen4 PLE diagnostics report for perplexity/eval summaries.
    pub fn engram_ple_diagnostics_report(&self) -> Option<String> {
        let d = self.engram_diagnostics()?;
        Some(format_engram_ple_diagnostics(&d))
    }

    /// Record one scored token NLL against the route mask of the most recent PLE lookup (perplexity/eval hook).
    pub fn record_engram_ple_nll(&self, nll: f32) {
        if !self.engram_diag_on.load(Ordering::Relaxed) { return; }
        let mut guard = self.engram_diag.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(d) = guard.as_mut() {
            let mask = d.last_route.as_ref().map(|m| m.mask).unwrap_or(crate::deepseek::engram::RouteMask::COLD);
            d.record_nll(Some(0), mask, nll);
        }
    }

    /// Validate an Engram-Nine MPHF artifact for the host guard. Any read/parse/checksum/metadata failure disables it
    /// fail-safely (cold collision-preserving rows remain active); valid artifacts are recorded but not applied to
    /// Qwen4Exp PLE because one MPHF key->row mapping cannot represent its multi-head `(order, head)` row set.
    pub fn configure_engram_mphf(&mut self, path: &Path) -> EngramMphfStatus {
        let mut status = EngramMphfStatus {
            path: path.to_path_buf(), artifact_valid: false, applied: false, invalid_reason: None,
            table_id: None, layer_id: None, ngram_order: None, key_len: None, key_count: None,
            hot_row_start: None, hot_row_count: None,
        };
        match std::fs::read(path) {
            Err(e) => {
                let reason = format!("read failed: {e}");
                crate::say!("Engram MPHF guard: {} could not be read ({reason}); cold collision-preserving rows remain active", path.display());
                status.invalid_reason = Some(reason);
            }
            Ok(bytes) => {
                let tier = crate::deepseek::engram_mphf::EngramTwoTier::from_bytes(&bytes, None);
                if let Some(artifact) = tier.artifact() {
                    let h = artifact.header();
                    status.artifact_valid = true;
                    status.table_id = Some(h.table_id);
                    status.layer_id = Some(h.layer_id);
                    status.ngram_order = Some(h.ngram_order);
                    status.key_len = Some(h.key_len);
                    status.key_count = Some(h.key_count);
                    status.hot_row_start = Some(h.hot_row_start);
                    status.hot_row_count = Some(h.hot_row_count);
                    crate::say!("{}", status.summary());
                } else {
                    let reason = tier.invalid_reason().unwrap_or("invalid artifact").to_string();
                    crate::say!("Engram MPHF guard: {} failed validation ({reason}); cold collision-preserving rows remain active", path.display());
                    status.invalid_reason = Some(reason);
                }
            }
        }
        *self.engram_mphf.lock().unwrap_or_else(|e| e.into_inner()) = Some(status.clone());
        status
    }

    pub fn engram_mphf_status(&self) -> Option<EngramMphfStatus> {
        self.engram_mphf.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Prefetch exact PLE rows into the bounded host/pinned caches as a hint; never mutates token history or outputs.
    pub fn prefetch_ple_rows(&self, rows: &[u64]) -> usize {
        if self.ple.is_none() || rows.is_empty()
            || (self.ple_cache_budget.load(Ordering::Relaxed) == 0 && !self.ple_pin_ready.load(Ordering::Relaxed)) { return 0; }
        let table = self.w.get("per_layer_token_embd.weight").unwrap();
        let klsb = self.klsb_slice(&table);
        self.prefetch_ple_rows_with(&table, klsb.as_ref(), rows)
    }

    /// Prefetch rows for candidate next-token ids that all share `prev` (speculative/TreeGraft/GPU hook).
    /// `prev` is passed by value: callers can offer candidates without advancing the real PLE context.
    pub fn prefetch_ple_tokens(&self, prev: [i64; 2], tokens: &[u32]) -> usize {
        if self.ple.is_none() || tokens.is_empty() { return 0; }
        let mut rows = Vec::new();
        for &t in tokens {
            let mut p = prev;
            rows.extend(self.ple_rows_inner(&mut p, t, false));
        }
        self.prefetch_ple_rows(&rows)
    }

    /// Prefetch rows for a whole known prompt/verify chunk without altering the passed PLE context.
    pub fn prefetch_ple_sequence(&self, prev: [i64; 2], tokens: &[u32]) -> usize {
        if self.ple.is_none() || tokens.is_empty() { return 0; }
        let mut p = prev;
        let mut rows = Vec::new();
        for &t in tokens { rows.extend(self.ple_rows_inner(&mut p, t, false)); }
        self.prefetch_ple_rows(&rows)
    }

    /// Shared PLE hashing/masking via `deepseek::engram`: raw ids by default, compressed ids when metadata declares
    /// a map. Advances `prev` exactly like the historical `ple_rows`; `observe` records diagnostics only when on.
    fn ple_rows_inner(&self, prev: &mut [i64; 2], token: u32, observe: bool) -> Vec<u64> {
        let Some(p) = &self.ple else { return Vec::new() };
        use crate::deepseek::engram::{EngramMaskPolicy, EngramTokenClass, EngramTokenInput, mask_and_hash_rows};
        let raw_eos = p.eos;
        let class_of = |raw: i64| if raw == raw_eos { EngramTokenClass::Eos } else { EngramTokenClass::Normal };
        let current = match p.token_ids.value(token) {
            Some(v) => EngramTokenInput::mapped_class(v, class_of(token as i64)),
            None => EngramTokenInput::unmapped_class(class_of(token as i64)),
        };
        let mut history = Vec::with_capacity(PLE_NGRAM - 1);
        for s in 1..PLE_NGRAM {
            let t = prev[s - 1];
            if t < 0 {
                history.push(None);
            } else {
                let raw = t as u32;
                let input = match p.token_ids.value(raw) {
                    Some(v) => EngramTokenInput::mapped_class(v, class_of(t)),
                    None => EngramTokenInput::unmapped_class(class_of(t)),
                };
                history.push(Some(input));
            }
        }
        prev[1] = prev[0];
        prev[0] = token as i64;
        let policy = EngramMaskPolicy::qwen4exp(p.eos_hash);
        let masked = mask_and_hash_rows(&policy, current, &history, PLE_NGRAM, &p.mult, &p.off, &p.vocab, p.heads_per_ngram)
            .expect("validated Qwen4Exp PLE Engram layout");
        if observe && self.engram_diag_on.load(Ordering::Relaxed) {
            let key = crate::deepseek::engram::suffix_key_digest(&masked.masked.values);
            let mut guard = self.engram_diag.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(d) = guard.as_mut() { d.record_hash_rows(0, key, &masked.rows); }
        }
        masked.rows
    }

    /// The PLE table rows of `token`: its 2- and 3-grams hashed (XOR of token x multiplier, mod each head's vocab,
    /// plus the head's offset), 8 heads per order. EOS or the sequence start cut the context: that position and
    /// every older one read as EOS. Advances `prev` (the last two tokens, -1 before the start).
    /// Uses the shared `deepseek::engram` mask/hash helper with checkpoint tokenizer compression when declared.
    /// ponytail: image tokens are not mapped to `ple.image_token_id` (text only); the Qwen4Exp mask policy preserves
    /// the historical Keep behavior for image/non-ngram tokens.
    pub fn ple_rows(&self, prev: &mut [i64; 2], token: u32) -> Vec<u64> {
        self.ple_rows_inner(prev, token, true)
    }

    /// The PLE input of `token`: its 16 table rows, head after head (empty for models without PLE).
    pub fn ple_embed(&self, prev: &mut [i64; 2], token: u32) -> Vec<f32> {
        let rows = self.ple_rows(prev, token);
        if rows.is_empty() { return Vec::new() }
        let mut emb = vec![0f32; self.cfg.n_embd];
        self.ple_read(&rows, &mut emb);
        emb
    }

    /// Hash in sequence order, then prefetch known chunk rows (hint), then read independent n-gram rows
    /// concurrently. Even a short verification block can touch dozens of unrelated pages in the mapped table.
    pub(crate) fn ple_batch(&self, prev: &mut [i64; 2], tokens: &[u32]) -> Vec<f32> {
        use rayon::prelude::*;
        if let [t] = tokens { return self.ple_embed(prev, *t); }
        let rows: Vec<u64> = tokens.iter().flat_map(|&t| self.ple_rows(prev, t)).collect();
        let d = self.cfg.n_embd_ple;
        let mut pe = vec![0f32; rows.len() * d];
        let table = self.w.get("per_layer_token_embd.weight").unwrap();
        let klsb = self.klsb_slice(&table);
        if self.ple_prefetch.load(Ordering::Relaxed) {
            self.prefetch_ple_rows_with(&table, klsb.as_ref(), &rows);
        }
        let group = if tokens.len() <= 8 { 4 } else { self.cfg.n_embd / d };
        pe.par_chunks_mut(group * d).zip(rows.par_chunks(group)).for_each(|(o, rs)| self.ple_read_inner(&table, klsb.as_ref(), rs, o, false));
        pe
    }

    pub fn ple_read(&self, rows: &[u64], out: &mut [f32]) {
        let table = self.w.get("per_layer_token_embd.weight").unwrap();
        let klsb = self.klsb_slice(&table);
        self.ple_read_inner(&table, klsb.as_ref(), rows, out, true);
    }

    /// Execute the PLE gather path when all rows are resident in the bounded pinned/UVA cache: returns a compact
    /// byte-offset plan for `PleOffload::gather_pinned_to_slot` without materializing host values. Otherwise falls
    /// back to the exact existing host `ple_batch` path (preserving diagnostics, prefetch knobs and bit parity).
    pub fn ple_batch_gather(&self, prev: &mut [i64; 2], tokens: &[u32]) -> (Option<PlePinnedGather>, Vec<f32>) {
        if self.ple.is_none() || tokens.is_empty() || !self.ple_pin_ready.load(Ordering::Relaxed) {
            return (None, self.ple_batch(prev, tokens));
        }
        let row_bytes = self.cfg.n_embd_ple.saturating_mul(4);
        if row_bytes == 0 { return (None, self.ple_batch(prev, tokens)); }
        let mut p = *prev;
        let rows: Vec<u64> = tokens.iter().flat_map(|&t| self.ple_rows(&mut p, t)).collect();
        if rows.is_empty() {
            *prev = p;
            return (None, Vec::new());
        }
        let table = match self.w.get("per_layer_token_embd.weight") {
            Ok(t) => t,
            Err(_) => return (None, self.ple_batch(prev, tokens)),
        };
        let key = table.data.as_ptr() as usize;
        let all_cached = {
            let pin = self.ple_pin.lock().unwrap_or_else(|e| e.into_inner());
            pin.all_cached(key, &rows)
        };
        if !all_cached {
            // Load any missing rows through the existing exact path into the bounded caches, then retry the plan.
            let unique = {
                let mut seen = std::collections::HashSet::new();
                let mut count = 0usize;
                for &r in &rows { if seen.insert(r) { count += 1; } }
                count
            };
            let cap = self.ple_pin.lock().unwrap_or_else(|e| e.into_inner()).capacity_rows();
            if unique <= cap {
                let klsb = self.klsb_slice(&table);
                let _ = self.prefetch_ple_rows_with(&table, klsb.as_ref(), &rows);
            }
        }
        let plan = {
            let mut pin = self.ple_pin.lock().unwrap_or_else(|e| e.into_inner());
            pin.gather_offsets(key, &rows)
        };
        if let Some((slab_addr, offsets)) = plan {
            *prev = p;
            return (Some(PlePinnedGather { slab_addr, offsets, row_bytes, rows }), Vec::new());
        }
        (None, self.ple_batch(prev, tokens))
    }

    /// Exact host values for specific PLE table rows (fallback when a pinned gather plan could not be queued by the
    /// backend). Reads through the same exact row cache/load path as `ple_batch`.
    pub fn ple_values_for_rows(&self, rows: &[u64]) -> Vec<f32> {
        use rayon::prelude::*;
        let d = self.cfg.n_embd_ple;
        if rows.is_empty() || d == 0 { return Vec::new(); }
        let table = match self.w.get("per_layer_token_embd.weight") {
            Ok(t) => t,
            Err(_) => return Vec::new(),
        };
        let klsb = self.klsb_slice(&table);
        let mut pe = vec![0f32; rows.len() * d];
        let group = 4usize.min(rows.len()).max(1);
        pe.par_chunks_mut(group * d).zip(rows.par_chunks(group))
            .for_each(|(o, rs)| self.ple_read_inner(&table, klsb.as_ref(), rs, o, false));
        pe
    }

    /// Load one PLE table row exactly: KLSB reconstructs exact BF16-widened values then applies `table.scale`;
    /// otherwise `DirectRows::read` + `Tensor::row_of` (falling back to the mapped tensor). Shared by cold cache
    /// reads and row prefetch so cached values are bit-identical to the synchronous path.
    fn ple_load_row(
        table: &Tensor,
        klsb: Option<&crate::klsb::KlsbSlice>,
        direct: Option<&crate::weights::DirectRows>,
        r: u64,
        d: usize,
        buf: &mut Vec<u8>,
    ) -> Vec<f32> {
        if let Some(ks) = klsb {
            let mut v = vec![0f32; d];
            ks.reconstruct_row_f32(r as usize, d, &mut v);
            if table.scale != 1.0 { for x in &mut v { *x *= table.scale; } }
            return v;
        }
        let mut v = vec![0f32; d];
        match direct.map(|f| f.read(r as usize, buf)) {
            Some(Ok(b)) => table.row_of(b, &mut v),
            Some(Err(err)) => {
                crate::say!("PLE row {r}: {err}; read through the map");
                table.row(r as usize, &mut v);
            }
            None => table.row(r as usize, &mut v),
        }
        v
    }

    /// Batch-read/dequantize table rows through `DirectRows::read_rows_with_scratch` (page-aligned `preadv` windows
    /// coalesced across adjacent rows on Unix, positioned `seek_read` on Windows). Returns None on any read error so
    /// callers preserve the legacy per-row log-and-map fallback.
    fn ple_load_rows_direct_batch(table: &Tensor, direct: &crate::weights::DirectRows, rows: &[u64], d: usize) -> Option<Vec<Vec<f32>>> {
        let rb = table.row_bytes();
        let idx: Vec<usize> = rows.iter().map(|&r| r as usize).collect();
        let mut raw = vec![0u8; idx.len().checked_mul(rb)?];
        let mut scratch = Vec::new();
        direct.read_rows_with_scratch(&idx, &mut raw, &mut scratch).ok()?;
        let mut out = Vec::with_capacity(idx.len());
        for chunk in raw.chunks_exact(rb) {
            let mut v = vec![0f32; d];
            table.row_of(chunk, &mut v);
            out.push(v);
        }
        Some(out)
    }

    /// Load unique table rows exactly, preferring the KLSB parallel path or the DirectRows batch `preadv` API and
    /// falling back to single-row reads when the batch source is unavailable or errors.
    fn ple_load_unique_rows(
        table: &Tensor,
        klsb: Option<&crate::klsb::KlsbSlice>,
        direct: Option<&crate::weights::DirectRows>,
        unique: &[u64],
        d: usize,
        allow_parallel: bool,
    ) -> Vec<(u64, Vec<f32>)> {
        if let Some(ks) = klsb {
            if allow_parallel && unique.len() >= 32 && rayon::current_num_threads() > 1 {
                use rayon::prelude::*;
                return unique.par_iter().map(|&r| (r, Self::ple_load_row(table, klsb, direct, r, d, &mut Vec::new()))).collect();
            }
            let mut out = Vec::with_capacity(unique.len());
            for &r in unique {
                let mut v = vec![0f32; d];
                ks.reconstruct_row_f32(r as usize, d, &mut v);
                if table.scale != 1.0 { for x in &mut v { *x *= table.scale; } }
                out.push((r, v));
            }
            return out;
        }
        if let Some(dr) = direct {
            if let Some(vals) = Self::ple_load_rows_direct_batch(table, dr, unique, d) {
                return unique.iter().copied().zip(vals).collect();
            }
        }
        let mut buf = Vec::new();
        unique.iter().map(|&r| (r, Self::ple_load_row(table, klsb, direct, r, d, &mut buf))).collect()
    }

    /// Legacy synchronous path used when the host row cache is disabled (`budget == 0`).
    fn ple_read_inner_uncached(&self, table: &Tensor, klsb: Option<&crate::klsb::KlsbSlice>, rows: &[u64], out: &mut [f32], allow_parallel: bool) {
        use rayon::prelude::*;
        let d = self.cfg.n_embd_ple;
        if let Some(ks) = klsb {
            let scale = table.scale;
            let prof = klsb_prof::enabled();
            let t0 = prof.then(std::time::Instant::now);
            if allow_parallel && rows.len() >= 32 && rayon::current_num_threads() > 1 {
                out.par_chunks_exact_mut(d).zip(rows.par_iter()).for_each(|(e, &r)| {
                    ks.reconstruct_row_f32(r as usize, d, e);
                    if scale != 1.0 { for v in e.iter_mut() { *v *= scale; } }
                });
            } else {
                for (&r, e) in rows.iter().zip(out.chunks_exact_mut(d)) {
                    ks.reconstruct_row_f32(r as usize, d, e);
                    if scale != 1.0 { for v in e.iter_mut() { *v *= scale; } }
                }
            }
            if let Some(t0) = t0 { klsb_prof::record_threads(); klsb_prof::add_reconstruct(rows.len(), rows.len() * d, t0.elapsed()); }
            return;
        }
        let direct = self.ple.as_ref().and_then(|p| p.direct.as_ref());
        if let Some(dr) = direct {
            if let Some(vals) = Self::ple_load_rows_direct_batch(table, dr, rows, d) {
                for (e, v) in out.chunks_exact_mut(d).zip(&vals) { e.copy_from_slice(v); }
                return;
            }
        }
        let mut buf = Vec::new();
        for (&r, e) in rows.iter().zip(out.chunks_exact_mut(d)) {
            let v = Self::ple_load_row(table, None, direct, r, d, &mut buf);
            e.copy_from_slice(&v);
        }
    }

    /// Exact row read with the pinned/UVA tier in front of the ordinary host row cache: pinned hits avoid both the
    /// host cache touch and any KLSB record decode; cold rows load once through the exact KLSB/DirectRows path and
    /// are inserted into both tiers. Outputs are copied as f32 bits, so this is bit-identical to the legacy path.
    fn ple_read_inner_pinned(&self, table: &Tensor, klsb: Option<&crate::klsb::KlsbSlice>, rows: &[u64], out: &mut [f32], allow_parallel: bool) {
        let d = self.cfg.n_embd_ple;
        if rows.is_empty() { return; }
        let table_key = table.data.as_ptr() as usize;
        let host_budget = self.ple_cache_budget.load(Ordering::Relaxed);
        let mut remaining: Vec<usize> = (0..rows.len()).collect();
        let mut hit_rows = 0usize;
        {
            let mut pin = self.ple_pin.lock().unwrap_or_else(|e| e.into_inner());
            let mut next = Vec::with_capacity(remaining.len());
            for i in remaining {
                let r = rows[i];
                let dst = &mut out[i * d..(i + 1) * d];
                if pin.get(table_key, r, dst) { hit_rows += 1; } else { next.push(i); }
            }
            remaining = next;
        }
        if host_budget > 0 && !remaining.is_empty() {
            let mut cache = self.ple_cache.lock().unwrap_or_else(|e| e.into_inner());
            let mut next = Vec::with_capacity(remaining.len());
            for i in remaining {
                let r = rows[i];
                let dst = &mut out[i * d..(i + 1) * d];
                if cache.get(table_key, r, dst) { hit_rows += 1; } else { next.push(i); }
            }
            remaining = next;
        }
        let miss_rows = remaining.len();
        if self.engram_diag_on.load(Ordering::Relaxed) {
            self.record_ple_route(hit_rows, miss_rows, rows.len());
        }
        if remaining.is_empty() { return; }
        let mut misses: HashMap<u64, Vec<usize>> = HashMap::new();
        for i in remaining { misses.entry(rows[i]).or_default().push(i); }
        let mut unique: Vec<u64> = misses.keys().copied().collect();
        unique.sort_unstable();
        let direct = self.ple.as_ref().and_then(|p| p.direct.as_ref());
        let prof = klsb_prof::enabled();
        let t0 = (prof && klsb.is_some()).then(std::time::Instant::now);
        let values = Self::ple_load_unique_rows(table, klsb, direct, &unique, d, allow_parallel);
        if let Some(t0) = t0 { klsb_prof::record_threads(); klsb_prof::add_reconstruct(unique.len(), unique.len() * d, t0.elapsed()); }
        for (r, vals) in &values {
            if let Some(ps) = misses.get(r) {
                for &i in ps { out[i * d..(i + 1) * d].copy_from_slice(vals); }
            }
        }
        if host_budget > 0 {
            let mut cache = self.ple_cache.lock().unwrap_or_else(|e| e.into_inner());
            for (r, vals) in &values { cache.insert(table_key, *r, vals); }
        }
        {
            let mut pin = self.ple_pin.lock().unwrap_or_else(|e| e.into_inner());
            for (r, vals) in &values { let _ = pin.insert(table_key, *r, vals); }
        }
    }

    fn ple_read_inner(&self, table: &Tensor, klsb: Option<&crate::klsb::KlsbSlice>, rows: &[u64], out: &mut [f32], allow_parallel: bool) {
        let d = self.cfg.n_embd_ple;
        debug_assert_eq!(out.len(), rows.len() * d, "ple_read: {} rows into {} values", rows.len(), out.len());
        if rows.is_empty() { return; }
        if self.ple_pin_ready.load(Ordering::Relaxed) {
            self.ple_read_inner_pinned(table, klsb, rows, out, allow_parallel);
            return;
        }
        let budget = self.ple_cache_budget.load(Ordering::Relaxed);
        if budget == 0 {
            self.ple_read_inner_uncached(table, klsb, rows, out, allow_parallel);
            if self.engram_diag_on.load(Ordering::Relaxed) { self.record_ple_route(0, rows.len(), rows.len()); }
            return;
        }
        let table_key = table.data.as_ptr() as usize;
        let direct = self.ple.as_ref().and_then(|p| p.direct.as_ref());
        let mut misses: HashMap<u64, Vec<usize>> = HashMap::new();
        let (mut hit_rows, mut miss_rows) = (0usize, 0usize);
        {
            let mut cache = self.ple_cache.lock().unwrap_or_else(|e| e.into_inner());
            for (i, &r) in rows.iter().enumerate() {
                let dst = &mut out[i * d..(i + 1) * d];
                if cache.get(table_key, r, dst) {
                    hit_rows += 1;
                } else {
                    miss_rows += 1;
                    misses.entry(r).or_default().push(i);
                }
            }
        }
        if self.engram_diag_on.load(Ordering::Relaxed) {
            self.record_ple_route(hit_rows, miss_rows, rows.len());
        }
        if misses.is_empty() { return; }
        let mut unique: Vec<u64> = misses.keys().copied().collect();
        unique.sort_unstable();
        let prof = klsb_prof::enabled();
        let t0 = (prof && klsb.is_some()).then(std::time::Instant::now);
        let values = Self::ple_load_unique_rows(table, klsb, direct, &unique, d, allow_parallel);
        if let Some(t0) = t0 { klsb_prof::record_threads(); klsb_prof::add_reconstruct(unique.len(), unique.len() * d, t0.elapsed()); }
        for (r, vals) in &values {
            if let Some(ps) = misses.get(r) {
                for &i in ps { out[i * d..(i + 1) * d].copy_from_slice(vals); }
            }
        }
        let mut cache = self.ple_cache.lock().unwrap_or_else(|e| e.into_inner());
        for (r, vals) in &values { cache.insert(table_key, *r, vals); }
    }

    fn prefetch_ple_rows_with(&self, table: &Tensor, klsb: Option<&crate::klsb::KlsbSlice>, rows: &[u64]) -> usize {
        let budget = self.ple_cache_budget.load(Ordering::Relaxed);
        let pin_on = self.ple_pin_ready.load(Ordering::Relaxed);
        let d = self.cfg.n_embd_ple;
        if rows.is_empty() || d == 0 || (budget == 0 && !pin_on) { return 0; }
        let table_key = table.data.as_ptr() as usize;
        let row_bytes = d.saturating_mul(4);
        let host_max = if budget > 0 { (budget / row_bytes.max(1)).max(1) } else { 0 };
        let pin_max = if pin_on { self.ple_pin.lock().unwrap_or_else(|e| e.into_inner()).capacity_rows() } else { 0 };
        let max_rows = if budget > 0 { host_max } else { pin_max };
        if max_rows == 0 { return 0; }
        let mut seen = std::collections::HashSet::new();
        let mut unique = Vec::with_capacity(rows.len());
        for &r in rows { if seen.insert(r) { unique.push(r); } }
        let mut pin_has = std::collections::HashSet::new();
        if pin_on {
            let pin = self.ple_pin.lock().unwrap_or_else(|e| e.into_inner());
            for &r in &unique { if pin.is_cached(table_key, r) { pin_has.insert(r); } }
        }
        let mut todo = Vec::new();
        if budget > 0 {
            let mut cache = self.ple_cache.lock().unwrap_or_else(|e| e.into_inner());
            cache.stats.prefetch_calls += 1;
            let mut hits = 0u64;
            for &r in &unique {
                if cache.is_cached(table_key, r) {
                    hits += 1;
                } else if !pin_has.contains(&r) {
                    todo.push(r);
                }
            }
            cache.stats.prefetch_hits += hits;
        } else {
            for &r in &unique { if !pin_has.contains(&r) { todo.push(r); } }
        }
        if todo.len() > max_rows { return 0; }
        let direct = self.ple.as_ref().and_then(|p| p.direct.as_ref());
        let values = if todo.is_empty() { Vec::new() } else { Self::ple_load_unique_rows(table, klsb, direct, &todo, d, false) };
        let values_map: HashMap<u64, Vec<f32>> = values.iter().map(|(r, v)| (*r, v.clone())).collect();
        let mut inserted = 0usize;
        if budget > 0 && !values.is_empty() {
            let mut cache = self.ple_cache.lock().unwrap_or_else(|e| e.into_inner());
            let ev_before = cache.stats.evictions;
            for (r, vals) in &values {
                cache.stats.prefetch_rows += 1;
                if cache.insert(table_key, *r, vals) {
                    cache.stats.prefetch_inserted += 1;
                    inserted += 1;
                }
            }
            cache.stats.prefetch_evictions += cache.stats.evictions.saturating_sub(ev_before);
        }
        if pin_on && !unique.is_empty() {
            let missing: Vec<u64> = unique.iter().copied().filter(|r| !pin_has.contains(r)).collect();
            if !missing.is_empty() {
                let mut to_insert: Vec<(u64, Vec<f32>)> = Vec::with_capacity(missing.len());
                let mut host_rows: Vec<(u64, Vec<f32>)> = Vec::new();
                {
                    let cache = self.ple_cache.lock().unwrap_or_else(|e| e.into_inner());
                    for &r in &missing {
                        if let Some(v) = values_map.get(&r) { to_insert.push((r, v.clone())); }
                        else if let Some(v) = cache.peek(table_key, r) { host_rows.push((r, v.to_vec())); }
                    }
                }
                to_insert.extend(host_rows);
                let mut pin = self.ple_pin.lock().unwrap_or_else(|e| e.into_inner());
                for (r, vals) in &to_insert {
                    if pin.insert(table_key, *r, vals) {
                        pin.stats.prefetch_inserted += 1;
                        if budget == 0 { inserted += 1; }
                    }
                }
            }
        }
        inserted
    }

    fn record_ple_route(&self, hit_rows: usize, miss_rows: usize, row_count: usize) {
        use crate::deepseek::engram::{EngramRouteMeta, RouteMask};
        let mask = RouteMask::from_flags(hit_rows > 0, miss_rows > 0);
        if mask.is_empty() { return; }
        let mut guard = self.engram_diag.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(d) = guard.as_mut() {
            let position = d.route_masks.total() as usize;
            d.record_route(EngramRouteMeta { layer_id: 0, layer_slot: 0, position, mask, alpha: None, row_count, emitted: true });
        }
    }

    /// The PLE block (`build_ple`) on the stack `r`: a per-stream gate from key·query scales the value, and the
    /// normalized gated rows feed a causal conv dilated by the n-gram size. r += gated + silu(conv).
    fn ple(&self, il: usize, r: &mut [f32], emb: &[f32], hist: &mut [f32]) {
        let q = OnceCell::new();
        let key = self.mv_cached(&self.t(il, "ple_key.weight"), emb, &q);
        let value = self.mv_cached(&self.t(il, "ple_value.weight"), emb, &q);
        self.ple_mix(il, r, &key, &value, hist);
    }

    /// `ple` after its two projections of the embedding: `key_raw` = ple_key · emb, `value` = ple_value · emb.
    fn ple_mix(&self, il: usize, r: &mut [f32], key_raw: &[f32], value: &[f32], hist: &mut [f32]) {
        let d = hist.len() / PLE_HIST;
        let norm = {
            let taps = [&hist[..d], &hist[PLE_NGRAM * d..(PLE_NGRAM + 1) * d], &hist[2 * PLE_NGRAM * d..(2 * PLE_NGRAM + 1) * d]];
            self.ple_mix_taps(il, r, key_raw, value, taps)
        };
        hist.copy_within(d.., 0);
        hist[(PLE_HIST - 1) * d..].copy_from_slice(&norm);
    }

    fn ple_mix_taps(&self, il: usize, r: &mut [f32], key_raw: &[f32], value: &[f32], taps: [&[f32]; PLE_KERNEL - 1]) -> Vec<f32> {
        let (n, d) = (self.cfg.n_embd, r.len());
        let mut key = vec![0f32; d];
        self.gnorm(key_raw, &self.f(il, "ple_norm_key.weight"), &mut key);
        let mut query = vec![0f32; d];
        self.gnorm(r, &self.f(il, "ple_norm_query.weight"), &mut query);
        let mut gated = vec![0f32; d];
        let diag_on = self.engram_diag_on.load(Ordering::Relaxed);
        let mut diag_guard = diag_on.then(|| self.engram_diag.lock().unwrap_or_else(|e| e.into_inner()));
        for (c, gc) in gated.chunks_exact_mut(n).enumerate() {
            let s = key[c * n..(c + 1) * n].iter().zip(&query[c * n..(c + 1) * n]).map(|(a, b)| a * b).sum::<f32>() / (n as f32).sqrt();
            let sign = if s > 0.0 { 1.0 } else if s < 0.0 { -1.0 } else { 0.0 };
            let gate = ops::sigmoid(sign * s.abs().max(1e-6).sqrt());
            if let Some(d) = diag_guard.as_deref_mut().and_then(|g| g.as_mut()) {
                let mask = d.last_route.as_ref().map(|m| m.mask).unwrap_or(crate::deepseek::engram::RouteMask::COLD);
                d.record_alpha(Some(il), mask, gate, None);
            }
            for (o, v) in gc.iter_mut().zip(value) { *o = v * gate; }
        }
        drop(diag_guard);
        let mut norm = vec![0f32; d];
        self.gnorm(&gated, &self.f(il, "ple_norm_conv.weight"), &mut norm);
        let kw = self.f(il, "ple_conv1d.weight"); // [channel][tap]
        r.par_chunks_mut(1024).enumerate().for_each(|(c, dst)| {
            let base = c * 1024;
            for (off, ro) in dst.iter_mut().enumerate() {
                let i = base + off;
                let mut acc = kw[i * PLE_KERNEL + PLE_KERNEL - 1] * norm[i];
                for k in 0..PLE_KERNEL - 1 { acc += kw[i * PLE_KERNEL + k] * taps[k][i]; }
                *ro += gated[i] + ops::silu(acc);
            }
        });
        norm
    }

    /// One decoder block (mixer and FFN, each with residual) on x at position `pos`.
    fn block(&self, il: usize, x: &mut [f32], ls: &mut LayerState, pos: usize, rope_pos: [i32; 4]) {
        let c = &self.cfg;
        let mut h = vec![0f32; c.n_embd];
        ops::rms_norm(x, &self.f(il, "attn_norm.weight"), c.eps, &mut h);
        let mix = match ls {
            LayerState::Recurrent { conv, s } => self.deltanet(il, &h, conv, s),
            LayerState::Attn { k, v, ik } => self.attention(il, &h, k, v, ik, pos, rope_pos),
        };
        for (a, b) in x.iter_mut().zip(&mix) { *a += b; }
        ops::rms_norm(x, &self.f(il, "post_attention_norm.weight"), c.eps, &mut h);
        let ffn = if c.is_moe_layer(il) { self.moe(il, &h) } else { self.dense_ffn(il, &h) };
        for (a, b) in x.iter_mut().zip(&ffn) { *a += b; }
    }

    /// Logits of the output head on rms_norm(x) with weights `norm`.
    fn head(&self, x: &[f32], norm: &[f32]) -> Vec<f32> {
        let mut h = vec![0f32; self.cfg.n_embd];
        ops::rms_norm(x, norm, self.cfg.eps, &mut h);
        let head = self.w.get("output.weight").or_else(|_| self.w.get("token_embd.weight")).unwrap();
        // A dense rotated file's head is rotated, for the trunk and the MTP draft alike.
        let h = match self.cfg.hadamard.as_ref().filter(|r| r.dense) { Some(r) => r.rotated(&h), None => h };
        self.mv(&head, &h)
    }

    /// The rotation (`config::Hadamard`) the matrices of block `il` read: none in the MTP draft block of a dense file,
    /// which is stored plain (see the check in `Hadamard::from_gguf`).
    fn rot(&self, il: usize) -> Option<&crate::config::Hadamard> {
        self.cfg.hadamard.as_ref().filter(|r| !r.dense || il < self.cfg.n_layer)
    }

    /// The input of a matrix of block `il` of a rotated dense file (`config::Hadamard::dense`) as that matrix reads it.
    fn dense_rot<'x>(&self, il: usize, x: &'x [f32]) -> std::borrow::Cow<'x, [f32]> {
        match self.rot(il).filter(|r| r.dense) { Some(r) => r.rotated(x).into(), None => x.into() }
    }

    /// MTP draft (`nextn` block, stored as layer n_layer): logits for the token after `token`, from `hid`, the main
    /// model's last hidden state at the position that predicted `token`. Input is eh_proj [enorm(embed), hnorm(hid)].
    pub fn mtp_step(&self, ms: &mut Mtp, hid: &[f32], token: u32) -> (Vec<f32>, Vec<f32>) {
        let (c, il) = (&self.cfg, self.cfg.n_layer);
        let n = c.n_embd;
        if c.hc_n > 0 { return self.mtp_step_hc(ms, hid, token); }
        let mut eh = vec![0f32; 2 * n];
        ops::rms_norm(&self.embed(token), &self.f(il, "nextn.enorm.weight"), c.eps, &mut eh[..n]);
        ops::rms_norm(hid, &self.f(il, "nextn.hnorm.weight"), c.eps, &mut eh[n..]);
        let mut x = self.mv(&self.t(il, "nextn.eh_proj.weight"), &eh);
        let rope_pos = [ms.pos as i32; 4];
        self.block(il, &mut x, &mut ms.kv, ms.pos, rope_pos);
        ms.pos += 1;
        (self.head(&x, &self.f(il, "nextn.shared_head_norm.weight")), x)
    }

    fn project_streams(&self, proj: &Tensor, e: &[f32], hn: &[f32]) -> Vec<f32> {
        let n = e.len();
        assert_eq!(proj.cols, 2 * n);
        if let Some(ks) = self.klsb_slice(proj) {
            if hn.is_empty() { return Vec::new(); }
            let ns = hn.len() / n;
            let mut tails = vec![0f32; ns * proj.cols];
            for (i, h) in hn.chunks_exact(n).enumerate() {
                let t = &mut tails[i * proj.cols..(i + 1) * proj.cols];
                t[..n].copy_from_slice(e);
                t[n..].copy_from_slice(h);
            }
            let mut out = vec![0f32; ns * proj.rows];
            let prof = klsb_prof::enabled();
            let t0 = prof.then(std::time::Instant::now);
            klsb_matmul_flat(&ks, proj.rows, proj.cols, &tails, ns, proj.scale, &mut out);
            if let Some(t0) = t0 { klsb_prof::record_threads(); klsb_prof::add_dense_mm(proj.rows, proj.cols, ns, t0.elapsed()); }
            return out;
        }
        let mut out = vec![0.0; hn.len() / n * proj.rows];
        let kernel = self.integer_kernel(proj);
        // Only whole Q8_K blocks are independent of the following stream's values.
        let shared = if kernel.is_some() { n / 256 * 256 } else { 0 };
        let mut blocks = cpu_moe::quantize_q8k(&e[..shared]);
        let mut tail = vec![0.0; proj.cols - shared];
        tail[..n - shared].copy_from_slice(&e[shared..]);
        for (h, y) in hn.chunks_exact(n).zip(out.chunks_exact_mut(proj.rows)) {
            tail[n - shared..].copy_from_slice(h);
            if let Some(dot) = kernel {
                blocks.truncate(shared / 256);
                blocks.extend(cpu_moe::quantize_q8k(&tail));
                cpu_moe::matvec_q8k(proj, &blocks, y, dot);
                // mv() parity (Pass 63 triage): the LoRA delta on the full [e, h] input.
                let mut full = vec![0f32; proj.cols];
                full[..n].copy_from_slice(e);
                full[n..].copy_from_slice(h);
                self.lora_add(proj, &full, y);
            } else {
                // mv() parity (Pass 63 triage): the canonical decode-tree dispatch.
                // The old t.matmul/t.matvec branches accumulated in a different order
                // (1 ulp vs mv on F32/F16; `cpu_projection_modes` caught it).
                let r = self.mv(proj, &tail);
                y.copy_from_slice(&r);
            }
        }
        out
    }

    /// qwen4exp draft step (llama.cpp `graph_mtp`): `hid` is the hc_n x n_embd stack. Every stream is projected
    /// on its own from [enorm(embed), hnorm(stream)], then the nextn block runs as a hyper-connection layer with
    /// plain attention (no PLE, no QSA). Returns the logits and the new stack, which is `hid` of the next draft.
    fn mtp_step_hc(&self, ms: &mut Mtp, hid: &[f32], token: u32) -> (Vec<f32>, Vec<f32>) {
        let (c, il) = (&self.cfg, self.cfg.n_layer);
        let n = c.n_embd;
        let mut e = vec![0f32; n];
        ops::rms_norm(&self.embed(token), &self.f(il, "nextn.enorm.weight"), c.eps, &mut e);
        let mut hn = vec![0f32; hid.len()];
        self.gnorm(hid, &self.f(il, "nextn.hnorm.weight"), &mut hn);
        let proj = self.t(il, "nextn.eh_proj.weight");
        let mut r = self.project_streams(&proj, &e, &hn);
        let (h, inj) = self.hc_read(&r, &format!("blk.{il}.hc_attn_"));
        let LayerState::Attn { k, v, ik } = &mut ms.kv else { unreachable!("the nextn block is an attention layer") };
        Self::hc_write(&mut r, &self.attention(il, &h, k, v, ik, ms.pos, [ms.pos as i32; 4]), &inj);
        let (h, inj) = self.hc_read(&r, &format!("blk.{il}.hc_ffn_"));
        Self::hc_write(&mut r, &self.moe(il, &h), &inj);
        ms.pos += 1;
        let (h, _) = self.hc_read(&r, &format!("blk.{il}.nextn.hc_head_"));
        (self.mv(&self.w.get("output.weight").unwrap(), &h), r)
    }

    fn deltanet(&self, il: usize, h: &[f32], conv: &mut [f32], s: &mut [f32]) -> Vec<f32> {
        let hr = self.dense_rot(il, h);
        let (qr, qh) = (OnceCell::new(), OnceCell::new());
        let qkv = self.mv_cached(&self.t(il, "attn_qkv.weight"), &hr, &qr);
        let z = self.mv_cached(&self.t(il, "attn_gate.weight"), &hr, &qr);
        let beta = self.mv_cached(&self.t(il, "ssm_beta.weight"), h, &qh);
        let alpha = self.mv_cached(&self.t(il, "ssm_alpha.weight"), h, &qh);
        let out = self.deltanet_mix(il, &qkv, &z, &beta, &alpha, conv, s);
        self.mv(&self.t(il, "ssm_out.weight"), &out)
    }

    /// The token's part of `deltanet` between its projections (`beta` and `alpha` raw) and `ssm_out`: the conv, the
    /// recurrence, the norm and the gate, advancing `conv` and `s`. Returns the input of `ssm_out`.
    fn deltanet_mix(&self, il: usize, qkv: &[f32], z: &[f32], beta: &[f32], alpha: &[f32], conv: &mut [f32], s: &mut [f32]) -> Vec<f32> {
        let c = &self.cfg;
        let (dk, nk, nv) = (c.ssm_d_state, c.ssm_n_group, c.ssm_dt_rank);
        let dv = c.ssm_dv();
        let channels = c.ssm_d_inner + 2 * nk * dk;
        let kw = c.ssm_conv;

        let beta: Vec<f32> = beta.iter().map(|&b| ops::sigmoid(b)).collect();
        let (dt_bias, a) = (self.f(il, "ssm_dt.bias"), self.f(il, "ssm_a"));
        let g: Vec<f32> = alpha.iter().enumerate()
            .map(|(i, &al)| ops::softplus(al + dt_bias[i]) * a[i]).collect();

        // Causal depthwise conv over [state..., current], then SiLU (independent per channel).
        let w = self.f(il, "ssm_conv1d.weight");
        let conv_ref: &[f32] = &*conv;
        let mut y = vec![0f32; channels];
        y.par_chunks_mut(1024).enumerate().for_each(|(c, dst)| {
            let base = c * 1024;
            for (off, yo) in dst.iter_mut().enumerate() {
                let ch = base + off;
                let mut acc = 0.0;
                for k in 0..kw - 1 { acc += conv_ref[k * channels + ch] * w[ch * kw + k]; }
                acc += qkv[ch] * w[ch * kw + kw - 1];
                *yo = ops::silu(acc);
            }
        });
        conv.copy_within(channels.., 0);
        conv[(kw - 2) * channels..].copy_from_slice(qkv);

        let (q, rest) = y.split_at_mut(nk * dk);
        let (k, v) = rest.split_at_mut(nk * dk);
        for hd in q.chunks_exact_mut(dk).chain(k.chunks_exact_mut(dk)) { ops::l2_norm(hd, c.eps); }

        let norm_w = self.f(il, "ssm_norm.weight");
        let scale = 1.0 / (dk as f32).sqrt();
        let mut out = vec![0f32; nv * dv];
        // qwen4exp gates with sigmoid(z), the others with silu(z)
        let gate = if c.arch == "qwen4exp" { ops::sigmoid } else { ops::silu };
        let (q, k, v) = (&*q, &*k, &*v);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        let tiled = self.fast_matvec && dk == 128 && dv == 128 && std::env::var_os("STRATA_SCALAR").is_none();
        // The heads are independent (each its own state rows and output), so they run in parallel with the same bits.
        out.par_chunks_mut(dv).zip(s.par_chunks_mut(dv * dk)).enumerate().for_each(|(vh, (oh, sm))| {
            let kh = if c.k_interleave { vh / (nv / nk) } else { vh % nk };
            let (qh, khv, vv) = (&q[kh * dk..(kh + 1) * dk], &k[kh * dk..(kh + 1) * dk], &v[vh * dv..(vh + 1) * dv]);
            // sm: row j (value dim) x col i (key dim)
            let decay = ops::exp_rn(g[vh]);
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            if tiled {
                let mut o = [0f32; 128];
                delta_avx2::update(sm, vv, khv, qh, decay, beta[vh], scale, &mut o);
                ops::norm_gate_norm(&o, &norm_w, c.eps, oh);
                for (x, zz) in oh.iter_mut().zip(&z[vh * dv..(vh + 1) * dv]) { *x *= gate(*zz); }
                return;
            }
            let mut o = vec![0f32; dv];
            delta_head_update(sm, vv, khv, qh, decay, beta[vh], scale, dk, dv, &mut o);
            ops::norm_gate_norm(&o, &norm_w, c.eps, oh);
            for (x, zz) in oh.iter_mut().zip(&z[vh * dv..(vh + 1) * dv]) { *x *= gate(*zz); }
        });
        if let Some(r) = self.rot(il).filter(|r| r.dense) { r.rotate_ssm_out(&mut out, nk, nv); }
        out
    }

    /// Batched `deltanet_mix` over a chunk of tokens with bit-identical state and outputs.
    /// Runs conv+SiLU across independent heads in parallel (updating `conv` once at the end),
    /// then advances each value head across all tokens in the chunk so its state stays hot in L2.
    fn deltanet_mix_batch(
        &self, il: usize, qkv: &[Vec<f32>], z: &[Vec<f32>], beta: &[Vec<f32>], alpha: &[Vec<f32>],
        conv: &mut [f32], s: &mut [f32],
    ) -> Vec<Vec<f32>> {
        let nt = qkv.len();
        let c = &self.cfg;
        let (dk, nk, nv) = (c.ssm_d_state, c.ssm_n_group, c.ssm_dt_rank);
        let dv = c.ssm_dv();
        let channels = c.ssm_d_inner + 2 * nk * dk;
        let kw = c.ssm_conv;
        let v_base = 2 * nk * dk;
        if nt <= 1 || kw < 2 || v_base + nv * dv != channels {
            return (0..nt).map(|t| self.deltanet_mix(il, &qkv[t], &z[t], &beta[t], &alpha[t], conv, s)).collect();
        }
        let hist = kw - 1;
        let (dt_bias, a) = (self.f(il, "ssm_dt.bias"), self.f(il, "ssm_a"));
        let betas: Vec<Vec<f32>> = beta.iter().map(|bt| bt.iter().map(|&b| ops::sigmoid(b)).collect()).collect();
        let decays: Vec<Vec<f32>> = alpha.iter().map(|at| {
            at.iter().enumerate().map(|(i, &al)| ops::exp_rn(ops::softplus(al + dt_bias[i]) * a[i])).collect()
        }).collect();

        let w = self.f(il, "ssm_conv1d.weight");
        let conv_ref: &[f32] = &*conv;
        let conv_head = |ch0: usize, dim: usize, l2: bool| -> Vec<f32> {
            let mut buf = vec![0f32; nt * dim];
            for t in 0..nt {
                let dst = &mut buf[t * dim..(t + 1) * dim];
                for d in 0..dim {
                    let ch = ch0 + d;
                    let wc = &w[ch * kw..(ch + 1) * kw];
                    let mut acc = 0.0f32;
                    for k in 0..hist {
                        let prev = if t + k < hist { conv_ref[(t + k) * channels + ch] } else { qkv[t + k - hist][ch] };
                        acc += prev * wc[k];
                    }
                    acc += qkv[t][ch] * wc[hist];
                    dst[d] = ops::silu(acc);
                }
                if l2 { ops::l2_norm(dst, c.eps); }
            }
            buf
        };

        let qk_heads: Vec<Vec<f32>> = (0..2 * nk).into_par_iter().map(|idx| conv_head(idx * dk, dk, true)).collect();
        let (q_heads, k_heads) = qk_heads.split_at(nk);

        let norm_w = self.f(il, "ssm_norm.weight");
        let scale = 1.0 / (dk as f32).sqrt();
        let gate = if c.arch == "qwen4exp" { ops::sigmoid } else { ops::silu };
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        let tiled = self.fast_matvec && dk == 128 && dv == 128 && std::env::var_os("STRATA_SCALAR").is_none();

        let head_outs: Vec<Vec<f32>> = s.par_chunks_mut(dv * dk).enumerate().map(|(vh, sm)| {
            let v_buf = conv_head(v_base + vh * dv, dv, false);
            let kh = if c.k_interleave { vh / (nv / nk) } else { vh % nk };
            let (qh_all, kh_all) = (&q_heads[kh], &k_heads[kh]);
            let mut hout = vec![0f32; nt * dv];
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            let mut o_vec = if tiled { Vec::new() } else { vec![0f32; dv] };
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
            let mut o_vec = vec![0f32; dv];
            for t in 0..nt {
                let qh = &qh_all[t * dk..(t + 1) * dk];
                let khv = &kh_all[t * dk..(t + 1) * dk];
                let vv = &v_buf[t * dv..(t + 1) * dv];
                let oh = &mut hout[t * dv..(t + 1) * dv];
                let decay = decays[t][vh];
                let bt = betas[t][vh];
                #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                if tiled {
                    let mut o = [0f32; 128];
                    delta_avx2::update(sm, vv, khv, qh, decay, bt, scale, &mut o);
                    ops::norm_gate_norm(&o, &norm_w, c.eps, oh);
                    for (x, zz) in oh.iter_mut().zip(&z[t][vh * dv..(vh + 1) * dv]) { *x *= gate(*zz); }
                    continue;
                }
                delta_head_update(sm, vv, khv, qh, decay, bt, scale, dk, dv, &mut o_vec);
                ops::norm_gate_norm(&o_vec, &norm_w, c.eps, oh);
                for (x, zz) in oh.iter_mut().zip(&z[t][vh * dv..(vh + 1) * dv]) { *x *= gate(*zz); }
            }
            hout
        }).collect();

        if nt >= hist {
            for k in 0..hist {
                conv[k * channels..(k + 1) * channels].copy_from_slice(&qkv[nt - hist + k]);
            }
        } else {
            conv.copy_within(nt * channels.., 0);
            for t in 0..nt {
                conv[(hist - nt + t) * channels..(hist - nt + t + 1) * channels].copy_from_slice(&qkv[t]);
            }
        }

        let rot = self.rot(il).filter(|r| r.dense);
        (0..nt).map(|t| {
            let mut out = vec![0f32; nv * dv];
            for vh in 0..nv {
                out[vh * dv..(vh + 1) * dv].copy_from_slice(&head_outs[vh][t * dv..(t + 1) * dv]);
            }
            if let Some(r) = rot { r.rotate_ssm_out(&mut out, nk, nv); }
            out
        }).collect()
    }

    /// RoPE for one head: 1-D when the model has no M-RoPE sections, otherwise `[t, y, x, z]`.
    fn rope(&self, x: &mut [f32], kv_pos: usize, rope_pos: [i32; 4]) {
        match self.cfg.mrope_sections {
            Some(sections) => rope_mrope_gpu(x, self.cfg.n_rot, rope_pos, sections, self.cfg.rope_base),
            None => rope_neox_gpu(x, self.cfg.n_rot, kv_pos as i64, self.cfg.rope_base),
        }
    }

    /// QSA (qwen4exp sparse attention): the cells row `pos` attends to, or None for all of them. Keys are pooled
    /// in blocks of QSA_POOL cells: mean of the raw indexer keys, RMS-normed and rotated to the block's first
    /// position. Each complete block scores sum over heads of relu(q_h . k) / sqrt(head_dim); the top
    /// idx_top_k / QSA_POOL blocks (ties to the lower block) and the incomplete tail block are kept. Dense while
    /// there are no more complete blocks than that. Mirrors llama.cpp qwen4exp.cpp `build_qsa_sel`.
    fn qsa(&self, il: usize, h: &[f32], ik: &mut Vec<f32>, pos: usize, rope_pos: [i32; 4]) -> Option<Vec<usize>> {
        let c = &self.cfg;
        if c.idx_top_k == 0 || il >= c.n_layer || self.w.layer(il, "indexer.k_proj.weight").is_err() { return None; }
        ik.extend_from_slice(&self.mv(&self.t(il, "indexer.k_proj.weight"), h));
        if (pos + 1) / QSA_POOL <= c.idx_top_k / QSA_POOL { return None; }
        Some(self.qsa_select(il, &self.mv(&self.t(il, "indexer.q_proj.weight"), h), ik, pos, rope_pos))
    }

    /// `qsa` of each of `hs` at positions `pos`, `pos + 1`, ...: the indexer projections once for the chunk, each
    /// token's key appended before its own selection. `q` holds the quantized `hs`.
    fn qsa_batch(&self, il: usize, hs: &[Vec<f32>], ik: &mut Vec<f32>, pos: usize, rope: &[[i32; 4]], q: &OnceCell<Vec<Vec<Q8K>>>) -> Vec<Option<Vec<usize>>> {
        let c = &self.cfg;
        if c.idx_top_k == 0 || il >= c.n_layer || self.w.layer(il, "indexer.k_proj.weight").is_err() { return vec![None; hs.len()]; }
        let kp = self.mm(&self.t(il, "indexer.k_proj.weight"), hs, q);
        let top = c.idx_top_k / QSA_POOL;
        let qp = if (pos + hs.len()) / QSA_POOL > top { self.mm(&self.t(il, "indexer.q_proj.weight"), hs, q) } else { Vec::new() };
        kp.iter().enumerate().map(|(t, k)| {
            ik.extend_from_slice(k);
            ((pos + t + 1) / QSA_POOL > top).then(|| self.qsa_select(il, &qp[t], ik, pos + t, rope[t]))
        }).collect()
    }

    /// The QSA cells of row `pos` from its raw indexer query `qr`, once there are more complete blocks than the top.
    fn qsa_select(&self, il: usize, qr: &[f32], ik: &[f32], pos: usize, rope_pos: [i32; 4]) -> Vec<usize> {
        let c = &self.cfg;
        let (nh, d) = (c.idx_n_head, c.idx_head_dim);
        let (nb, top) = ((pos + 1) / QSA_POOL, c.idx_top_k / QSA_POOL);
        let (qn, kn) = (self.f(il, "indexer.q_norm.weight"), self.f(il, "indexer.k_norm.weight"));
        let mut q = vec![0f32; nh * d];
        for i in 0..nh {
            ops::rms_norm(&qr[i * d..(i + 1) * d], &qn, c.eps, &mut q[i * d..(i + 1) * d]);
            self.rope(&mut q[i * d..(i + 1) * d], pos, rope_pos);
        }
        let mut score = vec![0f32; nb];
        let (mut mean, mut k) = (vec![0f32; d], vec![0f32; d]);
        for (b, s) in score.iter_mut().enumerate() {
            mean.fill(0.0);
            for t in b * QSA_POOL..(b + 1) * QSA_POOL {
                for (m, x) in mean.iter_mut().zip(&ik[t * d..(t + 1) * d]) { *m += x / QSA_POOL as f32; }
            }
            ops::rms_norm(&mean, &kn, c.eps, &mut k);
            self.rope(&mut k, b * QSA_POOL, [(b * QSA_POOL) as i32; 4]);
            *s = q.chunks(d).map(|qh| qsa_head_dot(qh, &k).max(0.0)).sum::<f32>()
                / (d as f32).sqrt();
        }
        let mut blocks = ops::top_k(&score, top);
        blocks.sort_unstable();
        blocks.iter().flat_map(|b| b * QSA_POOL..(b + 1) * QSA_POOL).chain(nb * QSA_POOL..pos + 1).collect()
    }

    fn attention(&self, il: usize, h: &[f32], kc: &mut Vec<f32>, vc: &mut Vec<f32>, ik: &mut Vec<f32>, pos: usize, rope_pos: [i32; 4])
        -> Vec<f32> {
        let cells = self.qsa(il, h, ik, pos, rope_pos).unwrap_or_else(|| self.cells(il, pos));
        let h = &*self.dense_rot(il, h);
        let q = OnceCell::new();
        let qg = self.mv_cached(&self.t(il, "attn_q.weight"), h, &q);
        let kraw = self.mv_cached(&self.t(il, "attn_k.weight"), h, &q);
        let v = self.mv_cached(&self.t(il, "attn_v.weight"), h, &q);
        let mut out = self.attn_mix(il, &qg, &kraw, &v, kc, vc, &cells, pos, rope_pos);
        if self.cfg.arch == "minicpm5_moe" {
            for (v, g) in out.iter_mut().zip(self.mv_cached(&self.t(il, "attn_gate.weight"), h, &q)) { *v *= ops::sigmoid(g); }
        }
        self.mv(&self.t(il, "attn_output.weight"), &self.dense_rot(il, &out))
    }

    /// The cache cells row `pos` attends to without QSA: all up to it, or the window of a sliding-window layer.
    fn cells(&self, il: usize, pos: usize) -> Vec<usize> {
        let c = &self.cfg;
        if c.swa.get(il).copied().unwrap_or(false) { ((pos + 1).saturating_sub(c.n_swa)..=pos).collect() } else { (0..pos + 1).collect() }
    }

    /// The token's part of `attention` between its projections and `attn_output`: q/k norms and RoPE, the cache
    /// append, attention over `cells` and the output gate. Returns the input of `attn_output` before `dense_rot`.
    fn attn_mix(&self, il: usize, qg: &[f32], kraw: &[f32], v: &[f32], kc: &mut Vec<f32>, vc: &mut Vec<f32>, cells: &[usize], pos: usize, rope_pos: [i32; 4]) -> Vec<f32> {
        let c = &self.cfg;
        let use_rope = c.rope_layer.get(il).copied().unwrap_or(true);
        let sinks = if c.attn_sinks { self.f(il, "attn_sinks.weight") } else { Default::default() };
        let (hd, nh, nkv) = (c.head_dim, c.n_head, c.n_head_kv);
        let qs = if c.q_gate { 2 * hd } else { hd };  // per-head row of attn_q: query, then the gate if any
        let norms = if c.arch == "minicpm5_moe" { None } else { Some((self.f(il, "attn_q_norm.weight"), self.f(il, "attn_k_norm.weight"))) };
        let mut q = vec![0f32; nh * hd];
        for i in 0..nh {
            let qh = &mut q[i * hd..(i + 1) * hd];
            if let Some((qn, _)) = &norms { ops::rms_norm(&qg[i * qs..i * qs + hd], qn, c.eps, qh); }
            else { qh.copy_from_slice(&qg[i * qs..i * qs + hd]); }
            if use_rope { self.rope(qh, pos, rope_pos); }
        }
        let mut k = vec![0f32; nkv * hd];
        for i in 0..nkv {
            let kh = &mut k[i * hd..(i + 1) * hd];
            if let Some((_, kn)) = &norms { ops::rms_norm(&kraw[i * hd..(i + 1) * hd], kn, c.eps, kh); }
            else { kh.copy_from_slice(&kraw[i * hd..(i + 1) * hd]); }
            if use_rope { self.rope(kh, pos, rope_pos); }
        }
        // GPU KV cache stores f16 by default (mode 0; quantized KV modes are opt-in and
        // outside CPU≡GPU scope): round on append so stored K/V bits match (Pass 62).
        kc.extend(k.iter().map(|&x| ops::f16_round(x)));
        vc.extend(v.iter().map(|&x| ops::f16_round(x)));
        let scale = 1.0 / (hd as f32).sqrt();
        let mut out = vec![0f32; nh * hd];
        // Head dims the GPU decode kernels serve (a multiple of 32) run the kernels' split/chunk
        // order (see `attn_head_gpu_order`); other widths keep the plain serial math.
        let gpu_order = hd >= 32 && hd % 32 == 0;
        let mut sc = vec![0f32; cells.len()];
        for i in 0..nh {
            let g = i / (nh / nkv);
            let qh = &q[i * hd..(i + 1) * hd];
            let oh = &mut out[i * hd..(i + 1) * hd];
            if gpu_order {
                attn_head_gpu_order(qh, kc, vc, cells, g, hd, nkv, scale, sinks.get(i).copied(), pos, oh);
            } else {
                for (&t, s) in cells.iter().zip(sc.iter_mut()) {
                    let kt = &kc[(t * nkv + g) * hd..(t * nkv + g + 1) * hd];
                    *s = qh.iter().zip(kt).map(|(a, b)| a * b).sum::<f32>() * scale;
                }
                ops::softmax_sink(&mut sc, sinks.get(i).copied());
                for (&t, p) in cells.iter().zip(&sc) {
                    let vt = &vc[(t * nkv + g) * hd..(t * nkv + g + 1) * hd];
                    for (o, vv) in oh.iter_mut().zip(vt) { *o += p * vv; }
                }
            }
            if c.q_gate {
                let gate = &qg[i * qs + hd..(i + 1) * qs];
                for (o, gg) in oh.iter_mut().zip(gate) { *o *= ops::sigmoid(*gg); }
            }
        }
        out
    }

    fn ffn(&self, il: usize, gate: &Tensor, up: &Tensor, down: &Tensor, down_name: &str, expert: Option<usize>, h: &[f32]) -> Vec<f32> {
        // A routed expert of a Gyro file reads rotated inputs (`config::Hadamard`); the LoRA delta reads the plain ones.
        // The shared expert (also called with an expert index) reads plain inputs.
        let rot = self.rot(il).filter(|r| r.dense || down_name == "ffn_down_exps.weight");
        let hr = rot.map(|r| r.rotated(h));
        let h = hr.as_deref().unwrap_or(h);
        let activation = OnceCell::new();
        let mut a = self.mv_cached(gate, h, &activation);
        for (x, u) in a.iter_mut().zip(self.mv_cached(up, h, &activation)) { *x = ops::silu(*x) * u; }
        let mut y = match rot { Some(r) => self.mv(down, &r.rotated(&a)), None => self.mv(down, &a) };
        if !self.loras.is_empty() && down_name == "ffn_down_exps.weight" {
            self.lora_delta(&format!("blk.{il}.{down_name}"), &a, &mut y, expert);
        }
        y
    }

    fn dense_ffn(&self, il: usize, h: &[f32]) -> Vec<f32> {
        self.ffn(il, &self.t(il, "ffn_gate.weight"), &self.t(il, "ffn_up.weight"), &self.t(il, "ffn_down.weight"), "ffn_down.weight", None, h)
    }

    fn moe(&self, il: usize, h: &[f32]) -> Vec<f32> {
        if self.w.layer(il, "ffn_up_shexp.weight").is_err() { return self.routed_experts(il, h); }
        let shared = || {
            // Flint's shared expert is always on; Qwen's has a sigmoid gate.
            let s = match self.w.layer(il, "ffn_gate_inp_shexp.weight") {
                Ok(sg) => ops::sigmoid(self.mv(&sg, h)[0]),
                Err(_) => 1.0,
            };
            (s, self.ffn(il, &self.t(il, "ffn_gate_shexp.weight"), &self.t(il, "ffn_up_shexp.weight"), &self.t(il, "ffn_down_shexp.weight"), "ffn_down_shexp.weight", Some(0), h))
        };
        // The shared expert runs beside the routed ones (it is as small as one of them).
        let (mut y, (s, o)) = rayon::join(|| self.routed_experts(il, h), shared);
        for (a, b) in y.iter_mut().zip(o) { *a += s * b; }
        y
    }

    /// Router scores, top-k and normalized weights: (expert, weight) pairs.
    pub fn route(&self, il: usize, h: &[f32]) -> Vec<(usize, f32)> {
        self.route_layer_logits(il, self.mv(&self.t(il, "ffn_gate_inp.weight"), h))
    }

    /// `route` from the router's output `p`.
    fn route_logits(&self, mut p: Vec<f32>) -> Vec<(usize, f32)> {
        let c = &self.cfg;
        if c.router_sigmoid {
            for v in &mut p { *v = ops::sigmoid(*v); }
        } else {
            // GPU `topk_warp` order (exp_rn + warp-tree sum), not libm sequential (Pass 62).
            ops::softmax_warp_order(&mut p);
        }
        select_experts(&p, None, c.n_expert_used, c.expert_weights_scale)
    }

    /// MiniCPM5's selection bias is stored separately for each layer.
    fn route_layer_logits(&self, il: usize, mut p: Vec<f32>) -> Vec<(usize, f32)> {
        let c = &self.cfg;
        if c.arch != "minicpm5_moe" { return self.route_logits(p); }
        for v in &mut p { *v = ops::sigmoid(*v); }
        let bias = self.f(il, "exp_probs_b.bias");
        select_experts(&p, Some(&bias), c.n_expert_used, c.expert_weights_scale)
    }

    /// Router, top-k and the weighted sum of routed experts (no shared expert).
    pub fn routed_experts(&self, il: usize, h: &[f32]) -> Vec<f32> {
        let (gate, up, down) = (self.t(il, "ffn_gate_exps.weight"), self.t(il, "ffn_up_exps.weight"), self.t(il, "ffn_down_exps.weight"));
        let n = self.cfg.n_expert;
        let route = self.route(il, h);
        if (self.cfg.hadamard.is_none() || self.rot(il).is_some())
            && self.klsb_slice(&gate).is_some() && self.klsb_slice(&up).is_some() && self.klsb_slice(&down).is_some()
        {
            return cpu_moe::experts(self, il, h, &route);
        }
        let mut y = vec![0f32; self.cfg.n_embd];
        let expert = |&(e, _): &(usize, f32)| self.ffn(il, &gate.expert(e, n), &up.expert(e, n), &down.expert(e, n), "ffn_down_exps.weight", Some(e), h);
        // One expert's matvecs are too small to keep every core busy (512 rows on Qwen4), so the experts run side by
        // side. Each output is the same either way and the sum keeps the route's order: same bits.
        let outs: Vec<Vec<f32>> = route.par_iter().map(expert).collect();
        for ((_, w), o) in route.iter().zip(outs) {
            for (a, b) in y.iter_mut().zip(o) { *a += w * b; }
        }
        y
    }
}



// ---------------------------------------------------------------------------
// Wave 3d SoloSpec draft lane, LiteTree integration and verifier carry state
// ---------------------------------------------------------------------------

/// Exact BF16 embedding table materialized from `token_embd.weight` for LiteTree scoring.
/// Quantized embeddings are accepted only when a KLSB sidecar covers the full tensor and reconstructs
/// the exact BF16 bits; they are never silently dequantized.
#[derive(Clone, Debug)]
pub struct SoloSpecEmbedding {
    /// Little-endian BF16 bytes, row-major `[vocab, dim]`.
    pub bytes: Vec<u8>,
    /// Same values widened to f32 for soft-carry embedding arithmetic.
    pub values: Vec<f32>,
    pub vocab: usize,
    pub dim: usize,
    pub sha256_hex: String,
    pub exact_from_klsb: bool,
}

impl<'a> Model<'a> {
    /// Materialize the exact BF16 token embedding table for SoloSpec. Fails closed for quantized embeddings
    /// without full KLSB coverage and for dense Hadamard-rotated storage.
    pub fn solospec_embedding(&self) -> anyhow::Result<SoloSpecEmbedding> {
        let (vocab, dim) = (self.cfg.n_vocab, self.cfg.n_embd);
        anyhow::ensure!(vocab > 0 && dim > 0, "SoloSpec embedding: model vocab/hidden size is zero");
        if self.cfg.hadamard.is_some() {
            anyhow::bail!("SoloSpec embedding: Hadamard-rotated token embeddings are unsupported (fail closed)");
        }
        let t = self.w.get("token_embd.weight").context("SoloSpec embedding: missing token_embd.weight")?;
        anyhow::ensure!(t.rows == vocab && t.cols == dim,
            "SoloSpec embedding: token_embd.weight is {}x{}, expected vocab {} x hidden {}", t.rows, t.cols, vocab, dim);
        let elems = vocab.checked_mul(dim).context("SoloSpec embedding size overflow")?;
        let mut bytes = Vec::new();
        let mut values = Vec::with_capacity(elems);
        let mut exact_from_klsb = false;
        if t.ty == crate::quant::GgmlType::BF16 && t.scale == 1.0 {
            let need = elems.checked_mul(2).context("SoloSpec embedding byte size overflow")?;
            anyhow::ensure!(t.data.len() == need,
                "SoloSpec embedding: BF16 token_embd.weight has {} bytes, expected {need} (shape [{vocab}, {dim}])", t.data.len());
            bytes.extend_from_slice(t.data);
            for c in t.data.chunks_exact(2) {
                values.push(half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32());
            }
        } else if let Some(ks) = self.klsb_slice(&t) {
            anyhow::ensure!(t.scale == 1.0,
                "SoloSpec embedding: scaled token_embd.weight (scale {}) cannot be materialized as exact BF16", t.scale);
            anyhow::ensure!(ks.elem_base == 0 && ks.entry.n_elems == elems as u64,
                "SoloSpec embedding: KLSB sidecar entry '{}' covers {} elements at offset {}, expected the full token_embd.weight of {elems} elements (fail closed)",
                ks.entry.name, ks.entry.n_elems, ks.elem_base);
            let mut bits = vec![0u16; dim];
            for r in 0..vocab {
                let elem0 = (r as u64).checked_mul(dim as u64).context("SoloSpec embedding element offset overflow")?;
                ks.klsb.reconstruct_bf16_into(ks.entry, ks.q4, elem0, &mut bits);
                for &b in &bits {
                    bytes.extend_from_slice(&b.to_le_bytes());
                    values.push(half::bf16::from_bits(b).to_f32());
                }
            }
            exact_from_klsb = true;
        } else {
            anyhow::bail!(
                "SoloSpec LiteTree requires an exact BF16 token_embd.weight or a KLSB sidecar covering the full tensor; \
                 token_embd.weight is {} and no exact KLSB embedding source is attached (refusing Q4/shared dequantized embedding)",
                t.ty.name());
        }
        let sha256_hex = crate::solospec::sha256_hex(&bytes);
        Ok(SoloSpecEmbedding { bytes, values, vocab, dim, sha256_hex, exact_from_klsb })
    }

    /// Explicit draft-lane architecture gate. The CPU reference draft forward implements dense Qwen-family
    /// attention + DeltaNet + dense/MoE FFN; exotic features fail closed instead of running a wrong lane.
    pub fn solospec_draft_support(&self) -> anyhow::Result<()> {
        let c = &self.cfg;
        if !matches!(c.arch.as_str(), "qwen3" | "qwen3moe" | "qwen35" | "qwen35moe" | "qwen3next") {
            anyhow::bail!(
                "SoloSpec draft lane: unsupported architecture '{}' (supported dense Qwen-family: qwen3, qwen3moe, qwen35, qwen35moe, qwen3next; Qwen4Exp-family PLE/QSA/mHC/HC/Hadamard architectures and other families fail closed)",
                c.arch);
        }
        if c.hc_n > 0 || c.mhc_streams > 0 {
            anyhow::bail!("SoloSpec draft lane: hyper-connection/mHC architectures are unsupported (arch '{}'; Qwen4Exp-family mHC/HC needs a multi-stream draft lane)", c.arch);
        }
        if c.hadamard.is_some() {
            anyhow::bail!("SoloSpec draft lane: Hadamard-rotated weights are unsupported (arch '{}'; rotated projections are gated)", c.arch);
        }
        if c.n_embd_ple > 0 || c.idx_top_k > 0 || c.idx_n_head > 0 || c.idx_head_dim > 0 {
            anyhow::bail!("SoloSpec draft lane: PLE/Engram embedding and QSA sparse indexer layers are unsupported (arch '{}')", c.arch);
        }
        if c.attn_sinks {
            anyhow::bail!("SoloSpec draft lane: attention sinks are unsupported (arch '{}'; draft attention uses plain softmax)", c.arch);
        }
        if c.n_swa > 0 || c.swa.iter().any(|&x| x) {
            anyhow::bail!("SoloSpec draft lane: sliding-window attention is unsupported (arch '{}'; draft prefix attention is full causal)", c.arch);
        }
        if c.mrope_sections.is_some() {
            anyhow::bail!("SoloSpec draft lane: M-RoPE is unsupported (arch '{}'; draft rows use scalar positions)", c.arch);
        }
        if !c.rope_layer.is_empty() && c.rope_layer.len() != c.n_layer {
            anyhow::bail!("SoloSpec draft lane: malformed rope_layer flags");
        }
        for il in 0..c.n_layer {
            if self.w.layer(il, "attn_norm.weight").is_err() || self.w.layer(il, "post_attention_norm.weight").is_err() {
                anyhow::bail!("SoloSpec draft lane: layer {il} lacks attn_norm/ffn_norm (unsupported layout)");
            }
            match c.layers[il] {
                LayerKind::Attn => {
                    for suffix in ["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                                   "attn_q_norm.weight", "attn_k_norm.weight"] {
                        if self.w.layer(il, suffix).is_err() {
                            anyhow::bail!("SoloSpec draft lane: attention layer {il} lacks required tensor '{suffix}' (unsupported architecture/layout)");
                        }
                    }
                }
                LayerKind::Delta => {
                    for suffix in ["attn_qkv.weight", "attn_gate.weight", "ssm_beta.weight", "ssm_alpha.weight",
                                   "ssm_out.weight", "ssm_dt.bias", "ssm_a", "ssm_conv1d.weight", "ssm_norm.weight"] {
                        if self.w.layer(il, suffix).is_err() {
                            anyhow::bail!("SoloSpec draft lane: DeltaNet layer {il} lacks required tensor '{suffix}' (unsupported architecture/layout)");
                        }
                    }
                }
            }
            if c.is_moe_layer(il) {
                for suffix in ["ffn_gate_inp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"] {
                    if self.w.layer(il, suffix).is_err() {
                        anyhow::bail!("SoloSpec draft lane: MoE layer {il} lacks required tensor '{suffix}' (unsupported architecture/layout)");
                    }
                }
            } else {
                for suffix in ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                    if self.w.layer(il, suffix).is_err() {
                        anyhow::bail!("SoloSpec draft lane: dense layer {il} lacks required tensor '{suffix}' (unsupported architecture/layout)");
                    }
                }
            }
        }
        if self.w.get("output_norm.weight").is_err() || self.w.get("token_embd.weight").is_err() {
            anyhow::bail!("SoloSpec draft lane: missing output_norm/token_embd");
        }
        Ok(())
    }

    /// Bind a PEFT adapter to model base tensors without mutating the model or the verifier path. Validates
    /// mapped layer/module support, base tensor existence, shapes, dtypes and scale. Verifier bits are identical
    /// with or without this adapter because the returned `DraftLora` is only read by the draft forward.
    pub fn bind_draft_lora(&self, adapter: &crate::solospec::PeftAdapter) -> anyhow::Result<crate::solospec::DraftLora> {
        self.solospec_draft_support()?;
        let draft = crate::solospec::DraftLora::from_peft(adapter)
            .map_err(|e| anyhow::anyhow!("--spec-adapter: {e}"))?;
        let c = &self.cfg;
        for f in &draft.factors {
            anyhow::ensure!(f.layer < c.n_layer,
                "--spec-adapter: tensor {} targets layer {} outside model layer count {}",
                f.gguf_tensor, f.layer, c.n_layer);
            let allowed = match c.layers[f.layer] {
                LayerKind::Attn => matches!(f.gguf_module.as_str(), "attn_q" | "attn_k" | "attn_v" | "attn_output"),
                LayerKind::Delta => matches!(f.gguf_module.as_str(), "attn_qkv" | "attn_gate" | "ssm_beta" | "ssm_alpha" | "ssm_out"),
            };
            let ffn = matches!(f.gguf_module.as_str(), "ffn_gate" | "ffn_up" | "ffn_down");
            if !allowed && !ffn {
                anyhow::bail!("--spec-adapter: module '{}' is unsupported for layer {} ({:?}); supported dense attention/DeltaNet/MLP projections only",
                    f.gguf_module, f.layer, c.layers[f.layer]);
            }
            if ffn {
                anyhow::ensure!(!c.is_moe_layer(f.layer),
                    "--spec-adapter: {} targets dense FFN module '{}' on MoE layer {} (routed expert adapters are unsupported)",
                    f.gguf_tensor, f.gguf_module, f.layer);
            }
            let base = self.w.get(&f.gguf_tensor).with_context(|| format!(
                "--spec-adapter: target tensor {} is absent in model {} (unsupported target/architecture)", f.gguf_tensor, c.arch))?;
            anyhow::ensure!(base.cols == f.in_dim && base.rows == f.out_dim,
                "--spec-adapter: shape mismatch for {}: adapter A/B expects in_dim {} out_dim {}, base tensor is {}x{}",
                f.gguf_tensor, f.in_dim, f.out_dim, base.rows, base.cols);
            anyhow::ensure!(f.a.len() == f.rank * f.in_dim && f.b.len() == f.out_dim * f.rank,
                "--spec-adapter: malformed factor buffers for {}", f.gguf_tensor);
        }
        Ok(draft)
    }

    /// Verify that `--spec-klsb-exact` has exact sidecar coverage for every dense Q4_0 verifier tensor.
    pub fn check_solospec_klsb_exact(&self) -> anyhow::Result<()> {
        anyhow::ensure!(self.w.g.klsb().is_some(),
            "--spec-klsb-exact requires an attached KLSB sidecar (--klsb or KALEIDOSCOPE_KLSB); no KLSB sidecar is attached");
        for (name, info) in &self.w.g.tensors {
            if crate::quant::GgmlType::from_u32(info.ty)? != crate::quant::GgmlType::Q4_0 { continue; }
            let main = name == "output.weight" || name == "token_embd.weight"
                || name.starts_with("blk.") || name.starts_with("dflash.");
            if !main { continue; }
            let t = self.w.get(name).with_context(|| format!("KLSB exact guard: reading {name}"))?;
            anyhow::ensure!(self.klsb_slice(&t).is_some(),
                "KLSB exact tree guard: tensor {name} is Q4_0 without an exact KLSB sidecar entry; refusing lossy verifier rows");
        }
        Ok(())
    }

    fn draft_mv(&self, t: &Tensor, x: &[f32], draft: Option<&crate::solospec::DraftLora>, layer: usize, module: &str) -> anyhow::Result<Vec<f32>> {
        let mut y = self.mv(t, x);
        if let Some(d) = draft && let Some(f) = d.factor(layer, module) {
            anyhow::ensure!(y.len() == f.out_dim && x.len() == f.in_dim,
                "SoloSpec draft LoRA delta shape for layer {layer} {module}: base output {}, input {}, adapter out {} in {}",
                y.len(), x.len(), f.out_dim, f.in_dim);
            ops::lora_delta_apply(&f.a, &f.b, x, f.rank, f.in_dim, f.out_dim, f.scale, &mut y)
                .with_context(|| format!("SoloSpec draft LoRA delta layer {layer} {module}"))?;
        }
        Ok(y)
    }

    /// Reference CPU draft-lane forward for SoloSpec. Runs `width` rows starting at the pending root token:
    /// row 0 embeds `root`, rows 1.. embed `masked_embeddings` when provided (soft verifier carry) else the mask
    /// token. Full-attention layers use block-bidirectional attention within the draft block with causal prefix
    /// attention; recurrent DeltaNet layers run a causal read-only recurrence on cloned prefix state. Neither
    /// the base state nor the model weights are mutated and `draft` deltas are applied only to this lane.
    /// Returns pre-output-norm last-layer hidden rows and per-row vocabulary logits.
    pub fn draft_block_forward(
        &self,
        draft: Option<&crate::solospec::DraftLora>,
        base: &State,
        root: u32,
        width: usize,
        masked_embeddings: Option<&[Vec<f32>]>,
        mask_token: u32,
    ) -> anyhow::Result<DraftBlockOutput> {
        self.solospec_draft_support()?;
        let c = &self.cfg;
        let n = c.n_embd;
        anyhow::ensure!(width > 0 && width <= 4096, "SoloSpec draft block width {width} is invalid");
        anyhow::ensure!(base.layers.len() == c.n_layer, "SoloSpec draft block: base state does not match model");
        if let Some(embs) = masked_embeddings {
            anyhow::ensure!(embs.len() == width.saturating_sub(1),
                "SoloSpec draft block: {} masked embeddings for {} draft rows", embs.len(), width);
            anyhow::ensure!(embs.iter().all(|e| e.len() == n), "SoloSpec draft block: masked embedding width mismatch");
        }
        if let Some(d) = draft {
            for f in &d.factors {
                anyhow::ensure!(f.layer < c.n_layer, "SoloSpec draft LoRA layer {} is out of range", f.layer);
            }
        }
        let start = base.pos;
        let mut xs: Vec<Vec<f32>> = Vec::with_capacity(width);
        xs.push(self.embed(root));
        for i in 1..width {
            match masked_embeddings {
                Some(embs) => xs.push(embs[i - 1].clone()),
                None => xs.push(self.embed(mask_token)),
            }
        }
        let rope_pos: Vec<[i32; 4]> = (0..width).map(|i| {
            let mut p = base.rope_pos;
            for v in &mut p { *v += i as i32; }
            p
        }).collect();
        // Cloned recurrent state only: attention layers read prefix KV immutably and keep draft KV locally,
        // so the committed state is untouched and no prefix KV cache is copied.
        let mut rec: Vec<Option<(Vec<f32>, Vec<f32>)>> = base.layers.iter().map(|ls| match ls {
            LayerState::Recurrent { conv, s } => Some((conv.clone(), s.clone())),
            LayerState::Attn { .. } => None,
        }).collect();
        for il in 0..c.n_layer {
            let mut hs = Vec::with_capacity(width);
            let attn_norm = self.t(il, "attn_norm.weight").to_f32();
            for x in &xs {
                let mut h = vec![0f32; n];
                ops::rms_norm(x, &attn_norm, c.eps, &mut h);
                hs.push(h);
            }
            let mix: Vec<Vec<f32>> = match c.layers[il] {
                LayerKind::Delta => {
                    let (conv, s) = rec[il].as_mut().expect("Delta layer state is recurrent");
                    let mut out_rows = Vec::with_capacity(width);
                    for h in &hs {
                        let qkv = self.draft_mv(&self.t(il, "attn_qkv.weight"), h, draft, il, "attn_qkv")?;
                        let z = self.draft_mv(&self.t(il, "attn_gate.weight"), h, draft, il, "attn_gate")?;
                        let beta = self.draft_mv(&self.t(il, "ssm_beta.weight"), h, draft, il, "ssm_beta")?;
                        let alpha = self.draft_mv(&self.t(il, "ssm_alpha.weight"), h, draft, il, "ssm_alpha")?;
                        let o = self.deltanet_mix(il, &qkv, &z, &beta, &alpha, conv, s);
                        out_rows.push(self.draft_mv(&self.t(il, "ssm_out.weight"), &o, draft, il, "ssm_out")?);
                    }
                    out_rows
                }
                LayerKind::Attn => {
                    let (pk, pv) = match &base.layers[il] {
                        LayerState::Attn { k, v, .. } => (&k[..], &v[..]),
                        _ => anyhow::bail!("SoloSpec draft block: layer {il} is attention but base state is recurrent"),
                    };
                    let (hd, nh, nkv) = (c.head_dim, c.n_head, c.n_head_kv);
                    let qs = if c.q_gate { 2 * hd } else { hd };
                    let stride = nkv * hd;
                    anyhow::ensure!(pk.len() == start * stride && pv.len() == pk.len(),
                        "SoloSpec draft block: layer {il} attention cache rows {} do not match prefix position {start}", pk.len() / stride.max(1));
                    let prefix_rows = start;
                    let qn = self.f(il, "attn_q_norm.weight");
                    let kn = self.f(il, "attn_k_norm.weight");
                    let use_rope = c.rope_layer.get(il).copied().unwrap_or(true);
                    let mut qs_all: Vec<(Vec<f32>, Vec<f32>)> = Vec::with_capacity(width);
                    let mut ks: Vec<Vec<f32>> = Vec::with_capacity(width);
                    let mut vs: Vec<Vec<f32>> = Vec::with_capacity(width);
                    for t in 0..width {
                        let h = &hs[t];
                        let qraw = self.draft_mv(&self.t(il, "attn_q.weight"), h, draft, il, "attn_q")?;
                        let kraw = self.draft_mv(&self.t(il, "attn_k.weight"), h, draft, il, "attn_k")?;
                        let vv = self.draft_mv(&self.t(il, "attn_v.weight"), h, draft, il, "attn_v")?;
                        anyhow::ensure!(qraw.len() == nh * qs && kraw.len() == stride && vv.len() == stride,
                            "SoloSpec draft block: layer {il} attention projection shape mismatch");
                        let mut qflat = vec![0f32; nh * hd];
                        for i in 0..nh {
                            let dst = &mut qflat[i * hd..(i + 1) * hd];
                            ops::rms_norm(&qraw[i * qs..i * qs + hd], &qn, c.eps, dst);
                            if use_rope { self.rope(dst, start + t, rope_pos[t]); }
                        }
                        let mut kflat = vec![0f32; stride];
                        for i in 0..nkv {
                            let dst = &mut kflat[i * hd..(i + 1) * hd];
                            ops::rms_norm(&kraw[i * hd..(i + 1) * hd], &kn, c.eps, dst);
                            if use_rope { self.rope(dst, start + t, rope_pos[t]); }
                        }
                        qs_all.push((qflat, qraw));
                        ks.push(kflat);
                        vs.push(vv);
                    }
                    let scale = 1.0 / (hd as f32).sqrt();
                    let total = prefix_rows + width;
                    let mut out_rows = Vec::with_capacity(width);
                    for r in 0..width {
                        let (qflat, qraw) = &qs_all[r];
                        let mut out = vec![0f32; nh * hd];
                        for i in 0..nh {
                            let g = i / (nh / nkv);
                            let qh = &qflat[i * hd..(i + 1) * hd];
                            let mut sc = vec![0f32; total];
                            for p in 0..prefix_rows {
                                let kt = &pk[(p * nkv + g) * hd..(p * nkv + g + 1) * hd];
                                sc[p] = qh.iter().zip(kt).map(|(a, b)| a * b).sum::<f32>() * scale;
                            }
                            for j in 0..width {
                                let kt = &ks[j][g * hd..(g + 1) * hd];
                                sc[prefix_rows + j] = qh.iter().zip(kt).map(|(a, b)| a * b).sum::<f32>() * scale;
                            }
                            ops::softmax(&mut sc);
                            let oh = &mut out[i * hd..(i + 1) * hd];
                            for p in 0..prefix_rows {
                                let pr = sc[p];
                                if pr == 0.0 { continue; }
                                let vt = &pv[(p * nkv + g) * hd..(p * nkv + g + 1) * hd];
                                for (o, v) in oh.iter_mut().zip(vt) { *o += pr * v; }
                            }
                            for j in 0..width {
                                let pr = sc[prefix_rows + j];
                                if pr == 0.0 { continue; }
                                let vt = &vs[j][g * hd..(g + 1) * hd];
                                for (o, v) in oh.iter_mut().zip(vt) { *o += pr * v; }
                            }
                            if c.q_gate {
                                let gate = &qraw[i * qs + hd..(i + 1) * qs];
                                for (o, gv) in oh.iter_mut().zip(gate) { *o *= ops::sigmoid(*gv); }
                            }
                        }
                        out_rows.push(self.draft_mv(&self.t(il, "attn_output.weight"), &out, draft, il, "attn_output")?);
                    }
                    out_rows
                }
            };
            for (x, m) in xs.iter_mut().zip(&mix) {
                for (a, b) in x.iter_mut().zip(m) { *a += b; }
            }
            let mut fhs = Vec::with_capacity(width);
            let ffn_norm = self.t(il, "post_attention_norm.weight").to_f32();
            for x in &xs {
                let mut h = vec![0f32; n];
                ops::rms_norm(x, &ffn_norm, c.eps, &mut h);
                fhs.push(h);
            }
            if c.is_moe_layer(il) {
                for (x, h) in xs.iter_mut().zip(&fhs) {
                    let f = self.moe(il, h);
                    for (a, b) in x.iter_mut().zip(&f) { *a += b; }
                }
            } else {
                for (x, h) in xs.iter_mut().zip(&fhs) {
                    let gate = self.draft_mv(&self.t(il, "ffn_gate.weight"), h, draft, il, "ffn_gate")?;
                    let up = self.draft_mv(&self.t(il, "ffn_up.weight"), h, draft, il, "ffn_up")?;
                    let mut a = gate;
                    for (g, u) in a.iter_mut().zip(&up) { *g = ops::silu(*g) * u; }
                    let down = self.draft_mv(&self.t(il, "ffn_down.weight"), &a, draft, il, "ffn_down")?;
                    for (xx, b) in x.iter_mut().zip(&down) { *xx += b; }
                }
            }
        }
        let norm = self.w.get("output_norm.weight").context("SoloSpec draft block: missing output_norm.weight")?.to_f32();
        let mut logits = Vec::with_capacity(width);
        for x in &xs {
            let l = self.head(x, &norm);
            anyhow::ensure!(l.len() == c.n_vocab && l.iter().all(|v| v.is_finite()),
                "SoloSpec draft block: non-finite or malformed output logits");
            logits.push(l);
        }
        Ok(DraftBlockOutput { hidden: xs, logits })
    }
}

/// Output of one CPU reference draft-lane block.
#[derive(Clone, Debug)]
pub struct DraftBlockOutput {
    /// Pre-output-norm last-layer hidden rows, `width x n_embd`.
    pub hidden: Vec<Vec<f32>>,
    /// Per-row vocabulary logits, `width x n_vocab`.
    pub logits: Vec<Vec<f32>>,
}

/// Compact GPU-native draft output: per draft row only the top-K candidate token ids, their log-probabilities
/// (full-vocabulary log-softmax), the row log-sum-exp, and pre-output-norm last-layer hidden rows. Produced by
/// the fused device top-K/log-softmax kernel without copying the full vocabulary logits to the host.
#[derive(Clone, Debug)]
pub struct DraftCandidateRows {
    /// Pre-output-norm last-layer hidden rows, `width x n_embd`.
    pub hidden: Vec<Vec<f32>>,
    /// Top-K token ids, `width x k` (mask/EOS excluded, descending logit, lower token id on ties).
    pub ids: Vec<Vec<u32>>,
    /// Log-probabilities of the selected ids, `width x k`.
    pub logprobs: Vec<Vec<f32>>,
    /// Full-vocabulary log-sum-exp per row, `width`.
    pub lse: Vec<f32>,
}

/// Verifier carry state for the serving/decode loop. Rows store top-k verifier target probabilities per
/// position (mask token excluded and probabilities renormalized by [`crate::solospec::CarryRow`]); after a
/// verified/committed path they are shifted/aligned to the next draft block's masked draft rows.
#[derive(Clone, Debug)]
pub struct SoloSpecCarryState {
    pub rows: usize,
    pub mask_id: u32,
    pub topk: usize,
    carry: Option<crate::solospec::VerifierCarry>,
}

impl SoloSpecCarryState {
    pub fn new(rows: usize, mask_id: u32, topk: usize) -> anyhow::Result<Self> {
        anyhow::ensure!(rows > 0 && topk > 0, "SoloSpec carry rows/topk must be positive");
        Ok(SoloSpecCarryState { rows, mask_id, topk, carry: None })
    }

    pub fn reset(&mut self) { self.carry = None; }
    pub fn carry(&self) -> Option<&crate::solospec::VerifierCarry> { self.carry.as_ref() }

    /// Rebuild carry rows from the committed verifier logits: top-k probabilities per committed position
    /// excluding the mask token and renormalized (`from_verifier_logits`), shifted after the accepted prefix
    /// and bonus token (`shift_after_accept`), then aligned to `rows` mask positions. Rows with no remaining
    /// non-mask mass fall back to mask anchors (never silently reuse stale masked mass).
    pub fn update_after_commit(
        &mut self,
        committed_logits: &[f32],
        committed_count: usize,
        vocab: usize,
        temperature: f32,
        bonus: u32,
    ) -> anyhow::Result<()> {
        use crate::solospec::{CarryRow, VerifierCarry};
        anyhow::ensure!(committed_count > 0 && vocab > 0 && self.rows > 0,
            "SoloSpec carry update: empty committed path/vocab/rows");
        anyhow::ensure!(self.topk > 0 && self.topk <= vocab,
            "SoloSpec carry update: top-k {} exceeds vocabulary {vocab} or is zero", self.topk);
        anyhow::ensure!(committed_logits.len() == committed_count.checked_mul(vocab).context("SoloSpec carry logits size overflow")?,
            "SoloSpec carry update: {} logits, expected {committed_count} x {vocab}", committed_logits.len());
        let temp = if temperature.is_finite() && temperature > 0.0 { temperature } else { 0.0 };
        let fresh = VerifierCarry::from_verifier_logits(committed_logits, committed_count, vocab, self.topk, temp, self.mask_id)
            .map_err(|e| anyhow::anyhow!("SoloSpec verifier carry: {e}"))?;
        let shifted = fresh.shift_after_accept(committed_count, bonus, self.mask_id)
            .map_err(|e| anyhow::anyhow!("SoloSpec verifier carry shift: {e}"))?;
        let old_shifted = match &self.carry {
            Some(old) if old.len() == self.rows => old.shift_after_accept(committed_count, bonus, self.mask_id).ok(),
            _ => None,
        };
        let anchor = |mask_id: u32, k: usize| {
            let mut tokens = vec![mask_id; k];
            let mut probs = vec![0.0f32; k];
            probs[0] = 1.0;
            tokens[0] = mask_id;
            CarryRow { tokens, probs }
        };
        let mut rows: Vec<CarryRow> = Vec::with_capacity(self.rows);
        rows.push(shifted.row(0).cloned().unwrap_or_else(|| anchor(self.mask_id, self.topk)));
        for i in 1..self.rows {
            let mut row = if i < fresh.len() {
                fresh.row(i).cloned().unwrap_or_else(|| anchor(self.mask_id, self.topk))
            } else {
                anchor(self.mask_id, self.topk)
            };
            if !row.has_non_mask_mass(self.mask_id)
                && let Some(old) = &old_shifted
                && let Some(orow) = old.row(i)
                && orow.has_non_mask_mass(self.mask_id)
            {
                row = orow.clone();
            }
            rows.push(row);
        }
        self.carry = Some(VerifierCarry::from_rows(rows).map_err(|e| anyhow::anyhow!("SoloSpec verifier carry: {e}"))?);
        Ok(())
    }

    /// Apply one verified round's carry transition: update from committed verifier logits only when the
    /// range ends with a non-EOS bonus token; EOS/cap stops and an empty bonus reset the carry so stale
    /// prefixes never feed the next draft block.
    #[allow(clippy::too_many_arguments)]
    pub fn finish_round(
        &mut self,
        committed_logits: &[f32],
        committed_count: usize,
        vocab: usize,
        temperature: f32,
        bonus: Option<u32>,
        eos: &[u32],
        stopped_on_eos: bool,
    ) -> anyhow::Result<()> {
        if stopped_on_eos {
            self.reset();
            return Ok(());
        }
        let Some(bonus) = bonus else {
            self.reset();
            return Ok(());
        };
        if eos.contains(&bonus) {
            self.reset();
            return Ok(());
        }
        self.update_after_commit(committed_logits, committed_count, vocab, temperature, bonus)
    }

    /// Soft-carry embedding rows for masked draft rows `1..=count` (Bf16 accumulator contract). Returns one
    /// entry per mask position with `Some(embedding)` on carry hits and `None` when the row has no non-mask mass.
    pub fn masked_embeddings(
        &self,
        embedding: &[f32],
        vocab: usize,
        dim: usize,
        mask_id: u32,
        count: usize,
    ) -> anyhow::Result<(Vec<Option<Vec<f32>>>, usize)> {
        let Some(carry) = &self.carry else { return Ok((vec![None; count], 0)); };
        let mut out = Vec::with_capacity(count);
        let mut hits = 0usize;
        for i in 1..=count {
            let mut row_emb = None;
            if let Some(row) = carry.row(i)
                && row.has_non_mask_mass(mask_id)
            {
                let emb = row.soft_embedding(embedding, vocab, dim, Some(mask_id), crate::solospec::CarryPrecision::Bf16)
                    .map_err(|e| anyhow::anyhow!("SoloSpec soft carry embedding: {e}"))?;
                row_emb = Some(emb);
                hits += 1;
            }
            out.push(row_emb);
        }
        Ok((out, hits))
    }
}

/// Loaded SoloSpec draft-lane runtime: non-baked LoRA factors, validated LiteTree head/scorer, exact BF16
/// embedding table and mask token. Holds no mutable state; carry lives in [`SoloSpecCarryState`].
#[derive(Clone, Debug)]
pub struct SoloSpecRuntime {
    pub draft: crate::solospec::DraftLora,
    pub head: crate::solospec::LiteTreeHead,
    pub scorer: crate::solospec::LiteTreeScorer,
    pub embedding: SoloSpecEmbedding,
    pub mask_token: u32,
    pub carry_topk: usize,
    pub depth: usize,
    pub k: usize,
    pub tree_width: usize,
}

fn expected_head_embedding_sha(head: &crate::solospec::LiteTreeHead) -> Option<String> {
    const KEYS: [&str; 4] = ["embedding_sha256", "token_embd_sha256", "embedding_sha", "embedding.sha256"];
    for k in KEYS {
        if let Some(v) = head.metadata().get(k).map(|s| s.trim()).filter(|s| !s.is_empty()) {
            return Some(v.to_string());
        }
    }
    for k in KEYS {
        if let Some(v) = head.config().extra.get(k).and_then(|v| v.as_str()).map(str::trim).filter(|s| !s.is_empty()) {
            return Some(v.to_string());
        }
    }
    None
}

fn resolve_solospec_head_dir(path: &Path) -> anyhow::Result<crate::solospec::LiteTreeHead> {
    anyhow::ensure!(path.exists(), "--spec-head path does not exist: {}", path.display());
    let candidates: Vec<std::path::PathBuf> = if path.is_dir() {
        vec![path.to_path_buf(), path.join("litetree")]
    } else {
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        vec![parent.to_path_buf(), parent.join("litetree")]
    };
    let mut last_err = None;
    for dir in candidates {
        if !dir.is_dir() { continue; }
        match crate::solospec::load_litetree_head_dir(&dir, None) {
            Ok(h) => return Ok(h),
            Err(e) => last_err = Some(e),
        }
    }
    anyhow::bail!("--spec-head {}: {}", path.display(),
        last_err.map(|e| e.to_string()).unwrap_or_else(|| "config.json/head.safetensors not found".to_string()))
}

impl SoloSpecRuntime {
    /// Load and validate `--spec-adapter` and `--spec-head`, bind the adapter against base tensors, materialize
    /// the exact BF16 embedding and construct the CPU LiteTree scorer. Both flags are required together.
    pub fn load(
        m: &Model<'_>,
        adapter_path: Option<&Path>,
        head_path: Option<&Path>,
        tree_cfg: &crate::cpu_tree::TreeRuntimeConfig,
    ) -> anyhow::Result<Self> {
        let adapter_path = adapter_path.context("SoloSpec draft lane requires --spec-adapter PATH together with --spec-head PATH")?;
        let head_path = head_path.context("SoloSpec draft lane requires --spec-head PATH together with --spec-adapter PATH")?;
        anyhow::ensure!(adapter_path.exists(), "--spec-adapter path does not exist: {}", adapter_path.display());
        anyhow::ensure!(head_path.exists(), "--spec-head path does not exist: {}", head_path.display());
        let adapter_dir = if adapter_path.is_dir() {
            adapter_path.to_path_buf()
        } else {
            adapter_path.parent().unwrap_or_else(|| Path::new(".")).to_path_buf()
        };
        let adapter = crate::solospec::load_peft_adapter_dir(&adapter_dir, None)
            .map_err(|e| anyhow::anyhow!("--spec-adapter {}: {e}", adapter_path.display()))?;
        let head = resolve_solospec_head_dir(head_path)?;
        let (hc_d_embed, hc_d_h, hc_depth, hc_k) = {
            let hc = head.config();
            (hc.d_embed, hc.d_h, hc.depth, hc.k)
        };
        let (vocab, dim) = (m.cfg.n_vocab, m.cfg.n_embd);
        anyhow::ensure!(hc_d_embed == dim,
            "--spec-head {}: config d_embed {} does not match model embedding width {dim}", head_path.display(), hc_d_embed);
        anyhow::ensure!(hc_d_h == dim,
            "--spec-head {}: config d_h {} does not match model hidden width {dim}", head_path.display(), hc_d_h);
        anyhow::ensure!(hc_depth > 0 && hc_k > 0, "--spec-head: depth/K must be positive");
        if let Some(v) = head.metadata().get("vocab_size").and_then(|s| s.trim().parse::<usize>().ok())
            .or_else(|| head.config().extra.get("vocab_size").and_then(|v| v.as_u64()).map(|n| n as usize))
        {
            anyhow::ensure!(v == vocab, "--spec-head: declared vocab_size {v} does not match model vocabulary {vocab}");
        }
        let embedding = m.solospec_embedding()?;
        let expected_sha = expected_head_embedding_sha(&head);
        crate::solospec::check_embedding_bf16(&embedding.bytes, crate::solospec::SafeDtype::BF16, &[vocab, dim], vocab, dim, expected_sha.as_deref())
            .map_err(|e| anyhow::anyhow!("SoloSpec LiteTree embedding validation failed: {e}"))?;
        let scorer = crate::solospec::LiteTreeScorer::from_head_and_embedding_bf16(&head, &embedding.bytes, &[vocab, dim], expected_sha.as_deref())
            .map_err(|e| anyhow::anyhow!("SoloSpec LiteTree scorer failed: {e}"))?;
        let draft = m.bind_draft_lora(&adapter)
            .map_err(|e| anyhow::anyhow!("--spec-adapter {}: {e:#}", adapter_path.display()))?;
        if tree_cfg.klsb_exact {
            m.check_solospec_klsb_exact()?;
        }
        let gguf_mask = m.w.g.meta.get("tokenizer.ggml.mask_token_id")
            .or_else(|| m.w.g.meta.get(&format!("{}.mask_token_id", m.cfg.arch)))
            .and_then(|v| v.as_u64()).and_then(|n| u32::try_from(n).ok());
        let head_mask = head.config().extra.get("mask_token_id").and_then(|v| v.as_u64()).and_then(|n| u32::try_from(n).ok())
            .or_else(|| head.metadata().get("mask_token_id").and_then(|s| s.trim().parse::<u32>().ok()));
        let mask_token = match tree_cfg.mask_token.or(gguf_mask).or(head_mask) {
            Some(v) => v,
            None if vocab == crate::solospec::QWEN38_VOCAB_SIZE && dim == crate::solospec::QWEN38_D_EMBED => crate::solospec::QWEN38_MASK_TOKEN,
            None => anyhow::bail!(
                "SoloSpec draft lane requires --spec-mask-token: model {} has no tokenizer.ggml.mask_token_id / {}.mask_token_id metadata and head has no mask_token_id",
                m.cfg.arch, m.cfg.arch),
        };
        anyhow::ensure!((mask_token as usize) < vocab,
            "SoloSpec mask token {mask_token} is outside the model vocabulary ({vocab})");
        Ok(SoloSpecRuntime {
            draft, head, scorer, embedding, mask_token,
            carry_topk: tree_cfg.carry_topk,
            depth: hc_depth,
            k: hc_k,
            tree_width: tree_cfg.width,
        })
    }

    /// Soft-carry masked embeddings for draft rows `1..=width` (len `width - 1`): carry rows where available, else
    /// the model's mask embedding. Returns `(rows, carry_hits)`.
    pub fn masked_draft_embeddings(
        &self,
        m: &Model<'_>,
        carry: Option<&SoloSpecCarryState>,
        width: usize,
    ) -> anyhow::Result<(Vec<Vec<f32>>, usize)> {
        let mut masked = Vec::with_capacity(width.saturating_sub(1));
        let mut carry_hits = 0usize;
        if width > 1 {
            if let Some(c) = carry {
                let (rows_emb, hits) = c.masked_embeddings(&self.embedding.values, self.embedding.vocab, self.embedding.dim, self.mask_token, width - 1)?;
                carry_hits = hits;
                for e in rows_emb {
                    masked.push(e.unwrap_or_else(|| m.embed(self.mask_token)));
                }
            } else {
                for _ in 1..width { masked.push(m.embed(self.mask_token)); }
            }
        }
        Ok((masked, carry_hits))
    }

    /// Score a draft-block output (CPU reference or GPU-native)`out` with the CPU LiteTree scorer or an optional
    /// GPU scorer, build the best-first SoloSpecTree, and convert it to a root-inclusive layout clamped to
    /// `capacity_rows`. `rows` is the effective row budget (`TreeRuntimeConfig::effective_rows`).
    #[allow(clippy::too_many_arguments)]
    pub fn tree_layout_from_draft_output(
        &self,
        out: &DraftBlockOutput,
        root: u32,
        capacity_rows: usize,
        rows: usize,
        eos: &[u32],
        stats: &mut crate::cpu_tree::TreeStats,
        gpu_scorer: Option<(&dyn crate::backend::Backend, &crate::solospec::GpuLiteTreeScorer)>,
    ) -> anyhow::Result<Option<crate::spec_tree::TreeVerificationLayout>> {
        if rows <= 1 || capacity_rows <= 1 { return Ok(None); }
        let run_depth = self.depth.min(rows.saturating_sub(1)).max(1);
        anyhow::ensure!(out.logits.len() >= run_depth && out.hidden.len() >= run_depth,
            "SoloSpec draft output has {} logits/{} hidden rows, need {run_depth}", out.logits.len(), out.hidden.len());
        let vocab = self.embedding.vocab;
        let d_h = self.head.config().d_h;
        let mut ids = vec![self.mask_token; self.depth.saturating_mul(self.k)];
        let mut lp = vec![0.0f32; self.depth.saturating_mul(self.k)];
        let mut hidden_flat = vec![0.0f32; self.depth.saturating_mul(d_h)];
        for j in 0..run_depth {
            let logits = &out.logits[j];
            anyhow::ensure!(logits.len() == vocab, "SoloSpec draft logits width {} does not match vocabulary {vocab}", logits.len());
            anyhow::ensure!(out.hidden[j].len() == d_h, "SoloSpec draft hidden width {} does not match head d_h {d_h}", out.hidden[j].len());
            hidden_flat[j * d_h..(j + 1) * d_h].copy_from_slice(&out.hidden[j]);
            let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            anyhow::ensure!(max.is_finite(), "SoloSpec draft logits are non-finite");
            let sum: f32 = logits.iter().map(|&v| (v - max).exp()).sum();
            anyhow::ensure!(sum.is_finite() && sum > 0.0, "SoloSpec draft logsumexp is non-finite");
            let lse = max + sum.ln();
            let mut order: Vec<usize> = (0..vocab)
                .filter(|&t| logits[t].is_finite() && t as u32 != self.mask_token && !eos.contains(&(t as u32)))
                .collect();
            order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then_with(|| a.cmp(&b)));
            anyhow::ensure!(order.len() >= self.k,
                "SoloSpec draft candidate selection: only {} non-EOS/non-mask tokens available, head K is {} (vocab {vocab})",
                order.len(), self.k);
            for rank in 0..self.k {
                let token = order[rank] as u32;
                ids[j * self.k + rank] = token;
                lp[j * self.k + rank] = logits[token as usize] - lse;
            }
        }
        self.finish_tree_layout(ids, lp, hidden_flat, root, capacity_rows, rows, stats, gpu_scorer)
    }

    /// Score compact GPU-native draft candidates (`ids`/`logprobs`/`lse`/`hidden`) without full-vocabulary logits.
    /// Candidate ids/log-probabilities use the same `[depth, K]` row-major layout as the CPU path (rows past the
    /// run depth are unused); `hidden` is flattened `[depth, d_h]`.
    #[allow(clippy::too_many_arguments)]
    pub fn tree_layout_from_draft_candidates(
        &self,
        out: &DraftCandidateRows,
        root: u32,
        capacity_rows: usize,
        rows: usize,
        eos: &[u32],
        stats: &mut crate::cpu_tree::TreeStats,
        gpu_scorer: Option<(&dyn crate::backend::Backend, &crate::solospec::GpuLiteTreeScorer)>,
    ) -> anyhow::Result<Option<crate::spec_tree::TreeVerificationLayout>> {
        if rows <= 1 || capacity_rows <= 1 { return Ok(None); }
        let run_depth = self.depth.min(rows.saturating_sub(1)).max(1);
        anyhow::ensure!(out.ids.len() >= run_depth && out.logprobs.len() >= run_depth && out.hidden.len() >= run_depth,
            "SoloSpec compact draft output has {} ids/{} lp/{} hidden rows, need {run_depth}",
            out.ids.len(), out.logprobs.len(), out.hidden.len());
        let vocab = self.embedding.vocab;
        let d_h = self.head.config().d_h;
        let k = self.k;
        let mut ids = vec![self.mask_token; self.depth.saturating_mul(k)];
        let mut lp = vec![0.0f32; self.depth.saturating_mul(k)];
        let mut hidden_flat = vec![0.0f32; self.depth.saturating_mul(d_h)];
        for j in 0..run_depth {
            anyhow::ensure!(out.ids[j].len() == k, "SoloSpec compact draft ids row width {} != head K {k}", out.ids[j].len());
            anyhow::ensure!(out.logprobs[j].len() == k, "SoloSpec compact draft logprob row width {} != head K {k}", out.logprobs[j].len());
            anyhow::ensure!(out.hidden[j].len() == d_h, "SoloSpec draft hidden width {} does not match head d_h {d_h}", out.hidden[j].len());
            anyhow::ensure!(out.hidden[j].iter().all(|v| v.is_finite()), "SoloSpec draft hidden state is non-finite");
            hidden_flat[j * d_h..(j + 1) * d_h].copy_from_slice(&out.hidden[j]);
            for rank in 0..k {
                let token = out.ids[j][rank];
                let p = out.logprobs[j][rank];
                anyhow::ensure!((token as usize) < vocab, "SoloSpec compact draft token {token} outside vocabulary {vocab}");
                anyhow::ensure!(token != self.mask_token && !eos.contains(&token),
                    "SoloSpec compact draft candidate {token} is mask/EOS (kernel invariant violated)");
                anyhow::ensure!(!p.is_nan() && p != f32::INFINITY, "SoloSpec compact draft logprob is non-finite: {p}");
                ids[j * k + rank] = token;
                lp[j * k + rank] = p;
            }
        }
        anyhow::ensure!(out.lse.len() >= run_depth
            && out.lse[..run_depth].iter().all(|v| v.is_finite() || *v == f32::NEG_INFINITY),
            "SoloSpec compact draft logsumexp is missing/non-finite");
        self.finish_tree_layout(ids, lp, hidden_flat, root, capacity_rows, rows, stats, gpu_scorer)
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_tree_layout(
        &self,
        ids: Vec<u32>,
        lp: Vec<f32>,
        hidden_flat: Vec<f32>,
        root: u32,
        capacity_rows: usize,
        rows: usize,
        stats: &mut crate::cpu_tree::TreeStats,
        gpu_scorer: Option<(&dyn crate::backend::Backend, &crate::solospec::GpuLiteTreeScorer)>,
    ) -> anyhow::Result<Option<crate::spec_tree::TreeVerificationLayout>> {
        let run_depth = self.depth.min(rows.saturating_sub(1)).max(1);
        let t0 = std::time::Instant::now();
        let scores: Vec<f32> = match gpu_scorer {
            Some((backend, gsc)) => gsc.scores(backend, &self.embedding.bytes, &ids, &lp, root, &hidden_flat)
                .map_err(|e| anyhow::anyhow!("SoloSpec GPU LiteTree scorer failed: {e}"))?,
            None => self.scorer.scores(&ids, &lp, root, &hidden_flat)
                .map_err(|e| anyhow::anyhow!("SoloSpec LiteTree scorer failed: {e}"))?
                .as_slice().to_vec(),
        };
        let scorer_us = t0.elapsed().as_micros().min(u64::MAX as u128) as u64;
        stats.solo_scorer_us = stats.solo_scorer_us.saturating_add(scorer_us);
        let build_cfg = crate::solospec::TreeBuildConfig::new(self.depth, self.k, rows);
        let tree = crate::solospec::build_best_first_tree(&ids, scores.as_slice(), root, run_depth, build_cfg, self.mask_token)
            .map_err(|e| anyhow::anyhow!("SoloSpec best-first tree failed: {e}"))?;
        let layout = tree.to_layout(1, crate::spec_tree::DraftSourceKind::Small, 0, capacity_rows)
            .map_err(|e| anyhow::anyhow!("SoloSpec tree layout failed: {e}"))?;
        if layout.len() <= 1 { return Ok(None); }
        Ok(Some(layout))
    }

    /// Run the CPU reference draft lane, score its hidden/candidate rows with the CPU LiteTree scorer, build the
    /// best-first SoloSpecTree and convert it to a root-inclusive verification layout clamped to `capacity_rows`.
    #[allow(clippy::too_many_arguments)]
    pub fn build_tree_layout(
        &self,
        m: &Model<'_>,
        base: &State,
        root: u32,
        capacity_rows: usize,
        max_draft: usize,
        tree_cfg: &crate::cpu_tree::TreeRuntimeConfig,
        eos: &[u32],
        carry: Option<&SoloSpecCarryState>,
        stats: &mut crate::cpu_tree::TreeStats,
    ) -> anyhow::Result<Option<crate::spec_tree::TreeVerificationLayout>> {
        let rows = tree_cfg.effective_rows(capacity_rows, max_draft);
        if rows <= 1 || max_draft == 0 || capacity_rows <= 1 { return Ok(None); }
        let run_depth = self.depth.min(rows.saturating_sub(1)).max(1);
        let width = run_depth;
        let (masked, carry_hits) = self.masked_draft_embeddings(m, carry, width)?;
        stats.solo_draft_calls = stats.solo_draft_calls.saturating_add(1);
        stats.solo_carry_hits = stats.solo_carry_hits.saturating_add(carry_hits as u64);
        let out = m.draft_block_forward(Some(&self.draft), base, root, width,
            if width > 1 { Some(&masked) } else { None }, self.mask_token)?;
        self.tree_layout_from_draft_output(&out, root, capacity_rows, rows, eos, stats, None)
    }
}

pub fn load_lora(path: &str, scale: f32) -> anyhow::Result<Lora> {
    use crate::quant::GgmlType;
    use crate::weights::Tensor;
    anyhow::ensure!(scale.is_finite(), "lora: {path}: scale must be finite");
    let g = Gguf::open(Path::new(path))?;
    let alpha = g.meta.get("adapter.lora.alpha").and_then(|v| v.as_f32()).unwrap_or(0.0);
    let mut bases = std::collections::BTreeSet::new();
    for name in g.tensors.keys() {
        if let Some(b) = name.strip_suffix(".lora_a") { bases.insert(b.to_string()); }
        if let Some(b) = name.strip_suffix(".lora_b") { bases.insert(b.to_string()); }
    }
    let mut entries = HashMap::new();
    for base in bases {
        let a_info = g.tensors.get(&format!("{base}.lora_a")).context("missing lora_a")?;
        let b_info = g.tensors.get(&format!("{base}.lora_b")).context("missing lora_b")?;
        let a_t = Tensor { ty: GgmlType::from_u32(a_info.ty)?, cols: a_info.dims[0] as usize, rows: a_info.dims[1..].iter().product::<u64>() as usize, data: g.bytes(a_info), scale: 1.0 };
        let b_t = Tensor { ty: GgmlType::from_u32(b_info.ty)?, cols: b_info.dims[0] as usize, rows: b_info.dims[1..].iter().product::<u64>() as usize, data: g.bytes(b_info), scale: 1.0 };
        let a_flat = a_t.to_f32();
        let b_flat = b_t.to_f32();
        let a_dims = &a_info.dims;
        let b_dims = &b_info.dims;
        anyhow::ensure!(a_dims.len() >= 2 && b_dims.len() >= 2, "lora: {base}: rank or dimensions missing");
        let in_dim = a_dims[0] as usize;
        let rank = a_dims[1] as usize;
        let n_expert = *a_dims.get(2).unwrap_or(&1) as usize;
        let out_dim = b_dims[1] as usize;
        anyhow::ensure!(rank > 0 && in_dim > 0 && out_dim > 0 && n_expert > 0, "lora: {base}: empty dimension");
        anyhow::ensure!(b_dims[0] as usize == rank, "lora: {base}: lora_b rank {} != lora_a rank {rank}", b_dims[0]);
        anyhow::ensure!(*b_dims.get(2).unwrap_or(&1) as usize == n_expert, "lora: {base}: expert count differs between lora_a and lora_b");
        anyhow::ensure!(a_flat.len() >= n_expert * rank * in_dim, "lora: {base}: truncated lora_a");
        anyhow::ensure!(b_flat.len() >= n_expert * out_dim * rank, "lora: {base}: truncated lora_b");
        let mut a_experts = vec![vec![0f32; rank * in_dim]; n_expert];
        let mut b_experts = vec![vec![0f32; out_dim * rank]; n_expert];
        for e in 0..n_expert {
            for r in 0..rank {
                for i in 0..in_dim {
                    a_experts[e][r * in_dim + i] = a_flat[(r + e * rank) * in_dim + i];
                }
                for o in 0..out_dim {
                    b_experts[e][o * rank + r] = b_flat[(o + e * out_dim) * rank + r];
                }
            }
        }
        entries.insert(base, LoraEntry { rank, in_dim, out_dim, n_expert, a: a_experts, b: b_experts });
    }
    Ok(Lora { scale, alpha, entries })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::testutil::make_qwen3;


/// Write a tiny dense `qwen3` (1 block, 64 wide, 1 head, vocab 8) whose `token_embd.weight` is stored as
/// exact BF16 (ggml type 30), for SoloSpec LiteTree embedding/hash validation tests. Other tensors are F32.
fn make_qwen3_bf16_embedding(path: &Path, seed_off: usize) {
    let mut kvs = Vec::new();
    let w_s = |b: &mut Vec<u8>, s: &str| { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); };
    let w_kv = |b: &mut Vec<u8>, k: &str, t: u32, p: &[u8]| { w_s(b, k); b.extend(t.to_le_bytes()); b.extend(p); };
    let s = |b: &mut Vec<u8>, k: &str, v: &str| { let mut p = Vec::new(); w_s(&mut p, v); w_kv(b, k, 8, &p); };
    s(&mut kvs, "general.architecture", "qwen3");
    w_kv(&mut kvs, "qwen3.block_count", 4, &1u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.embedding_length", 4, &64u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.feed_forward_length", 4, &64u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.attention.head_count", 4, &1u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.attention.head_count_kv", 4, &1u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.attention.key_length", 4, &64u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.attention.layer_norm_rms_epsilon", 6, &1e-6f32.to_le_bytes());

    let mut hdr = Vec::new();
    let mut body = Vec::new();
    let mut seed = 1 + seed_off;
    let mut add_t = |name: &str, dims: &[u64], scale: f32, ty: u32| {
        w_s(&mut hdr, name);
        hdr.extend((dims.len() as u32).to_le_bytes());
        for &d in dims { hdr.extend(d.to_le_bytes()); }
        hdr.extend(ty.to_le_bytes());
        hdr.extend((body.len() as u64).to_le_bytes());
        let n: usize = dims.iter().product::<u64>() as usize;
        for i in 0..n {
            let v = if scale == 0.0 { 1.0f32 } else { (((seed * 29 + i * 13 + 3) % 89) as f32 - 44.0) * scale };
            if ty == 30 {
                body.extend_from_slice(&half::bf16::from_f32(v).to_bits().to_le_bytes());
            } else {
                body.extend_from_slice(&v.to_le_bytes());
            }
        }
        seed += 1;
        while body.len() % 32 != 0 { body.push(0); }
    };
    add_t("token_embd.weight", &[64, 8], 0.02, 30);
    add_t("output_norm.weight", &[64], 0.0, 0);
    add_t("output.weight", &[64, 8], 0.02, 0);
    add_t("blk.0.attn_norm.weight", &[64], 0.0, 0);
    add_t("blk.0.ffn_norm.weight", &[64], 0.0, 0);
    add_t("blk.0.attn_q_norm.weight", &[64], 0.0, 0);
    add_t("blk.0.attn_k_norm.weight", &[64], 0.0, 0);
    add_t("blk.0.attn_q.weight", &[64, 64], 0.01, 0);
    add_t("blk.0.attn_k.weight", &[64, 64], 0.01, 0);
    add_t("blk.0.attn_v.weight", &[64, 64], 0.01, 0);
    add_t("blk.0.attn_output.weight", &[64, 64], 0.01, 0);
    add_t("blk.0.ffn_gate.weight", &[64, 64], 0.01, 0);
    add_t("blk.0.ffn_up.weight", &[64, 64], 0.01, 0);
    add_t("blk.0.ffn_down.weight", &[64, 64], 0.01, 0);
    let mut gg = Vec::new();
    gg.extend(b"GGUF");
    gg.extend(3u32.to_le_bytes());
    gg.extend(13u64.to_le_bytes());
    gg.extend(8u64.to_le_bytes());
    gg.extend(kvs);
    gg.extend(hdr);
    while gg.len() % 32 != 0 { gg.push(0); }
    gg.extend(body);
    std::fs::write(path, &gg).unwrap();
}

/// Write a tiny hybrid `qwen35` (2 blocks: DeltaNet at 0, gated attention at 1, 64 wide, 1 head, vocab 8)
/// for SoloSpec draft-lane recurrent/attention tests.
fn make_qwen35_tiny(path: &Path, seed_off: usize) {
    let mut kvs = Vec::new();
    let w_s = |b: &mut Vec<u8>, s: &str| { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); };
    let w_kv = |b: &mut Vec<u8>, k: &str, t: u32, p: &[u8]| { w_s(b, k); b.extend(t.to_le_bytes()); b.extend(p); };
    let s = |b: &mut Vec<u8>, k: &str, v: &str| { let mut p = Vec::new(); w_s(&mut p, v); w_kv(b, k, 8, &p); };
    s(&mut kvs, "general.architecture", "qwen35");
    w_kv(&mut kvs, "qwen35.block_count", 4, &2u32.to_le_bytes());
    w_kv(&mut kvs, "qwen35.embedding_length", 4, &64u32.to_le_bytes());
    w_kv(&mut kvs, "qwen35.feed_forward_length", 4, &64u32.to_le_bytes());
    w_kv(&mut kvs, "qwen35.attention.head_count", 4, &1u32.to_le_bytes());
    w_kv(&mut kvs, "qwen35.attention.head_count_kv", 4, &1u32.to_le_bytes());
    w_kv(&mut kvs, "qwen35.attention.key_length", 4, &64u32.to_le_bytes());
    w_kv(&mut kvs, "qwen35.attention.layer_norm_rms_epsilon", 6, &1e-6f32.to_le_bytes());
    w_kv(&mut kvs, "qwen35.attention.recurrent_layers", 9, &{
        let mut p = Vec::new();
        p.extend(7u32.to_le_bytes());
        p.extend(2u64.to_le_bytes());
        p.extend([1u8, 0]);
        p
    });
    w_kv(&mut kvs, "qwen35.ssm.inner_size", 4, &8u32.to_le_bytes());
    w_kv(&mut kvs, "qwen35.ssm.state_size", 4, &4u32.to_le_bytes());
    w_kv(&mut kvs, "qwen35.ssm.group_count", 4, &1u32.to_le_bytes());
    w_kv(&mut kvs, "qwen35.ssm.time_step_rank", 4, &2u32.to_le_bytes());
    w_kv(&mut kvs, "qwen35.ssm.conv_kernel", 4, &3u32.to_le_bytes());

    let mut hdr = Vec::new();
    let mut body = Vec::new();
    let mut seed = 3 + seed_off;
    let mut add_t = |name: &str, dims: &[u64], scale: f32| {
        w_s(&mut hdr, name);
        hdr.extend((dims.len() as u32).to_le_bytes());
        for &d in dims { hdr.extend(d.to_le_bytes()); }
        hdr.extend(0u32.to_le_bytes());
        hdr.extend((body.len() as u64).to_le_bytes());
        let n: usize = dims.iter().product::<u64>() as usize;
        for i in 0..n {
            let v = if scale == 0.0 { 1.0f32 } else { (((seed * 31 + i * 17 + 5) % 89) as f32 - 44.0) * scale };
            body.extend_from_slice(&v.to_le_bytes());
        }
        seed += 1;
        while body.len() % 32 != 0 { body.push(0); }
    };
    add_t("token_embd.weight", &[64, 8], 0.02);
    add_t("output_norm.weight", &[64], 0.0);
    add_t("output.weight", &[64, 8], 0.02);
    // DeltaNet layer 0: ssm_channels = 8 + 2*1*4 = 16, dt_rank = 2, dv = 4
    add_t("blk.0.attn_norm.weight", &[64], 0.0);
    add_t("blk.0.post_attention_norm.weight", &[64], 0.0);
    add_t("blk.0.attn_qkv.weight", &[64, 16], 0.01);
    add_t("blk.0.attn_gate.weight", &[64, 8], 0.01);
    add_t("blk.0.ssm_beta.weight", &[64, 2], 0.01);
    add_t("blk.0.ssm_alpha.weight", &[64, 2], 0.01);
    add_t("blk.0.ssm_dt.bias", &[2], 0.01);
    add_t("blk.0.ssm_a", &[2], 0.01);
    add_t("blk.0.ssm_conv1d.weight", &[3, 16], 0.01);
    add_t("blk.0.ssm_norm.weight", &[4], 0.0);
    add_t("blk.0.ssm_out.weight", &[8, 64], 0.01);
    add_t("blk.0.ffn_gate.weight", &[64, 64], 0.01);
    add_t("blk.0.ffn_up.weight", &[64, 64], 0.01);
    add_t("blk.0.ffn_down.weight", &[64, 64], 0.01);
    // Attention layer 1 (q_gate: attn_q out = 2*head_dim = 128)
    add_t("blk.1.attn_norm.weight", &[64], 0.0);
    add_t("blk.1.post_attention_norm.weight", &[64], 0.0);
    add_t("blk.1.attn_q_norm.weight", &[64], 0.0);
    add_t("blk.1.attn_k_norm.weight", &[64], 0.0);
    add_t("blk.1.attn_q.weight", &[64, 128], 0.01);
    add_t("blk.1.attn_k.weight", &[64, 64], 0.01);
    add_t("blk.1.attn_v.weight", &[64, 64], 0.01);
    add_t("blk.1.attn_output.weight", &[64, 64], 0.01);
    add_t("blk.1.ffn_gate.weight", &[64, 64], 0.01);
    add_t("blk.1.ffn_up.weight", &[64, 64], 0.01);
    add_t("blk.1.ffn_down.weight", &[64, 64], 0.01);
    let mut gg = Vec::new();
    gg.extend(b"GGUF");
    gg.extend(3u32.to_le_bytes());
    let n_tensors = 28u64;
    gg.extend(n_tensors.to_le_bytes());
    let n_kv = 14u64;
    gg.extend(n_kv.to_le_bytes());
    gg.extend(kvs);
    gg.extend(hdr);
    while gg.len() % 32 != 0 { gg.push(0); }
    gg.extend(body);
    std::fs::write(path, &gg).unwrap();
}


    #[test]
    fn minicpm5_selection_bias_does_not_change_expert_weights() {
        let route = select_experts(&[0.1, 0.8, 0.4], Some(&[1.0, 0.0, -0.2]), 2, 3.66);
        assert_eq!(route.iter().map(|(i, _)| *i).collect::<Vec<_>>(), vec![0, 1]);
        assert!((route[0].1 - 3.66 * 0.1 / 0.9).abs() < 1e-6);
        assert!((route[1].1 - 3.66 * 0.8 / 0.9).abs() < 1e-6);
        let plain = select_experts(&[0.1, 0.8, 0.4], None, 2, 0.0);
        assert_eq!(plain.iter().map(|(i, _)| *i).collect::<Vec<_>>(), vec![1, 2]);
    }

    fn w_str(b: &mut Vec<u8>, s: &str) { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); }

    fn tiny_adapter(tag: &str) -> std::path::PathBuf {
        let a: Vec<f32> = (0..8).map(|i| i as f32).collect();
        let w: Vec<f32> = (0..6).map(|i| 10.0 + i as f32).collect();
        adapter_file(tag, "blk.0.ffn_down_exps.weight", 4, 2, 3, &a, &w)
    }

    fn adapter_file(tag: &str, target: &str, in_dim: u64, rank: u64, out_dim: u64, a: &[f32], w: &[f32]) -> std::path::PathBuf {
        let (mut b, mut off) = (Vec::new(), 0u64);
        b.extend(b"GGUF");
        b.extend(3u32.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        w_str(&mut b, "adapter.lora.alpha");
        b.extend(6u32.to_le_bytes());
        b.extend(2.0f32.to_le_bytes());
        for (name, dims) in [(format!("{target}.lora_a"), [in_dim, rank, 1]), (format!("{target}.lora_b"), [rank, out_dim, 1])] {
            w_str(&mut b, &name);
            b.extend(3u32.to_le_bytes());
            for d in dims { b.extend(d.to_le_bytes()); }
            b.extend(0u32.to_le_bytes());  // F32
            b.extend(off.to_le_bytes());
            off += (dims[0] * dims[1] * dims[2] * 4).next_multiple_of(32);
        }
        while b.len() % 32 != 0 { b.push(0); }
        for t in [a, w] {
            b.extend(t.iter().flat_map(|f| f.to_le_bytes()));
            while b.len() % 32 != 0 { b.push(0); }
        }
        let p = std::env::temp_dir().join(format!("strata-lora-{}-{tag}.gguf", std::process::id()));
        std::fs::write(&p, &b).unwrap();
        p
    }

    /// A dense target is baked as W + m * B * A (needs `STRATA_MODEL`).
    #[test]
    fn dense_lora_is_baked() {
        let Some(m) = std::env::var_os("STRATA_MODEL").filter(|m| Path::new(m).exists()) else { return };
        let g = Gguf::open(Path::new(&m)).unwrap();
        // The first block that has it: the default model's blk.0 is DeltaNet, which has ssm_out instead.
        let name = &(0..g.tensors.len()).map(|i| format!("blk.{i}.attn_output.weight")).find(|n| g.tensors.contains_key(n)).unwrap();
        let (base, out_dim, in_dim) = { let m0 = Model::load(&g).unwrap(); let t = m0.w.get(name).unwrap(); (t.to_f32(), t.rows, t.cols) };
        let rank = 3;
        let a: Vec<f32> = (0..rank * in_dim).map(|i| ((i * 7 % 13) as f32 - 6.0) * 1e-3).collect();
        let b: Vec<f32> = (0..out_dim * rank).map(|i| ((i * 5 % 11) as f32 - 5.0) * 1e-2).collect();
        let p = adapter_file("dense", name, in_dim as u64, rank as u64, out_dim as u64, &a, &b);
        let lm = Model::load_with_lora(&g, &[(p.to_str().unwrap().to_string(), 0.5)]);
        std::fs::remove_file(&p).ok();
        let lm = lm.unwrap();
        let got = lm.w.get(name).unwrap().to_f32();
        // alpha 2, scale 0.5, rank 3
        let mult = 0.5 * 2.0 / rank as f32;
        for o in (0..out_dim).step_by(97) {
            for i in (0..in_dim).step_by(31) {
                let d: f32 = (0..rank).map(|r| b[o * rank + r] * a[r * in_dim + i]).sum();
                let want = base[o * in_dim + i] + mult * d;
                assert!((got[o * in_dim + i] - want).abs() <= 1e-5 * want.abs().max(1.0), "{o},{i}: {} vs {want}", got[o * in_dim + i]);
            }
        }
    }

    #[test]
    fn load_lora_adapter() {
        let p = tiny_adapter("parse");
        let l = load_lora(p.to_str().unwrap(), 0.5).unwrap();
        std::fs::remove_file(&p).ok();
        assert_eq!((l.scale, l.alpha), (0.5, 2.0));
        let e = &l.entries["blk.0.ffn_down_exps.weight"];
        assert_eq!((e.rank, e.in_dim, e.out_dim, e.n_expert), (2, 4, 3, 1));
        assert_eq!(e.a[0], (0..8).map(|i| i as f32).collect::<Vec<_>>());
        assert_eq!(e.b[0], (0..6).map(|i| 10.0 + i as f32).collect::<Vec<_>>());
    }

    /// A routed-expert adapter whose dimensions are not the base tensor's is refused (needs `STRATA_MODEL`, a MoE model).
    #[test]
    fn routed_expert_lora_dimensions_are_checked() {
        let Some(m) = std::env::var_os("STRATA_MODEL").filter(|m| Path::new(m).exists()) else { return };
        let g = Gguf::open(Path::new(&m)).unwrap();
        if !g.tensors.contains_key("blk.0.ffn_down_exps.weight") { return; }
        let p = tiny_adapter("dims");
        let r = Model::load_with_lora(&g, &[(p.to_str().unwrap().to_string(), 1.0)]);
        std::fs::remove_file(&p).ok();
        let e = format!("{:#}", r.err().expect("a 3x4 adapter on the expert down matrix must be refused"));
        assert!(e.contains("blk.0.ffn_down_exps.weight") && e.contains("adapter is 3x4"), "{e}");
    }

    #[test]
    fn load_eagle3_aux_config() {
        let (mut hdr, mut off) = (Vec::new(), 0u64);
        let push_tensor = |h: &mut Vec<u8>, body: &mut Vec<u8>, off: &mut u64, name: &str, dims: &[u64], ty: u32, data: &[u8]| {
            w_str(h, name);
            h.extend((dims.len() as u32).to_le_bytes());
            for &d in dims { h.extend(d.to_le_bytes()); }
            h.extend(ty.to_le_bytes());
            h.extend((*off).to_le_bytes());
            body.extend_from_slice(data);
            let pad = (32 - data.len() % 32) % 32;
            body.extend(std::iter::repeat_n(0u8, pad));
            *off += (data.len() + pad) as u64;
        };
        let mut body = Vec::new();
        let mut kvs = Vec::new();
        let add_u32 = |b: &mut Vec<u8>, k: &str, v: u32| { w_str(b, k); b.extend(4u32.to_le_bytes()); b.extend(v.to_le_bytes()); };
        let add_f32 = |b: &mut Vec<u8>, k: &str, v: f32| { w_str(b, k); b.extend(6u32.to_le_bytes()); b.extend(v.to_le_bytes()); };
        let add_str = |b: &mut Vec<u8>, k: &str, v: &str| { w_str(b, k); b.extend(8u32.to_le_bytes()); w_str(b, v); };
        // Build tiny target GGUF (`qwen3moe` with 1 layer, embd=4, n_vocab=8, nh=2, nkv=1, hd=2)
        add_str(&mut kvs, "general.architecture", "qwen3moe");
        add_u32(&mut kvs, "qwen3moe.block_count", 1);
        add_u32(&mut kvs, "qwen3moe.embedding_length", 4);
        add_u32(&mut kvs, "qwen3moe.attention.head_count", 2);
        add_u32(&mut kvs, "qwen3moe.attention.head_count_kv", 1);
        add_f32(&mut kvs, "qwen3moe.attention.layer_norm_rms_epsilon", 1e-6);
        let z4 = vec![0u8; 4 * 4];
        let z4x8 = vec![0u8; 32 * 4];
        push_tensor(&mut hdr, &mut body, &mut off, "token_embd.weight", &[4, 8], 0, &z4x8);
        push_tensor(&mut hdr, &mut body, &mut off, "output_norm.weight", &[4], 0, &z4);
        push_tensor(&mut hdr, &mut body, &mut off, "blk.0.attn_norm.weight", &[4], 0, &z4);
        let mut tgt = Vec::new();
        tgt.extend(b"GGUF");
        tgt.extend(3u32.to_le_bytes());
        tgt.extend(3u64.to_le_bytes());
        tgt.extend(6u64.to_le_bytes());
        tgt.extend(kvs);
        tgt.extend(hdr);
        while tgt.len() % 32 != 0 { tgt.push(0); }
        tgt.extend(body);

        // Build tiny EAGLE3 aux GGUF (`draft_vocab=3`, draft `heads=2x4`, `kv=1`, `ff=6`, `d2t` relative `[0, 0, 5]` -> abs `[0, 1, 7]`)
        let (mut ahdr, mut abody, mut aoff) = (Vec::new(), Vec::new(), 0u64);
        let mut akvs = Vec::new();
        add_str(&mut akvs, "general.architecture", "eagle3");
        add_u32(&mut akvs, "eagle3.attention.head_count", 2);
        add_f32(&mut akvs, "eagle3.rope.freq_base", 1000000.0);
        w_str(&mut akvs, "eagle3.target_layers");
        akvs.extend(9u32.to_le_bytes());
        akvs.extend(5u32.to_le_bytes());
        akvs.extend(3u64.to_le_bytes());
        for v in [0i32, 0, 0] { akvs.extend(v.to_le_bytes()); }
        let fc_d = vec![0u8; 12 * 4 * 4];
        let norm_d = vec![0u8; 4 * 4];
        let qk_d = vec![0u8; 8 * 8 * 4];
        let kv_d = vec![0u8; 8 * 4 * 4];
        let o_d = vec![0u8; 8 * 4 * 4];
        let ff_d = vec![0u8; 4 * 6 * 4];
        let out_d = vec![0u8; 4 * 3 * 4];
        let d2t_d: Vec<u8> = [0i64, 0, 5].into_iter().flat_map(|v| v.to_le_bytes()).collect();
        push_tensor(&mut ahdr, &mut abody, &mut aoff, "fc.weight", &[12, 4], 0, &fc_d);
        push_tensor(&mut ahdr, &mut abody, &mut aoff, "output.weight", &[4, 3], 0, &out_d);
        push_tensor(&mut ahdr, &mut abody, &mut aoff, "output_norm.weight", &[4], 0, &norm_d);
        push_tensor(&mut ahdr, &mut abody, &mut aoff, "blk.0.attn_norm.weight", &[4], 0, &norm_d);
        push_tensor(&mut ahdr, &mut abody, &mut aoff, "blk.0.attn_norm_2.weight", &[4], 0, &norm_d);
        push_tensor(&mut ahdr, &mut abody, &mut aoff, "blk.0.ffn_norm.weight", &[4], 0, &norm_d);
        push_tensor(&mut ahdr, &mut abody, &mut aoff, "blk.0.attn_q.weight", &[8, 8], 0, &qk_d);
        push_tensor(&mut ahdr, &mut abody, &mut aoff, "blk.0.attn_k.weight", &[8, 4], 0, &kv_d);
        push_tensor(&mut ahdr, &mut abody, &mut aoff, "blk.0.attn_v.weight", &[8, 4], 0, &kv_d);
        push_tensor(&mut ahdr, &mut abody, &mut aoff, "blk.0.attn_output.weight", &[8, 4], 0, &o_d);
        push_tensor(&mut ahdr, &mut abody, &mut aoff, "blk.0.ffn_gate.weight", &[4, 6], 0, &ff_d);
        push_tensor(&mut ahdr, &mut abody, &mut aoff, "blk.0.ffn_up.weight", &[4, 6], 0, &ff_d);
        push_tensor(&mut ahdr, &mut abody, &mut aoff, "blk.0.ffn_down.weight", &[6, 4], 0, &ff_d);
        push_tensor(&mut ahdr, &mut abody, &mut aoff, "d2t", &[3], 27, &d2t_d);
        let mut aux = Vec::new();
        aux.extend(b"GGUF");
        aux.extend(3u32.to_le_bytes());
        aux.extend(14u64.to_le_bytes());
        aux.extend(4u64.to_le_bytes());
        aux.extend(akvs);
        aux.extend(ahdr);
        while aux.len() % 32 != 0 { aux.push(0); }
        aux.extend(abody);

        let pt = std::env::temp_dir().join(format!("strata-e3-tgt-{}.gguf", std::process::id()));
        let pa = std::env::temp_dir().join(format!("strata-e3-aux-{}.gguf", std::process::id()));
        std::fs::write(&pt, &tgt).unwrap();
        std::fs::write(&pa, &aux).unwrap();
        let gt = Gguf::open(&pt).unwrap();
        let ga = Gguf::open(&pa).unwrap();
        let m = Model::load_with_aux(&gt, Some(&ga), &[]).unwrap();
        std::fs::remove_file(&pt).ok();
        std::fs::remove_file(&pa).ok();
        let ec = m.cfg.eagle3.as_ref().expect("eagle3 config loaded");
        assert_eq!(m.cfg.n_nextn, 1);
        assert_eq!((ec.n_head, ec.head_dim, ec.n_head_kv, ec.n_ff, ec.draft_vocab), (2, 4, 1, 6, 3));
        assert_eq!(ec.d2t, vec![0, 1, 7]);
    }

    #[test]
    fn eagle3_safetensors_auto_converts_and_loads() {
        let dir = std::env::temp_dir().join(format!("strata-e3-st-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        // Build tiny target GGUF (`qwen3moe` 1 layer, embd=4, n_vocab=8, nh=2, nkv=1, hd=2)
        let (mut hdr, mut body, mut off) = (Vec::new(), Vec::new(), 0u64);
        let push_tensor = |h: &mut Vec<u8>, b: &mut Vec<u8>, o: &mut u64, name: &str, dims: &[u64], ty: u32, data: &[u8]| {
            w_str(h, name);
            h.extend((dims.len() as u32).to_le_bytes());
            for &d in dims { h.extend(d.to_le_bytes()); }
            h.extend(ty.to_le_bytes());
            h.extend((*o).to_le_bytes());
            b.extend_from_slice(data);
            let pad = (32 - data.len() % 32) % 32;
            b.extend(std::iter::repeat_n(0u8, pad));
            *o += (data.len() + pad) as u64;
        };
        let mut kvs = Vec::new();
        let add_u32 = |b: &mut Vec<u8>, k: &str, v: u32| { w_str(b, k); b.extend(4u32.to_le_bytes()); b.extend(v.to_le_bytes()); };
        let add_f32 = |b: &mut Vec<u8>, k: &str, v: f32| { w_str(b, k); b.extend(6u32.to_le_bytes()); b.extend(v.to_le_bytes()); };
        let add_str = |b: &mut Vec<u8>, k: &str, v: &str| { w_str(b, k); b.extend(8u32.to_le_bytes()); w_str(b, v); };
        add_str(&mut kvs, "general.architecture", "qwen3moe");
        add_u32(&mut kvs, "qwen3moe.block_count", 1);
        add_u32(&mut kvs, "qwen3moe.embedding_length", 4);
        add_u32(&mut kvs, "qwen3moe.attention.head_count", 2);
        add_u32(&mut kvs, "qwen3moe.attention.head_count_kv", 1);
        add_f32(&mut kvs, "qwen3moe.attention.layer_norm_rms_epsilon", 1e-6);
        let z4 = vec![0u8; 4 * 4];
        let z4x8 = vec![0u8; 32 * 4];
        push_tensor(&mut hdr, &mut body, &mut off, "token_embd.weight", &[4, 8], 0, &z4x8);
        push_tensor(&mut hdr, &mut body, &mut off, "output_norm.weight", &[4], 0, &z4);
        push_tensor(&mut hdr, &mut body, &mut off, "blk.0.attn_norm.weight", &[4], 0, &z4);
        let mut tgt = Vec::new();
        tgt.extend(b"GGUF");
        tgt.extend(3u32.to_le_bytes());
        tgt.extend(3u64.to_le_bytes());
        tgt.extend(6u64.to_le_bytes());
        tgt.extend(kvs);
        tgt.extend(hdr);
        while tgt.len() % 32 != 0 { tgt.push(0); }
        tgt.extend(body);
        let pt = dir.join("target.gguf");
        std::fs::write(&pt, &tgt).unwrap();

        // Build synthetic HuggingFace EAGLE3 `config.json` + `model.safetensors`
        let cfg_path = dir.join("config.json");
        std::fs::write(
            &cfg_path,
            r#"{
                "hidden_size": 4,
                "intermediate_size": 6,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 4,
                "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0,
                "norm_before_residual": false,
                "draft_vocab_size": 3,
                "eagle_aux_hidden_state_layer_ids": [0, 0, 0]
            }"#,
        ).unwrap();

        let d2t_bytes: Vec<u8> = [0i64, 0, 5].into_iter().flat_map(|v| v.to_le_bytes()).collect();
        let st_specs: Vec<(&str, &str, Vec<u64>, Vec<u8>)> = vec![
            ("fc.weight", "BF16", vec![4, 12], vec![0u8; 4 * 12 * 2]),
            ("midlayer.input_layernorm.weight", "BF16", vec![4], vec![0u8; 4 * 2]),
            ("midlayer.hidden_norm.weight", "F32", vec![4], vec![0u8; 4 * 4]),
            ("midlayer.self_attn.q_proj.weight", "BF16", vec![8, 8], vec![0u8; 8 * 8 * 2]),
            ("midlayer.self_attn.k_proj.weight", "BF16", vec![4, 8], vec![0u8; 4 * 8 * 2]),
            ("midlayer.self_attn.v_proj.weight", "BF16", vec![4, 8], vec![0u8; 4 * 8 * 2]),
            ("midlayer.self_attn.o_proj.weight", "BF16", vec![4, 8], vec![0u8; 4 * 8 * 2]),
            ("midlayer.post_attention_layernorm.weight", "F32", vec![4], vec![0u8; 4 * 4]),
            ("midlayer.mlp.gate_proj.weight", "BF16", vec![6, 4], vec![0u8; 6 * 4 * 2]),
            ("midlayer.mlp.up_proj.weight", "BF16", vec![6, 4], vec![0u8; 6 * 4 * 2]),
            ("midlayer.mlp.down_proj.weight", "BF16", vec![4, 6], vec![0u8; 4 * 6 * 2]),
            ("norm.weight", "F32", vec![4], vec![0u8; 4 * 4]),
            ("lm_head.weight", "BF16", vec![3, 4], vec![0u8; 3 * 4 * 2]),
            ("d2t", "I64", vec![3], d2t_bytes),
        ];
        let mut st_hdr = serde_json::Map::new();
        let mut st_body = Vec::new();
        for (name, dt, shape, data) in st_specs {
            let start = st_body.len();
            st_body.extend_from_slice(&data);
            let end = st_body.len();
            st_hdr.insert(
                name.to_string(),
                serde_json::json!({"dtype": dt, "shape": shape, "data_offsets": [start, end]}),
            );
        }
        let hdr_bytes = serde_json::to_vec(&st_hdr).unwrap();
        let mut st_file = Vec::with_capacity(8 + hdr_bytes.len() + st_body.len());
        st_file.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        st_file.extend_from_slice(&hdr_bytes);
        st_file.extend_from_slice(&st_body);
        let st_path = dir.join("model.safetensors");
        std::fs::write(&st_path, &st_file).unwrap();

        let aux_gguf = dir.join("model.gguf");
        crate::gguf::convert_safetensors_eagle3_to_gguf(&st_path, &cfg_path, &aux_gguf, 48).unwrap();

        let gt = Gguf::open(&pt).unwrap();
        let ga = Gguf::open(&aux_gguf).unwrap();
        let m = Model::load_with_aux(&gt, Some(&ga), &[]).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        let ec = m.cfg.eagle3.as_ref().expect("eagle3 config loaded from converted safetensors");
        assert_eq!(m.cfg.n_nextn, 1);
        assert_eq!((ec.n_head, ec.head_dim, ec.n_head_kv, ec.n_ff, ec.draft_vocab), (2, 4, 1, 6, 3));
        assert_eq!(ec.d2t, vec![0, 1, 7]);
    }

    #[test]
    fn dflash_safetensors_auto_converts_and_loads() {
        let dir = std::env::temp_dir().join(format!("strata_dflash_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut kvs = Vec::new();
        let w_s = |b: &mut Vec<u8>, s: &str| { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); };
        let w_kv = |b: &mut Vec<u8>, k: &str, t: u32, p: &[u8]| { w_s(b, k); b.extend(t.to_le_bytes()); b.extend(p); };
        let s = |b: &mut Vec<u8>, k: &str, v: &str| { let mut p = Vec::new(); w_s(&mut p, v); w_kv(b, k, 8, &p); };
        s(&mut kvs, "general.architecture", "qwen3");
        w_kv(&mut kvs, "qwen3.block_count", 4, &1u32.to_le_bytes());
        w_kv(&mut kvs, "qwen3.embedding_length", 4, &32u32.to_le_bytes());
        w_kv(&mut kvs, "qwen3.attention.head_count", 4, &2u32.to_le_bytes());
        w_kv(&mut kvs, "qwen3.attention.head_count_kv", 4, &1u32.to_le_bytes());
        w_kv(&mut kvs, "qwen3.attention.key_length", 4, &16u32.to_le_bytes());
        w_kv(&mut kvs, "qwen3.attention.layer_norm_rms_epsilon", 6, &1e-6f32.to_le_bytes());
        let mut hdr = Vec::new();
        let mut body = Vec::new();
        for (name, dims, nb) in [
            ("token_embd.weight", vec![32u64, 4], 32 * 4 * 4),
            ("output_norm.weight", vec![32u64], 32 * 4),
            ("output.weight", vec![32u64, 4], 32 * 4 * 4),
        ] {
            w_s(&mut hdr, name);
            hdr.extend((dims.len() as u32).to_le_bytes());
            for d in dims { hdr.extend(d.to_le_bytes()); }
            hdr.extend(0u32.to_le_bytes());
            hdr.extend((body.len() as u64).to_le_bytes());
            body.resize(body.len() + nb, 0);
            while body.len() % 32 != 0 { body.push(0); }
        }
        let mut tgt = Vec::new();
        tgt.extend(b"GGUF");
        tgt.extend(3u32.to_le_bytes());
        tgt.extend(3u64.to_le_bytes());
        tgt.extend(7u64.to_le_bytes());
        tgt.extend(kvs);
        tgt.extend(hdr);
        while tgt.len() % 32 != 0 { tgt.push(0); }
        tgt.extend(body);
        let pt = dir.join("target.gguf");
        std::fs::write(&pt, &tgt).unwrap();

        let cfg_path = dir.join("config.json");
        std::fs::write(
            &cfg_path,
            r#"{
                "architectures": ["DFlashDraftModel"],
                "dflash_config": { "block_size": 16, "mask_token_id": 2, "target_layer_ids": [0] },
                "hidden_size": 32,
                "intermediate_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 16,
                "layer_types": ["sliding_attention", "full_attention"],
                "sliding_window": 4096,
                "rms_norm_eps": 1e-6,
                "rope_parameters": { "rope_theta": 10000000.0 }
            }"#,
        ).unwrap();

        let mut st_specs: Vec<(String, &str, Vec<u64>, Vec<u8>)> = vec![
            ("fc.weight".into(), "BF16", vec![32, 32], vec![0u8; 32 * 32 * 2]),
            ("hidden_norm.weight".into(), "BF16", vec![32], vec![0u8; 32 * 2]),
            ("norm.weight".into(), "BF16", vec![32], vec![0u8; 32 * 2]),
        ];
        for il in 0..2 {
            st_specs.push((format!("layers.{il}.input_layernorm.weight"), "BF16", vec![32], vec![0u8; 32 * 2]));
            st_specs.push((format!("layers.{il}.post_attention_layernorm.weight"), "BF16", vec![32], vec![0u8; 32 * 2]));
            st_specs.push((format!("layers.{il}.self_attn.q_norm.weight"), "BF16", vec![16], vec![0u8; 16 * 2]));
            st_specs.push((format!("layers.{il}.self_attn.k_norm.weight"), "BF16", vec![16], vec![0u8; 16 * 2]));
            st_specs.push((format!("layers.{il}.self_attn.q_proj.weight"), "BF16", vec![32, 32], vec![0u8; 32 * 32 * 2]));
            st_specs.push((format!("layers.{il}.self_attn.k_proj.weight"), "BF16", vec![16, 32], vec![0u8; 16 * 32 * 2]));
            st_specs.push((format!("layers.{il}.self_attn.v_proj.weight"), "BF16", vec![16, 32], vec![0u8; 16 * 32 * 2]));
            st_specs.push((format!("layers.{il}.self_attn.o_proj.weight"), "BF16", vec![32, 32], vec![0u8; 32 * 32 * 2]));
            st_specs.push((format!("layers.{il}.mlp.gate_proj.weight"), "BF16", vec![32, 32], vec![0u8; 32 * 32 * 2]));
            st_specs.push((format!("layers.{il}.mlp.up_proj.weight"), "BF16", vec![32, 32], vec![0u8; 32 * 32 * 2]));
            st_specs.push((format!("layers.{il}.mlp.down_proj.weight"), "BF16", vec![32, 32], vec![0u8; 32 * 32 * 2]));
        }
        let mut st_hdr = serde_json::Map::new();
        let mut st_body = Vec::new();
        for (name, dt, shape, data) in st_specs {
            let start = st_body.len();
            st_body.extend_from_slice(&data);
            st_hdr.insert(name, serde_json::json!({"dtype": dt, "shape": shape, "data_offsets": [start, st_body.len()]}));
        }
        let hdr_bytes = serde_json::to_vec(&st_hdr).unwrap();
        let mut st_file = Vec::with_capacity(8 + hdr_bytes.len() + st_body.len());
        st_file.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        st_file.extend_from_slice(&hdr_bytes);
        st_file.extend_from_slice(&st_body);
        let st_path = dir.join("model.safetensors");
        std::fs::write(&st_path, &st_file).unwrap();

        let aux_gguf = dir.join("model-dflash-q8_0.gguf");
        crate::gguf::convert_safetensors_dflash_to_gguf(&st_path, &cfg_path, &aux_gguf, 1).unwrap();
        let gt = Gguf::open(&pt).unwrap();
        let ga = Gguf::open(&aux_gguf).unwrap();
        let m = Model::load_with_aux(&gt, Some(&ga), &[]).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        let df = m.cfg.dflash.as_ref().expect("dflash config loaded");
        assert_eq!(m.cfg.n_nextn, 0);
        assert_eq!((df.n_layer, df.block_size, df.mask_token_id, df.n_embd, df.n_ff, df.n_head, df.n_head_kv, df.head_dim, df.sliding_window), (2, 16, 2, 32, 32, 2, 1, 16, 4096));
        assert_eq!(df.target_layer_ids, vec![0]);
        assert_eq!(df.layer_swa, vec![true, false]);
        // Metadata that disagrees with the tensors is refused before any GPU buffer is sized from it.
        crate::gpu_model::dflash_check(&m, df, "cuda").unwrap();
        for bad in [
            crate::config::DFlashConfig { n_ff: 16, ..df.clone() },
            crate::config::DFlashConfig { head_dim: 8, n_rot: 8, ..df.clone() },
            crate::config::DFlashConfig { n_embd: 16, ..df.clone() },
            crate::config::DFlashConfig { conv_kernel_size: 3, ..df.clone() },
            crate::config::DFlashConfig { mask_token_id: u32::MAX, ..df.clone() },
        ] {
            assert!(crate::gpu_model::dflash_check(&m, &bad, "cuda").is_err());
        }
    }

    #[test]
    fn load_llamacpp_dflash2_aux_gguf() {
        let dir = std::env::temp_dir().join(format!("rusting_strata_llamacpp_dflash_{}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).unwrap();

        let w_str = |b: &mut Vec<u8>, s: &str| {
            b.extend((s.len() as u64).to_le_bytes());
            b.extend(s.as_bytes());
        };
        let add_str = |b: &mut Vec<u8>, k: &str, v: &str| {
            w_str(b, k);
            b.extend(8u32.to_le_bytes()); // STRING
            w_str(b, v);
        };
        let add_u32 = |b: &mut Vec<u8>, k: &str, v: u32| {
            w_str(b, k);
            b.extend(4u32.to_le_bytes()); // UINT32
            b.extend(v.to_le_bytes());
        };
        let add_f32 = |b: &mut Vec<u8>, k: &str, v: f32| {
            w_str(b, k);
            b.extend(6u32.to_le_bytes()); // FLOAT32
            b.extend(v.to_le_bytes());
        };

        let pack_gguf = |kvs: Vec<u8>, nkv: u64, tensors: &[(&str, &[u64])]| -> Vec<u8> {
            let mut hdr = Vec::new();
            let mut body = Vec::new();
            for (name, dims) in tensors {
                let nb = 4 * dims.iter().product::<u64>() as usize;
                hdr.extend((name.len() as u64).to_le_bytes());
                hdr.extend(name.as_bytes());
                hdr.extend((dims.len() as u32).to_le_bytes());
                for d in *dims { hdr.extend(d.to_le_bytes()); }
                hdr.extend(0u32.to_le_bytes()); // F32
                hdr.extend((body.len() as u64).to_le_bytes());
                body.resize(body.len() + nb, 0);
                while body.len() % 32 != 0 { body.push(0); }
            }
            let mut out = Vec::new();
            out.extend(b"GGUF");
            out.extend(3u32.to_le_bytes());
            out.extend((tensors.len() as u64).to_le_bytes());
            out.extend(nkv.to_le_bytes());
            out.extend(kvs);
            out.extend(hdr);
            while out.len() % 32 != 0 { out.push(0); }
            out.extend(body);
            out
        };

        let mut tkvs = Vec::new();
        add_str(&mut tkvs, "general.architecture", "qwen3");
        add_u32(&mut tkvs, "qwen3.block_count", 2);
        add_u32(&mut tkvs, "qwen3.embedding_length", 32);
        add_u32(&mut tkvs, "qwen3.feed_forward_length", 32);
        add_u32(&mut tkvs, "qwen3.attention.head_count", 2);
        add_u32(&mut tkvs, "qwen3.attention.head_count_kv", 1);
        add_u32(&mut tkvs, "qwen3.attention.key_length", 16);
        add_f32(&mut tkvs, "qwen3.attention.layer_norm_rms_epsilon", 1e-6);
        let pt = dir.join("target.gguf");
        std::fs::write(&pt, pack_gguf(tkvs, 8, &[
            ("token_embd.weight", &[32, 64]),
            ("output_norm.weight", &[32]),
            ("output.weight", &[32, 64]),
        ])).unwrap();

        let mut akvs = Vec::new();
        add_str(&mut akvs, "general.architecture", "dflash");
        add_u32(&mut akvs, "dflash.block_count", 1);
        add_u32(&mut akvs, "dflash.block_size", 8);
        add_u32(&mut akvs, "dflash.embedding_length", 32);
        add_u32(&mut akvs, "dflash.feed_forward_length", 32);
        add_u32(&mut akvs, "dflash.attention.head_count", 2);
        add_u32(&mut akvs, "dflash.attention.head_count_kv", 1);
        add_u32(&mut akvs, "dflash.attention.key_length", 16);
        add_u32(&mut akvs, "dflash.attention.sliding_window", 2048);
        add_u32(&mut akvs, "dflash.conv_kernel_size", 2);
        add_u32(&mut akvs, "dflash.conv_group_size", 4);
        add_u32(&mut akvs, "dflash.selector_rank", 8);
        add_u32(&mut akvs, "dflash.selector_top_k", 4);
        add_u32(&mut akvs, "tokenizer.ggml.mask_token_id", 42);
        w_str(&mut akvs, "dflash.target_layers");
        akvs.extend(9u32.to_le_bytes()); // ARRAY
        akvs.extend(4u32.to_le_bytes()); // UINT32
        akvs.extend(2u64.to_le_bytes());
        akvs.extend(1u32.to_le_bytes());
        akvs.extend(2u32.to_le_bytes());

        let aux_gguf = dir.join("dflash2-llamacpp.gguf");
        std::fs::write(&aux_gguf, pack_gguf(akvs, 15, &[
            ("fc.weight", &[64, 32]),
            ("enc.output_norm.weight", &[32]),
            ("output_norm.weight", &[32]),
            ("selector_hidden.weight", &[32, 8]),
            ("selector_predecessor.weight", &[8, 64]),
            ("selector_successor.weight", &[8, 64]),
            ("blk.0.attn_conv_base", &[32, 2, 2]),
            ("blk.0.attn_conv_proj.weight", &[32, 32]),
            ("blk.0.ffn_conv_base", &[32, 2, 2]),
            ("blk.0.ffn_conv_proj.weight", &[32, 32]),
            ("blk.0.attn_norm.weight", &[32]),
            ("blk.0.ffn_norm.weight", &[32]),
            ("blk.0.attn_q_norm.weight", &[16]),
            ("blk.0.attn_k_norm.weight", &[16]),
            ("blk.0.attn_q.weight", &[32, 32]),
            ("blk.0.attn_k.weight", &[32, 16]),
            ("blk.0.attn_v.weight", &[32, 16]),
            ("blk.0.attn_output.weight", &[32, 32]),
            ("blk.0.ffn_gate.weight", &[32, 32]),
            ("blk.0.ffn_up.weight", &[32, 32]),
            ("blk.0.ffn_down.weight", &[32, 32]),
        ])).unwrap();

        let gt = Gguf::open(&pt).unwrap();
        let ga = Gguf::open(&aux_gguf).unwrap();
        let mut m = Model::load_with_aux(&gt, Some(&ga), &[]).unwrap();

        assert!(m.cfg.eagle3.is_none());
        assert_eq!(m.cfg.n_nextn, 0);
        let df = m.cfg.dflash.as_ref().expect("llamacpp dflash2 config loaded");
        assert_eq!(df.mask_token_id, 42);
        assert_eq!(df.target_layer_ids, vec![0, 1]);
        crate::gpu_model::dflash_check(&m, df, "cuda").unwrap();

        let name = "dflash.blk.0.ffn_gate.weight";
        let gate = m.w.get(name).unwrap();
        m.w.built.insert(name.into(), Tensor { ty: crate::quant::GgmlType::MXFP4, ..gate });
        let err = crate::gpu_model::dflash_check(&m, df, "cuda").unwrap_err().to_string();
        assert!(err.contains(name) && err.contains("MXFP4"), "{err}");

        // Same llama.cpp unprefixed DFlash2 draft must also override a target carrying a built-in MTP head (n_nextn > 0).
        let mut mtp_kvs = Vec::new();
        add_str(&mut mtp_kvs, "general.architecture", "qwen3");
        add_u32(&mut mtp_kvs, "qwen3.block_count", 3);
        add_u32(&mut mtp_kvs, "qwen3.nextn_predict_layers", 1);
        add_u32(&mut mtp_kvs, "qwen3.embedding_length", 32);
        add_u32(&mut mtp_kvs, "qwen3.feed_forward_length", 32);
        add_u32(&mut mtp_kvs, "qwen3.attention.head_count", 2);
        add_u32(&mut mtp_kvs, "qwen3.attention.head_count_kv", 1);
        add_u32(&mut mtp_kvs, "qwen3.attention.key_length", 16);
        add_f32(&mut mtp_kvs, "qwen3.attention.layer_norm_rms_epsilon", 1e-6);
        let pt_mtp = dir.join("target-mtp.gguf");
        std::fs::write(&pt_mtp, pack_gguf(mtp_kvs, 9, &[
            ("token_embd.weight", &[32, 64]),
            ("output_norm.weight", &[32]),
            ("output.weight", &[32, 64]),
        ])).unwrap();
        let gt_mtp = Gguf::open(&pt_mtp).unwrap();
        let m_mtp = Model::load_with_aux(&gt_mtp, Some(&ga), &[]).unwrap();

        assert_eq!(m_mtp.cfg.n_nextn, 0);
        assert!(m_mtp.cfg.dflash.is_some(), "llamacpp dflash2 must replace target MTP head");

        // An aux GGUF tagged general.architecture="dflash" without fc.weight (e.g. DSpark / incomplete file)
        // must not disable the target's built-in MTP head.
        let mut nofc_kvs = Vec::new();
        add_str(&mut nofc_kvs, "general.architecture", "dflash");
        let aux_nofc = dir.join("dflash-no-fc.gguf");
        std::fs::write(&aux_nofc, pack_gguf(nofc_kvs, 1, &[
            ("dspark_fuse.weight", &[32, 32]),
        ])).unwrap();
        let ga_nofc = Gguf::open(&aux_nofc).unwrap();
        let m_nofc = Model::load_with_aux(&gt_mtp, Some(&ga_nofc), &[]).unwrap();
        std::fs::remove_dir_all(&dir).ok();

        assert_eq!(m_nofc.cfg.n_nextn, 1, "aux without fc.weight must keep target MTP head");
        assert!(m_nofc.cfg.dflash.is_none());
    }

    #[test]
    fn sensenova_loop_mhc_cpu_matches_gpu() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if crate::cuda::kv_mode() != 0 { eprintln!("skipping: quantized KV caches change the numerics"); return; }
        let dir = std::env::temp_dir().join(format!("strata_snloop_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut kvs = Vec::new();
        let w_s = |b: &mut Vec<u8>, s: &str| { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); };
        let w_kv = |b: &mut Vec<u8>, k: &str, t: u32, p: &[u8]| { w_s(b, k); b.extend(t.to_le_bytes()); b.extend(p); };
        let s = |b: &mut Vec<u8>, k: &str, v: &str| { let mut p = Vec::new(); w_s(&mut p, v); w_kv(b, k, 8, &p); };
        s(&mut kvs, "general.architecture", "sensenova_loop");
        w_kv(&mut kvs, "sensenova_loop.block_count", 4, &4u32.to_le_bytes());
        w_kv(&mut kvs, "sensenova_loop.embedding_length", 4, &64u32.to_le_bytes());
        w_kv(&mut kvs, "sensenova_loop.feed_forward_length", 4, &64u32.to_le_bytes());
        w_kv(&mut kvs, "sensenova_loop.attention.head_count", 4, &1u32.to_le_bytes());
        w_kv(&mut kvs, "sensenova_loop.attention.head_count_kv", 4, &1u32.to_le_bytes());
        w_kv(&mut kvs, "sensenova_loop.attention.key_length", 4, &64u32.to_le_bytes());
        w_kv(&mut kvs, "sensenova_loop.attention.layer_norm_rms_epsilon", 6, &1e-6f32.to_le_bytes());
        w_kv(&mut kvs, "sensenova_loop.mhc.streams", 4, &2u32.to_le_bytes());
        // recurrent_layers = [false, false, false, false]
        w_s(&mut kvs, "sensenova_loop.attention.recurrent_layers");
        kvs.extend(9u32.to_le_bytes());
        kvs.extend(7u32.to_le_bytes());
        kvs.extend(4u64.to_le_bytes());
        kvs.extend([0u8, 0, 0, 0]);
        // mhc.layer_kinds = [1 (enter), 2 (leave), 1 (enter visit 2), 2 (leave visit 2)]
        w_s(&mut kvs, "sensenova_loop.mhc.layer_kinds");
        kvs.extend(9u32.to_le_bytes());
        kvs.extend(4u32.to_le_bytes());
        kvs.extend(4u64.to_le_bytes());
        for v in [1u32, 2, 1, 2] { kvs.extend(v.to_le_bytes()); }

        let mut hdr = Vec::new();
        let mut body = Vec::new();
        let mut seed = 1usize;
        let mut add_t = |name: &str, dims: &[u64], scale: f32| {
            w_s(&mut hdr, name);
            hdr.extend((dims.len() as u32).to_le_bytes());
            for &d in dims { hdr.extend(d.to_le_bytes()); }
            hdr.extend(0u32.to_le_bytes()); // F32
            hdr.extend((body.len() as u64).to_le_bytes());
            let n: usize = dims.iter().product::<u64>() as usize;
            for i in 0..n {
                let v = if scale == 0.0 {
                    1.0f32
                } else {
                    (((seed * 31 + i * 17 + 7) % 97) as f32 - 48.0) * scale
                };
                body.extend_from_slice(&v.to_le_bytes());
            }
            seed += 1;
            while body.len() % 32 != 0 { body.push(0); }
        };
        add_t("token_embd.weight", &[64, 8], 0.02);
        add_t("output_norm.weight", &[64], 0.0);
        add_t("output.weight", &[64, 8], 0.02);
        // Only physical layers 0 and 1 are stored in the GGUF; virtual layers 2 and 3 loop over 0 and 1!
        for il in 0..2 {
            add_t(&format!("blk.{il}.attn_norm.weight"), &[64], 0.0);
            add_t(&format!("blk.{il}.post_attention_norm.weight"), &[64], 0.0);
            add_t(&format!("blk.{il}.attn_q_norm.weight"), &[64], 0.0);
            add_t(&format!("blk.{il}.attn_k_norm.weight"), &[64], 0.0);
            add_t(&format!("blk.{il}.attn_q.weight"), &[64, 128], 0.01); // q_gate = true -> 2 * n_head * head_dim = 128
            add_t(&format!("blk.{il}.attn_k.weight"), &[64, 64], 0.01);
            add_t(&format!("blk.{il}.attn_v.weight"), &[64, 64], 0.01);
            add_t(&format!("blk.{il}.attn_output.weight"), &[64, 64], 0.01);
            add_t(&format!("blk.{il}.ffn_gate.weight"), &[64, 64], 0.01);
            add_t(&format!("blk.{il}.ffn_up.weight"), &[64, 64], 0.01);
            add_t(&format!("blk.{il}.ffn_down.weight"), &[64, 64], 0.01);
            add_t(&format!("blk.{il}.mhc_attn.weight"), &[128, 8], 0.01);
            add_t(&format!("blk.{il}.mhc_attn.bias"), &[8], 0.01);
            add_t(&format!("blk.{il}.mhc_ffn.weight"), &[128, 8], 0.01);
            add_t(&format!("blk.{il}.mhc_ffn.bias"), &[8], 0.01);
        }
        let n_tensors = 3 + 2 * 15;
        let mut gg = Vec::new();
        gg.extend(b"GGUF");
        gg.extend(3u32.to_le_bytes());
        gg.extend((n_tensors as u64).to_le_bytes());
        gg.extend(11u64.to_le_bytes());
        gg.extend(kvs);
        gg.extend(hdr);
        while gg.len() % 32 != 0 { gg.push(0); }
        gg.extend(body);
        let p = dir.join("snloop.gguf");
        std::fs::write(&p, &gg).unwrap();

        let g = Gguf::open(&p).unwrap();
        let m = Model::load(&g).unwrap();
        assert_eq!(m.cfg.phys_layer, vec![0, 1, 0, 1]);
        assert_eq!(m.cfg.mhc_streams, 2);

        let mut st = State::new(&m.cfg);
        let mut cpu_logits = Vec::new();
        for &tok in &[1u32, 3, 2, 4] {
            cpu_logits = m.step(&mut st, tok);
        }

        if let Ok(bk) = crate::backend::open(None, 0) {
            let mut gm = crate::gpu_model::GpuModel::load(&m, bk, 64, 0, 0, 0).unwrap();
            let mut gpu_logits = Vec::new();
            for &tok in &[1u32, 3, 2, 4] {
                gpu_logits = gm.step(tok).unwrap();
            }
            let max_err = cpu_logits.iter().zip(&gpu_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            crate::say!("sensenova_loop decode vs cpu max_err = {max_err}");
            assert!(max_err < 1e-2, "sensenova_loop CPU vs GPU decode max_err = {max_err} (cpu={cpu_logits:?}, gpu={gpu_logits:?})");

            if let Ok(bk2) = crate::backend::open(None, 0) {
                let mut gm_pf = crate::gpu_model::GpuModel::load(&m, bk2, 64, 64, 0, 0).unwrap();
                gm_pf.short = 2;
                let pf_logits = gm_pf.prefill(&[1u32, 3, 2, 4]).unwrap();
                let max_err_pf = cpu_logits.iter().zip(&pf_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let max_err_gpu = gpu_logits.iter().zip(&pf_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                crate::say!("sensenova_loop prefill vs cpu max_err = {max_err_pf}, prefill vs gpu_decode max_err = {max_err_gpu}");
                assert!(max_err_pf < 1e-2, "sensenova_loop CPU vs GPU chunked prefill max_err = {max_err_pf} (cpu={cpu_logits:?}, pf={pf_logits:?})");
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The fast CPU path adds a LoRA's delta at run time (`lora_add`), once per product in `mv` and in `mm`, as
    /// the baked weights would: W x + mult B (A x).
    #[test]
    fn runtime_lora_adds_the_baked_delta() {
        let path = std::env::temp_dir().join(format!("strata_runtime_lora_{}.gguf", std::process::id()));
        make_qwen3(&path, 0);
        let g = Gguf::open(&path).unwrap();
        let (a, b): (Vec<f32>, Vec<f32>) = ((0..128).map(|i| ((i * 7 % 13) as f32 - 6.0) * 0.05).collect(), (0..128).map(|i| ((i * 5 % 11) as f32 - 5.0) * 0.03).collect());
        let adapter = adapter_file("runtime_lora", "blk.0.ffn_down.weight", 64, 2, 64, &a, &b);
        let spec = [(adapter.display().to_string(), 1.0)];
        let (rt, plain) = (Model::load_with_matvec(&g, None, &spec, true).unwrap(), Model::load_with_matvec(&g, None, &[], true).unwrap());
        assert!(rt.w.lora_baked.is_empty() && rt.lora_rt.len() == 1, "the fast path must not bake");
        let mut baked = Model::load_with_matvec(&g, None, &spec, false).unwrap();
        assert!(baked.lora_rt.is_empty() && !baked.w.lora_baked.is_empty());
        baked.fast_matvec = true;
        let x: Vec<f32> = (0..64).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.01).collect();
        let (t, tp, tb) = (rt.t(0, "ffn_down.weight"), plain.t(0, "ffn_down.weight"), baked.t(0, "ffn_down.weight"));
        let want: Vec<f32> = baked.mv(&tb, &x).iter().zip(plain.mv(&tp, &x)).map(|(b, p)| b - p).collect();
        let xs = vec![x.clone(), x.clone()];
        for got in [rt.mv(&t, &x), rt.mm(&t, &xs, &OnceCell::new()).remove(1)] {
            let got: Vec<f32> = got.iter().zip(plain.mv(&tp, &x)).map(|(r, p)| r - p).collect();
            let d = got.iter().zip(&want).map(|(g, w)| (g - w).abs()).fold(0f32, f32::max);
            assert!(want.iter().any(|w| w.abs() > 1e-3) && d < 1e-4, "delta off by {d}: {got:?} vs {want:?}");
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn nvfp4_per_expert_scales_fail_at_load() {
        use crate::gguf::TensorInfo;
        let path = std::env::temp_dir().join(format!("strata_nvfp4_scales_{}.gguf", std::process::id()));
        make_qwen3(&path, 0);
        let mut g = Gguf::open(&path).unwrap();
        let scale = "blk.0.ffn_gate_exps.scale";
        let weight = "blk.0.ffn_gate_exps.weight";
        for (name, ty, dims) in [(weight, 40, vec![64, 1, 256]), (scale, 0, vec![256])] {
            g.tensors.insert(name.into(), TensorInfo { name: name.into(), dims, ty, offset: 0, file: 0 });
        }
        let err = Model::load(&g).err().unwrap().to_string();
        assert!(err.contains("NVFP4") && err.contains(scale), "{err}");
        g.tensors.get_mut(scale).unwrap().dims = vec![1];
        Model::load(&g).unwrap();
        drop(g);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn cpu_projection_modes() {
        use crate::quant::GgmlType::{F16, F32, Q8_0};
        let path = std::env::temp_dir().join(format!("strata_cpu_projection_{}.gguf", std::process::id()));
        make_qwen3(&path, 0);
        let g = Gguf::open(&path).unwrap();
        let adapter = tiny_adapter("cpu_projection");
        let model = Model::load_with_matvec(&g, Some(&g), &[(adapter.display().to_string(), 1.0)], true).unwrap();
        assert!(model.fast_matvec && model.draft_model.as_ref().unwrap().fast_matvec);
        assert_eq!(model.loras.len(), 1);
        assert!(!Model::load(&g).unwrap().fast_matvec);
        for (ty, cols) in [(F32, 256), (F16, 30), (Q8_0, 96), (Q8_0, 256), (Q8_0, 512), (Q8_0, 768)] {
            let rows = 8;
            let mut data = vec![0; rows * ty.row_bytes(cols as u64)];
            match ty {
                Q8_0 => for (i, b) in data.chunks_exact_mut(34).enumerate() {
                    b[..2].copy_from_slice(&half::f16::from_f32(0.025).to_le_bytes());
                    for (j, q) in b[2..].iter_mut().enumerate() { *q = ((i * 19 + j * 13) % 89) as u8; }
                },
                F16 => for b in data.chunks_exact_mut(2) { b.copy_from_slice(&half::f16::ONE.to_le_bytes()); },
                F32 => for b in data.chunks_exact_mut(4) { b.copy_from_slice(&1f32.to_le_bytes()); },
                _ => unreachable!(),
            }
            let t = Tensor { ty, cols, rows, data: &data, scale: 0.75 };
            let x: Vec<f32> = (0..cols).map(|i| ((i * 31 % 193) as f32 - 90.0) / 97.0).collect();
            let cache = OnceCell::new();
            let got = model.mv_cached(&t, &x, &cache);
            let mut reference = vec![0.0; rows];
            t.matvec(&x, &mut reference);
            // The integer path where `mv_cached` takes it: Q8_0 in whole 256-column blocks with AVX2, and in its own
            // 32-value blocks where the shared integer path is the default (no AVX2).
            if model.integer_kernel(&t).is_some() {
                assert!(cache.get().is_some());
                let up = Tensor { scale: 1.25, ..t };
                assert_eq!(model.mv_cached(&up, &x, &cache), model.mv(&up, &x));
                let peak = reference.iter().copied().map(f32::abs).fold(0.0, f32::max);
                for (a, b) in got.iter().zip(&reference) { assert!((a - b).abs() < 0.01 * peak); }
            } else {
                assert!(cache.get().is_none());
                for (a, b) in got.iter().zip(&reference) {
                    assert!((a - b).abs() <= 1e-5 * b.abs().max(1.0), "{ty:?}: {a} vs {b}");
                }
                let xs = vec![x.clone(), x.iter().rev().copied().collect()];
                let quantized = OnceCell::new();
                let batched = model.mm(&t, &xs, &quantized);
                assert!(quantized.get().is_none());
                for (y, x) in batched.iter().zip(&xs) {
                    assert_eq!(*y, model.mv(&t, x));
                }
            }
            let (e, h) = x.split_at(cols / 2);
            let streams = [h, e].concat();
            let expected = [model.mv(&t, &x), model.mv(&t, &[e, e].concat())].concat();
            assert_eq!(model.project_streams(&t, e, &streams), expected);
        }
        std::fs::remove_file(adapter).unwrap();
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn standalone_external_draft_model_spec_step_matches_greedy() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("strata_extdraft_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let pt = dir.join("target.gguf");
        let pd = dir.join("draft.gguf");
        make_qwen3(&pt, 0);
        make_qwen3(&pd, 0);

        let gt = Gguf::open(&pt).unwrap();
        let gd = Gguf::open(&pd).unwrap();
        let m = Model::load_with_aux(&gt, Some(&gd), &[]).unwrap();
        assert!(m.draft_model.is_some());

        if let Ok(bk1) = crate::backend::open(None, 0)
            && let Ok(bk2) = crate::backend::open(None, 0)
        {
            let mut gm_base = crate::gpu_model::GpuModel::load(&m, bk1, 64, 0, 0, 0).unwrap();
            let mut gm_spec = crate::gpu_model::GpuModel::load(&m, bk2, 64, 0, 0, 3).unwrap();
            assert!(gm_spec.has_ext_draft());

            let l_base = gm_base.prefill(&[1, 2]).unwrap();
            let l_spec = gm_spec.prefill(&[1, 2]).unwrap();
            let mut next_b = crate::ops::argmax(&l_base) as u32;
            let mut next_s = crate::ops::argmax(&l_spec) as u32;
            assert_eq!(next_b, next_s);

            let mut base_toks = Vec::new();
            for _ in 0..8 {
                base_toks.push(next_b);
                next_b = gm_base.step_greedy(next_b).unwrap();
            }
            let mut spec_toks = Vec::new();
            let mut smp = crate::ops::Sampler::greedy();
            let mut row = 0;
            while spec_toks.len() < 8 {
                let (toks, nx, rw) = gm_spec.spec_step(next_s, row, &mut smp).unwrap();
                spec_toks.extend_from_slice(&toks);
                next_s = nx;
                row = rw;
            }
            spec_toks.truncate(8);
            assert_eq!(base_toks, spec_toks);

            // Now test when external draft model has different weights (forces rejections and state rollbacks).
            let rejection_draft = dir.join("draft-rejection.gguf");
            make_qwen3(&rejection_draft, 42);
            let gd2 = Gguf::open(&rejection_draft).unwrap();
            let m2 = Model::load_with_aux(&gt, Some(&gd2), &[]).unwrap();
            if let Ok(bk3) = crate::backend::open(None, 0) {
                let mut gm_diff = crate::gpu_model::GpuModel::load(&m2, bk3, 64, 0, 0, 3).unwrap();
                let l_diff = gm_diff.prefill(&[1, 2]).unwrap();
                let mut next_d = crate::ops::argmax(&l_diff) as u32;
                let mut diff_toks = Vec::new();
                let mut row_d = 0;
                while diff_toks.len() < 8 {
                    let (toks, nx, rw) = gm_diff.spec_step(next_d, row_d, &mut smp).unwrap();
                    diff_toks.extend_from_slice(&toks);
                    next_d = nx;
                    row_d = rw;
                }
                diff_toks.truncate(8);
                assert_eq!(base_toks, diff_toks);
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn profiler_reports_cpu_cache_stats() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::klsb::experts::set_window_off_for_test(true);
        use crate::cpu_moe::klsb_test_util;
        use crate::quant::GgmlType;
        let dir = std::env::temp_dir().join(format!("strata-klsb-cache-prof-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.gguf");
        let kpath = dir.join("m.klsb");
        klsb_test_util::make_moe_gguf(&path, 256, 128, 4, GgmlType::Q4_0, 2, GgmlType::Q4_0, 2);
        let mut g = Gguf::open(&path).unwrap();
        klsb_test_util::write_klsb_for_q4(&kpath, &g, &["blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"]);
        g.attach_klsb(&kpath).unwrap();
        let m = Model::load_with_matvec(&g, None, &[], true).unwrap();
        klsb_prof::reset();
        let t = m.w.layer(0, "ffn_gate_exps.weight").unwrap();
        let e = t.expert(1, 4);
        let ks = m.klsb_slice(&e).unwrap();
        let len = e.rows * e.cols;
        g.klsb().unwrap().set_expert_cache(len * 2);
        let cold = crate::klsb::experts::Matrix::new(ks, len);
        assert!(!cold.admitted());
        crate::klsb::experts::fill_missing(std::iter::once(&cold));
        let warm = crate::klsb::experts::Matrix::new(ks, len);
        assert!(warm.admitted());
        crate::klsb::experts::fill_missing(std::iter::once(&warm));
        let _hit = crate::klsb::experts::Matrix::new(ks, len);
        let x: Vec<f32> = (0..e.cols).map(|i| ((i * 17 + 5) % 83) as f32 / 41.0 - 1.0).collect();
        let mut xb = vec![0f32; e.cols];
        crate::klsb::bf16_round_into(&x, &mut xb);
        let mut y = vec![0f32; 1];
        warm.dot(0, e.cols, &xb, e.cols, &[0], &mut y, e.scale);
        let s = klsb_cache_stats();
        assert_eq!(s.capacity_bytes, (len * 2) as u64);
        assert_eq!(s.resident_bytes, (len * 2) as u64);
        assert_eq!(s.misses, 2);
        assert_eq!(s.hits, 1);
        assert_eq!(s.admissions, 1);
        assert_eq!(s.admission_deferred, 1);
        assert_eq!(s.matrix_fills, 1);
        assert_eq!(s.matrix_fill_bytes, len as u64);
        let summary = klsb_prof_summary();
        assert!(summary.contains("cache hits=1 misses=2"), "{summary}");
        let dump = klsb_prof_dump();
        assert!(!dump.contains("cache_hits=na"), "{dump}");
        assert!(dump.contains("cache_hits=1 cache_misses=2"), "{dump}");
        assert!(dump.contains("matrix_fills=1"), "{dump}");
        crate::klsb::experts::set_window_off_for_test(false);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&kpath);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn klsb_dense_mm_matches_exact_matvec_bits() {
        use crate::cpu_moe::klsb_test_util;
        use crate::quant::GgmlType;
        let dir = std::env::temp_dir().join(format!("strata-klsb-dense-exact-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("dense.gguf");
        let kpath = dir.join("dense.klsb");
        klsb_test_util::make_moe_gguf(&path, 256, 128, 2, GgmlType::Q4_0, 2, GgmlType::Q4_0, 2);
        let mut g = Gguf::open(&path).unwrap();
        klsb_test_util::write_klsb_for_q4(&kpath, &g, &["blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"]);
        g.attach_klsb(&kpath).unwrap();
        let m = Model::load_with_matvec(&g, None, &[], true).unwrap();
        let t = m.w.layer(0, "ffn_gate_exps.weight").unwrap();
        let xs: Vec<Vec<f32>> = (0..5).map(|tk| (0..t.cols).map(|i| ((i * 17 + tk * 31 + 5) % 89) as f32 / 44.0 - 1.0).collect()).collect();
        let cell: OnceCell<Vec<Vec<Q8K>>> = OnceCell::new();
        let got = m.mm(&t, &xs, &cell);
        let ks = m.klsb_slice(&t).unwrap();
        for (tk, x) in xs.iter().enumerate() {
            let mut y = vec![0f32; t.rows];
            ks.exact_matvec(t.rows, t.cols, x, &mut y, t.scale);
            for r in 0..t.rows {
                assert_eq!(got[tk][r].to_bits(), y[r].to_bits(), "mm token {tk} row {r}");
            }
            let mv = m.mv_cached(&t, x, &OnceCell::new());
            assert_eq!(mv, y, "mv_cached token {tk}");
        }
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&kpath);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn klsb_moe_batch_prefill_matches_step_bits() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use crate::cpu_moe::klsb_test_util;
        use crate::quant::GgmlType;
        let dir = std::env::temp_dir().join(format!("strata-klsb-moe-batch-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("moe.gguf");
        let kpath = dir.join("moe.klsb");
        klsb_test_util::make_moe_gguf(&path, 256, 128, 4, GgmlType::Q4_0, 2, GgmlType::Q4_0, 2);
        let mut g = Gguf::open(&path).unwrap();
        klsb_test_util::write_klsb_for_q4(&kpath, &g, &["blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"]);
        g.attach_klsb(&kpath).unwrap();
        let m = Model::load_with_matvec(&g, None, &[], true).unwrap();
        let hs: Vec<Vec<f32>> = (0..7).map(|t| (0..256).map(|i| ((i * 13 + t * 29 + 1) % 83) as f32 / 41.0 - 1.0).collect()).collect();
        let batch = m.moe_batch(0, &hs);
        let step: Vec<Vec<f32>> = hs.iter().map(|h| m.moe(0, h)).collect();
        assert_eq!(batch.len(), step.len());
        for t in 0..hs.len() {
            for i in 0..256 {
                assert_eq!(batch[t][i].to_bits(), step[t][i].to_bits(), "moe_batch token {t} dim {i}");
            }
        }
        let (gate, up, down) = (m.w.layer(0, "ffn_gate_exps.weight").unwrap(), m.w.layer(0, "ffn_up_exps.weight").unwrap(), m.w.layer(0, "ffn_down_exps.weight").unwrap());
        for h in &hs {
            let got = m.routed_experts(0, h);
            let route = m.route(0, h);
            let mut want = vec![0f32; 256];
            for &(e, w) in &route {
                let o = m.ffn(0, &gate.expert(e, 4), &up.expert(e, 4), &down.expert(e, 4), "ffn_down_exps.weight", Some(e), h);
                for (a, b) in want.iter_mut().zip(&o) { *a += w * b; }
            }
            assert_eq!(got, want, "routed_experts exact path bits");
        }
        let toks = [1u32, 2, 3, 4, 5];
        let mut sb = State::new(&m.cfg);
        let logits_b = m.prefill(&mut sb, &toks, &mut |_| {});
        let mut ss = State::new(&m.cfg);
        let mut logits_s = Vec::new();
        for &tk in &toks { logits_s = m.step(&mut ss, tk); }
        assert_eq!(sb.pos, ss.pos);
        for i in 0..logits_b.len() {
            assert_eq!(logits_b[i].to_bits(), logits_s[i].to_bits(), "prefill logits[{i}]");
        }
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&kpath);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Fidelity (EXACTNESS.md §2.6, Pass 57): a native BF16 GGUF run through the canonical
    /// BF16 source adapters is bit-identical to the same weights as Q4_0 + KLSB sidecar —
    /// same token sequence, same logits at every position, same KV state. Zero KLD against
    /// the pinned RS-BF16-canonical reference by construction and here by test.
    #[test]
    fn bf16_canonical_matches_klsb_logits_every_position() {
        use crate::cpu_moe::klsb_test_util;
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap();
        let dir = std::env::temp_dir().join(format!("strata-fidelity-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (bf16_path, q4_path, klsb_path) = klsb_test_util::make_fidelity_pair(&dir);
        let mut gq = Gguf::open(&q4_path).unwrap();
        gq.attach_klsb(&klsb_path).unwrap();
        let mq = Model::load_with_matvec(&gq, None, &[], true).unwrap();
        let gb = Gguf::open(&bf16_path).unwrap();
        let had = std::env::var_os("STRATA_CANONICAL_BF16");
        // SAFETY: serialized by PREFILL_ENV_LOCK; restored below.
        unsafe { std::env::set_var("STRATA_CANONICAL_BF16", "1") };
        let mb = Model::load_with_matvec(&gb, None, &[], true).unwrap();
        assert!(mb.canonical_bf16_tensor(&mb.w.get("blk.0.attn_q.weight").unwrap()), "BF16 fixture tensors must take the canonical path");
        let run = |m: &Model| -> (Vec<Vec<f32>>, Vec<u32>, Vec<u32>, Vec<u32>) {
            let mut st = State::new(&m.cfg);
            let prompt = [1u32, 5, 9, 2, 7, 3, 11, 4];
            let mut outs = Vec::new();
            for &tk in &prompt { outs.push(m.step(&mut st, tk)); }
            let mut toks = Vec::new();
            for _ in 0..16 {
                let t = crate::ops::argmax(outs.last().unwrap()) as u32;
                toks.push(t);
                outs.push(m.step(&mut st, t));
            }
            let (mut kk, mut vv) = (Vec::new(), Vec::new());
            for ls in &st.layers {
                if let LayerState::Attn { k, v, .. } = ls {
                    kk.extend(k.iter().map(|x| x.to_bits()));
                    vv.extend(v.iter().map(|x| x.to_bits()));
                }
            }
            (outs, toks, kk, vv)
        };
        let (lq, tq, kq, vq) = run(&mq);
        let (lb, tb, kb, vb) = run(&mb);
        match had {
            Some(v) => unsafe { std::env::set_var("STRATA_CANONICAL_BF16", v) },
            None => unsafe { std::env::remove_var("STRATA_CANONICAL_BF16") },
        }
        assert_eq!(tq, tb, "greedy token streams diverge: BF16-canonical vs KLSB");
        assert_eq!(lq.len(), lb.len());
        for (s, (a, b)) in lq.iter().zip(&lb).enumerate() {
            assert_eq!(a.len(), b.len(), "logits len at position {s}");
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                assert_eq!(x.to_bits(), y.to_bits(), "logits pos {s} [{i}]: klsb={x} bf16={y}");
            }
        }
        assert_eq!(kq, kb, "KV K state bits diverge");
        assert_eq!(vq, vb, "KV V state bits diverge");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore]
    fn bench_klsb_dense_exact() {
        use crate::cpu_moe::klsb_test_util;
        use crate::quant::GgmlType;
        let dir = std::env::temp_dir().join(format!("strata-klsb-dense-bench-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (n_embd, n_ff, n_expert) = (2048usize, 1024usize, 8usize);
        let path = dir.join("dense.gguf");
        let kpath = dir.join("dense.klsb");
        klsb_test_util::make_moe_gguf(&path, n_embd, n_ff, n_expert, GgmlType::Q4_0, 2, GgmlType::Q4_0, 2);
        let mut g = Gguf::open(&path).unwrap();
        klsb_test_util::write_klsb_for_q4(&kpath, &g, &["blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"]);
        g.attach_klsb(&kpath).unwrap();
        let m = Model::load(&g).unwrap();
        let t = m.w.layer(0, "ffn_gate_exps.weight").unwrap();
        assert_eq!((t.rows, t.cols), (n_ff * n_expert, n_embd));
        let threads = rayon::current_num_threads();
        let x: Vec<f32> = (0..n_embd).map(|i| ((i * 19 + 7) % 101) as f32 / 50.0 - 1.0).collect();
        let xs: Vec<Vec<f32>> = (0..13).map(|tk| (0..n_embd).map(|i| ((i * 19 + tk * 43 + 7) % 101) as f32 / 50.0 - 1.0).collect()).collect();
        let cell: OnceCell<Vec<Q8K>> = OnceCell::new();
        let mm_cell: OnceCell<Vec<Vec<Q8K>>> = OnceCell::new();
        let _ = m.mv_cached(&t, &x, &cell);
        let _ = m.mm(&t, &xs, &mm_cell);
        let reps: usize = std::env::var("KLSB_BENCH_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(10);
        let t0 = std::time::Instant::now();
        for _ in 0..reps { std::hint::black_box(m.mv_cached(&t, &x, &OnceCell::new())); }
        let dt = t0.elapsed();
        let elems = reps as f64 * t.rows as f64 * t.cols as f64;
        println!("bench dense mv(8192x2048): threads={threads} reps={reps} per-call={:.3} ms elems/s={:.3}G",
            dt.as_secs_f64() * 1e3 / reps as f64, elems / dt.as_secs_f64() / 1e9);
        let reps_mm: usize = std::env::var("KLSB_BENCH_MM_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
        let t0 = std::time::Instant::now();
        for _ in 0..reps_mm { std::hint::black_box(m.mm(&t, &xs, &OnceCell::new())); }
        let dt = t0.elapsed();
        let elems = reps_mm as f64 * xs.len() as f64 * t.rows as f64 * t.cols as f64;
        println!("bench dense mm(13x8192x2048): threads={threads} reps={reps_mm} per-call={:.3} ms elems/s={:.3}G per-token={:.3} ms",
            dt.as_secs_f64() * 1e3 / reps_mm as f64, elems / dt.as_secs_f64() / 1e9, dt.as_secs_f64() * 1e3 / reps_mm as f64 / xs.len() as f64);
        if klsb_prof::enabled() { klsb_prof::print(); }
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&kpath);
        let _ = std::fs::remove_dir_all(&dir);
    }
    struct Fx {
        kvs: Vec<u8>,
        n_kv: u64,
        hdr: Vec<u8>,
        body: Vec<u8>,
        n_tensors: u64,
        seed: usize,
    }

    impl Fx {
        fn new(arch: &str) -> Fx {
            let mut f = Fx { kvs: Vec::new(), n_kv: 0, hdr: Vec::new(), body: Vec::new(), n_tensors: 0, seed: 1 };
            f.s("general.architecture", arch);
            f
        }
        fn kv(&mut self, k: &str, ty: u32, p: &[u8]) {
            w_str(&mut self.kvs, k);
            self.kvs.extend(ty.to_le_bytes());
            self.kvs.extend_from_slice(p);
            self.n_kv += 1;
        }
        fn s(&mut self, k: &str, v: &str) {
            let mut p = Vec::new();
            w_str(&mut p, v);
            self.kv(k, 8, &p);
        }
        fn u32(&mut self, k: &str, v: u32) { self.kv(k, 4, &v.to_le_bytes()); }
        fn f32(&mut self, k: &str, v: f32) { self.kv(k, 6, &v.to_le_bytes()); }
        fn arr_str(&mut self, k: &str, vs: &[&str]) {
            let mut p = Vec::new();
            p.extend(8u32.to_le_bytes());
            p.extend((vs.len() as u64).to_le_bytes());
            for v in vs { w_str(&mut p, v); }
            self.kv(k, 9, &p);
        }
        fn arr_u64(&mut self, k: &str, vs: &[u64]) {
            let mut p = Vec::new();
            p.extend(10u32.to_le_bytes());
            p.extend((vs.len() as u64).to_le_bytes());
            for &v in vs { p.extend(v.to_le_bytes()); }
            self.kv(k, 9, &p);
        }
        fn arr_bool(&mut self, k: &str, vs: &[bool]) {
            let mut p = Vec::new();
            p.extend(7u32.to_le_bytes());
            p.extend((vs.len() as u64).to_le_bytes());
            p.extend(vs.iter().map(|&v| u8::from(v)));
            self.kv(k, 9, &p);
        }
        fn raw_t(&mut self, name: &str, dims: &[u64], ty: u32, data: &[u8]) {
            w_str(&mut self.hdr, name);
            self.hdr.extend((dims.len() as u32).to_le_bytes());
            for &d in dims { self.hdr.extend(d.to_le_bytes()); }
            self.hdr.extend(ty.to_le_bytes());
            self.hdr.extend((self.body.len() as u64).to_le_bytes());
            self.body.extend_from_slice(data);
            self.n_tensors += 1;
            while self.body.len() % 32 != 0 { self.body.push(0); }
        }
        fn t(&mut self, name: &str, dims: &[u64], scale: f32) {
            w_str(&mut self.hdr, name);
            self.hdr.extend((dims.len() as u32).to_le_bytes());
            for &d in dims { self.hdr.extend(d.to_le_bytes()); }
            self.hdr.extend(0u32.to_le_bytes());
            self.hdr.extend((self.body.len() as u64).to_le_bytes());
            let n: usize = dims.iter().product::<u64>() as usize;
            for i in 0..n {
                let v = if scale == 0.0 { 1.0f32 } else { (((self.seed * 37 + i * 19 + 5) % 101) as f32 - 51.0) * scale };
                self.body.extend_from_slice(&v.to_le_bytes());
            }
            self.seed += 1;
            self.n_tensors += 1;
            while self.body.len() % 32 != 0 { self.body.push(0); }
        }
        fn write(self, path: &Path) {
            let mut gg = Vec::new();
            gg.extend(b"GGUF");
            gg.extend(3u32.to_le_bytes());
            gg.extend(self.n_tensors.to_le_bytes());
            gg.extend(self.n_kv.to_le_bytes());
            gg.extend(self.kvs);
            gg.extend(self.hdr);
            while gg.len() % 32 != 0 { gg.push(0); }
            gg.extend(self.body);
            std::fs::write(path, &gg).unwrap();
        }
    }

    /// Tiny qwen4exp: 4 layers (Delta, Attn, Delta, Attn), 2 PLE layers (1 and 2, one Attn and one Delta),
    /// hyper-connections hc_n=2, a QSA indexer on the attention layers, and mhc_streams metadata > 0.
    pub(crate) fn make_qwen4exp_fixture(path: &Path) {
        make_qwen4exp_ple_fixture(path, 4, 2, 2, &[true, false, true, false], &[1, 2]);
    }

    /// Tiny qwen4exp with routed experts (GPU PLE path requires hyper-connections with MoE layers).
    pub(crate) fn make_qwen4exp_gpu_fixture(path: &Path) {
        make_qwen4exp_ple_fixture_opts(path, 4, 2, 2, &[true, false, true, false], &[1, 2],
            PleFixtureOpts { moe: true, ..Default::default() });
    }

    #[derive(Default)]
    struct PleFixtureOpts {
        vocab: Option<[u64; 2]>,
        offsets: Option<[u64; 2]>,
        rows: Option<u64>,
        compressed_vocab_size: Option<u32>,
        tokenizer: bool,
        stored_map: Option<Vec<u64>>,
        real_file_type: bool,
        moe: bool,
        ple_q4: bool,
    }

    fn make_qwen4exp_ple_fixture(path: &Path, n_layer: usize, hc_n: usize, mhc_streams: usize, recurrent: &[bool], ple_layers: &[usize]) {
        make_qwen4exp_ple_fixture_opts(path, n_layer, hc_n, mhc_streams, recurrent, ple_layers, PleFixtureOpts::default());
    }

    fn make_qwen4exp_ple_fixture_opts(
        path: &Path, n_layer: usize, hc_n: usize, mhc_streams: usize, recurrent: &[bool], ple_layers: &[usize],
        opts: PleFixtureOpts,
    ) {
        let d = 64 * hc_n;
        let du = d as u64;
        let hc_rank = if opts.moe { 64u64 } else { 8u64 };
        let mut f = Fx::new("qwen4exp");
        if opts.real_file_type { f.u32("general.file_type", 15); }
        f.u32("qwen4exp.block_count", n_layer as u32);
        f.u32("qwen4exp.embedding_length", 64);
        f.u32("qwen4exp.feed_forward_length", 64);
        f.u32("qwen4exp.attention.head_count", 1);
        f.u32("qwen4exp.attention.head_count_kv", 1);
        f.u32("qwen4exp.attention.key_length", 64);
        f.f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
        f.arr_bool("qwen4exp.attention.recurrent_layers", recurrent);
        let (ssm_inner, ssm_state, ssm_group, ssm_rank): (u64, u64, u64, u64) = if opts.moe { (128, 32, 1, 2) } else { (8, 4, 1, 2) };
        let ssm_channels = (ssm_inner + 2 * ssm_group * ssm_state) as usize;
        let ssm_dv = (ssm_inner / ssm_rank) as usize;
        f.u32("qwen4exp.ssm.inner_size", ssm_inner as u32);
        f.u32("qwen4exp.ssm.state_size", ssm_state as u32);
        f.u32("qwen4exp.ssm.group_count", ssm_group as u32);
        f.u32("qwen4exp.ssm.time_step_rank", ssm_rank as u32);
        f.u32("qwen4exp.ssm.conv_kernel", 3);
        f.u32("qwen4exp.hyper_connection.count", hc_n as u32);
        f.u32("qwen4exp.hyper_connection.low_rank", hc_rank as u32);
        f.u32("qwen4exp.mhc.streams", mhc_streams as u32);
        f.u32("qwen4exp.embedding_length_per_layer_input", 32);
        f.arr_u64("qwen4exp.ple.layer_multipliers", &[3, 5, 7]);
        let offsets = opts.offsets.unwrap_or([0, 8]);
        let vocab_sizes = opts.vocab.unwrap_or([8, 8]);
        f.arr_u64("qwen4exp.ple.head_offsets", &offsets);
        f.arr_u64("qwen4exp.ple.head_vocab_sizes", &vocab_sizes);
        f.u32("qwen4exp.ple.eos_token_id", 0);
        f.u32("qwen4exp.ple.heads_per_ngram", 1);
        f.u32("qwen4exp.ple.ngram_size", 3);
        f.u32("qwen4exp.ple.conv_kernel", 4);
        if opts.moe {
            f.u32("qwen4exp.expert_count", 2);
            f.u32("qwen4exp.expert_used_count", 1);
            f.u32("qwen4exp.expert_feed_forward_length", 64);
        }
        if let Some(size) = opts.compressed_vocab_size { f.u32("qwen4exp.engram_compressed_vocab_size", size); }
        if let Some(map) = &opts.stored_map { f.arr_u64("engram.token_map", map); }
        if opts.tokenizer {
            let tokens = ["The", "the", "\u{0120}the", "a", "A", "\u{0120}a", "b", "B"];
            f.s("tokenizer.ggml.model", "gpt2");
            f.s("tokenizer.ggml.pre", "qwen4");
            f.arr_str("tokenizer.ggml.tokens", &tokens);
            f.arr_str("tokenizer.ggml.merges", &[]);
            f.arr_u64("tokenizer.ggml.token_type", &[1; 8]);
            f.u32("tokenizer.ggml.eos_token_id", 0);
        }
        if !opts.moe {
            f.u32("qwen4exp.attention.indexer.head_count", 2);
            f.u32("qwen4exp.attention.indexer.key_length", 64);
            f.u32("qwen4exp.attention.indexer.top_k", 8);
        }
        f.t("token_embd.weight", &[64, 8], 0.02);
        f.t("output_norm.weight", &[64], 0.0);
        f.t("output.weight", &[64, 8], 0.02);
        let ple_rows = opts.rows.unwrap_or(16);
        if opts.ple_q4 {
            // Q4_0 PLE table (cols 32 = one 18-byte block a row) with deterministic bytes, for KLSB sidecar tests.
            let mut raw = vec![0u8; ple_rows as usize * 18];
            let mut seed = 0x1234_5678u64;
            for r in 0..ple_rows as usize {
                let off = r * 18;
                let d = 0.01f32 + 0.002 * (r % 5) as f32;
                raw[off..off + 2].copy_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
                for i in 0..16 {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    raw[off + 2 + i] = ((seed >> 33) & 0xff) as u8;
                }
            }
            f.raw_t("per_layer_token_embd.weight", &[32, ple_rows], 2, &raw);
        } else {
            f.t("per_layer_token_embd.weight", &[32, ple_rows], 0.02);
        }
        f.t("output_hc_norm.weight", &[du], 0.0);
        f.t("output_hc_down.weight", &[du, hc_rank], 0.01);
        f.t("output_hc_up.weight", &[hc_rank, du], 0.01);
        for il in 0..n_layer {
            for half in ["attn", "ffn"] {
                f.t(&format!("blk.{il}.hc_{half}_norm.weight"), &[du], 0.0);
                f.t(&format!("blk.{il}.hc_{half}_down.weight"), &[du, hc_rank], 0.01);
                f.t(&format!("blk.{il}.hc_{half}_up.weight"), &[hc_rank, du], 0.01);
                f.t(&format!("blk.{il}.hc_{half}_inject.weight"), &[du, hc_n as u64], 0.01);
            }
            if ple_layers.contains(&il) {
                f.t(&format!("blk.{il}.ple_key.weight"), &[64, du], 0.01);
                f.t(&format!("blk.{il}.ple_value.weight"), &[64, 64], 0.01);
                f.t(&format!("blk.{il}.ple_norm_key.weight"), &[du], 0.0);
                f.t(&format!("blk.{il}.ple_norm_query.weight"), &[du], 0.0);
                f.t(&format!("blk.{il}.ple_norm_conv.weight"), &[du], 0.0);
                f.t(&format!("blk.{il}.ple_conv1d.weight"), &[4, du], 0.01);
            }
            if recurrent[il] {
                f.t(&format!("blk.{il}.attn_qkv.weight"), &[64, ssm_channels as u64], 0.01);
                f.t(&format!("blk.{il}.attn_gate.weight"), &[64, ssm_inner], 0.01);
                f.t(&format!("blk.{il}.ssm_beta.weight"), &[64, ssm_rank], 0.01);
                f.t(&format!("blk.{il}.ssm_alpha.weight"), &[64, ssm_rank], 0.01);
                f.t(&format!("blk.{il}.ssm_dt.bias"), &[ssm_rank], 0.01);
                f.t(&format!("blk.{il}.ssm_a"), &[ssm_rank], 0.01);
                f.t(&format!("blk.{il}.ssm_conv1d.weight"), &[3, ssm_channels as u64], 0.01);
                f.t(&format!("blk.{il}.ssm_norm.weight"), &[ssm_dv as u64], 0.0);
                f.t(&format!("blk.{il}.ssm_out.weight"), &[ssm_inner, 64], 0.01);
            } else {
                f.t(&format!("blk.{il}.attn_q_norm.weight"), &[64], 0.0);
                f.t(&format!("blk.{il}.attn_k_norm.weight"), &[64], 0.0);
                f.t(&format!("blk.{il}.attn_q.weight"), &[64, 128], 0.01);
                f.t(&format!("blk.{il}.attn_k.weight"), &[64, 64], 0.01);
                f.t(&format!("blk.{il}.attn_v.weight"), &[64, 64], 0.01);
                f.t(&format!("blk.{il}.attn_output.weight"), &[64, 64], 0.01);
                if !opts.moe {
                    f.t(&format!("blk.{il}.indexer.k_proj.weight"), &[64, 64], 0.01);
                    f.t(&format!("blk.{il}.indexer.q_proj.weight"), &[64, 128], 0.01);
                    f.t(&format!("blk.{il}.indexer.k_norm.weight"), &[64], 0.0);
                    f.t(&format!("blk.{il}.indexer.q_norm.weight"), &[64], 0.0);
                }
            }
            if opts.moe {
                f.t(&format!("blk.{il}.ffn_gate_inp.weight"), &[64, 2], 0.01);
                f.t(&format!("blk.{il}.ffn_gate_exps.weight"), &[64, 64, 2], 0.01);
                f.t(&format!("blk.{il}.ffn_up_exps.weight"), &[64, 64, 2], 0.01);
                f.t(&format!("blk.{il}.ffn_down_exps.weight"), &[64, 64, 2], 0.01);
            } else {
                f.t(&format!("blk.{il}.ffn_gate.weight"), &[64, 64], 0.01);
                f.t(&format!("blk.{il}.ffn_up.weight"), &[64, 64], 0.01);
                f.t(&format!("blk.{il}.ffn_down.weight"), &[64, 64], 0.01);
            }
        }
        f.write(path);
    }

    /// Tiny SenseNova-Loop with mHC stream routing on every layer (enter, carry, leave).
    fn make_mhc_fixture(path: &Path) {
        let mut f = Fx::new("sensenova_loop");
        f.u32("sensenova_loop.block_count", 3);
        f.u32("sensenova_loop.embedding_length", 64);
        f.u32("sensenova_loop.feed_forward_length", 64);
        f.u32("sensenova_loop.attention.head_count", 1);
        f.u32("sensenova_loop.attention.head_count_kv", 1);
        f.u32("sensenova_loop.attention.key_length", 64);
        f.f32("sensenova_loop.attention.layer_norm_rms_epsilon", 1e-6);
        f.u32("sensenova_loop.mhc.streams", 2);
        f.arr_bool("sensenova_loop.attention.recurrent_layers", &[false, false, false]);
        f.arr_u64("sensenova_loop.mhc.layer_kinds", &[1, 4, 2]);
        f.t("token_embd.weight", &[64, 8], 0.02);
        f.t("output_norm.weight", &[64], 0.0);
        f.t("output.weight", &[64, 8], 0.02);
        for il in 0..3 {
            f.t(&format!("blk.{il}.attn_norm.weight"), &[64], 0.0);
            f.t(&format!("blk.{il}.post_attention_norm.weight"), &[64], 0.0);
            f.t(&format!("blk.{il}.attn_q_norm.weight"), &[64], 0.0);
            f.t(&format!("blk.{il}.attn_k_norm.weight"), &[64], 0.0);
            f.t(&format!("blk.{il}.attn_q.weight"), &[64, 128], 0.01);
            f.t(&format!("blk.{il}.attn_k.weight"), &[64, 64], 0.01);
            f.t(&format!("blk.{il}.attn_v.weight"), &[64, 64], 0.01);
            f.t(&format!("blk.{il}.attn_output.weight"), &[64, 64], 0.01);
            f.t(&format!("blk.{il}.ffn_gate.weight"), &[64, 64], 0.01);
            f.t(&format!("blk.{il}.ffn_up.weight"), &[64, 64], 0.01);
            f.t(&format!("blk.{il}.ffn_down.weight"), &[64, 64], 0.01);
            f.t(&format!("blk.{il}.mhc_attn.weight"), &[128, 8], 0.01);
            f.t(&format!("blk.{il}.mhc_attn.bias"), &[8], 0.01);
            f.t(&format!("blk.{il}.mhc_ffn.weight"), &[128, 8], 0.01);
            f.t(&format!("blk.{il}.mhc_ffn.bias"), &[8], 0.01);
        }
        f.write(path);
    }

    fn same_f32_bits(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    fn same_state_bits(a: &State, b: &State) -> bool {
        if a.pos != b.pos || a.rope_pos != b.rope_pos || a.ple_prev != b.ple_prev || !same_f32_bits(&a.ple_hist, &b.ple_hist) || a.layers.len() != b.layers.len() { return false; }
        a.layers.iter().zip(&b.layers).all(|(x, y)| match (x, y) {
            (LayerState::Recurrent { conv, s }, LayerState::Recurrent { conv: c2, s: s2 }) => same_f32_bits(conv, c2) && same_f32_bits(s, s2),
            (LayerState::Attn { k, v, ik }, LayerState::Attn { k: k2, v: v2, ik: ik2 }) => same_f32_bits(k, k2) && same_f32_bits(v, v2) && same_f32_bits(ik, ik2),
            _ => false,
        })
    }

    fn tree_layout_for_paths(
        root_token: u32,
        paths: &[&[u32]],
        rows: usize,
    ) -> crate::spec_tree::TreeVerificationLayout {
        use crate::spec_tree::{DraftSourceKind, DraftTree, TreeVerificationLayout, ROOT};
        let mut tree = DraftTree::new();
        let mut seen = HashMap::<Vec<u32>, u32>::new();
        seen.insert(Vec::new(), ROOT);
        for path in paths {
            let mut prefix = Vec::new();
            for &token in *path {
                let parent = *seen.get(&prefix).expect("parent path inserted");
                if let Some(child) = tree.child_by_token(parent, token) {
                    prefix.push(token);
                    seen.insert(prefix.clone(), child);
                    continue;
                }
                let child = tree
                    .add_child(parent, token, 1.0, 1, DraftSourceKind::Small, 0)
                    .expect("add tree child");
                prefix.push(token);
                seen.insert(prefix.clone(), child);
            }
        }
        TreeVerificationLayout::from_tree(&tree, root_token, rows).expect("tree layout")
    }

    #[test]
    fn tree_greedy_verification_matches_sequential_and_self_test() {
        let dir = std::env::temp_dir().join(format!("strata-tree-greedy-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("qwen3.gguf");
        make_qwen3(&path, 0);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load_with_matvec(&g, None, &[], true).unwrap();
        let prompt = [1u32, 2, 3, 4];
        let mut st = State::new(&m.cfg);
        let mut logits = Vec::new();
        for &t in &prompt {
            logits = m.step(&mut st, t);
        }
        let root_token = ops::argmax(&logits) as u32;
        let mut seq = State::new(&m.cfg);
        for &t in &prompt {
            let _ = m.step(&mut seq, t);
        }
        let g1 = ops::argmax(&m.step(&mut seq, root_token)) as u32;
        let g2 = ops::argmax(&m.step(&mut seq, g1)) as u32;
        let g3 = ops::argmax(&m.step(&mut seq, g2)) as u32;
        let wrong_root = (0..m.cfg.n_vocab as u32).find(|&t| t != g1).unwrap();
        let wrong_mid = (0..m.cfg.n_vocab as u32).find(|&t| t != g2).unwrap();
        let layout = tree_layout_for_paths(root_token, &[&[g1, g2], &[wrong_root], &[g1, wrong_mid]], 16);
        let snap = st.snapshot_recurrent();
        let start = st.pos;
        let (verified, row_logits) = m.tree_verify_greedy(&mut st, &snap, start, &layout).unwrap();
        assert_eq!(verified.accepted_tokens, vec![g1, g2]);
        assert_eq!(verified.next_token, g3);
        assert_eq!(row_logits.len(), layout.len());
        for row in layout.live_rows() {
            assert!(!row_logits[row].is_empty());
        }
        let report = m.tree_verify_self_test(&mut st, &layout).unwrap();
        assert_eq!(report.rows_checked, layout.live_count());
        assert!(report.logits_bitwise_equal, "tree row logits differ from sequential replay");
        assert_eq!(report.max_abs_diff, 0.0);
        assert_eq!(report.greedy_tree_tokens, vec![g1, g2, g3]);
        assert_eq!(report.greedy_sequential_tokens, vec![g1, g2, g3]);
        assert!(report.greedy_match);
        let mut want = State::new(&m.cfg);
        for &t in &prompt {
            let _ = m.step(&mut want, t);
        }
        assert!(same_state_bits(&st, &want), "tree verification did not restore prefix state");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tree_forced_root_middle_leaf_mismatches() {
        let dir = std::env::temp_dir().join(format!("strata-tree-mismatch-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("qwen3.gguf");
        make_qwen3(&path, 0);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load_with_matvec(&g, None, &[], true).unwrap();
        let prompt = [1u32, 2, 3];
        let mut st = State::new(&m.cfg);
        let mut logits = Vec::new();
        for &t in &prompt {
            logits = m.step(&mut st, t);
        }
        let root_token = ops::argmax(&logits) as u32;
        let mut seq = State::new(&m.cfg);
        for &t in &prompt {
            let _ = m.step(&mut seq, t);
        }
        let g1 = ops::argmax(&m.step(&mut seq, root_token)) as u32;
        let g2 = ops::argmax(&m.step(&mut seq, g1)) as u32;
        let g3 = ops::argmax(&m.step(&mut seq, g2)) as u32;
        let wrong_root = (0..m.cfg.n_vocab as u32).find(|&t| t != g1).unwrap();
        let wrong_mid = (0..m.cfg.n_vocab as u32).find(|&t| t != g2).unwrap();
        let wrong_leaf = (0..m.cfg.n_vocab as u32).find(|&t| t != g3).unwrap();
        let snap = st.snapshot_recurrent();
        let start = st.pos;

        // Root mismatch: the root child is not the target argmax.
        let root_layout = tree_layout_for_paths(root_token, &[&[wrong_root]], 8);
        let (v, _) = m.tree_verify_greedy(&mut st, &snap, start, &root_layout).unwrap();
        assert!(v.accepted_tokens.is_empty());
        assert_eq!(v.next_token, g1);

        // Middle mismatch: the first child matches, its child does not.
        let mid_layout = tree_layout_for_paths(root_token, &[&[g1, wrong_mid]], 8);
        let (v, _) = m.tree_verify_greedy(&mut st, &snap, start, &mid_layout).unwrap();
        assert_eq!(v.accepted_tokens, vec![g1]);
        assert_eq!(v.next_token, g2);

        // Leaf mismatch / bonus at the last matched row.
        let leaf_layout = tree_layout_for_paths(root_token, &[&[g1, g2, wrong_leaf]], 8);
        let (v, _) = m.tree_verify_greedy(&mut st, &snap, start, &leaf_layout).unwrap();
        assert_eq!(v.accepted_tokens, vec![g1, g2]);
        assert_eq!(v.next_token, g3);

        // A chain ending at a leaf still emits the target bonus token once.
        let chain_layout = tree_layout_for_paths(root_token, &[&[g1, g2]], 8);
        let (v, _) = m.tree_verify_greedy(&mut st, &snap, start, &chain_layout).unwrap();
        assert_eq!(v.accepted_tokens, vec![g1, g2]);
        assert_eq!(v.next_token, g3);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tree_path_commit_matches_sequential_for_attention_hybrid_ple() {
        let dir = std::env::temp_dir().join(format!("strata-tree-commit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let paths = [("qwen3.gguf", 0), ("qwen4exp.gguf", 1), ("mhc.gguf", 2)];
        for (name, kind) in paths {
            let path = dir.join(name);
            match kind {
                0 => make_qwen3(&path, 0),
                1 => make_qwen4exp_fixture(&path),
                _ => make_mhc_fixture(&path),
            }
            let g = Gguf::open(&path).unwrap();
            let m = Model::load_with_matvec(&g, None, &[], true).unwrap();
            let prompt = [1u32, 2, 3, 2];
            let mut probe = State::new(&m.cfg);
            let mut logits = Vec::new();
            for &t in &prompt {
                logits = m.step(&mut probe, t);
            }
            let root_token = ops::argmax(&logits) as u32;
            let d1 = ops::argmax(&m.step(&mut probe, root_token)) as u32;
            let d2 = ops::argmax(&m.step(&mut probe, d1)) as u32;
            let layout = tree_layout_for_paths(root_token, &[&[d1, d2]], 8);
            let rows = tree_layout_rows_for_tokens(&layout, &[d1, d2]).unwrap();
            for keep in [0usize, 1, 2] {
                let mut st_commit = State::new(&m.cfg);
                for &t in &prompt {
                    let _ = m.step(&mut st_commit, t);
                }
                let snap = st_commit.snapshot_recurrent();
                let start = st_commit.pos;
                let committed = m
                    .tree_commit_layout_rows(&mut st_commit, &snap, start, &layout, &rows[..keep])
                    .unwrap();
                let mut expected = vec![root_token, d1, d2];
                expected.truncate(keep + 1);
                assert_eq!(committed, expected, "{name}: committed path tokens");
                let mut want = State::new(&m.cfg);
                for &t in prompt.iter().chain(expected.iter()) {
                    let _ = m.step(&mut want, t);
                }
                assert!(same_state_bits(&want, &st_commit), "{name}: commit keep={keep} state differs");
                let a = m.step(&mut st_commit, 7);
                let b = m.step(&mut want, 7);
                assert!(same_f32_bits(&a, &b), "{name}: next logits after commit differ keep={keep}");
            }
            let mut st_v = State::new(&m.cfg);
            for &t in &prompt {
                let _ = m.step(&mut st_v, t);
            }
            let snap = st_v.snapshot_recurrent();
            let start = st_v.pos;
            let _ = m.tree_layout_logits(&mut st_v, &snap, start, &layout).unwrap();
            let mut want = State::new(&m.cfg);
            for &t in &prompt {
                let _ = m.step(&mut want, t);
            }
            assert!(same_state_bits(&want, &st_v), "{name}: tree logits left state off prefix");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tree_eos_and_cap_helpers_truncate_path_and_count_bonus_once() {
        use crate::cpu_tree::tree_step_emission;
        let e = tree_step_emission(1, &[2, 3, 4], 9, &[3], 8);
        assert_eq!(e.path, vec![1, 2, 3]);
        assert_eq!(e.accepted_drafts, 2);
        assert_eq!(e.bonus, None);
        assert!(e.stopped_on_eos);
        let e = tree_step_emission(1, &[2, 3, 4], 9, &[], 2);
        assert_eq!(e.path, vec![1, 2, 3]);
        assert_eq!(e.accepted_drafts, 2);
        assert_eq!(e.bonus, Some(9));
        assert!(!e.stopped_on_eos);
        let e = tree_step_emission(1, &[], 9, &[9], 4);
        assert_eq!(e.path, vec![1]);
        assert_eq!(e.accepted_drafts, 0);
        assert_eq!(e.bonus, Some(9));
    }

    #[test]
    fn plain_f32_gemv_matches_gpu_bits() {
        // Pass 62: plain F32 GEMV (`plain_matvec`/`gemv_row_dot`, separate rounded ops)
        // bit-matches the GPU `gemv_row` kernel under the `--fmad=false` NVRTC build.
        let Ok(gpu) = crate::backend::open(Some("cuda"), 0) else { return };
        fn rnd(seed: &mut u32) -> f32 {
            *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((*seed >> 8) as f32 / 16777216.0) * 2.0 - 1.0
        }
        let mut seed = 0x9e37_79b9u32;
        let (cols, rows) = (64usize, 32usize);
        let ty = crate::quant::GgmlType::F32;
        let rb = Tensor { ty, cols, rows: 1, data: &[], scale: 1.0 }.row_bytes();
        let mut data = vec![0u8; rb * rows];
        for c in data.chunks_exact_mut(4) {
            let v = rnd(&mut seed) * 0.05;
            c.copy_from_slice(&v.to_le_bytes());
        }
        let x: Vec<f32> = (0..cols).map(|_| rnd(&mut seed)).collect();
        let t = Tensor { ty, cols, rows, data: &data, scale: 1.0 };
        let gt = gpu.upload(&t).unwrap();
        let xb = gpu.alloc(4 * cols).unwrap();
        let xraw = unsafe { std::slice::from_raw_parts(x.as_ptr().cast::<u8>(), x.len() * 4) };
        gpu.htod(xraw, &xb, 0).unwrap();
        let yb = gpu.alloc(4 * rows).unwrap();
        gpu.gemv(&gt, xb.addr(), yb.addr()).unwrap();
        let yg = gpu.get::<f32>(&yb, 0, rows).unwrap();
        let mut yc = vec![0f32; rows];
        plain_matvec(&t, &x, &mut yc);
        for r in 0..rows {
            assert_eq!(yc[r].to_bits(), yg[r].to_bits(), "plain F32 GEMV row {r}: cpu={} gpu={}", yc[r], yg[r]);
        }
    }

    #[test]
    fn verify_tokens_matches_step_bits_and_rollback() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("strata-batch-verify-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let qpath = dir.join("q4.gguf");
        let mpath = dir.join("mhc.gguf");
        let kpath = dir.join("q3.gguf");
        make_qwen4exp_fixture(&qpath);
        make_mhc_fixture(&mpath);
        make_qwen3(&kpath, 0);
        let tokens = [1u32, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5];
        for (path, want_multi_ple) in [(&qpath, true), (&mpath, false), (&kpath, false)] {
            let g = Gguf::open(path).unwrap();
            let m = Model::load_with_matvec(&g, None, &[], true).unwrap();
            if want_multi_ple { assert!(m.cfg.mhc_streams > 0 && m.cfg.n_embd_ple > 0); }
            // verify_tokens: every row's logits and the final state are bit-identical to step().
            let mut st_step = State::new(&m.cfg);
            let want: Vec<Vec<f32>> = tokens.iter().map(|&t| m.step(&mut st_step, t)).collect();
            let mut st_ver = State::new(&m.cfg);
            cpu_batch_reset();
            let got = m.verify_tokens(&mut st_ver, &tokens).unwrap();
            let stats = cpu_batch_stats();
            assert!(stats.chunk_forwards >= 1 && stats.batched_tokens >= tokens.len() as u64, "batched verify path not taken: {stats:?}");
            assert!(stats.batched_mm_calls > 0, "batched multi-row mm not taken: {stats:?}");
            if want_multi_ple { assert_eq!(stats.token_major_layers, 0, "multi-PLE span left token-major: {stats:?}"); }
            assert_eq!(got.len(), tokens.len());
            for i in 0..tokens.len() {
                assert!(same_f32_bits(&got[i], &want[i]), "{}: verify row {i} differs from step", path.display());
            }
            assert!(same_state_bits(&st_step, &st_ver), "{}: verify final state differs", path.display());
            // The next step after verify matches too.
            let mut a = State::new(&m.cfg);
            let mut b = State::new(&m.cfg);
            for &t in &tokens { let _ = m.step(&mut a, t); }
            for &t in &tokens[..5] { let _ = m.step(&mut b, t); }
            let _ = m.verify_tokens(&mut b, &tokens[5..]).unwrap();
            assert!(same_state_bits(&a, &b), "{}: split verify state differs", path.display());
            let la = m.step(&mut a, 6);
            let lb = m.step(&mut b, 6);
            assert!(same_f32_bits(&la, &lb), "{}: step after verify differs", path.display());
            // prefill (last logits only) and its state match step as well.
            let mut st_pf = State::new(&m.cfg);
            let got_pf = m.prefill(&mut st_pf, &tokens, &mut |_| {});
            assert!(same_f32_bits(&got_pf, want.last().unwrap()), "{}: prefill logits differ", path.display());
            assert!(same_state_bits(&st_step, &st_pf), "{}: prefill state differs", path.display());

            // Rollback from a verify to every accepted prefix length (partial and full acceptance).
            for keep in [1usize, 4, 7, tokens.len()] {
                let mut st_v = State::new(&m.cfg);
                for &t in &tokens[..3] { let _ = m.step(&mut st_v, t); }
                let snap = st_v.snapshot_recurrent();
                let start = st_v.pos;
                let _ = m.verify_tokens(&mut st_v, &tokens[3..]).unwrap();
                let keep_from_verify = keep.min(tokens.len() - 3);
                if keep_from_verify == 0 { continue; }
                m.rollback_after_verify(&mut st_v, &snap, start, keep_from_verify, &tokens[3..]);
                let mut st_want = State::new(&m.cfg);
                for &t in &tokens[..3 + keep_from_verify] { let _ = m.step(&mut st_want, t); }
                assert!(same_state_bits(&st_want, &st_v), "{}: rollback keep={keep_from_verify} state differs", path.display());
                assert!(same_f32_bits(&m.step(&mut st_want, 7), &m.step(&mut st_v, 7)), "{}: rollback keep={keep_from_verify} next logits differ", path.display());
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
    #[test]
    fn multi_ple_mhc_batched_prefill_matches_step_bits() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("strata-multi-ple-prefill-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (qpath, mpath) = (dir.join("q4.gguf"), dir.join("mhc.gguf"));
        make_qwen4exp_fixture(&qpath);
        make_mhc_fixture(&mpath);
        let tokens = [1u32, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5];
        for path in [&qpath, &mpath] {
            let g = Gguf::open(path).unwrap();
            let m = Model::load_with_matvec(&g, None, &[], true).unwrap();
            let mut st_step = State::new(&m.cfg);
            let want = tokens.iter().map(|&t| m.step(&mut st_step, t)).last().unwrap();
            let mut st_batch = State::new(&m.cfg);
            cpu_batch_reset();
            let got = m.prefill(&mut st_batch, &tokens, &mut |_| {});
            let stats = cpu_batch_stats();
            assert!(stats.chunk_forwards >= 1 && stats.batched_mm_calls > 0, "{}: batch path not taken: {stats:?}", path.display());
            assert!(same_f32_bits(&want, &got), "{}: batched prefill logits differ", path.display());
            assert!(same_state_bits(&st_step, &st_batch), "{}: batched prefill state differs", path.display());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn multi_ple_layouts_batched_verify_prefill_and_chunks_match_step_bits() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("strata-multi-ple-layouts-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let cases: Vec<(&str, usize, usize, Vec<bool>, Vec<usize>, usize)> = vec![
            ("1-ple", 4, 2, vec![true, false, true, false], vec![1], 1),
            ("2-ple first-mid", 6, 2, vec![true, false, true, false, true, false], vec![0, 3], 2),
            ("2-ple mid-last", 6, 2, vec![false, true, false, true, false, true], vec![2, 5], 2),
            ("2-ple first-last hc3", 5, 3, vec![true, false, true, false, true], vec![0, 4], 2),
            ("3-ple first-mid-last", 6, 2, vec![true, false, true, false, true, false], vec![0, 3, 5], 3),
            ("3-ple separated hc3", 6, 3, vec![false, true, false, true, false, true], vec![1, 3, 4], 3),
            ("4-ple", 6, 2, vec![true, false, true, false, true, false], vec![0, 2, 4, 5], 4),
        ];
        let tokens: Vec<u32> = (0..37).map(|i| (i % 7 + 1) as u32).collect();
        for (name, n_layer, hc_n, recurrent, ple_layers, p) in &cases {
            let path = dir.join(format!("{name}.gguf"));
            make_qwen4exp_ple_fixture(&path, *n_layer, *hc_n, if *hc_n == 3 { 4 } else { 2 }, recurrent, ple_layers);
            let g = Gguf::open(&path).unwrap();
            let m = Model::load_with_matvec(&g, None, &[], true).unwrap();
            let mut st_step = State::new(&m.cfg);
            let want: Vec<Vec<f32>> = tokens.iter().map(|&t| m.step(&mut st_step, t)).collect();
            let mut st_one = State::new(&m.cfg);
            let one = m.verify_tokens(&mut st_one, &tokens[..1]).unwrap();
            assert!(same_f32_bits(&one[0], &want[0]), "{name}: single token verify differs");
            let mut st_one_step = State::new(&m.cfg);
            let _ = m.step(&mut st_one_step, tokens[0]);
            assert!(same_state_bits(&st_one, &st_one_step), "{name}: single token state differs");
            let mut st_ver = State::new(&m.cfg);
            cpu_batch_reset();
            let got = m.verify_tokens(&mut st_ver, &tokens).unwrap();
            let stats = cpu_batch_stats();
            assert!(stats.chunk_forwards >= 2 && stats.batched_mm_calls > 0, "{name}: batch path not taken: {stats:?}");
            if *p == 3 { assert_eq!(stats.token_major_layers, 0, "{name}: 3-PLE span left token-major: {stats:?}"); }
            assert_eq!(got.len(), want.len());
            for i in 0..want.len() {
                assert!(same_f32_bits(&got[i], &want[i]), "{name}: verify row {i} differs from step");
            }
            assert!(same_state_bits(&st_step, &st_ver), "{name}: verify final state differs");
            let mut st_pf = State::new(&m.cfg);
            let got_pf = m.prefill(&mut st_pf, &tokens, &mut |_| {});
            assert!(same_f32_bits(&got_pf, want.last().unwrap()), "{name}: prefill logits differ");
            assert!(same_state_bits(&st_step, &st_pf), "{name}: prefill state differs");
            let mut st_chunks = State::new(&m.cfg);
            let mut off = 0;
            for len in [2usize, 3, 5, 4, 7, 16] {
                let (got, fed) = m.forward_chunk(&mut st_chunks, &tokens[off..off + len], HeadMode::All);
                assert_eq!(fed, len);
                for (i, row) in got.iter().enumerate() {
                    assert!(same_f32_bits(row, &want[off + i]), "{name}: chunk row {} differs", off + i);
                }
                off += len;
            }
            assert_eq!(off, tokens.len());
            assert!(same_state_bits(&st_step, &st_chunks), "{name}: chunked final state differs");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn verify_rollback_restores_recurrent_and_kv_state() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("strata-verify-rollback-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (qpath, mpath) = (dir.join("q4.gguf"), dir.join("mhc.gguf"));
        make_qwen4exp_fixture(&qpath);
        make_mhc_fixture(&mpath);
        let prefix = [1u32, 2, 3];
        let verified = [4u32, 5, 6, 7, 1, 2, 3];
        for path in [&qpath, &mpath] {
            let g = Gguf::open(path).unwrap();
            let m = Model::load_with_matvec(&g, None, &[], true).unwrap();
            for keep in [1usize, 3, verified.len()] {
                let mut st_v = State::new(&m.cfg);
                for &t in &prefix { let _ = m.step(&mut st_v, t); }
                let snap = st_v.snapshot_recurrent();
                let start = st_v.pos;
                let _ = m.verify_tokens(&mut st_v, &verified).unwrap();
                m.rollback_after_verify(&mut st_v, &snap, start, keep, &verified);
                let mut st_want = State::new(&m.cfg);
                for &t in &prefix { let _ = m.step(&mut st_want, t); }
                for &t in &verified[..keep] { let _ = m.step(&mut st_want, t); }
                assert!(same_state_bits(&st_want, &st_v), "{}: rollback keep={keep} state differs", path.display());
                assert_eq!(st_v.pos, prefix.len() + keep);
                if let LayerState::Attn { k, v, ik } = &st_v.layers[1] {
                    assert_eq!((k.len(), v.len()), (st_v.pos * 64, st_v.pos * 64));
                    let ik_stride = if m.cfg.idx_top_k > 0 { m.cfg.idx_head_dim } else { 0 };
                    assert_eq!(ik.len(), st_v.pos * ik_stride);
                }
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
    #[test]
    #[ignore]
    fn bench_multi_ple_mhc_verify_weight_reuse() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("strata-bench-batch-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (qpath, tpath, mpath) = (dir.join("q4.gguf"), dir.join("q4x3.gguf"), dir.join("mhc.gguf"));
        make_qwen4exp_fixture(&qpath);
        make_qwen4exp_ple_fixture(&tpath, 6, 2, 2, &[true, false, true, false, true, false], &[0, 3, 5]);
        make_mhc_fixture(&mpath);
        let tokens: Vec<u32> = (0..32).map(|i| (i % 7 + 1) as u32).collect();
        for (name, path) in [("multi-PLE qwen4exp", &qpath), ("multi-PLE x3 qwen4exp", &tpath), ("mHC sensenova_loop", &mpath)] {
            let g = Gguf::open(path).unwrap();
            let m = Model::load_with_matvec(&g, None, &[], true).unwrap();
            let reps = 30;
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                let mut st = State::new(&m.cfg);
                for &t in &tokens { std::hint::black_box(m.step(&mut st, t)); }
            }
            let seq = t0.elapsed().as_secs_f64() / reps as f64;
            cpu_batch_reset();
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                let mut st = State::new(&m.cfg);
                std::hint::black_box(m.verify_tokens(&mut st, &tokens).unwrap());
            }
            let ver = t0.elapsed().as_secs_f64() / reps as f64;
            let stats = cpu_batch_stats();
            println!("{name}: sequential {:.3} ms, verify {:.3} ms, {:.2}x faster; stats={stats:?}",
                seq * 1e3, ver * 1e3, seq / ver);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn qwen4exp_ple_rows_match_shared_helper_and_strict_gate() {
        let dir = std::env::temp_dir().join(format!("strata-ple-shared-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("raw.gguf");
        make_qwen4exp_fixture(&path);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        assert!(matches!(m.ple.as_ref().unwrap().token_ids, PleTokenIds::Raw), "metadata without compression stays raw");
        let mut prev = [-1i64, -1];
        let mut shared_prev = [-1i64, -1];
        let mut got = Vec::new();
        let mut want = Vec::new();
        for token in [11u32, 22, 33, 44] {
            got.extend(m.ple_rows(&mut prev, token));
            want.extend(crate::deepseek::engram::qwen4exp_rows(
                &mut shared_prev, token, 0, &[3, 5, 7], &[0, 8], &[8, 8], 1,
            ).unwrap());
            assert_eq!(prev, shared_prev, "history advanced identically");
        }
        assert_eq!(got, want);
        assert_eq!(got, vec![1, 9, 5, 13, 5, 8, 1, 11]);

        // Strict prime/disjoint validation is gated to metadata-declared layouts/real converted files, so the
        // historical synthetic [8,8] fixture above still loads; a real marker rejects those composite bucket sizes.
        let strict = dir.join("strict.gguf");
        make_qwen4exp_ple_fixture_opts(&strict, 4, 2, 2, &[true, false, true, false], &[1, 2],
            PleFixtureOpts { real_file_type: true, ..Default::default() });
        let gs = Gguf::open(&strict).unwrap();
        let err = Model::load(&gs).err().expect("strict validation must reject composite head_vocab_sizes").to_string();
        assert!(err.contains("not prime") || err.contains("head layout"), "{err}");

        // Image/non-ngram tokens keep the historical Keep behavior under the Qwen4Exp policy.
        use crate::deepseek::engram::{EngramMaskPolicy, EngramTokenClass, EngramTokenInput, mask_suffix};
        let q = mask_suffix(&EngramMaskPolicy::qwen4exp(0), EngramTokenInput::mapped_class(4, EngramTokenClass::Image),
            &[Some(EngramTokenInput::mapped_class(5, EngramTokenClass::NonNgram))], 3);
        assert_eq!(q.values, vec![4, 5, 0], "image/non-ngram default policy preserved");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn qwen4exp_tokenizer_compression_and_stored_map_match_shared_helper() {
        use crate::deepseek::engram::{EngramMaskPolicy, EngramTokenClass, EngramTokenInput, mask_and_hash_rows};
        let dir = std::env::temp_dir().join(format!("strata-ple-compress-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let cpath = dir.join("compressed.gguf");
        make_qwen4exp_ple_fixture_opts(&cpath, 4, 2, 2, &[true, false, true, false], &[1, 2], PleFixtureOpts {
            vocab: Some([7, 11]), offsets: Some([0, 7]), rows: Some(18),
            compressed_vocab_size: Some(3), tokenizer: true, real_file_type: true, ..Default::default()
        });
        let g = Gguf::open(&cpath).unwrap();
        let tok = crate::tokenizer::Tokenizer::from_gguf(&g).unwrap();
        let built = tok.build_engram_token_map().unwrap();
        assert_eq!(built.compressed_vocab_size(), 3);
        assert_eq!(built.lookup(), &[0, 0, 0, 1, 1, 1, 2, 2]);
        let m = Model::load(&g).unwrap();
        let idmap = [0u32, 0, 0, 1, 1, 1, 2, 2];
        match &m.ple.as_ref().unwrap().token_ids {
            PleTokenIds::Tokenizer(map) => assert_eq!(map.lookup(), &idmap),
            _ => panic!("declared compression metadata must build the tokenizer map"),
        }
        let mapped = |raw: u32| EngramTokenInput::mapped_class(idmap[raw as usize] as u64,
            if raw == 0 { EngramTokenClass::Eos } else { EngramTokenClass::Normal });
        let mut prev = [-1i64, -1];
        let mut hist = [-1i64, -1];
        let mut any_raw_diff = false;
        for token in [1u32, 2, 3, 4, 5, 6, 7, 1] {
            let history = [
                if hist[0] >= 0 { Some(mapped(hist[0] as u32)) } else { None },
                if hist[1] >= 0 { Some(mapped(hist[1] as u32)) } else { None },
            ];
            let want = mask_and_hash_rows(&EngramMaskPolicy::qwen4exp(0), mapped(token), &history, 3,
                &[3, 5, 7], &[0, 7], &[7, 11], 1).unwrap().rows;
            let got = m.ple_rows(&mut prev, token);
            assert_eq!(got, want, "compressed rows token {token}");
            let mut rawp = hist;
            let raw = crate::deepseek::engram::qwen4exp_rows(&mut rawp, token, 0, &[3, 5, 7], &[0, 7], &[7, 11], 1).unwrap();
            any_raw_diff |= raw != got;
            hist = [token as i64, hist[0]];
        }
        assert!(any_raw_diff, "compression must affect hashing");

        // A stored checkpoint map is authoritative: the invalid declared tokenizer size is never used to build a map.
        let spath = dir.join("stored.gguf");
        let stored = vec![3u64, 2, 1, 0, 2, 1, 0, 2];
        make_qwen4exp_ple_fixture_opts(&spath, 4, 2, 2, &[true, false, true, false], &[1, 2], PleFixtureOpts {
            vocab: Some([7, 11]), offsets: Some([0, 7]), rows: Some(18),
            compressed_vocab_size: Some(999), tokenizer: true, stored_map: Some(stored.clone()), ..Default::default()
        });
        let gs = Gguf::open(&spath).unwrap();
        let ms = Model::load(&gs).unwrap();
        let smap = match &ms.ple.as_ref().unwrap().token_ids {
            PleTokenIds::Stored(map) => map.clone(),
            _ => panic!("stored token_map must remain authoritative"),
        };
        assert_eq!(smap, stored.iter().map(|&v| v as i64).collect::<Vec<_>>());
        let mapped_s = |raw: u32| EngramTokenInput::mapped_class(stored[raw as usize] as u64,
            if raw == 0 { EngramTokenClass::Eos } else { EngramTokenClass::Normal });
        let mut prev_s = [-1i64, -1];
        let mut hist_s = [-1i64, -1];
        for token in [1u32, 2, 0, 4, 5, 6, 7, 1] {
            let history = [
                if hist_s[0] >= 0 { Some(mapped_s(hist_s[0] as u32)) } else { None },
                if hist_s[1] >= 0 { Some(mapped_s(hist_s[1] as u32)) } else { None },
            ];
            // EOS class is decided by the raw EOS token id (0), whose stored compressed value is 3.
            let want = mask_and_hash_rows(&EngramMaskPolicy::qwen4exp(3), mapped_s(token), &history, 3,
                &[3, 5, 7], &[0, 7], &[7, 11], 1).unwrap().rows;
            assert_eq!(ms.ple_rows(&mut prev_s, token), want, "stored map rows token {token}");
            hist_s = [token as i64, hist_s[0]];
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn qwen4exp_ple_row_cache_hits_misses_eviction_and_exact_parity() {
        let dir = std::env::temp_dir().join(format!("strata-ple-cache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("cache.gguf");
        make_qwen4exp_fixture(&path);
        let g = Gguf::open(&path).unwrap();
        let d = 32usize;
        let row = d * 4;
        let mut m = Model::load(&g).unwrap();
        m.set_engram_diagnostics(false);
        m.set_ple_prefetch(false);
        m.set_ple_cache_bytes(0);
        let rows: Vec<u64> = (0..16).collect();
        let mut off = vec![0f32; rows.len() * d];
        m.ple_read(&rows, &mut off);
        assert_eq!(m.ple_cache_stats().budget_bytes, 0);
        let mut off_emb = Vec::new();
        let mut off_prev = [-1i64, -1];
        for &t in &[1u32, 2, 3, 4, 5, 6, 7, 1] { off_emb.extend(m.ple_embed(&mut off_prev, t)); }

        m.set_ple_cache_bytes(4 * row);
        let mut a = vec![0f32; 4 * d];
        m.ple_read(&[0, 1, 2, 3], &mut a);
        let s1 = m.ple_cache_stats();
        assert_eq!((s1.hits, s1.misses, s1.inserts, s1.evictions), (0, 4, 4, 0));
        assert_eq!((s1.entries, s1.resident_bytes, s1.budget_bytes), (4, 4 * row, 4 * row));
        assert!(a.iter().zip(&off[..4 * d]).all(|(x, y)| x.to_bits() == y.to_bits()));
        let mut b = vec![0f32; 4 * d];
        m.ple_read(&[3, 2, 1, 0], &mut b);
        for (i, r) in [3usize, 2, 1, 0].into_iter().enumerate() {
            for j in 0..d { assert_eq!(b[i * d + j].to_bits(), off[r * d + j].to_bits()); }
        }
        let s2 = m.ple_cache_stats();
        assert_eq!((s2.hits, s2.misses, s2.evictions), (4, 4, 0));

        // Shrinking the budget evicts LRU entries; new rows evict and still return exact bits.
        m.set_ple_cache_bytes(2 * row);
        let s3 = m.ple_cache_stats();
        assert_eq!((s3.entries, s3.resident_bytes, s3.evictions), (2, 2 * row, 2));
        let mut c = vec![0f32; 8 * d];
        m.ple_read(&[4, 5, 6, 7, 8, 9, 10, 11], &mut c);
        for (i, r) in (4usize..12).enumerate() {
            for j in 0..d { assert_eq!(c[i * d + j].to_bits(), off[r * d + j].to_bits()); }
        }
        let s4 = m.ple_cache_stats();
        assert!(s4.evictions > 2, "evictions={}", s4.evictions);
        assert_eq!((s4.entries, s4.resident_bytes), (2, 2 * row));

        // End-to-end step and PLE embedding parity: off vs small cache (evicting every token).
        let mut m_off = Model::load(&g).unwrap();
        m_off.set_engram_diagnostics(false);
        m_off.set_ple_cache_bytes(0);
        m_off.set_ple_prefetch(false);
        let mut m_on = Model::load(&g).unwrap();
        m_on.set_engram_diagnostics(false);
        m_on.set_ple_cache_bytes(2 * row);
        m_on.set_ple_prefetch(false);
        let (mut st_off, mut st_on) = (State::new(&m_off.cfg), State::new(&m_on.cfg));
        for &t in &[1u32, 2, 3, 4, 5, 6, 7, 1] {
            let (l0, l1) = (m_off.step(&mut st_off, t), m_on.step(&mut st_on, t));
            assert_eq!(l0.len(), l1.len());
            for (x, y) in l0.iter().zip(&l1) { assert_eq!(x.to_bits(), y.to_bits(), "cache changed logits"); }
        }
        assert_eq!(st_off.ple_prev, st_on.ple_prev);
        for (x, y) in st_off.ple_hist.iter().zip(&st_on.ple_hist) { assert_eq!(x.to_bits(), y.to_bits()); }
        let mut on_emb = Vec::new();
        let mut on_prev = [-1i64, -1];
        for &t in &[1u32, 2, 3, 4, 5, 6, 7, 1] { on_emb.extend(m_on.ple_embed(&mut on_prev, t)); }
        for (x, y) in off_emb.iter().zip(&on_emb) { assert_eq!(x.to_bits(), y.to_bits(), "cache changed PLE embedding"); }
        assert!(m_on.ple_cache_stats().hits + m_on.ple_cache_stats().misses > 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn qwen4exp_ple_prefetch_is_a_hint_only() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("strata-ple-prefetch-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("prefetch.gguf");
        make_qwen4exp_fixture(&path);
        let g = Gguf::open(&path).unwrap();
        let row = 32 * 4;
        let mut base = Model::load(&g).unwrap();
        base.set_engram_diagnostics(false);
        base.set_ple_prefetch(false);
        base.set_ple_cache_bytes(0);
        let tokens = [1u32, 2, 3, 4, 5, 6, 7, 1];
        let mut base_emb = Vec::new();
        let mut base_prev = [-1i64, -1];
        for &t in &tokens { base_emb.extend(base.ple_embed(&mut base_prev, t)); }
        let mut st_base = State::new(&base.cfg);
        let base_logits = base.prefill(&mut st_base, &tokens, &mut |_| {});

        let mut m = Model::load(&g).unwrap();
        m.set_engram_diagnostics(false);
        m.set_ple_prefetch(false);
        m.set_ple_cache_bytes(64 * row);
        let prev = [7i64, 3];
        let n = m.prefetch_ple_tokens(prev, &[2, 3, 4]);
        let s1 = m.ple_cache_stats();
        assert!(n > 0 && s1.prefetch_calls == 1 && s1.prefetch_rows > 0 && s1.prefetch_inserted > 0);
        assert_eq!(s1.evictions, 0);
        // A repeated hint is a cache hit; the caller's context is untouched by construction.
        let n2 = m.prefetch_ple_tokens(prev, &[2, 3, 4]);
        assert_eq!(n2, 0);
        assert!(m.ple_cache_stats().prefetch_hits > 0);
        let mut p = [-1i64, -1];
        let mut got_emb = Vec::new();
        for &t in &tokens { got_emb.extend(m.ple_embed(&mut p, t)); }
        assert_eq!(p, base_prev);
        for (x, y) in base_emb.iter().zip(&got_emb) { assert_eq!(x.to_bits(), y.to_bits(), "prefetch hint changed PLE output"); }

        // Auto prefetch during a prompt chunk is also observation-only.
        let mut m_auto = Model::load(&g).unwrap();
        m_auto.set_engram_diagnostics(false);
        m_auto.set_ple_prefetch(true);
        m_auto.set_ple_cache_bytes(64 * row);
        let mut st_auto = State::new(&m_auto.cfg);
        let auto_logits = m_auto.prefill(&mut st_auto, &tokens, &mut |_| {});
        for (x, y) in base_logits.iter().zip(&auto_logits) { assert_eq!(x.to_bits(), y.to_bits(), "chunk prefetch changed prefill logits"); }
        assert_eq!(st_auto.ple_prev, st_base.ple_prev);
        for (x, y) in st_auto.ple_hist.iter().zip(&st_base.ple_hist) { assert_eq!(x.to_bits(), y.to_bits()); }
        assert!(m_auto.ple_cache_stats().prefetch_calls > 0);
        let main = m_auto.engram_ple_diagnostics_report();
        assert!(main.is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn qwen4exp_engram_diagnostics_are_observation_only() {
        let dir = std::env::temp_dir().join(format!("strata-ple-diag-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("diag.gguf");
        make_qwen4exp_fixture(&path);
        let g = Gguf::open(&path).unwrap();
        let row = 32 * 4;
        let mut plain = Model::load(&g).unwrap();
        plain.set_ple_cache_bytes(0);
        plain.set_ple_prefetch(false);
        plain.set_engram_diagnostics(false);
        let mut obs = Model::load(&g).unwrap();
        obs.set_ple_cache_bytes(4 * row);
        obs.set_ple_prefetch(false);
        obs.set_engram_alpha_buckets(4);
        obs.set_engram_diagnostics(true);
        assert!(!plain.engram_diagnostics_enabled());
        assert!(obs.engram_diagnostics_enabled());
        assert!(plain.engram_ple_diagnostics_report().is_none());
        let (mut sp, mut so) = (State::new(&plain.cfg), State::new(&obs.cfg));
        for &t in &[1u32, 2, 3, 4, 5, 6, 7, 1] {
            let (x, y) = (plain.step(&mut sp, t), obs.step(&mut so, t));
            for (a, b) in x.iter().zip(&y) { assert_eq!(a.to_bits(), b.to_bits(), "diagnostics changed logits"); }
        }
        assert_eq!(sp.ple_prev, so.ple_prev);
        for (x, y) in sp.ple_hist.iter().zip(&so.ple_hist) { assert_eq!(x.to_bits(), y.to_bits()); }
        let d = obs.engram_diagnostics().unwrap();
        assert!(d.route_masks.total() > 0, "route masks recorded");
        assert!(d.lookups.hash_lookups > 0, "hash lookups recorded");
        assert_eq!(d.alpha_hist.bucket_count(), 4);
        assert!(d.alpha.hot.count + d.alpha.cold.count + d.alpha.mixed.count + d.alpha.none.count > 0, "alpha/gate stats recorded");
        assert!(d.alpha_hist.buckets().iter().map(|b| b.count).sum::<u64>() > 0, "alpha histogram recorded");
        obs.record_engram_ple_nll(1.75);
        let d2 = obs.engram_diagnostics().unwrap();
        assert_eq!(d2.nll.hot.count + d2.nll.cold.count + d2.nll.mixed.count + d2.nll.none.count, 1);
        let report = obs.engram_ple_diagnostics_report().unwrap();
        assert!(report.contains("Engram PLE diagnostics") && report.contains("routes") && report.contains("alpha buckets"), "{report}");
        assert!(report.contains("[3]"), "configured alpha buckets visible: {report}");
        assert!(plain.engram_ple_diagnostics_report().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn qwen4exp_engram_mphf_guard_fails_safe_without_changing_rows() {
        let dir = std::env::temp_dir().join(format!("strata-ple-mphf-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("mphf.gguf");
        make_qwen4exp_fixture(&path);
        let g = Gguf::open(&path).unwrap();
        let mut m = Model::load(&g).unwrap();
        m.set_engram_diagnostics(false);
        m.set_ple_prefetch(false);
        let mut before = State::new(&m.cfg);
        let want = m.step(&mut before, 3);
        let bad = dir.join("bad.mphf");
        std::fs::write(&bad, b"not an Engram MPHF artifact").unwrap();
        let st = m.configure_engram_mphf(&bad);
        assert!(!st.artifact_valid && !st.applied && st.invalid_reason.is_some());
        assert!(m.engram_mphf_status().unwrap().invalid_reason.is_some());
        let good_bytes = {
            let spec = crate::deepseek::engram_mphf::EngramMphfBuildSpec::new(7, 0, 3, 3, 100);
            crate::deepseek::engram_mphf::EngramMphfArtifact::build(spec, &[vec![1, 2, 3]]).unwrap().to_bytes()
        };
        let good = dir.join("good.mphf");
        std::fs::write(&good, &good_bytes).unwrap();
        let stg = m.configure_engram_mphf(&good);
        assert!(stg.artifact_valid && !stg.applied);
        assert_eq!((stg.table_id, stg.layer_id, stg.ngram_order, stg.key_len, stg.key_count), (Some(7), Some(0), Some(3), Some(3), Some(1)));
        assert!(stg.summary().contains("not applied to Qwen4Exp PLE"));
        let mut corrupt = good_bytes.clone();
        *corrupt.last_mut().unwrap() ^= 0x40;
        let bad2 = dir.join("corrupt.mphf");
        std::fs::write(&bad2, &corrupt).unwrap();
        let stc = m.configure_engram_mphf(&bad2);
        assert!(!stc.artifact_valid && stc.invalid_reason.is_some());
        // Guard validation itself never touches PLE row semantics or logits.
        let mut after = State::new(&m.cfg);
        let got = m.step(&mut after, 3);
        for (x, y) in want.iter().zip(&got) { assert_eq!(x.to_bits(), y.to_bits(), "MPHF guard changed logits"); }
        let _ = std::fs::remove_dir_all(&dir);
    }

    struct FakePinned { data: Vec<u8>, drops: std::sync::Arc<AtomicUsize> }
    impl crate::backend::PinnedHost for FakePinned {
        fn len(&self) -> usize { self.data.len() }
        fn as_slice(&self) -> &[u8] { &self.data }
        fn as_mut_slice(&mut self) -> &mut [u8] { &mut self.data }
        fn device_addr(&self) -> u64 { self.data.as_ptr() as u64 }
    }
    impl Drop for FakePinned {
        fn drop(&mut self) { self.drops.fetch_add(1, Ordering::Relaxed); }
    }
    struct FakeOffload {
        limit: usize,
        fail: bool,
        allocs: AtomicUsize,
        drops: std::sync::Arc<AtomicUsize>,
        fenced: std::sync::Arc<AtomicUsize>,
        synced: std::sync::Arc<AtomicUsize>,
    }
    impl crate::backend::PleOffload for FakeOffload {
        fn alloc_pinned(&self, bytes: usize) -> anyhow::Result<Option<Box<dyn crate::backend::PinnedHost>>> {
            self.allocs.fetch_add(1, Ordering::Relaxed);
            if self.fail || bytes > self.limit { return Ok(None); }
            Ok(Some(Box::new(FakePinned { data: vec![0u8; bytes], drops: self.drops.clone() })))
        }
        fn fence_host_write(&self) { self.fenced.fetch_add(1, Ordering::Relaxed); }
        fn sync(&self) -> anyhow::Result<()> { self.synced.fetch_add(1, Ordering::Relaxed); Ok(()) }
    }
    fn fake_offload(limit: usize, fail: bool) -> (std::sync::Arc<FakeOffload>, std::sync::Arc<AtomicUsizeST>) {
        let drops = std::sync::Arc::new(AtomicUsize::new(0));
        let fenced = std::sync::Arc::new(AtomicUsize::new(0));
        let synced = std::sync::Arc::new(AtomicUsize::new(0));
        (std::sync::Arc::new(FakeOffload { limit, fail, allocs: AtomicUsize::new(0), drops: drops.clone(), fenced, synced }), drops)
    }
    type AtomicUsizeST = AtomicUsize;

    #[test]
    fn qwen4exp_ple_pinned_cache_fallback_limits_and_exact_parity() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("strata-ple-pin-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("pin.gguf");
        make_qwen4exp_fixture(&path);
        let g = Gguf::open(&path).unwrap();
        let d = 32usize;
        let row = d * 4;
        let tokens = [1u32, 2, 3, 4, 5, 6, 7, 1];

        let mut base = Model::load(&g).unwrap();
        base.set_engram_diagnostics(false);
        base.set_ple_prefetch(false);
        base.set_ple_cache_bytes(0);
        base.set_ple_pin_bytes(0);
        let mut base_emb = Vec::new();
        let mut base_prev = [-1i64, -1];
        for &t in &tokens { base_emb.extend(base.ple_embed(&mut base_prev, t)); }
        let mut st_base = State::new(&base.cfg);
        let base_logits = base.prefill(&mut st_base, &tokens, &mut |_| {});

        // No backend hook: pinned tier unavailable, ordinary host cache still serves exact rows.
        let mut m = Model::load(&g).unwrap();
        m.set_engram_diagnostics(false);
        m.set_ple_prefetch(false);
        m.set_ple_cache_bytes(4 * row);
        m.set_ple_pin_bytes(4 * row);
        assert!(!m.ple_pin_available());
        assert!(!m.ple_pin_stats().configured && !m.ple_pin_stats().available);
        let mut m_prev = [-1i64, -1];
        let mut m_emb = Vec::new();
        for &t in &tokens { m_emb.extend(m.ple_embed(&mut m_prev, t)); }
        for (x, y) in base_emb.iter().zip(&m_emb) { assert_eq!(x.to_bits(), y.to_bits(), "fallback host cache changed bits"); }

        // Allocation failure falls back cleanly and records unavailability.
        let (off_fail, _drops_fail) = fake_offload(usize::MAX, true);
        m.configure_ple_offload(off_fail.clone());
        assert_eq!(off_fail.allocs.load(Ordering::Relaxed), 1);
        assert!(!m.ple_pin_available());
        let sp = m.ple_pin_stats();
        assert!(sp.configured && !sp.available && sp.capacity_rows == 0);
        let mut m_prev2 = [-1i64, -1];
        let mut m_emb2 = Vec::new();
        for &t in &tokens { m_emb2.extend(m.ple_embed(&mut m_prev2, t)); }
        for (x, y) in base_emb.iter().zip(&m_emb2) { assert_eq!(x.to_bits(), y.to_bits(), "failed pin fallback changed bits"); }

        // Allocation limit smaller than the requested budget: capacity is clamped by the backend limit? A backend
        // returning None on any failure falls back; a budget below one row simply never allocates.
        let mut m_small = Model::load(&g).unwrap();
        m_small.set_engram_diagnostics(false);
        m_small.set_ple_prefetch(false);
        m_small.set_ple_cache_bytes(0);
        m_small.set_ple_pin_bytes(row / 2);
        let (off_small, _drops_small) = fake_offload(usize::MAX, false);
        assert!(!m_small.configure_ple_offload(off_small.clone()));
        assert_eq!(off_small.allocs.load(Ordering::Relaxed), 0, "a sub-row budget must not allocate a slab");
        assert!(!m_small.ple_pin_available());
        let mut prev_small = base_prev;
        for &t in &tokens {
            let got = m_small.ple_embed(&mut prev_small, t);
            assert_eq!(got.len(), base.cfg.n_embd);
        }

        // Active pinned tier with host cache disabled: exact bits through pinned inserts/evictions, cleanup on
        // resize to zero releases the slab.
        let mut m_pin = Model::load(&g).unwrap();
        m_pin.set_engram_diagnostics(false);
        m_pin.set_ple_prefetch(false);
        m_pin.set_ple_cache_bytes(0);
        m_pin.set_ple_pin_bytes(2 * row);
        let (off, drops) = fake_offload(usize::MAX, false);
        assert!(m_pin.configure_ple_offload(off.clone()));
        let s0 = m_pin.ple_pin_stats();
        assert!(s0.available && s0.capacity_rows == 2 && s0.capacity_bytes == 2 * row);
        assert_eq!(s0.resident_rows, 0);
        // Prefetch hint feeds pinned tiles (capacity 2 rows, one token's two heads fit) and never changes outputs.
        let pref = m_pin.prefetch_ple_tokens([-1, -1], &[1]);
        assert_eq!(pref, 2);
        let sp = m_pin.ple_pin_stats();
        assert_eq!(sp.resident_rows, 2);
        assert!(sp.prefetch_inserted >= 2);
        let mut pin_prev = [-1i64, -1];
        let mut pin_emb = Vec::new();
        for &t in &tokens { pin_emb.extend(m_pin.ple_embed(&mut pin_prev, t)); }
        for (x, y) in base_emb.iter().zip(&pin_emb) { assert_eq!(x.to_bits(), y.to_bits(), "pinned path changed PLE bits"); }
        let s1 = m_pin.ple_pin_stats();
        assert_eq!(s1.resident_rows, 2);
        assert!(s1.inserts > 0 && s1.evictions > 0 && s1.misses > 0, "{s1:?}");
        assert!(off.fenced.load(Ordering::Relaxed) > 0, "eviction must fence host writes");
        assert!(m_pin.ple_pin_summary().contains("available=true"));
        let mut pin_prev2 = [-1i64, -1];
        let mut pin_emb2 = Vec::new();
        for &t in &tokens { pin_emb2.extend(m_pin.ple_embed(&mut pin_prev2, t)); }
        for (x, y) in base_emb.iter().zip(&pin_emb2) { assert_eq!(x.to_bits(), y.to_bits(), "prefetch changed pinned PLE bits"); }
        let mut st_pin = State::new(&m_pin.cfg);
        let pin_logits = m_pin.prefill(&mut st_pin, &tokens, &mut |_| {});
        for (x, y) in base_logits.iter().zip(&pin_logits) { assert_eq!(x.to_bits(), y.to_bits(), "pinned path changed logits"); }
        // Shrinking to zero drops/unregisters the slab exactly once and falls back to the uncached host path.
        m_pin.set_ple_pin_bytes(0);
        assert!(!m_pin.ple_pin_available());
        assert_eq!(drops.load(Ordering::Relaxed), 1);
        assert!(off.synced.load(Ordering::Relaxed) >= 1);
        assert_eq!(m_pin.ple_pin_stats().resident_rows, 0);
        let mut pin_prev3 = [-1i64, -1];
        let mut pin_emb3 = Vec::new();
        for &t in &tokens { pin_emb3.extend(m_pin.ple_embed(&mut pin_prev3, t)); }
        for (x, y) in base_emb.iter().zip(&pin_emb3) { assert_eq!(x.to_bits(), y.to_bits(), "post-cleanup path changed PLE bits"); }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn qwen4exp_ple_pin_prewarm_and_candidate_hints_are_hint_only() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("strata-ple-prem-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("prewarm.gguf");
        make_qwen4exp_fixture(&path);
        let g = Gguf::open(&path).unwrap();
        let row = 32 * 4;
        let tokens = [1u32, 2, 3, 4, 5, 6, 7, 1, 2, 3];
        let mut base = Model::load(&g).unwrap();
        base.set_engram_diagnostics(false);
        base.set_ple_prefetch(false);
        base.set_ple_cache_bytes(0);
        base.set_ple_pin_bytes(0);
        let mut st_base = State::new(&base.cfg);
        let base_logits = base.prefill(&mut st_base, &tokens, &mut |_| {});
        let prev_base = [7i64, 3];
        let base_rows = base.precompute_ple_rows(prev_base, &tokens);
        assert_eq!(prev_base, [7, 3], "precompute must not mutate caller prev");
        assert_eq!(base_rows.len(), tokens.len() * (base.cfg.n_embd / base.cfg.n_embd_ple));
        let mut manual = [7i64, 3];
        let mut want_rows = Vec::new();
        for &t in &tokens { want_rows.extend(base.ple_rows_inner(&mut manual, t, false)); }
        assert_eq!(base_rows, want_rows);
        assert_eq!(prev_base, [7, 3], "precompute must not mutate caller prev after calls");

        // Pinned + host caches prefetched and prewarmed from a profile file: identical embeddings/logits.
        let mut m = Model::load(&g).unwrap();
        m.set_engram_diagnostics(false);
        m.set_ple_prefetch(false);
        m.set_ple_cache_bytes(64 * row);
        m.set_ple_pin_bytes(64 * row);
        let (off, _drops) = fake_offload(usize::MAX, false);
        assert!(m.configure_ple_offload(off));
        let profile = dir.join("hot.rows");
        std::fs::write(&profile, "# hot PLE rows\n0 5\n1,3\n2\n2\n999999\n").unwrap();
        let n = m.prewarm_ple_profile(&profile).unwrap();
        assert_eq!(n, 3, "three valid unique rows prewarmed");
        let ps = m.ple_pin_stats();
        assert_eq!(ps.resident_rows, 3, "{ps:?}");
        assert!(ps.prefetch_inserted >= 3);
        // An invalid profile errors without changing outputs; missing/blank profiles return 0.
        let bad = dir.join("bad.rows");
        std::fs::write(&bad, "not-a-row\n").unwrap();
        assert!(m.prewarm_ple_profile(&bad).is_err());
        assert_eq!(m.prewarm_ple_profile_text("# empty\n\n").unwrap(), 0);
        assert_eq!(m.prewarm_ple_profile_text("999999 1\n").unwrap(), 0);
        // Candidate token hints are bounded hints and never mutate PLE history.
        let prev = [5i64, 2];
        assert_eq!(prev, [5, 2]);
        let _ = m.prefetch_ple_tokens(prev, &[1, 2, 3]);
        let _ = m.prefetch_ple_sequence(prev, &tokens);
        let _ = m.prefetch_ple_rows(&[0, 1, 2]);
        let mut st = State::new(&m.cfg);
        let logits = m.prefill(&mut st, &tokens, &mut |_| {});
        for (x, y) in base_logits.iter().zip(&logits) { assert_eq!(x.to_bits(), y.to_bits(), "prewarm/prefetch changed logits"); }
        assert_eq!(st.ple_prev, st_base.ple_prev);
        let mut prev_m = [-1i64, -1];
        let mut prev_b = [-1i64, -1];
        for &t in &tokens {
            let a = m.ple_embed(&mut prev_m, t);
            let b = base.ple_embed(&mut prev_b, t);
            for (x, y) in a.iter().zip(&b) { assert_eq!(x.to_bits(), y.to_bits(), "prewarm/prefetch changed PLE bits"); }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn qwen4exp_klsb_ple_decoded_row_cache_exact_parity_v2_v4() {
        let dir = std::env::temp_dir().join(format!("strata-ple-klsb-cache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for (tag, v4) in [("v2", None), ("v4", Some((true, true, Some(4u8)))), ("v4q0", Some((false, false, None)))] {
            let path = dir.join(format!("ple-{tag}.gguf"));
            make_qwen4exp_ple_fixture_opts(&path, 4, 2, 2, &[true, false, true, false], &[1, 2],
                PleFixtureOpts { ple_q4: true, ..Default::default() });
            let mut g = Gguf::open(&path).unwrap();
            let kpath = dir.join(format!("ple-{tag}.klsb"));
            if let Some((bitmap, compact, width)) = v4 {
                crate::expert_cache::klsb_v4_test::write_klsb_v4_for_q4(&kpath, &g, &["per_layer_token_embd.weight"], bitmap, compact, width);
            } else {
                crate::cpu_moe::klsb_test_util::write_klsb_for_q4(&kpath, &g, &["per_layer_token_embd.weight"]);
            }
            g.attach_klsb(&kpath).unwrap();
            let rows = [0u64, 1, 2, 3, 7, 8, 12, 15];
            let d = 32usize;
            let row_bytes = d * 4;
            // Uncached exact reference directly through the KLSB sidecar.
            let t = g.tensors.get("per_layer_token_embd.weight").unwrap();
            let raw = g.bytes(t);
            let mut want = vec![0f32; rows.len() * d];
            {
                let m_ref = Model::load(&g).unwrap();
                let ts = m_ref.w.get("per_layer_token_embd.weight").unwrap();
                if let Some(ks) = m_ref.klsb_slice(&ts) {
                    for (i, &r) in rows.iter().enumerate() {
                        ks.reconstruct_row_f32(r as usize, d, &mut want[i * d..(i + 1) * d]);
                        if ts.scale != 1.0 { for x in &mut want[i * d..(i + 1) * d] { *x *= ts.scale; } }
                    }
                } else {
                    panic!("{tag}: PLE table did not match the KLSB sidecar");
                }
            }
            let _ = raw;

            let mut base = Model::load(&g).unwrap();
            base.set_engram_diagnostics(false);
            base.set_ple_prefetch(false);
            base.set_ple_cache_bytes(0);
            base.set_ple_pin_bytes(0);
            let mut base_out = vec![0f32; rows.len() * d];
            base.ple_read(&rows, &mut base_out);
            for (x, y) in want.iter().zip(&base_out) { assert_eq!(x.to_bits(), y.to_bits(), "{tag}: uncached read differs from KLSB reference"); }

            // Host decoded-row cache + pinned exact tile cache: repeat reads hit the decoded cache with identical bits.
            let mut m = Model::load(&g).unwrap();
            m.set_engram_diagnostics(false);
            m.set_ple_prefetch(false);
            m.set_ple_cache_bytes(4 * row_bytes);
            m.set_ple_pin_bytes(4 * row_bytes);
            let (off, _drops) = fake_offload(usize::MAX, false);
            assert!(m.configure_ple_offload(off));
            let mut first = vec![0f32; rows.len() * d];
            m.ple_read(&rows, &mut first);
            for (x, y) in want.iter().zip(&first) { assert_eq!(x.to_bits(), y.to_bits(), "{tag}: cached first read differs from KLSB reference"); }
            let st1 = m.ple_cache_stats();
            let ps1 = m.ple_pin_stats();
            let mut second = vec![0f32; rows.len() * d];
            m.ple_read(&rows, &mut second);
            for (x, y) in want.iter().zip(&second) { assert_eq!(x.to_bits(), y.to_bits(), "{tag}: cached second read differs from KLSB reference"); }
            let st = m.ple_cache_stats();
            let ps = m.ple_pin_stats();
            assert!(st.hits > 0 || ps.hits > 0, "{tag}: decoded hot rows were not served from a cache ({st:?} {ps:?})");
            assert!(st.hits + ps.hits > st1.hits + ps1.hits, "{tag}: repeat read did not hit the decoded row cache");
            assert!(st.misses >= st1.misses && ps.misses >= ps1.misses, "{tag}: cache miss accounting regressed");
            // Token-level PLE output uses the same exact decoded bits.
            let mut prev_a = [-1i64, -1];
            let mut prev_b = [-1i64, -1];
            for &tok in &[1u32, 2, 3, 4, 5, 6, 7, 1] {
                let a = m.ple_embed(&mut prev_a, tok);
                let b = base.ple_embed(&mut prev_b, tok);
                for (x, y) in a.iter().zip(&b) { assert_eq!(x.to_bits(), y.to_bits(), "{tag}: PLE embedding differs after cache"); }
            }
            let _ = row_bytes;
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn tiny_draft_lora() -> crate::solospec::DraftLora {
        make_draft_lora(&[(0, "attn_q", 64, 64, 2)])
    }

    fn make_draft_lora(specs: &[(usize, &str, usize, usize, usize)]) -> crate::solospec::DraftLora {
        let mut factors = Vec::new();
        for &(layer, module, in_dim, out_dim, rank) in specs {
            let a: Vec<f32> = (0..rank * in_dim).map(|i| ((i % 17) as f32 - 8.0) * 0.01).collect();
            let b: Vec<f32> = (0..out_dim * rank).map(|i| ((i % 13) as f32 - 6.0) * 0.01).collect();
            factors.push(crate::solospec::DraftLoraFactor {
                layer, gguf_module: module.into(), gguf_tensor: format!("blk.{layer}.{module}.weight"),
                rank, in_dim, out_dim, scale: 0.5, a, b,
            });
        }
        crate::solospec::DraftLora { factors }
    }

    #[test]
    fn solospec_draft_lane_lora_only_and_verifier_bits_unchanged() {
        let dir = std::env::temp_dir().join(format!("strata_solo_draft_attn_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("qwen3.gguf");
        make_qwen3(&path, 0);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        let mut st = State::new(&m.cfg);
        for t in [1u32, 2] { let _ = m.step(&mut st, t); }
        let before = st.clone();
        let snap = st.snapshot_recurrent();
        let start = st.pos;
        let mut draft_tree = crate::spec_tree::DraftTree::new();
        let n1 = draft_tree.add_child(crate::spec_tree::ROOT, 4, 0.9, 1, crate::spec_tree::DraftSourceKind::Small, 0).unwrap();
        draft_tree.add_child(n1, 5, 0.9, 2, crate::spec_tree::DraftSourceKind::Small, 1).unwrap();
        let layout = crate::spec_tree::TreeVerificationLayout::from_tree_with_capacity(&draft_tree, 3, draft_tree.len(), 8).unwrap();
        let (_, bits_before) = m.tree_verify_greedy(&mut st, &snap, start, &layout).unwrap();
        assert_eq!(st.pos, start);

        let draft = tiny_draft_lora();
        let out_none = m.draft_block_forward(None, &st, 3, 3, None, 7).unwrap();
        let out_some = m.draft_block_forward(Some(&draft), &st, 3, 3, None, 7).unwrap();
        assert_eq!(out_none.logits.len(), 3);
        assert_eq!(out_some.logits.len(), 3);
        assert_eq!(out_some.hidden.len(), 3);
        assert!(out_some.logits[0].iter().zip(&out_none.logits[0]).any(|(a, b)| a.to_bits() != b.to_bits()),
            "draft adapter delta did not change draft logits");
        // Base state (prefix KV and positions) is untouched by the cloned read-only draft lane.
        assert_eq!(st.pos, before.pos);
        assert_eq!(st.rope_pos, before.rope_pos);
        assert_eq!(st.snapshot_recurrent(), before.snapshot_recurrent());
        for (a, b) in st.layers.iter().zip(&before.layers) {
            match (a, b) {
                (LayerState::Attn { k: k1, v: v1, ik: i1 }, LayerState::Attn { k: k2, v: v2, ik: i2 }) => {
                    assert_eq!(k1, k2); assert_eq!(v1, v2); assert_eq!(i1, i2);
                }
                (LayerState::Recurrent { conv: c1, s: s1 }, LayerState::Recurrent { conv: c2, s: s2 }) => {
                    assert_eq!(c1, c2); assert_eq!(s1, s2);
                }
                _ => panic!("state layer kind changed"),
            }
        }
        // Verifier logits stay bit-identical after binding/running the draft adapter.
        let (_, bits_after) = m.tree_verify_greedy(&mut st, &snap, start, &layout).unwrap();
        assert_eq!(bits_before.len(), bits_after.len());
        for (ra, rb) in bits_before.iter().zip(&bits_after) {
            assert_eq!(ra.len(), rb.len());
            for (a, b) in ra.iter().zip(rb) { assert_eq!(a.to_bits(), b.to_bits(), "verifier logits changed with SoloSpec adapter load"); }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn solospec_draft_qwen35_recurrent_read_only_and_dense_gate_lora() {
        let dir = std::env::temp_dir().join(format!("strata_solo_draft_qwen35_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("qwen35.gguf");
        make_qwen35_tiny(&path, 0);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        assert_eq!(m.cfg.layers, [LayerKind::Delta, LayerKind::Attn]);
        let mut st = State::new(&m.cfg);
        let _ = m.step(&mut st, 1);
        let before = st.clone();
        let draft = make_draft_lora(&[(0, "attn_qkv", 64, 16, 2), (1, "attn_q", 64, 128, 2)]);
        let out_plain = m.draft_block_forward(None, &st, 2, 2, None, 7).unwrap();
        let out_lora = m.draft_block_forward(Some(&draft), &st, 2, 2, None, 7).unwrap();
        assert_eq!(out_lora.logits.len(), 2);
        assert!(out_lora.logits.iter().all(|r| r.len() == m.cfg.n_vocab && r.iter().all(|v| v.is_finite())));
        assert!(out_lora.hidden.iter().all(|r| r.len() == m.cfg.n_embd));
        assert!(out_lora.logits[0].iter().zip(&out_plain.logits[0]).any(|(a, b)| a.to_bits() != b.to_bits()));
        // Recurrent DeltaNet state (conv/s) and attention prefix KV remain exactly the committed prefix.
        assert_eq!(st.pos, before.pos);
        assert_eq!(st.snapshot_recurrent(), before.snapshot_recurrent());
        for (a, b) in st.layers.iter().zip(&before.layers) {
            if let (LayerState::Attn { k: k1, v: v1, .. }, LayerState::Attn { k: k2, v: v2, .. }) = (a, b) {
                assert_eq!(k1, k2);
                assert_eq!(v1, v2);
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn solospec_embedding_exact_bf16_and_lossy_reject() {
        let dir = std::env::temp_dir().join(format!("strata_solo_embed_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let bf = dir.join("bf16.gguf");
        make_qwen3_bf16_embedding(&bf, 0);
        let gb = Gguf::open(&bf).unwrap();
        let mb = Model::load(&gb).unwrap();
        let emb = mb.solospec_embedding().unwrap();
        assert_eq!((emb.vocab, emb.dim, emb.exact_from_klsb), (8, 64, false));
        assert_eq!(emb.bytes.len(), 8 * 64 * 2);
        assert_eq!(emb.values.len(), 8 * 64);
        assert_eq!(emb.sha256_hex, crate::solospec::sha256_hex(&emb.bytes));
        for (i, v) in emb.values.iter().enumerate() {
            let lo = emb.bytes[2 * i];
            let hi = emb.bytes[2 * i + 1];
            assert_eq!(v.to_bits(), half::bf16::from_bits(u16::from_le_bytes([lo, hi])).to_f32().to_bits());
        }
        let f32_path = dir.join("f32.gguf");
        crate::testutil::make_qwen3(&f32_path, 0);
        let gf = Gguf::open(&f32_path).unwrap();
        let mf = Model::load(&gf).unwrap();
        let err = mf.solospec_embedding().unwrap_err().to_string();
        assert!(err.contains("exact BF16") && err.contains("Q4"), "{err}");
        assert!(mf.solospec_draft_support().is_ok(), "draft LoRA lane itself must not require the LiteTree BF16 head embedding");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn solospec_carry_alignment_mask_soft_embedding_and_reset() {
        let (vocab, dim) = (8usize, 4usize);
        let mut carry = SoloSpecCarryState::new(4, 7, 2).unwrap();
        // 3 committed positions: each row's top-2 includes the mask token on row 0 to exercise mask exclusion.
        let rows = [
            [100.0f32, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0, 50.0],
            [-5.0, -4.0, 3.0, 2.0, 0.0, -1.0, -2.0, -9.0],
            [1.0, 0.0, -1.0, -2.0, 4.0, 3.5, -3.0, 6.0],
        ];
        let flat: Vec<f32> = rows.iter().flatten().copied().collect();
        carry.update_after_commit(&flat, 3, vocab, 0.0, 6).unwrap();
        let c = carry.carry().expect("carry stored");
        assert_eq!(c.rows().len(), 4);
        assert_eq!(c.row(0).unwrap().tokens[0], 6, "row 0 anchors the bonus token");
        assert!((c.row(0).unwrap().probs[0] - 1.0).abs() < 1e-6);
        // Row 0's distribution zeroed mask token 7 and renormalized the non-mask mass to 1.
        let r1 = c.row(1).unwrap();
        assert!(r1.tokens.contains(&0));
        assert!(r1.has_non_mask_mass(7));
        if let Some(mi) = r1.tokens.iter().position(|&t| t == 7) { assert_eq!(r1.probs[mi], 0.0); }
        let mass: f32 = r1.tokens.iter().zip(&r1.probs).filter(|(t, _)| **t != 7).map(|(_, p)| *p).sum();
        assert!((mass - 1.0).abs() < 1e-5, "carry non-mask mass {mass}");
        let emb: Vec<f32> = (0..vocab * dim).map(|i| i as f32 * 0.25).collect();
        let (soft, hits) = carry.masked_embeddings(&emb, vocab, dim, 7, 3).unwrap();
        assert!(hits > 0, "soft carry should hit at least one masked draft row");
        assert_eq!(soft.len(), 3);
        for (i, row) in soft.iter().enumerate() {
            match row {
                Some(e) => assert!(e.len() == dim && e.iter().all(|v| v.is_finite()) && e.iter().any(|v| *v != 0.0), "row {i}"),
                None => {}
            }
        }
        // EOS/cap stops reset carry; a reset carry yields no hits and no stale embeddings.
        carry.finish_round(&flat, 3, vocab, 0.0, Some(0), &[0], true).unwrap();
        assert!(carry.carry().is_none());
        let (soft, hits) = carry.masked_embeddings(&emb, vocab, dim, 7, 3).unwrap();
        assert_eq!(hits, 0);
        assert!(soft.iter().all(Option::is_none));
        // Positive-mass updates survive a normal non-EOS round and reset explicitly.
        carry.finish_round(&flat, 3, vocab, 0.0, Some(2), &[0], false).unwrap();
        assert!(carry.carry().is_some());
        carry.reset();
        assert!(carry.carry().is_none());
    }

    #[test]
    fn solospec_draft_lane_fails_closed_for_unsupported_arch_and_features() {
        let dir = std::env::temp_dir().join(format!("strata_solo_unsupported_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("qwen4exp.gguf");
        make_qwen4exp_fixture(&path);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        assert!(matches!(m.cfg.arch.as_str(), "qwen4exp" | "qwen3" | "qwen35") || !m.cfg.arch.is_empty());
        let err = m.solospec_draft_support().unwrap_err().to_string();
        assert!(err.contains("SoloSpec draft lane") && (err.contains("unsupported") || err.contains("Qwen4Exp")),
            "unsupported Qwen4Exp-family must fail closed with a clear message: {err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

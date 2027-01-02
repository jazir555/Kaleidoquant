//! Chunked prefill: the prompt runs through each layer `chunk` tokens at a time with tensor-core GEMMs. Routed experts
//! run as grouped GEMMs over the chunk's (token, expert) pairs sorted by expert; experts not resident in the cache are
//! copied into a small staging area, a group of them at a time, each group's copy beside the previous group's GEMMs.

use super::{Ffn, GpuModel, HcAt, Mixer};
use anyhow::Context;
use crate::backend::{BATCHED, Backend, Buf, GEMM_BM, GpuTensor, MOE_GATE_X, SAME_X};
use crate::expert_cache::{DmaStage, ExpertCache, MATS, Mat};
use crate::model::Model;
use crate::weights::Prefetch;
use super::pf_prof::{self, Pp};

/// What one part of a pipelined prefill hands the next: the chunk's `n` hidden-row values in `buf` (pinned, reused)
/// or else in `xs`, and the PLE input.
#[derive(Default)]
pub(super) struct HandOut {
    buf: Option<Box<dyn crate::backend::SharedHost>>,
    pub(super) xs: Vec<f32>,
    pe: Vec<f32>,
    n: usize,
}

/// Experts staged per group when a layer routes to experts outside the cache. Staging holds `stage_groups()` groups.
const STAGE: usize = 16;

/// `STRATA_ZERO_COPY_EXPERTS=1`: the GEMMs of a missed expert read its weights in place, from the file pages
/// `STRATA_MLOCK_EXPERTS` registered with the device (`Backend::host_ptr`, HIP only), instead of a staged copy.
/// Off by default because it is slower. A direct read moves the same bytes over the link as the copy (an expert's
/// second 128-slot tile comes from the cache), but kernel reads reach ~11.8 GB/s against the DMA's 14.1, and blocks
/// waiting on the bus hold the CUs that the resident experts' tiles would use. RX 9070 XT on PCIe 3.0 x16, this step loop
/// on 10 GB of Qwen3.8-Flash-Next UD-IQ4_XS experts with a 4096-token chunk's slot counts: 2.91 ms a step staged,
/// 4.18 in place. Prefill, two runs each: pp 9000 953/1023 tok/s staged, 879/906 in place; pp 32000 1005/1001
/// staged, 894/892 in place. The logits are bit-identical either way.
static ZERO_COPY: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("STRATA_ZERO_COPY_EXPERTS").is_some_and(|v| v != "0"));
static MTP_FILL_FULL: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("STRATA_MTP_FILL_FULL").is_some_and(|v| v == "1"));
#[cfg(test)]
static TEST_KLSB_PREFILL_GPU_LAYERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Prefill fix kill-switches (all fixes default ON except `STRATA_PF_EARLY` and `STRATA_PF_AHEAD`, which default
/// OFF to avoid speculative waste; `STRATA_PF_EARLY=1` and `STRATA_PF_AHEAD=1` opt back in):
/// `STRATA_PF_ASYNC_READS=0` router-id/h-row fetches go back to synchronous `get`s; `STRATA_PF_EARLY` enables
/// early (ahead-of-router) staging including the bounded-mode allowance; `STRATA_PF_EARLY_BUDGET_MB` caps the
/// bytes one layer may stage early (default 64 MiB, capped at 512 MiB unless `STRATA_PF_EARLY_BUDGET_UNCAP`,
/// and furthermore capped by the physical staging buffer);
/// `STRATA_PF_STAGE_GROUPS` sets the staging-section count (the copy/compute lag is groups-1 steps). The
/// default keeps the established lag of 2: a deeper lag reorders the per-step accumulation into `ye` and can
/// move low-order FP bits, so groups > 3 is an explicit opt-in, not the default.
static PF_ASYNC_READS: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("STRATA_PF_ASYNC_READS").is_none_or(|v| v != "0"));
static PF_EARLY: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("STRATA_PF_EARLY").is_some_and(|v| v == "1"));
static PF_EARLY_BUDGET_BYTES: std::sync::LazyLock<u64> = std::sync::LazyLock::new(|| {
    let mb: u64 = std::env::var("STRATA_PF_EARLY_BUDGET_MB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(64);
    let mb = if std::env::var_os("STRATA_PF_EARLY_BUDGET_UNCAP").is_some() { mb } else { mb.min(512) };
    mb.saturating_mul(1 << 20)
});

/// Verification counters for the prefill fixes (read with `pf_fix_counters`; also mirrored for KLSB layers by
/// `crate::backend::klsb_gpu_prof`). Residency/timing only: none of these move a single logit bit.
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
static PF_CPU_EXPERTS_SPLIT: AtomicU64 = AtomicU64::new(0);
static PF_CPU_EXPERTS_CACHED: AtomicU64 = AtomicU64::new(0);
static PF_CPU_EXPERTS_FALLBACK: AtomicU64 = AtomicU64::new(0);
static PF_CPU_FRAC_ZERO_LAYERS: AtomicU64 = AtomicU64::new(0);
static PF_ADJUST_SKIPPED_ZERO: AtomicU64 = AtomicU64::new(0);
static PF_SETTLE_DEFERRED: AtomicU64 = AtomicU64::new(0);
static PF_SETTLE_RUN_PARTS: AtomicU64 = AtomicU64::new(0);
static PF_SETTLE_AT_ENTRY: AtomicU64 = AtomicU64::new(0);
static PF_EARLY_STAGED_EXPERTS: AtomicU64 = AtomicU64::new(0);
static PF_EARLY_STAGED_BYTES: AtomicU64 = AtomicU64::new(0);
static PF_EARLY_USED_EXPERTS: AtomicU64 = AtomicU64::new(0);
static PF_IDS_ASYNC_ISSUED: AtomicU64 = AtomicU64::new(0);
static PF_IDS_ASYNC_FALLBACK: AtomicU64 = AtomicU64::new(0);
static PF_HROWS_ASYNC_ISSUED: AtomicU64 = AtomicU64::new(0);
static PF_HROWS_ASYNC_FALLBACK: AtomicU64 = AtomicU64::new(0);
static PF_SIDE_NEED_HITS: AtomicU64 = AtomicU64::new(0);
static PF_SIDE_NEED_MISSES: AtomicU64 = AtomicU64::new(0);
static PF_GROUPED_DENSE_LAUNCHES: AtomicU64 = AtomicU64::new(0);
static PF_GROUPED_DENSE_FALLBACK: AtomicU64 = AtomicU64::new(0);
static PF_GROUPED_ATTN_LAUNCHES: AtomicU64 = AtomicU64::new(0);
static PF_GROUPED_ATTN_FALLBACK_ROWS: AtomicU64 = AtomicU64::new(0);
static PF_GROUPED_ATTN_STEP_PUTS: AtomicU64 = AtomicU64::new(0);
static PF_GROUPED_ATTN_ROWS: AtomicU64 = AtomicU64::new(0);
/// Wave 5 prefill phase counters: expert-uses (token,expert pairs) by serve class, the
/// exact-cache-warm experts the staged-GPU-first order now stages instead of diverting to
/// the CPU worker, staging htod wall, the CPU exact serve wall, and the two host joins
/// (router ids, h rows) inside the MOE window. Timing/residency only — no logit moves.
static PF_SERVE_POOL_EXPERTS: AtomicU64 = AtomicU64::new(0);
static PF_SERVE_POOL_PAIRS: AtomicU64 = AtomicU64::new(0);
static PF_SERVE_STAGED_EXPERTS: AtomicU64 = AtomicU64::new(0);
static PF_SERVE_STAGED_PAIRS: AtomicU64 = AtomicU64::new(0);
static PF_SERVE_CPU_EXPERTS: AtomicU64 = AtomicU64::new(0);
static PF_SERVE_CPU_PAIRS: AtomicU64 = AtomicU64::new(0);
static PF_SERVE_CPU_CACHED_PAIRS: AtomicU64 = AtomicU64::new(0);
static PF_CACHED_TO_GPU_EXPERTS: AtomicU64 = AtomicU64::new(0);
static PF_CACHED_TO_GPU_PAIRS: AtomicU64 = AtomicU64::new(0);
static PF_STAGE_HTOD_US: AtomicU64 = AtomicU64::new(0);
static PF_STAGE_CALLS: AtomicU64 = AtomicU64::new(0);
static PF_ACTIVE_ROWS_BYTES: AtomicU64 = AtomicU64::new(0);
static PF_ACTIVE_ROWS_GROUPS: AtomicU64 = AtomicU64::new(0);
static PF_ACTIVE_ROWS_TILES: AtomicU64 = AtomicU64::new(0);
static PF_ACTIVE_ROWS_FALLBACK: AtomicU64 = AtomicU64::new(0);
static PF_ACTIVE_ROWS: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
    std::env::var("STRATA_PF_ACTIVE_ROWS").map_or(false, |v| v.trim() == "1")
});
static PF_ACTIVE_ROWS_STREAM: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
    std::env::var("STRATA_PF_ACTIVE_ROWS_STREAM").map_or(false, |v| v.trim() == "1")
});
static PF_ACTIVE_ROWS_BAND: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| {
    std::env::var("STRATA_PF_ACTIVE_ROWS_BAND").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(256).max(1)
});
static PF_CPU_EXACT_US: AtomicU64 = AtomicU64::new(0);
static PF_CPU_EXACT_CALLS: AtomicU64 = AtomicU64::new(0);
static PF_IDS_JOIN_US: AtomicU64 = AtomicU64::new(0);
static PF_HROWS_JOIN_US: AtomicU64 = AtomicU64::new(0);
/// Wave 6 staging overlap: host time in the parallel page-touch that faults a group's
/// Q4/rec/idx pages before its `htod`s (subset of `PF_STAGE_HTOD_US`), the bounded
/// tracked-prefetch wait before a group's upload, and tracked batches enqueued at
/// plan time. Timing/residency only — no logit moves.
static PF_STAGE_TOUCH_US: AtomicU64 = AtomicU64::new(0);
pub(crate) static PF_STAGE_WAIT_US: AtomicU64 = AtomicU64::new(0);
static PF_STAGE_ENQ: AtomicU64 = AtomicU64::new(0);
static PF_STAGE_PACE_US: AtomicU64 = AtomicU64::new(0);
static PF_STAGE_PACE_SLEEPS: AtomicU64 = AtomicU64::new(0);
/// Prefill fix phase attribution (host wall in us; bytes on the clean file-backed pread path).
/// Disjoint windows: `PF_PHASE_STAGE_WALL_US` = group uploads (early + beside, incl. prefetch wait),
/// `PF_PHASE_GEMM_WALL_US` = grouped GEMM issue inside `beside`, `PF_PHASE_JOIN_WALL_US` = host
/// blocking joins (`copy_join` + `beside` entry join + `beside_join`). Residency/timing only.
static PF_PHASE_STAGE_WALL_US: AtomicU64 = AtomicU64::new(0);
static PF_PHASE_GEMM_WALL_US: AtomicU64 = AtomicU64::new(0);
static PF_PHASE_JOIN_COPY_US: AtomicU64 = AtomicU64::new(0);
static PF_PHASE_JOIN_BESIDE_ENTRY_US: AtomicU64 = AtomicU64::new(0);
static PF_PHASE_JOIN_BESIDE_US: AtomicU64 = AtomicU64::new(0);
static PF_STAGE_PREFETCH_ENQ_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static PF_STAGE_PREFETCH_USED_BYTES: AtomicU64 = AtomicU64::new(0);
static PF_STAGE_PREFETCH_AHEAD_BYTES: AtomicU64 = AtomicU64::new(0);
static PF_STAGE_PREFETCH_AHEAD_USED_BYTES: AtomicU64 = AtomicU64::new(0);
static PF_STAGE_PREFETCH_DROP_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static PF_STAGE_PREFETCH_TIMEOUT_BYTES: AtomicU64 = AtomicU64::new(0);
/// One-line `exact_chunk_covered` clause diagnostic (wave 6): prints cfg feature
/// flags, per-layer mixer/FFN counts and which covered clauses fail, once per process.
static CHUNK_COVERED_DIAG: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Bounded layer-ahead prefetch is ON by default: parallel workers pread the exact Q4/rec/idx bytes
/// directly into the pinned bounce ring, so no weight/sidecar mmap page enters this process's working
/// set (no wave-11 ~50 GiB fault storm), every staged byte is read once, and NVMe latency overlaps the
/// grouped GEMMs. `STRATA_PF_STAGE_PREFETCH=0` is the disable kill-switch. `STRATA_PF_STAGE_TOUCH=1` and
/// `STRATA_PF_STAGE_PACE=1` stay OFF by default (they caused the wave-11 fault storm / pace throttling);
/// `STRATA_PF_STAGE_PACE=0` explicitly disables pacing. All counters stay defined and preserved.
static PF_STAGE_TOUCH: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("STRATA_PF_STAGE_TOUCH").is_some_and(|v| v == "1"));
static PF_STAGE_PREFETCH: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("STRATA_PF_STAGE_PREFETCH").is_none_or(|v| v != "0"));
static PF_STAGE_PACE: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("STRATA_PF_STAGE_PACE").is_some_and(|v| v == "1"));
const PF_STAGE_PACE_RATE: f64 = 512.0 * 1024.0 * 1024.0;
const PF_STAGE_PACE_BURST: f64 = 256.0 * 1024.0 * 1024.0;
const PF_STAGE_TOUCH_BATCH_BYTES: usize = 128 << 20;

/// One persistent fill-style `DmaStage` for prefill's Q4+sidecar staging: its 16×8 MiB pinned
/// bounce ring preads the GGUF/KLSB bytes so staging never faults mmap pages into the process
/// working set. It resolves `Backend::dma_staging()` (the fill offload instance, disjoint from
/// PLE offload's 4 slots); `mark`/`join` order its side-stream copies with the main queue's reads
/// of `pf.staging`. Kept for the process lifetime so the bounce ring and its governor charge are
/// allocated once, not per chunk.
static PF_STAGE_DMA: std::sync::Mutex<Option<(usize, DmaStage)>> = std::sync::Mutex::new(None);

const PF_PREAD_AHEAD_CAP_BYTES: u64 = 96 << 20;
static PF_AHEAD: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("STRATA_PF_AHEAD").is_some_and(|v| v == "1"));
static PF_PREAD_WORKERS: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| {
    std::env::var("STRATA_PF_PREAD_WORKERS").ok().and_then(|v|
        v.trim().parse().ok()).unwrap_or(4).clamp(1, 4)
});
pub(crate) const PF_PREAD_WAIT: std::time::Duration = std::time::Duration::from_millis(250);
type PfPreadJob = (std::path::PathBuf, u64, usize);

static PF_RING: std::sync::RwLock<Option<std::sync::Arc<crate::expert_cache::PfRing>>> = std::sync::RwLock::new(None);

fn pf_current_ring() -> std::sync::Arc<crate::expert_cache::PfRing> {
    if let Some(r) = PF_RING.read().unwrap_or_else(|e| e.into_inner()).clone() { return r; }
    let mut w = PF_RING.write().unwrap_or_else(|e| e.into_inner());
    w.get_or_insert_with(|| crate::expert_cache::PfRing::new(None).expect("allocate prefill bounce ring")).clone()
}

#[derive(Default)]
struct PfBatchState { remaining: usize, failed: bool }

#[derive(Clone)]
struct PfPreadToken(std::sync::Arc<(std::sync::Mutex<PfBatchState>, std::sync::Condvar)>);

impl PfPreadToken {
    fn new(chunks: usize) -> Self {
        Self(std::sync::Arc::new((std::sync::Mutex::new(PfBatchState { remaining: chunks, failed: false }), std::sync::Condvar::new())))
    }
    fn done(&self, ok: bool) {
        let (lock, cv) = &*self.0;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        st.remaining = st.remaining.saturating_sub(1);
        st.failed |= !ok;
        if st.remaining == 0 { cv.notify_all(); }
    }
    fn wait(&self, max: std::time::Duration) -> bool {
        let t0 = std::time::Instant::now();
        let (lock, cv) = &*self.0;
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut waited = false;
        let ready = loop {
            if st.remaining == 0 { break !st.failed; }
            let el = t0.elapsed();
            if el >= max { break false; }
            waited = true;
            let (g, _) = cv.wait_timeout(st, max - el).unwrap_or_else(|e| e.into_inner());
            st = g;
        };
        if waited {
            PF_STAGE_WAIT_US.fetch_add(t0.elapsed().as_micros() as u64, Relaxed);
        }
        ready
    }
}

struct PfPreadChunk { seq: u64, key: (std::path::PathBuf, u64, usize), token: PfPreadToken }
struct PfPreadState { q: std::collections::VecDeque<PfPreadChunk> }
static PF_PREAD_Q: std::sync::OnceLock<(std::sync::Arc<std::sync::Mutex<PfPreadState>>, std::sync::Arc<std::sync::Condvar>)> = std::sync::OnceLock::new();
static PF_AHEAD_RANGES: std::sync::Mutex<Option<(usize, Vec<(std::path::PathBuf, u64, u64)>)>> = std::sync::Mutex::new(None);

fn pf_pread_into(f: &std::fs::File, mut off: u64, buf: &mut [u8]) -> std::io::Result<()> {
    crate::expert_cache::global_pace_consume(buf.len() as u64);
    let mut done = 0usize;
    while done < buf.len() {
        let n = {
            #[cfg(unix)]
            { use std::os::unix::fs::FileExt; f.read_at(&mut buf[done..], off) }
            #[cfg(windows)]
            { use std::os::windows::fs::FileExt; f.seek_read(&mut buf[done..], off) }
            #[cfg(not(any(unix, windows)))]
            { let _ = off; Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "pread unsupported")) }
        }?;
        if n == 0 { return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "pread read-ahead hit EOF")); }
        done += n;
        off += n as u64;
    }
    Ok(())
}

fn pf_pread_worker(lock: &std::sync::Mutex<PfPreadState>, cv: &std::sync::Condvar) {
    #[cfg(windows)]
    {
        unsafe extern "system" {
            fn GetCurrentThread() -> *mut core::ffi::c_void;
            fn SetThreadPriority(thread: *mut core::ffi::c_void, level: i32) -> i32;
        }
        unsafe { SetThreadPriority(GetCurrentThread(), -1); }
    }
    let mut files: std::collections::HashMap<std::path::PathBuf, crate::expert_cache::PreadFiles> = std::collections::HashMap::new();
    loop {
        let chunk = {
            let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
            while st.q.is_empty() { st = cv.wait(st).unwrap_or_else(|e| e.into_inner()); }
            st.q.pop_front().unwrap()
        };
        let ring = pf_current_ring();
        let (path, off, n) = &chunk.key;
        let mut ok = false;
        let f = match files.entry(path.clone()) {
            std::collections::hash_map::Entry::Occupied(e) => Some(e.into_mut()),
            std::collections::hash_map::Entry::Vacant(e) =>
                crate::expert_cache::open_pread_file(path).ok().map(|f| e.insert(f)),
        };
        crate::expert_cache::pace_avail_pause();
        match ring.take_slot(chunk.seq) {
            Ok(Some((idx, mut guard))) => {
                if let Some(f) = &f {
                    crate::expert_cache::global_pace_wait(crate::expert_cache::global_pace_cfg().0);
                    ok = f.read(*off, &mut guard.as_mut_buf()[..*n]).is_ok();
                    if ok { crate::expert_cache::global_pace_charge(*n as u64); }
                }
                drop(guard);
                if ok { ring.publish(chunk.seq, chunk.key.clone(), idx); }
                else { ring.fail_key(chunk.key.clone()); ring.recycle(idx, false); }
            }
            Ok(None) => { ring.fail_key(chunk.key.clone()); ok = true; }
            Err(_) => { ring.fail_key(chunk.key.clone()); ok = false; }
        }
        chunk.token.done(ok);
    }
}

fn pf_pread_enqueue(jobs: Vec<PfPreadJob>) -> Option<(PfPreadToken, u64)> {
    let jobs = crate::expert_cache::pf_pread_dedup(jobs);
    if jobs.is_empty() || !*PF_STAGE_PREFETCH { return None; }
    let bytes: u64 = jobs.iter().map(|&(_, _, n)| n as u64).sum();
    if bytes == 0 { return None; }
    pace_stage_touch(bytes);
    let slot_bytes = crate::expert_cache::PF_RING_SLOT_BYTES.min(pf_current_ring().slot_bytes());
    let chunks: usize = jobs.iter().map(|&(_, _, n)| n.div_ceil(slot_bytes)).sum();
    let (lock, cv) = PF_PREAD_Q.get_or_init(|| {
        let pair = (std::sync::Arc::new(std::sync::Mutex::new(PfPreadState { q: std::collections::VecDeque::new() })),
                    std::sync::Arc::new(std::sync::Condvar::new()));
        for w in 0..*PF_PREAD_WORKERS {
            let (l, c) = (pair.0.clone(), pair.1.clone());
            std::thread::Builder::new().name(format!("pf-pread-{w}"))
                .spawn(move || pf_pread_worker(&l, &c)).expect("spawn pf-pread read-ahead thread");
        }
        pair
    });
    let token = PfPreadToken::new(chunks);
    let ring = pf_current_ring();
    {
        let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
        for (path, off, len) in jobs {
            let mut done = 0usize;
            while done < len {
                let n = (len - done).min(slot_bytes);
                let seq = ring.reserve();
                ring.note_queued((path.clone(), off + done as u64, n));
                st.q.push_back(PfPreadChunk { seq, key: (path.clone(), off + done as u64, n), token: token.clone() });
                done += n;
            }
        }
    }
    cv.notify_all();
    PF_STAGE_PREFETCH_ENQ_BYTES.fetch_add(bytes, Relaxed);
    PF_STAGE_ENQ.fetch_add(1, Relaxed);
    Some((token, bytes))
}

fn pf_overlap_bytes(jobs: &[PfPreadJob], ahead: &[(std::path::PathBuf, u64, u64)]) -> u64 {
    let mut used = 0u64;
    for (p, o, n) in jobs {
        if *n == 0 { continue; }
        let (a, b) = (*o, *o + *n as u64);
        for (q, c, d) in ahead {
            if p == q {
                let (lo, hi) = (a.max(*c), b.min(*c + *d));
                if hi > lo { used += hi - lo; }
            }
        }
    }
    used
}

/// Map mmap byte ranges returned by `group_ranges` / `cold_ranges_for_next` to `(file, offset, len)` for the
/// clean pread path, covering the layer's GGUF Q4 tensors and (when sidecar-backed) their idx/rec spans.
struct PfSpan { start: usize, end: usize, path: std::path::PathBuf, file_off: u64 }
struct PfSpanTable { spans: Vec<PfSpan> }

fn pf_span_table(m: &Model, il: usize) -> PfSpanTable {
    let anon = m.w.g.anon_spans();
    let mut spans = Vec::new();
    for info in m.w.g.tensors.values() {
        let b = m.w.g.bytes(info);
        let (s, l) = (b.as_ptr() as usize, b.len());
        if l == 0 || anon.iter().any(|&(a, n)| s >= a && s + l <= a + n) { continue; }
        let (p, off) = m.w.g.file_of(info);
        spans.push(PfSpan { start: s, end: s + l, path: p.to_path_buf(), file_off: off });
    }
    if let Some(ks) = m.w.g.klsb() {
        for name in MATS {
            let Ok(w) = m.w.layer(il, name) else { continue };
            let Some(s) = m.klsb_slice(&w) else { continue };
            let (idx, rec) = ks.entry_slices_strict(s.entry);
            let path = ks.file_path().to_path_buf();
            if !idx.is_empty() {
                spans.push(PfSpan { start: idx.as_ptr() as usize, end: idx.as_ptr() as usize + idx.len(),
                                    path: path.clone(), file_off: s.entry.idx_off });
            }
            if !rec.is_empty() {
                spans.push(PfSpan { start: rec.as_ptr() as usize, end: rec.as_ptr() as usize + rec.len(),
                                    path, file_off: s.entry.rec_off });
            }
        }
    }
    spans.sort_unstable_by_key(|s| s.start);
    PfSpanTable { spans }
}

impl PfSpanTable {
    fn resolve(&self, ranges: &[(usize, usize)]) -> Vec<PfPreadJob> {
        let mut out = Vec::with_capacity(ranges.len());
        for &(addr, len) in ranges {
            if len == 0 { continue; }
            let end = addr.saturating_add(len);
            let k = self.spans.partition_point(|s| s.start <= addr);
            if let Some(s) = k.checked_sub(1).and_then(|k| self.spans.get(k)) {
                if end <= s.end {
                    out.push((s.path.clone(), s.file_off + (addr - s.start) as u64, len));
                }
            }
        }
        out
    }
}

const ENGRAM_ALIGN: usize = 64 << 10;

static ENGRAM_ARENA_ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
    std::env::var_os("STRATA_ENGRAM_ARENA").is_none_or(|v| v != "0")
});
static ENGRAM_ARENA_MB: std::sync::LazyLock<Option<u64>> = std::sync::LazyLock::new(|| {
    std::env::var("STRATA_ENGRAM_ARENA_MB").ok().and_then(|v| v.trim().parse::<u64>().ok())
});
static ENGRAM_ARENA: std::sync::Mutex<Option<(usize, EngramArena)>> = std::sync::Mutex::new(None);

static PF_ENGRAM_PINNED_BYTES: AtomicU64 = AtomicU64::new(0);
static PF_ENGRAM_SLOTS: AtomicU64 = AtomicU64::new(0);
static PF_ENGRAM_TENSORS: AtomicU64 = AtomicU64::new(0);
static PF_ENGRAM_BASE_TILES: AtomicU64 = AtomicU64::new(0);
static PF_ENGRAM_REBASED_TILES: AtomicU64 = AtomicU64::new(0);
static PF_ENGRAM_PREAD_BYTES: AtomicU64 = AtomicU64::new(0);
static PF_ENGRAM_SKIPPED_REBASE_BYTES: AtomicU64 = AtomicU64::new(0);
static PF_ENGRAM_EXPERTS: AtomicU64 = AtomicU64::new(0);
static PF_ENGRAM_LAYERS: AtomicU64 = AtomicU64::new(0);
static PF_ENGRAM_INIT_FAIL: AtomicU64 = AtomicU64::new(0);

struct EngramMatrix {
    q4_file: (std::path::PathBuf, u64),
    rec_file: (std::path::PathBuf, u64),
    idx_file: (std::path::PathBuf, u64),
    idx_src: usize,
    idx_len: usize,
    idx_width: usize,
    q4_off: usize,
    rec_off: usize,
    idx_off: usize,
    bytes_e: usize,
    blocks_e: u64,
    elems_e: u64,
    n_elems: u64,
    rec_bytes: u64,
    idx32: bool,
}

struct EngramLayer {
    il: usize,
    slot: usize,
    mats: [EngramMatrix; 3],
    slot_len: usize,
}

struct EngramSlot {
    layer: Option<usize>,
    populated: Vec<u64>,
    host: usize,
    dev: u64,
}

struct EngramArenaInner {
    _backing: Vec<u8>,
    n_expert: usize,
    slots: std::sync::Mutex<Vec<EngramSlot>>,
    layers: Vec<Option<EngramLayer>>,
}

#[derive(Clone)]
struct EngramArena(std::sync::Arc<EngramArenaInner>);

fn engram_span_table(m: &Model) -> PfSpanTable {
    let anon = m.w.g.anon_spans();
    let mut spans = Vec::new();
    for info in m.w.g.tensors.values() {
        let b = m.w.g.bytes(info);
        let (s, l) = (b.as_ptr() as usize, b.len());
        if l == 0 || anon.iter().any(|&(a, n)| s >= a && s + l <= a + n) { continue; }
        let (p, off) = m.w.g.file_of(info);
        spans.push(PfSpan { start: s, end: s + l, path: p.to_path_buf(), file_off: off });
    }
    if let Some(ks) = m.w.g.klsb() {
        let path = ks.file_path().to_path_buf();
        for il in 0..m.cfg.n_layer {
            for name in MATS {
                let Ok(w) = m.w.layer(il, name) else { continue };
                let Some(s) = m.klsb_slice(&w) else { continue };
                let (idx, rec) = ks.entry_slices_strict(s.entry);
                if !idx.is_empty() {
                    spans.push(PfSpan { start: idx.as_ptr() as usize, end: idx.as_ptr() as usize + idx.len(),
                                        path: path.clone(), file_off: s.entry.idx_off });
                }
                if !rec.is_empty() {
                    spans.push(PfSpan { start: rec.as_ptr() as usize, end: rec.as_ptr() as usize + rec.len(),
                                        path: path.clone(), file_off: s.entry.rec_off });
                }
            }
        }
    }
    spans.sort_unstable_by_key(|s| s.start);
    PfSpanTable { spans }
}

fn engram_layer_desc(m: &Model, il: usize, table: &PfSpanTable) -> Option<EngramLayer> {
    let n_expert = m.cfg.n_expert;
    if n_expert == 0 { return None; }
    let ks_all = m.w.g.klsb()?;
    let mut mats = Vec::with_capacity(3);
    let mut cursor = 0usize;
    for name in MATS {
        let whole = m.w.layer(il, name).ok()?;
        let ks = m.klsb_slice(&whole)?;
        let e = ks.entry;
        let t = whole.expert(0, n_expert);
        if t.ty != crate::quant::GgmlType::Q4_0 || ks.elem_base != 0 { return None; }
        if e.version != 2 && e.version != 4 && e.version != 6 { return None; }
        let elems_e = (t.rows as u64).checked_mul(t.cols as u64)?;
        if elems_e == 0 || elems_e % 256 != 0 { return None; }
        let blocks_e = elems_e / 256;
        if e.n_elems != elems_e.checked_mul(n_expert as u64)? || e.nblocks != blocks_e.checked_mul(n_expert as u64)? { return None; }
        let rec_s = ks_all.rec_slice(e)?;
        let idx_s = ks_all.idx_slice(e)?;
        let idx_width = if e.version >= 4 { e.idx_width as usize } else { 8 };
        let idx_len = (e.nblocks as usize).checked_mul(idx_width)?;
        if idx_width != 4 && idx_width != 8 || idx_s.len() != idx_len && idx_s.len() != idx_len + idx_width { return None; }
        let q4_len = whole.data.len();
        if q4_len != n_expert.checked_mul((elems_e as usize) / 256 * 144)? { return None; }
        let q4_src = whole.data.as_ptr() as usize;
        let rec_src = rec_s.as_ptr() as usize;
        let idx_src = idx_s.as_ptr() as usize;
        let jobs = table.resolve(&[(q4_src, q4_len), (rec_src, rec_s.len()), (idx_src, idx_len)]);
        if jobs.len() != 3 { return None; }
        cursor = cursor.next_multiple_of(ENGRAM_ALIGN);
        let q4_off = cursor; cursor = cursor.checked_add(q4_len)?;
        cursor = cursor.next_multiple_of(ENGRAM_ALIGN);
        let rec_off = cursor; cursor = cursor.checked_add(rec_s.len())?;
        cursor = cursor.next_multiple_of(ENGRAM_ALIGN);
        let idx_off = cursor; cursor = cursor.checked_add(idx_s.len().checked_add(idx_width)?)?;
        let flags = crate::backend::klsb_kernel_flags(e.version, idx_width as u8, e.v4_bitmap_mode, e.v4_compact_pool);
        mats.push(EngramMatrix {
            q4_file: (jobs[0].0.clone(), jobs[0].1),
            rec_file: (jobs[1].0.clone(), jobs[1].1),
            idx_file: (jobs[2].0.clone(), jobs[2].1),
            idx_src, idx_len, idx_width,
            q4_off, rec_off, idx_off,
            bytes_e: q4_len / n_expert, blocks_e, elems_e, n_elems: e.n_elems,
            rec_bytes: rec_s.len() as u64,
            idx32: flags & crate::backend::KLSB_KERNEL_IDX32 != 0,
        });
    }
    Some(EngramLayer { il, slot: 0, mats: mats.try_into().ok()?, slot_len: cursor.next_multiple_of(ENGRAM_ALIGN) })
}

fn engram_arena_init(m: &Model, g: &dyn Backend) -> Option<EngramArena> {
    if !*ENGRAM_ARENA_ON { return None; }
    let key = g as *const dyn Backend as *const u8 as usize;
    {
        let guard = ENGRAM_ARENA.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((k, a)) = guard.as_ref() && *k == key { return Some(a.clone()); }
    }
    // Registering the host arena can itself lower the device's reported free memory
    // (WDDM reserves device VA for the mapping), so only init it with a GiB to spare;
    // the copy_file staging fallback below serves the same experts without it.
    if g.mem_info().map_or(true, |(free, _)| free < (1 << 30)) { return None; }
    let budget = (*ENGRAM_ARENA_MB).map(|mb| mb.saturating_mul(1 << 20))
        .unwrap_or_else(|| crate::memory::reconciled_headroom_for(crate::memory::AnonCommit::Exact)
            .unwrap_or(0).min(3 << 30));
    engram_arena_init_budget(m, g, budget)
}

fn engram_arena_init_budget(m: &Model, g: &dyn Backend, budget: u64) -> Option<EngramArena> {
    let key = g as *const dyn Backend as *const u8 as usize;
    {
        let guard = ENGRAM_ARENA.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((k, a)) = guard.as_ref() && *k == key { return Some(a.clone()); }
    }
    let table = engram_span_table(m);
    let mut layers: Vec<Option<EngramLayer>> = (0..m.cfg.n_layer)
        .map(|il| engram_layer_desc(m, il, &table)).collect();
    let max_slot = layers.iter().flatten().map(|l| l.slot_len).max().unwrap_or(0);
    let n_ep_layers = layers.iter().flatten().count();
    // Wave 12b: with fewer slots than layers, `populated` collapses on every
    // chunk, so every chunk re-preads all GPU-missed experts
    // (4× syscall amplification, ~35.3 GB vs ~29.2 GB unique). Only activate the
    // pinned whole-tensor arena when it can hold ONE SLOT PER LAYER, so a layer's
    // `populated` bitmap survives across chunks. Otherwise defer to the
    // OS-page-cache-backed `DmaStage::copy_file` path, which dedups repeated chunk
    // reads at ~1× physical with no dirty anon / pagefile spill.
    let need_slots = n_ep_layers.max(1);
    if max_slot == 0 || (max_slot as u64).checked_mul(need_slots as u64).is_none_or(|need| budget < need) {
        PF_ENGRAM_INIT_FAIL.fetch_add(1, Relaxed);
        return None;
    }
    let nslots = need_slots;
    let mut slot_of = 0usize;
    for layer in layers.iter_mut().flatten() { layer.slot = slot_of; slot_of += 1; }
    let slot_len = max_slot.next_multiple_of(ENGRAM_ALIGN);
    let total = slot_len.checked_mul(nslots)?;
    let backing = vec![0u8; total.checked_add(ENGRAM_ALIGN)?];
    let ptr = backing.as_ptr() as usize;
    let base = ptr + (ENGRAM_ALIGN - ptr % ENGRAM_ALIGN) % ENGRAM_ALIGN;
    let Some(dev_base) = g.host_register(base, total).ok().flatten() else {
        PF_ENGRAM_INIT_FAIL.fetch_add(1, Relaxed);
        return None;
    };
    PF_ENGRAM_PINNED_BYTES.fetch_add(total as u64, Relaxed);
    PF_ENGRAM_SLOTS.fetch_add(nslots as u64, Relaxed);
    PF_ENGRAM_TENSORS.fetch_add(3u64 * nslots as u64 * layers.iter().filter(|l| l.is_some()).count() as u64, Relaxed);
    for s in 0..nslots {
        let sbase = base + s * slot_len;
        for layer in layers.iter().flatten() {
            for mat in &layer.mats {
                let dst = unsafe { std::slice::from_raw_parts_mut((sbase + mat.idx_off + mat.idx_len) as *mut u8, mat.idx_width) };
                if mat.idx32 {
                    dst.copy_from_slice(&(mat.rec_bytes as u32).to_le_bytes());
                } else {
                    dst.copy_from_slice(&mat.rec_bytes.to_le_bytes());
                }
            }
        }
    }
    let bitmap_words = m.cfg.n_expert.div_ceil(64);
    let slots = (0..nslots).map(|s| EngramSlot {
        layer: None, populated: vec![0u64; bitmap_words],
        host: base + s * slot_len, dev: dev_base + (s * slot_len) as u64,
    }).collect();
    let arena = EngramArena(std::sync::Arc::new(EngramArenaInner {
        _backing: backing, n_expert: m.cfg.n_expert,
        slots: std::sync::Mutex::new(slots), layers,
    }));
    *ENGRAM_ARENA.lock().unwrap_or_else(|e| e.into_inner()) = Some((key, arena.clone()));
    Some(arena)
}

impl EngramArena {
    fn layer(&self, il: usize) -> Option<&EngramLayer> { self.0.layers.get(il)?.as_ref() }

    fn fill(&self, layer: &EngramLayer, experts: &[usize]) -> anyhow::Result<u64> {
        use anyhow::Context as _;
        let mut slots = self.0.slots.lock().unwrap_or_else(|e| e.into_inner());
        let si = layer.slot;
        let slot = &mut slots[si];
        if slot.layer != Some(layer.il) {
            slot.layer = Some(layer.il);
            for w in &mut slot.populated { *w = 0; }
        }
        let mut need: Vec<usize> = Vec::new();
        for &e in experts {
            if e >= self.0.n_expert { continue; }
            if (slot.populated[e >> 6] >> (e & 63)) & 1 == 0 { need.push(e); }
        }
        if need.is_empty() { return Ok(0); }
        need.sort_unstable();
        need.dedup();
        let mut files: std::collections::HashMap<std::path::PathBuf, std::fs::File> = std::collections::HashMap::new();
        let mut total = 0u64;
        for mat in &layer.mats {
            let idx = unsafe { std::slice::from_raw_parts(mat.idx_src as *const u8, mat.idx_len) };
            let nblocks = mat.idx_len / mat.idx_width;
            let read_idx = |b: u64| -> u64 {
                let p = (b as usize) * mat.idx_width;
                if p + mat.idx_width <= idx.len() {
                    let mut v = 0u64;
                    for j in 0..mat.idx_width { v |= (idx[p + j] as u64) << (8 * j); }
                    v
                } else { mat.rec_bytes }
            };
            let mut i = 0;
            while i < need.len() {
                let e0 = need[i];
                let mut e1 = e0 + 1;
                while i + 1 < need.len() && need[i + 1] == e1 { i += 1; e1 += 1; }
                i += 1;
                let q4_off = e0 * mat.bytes_e;
                let q4_len = (e1 - e0) * mat.bytes_e;
                let b0 = e0 as u64 * mat.blocks_e;
                let b1 = (e1 as u64 * mat.blocks_e).min(nblocks as u64);
                let rs = read_idx(b0);
                let re = read_idx(b1);
                anyhow::ensure!(re >= rs && re <= mat.rec_bytes, "engram arena: rec span {}..{} out of range", rs, re);
                let idx_start = (b0 as usize) * mat.idx_width;
                let idx_end = ((b1 + 1) as usize).min(nblocks) * mat.idx_width;
                let jobs = [
                    (&mat.q4_file, q4_off as u64, q4_len, mat.q4_off + q4_off),
                    (&mat.rec_file, rs, (re - rs) as usize, mat.rec_off + rs as usize),
                    (&mat.idx_file, idx_start as u64, idx_end - idx_start, mat.idx_off + idx_start),
                ];
                for (src, file_off, len, dst_off) in jobs {
                    if len == 0 { continue; }
                    let f = match files.entry(src.0.clone()) {
                        std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                        std::collections::hash_map::Entry::Vacant(e) => e.insert(
                            std::fs::File::open(&src.0).with_context(|| format!("open {}", src.0.display()))?),
                    };
                    let dst = unsafe { std::slice::from_raw_parts_mut((slot.host + dst_off) as *mut u8, len) };
                    pf_pread_into(f, src.1 + file_off, dst)?;
                    total += len as u64;
                }
            }
        }
        for &e in &need { slot.populated[e >> 6] |= 1 << (e & 63); }
        PF_ENGRAM_PREAD_BYTES.fetch_add(total, Relaxed);
        PF_ENGRAM_SKIPPED_REBASE_BYTES.fetch_add(total, Relaxed);
        PF_ENGRAM_EXPERTS.fetch_add(need.len() as u64, Relaxed);
        Ok(total)
    }

    fn bases(&self, layer: &EngramLayer, e: usize, mi: usize) -> (u64, u64, u64, u64, u64) {
        let slots = self.0.slots.lock().unwrap_or_else(|e| e.into_inner());
        let slot = &slots[layer.slot];
        let mat = &layer.mats[mi];
        (slot.dev + mat.q4_off as u64, slot.dev + mat.rec_off as u64, slot.dev + mat.idx_off as u64,
         e as u64 * mat.elems_e, mat.n_elems)
    }

    #[cfg(test)]
    fn prepare_slot(&self, layer: &EngramLayer) {
        let mut slots = self.0.slots.lock().unwrap_or_else(|e| e.into_inner());
        let si = layer.slot;
        let slot = &mut slots[si];
        slot.layer = None;
        for w in &mut slot.populated { *w = 0; }
        for mat in &layer.mats {
            let dst = unsafe { std::slice::from_raw_parts_mut((slot.host + mat.idx_off + mat.idx_len) as *mut u8, mat.idx_width) };
            if mat.idx32 { dst.copy_from_slice(&(mat.rec_bytes as u32).to_le_bytes()); }
            else { dst.copy_from_slice(&mat.rec_bytes.to_le_bytes()); }
        }
    }
}

/// Grouped exact dense-projection kill-switch (default ON): `STRATA_GROUPED_DENSE_PREFILL=0` restores the
/// per-row `gemv` loops in every `exact_chunk` dense projection below. The grouped launch (`Backend::
/// gemv_grouped`) batches tokens across rows of x only; each row's dot keeps the step GEMV's accumulation
/// order/tree, so no logit bit moves (residency/batch only, like the counters above).
static GROUPED_DENSE_PREFILL: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("STRATA_GROUPED_DENSE_PREFILL").is_none_or(|v| v != "0"));

/// One `exact_chunk` dense projection over `nt` rows: a single grouped launch when the backend (and the
/// kill-switch) allow it, else the per-row `gemv` loop it replaces. Fallback is counted once per projection
/// call (kill-switch off, backend `Ok(false)`, or nt < 4 on the plain CUDA path); a grouped call is one
/// grouped launch (the plain path adds at most `nt % 4` one-row `gemv`s for its remainder).
fn gemv_grouped_exact(g: &dyn Backend, w: &GpuTensor, x: u64, x_stride: usize, y: u64, y_stride: usize, nt: usize) -> anyhow::Result<()> {
    if nt == 0 { return Ok(()); }
    if *GROUPED_DENSE_PREFILL && g.gemv_grouped(w, x, x_stride, y, y_stride, nt)? {
        PF_GROUPED_DENSE_LAUNCHES.fetch_add(1, Relaxed);
        return Ok(());
    }
    PF_GROUPED_DENSE_FALLBACK.fetch_add(1, Relaxed);
    for r in 0..nt {
        g.gemv(w, x + (4 * r * x_stride) as u64, y + (4 * r * y_stride) as u64)?;
    }
    Ok(())
}

/// Counters for the grouped exact attention in `layer`'s `step_rows` branch (same statics as the prefill
/// helper below; the decode branch has no step puts of its own — `rows_pass` puts the step table once).
pub(crate) fn note_attn_grouped(rows: u64, launches: u64) {
    PF_GROUPED_ATTN_ROWS.fetch_add(rows, Relaxed);
    PF_GROUPED_ATTN_LAUNCHES.fetch_add(launches, Relaxed);
}

/// See `note_attn_grouped`.
pub(crate) fn note_attn_fallback(rows: u64, puts: u64) {
    PF_GROUPED_ATTN_FALLBACK_ROWS.fetch_add(rows, Relaxed);
    PF_GROUPED_ATTN_STEP_PUTS.fetch_add(puts, Relaxed);
}

/// One `exact_chunk` attention over a chunk of `nt` tokens sharing one K/V cache (`kc`/`vc`): one
/// step-table put and one grouped launch (two when the chunk straddles `ATT_GQA_MIN`), else the per-row
/// loop it replaces. The table holds `[kv_row(pos + r), 0]` per token — the values the old loop put into
/// `step_buf` one row at a time — and `part` holds `nt` rows of partials. The regime split at
/// `b` puts every token on the kernel `gq_min(pos + r, 1)` chose for it (`attn_decode` at ATT_SPLITS_1
/// splits below the threshold, `attn_decode_gqa` at ATT_SPLITS from it on); inside a launch the kernels
/// index the token and run the identical per-token body (same split ranges, same online-softmax chunk
/// order, same merge), so no token's result moves a bit. `step_buf[0]` stays at `kv_row(pos)` on
/// return — every later consumer this chunk (next layer's `kv_store`, `ple_conv`, the fused
/// norm+rope, `qsa_pool`) reads the first-row convention `step[0] + tok`; the fallback loop
/// restores it after its per-row puts (wave 8: a last-row residue shifted every later layer's
/// KV rows by `nt - 1`, invisible only on one-layer fixtures and one-token chunks).
/// `sel`/`sst` (QSA, wave 8): the step form's per-token cell lists (`sel == 0` = dense). Grouped
/// launches offset the base by the segment's first token (`sel + 4*r0*sst` bytes; the kernels add
/// the local token's `t*sst`, kernels.cu `ATT_TOK`), the fallback loop offsets per row — the same
/// rows the step's grouped/fallback attention reads, so a chunk keeps the step's per-token result
/// at every position, dense rows included (identity sel rows, written by `qsa_select`).
#[allow(clippy::too_many_arguments)]
fn attn_grouped_exact(g: &dyn Backend, step_buf: &Buf, q: u64, kc: u64, vc: u64, qg: u64, qg_stride: usize, out: u64, part: u64, pos: usize, kv_base: usize, nt: usize, nh: usize, nkv: usize, hd: usize, scale: f32, sink: u64, win: usize, sel: u64, sst: usize) -> anyhow::Result<()> {
    if nt == 0 { return Ok(()); }
    if *super::GROUPED_ATTN {
        let steps = g.alloc(8 * nt)?;
        let table: Vec<i32> = (0..nt).flat_map(|r| [(kv_base + r) as i32, 0]).collect();
        g.put(&table, &steps, 0)?;
        PF_GROUPED_ATTN_STEP_PUTS.fetch_add(1, Relaxed);
        let pz = nh * crate::backend::ATT_SPLITS * (hd + 2);
        let m = crate::backend::att_gqa_min() as i64;
        let b = (m - 1 - pos as i64).clamp(0, nt as i64) as usize;
        let mut ok = true;
        for (r0, r1, gq) in [(0usize, b, i32::MAX), (b, nt, 0i32)] {
            if r0 == r1 { continue; }
            ok = g.attn_grouped(q + (4 * r0 * nh * hd) as u64, kc, vc, if qg == 0 { 0 } else { qg + (4 * r0 * qg_stride) as u64 },
                out + (4 * r0 * nh * hd) as u64, part + (4 * r0 * pz) as u64, steps.addr() + (8 * r0) as u64,
                nh, nkv, hd, scale, gq, r1 - r0, 0, if sel == 0 { 0 } else { sel + (4 * r0 * sst) as u64 }, if sel == 0 { 0 } else { sst }, sink, win, 0)?;
            if !ok { break; }
        }
        if ok {
            PF_GROUPED_ATTN_LAUNCHES.fetch_add((b > 0) as u64 + (b < nt) as u64, Relaxed);
            PF_GROUPED_ATTN_ROWS.fetch_add(nt as u64, Relaxed);
            // The grouped launches read the local `steps` table; `step_buf[0]` still holds
            // `kv_base` for the next layer's consumers (see the doc above) — no closing put.
            return Ok(());
        }
    }
    PF_GROUPED_ATTN_FALLBACK_ROWS.fetch_add(nt as u64, Relaxed);
    PF_GROUPED_ATTN_STEP_PUTS.fetch_add(nt as u64, Relaxed);
    for r in 0..nt {
        g.put(&[(kv_base + r) as i32, 0], step_buf, 0)?;
        g.attn_decode_q(q + (4 * r * nh * hd) as u64, kc, vc, if qg == 0 { 0 } else { qg + (4 * r * qg_stride) as u64 },
            out + (4 * r * nh * hd) as u64, part, step_buf.addr(), nh, nkv, hd, scale, super::gq_min(pos + r, 1), 1, 0,
            if sel == 0 { 0 } else { sel + (4 * r * sst) as u64 }, if sel == 0 { 0 } else { sst }, sink, win)?;
    }
    // Restore the first-row convention for the next layer's consumers (see the doc above).
    g.put(&[kv_base as i32, 0], step_buf, 0)?;
    PF_GROUPED_ATTN_STEP_PUTS.fetch_add(1, Relaxed);
    Ok(())
}

/// Snapshot of the prefill-fix counters, for the harness/tests that verify the fixes centrally.
#[allow(dead_code)]
pub struct PfFixCounters {
    pub cpu_experts_split: u64,
    pub cpu_experts_cached: u64,
    pub cpu_experts_fallback: u64,
    pub cpu_frac_zero_layers: u64,
    pub adjust_skipped_zero: u64,
    pub settle_deferred: u64,
    pub settle_run_parts: u64,
    pub settle_at_entry: u64,
    pub early_staged_experts: u64,
    pub early_staged_bytes: u64,
    pub early_used_experts: u64,
    pub ids_async_issued: u64,
    pub ids_async_fallback: u64,
    pub hrows_async_issued: u64,
    pub hrows_async_fallback: u64,
    pub grouped_dense_launches: u64,
    pub grouped_dense_fallback: u64,
    pub grouped_attn_launches: u64,
    pub grouped_attn_fallback_rows: u64,
    pub grouped_attn_step_puts: u64,
    pub grouped_attn_rows: u64,
    pub side_need_hits: u64,
    pub side_need_misses: u64,
    pub settle_dtod_hits: u64,
    pub settle_dtod_misses: u64,
    pub settle_dtod_bytes: u64,
    /// Wave 5 prefill phase attribution (expert-uses = token,expert pairs).
    pub serve_pool_experts: u64,
    pub serve_pool_pairs: u64,
    pub serve_staged_experts: u64,
    pub serve_staged_pairs: u64,
    pub serve_cpu_experts: u64,
    pub serve_cpu_pairs: u64,
    pub serve_cpu_cached_pairs: u64,
    pub cached_to_gpu_experts: u64,
    pub cached_to_gpu_pairs: u64,
    pub stage_htod_us: u64,
    pub stage_calls: u64,
    pub stage_touch_us: u64,
    pub stage_wait_us: u64,
    pub stage_prefetch_enq: u64,
    pub stage_pace_us: u64,
    pub stage_pace_sleeps: u64,
    /// Prefill fix phase attribution (host wall in us; file-backed read-ahead bytes).
    pub pf_stage_wall_us: u64,
    pub pf_gemm_wall_us: u64,
    pub pf_join_wall_us: u64,
    pub pf_join_beside_entry_us: u64,
    pub pf_join_beside_us: u64,
    pub pf_join_copy_us: u64,
    pub pf_prefetch_enq_bytes: u64,
    pub pf_prefetch_used_bytes: u64,
    pub pf_prefetch_ahead_bytes: u64,
    pub pf_prefetch_ahead_used_bytes: u64,
    pub pf_prefetch_drop_bytes: u64,
    pub pf_prefetch_timeout_bytes: u64,
    pub cpu_exact_us: u64,
    pub cpu_exact_calls: u64,
    pub ids_join_us: u64,
    pub hrows_join_us: u64,
    /// Wave 5 decode-once counters mirrored from `klsb::experts::decode_stats`.
    pub decode_fills: u64,
    pub pf_redecode: u64,
    pub decode_us: u64,
    pub fill_missing_us: u64,
    pub tier_resolve_us: u64,
    pub tier_resolve_calls: u64,
    pub bypass_tier_us: u64,
    pub bypass_tier_chunks: u64,
    pub bypass_v4_us: u64,
    pub bypass_v4_chunks: u64,
    pub cached_chunks: u64,
    pub grown_bytes: u64,
    pub window_admissions: u64,
    /// Wave 6 bypass attribution mirrored from `klsb::experts::decode_stats`.
    pub bypass_tier_rows_us: u64,
    pub bypass_v4_rows_us: u64,
    pub bypass_v4_first_chunks: u64,
    pub bypass_v4_first_us: u64,
    pub bypass_v4_repeat_chunks: u64,
    pub bypass_v4_repeat_us: u64,
    pub bypass_v4_postadmit_chunks: u64,
    pub bypass_v4_postadmit_us: u64,
    pub bypass_v4_admitted_cold_chunks: u64,
    pub tier_resolve_hits: u64,
    pub tier_resolve_misses: u64,
    pub tier_row_v4_rows: u64,
    pub cached_us: u64,
    pub fill_first_events: u64,
    pub v4_distinct_mats: u64,
    pub tier_hit_distinct_mats: u64,
    pub served_distinct_mats: u64,
    pub engram_arena_pinned_bytes: u64,
    pub engram_arena_slots: u64,
    pub engram_arena_tensors_pinned: u64,
    pub engram_arena_base_tiles: u64,
    pub engram_arena_rebased_tiles: u64,
    pub engram_arena_pread_bytes: u64,
    pub engram_arena_skipped_rebase_bytes: u64,
    pub engram_arena_experts: u64,
    pub engram_arena_layers: u64,
    pub engram_arena_init_fail: u64,
    pub active_rows_bytes: u64,
    pub active_rows_groups: u64,
    pub active_rows_tiles: u64,
    pub active_rows_fallback: u64,
    pub pf_stage_cache_bytes: u64,
    pub pf_stage_cache_hits: u64,
    pub pf_stage_cache_misses: u64,
    pub pf_stage_cache_used: u64,
}

#[allow(dead_code)]
pub fn pf_fix_counters() -> PfFixCounters {
    let ds = crate::klsb::experts::decode_stats();
    PfFixCounters {
        cpu_experts_split: PF_CPU_EXPERTS_SPLIT.load(Relaxed),
        cpu_experts_cached: PF_CPU_EXPERTS_CACHED.load(Relaxed),
        cpu_experts_fallback: PF_CPU_EXPERTS_FALLBACK.load(Relaxed),
        cpu_frac_zero_layers: PF_CPU_FRAC_ZERO_LAYERS.load(Relaxed),
        adjust_skipped_zero: PF_ADJUST_SKIPPED_ZERO.load(Relaxed),
        settle_deferred: PF_SETTLE_DEFERRED.load(Relaxed),
        settle_run_parts: PF_SETTLE_RUN_PARTS.load(Relaxed),
        settle_at_entry: PF_SETTLE_AT_ENTRY.load(Relaxed),
        early_staged_experts: PF_EARLY_STAGED_EXPERTS.load(Relaxed),
        early_staged_bytes: PF_EARLY_STAGED_BYTES.load(Relaxed),
        early_used_experts: PF_EARLY_USED_EXPERTS.load(Relaxed),
        ids_async_issued: PF_IDS_ASYNC_ISSUED.load(Relaxed),
        ids_async_fallback: PF_IDS_ASYNC_FALLBACK.load(Relaxed),
        hrows_async_issued: PF_HROWS_ASYNC_ISSUED.load(Relaxed),
        hrows_async_fallback: PF_HROWS_ASYNC_FALLBACK.load(Relaxed),
        grouped_dense_launches: PF_GROUPED_DENSE_LAUNCHES.load(Relaxed),
        grouped_dense_fallback: PF_GROUPED_DENSE_FALLBACK.load(Relaxed),
        grouped_attn_launches: PF_GROUPED_ATTN_LAUNCHES.load(Relaxed),
        grouped_attn_fallback_rows: PF_GROUPED_ATTN_FALLBACK_ROWS.load(Relaxed),
        grouped_attn_step_puts: PF_GROUPED_ATTN_STEP_PUTS.load(Relaxed),
        grouped_attn_rows: PF_GROUPED_ATTN_ROWS.load(Relaxed),
        side_need_hits: PF_SIDE_NEED_HITS.load(Relaxed),
        side_need_misses: PF_SIDE_NEED_MISSES.load(Relaxed),
        settle_dtod_hits: crate::expert_cache::dtod_counters().0,
        settle_dtod_misses: crate::expert_cache::dtod_counters().1,
        settle_dtod_bytes: crate::expert_cache::dtod_counters().2,
        serve_pool_experts: PF_SERVE_POOL_EXPERTS.load(Relaxed),
        serve_pool_pairs: PF_SERVE_POOL_PAIRS.load(Relaxed),
        serve_staged_experts: PF_SERVE_STAGED_EXPERTS.load(Relaxed),
        serve_staged_pairs: PF_SERVE_STAGED_PAIRS.load(Relaxed),
        serve_cpu_experts: PF_SERVE_CPU_EXPERTS.load(Relaxed),
        serve_cpu_pairs: PF_SERVE_CPU_PAIRS.load(Relaxed),
        serve_cpu_cached_pairs: PF_SERVE_CPU_CACHED_PAIRS.load(Relaxed),
        cached_to_gpu_experts: PF_CACHED_TO_GPU_EXPERTS.load(Relaxed),
        cached_to_gpu_pairs: PF_CACHED_TO_GPU_PAIRS.load(Relaxed),
        stage_htod_us: PF_STAGE_HTOD_US.load(Relaxed),
        stage_calls: PF_STAGE_CALLS.load(Relaxed),
        stage_touch_us: PF_STAGE_TOUCH_US.load(Relaxed),
        stage_wait_us: PF_STAGE_WAIT_US.load(Relaxed),
        stage_prefetch_enq: PF_STAGE_ENQ.load(Relaxed),
        stage_pace_us: PF_STAGE_PACE_US.load(Relaxed),
        stage_pace_sleeps: PF_STAGE_PACE_SLEEPS.load(Relaxed),
        pf_stage_wall_us: PF_PHASE_STAGE_WALL_US.load(Relaxed),
        pf_gemm_wall_us: PF_PHASE_GEMM_WALL_US.load(Relaxed),
        pf_join_wall_us: PF_PHASE_JOIN_COPY_US.load(Relaxed) + PF_PHASE_JOIN_BESIDE_ENTRY_US.load(Relaxed) + PF_PHASE_JOIN_BESIDE_US.load(Relaxed),
        pf_join_beside_entry_us: PF_PHASE_JOIN_BESIDE_ENTRY_US.load(Relaxed),
        pf_join_beside_us: PF_PHASE_JOIN_BESIDE_US.load(Relaxed),
        pf_join_copy_us: PF_PHASE_JOIN_COPY_US.load(Relaxed),
        pf_prefetch_enq_bytes: PF_STAGE_PREFETCH_ENQ_BYTES.load(Relaxed),
        pf_prefetch_used_bytes: PF_STAGE_PREFETCH_USED_BYTES.load(Relaxed),
        pf_prefetch_ahead_bytes: PF_STAGE_PREFETCH_AHEAD_BYTES.load(Relaxed),
        pf_prefetch_ahead_used_bytes: PF_STAGE_PREFETCH_AHEAD_USED_BYTES.load(Relaxed),
        pf_prefetch_drop_bytes: PF_STAGE_PREFETCH_DROP_BYTES.load(Relaxed),
        pf_prefetch_timeout_bytes: PF_STAGE_PREFETCH_TIMEOUT_BYTES.load(Relaxed),
        cpu_exact_us: PF_CPU_EXACT_US.load(Relaxed),
        cpu_exact_calls: PF_CPU_EXACT_CALLS.load(Relaxed),
        ids_join_us: PF_IDS_JOIN_US.load(Relaxed),
        hrows_join_us: PF_HROWS_JOIN_US.load(Relaxed),
        decode_fills: ds.decode_fills,
        pf_redecode: ds.redecode,
        decode_us: ds.decode_us,
        fill_missing_us: ds.fill_missing_us,
        tier_resolve_us: ds.tier_resolve_us,
        tier_resolve_calls: ds.tier_resolve_calls,
        bypass_tier_us: ds.bypass_tier_us,
        bypass_tier_chunks: ds.bypass_tier_chunks,
        bypass_v4_us: ds.bypass_v4_us,
        bypass_v4_chunks: ds.bypass_v4_chunks,
        cached_chunks: ds.cached_chunks,
        grown_bytes: ds.grown_bytes,
        window_admissions: ds.window_admissions,
        bypass_tier_rows_us: ds.bypass_tier_rows_us,
        bypass_v4_rows_us: ds.bypass_v4_rows_us,
        bypass_v4_first_chunks: ds.bypass_v4_first_chunks,
        bypass_v4_first_us: ds.bypass_v4_first_us,
        bypass_v4_repeat_chunks: ds.bypass_v4_repeat_chunks,
        bypass_v4_repeat_us: ds.bypass_v4_repeat_us,
        bypass_v4_postadmit_chunks: ds.bypass_v4_postadmit_chunks,
        bypass_v4_postadmit_us: ds.bypass_v4_postadmit_us,
        bypass_v4_admitted_cold_chunks: ds.bypass_v4_admitted_cold_chunks,
        tier_resolve_hits: ds.tier_resolve_hits,
        tier_resolve_misses: ds.tier_resolve_misses,
        tier_row_v4_rows: ds.tier_row_v4_rows,
        cached_us: ds.cached_us,
        fill_first_events: ds.fill_first_events,
        v4_distinct_mats: ds.v4_distinct_mats,
        tier_hit_distinct_mats: ds.tier_hit_distinct_mats,
        served_distinct_mats: ds.served_distinct_mats,
        engram_arena_pinned_bytes: PF_ENGRAM_PINNED_BYTES.load(Relaxed),
        engram_arena_slots: PF_ENGRAM_SLOTS.load(Relaxed),
        engram_arena_tensors_pinned: PF_ENGRAM_TENSORS.load(Relaxed),
        engram_arena_base_tiles: PF_ENGRAM_BASE_TILES.load(Relaxed),
        engram_arena_rebased_tiles: PF_ENGRAM_REBASED_TILES.load(Relaxed),
        engram_arena_pread_bytes: PF_ENGRAM_PREAD_BYTES.load(Relaxed),
        engram_arena_skipped_rebase_bytes: PF_ENGRAM_SKIPPED_REBASE_BYTES.load(Relaxed),
        engram_arena_experts: PF_ENGRAM_EXPERTS.load(Relaxed),
        engram_arena_layers: PF_ENGRAM_LAYERS.load(Relaxed),
        engram_arena_init_fail: PF_ENGRAM_INIT_FAIL.load(Relaxed),
        active_rows_bytes: PF_ACTIVE_ROWS_BYTES.load(Relaxed),
        active_rows_groups: PF_ACTIVE_ROWS_GROUPS.load(Relaxed),
        active_rows_tiles: PF_ACTIVE_ROWS_TILES.load(Relaxed),
        active_rows_fallback: PF_ACTIVE_ROWS_FALLBACK.load(Relaxed),
        pf_stage_cache_bytes: crate::expert_cache::pf_stage_cache_stats().0,
        pf_stage_cache_hits: crate::expert_cache::pf_stage_cache_stats().1,
        pf_stage_cache_misses: crate::expert_cache::pf_stage_cache_stats().2,
        pf_stage_cache_used: crate::expert_cache::pf_stage_cache_stats().3,
    }
}

/// One-line phase/prefetch summary central can print from `pf_fix_counters()` without editing this module.
#[allow(dead_code)]
pub fn pf_fix_counters_report() -> String {
    let c = pf_fix_counters();
    let base = format!(
        "prefill fix phases: stage {} us, grouped-gemm {} us, join {} us (beside-entry {} / beside {} / copy {}), \
         prefetch enq {} B ({} batches), used {} B, ahead {} B (useful {} B), dropped {} B, timed-out {} B, wait {} us; \
         early staged {} experts / {} B (used {}); \
         engram arena: slots {} tensors {} pinned {} MiB, layers {}, base-tiles {} / rebased-tiles {}, \
         pread {} MiB, rebase-avoided {} MiB, experts {}, init-fail {}; \
         active-rows {} B / {} groups / {} tiles / {} fallback",
        c.pf_stage_wall_us, c.pf_gemm_wall_us, c.pf_join_wall_us,
        c.pf_join_beside_entry_us, c.pf_join_beside_us, c.pf_join_copy_us,
        c.pf_prefetch_enq_bytes, c.stage_prefetch_enq, c.pf_prefetch_used_bytes,
        c.pf_prefetch_ahead_bytes, c.pf_prefetch_ahead_used_bytes,
        c.pf_prefetch_drop_bytes, c.pf_prefetch_timeout_bytes, c.stage_wait_us,
        c.early_staged_experts, c.early_staged_bytes, c.early_used_experts,
         c.engram_arena_slots, c.engram_arena_tensors_pinned, c.engram_arena_pinned_bytes >> 20,
         c.engram_arena_layers, c.engram_arena_base_tiles, c.engram_arena_rebased_tiles,
         c.engram_arena_pread_bytes >> 20, c.engram_arena_skipped_rebase_bytes >> 20,
         c.engram_arena_experts, c.engram_arena_init_fail,
         c.active_rows_bytes, c.active_rows_groups, c.active_rows_tiles, c.active_rows_fallback);
    let (mmap_us, pread_us, enq_us, mark_us, join_us, dedup_bytes) = pf_prof::stage_breakdown();
    format!("{base}; stage cache: {} B ({} hits, {} misses, {} used); \
             stage breakdown: mmap {} us, pread {} us, enq {} us, mark {} us, join {} us, dedup {} B",
        c.pf_stage_cache_bytes, c.pf_stage_cache_hits, c.pf_stage_cache_misses, c.pf_stage_cache_used,
        mmap_us, pread_us, enq_us, mark_us, join_us, dedup_bytes)
}

/// Number of staging sections rotated by the copy and compute pipeline. The step loop runs grouped GEMMs `lag`
/// steps behind the copies (`lag = groups - 1`): a group is copied into the section its predecessor-but-one
/// vacated. Defaults to 3 (lag 2, the established pipeline and accumulation order). `STRATA_PF_STAGE_GROUPS=4`
/// deepens the lag to 3 steps of compute to hide copies behind (one more staging section of VRAM), but it also
/// reorders the resident-chunk/staged-group interleave into `ye`, so it is opt-in only; the default-on lag
/// deepening is the ahead path (next-layer experts staged a full layer early, now also in bounded mode).
/// Clamped to [2, 3] (wave 9 staging budget: 3 sections x ~8.1 MiB ~= 390 MiB VRAM; `STRATA_PF_STAGE_GROUPS_UNCAP`
/// restores the old [2, 8] range for bisection).
fn stage_groups() -> usize {
    static GROUPS: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| {
        let max = if std::env::var_os("STRATA_PF_STAGE_GROUPS_UNCAP").is_some() { 8 } else { 3 };
        std::env::var("STRATA_PF_STAGE_GROUPS").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(3).clamp(2, max)
    });
    *GROUPS
}

fn pf_base_stage_tile_cap(rows: usize, cols: usize) -> usize {
    const STAGE_CAP: usize = 512usize << 20;
    let per_tile = rows.saturating_mul(cols).saturating_mul(2);
    if per_tile == 0 { usize::MAX } else { (STAGE_CAP / per_tile).max(1) }
}

fn pf_early_expert_cap(per_expert: u64, staging_bytes: usize, budget_bytes: u64, groups: usize) -> usize {
    if per_expert == 0 || budget_bytes < per_expert || (staging_bytes as u64) < per_expert {
        return 0;
    }
    let groups = groups.max(1);
    let by_bytes = (budget_bytes.min(staging_bytes as u64) / per_expert) as usize;
    let per_section = (staging_bytes / groups) / per_expert as usize;
    by_bytes.min(per_section.min(STAGE) * groups)
}

/// Pick whole experts by transfer and compute cost. Every miss saves one expert's
/// weight transfer, and its CPU cost grows with the number of routed rows.
fn split_cpu_experts(missed: &mut Vec<usize>, off: &[usize], early_ids: &[usize], frac: f64, fixed: bool, probe: bool) -> Vec<usize> {
    let count = missed.len();
    let n_cpu = (count as f64 * frac).round() as usize;
    if fixed || n_cpu == 0 && !probe || n_cpu == count {
        return missed.split_off(count - n_cpu);
    }
    let rows = |e: usize| off[e + 1] - off[e];
    let row_total: usize = missed.iter().map(|&e| rows(e)).sum();
    let cost = |e: usize| row_total + count * rows(e);
    let target = 2.0 * count as f64 * row_total as f64 * frac;
    missed.sort_unstable_by_key(|&e| (early_ids.binary_search(&e).is_ok(), rows(e), std::cmp::Reverse(e)));
    let mut cpu_cost = 0;
    let mut take = 0;
    for &e in missed.iter() {
        let c = cost(e);
        if (cpu_cost as f64 + c as f64 * 0.5) > target { break; }
        cpu_cost += c;
        take += 1;
    }
    let mut cpu: Vec<_> = missed.drain(..take.max(1)).collect();
    cpu.sort_unstable();
    missed.sort_unstable();
    cpu
}

/// Keep GPU expert rows in expert order, with CPU expert rows in one contiguous tail.
fn pack_expert_rows(off: &[usize], cpu: &[usize]) -> Vec<std::ops::Range<usize>> {
    if cpu.is_empty() { return off.windows(2).map(|p| p[0]..p[1]).collect(); }
    let mut ranges: Vec<_> = off.windows(2).map(|p| p[0]..p[1]).collect();
    let mut next = 0;
    for on_cpu in [false, true] {
        for (e, range) in ranges.iter_mut().enumerate() {
            if cpu.binary_search(&e).is_ok() == on_cpu {
                let end = next + off[e + 1] - off[e];
                *range = next..end;
                next = end;
            }
        }
    }
    ranges
}

fn adjust_cpu_frac(frac: f64, cpu: std::time::Duration, gpu: std::time::Duration) -> f64 {
    // A zero seed sticks at zero (KLSB default): the clamp below would otherwise lift the first timing sample
    // straight to the 0.02 floor and spend ~2% of every miss on the CPU worker for the rest of the run. Any
    // positive seed (env `STRATA_KLSB_PREFILL_CPU_FRAC`, GGUF `moe.cpu_frac`, the non-KLSB 0.5) keeps the
    // adaptive balance exactly as before.
    if frac <= 0.0 {
        PF_ADJUST_SKIPPED_ZERO.fetch_add(1, Relaxed);
        return 0.0;
    }
    const STEP: f64 = 0.02;
    (frac + if cpu > gpu { -STEP } else { STEP }).clamp(STEP, 1.0)
}

/// One routed expert slot's addresses for the three expert matrices: Q4 bytes and, when sidecar-backed, its KLSB
/// record and rebased index streams. `pos` is the expert's position within a staging section.
#[derive(Clone, Copy)]
struct ExpertSlot { e: usize, pos: usize, w: [u64; 3], rec: [u64; 3], idx: [u64; 3], arena: bool }

/// Bytes of one staging section: the matrices' expert-major weight blocks, then each sidecar matrix's index section
/// (`STAGE * idx_bytes`) and record section (`STAGE * rec_cap`). Mirrors the expert-pool slot layout, but the
/// weights stay in the existing matrix-major order so runs of consecutive experts copy in one call.
fn stage_section_bytes(bytes: &[usize; 3], sides: [Option<(usize, usize)>; 3]) -> usize {
    let mut off = 0usize;
    for &b in bytes { off = (off + b).next_multiple_of(16); }
    let mut o = STAGE * off;
    for i in 0..3 {
        if let Some((idx, cap)) = sides[i] {
            o = o.next_multiple_of(8);
            o += STAGE * idx;
            o += STAGE * cap;
        }
    }
    o.next_multiple_of(16)
}

/// Sidecar offsets within one staging section for a layer's expert matrices (`0` where a matrix has no sidecar).
fn stage_side_layout(mats: &[Mat; 3], sides: [Option<(usize, usize)>; 3]) -> ([usize; 3], [usize; 3]) {
    let mut off = 0usize;
    for m in mats { off = (off + m.bytes).next_multiple_of(16); }
    let mut o = STAGE * off;
    let (mut idx_off, mut rec_off) = ([0usize; 3], [0usize; 3]);
    for i in 0..3 {
        if let Some((idx, cap)) = sides[i] {
            o = o.next_multiple_of(8);
            idx_off[i] = o;
            o += STAGE * idx;
            rec_off[i] = o;
            o += STAGE * cap;
        }
    }
    (idx_off, rec_off)
}

/// Per-(layer, mat) side-geometry cache key: entry identity + idx span + tensor
/// geometry for all three matrices. The cached value (`idx_bytes`, max
/// `rec_cap`, blocks per expert) is a pure function of the idx contents, which
/// this fingerprint pins (entry crc + idx ptr/len + rec_bytes/nblocks); a serve
/// reload with a different sidecar fingerprints differently and recomputes.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct SideNeedKey {
    il: u64,
    n_expert: u64,
    // Per mat: [entry_index, rec_bytes, nblocks, crc32, version, idx_ptr, idx_len, rows, cols, data_len]
    fp: [[u64; 10]; 3],
}

static SIDE_NEED_CACHE: std::sync::LazyLock<std::sync::Mutex<std::collections::HashMap<SideNeedKey, [Option<(usize, usize, usize)>; 3]>>>
    = std::sync::LazyLock::new(|| std::sync::Mutex::new(std::collections::HashMap::new()));

/// `STRATA_PF_SIDE_CACHE=0` restores the per-call idx rescan (kill-switch).
static SIDE_CACHE_ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
    std::env::var("STRATA_PF_SIDE_CACHE").map_or(true, |v| v.trim() != "0")
});

fn side_need_key(m: &Model, il: usize) -> Option<SideNeedKey> {
    let n = m.cfg.n_expert;
    let mut fp = [[0u64; 10]; 3];
    for (mi, name) in MATS.iter().enumerate() {
        let whole = m.w.layer(il, name).ok()?;
        let ks = m.klsb_slice(&whole)?;
        let idx = ks.klsb.idx_slice(ks.entry)?;
        let t = whole.expert(0, n);
        let e = ks.entry;
        fp[mi] = [
            e.entry_index as u64, e.rec_bytes, e.nblocks, e.crc32 as u64, e.version as u64,
            idx.as_ptr() as u64, idx.len() as u64,
            t.rows as u64, t.cols as u64, t.data.len() as u64,
        ];
    }
    Some(SideNeedKey { il: il as u64, n_expert: n as u64, fp })
}

/// Per-layer source sidecar geometry used by prefill staging: decoded BF16 slots carry no sidecar sections, so the
/// staging layout always comes from the model tensors' sidecar entries. Cached per (layer, mat) fingerprint
/// after the first computation (the idx scan over all experts is done once per
/// layer, not per chunk/group); geometry only, no uploaded byte changes.
fn source_sides(m: &Model, il: usize) -> ([Option<(usize, usize, usize)>; 3], [Option<(usize, usize)>; 3]) {
    if m.w.g.klsb().is_none() {
        return ([None; 3], [None; 3]);
    }
    if *SIDE_CACHE_ON {
        if let Some(key) = side_need_key(m, il) {
            if let Ok(cache) = SIDE_NEED_CACHE.lock() {
                if let Some(needs) = cache.get(&key) {
                    PF_SIDE_NEED_HITS.fetch_add(1, Relaxed);
                    let needs = *needs;
                    return (needs, needs.map(|o| o.map(|(idx, cap, _)| (idx, cap))));
                }
            }
            let needs = crate::expert_cache::klsb_layer_side_needs(m, il);
            PF_SIDE_NEED_MISSES.fetch_add(1, Relaxed);
            if let Ok(mut cache) = SIDE_NEED_CACHE.lock() {
                if cache.len() > 512 { cache.clear(); }
                cache.insert(key, needs);
            }
            return (needs, needs.map(|o| o.map(|(idx, cap, _)| (idx, cap))));
        }
    }
    PF_SIDE_NEED_MISSES.fetch_add(1, Relaxed);
    let needs = crate::expert_cache::klsb_layer_side_needs(m, il);
    (needs, needs.map(|o| o.map(|(idx, cap, _)| (idx, cap))))
}

/// The exact byte ranges `stage_group_upload` reads for one group (Q4 runs + sidecar
/// idx/rec spans, consecutive experts only): the single source for the bounded file-backed
/// plan-time prefetch, and the parallel page-touch in `stage_group_upload_inner` (which
/// faults the same pages the upload reads when explicitly opted in).
fn group_ranges(m: &Model, il: usize, mats: &[Mat; 3], grp: &[(usize, usize)],
                needs: &[Option<(usize, usize, usize)>; 3]) -> Vec<(usize, usize)> {
    if grp.is_empty() {
        return Vec::new();
    }
    // Consecutive-expert runs only: warming the whole [first, last] span would also read gap experts
    // the upload never touches (Pass 31).
    let mut runs: Vec<(usize, usize)> = Vec::with_capacity(4);
    {
        let (mut lo, mut hi) = (grp[0].0, grp[0].0);
        for &(e, _) in &grp[1..] {
            if e == hi + 1 {
                hi = e;
            } else {
                runs.push((lo, hi));
                hi = e;
                lo = e;
            }
        }
        runs.push((lo, hi));
    }
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(9);
    for (mi, name) in MATS.iter().enumerate() {
        let Ok(w) = m.w.layer(il, name) else { continue };
        let mat = &mats[mi];
        if mat.bytes > 0 {
            for &(e_lo, e_hi) in &runs {
                if let Some(s) = w.data.get(e_lo * mat.bytes..(e_hi + 1) * mat.bytes) {
                    ranges.push((s.as_ptr() as usize, s.len()));
                }
            }
        }
        if needs[mi].is_some() {
            if let (Some(ks), Some(s)) = (m.w.g.klsb(), m.klsb_slice(&w)) {
                let (idx_s, rec_s) = ks.entry_slices_strict(s.entry);
                let wdt = s.entry.idx_width as usize;
                let blocks_per = (mat.rows as u64 * mat.cols as u64) / 256;
                let read = |b: u64| -> Option<u64> {
                    let at = (b as usize).checked_mul(wdt)?;
                    let bytes = idx_s.get(at..at + wdt)?;
                    Some(if wdt == 4 {
                        u32::from_le_bytes(bytes.try_into().ok()?) as u64
                    } else {
                        u64::from_le_bytes(bytes.try_into().ok()?) as u64
                    })
                };
                for &(e_lo, e_hi) in &runs {
                    let b0 = (e_lo as u64) * blocks_per;
                    let b1 = (e_hi as u64 + 1) * blocks_per;
                    if let Some(idx) = idx_s.get((b0 as usize) * wdt..(b1 as usize) * wdt) {
                        if !idx.is_empty() {
                            ranges.push((idx.as_ptr() as usize, idx.len()));
                        }
                    }
                    if let Some(base) = read(b0) {
                        let end = read(b1).unwrap_or(s.entry.rec_bytes);
                        if end > base {
                            if let Some(rec) = rec_s.get(base as usize..end as usize) {
                                if !rec.is_empty() {
                                    ranges.push((rec.as_ptr() as usize, rec.len()));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    ranges
}

fn group_copy_file_jobs(m: &Model, il: usize, mats: &[Mat; 3], grp: &[(usize, usize)],
                        needs: &[Option<(usize, usize, usize)>; 3]) -> Vec<PfPreadJob> {
    let mut jobs: Vec<PfPreadJob> = Vec::new();
    if grp.is_empty() { return jobs; }
    for (mi, name) in MATS.iter().enumerate() {
        let Ok(w) = m.w.layer(il, name) else { continue };
        let mat = &mats[mi];
        let pin_entry = m.klsb_slice(&w).map(|s| s.entry.entry_index);
        let blocks_per = (mat.rows as u64 * mat.cols as u64) / 256;
        let mut k = 0usize;
        while k < grp.len() {
            let (e0, _) = grp[k];
            if pin_entry.is_some_and(|eidx| crate::klsb::pin_lookup(eidx, e0 as u64 * blocks_per).is_some()) {
                k += 1;
                continue;
            }
            let mut end = k + 1;
            while end < grp.len() && grp[end].0 == grp[end - 1].0 + 1 && grp[end].1 == grp[end - 1].1 + 1 { end += 1; }
            let len = end - k;
            let slice = &w.data[e0 * mat.bytes..(e0 + len) * mat.bytes];
            if let Some((path, file_off)) = crate::expert_cache::gguf_span_file(m, slice) {
                crate::expert_cache::pf_stage_uncovered(&path, file_off, slice.len(), &mut jobs);
            }
            k = end;
        }
        if needs[mi].is_some() {
            if let (Some(ks), Some(s)) = (m.w.g.klsb(), m.klsb_slice(&w)) {
                let blocks = blocks_per;
                for &(e, _) in grp {
                    let b0 = e as u64 * blocks;
                    if crate::klsb::is_v4_family(s.entry.version)
                        && crate::klsb::pin_lookup(s.entry.entry_index, b0).is_some() { continue; }
                    if let Ok((rec_start, rec_end, _)) = crate::expert_cache::klsb_validated_upload(&s, b0, blocks) {
                        let rec_s = ks.rec_slice(s.entry);
                        if let (Some(rec_s), Some(rec_file_off)) = (rec_s, s.entry.rec_off.checked_add(rec_start as u64)) {
                            let rec = &rec_s[rec_start..rec_end];
                            if !rec.is_empty() {
                                crate::expert_cache::pf_stage_uncovered(ks.file_path(), rec_file_off, rec.len(), &mut jobs);
                            }
                        }
                    }
                }
            }
        }
    }
    jobs
}

/// Pace a staged group's page-touch to the RAM governor's fill/quota cadence. A single prompt pass
/// faults ~40 x distinct experts; without pacing the anon+clean fault-in outruns the governor's
/// 256 MiB/tick quota step and drives avail into the floor. A lock-free token bucket starts with
/// `PF_STAGE_PACE_BURST` and refills at `PF_STAGE_PACE_RATE`, charging every touched byte so a 2 s
/// window can never fault more than burst + 2 s * rate. Active from high avail down to the floor;
/// sleeps are residency-only (never change a logit bit). Kill-switch: `STRATA_PF_STAGE_PACE=0`.
fn stage_pace_params(enabled: bool, avail: Option<u64>, floor: u64) -> (f64, f64) {
    if !enabled { return (f64::INFINITY, 0.0); }
    let headroom = avail.unwrap_or(u64::MAX).saturating_sub(floor);
    if headroom >= (4u64 << 30) {
        (PF_STAGE_PACE_RATE, PF_STAGE_PACE_BURST)
    } else if headroom >= (2u64 << 30) {
        (PF_STAGE_PACE_RATE / 2.0, PF_STAGE_PACE_BURST / 2.0)
    } else if headroom >= (512u64 << 20) {
        (PF_STAGE_PACE_RATE / 4.0, PF_STAGE_PACE_BURST / 4.0)
    } else {
        (PF_STAGE_PACE_RATE / 16.0, 32.0 * 1024.0 * 1024.0)
    }
}

fn stage_pace_bucket(tokens: f64, finish_ms: u64, now_ms: u64, bytes: u64, rate: f64, cap: f64) -> (u64, f64, u64) {
    if !(rate > 0.0) || !rate.is_finite() { return (0, tokens, finish_ms); }
    let idle_ms = now_ms.saturating_sub(finish_ms);
    let available = (tokens + (idle_ms as f64) * rate / 1000.0).min(cap);
    let after = available - bytes as f64;
    if after >= 0.0 {
        (0, after, now_ms)
    } else {
        let debt_ms = ((-after / rate) * 1000.0).ceil() as u64;
        let new_finish = finish_ms.max(now_ms).saturating_add(debt_ms);
        (new_finish.saturating_sub(now_ms), 0.0, new_finish)
    }
}

static PF_PACE_EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
static PF_PACE_STATE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

fn pace_stage_touch(bytes: u64) {
    if bytes == 0 || !*PF_STAGE_PACE { return; }
    let (rate, cap) = stage_pace_params(*PF_STAGE_PACE, crate::memory::available_ram(), crate::memory::watchdog_floor_mb() << 20);
    if !rate.is_finite() || rate <= 0.0 { return; }
    let now_ms = PF_PACE_EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64;
    loop {
        let state = PF_PACE_STATE.load(std::sync::atomic::Ordering::Acquire);
        let (finish_ms, tokens_f64) = if state == u64::MAX {
            (now_ms, PF_STAGE_PACE_BURST)
        } else {
            ((state >> 32) as u32 as u64, (state as i32) as f64)
        };
        let (sleep_ms, new_tokens, new_finish) = stage_pace_bucket(tokens_f64, finish_ms, now_ms, bytes, rate, cap);
        let next = (((new_finish as u32) as u64) << 32) | (new_tokens.min(cap) as i32 as u32 as u64);
        if PF_PACE_STATE.compare_exchange_weak(state, next, std::sync::atomic::Ordering::AcqRel, std::sync::atomic::Ordering::Acquire).is_ok() {
            if sleep_ms > 0 {
                let sleep_us = sleep_ms.saturating_mul(1000);
                std::thread::sleep(std::time::Duration::from_millis(sleep_ms));
                PF_STAGE_PACE_US.fetch_add(sleep_us, Relaxed);
                PF_STAGE_PACE_SLEEPS.fetch_add(1, Relaxed);
            }
            return;
        }
    }
}

fn chunk_stage_ranges(ranges: &[(usize, usize)], max_bytes: usize) -> Vec<Vec<(usize, usize)>> {
    let mut batches: Vec<Vec<(usize, usize)>> = Vec::new();
    let mut cur: Vec<(usize, usize)> = Vec::new();
    let mut cur_bytes = 0usize;
    for &(p, n) in ranges {
        let mut off = 0usize;
        while off < n {
            let room = max_bytes.saturating_sub(cur_bytes);
            if room == 0 {
                batches.push(std::mem::take(&mut cur));
                cur_bytes = 0;
                continue;
            }
            let take = (n - off).min(room);
            cur.push((p + off, take));
            cur_bytes += take;
            off += take;
            if cur_bytes == max_bytes {
                batches.push(std::mem::take(&mut cur));
                cur_bytes = 0;
            }
        }
    }
    if !cur.is_empty() { batches.push(cur); }
    batches
}

fn pace_and_touch_ranges(ranges: &[(usize, usize)], paced: bool) {
    if ranges.is_empty() { return; }
    for batch in chunk_stage_ranges(ranges, PF_STAGE_TOUCH_BATCH_BYTES) {
        let bytes: u64 = batch.iter().map(|&(_, n)| n as u64).sum();
        if paced { pace_stage_touch(bytes); }
        touch_ranges_parallel(&batch);
    }
}

/// Fault every page of `ranges` in parallel (one volatile byte per 4 KiB page plus the
/// last byte), so the serial `htod` ring/pageable memcpys that follow read resident
/// pages instead of faulting them one syscall at a time on the GEMM-issue thread.
/// Bytes read are exactly the upload's (same ranges); values are discarded (`black_box`),
/// so no logit moves — residency only. Charged to `PF_STAGE_TOUCH_US`.
fn touch_ranges_parallel(ranges: &[(usize, usize)]) {
    if ranges.is_empty() || !*PF_STAGE_TOUCH { return; }
    use rayon::prelude::*;
    let t0 = std::time::Instant::now();
    ranges.par_iter().for_each(|&(p, n)| {
        let mut off = 0usize;
        while off < n {
            // SAFETY: `ranges` name live mmap spans the upload is about to read.
            unsafe { std::hint::black_box(std::ptr::read_volatile((p + off) as *const u8)); }
            off += 4096;
        }
        if n > 0 {
            unsafe { std::hint::black_box(std::ptr::read_volatile((p + n - 1) as *const u8)); }
        }
    });
    PF_STAGE_TOUCH_US.fetch_add(t0.elapsed().as_micros() as u64, Relaxed);
}

/// Copy one staged group `(expert, slot position)` into a staging section: Q4 runs stay one copy each, and each
/// sidecar-backed matrix uploads the expert's record slice and rebased index at its slot position. Q4 and rec
/// bytes go through `stage.copy_file`'s pread bounce ring (identical bytes to the mmap slices, without faulting
/// mmap pages into the working set); RAM sources (pin arena, rebased idx) use `stage.copy`. The caller brackets
/// the window with `stage.mark` / `stage.join` so its side-stream copies are ordered with the main queue's reads
/// of `staging`. Wave 5: this wrapper charges the whole upload to `PF_STAGE_HTOD_US`.
#[allow(clippy::too_many_arguments)]
fn stage_group_upload(g: &dyn Backend, m: &Model, il: usize, mats: &[Mat; 3], grp: &[(usize, usize)], section: usize,
                      staging: &Buf, idx_off: &[usize; 3], rec_off: &[usize; 3], stage: &mut DmaStage) -> anyhow::Result<()> {
    let t0 = std::time::Instant::now();
    let r = stage_group_upload_inner(g, m, il, mats, grp, section, staging, idx_off, rec_off, stage);
    PF_STAGE_HTOD_US.fetch_add(t0.elapsed().as_micros() as u64, Relaxed);
    PF_STAGE_CALLS.fetch_add(1, Relaxed);
    r
}

#[allow(clippy::too_many_arguments)]
fn stage_group_upload_inner(g: &dyn Backend, m: &Model, il: usize, mats: &[Mat; 3], grp: &[(usize, usize)], section: usize,
                      staging: &Buf, idx_off: &[usize; 3], rec_off: &[usize; 3], stage: &mut DmaStage) -> anyhow::Result<()> {
    let (needs, _) = source_sides(m, il);
    if *PF_STAGE_TOUCH {
        // Opt-in bisection only: parallel page-touch faults the same ranges the old direct-htod path read.
        let ranges = group_ranges(m, il, mats, grp, &needs);
        pace_and_touch_ranges(&ranges, *PF_STAGE_PACE);
    }
    for (mi, (name, mat)) in MATS.iter().zip(mats).enumerate() {
        let w = m.w.layer(il, name)?;
        let pin_entry = m.klsb_slice(&w).map(|s| s.entry.entry_index);
        let blocks_per = (mat.rows as u64 * mat.cols as u64) / 256;
        let mut k = 0usize;
        while k < grp.len() {
            let (e0, pos0) = grp[k];
            let dst_off = section + STAGE * mat.off + pos0 * mat.bytes;
            if let Some(eidx) = pin_entry {
                if let Some(hit) = crate::klsb::pin_lookup(eidx, e0 as u64 * blocks_per) {
                    // SAFETY: arena Q4 span is the expert's verbatim Q4 blocks (pinned copy, RAM-resident).
                    let q4s = unsafe { std::slice::from_raw_parts(hit.q4p, hit.q4_len) };
                    stage.copy(g, q4s, staging, dst_off)?;
                    k += 1;
                    continue;
                }
            }
            let mut end = k + 1;
            while end < grp.len() && grp[end].0 == grp[end - 1].0 + 1 && grp[end].1 == grp[end - 1].1 + 1 { end += 1; }
            let len = end - k;
            let slice = &w.data[e0 * mat.bytes..(e0 + len) * mat.bytes];
            // Same `(path, file_off)` resolution as fill's `place_mat`: `copy_file` preads the exact
            // bytes from the GGUF file into the bounce ring instead of faulting mmap pages into the
            // process working set. Anonymous/built RAM tensors keep the direct copy path.
            match crate::expert_cache::gguf_span_file(m, slice) {
                Some((path, file_off)) => stage.copy_file_stage(g, slice, Some(&path), file_off, staging, dst_off)?,
                None => stage.copy(g, slice, staging, dst_off)?,
            }
            // No weights::cold() here (root-cause fix 2026-12-25): explicitly dropping
            // the just-staged pages forced a refault whenever a later chunk/token
            // re-staged or CPU-served the same expert; the WS governor owns the quota
            // and reclaims clean file pages LRU-style without the explicit drop.
            k = end;
        }
        if let Some((idx_bytes, rec_cap, blocks)) = needs[mi] {
            let mut src = *mat;
            src.side_idx_bytes = idx_bytes;
            src.side_rec_cap = rec_cap;
            src.side_blocks = blocks;
            for &(e, pos) in grp {
                crate::expert_cache::upload_klsb_expert_at_staged(m, g, il, name, &src, e, m.cfg.n_expert, staging,
                    section + idx_off[mi] + pos * idx_bytes,
                    section + rec_off[mi] + pos * rec_cap, stage)?;
            }
        }
    }
    // Settle dtod hook: record this group's staged experts while their bytes
    // are live in staging, so a settle placement can copy them staging->pool
    // device-to-device instead of re-placing from host (identical bytes;
    // `ExpertCache::try_place_dtod` verifies geometry and falls back on any
    // miss). Decoded-BF16 pool slots cannot be dtod'd from Q4+sidecar staging
    // (the host place decodes), so they are not recorded. Slot keys evict
    // entries a later group overwrites in the same staging slot.
    if *crate::expert_cache::SETTLE_DTOD_ON && !mats.iter().any(|m| m.decoded_bf16()) {
        let mut entries = Vec::with_capacity(grp.len());
        for &(e, pos) in grp {
            let (mut w, mut idx, mut rec) = ([0usize; 3], [0usize; 3], [0usize; 3]);
            let (mut len_w, mut len_idx, mut len_rec) = ([0usize; 3], [0usize; 3], [0usize; 3]);
            for mi in 0..3 {
                w[mi] = section + STAGE * mats[mi].off + pos * mats[mi].bytes;
                len_w[mi] = mats[mi].bytes;
                if let Some((idx_bytes, rec_cap, _)) = needs[mi] {
                    idx[mi] = section + idx_off[mi] + pos * idx_bytes;
                    rec[mi] = section + rec_off[mi] + pos * rec_cap;
                    len_idx[mi] = idx_bytes;
                    len_rec[mi] = rec_cap;
                }
            }
            entries.push(crate::expert_cache::StagedExpert {
                il, e, src: staging.clone(), slot_key: (staging.addr(), section, pos),
                w, idx, rec, len_w, len_idx, len_rec, mats: *mats,
            });
        }
        crate::expert_cache::note_staged_experts(entries);
    }
    Ok(())
}

fn active_rows_eligible(g: &dyn Backend, m: &Model, il: usize, mats: &[Mat; 3]) -> bool {
    if !*PF_ACTIVE_ROWS || g.name() != "cuda" {
        return false;
    }
    let ok = source_sides(m, il).0.iter().all(Option::is_some)
        && mats.iter().all(|m| m.klsb_source() && crate::klsb::is_v4_family(m.side_version));
    if !ok { PF_ACTIVE_ROWS_FALLBACK.fetch_add(1, Relaxed); }
    ok
}

#[allow(clippy::too_many_arguments)]
fn stage_active_rows_group(g: &dyn Backend, m: &Model, il: usize, mats: &[Mat; 3], grp: &[(usize, usize)], section: usize,
                           staging: &Buf, idx_off: &[usize; 3], rec_off: &[usize; 3], stage: &mut DmaStage) -> anyhow::Result<()> {
    let t0 = std::time::Instant::now();
    let r = stage_active_rows_group_inner(g, m, il, mats, grp, section, staging, idx_off, rec_off, stage);
    PF_STAGE_HTOD_US.fetch_add(t0.elapsed().as_micros() as u64, Relaxed);
    PF_STAGE_CALLS.fetch_add(1, Relaxed);
    r
}

#[allow(clippy::too_many_arguments)]
fn stage_active_rows_group_inner(g: &dyn Backend, m: &Model, il: usize, mats: &[Mat; 3], grp: &[(usize, usize)], section: usize,
                                 staging: &Buf, idx_off: &[usize; 3], rec_off: &[usize; 3], stage: &mut DmaStage) -> anyhow::Result<()> {
    let needs = source_sides(m, il).0;
    let mut bytes = 0u64;
    for (mi, name) in MATS.iter().enumerate() {
        let Some((idx_bytes, rec_cap, blocks)) = needs[mi] else { continue };
        let mut src = mats[mi];
        src.side_idx_bytes = idx_bytes;
        src.side_rec_cap = rec_cap;
        src.side_blocks = blocks;
        let rows: Vec<u32> = (0..src.rows as u32).collect();
        for &(e, pos) in grp {
            let gather = crate::expert_cache::stage_active_rows_gather(m, g, il, name, &src, e, &rows, staging,
                section + STAGE * src.off + pos * src.bytes,
                section + rec_off[mi] + pos * rec_cap,
                section + idx_off[mi] + pos * idx_bytes, stage)?;
            bytes += gather.bytes;
        }
    }
    PF_ACTIVE_ROWS_BYTES.fetch_add(bytes, Relaxed);
    PF_ACTIVE_ROWS_GROUPS.fetch_add(1, Relaxed);
    if *crate::expert_cache::SETTLE_DTOD_ON && !mats.iter().any(|m| m.decoded_bf16()) {
        let mut entries = Vec::with_capacity(grp.len());
        for &(e, pos) in grp {
            let (mut w, mut idx, mut rec) = ([0usize; 3], [0usize; 3], [0usize; 3]);
            let (mut len_w, mut len_idx, mut len_rec) = ([0usize; 3], [0usize; 3], [0usize; 3]);
            for mi in 0..3 {
                w[mi] = section + STAGE * mats[mi].off + pos * mats[mi].bytes;
                len_w[mi] = mats[mi].bytes;
                if let Some((idx_bytes, rec_cap, _)) = needs[mi] {
                    idx[mi] = section + idx_off[mi] + pos * idx_bytes;
                    rec[mi] = section + rec_off[mi] + pos * rec_cap;
                    len_idx[mi] = idx_bytes;
                    len_rec[mi] = rec_cap;
                }
            }
            entries.push(crate::expert_cache::StagedExpert {
                il, e, src: staging.clone(), slot_key: (staging.addr(), section, pos),
                w, idx, rec, len_w, len_idx, len_rec, mats: *mats,
            });
        }
        crate::expert_cache::note_staged_experts(entries);
    }
    Ok(())
}

/// Float offsets into the scratch slab (each region holds `chunk` rows). Mixer and FFN regions alias, and so do the
/// hyper-connection read and PLE temporaries (`xn` .. `pv`), which run outside both.
struct Lay { h: usize, a: usize, b: usize, c: usize, d: usize, e: usize, rl: usize, wts: usize, ge: usize, ye: usize, shg: usize, shy: usize, sg: usize, up: usize, hr: usize,
             xn: usize, xnq: usize, lo: usize, hg: usize, pk: usize, pq: usize, pg: usize, pn: usize, pv: usize, inj: usize, mix: usize, mo: usize, emb: usize, hq: usize, attp: usize }

pub struct Scratch {
    pub chunk: usize,
    lay: Lay,
    slab: Buf,
    /// `[chunk, 3 * n_embd]` hidden states captured before EAGLE3 `extract_layers`.
    feat: Option<Buf>,
    /// `[chunk, n_ids * n_embd]` post-layer hidden states captured for DFlash `target_layer_ids`.
    dflash_feat: Option<Buf>,
    /// ids | xrow | inv, `chunk * k` each.
    ints: Buf,
    tiles: Buf,
    /// Tile list for exact KLSB grouped prefill (4-u64 rebased + 6-u64 arena base, sidecar models only).
    ktiles: Option<Buf>,
    staging: Buf,
}

struct Plan { lay: Lay, total: usize, feat: usize, dflash_feat: usize, ints: usize, tiles: usize, ktiles: usize, staging: usize }

fn plan(m: &Model, chunk: usize) -> Plan {
    let c = &m.cfg;
    let max_il = if c.n_nextn > 0 && c.eagle3.is_none() { c.n_layer + 1 } else { c.n_layer };
    let klsb = m.w.g.klsb().is_some();
    let mut geoms: Vec<([usize; 3], [Option<(usize, usize)>; 3])> = Vec::new();
    let mut global_caps = [0usize; 3];
    for il in 0..max_il {
        if il < c.n_layer && !c.is_moe_layer(il) { continue; }
        let mut bytes = [0usize; 3];
        for (i, name) in MATS.iter().enumerate() {
            if let Ok(t) = m.w.layer(il, name) { bytes[i] = t.expert(0, c.n_expert).data.len(); }
        }
        let needs = if klsb { crate::expert_cache::klsb_layer_side_needs(m, il) } else { [None; 3] };
        let mut sides = [None; 3];
        for i in 0..3 {
            if let Some((idx, cap, _)) = needs[i] {
                sides[i] = Some((idx, cap));
                global_caps[i] = global_caps[i].max(cap);
            }
        }
        geoms.push((bytes, sides));
    }
    let stage_section = geoms.iter().map(|(bytes, sides)| {
        let mut worst = [None; 3];
        for i in 0..3 { if let Some((idx, _)) = sides[i] { worst[i] = Some((idx, global_caps[i])); } }
        stage_section_bytes(bytes, worst)
    }).max().unwrap_or(0);
    let (ne, k) = (c.n_embd, c.n_expert_used.max(1));
    let (nv, kv, channels) = (c.ssm_dt_rank, c.n_head_kv * c.head_dim, c.ssm_d_inner + 2 * c.ssm_n_group * c.ssm_d_state);
    let q = c.n_head * c.head_dim;
    let hd = c.hc_n.max(1) * ne;
    let (h, base) = (hd * chunk, (hd + ne) * chunk); // x (hc_n streams a token) at 0, then h
    let mut at = base;
    let mut take = |n: usize| { let o = at; at += n * chunk; o };
    let (a, b, c2, d, e) = (take((2 * q).max(channels).max(2 * ne)), take(q.max(c.ssm_d_inner)), take(channels.max(3 * kv).max(if c.idx_top_k > 0 { (1 + 2 * super::QSA_H) * super::QSA_D } else { 0 })), take(q.max(c.ssm_d_inner)), take(2 * nv));
    let mix_end = at;
    at = base;
    let mut take = |n: usize| { let o = at; at += n * chunk; o };
    let (rl, wts, ge) = (take(c.n_expert), take(k), take((k * c.n_ff_exp).max(c.n_ff)));
    let (ye, shg, shy, sg) = (take(k * ne), take(c.n_ff_shexp), take(ne), take(1));
    let hr = take(if c.hadamard.is_some() { ne } else { 0 });  // Gyro files: the rotated h
    // Slab buffer for the exact-mode dense/shared `up` projection (was a per-layer `g.alloc`): sized for
    // whichever FFN the layer runs. Wave 6: allocated for every sidecar model (not only covered shapes):
    // the stage-local exact conversions in `prefill_chunk_to` reuse it on HC/mHC/QSA archs too, and
    // `plan` folds it into `total`, so slab sizing (`slab_bytes`/`bytes_for`) stays consistent.
    let up = if klsb { take(c.n_ff.max(c.n_ff_shexp)) } else { 0 };
    let mut total = at.max(mix_end);
    // A dense file's hr also holds the rotated attention and ssm_out inputs, which can be wider than n_embd.
    let hw = ne.max(c.n_head * c.head_dim).max(c.ssm_d_inner);
    let hr = if c.hadamard.as_ref().is_some_and(|r| r.dense) { total += hw * chunk; total - hw * chunk } else { hr };
    let (mut xn, mut xnq, mut lo, mut hg, mut pk, mut pq, mut pg, mut pn, mut pv) = Default::default();
    let (mut inj, mut mix, mut mo, mut emb, mut hq) = Default::default();
    if c.hc_n > 0 {
        at = base;
        let mut take = |n: usize| { let o = at; at += n * chunk; o };
        (xn, xnq, lo, hg, pk, pq, pg, pn, pv) = (take(hd), take(hd * 9 / 32), take(c.hc_rank), take(hd), take(hd), take(hd), take(hd), take(hd), take(ne));
        at = at.max(total);
        let mut take = |n: usize| { let o = at; at += n * chunk; o };
        (inj, mix, mo, emb, hq) = (take(c.hc_n), take(ne), take(ne), take(ne), take(ne * 9 / 32));
        total = at;
    } else if c.mhc_streams > 0 {
        let md = c.mhc_streams * ne;
        at = base;
        let mut take = |n: usize| { let o = at; at += n * chunk; o };
        xn = take(md);
        at = at.max(total);
        let mut take = |n: usize| { let o = at; at += n * chunk; o };
        (hg, mix, mo) = (take(md), take(ne), take(ne));
        total = at;
    }
    let attp = if klsb { total.next_multiple_of(64) } else { total };
    if klsb { total = attp + super::attn_part_bytes(c.n_head, c.head_dim, chunk) / 4; }
    let n_tiles = 3 * (chunk * k / GEMM_BM + 2 * c.n_expert);
    Plan {
        lay: Lay { h, a, b, c: c2, d, e, rl, wts, ge, ye, shg, shy, sg, up, hr, xn, xnq, lo, hg, pk, pq, pg, pn, pv, inj, mix, mo, emb, hq, attp },
        total,
        feat: if c.eagle3.is_some() { 3 * ne * chunk } else { 0 },
        dflash_feat: c.dflash.as_ref().map_or(0, |dc| dc.target_layer_ids.len() * ne * chunk),
        ints: 4 * chunk * k,
        tiles: 2 * n_tiles,
        ktiles: if c.is_moe() && klsb { 24 * n_tiles } else { 0 },
        staging: if c.is_moe() { stage_groups() * stage_section } else { 0 },
    }
}

impl Scratch {
    pub fn new(m: &Model, gpu: &dyn Backend, chunk: usize) -> anyhow::Result<Scratch> {
        let p = plan(m, chunk);
        Scratch::from_plan(gpu, chunk, gpu.zeros::<f32>(p.total)?, p)
    }

    pub fn with_slab(m: &Model, gpu: &dyn Backend, chunk: usize, slab: Buf) -> anyhow::Result<Scratch> {
        let p = plan(m, chunk);
        anyhow::ensure!(slab.len() >= 4 * p.total, "prefill slab: {} bytes, {} needed for {chunk} tokens", slab.len(), 4 * p.total);
        gpu.memset(&slab)?;
        Scratch::from_plan(gpu, chunk, slab, p)
    }

    fn from_plan(gpu: &dyn Backend, chunk: usize, slab: Buf, p: Plan) -> anyhow::Result<Scratch> {
        Ok(Scratch {
            chunk, lay: p.lay,
            slab,
            feat: (p.feat > 0).then(|| gpu.zeros::<f32>(p.feat)).transpose()?,
            dflash_feat: (p.dflash_feat > 0).then(|| gpu.zeros::<f32>(p.dflash_feat)).transpose()?,
            ints: gpu.zeros::<i32>(p.ints)?, tiles: gpu.zeros::<u64>(p.tiles)?,
            ktiles: (p.ktiles > 0).then(|| gpu.zeros::<u64>(p.ktiles)).transpose()?,
            staging: gpu.zeros::<u8>(p.staging)?,
        })
    }

    pub fn slab_bytes(m: &Model, chunk: usize) -> usize { 4 * plan(m, chunk).total }

    pub fn bytes_for(m: &Model, chunk: usize) -> usize {
        let p = plan(m, chunk);
        4 * (p.total + p.feat + p.dflash_feat + p.ints) + 8 * p.tiles + 8 * p.ktiles + p.staging
    }

    pub fn extra_bytes(m: &Model, chunk: usize) -> usize { Scratch::bytes_for(m, chunk) - Scratch::slab_bytes(m, chunk) }

    pub fn fit_chunk(m: &Model, budget: usize, min: usize, max: usize) -> usize {
        let (mut lo, mut hi, mut best) = (min, max.max(min), min);
        while lo <= hi {
            let mid = lo + (hi - lo) / 2;
            if Scratch::slab_bytes(m, mid) <= budget { best = mid; lo = mid + 1 } else { hi = mid - 1 }
        }
        best
    }

    /// Bytes of VRAM this scratch takes.
    pub fn bytes(&self) -> usize {
        self.slab.len()
            + self.feat.as_ref().map_or(0, Buf::len)
            + self.dflash_feat.as_ref().map_or(0, Buf::len)
            + self.ints.len()
            + self.tiles.len()
            + self.ktiles.as_ref().map_or(0, Buf::len)
            + self.staging.len()
    }
}

pub(super) fn chunk_covered_arch(m: &Model, layers: &[super::Layer]) -> bool {
    let c = &m.cfg;
    let attn_only = c.hc_n == 0 && c.mhc_streams == 0 && c.idx_top_k == 0
        && layers.iter().all(|l| matches!(l.mixer, super::Mixer::Attn { .. }) && l.mhc.is_none());
    let qwen4_combo = c.arch == "qwen4exp" && c.hc_n > 0 && c.idx_top_k > 0 && c.mhc_streams == 0
        && layers.iter().all(|l| l.mhc.is_none()
            && matches!(l.mixer, super::Mixer::Attn { qn: Some(_), kn: Some(_), .. } | super::Mixer::Delta { .. })
            && matches!(l.ffn, super::Ffn::Moe { .. }));
    m.w.g.klsb().is_some() && (attn_only || qwen4_combo)
}

impl GpuModel<'_> {
    /// Exact modes (sidecar or canonical BF16) run the decode-step tree sequentially wherever
    /// the chunked body does not yet bit-match it (§3.3, Pass 54–58; chunked conversions in
    /// `prefill_chunked` run the step kernels per row for covered archs).
    /// `STRATA_FORCE_CHUNKED_PREFILL=1` disables every exact sequential fallback so the
    /// ignored gate (`chunked_prefill_forced_matches_step_prefill`, + multi-slot parity)
    /// exercises the chunked kernels genuinely.
    pub(crate) fn exact_sequential(&self) -> bool {
        if std::env::var_os("STRATA_FORCE_CHUNKED_PREFILL").is_some_and(|v| v != "0") { return false; }
        (self.m.w.g.klsb().is_some() || crate::model::canonical_bf16_asked()) && !self.exact_chunk_covered()
    }

    /// Batched entry points (`prefill_slots`, `step_batch`, `step_rows`) still run their
    /// batched GEMM kernels, which do not bit-match the step tree on any arch — they keep the
    /// sequential fallback in every exact mode (the loops call `step`, so they are step-exact
    /// by construction). `STRATA_FORCE_CHUNKED_PREFILL=1` disables this too, for the gate.
    pub(crate) fn exact_batched_sequential(&self) -> bool {
        if std::env::var_os("STRATA_FORCE_CHUNKED_PREFILL").is_some_and(|v| v != "0") { return false; }
        self.m.w.g.klsb().is_some() || crate::model::canonical_bf16_asked()
    }

    /// Chunked prefill bit-matches the step tree only where every stage runs the step kernels:
    /// attention-mixer archs without hyper-connections, mHC, or QSA indexing (their chunked
    /// branches keep gemm_dense/online-softmax), in sidecar mode. Canonical-BF16 mode stays on
    /// the step path: its decoded-BF16 expert slots report `klsb_source() == false`, so the
    /// chunked body would route them through the plain int8-activation grouped kernels
    /// (lossy) — canonical chunked routing is separate future work (§2.6 step path stands).
    ///
    /// Wave 8 converted the qwen4exp chunked stages to step forms (QSA sel
    /// plumbing, fused rope, conv_silu at t==1, separate store+add, HC
    /// write+norm equivalence) and wave 9 budgeted the chunk-path staging
    /// footprint, so the combo is admitted by default (alongside `attn_only`).
    pub(crate) fn exact_chunk_covered(&self) -> bool {
        let covered = chunk_covered_arch(self.m, &self.layers);
        // Wave 6 diagnostic (once per process): name every failing covered clause for
        // the loaded model, with cfg flags and per-layer feature counts. Purely
        // observational — it never changes the result above.
        if !CHUNK_COVERED_DIAG.swap(true, Relaxed) {
            let c = &self.m.cfg;
            let (mut n_attn, mut n_delta, mut n_mhc, mut n_ple, mut n_hc, mut n_dense_ffn, mut n_moe_ffn) =
                (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
            for l in &self.layers {
                match &l.mixer {
                    super::Mixer::Attn { .. } => n_attn += 1,
                    super::Mixer::Delta { .. } => n_delta += 1,
                }
                if l.mhc.is_some() { n_mhc += 1; }
                if l.ple.is_some() { n_ple += 1; }
                if l.hc.is_some() { n_hc += 1; }
                match &l.ffn {
                    super::Ffn::Dense { .. } => n_dense_ffn += 1,
                    super::Ffn::Moe { .. } => n_moe_ffn += 1,
                }
            }
            let all_attn = self.layers.iter().all(|l| matches!(l.mixer, super::Mixer::Attn { .. }));
            let any_mhc_layer = self.layers.iter().any(|l| l.mhc.is_some());
            crate::say!("chunk_covered diag: arch={} klsb={} canonical_bf16={} hc_n={} hc_rank={} mhc_streams={} idx_top_k={} idx_n_head={} n_embd_ple={} layers={} attn={} delta={} mhc_layers={} ple_layers={} hc_layers={} dense_ffn={} moe_ffn={}; clauses: klsb_present={} hc_n==0:{} mhc_streams==0:{} idx_top_k==0:{} all_attn:{} mhc_none:{} qwen4_combo:{} exact_chunk_covered:{}",
                c.arch, self.m.w.g.klsb().is_some(), crate::model::canonical_bf16_asked(),
                c.hc_n, c.hc_rank, c.mhc_streams, c.idx_top_k, c.idx_n_head, c.n_embd_ple,
                self.layers.len(), n_attn, n_delta, n_mhc, n_ple, n_hc, n_dense_ffn, n_moe_ffn,
                self.m.w.g.klsb().is_some(), c.hc_n == 0, c.mhc_streams == 0, c.idx_top_k == 0,
                all_attn, !any_mhc_layer, c.arch == "qwen4exp" && c.hc_n > 0 && c.idx_top_k > 0 && c.mhc_streams == 0 && !any_mhc_layer, covered);
        }
        covered
    }

    /// Run `tokens` from the current position; returns the logits after the last one. Short prompts (and models
    /// loaded without a prefill chunk) go through the decode step.
    pub fn prefill(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<f32>> {
        let t0 = std::time::Instant::now();
        let fresh = self.pos == 0;
        if fresh { self.reset_shortlist(); }
        self.note_short_tokens(tokens);
        // Settle the previous prompt's deferred routing now, at this prompt's entry, instead of inside the
        // previous prompt's TTFT (see `settle_deferred`): a no-op on the first prompt and whenever the
        // previous prompt already settled between chunks.
        self.settle_at_entry();
        if self.prompt_cache_path.is_some() && fresh && tokens.len() > 1 {
            let (logits, reused) = self.prefill_cached(tokens, 0, tokens.len() - 1)?;
            if reused > 0 {
                crate::say!(
                    "warm start: reused {reused}/{} prompt tokens from cache (TTFT {:.1} ms)",
                    tokens.len(),
                    t0.elapsed().as_secs_f64() * 1e3
                );
            }
            return Ok(logits);
        }
        let r = self.prefill_with(tokens, &mut |_| Ok(()));
        // The post-prefill settle is deferred out of TTFT: `r` already holds the first-token logits, and the
        // paced swaps of a settle cost seconds. The prompt routing stays in `prompt[]` and settles at the
        // next prefill entry / first batched decode chunk (`settle_at_entry`), placement only either way.
        // (Wave 3 settled here after pf_end because step-path prefills recorded to prompt[] and never settled
        // inside prefill_with — the deferral preserves that pending routing, it only moves when it runs.)
        let done = self.pf_end();
        self.settle_deferred();
        let r = r?;
        if let Err(e) = done { crate::say!("prefill buffer: {e:#}; the reply runs with the buffer it has"); }
        if fresh {
            self.ext_draft_sync_prompt(tokens)?;
        } else if self.tail().ext_draft.is_some() {
            self.tail_mut().ext_draft_pend.extend_from_slice(tokens);
        }
        if let Some(ng) = self.ngram.as_mut() { ng.begin(tokens); }
        Ok(r)
    }

    /// `prefill`, calling `between` between two chunks (`serve --parallel` decodes the other slots there; it may
    /// make another slot current, and the prompt's slot is made current again after it).
    pub fn prefill_with(&mut self, tokens: &[u32], between: &mut dyn FnMut(&mut Self) -> anyhow::Result<()>) -> anyhow::Result<Vec<f32>> {
        let _mat_window = crate::memory::MaterializeGuard::new(); // wave 4: prefill materialization epoch (covers every exit path)
        let short = |s: &mut Self| { let r = s.step_all(tokens); crate::term::prefilled(tokens.len()); r };
        // A fresh-start call first settles the previous prompt's deferred routing (mid-prompt segments of a
        // cached prefill start at pos > 0 and skip this, so no segment settles the routing its own earlier
        // segments just recorded).
        if self.pos == 0 {
            self.settle_at_entry();
        }
        // Exact sidecar and canonical-BF16 modes: chunked prefill runs the step kernels per
        // row for covered archs (`exact_chunk_covered`: per-row GEMV projections/o-proj/FFN,
        // per-row decode attention, separate residual adds) and bit-matches step prefill
        // (forced gate `chunked_prefill_forced_matches_step_prefill`, Pass 62). Archs outside
        // the covered set keep the step path until their chunked branches are converted.
        // `STRATA_FORCE_CHUNKED_PREFILL=1` disables the bypass so the gate test genuinely
        // exercises the chunked body even where the bypass would otherwise apply.
        if self.exact_sequential() { return short(self); }
        if self.pf_missing() {
            if let Some((min, _)) = self.pf_chunk_bounds() {
                if let Err(e) = self.pf_set(min) { crate::say!("prefill buffer: {e:#}; the prompt goes through the decode step"); }
            }
        }
        let Some(chunk) = self.pf.as_ref().map(|p| p.chunk) else { return short(self) };
        // Covered archs bit-match the step tree in chunked form (Pass 62 gate), so the
        // short-prompt step fallback must not bypass chunking there: a calibrated
        // `short` (32/129/513 from the calibrate search) otherwise forces per-token
        // decode-step prefill (~1 tok/s) on ordinary short prompts (root-cause fix
        // 2026-12-25). Non-covered archs keep the step fallback unchanged.
        if tokens.len() < self.short && !self.exact_chunk_covered() { return short(self); }
        if let Err(e) = self.pf_grow(tokens.len()) {
            let now = self.pf.as_ref().map_or(0, |p| p.chunk);
            crate::say!("prefill buffer: {e:#}; the prompt takes {now} tokens a pass");
        }
        if self.pf_missing() {
            if let Some((min, _)) = self.pf_chunk_bounds() {
                if let Err(e) = self.pf_set(min) { crate::say!("prefill buffer: {e:#}; the prompt goes through the decode step"); }
            }
            if self.pf_missing() { return short(self); }
        }
        let chunk = match self.pf_chunk_min() { 0 => chunk, c => c };
        anyhow::ensure!(self.pos + tokens.len() <= self.ctx, "context full ({} tokens; raise --ctx)", self.ctx);
        // The whole prompt's K/V at once, or a window when it does not fit (each chunk then makes its own room).
        self.kv_reserve(self.pos + tokens.len())?;
        // STRATA_PF_ADAPT=N: place the hot experts after every N-th chunk of a long prompt, not only after all of it,
        // so the later chunks run with the placement the first ones showed. Exact sidecar prompts default to
        // adapting between chunks (the staged stream is large and re-staging hot experts every chunk dominates);
        // other models keep 0 (off) unless the env requests it.
        let nchunks = tokens.len().div_ceil(chunk);
        // Pass 65: intermediate settles restored in bounded mode (Pass 63 zeroed
        // them, leaving only the single end-of-prefill settle — which the old
        // per-call budget then capped at 24 swaps into pool 0). Settle is now
        // budget-exempt and self-limiting: after the first settle the pools match
        // the prompt, so later settles mostly fail swap_wins instead of staging.
        let every = std::env::var("STRATA_PF_ADAPT").ok().and_then(|v| v.parse::<usize>().ok())
            .unwrap_or_else(|| if self.m.w.g.klsb().is_some() && nchunks > 1 && self.next.is_none() {
                if nchunks <= 4 { 1 } else { 4 }
            } else { 0 });
        if self.pipe_ok(every, nchunks) {
            self.prefill_pipelined(tokens, chunk)?;
        } else {
            for (i, ch) in tokens.chunks(chunk).enumerate() {
                if i > 0 { let cur = self.cur; between(self)?; self.use_slot(cur); }
                self.kv_room(ch.len())?;
                self.prefill_chunk(ch, None, None)?;
                crate::term::prefilled(ch.len());
                if every > 0 && (i + 1) % every == 0 && i + 1 < nchunks { self.adapt_experts()?; }
            }
        }
        // The prompt's routing predicts the reply's, but placing its hot experts here cost seconds of paced
        // swaps before the logits below were even read (the TTFT path). The settle is deferred: `prompt[]`
        // keeps the routing and it runs at the next prefill entry / first batched decode chunk instead
        // (placement only; the intermediate between-chunk settles above are unchanged).
        self.settle_deferred();
        let s = self.tail();
        let (g, ne) = (&s.gpu, s.m.cfg.n_embd);
        let h = s.bufs["h"].addr();
        // `prefill_chunk` leaves the last hidden state in row 0 of `x`, as after `step` (the MTP draft reads it).
        match (&s.output_norm, &s.output_hc) {
            (Some(on), _) => g.rms_norm(s.x.addr(), 0, on.ptr, h, 0, ne, 1, s.m.cfg.eps)?,
            (None, Some(hr)) => s.hc_read(hr, s.x.addr(), 1, &s.hc_at(), None)?,
            _ => unreachable!(),
        }
        let h = s.dense_head(h, 1)?;
        g.gemv(s.output.as_ref().unwrap(), h, s.logits.addr())?;
        g.get::<f32>(&s.logits, 0, s.m.cfg.n_vocab)
    }

    /// Whether `prefill_with` may pipeline this prompt over the parts of a `--device` split: one request
    /// (`--parallel 1`, so `between` has no other slot to decode), a text prompt of two or more chunks, no
    /// `STRATA_PF_ADAPT`, no DFlash draft. `STRATA_PF_PIPE=0` turns it off.
    fn pipe_ok(&self, every: usize, nchunks: usize) -> bool {
        self.next.is_some() && nchunks > 1 && every == 0 && self.slots() == 1 && self.pf_mrope.is_none()
            && self.parts().all(|p| p.dflash.is_none() && p.pf.is_some())
            && std::env::var("STRATA_PF_PIPE").map_or(true, |v| v != "0")
    }

    /// Pipelined prefill over a `--device` split: each part runs on its own thread, and a part starts chunk k + 1
    /// as soon as it has handed chunk k to the next part, so the devices compute different chunks at the same time
    /// instead of taking turns. Each part reads only its own layers' state (KV, recurrent state) from the chunks
    /// before, and it takes the chunks in order, so the result is the same as the sequential loop's.
    fn prefill_pipelined(&mut self, tokens: &[u32], chunk: usize) -> anyhow::Result<()> {
        use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
        type Hand = (usize, HandOut);
        type Pool = Box<dyn crate::backend::SharedHost>;
        // Detach the parts after this one, so that each can be lent to its own thread; reattached below.
        let ro = self.rope_offset;
        let mut rest: Vec<Box<Self>> = Vec::new();
        let mut nx = self.next.take();
        while let Some(mut b) = nx { nx = b.next.take(); b.rope_offset = ro; rest.push(b); }
        let n = rest.len();
        // Two pinned hand-off buffers per hop, kept on the receiving part and reused (`STRATA_PF_PINNED=0`: Vecs).
        // A sender takes a free one from the hop's return channel, the receiver gives it back once its upload is done.
        let cap = self.pf.as_ref().unwrap().chunk * self.m.cfg.hc_n.max(1) * self.m.cfg.n_embd;
        let pinned = std::env::var("STRATA_PF_PINNED").map_or(true, |v| v != "0");
        let mut pools: Vec<(Option<SyncSender<Pool>>, Option<Receiver<Pool>>)> = Vec::with_capacity(n);
        for part in rest.iter_mut() {
            if part.hand.iter_mut().any(|b| b.f32s().len() < cap) { part.hand.clear(); }
            // A failed allocation falls back to Vecs for this hop: an early return here would lose the detached parts.
            while pinned && part.hand.len() < 2 {
                let Ok(Some(b)) = part.gpu.alloc_shared_host(cap) else { break };
                part.hand.push(b);
            }
            if part.hand.is_empty() { pools.push((None, None)); continue; }
            let (rtx, rrx) = sync_channel::<Pool>(part.hand.len());
            for b in part.hand.drain(..) { rtx.send(b).expect("hand-off pool"); }
            pools.push((Some(rtx), Some(rrx)));
        }
        // A sender: run the chunk, waiting first for a free buffer of the hop after it (when it has a pool).
        fn send_chunk<P: FnOnce(&mut HandOut) -> anyhow::Result<()>>(run: P, ci: usize, free: Option<&Receiver<Pool>>, tx: &SyncSender<Hand>)
                                                                     -> anyhow::Result<bool> {
            let tw = std::time::Instant::now();
            let mut out = HandOut { buf: free.and_then(|r| r.recv().ok()), ..Default::default() };
            pf_prof::add_wait(0.0, tw.elapsed().as_secs_f64());
            run(&mut out)?;
            let tw = std::time::Instant::now();
            let ok = tx.send((ci, out)).is_ok();
            pf_prof::add_wait(0.0, tw.elapsed().as_secs_f64());
            Ok(ok)
        }
        let mut leftovers: Vec<(usize, Receiver<Pool>)> = Vec::new();
        // A panic on this (the head's) thread must not skip the reattachment below: the server catches a request's
        // panic and keeps the model, which would be left without its later parts.
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| std::thread::scope(|sc| -> anyhow::Result<()> {
            let (mut txs, mut rxs) = (Vec::with_capacity(n), Vec::with_capacity(n));
            for _ in 0..n { let (tx, rx) = sync_channel::<Hand>(1); txs.push(Some(tx)); rxs.push(Some(rx)); }
            let head_tx = txs[0].take().unwrap();
            let mut frees: Vec<Option<Receiver<Pool>>> = pools.iter_mut().map(|p| p.1.take()).collect();
            let head_free = frees[0].take();
            let mut handles = Vec::with_capacity(n);
            for (i, part) in rest.iter_mut().enumerate() {
                let rx = rxs[i].take().unwrap();
                let tx = txs.get_mut(i + 1).and_then(Option::take);
                let back = pools[i].0.take();
                let free = frees.get_mut(i + 1).and_then(Option::take);
                handles.push(sc.spawn(move || -> anyhow::Result<Option<(usize, Receiver<Pool>)>> {
                    let mut rx = rx.into_iter();
                    loop {
                        let tw = std::time::Instant::now();
                        let Some((ci, mut hin)) = rx.next() else { break };
                        pf_prof::add_wait(tw.elapsed().as_secs_f64(), 0.0);
                        let ch = &tokens[ci * chunk..((ci + 1) * chunk).min(tokens.len())];
                        let pe = std::mem::take(&mut hin.pe);
                        let nrow = hin.n;
                        let xs: &[f32] = match hin.buf.as_mut() { Some(b) => &b.f32s()[..nrow], None => &hin.xs };
                        let go = match &tx {
                            Some(tx) => send_chunk(|out| part.prefill_chunk_to(ch, Some((xs, &pe)), None, Some(out)), ci, free.as_ref(), tx)?,
                            None => {
                                part.prefill_chunk_to(ch, Some((xs, &pe)), None, None)?;
                                // The upload from the buffer is asynchronous: done before the buffer goes back.
                                if hin.buf.is_some() { part.gpu.sync()?; }
                                crate::term::prefilled(ch.len());
                                true
                            }
                        };
                        // A part with a next part ends `prefill_chunk_to` with a blocking `dtoh` on the stream that ran
                        // the upload, so that upload is done here too; only the last part needed the `sync` above.
                        if let (Some(b), Some(back)) = (hin.buf.take(), &back) { let _ = back.send(b); }
                        if !go { break; }
                    }
                    Ok(free.map(|f| (i + 1, f)))
                }));
            }
            let mut r = Ok(());
            for (ci, ch) in tokens.chunks(chunk).enumerate() {
                match send_chunk(|out| self.prefill_chunk_to(ch, None, None, Some(out)), ci, head_free.as_ref(), &head_tx) {
                    Err(e) => { r = Err(e); break; }
                    Ok(false) => break,
                    Ok(true) => {}
                }
            }
            drop(head_tx);
            if let Some(f) = head_free { leftovers.push((0, f)); }
            for h in handles {
                match h.join().unwrap_or_else(|_| Err(anyhow::anyhow!("prefill pipeline: a device thread panicked"))) {
                    Ok(f) => leftovers.extend(f),
                    Err(e) => if r.is_ok() { r = Err(e) },
                }
            }
            r
        })));
        // Every buffer is back in its hop's return channel (or lost with an error, then allocated again next time).
        for (i, rrx) in leftovers { rest[i].hand.extend(rrx.try_iter()); }
        let mut acc = None;
        for mut b in rest.into_iter().rev() { b.next = acc; acc = Some(b); }
        self.next = acc;
        res.unwrap_or_else(|p| std::panic::resume_unwind(p))
    }

    /// Image rows of a prompt in one batched forward, up to a chunk. Returns how many rows it ran: 0 when this model
    /// has no batched prefill for them, and never `ids`' last row (the caller takes that row's logits from
    /// `step_embed`).
    pub(super) fn prefill_image_rows(&mut self, embs: &[Vec<f32>], pos: &[[i32; 4]], ids: &[u32]) -> anyhow::Result<usize> {
        let c = &self.m.cfg;
        let Some(chunk) = self.pf.as_ref().map(|p| p.chunk) else { return Ok(0) };
        if c.mrope_sections.is_none() { return Ok(0); }
        let min = self.pf_chunk_min();
        let chunk = if min == 0 { chunk } else { min.min(chunk) }.max(1);
        let n = embs.len().min(chunk).min(pos.len().saturating_sub(1));
        if n < 2 { return Ok(0); }
        let segs = crate::backend::mrope_segments(&pos[..n]);
        let first = segs.iter().flat_map(|&(a, ..)| pos[a].map(|p| [p, 0]).concat()).collect();
        anyhow::ensure!(self.pos + n <= self.ctx, "context full ({} tokens; raise --ctx)", self.ctx);
        self.kv_need(self.cur, self.pos + n)?;
        let emb: Vec<f32> = embs[..n].iter().flat_map(|x| x.repeat(c.hc_n.max(1))).collect();
        let pe: Vec<f32> = if self.ple_ring.is_some() {
            ids[..n].iter().flat_map(|&tk| self.m.ple_embed(&mut self.ple_prev, tk)).collect()
        } else {
            vec![]
        };
        self.pf_mrope = Some((segs, first));
        let r = self.prefill_chunk(&ids[..n], Some((&emb, &pe)), None);
        self.pf_mrope = None;
        r?;
        crate::term::prefilled(n);
        Ok(n)
    }

    /// `rope_neox` of `t` tokens' heads at `x` (`per` a token, `stride` floats apart). Image rows (`pf_mrope`) turn
    /// each M-RoPE section by its own position: in each segment a section that moves turns token by token, one that
    /// stays turns the segment's rows as one token.
    fn rope_chunk(&self, x: u64, stride: usize, t: usize, per: usize, rope: u64) -> anyhow::Result<()> {
        let c = &self.m.cfg;
        let (Some((segs, _)), Some(sec), Some(buf)) = (&self.pf_mrope, c.mrope_sections, &self.pf_mrope_buf) else {
            return self.gpu.rope_neox(x, stride, t * per, per, c.n_rot, rope, c.rope_base);
        };
        crate::backend::rope_mrope_segments(&*self.gpu, x, stride, per, segs, buf.addr(), c.n_rot, c.rope_base, sec)
    }

    /// A dense rotated file (`config::Hadamard::dense`): the head reads H(s·h), in place over `nr` rows at `h`.
    pub(super) fn dense_head(&self, h: u64, nr: usize) -> anyhow::Result<u64> {
        if let Some((s, r)) = self.hada.as_ref().zip(self.m.cfg.hadamard.as_ref()).filter(|(_, r)| r.dense) {
            self.gpu.hadamard(h, 0, s[0].addr(), 0, h, self.m.cfg.n_embd, r.block, nr)?;
        }
        Ok(h)
    }

    /// Move the hot missed experts into VRAM (all parts of a split model). A fully resident cache has no hot missed
    pub(super) fn adapt_experts(&mut self) -> anyhow::Result<()> {
        let (adapt, keep) = (self.adapt_every > 0, self.keep_decode_set);
        let mut p = Some(&mut *self);
        while let Some(q) = p {
            let big = q.pf_chunk() > q.pf_chunk_bounds().map_or(usize::MAX, |b| b.0);
            if let Some(cache) = q.cache.as_mut() {
                if adapt && !big && !cache.fully_resident() && cache.prompt_pending() {
                    PF_SETTLE_RUN_PARTS.fetch_add(1, Relaxed);
                    cache.settle(q.m, &*q.gpu, keep)?;
                }
            }
            p = q.next.as_deref_mut();
        }
        Ok(())
    }

    /// Whether any part of a split model still holds un-settled prompt routing (`prompt[]`).
    fn prompt_pending_any(&self) -> bool {
        let mut p = Some(&*self);
        while let Some(q) = p {
            if q.cache.as_ref().is_some_and(|c| c.prompt_pending()) { return true; }
            p = q.next.as_deref();
        }
        false
    }

    /// Record that a post-prefill settle is being deferred out of the TTFT path: the prompt routing stays in
    /// `prompt[]` (placement only, never a logit bit) and the settle runs at the next entry point below instead
    /// of before the first-token logits reach the caller. Counts the deferral only when routing is pending.
    /// Wave 4 (A): settle placements already consumed per-layer during prefill (dtod hits
    /// counted at consumption, see `queue_consume_dtod`) are resident by now; this deferred
    /// settle places only the remainder and counts its own misses. It is deliberately NOT
    /// dispatched here for token-0 overlap: dispatches snapshot `prompt[]`, and multi-segment
    /// `prefill_cached` calls still appends routing after the mid-prefill site, so an early
    /// publish would clear routing it never saw; the first-decode-step hook already dispatches
    /// before token 0's forward, leaving only the caller sampling gap unoverlapped.
    /// Wave 5 (B): consumption attribution lives in `dtod_stats()` (`consume_plan_*` gates /
    /// candidates / victims / planned, `consume_hook_*` structure, `consume_queue_calls`).
    fn settle_deferred(&self) {
        if self.prompt_pending_any() {
            PF_SETTLE_DEFERRED.fetch_add(1, Relaxed);
            crate::detail!("prefill settle deferred out of TTFT (prompt routing stays pending for the next prefill/decode step)");
        }
    }

    /// Run a deferred settle at an entry point that is not on the critical path of the logits it precedes: the
    /// start of a fresh `prefill`/`prefill_cached` (settling the previous prompt), the start of a fresh-start
    /// `prefill_with`, and the first batched decode chunk (`prefill_chunk_to` with rows). Non-fatal: a failed
    /// deferred settle leaves the experts where they are, exactly like the old post-prefill call.
    fn settle_at_entry(&mut self) {
        if !self.prompt_pending_any() { return; }
        PF_SETTLE_AT_ENTRY.fetch_add(1, Relaxed);
        if let Err(e) = self.adapt_experts() { crate::say!("deferred prefill settle: {e:#}; the experts stay where they are"); }
    }

    /// A fresh sequence: `prefill(tokens)` from position 0, reusing earlier work. The state after `tokens[..keep]` is
    /// saved; when the saved tokens are a prefix of the next call's `tokens[..keep]`, that call starts from them
    /// (KV past them is rewritten, the recurrent state is copied back). The state after `tokens[..sys]` (the system
    /// prompt, `sys <= keep`) is stashed in host memory: a call whose history does not extend the saved one but
    /// starts with the same system prompt starts from there. A saved state that a call replaces is parked in host
    /// memory (up to `cache_ram`), and a later call that continues it takes it back, so a side request with another
    /// prompt does not cost the main conversation its cache. Returns the logits and the tokens reused.
    pub fn prefill_cached(&mut self, tokens: &[u32], sys: usize, keep: usize) -> anyhow::Result<(Vec<f32>, usize)> {
        self.prefill_cached_with(tokens, sys, keep, &mut |_| Ok(()))
    }

    /// `prefill_cached` with `prefill_with`'s `between`.
    pub fn prefill_cached_with(&mut self, tokens: &[u32], sys: usize, keep: usize, between: &mut dyn FnMut(&mut Self) -> anyhow::Result<()>)
        -> anyhow::Result<(Vec<f32>, usize)> {
        let _mat_window = crate::memory::MaterializeGuard::new(); // wave 4: outer epoch so cached-prefill segments nest into one window
        let r = self.prefill_cached_body(tokens, sys, keep, between);
        if r.is_err() { let _ = self.pf_end(); }
        r
    }

    fn prefill_cached_body(&mut self, tokens: &[u32], sys: usize, keep: usize, between: &mut dyn FnMut(&mut Self) -> anyhow::Result<()>)
        -> anyhow::Result<(Vec<f32>, usize)> {
        anyhow::ensure!(sys <= keep && keep < tokens.len(), "prefill_cached: sys {sys}, keep {keep} of {} tokens", tokens.len());
        self.drafts_back()?;
        self.reset_shortlist();
        self.note_short_tokens(tokens);
        // Settle the previous prompt's deferred routing at this call's entry (covers direct prefill_cached
        // callers that bypass prefill()'s entry settle; a second settle here is a pending-gated no-op).
        self.settle_at_entry();
        let reused = self.cache_begin(tokens, keep)?;
        if sys > reused {
            self.prefill_with(&tokens[reused..sys], between)?;
            self.stash(&tokens[..sys])?;
        }
        let from = reused.max(sys);
        if keep > from {
            self.prefill_with(&tokens[from..keep], between)?;
            self.save_state()?;
            (self.saved_ids, self.saved_owner) = (tokens[..keep].to_vec(), self.owner);
            if let Err(e) = self.sync_saved_to_prompt_cache() {
                crate::say!("warning: could not save prompt cache: {e:#}");
            }
        }
        let logits = self.prefill_with(&tokens[keep..], between)?;
        let _resting = self.pf_end().unwrap_or_else(|e| { crate::say!("prefill buffer: {e:#}; the reply runs with the buffer it has"); false });
        // Post-prefill settle deferred out of TTFT (see prefill_with): the routing stays pending in prompt[].
        self.settle_deferred();
        self.ext_draft_sync_prompt(tokens)?;
        if let Some(ng) = self.ngram.as_mut() { ng.begin(tokens); }
        self.reply_base = tokens.to_vec();
        Ok((logits, reused))
    }

    /// The start of `prefill_cached`: return to the longest state (saved, stashed or parked) that `tokens[..keep]`
    /// continues, and return its length.
    pub(super) fn cache_begin(&mut self, tokens: &[u32], keep: usize) -> anyhow::Result<usize> {
        // A text prompt: positions are KV rows again (after an image prompt they were offset).
        self.rope_offset = 0;
        self.reply_base.clear();
        self.reply_mark = 0;
        // A slot whose K/V slid (`kv_reserve`) holds no prefix any prompt could reuse: it starts over.
        let win = self.windowed(self.cur);
        if win { self.reset()?; }
        let (hit, own) = (self.saved_ids.len(), self.owner);
        let stashed = self.sys.as_ref().filter(|_| self.sys_owner == own).map_or(0, |s| if tokens[..keep].starts_with(&s.3) { s.3.len() } else { 0 });
        let extends = hit > 0 && hit >= stashed && self.saved_owner == own && tokens[..keep].starts_with(&self.saved_ids);
        // Why a request reused nothing (the caller reports only the count): one line per request at STRATA_VERBOSE=1.
        crate::detail!("cache_begin: keep {keep} of {} windowed {win} | saved {hit} (owner {} vs {own}) | stash {stashed} (owner {} vs {own}) | parked {} {:?}",
            tokens.len(), self.saved_owner, self.sys_owner, self.parked.len(),
            self.parked.iter().map(|p| (p.owner, p.ids.len())).collect::<Vec<_>>());
        // The longest parked state this prompt continues and whose buffers this prompt's shape still fits (an image
        // prompt leaves the head aside, so a state parked with it is skipped, not dropped: the text prompt that
        // follows takes it back). One parked by another conversation is left for that conversation's own prompt.
        let best = self.parked.iter().enumerate().filter(|(_, p)| p.owner == own && tokens[..keep].starts_with(&p.ids) && self.parked_fits(p))
            .max_by_key(|(_, p)| p.ids.len()).map(|(i, p)| (i, p.ids.len()))
            .filter(|&(_, n)| n > stashed && !(extends && n <= hit));
        let reused = if let Some((i, n)) = best {
            let copy = self.parked[i].sys.then(|| self.parked[i].clone());
            self.unpark(i)?;
            if let Some(c) = copy { self.insert_parked(c); }
            n
        } else if extends {
            self.restore_state()?;
            hit
        } else if stashed > 0 {
            // A kept reply this prompt does not continue (its reasoning dropped, a regenerate): the prompt goes on
            // from the history before it, so the reply state is not worth a host copy of its KV.
            if !self.reply_on_stash() { self.park()?; }
            self.unstash()?;
            stashed
        } else {
            // Park the history before a kept reply rather than the reply: a later prompt that returns to that
            // conversation renders the reply as its history does, not as it was decoded.
            if self.reply_on_stash() { self.unstash()?; }
            self.park()?;
            self.reset()?;
            0
        };
        self.reply_kept = false;
        // The stash stays valid while its KV entries do: this prompt rewrites them only past `reused`. A parked state
        // brings its own KV, which may have been computed in other chunks.
        if best.is_some() || stashed == 0 && self.sys.as_ref().is_some_and(|s| reused < s.3.len()) { self.sys = None; }
        crate::detail!("cache_begin: reused {reused} of keep {keep}");
        Ok(reused)
    }

    /// `prefill_cached` for several slots in shared forwards (models with `batch_cap`): `jobs` holds (slot, owner,
    /// tokens, sys, keep) for distinct slots, each prompt within the context. The rows of all prompts go through the
    /// batched forward in job order; `between` runs between two forwards (it may make another slot current, and an
    /// unshifted slot is made current again after it). Returns per job the logits and the tokens reused. On an error
    /// the jobs' slots are reset.
    pub fn prefill_slots(&mut self, jobs: &[(usize, u64, &[u32], usize, usize)], between: &mut dyn FnMut(&mut Self) -> anyhow::Result<()>)
        -> anyhow::Result<Vec<(Vec<f32>, usize)>> {
        let r = self.prefill_slots_run(jobs, between);
        if r.is_err() { for j in jobs { self.use_slot(j.0); self.reset()?; } }
        r
    }

    fn prefill_slots_run(&mut self, jobs: &[(usize, u64, &[u32], usize, usize)], between: &mut dyn FnMut(&mut Self) -> anyhow::Result<()>)
        -> anyhow::Result<Vec<(Vec<f32>, usize)>> {
        use crate::backend::ATT_SPLITS;
        // Exact modes (Pass 58): batched forwards do not bit-match sequential step prefill
        // (multi-slot parity finding), so serve each job through the step path in order.
        // `between` still runs between jobs, with the job's slot re-selected after it.
        if self.exact_batched_sequential() {
            let dense = self.bt.as_ref().is_some_and(|b| b.dense);
            let mut out = Vec::with_capacity(jobs.len());
            for &(sl, owner, tokens, sys, keep) in jobs {
                anyhow::ensure!(sys <= keep && keep < tokens.len() && tokens.len() <= self.ctx, "prefill_slots: sys {sys}, keep {keep} of {} tokens", tokens.len());
                self.use_slot(sl);
                self.kv_need(sl, tokens.len())?;
                self.owner = owner;
                let n = self.cache_begin(tokens, keep)?;
                if dense {
                    if sys > n { self.pos = sys; self.stash(&tokens[..sys])?; }
                    if keep > n.max(sys) {
                        self.pos = keep;
                        self.save_state()?;
                        (self.saved_ids, self.saved_owner) = (tokens[..keep].to_vec(), owner);
                    }
                }
                self.pos = n;
                let logits = self.step_all(&tokens[n..])?;
                out.push((logits, n));
                between(self)?;
            }
            return Ok(out);
        }
        let (cap, max) = (self.batch_cap(), self.bt.as_ref().map_or(0, |b| b.rows));
        anyhow::ensure!((1..=cap).contains(&jobs.len()), "prefill_slots: {} prompts, {cap} at most", jobs.len());
        let dense = self.bt.as_ref().is_some_and(|b| b.dense);
        // Rows of three phases: up to `sys`, up to `keep`, the rest. A model without recurrent state runs them as one
        // (a saved state is a position, and the forwards write its KV); else a phase's forwards end where the
        // states of its prompts are stashed or saved.
        let (mut phases, mut reused) = ([vec![], vec![], vec![]], vec![]);
        for &(sl, owner, tokens, sys, keep) in jobs {
            anyhow::ensure!(sys <= keep && keep < tokens.len() && tokens.len() <= self.ctx, "prefill_slots: sys {sys}, keep {keep} of {} tokens", tokens.len());
            self.use_slot(sl);
            self.kv_need(sl, tokens.len())?;
            self.owner = owner;
            let n = self.cache_begin(tokens, keep)?;
            if dense {
                if sys > n { self.pos = sys; self.stash(&tokens[..sys])?; }
                if keep > n.max(sys) {
                    self.pos = keep;
                    self.save_state()?;
                    (self.saved_ids, self.saved_owner) = (tokens[..keep].to_vec(), owner);
                }
            }
            self.pos = n;
            let cut = if dense { [n, n, n] } else { [n, sys.max(n), keep.max(n)] };
            for (ph, w) in phases.iter_mut().zip([cut[0]..cut[1], cut[1]..cut[2], cut[2]..tokens.len()]) {
                ph.extend(w.map(|i| (sl, tokens[i], i + 1 == tokens.len())));
            }
            reused.push(n);
        }
        // The attention partials hold `cap` rows at ATT_SPLITS splits; short prompts need fewer splits a row.
        let splits = jobs.iter().map(|j| j.2.len()).max().unwrap().div_ceil(256).clamp(1, ATT_SPLITS);
        let (mut out, mut first) = (vec![], true);
        for (p, rows) in phases.iter().enumerate() {
            for ch in rows.chunks(max.min(cap * ATT_SPLITS / splits)) {
                if !first {
                    let cur = self.cur;
                    let r = between(self);
                    self.use_slot(cur);
                    r?;
                }
                first = false;
                out.extend(self.batch_rows(ch, false)?);
            }
            if rows.is_empty() || p == 2 { continue; }
            for &(sl, owner, tokens, sys, keep) in jobs {
                let at = if p == 0 { sys } else { keep };
                if !rows.iter().any(|r| r.0 == sl) { continue; }
                self.use_slot(sl);
                self.owner = owner;
                anyhow::ensure!(self.pos == at, "prefill_slots: slot {sl} at {} after phase {p}, not {at}", self.pos);
                if p == 0 { self.stash(&tokens[..sys])?; } else {
                    self.save_state()?;
                    (self.saved_ids, self.saved_owner) = (tokens[..keep].to_vec(), owner);
                }
            }
        }
        Ok(out.into_iter().zip(reused).map(|((_, l), n)| (l, n)).collect())
    }

    /// Step prefill wrapper (wave 3): routing during the prompt records into
    /// `prompt[]` (settle's accumulator) instead of decode `counts`, and adapt
    /// swaps pause — the post-prefill settle then places the prompt's hot set
    /// before decode starts. Restores the flag on every exit path.
    fn step_all(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<f32>> {
        let prev = self.prompt_recording.replace(true);
        let r = self.step_all_inner(tokens);
        self.prompt_recording.set(prev);
        r
    }

    fn step_all_inner(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<f32>> {
        let mut logits = Vec::new();
        // Hyper-connection / mHC models: TMAX tokens per forward (prompts too short for the chunked GEMM prefill).
        if self.m.cfg.hc_n > 0 || self.m.cfg.mhc_streams > 0 {
            // The draft head's entry for a token pairs it with the stack of the token before: row 0 of `x` at the
            // start (as below), then the rows of the chunk.
            let mut last = 0;
            for ch in tokens.chunks(self.tmax()) {
                let fill = self.mtp_synced();
                if fill && self.pos > 0 { let r = self.row_ptr(last); self.mtp_run(&ch[..1], r, false)?; }
                logits = self.verify(ch)?.pop().unwrap();
                if fill && ch.len() > 1 { let r = self.row_ptr(0); self.mtp_run(&ch[1..], r, false)?; }
                last = ch.len() - 1;
            }
            return Ok(logits);
        }
        for &t in tokens {
            // The draft head's entry for `t` pairs it with the hidden state of the token before (row 0 of `x`).
            if self.pos > 0 && self.mtp_synced() { let r = self.row_ptr(0); self.mtp_run(&[t], r, false)?; }
            logits = self.step(t)?;
        }
        Ok(logits)
    }

    /// `input`: the hidden rows and PLE input from the part before (None: embed `toks`).
    /// `rows`: the chunk is a step of a batch (`batch_rows` on a model with recurrent layers or experts): per row its
    /// slot, and the attention splits. Row r runs at the position in `Batch::step` on its own slot's state, the KV
    /// through `Batch::kvt`; the hidden rows are left in the slab, and no position moves.
    fn prefill_chunk(&mut self, toks: &[u32], input: Option<(&[f32], &[f32])>, rows: Option<(&[usize], usize)>) -> anyhow::Result<()> {
        self.prefill_chunk_to(toks, input, rows, None)
    }

    /// `prefill_chunk` on this part only. With `out`, the hidden rows and PLE input this part leaves for the next
    /// part are returned there instead of being handed to `next` (the pipelined prefill hands them on itself).
    pub(super) fn prefill_chunk_to(&mut self, toks: &[u32], input: Option<(&[f32], &[f32])>, rows: Option<(&[usize], usize)>,
                        out: Option<&mut HandOut>) -> anyhow::Result<()> {
        // Rows mode is a batched decode step: the first such chunk after a prompt runs the prompt's deferred
        // settle before its own compute (the "first decode step" scheduling point reachable in this file;
        // sequential decode settles at the next prefill entry instead). Pending-gated, so steady-state decode
        // steps pay one prompt[] scan and nothing else.
        if rows.is_some() { self.settle_at_entry(); }
        let chunk = match self.pf.as_ref() { Some(p) => p.chunk, None => anyhow::bail!("prefill pass without a prefill buffer") };
        anyhow::ensure!(toks.len() <= chunk, "prefill pass of {} tokens into a buffer of {chunk}", toks.len());
        let tl0 = std::time::Instant::now();
        self.dflash_commit_ctx()?;
        if let Some((_, first)) = &self.pf_mrope {
            if self.pf_mrope_buf.is_none() { self.pf_mrope_buf = Some(self.gpu.zeros::<i32>(8 * self.pf_rows_max())?); }
            self.gpu.put(first, self.pf_mrope_buf.as_ref().unwrap(), 0)?;
        }
        // Missed experts are read from the mapped weights in the order the staging copies take them.
        let pre = (self.cache.is_some() && !(crate::weights::fits_ram() && crate::weights::preloaded())).then(Prefetch::start);
        let anon = pre.as_ref().map(|_| self.m.w.g.anon_spans()).unwrap_or_default();
        let tl1 = std::time::Instant::now();
        let owned: (Vec<f32>, Vec<f32>);
        let (emb, pe): (&[f32], &[f32]) = match input {
            Some(v) => v,
            None => {
                let hcn = self.m.cfg.hc_n.max(1);
                // Rows dequantized (and un-rotated) on the rayon pool: one thread took ~300 ms a 4096-token chunk on
                // the head part, outside its GPU work, and set the whole pipeline's pace.
                use rayon::prelude::*;
                let (m, ne) = (&self.m, self.m.cfg.n_embd);
                let pe = if self.ple_ring.is_some() { m.ple_batch(&mut self.ple_prev, toks) } else { Vec::new() };
                let mut e = vec![0f32; toks.len() * ne * hcn];
                e.par_chunks_mut(ne * hcn).zip(toks.par_iter()).for_each(|(o, &tk)| {
                    let (first, rest) = o.split_at_mut(ne);
                    m.embed_into(tk, first);
                    for h in rest.chunks_mut(ne) { h.copy_from_slice(first); }
                });
                for r in &mut self.rpc { r.prefill(self.pos, toks, &mut e)?; }
                owned = (e, pe);
                (&owned.0, &owned.1)
            }
        };
        // Pick the fixed prefill PLE input slot before borrowing the GPU handle, and start its side-stream copy now so
        // it can overlap the layers before the first PLE block; the main queue waits just before that block reads it.
        let mut ple_upload = if let Some((slot, evslot)) = self.ple_prepare_prefill() {
            let pending = if pe.is_empty() { false } else { self.ple_prefill_upload(&slot, evslot, pe)? };
            Some((slot, evslot, pending))
        } else { None };
        let c = &self.m.cfg;
        let pf = self.pf.as_ref().unwrap();
        let (g, mut t, n, eps, ne) = (&self.gpu, toks.len(), pf.chunk, c.eps, c.n_embd);
        let arena = engram_arena_init(&self.m, &**g);
        // Persistent pread-ring DmaStage for this chunk's Q4+sidecar staging (allocated once per
        // process/backend). Its `mark`/`join` order the side-stream copies with `pf.staging` reads.
        PF_AHEAD_RANGES.lock().unwrap_or_else(|e| e.into_inner()).take();
        let mut pf_dma_guard = PF_STAGE_DMA.lock().unwrap_or_else(|e| e.into_inner());
        let pf_dma_key = &**g as *const dyn Backend as *const u8 as usize;
        if pf_dma_guard.as_ref().map_or(true, |&(k, _)| k != pf_dma_key) {
            let mut s = DmaStage::new();
            s.note_prefill();
            *pf_dma_guard = Some((pf_dma_key, s));
        }
        let stage = &mut pf_dma_guard.as_mut().unwrap().1;
        if *PF_STAGE_PREFETCH {
            stage.enable_pf_ring(&**g)?;
            *PF_RING.write().unwrap_or_else(|e| e.into_inner()) = Some(stage.pf_ring().unwrap().clone());
        }
        let d = c.hc_n.max(1) * ne;
        let tl2 = std::time::Instant::now();
        let mut pp = Pp::new(&**g)?;
        pf_prof::lead((tl1 - tl0).as_secs_f64(), (tl2 - tl1).as_secs_f64());
        let pos0 = self.pos;
        g.put(emb, &pf.slab, 0)?;
        if ple_upload.is_none() && !pe.is_empty() { g.put(pe, &pf.slab, pf.lay.emb)?; }
        g.put(&[self.kv_row(self.pos) as i32, 0], &self.step_buf, 0)?;
        g.put(&[self.pos as i32 + self.rope_offset, 0], &self.rope_buf, 0)?;
        let mut step = self.step_buf.addr();
        let mut rope = self.rope_buf.addr();
        if rows.is_some() { step = self.bt.as_ref().unwrap().step.addr(); }
        pp.mark(&**g, pf_prof::IN)?;
        let base = pf.slab.addr();
        let at = |o: usize| base + 4 * o as u64;
        let l = &pf.lay;
        let (x, h) = (at(0), at(l.h));
        let ple_emb = ple_upload.as_ref().map_or(at(l.emb), |(slot, ..)| slot.addr());
        // Wave 6: exact modes run the HC/PLE reads in their step form (`gemm: false` —
        // `hc_read`/`ple` then take the same `gemvq`/`gemvn` branches as the decode
        // step tree, per-row identical kernels, only the token batching differs).
        // Non-exact models keep the dense-GEMM chunk path unchanged.
        let ha = HcAt { xn: at(l.xn), xnq: if c.hc_n > 0 { at(l.xnq) } else { 0 }, lo: at(l.lo), hg: at(l.hg), inj: at(l.inj), h,
                        hq: if c.hc_n > 0 { at(l.hq) } else { 0 }, emb: ple_emb, pk: at(l.pk), pq: at(l.pq), pg: at(l.pg),
                        pn: at(l.pn), pv: at(l.pv), gemm: self.m.w.g.klsb().is_none() && !crate::model::canonical_bf16_asked() };
        let (dk, nk, nv) = (c.ssm_d_state, c.ssm_n_group, c.ssm_dt_rank);
        let (dv, channels) = (c.ssm_dv(), c.ssm_d_inner + 2 * nk * dk);
        let (hd, nh, nkv) = (c.head_dim, c.n_head, c.n_head_kv);
        let kv = nkv * hd;
        // QSA gather is selected per eligible prompt position. CUDA exposes an explicit threshold opt-in;
        // other supported backends retain their existing STRATA_QSA_GATHER/default policy.
        let gather = self.gpu.qsa_gather_min().is_some_and(|n| self.pos + t >= n)
            && self.kv_window().0 == 0;  // the gather kernel has no window: a windowed slot takes the mask path
        // The draft head runs as one more layer on the chunk while it is in step with the main model.
        // Skip during M-RoPE image chunks (matching `step_embed`, which does not feed placeholder tokens to MTP).
        let fill = self.mtp_synced() && self.pf_mrope.is_none();
        let is_eagle = self.mtp.as_ref().is_some_and(|mh| mh.eagle.is_some());
        // STRATA_MTP_FILL_STEP=1: fill a hyper-connection head after the chunk, TMAX rows a time (the old way; to compare).
        let hc_step = c.hc_n > 0 && std::env::var("STRATA_MTP_FILL_STEP").is_ok_and(|v| v == "1");
        let mtp = self.mtp.as_ref().filter(|mh| fill && mh.eagle.is_none() && !hc_step);
        // STRATA_NAN_TRACE[=N]: from position N (default 0), one line per layer with the largest magnitude of each intermediate buffer, and the first
        // row of one holding a non-finite value. Each probe waits for the GPU: diagnostic runs only.
        let trace = std::env::var("STRATA_NAN_TRACE").is_ok_and(|v| self.pos >= v.parse::<usize>().unwrap_or(0));
        let mut tr = String::new();
        let probe = |tr: &mut String, what: &str, b: &Buf, o: u64, w: usize, rows: usize| -> anyhow::Result<()> {
            if !trace { return Ok(()); }
            let v: Vec<f32> = g.get(b, ((o - b.addr()) / 4) as usize, rows * w)?;
            let max = v.iter().filter(|a| a.is_finite()).fold(0f32, |m, a| m.max(a.abs()));
            tr.push_str(&format!(" {what} {max:.2e}"));
            if let Some(i) = v.iter().position(|a| !a.is_finite()) { tr.push_str(&format!(" (non-finite row {})", i / w)); }
            Ok(())
        };
        // A dense rotated file (`config::Hadamard::dense`): the matrices that read h read its rotation (`hm`, region
        // hr), except ssm_beta and ssm_alpha; the attention and ssm_out outputs and the SwiGLU output are rotated
        // before their matrices. SAME_X never spans h and hr. Set per block in the loop: the MTP draft block (il =
        // n_layer) is stored plain (`config::Hadamard::from_gguf`).
        let file_dense = self.hada.as_ref().zip(c.hadamard.as_ref()).filter(|(_, r)| r.dense);
        let klsb_grouped = g.supports_klsb() && g.supports_klsb_grouped();
        // Exact KLSB misses can be split to the CPU exact worker (the existing `cpu_frac` adaptive balance, or
        // `moe.cpu_frac`) instead of staging every missed expert's Q4/record/index stream over PCIe. The path
        // stays available by default for sidecar models with the exact grouped GPU path, but its fraction now
        // defaults to 0 (`cpu_frac` in gpu_model.rs: the GPU grouped KLSB kernel is exact, so misses stage on
        // the GPU; a positive `STRATA_KLSB_PREFILL_CPU_FRAC`/`moe.cpu_frac` seed re-enables the split and its
        // adaptive balance); `STRATA_KLSB_PREFILL_CPU=0` disables the path entirely.
        let klsb_prefill_cpu = self.m.w.g.klsb().is_some() && klsb_grouped
            && std::env::var("STRATA_KLSB_PREFILL_CPU").map_or(true, |v| v != "0");
        let cpu_enabled = c.hadamard.is_none() && (rows.is_some() || self.m.w.g.moe.prefill_cpu || klsb_prefill_cpu);
        let fixed_cpu_frac = self.m.w.g.moe.cpu_frac
            .filter(|v| v.is_finite()).map(|v| v.clamp(0.0, 1.0));
        // Early staging is allowed in bounded mode too (Pass 63 banned it as pure fault waste): the window
        // below plus a hard per-layer byte budget cap it, the utilization feedback shrinks the window when
        // predictions miss, and in bounded mode only ranked predictions (hottest cold experts first) may
        // spend the budget. Default OFF; opt in with STRATA_PF_EARLY=1.
        let bounded = crate::memory::bounded_mode(crate::weights::total_mapped_bytes() + crate::klsb::packed_tier_bytes());
        let early_enabled = *PF_EARLY && rows.is_none() && g.beside_overlaps() && g.copy_beside_overlaps();
        let mut early_utilization = 1.0f64;
        let mut ahead = None;
        let mut pending_timing: Option<(Box<dyn crate::backend::DeviceTimer>, std::time::Duration)> = None;
        let model = self.m;
        let plan_early = |cache: &ExpertCache, il: usize, _t: usize, frac: f64, utilization: f64, predicted: bool| {
            // No minimum-chunk gate: a short chunk predicts from the same ranked cold set, the byte budget
            // and the utilization window bound the waste, and both paths stay inside this chunk (the current
            // layer, or the next layer of the same chunk via the ahead path) — nothing specs a future chunk.
            if !early_enabled || il >= c.n_layer {
                return Vec::new();
            }
            // A mixed sidecar layer (or one without the exact grouped kernel) stays on the CPU exact path: never stage it.
            let mut per_expert: u64 = 0;
            if let Some(lx) = cache.layer(il) {
                let any = lx.mats.iter().any(|m| m.klsb_source());
                let all = lx.mats.iter().all(|m| m.klsb_source());
                if any && !(all && klsb_grouped) { return Vec::new(); }
                per_expert = lx.mats.iter().map(|m| m.bytes as u64).sum::<u64>()
                    + source_sides(model, il).1.iter().flatten().map(|&(idx, cap)| (idx + cap) as u64).sum::<u64>();
            }
            // Bounded mode spends its budget only on ranked predictions (hottest cold first); elsewhere the
            // caller's selection stands (all cold at layer start, ranked on the ahead path).
            let mut cold: Vec<_> = if predicted || bounded { cache.cold_experts(il) }
                else { (0..c.n_expert).filter(|&e| cache.slot(il, e) < 0).collect() };
            let window = (stage_groups() * STAGE) as f64 * utilization;
            let gpu_share = cold.len() - (cold.len() as f64 * frac).round() as usize;
            // Hard byte budget (reuses the STAGE window accounting: at most stage_groups() sections exist):
            // never stage more bytes per layer than the smaller of the env budget and the physical staging
            // buffer, priced at this layer's per-expert bytes (matrices + sidecar streams).
            let cap = pf_early_expert_cap(per_expert, pf.staging.len(), *PF_EARLY_BUDGET_BYTES, stage_groups());
            cold.truncate(gpu_share.min(window.round() as usize).min(cap));
            PF_EARLY_STAGED_EXPERTS.fetch_add(cold.len() as u64, Relaxed);
            PF_EARLY_STAGED_BYTES.fetch_add(cold.len() as u64 * per_expert, Relaxed);
            cold.sort_unstable();
            cold
        };
        let stage_early = |cache: &ExpertCache, il, experts: &[usize], stage: &mut DmaStage| -> anyhow::Result<()> {
            let Some(lx) = cache.layer(il) else { return Ok(()); };
            let per_expert = lx.mats.iter().map(|m| m.bytes as u64).sum::<u64>()
                + source_sides(model, il).1.iter().flatten().map(|&(idx, cap)| (idx + cap) as u64).sum::<u64>();
            let cap = pf_early_expert_cap(per_expert, pf.staging.len(), *PF_EARLY_BUDGET_BYTES, stage_groups());
            let experts = &experts[..experts.len().min(cap)];
            if experts.is_empty() { return Ok(()); }
            if let Some(al) = arena.as_ref().and_then(|a| a.layer(il)) {
                let t0 = std::time::Instant::now();
                arena.as_ref().unwrap().fill(al, experts)?;
                PF_PHASE_STAGE_WALL_US.fetch_add(t0.elapsed().as_micros() as u64, Relaxed);
                return Ok(());
            }
            let (_, sides) = source_sides(model, il);
            let (idx_off, rec_off) = stage_side_layout(&lx.mats, sides);
            let section_len = pf.staging.len() / stage_groups();
            let active_on = active_rows_eligible(&**g, model, il, &lx.mats);
            g.copy_beside(&mut || {
                let t0 = std::time::Instant::now();
                stage.mark(&**g)?;
                for (j, grp) in experts.chunks(STAGE).enumerate() {
                    let grp: Vec<(usize, usize)> = grp.iter().enumerate().map(|(i, &e)| (e, i)).collect();
                    if active_on {
                        stage_active_rows_group(&**g, model, il, &lx.mats, &grp, j * section_len, &pf.staging, &idx_off, &rec_off, stage)?;
                    } else {
                        stage_group_upload(&**g, model, il, &lx.mats, &grp, j * section_len, &pf.staging, &idx_off, &rec_off, stage)?;
                    }
                }
                stage.join(&**g)?;
                PF_PHASE_STAGE_WALL_US.fetch_add(t0.elapsed().as_micros() as u64, Relaxed);
                Ok(())
            })
        };
        let exact_chunk = self.exact_chunk_covered();
        // Wave 6 stage-local exactness: on a sidecar model whose arch is not
        // `exact_chunk`-covered (e.g. qwen4exp: Delta mixers + hyper-connections +
        // PLE), each stage below still converts independently to its step-kernel
        // form where that form is per-row token-independent (grouped GEMV, decode
        // attention, separate swiglu, step-form HC/PLE reads via `ha.gemm == false`
        // above). `stage_exact` selects those per-stage conversions inside the
        // chunked body; `exact_chunk` admits covered archs (including the qwen4exp
        // combo) to it by default, with `exact_gate` guarding every lossy fallback.
        let stage_exact = exact_chunk || self.m.w.g.klsb().is_some();
        let hc_defer = c.hc_n > 0 && rows.is_none() && self.dflash.is_none() && self.mtp.as_ref().is_none_or(|h| h.eagle.is_none());
        let mut hc_pend: Option<(u64, usize)> = None;
        let exact_admit = exact_chunk && rows.is_none();
        let exact_gate = |what: &str| -> anyhow::Result<()> {
            anyhow::ensure!(!exact_admit, "exact chunked prefill reached non-exact {what}");
            Ok(())
        };
        for (il, ly) in self.layers.iter().enumerate().map(|(i, ly)| (self.first + i, ly)).chain(mtp.map(|mh| (c.n_layer, &mh.layer))) {
            anyhow::ensure!(!exact_admit || stage_exact, "exact chunked prefill requires stage-exact conversions");
            let dense = file_dense.filter(|_| il < c.n_layer);
            let hm = if dense.is_some() { at(l.hr) } else { h };
            let rot = |src: u64, n: usize, perm: u64, t: usize| -> anyhow::Result<u64> {
                let Some((s, r)) = dense else { return Ok(src) };
                g.hadamard(src, 0, s[if n == ne { 0 } else { 2 }].addr(), perm, at(l.hr), n, r.block, t)?;
                Ok(at(l.hr))
            };
            let sx = if dense.is_some() { 0 } else { SAME_X };
            let cpu_frac = if cpu_enabled { fixed_cpu_frac.unwrap_or(self.cpu_frac) } else { 0.0 };
            let (klsb_layer, klsb_gpu) = self.cache.as_ref().and_then(|c| c.layer(il)).map_or((false, false), |lx| {
                let any = lx.mats.iter().any(|m| m.klsb_source());
                let all = lx.mats.iter().all(|m| m.klsb_source());
                (any, any && all && klsb_grouped)
            });
            let klsb_fallback = klsb_layer && !klsb_gpu;
            let early = if klsb_fallback {
                ahead.take();
                Vec::new()
            } else if let Some(experts) = ahead.take() {
                experts
            } else if let Some(cache) = self.cache.as_ref().filter(|_| matches!(ly.ffn, Ffn::Moe { .. })) {
                let early_frac = cpu_frac;
                let experts = plan_early(cache, il, t, early_frac, early_utilization, false);
                stage_early(cache, il, &experts, stage)?;
                experts
            } else {
                Vec::new()
            };
            if il < c.n_layer {
                if let (Some(pff), Some(eg)) = (&pf.feat, self.mtp.as_ref().and_then(|mh| mh.eagle.as_ref()).filter(|_| fill)) {
                    if let Some(idx) = eg.cfg.extract_layers.iter().position(|&el| el == il) {
                        for r in 0..t {
                            g.dtod(&pf.slab, 4 * r * ne, pff, 4 * (r * 3 + idx) * ne, 4 * ne)?;
                        }
                    }
                }
            }
            if let Some(mh) = mtp.filter(|_| il == c.n_layer && c.hc_n > 0) {
                // Hyper-connections: every stream of the stack before each token is projected on its own from
                // [enorm(embed), hnorm(stream)] (`mtp_forward`), in place: output row r is token skip + r, whose
                // stack is row skip + r - 1 (row 0 of `x` before the chunk when skip = 0).
                let skip = (self.pos == 0) as usize;
                let tm = t - skip;
                if tm == 0 {
                    g.dtod(&pf.slab, 0, &self.x, 0, 4 * d)?;
                    t = 0;
                    break;
                }
                let emb: Vec<f32> = toks[skip..].iter().flat_map(|&tk| self.m.embed(tk)).collect();
                g.put(&emb, &pf.slab, l.emb)?;
                g.rms_norm(at(l.emb), ne, mh.enorm.ptr, at(l.a), 2 * ne, ne, tm, eps)?;
                for s in 0..c.hc_n {
                    let so = 4 * (s * ne) as u64;
                    let eo = at(l.a + ne);
                    if skip == 0 {
                        g.rms_norm(self.x.addr() + so, d, mh.hnorm.ptr + so, eo, 2 * ne, ne, 1, eps)?;
                        if t > 1 {
                            g.rms_norm(x + so, d, mh.hnorm.ptr + so, eo + 4 * (2 * ne) as u64, 2 * ne, ne, t - 1, eps)?;
                        }
                    } else {
                        g.rms_norm(x + so, d, mh.hnorm.ptr + so, eo, 2 * ne, ne, tm, eps)?;
                    }
                    // The last stack goes to row 0 of `x` (the next chunk's first entry, and the logits) before it is
                    // overwritten.
                    g.dtod(&pf.slab, 4 * ((t - 1) * d + s * ne), &self.x, 4 * s * ne, 4 * ne)?;
                    if stage_exact {
                        gemv_grouped_exact(&**g, mh.eh_proj.as_ref().unwrap(), at(l.a), 2 * ne, x + so, d, tm)?;
                    } else {
                        exact_gate("mtp hc eh_proj gemm_dense")?;
                        g.gemm_dense(mh.eh_proj.as_ref().unwrap(), tm, at(l.a), 2 * ne, x + so, d, 0)?;
                    }
                }
                t = tm;
                g.put(&[mh.pos as i32, 0], &self.step_buf, 2)?;
                g.put(&[mh.pos as i32 + self.rope_offset, 0], &self.rope_buf, 2)?;
                step += 8;
                rope += 8;
            } else if let Some(mh) = mtp.filter(|_| il == c.n_layer) {
                // Its entry for token i pairs the token with the hidden state before it (`mtp_run`): h gets the last
                // hidden state of the previous chunk, then rows 0..t - 1; the first token of the sequence has none.
                let skip = (self.pos == 0) as usize;
                let tm = t - skip;
                if tm == 0 {
                    g.dtod(&pf.slab, 0, &self.x, 0, 4 * d)?;
                    t = 0;
                    break;
                }
                if skip == 0 { g.dtod(&self.x, 0, &pf.slab, 4 * l.h, 4 * ne)?; }
                if t > 1 { g.dtod(&pf.slab, 0, &pf.slab, 4 * (l.h + (1 - skip) * ne), 4 * (t - 1) * ne)?; }
                g.dtod(&pf.slab, 4 * (t - 1) * ne, &self.x, 0, 4 * ne)?;
                let emb: Vec<f32> = toks[skip..].iter().flat_map(|&tk| self.m.embed(tk)).collect();
                g.put(&emb, &pf.slab, 0)?;
                t = tm;
                g.rms_norm(x, ne, mh.enorm.ptr, at(l.a), 2 * ne, ne, t, eps)?;
                g.rms_norm(h, ne, mh.hnorm.ptr, at(l.a + ne), 2 * ne, ne, t, eps)?;
                if stage_exact {
                    gemv_grouped_exact(&**g, mh.eh_proj.as_ref().unwrap(), at(l.a), 2 * ne, x, ne, t)?;
                } else {
                    exact_gate("mtp eh_proj gemm_dense")?;
                    g.gemm_dense(mh.eh_proj.as_ref().unwrap(), t, at(l.a), 2 * ne, x, ne, 0)?;
                }
                g.put(&[mh.pos as i32, 0], &self.step_buf, 2)?;
                g.put(&[mh.pos as i32 + self.rope_offset, 0], &self.rope_buf, 2)?;
                step += 8;
                rope += 8;
            }
            // Hyper-connections / mHC: mixer and FFN outputs go to "mix" and "mo", then into the streams.
            // A batched step (`rows`) may take the decode GEMM; one request keeps the prefill GEMM's bits.
            let bf = if rows.is_some() { BATCHED } else { 0 };
            let (mx, mact) = if c.hc_n > 0 || ly.mhc.is_some() { (at(l.mix), 0) } else { (x, 2) };
            let mut hc_pre: Option<(u64, bool)> = None;
            if let Some((pend, pnt)) = hc_pend.take() {
                if ly.ple.is_some() || ly.hc.is_none() || ly.mhc.is_some() {
                    g.hc_write(x, pend, at(l.inj), ne, c.hc_n, pnt, true)?;
                } else {
                    hc_pre = Some((pend, true));
                }
            }
            if let Some(pl) = &ly.ple {
                if let Some((_, evslot, pending)) = &mut ple_upload {
                    if *pending { self.ple_wait_prefill(*evslot)?; *pending = false; }
                }
                self.ple(pl, x, step, t, &ha)?;
            }
            if let Some((mk, mhc_a, _)) = &ly.mhc {
                let s = c.mhc_streams;
                let md = s * ne;
                let ones = self.mhc_ones.as_ref().unwrap().addr();
                if mk & 1 != 0 {
                    g.hc_write(at(l.hg), x, 0, ne, 0x100 | 0x400 | s, t, false)?;
                }
                g.rms_norm(at(l.hg), md, ones, at(l.xn), md, md, t, 1e-6)?;
                if stage_exact && rows.is_none() {
                    // Wave 6: step runs this projection as a GEMV (`mv`); grouped GEMV is
                    // the same per-row dot over the chunk.
                    gemv_grouped_exact(&**g, &mhc_a.weight, at(l.xn), md, mhc_a.buf.addr() + 128, mhc_a.out_dim, t)?;
                } else if mhc_a.weight.cols % 64 == 0 {
                    exact_gate("mhc_a gemm_dense")?;
                    g.gemm_dense(&mhc_a.weight, t, at(l.xn), md, mhc_a.buf.addr() + 128, mhc_a.out_dim, 0)?;
                } else {
                    self.mv(&mhc_a.weight, at(l.xn), md, mhc_a.buf.addr() + 128, mhc_a.out_dim, t)?;
                }
                g.hc_mix(at(l.hg), mhc_a.buf.addr(), h, ne, 0x100 | s | (mhc_a.out_dim << 16), t)?;
                g.rms_norm(h, ne, ly.attn_norm.as_ref().unwrap().ptr, h, ne, ne, t, eps)?;
            } else {
                match (&ly.attn_norm, &ly.hc) {
                    (Some(an), _) => g.rms_norm(x, ne, an.ptr, h, ne, ne, t, eps)?,
                    (None, Some(hr)) => self.hc_read(&hr[0], x, t, &ha, hc_pre)?,
                    _ => unreachable!(),
                }
            }
            if dense.is_some() { rot(h, ne, 0, t)?; }
            pp.mark(&**g, pf_prof::PRE)?;
            match &ly.mixer {
                Mixer::Delta { qkv, gate, beta, alpha, dt_bias, a, conv_w, norm, out, conv, s, .. } => {
                    let (eb, eg) = (at(l.e), at(l.e + n * nv));
                    // Rows mode: this layer's part of `Batch::kvt` holds each row's conv and scan state (`batch_rows`).
                    // Rows of one slot scan in order, so a launch takes a run of rows with distinct slots.
                    let tab = |r0: usize| self.bt.as_ref().map_or(0, |bt| bt.kvt.addr() + (8 * ((il - self.first) * bt.rows + r0) * 2) as u64);
                    let runs = |sl: &[usize]| {
                        let mut v = vec![];
                        let mut r0 = 0;
                        for r in 1..=sl.len() {
                            if r == sl.len() || sl[r0..r].contains(&sl[r]) { v.push((r0, r)); r0 = r; }
                        }
                        v
                    };
                    // Wave 6: stage-exact models run the step GEMV accumulation (grouped
                    // launch, per-row dot unchanged — see `gemv_grouped_exact`).
                    if stage_exact && rows.is_none() {
                        gemv_grouped_exact(&**g, qkv, hm, ne, at(l.a), channels, t)?;
                    } else {
                        exact_gate("delta qkv gemm_dense")?;
                        g.gemm_dense(qkv, t, hm, ne, at(l.a), channels, bf)?;
                    }
                    // The qkv GEMM above already quantized `h`; when it did not (IQ2_XS, or a shape the int8 GEMM
                    // skips), prepare it now so beta, alpha and the gate can all reuse one copy.
                    // Exact KLSB/float GEMMs never read the int8 activation buffer (`Backend::prequant_gemm_x` is a
                    // documented no-op there), so this only prepares the int8 DeltaNet gate on quantized files.
                    if dense.is_none() { g.prequant_gemm_x(gate, t, h, ne)?; }
                    match rows {
                        // A row a slot: each its own conv state, in row order.
                        Some((sl, _)) => for (r0, r1) in runs(sl) {
                            let (st, o) = (sl[r0..r1].iter().map(|&s| conv[s].addr()).collect::<Vec<_>>(), (4 * r0 * channels) as u64);
                            g.conv_silu_rows(at(l.a) + o, tab(r0), &st, conv_w.ptr, at(l.c) + o, channels, c.ssm_conv, eps)?;
                        },
                        // Wave 8: a one-token chunk takes the step's conv_silu (which fuses the
                        // 128-wide L2 norms when nn > 0) — the step never runs conv_seq at
                        // nt == 1, and the fused norm's block_sum grouping is not the
                        // l2_norm kernel's, so route to the literal step call (nn == 0 keeps
                        // the separate l2_norm below, as the step does).
                        None if stage_exact && t == 1 => {
                            let nn = if dk == 128 { 2 * nk } else { 0 };
                            g.conv_silu(at(l.a), conv[self.cur].addr(), conv_w.ptr, at(l.c), channels, c.ssm_conv, nn, eps)?;
                        },
                        None => g.conv_seq(at(l.a), conv[self.cur].addr(), conv_w.ptr, at(l.c), channels, c.ssm_conv, t, 0, 0)?,
                    }
                    // The beta and alpha GEMMs (16 blocks each) run beside the norm: batch launches alternate streams.
                    // Wave 6: stage-exact models run the step GEMV dots (separate grouped
                    // launches in place of the step's `gemvq2` pair — each output element is
                    // its own row dot, identical either way); `sx` is moot for GEMV.
                    if stage_exact && rows.is_none() {
                        g.batch(&mut || {
                            gemv_grouped_exact(&**g, beta, h, ne, eb, nv, t)?;
                            // Fused into conv_silu above when nn > 0 (one-token chunk, dk == 128).
                            if !(t == 1 && dk == 128 && nk > 0) { g.l2_norm(at(l.c), dk, 2 * nk, channels, t * 2 * nk, eps)?; }
                            gemv_grouped_exact(&**g, alpha, h, ne, eg, nv, t)
                        })?;
                    } else {
                        exact_gate("delta beta/alpha gemm_dense")?;
                        g.batch(&mut || {
                            g.gemm_dense(beta, t, h, ne, eb, nv, sx | bf)?;
                            g.l2_norm(at(l.c), dk, 2 * nk, channels, t * 2 * nk, eps)?;
                            g.gemm_dense(alpha, t, h, ne, eg, nv, SAME_X | bf)
                        })?;
                    }
                    g.ssm_gates(eb, eg, dt_bias.ptr, a.ptr, t * nv, nv)?;
                    probe(&mut tr, "qkv", &pf.slab, at(l.a), channels, t)?;
                    probe(&mut tr, "conv", &pf.slab, at(l.c), channels, t)?;
                    probe(&mut tr, "beta", &pf.slab, eb, nv, t)?;
                    probe(&mut tr, "alpha", &pf.slab, eg, nv, t)?;
                    let scan = || -> anyhow::Result<()> {
                        let scale = 1.0 / (dk as f32).sqrt();
                        match rows {
                            Some((sl, _)) => for (r0, r1) in runs(sl) {
                                let st: Vec<u64> = sl[r0..r1].iter().map(|&q| s[q].addr()).collect();
                                g.deltanet_rows(at(l.c) + (4 * r0 * channels) as u64, tab(r0), &st, eb + (4 * r0 * nv) as u64, eg + (4 * r0 * nv) as u64,
                                                at(l.d) + (4 * r0 * c.ssm_d_inner) as u64, nk, nv, c.k_interleave, dk, dv, scale, channels)?;
                            },
                            None => g.deltanet(at(l.c), s[self.cur].addr(), eb, eg, 0, 0, at(l.d), nk, nv, c.k_interleave, dk, dv, scale, t, channels, 0, 0)?,
                        }
                        Ok(())
                    };
                    // The z GEMM runs beside the scan, on the SMs its last wave of blocks leaves idle. Runs of rows of
                    // one slot read each other's state, so those go in order, outside a batch.
                    if rows.is_some_and(|(sl, _)| runs(sl).len() > 1) {
                        exact_gate("delta z rows gemm_dense")?;
                        scan()?;
                        g.gemm_dense(gate, t, hm, ne, at(l.b), c.ssm_d_inner, sx | bf)?;
                    } else if stage_exact && rows.is_none() {
                        // Wave 6: step-GEMV form for the z projection (see beta/alpha).
                        g.batch(&mut || { scan()?; gemv_grouped_exact(&**g, gate, hm, ne, at(l.b), c.ssm_d_inner, t) })?;
                    } else {
                        exact_gate("delta z gemm_dense")?;
                        g.batch(&mut || { scan()?; g.gemm_dense(gate, t, hm, ne, at(l.b), c.ssm_d_inner, sx | bf) })?;
                    }
                    probe(&mut tr, "deltanet", &pf.slab, at(l.d), c.ssm_d_inner, t)?;
                    probe(&mut tr, "state", &s[self.cur], s[self.cur].addr(), s[self.cur].len() / 4, 1)?;
                    probe(&mut tr, "z", &pf.slab, at(l.b), c.ssm_d_inner, t)?;
                    if ly.hc.is_some() { g.norm_gate_sig(at(l.d), norm.ptr, at(l.b), dv, t * nv, eps, 0)?; } else { g.norm_gate(at(l.d), norm.ptr, at(l.b), dv, t * nv, eps)?; }
                    let perm = self.bufs.get("hperm").map_or(0, |b| b.addr());
                    // Wave 6: on a hyper-connection layer the output stores into `mix`
                    // (act 0), so the step-GEMV form applies verbatim. Wave 8: plain
                    // layers (`mact == 2`) take the same separate store + add the covered
                    // attention o-proj uses (grouped GEMV into `ye`, then `add`) in place
                    // of the fused-act GEMM, whose tiling is not the step GEMV's.
                    if stage_exact && rows.is_none() && mact == 0 {
                        let osrc = rot(at(l.d), c.ssm_d_inner, perm, t)?;
                        gemv_grouped_exact(&**g, out, osrc, c.ssm_d_inner, mx, ne, t)?;
                    } else if stage_exact && rows.is_none() {
                        let osrc = rot(at(l.d), c.ssm_d_inner, perm, t)?;
                        gemv_grouped_exact(&**g, out, osrc, c.ssm_d_inner, at(l.ye), ne, t)?;
                        g.add(x, at(l.ye), t * ne)?;
                    } else {
                        exact_gate("delta out gemm_dense")?;
                        g.gemm_dense(out, t, rot(at(l.d), c.ssm_d_inner, perm, t)?, c.ssm_d_inner, mx, ne, mact | bf)?;
                    }
                    pp.mark(&**g, pf_prof::DELTA)?;
                }
                Mixer::Attn { q, k, v, gate: Some(gate), o, kc, vc, .. } if c.arch == "minicpm5_moe" => {
                    exact_gate("minicpm5_moe attn gemm_dense")?;
                    anyhow::ensure!(rows.is_none(), "MiniCPM5 prefill currently supports one sequence");
                    let (kk, vv) = (at(l.c), at(l.c + 2 * n * kv));
                    g.gemm_dense(q, t, hm, ne, at(l.b), nh * hd, 0)?;
                    g.gemm_dense(k, t, hm, ne, kk, kv, SAME_X)?;
                    g.gemm_dense(v, t, hm, ne, vv, kv, SAME_X)?;
                    g.gemm_dense(gate, t, hm, ne, at(l.a), nh * hd, SAME_X)?;
                    if c.rope_layer.get(il).copied().unwrap_or(true) {
                        self.rope_chunk(at(l.b), hd, t, nh, rope)?;
                        self.rope_chunk(kk, hd, t, nkv, rope)?;
                    }
                    g.kv_store(kk, vv, kc[self.cur].addr(), vc[self.cur].addr(), kv, t, step, hd)?;
                    g.attn_prefill_m_at(at(l.b), kc[self.cur].addr(), vc[self.cur].addr(), 0, at(l.d), step, t, nh, nkv, hd,
                        1.0 / (hd as f32).sqrt(), 0, 0, 0, 0, self.pos)?;
                    g.sigmoid_mul(at(l.d), at(l.a), t * nh * hd)?;
                    g.gemm_dense(o, t, at(l.d), nh * hd, mx, ne, mact)?;
                }
                Mixer::Attn { q, k, v, qn, kn, o, sink, .. } if let Some((_, splits)) = rows => {
                    exact_gate("rows attn gemm_dense")?;
                    let (qn, kn) = (qn.as_ref().context("missing Q normalization")?, kn.as_ref().context("missing K normalization")?);
                    // As `batch_rows` on a dense model: each row reads and extends its own slot's KV.
                    let (kraw, kk, vv) = (at(l.c), at(l.c + n * kv), at(l.c + 2 * n * kv));
                    let qs = if c.q_gate { 2 * hd } else { hd };
                    let bt = self.bt.as_ref().unwrap();
                    let kvt = bt.kvt.addr() + (8 * (il - self.first) * 2 * bt.rows) as u64;
                    g.gemm_dense(q, t, hm, ne, at(l.a), nh * qs, BATCHED)?;
                    g.gemm_dense(k, t, hm, ne, kraw, kv, SAME_X | BATCHED)?;
                    g.gemm_dense(v, t, hm, ne, vv, kv, SAME_X | BATCHED)?;
                    let win = c.swa.get(il).copied().unwrap_or(false).then_some(c.n_swa).unwrap_or(0);
                    g.rms_norm_rope_qk_rows(at(l.a), qs, qn.ptr, at(l.b), nh, kraw, kn.ptr, kk, nkv, hd, eps, c.n_rot, step, c.rope_base, vv, kvt, t)?;
                    g.attn_rows(at(l.b), if c.q_gate { at(l.a) } else { 0 }, at(l.d), bt.attp.addr(), step, nh, nkv, hd, 1.0 / (hd as f32).sqrt(), t,
                                sink.as_ref().map_or(0, |s| s.ptr), win, kvt, splits)?;
                    g.gemm_dense(o, t, rot(at(l.d), nh * hd, 0, t)?, nh * hd, mx, ne, mact | BATCHED)?;
                }
                Mixer::Attn { q, k, v, qn, kn, o, kc, vc, qsa, sink, .. } => {
                    let (qn, kn) = (qn.as_ref().context("missing Q normalization")?, kn.as_ref().context("missing K normalization")?);
                    // A sliding K/V window (`kv_reserve`): `step` holds rows. None opens with an MTP head, so the draft layer has none.
                    let (kw, kd) = if il < c.n_layer { self.kv_window() } else { (0, 0) };
                    let win = super::win_min(c.swa.get(il).copied().unwrap_or(false).then_some(c.n_swa).unwrap_or(0), kw);
                    let (kraw, kk, vv) = (at(l.c), at(l.c + n * kv), at(l.c + 2 * n * kv));
                    let qs = if c.q_gate { 2 * hd } else { hd };
                    let use_rope = c.rope_layer.get(il).copied().unwrap_or(true);
                    // Exact sidecar mode: projections bit-match the decode-step GEMV
                    // accumulation (gemm_dense over t rows diverges in last bits; Pass 55).
                    // Grouped: one launch per projection, each row's dot unchanged (see gemv_grouped_exact).
                    // Wave 6: `stage_exact` admits the same conversions on non-covered
                    // sidecar archs (this branch is the rows-free path by construction).
                    let exact_proj = stage_exact;
                    if exact_proj {
                        gemv_grouped_exact(&**g, q, hm, ne, at(l.a), nh * qs, t)?;
                        gemv_grouped_exact(&**g, k, hm, ne, kraw, kv, t)?;
                        gemv_grouped_exact(&**g, v, hm, ne, vv, kv, t)?;
                    } else {
                        exact_gate("attn q gemm_dense")?;
                        g.gemm_dense(q, t, hm, ne, at(l.a), nh * qs, 0)?;
                    }
                    // Wave 8: stage-exact models take the step's fused norm+rope+KV-store
                    // launch under the step's own condition (gpu_model.rs `layer` attn
                    // branch: use_rope, no rope offset, no window, no M-RoPE) instead of
                    // separate rms_norm + rope_neox + kv_store: the fused kernel turns by
                    // (float)sincos(pos * rope_f) (kernels.cu rms_norm_rope/rope_cs) where
                    // rope_neox computes (float)sin/(float)cos of pos * pow(...) — not
                    // provably the same bits, so route to the literal step call. Its step
                    // table reads step[0] + tok (one row suffices); kw == 0 makes the KV
                    // row the rope position, as the step's condition requires.
                    if exact_proj && use_rope && self.rope_offset == 0 && kw == 0 && self.pf_mrope.is_none() {
                        g.rms_norm_rope_qk(at(l.a), qs, qn.ptr, at(l.b), t * nh, nh, kraw, kn.ptr, kk, t * nkv, nkv,
                            hd, eps, c.n_rot, step, c.rope_base, vv, kc[self.cur].addr(), vc[self.cur].addr())?;
                    } else {
                        g.rms_norm(at(l.a), qs, qn.ptr, at(l.b), hd, hd, t * nh, eps)?;
                        if use_rope { self.rope_chunk(at(l.b), hd, t, nh, rope)?; }
                        if !exact_proj {
                            exact_gate("attn k/v gemm_dense")?;
                            g.gemm_dense(k, t, hm, ne, kraw, kv, SAME_X)?;
                            g.gemm_dense(v, t, hm, ne, vv, kv, SAME_X)?;
                        }
                        g.rms_norm(kraw, hd, kn.ptr, kk, hd, hd, t * nkv, eps)?;
                        if use_rope { self.rope_chunk(kk, hd, t, nkv, rope)?; }
                        g.kv_store(kk, vv, kc[self.cur].addr(), vc[self.cur].addr(), kv, t, step, hd)?;
                    }
                    pp.mark(&**g, pf_prof::ATTN_PROJ)?;
                    // The draft head's prompt rows only fill its KV: nothing reads its attention, FFN or output
                    // rows (row 0 of `x` took the last hidden state above). STRATA_MTP_FILL_FULL=1 runs them (A/B).
                    if il == c.n_layer && qsa.is_none() && !*MTP_FILL_FULL { g.kick()?; continue; }
                    // QSA: region c (free after kv_store) holds the raw indexer keys, raw queries and normed queries.
                    // Under `gather` the QSA rows are prefill's own cell lists instead of a block mask (same binary,
                    // the mask path as the default A/B side).
                    // A layer the gather kernel has no variant for, or with a sink or window, keeps the mask
                    // (stage-exact models always take the sel rows instead, wave 8).
                    let gather = gather && sink.is_none() && win == 0 && crate::cuda::attn_prefill_gather_fits(nh, nkv, hd);
                    let (qm, mw, qsel) = match (qsa, &self.qsa) {
                        (Some(a), Some(b)) => {
                            let (ik, iq, iqn) = (at(l.c), at(l.c + n * super::QSA_D), at(l.c + n * (1 + super::QSA_H) * super::QSA_D));
                            let (dq, nq) = (super::QSA_D, super::QSA_H * super::QSA_D);
                            // Wave 6: step-form indexer projections on stage-exact models
                            // (step uses the paired GEMV; separate grouped launches are the
                            // same per-element row dots).
                            if stage_exact {
                                gemv_grouped_exact(&**g, &a.kp, h, ne, ik, dq, t)?;
                                gemv_grouped_exact(&**g, &a.qp, h, ne, iq, nq, t)?;
                            } else {
                                exact_gate("qsa indexer gemm_dense")?;
                                g.gemm_dense(&a.kp, t, h, ne, ik, dq, 0)?;
                                g.gemm_dense(&a.qp, t, h, ne, iq, nq, SAME_X)?;
                            }
                            // A sliding K/V window (`kv_reserve`): `step` holds rows, so the pool's RoPE turns by row + `kd`.
                            g.qsa_pool(ik, b.ring[self.cur].addr() + a.ring, a.pool[self.cur].addr(), a.kn.ptr, step, t, c.n_rot, c.rope_base, eps, kd)?;
                            // Rows with at most `top` complete blocks attend densely: no mask while all of them do.
                            // Wave 8: stage-exact models mirror the step here — it always runs the
                            // select (below the threshold the kernel writes identity sel rows,
                            // kernels.cu qsa_select) and hands the grouped decode attention the
                            // sel rows at every position, so chunked does the same instead of
                            // splitting dense/select at the threshold. Correct at all pos: short
                            // prompts take the identity rows, long ones the selected blocks.
                            if stage_exact || self.pos + t >= super::QSA_POOL * (b.top + 1) {
                                g.rms_norm(iq, dq, a.qn.ptr, iqn, dq, dq, t * super::QSA_H, eps)?;
                                self.rope_chunk(iqn, dq, t, super::QSA_H, rope)?;
                                pp.mark(&**g, pf_prof::QSA_IDX)?;
                                for r0 in (0..t).step_by(super::QSA_ROWS) {
                                    let rows = super::QSA_ROWS.min(t - r0);
                                    if gather || stage_exact {
                                        g.qsa_select(iqn + (4 * r0 * nq) as u64, a.pool[self.cur].addr(), b.score.addr(), b.sel.addr() + (4 * r0 * b.sst) as u64,
                                                     0, step, r0, rows, b.nbs, b.top, b.sst, 0, kw, false)?;
                                    } else {
                                        g.qsa_select(iqn + (4 * r0 * nq) as u64, a.pool[self.cur].addr(), b.score.addr(), 0, b.mask.addr() + (4 * r0 * b.mw) as u64,
                                                     step, r0, rows, b.nbs, b.top, 0, b.mw, kw, false)?;
                                    }
                                }
                                pp.mark(&**g, pf_prof::QSA_SEL)?;
                                if gather || stage_exact { (0, 0, (b.sel.addr(), b.sst)) } else { (b.mask.addr(), b.mw, (0, 0)) }
                            } else { pp.mark(&**g, pf_prof::QSA_IDX)?; (0, 0, (0, 0)) }
                        }
                        _ => (0, 0, (0, 0)),
                    };
                    let sink_addr = sink.as_ref().map_or(0, |s| s.ptr);
                    let (kca, vca) = match &self.kv_stage {
                        Some((sk, sv)) if crate::host_attn::on_host(il) => {
                            let bytes = (g.kv_words((self.pos + t) * kv, hd) * 2).min(sk.len());
                            g.dtod(&kc[self.cur], 0, sk, 0, bytes)?;
                            g.dtod(&vc[self.cur], 0, sv, 0, bytes)?;
                            (sk.addr(), sv.addr())
                        }
                        _ => (kc[self.cur].addr(), vc[self.cur].addr()),
                    };
                    // Exact sidecar mode: chunked prefill must match the decode-step attention
                    // tree bit-for-bit; attn_prefill_m_at's online-softmax accumulation does
                    // not (Pass 54/55 regression). Dense case only (no QSA mask/gather).
                    // Wave 6: `stage_exact` widens this to the dense attention of non-covered
                    // sidecar archs. Wave 8: QSA rows take the same grouped decode attention
                    // with their sel rows plumbed (`attn_grouped_exact`), as the step does —
                    // no mask/gather prefill kernels on stage-exact models at any position.
                    let exact_attn = stage_exact && qm == 0;
                    if qsel.0 != 0 && !stage_exact {
                        exact_gate("attn_prefill_gather")?;
                        // `gather` held for this layer; a batch step keeps the mask path (its KV lives in the per-row
                        // table, not this slot's cache, and rows never take the gather gate).
                        g.attn_prefill_gather(at(l.b), kca, vca, if c.q_gate { at(l.a) } else { 0 }, at(l.d), step, t, nh, nkv, hd,
                                              1.0 / (hd as f32).sqrt(), qsel.0, qsel.1)?;
                    } else if rows.is_none() && exact_attn {
                        attn_grouped_exact(&**g, &self.step_buf, at(l.b), kca, vca, if c.q_gate { at(l.a) } else { 0 }, nh * qs, at(l.d), at(l.attp),
                            self.pos, self.kv_row(self.pos), t, nh, nkv, hd, 1.0 / (hd as f32).sqrt(), sink_addr, win, qsel.0, qsel.1)?;
                    } else if rows.is_none() {
                        exact_gate("attn_prefill_m_at")?;
                        g.attn_prefill_m_at(at(l.b), kca, vca, if c.q_gate { at(l.a) } else { 0 }, at(l.d), step, t, nh, nkv, hd, 1.0 / (hd as f32).sqrt(), qm, mw, sink_addr, win, self.pos)?;
                    } else {
                        exact_gate("attn_prefill_m")?;
                        g.attn_prefill_m(at(l.b), kca, vca, if c.q_gate { at(l.a) } else { 0 }, at(l.d), step, t, nh, nkv, hd, 1.0 / (hd as f32).sqrt(), qm, mw, sink_addr, win)?;
                    }
                    probe(&mut tr, "q", &pf.slab, at(l.a), nh * qs, t)?;
                    probe(&mut tr, "k", &pf.slab, kk, kv, t)?;
                    probe(&mut tr, "v", &pf.slab, vv, kv, t)?;
                    probe(&mut tr, "attn", &pf.slab, at(l.d), nh * hd, t)?;
                    if stage_exact && mact == 0 {
                        // Wave 6: HC/mHC layers store the output into `mix` (the `hc_write`
                        // below mixes it into the streams): same step-GEMV store form.
                        let osrc = rot(at(l.d), nh * hd, 0, t)?;
                        gemv_grouped_exact(&**g, o, osrc, nh * hd, mx, ne, t)?;
                    } else if stage_exact {
                        // Step tree: per-row GEMV into `ye`, then a separate residual add
                        // (gemm_dense's t-row tiling + fused add diverge in the last bits).
                        // Wave 8: stage-exact plain layers take this too, not only covered ones.
                        let osrc = rot(at(l.d), nh * hd, 0, t)?;
                        gemv_grouped_exact(&**g, o, osrc, nh * hd, at(l.ye), ne, t)?;
                        g.add(x, at(l.ye), t * ne)?;
                    } else {
                        exact_gate("attn o gemm_dense")?;
                        g.gemm_dense(o, t, rot(at(l.d), nh * hd, 0, t)?, nh * hd, mx, ne, mact)?;
                    }
                    pp.mark(&**g, pf_prof::ATTN)?;
                }
            }
            probe(&mut tr, "| mixer", &pf.slab, x, d, t)?;
            if let Some((_, mhc_a, mhc_f)) = &ly.mhc {
                let s = c.mhc_streams;
                let md = s * ne;
                let ones = self.mhc_ones.as_ref().unwrap().addr();
                g.hc_write(at(l.hg), mx, mhc_a.buf.addr(), ne, 0x100 | s | (mhc_a.out_dim << 16), t, false)?;
                g.rms_norm(at(l.hg), md, ones, at(l.xn), md, md, t, 1e-6)?;
                if stage_exact && rows.is_none() {
                    gemv_grouped_exact(&**g, &mhc_f.weight, at(l.xn), md, mhc_f.buf.addr() + 128, mhc_f.out_dim, t)?;
                } else if mhc_f.weight.cols % 64 == 0 {
                    exact_gate("mhc_f gemm_dense")?;
                    g.gemm_dense(&mhc_f.weight, t, at(l.xn), md, mhc_f.buf.addr() + 128, mhc_f.out_dim, 0)?;
                } else {
                    self.mv(&mhc_f.weight, at(l.xn), md, mhc_f.buf.addr() + 128, mhc_f.out_dim, t)?;
                }
                g.hc_mix(at(l.hg), mhc_f.buf.addr(), h, ne, 0x100 | s | (mhc_f.out_dim << 16), t)?;
                g.rms_norm(h, ne, ly.post_norm.as_ref().unwrap().ptr, h, ne, ne, t, eps)?;
            } else {
                match (&ly.post_norm, &ly.hc) {
                    (Some(pn), _) => g.rms_norm(x, ne, pn.ptr, h, ne, ne, t, eps)?,
                    (None, Some(hr)) => self.hc_read(&hr[1], x, t, &ha, Some((mx, false)))?,
                    _ => unreachable!(),
                }
            }
            if dense.is_some() { rot(h, ne, 0, t)?; }
            pp.mark(&**g, pf_prof::POST)?;
            match &ly.ffn {
                Ffn::Dense { gate, up, down } => {
                    if (exact_chunk || (stage_exact && ly.hc.is_none())) && ly.mhc.is_none() {
                        // Step tree: grouped GEMV gate/up into slab buffers, swiglu, grouped GEMV down, separate add.
                        // Wave 8: stage-exact plain dense layers take this too, not only covered ones.
                        let upb = at(l.up);
                        gemv_grouped_exact(&**g, gate, hm, ne, at(l.ge), c.n_ff, t)?;
                        gemv_grouped_exact(&**g, up, hm, ne, upb, c.n_ff, t)?;
                        g.swiglu(at(l.ge), upb, t * c.n_ff)?;
                        if let Some((s, r)) = dense { g.hadamard(at(l.ge), 0, s[1].addr(), 0, at(l.ge), c.n_ff, r.block, t)?; }
                        gemv_grouped_exact(&**g, down, at(l.ge), c.n_ff, at(l.ye), ne, t)?;
                        g.add(x, at(l.ye), t * ne)?;
                    } else if stage_exact && ly.mhc.is_none() && ly.hc.is_some() {
                        // Wave 6 (HC dense FFN): step form is grouped GEMV gate/up, swiglu,
                        // grouped GEMV down into `mo`, then the gated `hc_write` into every
                        // stream — the FFN inj gates still sit in `l.inj` from the post-mixer
                        // hc_read above (nothing between overwrites that region). The old
                        // fused-add GEMM wrote only stream 0, diverging structurally.
                        let upb = at(l.up);
                        gemv_grouped_exact(&**g, gate, hm, ne, at(l.ge), c.n_ff, t)?;
                        gemv_grouped_exact(&**g, up, hm, ne, upb, c.n_ff, t)?;
                        g.swiglu(at(l.ge), upb, t * c.n_ff)?;
                        if let Some((s, r)) = dense { g.hadamard(at(l.ge), 0, s[1].addr(), 0, at(l.ge), c.n_ff, r.block, t)?; }
                        gemv_grouped_exact(&**g, down, at(l.ge), c.n_ff, at(l.mo), ne, t)?;
                        g.hc_write(x, at(l.mo), at(l.inj), ne, c.hc_n, t, false)?;
                    } else if stage_exact {
                        // mHC dense layers (excluded from exact_chunk_covered): step-form
                        // gate/up + swiglu here too; only the down branch below differs.
                        let upb = at(l.up);
                        gemv_grouped_exact(&**g, gate, hm, ne, at(l.ge), c.n_ff, t)?;
                        gemv_grouped_exact(&**g, up, hm, ne, upb, c.n_ff, t)?;
                        g.swiglu(at(l.ge), upb, t * c.n_ff)?;
                        probe(&mut tr, "gate_up", &pf.slab, at(l.ge), c.n_ff, t)?;
                    } else {
                        exact_gate("dense ffn gemm_dense")?;
                        g.gemm_dense(gate, t, hm, ne, at(l.ge), c.n_ff, bf)?;
                        g.gemm_dense(up, t, hm, ne, at(l.ge), c.n_ff, 1 | SAME_X | bf)?;
                        probe(&mut tr, "gate_up", &pf.slab, at(l.ge), c.n_ff, t)?;
                        if let Some((s, r)) = dense { g.hadamard(at(l.ge), 0, s[1].addr(), 0, at(l.ge), c.n_ff, r.block, t)?; }
                        if let Some((mk, _, mhc_f)) = &ly.mhc {
                            if stage_exact {
                                gemv_grouped_exact(&**g, down, at(l.ge), c.n_ff, at(l.mo), ne, t)?;
                            } else {
                                exact_gate("dense mhc down gemm_dense")?;
                                g.gemm_dense(down, t, at(l.ge), c.n_ff, at(l.mo), ne, 0)?;
                            }
                            let leave_bit = if mk & 2 != 0 { 0x200 } else { 0 };
                            let code_f = 0x100 | leave_bit | c.mhc_streams | (mhc_f.out_dim << 16);
                            g.hc_write(at(l.hg), at(l.mo), mhc_f.buf.addr(), ne, code_f, t, false)?;
                            if mk & 2 != 0 {
                                g.dtod(&pf.slab, 4 * l.mo, &pf.slab, 0, 4 * t * ne)?;
                            }
                        } else {
                            exact_gate("dense down gemm_dense")?;
                            g.gemm_dense(down, t, at(l.ge), c.n_ff, x, ne, 2 | bf)?;
                        }
                    }
                }
                Ffn::Moe { router, shared, bias } => {
                    let k = c.n_expert_used;
                    let layer_cpu = cpu_enabled;
                    let ids_d = pf.ints.addr();
                    // No speculative h-row read here any more: it was begun before the router on every layer
                    // that might run CPU experts, and joined (or dropped, syncing on CUDA) even when the split
                    // sent nothing to the CPU. The h rows are now read async only when CPU experts exist
                    // (below), and the router ids go through the same pinned async read issued right after
                    // the topk launch — both replace full-device-sync `get`s with an event join on one copy.
                    // (The CUDA pinned slot holds one read at a time, so the ids read is dropped before the
                    // h read begins.) Kill-switch: STRATA_PF_ASYNC_READS=0 restores the synchronous gets.
                    // The 1-row shared gate_inp GEMM runs beside the router GEMM (both float: one launch each).
                    // Exact sidecar mode: router scores must bit-match the decode-step GEMV
                    // accumulation — a gemm_dense score flip changes topk expert choice
                    // (Pass 55: fixture step-0 logits already diverge through the router).
                    // Wave 6: `stage_exact` applies the same on non-covered sidecar archs.
                    if stage_exact {
                        gemv_grouped_exact(&**g, router, h, ne, at(l.rl), c.n_expert, t)?;
                        if let Some(s) = shared { if let Some(gi) = &s.gate_inp { gemv_grouped_exact(&**g, gi, h, ne, at(l.sg), 1, t)?; } }
                    } else {
                        exact_gate("moe router gemm_dense")?;
                        g.batch(&mut || {
                            g.gemm_dense(router, t, h, ne, at(l.rl), c.n_expert, 0)?;
                            if let Some(s) = shared { if let Some(gi) = &s.gate_inp { g.gemm_dense(gi, t, h, ne, at(l.sg), 1, SAME_X)?; } }
                            Ok(())
                        })?;
                    }
                    if let Some(bias) = bias {
                        g.minicpm5_router_topk(at(l.rl), bias.ptr, c.n_expert, k, c.expert_weights_scale, ids_d, at(l.wts), t)?;
                    } else {
                        g.router_topk(at(l.rl), c.n_expert, k, c.expert_weights_scale, ids_d, at(l.wts), t, c.router_sigmoid)?;
                    }
                    // Queue the async pinned read of the router ids now (on CUDA it streams on a forked queue
                    // joined from the main one, so it waits for the topk above and runs beside the shared-expert
                    // compute queued next): the ids are joined at their old `get` point below, with no
                    // full-device sync. Backends without a pinned prefill read return None and keep the `get`.
                    let ids_read = if *PF_ASYNC_READS { g.begin_prefill_read(&pf.ints, 0, t * k)? } else { None };
                    if ids_read.is_some() { PF_IDS_ASYNC_ISSUED.fetch_add(1, Relaxed); } else { PF_IDS_ASYNC_FALLBACK.fetch_add(1, Relaxed); }
                    let (sh, sg) = match shared {
                        Some(s) => {
                            if stage_exact {
                                // Step tree: grouped GEMV gate/up into slab buffers, then swiglu (the fused
                                // gemm_dense silu epilogue diverges at t > 1 rows).
                                let upb = at(l.up);
                                gemv_grouped_exact(&**g, &s.gate, h, ne, at(l.shg), c.n_ff_shexp, t)?;
                                gemv_grouped_exact(&**g, &s.up, h, ne, upb, c.n_ff_shexp, t)?;
                                g.swiglu(at(l.shg), upb, t * c.n_ff_shexp)?;
                            } else {
                                exact_gate("shared gate/up gemm_dense")?;
                                g.gemm_dense(&s.gate, t, h, ne, at(l.shg), c.n_ff_shexp, SAME_X | bf)?;
                                g.gemm_dense(&s.up, t, h, ne, at(l.shg), c.n_ff_shexp, 1 | SAME_X | bf)?;
                            }
                            (at(l.shy), if s.gate_inp.is_some() { at(l.sg) } else { 0 })
                        }
                        None => (0, 0),
                    };
                    probe(&mut tr, "router", &pf.slab, at(l.rl), c.n_expert, t)?;
                    probe(&mut tr, "weights", &pf.slab, at(l.wts), k, t)?;
                    // Join the async ids read (event sync on its copy queue only), or fall back to the sync get.
                    // The pinned buffer holds f32 words; the ids are i32 bit patterns (same 4-byte size), read
                    // back through `to_bits` — no unsafe reinterpretation, same values, same order.
                    // Wave 5: charge the ids join (async event wait or sync get) to the MOE window.
                    let ids_join_t0 = std::time::Instant::now();
                    let ids: Vec<i32> = match &ids_read {
                        Some(rd) => rd.rows()?.iter().map(|&f| f.to_bits() as i32).collect(),
                        None => g.get::<i32>(&pf.ints, 0, t * k)?,
                    };
                    PF_IDS_JOIN_US.fetch_add(ids_join_t0.elapsed().as_micros() as u64, Relaxed);
                    drop(ids_read);
                    // Ids outside 0..n_expert mean the router ran on corrupt logits (issue #25: one prefill past ~128k
                    // tokens). Fail here with the place, not in the index math below. ponytail: the root cause is still open.
                    if let Some(&bad) = ids.iter().find(|&&e| e < 0 || e as usize >= c.n_expert) {
                        anyhow::bail!("prefill: router gave expert id {bad} at layer {il}, chunk of {t} tokens from position {}; \
                            lower --chunk (for example --chunk 1024) or --ctx, and try STRATA_NAN_TRACE=1 for a non-finite hidden state", self.pos);
                    }
                    if let Some((timer, cpu_time)) = pending_timing.take() {
                        self.cpu_frac = adjust_cpu_frac(self.cpu_frac, cpu_time, timer.elapsed()?);
                    }
                    let cpu_frac = if layer_cpu { fixed_cpu_frac.unwrap_or(self.cpu_frac) } else { 0.0 };
                    let keep_decode_pf = self.keep_decode_set;
                    let cache = self.cache.as_mut().unwrap();
                    cache.record_prompt(il, &ids);
                    // Sort (token, j) pairs by expert: slot s holds token xrow[s]; inv maps t * k + j to its slot.
                    let mut off = vec![0usize; c.n_expert + 1];
                    for &e in &ids { off[e as usize + 1] += 1; }
                    for e in 0..c.n_expert { off[e + 1] += off[e]; }
                    let lx = cache.layer(il).unwrap();
                    let wa = cache.mat_addrs(lx);
                    let side = cache.side_addrs(lx);
                    let used = |e: &usize| off[e + 1] > off[*e];
                    let (mut missed, cpu_experts): (Vec<usize>, Vec<usize>) = if klsb_layer && !klsb_gpu {
                        // Mixed sidecar layer or a backend without the exact grouped kernel: CPU exact fallback.
                        let all: Vec<usize> = (0..c.n_expert).filter(used).collect();
                        PF_CPU_EXPERTS_FALLBACK.fetch_add(all.len() as u64, Relaxed);
                        (Vec::new(), all)
                    } else {
                        // Resident slots stay in place; missed experts split between exact GPU staging and the exact
                        // CPU worker (for KLSB too, so a fraction avoids staging every missed expert's sidecar).
                        // Experts already decoded in the KLSB CPU exact cache run there first: their bits are warm
                        // in RAM and need no Q4/record/index staging copy or GPU reconstruction.
                        let mut missed: Vec<usize> = (0..c.n_expert).filter(used).filter(|&e| cache.slot(il, e) < 0).collect();
                        let mut cached_cpu = Vec::new();
                        if klsb_gpu && crate::klsb::experts::decode_once_enabled() {
                            // Wave 5 resolution order: staged-GPU first. The exact grouped
                            // KLSB kernel is bit-identical (F-LAM-A4-4 residency split), so an
                            // expert merely because its BF16 bits sit in the host exact cache
                            // must NOT be diverted to the CPU worker ahead of the
                            // `cpu_frac` split below (default 0): at prefill token counts the
                            // CPU packed dots cost orders of magnitude more than the staged
                            // upload + GPU GEMM beside the pipeline, and the diversion pinned
                            // the profile-hottest experts to CPU for the whole prompt. The
                            // warm host copy still serves decode-step CPU hits later; here it
                            // only counts (cached_to_gpu_*) so central can size the removed
                            // CPU share. `STRATA_PF_DECODE_ONCE=0` restores the diversion.
                            for &e in &missed {
                                if crate::expert_cache::klsb_expert_cached(model, il, e, c.n_expert) {
                                    PF_CACHED_TO_GPU_EXPERTS.fetch_add(1, Relaxed);
                                    PF_CACHED_TO_GPU_PAIRS.fetch_add((off[e + 1] - off[e]) as u64, Relaxed);
                                }
                            }
                        } else if klsb_gpu {
                            missed.retain(|&e| {
                                if crate::expert_cache::klsb_expert_cached(model, il, e, c.n_expert) {
                                    cached_cpu.push(e);
                                    false
                                } else { true }
                            });
                        }
                        // The probe exists to sample the adaptive balance, so it only runs off a positive seed:
                        // at the KLSB default of 0 it would steal one expert per 7 layers and lift the fraction
                        // to the 0.02 floor at the first timing sample (see `adjust_cpu_frac`).
                        let probe_cpu = layer_cpu && fixed_cpu_frac.is_none() && cpu_frac > 0.0 && self.cpu_unsampled >= 7;
                        if cpu_frac == 0.0 && !missed.is_empty() { PF_CPU_FRAC_ZERO_LAYERS.fetch_add(1, Relaxed); }
                        let mut cpu_experts = split_cpu_experts(&mut missed, &off, &early, cpu_frac, fixed_cpu_frac.is_some(), probe_cpu);
                        PF_CPU_EXPERTS_SPLIT.fetch_add(cpu_experts.len() as u64, Relaxed);
                        if !cached_cpu.is_empty() {
                            PF_CPU_EXPERTS_CACHED.fetch_add(cached_cpu.len() as u64, Relaxed);
                            cpu_experts.extend(cached_cpu);
                            cpu_experts.sort_unstable();
                        }
                        if layer_cpu && fixed_cpu_frac.is_none() && (!missed.is_empty() || !cpu_experts.is_empty()) {
                            self.cpu_unsampled = if cpu_experts.is_empty() { self.cpu_unsampled + 1 } else { 0 };
                        }
                        (missed, cpu_experts)
                    };
                    let arena_layer = if klsb_layer && klsb_gpu { arena.as_ref().and_then(|a| a.layer(il)) } else { None };
                    let arena_on = arena_layer.is_some();
                    if arena_on {
                        PF_ENGRAM_LAYERS.fetch_add(1, Relaxed);
                        let t0 = std::time::Instant::now();
                        arena.as_ref().unwrap().fill(arena_layer.unwrap(), &missed)?;
                        PF_PHASE_STAGE_WALL_US.fetch_add(t0.elapsed().as_micros() as u64, Relaxed);
                    }
                    // Wave 5 serve-class accounting (CPU share): pairs routed to the exact
                    // CPU worker, and the subset whose bits were already exact-cache warm.
                    {
                        let cpairs: usize = cpu_experts.iter().map(|&e| off[e + 1] - off[e]).sum();
                        PF_SERVE_CPU_EXPERTS.fetch_add(cpu_experts.len() as u64, Relaxed);
                        PF_SERVE_CPU_PAIRS.fetch_add(cpairs as u64, Relaxed);
                        if !cpu_experts.is_empty() {
                            let cc: usize = cpu_experts.iter()
                                .filter(|&&e| crate::expert_cache::klsb_expert_cached(model, il, e, c.n_expert))
                                .map(|&e| off[e + 1] - off[e]).sum();
                            PF_SERVE_CPU_CACHED_PAIRS.fetch_add(cc as u64, Relaxed);
                        }
                    }
                    if klsb_layer {
                        let used_experts = (0..c.n_expert).filter(used).count();
                        if klsb_gpu {
                            crate::backend::klsb_gpu_prof::add_prefill_gpu(used_experts, missed.len());
                            if !cpu_experts.is_empty() {
                                crate::backend::klsb_gpu_prof::add_prefill_cpu(cpu_experts.len());
                            }
                            #[cfg(test)]
                            TEST_KLSB_PREFILL_GPU_LAYERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        } else {
                            crate::backend::klsb_gpu_prof::add_prefill_cpu(cpu_experts.len());
                        }
                    }
                    let row_ranges = pack_expert_rows(&off, &cpu_experts);
                    let mut fill: Vec<_> = row_ranges.iter().map(|r| r.start).collect();
                    let (mut xrow, mut inv) = (vec![0i32; t * k], vec![0i32; t * k]);
                    for (i, &e) in ids.iter().enumerate() {
                        let slot = &mut fill[e as usize];
                        xrow[*slot] = (i / k) as i32;
                        inv[i] = *slot as i32;
                        *slot += 1;
                    }
                    g.put(&xrow, &pf.ints, n * k)?;
                    g.put(&inv, &pf.ints, 2 * n * k)?;
                    let cpu = if cpu_experts.is_empty() { None } else {
                        let mut pairs: Vec<_> = cpu_experts.iter().flat_map(|&e| {
                            let xrow = &xrow;
                            row_ranges[e].clone().map(move |s| (xrow[s] as usize, e, 0.0))
                        }).collect();
                        let mut remap = vec![usize::MAX; t];
                        for &(row, _, _) in &pairs { remap[row] = 0; }
                        let needed: Vec<_> = (0..t).filter(|&row| remap[row] == 0).collect();
                        let runs = needed.chunk_by(|a, b| *b == a + 1);
                        // CPU experts exist, so the h rows are worth an async pinned read: issued here (the
                        // forked copy stream joins the main queue as of this point, so it waits for the
                        // mixer/router/shared work queued so far and runs beside the host-side tile building
                        // below) and joined when the rows are consumed, instead of the old always-on
                        // pre-router read or a full-sync `get`. Backends without it keep the gather/get path.
                        // The ids read was already dropped above, freeing the single pinned slot on CUDA.
                        let h_read = if *PF_ASYNC_READS { g.begin_prefill_read(&pf.slab, 4 * l.h, t * ne)? } else { None };
                        if h_read.is_some() { PF_HROWS_ASYNC_ISSUED.fetch_add(1, Relaxed); } else { PF_HROWS_ASYNC_FALLBACK.fetch_add(1, Relaxed); }
                        // Wave 5: charge the h-row fetch/join (async read wait, or the
                        // dtod-gather + sync get fallback) to the MOE window.
                        let hrows_t0 = std::time::Instant::now();
                        let hs: Vec<Vec<f32>> = if let Some(read) = &h_read {
                            let all = read.rows()?;
                            for (i, &row) in needed.iter().enumerate() { remap[row] = i; }
                            for (row, _, _) in &mut pairs { *row = remap[*row]; }
                            needed.iter().map(|&row| all[row * ne..(row + 1) * ne].to_vec()).collect()
                        } else {
                            // Few rows in few runs: gather them into `ye` (not written yet in this layer) and read only those.
                            let hv = if needed.len() * 4 <= t * 3 && runs.clone().count() <= 16 {
                                let mut dst = 0;
                                for run in runs {
                                    g.dtod(&pf.slab, 4 * (l.h + run[0] * ne), &pf.slab, 4 * (l.ye + dst * ne), 4 * run.len() * ne)?;
                                    dst += run.len();
                                }
                                for (i, &row) in needed.iter().enumerate() { remap[row] = i; }
                                for (row, _, _) in &mut pairs { *row = remap[*row]; }
                                g.get::<f32>(&pf.slab, l.ye, needed.len() * ne)?
                            } else {
                                g.get::<f32>(&pf.slab, l.h, t * ne)?
                            };
                            hv.chunks_exact(ne).map(<[f32]>::to_vec).collect()
                        };
                        PF_HROWS_JOIN_US.fetch_add(hrows_t0.elapsed().as_micros() as u64, Relaxed);
                        drop(h_read);
                        Some((pairs, hs))
                    };
                    let mut early_runs = Vec::new();
                    if !early.is_empty() {
                        early_runs = early.chunks(STAGE).map(|grp| grp.iter().enumerate()
                            .filter(|&(_, e)| missed.binary_search(e).is_ok())
                            .map(|(i, &e)| (e, i)).collect::<Vec<_>>()).collect();
                        let used = early_runs.iter().map(Vec::len).sum::<usize>();
                        PF_EARLY_USED_EXPERTS.fetch_add(used as u64, Relaxed);
                        early_utilization = (0.5 * early_utilization + 0.5 * used as f64 / early.len() as f64).max(0.25);
                        missed.retain(|e| early.binary_search(e).is_err());
                        early_runs.truncate(early_runs.iter().rposition(|grp| !grp.is_empty()).map_or(0, |j| j + 1));
                    }
                    // Bounded mode (Pass 63): no layer prefetch hints — the ranges are
                    // htod'd immediately below (duplicate faults) and next-layer
                    // speculation (~3.4 GB/chunk) competes with demand reads.
                    if let Some(pre) = &pre && !crate::memory::bounded_mode(crate::weights::total_mapped_bytes() + crate::klsb::packed_tier_bytes()) {
                        let w: Vec<_> = MATS.iter().map(|name| self.m.w.layer(il, name)).collect::<anyhow::Result<_>>()?;
                        let mut rs: Vec<(usize, usize)> = missed.chunks(STAGE).flat_map(|grp| w.iter().zip(&lx.mats).flat_map(move |(w, mat)| grp.chunk_by(|a, b| *b == a + 1)
                            .map(move |run| (w.data.as_ptr() as usize + run[0] * mat.bytes, run.len() * mat.bytes)))).collect();
                        // Overlap NVMe read-ahead for the next MoE layer's hottest cold experts behind this layer's GEMMs.
                        if let Some(next_il) = (il + 1..c.n_layer).find(|&j| cache.layer(j).is_some()) {
                            rs.extend(cache.cold_ranges_for_next(self.m, next_il, 16));
                        }
                        rs.retain(|&(p, n)| !anon.iter().any(|&(a, len)| p >= a && p + n <= a + len));
                        if !rs.is_empty() { pre.send(rs); }
                    }
                    // Staged groups of at most STAGE missed experts, group j in staging section j % stage_groups(). Staging holds
                    // each matrix in its own section (all gates, then ups, then downs), so experts with consecutive
                    // ids are contiguous there as in the weights and copy in one call.
                    let sp = pf.staging.addr();
                    let half = |j: usize| j % stage_groups() * pf.staging.len() / stage_groups();  // section j's offset
                    let (src_needs, src_sides) = if klsb_layer { source_sides(model, il) } else { ([None; 3], [None; 3]) };
                    let (stage_idx_off, stage_rec_off) = stage_side_layout(&lx.mats, src_sides);
                    let active_on = active_rows_eligible(&**g, model, il, &lx.mats);
                    let ne0 = early_runs.len();
                    // Zero-copy reads raw Q4_0 bytes from the registered file: never for a sidecar layer (its record
                    // and index streams are not registered), which stages both weights and sidecars.
                    let npin: Option<Vec<u64>> = if *ZERO_COPY && !klsb_layer {
                        MATS.iter().map(|name| self.m.w.layer(il, name).ok().and_then(|w| g.host_ptr(w.data))).collect()
                    } else { None };
                    let slot_at = |j: usize, i: usize| -> ExpertSlot {
                        let (mut w, mut rec, mut idx) = ([0u64; 3], [0u64; 3], [0u64; 3]);
                        for mi in 0..3 {
                            let m = &lx.mats[mi];
                            w[mi] = sp + (half(j) + STAGE * m.off + i * m.bytes) as u64;
                            if let Some((idx_bytes, rec_cap, _)) = src_needs[mi] {
                                rec[mi] = sp + (half(j) + stage_rec_off[mi] + i * rec_cap) as u64;
                                idx[mi] = sp + (half(j) + stage_idx_off[mi] + i * idx_bytes) as u64;
                            }
                        }
                        ExpertSlot { e: 0, pos: i, w, rec, idx, arena: arena_on }
                    };
                    // A run's expert addresses: its weights in the registered file (STRATA_ZERO_COPY_EXPERTS) or its
                    // staging slot. Only experts missed at this layer read in place; the early (pre-staged) ones stay
                    // in their slots.
                    let run_at = |j: usize, run: &[(usize, usize)]| -> Vec<ExpertSlot> {
                        run.iter().map(|&(e, i)| {
                            let mut s = slot_at(j, i);
                            s.e = e;
                            if let Some(b) = &npin {
                                if j >= ne0 {
                                    for mi in 0..3 { s.w[mi] = b[mi] + (e * lx.mats[mi].bytes) as u64; }
                                }
                            }
                            if arena_on {
                                let al = arena_layer.unwrap();
                                for mi in 0..3 {
                                    let (q4, r, ix, _, _) = arena.as_ref().unwrap().bases(al, e, mi);
                                    s.w[mi] = q4; s.rec[mi] = r; s.idx[mi] = ix;
                                }
                            }
                            s
                        }).collect()
                    };
                    let staged: Vec<Vec<ExpertSlot>> = early_runs.iter().enumerate()
                        .map(|(j, run)| run_at(j, run))
                        .chain(missed.chunks(STAGE).enumerate()
                            .map(|(jj, grp)| run_at(ne0 + jj, &grp.iter().enumerate().map(|(i, &e)| (e, i)).collect::<Vec<_>>())))
                        .collect();
                    // Bounded file-backed read-ahead at plan time: enqueue the exact Q4/rec/idx pread jobs for
                    // every not-yet-staged group NOW, so parallel workers fill the pinned bounce ring directly
                    // while the earlier steps' grouped GEMMs run. `copy` below waits each batch bounded; ring
                    // occupancy bounds outstanding bytes, no demand batch is dropped.
                    let pf_on = *PF_STAGE_PREFETCH && npin.is_none() && !arena_on && !active_on;
                    let span_table = pf_on.then(|| pf_span_table(model, il));
                    let mut ahead_prev = PF_AHEAD_RANGES.lock().unwrap_or_else(|e| e.into_inner()).take();
                    let _stage_tokens: Vec<Option<(PfPreadToken, u64)>> = if span_table.is_some() {
                        let mut demand_jobs: Vec<PfPreadJob> = Vec::new();
                        let tokens = staged.iter().enumerate().map(|(j, grp_slots)| {
                            if j < ne0 || grp_slots.is_empty() { None } else {
                                let grp: Vec<(usize, usize)> = grp_slots.iter().map(|s| (s.e, s.pos)).collect();
                                let jobs = group_copy_file_jobs(model, il, &lx.mats, &grp, &src_needs);
                                if jobs.is_empty() { None } else {
                                    demand_jobs.extend(jobs.iter().cloned());
                                    pf_pread_enqueue(jobs)
                                }
                            }
                        }).collect();
                        if let Some((_, preds)) = ahead_prev.as_ref().filter(|(l, _)| *l == il) {
                            PF_STAGE_PREFETCH_AHEAD_USED_BYTES.fetch_add(pf_overlap_bytes(&demand_jobs, preds), Relaxed);
                        }
                        ahead_prev = None;
                        tokens
                    } else {
                        ahead_prev = None;
                        (0..staged.len()).map(|_| None).collect()
                    };
                    // Bounded layer-ahead read-ahead: warm the next MoE layer's hottest predicted cold experts
                    // behind this layer's GEMMs on the clean pread path (bounded to PF_PREAD_AHEAD_CAP_BYTES).
                    // Useful overlap is measured at the next layer against its actual demand jobs.
                    if pf_on && *PF_AHEAD {
                        if let Some(next_il) = (il + 1..c.n_layer).find(|&j| cache.layer(j).is_some()) {
                            let ahead_ranges = cache.cold_ranges_for_next(model, next_il, 16);
                            let mut jobs = pf_span_table(model, next_il).resolve(&ahead_ranges);
                            let mut bytes: u64 = jobs.iter().map(|&(_, _, n)| n as u64).sum();
                            while bytes > PF_PREAD_AHEAD_CAP_BYTES {
                                if let Some(last) = jobs.pop() { bytes -= last.2 as u64; } else { break; }
                            }
                            let preds: Vec<(std::path::PathBuf, u64, u64)> = jobs.iter()
                                .map(|(p, o, n)| (p.clone(), *o, *n as u64)).collect();
                            if let Some((_, enq)) = pf_pread_enqueue(jobs) {
                                PF_STAGE_PREFETCH_AHEAD_BYTES.fetch_add(enq, Relaxed);
                                *PF_AHEAD_RANGES.lock().unwrap_or_else(|e| e.into_inner()) = Some((next_il, preds));
                            }
                        }
                    }
                    // The resident experts split into one chunk per staged group, of about equal positions, so the
                    // copies run beside them too: step s runs group s - lag and chunk s beside the copy of group s
                    // (into the section group s - stage_groups() used, done by step s - 1), where lag = groups - 1
                    // (2 at the default 3 sections; see `stage_groups` for why deeper is opt-in). A step waits only
                    // for the copies of the step `lag` before it (`beside`), so each copy has `lag` steps of GEMMs
                    // to hide behind.
                    // Without overlap (Vulkan without a transfer queue) one chunk: more, smaller GEMMs only cost there.
                    let ns = if g.beside_overlaps() { staged.len().max(1) } else { 1 };
                    let res: Vec<ExpertSlot> = (0..c.n_expert).filter(used)
                        .filter(|e| cpu_experts.binary_search(e).is_err())
                        .filter_map(|e| {
                            let s = cache.slot(il, e);
                            (s >= 0).then(|| {
                                let ss = s as usize;
                                let mut w = [0u64; 3];
                                let mut rec = [0u64; 3];
                                let mut idx = [0u64; 3];
                                for mi in 0..3 {
                                    w[mi] = wa[mi].0 + (ss * wa[mi].1) as u64;
                                    if side[mi].2 != 0 {
                                        rec[mi] = side[mi].0 + (ss * side[mi].2) as u64;
                                        idx[mi] = side[mi].1 + (ss * side[mi].2) as u64;
                                    }
                                }
                                ExpertSlot { e, pos: 0, w, rec, idx, arena: false }
                            })
                        }).collect();
                    // Wave 5 serve-class accounting (GPU shares): pairs served by resident
                    // pool slots vs pairs staged to the GPU this chunk.
                    for grp in &staged {
                        for s in grp {
                            PF_SERVE_STAGED_EXPERTS.fetch_add(1, Relaxed);
                            PF_SERVE_STAGED_PAIRS.fetch_add((off[s.e + 1] - off[s.e]) as u64, Relaxed);
                        }
                    }
                    for r in &res {
                        PF_SERVE_POOL_EXPERTS.fetch_add(1, Relaxed);
                        PF_SERVE_POOL_PAIRS.fetch_add((off[r.e + 1] - off[r.e]) as u64, Relaxed);
                    }
                    let total = res.iter().map(|r| off[r.e + 1] - off[r.e]).sum::<usize>().max(1);
                    let mut chunks = vec![Vec::new(); ns];
                    let mut acc = 0;
                    for &r in &res {
                        chunks[(acc * ns / total).min(ns - 1)].push(r);
                        acc += off[r.e + 1] - off[r.e];
                    }
                    let mut chunks = chunks.into_iter();
                    // Wave 4 (A) settle consumption intent (see
                    // `ExpertCache::plan_staged_consumption`/`queue_consume_dtod`): reserve
                    // settle victims for this layer's GPU-staged groups now (prompt[] for
                    // this layer is recorded, `res` is this chunk's used-resident set);
                    // zero-copy groups past `ne0` never touch the staging buffer and CPU
                    // experts are not in `staged`, so both stay settle-time fallbacks.
                    // Copies queue between beside steps below; tables commit after the loop.
                    let consume_plan: Vec<crate::expert_cache::ConsumeItem> = if *crate::expert_cache::PF_DTOD_CONSUME_ON {
                        let cgroups: Vec<Vec<usize>> = staged.iter().enumerate().map(|(j, grp)| {
                            if arena_on || npin.is_some() && j >= ne0 { Vec::new() } else { grp.iter().map(|s| s.e).collect() }
                        }).collect();
                        let used_res: Vec<usize> = res.iter().map(|r| r.e).collect();
                        // Wave 5 (B): hook-structure attribution (staged vs zero-copy-excluded vs
                        // all-CPU fallback vs CPU-served) so a zero candidate count names its
                        // structural cause; the plan's own gates are counted in the cache.
                        crate::expert_cache::note_consume_hook(
                            staged.iter().map(|g| g.len() as u64).sum(),
                            staged.iter().map(|g| g.len() as u64).sum::<u64>()
                                - cgroups.iter().map(|g| g.len() as u64).sum::<u64>(),
                            klsb_fallback, cpu_experts.len() as u64);
                        cache.plan_staged_consumption(il, &cgroups, &used_res, keep_decode_pf)
                    } else {
                        crate::expert_cache::note_consume_hook(
                            staged.iter().map(|g| g.len() as u64).sum(),
                            if arena_on { staged.iter().map(|g| g.len() as u64).sum() }
                            else if npin.is_some() { staged.iter().skip(ne0).map(|g| g.len() as u64).sum() } else { 0 },
                            klsb_fallback, cpu_experts.len() as u64);
                        Vec::new()
                    };
                    let mut consume_done: Vec<(crate::expert_cache::ConsumeItem, crate::expert_cache::ConsumeOutcome)> = Vec::new();
                    let mut groups = vec![];
                    // Per step: its groups and the staged group it copies.
                    let mut steps = vec![];
                    let lag = stage_groups().saturating_sub(1).max(1);
                    for s in 0..staged.len() + lag {
                        let g0 = groups.len();
                        groups.extend(s.checked_sub(lag).and_then(|j| staged.get(j)).cloned());
                        groups.extend(chunks.next());
                        steps.push((g0..groups.len(), (s < staged.len()).then_some(s)));
                    }
                    let mut tiles = Vec::new();
                    let mut ktiles = Vec::new();
                    let mut kbase = Vec::new();
                    let mut kactive = Vec::new();
                    let push = |tiles: &mut Vec<u64>, ktiles: &mut Vec<u64>, kbase: &mut Vec<u64>, kactive: &mut Vec<u64>,
                                grp: &[ExpertSlot], mi: usize, base: usize| -> ((usize, usize), (usize, usize), (usize, usize)) {
                        let start = if klsb_layer { ktiles.len() / 4 } else { tiles.len() / 2 };
                        let bstart = kbase.len() / 6;
                        let astart = kactive.len() / 8;
                        let band = if *PF_ACTIVE_ROWS_STREAM { *PF_ACTIVE_ROWS_BAND } else { lx.mats[mi].rows.max(1) };
                        for slot in grp {
                            let e = slot.e;
                            let r = &row_ranges[e];
                            let (m0, cnt) = (r.start, r.end - r.start);
                            if cnt == 0 { continue; }
                            let mc = (m0 - base) as u64 | (cnt as u64) << 32;
                            if klsb_layer {
                                if slot.arena {
                                    let al = arena_layer.unwrap();
                                    let (q4, r, ix, elem_base, n_elems) = arena.as_ref().unwrap().bases(al, e, mi);
                                    kbase.extend_from_slice(&crate::cuda::Gpu::klsb_gemm_grouped_base_tile(q4, r, ix, m0 - base, cnt, elem_base, n_elems));
                                    PF_ENGRAM_BASE_TILES.fetch_add(1, Relaxed);
                                } else if active_on {
                                    let nrows = lx.mats[mi].rows;
                                    for r0 in (0..nrows).step_by(band) {
                                        let nr = band.min(nrows - r0);
                                        kactive.extend_from_slice(&crate::cuda::Gpu::klsb_gemm_grouped_active_tile(
                                            slot.w[mi], slot.rec[mi], slot.idx[mi], m0 - base, cnt, r0, nr, 0, 0));
                                        PF_ACTIVE_ROWS_TILES.fetch_add(1, Relaxed);
                                    }
                                } else {
                                    ktiles.extend([slot.w[mi], slot.rec[mi], slot.idx[mi], mc]);
                                    PF_ENGRAM_REBASED_TILES.fetch_add(1, Relaxed);
                                }
                            } else {
                                tiles.extend([slot.w[mi], mc]);
                            }
                        }
                        let end = if klsb_layer { ktiles.len() / 4 } else { tiles.len() / 2 };
                        ((start, end - start), (bstart, kbase.len() / 6 - bstart), (astart, kactive.len() / 8 - astart))
                    };
                    // Per step: the gate and up tiles of all its groups (one launch each: more blocks, less tail), then
                    // per group its down tiles and the slot rows lo..hi it covers. The down GEMM reads rows lo..hi of
                    // `ge` only, so its tiles count from lo and it quantizes just those rows.
                    let mut spans = Vec::new();
                    for (gs, _) in &steps {
                        let gu = [0, 1].map(|mi| {
                            let (s, bs, as0) = if klsb_layer { (ktiles.len() / 4, kbase.len() / 6, kactive.len() / 8) } else { (tiles.len() / 2, 0, 0) };
                            for gi in gs.clone() { push(&mut tiles, &mut ktiles, &mut kbase, &mut kactive, &groups[gi], mi, 0); }
                            let (e, be, ae) = if klsb_layer { (ktiles.len() / 4, kbase.len() / 6, kactive.len() / 8) } else { (tiles.len() / 2, 0, 0) };
                            ((s, e - s), (bs, be - bs), (as0, ae - as0))
                        });
                        let downs: Vec<_> = gs.clone().filter(|&gi| !groups[gi].is_empty()).map(|gi| {
                            let grp = &groups[gi];
                            let (lo, hi) = (row_ranges[grp[0].e].start, row_ranges[grp[grp.len() - 1].e].end);
                            let (r, b, a) = push(&mut tiles, &mut ktiles, &mut kbase, &mut kactive, grp, 2, lo);
                            (r, b, a, lo, hi)
                        }).collect();
                        spans.push((gu, downs));
                    }
                    if klsb_layer {
                        let kbuf = pf.ktiles.as_ref().context("prefill KLSB tile list missing")?;
                        anyhow::ensure!(8 * (ktiles.len() + kbase.len() + kactive.len()) <= kbuf.len(), "prefill KLSB tile list overflow");
                        g.put(&ktiles, kbuf, 0)?;
                        if !kbase.is_empty() { g.put(&kbase, kbuf, ktiles.len())?; }
                        if !kactive.is_empty() { g.put(&kactive, kbuf, ktiles.len() + kbase.len())?; }
                    } else {
                        anyhow::ensure!(8 * tiles.len() <= pf.tiles.len(), "prefill tile list overflow");
                        g.put(&tiles, &pf.tiles, 0)?;
                    }
                    let tp = |s: usize| pf.tiles.addr() + 16 * s as u64;
                    let ktp = |s: usize| pf.ktiles.as_ref().unwrap().addr() + 32 * s as u64;
                    let kbtp = |s: usize| pf.ktiles.as_ref().unwrap().addr() + 8 * (ktiles.len() + 6 * s) as u64;
                    let aktp = |s: usize| pf.ktiles.as_ref().unwrap().addr() + 8 * (ktiles.len() + kbase.len() + 8 * s) as u64;
                    let xrow_d = pf.ints.addr() + 4 * (n * k) as u64;
                    let [mg, mu, md] = lx.mats;
                    // Gyro files: the routed experts read the rotated h and the rotated SwiGLU output (`config::Hadamard`).
                    let rot = self.hada.as_ref().zip(c.hadamard.as_ref());
                    let hx = match rot {
                        Some((s, r)) => { g.hadamard(h, 0, s[0].addr(), 0, at(l.hr), ne, r.block, t)?; at(l.hr) }
                        None => h,
                    };
                    // Groups the layer start staged already (`early`): their copies are not repeated.
                    let pre_staged = |j: usize| j < ne0;
                    // The routed GEMMs below read the early groups: wait for their copies (long done behind the mixer).
                    if !early.is_empty() {
                        let tj = std::time::Instant::now();
                        g.copy_join()?;
                        PF_PHASE_JOIN_COPY_US.fetch_add(tj.elapsed().as_micros() as u64, Relaxed);
                    }
                    let copy = |j: usize, stage: &mut DmaStage| -> anyhow::Result<()> {
                        if npin.is_some() || arena_on { return Ok(()); }
                        let t0 = std::time::Instant::now();
                        let grp: Vec<(usize, usize)> = staged[j].iter().map(|s| (s.e, s.pos)).collect();
                        // `mark` orders this window's side-stream copies after the main queue's reads of the
                        // staging sections; `join` makes the main queue wait for them before any GEMM reads
                        // this group's staged bytes (the following `lag` steps).
                        stage.mark(&**g)?;
                        stage.set_pf_deadline(Some(std::time::Instant::now() + PF_PREAD_WAIT));
                        if active_on {
                            stage_active_rows_group(&**g, model, il, &lx.mats, &grp, half(j), &pf.staging, &stage_idx_off, &stage_rec_off, stage)?;
                        } else {
                            stage_group_upload(&**g, model, il, &lx.mats, &grp, half(j), &pf.staging, &stage_idx_off, &stage_rec_off, stage)?;
                        }
                        stage.set_pf_deadline(None);
                        stage.join(&**g)?;
                        PF_PHASE_STAGE_WALL_US.fetch_add(t0.elapsed().as_micros() as u64, Relaxed);
                        Ok(())
                    };
                    // `beside` starts a step's copies after the GEMMs before it. They queue last, so the GEMMs need not
                    // wait for the host to stage them.
                    // The CPU experts run as a job of the current rayon pool (a `serve` load with the page's threads
                    // has its own), beside the host side of the staging copies below.
                    let m = self.m;
                    let balance = cpu.is_some() && fixed_cpu_frac.is_none();
                    let mut timer = if balance { g.device_timer()? } else { None };
                    let start = std::time::Instant::now();
                    let mut cpu_out = None;
                    let gpu_time = rayon::in_place_scope(|sc| -> anyhow::Result<_> {
                        if let Some((pairs, hs)) = cpu.as_ref() {
                            let out = &mut cpu_out;
                            sc.spawn(move |_| *out = Some((crate::cpu_moe::expert_rows(m, il, hs, pairs), start.elapsed())));
                        }
                        let klsb_launch = |mat: &Mat, r: (usize, usize), b: (usize, usize), a: (usize, usize), x: u64,
                                           x_stride: usize, n_x: usize, xrow: u64, y: u64, y_stride: usize, act: i32| -> anyhow::Result<()> {
                            if r.1 > 0 {
                                g.klsb_gemm_grouped_mode(mat.rows, mat.cols, ktp(r.0), &ktiles[4 * r.0..4 * (r.0 + r.1)],
                                    x, x_stride, n_x, xrow, y, y_stride, mat.scale, act, mat.klsb_kernel_flags())?;
                            }
                            if b.1 > 0 {
                                let cap = pf_base_stage_tile_cap(mat.rows, mat.cols);
                                let mut off = 0;
                                while off < b.1 {
                                    let n = cap.min(b.1 - off);
                                    g.klsb_gemm_grouped_base_mode(mat.rows, mat.cols, kbtp(b.0 + off),
                                        &kbase[6 * (b.0 + off)..6 * (b.0 + off + n)],
                                        x, x_stride, n_x, xrow, y, y_stride, mat.scale, act, mat.klsb_kernel_flags())?;
                                    off += n;
                                }
                            }
                            if a.1 > 0 {
                                g.klsb_gemm_grouped_active_mode(mat.rows, mat.cols, aktp(a.0), &kactive[8 * a.0..8 * (a.0 + a.1)],
                                    x, x_stride, n_x, xrow, y, y_stride, mat.scale, act, mat.klsb_kernel_flags())?;
                            }
                            Ok(())
                        };
                        let mut gate_flags = MOE_GATE_X;
                        for (step_i, ((_, cp), (gu, downs))) in steps.iter().zip(&spans).enumerate() {
                            let bt0 = std::time::Instant::now();
                            g.beside(&mut || {
                                PF_PHASE_JOIN_BESIDE_ENTRY_US.fetch_add(bt0.elapsed().as_micros() as u64, Relaxed);
                                let gt0 = std::time::Instant::now();
                                if (gu[0].0).1 > 0 || (gu[0].1).1 > 0 || (gu[0].2).1 > 0 {
                                    if klsb_layer {
                                        klsb_launch(&mg, gu[0].0, gu[0].1, gu[0].2, hx, ne, t, xrow_d, at(l.ge), c.n_ff_exp, gate_flags)?;
                                        gate_flags |= SAME_X;
                                        klsb_launch(&mu, gu[1].0, gu[1].1, gu[1].2, hx, ne, t, xrow_d, at(l.ge), c.n_ff_exp, 1 | gate_flags)?;
                                    } else {
                                        let ((s0, n0), _, _) = gu[0];
                                        let ((s1, n1), _, _) = gu[1];
                                        g.gemm_grouped(mg.ty, mg.rows, mg.cols, tp(s0), &tiles[2 * s0..2 * (s0 + n0)], hx, ne, t, xrow_d, at(l.ge), c.n_ff_exp, gate_flags)?;
                                        gate_flags |= SAME_X;
                                        g.gemm_grouped(mu.ty, mu.rows, mu.cols, tp(s1), &tiles[2 * s1..2 * (s1 + n1)], hx, ne, t, xrow_d, at(l.ge), c.n_ff_exp, 1 | gate_flags)?;
                                    }
                                }
                                for &((s0, n0), (bs0, bn0), (as0, an0), lo, hi) in downs {
                                    let ge = at(l.ge) + (4 * lo * c.n_ff_exp) as u64;
                                    if let Some((s, r)) = rot { g.hadamard(ge, 0, s[1].addr(), 0, ge, c.n_ff_exp, r.block, hi - lo)?; }
                                    if klsb_layer {
                                        klsb_launch(&md, (s0, n0), (bs0, bn0), (as0, an0), ge, c.n_ff_exp, hi - lo, 0, at(l.ye) + (4 * lo * ne) as u64, ne, 0)?;
                                    } else {
                                        g.gemm_grouped(md.ty, md.rows, md.cols, tp(s0), &tiles[2 * s0..2 * (s0 + n0)], at(l.ge) + (4 * lo * c.n_ff_exp) as u64, c.n_ff_exp, hi - lo, 0, at(l.ye) + (4 * lo * ne) as u64, ne, 0)?;
                                    }
                                }
                                PF_PHASE_GEMM_WALL_US.fetch_add(gt0.elapsed().as_micros() as u64, Relaxed);
                                if let Some(j) = *cp { if !pre_staged(j) { copy(j, stage)?; } }
                                Ok(())
                            })?;
                            // Wave 4 (A) consumption point: staged group gj = step_i - lag just
                            // queued its GEMMs in this beside. Queue its dtod copies on the main
                            // queue now — after those GEMMs (and after the copy-stream wait this
                            // beside installed, covering gj's staged bytes), before the next
                            // beside's copy into gj's section joins the main queue and may
                            // overwrite it. Host tables move in apply_consumed after the loop.
                            if !consume_plan.is_empty() {
                                if let Some(gj) = step_i.checked_sub(lag) {
                                    for it in consume_plan.iter().filter(|it| it.group == gj) {
                                        let out = crate::expert_cache::queue_consume_dtod(&**g, il, it.e, it.slot, &it.pool, it.stride, &it.mats);
                                        consume_done.push((it.clone(), out));
                                    }
                                }
                            }
                        }
                        let tj = std::time::Instant::now();
                        g.beside_join()?;
                        PF_PHASE_JOIN_BESIDE_US.fetch_add(tj.elapsed().as_micros() as u64, Relaxed);
                        let gpu_time = if let Some(timer) = timer.as_mut() {
                            timer.stop()?;
                            None
                        } else if balance {
                            g.sync()?;
                            Some(start.elapsed())
                        } else { None };
                        Ok(gpu_time)
                    })?;
                    if let Some((o, cpu_time)) = cpu_out {
                        // Wave 5: host wall of the CPU exact serve on this layer (spawn-to-join
                        // is already inside `cpu_time`); the copy back below is H2D, not serve.
                        PF_CPU_EXACT_US.fetch_add(cpu_time.as_micros() as u64, Relaxed);
                        PF_CPU_EXACT_CALLS.fetch_add(1, Relaxed);
                        let dst = l.ye + (t * k * ne - o.len());
                        g.copy_independent(&mut || g.put(&o, &pf.slab, dst))?;
                        g.copy_join()?;
                        if let Some(timer) = timer {
                            pending_timing = Some((timer, cpu_time));
                        } else if let Some(gpu_time) = gpu_time {
                            self.cpu_frac = adjust_cpu_frac(self.cpu_frac, cpu_time, gpu_time);
                        }
                    }
                    // Wave 4 (A): commit queued consumption placements (tables/owners) and sync
                    // touched tables before any later layer reads residency.
                    if !consume_done.is_empty() {
                        cache.apply_consumed(model, &**g, il, &consume_done)?;
                    }
                    // The shared down runs last, so the routed gate and up above reuse the int8 h of the shared up.
                    if let Some(s) = shared {
                        if stage_exact {
                            gemv_grouped_exact(&**g, &s.down, at(l.shg), c.n_ff_shexp, at(l.shy), ne, t)?;
                        } else {
                            exact_gate("shared down gemm_dense")?;
                            g.gemm_dense(&s.down, t, at(l.shg), c.n_ff_shexp, at(l.shy), ne, bf)?;
                        }
                    }
                    // Expert rows are slots (token, j) sorted by expert, not tokens.
                    probe(&mut tr, "experts_gate_up", &pf.slab, at(l.ge), c.n_ff_exp, t * k)?;
                    probe(&mut tr, "experts_down", &pf.slab, at(l.ye), ne, t * k)?;
                    if shared.is_some() {
                        probe(&mut tr, "shared_gate_up", &pf.slab, at(l.shg), c.n_ff_shexp, t)?;
                        probe(&mut tr, "shared_down", &pf.slab, at(l.shy), ne, t)?;
                        probe(&mut tr, "shared_gate", &pf.slab, at(l.sg), 1, t)?;
                    }
                    // "mo" is zero: hc_write clears it after use.
                    let fx = if ly.hc.is_some() { at(l.mo) } else { x };
                    let next_klsb = klsb_grouped && cache.layer(il + 1)
                        .is_some_and(|lx| lx.mats.iter().all(|m| m.klsb_source()));
                    if early_enabled && c.hadamard.is_none()
                        && self.layers.get(il + 1 - self.first).is_some_and(|next| matches!(next.ffn, Ffn::Moe { .. }))
                        && (next_klsb || MATS.iter().all(|name| model.w.layer(il + 1, name).is_ok_and(|w| g.host_is_pinned(w.data)))) {
                        let frac = if cpu_enabled { fixed_cpu_frac.unwrap_or(self.cpu_frac) } else { 0.0 };
                        let experts = plan_early(cache, il + 1, t, frac, early_utilization, true);
                        stage_early(cache, il + 1, &experts, stage)?;
                        ahead = Some(experts);
                    }
                    // Routed-expert LoRA on the resident rows of `ye` (unweighted, before the combine). The CPU rows
                    // (expert -1 here) come from `expert_rows` with their delta added.
                    if let Some(ds) = self.lora_down.get(&il) {
                        let mut rexp = vec![-1i32; t * k];
                        for e in (0..c.n_expert).filter(|e| cpu_experts.binary_search(e).is_err()) {
                            for s in row_ranges[e].clone() { rexp[s] = e as i32; }
                        }
                        g.put(&rexp, &pf.ints, 3 * n * k)?;
                        let (re, tmp) = (pf.ints.addr() + 4 * (3 * n * k) as u64, self.lora_tmp.as_ref().unwrap().addr());
                        for d in ds {
                            g.lora_rows(d.a.addr(), d.b.addr(), d.rank, c.n_ff_exp, ne, d.nexp, at(l.ge), 0, t * k, re, re, 0, d.mult, tmp, 1, at(l.ye))?;
                        }
                    }
                    g.moe_combine_seq(fx, at(l.ye), at(l.wts), pf.ints.addr() + 4 * (2 * n * k) as u64, k, sh, sg, ne, t)?;
                    if ly.hc.is_some() {
                        if hc_defer { hc_pend = Some((fx, t)); } else { g.hc_write(x, fx, at(l.inj), ne, c.hc_n, t, true)?; }
                    }
                }
            }
            pp.mark(&**g, pf_prof::MOE)?;
            probe(&mut tr, "| ffn", &pf.slab, x, d, t)?;
            if trace { crate::say!("nan-trace pos {} layer {il}:{tr}", self.pos); tr.clear(); }
            if il < c.n_layer {
                if let (Some(dff), Some(df)) = (&pf.dflash_feat, self.dflash.as_ref()) {
                    if let Some(idx) = df.cfg.target_layer_ids.iter().position(|&tl| tl == il) {
                        g.dflash_capture(&pf.slab, dff, &df.dfg, &df.dfm, ne, c.hc_n, t, idx, df.cfg.target_layer_ids.len())?;
                    }
                }
            }
            g.kick()?;
        }
        if let Some((pend, pnt)) = hc_pend.take() {
            g.hc_write(x, pend, at(l.inj), ne, c.hc_n, pnt, true)?;
        }
        if let Some((_, evslot, _)) = &ple_upload {
            self.ple_mark_prefill_read(*evslot)?;
        }
        if let Some((timer, cpu_time)) = pending_timing {
            self.cpu_frac = adjust_cpu_frac(self.cpu_frac, cpu_time, timer.elapsed()?);
        }
        if rows.is_some() {
            // A --device split: the next part takes the rows' hidden states as its input.
            let Some(nx) = self.next.as_deref_mut() else { return Ok(()) };
            let xs = self.gpu.get::<f32>(&self.pf.as_ref().unwrap().slab, 0, t * d)?;
            return nx.prefill_chunk(toks, Some((&xs, pe)), rows);
        }
        if fill && is_eagle {
            g.dtod(&pf.slab, 4 * (t - 1) * d, &self.x, 0, 4 * d)?;
            let (lh, slab_h, old_cur_g) = {
                let pf = self.pf.as_ref().unwrap();
                let eg = self.mtp.as_ref().unwrap().eagle.as_ref().unwrap();
                self.gpu.gemm_dense(&eg.fc, t, pf.feat.as_ref().unwrap().addr(), 3 * ne, pf.slab.addr() + 4 * l.h as u64, ne, 0)?;
                (l.h, pf.slab.addr() + 4 * l.h as u64, eg.cur_g.addr())
            };
            if self.pos > 0 {
                self.mtp_run(&toks[..1], old_cur_g, false)?;
            }
            let tm = self.tmax();
            for (off, ch) in toks[1..].chunks(tm).enumerate() {
                self.mtp_run(ch, slab_h + 4 * (off * tm * ne) as u64, false)?;
            }
            let pf = self.pf.as_ref().unwrap();
            let eg = self.mtp.as_ref().unwrap().eagle.as_ref().unwrap();
            self.gpu.dtod(&pf.slab, 4 * (lh + (t - 1) * ne), &eg.cur_g, 0, 4 * ne)?;
        } else if fill && hc_step {
            // A hyper-connection draft head runs after the chunk, as `step_all` runs it: the first token with the
            // stack before the chunk (row 0 of `x`), then the rest with the chunk's rows, TMAX at a time through `x`
            // so one recorded graph serves every block. Without it the head starts with no prompt and drafts poorly.
            if self.pos > 0 { self.mtp_run(&toks[..1], self.x.addr(), false)?; }
            let tm = self.tmax();
            for (off, ch) in toks[1..].chunks(tm).enumerate() {
                self.gpu.dtod(&self.pf.as_ref().unwrap().slab, 4 * off * tm * d, &self.x, 0, 4 * ch.len() * d)?;
                self.mtp_run(ch, self.x.addr(), false)?;
            }
            let pf = self.pf.as_ref().unwrap();
            self.gpu.dtod(&pf.slab, 4 * (t - 1) * d, &self.x, 0, 4 * d)?;
        } else {
            if let Some(mh) = self.mtp.as_mut().filter(|_| fill) { mh.pos += t; }
            // Row 0 of `x` gets the last hidden state (the draft head's layer above did it when it ran).
            if !fill { g.dtod(&pf.slab, 4 * (t - 1) * d, &self.x, 0, 4 * d)?; }
        }
        if let (Some(pf), Some(df)) = (&self.pf, &self.dflash)
            && let Some(dff) = &pf.dflash_feat
        {
            let g = &self.gpu;
            let (l, n, base) = (&pf.lay, pf.chunk, pf.slab.addr());
            let at = |o: usize| base + 4 * o as u64;
            let h = at(l.h);
            let dc = &df.cfg;
            let n_ids = dc.target_layer_ids.len();
            let (df_ne, df_nkv, df_hd, df_eps) = (dc.n_embd, dc.n_head_kv, dc.head_dim, dc.eps);
            let df_kv = df_nkv * df_hd;
            g.gemm_dense(&df.fc, t, dff.addr(), n_ids * ne, at(l.a), df_ne, 0)?;
            g.rms_norm(at(l.a), df_ne, df.hidden_norm.ptr, h, df_ne, df_ne, t, df_eps)?;
            g.put(&[df.pos as i32, 0], &df.ctx_step, 0)?;
            let (kraw, kk, vv) = (at(l.c), at(l.c + n * df_kv), at(l.c + 2 * n * df_kv));
            for (li, dl) in df.layers.iter().enumerate() {
                let first_act = if li == 0 { 0 } else { SAME_X };
                g.gemm_dense(&dl.k, t, h, df_ne, kraw, df_kv, first_act)?;
                g.gemm_dense(&dl.v, t, h, df_ne, vv, df_kv, SAME_X)?;
                g.rms_norm_rope_kv(
                    kraw, df_hd, dl.kn.ptr, kk,
                    df_hd, t * df_nkv, df_eps, df_nkv, dc.n_rot, df.ctx_step.addr(), dc.rope_base,
                    vv, dl.kc[self.cur].addr(), dl.vc[self.cur].addr(),
                )?;
            }
        }
        if let Some(df) = self.dflash.as_mut() {
            df.pos += t;
            df.pend_ctx = 0;
        }
        self.pos += toks.len();
        pp.mark(&*self.gpu, pf_prof::TAIL)?;
        if let Some(o) = out {
            let nrow = toks.len() * d;
            let slab = &self.pf.as_ref().unwrap().slab;
            match o.buf.as_mut() {
                Some(b) => {
                    let s = &mut b.f32s()[..nrow];
                    self.gpu.dtoh(slab, 0, unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr().cast::<u8>(), 4 * nrow) })?;
                }
                None => o.xs = self.gpu.get::<f32>(slab, 0, nrow)?,
            }
            (o.n, o.pe) = (nrow, pe.to_vec());
            pp.mark(&*self.gpu, pf_prof::OUT)?;
            pp.report(self.first, pos0, toks.len());
            return Ok(());
        }
        let Some(nx) = self.next.as_deref_mut() else { pp.report(self.first, pos0, toks.len()); return Ok(()) };
        (nx.rope_offset, nx.pf_mrope) = (self.rope_offset, self.pf_mrope.clone());
        let xs = self.gpu.get::<f32>(&self.pf.as_ref().unwrap().slab, 0, toks.len() * d)?;
        pp.mark(&*self.gpu, pf_prof::OUT)?;
        pp.report(self.first, pos0, toks.len());
        let r = nx.prefill_chunk(toks, Some((&xs, pe)), None);
        nx.pf_mrope = None;
        r
    }

    /// `step_rows` for up to `batch_cap` distinct slots, on the GEMM kernels of prefill: one decode step a row, each
    /// row reading and extending its own slot's KV. Faster than `step_rows` forwards from some row count up; its
    /// logits differ from theirs in the last bits (as prefill's do), so a greedy token at a near-tie can differ.
    pub fn step_batch(&mut self, rows: &[(usize, u32, bool)]) -> anyhow::Result<Vec<(u32, Vec<f32>)>> {
        // Exact modes (Pass 58): batched GEMM decode differs in last bits from per-slot steps;
        // decode each row through the step tree on its own slot instead.
        if self.exact_batched_sequential() {
            let mut out = Vec::with_capacity(rows.len());
            for &(s, tok, want) in rows {
                self.use_slot(s);
                let logits = self.step(tok)?;
                let next = crate::ops::argmax(&logits) as u32;
                out.push((next, if want { logits } else { Vec::new() }));
            }
            return Ok(out);
        }
        self.batch_rows(rows, true)
    }

    /// `step_batch` over up to `Batch::rows` rows, where adjacent rows of one slot take consecutive positions (K/V of
    /// every row is stored before attention reads it, and a row reads up to its own position). `all`: an answer for
    /// every row; else only for the rows that ask for logits (a prompt's last row), in row order.
    fn batch_rows(&mut self, rows: &[(usize, u32, bool)], all: bool) -> anyhow::Result<Vec<(u32, Vec<f32>)>> {
        let t = rows.len();
        // ponytail: the attention-only branch below has no dense rotation; no such file exists yet (Bonsai has GDN).
        anyhow::ensure!(!self.bt.as_ref().is_some_and(|b| b.dense) || !self.m.cfg.hadamard.as_ref().is_some_and(|r| r.dense), "step_batch: dense Hadamard needs recurrent layers");
        let pos: Vec<usize> = rows.iter().enumerate().map(|(r, &(s, ..))| *self.slot_pos(s) + rows[..r].iter().filter(|x| x.0 == s).count()).collect();
        let heads: Vec<usize> = (0..t).filter(|&r| all || rows[r].2).collect();
        // The batched forwards address K/V by position: a slot with a sliding window steps alone (`slot_shifted`).
        anyhow::ensure!(rows.iter().all(|r| !self.windowed(r.0)), "step_batch: a slot with a sliding K/V window");
        for (&(s, ..), &p) in rows.iter().zip(&pos) { self.kv_need(s, p + 1)?; }
        // Recurrent layers or experts: the layers of `prefill_chunk` in rows mode (`Batch::dense` is the forward below).
        if self.bt.as_ref().is_some_and(|b| !b.dense) {
            let bt = self.bt.as_ref().unwrap();
            anyhow::ensure!((1..=bt.rows).contains(&t) && heads.len() <= bt.cap && self.rope_offset == 0, "step_batch: {t} rows, {} answers", heads.len());
            if pos.iter().any(|&p| p >= self.ctx) { anyhow::bail!("context full ({} tokens; raise --ctx)", self.ctx); }
            // Every part of a --device split holds the positions and the cache table of its own layers.
            for q in self.parts() {
                let (g, bt) = (&q.gpu, q.bt.as_ref().unwrap());
                g.put(&pos.iter().flat_map(|&p| [p as i32, 0]).collect::<Vec<_>>(), &bt.step, 0)?;
                let mut table = vec![0u64; q.layers.len() * 2 * bt.rows];
                for (i, ly) in q.layers.iter().enumerate() {
                    let (a, b) = match &ly.mixer { Mixer::Attn { kc, vc, .. } => (kc, vc), Mixer::Delta { conv, s, .. } => (conv, s) };
                    for (r, &(sl, ..)) in rows.iter().enumerate() { table[(i * bt.rows + r) * 2..][..2].copy_from_slice(&[a[sl].addr(), b[sl].addr()]); }
                }
                g.put(&table, &bt.kvt, 0)?;
            }
            let splits = (pos.iter().max().unwrap() + 1).div_ceil(256).clamp(1, crate::backend::ATT_SPLITS);
            anyhow::ensure!(t * splits <= bt.cap * crate::backend::ATT_SPLITS, "step_batch: {t} rows at {splits} splits");
            let (toks, slots): (Vec<u32>, Vec<usize>) = rows.iter().map(|r| (r.1, r.0)).unzip();
            self.prefill_chunk(&toks, None, Some((&slots, splits)))?;
        }
        let res = {
            // The logits come from the last part of a --device split (only a model with recurrent layers or experts
            // splits here, so the dense forward below runs on one part).
            let tl = self.tail();
            let (Some(bt), Some(pf)) = (&tl.bt, &tl.pf) else { anyhow::bail!("step_batch: this model decodes with step_rows") };
            anyhow::ensure!((1..=bt.rows).contains(&t) && heads.len() <= bt.cap && self.rope_offset == 0, "step_batch: {t} rows, {} answers", heads.len());
            if pos.iter().any(|&p| p >= self.ctx) { anyhow::bail!("context full ({} tokens; raise --ctx)", self.ctx); }
            let c = &self.m.cfg;
            let (g, eps, ne, nvoc) = (&tl.gpu, c.eps, c.n_embd, c.n_vocab);
            let (hd, nh, nkv) = (c.head_dim, c.n_head, c.n_head_kv);
            let (kv, qs) = (nkv * hd, if c.q_gate { 2 * hd } else { hd });
            let base = pf.slab.addr();
            let at = |o: usize| base + 4 * o as u64;
            let (l, n, step) = (&pf.lay, pf.chunk, bt.step.addr());
            let (x, h) = (at(0), at(l.h));
            if bt.dense {
            g.put(&rows.iter().flat_map(|r| self.m.embed(r.1)).collect::<Vec<f32>>(), &pf.slab, 0)?;
            g.put(&pos.iter().flat_map(|&p| [p as i32, 0]).collect::<Vec<_>>(), &bt.step, 0)?;
            let mut table = vec![0u64; self.layers.len() * 2 * bt.rows];
            for (i, ly) in self.layers.iter().enumerate() {
                let Mixer::Attn { kc, vc, .. } = &ly.mixer else { unreachable!() };
                for (r, &(sl, ..)) in rows.iter().enumerate() { table[(i * bt.rows + r) * 2..][..2].copy_from_slice(&[kc[sl].addr(), vc[sl].addr()]); }
            }
            g.put(&table, &bt.kvt, 0)?;
            // The GQA kernel in every regime: with many rows the GPU is full of blocks already, so a head group takes
            // one block per 256 positions of the longest row (64 rows of 130 positions, 36 layers of Qwen3-4B on a
            // 3060: 17 ms with the splits of `step_rows`, 3.5 ms so).
            let splits = (pos.iter().max().unwrap() + 1).div_ceil(256).clamp(1, crate::backend::ATT_SPLITS);
            anyhow::ensure!(t * splits <= bt.cap * crate::backend::ATT_SPLITS, "step_batch: {t} rows at {splits} splits");
            let (kraw, kk, vv) = (at(l.c), at(l.c + n * kv), at(l.c + 2 * n * kv));
            for (i, ly) in self.layers.iter().enumerate() {
                let (Mixer::Attn { q, k, v, qn, kn, o, sink, .. }, Ffn::Dense { gate, up, down }) = (&ly.mixer, &ly.ffn) else { unreachable!() };
                let (qn, kn) = (qn.as_ref().context("missing Q normalization")?, kn.as_ref().context("missing K normalization")?);
                let kvt = bt.kvt.addr() + (8 * i * 2 * bt.rows) as u64;
                g.rms_norm(x, ne, ly.attn_norm.as_ref().unwrap().ptr, h, ne, ne, t, eps)?;
                g.gemm_dense(q, t, h, ne, at(l.a), nh * qs, BATCHED)?;
                g.gemm_dense(k, t, h, ne, kraw, kv, SAME_X | BATCHED)?;
                g.gemm_dense(v, t, h, ne, vv, kv, SAME_X | BATCHED)?;
                let win = c.swa.get(self.first + i).copied().unwrap_or(false).then_some(c.n_swa).unwrap_or(0);
                g.rms_norm_rope_qk_rows(at(l.a), qs, qn.ptr, at(l.b), nh, kraw, kn.ptr, kk, nkv, hd, eps, c.n_rot, step, c.rope_base, vv, kvt, t)?;
                g.attn_rows(at(l.b), if c.q_gate { at(l.a) } else { 0 }, at(l.d), bt.attp.addr(), step, nh, nkv, hd, 1.0 / (hd as f32).sqrt(), t,
                            sink.as_ref().map_or(0, |s| s.ptr), win, kvt, splits)?;
                g.gemm_dense(o, t, at(l.d), nh * hd, x, ne, 2 | BATCHED)?;
                g.rms_norm(x, ne, ly.post_norm.as_ref().unwrap().ptr, h, ne, ne, t, eps)?;
                g.gemm_dense(gate, t, h, ne, at(l.ge), c.n_ff, BATCHED)?;
                g.gemm_dense(up, t, h, ne, at(l.ge), c.n_ff, 1 | SAME_X | BATCHED)?;
                g.gemm_dense(down, t, at(l.ge), c.n_ff, x, ne, 2 | BATCHED)?;
                g.kick()?;
            }
            }
            // Region a, not h: the next forward's first GEMM reads h, and the backend may keep the quantized rows of
            // the last GEMM input by its address.
            let (on, nr) = (tl.output_norm.as_ref().unwrap().ptr, heads.len());
            if nr == 0 { vec![] } else {
            if all { g.rms_norm(x, ne, on, at(l.a), ne, ne, t, eps)?; }
            else { for (j, &r) in heads.iter().enumerate() { g.rms_norm(at(r * ne), ne, on, at(l.a + j * ne), ne, ne, 1, eps)?; } }
            let hx = tl.dense_head(at(l.a), nr)?;
            g.gemm_dense(tl.output.as_ref().unwrap(), nr, hx, ne, bt.logits.addr(), nvoc, BATCHED)?;
            g.argmax_rows(bt.logits.addr(), nvoc, nr, bt.amax.addr())?;
            let am = g.get::<i32>(&bt.amax, 0, nr)?;
            heads.iter().zip(am).enumerate()
                .map(|(j, (&r, tk))| Ok((tk as u32, if rows[r].2 { g.get::<f32>(&bt.logits, j * nvoc, nvoc)? } else { vec![] })))
                .collect::<anyhow::Result<Vec<_>>>()?
            }
        };
        let mut q = Some(&mut *self);
        while let Some(p) = q {
            for &(s, ..) in rows { *p.slot_pos(s) += 1; }
            p.row_tokens += t;
            p.after_experts(t, p.row_tokens)?;
            q = p.next.as_deref_mut();
        }
        Ok(res)
    }
}

#[cfg(test)]
mod tests {
    use super::{GpuModel, pack_expert_rows, split_cpu_experts};
    use crate::backend::{Backend, Buf, GpuTensor};
    use crate::gguf::Gguf;
    use crate::model::Model;
    use crate::quant::GgmlType;
    use std::sync::atomic::{AtomicU64, Ordering};

    #[test]
    fn bounded_file_prefetch_enqueues_and_completes_on_pread_path() {
        assert!(*super::PF_STAGE_PREFETCH, "bounded file-backed prefetch must default ON");
        let dir = std::env::temp_dir().join(format!("rs-pf-pread-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("weights.bin");
        std::fs::write(&path, vec![0x5au8; 256 * 1024]).unwrap();
        let jobs: Vec<super::PfPreadJob> = vec![
            (path.clone(), 0, 64 * 1024),
            (path.clone(), 128 * 1024, 64 * 1024),
        ];
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let before = super::pf_fix_counters();
        let (tok, enq) = super::pf_pread_enqueue(jobs.clone()).expect("default-on prefetch enqueues");
        assert_eq!(enq, 128 * 1024);
        assert!(tok.wait(std::time::Duration::from_secs(5)));
        let after = super::pf_fix_counters();
        assert!(after.pf_prefetch_enq_bytes >= before.pf_prefetch_enq_bytes + enq);
        assert_eq!(after.stage_prefetch_enq, before.stage_prefetch_enq + 1);
        assert_eq!(after.pf_prefetch_drop_bytes, before.pf_prefetch_drop_bytes);
        let ahead: Vec<(std::path::PathBuf, u64, u64)> = vec![
            (path.clone(), 0, 32 * 1024),
            (path.clone(), 96 * 1024, 64 * 1024),
        ];
        assert_eq!(super::pf_overlap_bytes(&jobs, &ahead), 64 * 1024);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn prefill_direct_ring_is_bounded_and_avoids_double_read() {
        let dir = std::env::temp_dir().join(format!("rs-pf-ring-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ring.bin");
        let slot_bytes = 64 * 1024;
        let slots = 4;
        let data: Vec<u8> = (0..(slots * slot_bytes)).map(|i| (i as u8).wrapping_mul(37)).collect();
        std::fs::write(&path, &data).unwrap();
        let ring = crate::expert_cache::PfRing::with_slots(None, slots, slot_bytes).unwrap();
        let seqs: Vec<_> = (0..slots).map(|_| ring.reserve()).collect();
        let held: Vec<_> = seqs.iter().map(|&s| ring.take_slot(s).unwrap().unwrap()).collect();
        let probe_ring = ring.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        let waiter = std::thread::spawn(move || {
            let s = probe_ring.reserve();
            let got = probe_ring.take_slot(s).map(|slot| {
                if let Some((idx, guard)) = slot { drop(guard); probe_ring.recycle(idx, false); }
            }).is_ok();
            let _ = tx.send(got);
        });
        assert!(rx.recv_timeout(std::time::Duration::from_millis(80)).is_err(), "ring must bound outstanding slots");
        for (idx, guard) in held { drop(guard); ring.recycle(idx, false); }
        for _ in 0..slots {
            let (_, idx, guard) = ring.take_inline_slot().unwrap();
            drop(guard);
            ring.recycle(idx, false);
        }
        assert!(rx.recv_timeout(std::time::Duration::from_secs(2)).unwrap_or(false));
        waiter.join().unwrap();
        let (_, idx, guard) = ring.take_inline_slot().unwrap();
        drop(guard);
        ring.recycle(idx, false);
        let f = std::fs::File::open(&path).unwrap();
        for i in 0..slots {
            let seq = ring.reserve();
            let (idx, mut guard) = ring.take_slot(seq).unwrap().unwrap();
            let off = (i * slot_bytes) as u64;
            super::pf_pread_into(&f, off, &mut guard.as_mut_buf()[..slot_bytes]).unwrap();
            drop(guard);
            ring.publish(seq, (path.clone(), off, slot_bytes), idx);
        }
        let g = StubBackend::new_concrete();
        let staging = g.alloc(data.len()).unwrap();
        let mut stage = super::DmaStage::new();
        stage.attach_pf_ring(ring);
        stage.copy_file(&g, &data, Some(&path), 0, &staging, 0).unwrap();
        stage.join(&g).unwrap();
        let (hits, misses, pread_bytes, pread_calls) = stage.pf_ring_stats();
        assert_eq!(hits, data.len() as u64);
        assert_eq!(misses, 0);
        assert_eq!(pread_bytes, 0);
        assert_eq!(pread_calls, 0);
        let copies = g.copies.lock().unwrap();
        for i in 0..slots {
            let want = &data[i * slot_bytes..(i + 1) * slot_bytes];
            assert!(copies.iter().any(|(b, a, o)| *a == staging.addr() && *o == i * slot_bytes && b.as_slice() == want));
        }
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn prefill_ring_worker_consumer_terminates_under_backpressure() {
        let ring = crate::expert_cache::PfRing::with_slots(None, 2, 4096).unwrap();
        let path = std::path::PathBuf::from("backpressure.bin");
        let total = 48u64;
        let queue: std::sync::Arc<(std::sync::Mutex<std::collections::VecDeque<u64>>, std::sync::Condvar)> =
            std::sync::Arc::new((std::sync::Mutex::new((0..total).collect()), std::sync::Condvar::new()));
        let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let producers: Vec<_> = (0..3).map(|_| {
            let (r, p, q, d) = (ring.clone(), path.clone(), queue.clone(), done.clone());
            std::thread::spawn(move || loop {
                let (i, seq) = {
                    let (lock, cv) = &*q;
                    let mut st = lock.lock().unwrap_or_else(|e| e.into_inner());
                    while st.is_empty() && !d.load(std::sync::atomic::Ordering::Acquire) {
                        st = cv.wait(st).unwrap_or_else(|e| e.into_inner());
                    }
                    let Some(i) = st.pop_front() else { break; };
                    if st.is_empty() { d.store(true, std::sync::atomic::Ordering::Release); }
                    cv.notify_all();
                    (i, r.reserve())
                };
                let off = i * 4096;
                let (idx, mut guard) = r.take_slot(seq).unwrap().unwrap();
                guard.as_mut_buf()[..4096].fill((off & 0xff) as u8);
                drop(guard);
                r.publish(seq, (p.clone(), off, 4096), idx);
            })
        }).collect();
        let r = ring.clone();
        let consumer = std::thread::spawn(move || {
            for i in 0..total {
                let off = i * 4096;
                let (idx, guard) = loop {
                    if let Some(hit) = r.take_ready(&(path.clone(), off, 4096), std::time::Duration::from_millis(200)) { break hit; }
                    std::thread::yield_now();
                };
                assert_eq!(guard.as_buf()[0], (off & 0xff) as u8);
                drop(guard);
                r.recycle(idx, false);
            }
        });
        let done = std::sync::mpsc::channel();
        let waiter = std::thread::spawn(move || {
            for p in producers { p.join().unwrap(); }
            consumer.join().unwrap();
            let _ = done.0.send(());
        });
        assert!(done.1.recv_timeout(std::time::Duration::from_secs(10)).is_ok(), "ring producer/consumer deadlocked");
        waiter.join().unwrap();
    }

    #[test]
    fn prefill_workers_and_consumer_drain_multigroup_under_backpressure() {
        let dir = std::env::temp_dir().join(format!("rs-pf-multigroup-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("groups.bin");
        let slot = 4096usize;
        let groups = 6usize;
        let chunks_per_group = 5usize;
        let total = groups * chunks_per_group * slot;
        let data: Vec<u8> = (0..total).map(|i| (i as u8).wrapping_mul(31)).collect();
        std::fs::write(&path, &data).unwrap();
        let ring = crate::expert_cache::PfRing::with_slots(None, 4, slot).unwrap();
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        *super::PF_RING.write().unwrap_or_else(|e| e.into_inner()) = Some(ring.clone());
        let used0 = super::PF_STAGE_PREFETCH_USED_BYTES.load(Ordering::Relaxed);
        let timeout0 = super::PF_STAGE_PREFETCH_TIMEOUT_BYTES.load(Ordering::Relaxed);
        let mut stage = super::DmaStage::new();
        stage.attach_pf_ring(ring);
        let g = StubBackend::new_concrete();
        for gi in 0..groups {
            let off0 = (gi * chunks_per_group * slot) as u64;
            let len = chunks_per_group * slot;
            let (tok, enq) = super::pf_pread_enqueue(vec![(path.clone(), off0, len)]).unwrap();
            assert_eq!(enq, len as u64);
            let want = &data[off0 as usize..off0 as usize + len];
            let dst = g.alloc(len).unwrap();
            stage.copy_file(&g, want, Some(&path), off0, &dst, 0).unwrap();
            stage.join(&g).unwrap();
            let copies = g.copies.lock().unwrap();
            for c in 0..chunks_per_group {
                let w = &want[c * slot..(c + 1) * slot];
                assert!(copies.iter().any(|(b, a, o)| *a == dst.addr() && *o == c * slot && b.as_slice() == w));
            }
            drop(tok);
        }
        let (hits, misses, pread_bytes, pread_calls) = stage.pf_ring_stats();
        assert_eq!(hits, total as u64);
        assert_eq!(misses, 0);
        assert_eq!(pread_bytes, 0);
        assert_eq!(pread_calls, 0);
        assert_eq!(super::PF_STAGE_PREFETCH_USED_BYTES.load(Ordering::Relaxed) - used0, hits);
        assert_eq!(super::PF_STAGE_PREFETCH_TIMEOUT_BYTES.load(Ordering::Relaxed), timeout0);
        *super::PF_RING.write().unwrap_or_else(|e| e.into_inner()) = None;
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prefill_group_deadline_bounds_aggregate_wait() {
        let dir = std::env::temp_dir().join(format!("rs-pf-deadline-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("deadline.bin");
        let slot = 4096usize;
        let chunks = 6usize;
        let data: Vec<u8> = (0..(chunks * slot)).map(|i| (i as u8).wrapping_mul(17)).collect();
        std::fs::write(&path, &data).unwrap();
        let ring = crate::expert_cache::PfRing::with_slots(None, 2, slot).unwrap();
        let g = StubBackend::new_concrete();
        let staging = g.alloc(data.len()).unwrap();
        let mut stage = super::DmaStage::new();
        stage.attach_pf_ring(ring);
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let used0 = super::PF_STAGE_PREFETCH_USED_BYTES.load(Ordering::Relaxed);
        let timeout0 = super::PF_STAGE_PREFETCH_TIMEOUT_BYTES.load(Ordering::Relaxed);
        stage.set_pf_deadline(Some(std::time::Instant::now() + std::time::Duration::from_millis(30)));
        let t0 = std::time::Instant::now();
        stage.copy_file(&g, &data, Some(&path), 0, &staging, 0).unwrap();
        stage.join(&g).unwrap();
        let elapsed = t0.elapsed();
        assert!(elapsed >= std::time::Duration::from_millis(25), "deadline not honored: {elapsed:?}");
        assert!(elapsed < std::time::Duration::from_millis(180), "aggregate wait not bounded: {elapsed:?}");
        assert_eq!(super::PF_STAGE_PREFETCH_USED_BYTES.load(Ordering::Relaxed), used0);
        assert_eq!(super::PF_STAGE_PREFETCH_TIMEOUT_BYTES.load(Ordering::Relaxed) - timeout0, data.len() as u64);
        let copies = g.copies.lock().unwrap();
        for c in 0..chunks {
            let want = &data[c * slot..(c + 1) * slot];
            assert!(copies.iter().any(|(b, a, o)| *a == staging.addr() && *o == c * slot && b.as_slice() == want));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn early_stage_budget_invariants() {
        let groups = super::stage_groups();
        let staging = groups * super::stage_section_bytes(&[1 << 20; 3], [None; 3]);
        let budget = *super::PF_EARLY_BUDGET_BYTES;
        assert!(budget <= 512 << 20);
        assert!(!*super::PF_EARLY, "early staging must default OFF");
        assert!(!*super::PF_AHEAD, "layer-ahead speculation must default OFF");
        for per_expert in [0u64, 1, 1 << 20, 9 << 20, 64 << 20, 1 << 30] {
            let cap = super::pf_early_expert_cap(per_expert, staging, budget, groups);
            assert!(cap <= groups * super::STAGE);
            assert!(cap as u64 * per_expert <= staging as u64);
            assert!(cap as u64 * per_expert <= budget);
            if per_expert == 0 || budget < per_expert {
                assert_eq!(cap, 0, "budget below one expert must stage nothing");
            }
        }
        assert_eq!(super::pf_early_expert_cap(8 << 20, staging, 4 << 20, groups), 0);
        assert!(super::pf_early_expert_cap(8 << 20, staging, 64 << 20, groups) > 0);
    }

    #[test]
    fn stage_pace_bucket_bounds_burst_and_killswitch_inert() {
        let rate = 512.0 * 1024.0 * 1024.0;
        let cap = 256.0 * 1024.0 * 1024.0;
        let batch = 128u64 << 20;
        let total = 50u64 << 30;
        let (hi_rate, hi_cap) = super::stage_pace_params(true, Some(22 << 30), 2048 << 20);
        assert_eq!(hi_rate, rate);
        assert_eq!(hi_cap, cap);

        let mut tokens = cap;
        let mut finish_ms = 0u64;
        let mut now_ms = 0u64;
        let mut cumulative = 0u64;
        let mut touched: Vec<(u64, u64)> = Vec::new();
        while cumulative < total {
            let b = batch.min(total - cumulative);
            let (sleep_ms, next_tokens, next_finish) =
                super::stage_pace_bucket(tokens, finish_ms, now_ms, b, rate, cap);
            now_ms += sleep_ms;
            tokens = next_tokens;
            finish_ms = next_finish;
            cumulative += b;
            touched.push((now_ms, cumulative));
        }
        let mut max_window = 0u64;
        for i in 0..touched.len() {
            let (t0, _) = touched[i];
            let before = if i == 0 { 0 } else { touched[i - 1].1 };
            let mut after = before;
            for &(tj, cj) in &touched[i..] {
                if tj <= t0 + 2000 { after = cj; } else { break; }
            }
            max_window = max_window.max(after - before);
        }
        assert!(max_window <= (2u64 << 30), "2 s burn {max_window} exceeds 2 GiB");
        assert!(now_ms >= (total as f64 / rate * 1000.0) as u64 - 1000, "50 GiB finished too fast: {now_ms}ms");

        let (k_rate, k_cap) = super::stage_pace_params(false, Some(22 << 30), 2048 << 20);
        assert!(!k_rate.is_finite());
        let (sleep_ms, after_tokens, after_finish) =
            super::stage_pace_bucket(cap, 0, 0, batch, k_rate, k_cap);
        assert_eq!(sleep_ms, 0);
        assert_eq!(after_tokens, cap);
        assert_eq!(after_finish, 0);
        let (sleep_ms, _, _) = super::stage_pace_bucket(cap, 0, 0, total, 0.0, cap);
        assert_eq!(sleep_ms, 0);
    }

    struct StubBackend {
        next_addr: AtomicU64,
        copies: std::sync::Mutex<Vec<(Vec<u8>, u64, usize)>>,
    }

    impl StubBackend {
        fn new_concrete() -> Self {
            StubBackend { next_addr: AtomicU64::new(0x1000), copies: std::sync::Mutex::new(Vec::new()) }
        }
        fn new() -> Box<dyn Backend> {
            Box::new(Self::new_concrete())
        }
    }

    impl Backend for StubBackend {
        fn name(&self) -> &'static str { "stub" }
        fn device(&self) -> String { "stub".into() }
        fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> {
            let len = bytes.max(1);
            let addr = self.next_addr.fetch_add((len as u64).next_multiple_of(256), Ordering::Relaxed);
            Ok(Buf::new(addr, len, ()))
        }
        fn htod(&self, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()> {
            self.copies.lock().unwrap().push((src.to_vec(), dst.addr(), off));
            Ok(())
        }
        fn dtoh(&self, _src: &Buf, _off: usize, dst: &mut [u8]) -> anyhow::Result<()> { dst.fill(0); Ok(()) }
        fn dtod(&self, src: &Buf, src_off: usize, dst: &Buf, dst_off: usize, bytes: usize) -> anyhow::Result<()> {
            anyhow::ensure!(bytes > 0, "dtod: zero bytes");
            anyhow::ensure!(src_off + bytes <= src.len() && dst_off + bytes <= dst.len(), "dtod: {bytes} bytes out of range");
            Ok(())
        }
        fn memset(&self, _dst: &Buf) -> anyhow::Result<()> { Ok(()) }
        fn mem_info(&self) -> anyhow::Result<(usize, usize)> { Ok((4 << 30, 8 << 30)) }
        fn sync(&self) -> anyhow::Result<()> { Ok(()) }
        fn graph(&self, _key: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { f() }
        fn host_mailbox(&self, words: usize) -> anyhow::Result<(Buf, *mut u32)> {
            let mut v = vec![0u32; words.max(1)].into_boxed_slice();
            let ptr = v.as_mut_ptr();
            let addr = self.next_addr.fetch_add(((words.max(1) * 4) as u64).next_multiple_of(256), Ordering::Relaxed);
            Ok((Buf::new(addr, words.max(1) * 4, v), ptr))
        }
        fn kv_words(&self, n: usize, _hd: usize) -> usize { n }
        fn kv_rows(&self) -> bool { true }
        fn rms_norm_rope_qk_rows(&self, _q: u64, _qs: usize, _qw: u64, _qo: u64, _nh: usize, _k: u64, _kw: u64, _ko: u64, _nkv: usize, _hd: usize, _eps: f32, _nr: usize, _step: u64, _base: f32, _v: u64, _kvt: u64, _nt: usize) -> anyhow::Result<()> { Ok(()) }
        fn attn_rows(&self, _q: u64, _qg: u64, _out: u64, _part: u64, _step: u64, _nh: usize, _nkv: usize, _hd: usize, _scale: f32, _nt: usize, _sink: u64, _win: usize, _kvt: u64, _splits: usize) -> anyhow::Result<()> { Ok(()) }
        fn gemm(&self, _ty: GgmlType, _r: usize, _c: usize, _t: u64, _nt: usize, _x: u64, _xs: usize, _nx: usize, _xr: u64, _y: u64, _ys: usize, _act: i32) -> anyhow::Result<()> { Ok(()) }
        fn int8_gemm(&self, _ty: GgmlType) -> bool { false }
        fn gemm_dense(&self, _w: &GpuTensor, n: usize, _x: u64, _xs: usize, _y: u64, _ys: usize, _act: i32) -> anyhow::Result<()> {
            anyhow::ensure!(n > 0, "launch gemm_dense: zero rows");
            Ok(())
        }
        fn gemv(&self, _w: &GpuTensor, _x: u64, _y: u64) -> anyhow::Result<()> { Ok(()) }
        fn gemvn(&self, _w: &GpuTensor, _x: u64, _xs: usize, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> { Ok(()) }
        fn gemvq(&self, _w: &GpuTensor, _x: u64, _xs: usize, _xq: u64, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> { Ok(()) }
        fn moe_gemv(&self, _ty: GgmlType, _r: usize, _c: usize, _w: u64, _s: usize, _ids: u64, _k: usize, _x: u64, _xs: usize, _xg: usize, _y: u64, _pair: Option<(i64, i64)>, _xq: u64) -> anyhow::Result<()> { Ok(()) }
        fn dequant(&self, _w: &GpuTensor, _r: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
        fn quant_xq(&self, _x: u64, _xs: usize, _n: usize, _nt: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
        fn rms_norm(&self, _x: u64, _xs: usize, _w: u64, _out: u64, _os: usize, _n: usize, r: usize, _eps: f32) -> anyhow::Result<()> {
            anyhow::ensure!(r > 0, "launch rms_norm: zero rows");
            Ok(())
        }
        fn rms_norm_q(&self, _x: u64, _xs: usize, _w: u64, _out: u64, _os: usize, _n: usize, r: usize, _eps: f32, _xq: u64, _res: u64) -> anyhow::Result<()> {
            anyhow::ensure!(r > 0, "launch rms_norm: zero rows");
            Ok(())
        }
        fn hc_silu(&self, _x: u64, _sc: f32, n: usize) -> anyhow::Result<()> {
            anyhow::ensure!(n > 0, "launch hc_silu: zero elements");
            Ok(())
        }
        fn hc_mix(&self, _xn: u64, _g: u64, _out: u64, _n: usize, _hc: usize, nt: usize) -> anyhow::Result<()> {
            anyhow::ensure!(nt > 0, "launch hc_mix: zero rows");
            Ok(())
        }
        fn hc_write(&self, _r: u64, _out: u64, _inj: u64, _n: usize, _hc: usize, nt: usize, _clear: bool) -> anyhow::Result<()> {
            anyhow::ensure!(nt > 0, "launch hc_write: zero rows");
            Ok(())
        }
        fn argmax_rows(&self, _x: u64, _n: usize, _r: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
        fn l2_norm(&self, _x: u64, _n: usize, _p: usize, _s: usize, _r: usize, _eps: f32) -> anyhow::Result<()> { Ok(()) }
        fn rope_pairs(&self, _x: u64, _s: usize, _h: usize, _p: usize, _nr: usize, _step: u64, _base: f32, _lo: usize, _hi: usize) -> anyhow::Result<()> { Ok(()) }
        fn rms_norm_rope_kv(&self, _x: u64, _xs: usize, _w: u64, _out: u64, _n: usize, _r: usize, _eps: f32, _p: usize, _nr: usize, _step: u64, _base: f32, _v: u64, _kc: u64, _vc: u64) -> anyhow::Result<()> { Ok(()) }
        fn add(&self, _x: u64, _y: u64, _n: usize) -> anyhow::Result<()> { Ok(()) }
        fn swiglu(&self, _g: u64, _u: u64, _n: usize) -> anyhow::Result<()> { Ok(()) }
        fn ssm_gates(&self, _b: u64, _g: u64, _d: u64, _a: u64, _n: usize, _nv: usize) -> anyhow::Result<()> { Ok(()) }
        fn conv_silu(&self, _qkv: u64, _st: u64, _w: u64, _y: u64, _ch: usize, _kw: usize, _nn: usize, _eps: f32) -> anyhow::Result<()> { Ok(()) }
        fn deltanet(&self, _y: u64, _s: u64, _b: u64, _g: u64, _d: u64, _a: u64, _o: u64, _nk: usize, _nv: usize, _i: bool, _dk: usize, _dv: usize, _sc: f32, _t: usize, _ych: usize, _snap: u64, _nsnap: usize) -> anyhow::Result<()> { Ok(()) }
        fn conv_seq(&self, _qkv: u64, _st: u64, _w: u64, _y: u64, _ch: usize, _kw: usize, _t: usize, _snap: u64, _nsnap: usize) -> anyhow::Result<()> { Ok(()) }
        fn dflash2_conv(&self, _x: u64, _dw: u64, _base: u64, _out: u64, _h: usize, _gs: usize, _k: usize, _t: usize, _part: usize) -> anyhow::Result<()> { Ok(()) }
        fn attn_prefill_m(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _out: u64, _step: u64, _t: usize, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _qm: u64, _mw: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { Ok(()) }
        fn moe_combine_seq(&self, _x: u64, _ye: u64, _wts: u64, _inv: u64, _k: usize, _sh: u64, _sg: u64, _n: usize, _t: usize) -> anyhow::Result<()> { Ok(()) }
        fn norm_gate(&self, _o: u64, _w: u64, _z: u64, _n: usize, _h: usize, _eps: f32) -> anyhow::Result<()> { Ok(()) }
        fn kv_store(&self, _k: u64, _v: u64, _kc: u64, _vc: u64, _n: usize, _t: usize, _step: u64, _hd: usize) -> anyhow::Result<()> { Ok(()) }
        fn attn_decode_gq(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _out: u64, _part: u64, _step: u64, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _gq: i32, _nt: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { Ok(()) }
        fn router_topk(&self, _p: u64, _n: usize, _k: usize, _es: f32, _ids: u64, _wts: u64, _t: usize, _sig: bool) -> anyhow::Result<()> { Ok(()) }
        fn moe_route(&self, _p: u64, _n: usize, _k: usize, _es: f32, _tbl: u64, _ids: u64, _wts: u64, _sl: u64, _wh: u64, _h: u64, _mb: u64, _nh: usize, _ho: usize, _step: u64, _t: usize, _pid: u64, _sig: bool, _hid: u64, _hmin: i32) -> anyhow::Result<()> { Ok(()) }
        fn moe_combine(&self, _x: u64, _ye: u64, _w: u64, _k: usize, _sh: u64, _sg: u64, _mb: u64, _yo: usize, _cap: usize, _step: u64, _sl: u64, _n: usize, _t: usize) -> anyhow::Result<()> { Ok(()) }
    }

    /// Prefill staged upload through the pread bounce ring must land byte-identical Q4 and KLSB
    /// rec/idx bytes at the staging offsets, using the same `(path, file_off)` derivation as fill.
    /// The capturing stub backend records every `htod`, so no CUDA device is needed.
    #[test]
    fn stage_group_upload_pread_ring_lands_exact_bytes() {
        let dir = std::env::temp_dir().join(format!("strata_pf_stage_pread_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (gguf_path, klsb_path) = write_synthetic_klsb_moe_gguf(&dir, "pread");
        let mut gg = Gguf::open_plain(&gguf_path).unwrap();
        gg.attach_klsb(&klsb_path).unwrap();
        let m = Model::load(&gg).unwrap();
        let g = StubBackend::new_concrete();
        let cache = crate::expert_cache::ExpertCache::new(&m, &g, 64 << 20, 0, 0..1).unwrap();
        let lx = cache.layer(0).unwrap();
        let mats = lx.mats;
        let (needs, sides) = super::source_sides(&m, 0);
        let (stage_idx, stage_rec) = super::stage_side_layout(&mats, sides);
        let staging = g.alloc(super::stage_section_bytes(&mats.map(|m| m.bytes), sides) * super::stage_groups()).unwrap();
        let mut stage = super::DmaStage::new();
        stage.mark(&g).unwrap();
        let grp = [(2usize, 0usize), (3, 1)];
        super::stage_group_upload(&g, &m, 0, &mats, &grp, 0, &staging, &stage_idx, &stage_rec, &mut stage).unwrap();
        stage.join(&g).unwrap();
        let copies = g.copies.lock().unwrap();
        let has = |off: usize, want: &[u8]| {
            copies.iter().any(|(b, addr, o)| *addr == staging.addr() && *o == off && b.as_slice() == want)
        };
        for (mi, name) in super::MATS.iter().enumerate() {
            let mat = mats[mi];
            let whole = m.w.layer(0, name).unwrap();
            let q4 = &whole.data[2 * mat.bytes..4 * mat.bytes];
            assert!(has(super::STAGE * mat.off, q4), "Q4 run for {name} did not land byte-identically");
            let Some((idx_bytes, rec_cap, _)) = needs[mi] else { continue };
            let ks = m.klsb_slice(&whole).unwrap();
            let blocks_per = (mat.rows as u64 * mat.cols as u64) / 256;
            let rec_s = ks.klsb.rec_slice(ks.entry).unwrap();
            for &(e, pos) in &grp {
                let (rec_start, rec_end, idx_buf) =
                    crate::expert_cache::klsb_validated_upload(&ks, e as u64 * blocks_per, blocks_per).unwrap();
                assert!(has(stage_rec[mi] + pos * rec_cap, &rec_s[rec_start..rec_end]),
                    "KLSB rec for {name} expert {e} did not land byte-identically");
                assert!(has(stage_idx[mi] + pos * idx_bytes, &idx_buf),
                    "KLSB idx for {name} expert {e} did not land byte-identically");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn group_copy_file_jobs_match_consumer_copy_file_calls_exactly() {
        let dir = std::env::temp_dir().join(format!("strata_pf_jobs_align_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (gguf_path, klsb_path) = write_synthetic_klsb_moe_gguf(&dir, "align");
        let mut gg = Gguf::open_plain(&gguf_path).unwrap();
        gg.attach_klsb(&klsb_path).unwrap();
        let m = Model::load(&gg).unwrap();
        let g = StubBackend::new_concrete();
        let cache = crate::expert_cache::ExpertCache::new(&m, &g, 64 << 20, 0, 0..1).unwrap();
        let lx = cache.layer(0).unwrap();
        let mats = lx.mats;
        let (needs, sides) = super::source_sides(&m, 0);
        let (stage_idx, stage_rec) = super::stage_side_layout(&mats, sides);
        let staging = g.alloc(super::stage_section_bytes(&mats.map(|m| m.bytes), sides) * super::stage_groups()).unwrap();
        let log = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut stage = super::DmaStage::new();
        stage.read_log = Some(log.clone());
        let grp = vec![(0usize, 1usize), (1, 2), (2, 3), (3, 0)];
        let jobs = super::group_copy_file_jobs(&m, 0, &mats, &grp, &needs);
        stage.mark(&g).unwrap();
        super::stage_group_upload(&g, &m, 0, &mats, &grp, 0, &staging, &stage_idx, &stage_rec, &mut stage).unwrap();
        stage.join(&g).unwrap();
        let actual = log.lock().unwrap().clone();
        assert!(!jobs.is_empty(), "producer must emit jobs");
        assert_eq!(jobs, actual, "producer (path, file_off, len) sequence must equal consumer copy_file sequence exactly");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn multi_chunk_stage_cache_reads_each_distinct_expert_once_exactly() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::expert_cache::pf_stage_cache_reset();
        let dir = std::env::temp_dir().join(format!("strata_pf_multichunk_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (gguf_path, klsb_path) = write_synthetic_klsb_moe_gguf(&dir, "multichunk");
        let mut gg = Gguf::open_plain(&gguf_path).unwrap();
        gg.attach_klsb(&klsb_path).unwrap();
        let m = Model::load(&gg).unwrap();
        let g = StubBackend::new_concrete();
        let cache = crate::expert_cache::ExpertCache::new(&m, &g, 64 << 20, 0, 0..1).unwrap();
        let lx = cache.layer(0).unwrap();
        let mats = lx.mats;
        let (needs, sides) = super::source_sides(&m, 0);
        let (stage_idx, stage_rec) = super::stage_side_layout(&mats, sides);
        let staging = g.alloc(super::stage_section_bytes(&mats.map(|m| m.bytes), sides) * super::stage_groups()).unwrap();
        let mut stage = super::DmaStage::new();
        stage.mark(&g).unwrap();
        let enq_before = super::pf_fix_counters().pf_prefetch_enq_bytes;
        let chunks: [Vec<(usize, usize)>; 3] = [
            vec![(0, 0), (1, 1)],
            vec![(1, 0), (0, 1)],
            vec![(0, 1), (1, 0)],
        ];
        let mut cold_bytes = 0u64;
        for (ci, grp) in chunks.iter().enumerate() {
            let jobs = super::group_copy_file_jobs(&m, 0, &mats, grp, &needs);
            let bytes: u64 = jobs.iter().map(|&(_, _, n)| n as u64).sum();
            if ci == 0 { cold_bytes = bytes; }
            let _ = super::pf_pread_enqueue(jobs);
            g.copies.lock().unwrap().clear();
            super::stage_group_upload(&g, &m, 0, &mats, grp, 0, &staging, &stage_idx, &stage_rec, &mut stage).unwrap();
            stage.join(&g).unwrap();
            let copies = g.copies.lock().unwrap();
            let mut landed = vec![0u8; staging.len()];
            for (b, addr, o) in copies.iter() {
                if *addr == staging.addr() {
                    landed[*o..*o + b.len()].copy_from_slice(b.as_slice());
                }
            }
            for (mi, name) in super::MATS.iter().enumerate() {
                let mat = mats[mi];
                let whole = m.w.layer(0, name).unwrap();
                for &(e, pos) in grp {
                    let q4 = &whole.data[e * mat.bytes..(e + 1) * mat.bytes];
                    let at = super::STAGE * mat.off + pos * mat.bytes;
                    assert_eq!(&landed[at..at + q4.len()], q4, "chunk {ci}: Q4 for {name} e={e} did not land byte-identically");
                    let Some((idx_bytes, rec_cap, _)) = needs[mi] else { continue };
                    let ks = m.klsb_slice(&whole).unwrap();
                    let blocks_per = (mat.rows as u64 * mat.cols as u64) / 256;
                    let rec_s = ks.klsb.rec_slice(ks.entry).unwrap();
                    let (rec_start, rec_end, idx_buf) =
                        crate::expert_cache::klsb_validated_upload(&ks, e as u64 * blocks_per, blocks_per).unwrap();
                    let rec = &rec_s[rec_start..rec_end];
                    assert_eq!(&landed[stage_rec[mi] + pos * rec_cap..stage_rec[mi] + pos * rec_cap + rec.len()], rec,
                        "chunk {ci}: KLSB rec for {name} e={e} did not land byte-identically");
                    assert_eq!(&landed[stage_idx[mi] + pos * idx_bytes..stage_idx[mi] + pos * idx_bytes + idx_buf.len()], &idx_buf[..],
                        "chunk {ci}: KLSB idx for {name} e={e} did not land byte-identically");
                }
            }
        }
        let enq = super::pf_fix_counters().pf_prefetch_enq_bytes - enq_before;
        let c = super::pf_fix_counters();
        assert!(cold_bytes > 0, "the first chunk must read cold experts");
        assert!(enq <= cold_bytes, "multi-chunk prefetch enq {enq} exceeds distinct cold bytes {cold_bytes}");
        assert!(c.pf_stage_cache_hits > 0, "the cache must serve later chunks");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stage_active_rows_group_lands_exact_bytes() {
        let dir = std::env::temp_dir().join(format!("strata_pf_active_rows_stage_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let gguf_path = dir.join("model.gguf");
        let klsb_path = dir.join("model.klsb");
        crate::cpu_moe::klsb_test_util::make_moe_gguf(&gguf_path, 512, 256, 4,
            GgmlType::Q4_0, 2, GgmlType::Q4_0, 2);
        let mut gg = Gguf::open_plain(&gguf_path).unwrap();
        let names: Vec<String> = super::MATS.iter().map(|s| format!("blk.0.{s}")).collect();
        let name_refs: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
        crate::expert_cache::klsb_v4_test::write_klsb_v4_for_q4(&klsb_path, &gg, &name_refs,
            false, false, Some(4));
        gg.attach_klsb(&klsb_path).unwrap();
        let m = Model::load(&gg).unwrap();
        let g = StubBackend::new_concrete();
        let cache = crate::expert_cache::ExpertCache::new(&m, &g, 64 << 20, 0, 0..1).unwrap();
        let lx = cache.layer(0).unwrap();
        let mats = lx.mats;
        let (needs, sides) = super::source_sides(&m, 0);
        let (stage_idx, stage_rec) = super::stage_side_layout(&mats, sides);
        let staging = g.alloc(super::stage_section_bytes(&mats.map(|m| m.bytes), sides) * super::stage_groups()).unwrap();
        let mut stage = super::DmaStage::new();
        stage.mark(&g).unwrap();
        let grp = [(2usize, 0usize), (3, 1)];
        super::stage_active_rows_group(&g, &m, 0, &mats, &grp, 0, &staging, &stage_idx, &stage_rec, &mut stage).unwrap();
        stage.join(&g).unwrap();
        let copies = g.copies.lock().unwrap();
        let has = |off: usize, want: &[u8]| {
            copies.iter().any(|(b, addr, o)| *addr == staging.addr() && *o == off && b.as_slice() == want)
        };
        for (mi, name) in super::MATS.iter().enumerate() {
            let mat = mats[mi];
            let whole = m.w.layer(0, name).unwrap();
            let Some((idx_bytes, rec_cap, _)) = needs[mi] else { continue };
            let ks = m.klsb_slice(&whole).unwrap();
            let blocks_per = (mat.rows as u64 * mat.cols as u64) / 256;
            let rec_s = ks.klsb.rec_slice(ks.entry).unwrap();
            let idx_s = ks.klsb.idx_slice(ks.entry).unwrap();
            let wdt = ks.entry.idx_width as usize;
            let read_idx = |b: u64| -> u64 {
                let at = b as usize * wdt;
                if wdt == 4 { u32::from_le_bytes(idx_s[at..at + 4].try_into().unwrap()) as u64 }
                else { u64::from_le_bytes(idx_s[at..at + 8].try_into().unwrap()) }
            };
            for &(e, pos) in &grp {
                let q4 = &whole.data[e * mat.bytes..(e + 1) * mat.bytes];
                assert!(has(super::STAGE * mat.off + pos * mat.bytes, q4), "active Q4 for {name} e={e} did not land");
                let b0 = e as u64 * blocks_per;
                let b1 = b0 + blocks_per;
                let start = read_idx(b0);
                let end = if b1 == ks.entry.nblocks { rec_s.len() as u64 } else { read_idx(b1) };
                assert!(end - start <= rec_cap as u64, "active rec exceeds layer cap");
                assert!(has(stage_rec[mi] + pos * rec_cap, &rec_s[start as usize..end as usize]),
                    "active KLSB rec for {name} e={e} did not land byte-identically");
                let (_, _, idx_buf) = crate::expert_cache::klsb_validated_upload(&ks, b0, blocks_per).unwrap();
                assert!(has(stage_idx[mi] + pos * idx_bytes, &idx_buf),
                    "active KLSB idx for {name} e={e} did not land byte-identically");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    struct TempFile(std::path::PathBuf);
    impl Drop for TempFile {
        fn drop(&mut self) { let _ = std::fs::remove_file(&self.0); }
    }

    fn write_tiny_qwen3_gguf(tag: &str) -> TempFile {
        let mut kvs = Vec::new();
        let w_s = |b: &mut Vec<u8>, s: &str| { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); };
        let w_kv = |b: &mut Vec<u8>, k: &str, t: u32, p: &[u8]| { w_s(b, k); b.extend(t.to_le_bytes()); b.extend(p); };
        let mut arch_v = Vec::new();
        w_s(&mut arch_v, "qwen3");
        w_kv(&mut kvs, "general.architecture", 8, &arch_v);
        w_kv(&mut kvs, "qwen3.block_count", 4, &1u32.to_le_bytes());
        w_kv(&mut kvs, "qwen3.embedding_length", 4, &64u32.to_le_bytes());
        w_kv(&mut kvs, "qwen3.feed_forward_length", 4, &64u32.to_le_bytes());
        w_kv(&mut kvs, "qwen3.attention.head_count", 4, &1u32.to_le_bytes());
        w_kv(&mut kvs, "qwen3.attention.head_count_kv", 4, &1u32.to_le_bytes());
        w_kv(&mut kvs, "qwen3.attention.key_length", 4, &64u32.to_le_bytes());
        w_kv(&mut kvs, "qwen3.attention.layer_norm_rms_epsilon", 6, &1e-6f32.to_le_bytes());

        let mut hdr = Vec::new();
        let mut body = Vec::new();
        let mut add_t = |name: &str, dims: &[u64]| {
            w_s(&mut hdr, name);
            hdr.extend((dims.len() as u32).to_le_bytes());
            for &d in dims { hdr.extend(d.to_le_bytes()); }
            hdr.extend(0u32.to_le_bytes()); // F32
            hdr.extend((body.len() as u64).to_le_bytes());
            let n: usize = dims.iter().product::<u64>() as usize;
            body.resize(body.len() + n * 4, 0);
            while body.len() % 32 != 0 { body.push(0); }
        };
        add_t("token_embd.weight", &[64, 16]);
        add_t("output_norm.weight", &[64]);
        add_t("output.weight", &[64, 16]);
        add_t("blk.0.attn_norm.weight", &[64]);
        add_t("blk.0.ffn_norm.weight", &[64]);
        add_t("blk.0.attn_q_norm.weight", &[64]);
        add_t("blk.0.attn_k_norm.weight", &[64]);
        add_t("blk.0.attn_q.weight", &[64, 64]);
        add_t("blk.0.attn_k.weight", &[64, 64]);
        add_t("blk.0.attn_v.weight", &[64, 64]);
        add_t("blk.0.attn_output.weight", &[64, 64]);
        add_t("blk.0.ffn_gate.weight", &[64, 64]);
        add_t("blk.0.ffn_up.weight", &[64, 64]);
        add_t("blk.0.ffn_down.weight", &[64, 64]);

        let mut gg = Vec::new();
        gg.extend(b"GGUF");
        gg.extend(3u32.to_le_bytes());
        gg.extend(14u64.to_le_bytes());
        gg.extend(8u64.to_le_bytes());
        gg.extend(kvs);
        gg.extend(hdr);
        while gg.len() % 32 != 0 { gg.push(0); }
        gg.extend(body);

        let path = std::env::temp_dir().join(format!("strata_prefill_slots_{}_{}.gguf", tag, std::process::id()));
        std::fs::write(&path, &gg).unwrap();
        TempFile(path)
    }

    fn v4_pool_append(rec: &mut Vec<u8>, pool: &[u16]) {
        if pool.is_empty() { return; }
        let n = pool.len();
        let (mut base, mut max_hi) = (0x7fu32, 0u32);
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

    /// Synthetic Q4_0 bytes plus KLSB record/index streams (v2, or v4 q0/bitmap + compact-pool + idx width) for
    /// `rows * cols` elements (a multiple of 256).
    fn synthetic_klsb_records(rows: usize, cols: usize, mut seed: u64, v4: Option<(bool, bool, u8)>)
        -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let elems = rows * cols;
        assert_eq!(elems % 256, 0);
        let nblocks = elems / 256;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        };
        let mut q4 = vec![0u8; elems / 32 * 18];
        for g in 0..elems / 32 {
            let d = 0.03125f32 * (1.0 + (rnd() % 8) as f32 * 0.25);
            let bits = half::f16::from_f32(d).to_bits();
            q4[g * 18] = bits as u8;
            q4[g * 18 + 1] = (bits >> 8) as u8;
            for i in 0..16 { q4[g * 18 + 2 + i] = (rnd() & 0xFF) as u8; }
        }
        let mut rec_stream = Vec::new();
        let mut idx_bytes = Vec::new();
        let idx_width = v4.map_or(8, |x| x.2);
        for b in 0..nblocks {
            let mut bmp = [0u8; 32];
            let mut lo = [0u8; 256];
            let mut pool: Vec<u16> = Vec::new();
            if let Some((bitmap, compact, _)) = v4 {
                let mut exc_pos: Vec<u8> = Vec::new();
                let mut lo_compact: Vec<u8> = Vec::new();
                for local in 0..256 {
                    let global = b * 256 + local;
                    let group = global / 32;
                    let p = global % 32;
                    let qb = &q4[group * 18..group * 18 + 18];
                    let qn = if p < 16 { qb[2 + p] & 0x0F } else { qb[2 + p - 16] >> 4 };
                    let is_q0 = qn == 8;
                    let esc = if bitmap { rnd() % 13 == 0 } else { is_q0 || rnd() % 97 == 0 };
                    if esc {
                        bmp[local >> 3] |= 1 << (7 - (local & 7));
                        if !bitmap && !is_q0 { exc_pos.push(local as u8); }
                        pool.push(0x3C00u16.wrapping_add((rnd() % 0x0800) as u16));
                    } else {
                        lo_compact.push((rnd() & 0xFF) as u8);
                    }
                }
                let off = rec_stream.len() as u64;
                if idx_width == 4 { idx_bytes.extend_from_slice(&(off as u32).to_le_bytes()); }
                else { idx_bytes.extend_from_slice(&off.to_le_bytes()); }
                if bitmap { rec_stream.extend_from_slice(&bmp); } else { rec_stream.extend_from_slice(&exc_pos); }
                rec_stream.extend_from_slice(&lo_compact);
                if compact { v4_pool_append(&mut rec_stream, &pool); }
                else { for v in &pool { rec_stream.extend_from_slice(&v.to_le_bytes()); } }
                continue;
            }
            for local in 0..256 {
                let global = b * 256 + local;
                let group = global / 32;
                let p = global % 32;
                let qb = &q4[group * 18..group * 18 + 18];
                let d = half::f16::from_le_bytes([qb[0], qb[1]]).to_f32();
                let qn = if p < 16 { qb[2 + p] & 0x0F } else { qb[2 + p - 16] >> 4 };
                let anchor = crate::klsb::bf16_ceil_bits(((qn as f32 - 8.0) - 0.5) * d);
                if rnd() % 11 == 0 {
                    bmp[local >> 3] |= 1 << (7 - (local & 7));
                    lo[local] = (rnd() & 0xFF) as u8;
                    pool.push(0x3C00u16.wrapping_add((rnd() % 0x0800) as u16));
                } else {
                    lo[local] = (rnd() & 0xFF) as u8;
                    let _ = anchor;
                }
            }
            idx_bytes.extend_from_slice(&(rec_stream.len() as u64).to_le_bytes());
            rec_stream.extend_from_slice(&bmp);
            rec_stream.extend_from_slice(&lo);
            for v in &pool { rec_stream.extend_from_slice(&v.to_le_bytes()); }
        }
        (q4, rec_stream, idx_bytes)
    }

    fn align_up(v: usize, a: usize) -> usize { v.div_ceil(a) * a }

    /// Write a tiny qwen3moe whose three routed-expert tensors are Q4_0 with a matching KLSB v2 sidecar, and return
    /// `(gguf, klsb)` paths. The directory is removed by the caller.
    fn write_synthetic_klsb_moe_gguf(dir: &std::path::Path, tag: &str) -> (std::path::PathBuf, std::path::PathBuf) {
        write_synthetic_klsb_moe_gguf_cfg(dir, tag, None)
    }

    fn write_synthetic_klsb_moe_gguf_v4(dir: &std::path::Path, tag: &str, bitmap: bool, compact: bool, idx_width: u8)
        -> (std::path::PathBuf, std::path::PathBuf) {
        write_synthetic_klsb_moe_gguf_cfg(dir, tag, Some((bitmap, compact, idx_width)))
    }

    fn write_synthetic_klsb_moe_gguf_cfg(dir: &std::path::Path, tag: &str, v4: Option<(bool, bool, u8)>)
        -> (std::path::PathBuf, std::path::PathBuf) {
        const N: usize = 64;
        const NE: usize = 4;
        let mut kvs = Vec::new();
        let w_s = |b: &mut Vec<u8>, s: &str| { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); };
        let w_kv = |b: &mut Vec<u8>, k: &str, t: u32, p: &[u8]| { w_s(b, k); b.extend(t.to_le_bytes()); b.extend(p); };
        let u = |b: &mut Vec<u8>, k: &str, v: u32| w_kv(b, k, 4, &v.to_le_bytes());
        let s = |b: &mut Vec<u8>, k: &str, v: &str| { let mut p = Vec::new(); w_s(&mut p, v); w_kv(b, k, 8, &p); };
        s(&mut kvs, "general.architecture", "qwen3moe");
        s(&mut kvs, "tokenizer.ggml.model", "gpt2");
        u(&mut kvs, "qwen3moe.block_count", 1);
        u(&mut kvs, "qwen3moe.embedding_length", N as u32);
        u(&mut kvs, "qwen3moe.feed_forward_length", N as u32);
        u(&mut kvs, "qwen3moe.attention.head_count", 1);
        u(&mut kvs, "qwen3moe.attention.head_count_kv", 1);
        u(&mut kvs, "qwen3moe.attention.key_length", N as u32);
        w_kv(&mut kvs, "qwen3moe.attention.layer_norm_rms_epsilon", 6, &1e-6f32.to_le_bytes());
        u(&mut kvs, "qwen3moe.expert_count", NE as u32);
        u(&mut kvs, "qwen3moe.expert_used_count", 2);
        u(&mut kvs, "qwen3moe.expert_feed_forward_length", N as u32);

        let mut hdr = Vec::new();
        let mut body = Vec::new();
        let mut n_tensors = 0u64;
        let mut fseed = 5u32;
        let mut f32_data = |dims: &[u64], scale: f32| -> Vec<u8> {
            let n: usize = dims.iter().map(|&d| d as usize).product();
            let mut v = Vec::with_capacity(n * 4);
            for _ in 0..n {
                fseed = fseed.wrapping_mul(1664525).wrapping_add(1013904223);
                let x = if scale == 0.0 { 1.0 } else { scale * ((fseed >> 8) as f32 / 16777216.0 * 2.0 - 1.0) };
                v.extend_from_slice(&x.to_le_bytes());
            }
            v
        };
        let mut add = |name: &str, dims: &[u64], ty: u32, data: &[u8]| {
            w_s(&mut hdr, name);
            hdr.extend((dims.len() as u32).to_le_bytes());
            for &d in dims { hdr.extend(d.to_le_bytes()); }
            hdr.extend(ty.to_le_bytes());
            let off = body.len();
            hdr.extend((off as u64).to_le_bytes());
            body.extend_from_slice(data);
            while body.len() % 32 != 0 { body.push(0); }
            n_tensors += 1;
        };
        let n = N as u64;
        add("token_embd.weight", &[n, 8], 0, &f32_data(&[n, 8], 0.02));
        add("output_norm.weight", &[n], 0, &f32_data(&[n], 0.0));
        add("output.weight", &[n, 8], 0, &f32_data(&[n, 8], 0.02));
        add("blk.0.attn_norm.weight", &[n], 0, &f32_data(&[n], 0.0));
        add("blk.0.ffn_norm.weight", &[n], 0, &f32_data(&[n], 0.0));
        add("blk.0.attn_q_norm.weight", &[n], 0, &f32_data(&[n], 0.0));
        add("blk.0.attn_k_norm.weight", &[n], 0, &f32_data(&[n], 0.0));
        add("blk.0.attn_q.weight", &[n, n], 0, &f32_data(&[n, n], 0.01));
        add("blk.0.attn_k.weight", &[n, n], 0, &f32_data(&[n, n], 0.01));
        add("blk.0.attn_v.weight", &[n, n], 0, &f32_data(&[n, n], 0.01));
        add("blk.0.attn_output.weight", &[n, n], 0, &f32_data(&[n, n], 0.01));
        add("blk.0.ffn_gate_inp.weight", &[n, NE as u64], 0, &f32_data(&[n, NE as u64], 0.01));

        let mut entries: Vec<(String, Vec<u8>, Vec<u8>)> = Vec::new();
        for (name, seed) in [
            ("blk.0.ffn_gate_exps.weight", 0x1111_2222u64),
            ("blk.0.ffn_up_exps.weight", 0x3333_4444u64),
            ("blk.0.ffn_down_exps.weight", 0x5555_6666u64),
        ] {
            let (q4, rec, idx) = synthetic_klsb_records(N * NE, N, seed, v4);
            add(name, &[n, n, NE as u64], 2, &q4);
            entries.push((name.to_string(), rec, idx));
        }

        let mut gg = Vec::new();
        gg.extend(b"GGUF");
        gg.extend(3u32.to_le_bytes());
        gg.extend(n_tensors.to_le_bytes());
        gg.extend(12u64.to_le_bytes());
        gg.extend(kvs);
        gg.extend(hdr);
        while gg.len() % 32 != 0 { gg.push(0); }
        gg.extend(body);

        let dims = [n, n, NE as u64];
        let entry_len = |name: &str| 4 + 8 + 8 * dims.len() + 48 + name.len();
        let total_entry: usize = entries.iter().map(|(name, _, _)| entry_len(name)).sum();
        let data_off = align_up(20 + total_entry, 256);
        let mut placements = Vec::new();
        let mut off = data_off;
        for (_, rec, idx) in &entries {
            off = align_up(off, 8);
            let rec_off = off;
            off += rec.len();
            off = align_up(off, 8);
            let idx_off = off;
            off += idx.len();
            placements.push((rec_off, idx_off));
        }
        let total = align_up(off, 8);
        let mut file = Vec::new();
        file.extend(b"KLSB");
        file.extend(if v4.is_some() { 4u32 } else { 2u32 }.to_le_bytes());
        file.extend((entries.len() as u32).to_le_bytes());
        file.extend((data_off as u64).to_le_bytes());
        let v4_flags = v4.map_or(0u64, |(bitmap, compact, _)| u64::from(bitmap) | if compact { 2 } else { 0 });
        let v4_width = v4.map_or(0u64, |(_, _, w)| w as u64);
        for ((name, rec, _), (rec_off, idx_off)) in entries.iter().zip(&placements) {
            file.extend((name.len() as u16).to_le_bytes());
            file.extend([dims.len() as u8, 0]);
            file.extend((n * n * NE as u64).to_le_bytes());
            for &d in &dims { file.extend(d.to_le_bytes()); }
            file.extend((*rec_off as u64).to_le_bytes());
            file.extend((*idx_off as u64).to_le_bytes());
            file.extend(v4_width.to_le_bytes());
            file.extend(v4_flags.to_le_bytes());
            file.extend((rec.len() as u64).to_le_bytes());
            file.extend(0u64.to_le_bytes());
            file.extend(name.as_bytes());
        }
        assert!(file.len() <= data_off);
        file.resize(data_off, 0);
        for ((_, rec, idx), (rec_off, idx_off)) in entries.iter().zip(&placements) {
            file.resize(*rec_off, 0);
            file.extend_from_slice(rec);
            file.resize(*idx_off, 0);
            file.extend_from_slice(idx);
        }
        file.resize(total, 0);

        let gguf = dir.join(format!("klsb_moe_{tag}_{}.gguf", std::process::id()));
        let klsb = dir.join(format!("klsb_moe_{tag}_{}.klsb", std::process::id()));
        std::fs::write(&gguf, &gg).unwrap();
        std::fs::write(&klsb, &file).unwrap();
        (gguf, klsb)
    }

    /// Tiny qwen4exp with KLSB-sidecar routed experts, hyper-connections, PLE, QSA indexer and hybrid
    /// Delta/Attn mixers (the `qwen4_combo` shape). Used by the forced-chunk exactness differential.
    fn write_synthetic_qwen4exp_klsb_gguf(dir: &std::path::Path, tag: &str) -> (std::path::PathBuf, std::path::PathBuf) {
        const N: usize = 64;
        const NE: usize = 4;
        const HC: usize = 2;
        const RANK: usize = 16;
        const NLAY: usize = 4;
        const DU: usize = HC * N;
        let (ssm_inner, ssm_state, ssm_group, ssm_rank, ssm_conv): (u64, u64, u64, u64, u64) = (128, 32, 1, 2, 3);
        let channels = (ssm_inner + 2 * ssm_group * ssm_state) as usize;
        let dv = (ssm_inner / ssm_rank) as usize;
        let mut kvs = Vec::new();
        let kv_n = std::cell::Cell::new(0u64);
        let w_s = |b: &mut Vec<u8>, s: &str| { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); };
        let w_kv = |b: &mut Vec<u8>, k: &str, t: u32, p: &[u8]| { kv_n.set(kv_n.get() + 1); w_s(b, k); b.extend(t.to_le_bytes()); b.extend(p); };
        let u = |b: &mut Vec<u8>, k: &str, v: u32| w_kv(b, k, 4, &v.to_le_bytes());
        let s = |b: &mut Vec<u8>, k: &str, v: &str| { let mut p = Vec::new(); w_s(&mut p, v); w_kv(b, k, 8, &p); };
        let f32 = |b: &mut Vec<u8>, k: &str, v: f32| w_kv(b, k, 6, &v.to_le_bytes());
        let arr_u64 = |b: &mut Vec<u8>, k: &str, vs: &[u64]| {
            let mut p = Vec::new();
            p.extend(10u32.to_le_bytes());
            p.extend((vs.len() as u64).to_le_bytes());
            for &v in vs { p.extend(v.to_le_bytes()); }
            w_kv(b, k, 9, &p);
        };
        let arr_bool = |b: &mut Vec<u8>, k: &str, vs: &[bool]| {
            let mut p = Vec::new();
            p.extend(7u32.to_le_bytes());
            p.extend((vs.len() as u64).to_le_bytes());
            p.extend(vs.iter().map(|&v| u8::from(v)));
            w_kv(b, k, 9, &p);
        };
        s(&mut kvs, "general.architecture", "qwen4exp");
        s(&mut kvs, "tokenizer.ggml.model", "gpt2");
        u(&mut kvs, "qwen4exp.block_count", NLAY as u32);
        u(&mut kvs, "qwen4exp.embedding_length", N as u32);
        u(&mut kvs, "qwen4exp.feed_forward_length", N as u32);
        u(&mut kvs, "qwen4exp.attention.head_count", 1);
        u(&mut kvs, "qwen4exp.attention.head_count_kv", 1);
        u(&mut kvs, "qwen4exp.attention.key_length", N as u32);
        f32(&mut kvs, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
        arr_bool(&mut kvs, "qwen4exp.attention.recurrent_layers", &[true, false, true, false]);
        f32(&mut kvs, "qwen4exp.rope.freq_base", 10000.0);
        u(&mut kvs, "qwen4exp.ssm.inner_size", ssm_inner as u32);
        u(&mut kvs, "qwen4exp.ssm.state_size", ssm_state as u32);
        u(&mut kvs, "qwen4exp.ssm.group_count", ssm_group as u32);
        u(&mut kvs, "qwen4exp.ssm.time_step_rank", ssm_rank as u32);
        u(&mut kvs, "qwen4exp.ssm.conv_kernel", ssm_conv as u32);
        u(&mut kvs, "qwen4exp.hyper_connection.count", HC as u32);
        u(&mut kvs, "qwen4exp.hyper_connection.low_rank", RANK as u32);
        u(&mut kvs, "qwen4exp.embedding_length_per_layer_input", 32);
        arr_u64(&mut kvs, "qwen4exp.ple.layer_multipliers", &[3, 5, 7]);
        arr_u64(&mut kvs, "qwen4exp.ple.head_offsets", &[0, 8]);
        arr_u64(&mut kvs, "qwen4exp.ple.head_vocab_sizes", &[8, 8]);
        u(&mut kvs, "qwen4exp.ple.eos_token_id", 0);
        u(&mut kvs, "qwen4exp.ple.heads_per_ngram", 1);
        u(&mut kvs, "qwen4exp.ple.ngram_size", 3);
        u(&mut kvs, "qwen4exp.ple.conv_kernel", 4);
        u(&mut kvs, "qwen4exp.expert_count", NE as u32);
        u(&mut kvs, "qwen4exp.expert_used_count", 2);
        u(&mut kvs, "qwen4exp.expert_feed_forward_length", N as u32);
        u(&mut kvs, "qwen4exp.attention.indexer.head_count", 4);
        u(&mut kvs, "qwen4exp.attention.indexer.key_length", 128);
        u(&mut kvs, "qwen4exp.attention.indexer.top_k", 8);
        let mut hdr = Vec::new();
        let mut body = Vec::new();
        let mut n_tensors = 0u64;
        let mut fseed = 5u32;
        let mut f32_data = |dims: &[u64], scale: f32| -> Vec<u8> {
            let n: usize = dims.iter().map(|&d| d as usize).product();
            let mut v = Vec::with_capacity(n * 4);
            for _ in 0..n {
                fseed = fseed.wrapping_mul(1664525).wrapping_add(1013904223);
                let x = if scale == 0.0 { 1.0 } else { scale * ((fseed >> 8) as f32 / 16777216.0 * 2.0 - 1.0) };
                v.extend_from_slice(&x.to_le_bytes());
            }
            v
        };
        let mut add = |name: &str, dims: &[u64], ty: u32, data: &[u8]| {
            w_s(&mut hdr, name);
            hdr.extend((dims.len() as u32).to_le_bytes());
            for &d in dims { hdr.extend(d.to_le_bytes()); }
            hdr.extend(ty.to_le_bytes());
            let off = body.len();
            hdr.extend((off as u64).to_le_bytes());
            body.extend_from_slice(data);
            while body.len() % 32 != 0 { body.push(0); }
            n_tensors += 1;
        };
        let (n, du, rank) = (N as u64, DU as u64, RANK as u64);
        add("token_embd.weight", &[n, 8], 0, &f32_data(&[n, 8], 0.02));
        add("output.weight", &[n, 8], 0, &f32_data(&[n, 8], 0.02));
        add("per_layer_token_embd.weight", &[32, 16], 0, &f32_data(&[32, 16], 0.02));
        add("output_hc_norm.weight", &[du], 0, &f32_data(&[du], 0.0));
        add("output_hc_down.weight", &[du, rank], 0, &f32_data(&[du, rank], 0.01));
        add("output_hc_up.weight", &[rank, du], 0, &f32_data(&[rank, du], 0.01));
        for il in 0..NLAY {
            for half in ["hc_attn", "hc_ffn"] {
                let p = format!("blk.{il}.{half}_");
                add(&format!("{p}norm.weight"), &[du], 0, &f32_data(&[du], 0.0));
                add(&format!("{p}down.weight"), &[du, rank], 0, &f32_data(&[du, rank], 0.01));
                add(&format!("{p}up.weight"), &[rank, du], 0, &f32_data(&[rank, du], 0.01));
                add(&format!("{p}inject.weight"), &[du, HC as u64], 0, &f32_data(&[du, HC as u64], 0.01));
            }
            if il == 1 || il == 2 {
                add(&format!("blk.{il}.ple_key.weight"), &[n, du], 0, &f32_data(&[n, du], 0.01));
                add(&format!("blk.{il}.ple_value.weight"), &[n, n], 0, &f32_data(&[n, n], 0.01));
                for w in ["ple_norm_key", "ple_norm_query", "ple_norm_conv"] {
                    add(&format!("blk.{il}.{w}.weight"), &[du], 0, &f32_data(&[du], 0.0));
                }
                add(&format!("blk.{il}.ple_conv1d.weight"), &[4, du], 0, &f32_data(&[4, du], 0.01));
            }
            if il % 2 == 0 {
                add(&format!("blk.{il}.attn_qkv.weight"), &[n, channels as u64], 0, &f32_data(&[n, channels as u64], 0.01));
                add(&format!("blk.{il}.attn_gate.weight"), &[n, ssm_inner], 0, &f32_data(&[n, ssm_inner], 0.01));
                add(&format!("blk.{il}.ssm_beta.weight"), &[n, ssm_rank], 0, &f32_data(&[n, ssm_rank], 0.01));
                add(&format!("blk.{il}.ssm_alpha.weight"), &[n, ssm_rank], 0, &f32_data(&[n, ssm_rank], 0.01));
                add(&format!("blk.{il}.ssm_dt.bias"), &[ssm_rank], 0, &f32_data(&[ssm_rank], 0.01));
                add(&format!("blk.{il}.ssm_a"), &[ssm_rank], 0, &f32_data(&[ssm_rank], 0.01));
                add(&format!("blk.{il}.ssm_conv1d.weight"), &[ssm_conv, channels as u64], 0, &f32_data(&[ssm_conv, channels as u64], 0.01));
                add(&format!("blk.{il}.ssm_norm.weight"), &[dv as u64], 0, &f32_data(&[dv as u64], 0.0));
                add(&format!("blk.{il}.ssm_out.weight"), &[ssm_inner, n], 0, &f32_data(&[ssm_inner, n], 0.01));
            } else {
                add(&format!("blk.{il}.attn_q_norm.weight"), &[n], 0, &f32_data(&[n], 0.0));
                add(&format!("blk.{il}.attn_k_norm.weight"), &[n], 0, &f32_data(&[n], 0.0));
                add(&format!("blk.{il}.attn_q.weight"), &[n, 2 * n], 0, &f32_data(&[n, 2 * n], 0.01));
                add(&format!("blk.{il}.attn_k.weight"), &[n, n], 0, &f32_data(&[n, n], 0.01));
                add(&format!("blk.{il}.attn_v.weight"), &[n, n], 0, &f32_data(&[n, n], 0.01));
                add(&format!("blk.{il}.attn_output.weight"), &[n, n], 0, &f32_data(&[n, n], 0.01));
                add(&format!("blk.{il}.indexer.k_proj.weight"), &[n, 128], 0, &f32_data(&[n, 128], 0.01));
                add(&format!("blk.{il}.indexer.q_proj.weight"), &[n, 512], 0, &f32_data(&[n, 512], 0.01));
                add(&format!("blk.{il}.indexer.k_norm.weight"), &[128], 0, &f32_data(&[128], 0.0));
                add(&format!("blk.{il}.indexer.q_norm.weight"), &[128], 0, &f32_data(&[128], 0.0));
            }
            add(&format!("blk.{il}.ffn_gate_inp.weight"), &[n, NE as u64], 0, &f32_data(&[n, NE as u64], 0.01));
        }
        let mut entries: Vec<(String, Vec<u8>, Vec<u8>)> = Vec::new();
        for il in 0..NLAY {
            for (mi, (suffix, seed)) in [
                ("ffn_gate_exps.weight", 0x1111_2222u64),
                ("ffn_up_exps.weight", 0x3333_4444u64),
                ("ffn_down_exps.weight", 0x5555_6666u64),
            ].iter().enumerate() {
                let name = format!("blk.{il}.{suffix}");
                let (q4, rec, idx) = synthetic_klsb_records(N * NE, N, seed.wrapping_add((il * 7 + mi) as u64), None);
                add(&name, &[n, n, NE as u64], 2, &q4);
                entries.push((name, rec, idx));
            }
        }
        let mut gg = Vec::new();
        gg.extend(b"GGUF");
        gg.extend(3u32.to_le_bytes());
        gg.extend(n_tensors.to_le_bytes());
        gg.extend(kv_n.get().to_le_bytes());
        gg.extend(kvs);
        gg.extend(hdr);
        while gg.len() % 32 != 0 { gg.push(0); }
        gg.extend(body);

        let dims = [n, n, NE as u64];
        let entry_len = |name: &str| 4 + 8 + 8 * dims.len() + 48 + name.len();
        let total_entry: usize = entries.iter().map(|(name, _, _)| entry_len(name)).sum();
        let data_off = align_up(20 + total_entry, 256);
        let mut placements = Vec::new();
        let mut off = data_off;
        for (_, rec, idx) in &entries {
            off = align_up(off, 8);
            let rec_off = off;
            off += rec.len();
            off = align_up(off, 8);
            let idx_off = off;
            off += idx.len();
            placements.push((rec_off, idx_off));
        }
        let total = align_up(off, 8);
        let mut file = Vec::new();
        file.extend(b"KLSB");
        file.extend(2u32.to_le_bytes());
        file.extend((entries.len() as u32).to_le_bytes());
        file.extend((data_off as u64).to_le_bytes());
        for ((name, rec, _), (rec_off, idx_off)) in entries.iter().zip(&placements) {
            file.extend((name.len() as u16).to_le_bytes());
            file.extend([dims.len() as u8, 0]);
            file.extend((n * n * NE as u64).to_le_bytes());
            for &d in &dims { file.extend(d.to_le_bytes()); }
            file.extend((*rec_off as u64).to_le_bytes());
            file.extend((*idx_off as u64).to_le_bytes());
            file.extend(0u64.to_le_bytes());
            file.extend(0u64.to_le_bytes());
            file.extend((rec.len() as u64).to_le_bytes());
            file.extend(0u64.to_le_bytes());
            file.extend(name.as_bytes());
        }
        assert!(file.len() <= data_off);
        file.resize(data_off, 0);
        for ((_, rec, idx), (rec_off, idx_off)) in entries.iter().zip(&placements) {
            file.resize(*rec_off, 0);
            file.extend_from_slice(rec);
            file.resize(*idx_off, 0);
            file.extend_from_slice(idx);
        }
        file.resize(total, 0);

        let gguf = dir.join(format!("qwen4exp_klsb_{tag}_{}.gguf", std::process::id()));
        let klsb = dir.join(format!("qwen4exp_klsb_{tag}_{}.klsb", std::process::id()));
        std::fs::write(&gguf, &gg).unwrap();
        std::fs::write(&klsb, &file).unwrap();
        (gguf, klsb)
    }

    /// Exact grouped KLSB prefill against the CPU exact reference (`cpu_moe::expert_rows`) on a synthetic KLSB MoE
    /// GGUF, multi-token and multi-expert, mixing resident cache slots with sidecar staging.
    #[test]
    fn klsb_moe_grouped_prefill_matches_cpu_exact() {
        let dir = std::env::temp_dir().join(format!("strata_klsb_prefill_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (gguf_path, klsb_path) = write_synthetic_klsb_moe_gguf(&dir, "grouped");
        let mut gg = Gguf::open_plain(&gguf_path).unwrap();
        gg.attach_klsb(&klsb_path).unwrap();
        let m = Model::load(&gg).unwrap();
        let Ok(gpu) = crate::backend::open(Some("cuda"), 0) else {
            crate::say!("skipping synthetic KLSB MoE grouped prefill test: no CUDA device");
            let _ = std::fs::remove_dir_all(&dir);
            return;
        };
        let g: &dyn Backend = &*gpu;
        let cache = crate::expert_cache::ExpertCache::new(&m, g, 64 << 20, 0, 0..1).unwrap();
        let lx = cache.layer(0).unwrap();
        let mats = lx.mats;
        let wa = cache.mat_addrs(lx);
        let side = cache.side_addrs(lx);
        assert!(mats.iter().all(|m| m.klsb_source()), "synthetic experts must be sidecar-backed");
        let (_, sides) = super::source_sides(&m, 0);
        let (stage_idx, stage_rec) = super::stage_side_layout(&mats, sides);
        let bytes = mats.map(|m| m.bytes);
        let staging_bytes = super::stage_section_bytes(&bytes, sides);
        let staging = g.zeros::<u8>(staging_bytes).unwrap();
        let mut stage = super::DmaStage::new();
        stage.mark(g).unwrap();
        super::stage_group_upload(g, &m, 0, &mats, &[(2, 0), (3, 1)], 0, &staging, &stage_idx, &stage_rec, &mut stage).unwrap();
        stage.join(g).unwrap();
        g.sync().unwrap();

        let c = &m.cfg;
        let (t, k, ne, ff) = (24usize, 2usize, c.n_embd, c.n_ff_exp);
        let mut ids = Vec::with_capacity(t * k);
        for ti in 0..t {
            ids.push(0u32);
            ids.push(((ti % 3) + 1) as u32);
        }
        let mut off = vec![0usize; c.n_expert + 1];
        for &e in &ids { off[e as usize + 1] += 1; }
        for e in 0..c.n_expert { off[e + 1] += off[e]; }
        let row_ranges: Vec<_> = off.windows(2).map(|p| p[0]..p[1]).collect();
        let mut fill: Vec<_> = row_ranges.iter().map(|r| r.start).collect();
        let (mut xrow, mut inv) = (vec![0i32; t * k], vec![0i32; t * k]);
        for (i, &e) in ids.iter().enumerate() {
            let slot = &mut fill[e as usize];
            xrow[*slot] = (i / k) as i32;
            inv[i] = *slot as i32;
            *slot += 1;
        }
        let hs: Vec<Vec<f32>> = (0..t).map(|ti| (0..ne).map(|j| (((ti * 17 + j * 29) % 101) as f32 - 50.0) * 0.011).collect()).collect();
        let hs_flat: Vec<f32> = hs.iter().flat_map(|v| v.iter().copied()).collect();
        let x_buf = g.zeros::<f32>(t * ne).unwrap();
        g.put(&hs_flat, &x_buf, 0).unwrap();
        let xrow_buf = g.zeros::<i32>(t * k).unwrap();
        g.put(&xrow, &xrow_buf, 0).unwrap();

        let slot_for = |e: usize| -> ([u64; 3], [u64; 3], [u64; 3]) {
            let (mut w, mut rec, mut idx) = ([0u64; 3], [0u64; 3], [0u64; 3]);
            for mi in 0..3 {
                if e < 2 {
                    let s = cache.slot(0, e) as usize;
                    w[mi] = wa[mi].0 + (s * wa[mi].1) as u64;
                    rec[mi] = side[mi].0 + (s * side[mi].2) as u64;
                    idx[mi] = side[mi].1 + (s * side[mi].2) as u64;
                } else {
                    let p = e - 2;
                    let (sid, scap) = sides[mi].expect("source sidecar geometry");
                    w[mi] = staging.addr() + (super::STAGE * mats[mi].off + p * mats[mi].bytes) as u64;
                    rec[mi] = staging.addr() + (stage_rec[mi] + p * scap) as u64;
                    idx[mi] = staging.addr() + (stage_idx[mi] + p * sid) as u64;
                }
            }
            (w, rec, idx)
        };
        let build_tiles = |mi: usize| -> Vec<u64> {
            let mut out = Vec::new();
            for e in 0..c.n_expert {
                let r = row_ranges[e].clone();
                if r.is_empty() { continue; }
                let (w, rec, idx) = slot_for(e);
                for m0 in r.clone().step_by(crate::backend::GEMM_BM) {
                    let cnt = crate::backend::GEMM_BM.min(r.end - m0);
                    out.extend([w[mi], rec[mi], idx[mi], m0 as u64 | ((cnt as u64) << 32)]);
                }
            }
            out
        };
        let run = |mi: usize, x: u64, x_stride: usize, xrow: u64, y: u64, y_stride: usize, scale: f32, act: i32| {
            let tiles = build_tiles(mi);
            let tb = g.zeros::<u64>(tiles.len()).unwrap();
            g.put(&tiles, &tb, 0).unwrap();
            g.klsb_gemm_grouped(mats[mi].rows, mats[mi].cols, tb.addr(), &tiles, x, x_stride, t, xrow, y, y_stride, scale, act).unwrap();
        };
        let ge = g.zeros::<f32>(t * k * ff).unwrap();
        let ye = g.zeros::<f32>(t * k * ne).unwrap();
        run(0, x_buf.addr(), ne, xrow_buf.addr(), ge.addr(), ff, mats[0].scale, 0);
        run(1, x_buf.addr(), ne, xrow_buf.addr(), ge.addr(), ff, mats[1].scale, 1);
        run(2, ge.addr(), ff, 0, ye.addr(), ne, mats[2].scale, 0);
        g.sync().unwrap();
        let got: Vec<f32> = g.get(&ye, 0, t * k * ne).unwrap();
        let pairs: Vec<(usize, usize, f32)> = ids.iter().enumerate().map(|(i, &e)| (i / k, e as usize, 0.0)).collect();
        let want = crate::cpu_moe::expert_rows(&m, 0, &hs, &pairs);
        assert_eq!(want.len(), t * k * ne);
        for (i, w) in want.chunks_exact(ne).enumerate() {
            let row = inv[i] as usize;
            for r in 0..ne {
                assert_eq!(got[row * ne + r].to_bits(), w[r].to_bits(), "pair {i} row {r}");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// KLSB v4 grouped/staged prefill (q0-derived and bitmap records, raw and compact pool, u32/u64 index) matches
    /// the CPU exact worker on the synthetic MoE model, mixing cached slots with staged missed experts.
    #[test]
    fn klsb_v4_moe_grouped_prefill_matches_cpu_exact() {
        let Ok(gpu) = crate::backend::open(Some("cuda"), 0) else {
            crate::say!("skipping synthetic KLSB v4 MoE grouped prefill test: no CUDA device");
            return;
        };
        for (ci, (bitmap, compact, idx_width)) in [
            (false, false, 4u8), (false, true, 4u8), (true, false, 8u8), (true, true, 4u8),
        ].into_iter().enumerate() {
            let dir = std::env::temp_dir().join(format!("strata_klsb_v4_prefill_{}_{ci}", std::process::id(), ci = ci));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let (gguf_path, klsb_path) = write_synthetic_klsb_moe_gguf_v4(&dir, "grouped", bitmap, compact, idx_width);
            let mut gg = Gguf::open_plain(&gguf_path).unwrap();
            gg.attach_klsb(&klsb_path).unwrap();
            let k = gg.klsb().unwrap();
            assert_eq!(k.format_version(), 4);
            assert_eq!(k.get("blk.0.ffn_gate_exps.weight").unwrap().version, 4);
            let m = Model::load(&gg).unwrap();
            let g: &dyn Backend = &*gpu;
            let cache = crate::expert_cache::ExpertCache::new(&m, g, 64 << 20, 0, 0..1).unwrap();
            let lx = cache.layer(0).unwrap();
            let mats = lx.mats;
            let wa = cache.mat_addrs(lx);
            let side = cache.side_addrs(lx);
            assert!(mats.iter().all(|m| m.klsb_source()));
            assert_eq!(mats[0].side_version, 4);
            assert_eq!(mats[0].side_idx_width, idx_width);
            let (_, sides) = super::source_sides(&m, 0);
            let (stage_idx, stage_rec) = super::stage_side_layout(&mats, sides);
            let bytes = mats.map(|m| m.bytes);
            let staging_bytes = super::stage_section_bytes(&bytes, sides);
            let staging = g.zeros::<u8>(staging_bytes).unwrap();
            let mut stage = super::DmaStage::new();
            stage.mark(g).unwrap();
            super::stage_group_upload(g, &m, 0, &mats, &[(2, 0), (3, 1)], 0, &staging, &stage_idx, &stage_rec, &mut stage).unwrap();
            stage.join(g).unwrap();
            g.sync().unwrap();

            let c = &m.cfg;
            let (t, kk, ne, ff) = (24usize, 2usize, c.n_embd, c.n_ff_exp);
            let mut ids = Vec::with_capacity(t * kk);
            for ti in 0..t { ids.push(0u32); ids.push(((ti % 3) + 1) as u32); }
            let mut off = vec![0usize; c.n_expert + 1];
            for &e in &ids { off[e as usize + 1] += 1; }
            for e in 0..c.n_expert { off[e + 1] += off[e]; }
            let row_ranges: Vec<_> = off.windows(2).map(|p| p[0]..p[1]).collect();
            let mut fill: Vec<_> = row_ranges.iter().map(|r| r.start).collect();
            let (mut xrow, mut inv) = (vec![0i32; t * kk], vec![0i32; t * kk]);
            for (i, &e) in ids.iter().enumerate() {
                let slot = &mut fill[e as usize];
                xrow[*slot] = (i / kk) as i32;
                inv[i] = *slot as i32;
                *slot += 1;
            }
            let hs: Vec<Vec<f32>> = (0..t).map(|ti| (0..ne).map(|j| (((ti * 17 + j * 29) % 101) as f32 - 50.0) * 0.011).collect()).collect();
            let hs_flat: Vec<f32> = hs.iter().flat_map(|v| v.iter().copied()).collect();
            let x_buf = g.zeros::<f32>(t * ne).unwrap();
            g.put(&hs_flat, &x_buf, 0).unwrap();
            let xrow_buf = g.zeros::<i32>(t * kk).unwrap();
            g.put(&xrow, &xrow_buf, 0).unwrap();
            let slot_for = |e: usize| -> ([u64; 3], [u64; 3], [u64; 3]) {
                let (mut w, mut rec, mut idx) = ([0u64; 3], [0u64; 3], [0u64; 3]);
                for mi in 0..3 {
                    if e < 2 {
                        let s = cache.slot(0, e) as usize;
                        w[mi] = wa[mi].0 + (s * wa[mi].1) as u64;
                        rec[mi] = side[mi].0 + (s * side[mi].2) as u64;
                        idx[mi] = side[mi].1 + (s * side[mi].2) as u64;
                    } else {
                        let p = e - 2;
                        let (sid, scap) = sides[mi].expect("source sidecar geometry");
                        w[mi] = staging.addr() + (super::STAGE * mats[mi].off + p * mats[mi].bytes) as u64;
                        rec[mi] = staging.addr() + (stage_rec[mi] + p * scap) as u64;
                        idx[mi] = staging.addr() + (stage_idx[mi] + p * sid) as u64;
                    }
                }
                (w, rec, idx)
            };
            let build_tiles = |mi: usize| -> Vec<u64> {
                let mut out = Vec::new();
                for e in 0..c.n_expert {
                    let r = row_ranges[e].clone();
                    if r.is_empty() { continue; }
                    let (w, rec, idx) = slot_for(e);
                    for m0 in r.clone().step_by(crate::backend::GEMM_BM) {
                        let cnt = crate::backend::GEMM_BM.min(r.end - m0);
                        out.extend([w[mi], rec[mi], idx[mi], m0 as u64 | ((cnt as u64) << 32)]);
                    }
                }
                out
            };
            let run = |mi: usize, x: u64, x_stride: usize, xrow: u64, y: u64, y_stride: usize, scale: f32, act: i32| {
                let tiles = build_tiles(mi);
                let tb = g.zeros::<u64>(tiles.len()).unwrap();
                g.put(&tiles, &tb, 0).unwrap();
                g.klsb_gemm_grouped_mode(mats[mi].rows, mats[mi].cols, tb.addr(), &tiles, x, x_stride, t, xrow, y, y_stride, scale, act, mats[mi].klsb_kernel_flags()).unwrap();
            };
            let ge = g.zeros::<f32>(t * kk * ff).unwrap();
            let ye = g.zeros::<f32>(t * kk * ne).unwrap();
            run(0, x_buf.addr(), ne, xrow_buf.addr(), ge.addr(), ff, mats[0].scale, 0);
            run(1, x_buf.addr(), ne, xrow_buf.addr(), ge.addr(), ff, mats[1].scale, 1);
            run(2, ge.addr(), ff, 0, ye.addr(), ne, mats[2].scale, 0);
            g.sync().unwrap();
            let got: Vec<f32> = g.get(&ye, 0, t * kk * ne).unwrap();
            let pairs: Vec<(usize, usize, f32)> = ids.iter().enumerate().map(|(i, &e)| (i / kk, e as usize, 0.0)).collect();
            let want = crate::cpu_moe::expert_rows(&m, 0, &hs, &pairs);
            assert_eq!(want.len(), t * kk * ne);
            for (i, w) in want.chunks_exact(ne).enumerate() {
                let row = inv[i] as usize;
                for r in 0..ne {
                    assert_eq!(got[row * ne + r].to_bits(), w[r].to_bits(),
                        "v4 pair {i} row {r} bitmap={bitmap} compact={compact} idx={idx_width}");
                }
            }
            drop(cache);
            let _ = g;
            drop(m);
            drop(gg);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// End-to-end GPU prefill on the synthetic KLSB MoE GGUF reaches the exact grouped path (not CPU routing).
    #[test]
    fn klsb_moe_gpu_prefill_uses_exact_grouped_path() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap();
        let dir = std::env::temp_dir().join(format!("strata_klsb_prefill_e2e_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (gguf_path, klsb_path) = write_synthetic_klsb_moe_gguf(&dir, "e2e");
        let mut gg = Gguf::open_plain(&gguf_path).unwrap();
        gg.attach_klsb(&klsb_path).unwrap();
        let m = Model::load(&gg).unwrap();
        let Ok(gpu) = crate::backend::open(Some("cuda"), 0) else {
            crate::say!("skipping synthetic KLSB MoE prefill test: no CUDA device");
            let _ = std::fs::remove_dir_all(&dir);
            return;
        };
        super::TEST_KLSB_PREFILL_GPU_LAYERS.store(0, std::sync::atomic::Ordering::Relaxed);
        let mut gm = GpuModel::load(&m, gpu, 32, 4, 0, 0).unwrap();
        {
            let cache = gm.cache.as_ref().expect("KLSB MoE model has an expert cache");
            let lx = cache.layer(0).unwrap();
            assert!(lx.mats.iter().all(|m| !m.decoded_bf16() && m.has_klsb_side() && m.klsb_source()),
                "CUDA KLSB slots are raw compressed with sidecar layout");
            let slot_bytes = cache.mat_addrs(lx)[0].1;
            assert!(cache.side_addrs(lx).iter().all(|&(r, i, s)| r != 0 && i != 0 && s == slot_bytes),
                "raw slots carry record/index buffers at the slot stride");
            assert_eq!(cache.slot_bytes_total(), cache.slots() * slot_bytes, "capacity accounting matches slots");
        }
        gm.short = 1;
        let logits = gm.prefill(&[1, 2, 3, 4, 5, 6]).unwrap();
        assert_eq!(logits.len(), m.cfg.n_vocab);
        assert!(logits.iter().all(|v| v.is_finite()));
        // Pass 62: covered archs take the converted chunked prefill (step kernels per row);
        // the grouped exact expert path must run. Bit-equality vs step is guarded by
        // chunked_prefill_decode_matches_step_prefill / chunked_prefill_forced_matches_step_prefill.
        assert!(super::TEST_KLSB_PREFILL_GPU_LAYERS.load(std::sync::atomic::Ordering::Relaxed) >= 1,
            "sidecar prefill must take the converted chunked grouped path");
        drop(gm);
        // Zero VRAM slots force every routed expert through the exact miss split (CPU exact worker + staged GPU
        // grouped path); the result must stay bit-identical to the fully resident decode.
        let had = std::env::var_os("STRATA_EXPERT_MB");
        unsafe { std::env::set_var("STRATA_EXPERT_MB", "0") };
        let gpu2 = match crate::backend::open(Some("cuda"), 0) {
            Ok(g) => g,
            Err(_) => {
                match had { Some(v) => unsafe { std::env::set_var("STRATA_EXPERT_MB", v) }, None => unsafe { std::env::remove_var("STRATA_EXPERT_MB") } }
                let _ = std::fs::remove_dir_all(&dir);
                return;
            }
        };
        let mut gm2 = GpuModel::load(&m, gpu2, 32, 4, 0, 0).unwrap();
        match had { Some(v) => unsafe { std::env::set_var("STRATA_EXPERT_MB", v) }, None => unsafe { std::env::remove_var("STRATA_EXPERT_MB") } }
        gm2.short = 1;
        let logits2 = gm2.prefill(&[1, 2, 3, 4, 5, 6]).unwrap();
        for (i, (a, b)) in logits.iter().zip(&logits2).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "CPU/GPU miss split logits[{i}]: {a} vs {b}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Regression (Pass 54): chunked prefill (`prompt.len() >= short`) must leave KV
    /// state that decode steps read identically to step prefill (`short > len`).
    /// On the real model the chunked path produced a correct first token but wrong
    /// tokens from the second on — compute was right, KV placement was not.
    #[test]
    fn chunked_prefill_decode_matches_step_prefill() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap();
        let dir = std::env::temp_dir().join(format!("strata_chunked_prefill_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (gguf_path, klsb_path) = write_synthetic_klsb_moe_gguf(&dir, "chunked");
        let mut gg = Gguf::open_plain(&gguf_path).unwrap();
        gg.attach_klsb(&klsb_path).unwrap();
        let m = Model::load(&gg).unwrap();
        let prompt: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6];
        let prompt4: Vec<u32> = vec![1, 2, 3, 4];
        let prompt40: Vec<u32> = (1..=40).map(|i| (i % 6) + 1).collect();
        // Both paths are contractually bit-exact vs the CPU reference, hence vs each
        // other: strict bit equality on every decode-step logit.
        let run = |short: usize, expert_mb_zero: bool, prompt: &[u32], chunk: usize| -> Option<(Vec<Vec<f32>>, Vec<Vec<u8>>)> {
            let had = std::env::var_os("STRATA_EXPERT_MB");
            if expert_mb_zero {
                // SAFETY: this test runs alone via --test-threads=1 in CI runs that set it; env restored below.
                unsafe { std::env::set_var("STRATA_EXPERT_MB", "0") };
            }
            let gpu = crate::backend::open(Some("cuda"), 0).ok()?;
            let mut gm = GpuModel::load(&m, gpu, 64, chunk, 0, 0).ok()?;
            match had {
                Some(v) => unsafe { std::env::set_var("STRATA_EXPERT_MB", v) },
                None => unsafe { std::env::remove_var("STRATA_EXPERT_MB") },
            }
            gm.short = short;
            let mut outs = vec![gm.prefill(&prompt).ok()?];
            let mut t = crate::ops::argmax(&outs[0]) as u32;
            for _ in 0..4 {
                let l = gm.step(t).ok()?;
                t = crate::ops::argmax(&l) as u32;
                outs.push(l);
            }
            // KV bytes for the written positions (prompt + 4 decode steps), per buffer:
            // row bytes = buf.len() / capacity rows, prefix = n positions (EXACTNESS §7
            // `short=1 ≡ short=8` cell: logits AND KV).
            let n = prompt.len() + 4;
            let kv: Vec<Vec<u8>> = gm.kv_bufs().iter().map(|(b, r)| gm.gpu.get::<u8>(b, 0, b.len() / r * n)).collect::<anyhow::Result<_>>().ok()?;
            Some((outs, kv))
        };
        // First run doubles as the CUDA-availability probe; every later arm must succeed
        // (a None there is a real failure, not a skip — Pass 58: no vacuous passes).
        let Some((step_outs, step_kv)) = run(100, false, &prompt, 4) else {
            crate::say!("skipping chunked-vs-step prefill test: no CUDA device");
            let _ = std::fs::remove_dir_all(&dir);
            return;
        };
        let (chunk_outs, chunk_kv) = run(8, false, &prompt, 4).expect("chunked arm");
        let (step4_outs, step4_kv) = run(100, false, &prompt4, 4).expect("step4 arm");
        let (single_outs, single_kv) = run(1, false, &prompt4, 4).expect("single-chunk arm");
        let (chunk1_outs, chunk1_kv) = run(1, false, &prompt4, 1).expect("chunk1 arm");
        let (step40_outs, step40_kv) = run(100, false, &prompt40, 4).expect("step40 arm");
        let (chunk40_outs, chunk40_kv) = run(8, false, &prompt40, 4).expect("chunk40 arm");
        let (short32_outs, short32_kv) = run(32, false, &prompt40, 256).expect("short32-chunk256 arm");
        let (chunk256_outs, chunk256_kv) = run(1, false, &prompt4, 256).expect("chunk256 arm");
        for (label, outs, kv) in [("chunk1", &chunk1_outs, &chunk1_kv), ("single-chunk", &single_outs, &single_kv)] {
            assert_eq!(step4_outs.len(), outs.len(), "{label}: step count");
            for (s, (a, b)) in step4_outs.iter().zip(outs).enumerate() {
                for (i, (x, y)) in a.iter().zip(b).enumerate() {
                    assert_eq!(x.to_bits(), y.to_bits(), "{label} decode step {s} logits[{i}]: step={x} {label}={y}");
                }
            }
            assert_eq!(step4_kv, *kv, "{label}: KV bytes diverge from step prefill");
        }
        for (label, outs, kv) in [("chunked", &chunk_outs, &chunk_kv)] {
            assert_eq!(step_outs.len(), outs.len(), "{label}: step count");
            for (s, (a, b)) in step_outs.iter().zip(outs).enumerate() {
                for (i, (x, y)) in a.iter().zip(b).enumerate() {
                    assert_eq!(x.to_bits(), y.to_bits(), "{label} decode step {s} logits[{i}]: step={x} {label}={y}");
                }
            }
            assert_eq!(step_kv, *kv, "{label}: KV bytes diverge from step prefill");
        }
        for (label, outs, kv) in [("chunk40", &chunk40_outs, &chunk40_kv), ("short32-chunk256", &short32_outs, &short32_kv)] {
            assert_eq!(step40_outs.len(), outs.len(), "{label}: step count");
            for (s, (a, b)) in step40_outs.iter().zip(outs).enumerate() {
                for (i, (x, y)) in a.iter().zip(b).enumerate() {
                    assert_eq!(x.to_bits(), y.to_bits(), "{label} decode step {s} logits[{i}]: step={x} {label}={y}");
                }
            }
            assert_eq!(step40_kv, *kv, "{label}: KV bytes diverge from step prefill");
        }
        assert_eq!(step4_outs.len(), chunk256_outs.len(), "chunk256: step count");
        for (s, (a, b)) in step4_outs.iter().zip(&chunk256_outs).enumerate() {
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                assert_eq!(x.to_bits(), y.to_bits(), "chunk256 decode step {s} logits[{i}]: step={x} chunk256={y}");
            }
        }
        assert_eq!(step4_kv, chunk256_kv, "chunk256: KV bytes diverge from step prefill");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Non-vacuous chunked gate (Pass 58, reviewer P0): with `STRATA_FORCE_CHUNKED_PREFILL=1`
    /// the §3.3 bypass is disabled, so this genuinely exercises the chunked body against step
    /// prefill on logits AND KV bytes. The converted stages (per-row GEMV projections/o-proj/
    /// FFN, per-row decode attention, separate residual adds) bit-match the step tree on the
    /// synthetic MoE fixture (Pass 62); the default (non-forced) run takes the same converted
    /// chunked path for covered archs (`exact_chunk_covered`), so this test now guards the
    /// conversion itself against regression.
    #[test]
    fn chunked_prefill_forced_matches_step_prefill() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap();
        let dir = std::env::temp_dir().join(format!("strata_chunked_forced_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (gguf_path, klsb_path) = write_synthetic_klsb_moe_gguf(&dir, "forced");
        let mut gg = Gguf::open_plain(&gguf_path).unwrap();
        gg.attach_klsb(&klsb_path).unwrap();
        let m = Model::load(&gg).unwrap();
        let prompt: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6];
        let had = std::env::var_os("STRATA_FORCE_CHUNKED_PREFILL");
        // SAFETY: serialized by PREFILL_ENV_LOCK; restored below.
        unsafe { std::env::set_var("STRATA_FORCE_CHUNKED_PREFILL", "1") };
        let run = |short: usize, chunk: usize| -> Option<(Vec<Vec<f32>>, Vec<Vec<u8>>)> {
            let gpu = crate::backend::open(Some("cuda"), 0).ok()?;
            let mut gm = GpuModel::load(&m, gpu, 32, chunk, 0, 0).ok()?;
            gm.short = short;
            let mut outs = vec![gm.prefill(&prompt).ok()?];
            let mut t = crate::ops::argmax(&outs[0]) as u32;
            for _ in 0..4 {
                let l = gm.step(t).ok()?;
                t = crate::ops::argmax(&l) as u32;
                outs.push(l);
            }
            let n = prompt.len() + 4;
            let kv: Vec<Vec<u8>> = gm.kv_bufs().iter().map(|(b, r)| gm.gpu.get::<u8>(b, 0, b.len() / r * n)).collect::<anyhow::Result<_>>().ok()?;
            Some((outs, kv))
        };
        let step = run(100, 4);
        let forced = run(8, 4);
        match had {
            Some(v) => unsafe { std::env::set_var("STRATA_FORCE_CHUNKED_PREFILL", v) },
            None => unsafe { std::env::remove_var("STRATA_FORCE_CHUNKED_PREFILL") },
        }
        let (Some((step_outs, step_kv)), Some((forced_outs, forced_kv))) = (step, forced) else {
            crate::say!("skipping forced-chunked gate test: no CUDA device");
            let _ = std::fs::remove_dir_all(&dir);
            return;
        };
        for (s, (a, b)) in step_outs.iter().zip(&forced_outs).enumerate() {
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                assert_eq!(x.to_bits(), y.to_bits(), "forced-chunked decode step {s} logits[{i}]: step={x} forced={y}");
            }
        }
        assert_eq!(step_kv, forced_kv, "forced-chunked: KV bytes diverge from step prefill");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Wave 9: qwen4exp-shaped HC/PLE/QSA/Delta/MoE with CPU-missed experts (`STRATA_EXPERT_MB=0`,
    /// `STRATA_KLSB_PREFILL_CPU_FRAC=0.5`) takes the admitted chunked grouped path and bit-matches the
    /// decode step on logits AND KV bytes: `short=1 == short=8`, chunk in {1, 4, 28}.
    #[test]
    fn qwen4exp_chunked_hc_ple_qsa_delta_matches_step_prefill() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap();
        let dir = std::env::temp_dir().join(format!("strata_qwen4exp_chunked_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (gguf_path, klsb_path) = write_synthetic_qwen4exp_klsb_gguf(&dir, "forced");
        let mut gg = Gguf::open_plain(&gguf_path).unwrap();
        gg.attach_klsb(&klsb_path).unwrap();
        let m = Model::load(&gg).unwrap();
        assert!(m.cfg.hc_n > 0 && m.cfg.idx_top_k > 0 && m.cfg.mhc_streams == 0 && m.cfg.n_embd_ple > 0);
        let prompt: Vec<u32> = (0..28).map(|i| (i % 7 + 1) as u32).collect();
        let had_force = std::env::var_os("STRATA_FORCE_CHUNKED_PREFILL");
        let had_expert = std::env::var_os("STRATA_EXPERT_MB");
        let had_frac = std::env::var_os("STRATA_KLSB_PREFILL_CPU_FRAC");
        // SAFETY: serialized by PREFILL_ENV_LOCK; all GpuModel::load calls below happen before restore.
        unsafe {
            std::env::set_var("STRATA_FORCE_CHUNKED_PREFILL", "1");
            std::env::set_var("STRATA_EXPERT_MB", "0");
            std::env::set_var("STRATA_KLSB_PREFILL_CPU_FRAC", "0.5");
        }
        let collect = |gm: &mut GpuModel, first: Vec<f32>| -> Option<(Vec<Vec<f32>>, Vec<Vec<u8>>)> {
            let mut outs = vec![first];
            let mut t = crate::ops::argmax(&outs[0]) as u32;
            for _ in 0..4 {
                let l = gm.step(t).ok()?;
                t = crate::ops::argmax(&l) as u32;
                outs.push(l);
            }
            let n = prompt.len() + 4;
            let kv: Vec<Vec<u8>> = gm.kv_bufs().iter().map(|(b, r)| gm.gpu.get::<u8>(b, 0, b.len() / r * n)).collect::<anyhow::Result<_>>().ok()?;
            Some((outs, kv))
        };
        let step = (|| -> Option<(Vec<Vec<f32>>, Vec<Vec<u8>>)> {
            let gpu = crate::backend::open(Some("cuda"), 0).ok()?;
            let mut gm = GpuModel::load(&m, gpu, 64, 4, 0, 0).ok()?;
            let first = gm.step_all(&prompt).ok()?;
            collect(&mut gm, first)
        })();
        let run = |short: usize, chunk: usize| -> Option<(Vec<Vec<f32>>, Vec<Vec<u8>>)> {
            let gpu = crate::backend::open(Some("cuda"), 0).ok()?;
            let mut gm = GpuModel::load(&m, gpu, 64, chunk, 0, 0).ok()?;
            gm.short = short;
            let first = gm.prefill(&prompt).ok()?;
            collect(&mut gm, first)
        };
        let cases = [(1usize, 1usize), (1, 4), (8, 4), (1, 28), (8, 28)];
        let got: Vec<Option<(Vec<Vec<f32>>, Vec<Vec<u8>>)>> = cases.iter().map(|&(sh, ch)| run(sh, ch)).collect();
        let restore = |had: Option<std::ffi::OsString>, key: &str| match had {
            Some(v) => unsafe { std::env::set_var(key, v) },
            None => unsafe { std::env::remove_var(key) },
        };
        restore(had_force, "STRATA_FORCE_CHUNKED_PREFILL");
        restore(had_expert, "STRATA_EXPERT_MB");
        restore(had_frac, "STRATA_KLSB_PREFILL_CPU_FRAC");
        let Some((step_outs, step_kv)) = step else {
            crate::say!("skipping qwen4exp chunked differential: no CUDA device");
            let _ = std::fs::remove_dir_all(&dir);
            return;
        };
        for (&(sh, ch), res) in cases.iter().zip(&got) {
            let label = format!("short={sh} chunk={ch}");
            let Some((outs, kv)) = res else { panic!("{label}: chunked prefill failed"); };
            assert_eq!(step_outs.len(), outs.len(), "{label}: step count");
            for (s, (a, b)) in step_outs.iter().zip(outs).enumerate() {
                assert_eq!(a.len(), b.len(), "{label} decode step {s}: logit count");
                for (i, (x, y)) in a.iter().zip(b).enumerate() {
                    assert_eq!(x.to_bits(), y.to_bits(), "{label} decode step {s} logits[{i}]: step={x} chunked={y}");
                }
            }
            assert_eq!(step_kv, *kv, "{label}: KV bytes diverge from step prefill");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// CPU whole-model cell (EXACTNESS §7/§9, Pass 62): the pure-CPU forward (`Model::step`
    /// — the CpuRunner path) bit-matches the GPU decode-step tree on logits and greedy
    /// tokens for both fixture shapes (synthetic MoE, dense fidelity pair): activation
    /// quantization (per-32 group scales), plain-GEMV tree orders, attention online-softmax
    /// split order, RoPE, norms, and f16 KV rounding all mirror the GPU kernels; GPU decode
    /// exp sites use `exp_rn` (§2.4) so CPU/GPU share one exp semantics. Determinism
    /// (step ≡ itself rerun) re-pinned here; step ≡ verify_tokens confluence lives in
    /// `verify_tokens_matches_step_bits_and_rollback`. Fixture-scale by design: the
    /// production CPU run is RAM-unbounded on ≤32 GiB boxes (tier + GGUF + sidecar working
    /// set ≫ RAM; aborted twice for imminent spill) — the production CPU anchor remains
    /// gated on a ≥64 GiB machine or a ≤12 GiB RAM-arena tier.
    #[test]
    fn cpu_whole_model_tokens_match_gpu_on_fixtures() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap();
        let dir = std::env::temp_dir().join(format!("strata_cpu_cell_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (moe_g, moe_k) = write_synthetic_klsb_moe_gguf(&dir, "cpucell");
        let (bf16_p, dense_g, dense_k) = crate::cpu_moe::klsb_test_util::make_fidelity_pair(&dir);
        let _ = bf16_p;
        let prompt: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 1, 2];
        for (label, gpath, kpath) in [("moe", &moe_g, &moe_k), ("dense", &dense_g, &dense_k)] {
            let mut gg = Gguf::open_plain(gpath).unwrap();
            gg.attach_klsb(kpath).unwrap();
            let m = Model::load(&gg).unwrap();
            // CPU whole-model forward.
            let mut st = crate::model::State::new(&m.cfg);
            let mut cpu_outs: Vec<Vec<f32>> = Vec::new();
            let mut last = Vec::new();
            for &tok in &prompt { last = m.step(&mut st, tok); }
            cpu_outs.push(last);
            let mut cpu_toks = Vec::new();
            for _ in 0..6 {
                let l = cpu_outs.last().unwrap();
                let nx = crate::ops::argmax(l) as u32;
                cpu_toks.push(nx);
                cpu_outs.push(m.step(&mut st, nx));
            }
            // GPU decode-step tree (short forces step_all; no chunked body involved).
            let Ok(gpu) = crate::backend::open(Some("cuda"), 0) else {
                crate::say!("skipping CPU-cell test: no CUDA device");
                let _ = std::fs::remove_dir_all(&dir);
                return;
            };
            let mut gm = GpuModel::load(&m, gpu, 64, 4, 0, 0).unwrap();
            gm.short = 1000;
            let mut gpu_outs = vec![gm.prefill(&prompt).unwrap()];
            let mut gpu_toks = Vec::new();
            for _ in 0..6 {
                let nx = crate::ops::argmax(gpu_outs.last().unwrap()) as u32;
                gpu_toks.push(nx);
                gpu_outs.push(gm.step(nx).unwrap());
            }
            assert_eq!(cpu_toks, gpu_toks, "{label}: CPU vs GPU greedy tokens diverge on fixture");
            assert_eq!(cpu_outs.len(), gpu_outs.len(), "{label}: position count");
            for (s, (a, b)) in cpu_outs.iter().zip(&gpu_outs).enumerate() {
                for (i, (x, y)) in a.iter().zip(b).enumerate() {
                    assert_eq!(x.to_bits(), y.to_bits(), "{label} CPU-vs-GPU pos {s} logits[{i}]: cpu={x} gpu={y}");
                }
            }
            // Determinism: rerun the CPU forward, must be bit-identical to itself.
            let mut st2 = crate::model::State::new(&m.cfg);
            let mut last = Vec::new();
            for &tok in prompt.iter().chain(cpu_toks.iter()) { last = m.step(&mut st2, tok); }
            for (x, y) in last.iter().zip(cpu_outs.last().unwrap()) {
                assert_eq!(x.to_bits(), y.to_bits(), "{label}: CPU forward not deterministic");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Fidelity on GPU (EXACTNESS.md §2.6, Pass 57): the BF16 fixture pair loaded through
    /// `GpuModel` — KLSB sidecar vs native BF16 with `STRATA_CANONICAL_BF16=1` — produces
    /// bit-identical logits at every position, identical greedy tokens, and identical KV
    /// bytes. The BF16 run takes the canonical tree kernels for dense (decoded marking) and
    /// routed experts (BF16 slot kernels); CPU-missed experts take the canonical CPU path.
    #[test]
    fn bf16_canonical_gpu_matches_klsb_logits_and_kv() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap();
        let dir = std::env::temp_dir().join(format!("strata_fid_gpu_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (bf16_path, q4_path, klsb_path) = crate::cpu_moe::klsb_test_util::make_fidelity_pair(&dir);
        let prompt: Vec<u32> = vec![1, 5, 9, 2, 7, 3, 11, 4];
        let run = |path: &std::path::Path, klsb: Option<&std::path::Path>| -> Option<(Vec<Vec<f32>>, Vec<u32>, Vec<Vec<u8>>)> {
            let mut gg = Gguf::open_plain(path).ok()?;
            if let Some(k) = klsb { gg.attach_klsb(k).ok()?; }
            let m = Model::load(&gg).ok()?;
            let gpu = crate::backend::open(Some("cuda"), 0).ok()?;
            let mut gm = GpuModel::load(&m, gpu, 32, 4, 0, 0).ok()?;
            let mut outs = vec![gm.prefill(&prompt).ok()?];
            let mut toks = Vec::new();
            for _ in 0..8 {
                let t = crate::ops::argmax(outs.last().unwrap()) as u32;
                toks.push(t);
                outs.push(gm.step(t).ok()?);
            }
            let n = prompt.len() + 8;
            let kv: Vec<Vec<u8>> = gm.kv_bufs().iter().map(|(b, r)| gm.gpu.get::<u8>(b, 0, b.len() / r * n)).collect::<anyhow::Result<_>>().ok()?;
            Some((outs, toks, kv))
        };
        let q4r = run(&q4_path, Some(&klsb_path));
        let had = std::env::var_os("STRATA_CANONICAL_BF16");
        // SAFETY: serialized by PREFILL_ENV_LOCK; restored below.
        unsafe { std::env::set_var("STRATA_CANONICAL_BF16", "1") };
        let exact0 = crate::cuda::TEST_BF16_EXPERT_EXACT_LAUNCHES.load(std::sync::atomic::Ordering::Relaxed);
        let plain0 = crate::cuda::TEST_BF16_EXPERT_PLAIN_LAUNCHES.load(std::sync::atomic::Ordering::Relaxed);
        let bf16r = run(&bf16_path, None);
        let exact_d = crate::cuda::TEST_BF16_EXPERT_EXACT_LAUNCHES.load(std::sync::atomic::Ordering::Relaxed) - exact0;
        let plain_d = crate::cuda::TEST_BF16_EXPERT_PLAIN_LAUNCHES.load(std::sync::atomic::Ordering::Relaxed) - plain0;
        match had {
            Some(v) => unsafe { std::env::set_var("STRATA_CANONICAL_BF16", v) },
            None => unsafe { std::env::remove_var("STRATA_CANONICAL_BF16") },
        }
        let (Some((lq, tq, kq)), Some((lb, tb, kb))) = (q4r, bf16r) else {
            crate::say!("skipping GPU BF16-canonical fidelity test: no CUDA device");
            let _ = std::fs::remove_dir_all(&dir);
            return;
        };
        assert_eq!(tq, tb, "GPU greedy tokens diverge: BF16-canonical vs KLSB");
        for (s, (a, b)) in lq.iter().zip(&lb).enumerate() {
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                assert_eq!(x.to_bits(), y.to_bits(), "GPU pos {s} logits[{i}]: klsb={x} bf16={y}");
            }
        }
        assert_eq!(kq, kb, "GPU KV bytes diverge: BF16-canonical vs KLSB");
        // Dispatch invariant (Pass 58, reviewer P1.4): canonical BF16 experts are served only
        // by the exact tree kernels — never by tensor-order/plain GEMV.
        assert!(exact_d > 0, "canonical BF16 GPU run launched no exact BF16 expert kernels");
        assert_eq!(plain_d, 0, "canonical BF16 GPU run launched {plain_d} plain (tensor-order) BF16 expert GEMV(s)");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Real-file end-to-end fidelity (Pass 58, reviewer P1.2): production BF16 GGUF under
    /// `STRATA_CANONICAL_BF16=1` vs production Q4_0+sidecar, same GPU numerics except
    /// provenance — logits at every position, greedy tokens, and KV bytes must be identical
    /// over the manifest prose prompt + 64 generated tokens. RAM-gated (≥16 GiB free) and
    /// single-attempt by design: both files are mmap-thrash-prone on this machine, so run it
    /// alone in a calm window (`--ignored --test-threads=1`); it skips cleanly when RAM is low.
    #[test]
    #[ignore = "real Qwen4 files (RS_REAL_GGUF/RS_REAL_KLSB/RS_REAL_BF16), RAM-gated; run alone in a calm window"]
    fn real_bf16_canonical_gpu_matches_klsb_logits() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap();
        let gguf_path = std::env::var("RS_REAL_GGUF").unwrap_or_else(|_| "../Qwen4-35B-A3B-Q4_0.gguf".to_owned());
        let klsb_path = std::env::var("RS_REAL_KLSB").unwrap_or_else(|_| "../Qwen4-35B-A3B-engram.v4.klsb".to_owned());
        let bf16_path = std::env::var("RS_REAL_BF16").unwrap_or_else(|_| "../Qwen4-35B-A3B-BF16.gguf".to_owned());
        for p in [&gguf_path, &klsb_path, &bf16_path] {
            if !std::path::Path::new(p).exists() {
                crate::say!("skipping real BF16-canonical end-to-end: missing {p}");
                return;
            }
        }
        let avail = crate::memory::available_ram().unwrap_or(0);
        if avail < (16u64 << 30) {
            crate::say!("skipping real BF16-canonical end-to-end: only {} MiB RAM available (need >= 16384 MiB; disk-thrash guard)", avail >> 20);
            return;
        }
        let prompt_text = "The history of the Roman empire spans many centuries. Trade networks connected distant provinces, and Roman law influenced later European institutions in lasting ways. ";
        let run = |path: &str, klsb: Option<&str>| -> Option<(Vec<Vec<f32>>, Vec<u32>, Vec<Vec<u8>>)> {
            let mut gg = Gguf::open_plain(std::path::Path::new(path)).ok()?;
            if let Some(k) = klsb { gg.attach_klsb(std::path::Path::new(k)).ok()?; }
            let m = Model::load(&gg).ok()?;
            let prompt = crate::tokenizer::Tokenizer::from_gguf(&gg).ok()?.encode(prompt_text).ok()?;
            let gpu = crate::backend::open(Some("cuda"), 0).ok()?;
            // ctx 512 (prompt + 64 steps), chunk 8, vram margin 384 for maximal expert residency.
            let mut gm = GpuModel::load(&m, gpu, 512, 8, 384, 0).ok()?;
            let mut outs = vec![gm.prefill(&prompt).ok()?];
            let mut toks = Vec::new();
            for _ in 0..64 {
                let t = crate::ops::argmax(outs.last().unwrap()) as u32;
                toks.push(t);
                outs.push(gm.step(t).ok()?);
            }
            let n = prompt.len() + 64;
            let kv: Vec<Vec<u8>> = gm.kv_bufs().iter().map(|(b, r)| gm.gpu.get::<u8>(b, 0, b.len() / r * n)).collect::<anyhow::Result<_>>().ok()?;
            Some((outs, toks, kv))
        };
        let q4r = run(&gguf_path, Some(&klsb_path));
        let had = std::env::var_os("STRATA_CANONICAL_BF16");
        // SAFETY: serialized by PREFILL_ENV_LOCK; restored below.
        unsafe { std::env::set_var("STRATA_CANONICAL_BF16", "1") };
        let exact0 = crate::cuda::TEST_BF16_EXPERT_EXACT_LAUNCHES.load(std::sync::atomic::Ordering::Relaxed);
        let plain0 = crate::cuda::TEST_BF16_EXPERT_PLAIN_LAUNCHES.load(std::sync::atomic::Ordering::Relaxed);
        let bf16r = run(&bf16_path, None);
        let exact_d = crate::cuda::TEST_BF16_EXPERT_EXACT_LAUNCHES.load(std::sync::atomic::Ordering::Relaxed) - exact0;
        let plain_d = crate::cuda::TEST_BF16_EXPERT_PLAIN_LAUNCHES.load(std::sync::atomic::Ordering::Relaxed) - plain0;
        match had {
            Some(v) => unsafe { std::env::set_var("STRATA_CANONICAL_BF16", v) },
            None => unsafe { std::env::remove_var("STRATA_CANONICAL_BF16") },
        }
        let (Some((lq, tq, kq)), Some((lb, tb, kb))) = (q4r, bf16r) else {
            panic!("real end-to-end run failed to complete (see log above)");
        };
        assert_eq!(tq, tb, "real-model greedy tokens diverge: BF16-canonical vs KLSB");
        assert_eq!(lq.len(), lb.len());
        for (s, (a, b)) in lq.iter().zip(&lb).enumerate() {
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                assert_eq!(x.to_bits(), y.to_bits(), "real pos {s} logits[{i}]: klsb={x} bf16={y}");
            }
        }
        assert_eq!(kq, kb, "real-model KV bytes diverge: BF16-canonical vs KLSB");
        assert!(exact_d > 0, "real canonical run launched no exact BF16 expert kernels");
        assert_eq!(plain_d, 0, "real canonical run launched {plain_d} plain (tensor-order) BF16 expert GEMV(s)");
        crate::say!("real BF16-canonical end-to-end: {} logit positions bitwise identical, exact_launches={exact_d}", lq.len());
    }

    /// Multi-slot parity (Pass 58, reviewer P3.9): two sequences decoded together in one
    /// batched serve load (`prefill_slots` + `step_batch`) produce bit-identical logits and
    /// tokens to the same sequences run alone. A batch-shape-dependent reduction order would
    /// diverge here (the Pass 54 class of bug, one level up).
    #[test]
    fn multi_slot_batch_matches_sequential_logits() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap();
        let dir = std::env::temp_dir().join(format!("strata_multislot_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (gguf_path, klsb_path) = write_synthetic_klsb_moe_gguf(&dir, "multislot");
        let mut gg = Gguf::open_plain(&gguf_path).unwrap();
        gg.attach_klsb(&klsb_path).unwrap();
        let m = Model::load(&gg).unwrap();
        let pa: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 1, 2];
        let pb: Vec<u32> = vec![6, 5, 4, 3, 2, 1, 6, 5, 4];
        let run_seq = |prompt: &[u32]| -> Option<Vec<Vec<f32>>> {
            let gpu = crate::backend::open(Some("cuda"), 0).ok()?;
            let mut gm = GpuModel::load(&m, gpu, 64, 4, 0, 0).ok()?;
            let mut outs = vec![gm.prefill(prompt).ok()?];
            let mut t = crate::ops::argmax(&outs[0]) as u32;
            for _ in 0..6 {
                let l = gm.step(t).ok()?;
                t = crate::ops::argmax(&l) as u32;
                outs.push(l);
            }
            Some(outs)
        };
        let run_batch = |gm: &mut GpuModel| -> Option<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
            let jobs = [
                (0usize, 0u64, &pa[..], 0usize, pa.len() - 1),
                (1usize, 0u64, &pb[..], 0usize, pb.len() - 1),
            ];
            let pre = gm.prefill_slots(&jobs, &mut |_| Ok(())).ok()?;
            let mut oa = vec![pre[0].0.clone()];
            let mut ob = vec![pre[1].0.clone()];
            let mut ta = crate::ops::argmax(&oa[0]) as u32;
            let mut tb = crate::ops::argmax(&ob[0]) as u32;
            for _ in 0..6 {
                let dec = gm.step_batch(&[(0, ta, true), (1, tb, true)]).ok()?;
                ta = dec[0].0;
                tb = dec[1].0;
                oa.push(dec[0].1.clone());
                ob.push(dec[1].1.clone());
            }
            Some((oa, ob))
        };
        let seq_a = run_seq(&pa);
        let seq_b = run_seq(&pb);
        let batch = {
            let gpu = crate::backend::open(Some("cuda"), 0);
            match gpu {
                Ok(gpu) => GpuModel::load_slots(&m, gpu, 64, 4, 0, 5).ok().and_then(|mut gm| run_batch(&mut gm)),
                Err(_) => None,
            }
        };
        let (Some(sa), Some(sb), Some((ba, bb))) = (seq_a, seq_b, batch) else {
            crate::say!("skipping multi-slot parity test: no CUDA device");
            let _ = std::fs::remove_dir_all(&dir);
            return;
        };
        for (label, want, got) in [("slot0", &sa, &ba), ("slot1", &sb, &bb)] {
            assert_eq!(want.len(), got.len(), "{label}: step count");
            for (s, (a, b)) in want.iter().zip(got).enumerate() {
                for (i, (x, y)) in a.iter().zip(b).enumerate() {
                    assert_eq!(x.to_bits(), y.to_bits(), "{label} step {s} logits[{i}]: sequential={x} batched={y}");
                }
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Spec × multi-slot combined cell (Pass 63, reviewer P2): two slots in one slots
    /// engine run greedy spec rounds (`verify` + `rollback`) interleaved under slot
    /// switching; every round's logits and kept tokens must match the same rounds run
    /// alone. Composition is where the bugs live (Pass 54 chunked, Pass 58 multi-slot).
    #[test]
    fn spec_rounds_interleaved_slots_match_sequential() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap();
        let dir = std::env::temp_dir().join(format!("strata_specslots_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (gguf_path, klsb_path) = write_synthetic_klsb_moe_gguf(&dir, "specslots");
        let mut gg = Gguf::open_plain(&gguf_path).unwrap();
        gg.attach_klsb(&klsb_path).unwrap();
        let m = Model::load(&gg).unwrap();
        let pa: Vec<u32> = vec![1, 2, 3, 4, 5, 6, 1, 2];
        let pb: Vec<u32> = vec![6, 5, 4, 3, 2, 1, 6, 5, 4];
        // One greedy spec round on the currently selected slot: feed [t, t, t]
        // (repeat-draft), keep the matched prefix (+1), next token is the argmax of
        // the row after the last kept token. Returns (round logits rows, next token).
        fn round(gm: &mut GpuModel, t: u32) -> Option<(Vec<Vec<f32>>, u32)> {
            let start = gm.pos;
            let rows = gm.verify(&[t, t, t]).ok()?;
            let am: Vec<u32> = rows.iter().map(|r| crate::ops::argmax(r) as u32).collect();
            let mut matched = 0usize;
            while matched < 2 && am[matched] == t {
                matched += 1;
            }
            gm.rollback(start, 1 + matched).ok()?;
            Some((rows, am[matched]))
        }
        let run_seq = |prompt: &[u32]| -> Option<(Vec<Vec<Vec<f32>>>, Vec<u32>)> {
            let gpu = crate::backend::open(Some("cuda"), 0).ok()?;
            let mut gm = GpuModel::load(&m, gpu, 64, 4, 0, 0).ok()?;
            let l0 = gm.prefill(prompt).ok()?;
            let mut t = crate::ops::argmax(&l0) as u32;
            let mut all = vec![vec![l0]];
            let mut ts = vec![t];
            for _ in 0..4 {
                let (rows, nt) = round(&mut gm, t)?;
                all.push(rows);
                ts.push(nt);
                t = nt;
            }
            Some((all, ts))
        };
        let seq_a = run_seq(&pa);
        let seq_b = run_seq(&pb);
        let batch = (|| -> Option<(Vec<Vec<Vec<f32>>>, Vec<u32>, Vec<Vec<Vec<f32>>>, Vec<u32>)> {
            let gpu = crate::backend::open(Some("cuda"), 0).ok()?;
            let mut gm = GpuModel::load_slots(&m, gpu, 64, 4, 0, 5).ok()?;
            let jobs = [
                (0usize, 0u64, &pa[..], 0usize, pa.len() - 1),
                (1usize, 0u64, &pb[..], 0usize, pb.len() - 1),
            ];
            let pre = gm.prefill_slots(&jobs, &mut |_| Ok(())).ok()?;
            let mut ta = crate::ops::argmax(&pre[0].0) as u32;
            let mut tb = crate::ops::argmax(&pre[1].0) as u32;
            let mut aa = vec![vec![pre[0].0.clone()]];
            let mut ab = vec![vec![pre[1].0.clone()]];
            let mut tsa = vec![ta];
            let mut tsb = vec![tb];
            for _ in 0..4 {
                gm.use_slot(0);
                let (rows, nt) = round(&mut gm, ta)?;
                aa.push(rows);
                tsa.push(nt);
                ta = nt;
                gm.use_slot(1);
                let (rows, nt) = round(&mut gm, tb)?;
                ab.push(rows);
                tsb.push(nt);
                tb = nt;
            }
            Some((aa, tsa, ab, tsb))
        })();
        let (Some((sa, tsa)), Some((sb, tsb)), Some((ba, tba, bb, tbb))) = (seq_a, seq_b, batch) else {
            crate::say!("skipping spec×slots test: no CUDA device");
            let _ = std::fs::remove_dir_all(&dir);
            return;
        };
        assert_eq!(tsa, tba, "slot0 kept-token stream");
        assert_eq!(tsb, tbb, "slot1 kept-token stream");
        for (label, want, got) in [("slot0", &sa, &ba), ("slot1", &sb, &bb)] {
            assert_eq!(want.len(), got.len(), "{label}: round count");
            for (s, (wr, gr)) in want.iter().zip(got).enumerate() {
                assert_eq!(wr.len(), gr.len(), "{label} round {s}: row count");
                for (r, (a, b)) in wr.iter().zip(gr).enumerate() {
                    for (i, (x, y)) in a.iter().zip(b).enumerate() {
                        assert_eq!(x.to_bits(), y.to_bits(), "{label} round {s} row {r} logits[{i}]: sequential={x} interleaved={y}");
                    }
                }
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prefill_packs_cpu_rows_after_gpu_rows_without_reordering_each_group() {
        let off = [0, 3, 5, 5, 6, 10];
        assert_eq!(pack_expert_rows(&off, &[0, 3]), [6..9, 0..2, 2..2, 9..10, 2..6]);
        assert_eq!(pack_expert_rows(&off, &[]), [0..3, 3..5, 5..5, 5..6, 6..10]);
    }

    #[test]
    fn prefill_cpu_split_uses_routed_rows_and_keeps_staged_experts_on_gpu_first() {
        let off = [0, 3, 4, 5, 15, 16];
        let mut missed = vec![0, 1, 2, 3, 4];
        assert_eq!(split_cpu_experts(&mut missed, &off, &[0, 1], 0.4, false, false), [2, 4]);
        assert_eq!(missed, [0, 1, 3]);
    }

    #[test]
    fn prefill_cpu_split_can_probe_a_small_batch_without_changing_fixed_shares() {
        let off = [0, 1, 4];
        let mut missed = vec![0, 1];
        assert!(split_cpu_experts(&mut missed, &off, &[], 0.02, true, true).is_empty());
        assert_eq!(split_cpu_experts(&mut missed, &off, &[], 0.02, false, true), [0]);
        assert_eq!(missed, [1]);
    }

    /// Under `--parallel`, `between` runs `Sched::run`. When only a shifted image slot (`rope_offset != 0`) decodes
    /// alone in `lone`, `Sched::run` leaves `self.cur` on that shifted slot, so `prefill_slots` must make an unshifted
    /// job slot current again before calling `batch_rows` for the next chunk.
    #[test]
    fn prefill_slots_restores_unshifted_slot_after_between_switches_to_shifted_slot() {
        let path = write_tiny_qwen3_gguf("shifted");
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        // ns > STEP_ROWS (4) enables `Batch` (`batch_cap() > 0`) for `prefill_slots`.
        let mut gm = GpuModel::load_slots(&m, StubBackend::new(), 64, 4, 0, 5).unwrap();
        assert!(gm.batch_cap() > 0);

        // Slot 0 holds an image prompt with a non-zero RoPE offset.
        gm.use_slot(0);
        gm.rope_offset = 7;

        let p1 = [1u32, 2, 3, 4, 5];
        let p2 = [6u32, 7, 8, 9, 10];
        let jobs = [(1usize, 0u64, &p1[..], 0usize, 4usize), (2usize, 0u64, &p2[..], 0usize, 4usize)];
        let mut between_calls = 0usize;
        let out = gm.prefill_slots(&jobs, &mut |g| {
            between_calls += 1;
            g.use_slot(0);
            Ok(())
        }).unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(between_calls, 2);
        assert_eq!(*gm.slot_pos(1), p1.len());
        assert_eq!(*gm.slot_pos(2), p2.len());
        assert_eq!(*gm.slot_pos(0), 0);
        assert!(gm.slot_shifted(0), "slot 0's rope_offset must remain intact");
        assert!(!gm.slot_shifted(gm.cur), "prefill_slots must leave an unshifted slot current");

        // Follow-up batched decode on the prefilled slots must also succeed.
        let dec = gm.step_batch(&[(1, 11, true), (2, 12, true)]).unwrap();
        assert_eq!(dec.len(), 2);
        assert_eq!(*gm.slot_pos(1), p1.len() + 1);
        assert_eq!(*gm.slot_pos(2), p2.len() + 1);
    }

    fn write_tiny_mtp_gguf(tag: &str, hc_n: usize) -> TempFile {
        let mut kvs = Vec::new();
        let w_s = |b: &mut Vec<u8>, s: &str| { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); };
        let w_kv = |b: &mut Vec<u8>, k: &str, t: u32, p: &[u8]| { w_s(b, k); b.extend(t.to_le_bytes()); b.extend(p); };
        let arch = if hc_n > 0 { "qwen3moe" } else { "qwen3" };
        let mut arch_v = Vec::new();
        w_s(&mut arch_v, arch);
        let mut kv_n = 0u64;
        let mut push_kv = |k: &str, t: u32, p: &[u8]| { w_kv(&mut kvs, k, t, p); kv_n += 1; };
        push_kv("general.architecture", 8, &arch_v);
        push_kv(&format!("{arch}.block_count"), 4, &2u32.to_le_bytes());
        push_kv(&format!("{arch}.nextn_predict_layers"), 4, &1u32.to_le_bytes());
        push_kv(&format!("{arch}.embedding_length"), 4, &64u32.to_le_bytes());
        push_kv(&format!("{arch}.feed_forward_length"), 4, &64u32.to_le_bytes());
        push_kv(&format!("{arch}.attention.head_count"), 4, &1u32.to_le_bytes());
        push_kv(&format!("{arch}.attention.head_count_kv"), 4, &1u32.to_le_bytes());
        push_kv(&format!("{arch}.attention.key_length"), 4, &64u32.to_le_bytes());
        push_kv(&format!("{arch}.attention.layer_norm_rms_epsilon"), 6, &1e-6f32.to_le_bytes());
        if hc_n > 0 {
            push_kv(&format!("{arch}.expert_count"), 4, &2u32.to_le_bytes());
            push_kv(&format!("{arch}.expert_used_count"), 4, &1u32.to_le_bytes());
            push_kv(&format!("{arch}.expert_feed_forward_length"), 4, &64u32.to_le_bytes());
            push_kv(&format!("{arch}.hyper_connection.count"), 4, &(hc_n as u32).to_le_bytes());
            push_kv(&format!("{arch}.hyper_connection.low_rank"), 4, &16u32.to_le_bytes());
        }

        let mut hdr = Vec::new();
        let mut body = Vec::new();
        let mut t_n = 0u64;
        let mut add_t = |name: &str, dims: &[u64]| {
            w_s(&mut hdr, name);
            hdr.extend((dims.len() as u32).to_le_bytes());
            for &d in dims { hdr.extend(d.to_le_bytes()); }
            hdr.extend(0u32.to_le_bytes()); // F32
            hdr.extend((body.len() as u64).to_le_bytes());
            let n: usize = dims.iter().product::<u64>() as usize;
            body.resize(body.len() + n * 4, 0);
            while body.len() % 32 != 0 { body.push(0); }
            t_n += 1;
        };
        let add_hc = |add: &mut dyn FnMut(&str, &[u64]), p: &str| {
            let d = (hc_n * 64) as u64;
            add(&format!("{p}norm.weight"), &[d]);
            add(&format!("{p}down.weight"), &[d, 16]);
            add(&format!("{p}up.weight"), &[16, d]);
        };

        add_t("token_embd.weight", &[64, 16]);
        add_t("output.weight", &[64, 16]);
        add_t("output_norm.weight", &[64]);
        if hc_n > 0 {
            add_hc(&mut add_t, "output_hc_");
        }
        for il in 0..2 {
            if hc_n > 0 {
                add_hc(&mut add_t, &format!("blk.{il}.hc_attn_"));
                add_hc(&mut add_t, &format!("blk.{il}.hc_ffn_"));
                add_t(&format!("blk.{il}.ffn_gate_inp.weight"), &[64, 2]);
                add_t(&format!("blk.{il}.ffn_gate_exps.weight"), &[64, 64, 2]);
                add_t(&format!("blk.{il}.ffn_up_exps.weight"), &[64, 64, 2]);
                add_t(&format!("blk.{il}.ffn_down_exps.weight"), &[64, 64, 2]);
            } else {
                add_t(&format!("blk.{il}.attn_norm.weight"), &[64]);
                add_t(&format!("blk.{il}.ffn_norm.weight"), &[64]);
                add_t(&format!("blk.{il}.ffn_gate.weight"), &[64, 64]);
                add_t(&format!("blk.{il}.ffn_up.weight"), &[64, 64]);
                add_t(&format!("blk.{il}.ffn_down.weight"), &[64, 64]);
            }
            add_t(&format!("blk.{il}.attn_q_norm.weight"), &[64]);
            add_t(&format!("blk.{il}.attn_k_norm.weight"), &[64]);
            add_t(&format!("blk.{il}.attn_q.weight"), &[64, 64]);
            add_t(&format!("blk.{il}.attn_k.weight"), &[64, 64]);
            add_t(&format!("blk.{il}.attn_v.weight"), &[64, 64]);
            add_t(&format!("blk.{il}.attn_output.weight"), &[64, 64]);
        }
        add_t("blk.1.nextn.enorm.weight", &[64]);
        add_t("blk.1.nextn.hnorm.weight", &[(hc_n.max(1) * 64) as u64]);
        add_t("blk.1.nextn.eh_proj.weight", &[128, 64]);
        if hc_n > 0 {
            add_hc(&mut add_t, "blk.1.nextn.hc_head_");
        } else {
            add_t("blk.1.nextn.shared_head_norm.weight", &[64]);
        }

        let mut gg = Vec::new();
        gg.extend(b"GGUF");
        gg.extend(3u32.to_le_bytes());
        gg.extend(t_n.to_le_bytes());
        gg.extend(kv_n.to_le_bytes());
        gg.extend(kvs);
        gg.extend(hdr);
        while gg.len() % 32 != 0 { gg.push(0); }
        gg.extend(body);

        let path = std::env::temp_dir().join(format!("strata_prefill_mtp_{}_{}.gguf", tag, std::process::id()));
        std::fs::write(&path, &gg).unwrap();
        TempFile(path)
    }

    #[test]
    fn prefill_hc_mtp_handles_single_token_trailing_and_initial_chunks() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let path = write_tiny_mtp_gguf("hc_mtp", 2);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();

        // Trailing 1-token chunk (5 = 4 + 1 with chunk=4, pos > 0) reproduces issue #282:
        // `t - 1 == 0` must not launch `rms_norm` with zero rows.
        let mut gm = GpuModel::load(&m, StubBackend::new(), 32, 4, 0, 2).unwrap();
        gm.short = 1;
        gm.prefill(&[1, 2, 3, 4, 5]).unwrap();
        assert_eq!(gm.pos, 5);
        assert_eq!(gm.mtp.as_ref().unwrap().pos, 4);
        assert!(gm.mtp_synced());
        gm.prefill(&[6]).unwrap();
        assert_eq!(gm.pos, 6);
        assert_eq!(gm.mtp.as_ref().unwrap().pos, 5);
        assert!(gm.mtp_synced());

        // Single-token chunk at pos == 0 (`skip == 1`, `tm == 0`) followed by a second 1-token chunk.
        let mut gm1 = GpuModel::load(&m, StubBackend::new(), 32, 1, 0, 2).unwrap();
        gm1.short = 1;
        gm1.prefill(&[1]).unwrap();
        assert_eq!(gm1.pos, 1);
        assert_eq!(gm1.mtp.as_ref().unwrap().pos, 0);
        assert!(gm1.mtp_synced());
        gm1.prefill(&[2]).unwrap();
        assert_eq!(gm1.pos, 2);
        assert_eq!(gm1.mtp.as_ref().unwrap().pos, 1);
        assert!(gm1.mtp_synced());
    }

    #[test]
    fn prefill_plain_mtp_handles_single_token_trailing_and_initial_chunks() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let path = write_tiny_mtp_gguf("plain_mtp", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();

        let mut gm = GpuModel::load(&m, StubBackend::new(), 32, 4, 0, 2).unwrap();
        gm.short = 1;
        gm.prefill(&[1, 2, 3, 4, 5]).unwrap();
        assert_eq!(gm.pos, 5);
        assert_eq!(gm.mtp.as_ref().unwrap().pos, 4);
        assert!(gm.mtp_synced());
        gm.prefill(&[6]).unwrap();
        assert_eq!(gm.pos, 6);
        assert_eq!(gm.mtp.as_ref().unwrap().pos, 5);
        assert!(gm.mtp_synced());

        let mut gm1 = GpuModel::load(&m, StubBackend::new(), 32, 1, 0, 2).unwrap();
        gm1.short = 1;
        gm1.prefill(&[1]).unwrap();
        assert_eq!(gm1.pos, 1);
        assert_eq!(gm1.mtp.as_ref().unwrap().pos, 0);
        assert!(gm1.mtp_synced());
        gm1.prefill(&[2]).unwrap();
        assert_eq!(gm1.pos, 2);
        assert_eq!(gm1.mtp.as_ref().unwrap().pos, 1);
        assert!(gm1.mtp_synced());
    }

    #[test]
    fn prompt_cache_rejects_directory_or_file_parent_without_binding_path() {
        let path = write_tiny_mtp_gguf("pc_dir_guard", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();

        let dir = std::env::temp_dir().join(format!("strata_pc_guard_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("regular.bin");
        std::fs::write(&file, b"not-a-dir").unwrap();

        let mut gm = GpuModel::load(&m, StubBackend::new(), 32, 4, 0, 2).unwrap();
        gm.cache_ram = 1 << 20;

        assert!(gm.load_prompt_cache(&dir).is_err(), "passing a directory directly must fail");
        assert!(gm.prompt_cache_path.is_none(), "failed directory load must not bind prompt_cache_path");

        let under_file = file.join("model.stratapc");
        assert!(gm.load_prompt_cache(&under_file).is_err(), "passing a file as parent directory must fail");
        assert!(gm.prompt_cache_path.is_none(), "failed file-parent load must not bind prompt_cache_path");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prompt_cache_per_model_files_survive_model_switch_and_flush_kept_reply() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let path_a = write_tiny_mtp_gguf("pc_model_a", 2);
        let path_b = write_tiny_mtp_gguf("pc_model_b", 0);
        let gg_a = Gguf::open(&path_a.0).unwrap();
        let gg_b = Gguf::open(&path_b.0).unwrap();
        let m_a = Model::load(&gg_a).unwrap();
        let m_b = Model::load(&gg_b).unwrap();

        let dir = std::env::temp_dir().join(format!("strata_pc_models_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let file_a = dir.join("model_a.stratapc");
        let file_b = dir.join("model_b.stratapc");

        // Model A prefills, keeps a reply in saved state, and flushes on unload.
        {
            let mut gm_a = GpuModel::load(&m_a, StubBackend::new(), 32, 4, 0, 2).unwrap();
            gm_a.short = 1;
            gm_a.cache_ram = 8 << 20;
            gm_a.load_prompt_cache(&file_a).unwrap();
            let (_, reused) = gm_a.prefill_cached(&[1, 2, 3, 4], 0, 3).unwrap();
            assert_eq!(reused, 0);
            assert!(file_a.exists());
            // Simulate a generated reply token kept in GPU state before model switch.
            gm_a.prefill(&[5]).unwrap();
            gm_a.save_state().unwrap();
            (gm_a.saved_ids, gm_a.saved_owner) = (vec![1, 2, 3, 4, 5], gm_a.owner);
            gm_a.sync_saved_to_prompt_cache().unwrap();
            // Drafter-off image turn must not overwrite the drafter-enabled cache file.
            let before = std::fs::read(&file_a).unwrap();
            let mtp = gm_a.mtp.take();
            gm_a.drafts_off = Some((mtp, None, None));
            gm_a.saved_ids = vec![9, 10, 11, 12, 13];
            gm_a.sync_saved_to_prompt_cache().unwrap();
            assert_eq!(std::fs::read(&file_a).unwrap(), before);
        }

        // Switching to Model B (different layout/fingerprint: k=0 vs k=2) writes its own cache file without touching Model A's.
        {
            let mut gm_b = GpuModel::load(&m_b, StubBackend::new(), 64, 4, 0, 0).unwrap();
            gm_b.short = 1;
            gm_b.cache_ram = 8 << 20;
            gm_b.load_prompt_cache(&file_b).unwrap();
            let (_, reused) = gm_b.prefill_cached(&[7, 8, 9, 10], 0, 3).unwrap();
            assert_eq!(reused, 0);
            assert!(file_b.exists());
            assert!(file_a.exists());
        }

        // Reloading Model A and Model B restores each model's cached tokens (including A's flushed reply).
        {
            let mut gm_a = GpuModel::load(&m_a, StubBackend::new(), 32, 4, 0, 2).unwrap();
            gm_a.short = 1;
            gm_a.cache_ram = 8 << 20;
            gm_a.load_prompt_cache(&file_a).unwrap();
            let (_, reused_a) = gm_a.prefill_cached(&[1, 2, 3, 4, 5, 6], 0, 5).unwrap();
            assert_eq!(reused_a, 5, "Model A must reuse its flushed prompt + reply tokens after Model B ran");

            let mut gm_b = GpuModel::load(&m_b, StubBackend::new(), 64, 4, 0, 0).unwrap();
            gm_b.short = 1;
            gm_b.cache_ram = 8 << 20;
            gm_b.load_prompt_cache(&file_b).unwrap();
            let (_, reused_b) = gm_b.prefill_cached(&[7, 8, 9, 11], 0, 3).unwrap();
            assert_eq!(reused_b, 3, "Model B must reuse its own cached prefix after Model A reloaded");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prompt_cache_keeps_the_history_before_a_kept_reply() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // A kept reply's state supersedes the state at the end of its history, but a next turn that renders the
        // reply differently (its reasoning dropped) continues only that history. In memory the stash serves it;
        // after a restart the prompt cache file must too.
        let path = write_tiny_mtp_gguf("pc_stash", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let dir = std::env::temp_dir().join(format!("strata_pc_stash_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let file = dir.join("stash.stratapc");
        {
            let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
            gm.short = 1;
            gm.cache_ram = 8 << 20;
            gm.load_prompt_cache(&file).unwrap();
            // History [1, 2, 3] (kept), generation prompt [4], then a reply token 5 kept as the saved state.
            let (_, reused) = gm.prefill_cached(&[1, 2, 3, 4], 0, 3).unwrap();
            assert_eq!(reused, 0);
            gm.prefill(&[5]).unwrap();
            gm.save_reply_state(0).unwrap();
            (gm.saved_ids, gm.saved_owner, gm.reply_kept) = (vec![1, 2, 3, 4, 5], gm.owner, true);
            gm.sync_saved_to_prompt_cache().unwrap();
        }
        let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
        gm.short = 1;
        gm.cache_ram = 8 << 20;
        gm.load_prompt_cache(&file).unwrap();
        // The next turn renders the reply as 6, not 5: only the history before it is a prefix.
        let (_, reused) = gm.prefill_cached(&[1, 2, 3, 6, 7, 8], 0, 5).unwrap();
        assert_eq!(reused, 3, "the history before the kept reply must survive a restart");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prompt_cache_keeps_the_reply_when_cache_ram_holds_one_state() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // `--cache-ram` room for the kept reply's state but not for it and the history before it as well: the reply
        // stays parked (and in the file), the history is left out, rather than the history pushing the reply out.
        let path = write_tiny_mtp_gguf("pc_evict", 0);
        let gg = Gguf::open(&path.0).unwrap();
        let m = Model::load(&gg).unwrap();
        let dir = std::env::temp_dir().join(format!("strata_pc_evict_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let file = dir.join("evict.stratapc");
        let mut gm = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
        gm.short = 1;
        gm.cache_ram = 8 << 20;
        gm.load_prompt_cache(&file).unwrap();
        gm.prefill_cached(&[1, 2, 3, 4], 0, 3).unwrap();
        gm.prefill(&[5]).unwrap();
        gm.save_reply_state(0).unwrap();
        (gm.saved_ids, gm.saved_owner, gm.reply_kept) = (vec![1, 2, 3, 4, 5], gm.owner, true);
        let reply = gm.snapshot_saved(usize::MAX).unwrap().unwrap();
        let stash = gm.stash_parked(&reply).unwrap().unwrap();
        gm.cache_ram = reply.bytes() + stash.bytes() - 1;
        gm.sync_saved_to_prompt_cache().unwrap();
        assert!(gm.parked.iter().any(|p| p.ids == [1, 2, 3, 4, 5]), "the kept reply's state must stay parked");
        let mut gm2 = GpuModel::load(&m, StubBackend::new(), 64, 4, 0, 0).unwrap();
        gm2.short = 1;
        gm2.cache_ram = 8 << 20;
        gm2.load_prompt_cache(&file).unwrap();
        let (_, reused) = gm2.prefill_cached(&[1, 2, 3, 4, 5, 6, 7], 0, 6).unwrap();
        assert_eq!(reused, 5, "a turn that keeps the reply continues its state after a restart");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prompt_cache_failed_validation_does_not_bind_or_overwrite_existing_file() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let path_a = write_tiny_mtp_gguf("pc_nobind_a", 2);
        let path_b = write_tiny_mtp_gguf("pc_nobind_b", 0);
        let gg_a = Gguf::open(&path_a.0).unwrap();
        let gg_b = Gguf::open(&path_b.0).unwrap();
        let m_a = Model::load(&gg_a).unwrap();
        let m_b = Model::load(&gg_b).unwrap();

        let dir = std::env::temp_dir().join(format!("strata_pc_nobind_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Unrelated non-STRATAPC file must not be bound or overwritten.
        let unrelated = dir.join("notes.txt");
        let sentinel = b"important user notes";
        std::fs::write(&unrelated, sentinel).unwrap();
        {
            let mut gm = GpuModel::load(&m_a, StubBackend::new(), 32, 4, 0, 2).unwrap();
            gm.short = 1;
            gm.cache_ram = 8 << 20;
            assert!(gm.load_prompt_cache(&unrelated).is_err());
            assert!(gm.prompt_cache_path.is_none(), "non-STRATAPC load error must not bind prompt_cache_path");
            gm.prefill_cached(&[1, 2, 3, 4], 0, 3).unwrap();
            gm.sync_saved_to_prompt_cache().unwrap();
            assert_eq!(std::fs::read(&unrelated).unwrap(), sentinel);
        }

        // 2. Truncated/corrupt STRATAPC file must not be bound or overwritten.
        let corrupt = dir.join("corrupt.stratapc");
        let corrupt_bytes = b"STRATAPC\x01\x00\x00\x00";
        std::fs::write(&corrupt, corrupt_bytes).unwrap();
        {
            let mut gm = GpuModel::load(&m_a, StubBackend::new(), 32, 4, 0, 2).unwrap();
            gm.short = 1;
            gm.cache_ram = 8 << 20;
            assert!(gm.load_prompt_cache(&corrupt).is_err());
            assert!(gm.prompt_cache_path.is_none(), "corrupt file load error must not bind prompt_cache_path");
            gm.prefill_cached(&[1, 2, 3, 4], 0, 3).unwrap();
            gm.sync_saved_to_prompt_cache().unwrap();
            assert_eq!(std::fs::read(&corrupt).unwrap(), corrupt_bytes);
        }

        // 3. Incompatible fingerprint (Model B loading Model A's file) must not bind or clobber Model A's cache.
        let shared = dir.join("shared.stratapc");
        {
            let mut gm_a = GpuModel::load(&m_a, StubBackend::new(), 32, 4, 0, 2).unwrap();
            gm_a.short = 1;
            gm_a.cache_ram = 8 << 20;
            gm_a.load_prompt_cache(&shared).unwrap();
            gm_a.prefill_cached(&[1, 2, 3, 4], 0, 3).unwrap();
            assert!(shared.exists());
        }
        let saved_a = std::fs::read(&shared).unwrap();
        {
            let mut gm_b = GpuModel::load(&m_b, StubBackend::new(), 64, 4, 0, 0).unwrap();
            gm_b.short = 1;
            gm_b.cache_ram = 8 << 20;
            assert!(gm_b.load_prompt_cache(&shared).is_err());
            assert!(gm_b.prompt_cache_path.is_none(), "fingerprint mismatch must not bind prompt_cache_path");
            gm_b.prefill_cached(&[7, 8, 9, 10], 0, 3).unwrap();
            gm_b.sync_saved_to_prompt_cache().unwrap();
            assert_eq!(std::fs::read(&shared).unwrap(), saved_a, "rejected cache file must remain intact");
        }
        // Model A can still reload its intact cache after Model B refused it.
        {
            let mut gm_a = GpuModel::load(&m_a, StubBackend::new(), 32, 4, 0, 2).unwrap();
            gm_a.short = 1;
            gm_a.cache_ram = 8 << 20;
            gm_a.load_prompt_cache(&shared).unwrap();
            let (_, reused) = gm_a.prefill_cached(&[1, 2, 3, 5], 0, 3).unwrap();
            assert_eq!(reused, 3);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn engram_arena_base_tile_matches_rebased_tile() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(gpu) = crate::cuda::Gpu::new(0) else { crate::say!("skipping engram arena parity: no CUDA device"); return; };
        let b: &dyn Backend = &gpu;
        let mut arena: Option<super::EngramArena> = None;
        let locked_before = crate::memory::locked_bytes();
        let pinned_before = super::pf_fix_counters().engram_arena_pinned_bytes;
        let pread_before = super::pf_fix_counters().engram_arena_pread_bytes;
        for (bitmap, compact, idx_width) in [(false, true, 4u8), (true, false, 8), (false, false, 8)] {
            let dir = std::env::temp_dir().join(format!("rs-engram-arena-{}-{}-{}-{}",
                std::process::id(), bitmap as u8, compact as u8, idx_width));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let (gguf_path, klsb_path) = write_synthetic_klsb_moe_gguf_v4(&dir, "arena", bitmap, compact, idx_width);
            let mut gg = Gguf::open_plain(&gguf_path).unwrap();
            gg.attach_klsb(&klsb_path).unwrap();
            let m = Model::load(&gg).unwrap();
            let table = super::engram_span_table(&m);
            let al = super::engram_layer_desc(&m, 0, &table).expect("synthetic v4 layer must be arena-eligible");
            let arena = arena.get_or_insert_with(|| super::engram_arena_init_budget(&m, b, 16 << 20)
                .expect("pinned arena registration failed"));
            let after = super::pf_fix_counters();
            assert!(after.engram_arena_pinned_bytes > pinned_before, "pinned arena bytes not charged");
            assert!(crate::memory::locked_bytes() >= locked_before + (after.engram_arena_pinned_bytes - pinned_before));
            arena.prepare_slot(&al);
            let experts = [1usize, 3];
            let pread = arena.fill(&al, &experts).unwrap();
            assert!(pread > 0, "arena fill must pread active rows");
            assert!(arena.fill(&al, &experts).unwrap() == 0, "repeat fill must skip populated experts");
            assert!(super::pf_fix_counters().engram_arena_pread_bytes >= pread_before + pread);

            let ks = m.klsb_slice(&m.w.layer(0, super::MATS[0]).unwrap()).unwrap();
            let n_exp = m.cfg.n_expert;
            let mat = &al.mats[0];
            let rows_e = m.w.layer(0, super::MATS[0]).unwrap().expert(0, n_exp).rows;
            let cols = m.w.layer(0, super::MATS[0]).unwrap().expert(0, n_exp).cols;
            let elems_e = mat.elems_e;
            let rec_s = ks.klsb.rec_slice(ks.entry).unwrap();
            let whole = m.w.layer(0, super::MATS[0]).unwrap();

            let mut tiles_rebased: Vec<u64> = Vec::new();
            let mut tiles_base: Vec<u64> = Vec::new();
            let mut keep: Vec<Buf> = Vec::new();
            for (ti, &e) in experts.iter().enumerate() {
                let (rs, re, idx_buf) = crate::expert_cache::klsb_validated_upload(&ks, e as u64 * mat.blocks_e, mat.blocks_e).unwrap();
                let q4_dev = b.alloc(mat.bytes_e).unwrap();
                b.htod(&whole.data[e * mat.bytes_e..(e + 1) * mat.bytes_e], &q4_dev, 0).unwrap();
                let rec_dev = b.alloc((re - rs) as usize).unwrap();
                b.htod(&rec_s[rs..re], &rec_dev, 0).unwrap();
                let idx_dev = b.alloc(idx_buf.len()).unwrap();
                b.htod(&idx_buf, &idx_dev, 0).unwrap();
                let m0 = if ti == 0 { 0 } else { 9 };
                let cnt = if ti == 0 { 9 } else { 5 };
                tiles_rebased.extend_from_slice(&[q4_dev.addr(), rec_dev.addr(), idx_dev.addr(), (m0 as u64) | ((cnt as u64) << 32)]);
                let (q4, rec, idx, elem_base, n_elems) = arena.bases(&al, e, 0);
                tiles_base.extend_from_slice(&crate::cuda::Gpu::klsb_gemm_grouped_base_tile(
                    q4, rec, idx, m0, cnt, elem_base, n_elems));
                assert_eq!(n_elems, ks.entry.n_elems);
                assert_eq!(elem_base, e as u64 * elems_e);
                keep.push(q4_dev);
                keep.push(rec_dev);
                keep.push(idx_dev);
            }
            let xrows: Vec<i32> = vec![4, 0, 2, 1, 4, 3, 0, 2, 1, 3, 0, 4, 1, 2];
            let xrow_dev = b.zeros::<i32>(xrows.len()).unwrap();
            b.put(&xrows, &xrow_dev, 0).unwrap();
            let xs: Vec<f32> = (0..(xrows.len() + 4) * cols).map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.004).collect();
            let x_buf = b.zeros::<f32>(xs.len()).unwrap();
            b.put(&xs, &x_buf, 0).unwrap();
            let y_rebased = b.zeros::<f32>(xrows.len() * rows_e).unwrap();
            let y_base = b.zeros::<f32>(xrows.len() * rows_e).unwrap();
            b.sync().unwrap();
            let flags = crate::backend::klsb_kernel_flags(ks.entry.version, ks.entry.idx_width,
                ks.entry.v4_bitmap_mode, ks.entry.v4_compact_pool);
            let nt = xs.len() / cols;
            let tr_dev = b.zeros::<u64>(tiles_rebased.len()).unwrap();
            let tb_dev = b.zeros::<u64>(tiles_base.len()).unwrap();
            b.put(&tiles_rebased, &tr_dev, 0).unwrap();
            b.put(&tiles_base, &tb_dev, 0).unwrap();
            b.sync().unwrap();
            b.klsb_gemm_grouped_mode(rows_e, cols, tr_dev.addr(), &tiles_rebased,
                x_buf.addr(), cols, nt, xrow_dev.addr(), y_rebased.addr(), rows_e, 0.75, 0, flags).unwrap();
            b.sync().unwrap();
            b.klsb_gemm_grouped_base_mode(rows_e, cols, tb_dev.addr(), &tiles_base,
                x_buf.addr(), cols, nt, xrow_dev.addr(), y_base.addr(), rows_e, 0.75, 0, flags).unwrap();
            b.sync().unwrap();
            let yr: Vec<f32> = b.get(&y_rebased, 0, xrows.len() * rows_e).unwrap();
            let yb: Vec<f32> = b.get(&y_base, 0, xrows.len() * rows_e).unwrap();
            assert_eq!(yb.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                       yr.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                       "arena backed 6-word tile must be bit-identical to rebased 4-word tile");
            assert!(yb.iter().any(|v| *v != 0.0), "parity test produced no nonzero output");
            drop(keep);
            drop(m);
            drop(gg);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn pf_coalesced_tiles_match_m_subchunks() {
        const GEMM_BM: usize = crate::backend::GEMM_BM;
        let lens = [0usize, 7, 128, 300, 1025];
        let mut off = vec![0usize; lens.len() + 1];
        for (e, &n) in lens.iter().enumerate() { off[e + 1] = off[e] + n; }
        let row_ranges: Vec<_> = off.windows(2).map(|p| p[0]..p[1]).collect();
        let base = row_ranges[0].start;
        let (q4, rec, idx, n_elems) = (0x7777u64, 0x8888u64, 0x9999u64, 0x5678u64);
        let unop_tiles: Vec<u64> = (0..lens.len()).flat_map(|e| {
            let r = &row_ranges[e];
            r.clone().step_by(GEMM_BM).flat_map(move |m0| {
                let cnt = GEMM_BM.min(r.end - m0);
                crate::cuda::Gpu::klsb_gemm_grouped_base_tile(
                    q4, rec, idx, m0 - base, cnt, e as u64 * 4096, n_elems).to_vec()
            }).collect::<Vec<_>>()
        }).collect();
        let coal_tiles: Vec<u64> = (0..lens.len()).filter(|&e| !row_ranges[e].is_empty()).flat_map(|e| {
            let r = &row_ranges[e];
            crate::cuda::Gpu::klsb_gemm_grouped_base_tile(
                q4, rec, idx, r.start - base, r.end - r.start, e as u64 * 4096, n_elems).to_vec()
        }).collect();
        let expand = |tiles: &[u64], ntw: usize| -> Vec<(usize, [u64; 5])> {
            tiles.chunks_exact(6).flat_map(|t| {
                let mc = t[3];
                let m0 = mc as u32 as usize;
                let cnt = (mc >> 32) as usize;
                let key = [t[0], t[1], t[2], t[4], t[5]];
                (0..cnt.div_ceil(ntw)).flat_map(move |c| {
                    let c0 = c * ntw;
                    let num = ntw.min(cnt - c0);
                    (0..num).map(move |tok| (m0 + c0 + tok, key))
                }).collect::<Vec<_>>()
            }).collect()
        };
        assert_eq!(unop_tiles.len() / 6, lens.iter().map(|&n| n.div_ceil(GEMM_BM)).sum::<usize>());
        assert_eq!(coal_tiles.len() / 6, lens.iter().filter(|&&n| n > 0).count());
        assert!(coal_tiles.len() < unop_tiles.len());
        assert_eq!(expand(&unop_tiles, 32), expand(&coal_tiles, 32));
        let unop4: Vec<u64> = unop_tiles.chunks_exact(6).flat_map(|t| [t[0], t[1], t[2], t[3]]).collect();
        let coal4: Vec<u64> = coal_tiles.chunks_exact(6).flat_map(|t| [t[0], t[1], t[2], t[3]]).collect();
        let expand4 = |tiles: &[u64]| -> Vec<(usize, [u64; 3])> {
            tiles.chunks_exact(4).flat_map(|t| {
                let mc = t[3];
                let m0 = mc as u32 as usize;
                let cnt = (mc >> 32) as usize;
                let key = [t[0], t[1], t[2]];
                (0..cnt.div_ceil(8)).flat_map(move |c| {
                    let c0 = c * 8;
                    let num = 8.min(cnt - c0);
                    (0..num).map(move |tok| (m0 + c0 + tok, key))
                }).collect::<Vec<_>>()
            }).collect()
        };
        assert_eq!(expand4(&unop4), expand4(&coal4));
        let mut keys: Vec<_> = coal_tiles.chunks_exact(6).map(|t| [t[0], t[1], t[2], t[4]]).collect();
        keys.sort_unstable();
        keys.dedup();
        assert_eq!(keys.len(), coal_tiles.len() / 6);

        let (rows, cols) = (2048usize, 512usize);
        let cap = super::pf_base_stage_tile_cap(rows, cols);
        assert_eq!(cap * rows * cols * 2, 512usize << 20);
        let n_tiles = cap * 3 + 7;
        let mut seen = Vec::new();
        let mut off = 0;
        while off < n_tiles {
            let n = cap.min(n_tiles - off);
            assert!(n * rows * cols * 2 <= 512usize << 20);
            seen.extend(off..off + n);
            off += n;
        }
        assert_eq!(seen, (0..n_tiles).collect::<Vec<_>>());
    }

    #[test]
    fn pf_coalesced_base_tiles_bit_exact() {
        let Ok(gpu) = crate::cuda::Gpu::new(0) else { crate::say!("skipping coalesced base tile parity: no CUDA device"); return; };
        let b: &dyn Backend = &gpu;
        let (rows_e, cols, n_exp, t, k) = (64usize, 256usize, 4usize, 160usize, 8usize);
        let elems_e = rows_e * cols;
        let (q4, rec_s, mut idx_s) = synthetic_klsb_records(elems_e * n_exp, cols, 0x99, Some((false, true, 4)));
        idx_s.extend_from_slice(&(rec_s.len() as u32).to_le_bytes());
        let q4_dev = b.alloc(q4.len()).unwrap();
        b.htod(&q4, &q4_dev, 0).unwrap();
        let rec_dev = b.alloc(rec_s.len()).unwrap();
        b.htod(&rec_s, &rec_dev, 0).unwrap();
        let idx_dev = b.alloc(idx_s.len()).unwrap();
        b.htod(&idx_s, &idx_dev, 0).unwrap();
        let bases = (q4_dev.addr(), rec_dev.addr(), idx_dev.addr());
        let ids: Vec<u32> = (0..t).flat_map(|ti| (0..k).map(move |j| ((ti + j) % n_exp) as u32)).collect();
        let mut off = vec![0usize; n_exp + 1];
        for &e in &ids { off[e as usize + 1] += 1; }
        for e in 0..n_exp { off[e + 1] += off[e]; }
        let row_ranges: Vec<_> = off.windows(2).map(|p| p[0]..p[1]).collect();
        let mut fill: Vec<_> = row_ranges.iter().map(|r| r.start).collect();
        let (mut xrow, mut inv) = (vec![0i32; t * k], vec![0i32; t * k]);
        for (i, &e) in ids.iter().enumerate() {
            let slot = &mut fill[e as usize];
            xrow[*slot] = (i / k) as i32;
            inv[i] = *slot as i32;
            *slot += 1;
        }
        let mut seed = 0x2545_F491u32;
        let mut rnd = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        let xs: Vec<f32> = (0..t * cols).map(|_| (((rnd() % 2001) as i32 - 1000) as f32) * 0.004).collect();
        let x_buf = b.zeros::<f32>(xs.len()).unwrap();
        b.put(&xs, &x_buf, 0).unwrap();
        let xrow_dev = b.zeros::<i32>(xrow.len()).unwrap();
        b.put(&xrow, &xrow_dev, 0).unwrap();
        let build = |coalesced: bool| -> Vec<u64> {
            (0..n_exp).flat_map(|e| {
                let r = &row_ranges[e];
                let ranges: Vec<(usize, usize)> = if coalesced {
                    vec![(r.start, r.end - r.start)]
                } else {
                    r.clone().step_by(crate::backend::GEMM_BM)
                        .map(|m0| (m0, crate::backend::GEMM_BM.min(r.end - m0))).collect()
                };
                ranges.into_iter().flat_map(move |(m0, cnt)| {
                    crate::cuda::Gpu::klsb_gemm_grouped_base_tile(
                        bases.0, bases.1, bases.2, m0, cnt, e as u64 * elems_e as u64, 0).to_vec()
                }).collect::<Vec<_>>()
            }).collect()
        };
        let unop = build(false);
        let coal = build(true);
        assert_eq!(coal.len(), 6 * n_exp);
        assert!(unop.len() > coal.len(), "unoptimized tile list must have redundant M-subchunks");
        let run = |tiles: &[u64]| -> Vec<f32> {
            let tb = b.zeros::<u64>(tiles.len()).unwrap();
            b.put(tiles, &tb, 0).unwrap();
            let y = b.zeros::<f32>(t * k * rows_e).unwrap();
            b.sync().unwrap();
            gpu.klsb_gemm_grouped_base_mode(rows_e, cols, tb.addr(), tiles,
                x_buf.addr(), cols, t, xrow_dev.addr(), y.addr(), rows_e, 0.75, 0,
                crate::backend::klsb_kernel_flags(4, 4, false, true)).unwrap();
            b.sync().unwrap();
            b.get(&y, 0, t * k * rows_e).unwrap()
        };
        let yu = run(&unop);
        let yc = run(&coal);
        assert!(yc.iter().any(|v| *v != 0.0), "coalesced parity produced no nonzero output");
        assert_eq!(yc.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                   yu.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                   "coalesced base tiles must be bit-identical to M-subchunk tiles");
        let _ = inv;
    }
}

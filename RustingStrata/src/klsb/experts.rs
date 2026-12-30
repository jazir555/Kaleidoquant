//! Reuse exact BF16 weights for routed experts that miss the GPU. The cache belongs
//! to a single sidecar and stores unscaled bits, never activations or dot products.

use super::{Klsb, KlsbSlice, bf16_bits_to_f32, exact_tree};
use crate::model::Model;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};
use std::time::Instant;

type Key = (usize, u64, usize);
type Slot = Arc<OnceLock<Arc<[u16]>>>;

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
    pub warm_spans: u64,
    pub warm_bytes: u64,
    pub warm_ops: u64,
    pub warm_skipped: u64,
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
/// Wave 3 (C): Matrix serves resolved from the per-thread weak slot cache (no cache lock, no
/// HashMap lookup, no probation mutation). A TLS hit still bumps G_HITS; every 32nd hit for a
/// key re-marks the entry under the lock (`Cache::hit`) so CLOCK second-chance semantics are
/// preserved at 1/32 the lock rate. Eviction can reclaim a TLS-cached matrix between marks;
/// the next serve then falls through `reserve` (probation re-admits on the following serve) —
/// residency only: bypass and cached dots are bit-identical, so no token changes.
static G_TLS_HITS: AtomicU64 = AtomicU64::new(0);
static G_TLS_MARKS: AtomicU64 = AtomicU64::new(0);

/// (tls_serves_without_lock, lock_re_marks) for the `Matrix::new` hot path.
pub fn tls_slot_stats() -> (u64, u64) {
    (G_TLS_HITS.load(Relaxed), G_TLS_MARKS.load(Relaxed))
}

/// Wave 5 decode-once kill-switch (default ON): `STRATA_PF_DECODE_ONCE=0` restores the legacy
/// two-touch probation admission, the fixed load-time capacity, and the prefill CPU-first
/// diversion of exact-cache-warm experts (`gpu_model::prefill`). Bisect only.
static DECODE_ONCE_ON: LazyLock<bool> = LazyLock::new(|| {
    std::env::var_os("STRATA_PF_DECODE_ONCE").map_or(true, |v| v != "0")
});

pub(crate) fn decode_once_enabled() -> bool { *DECODE_ONCE_ON }

#[cfg(test)]
thread_local! {
    static WINDOW_OFF_FOR_TEST: std::cell::Cell<bool> = std::cell::Cell::new(false);
}

#[cfg(test)]
pub(crate) fn set_window_off_for_test(on: bool) {
    WINDOW_OFF_FOR_TEST.with(|c| c.set(on));
}

/// Wave 6 fill-before-serve kill-switch (default ON): an admitted-but-cold slot
/// is filled (singleflight `OnceLock`) and served from the packed bits instead
/// of bypassing per row. `STRATA_PF_FILL_FIRST=0` restores the legacy bypass.
/// Byte-identical either way: `fill` and the v4 row kernels both decode via
/// `reconstruct_bf16_cached_*_v4` (klsb.rs) and the parity test
/// (`cold_row_tiled_dot_matches_cached_and_existing_bits`) asserts the bits.
static FILL_FIRST_ON: LazyLock<bool> = LazyLock::new(|| {
    std::env::var_os("STRATA_PF_FILL_FIRST").map_or(true, |v| v != "0")
});

pub(crate) fn fill_first_enabled() -> bool { *FILL_FIRST_ON }

/// Wave 5 decode-phase counters (run-wide; residency/timing only, no logit bit moves):
/// entropy-decode fills and their wall time, re-decodes of an already-filled key (the headline
/// `PF_REDECODE` cost — target equals the distinct-expert count once each), the `fill_missing`
/// wall reported by the CPU serve, tier-resolve/full-bypass serve times from `dot_chunk` /
/// `dot_flat_chunk`, exact-cache growth bytes admitted under the governor room, and in-window
/// first-touch admissions.
static G_DECODE_FILLS: AtomicU64 = AtomicU64::new(0);
static G_DECODE_US: AtomicU64 = AtomicU64::new(0);
static G_REDECODE: AtomicU64 = AtomicU64::new(0);
static G_FILL_MISSING_US: AtomicU64 = AtomicU64::new(0);
static G_TIER_RESOLVE_US: AtomicU64 = AtomicU64::new(0);
static G_TIER_RESOLVE_CALLS: AtomicU64 = AtomicU64::new(0);
static G_BYPASS_TIER_US: AtomicU64 = AtomicU64::new(0);
static G_BYPASS_TIER_CHUNKS: AtomicU64 = AtomicU64::new(0);
static G_BYPASS_V4_US: AtomicU64 = AtomicU64::new(0);
static G_BYPASS_V4_CHUNKS: AtomicU64 = AtomicU64::new(0);
static G_CACHED_CHUNKS: AtomicU64 = AtomicU64::new(0);
static G_GROWN_BYTES: AtomicU64 = AtomicU64::new(0);
static G_WINDOW_ADMISSIONS: AtomicU64 = AtomicU64::new(0);
/// Wave-7 unified-budget growth refusals (`Cache::try_grow` returning false
/// under the budget gate while the cache is enabled): refused steps and the
/// `want` bytes they asked for. Surfaced as `DecodeStats::growth_refused{,_bytes}`
/// and printed in the packed ws report. A refusal rejects only the window
/// admission (identical tier/v4 bypass bytes serve the row); it never sleeps
/// demand and never touches watchdog state.
static G_GROWTH_REFUSED: AtomicU64 = AtomicU64::new(0);
static G_GROWTH_REFUSED_BYTES: AtomicU64 = AtomicU64::new(0);
/// Wave 6 bypass attribution. Legacy `bypass_tier_us`/`bypass_v4_us` keep their
/// wave-5 brackets (failed-resolve + row loop; see the timers in `dot_chunk`) for
/// comparability; the `*_rows_us` counters are the row loop alone (legacy minus
/// `tier_resolve_us`), and the first/repeat/post-admission split classifies each
/// v4 chunk by slot/fill history (see `audit_classify_v4`). Bypass-path only:
/// the cached fast path takes no audit lock.
static G_BYPASS_TIER_ROWS_US: AtomicU64 = AtomicU64::new(0);
static G_BYPASS_V4_ROWS_US: AtomicU64 = AtomicU64::new(0);
static G_BYPASS_V4_FIRST_CHUNKS: AtomicU64 = AtomicU64::new(0);
static G_BYPASS_V4_FIRST_US: AtomicU64 = AtomicU64::new(0);
static G_BYPASS_V4_REPEAT_CHUNKS: AtomicU64 = AtomicU64::new(0);
static G_BYPASS_V4_REPEAT_US: AtomicU64 = AtomicU64::new(0);
static G_BYPASS_V4_POSTADMIT_CHUNKS: AtomicU64 = AtomicU64::new(0);
static G_BYPASS_V4_POSTADMIT_US: AtomicU64 = AtomicU64::new(0);
static G_BYPASS_V4_ADMITTED_COLD_CHUNKS: AtomicU64 = AtomicU64::new(0);
static G_TIER_RESOLVE_HITS: AtomicU64 = AtomicU64::new(0);
static G_TIER_RESOLVE_MISSES: AtomicU64 = AtomicU64::new(0);
static G_TIER_ROW_V4_ROWS: AtomicU64 = AtomicU64::new(0);
static G_CACHED_US: AtomicU64 = AtomicU64::new(0);
static G_FILL_FIRST_EVENTS: AtomicU64 = AtomicU64::new(0);
static G_WARM_SPANS: AtomicU64 = AtomicU64::new(0);
static G_WARM_BYTES: AtomicU64 = AtomicU64::new(0);
static G_WARM_OPS: AtomicU64 = AtomicU64::new(0);
static G_WARM_SKIPPED: AtomicU64 = AtomicU64::new(0);
static G_WARM_WAITS: AtomicU64 = AtomicU64::new(0);
static SPAN_WARM_ON: LazyLock<bool> = LazyLock::new(|| {
    std::env::var_os("STRATA_KLSB_SPAN_WARM").map_or(false, |v| v != "0")
});

#[cfg(test)]
static SPAN_WARM_TEST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

pub(crate) fn span_warm_enabled() -> bool {
    #[cfg(test)]
    {
        let o = SPAN_WARM_TEST.load(Relaxed);
        if o != 2 { return o == 1; }
    }
    *SPAN_WARM_ON
}

#[cfg(test)]
pub(crate) fn set_span_warm_for_test(on: bool) {
    SPAN_WARM_TEST.store(if on { 1 } else { 0 }, Relaxed);
}

/// Wave 6 distinct-matrix audit sets (bypass path only, one short lock per
/// bypass chunk; cleared with the counter resets, capped like `Cache::filled`).
/// `filled_ever` is fed by `Matrix::fill`; `v4_seen` only by v4-classified
/// chunks; `tier_seen` only by tier hits. Distinct counts are the set sizes.
#[derive(Default)]
struct AuditSets {
    filled_ever: HashSet<Key>,
    v4_seen: HashSet<Key>,
    tier_seen: HashSet<Key>,
}

static AUDIT_SETS: OnceLock<Mutex<AuditSets>> = OnceLock::new();

fn audit_sets() -> &'static Mutex<AuditSets> {
    AUDIT_SETS.get_or_init(|| Mutex::new(AuditSets::default()))
}

fn audit_clear() {
    if let Ok(mut s) = audit_sets().lock() {
        *s = AuditSets::default();
    }
    warm_clear();
}

fn audit_note_filled(key: Key) {
    if let Ok(mut s) = audit_sets().lock() {
        if s.filled_ever.len() > (1 << 20) {
            s.filled_ever.clear();
        }
        s.filled_ever.insert(key);
    }
}

fn audit_note_tier_hit(key: Key) {
    if let Ok(mut s) = audit_sets().lock() {
        if s.tier_seen.len() > (1 << 20) {
            s.tier_seen.clear();
        }
        s.tier_seen.insert(key);
    }
}

/// V4 chunk classes (wave 6): `First` = never filled and never v4-served before
/// (probation first touch, or a window admission that was refused); `Repeat` =
/// v4-served before, still never filled (refused/deferred/disabled repeats);
/// `PostAdmit` = filled at least once this epoch, now bypassing v4 again (the
/// routing/retention bug class — target 0). Admission ticks are not consulted:
/// classification is by fill/serve history only.
#[derive(Clone, Copy, PartialEq, Eq)]
enum V4Class {
    First,
    Repeat,
    PostAdmit,
}

fn audit_classify_v4(key: Key) -> V4Class {
    let Ok(mut s) = audit_sets().lock() else { return V4Class::First };
    if s.v4_seen.len() > (1 << 20) {
        s.v4_seen.clear();
    }
    let class = if s.filled_ever.contains(&key) {
        V4Class::PostAdmit
    } else if s.v4_seen.contains(&key) {
        V4Class::Repeat
    } else {
        V4Class::First
    };
    s.v4_seen.insert(key);
    class
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DecodeStats {
    pub decode_fills: u64,
    pub redecode: u64,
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
    /// Wave-7 unified-budget refusals (see `G_GROWTH_REFUSED`): growth steps
    /// refused by `try_grow`'s budget gate and the bytes they wanted.
    pub growth_refused: u64,
    pub growth_refused_bytes: u64,
    /// Wave 6 attribution (see the `G_*` block): row-loop-only bypass times,
    /// per-class v4 chunks/times, tier resolve hit/miss, tier-chunk v4 fallback
    /// rows, cached dot time, fill-first events, and distinct served matrices.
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
}

pub fn decode_stats() -> DecodeStats {
    let mut ds = DecodeStats {
        decode_fills: G_DECODE_FILLS.load(Relaxed),
        redecode: G_REDECODE.load(Relaxed),
        decode_us: G_DECODE_US.load(Relaxed),
        fill_missing_us: G_FILL_MISSING_US.load(Relaxed),
        tier_resolve_us: G_TIER_RESOLVE_US.load(Relaxed),
        tier_resolve_calls: G_TIER_RESOLVE_CALLS.load(Relaxed),
        bypass_tier_us: G_BYPASS_TIER_US.load(Relaxed),
        bypass_tier_chunks: G_BYPASS_TIER_CHUNKS.load(Relaxed),
        bypass_v4_us: G_BYPASS_V4_US.load(Relaxed),
        bypass_v4_chunks: G_BYPASS_V4_CHUNKS.load(Relaxed),
        cached_chunks: G_CACHED_CHUNKS.load(Relaxed),
        grown_bytes: G_GROWN_BYTES.load(Relaxed),
        window_admissions: G_WINDOW_ADMISSIONS.load(Relaxed),
        growth_refused: G_GROWTH_REFUSED.load(Relaxed),
        growth_refused_bytes: G_GROWTH_REFUSED_BYTES.load(Relaxed),
        bypass_tier_rows_us: G_BYPASS_TIER_ROWS_US.load(Relaxed),
        bypass_v4_rows_us: G_BYPASS_V4_ROWS_US.load(Relaxed),
        bypass_v4_first_chunks: G_BYPASS_V4_FIRST_CHUNKS.load(Relaxed),
        bypass_v4_first_us: G_BYPASS_V4_FIRST_US.load(Relaxed),
        bypass_v4_repeat_chunks: G_BYPASS_V4_REPEAT_CHUNKS.load(Relaxed),
        bypass_v4_repeat_us: G_BYPASS_V4_REPEAT_US.load(Relaxed),
        bypass_v4_postadmit_chunks: G_BYPASS_V4_POSTADMIT_CHUNKS.load(Relaxed),
        bypass_v4_postadmit_us: G_BYPASS_V4_POSTADMIT_US.load(Relaxed),
        bypass_v4_admitted_cold_chunks: G_BYPASS_V4_ADMITTED_COLD_CHUNKS.load(Relaxed),
        tier_resolve_hits: G_TIER_RESOLVE_HITS.load(Relaxed),
        tier_resolve_misses: G_TIER_RESOLVE_MISSES.load(Relaxed),
        tier_row_v4_rows: G_TIER_ROW_V4_ROWS.load(Relaxed),
        cached_us: G_CACHED_US.load(Relaxed),
        fill_first_events: G_FILL_FIRST_EVENTS.load(Relaxed),
        // Distinct counts are filled in below (one audit lock, summary only).
        v4_distinct_mats: 0,
        tier_hit_distinct_mats: 0,
        served_distinct_mats: 0,
    };
    if let Ok(s) = audit_sets().lock() {
        ds.v4_distinct_mats = s.v4_seen.len() as u64;
        ds.tier_hit_distinct_mats = s.tier_seen.len() as u64;
        ds.served_distinct_mats = s.v4_seen.union(&s.tier_seen).count() as u64;
    }
    ds
}

/// Charge one `fill_missing` wall (CPU serve hot path, `cpu_moe::expert_rows`).
pub(crate) fn note_fill_missing_us(us: u64) {
    bump(&G_FILL_MISSING_US, us);
}

/// Public exact-cache stats for the run summary (the bin crate cannot see `pub(crate)` items).
pub fn exact_cache_stats() -> CacheStats {
    cache_stats()
}

thread_local! {
    static SLOT_TLS: std::cell::RefCell<HashMap<Key, (std::sync::Weak<OnceLock<Arc<[u16]>>>, u32)>> =
        std::cell::RefCell::new(HashMap::new());
}

/// Resolve `key` from this thread's weak slot cache. `Some(slot)` when the entry is still
/// admitted (a strong holder exists somewhere: the cache map or an in-flight Matrix). The
/// sampled re-mark (every 32nd hit) is the only lock this path ever takes.
fn tls_slot(key: &Key, cache: &Mutex<Cache>) -> Option<Slot> {
    let (slot, mark) = SLOT_TLS.with(|c| {
        let mut m = c.borrow_mut();
        let e = m.get_mut(key)?;
        let s = e.0.upgrade()?;
        e.1 = e.1.wrapping_add(1);
        Some((s, e.1 % 32 == 0))
    })?;
    bump(&G_TLS_HITS, 1);
    bump(&G_HITS, 1);
    if mark {
        if let Ok(mut c) = cache.lock() {
            c.hit(key);
        }
        bump(&G_TLS_MARKS, 1);
    }
    Some(slot)
}

fn tls_put(key: Key, slot: &Slot) {
    SLOT_TLS.with(|c| {
        let mut m = c.borrow_mut();
        if m.len() > 8192 {
            m.clear();
        }
        m.insert(key, (Arc::downgrade(slot), 0));
    });
}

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
        &G_TLS_HITS, &G_TLS_MARKS,
        &G_DECODE_FILLS, &G_DECODE_US, &G_REDECODE, &G_FILL_MISSING_US,
        &G_TIER_RESOLVE_US, &G_TIER_RESOLVE_CALLS, &G_BYPASS_TIER_US, &G_BYPASS_TIER_CHUNKS,
        &G_BYPASS_V4_US, &G_BYPASS_V4_CHUNKS, &G_CACHED_CHUNKS, &G_GROWN_BYTES,
        &G_WINDOW_ADMISSIONS, &G_GROWTH_REFUSED, &G_GROWTH_REFUSED_BYTES,
        &G_BYPASS_TIER_ROWS_US, &G_BYPASS_V4_ROWS_US, &G_BYPASS_V4_FIRST_CHUNKS,
        &G_BYPASS_V4_FIRST_US, &G_BYPASS_V4_REPEAT_CHUNKS, &G_BYPASS_V4_REPEAT_US,
        &G_BYPASS_V4_POSTADMIT_CHUNKS, &G_BYPASS_V4_POSTADMIT_US,
        &G_BYPASS_V4_ADMITTED_COLD_CHUNKS, &G_TIER_RESOLVE_HITS, &G_TIER_RESOLVE_MISSES,
        &G_TIER_ROW_V4_ROWS, &G_CACHED_US, &G_FILL_FIRST_EVENTS,
        &G_WARM_SPANS, &G_WARM_BYTES, &G_WARM_OPS, &G_WARM_SKIPPED, &G_WARM_WAITS,
    ] {
        c.store(0, Relaxed);
    }
    audit_clear();
    G_CAPACITY.store(capacity, Relaxed);
}

pub(crate) fn reset_cache_counters() {
    for c in [
        &G_HITS, &G_MISSES, &G_EVICTIONS, &G_ADMISSIONS, &G_ADMISSION_DEFERRED, &G_ADMISSION_REJECTED,
        &G_PRELOADS, &G_PRELOAD_BYTES, &G_MATRIX_FILLS, &G_MATRIX_FILL_BYTES, &G_BYPASS_ROWS,
        &G_BYPASS_CALLS, &G_TLS_HITS, &G_TLS_MARKS,
        &G_DECODE_FILLS, &G_DECODE_US, &G_REDECODE, &G_FILL_MISSING_US,
        &G_TIER_RESOLVE_US, &G_TIER_RESOLVE_CALLS, &G_BYPASS_TIER_US, &G_BYPASS_TIER_CHUNKS,
        &G_BYPASS_V4_US, &G_BYPASS_V4_CHUNKS, &G_CACHED_CHUNKS, &G_GROWN_BYTES,
        &G_WINDOW_ADMISSIONS, &G_GROWTH_REFUSED, &G_GROWTH_REFUSED_BYTES,
        &G_BYPASS_TIER_ROWS_US, &G_BYPASS_V4_ROWS_US, &G_BYPASS_V4_FIRST_CHUNKS,
        &G_BYPASS_V4_FIRST_US, &G_BYPASS_V4_REPEAT_CHUNKS, &G_BYPASS_V4_REPEAT_US,
        &G_BYPASS_V4_POSTADMIT_CHUNKS, &G_BYPASS_V4_POSTADMIT_US,
        &G_BYPASS_V4_ADMITTED_COLD_CHUNKS, &G_TIER_RESOLVE_HITS, &G_TIER_RESOLVE_MISSES,
        &G_TIER_ROW_V4_ROWS, &G_CACHED_US, &G_FILL_FIRST_EVENTS,
        &G_WARM_SPANS, &G_WARM_BYTES, &G_WARM_OPS, &G_WARM_SKIPPED, &G_WARM_WAITS,
    ] {
        c.store(0, Relaxed);
    }
    audit_clear();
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
        warm_spans: G_WARM_SPANS.load(Relaxed),
        warm_bytes: G_WARM_BYTES.load(Relaxed),
        warm_ops: G_WARM_OPS.load(Relaxed),
        warm_skipped: G_WARM_SKIPPED.load(Relaxed),
    }
}

struct Entry {
    slot: Slot,
    referenced: bool,
    pinned: bool,
    heat: f32,
    /// Materialization-window generation that admitted this entry (0 = outside any
    /// window / profile pin). Current-generation entries are unevictable while the
    /// window is open — the packed-tier pin-generation rule, mirrored here read-only.
    generation: u64,
}

pub(super) struct Cache {
    capacity: usize,
    max_capacity: usize,
    free: usize,
    slots: HashMap<Key, Entry>,
    clock: VecDeque<Key>,
    probation: HashMap<Key, u8>,
    stats: CacheStats,
    /// Current materialization-window generation (advanced on each window entry).
    generation: u64,
    in_window: bool,
    /// False only after `disable()` (explicit zero capacity): governor growth must
    /// never resurrect an explicitly disabled cache.
    enabled: bool,
    /// Every key ever entropy-decoded into a slot this cache epoch (re-decode audit:
    /// a fill whose key is already present is a `G_REDECODE` — a second KLSB entropy
    /// decode + BF16 materialization of the same matrix).
    filled: HashSet<Key>,
}

impl Cache {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            max_capacity: capacity,
            free: capacity,
            slots: HashMap::new(),
            clock: VecDeque::new(),
            probation: HashMap::new(),
            stats: CacheStats { capacity_bytes: capacity as u64, ..CacheStats::default() },
            generation: 0,
            in_window: false,
            enabled: capacity > 0,
            filled: HashSet::new(),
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
        self.max_capacity = capacity;
        self.free = capacity;
        self.generation = 0;
        self.in_window = false;
        self.enabled = capacity > 0;
        self.filled.clear();
        self.stats = CacheStats { capacity_bytes: capacity as u64, ..CacheStats::default() };
        reset_global(capacity as u64);
    }

    fn disable(&mut self) {
        self.clear_slots();
        self.capacity = 0;
        self.max_capacity = 0;
        self.free = 0;
        self.in_window = false;
        self.enabled = false;
        self.filled.clear();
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
        let in_window = self.in_window_on();
        let cur_generation = self.generation;
        while self.free < bytes {
            if tries == 0 {
                return false;
            }
            tries -= 1;
            let Some(old) = self.clock.pop_front() else { return false };
            let Some(entry) = self.slots.get_mut(&old) else { continue };
            if entry.pinned || (in_window && entry.generation != 0 && entry.generation == cur_generation) {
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

    fn insert(&mut self, key: Key, bytes: usize, pinned: bool, heat: f32, generation: u64, preload: bool) -> Slot {
        self.free -= bytes;
        self.clock.push_back(key);
        let slot = Arc::new(OnceLock::new());
        self.slots.insert(key, Entry { slot: slot.clone(), referenced: false, pinned, heat, generation });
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

    fn in_window_on(&self) -> bool {
        *DECODE_ONCE_ON && self.in_window
    }

    /// Track the materialization window (`memory::fill_counters().fill_active`: the load
    /// fill epoch and each prefill epoch). Entering a window advances the generation so
    /// entries admitted inside it pin against eviction until the window closes; outside
    /// any window the legacy CLOCK/probation rules below apply unchanged.
    fn sync_window(&mut self) {
        #[cfg(test)]
        {
            if WINDOW_OFF_FOR_TEST.with(|c| c.get()) {
                self.in_window = false;
                return;
            }
        }
        if !*DECODE_ONCE_ON {
            self.in_window = false;
            return;
        }
        let active = crate::memory::fill_counters().fill_active;
        if active && !self.in_window {
            self.generation = self.generation.wrapping_add(1).max(1);
            self.in_window = true;
        } else if !active {
            self.in_window = false;
        }
    }

    /// Governor-gated capacity growth (wave 5 decode-once sizing; wave 7
    /// unified budget): grow by 256 MiB steps, only while
    /// `avail − (floor + 1 GiB) − pin_remaining − committed − MF > 0` and
    /// `memory::matrix_cache_admission_ok()` holds, where
    /// - `pin_remaining` is the packed-tier pin cap not yet materialized
    ///   (`weights::prefill_pin_remaining_bytes`),
    /// - `committed` is this cache's idle capacity (`self.free`): capacity
    ///   already booked whose resident growth is still owed, so total exact
    ///   exposure after any step stays within the booked capacity,
    /// - `MF` is the still-owed mandatory-fill retained clean estimate:
    ///   `min(fill_projection_clean_bytes()/8, 2 GiB)` while the load fill
    ///   has not closed (`fill_counters().actual_ws_at_fill_end == 0`), and
    ///   0 afterwards — post-fill, retained clean pages are already net of
    ///   live avail, so booking them again would double-count (resident
    ///   exact bytes already in avail are likewise never re-booked; only
    ///   idle capacity is).
    /// The cache therefore sizes itself to the measured distinct-expert
    /// working set actually admitted (one step at a time, on demand) and can
    /// never consume the bytes the tier projection or the emergency-trim
    /// gate are arithmetically owed — avail after any growth step stays
    /// >= floor + 1 GiB + pin remainder + committed + MF (above the
    /// floor + 128 MiB emergency gate), so emergency trims stay 0 by the
    /// same proof shape as `memory::pin_headroom_ok`. Partial steps
    /// (`0 < grow < want`, MiB-aligned) still grow and are not refusals;
    /// budget refusals are counted in `G_GROWTH_REFUSED{,_BYTES}` (the
    /// decode-once kill-switch and an explicitly disabled cache are not
    /// budget refusals and stay uncounted). `G_CAPACITY` is republished
    /// live so the WS governor's idle-capacity conversion charges the
    /// growth. Watchdog state is never read beyond the read-only floor —
    /// this gate only shrinks admission to measured avail; a refusal falls
    /// back to identical bypass bytes.
    fn try_grow(&mut self, need: usize) -> bool {
        if !*DECODE_ONCE_ON || !self.enabled || self.capacity >= self.max_capacity {
            return false;
        }
        let want = need.saturating_sub(self.free).max(256 << 20)
            .min(self.max_capacity.saturating_sub(self.capacity));
        let refuse = |want: usize| {
            bump(&G_GROWTH_REFUSED, 1);
            bump(&G_GROWTH_REFUSED_BYTES, want as u64);
        };
        let Some(avail) = crate::memory::available_ram() else {
            refuse(want);
            return false;
        };
        if !crate::memory::matrix_cache_admission_ok() {
            refuse(want);
            return false;
        }
        let floor_margin = (crate::memory::watchdog_floor_mb() << 20).saturating_add(1u64 << 30);
        let pin_remain = crate::weights::prefill_pin_remaining_bytes();
        let committed = self.free as u64;
        let fill_retained = if crate::memory::fill_counters().actual_ws_at_fill_end == 0 {
            (crate::weights::fill_projection_clean_bytes() / 8).min(2u64 << 30)
        } else {
            0
        };
        let Some(head) = avail
            .checked_sub(floor_margin)
            .and_then(|h| h.checked_sub(pin_remain))
            .and_then(|h| h.checked_sub(committed))
            .and_then(|h| h.checked_sub(fill_retained))
        else {
            refuse(want);
            return false;
        };
        let grow = want.min(head as usize) & !((1usize << 20) - 1);
        if grow == 0 {
            refuse(want);
            return false;
        }
        self.capacity = self.capacity.saturating_add(grow);
        self.free = self.free.saturating_add(grow);
        self.stats.capacity_bytes = self.capacity as u64;
        G_CAPACITY.store(self.capacity as u64, Relaxed);
        bump(&G_GROWN_BYTES, grow as u64);
        true
    }

    fn reserve(&mut self, key: Key) -> Option<Slot> {
        self.sync_window();
        if self.capacity == 0 {
            return None;
        }
        if self.slots.contains_key(&key) {
            self.hit(&key);
            return self.slots.get(&key).map(|e| e.slot.clone());
        }
        self.miss();
        let bytes = key.2.checked_mul(2)?;
        if crate::memory::decode_started() {
            self.rejected();
            return None;
        }
        if self.in_window_on() && self.enabled {
            // Decode-once admission inside a materialization window: first touch
            // admits immediately (no probation round-trip — the window's distinct
            // experts are exactly the working set, and a deferred first serve pays
            // the tier/v4 bypass decode before the slot fill pays it again), tagged
            // with the window generation so `make_room` cannot evict it until the
            // window closes. Capacity grows under the governor gate above when the
            // pinned generation fills the configured cache; refusal falls back to
            // the identical bypass bytes, never a different dot.
            if bytes > self.capacity && !self.try_grow(bytes) {
                self.rejected();
                return None;
            }
            while !self.make_room(bytes) {
                if !self.try_grow(bytes) {
                    self.rejected();
                    return None;
                }
            }
            bump(&G_WINDOW_ADMISSIONS, 1);
            return Some(self.insert(key, bytes, false, 1.0, self.generation, false));
        }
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
        Some(self.insert(key, bytes, false, 1.0, 0, false))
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
        Some(self.insert(key, bytes, true, heat, 0, true))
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

    /// Admitted slot handle for this slice's `(q4 ptr, elem_base, len)` key, under the same
    /// single `Mutex` discipline as `expert_cached` (clone the `Arc<OnceLock>` out, drop the
    /// lock, then read the fill state). Wave-8 settle assembly serves filled bytes from the
    /// returned handle, so the lock is held only for the map lookup + clone.
    fn filled_slot(&self, len: usize) -> Option<Slot> {
        let key = (self.q4.as_ptr() as usize, self.elem_base, len);
        self.klsb.experts.get().and_then(|c| c.lock().unwrap().slots.get(&key).map(|e| e.slot.clone()))
    }

    /// Whether this expert matrix is admitted AND already filled (its `OnceLock` initialized):
    /// the strict form of `expert_cached` for callers that need the decoded bits resident, not
    /// merely a cold reservation. Same key/locking as `expert_cached`.
    ///
    /// Thread-safety / write-once proof: a slot's bits are written exactly once, by
    /// `Matrix::fill`'s `get_or_init` (experts.rs fill site; no `set`/`get_mut` on any slot
    /// exists in this module), after which every reader holds `&Arc<[u16]>` — immutable bytes.
    /// The returned `Arc` clone therefore stays valid and byte-identical even if the entry is
    /// later evicted from the cache map (eviction only drops the map's strong `Arc`).
    pub(crate) fn expert_filled(&self, len: usize) -> bool {
        self.filled_slot(len).is_some_and(|s| s.get().is_some())
    }

    /// Clone of this expert matrix's already-filled exact BF16 bits (`Arc<[u16]>`), or `None`
    /// when unadmitted or admitted-but-cold. The clone is an `Arc` bump, never a copy of the
    /// bits, and outlives slot eviction (see `expert_filled`'s write-once proof). Same
    /// key/locking discipline as `expert_cached`.
    pub(crate) fn expert_filled_bf16(&self, len: usize) -> Option<Arc<[u16]>> {
        self.filled_slot(len).and_then(|s| s.get().cloned())
    }

    /// `(ptr, len)` byte ranges of the sidecar record stream and index entries an expert matrix of `len`
    /// elements reads, for disk read-ahead. Both ranges include their neighbour on each side because
    /// validation checks the previous record at the first block and the next index entry at the last.
    pub(crate) fn expert_sidecar_ranges(&self, len: usize) -> Option<((usize, usize), (usize, usize))> {
        let rec = self.expert_records(len)?;
        let b0 = self.elem_base / 256;
        let b1 = self.elem_base.checked_add(len as u64)?.div_ceil(256);
        let idx = self.klsb.idx_slice(self.entry)?;
        let w = u64::from(self.entry.idx_width);
        if w != 4 && w != 8 { return None; }
        let lo = b0.saturating_sub(1);
        let hi = b1.checked_add(1)?.min(self.entry.nblocks);
        let start = usize::try_from(lo.checked_mul(w)?).ok()?;
        let end = usize::try_from(hi.checked_mul(w)?).ok()?;
        let idx_s = idx.get(start..end)?;
        let mut rec_range = (rec.as_ptr() as usize, rec.len());
        if b0 > 0
            && let (Some(first), Some(prev)) = (self.klsb.idx_at(self.entry, b0), self.klsb.idx_at(self.entry, b0 - 1))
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
            // Wave 3 (C): the per-thread weak cache serves steady-state repeats with no lock
            // and no HashMap lookup; the sampled re-mark keeps CLOCK referenced/heat honest.
            if let Some(s) = tls_slot(&key, cache) {
                return Some(s);
            }
            let mut cache = cache.lock().unwrap();
            let slot = if *FORCE_PRELOAD && !cache.slots.contains_key(&key) {
                cache.preload_reserve(key, 0.0)
            } else {
                cache.reserve(key)
            };
            if let Some(s) = &slot {
                tls_put(key, s);
            }
            slot
        });
        Self { slice, len, slot }
    }

    /// Batch `new` for one layer serve: TLS hits resolve lock-free; every miss against the
    /// same sidecar cache resolves under ONE lock acquisition (previously 3 x ng lock +
    /// HashMap + probation round-trips per serve). Admission/eviction decisions and counter
    /// bumps are exactly `Cache::reserve`'s, in item order, so residency choices are unchanged
    /// apart from the sampled TLS re-mark above. Items from a different sidecar than the
    /// first resolve individually via `new`; `None` items (tensors with no sidecar slice)
    /// stay `None`.
    pub(crate) fn new_many(items: Vec<Option<(KlsbSlice<'a>, usize)>>) -> Vec<Option<Matrix<'a>>> {
        let mut out: Vec<Option<Matrix<'a>>> = Vec::with_capacity(items.len());
        let Some(Some(first)) = items.iter().find(|i| i.is_some()) else {
            return (0..items.len()).map(|_| None).collect();
        };
        let cache = first.0.klsb.experts.get();
        let mut pending: Vec<usize> = Vec::new();
        for (i, item) in items.iter().enumerate() {
            let Some((slice, len)) = item else {
                out.push(None);
                continue;
            };
            let same = slice.klsb as *const Klsb == first.0.klsb as *const Klsb;
            let key = (slice.q4.as_ptr() as usize, slice.elem_base, *len);
            let slot = if same {
                cache.and_then(|c| tls_slot(&key, c))
            } else {
                None
            };
            if slot.is_some() {
                out.push(Some(Matrix { slice: *slice, len: *len, slot }));
            } else if same && cache.is_some() {
                pending.push(i);
                out.push(Some(Matrix { slice: *slice, len: *len, slot: None }));
            } else {
                out.push(Some(Matrix::new(*slice, *len)));
            }
        }
        if let Some(cache) = cache.filter(|_| !pending.is_empty()) {
            let mut c = cache.lock().unwrap();
            for &i in &pending {
                let (slice, len) = items[i].unwrap();
                let key = (slice.q4.as_ptr() as usize, slice.elem_base, len);
                let slot = if *FORCE_PRELOAD && !c.slots.contains_key(&key) {
                    c.preload_reserve(key, 0.0)
                } else {
                    c.reserve(key)
                };
                if let Some(s) = &slot {
                    tls_put(key, s);
                }
                out[i] = Some(Matrix { slice, len, slot });
            }
        }
        out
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
        if slot.get().is_some() { return; }
        let key: Key = (self.slice.q4.as_ptr() as usize, self.slice.elem_base, self.len);
        slot.get_or_init(|| {
            let s = &self.slice;
            assert!(s.elem_base.checked_add(self.len as u64).is_some_and(|e| e <= s.entry.n_elems));
            prefetch_expert(s, self.len);
            warm_expert_span(s, self.len);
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
            // Wave 5 decode-once audit: this closure is the one entropy-decode +
            // BF16-materialization site for an admitted slot. Count every execution
            // and flag keys decoded before (evicted then re-admitted and re-filled).
            bump(&G_DECODE_FILLS, 1);
            bump(&G_DECODE_US, elapsed.as_micros() as u64);
            if let Some(cache) = s.klsb.experts.get() {
                let mut c = cache.lock().unwrap();
                c.stats.matrix_fills += 1;
                c.stats.matrix_fill_bytes += self.len as u64;
                if c.filled.len() > (1 << 20) {
                    c.filled.clear();
                }
                if !c.filled.insert(key) {
                    bump(&G_REDECODE, 1);
                }
            }
            audit_note_filled(key);
            Arc::from(bits)
        });
    }

    fn key(&self) -> Key {
        (self.slice.q4.as_ptr() as usize, self.slice.elem_base, self.len)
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
        let t_entry = std::time::Instant::now();
        let prof_t0 = crate::model::klsb_prof::enabled().then_some(t_entry);
        let prof_elems = cols * tokens.len() * nrows;
        // Wave 6 fill-before-serve (see `fill_first_enabled`): an admitted-but-
        // cold slot (caller skipped `fill_missing`, or a concurrent serve
        // admitted but has not filled yet) is filled singleflight here and
        // served from the packed bits — one entropy pass instead of per-row
        // v4 reconstruct now plus a whole-mat fill on the next serve.
        // `expert_rows` pre-fills, so this fires only on races it cannot
        // cover; unadmitted slots (probation/refused) are untouched, so
        // admission decisions and order are unchanged.
        let mut fill_el_us: u64 = 0;
        if matches!(&self.slot, Some(s) if s.get().is_none()) && fill_first_enabled() {
            bump(&G_FILL_FIRST_EVENTS, 1);
            let f0 = std::time::Instant::now();
            self.fill();
            fill_el_us = f0.elapsed().as_micros() as u64;
        }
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
            bump(&G_CACHED_CHUNKS, 1);
            for (i, r) in (r0..r1).enumerate() {
                apply(&bits[r * cols..(r + 1) * cols], &mut out[i * tokens.len()..(i + 1) * tokens.len()]);
            }
            if let Some(t0) = prof_t0 { crate::model::klsb_prof::add_moe_dot_packed(prof_elems, t0.elapsed()); }
            // Wave 6: cached dot time (fill-first fill excluded — charged to
            // `decode_us` by `fill` itself); prof-only before, now always-on.
            bump(&G_CACHED_US, (t_entry.elapsed().as_micros() as u64).saturating_sub(fill_el_us));
            return;
        }
        bump(&G_BYPASS_ROWS, nrows as u64);
        bump(&G_BYPASS_CALLS, 1);
        // Wave 5: time the tier resolve (includes any first-touch tier load the
        // singleflight stages) separately from the row loop it enables, and the
        // v4 per-row fallback separately again. One clock per chunk-task, bypass only.
        let tb0 = std::time::Instant::now();
        let th = super::packed::tier_resolve(&self.slice, cols);
        let resolve_us = tb0.elapsed().as_micros() as u64;
        bump(&G_TIER_RESOLVE_US, resolve_us);
        bump(&G_TIER_RESOLVE_CALLS, 1);
        // Wave 6: resolve hit/miss split (calls = hits + misses) and distinct
        // tier-hit matrices for the coverage audit.
        if th.is_some() {
            bump(&G_TIER_RESOLVE_HITS, 1);
            audit_note_tier_hit(self.key());
        } else {
            bump(&G_TIER_RESOLVE_MISSES, 1);
        }
        if let Some(handle) = th {
            super::packed::add_rows(nrows * tokens.len());
            let gl = tokens.len();
            let mut warmed = false;
            for (i, r) in (r0..r1).enumerate() {
                let out_i = &mut out[i * gl..(i + 1) * gl];
                if handle.with_row(r, cols, |row| apply(row, out_i)).is_none() {
                    // Tier-chunk row that fell back to per-row v4 (counted so
                    // the tier class cannot hide v4 rows).
                    bump(&G_TIER_ROW_V4_ROWS, 1);
                    if !warmed {
                        warmed = true;
                        warm_expert_span(&self.slice, self.len);
                    }
                    self.slice.exact_dot_row_multi_bf16_indexed_stride(r, cols, xs, stride, tokens, out_i, scale);
                }
            }
            let tier_total_us = tb0.elapsed().as_micros() as u64;
            bump(&G_BYPASS_TIER_US, tier_total_us);
            bump(&G_BYPASS_TIER_ROWS_US, tier_total_us.saturating_sub(resolve_us));
            bump(&G_BYPASS_TIER_CHUNKS, 1);
            if let Some(t0) = prof_t0 { crate::model::klsb_prof::add_moe_dot_packed(prof_elems, t0.elapsed()); }
            return;
        }
        let gl = tokens.len();
        // Admitted-but-cold reaching v4 means fill-first is disabled (or the
        // fill raced): count it apart from the unadmitted classes.
        if self.slot.is_some() {
            bump(&G_BYPASS_V4_ADMITTED_COLD_CHUNKS, 1);
        }
        let v4_class = audit_classify_v4(self.key());
        warm_expert_span(&self.slice, self.len);
        for (i, r) in (r0..r1).enumerate() {
            self.slice.exact_dot_row_multi_bf16_indexed_stride(r, cols, xs, stride, tokens, &mut out[i * gl..(i + 1) * gl], scale);
        }
        let v4_total_us = tb0.elapsed().as_micros() as u64;
        bump(&G_BYPASS_V4_US, v4_total_us);
        bump(&G_BYPASS_V4_CHUNKS, 1);
        let v4_rows_us = v4_total_us.saturating_sub(resolve_us);
        bump(&G_BYPASS_V4_ROWS_US, v4_rows_us);
        match v4_class {
            V4Class::First => {
                bump(&G_BYPASS_V4_FIRST_CHUNKS, 1);
                bump(&G_BYPASS_V4_FIRST_US, v4_rows_us);
            }
            V4Class::Repeat => {
                bump(&G_BYPASS_V4_REPEAT_CHUNKS, 1);
                bump(&G_BYPASS_V4_REPEAT_US, v4_rows_us);
            }
            V4Class::PostAdmit => {
                bump(&G_BYPASS_V4_POSTADMIT_CHUNKS, 1);
                bump(&G_BYPASS_V4_POSTADMIT_US, v4_rows_us);
            }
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
        let t_entry = std::time::Instant::now();
        let prof_t0 = crate::model::klsb_prof::enabled().then_some(t_entry);
        let prof_elems = cols * ntok * nrows;
        // Wave 6 fill-before-serve (see `dot_chunk`).
        let mut fill_el_us: u64 = 0;
        if matches!(&self.slot, Some(s) if s.get().is_none()) && fill_first_enabled() {
            bump(&G_FILL_FIRST_EVENTS, 1);
            let f0 = std::time::Instant::now();
            self.fill();
            fill_el_us = f0.elapsed().as_micros() as u64;
        }
        let apply = |row: &[u16], out: &mut [f32]| {
            for (v, x) in out.iter_mut().zip(xs.chunks_exact(cols)) {
                *v = packed_dot(row, x) * scale;
            }
        };
        if let Some(bits) = self.slot.as_ref().and_then(|s| s.get()) {
            bump(&G_CACHED_CHUNKS, 1);
            for (i, r) in (r0..r1).enumerate() {
                apply(&bits[r * cols..(r + 1) * cols], &mut out[i * ntok..(i + 1) * ntok]);
            }
            if let Some(t0) = prof_t0 { crate::model::klsb_prof::add_moe_dot_packed(prof_elems, t0.elapsed()); }
            bump(&G_CACHED_US, (t_entry.elapsed().as_micros() as u64).saturating_sub(fill_el_us));
            return;
        }
        bump(&G_BYPASS_ROWS, nrows as u64);
        bump(&G_BYPASS_CALLS, 1);
        // Wave 5: tier-resolve / tier-row / v4-fallback timing, as in `dot_chunk`.
        let tb0 = std::time::Instant::now();
        let th = super::packed::tier_resolve(&self.slice, cols);
        let resolve_us = tb0.elapsed().as_micros() as u64;
        bump(&G_TIER_RESOLVE_US, resolve_us);
        bump(&G_TIER_RESOLVE_CALLS, 1);
        if th.is_some() {
            bump(&G_TIER_RESOLVE_HITS, 1);
            audit_note_tier_hit(self.key());
        } else {
            bump(&G_TIER_RESOLVE_MISSES, 1);
        }
        if let Some(handle) = th {
            super::packed::add_rows(nrows * ntok);
            let mut warmed = false;
            for (i, r) in (r0..r1).enumerate() {
                let out_i = &mut out[i * ntok..(i + 1) * ntok];
                if handle.with_row(r, cols, |row| apply(row, out_i)).is_none() {
                    bump(&G_TIER_ROW_V4_ROWS, 1);
                    if !warmed {
                        warmed = true;
                        warm_expert_span(&self.slice, self.len);
                    }
                    self.slice.exact_dot_row_multi_bf16_flat(r, cols, xs, ntok, out_i, scale);
                }
            }
            let tier_total_us = tb0.elapsed().as_micros() as u64;
            bump(&G_BYPASS_TIER_US, tier_total_us);
            bump(&G_BYPASS_TIER_ROWS_US, tier_total_us.saturating_sub(resolve_us));
            bump(&G_BYPASS_TIER_CHUNKS, 1);
            if let Some(t0) = prof_t0 { crate::model::klsb_prof::add_moe_dot_packed(prof_elems, t0.elapsed()); }
            return;
        }
        if self.slot.is_some() {
            bump(&G_BYPASS_V4_ADMITTED_COLD_CHUNKS, 1);
        }
        let v4_class = audit_classify_v4(self.key());
        warm_expert_span(&self.slice, self.len);
        for (i, r) in (r0..r1).enumerate() {
            self.slice.exact_dot_row_multi_bf16_flat(r, cols, xs, ntok, &mut out[i * ntok..(i + 1) * ntok], scale);
        }
        let v4_total_us = tb0.elapsed().as_micros() as u64;
        bump(&G_BYPASS_V4_US, v4_total_us);
        bump(&G_BYPASS_V4_CHUNKS, 1);
        let v4_rows_us = v4_total_us.saturating_sub(resolve_us);
        bump(&G_BYPASS_V4_ROWS_US, v4_rows_us);
        match v4_class {
            V4Class::First => {
                bump(&G_BYPASS_V4_FIRST_CHUNKS, 1);
                bump(&G_BYPASS_V4_FIRST_US, v4_rows_us);
            }
            V4Class::Repeat => {
                bump(&G_BYPASS_V4_REPEAT_CHUNKS, 1);
                bump(&G_BYPASS_V4_REPEAT_US, v4_rows_us);
            }
            V4Class::PostAdmit => {
                bump(&G_BYPASS_V4_POSTADMIT_CHUNKS, 1);
                bump(&G_BYPASS_V4_POSTADMIT_US, v4_rows_us);
            }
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
                // Wave 3 (C): return the batch buffer to the recycle pool so steady-state
                // read-ahead batches allocate nothing (the demand caller re-takes it).
                recycle_ranges(batch.ranges);
            }
        });
        (Mutex::new(TrackedQueue { demand: VecDeque::new(), pred: VecDeque::new() }), std::sync::Condvar::new())
    })
}

/// Recycled `(ptr, len)` range buffers: processed/dropped batches return theirs here so the
/// CPU worker's steady-state read-ahead enqueues reuse a warm allocation instead of
/// allocating per layer. Pure buffer reuse — batch contents are unchanged.
static RANGE_POOL: OnceLock<Mutex<Vec<Vec<(usize, usize)>>>> = OnceLock::new();

fn recycle_ranges(r: Vec<(usize, usize)>) {
    if r.capacity() == 0 {
        return;
    }
    let pool = RANGE_POOL.get_or_init(|| Mutex::new(Vec::new()));
    if let Ok(mut p) = pool.lock() {
        if p.len() < 64 {
            p.push(r);
        }
    }
}

/// Take a recycled ranges buffer (empty, warm capacity) or a fresh one.
pub(crate) fn tracked_ranges_buffer() -> Vec<(usize, usize)> {
    RANGE_POOL
        .get()
        .and_then(|p| p.lock().ok().and_then(|mut p| p.pop()))
        .unwrap_or_default()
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
    let mut dropped: Vec<TrackedBatch> = Vec::new();
    {
        let mut q = lock.lock().unwrap_or_else(|e| e.into_inner());
        if demand {
            q.demand.push_back(TrackedBatch { ranges, token: TrackedPrefetch { flag: token.flag.clone() } });
        } else {
            while q.pred.len() >= 32 {
                match q.pred.pop_front() {
                    Some(old) => dropped.push(old),
                    None => break,
                }
            }
            q.pred.push_back(TrackedBatch { ranges, token: TrackedPrefetch { flag: token.flag.clone() } });
        }
    }
    for d in dropped {
        TRACKED_DROPPED_PRED.fetch_add(1, Relaxed);
        d.token.mark(2);
        recycle_ranges(d.ranges);
    }
    cv.notify_one();
    token
}

struct Q4Span {
    base: usize,
    end: usize,
    path: PathBuf,
    file_off: u64,
}

static Q4_SPANS: OnceLock<Mutex<Vec<Q4Span>>> = OnceLock::new();
const Q4_SPAN_CAP: usize = 4096;

pub(crate) fn register_q4_span(data: &[u8], path: PathBuf, file_off: u64) {
    let base = data.as_ptr() as usize;
    let end = base.saturating_add(data.len());
    if end <= base { return; }
    let spans = Q4_SPANS.get_or_init(|| Mutex::new(Vec::new()));
    let mut g = spans.lock().unwrap_or_else(|e| e.into_inner());
    g.retain(|s| s.end <= base || s.base >= end);
    if g.len() >= Q4_SPAN_CAP { g.remove(0); }
    g.push(Q4Span { base, end, path, file_off });
}

fn q4_file_range(addr: usize, len: usize) -> Option<(PathBuf, u64)> {
    if len == 0 { return None; }
    let end = addr.checked_add(len)?;
    let g = Q4_SPANS.get()?.lock().unwrap_or_else(|e| e.into_inner());
    g.iter().find(|s| addr >= s.base && end <= s.end)
        .map(|s| (s.path.clone(), s.file_off + (addr - s.base) as u64))
}

const WARM_NO_READ_TTL: std::time::Duration = std::time::Duration::from_millis(250);
const WARM_RECENT_CAP: usize = 8192;
const WARM_MARK_BUDGET: u64 = 6 << 30;
const WARM_MARK_KEY_CAP: usize = 8192;

#[derive(Default)]
struct WarmInner {
    inflight: HashSet<Key>,
    warm: HashMap<Key, (u64, u64)>,
    recent: HashMap<Key, Instant>,
    seq: u64,
    warm_bytes: u64,
}

impl WarmInner {
    fn recent_hit(&self, key: &Key, now: Instant) -> bool {
        self.recent.get(key).is_some_and(|t| now.saturating_duration_since(*t) <= WARM_NO_READ_TTL)
    }
    fn note_recent(&mut self, key: Key, now: Instant) {
        if self.recent.len() >= WARM_RECENT_CAP {
            self.recent.retain(|_, t| now.saturating_duration_since(*t) <= WARM_NO_READ_TTL);
            if self.recent.len() >= WARM_RECENT_CAP { return; }
        }
        self.recent.insert(key, now);
    }
}

struct WarmShared {
    inner: Mutex<WarmInner>,
    cv: std::sync::Condvar,
}

static WARM_SHARED: OnceLock<WarmShared> = OnceLock::new();

fn warm_shared() -> &'static WarmShared {
    WARM_SHARED.get_or_init(|| WarmShared {
        inner: Mutex::new(WarmInner::default()),
        cv: std::sync::Condvar::new(),
    })
}

fn warm_clear() {
    if let Ok(mut g) = warm_shared().inner.lock() {
        g.warm.clear();
        g.recent.clear();
        g.seq = 0;
        g.warm_bytes = 0;
    }
}

fn warm_budget() -> u64 {
    let avail = crate::memory::available_ram().unwrap_or(WARM_MARK_BUDGET);
    let floor = (crate::memory::watchdog_floor_mb() << 20).saturating_add(2 << 30);
    WARM_MARK_BUDGET.min(avail.saturating_sub(floor) / 2)
}

struct SpanFile {
    path: PathBuf,
    ranges: Vec<(u64, u64)>,
}

fn expert_span_ranges(s: &KlsbSlice<'_>, len: usize) -> Vec<SpanFile> {
    let mut out = Vec::with_capacity(2);
    let e = s.entry;
    let Some(elem_end) = s.elem_base.checked_add(len as u64) else { return out };
    let b0 = s.elem_base / 256;
    let b1 = elem_end.div_ceil(256);
    if let (Some(start), Some(end)) = (s.klsb.idx_at(e, b0),
        if b1 == e.nblocks { Some(e.rec_bytes) } else { s.klsb.idx_at(e, b1) })
        && let Some(rec_len) = end.checked_sub(start)
        && rec_len <= b1.saturating_sub(b0).checked_mul(800).unwrap_or(u64::MAX)
    {
        let w = u64::from(e.idx_width);
        if w == 4 || w == 8 {
            let lo = b0.saturating_sub(1);
            if let (Some(hi), Some(idx_lo)) = (b1.checked_add(1).map(|v| v.min(e.nblocks)), lo.checked_mul(w)) {
                let ranges = [
                    (e.rec_off.checked_add(start), Some(rec_len)),
                    (e.idx_off.checked_add(idx_lo), hi.checked_sub(lo).and_then(|v| v.checked_mul(w))),
                ];
                let mut merged: Vec<(u64, u64)> = Vec::with_capacity(2);
                for (off, n) in ranges {
                    let (Some(off), Some(n)) = (off, n) else { continue };
                    if n == 0 { continue; }
                    if let Some((po, pn)) = merged.last_mut() {
                        if off <= po.saturating_add(*pn) {
                            let e2 = off.saturating_add(n);
                            *pn = e2.saturating_sub(*po);
                            continue;
                        }
                    }
                    merged.push((off, n));
                }
                if !merged.is_empty() {
                    out.push(SpanFile { path: s.klsb.file_path().to_path_buf(), ranges: merged });
                }
            }
        }
    }
    let q4_lo = ((s.elem_base / 32) * 18) as usize;
    let q4_hi = ((elem_end / 32) * 18) as usize;
    if let Some(q4_len) = q4_hi.checked_sub(q4_lo)
        && q4_len > 0
        && q4_hi <= s.q4.len()
        && let Some((path, off)) = q4_file_range(s.q4.as_ptr() as usize + q4_lo, q4_len)
    {
        out.push(SpanFile { path, ranges: vec![(off, q4_len as u64)] });
    }
    out
}

#[cfg(windows)]
fn warm_read_at(f: &std::fs::File, buf: &mut [u8], off: u64) -> usize {
    use std::os::windows::fs::FileExt;
    f.seek_read(buf, off).unwrap_or(0)
}

#[cfg(unix)]
fn warm_read_at(f: &std::fs::File, buf: &mut [u8], off: u64) -> usize {
    use std::os::unix::fs::FileExt;
    f.read_at(buf, off).unwrap_or(0)
}

#[cfg(not(any(windows, unix)))]
fn warm_read_at(_f: &std::fs::File, _buf: &mut [u8], _off: u64) -> usize { 0 }

thread_local! {
    static WARM_SCRATCH: std::cell::RefCell<Vec<u8>> = std::cell::RefCell::new(Vec::new());
}

static READ_DIAG: LazyLock<bool> = LazyLock::new(|| std::env::var_os("STRATA_READ_DIAG").is_some());
static READ_DIAG_ONCE: OnceLock<()> = OnceLock::new();

fn spawn_read_diag() {
    READ_DIAG_ONCE.get_or_init(|| {
        let t0 = Instant::now();
        let _ = std::thread::Builder::new().name("strata-read-diag".into()).spawn(move || loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
            let cs = cache_stats();
            let (fb, loads, skips, rereads, pvm) = super::packed::fault_stats();
            let (shits, smisses, sdrop, slive) = super::packed::scratch_stats();
            let (ecb, ecc, ecpf) = crate::expert_cache::global_pread_diag();
            let (wlive, wbytes) = warm_shared().inner.lock()
                .map_or((0usize, 0u64), |g| (g.warm.len(), g.warm_bytes));
            let line = format!("READ_DIAG t={:.0}s budget={}MiB wlive={} wbytes={}MiB spans={} bytes={}MiB ops={} skipped={} waits={} | exact hits={} misses={} preloads={} fill_mb={} bypass={} | tier fb={} loads={} skips={} rereads={} pvm={} shits={} smisses={} slive={}MiB | ec_fill={}MiB/{}calls pfr_hits={}MiB",
                t0.elapsed().as_secs_f64(), warm_budget() >> 20, wlive, wbytes >> 20,
                cs.warm_spans, cs.warm_bytes >> 20, cs.warm_ops, cs.warm_skipped,
                G_WARM_WAITS.load(Relaxed), cs.hits, cs.misses, cs.preloads,
                cs.matrix_fill_bytes >> 20, cs.bypass_calls,
                fb, loads, skips, rereads, pvm, shits, smisses, slive >> 20,
                ecb >> 20, ecc, ecpf >> 20);
            if let Some(dir) = std::env::var_os("TEMP") {
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(std::path::Path::new(&dir).join("kilo").join("readdiag.live")) {
                    use std::io::Write;
                    let _ = writeln!(f, "{line}");
                }
            }
            eprintln!("{line}");
        });
    });
}

pub(crate) fn warm_expert_span(s: &KlsbSlice<'_>, len: usize) {
    if !span_warm_enabled() { return; }
    if *READ_DIAG { spawn_read_diag(); }
    let key: Key = (s.q4.as_ptr() as usize, s.elem_base, len);
    let Some(elem_end) = s.elem_base.checked_add(len as u64) else { return };
    let shared = warm_shared();
    let budget = warm_budget();
    let now = Instant::now();
    {
        let mut g = shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(&(b, _)) = g.warm.get(&key) {
                if budget > 0 {
                    g.seq = g.seq.wrapping_add(1).max(1);
                    let seq = g.seq;
                    if let Some(e) = g.warm.get_mut(&key) { e.1 = seq; }
                    bump(&G_WARM_SKIPPED, 1);
                    return;
                }
                g.warm.remove(&key);
                g.warm_bytes = g.warm_bytes.saturating_sub(b);
                bump(&G_WARM_SKIPPED, 1);
            }
            if budget == 0 && g.recent_hit(&key, now) {
                bump(&G_WARM_SKIPPED, 1);
                return;
            }
            if !g.inflight.contains(&key) {
                g.inflight.insert(key);
                break;
            }
            bump(&G_WARM_WAITS, 1);
            g = shared.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }
    let q4_lo = ((s.elem_base / 32) * 18) as usize;
    let q4_hi = ((elem_end / 32) * 18) as usize;
    if let Some(q4) = s.q4.get(q4_lo..q4_hi) {
        if !q4.is_empty() && q4_file_range(s.q4.as_ptr() as usize + q4_lo, q4.len()).is_none() {
            prefetch_ranges(vec![(q4.as_ptr() as usize, q4.len())]);
        }
    }
    let mut bytes = 0u64;
    let mut ops = 0u64;
    let mut span_bytes = 0u64;
    for sf in expert_span_ranges(s, len) {
        let n: u64 = sf.ranges.iter().map(|&(_, n)| n).sum();
        if n == 0 { continue; }
        span_bytes += n;
        if let Ok(file) = std::fs::File::open(&sf.path) {
            WARM_SCRATCH.with(|c| {
                let mut buf = c.borrow_mut();
                for &(off, n) in &sf.ranges {
                    let mut done = 0u64;
                    while done < n {
                        let want = ((n - done) as usize).min(4 << 20);
                        let fo = off + done;
                        if !crate::expert_cache::pread_once(&sf.path, fo, want) {
                            done += want as u64;
                            continue;
                        }
                        if buf.len() < want { buf.resize(want, 0); }
                        ops += 1;
                        let got = warm_read_at(&file, &mut buf[..want], fo);
                        if got == 0 { break; }
                        bytes += got as u64;
                        done += got as u64;
                    }
                }
            });
        }
    }
    if span_bytes > 0 {
        bump(&G_WARM_SPANS, 1);
        bump(&G_WARM_BYTES, bytes);
        bump(&G_WARM_OPS, ops);
    }
    {
        let mut g = shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.inflight.remove(&key);
        if budget == 0 {
            g.note_recent(key, Instant::now());
        } else if span_bytes > 0 && span_bytes <= budget && !g.warm.contains_key(&key) {
            g.seq = g.seq.wrapping_add(1).max(1);
            let seq = g.seq;
            g.warm.insert(key, (span_bytes, seq));
            g.warm_bytes += span_bytes;
            if g.warm_bytes > budget || g.warm.len() > WARM_MARK_KEY_CAP {
                let mut lru: Vec<(u64, Key)> = g.warm.iter().map(|(&k, &(_, s))| (s, k)).collect();
                lru.sort_unstable();
                for &(_, old) in &lru {
                    if g.warm_bytes <= budget && g.warm.len() <= WARM_MARK_KEY_CAP { break; }
                    if let Some((b, _)) = g.warm.remove(&old) {
                        g.warm_bytes = g.warm_bytes.saturating_sub(b);
                    }
                }
            }
        }
    }
    shared.cv.notify_all();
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
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_window_off_for_test(true);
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
        set_window_off_for_test(false);
    }

    #[test]
    fn probation_bypass_and_zero_capacity_do_not_materialize_once_off() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_window_off_for_test(true);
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
        set_window_off_for_test(false);
    }

    #[test]
    fn pinned_profile_entries_are_not_evicted_and_preload_counts_bytes() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_window_off_for_test(true);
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
        set_window_off_for_test(false);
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

    #[test]
    fn expert_sidecar_ranges_prefault_span_tracks_idx_width() {
        let mut spans = Vec::new();
        for (tag, w) in [("prefault-w4", 4u8), ("prefault-w8", 8u8)] {
            let (q4, targets) = crate::klsb::tests::v4_make_q4_and_targets(&[256, 16], 0x1357);
            let recs = crate::klsb::tests::v4_encode_records(&q4, targets.len(), &targets, false, true);
            let fx = crate::klsb::tests::write_v4_files(
                tag, "blk.0.test.weight", &[256, 16], q4, targets, recs,
                false, Some(w), true, crate::klsb::VERSION_V4, 2,
            );
            let k = crate::klsb::Klsb::open(&fx.klsb_path).unwrap();
            let e = k.get(fx.name).unwrap();
            assert_eq!(e.idx_width, w);
            let idx_base = k.idx_slice(e).unwrap().as_ptr() as usize;
            let ks = KlsbSlice { klsb: &k, entry: e, q4: &fx.q4, elem_base: 2 * 256 };
            let ((_, rl), (ip, il)) = ks.expert_sidecar_ranges(256).unwrap();
            // b0=2, b1=3, lo=1, hi=4 -> [1*w, 4*w) = 3*w bytes of idx read-ahead.
            assert_eq!(ip - idx_base, w as usize, "prefault starts at lo*idx_width");
            assert_eq!(il, 3 * w as usize, "prefault covers (hi-lo)*idx_width bytes");
            let want_rec = k.idx_at(e, 3).unwrap() - k.idx_at(e, 1).unwrap();
            assert_eq!(rl as u64, want_rec, "rec span still uses width-correct idx values");
            spans.push((w, il));
        }
        assert_eq!(spans, vec![(4, 12), (8, 24)], "idx_width=4 prefaults half the bytes of idx_width=8");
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
    fn warm_expert_span_coalesces_and_skips_resident_span() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_span_warm_for_test(true);
        set_window_off_for_test(true);
        let (dir, path, kpath, g) = test_model("warm");
        let m = Model::load(&g).unwrap();
        let t = m.w.layer(0, "ffn_gate_exps.weight").unwrap();
        let e = t.expert(2, 4);
        let ks = m.klsb_slice(&e).unwrap();
        let len = e.rows * e.cols;
        let before = cache_stats();
        warm_expert_span(&ks, len);
        let mid = cache_stats();
        assert!(mid.warm_spans > before.warm_spans, "first warm must pread: {before:?} -> {mid:?}");
        assert!(mid.warm_bytes > before.warm_bytes);
        assert!(mid.warm_ops > before.warm_ops);
        warm_expert_span(&ks, len);
        let after = cache_stats();
        assert!(after.warm_skipped > mid.warm_skipped, "resident span must skip");
        std::thread::scope(|sc| {
            for _ in 0..4 { sc.spawn(|| warm_expert_span(&ks, len)); }
        });
        let done = cache_stats();
        assert!(done.warm_spans + done.warm_skipped >= after.warm_spans + after.warm_skipped + 4);
        set_window_off_for_test(false);
        set_span_warm_for_test(false);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&kpath);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cold_row_tiled_dot_matches_cached_and_existing_bits() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_window_off_for_test(true);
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
        set_window_off_for_test(false);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&kpath);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cached_exact_bits_serve_identical_v4_dot_chunks() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_window_off_for_test(true);
        let (dir, path, kpath, g) = test_model("cached-v4-parity");
        let m = Model::load(&g).unwrap();
        let t = m.w.layer(0, "ffn_gate_exps.weight").unwrap();
        let e = t.expert(2, 4);
        let Some(ks) = m.klsb_slice(&e) else { panic!("no klsb gate slice") };
        let cols = e.cols;
        let len = e.rows * cols;
        let (r0, r1) = (3, 9);
        let tokens = [0usize, 2, 1];
        let stride = cols;
        let mut xs = vec![0f32; tokens.len() * stride];
        for (i, v) in xs.iter_mut().enumerate() {
            *v = crate::klsb::bf16_round_f32(((i * 13 + 7) % 71) as f32 / 35.0 - 1.0);
        }
        let mut expected_bits = vec![0u16; len];
        ks.klsb.reconstruct_bf16_bits(ks.entry, ks.q4, ks.elem_base, &mut expected_bits);
        let mut want = vec![0f32; (r1 - r0) * tokens.len()];
        for (i, r) in (r0..r1).enumerate() {
            ks.exact_dot_row_multi_bf16_indexed_stride(
                r, cols, &xs, stride, &tokens, &mut want[i * tokens.len()..(i + 1) * tokens.len()], e.scale,
            );
        }

        g.klsb().unwrap().set_expert_cache(0);
        let cold = Matrix::new(ks, len);
        assert!(!cold.admitted());
        let mut got_v4 = vec![0f32; want.len()];
        cold.dot_chunk(r0, r1, cols, &xs, stride, &tokens, &mut got_v4, e.scale);
        for (a, b) in got_v4.iter().zip(&want) {
            assert_eq!(a.to_bits(), b.to_bits());
        }

        g.klsb().unwrap().set_expert_cache(len * 2);
        let first = Matrix::new(ks, len);
        assert!(!first.admitted());
        let warm = Matrix::new(ks, len);
        assert!(warm.admitted());
        fill_missing(std::iter::once(&warm));
        let bits = warm.slot.as_ref().and_then(|s| s.get()).expect("filled slot");
        assert_eq!(&bits[..], &expected_bits[..]);
        let mut got_cached = vec![0f32; want.len()];
        warm.dot_chunk(r0, r1, cols, &xs, stride, &tokens, &mut got_cached, e.scale);
        for (a, b) in got_cached.iter().zip(&got_v4) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_eq!(g.klsb().unwrap().experts.get().unwrap().lock().unwrap().max_capacity, len * 2);
        set_window_off_for_test(false);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&kpath);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn preload_profile_pins_hottest_fitting_experts() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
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

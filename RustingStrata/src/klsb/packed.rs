//! Clean file-backed packed BF16 expert tier (B1): the routing profile's hottest experts that miss the VRAM
//! pools are pre-decoded to raw BF16 bits into one read-only, page-aligned file. The CPU bypass dispatches
//! their rows straight to `packed_dot` over a read-only mapping: clean file pages the OS can drop freely, no
//! anonymous heap, no `fill`, no pagefile backing. `build-packed-tier` writes the file against a frozen
//! routing profile; the header stores that profile's hash and the tier warns (but still serves —
//! placement mismatch is perf-only, entry bytes are exact) on a mismatch.

use super::experts::{profile_path, RoutingProfile};
use super::{Klsb, KlsbSlice};
use crate::expert_cache::MATS;
use crate::model::Model;
use anyhow::{bail, Context};
use memmap2::Mmap;
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Acquire, Ordering::AcqRel, Ordering::Release, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

const MAGIC: &[u8; 4] = b"PKT1";
const VERSION: u32 = 1;
/// PKT2: same records, but entry payloads are MT12-style entropy segments (`klsb::ent`); the file header
/// carries the shared Huffman code lengths at offset 40..40+257, records start at `ENT_FIXED`.
const MAGIC2: &[u8; 4] = b"PKT2";
const VERSION2: u32 = 2;
const ALIGN: u64 = 4096;
const HEADER_FIXED: usize = 40;
const ENT_FIXED: usize = 552;
const REC_STRIDE: usize = 64;
const CHUNK: usize = 4096;

static TIER: OnceLock<Option<&'static PackedTier>> = OnceLock::new();
static TIER_CALLS: AtomicU64 = AtomicU64::new(0);
/// Set when the tier arena was allocated with large pages (already non-pageable; no VirtualLock needed).
static ARENA_LARGE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static TIER_ROWS: AtomicU64 = AtomicU64::new(0);
/// Stage-outcome counters (Pass 65 wave 2, folded into `report`): the inputs
/// that decide future serving-variant tuning (waiter timeout, demand-never-loads).
static TIER_TL_HITS: AtomicU64 = AtomicU64::new(0);
static TIER_CACHE_HITS: AtomicU64 = AtomicU64::new(0);
static TIER_LOADS: AtomicU64 = AtomicU64::new(0);
static TIER_LOAD_US: AtomicU64 = AtomicU64::new(0);
static TIER_WAITER_SKIPS: AtomicU64 = AtomicU64::new(0);
static TIER_FALLBACKS: AtomicU64 = AtomicU64::new(0);
/// Layer-ahead (O-CPUCACHE-002a) matrices pre-issued while the pool still computed the previous layer: the
/// prefetch-timeliness numerator's enqueue side (a pre-issued matrix that later serves a demand row counts as a
/// `tl`/`cache` hit above; this counts the enqueues themselves). Pass 66.
static TIER_AHEAD_ENQ: AtomicU64 = AtomicU64::new(0);
/// Singleflight waiter episodes that actually blocked on a Loading loader, and
/// their total blocked microseconds (bounded/pread mode blocks to completion).
static TIER_WAITER_WAITS: AtomicU64 = AtomicU64::new(0);
static TIER_WAITER_US: AtomicU64 = AtomicU64::new(0);
/// CLOCK admissions granted on a second touch (probation promotion or ghost
/// re-admission after a probation eviction) — see `MatrixCache::insert`/`get`.
static TIER_ADMISSION_HITS: AtomicU64 = AtomicU64::new(0);
/// Microseconds background loaders slept repaying pace-bucket debt (demand
/// loaders never sleep; their reservation is included in load timing only).
static TIER_PACE_US: AtomicU64 = AtomicU64::new(0);
/// Retries granted to expired singleflight `Failed` entries (per-token window).
static TIER_FAILED_RETRIES: AtomicU64 = AtomicU64::new(0);
/// Zero-write fill gate (`stage_matrix_try` / ring stager): loads refused by
/// the governor booking BEFORE any anonymous buffer is dirtied, served instead
/// from the clean read-only mmap slice (identical bytes, EXACTNESS §2.1
/// residency-only). Counted in `report` next to the scratch-pool line.
static TIER_FILL_GATED_LOADS: AtomicU64 = AtomicU64::new(0);
static TIER_FILL_GATED_BYTES: AtomicU64 = AtomicU64::new(0);

// ---- Wave 3 (no-residual): restream instrumentation + working-set pinning ----
// Headline counters separating first-touch reads from RE-READS of a matrix already
// served this run. A "load" is a successful whole-matrix `pread` in `stage_matrix`
// (demand or warm); TL/matrix-cache/ring serves are not reads. Wave-2 baseline
// (28-token prompt + 64 gen, shipping defaults): 5,324 loads over at most 4,860
// distinct matrices — i.e. >=464 re-reads even before counting the 16,603 ring
// fills (most of them cache hits re-published into ring slots). Target: re-reads
// = 0 for every matrix still inside the active pin generation (see `MatrixCache`).
/// Successful `pread` loads whose matrix was never served before this run.
static WS_FIRST_TOUCH_LOADS: AtomicU64 = AtomicU64::new(0);
static WS_FIRST_TOUCH_BYTES: AtomicU64 = AtomicU64::new(0);
/// Successful `pread` loads whose matrix WAS already served this run (restream).
/// Zero for fallback/mmap-slice serves (those are not staged loads); a nonzero
/// value is provably a matrix evicted after its pin generation rolled (capacity
/// spill — see the numeric bound on `tier_cache_cap`/`MatrixCache::insert`).
static WS_REREAD_LOADS: AtomicU64 = AtomicU64::new(0);
static WS_REREAD_BYTES: AtomicU64 = AtomicU64::new(0);
/// Distinct matrices served this run (seen-set size) and their decoded bytes.
static WS_DISTINCT_RUN: AtomicU64 = AtomicU64::new(0);
static WS_DISTINCT_RUN_BYTES: AtomicU64 = AtomicU64::new(0);
/// Demand serves answered by a pinned (current-generation) cache entry.
static WS_PIN_HITS: AtomicU64 = AtomicU64::new(0);
/// Pin-generation rolls (previous generation demoted to CLOCK under byte pressure).
static WS_PIN_ROLLS: AtomicU64 = AtomicU64::new(0);
static WS_PIN_DEMOTED_MATS: AtomicU64 = AtomicU64::new(0);
static WS_PIN_DEMOTED_BYTES: AtomicU64 = AtomicU64::new(0);
/// Wave 4: first-touch inserts that wanted to pin but were refused by
/// projected-headroom admission (`memory::pin_admission_ok`) and were served
/// unpinned from CLOCK/probation instead (identical bytes; retention only).
/// A nonzero count with zero emergency trims in the window counters is the
/// pacing proof: materialization stopped pinning 512 MiB+ above the gate.
static WS_PIN_SKIPPED_HEADROOM: AtomicU64 = AtomicU64::new(0);
static WS_PIN_SKIPPED_HEADROOM_BYTES: AtomicU64 = AtomicU64::new(0);
/// Wave 7 unified-budget clamp at tier open (`tier_cache_cap`): legacy-cap
/// bytes refused because the budget term bound below the legacy formula.
/// Printed in the ws report as the pin-site counter-proof; a refusal never
/// alters a serve (the smaller cap only bounds retention — CLOCK/probation,
/// demand faults and demoted pins serve identical bytes).
static WS_PIN_CAP_CLAMPED_BYTES: AtomicU64 = AtomicU64::new(0);
/// Ring fills skipped because the matrix was already cache-resident (the wave-2
/// 16,603-fill restream: stager claimed a slot and re-published an Arc the demand
/// path could already serve from the matrix cache).
static WS_RING_REPUBLISH_SKIPS: AtomicU64 = AtomicU64::new(0);
/// Ring fills published while NTA issuance was suppressed by the retained-matrix
/// policy (default off; `STRATA_NTA=1` opt-in for bisect) — proves issuance ~0
/// for resident/retained serves.
static WS_NTA_SKIPPED_RETAINED: AtomicU64 = AtomicU64::new(0);
/// NTA prefetches issued on first-touch fills only (bisect opt-in path).
static WS_NTA_FIRST_TOUCH: AtomicU64 = AtomicU64::new(0);

/// Active-window distinct tracking: `tier_resolve` (once per chunk, the shipping
/// contract in `experts.rs`) feeds a fixed resolve-count epoch; the report prints
/// the max distinct matrices/bytes in any epoch. At wave-2 rates (391,392 resolves
/// / 92 tokens ~ 4,254/token) an 8,192-resolve epoch spans ~2 tokens — the window
/// inside which a touched matrix must never be re-read. The pin region is sized
/// (governor room, `tier_cache_cap`) to hold many such epochs: zero re-reads inside
/// the active pin generation is by construction (pinned entries are never evicted
/// and are served before any `pread`/ring path).
const WIN_EPOCH_RESOLVES: u64 = 8192;
struct WinState {
    resolves_in_epoch: u64,
    set: std::collections::HashSet<(usize, u64)>,
    bytes_in_epoch: u64,
    max_mats: u64,
    max_bytes: u64,
    epochs: u64,
}
static WIN_STATE: std::sync::LazyLock<Mutex<WinState>> = std::sync::LazyLock::new(|| Mutex::new(WinState {
    resolves_in_epoch: 0,
    set: std::collections::HashSet::new(),
    bytes_in_epoch: 0,
    max_mats: 0,
    max_bytes: 0,
    epochs: 0,
}));

fn note_resolve_window(key: (usize, u64), mat_bytes: u64) -> bool {
    let mut w = lock(&WIN_STATE);
    w.resolves_in_epoch += 1;
    if w.resolves_in_epoch >= WIN_EPOCH_RESOLVES {
        w.max_mats = w.max_mats.max(w.set.len() as u64);
        w.max_bytes = w.max_bytes.max(w.bytes_in_epoch);
        w.epochs += 1;
        w.set.clear();
        w.bytes_in_epoch = 0;
        w.resolves_in_epoch = 0;
    }
    if w.set.insert(key) {
        w.bytes_in_epoch = w.bytes_in_epoch.saturating_add(mat_bytes);
        true
    } else {
        false
    }
}

/// (max distinct mats, max distinct bytes, closed epochs) for the active window.
fn window_stats() -> (u64, u64, u64) {
    let w = lock(&WIN_STATE);
    (w.max_mats.max(w.set.len() as u64), w.max_bytes.max(w.bytes_in_epoch), w.epochs)
}

/// Seen-set of every matrix whose staged load has succeeded this run, on the tier
/// (per-tier: a leaked tier is process-lifetime, so this is run-scoped).
struct SeenSet {
    set: std::collections::HashSet<(usize, u64)>,
}

impl SeenSet {
    fn new() -> Self {
        Self { set: std::collections::HashSet::new() }
    }
    /// Record a successful load; returns true on first touch this run.
    fn note_load(&mut self, key: (usize, u64), bytes: u64) -> bool {
        if self.set.insert(key) {
            WS_FIRST_TOUCH_LOADS.fetch_add(1, Relaxed);
            WS_FIRST_TOUCH_BYTES.fetch_add(bytes, Relaxed);
            WS_DISTINCT_RUN.fetch_add(1, Relaxed);
            WS_DISTINCT_RUN_BYTES.fetch_add(bytes, Relaxed);
            true
        } else {
            WS_REREAD_LOADS.fetch_add(1, Relaxed);
            WS_REREAD_BYTES.fetch_add(bytes, Relaxed);
            false
        }
    }
    fn contains(&self, key: &(usize, u64)) -> bool {
        self.set.contains(key)
    }
}

/// Pinning kill-switch (`STRATA_TIER_PIN=0` disables pin retention for bisect;
/// default on = the fixed policy). Demoted-pin CLOCK serving is unchanged.
fn pin_enabled() -> bool {
    std::env::var("STRATA_TIER_PIN").map(|v| v.trim() != "0").unwrap_or(true)
}

/// Total tier matrix-cache budget (anon RAM, governor-charged via
/// `MATRIX_CACHE_BYTES`): sized to governor room instead of the wave-2
/// `min(2 GiB, avail/8)` that held only ~1,024 of the 4,860 small-tier matrices.
/// Legacy formula mirrors the arena-admissibility bound already trusted in this
/// file (`arena_admissible_for`, avail/3 + 8 GiB headroom): `min(avail/3,
/// avail-8GiB, 6 GiB)`. On the 32 GiB dev box (avail ~19 GiB) this admits 6 GiB;
/// the pin region takes 3/4 (~4.5 GiB, ~2,300 matrices at the measured 2 MiB
/// average) — several active windows (each ~2 tokens, `WIN_EPOCH_RESOLVES`) of
/// headroom. The whole 9.5 GiB small tier does NOT fit any governor-safe cap,
/// so a 92-token run's distinct set can exceed the pin region: the residual
/// re-read path is exactly a matrix re-touched after its generation rolled and
/// was CLOCK-evicted, bounded by spill bytes
/// `max(0, distinct_run_bytes - pin_cap)` per roll and counted in `WS_REREAD_*`.
/// `STRATA_TIER_CACHE_MIB` overrides (bisect).
///
/// Wave-10 unified budget (one accounting at every discretionary site): the cap
/// is `min(avail/3, avail − 8 GiB, reconciled_headroom_for(Matrix))`, where the
/// reconciled headroom subtracts the floor, the 512 MiB saturation margin, the
/// realistic fill+prefill surge reserve (`fill_retained_estimate`, ~8 GiB on a
/// 71.9 GiB clean projection) and prior commitments, and exposes only half as
/// discretionary anon (the other half is a staging/surge cushion). The hard
/// `avail/3` and `avail − 8 GiB` bounds remain alongside it, so tier/pin/exact
/// never size sequentially against raw `available_ram()` and never book into the
/// saturation zone. Refused bytes are counted in `WS_PIN_CAP_CLAMPED_BYTES`.
/// Watchdog state is never read here beyond the read-only floor
/// (`watchdog_floor_mb`); a smaller cap only bounds retention, every serve falls
/// back to identical bytes. `STRATA_NO_FILL_PROJECTION=1` / `STRATA_NO_ANON_RECONCILE=1`
/// restore the legacy cap; `STRATA_FILL_RETAINED_MB` overrides the reserve.
fn tier_cache_cap() -> u64 {
    if let Some(mib) = std::env::var("STRATA_TIER_CACHE_MIB").ok().and_then(|v| v.trim().parse::<u64>().ok()) {
        let cap = (mib.min(16 * 1024) << 20).clamp(64 << 20, 16 << 30);
        WS_PIN_CAP_CLAMPED_BYTES.store(0, Relaxed);
        crate::memory::set_anon_commit(crate::memory::AnonCommit::Matrix, cap);
        return cap;
    }
    let legacy = 2u64 << 30;
    let cap = match crate::memory::available_ram() {
        None => legacy,
        Some(a) => {
            if crate::memory::util_caps_enabled()
                && let Some(headroom) = crate::memory::reconciled_headroom_for(crate::memory::AnonCommit::Matrix)
            {
                // Wave 10: the single reconciled headroom replaces both the fixed
                // 6 GiB ceiling and the ad-hoc fill/exact budget, so tier/pin/exact
                // never size sequentially against raw available_ram(). The hard
                // `len <= a/3 && len + 8 GiB <= a` anti-spill bound stays alongside
                // the headroom, and the headroom itself now reserves the realistic
                // fill+prefill surge (~8 GiB) plus a half-headroom surge cushion.
                (a / 3).min(a.saturating_sub(8u64 << 30)).min(headroom)
            } else {
                let legacy_cap = (a / 3).min(a.saturating_sub(8u64 << 30)).min(6u64 << 30);
                let floor_margin = (crate::memory::watchdog_floor_mb() << 20).saturating_add(1u64 << 30);
                let fill_retained = crate::memory::fill_retained_estimate();
                // Scratch pool committed at open (AnonCommit::Scratch, booked
                // before this cap runs) is a prior commitment here too.
                let budget = a.saturating_sub(floor_margin).saturating_sub(fill_retained)
                    .saturating_sub(crate::memory::anon_commit(crate::memory::AnonCommit::Scratch));
                legacy_cap.min(budget)
            }
        }
    };
    let cap = cap.min(256 << 20);
    WS_PIN_CAP_CLAMPED_BYTES.store(((crate::memory::available_ram().unwrap_or(0) / 3).min(6u64 << 30)).saturating_sub(cap), Relaxed);
    crate::memory::set_anon_commit(crate::memory::AnonCommit::Matrix, cap);
    cap
}

/// Wave-4 projection getter: the packed-tier cache cap the prefill window
/// can materialize (pin region = 3/4 of it; the remainder is CLOCK/probation
/// retention of demoted and unpinned matrices, so the CAP — not `pin_cap` —
/// bounds total prefill cache growth). Registered into
/// `weights::register_prefill_projection_pin` at tier open (see `open`); this
/// getter reads the opened cache's own `cap` so accounting consumers never
/// lock the cache on the insert path (`memory::pin_admission_ok` reads the
/// weights register). 0 when no tier/cache is open.
#[allow(dead_code)] // accounting API for governor/report consumers; insert path uses the register
pub(crate) fn pin_projection_bytes() -> u64 {
    tier().and_then(|t| t.matrix_cache.as_ref().map(|c| lock(c).cap))
        .unwrap_or_else(|| crate::weights::prefill_projection_pin_bytes())
}

// ---- O-CPUCACHE-001/005 (Pass 66): cache-geometry constants, ring sizing, kill-switches ----
/// L2 GEMV tile size in KiB (O-CPUCACHE-001): a 128-row x 2048-col BF16 tile is 512 KiB, double-buffered = 1 MiB,
/// inside the 1.25 MiB per-P-core L2. `STRATA_L2_TILE_KIB` overrides. Hint-only: sizes prefetch distance, never math.
pub fn l2_tile_kib() -> usize {
    std::env::var("STRATA_L2_TILE_KIB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(512)
}
/// Streaming-ring budget in MiB (O-CPUCACHE-001/003): 2/3 of the 24 MiB L3, leaving 8 MiB for OS/GPU/mailbox/activation
/// churn. `STRATA_L3_STREAM_MIB=0` is the kill-switch (ring off). The ring reuses anon slots (never freed: anon trim
/// would pagefile), so its bytes are governor-charged like the matrix cache.
pub fn l3_stream_mib() -> usize {
    std::env::var("STRATA_L3_STREAM_MIB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(16)
}
/// Ring slot count: an explicit `STRATA_RING_SLOTS` overrides the byte-derived
/// default sizing in `PackedTier::open` (budget / average matrix bytes). Without
/// the override this legacy helper returns 8 and the open path does not use it.
pub fn ring_slots() -> usize {
    std::env::var("STRATA_RING_SLOTS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8)
}
/// Total ring byte budget in MiB (`STRATA_RING_MIB`, default 64): slot count is
/// derived from this budget and the tier's average matrix size, not fixed at 8.
/// `0` is a kill-switch (see `ring_enable`).
pub fn ring_mib() -> u64 {
    std::env::var("STRATA_RING_MIB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(64)
}
/// Explicit `STRATA_RING_SLOTS` override, when set (byte-derived sizing otherwise).
fn ring_slots_override() -> Option<usize> {
    std::env::var("STRATA_RING_SLOTS").ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|n| *n > 0)
}
/// Cap on NTA prefetch instructions issued per ring fill (`STRATA_NTA_MAX_PREFETCH`,
/// default 4096): a 16 MiB matrix at cacheline stride otherwise issued ~262k hints.
pub fn nta_max_prefetch() -> usize {
    std::env::var("STRATA_NTA_MAX_PREFETCH").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(4096)
}
/// Layer-ahead peek (O-CPUCACHE-002a): `STRATA_PREFETCH_AHEAD=0` disables it (kill-switch).
pub fn prefetch_ahead() -> bool {
    std::env::var("STRATA_PREFETCH_AHEAD").map(|v| v.trim() != "0").unwrap_or(true)
}
/// Record a layer-ahead pre-issue (O-CPUCACHE-002a).
pub(crate) fn note_ahead_enqueue() {
    TIER_AHEAD_ENQ.fetch_add(1, Relaxed);
}

// ---- O-CPUCACHE-002b/003/004 (Pass 66): double-buffer ring, NTA discipline, PVM batching ----
/// Ring slot states (O-CPUCACHE-002b): a slot is FREE, then FILLING while the stager `pread`s it, then READY for
/// the consumer, IN_USE while a consumer holds it, and the consumer's ack returns it to READY (matrix retained for
/// reuse) or FREE (stager-evicted). The stager never drops a demanded matrix: with no free slot it stalls (backpressure).
const RING_FREE: u8 = 0;
const RING_FILLING: u8 = 1;
const RING_READY: u8 = 2;
const RING_IN_USE: u8 = 3;

static RING_FILLS: AtomicU64 = AtomicU64::new(0);
static RING_ACKS: AtomicU64 = AtomicU64::new(0);
static RING_STALLS: AtomicU64 = AtomicU64::new(0);
static RING_REUSE: AtomicU64 = AtomicU64::new(0);
static RING_BYTES: AtomicU64 = AtomicU64::new(0);
/// NTA (non-temporal) bytes prefetched/ streamed on the single-use tier path (O-CPUCACHE-003).
static NTA_BYTES: AtomicU64 = AtomicU64::new(0);
/// NTA prefetch instructions issued (capped per fill by `nta_max_prefetch`).
static NTA_PREFETCHES: AtomicU64 = AtomicU64::new(0);
/// PVM batches/ranges issued on the dedicated prefetch thread (O-CPUCACHE-004).
static PVM_BATCHES: AtomicU64 = AtomicU64::new(0);
static PVM_RANGES: AtomicU64 = AtomicU64::new(0);

/// Ring kill-switch (O-CPUCACHE-002b): `STRATA_RING_ENABLE=0` (or `STRATA_L3_STREAM_MIB=0`) disables the ring and
/// falls back to the existing matrix-cache/warm-thread path.
pub fn ring_enable() -> bool {
    std::env::var("STRATA_RING_ENABLE").map(|v| v.trim() != "0").unwrap_or(true) && l3_stream_mib() > 0 && ring_mib() > 0
}
/// NTA issuance (O-CPUCACHE-003, wave 3 policy): default OFF. Retained matrices
/// (pin generation / matrix cache / ring) are multi-token working set, so NTA
/// early-evict hints were pure issuance cost repeatedly pointed at resident bytes
/// (wave-2: 68,005,888 prefetches / run, 4,150 MiB issued, mostly for matrices
/// already TL/ring-resident). `STRATA_NTA=1` opts back in for bisect only, and
/// even then only first-touch fills are hinted (see `TierRing::stager_run`).
pub fn nta_enabled() -> bool {
    std::env::var("STRATA_NTA").map(|v| v.trim() != "0").unwrap_or(false)
}
/// PVM kill-switch (O-CPUCACHE-004): `STRATA_PVM=0` disables the batched PrefetchVirtualMemory warming path.
pub fn pvm_enabled() -> bool {
    std::env::var("STRATA_PVM").map(|v| v.trim() != "0").unwrap_or(true) && pvm_has_headroom()
}

fn pvm_has_headroom() -> bool {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    static LAST_MS: AtomicU64 = AtomicU64::new(u64::MAX);
    static OK: AtomicBool = AtomicBool::new(true);
    let now_ms = EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64;
    let last = LAST_MS.load(Ordering::Relaxed);
    if last != u64::MAX && now_ms.saturating_sub(last) < 250 { return OK.load(Ordering::Relaxed); }
    let headroom = (crate::memory::watchdog_floor_mb() << 20).saturating_add(4u64 << 30);
    let ok = crate::memory::available_ram().is_some_and(|a| a > headroom) && crate::memory::ws_over_target() == 0;
    OK.store(ok, Ordering::Relaxed);
    LAST_MS.store(now_ms, Ordering::Relaxed);
    ok
}

fn pvm_warm(ptr: usize, bytes: usize) {
    if !pvm_enabled() || bytes == 0 || !pvm_has_headroom() { return; }
    let key = (ptr, bytes);
    static SEEN: std::sync::OnceLock<Mutex<std::collections::HashSet<(usize, usize)>>> = std::sync::OnceLock::new();
    let mut seen = SEEN.get_or_init(|| Mutex::new(std::collections::HashSet::new())).lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() > 16384 && !seen.contains(&key) { return; }
    if !seen.insert(key) { return; }
    drop(seen);
    super::experts::prefetch_ranges(vec![key]);
}
/// Record one PVM batch (O-CPUCACHE-004): the dedicated prefetch thread coalesces a layer's ranges and issues them,
/// counting the batch and the coalesced ranges. Published in `report`.
pub(crate) fn note_pvm_batch(ranges: usize) {
    PVM_BATCHES.fetch_add(1, Relaxed);
    PVM_RANGES.fetch_add(ranges as u64, Relaxed);
}

pub(crate) fn evict_cold(want: u64) {
    let _ = evict_pressure(want);
}

pub(crate) fn evict_pressure(want: u64) -> u64 {
    if want == 0 { return 0; }
    tl_pressure_clear();
    let mut freed = 0u64;
    if let Some(t) = tier() {
        if let Some(cache) = t.matrix_cache.as_ref() {
            let (victims, f) = { lock(cache).evict_pressure(want) };
            freed = freed.saturating_add(f);
            drop(victims);
        }
        if freed < want && let Some(ring) = t.ring.as_ref() {
            let before = RING_BYTES.load(Relaxed);
            while ring.evict_lru_ready() {}
            freed = freed.saturating_add(before.saturating_sub(RING_BYTES.load(Relaxed)));
        }
    }
    if freed < want {
        freed = freed.saturating_add(scratch_pool_drain(want - freed));
    }
    freed
}

fn scratch_pool_drain(want: u64) -> u64 {
    let mut drained: Vec<Vec<u16>> = Vec::new();
    let freed = {
        let mut pool = lock(&SCRATCH_POOL);
        let mut freed = 0u64;
        while freed < want {
            let Some(i) = pool.free.iter().enumerate().max_by_key(|(_, b)| b.capacity()).map(|(i, _)| i) else { break; };
            let buf = pool.free.swap_remove(i);
            let sz = (buf.capacity() as u64) * 2;
            pool.bytes = pool.bytes.saturating_sub(sz);
            freed += sz;
            drained.push(buf);
        }
        publish_scratch_pool(pool.bytes);
        freed
    };
    drop(drained);
    freed
}

pub(crate) fn scratch_stats() -> (u64, u64, u64, u64) {
    (
        SCRATCH_HITS.load(Relaxed),
        SCRATCH_MISSES.load(Relaxed),
        SCRATCH_DROPPED_BYTES.load(Relaxed),
        MATBUF_LIVE_BYTES.load(Relaxed),
    )
}

pub(crate) fn fault_stats() -> (u64, u64, u64, u64, u64) {
    (
        TIER_FALLBACKS.load(Relaxed),
        TIER_LOADS.load(Relaxed),
        TIER_WAITER_SKIPS.load(Relaxed),
        WS_REREAD_LOADS.load(Relaxed),
        PVM_BATCHES.load(Relaxed),
    )
}
/// Live ring bytes (charged to the governor floor like the matrix cache; anon slots are reused, never freed).
pub fn ring_bytes() -> u64 {
    RING_BYTES.load(Relaxed)
}

/// Lower the calling thread's scheduling priority to BELOW_NORMAL (Windows `THREAD_PRIORITY_BELOW_NORMAL = -1`), so
/// the ring stager / prefetch thread overlaps decode without stealing a P-core from the expert pool (O-CPUCACHE-002b/
/// 004, the `weights.rs` Prefetch-thread precedent). Also requests low thread memory priority where the API exposes
/// it. No-op on non-Windows. Safe to call once per thread at startup.
fn set_thread_below_normal() {
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentThread() -> *mut core::ffi::c_void;
            fn SetThreadPriority(thread: *mut core::ffi::c_void, level: i32) -> i32;
        }
        unsafe { SetThreadPriority(unsafe { GetCurrentThread() }, -1); }
    }
}

/// O-CPUCACHE-003: NTA (non-temporal) eviction discipline for a freshly staged tier matrix, run by the stager when
/// the slot flips READY. The hot prefix (the first rows a token reuses across the layer) is pulled toward the cache
/// with `_MM_HINT_T1`; the remainder is single-use per token and gets `_MM_HINT_NTA` (early-evict class) so the
/// streamed tier bytes do not displace the ~5 hot experts + mailbox + activations from L3. `STRATA_NTA=0` disables it
/// (the span is left to the hardware prefetcher). NTA bytes are counted (`NTA_BYTES`). A prefetch is a pure hint —
/// it loads no register, writes no memory, branches nothing — so the exactness contract is untouched (F-LAM-A4-4).
#[cfg(target_arch = "x86_64")]
fn nta_prefetch_matrix(buf: &[u16]) {
    use std::arch::x86_64::*;
    if !nta_enabled() { return; }
    let max_pref = nta_max_prefetch();
    if max_pref == 0 { return; }
    let budget = (l3_stream_mib() << 20).max(64 << 10);
    let bytes = (buf.len() * 2).min(budget);
    if bytes == 0 { return; }
    let hot = (256 * 1024).min(bytes);
    // Cacheline stride, widened when needed so the total hints per fill stays
    // under `max_pref` (a hint is sampled every Nth line; issuance is capped).
    let lines = bytes.div_ceil(64);
    let stride_lines = lines.div_ceil(max_pref).max(1);
    let stride = stride_lines * 64;
    let base = buf.as_ptr() as *const i8;
    let mut prefetches = 0usize;
    let mut off = 0usize;
    while off < bytes {
        // `hint` must be a compile-time constant for `_mm_prefetch`: branch instead.
        unsafe {
            if off < hot {
                _mm_prefetch(base.add(off), _MM_HINT_T1);
            } else {
                _mm_prefetch(base.add(off), _MM_HINT_NTA);
            }
        }
        prefetches += 1;
        off += stride;
    }
    NTA_PREFETCHES.fetch_add(prefetches as u64, Relaxed);
    NTA_BYTES.fetch_add((prefetches * 64) as u64, Relaxed);
}
#[cfg(not(target_arch = "x86_64"))]
fn nta_prefetch_matrix(_buf: &[u16]) {}

pub(crate) struct PackedTier {
    /// (entry_index, elem_base) -> (off, len_elems, rows, cols, seg_bytes). PKT1: `off` is in elements
    /// into `bits`; PKT2: `off` is a byte offset into `ent.bytes` and `seg_bytes` the segment length.
    entries: HashMap<(usize, u64), (u64, u64, u64, u64, u64)>,
    bits: &'static [u16],
    ent: Option<EntData>,
    /// Tier file length when the tier was copied into the anonymous RAM arena at open, else 0 (mmap):
    /// the pin budget subtracts exactly this from any anonymous pin arena (Pass 28).
    arena_len: u64,
    /// Retained tier file handle for bounded-mode `pread` serving (Pass 63): rows are
    /// read into thread-local matrix buffers instead of faulting mmap pages into the
    /// process working set. `None` for arena/entropy backing or when unavailable.
    src: Option<std::fs::File>,
    /// Serve PKT1 mmap rows via `pread` (bounded memory mode at open): file pages then
    /// stay in the system cache (clean, reclaimable) instead of accumulating in-process.
    pread_ok: bool,
    /// Shared whole-matrix cache for pread serving (Pass 64): routing repeats hot
    /// experts every token, so resident matrices turn repeat misses into RAM hits.
    /// Byte-capped CLOCK (second-chance) cache; `None` unless `pread_ok`.
    matrix_cache: Option<std::sync::Mutex<MatrixCache>>,
    /// In-flight whole-matrix loads (Pass 65 singleflight): concurrent demand for
    /// one cold matrix coalesces onto a single `pread` instead of every claiming
    /// thread staging its own copy (thundering herd on cold experts).
    inflight: std::sync::Mutex<std::collections::HashMap<(usize, u64), std::sync::Arc<Inflight>>>,
    /// Tier loader pace bucket (wave 2 refined): (tokens, last refill) bounding
    /// aggregate loader `pread` rate — see `pace_reserve`/`pace_refund`.
    pace: std::sync::Mutex<(f64, std::time::Instant)>,
    /// Tier file length in bytes (footprint accounting; `bits.len()` counts u16
    /// elements for PKT1 and is empty for PKT2 — never use it for footprints).
    file_len: u64,
    /// Wave-3 restream accounting: every matrix whose staged load succeeded,
    /// used to classify each later load first-touch vs re-read (`SeenSet`).
    seen: std::sync::Mutex<SeenSet>,
    /// Async warming queue (Pass 64-speed, fallback-only when the ring is
    /// disabled): the CPU worker enqueues tier-served miss matrices here;
    /// dedicated threads stage them while the GPU computes the current layer,
    /// hiding `pread` latency behind compute. The set deduplicates enqueues;
    /// the queue is capped with drop-oldest (Pass 65).
    warm: std::sync::Mutex<(std::collections::VecDeque<(usize, u64)>, std::collections::HashSet<(usize, u64)>)>,
    warm_cv: std::sync::Condvar,
    /// O-CPUCACHE-002b: the double-buffer staging ring + its two stager threads. `None` when the ring is
    /// disabled (`STRATA_RING_ENABLE=0`/`STRATA_L3_STREAM_MIB=0`) or the tier is not pread-backed: the demand path
    /// then falls through to the matrix cache / singleflight pread exactly as before.
    ring: Option<TierRing>,
}

/// One in-flight whole-matrix load and its outcome (Pass 65 singleflight).
struct Inflight {
    state: std::sync::Mutex<InflightState>,
    cv: std::sync::Condvar,
}

enum InflightState {
    Loading,
    Ready(std::sync::Arc<MatBuf>),
    /// Loader failure, no longer sticky forever: `calls` is the `TIER_CALLS`
    /// snapshot (per-token demand counter) at failure and `attempts` the retry
    /// count so far. The entry expires once demand has advanced
    /// `FAILED_RETRY_CALLS` past `calls`, admitting one bounded retry — a
    /// permanently doomed matrix costs one attempt per window, not one per row.
    Failed { calls: u64, attempts: u32 },
}

/// Demand calls (`TIER_CALLS`) that must pass before a `Failed` singleflight
/// entry expires and one retry is admitted.
const FAILED_RETRY_CALLS: u64 = 2048;

fn failed_expired(calls: u64) -> bool {
    TIER_CALLS.load(Relaxed).saturating_sub(calls) >= FAILED_RETRY_CALLS
}

fn failed_state(attempts: u32) -> InflightState {
    InflightState::Failed { calls: TIER_CALLS.load(Relaxed), attempts }
}

/// Thread-local stage-cache entries per thread (tier audit #3/#5): gate/up-interleaved 32-row
/// chunks alternate between two matrices of one expert (and the down matrix follows), so a
/// single-entry TL missed on every task switch and paid a lock+cache scan per chunk. 16 entries
/// (round-robin victim) hold gate+up+down of the experts one thread's chunks touch in the
/// current window on top of the shared pin region; lookups are a lock-free local scan of 16
/// keys with no atomics and no global lock. TL eviction never causes a re-read by itself —
/// the shared matrix cache behind it pins the window (see `MatrixCache`).
const TL_ENTRIES: usize = 16;

struct TlStage {
    slots: [Option<((usize, (usize, u64)), std::sync::Arc<MatBuf>)>; TL_ENTRIES],
    next: usize,
    /// Live bytes in this thread's slots (governor accounting via TL_LIVE_BYTES).
    bytes: u64,
    epoch: u64,
}

static TL_PRESSURE_EPOCH: AtomicU64 = AtomicU64::new(0);

fn tl_epoch_sync(c: &mut TlStage) {
    let e = TL_PRESSURE_EPOCH.load(Relaxed);
    if c.epoch != e {
        let old = c.bytes;
        c.slots = std::array::from_fn(|_| None);
        c.next = 0;
        c.bytes = 0;
        c.epoch = e;
        if old > 0 { TL_LIVE_BYTES.fetch_sub(old, Relaxed); }
        crate::memory::set_tl_cache_bytes(TL_LIVE_BYTES.load(Relaxed));
    }
}

pub(crate) fn tl_pressure_clear() {
    TL_PRESSURE_EPOCH.fetch_add(1, Relaxed);
    TL_STAGE.with(|c| {
        let mut c = c.borrow_mut();
        tl_epoch_sync(&mut c);
    });
    crate::memory::set_tl_cache_bytes(TL_LIVE_BYTES.load(Relaxed));
}

thread_local! {
    /// Thread-local stage cache (Pass 65; 16-entry since wave 3): chunk tasks consume
    /// consecutive rows of one matrix on one thread, so most rows hit here without the global
    /// cache lock/hash. Holds at most 16 extra matrices per thread, governor-charged via
    /// `TL_LIVE_BYTES`/`set_tl_cache_bytes`. Keyed by tier identity (leaked `PackedTier` address) + matrix key
    /// (`(entry_index, elem_base)`): a future tier reload can never serve stale TL bytes for a
    /// different tier file.
    static TL_STAGE: std::cell::RefCell<TlStage> = std::cell::RefCell::new(TlStage {
        slots: std::array::from_fn(|_| None),
        next: 0,
        bytes: 0,
        epoch: 0,
    });
}

fn tl_stage_get(tier_id: usize, key: (usize, u64)) -> Option<std::sync::Arc<MatBuf>> {
    TL_STAGE.with(|c| {
        let mut c = c.borrow_mut();
        tl_epoch_sync(&mut c);
        c.slots.iter().flatten().find(|((id, k), _)| *id == tier_id && *k == key).map(|(_, a)| a.clone())
    })
}

/// Process-wide live TL stage bytes (sum over threads), published to the WS
/// governor's private floor via `memory::set_tl_cache_bytes`.
static TL_LIVE_BYTES: AtomicU64 = AtomicU64::new(0);

fn tl_stage_set(tier_id: usize, key: (usize, u64), arc: std::sync::Arc<MatBuf>) {
    let nsz = (arc.len() * 2) as u64;
    TL_STAGE.with(|c| {
        let mut c = c.borrow_mut();
        tl_epoch_sync(&mut c);
        let before = c.bytes;
        let mut replace_idx: Option<usize> = None;
        for (idx, slot) in c.slots.iter().enumerate() {
            if let Some(((id, k), _)) = slot {
                if *id == tier_id && *k == key {
                    replace_idx = Some(idx);
                    break;
                }
            }
        }
        if let Some(idx) = replace_idx {
            let old_sz = (c.slots[idx].as_ref().expect("replace idx").1.len() * 2) as u64;
            c.bytes = c.bytes.saturating_sub(old_sz).saturating_add(nsz);
            c.slots[idx] = Some(((tier_id, key), arc));
        } else {
            let i = c.next;
            if let Some((_, old)) = &c.slots[i] {
                c.bytes = c.bytes.saturating_sub((old.len() * 2) as u64);
            }
            c.bytes += nsz;
            c.slots[i] = Some(((tier_id, key), arc));
            c.next = (i + 1) % TL_ENTRIES;
        }
        let after = c.bytes;
        drop(c);
        if after > before {
            TL_LIVE_BYTES.fetch_add(after - before, Relaxed);
        } else if before > after {
            TL_LIVE_BYTES.fetch_sub(before - after, Relaxed);
        }
    });
    crate::memory::set_tl_cache_bytes(TL_LIVE_BYTES.load(Relaxed));
}

/// Per-chunk resolve counters (tier audit #3/#5): `tier_resolve` calls and the resolves that
/// were served from the thread-local stage cache, counted once per chunk/task instead of per
/// row. Published in `report`.
static TIER_RESOLVES: AtomicU64 = AtomicU64::new(0);
static TIER_RESOLVE_TL_HITS: AtomicU64 = AtomicU64::new(0);

/// (chunk resolves, resolves served from the TL stage cache) since process start.
pub(crate) fn chunk_resolve_stats() -> (u64, u64) {
    (TIER_RESOLVES.load(Relaxed), TIER_RESOLVE_TL_HITS.load(Relaxed))
}

/// Poison-tolerant lock (wave 2): a panicked holder degrades to guarded access
/// (mmap fallback on any later failure) instead of a panic cascade through
/// every `.unwrap()` on the decode path.
fn lock<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

static MATBUF_LIVE_BYTES: AtomicU64 = AtomicU64::new(0);

// ---- Persistent bounded scratch pool (anon-commit churn fix) ----
// Per-token tier staging previously did a fresh `try_reserve_exact` per load
// in `MatBuf::alloc` and freed the `Vec` to the OS allocator on `Drop`:
// ~130 MiB/token of anonymous commit/free cycling at saturation (avail
// hovering at the floor+1 GiB decode-freeze gate), faulting fresh pages and
// driving pagefile writes while serving fallback-free. The pool below keeps
// freed matrix buffers resident and hands them to the next loader best-fit:
// allocated once at tier open (`warm_scratch_pool`, fill/warmup phase, pages
// faulted in then), reused across every decode token with zero alloc/free in
// steady state (the only steady-state ops are a lock, a best-fit scan over
// <=32 slots, and atomics). Bytes are bit-identical: `read_from` overwrites
// the whole checked-out span before any serve, exactly as the uninitialized
// cold allocation did. The pool is bounded (`STRATA_SCRATCH_POOL_MIB`,
// default 256 MiB; 0 disables pooling — returns free to the allocator again
// for bisect); a return that would exceed the cap frees to the allocator
// (cold path only). No writable temp file is ever created: over-limit loads
// keep the existing clean file-backed mmap-slice fallback in `tier_resolve`/
// `row_pread` (identical bytes, evictable clean pages, zero pagefile write).
// Residency split is preserved: pooled bytes are dirty anon charged to the
// governor (via `SCRATCH_POOL_BYTES` in the governor `arena` term and the
// `AnonCommit::Scratch` reconciled-budget slot); nothing here is file-backed
// or clean. Evict-for-room is preserved: `stage_matrix_try` still calls
// `MatrixCache::evict_for` and drops the victims (now into this pool, outside
// the cache lock) BEFORE `MatBuf::alloc`, so the loader reuses a victim
// buffer instead of committing a new one — the fb=0/skips=0 deadlock fix is
// untouched (no lock-order change: the pool lock is a leaf, never held while
// acquiring cache/ring/TL locks, and `alloc` pops under it then releases).
/// Free pooled buffer capacities (bytes): the governor charges this live
/// (memory.rs governor tick folds it into the `arena` term alongside
/// `MATRIX_CACHE_BYTES`; live checked-out buffers ride the matrix cache /
/// live-limit accounting instead, best-fit keeps the excess small).
pub(crate) static SCRATCH_POOL_BYTES: AtomicU64 = AtomicU64::new(0);
/// Steady-state reuse hits / cold misses (a miss allocates once and the
/// buffer enters the pool on drop, self-warming the steady state).
static SCRATCH_HITS: AtomicU64 = AtomicU64::new(0);
static SCRATCH_MISSES: AtomicU64 = AtomicU64::new(0);
/// Bytes freed to the allocator because a return exceeded the pool cap (or
/// pooling is disabled): nonzero only on the cold/full path, never steady state.
static SCRATCH_DROPPED_BYTES: AtomicU64 = AtomicU64::new(0);
/// Bytes freed to the allocator by pressure sheds (`scratch_pool_shed_to_floor`):
/// freed dirty pages are discarded by the OS, never written back — shedding the
/// free pool under fill pressure removes the trim-write source outright.
static SCRATCH_SHED_BYTES: AtomicU64 = AtomicU64::new(0);
/// Bytes committed by the one-time warmup at tier open.
static SCRATCH_WARMED_BYTES: AtomicU64 = AtomicU64::new(0);

struct ScratchPool {
    free: Vec<Vec<u16>>,
    /// Sum of `capacity * 2` over `free` (kept in lockstep with the vec).
    bytes: u64,
}

static SCRATCH_POOL: Mutex<ScratchPool> = Mutex::new(ScratchPool { free: Vec::new(), bytes: 0 });

/// Pool capacity in bytes (`STRATA_SCRATCH_POOL_MIB`, default 256; 0 disables).
/// Cached in a `OnceLock` (the `pace_cfg` precedent): take/return run per
/// staged load and must not allocate for an env lookup in steady state.
fn scratch_pool_cap() -> u64 {
    static CAP: OnceLock<u64> = OnceLock::new();
    *CAP.get_or_init(|| match std::env::var("STRATA_SCRATCH_POOL_MIB").ok().and_then(|v| v.trim().parse::<u64>().ok()) {
        Some(mib) => mib.min(16 * 1024) << 20,
        None => 256 << 20,
    })
}

/// Publish pooled bytes to the governor charge and the reconciled budget slot.
fn publish_scratch_pool(bytes: u64) {
    SCRATCH_POOL_BYTES.store(bytes, Relaxed);
    crate::memory::set_anon_commit(crate::memory::AnonCommit::Scratch, bytes);
}

/// Take a pooled buffer with `capacity >= elems` (best fit); `None` = cold miss.
fn scratch_take(elems: usize) -> Option<Vec<u16>> {
    if scratch_pool_cap() == 0 {
        return None;
    }
    let mut pool = lock(&SCRATCH_POOL);
    let mut best: Option<usize> = None;
    for (i, b) in pool.free.iter().enumerate() {
        if b.capacity() >= elems && best.is_none_or(|bi| b.capacity() < pool.free[bi].capacity()) {
            best = Some(i);
        }
    }
    let i = best?;
    let buf = pool.free.swap_remove(i);
    pool.bytes = pool.bytes.saturating_sub((buf.capacity() as u64) * 2);
    publish_scratch_pool(pool.bytes);
    SCRATCH_HITS.fetch_add(1, Relaxed);
    Some(buf)
}

/// Return a dropped matrix buffer to the pool (bounded), or free it when the
/// pool is full/disabled. The guard is released before any free so the free
/// path never runs under the pool lock.
fn scratch_return(buf: Vec<u16>) {
    if buf.capacity() == 0 {
        return;
    }
    let cap_bytes = (buf.capacity() as u64) * 2;
    let limit = scratch_pool_cap();
    {
        let mut pool = lock(&SCRATCH_POOL);
        if limit > 0 && pool.bytes.saturating_add(cap_bytes) <= limit {
            pool.bytes += cap_bytes;
            pool.free.push(buf);
            publish_scratch_pool(pool.bytes);
            return;
        }
    }
    SCRATCH_DROPPED_BYTES.fetch_add(cap_bytes, Relaxed);
}

/// Shed free pooled buffers down to a small floor (two smallest, <=32 MiB
/// total) under fill-headroom pressure. Free pooled buffers are dirty anon
/// the OS cannot distinguish from cold retains: while the GPU fill faults
/// clean file pages in, the trimmer writes these pages to the pagefile
/// (proc write 0.0, sustained pagefile growth — the armed-canonical trip).
/// Freeing them to the allocator discards the pages with zero disk writes;
/// the retained floor keeps best-fit reuse alive, and decode demand re-warms
/// the pool through normal `scratch_return` once pressure passes. Governor
/// accounting is unchanged in kind: `AnonCommit::Scratch` publishes the live
/// free-pool bytes exactly as `scratch_take`/`scratch_return` do, and the
/// lock is dropped before any buffer is freed (same leaf discipline).
pub(crate) fn scratch_pool_shed_to_floor() {
    let mut shed: Vec<Vec<u16>> = Vec::new();
    {
        let mut pool = lock(&SCRATCH_POOL);
        if pool.free.len() <= 2 {
            return;
        }
        // Best-fit take scans the whole vec, so ordering is free to change.
        pool.free.sort_unstable_by_key(|b| b.capacity());
        let mut keep_bytes = 0u64;
        let mut split = pool.free.len();
        for (i, b) in pool.free.iter().enumerate() {
            let sz = (b.capacity() as u64) * 2;
            if i < 2 && keep_bytes.saturating_add(sz) <= (32 << 20) {
                keep_bytes = keep_bytes.saturating_add(sz);
            } else {
                split = i;
                break;
            }
        }
        if split >= pool.free.len() {
            return;
        }
        let mut freed = 0u64;
        for b in pool.free.drain(split..) {
            freed = freed.saturating_add((b.capacity() as u64) * 2);
            shed.push(b);
        }
        pool.bytes = pool.bytes.saturating_sub(freed);
        publish_scratch_pool(pool.bytes);
        SCRATCH_SHED_BYTES.fetch_add(freed, Relaxed);
    }
    drop(shed);
}

/// Warm the pool once at tier open (fill/warmup, before the matrix cache is
/// sized and before any decode token): allocate `slots` buffers at the
/// largest staged matrix size in the tier, fault their pages in now, and
/// book the committed bytes to the reconciled budget (`AnonCommit::Scratch`)
/// BEFORE `tier_cache_cap` runs, so the matrix/pin/exact caps subtract the
/// pool instead of double-booking the same headroom. Sized by the pool cap
/// clamped to the reconciled headroom for the Scratch slot when unified
/// caps are on; soft-fails to a cold/self-warming pool (0 pre-warmed) — the
/// first token's evicted/cold buffers still enter the pool on drop.
/// Returns warmed bytes.
fn warm_scratch_pool(entries: &HashMap<(usize, u64), (u64, u64, u64, u64, u64)>) -> u64 {
    let cap = scratch_pool_cap();
    if cap == 0 {
        return 0;
    }
    // Largest matrix `stage_matrix` will stage (<=32 MiB rows cap = 16M elems).
    let max_elems = entries.values().map(|e| e.1).filter(|n| *n > 0 && *n <= (16 << 20)).max().unwrap_or(0) as usize;
    if max_elems == 0 {
        return 0;
    }
    let max_bytes = (max_elems as u64) * 2;
    let mut want = cap;
    if crate::memory::util_caps_enabled()
        && let Some(headroom) = crate::memory::reconciled_headroom_for(crate::memory::AnonCommit::Scratch)
    {
        want = want.min(headroom);
    }
    if want < max_bytes {
        return 0;
    }
    let slots = ((want / max_bytes) as usize).clamp(2, 256);
    // Allocate + fault pages WITHOUT the pool lock (open is single-threaded
    // here in practice — ring/warm threads spawn after the tier is leaked —
    // but keep the lock hold to the push so the invariant is unconditional).
    let mut made: Vec<Vec<u16>> = Vec::new();
    let mut made_bytes = 0u64;
    for _ in 0..slots {
        let mut buf: Vec<u16> = Vec::new();
        if buf.try_reserve_exact(max_elems).is_err() {
            break;
        }
        // SAFETY: capacity >= max_elems reserved above; contents are
        // overwritten wholesale by `read_from` before any serve.
        unsafe { buf.set_len(max_elems); }
        buf.clear();
        made_bytes = made_bytes.saturating_add((buf.capacity() as u64) * 2);
        made.push(buf);
    }
    if made.is_empty() {
        return 0;
    }
    let n = made.len();
    let warmed = {
        let mut pool = lock(&SCRATCH_POOL);
        let before = pool.bytes;
        pool.free.reserve(n);
        pool.free.extend(made);
        pool.bytes = pool.bytes.saturating_add(made_bytes);
        publish_scratch_pool(pool.bytes);
        pool.bytes - before
    };
    SCRATCH_WARMED_BYTES.fetch_add(warmed, Relaxed);
    warmed
}

thread_local! {
    /// Per-thread PKT2 row-decode scratch (the synchronous `row_fallback` /
    /// `TierHandle::with_row` Ent paths): taken out for the decode+consume,
    /// restored after — re-entrant use takes an empty vec and allocates its
    /// own, dropping at most one buffer on the rare nested path. Steady state
    /// is zero alloc/free; the owned-`Cow` `row()` path is unchanged (its
    /// contract returns caller-owned bytes).
    static ENT_ROW_SCRATCH: std::cell::RefCell<Vec<u16>> = std::cell::RefCell::new(Vec::new());
}

/// Decode one PKT2 row into the thread-local scratch and consume it via `f`.
/// Identical bytes to the previous per-row `vec![0u16; cols]`: a successful
/// `decode_range` writes every element of the row before `f` sees it.
fn with_ent_row<R>(seg: &[u8], table: &crate::klsb::ent::HuffTable, at_elems: usize, cols: usize, f: impl FnOnce(&[u16]) -> R) -> Option<R> {
    let mut v = ENT_ROW_SCRATCH.with(|c| std::mem::take(&mut *c.borrow_mut()));
    v.clear();
    v.resize(cols, 0);
    let ok = crate::klsb::ent::decode_range(seg, table, at_elems, &mut v).is_some();
    let out = if ok { Some(f(&v)) } else { None };
    ENT_ROW_SCRATCH.with(|c| {
        let mut slot = c.borrow_mut();
        if slot.is_empty() {
            *slot = v;
        }
    });
    out
}

fn matbuf_live_limit() -> u64 {
    pin_projection_bytes()
        .saturating_add(ring_mib() << 20)
        .saturating_add(TL_LIVE_BYTES.load(Relaxed))
        .saturating_add(256 << 20)
}

struct MatBuf {
    buf: Vec<u16>,
}

impl MatBuf {
    fn alloc(elems: usize) -> Option<MatBuf> {
        let bytes = (elems as u64).checked_mul(2)?;
        let prev = MATBUF_LIVE_BYTES.fetch_add(bytes, Relaxed);
        if prev.saturating_add(bytes) > matbuf_live_limit() {
            MATBUF_LIVE_BYTES.fetch_sub(bytes, Relaxed);
            return None;
        }
        // Steady state: reuse a pooled buffer (zero alloc/free). The live-byte
        // limit above is checked first and unchanged — a pool hit commits no
        // new anon, a miss allocates once and self-warms the pool on drop.
        if let Some(mut buf) = scratch_take(elems) {
            // SAFETY: pooled capacity >= elems (checked in `scratch_take`);
            // `read_from` overwrites the whole span before any serve.
            unsafe { buf.set_len(elems); }
            return Some(MatBuf { buf });
        }
        SCRATCH_MISSES.fetch_add(1, Relaxed);
        let mut buf: Vec<u16> = Vec::new();
        if buf.try_reserve_exact(elems).is_err() {
            MATBUF_LIVE_BYTES.fetch_sub(bytes, Relaxed);
            return None;
        }
        unsafe { buf.set_len(elems); }
        Some(MatBuf { buf })
    }

    fn read_from(&mut self, src: &std::fs::File, off: u64, bytes: usize) -> std::io::Result<()> {
        let dst = unsafe { std::slice::from_raw_parts_mut(self.buf.as_mut_ptr() as *mut u8, bytes) };
        crate::weights::read_span_until_required(src, off, dst, bytes)
    }
}

impl std::ops::Deref for MatBuf {
    type Target = [u16];
    fn deref(&self) -> &[u16] {
        &self.buf
    }
}

impl Drop for MatBuf {
    fn drop(&mut self) {
        MATBUF_LIVE_BYTES.fetch_sub((self.buf.len() as u64) * 2, Relaxed);
        // Return the allocation to the bounded pool instead of freeing it to
        // the OS allocator: commit stays resident (governor-charged) and the
        // next loader reuses it with no alloc/free cycle.
        let buf = std::mem::take(&mut self.buf);
        scratch_return(buf);
    }
}

/// RAII singleflight loader guard (wave 2): if the loader panics anywhere
/// between registration and publication, drop publishes `Failed` (expiring
/// after the retry window, like any loader failure) and notifies, so the key
/// can never wedge in `Loading`. Disarmed by `finish` paths in `stage_matrix`
/// once the outcome is published.
struct LoaderGuard {
    inflight: std::sync::Arc<Inflight>,
    armed: bool,
    attempts: u32,
}

impl Drop for LoaderGuard {
    fn drop(&mut self) {
        if self.armed {
            *lock(&self.inflight.state) = failed_state(self.attempts.max(1));
            self.inflight.cv.notify_all();
        }
    }
}

/// Byte-capped CLOCK cache of whole tier matrices staged by `pread` (Pass 64;
/// second-chance eviction Pass 65), with second-touch admission: a first load
/// lands in a probationary segment; a second demand removes the hit from
/// probation (`get` promotion) or, after a probation eviction, re-admits from
/// a bounded key-only ghost set on the next load. One-hit wonders (warm
/// pre-stages never demanded, scan traffic) churn only probation bytes, never
/// the admitted CLOCK set — the cap is far below the per-token working set, so
/// FIFO-thrash admission was the reload storm. The cap is anonymous RAM: it is
/// charged into `klsb::arena_ram_bytes` (governor floor + admission budgets),
/// probation bytes included. Eviction is lazy on insert only, bounded to 128
/// CLOCK steps per insert (soft-cap overshoot drains on later inserts), and
/// victim `Arc`s are collected and dropped by the caller outside the lock —
/// `get` never sweeps. `peek`/`contains` never mark referenced/promote.
struct CacheEntry {
    arc: std::sync::Arc<MatBuf>,
    referenced: bool,
    admitted: bool,
    /// Pin generation (wave 3): 0 = unpinned (CLOCK/probation); nonzero pins the
    /// entry to that generation. Current-generation pins are NEVER evicted — a
    /// matrix first-touched in the active window is served from here until the
    /// window rolls, which is what makes active-window re-reads impossible.
    generation: u32,
}

struct MatrixCache {
    map: HashMap<(usize, u64), CacheEntry>,
    /// Admitted CLOCK queue (front = next second-chance candidate).
    order: std::collections::VecDeque<(usize, u64)>,
    /// Probationary FIFO queue; promoted entries become stale and are skipped.
    probation: std::collections::VecDeque<(usize, u64)>,
    /// Key-only ghost queue/set of probation evictions awaiting a second touch.
    ghost: std::collections::VecDeque<(usize, u64)>,
    ghost_set: std::collections::HashSet<(usize, u64)>,
    /// Total governor-charged bytes (admitted + probation + pinned).
    bytes: u64,
    prob_bytes: u64,
    adm_bytes: u64,
    /// Live bytes in the current pin generation.
    pin_bytes: u64,
    /// Current pin generation (starts at 1; 0 means unpinned).
    cur_gen: u32,
    cap: u64,
    prob_cap: u64,
    /// Pin-region byte budget (subset of `cap`; 0 disables pinning).
    pin_cap: u64,
}

/// Live matrix-cache bytes, for the anon-RAM accounting in `klsb::arena_ram_bytes`.
pub(crate) static MATRIX_CACHE_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl MatrixCache {
    fn new(cap: u64, pin_cap: u64) -> Self {
        let prob_cap = if cap == 0 { 0 } else { (cap / 8).max(1 << 20).min(cap) };
        Self {
            map: HashMap::new(),
            order: std::collections::VecDeque::new(),
            probation: std::collections::VecDeque::new(),
            ghost: std::collections::VecDeque::new(),
            ghost_set: std::collections::HashSet::new(),
            bytes: 0,
            prob_bytes: 0,
            adm_bytes: 0,
            pin_bytes: 0,
            cur_gen: 1,
            cap,
            prob_cap,
            pin_cap: pin_cap.min(cap),
        }
    }

    /// Demote every current-generation pin to the admitted CLOCK set and advance
    /// the generation. Called only from `insert` when the pin region cannot hold
    /// the next first-touch matrix: eviction stays outside-window (demoted pins
    /// compete in CLOCK; current pins are untouchable). Demotions are the counted
    /// minimal spill — a later re-touch of a demoted+evicted matrix is a counted
    /// `WS_REREAD_*`, never silent.
    fn roll_generation(&mut self) {
        let old = self.cur_gen;
        let mut demoted_keys: Vec<(usize, u64)> = Vec::new();
        let mut demoted_bytes = 0u64;
        for (k, e) in self.map.iter_mut() {
            if e.generation == old && old != 0 {
                e.generation = 0;
                e.admitted = true;
                e.referenced = true;
                let sz = (e.arc.len() * 2) as u64;
                demoted_bytes += sz;
                demoted_keys.push(*k);
            }
        }
        if demoted_keys.is_empty() {
            return;
        }
        let n_demoted = demoted_keys.len() as u64;
        self.pin_bytes = self.pin_bytes.saturating_sub(demoted_bytes);
        self.adm_bytes += demoted_bytes;
        for k in demoted_keys {
            self.order.push_back(k);
        }
        self.cur_gen = old.wrapping_add(1).max(1);
        WS_PIN_ROLLS.fetch_add(1, Relaxed);
        WS_PIN_DEMOTED_MATS.fetch_add(n_demoted, Relaxed);
        WS_PIN_DEMOTED_BYTES.fetch_add(demoted_bytes, Relaxed);
    }

    fn sync(&self) {
        MATRIX_CACHE_BYTES.store(self.bytes, std::sync::atomic::Ordering::Relaxed);
    }

    /// Residency peek with no touch: warm enqueue / background re-validation
    /// must not mark referenced (or promote) a never-demanded matrix.
    fn contains(&self, key: &(usize, u64)) -> bool {
        self.map.contains_key(key)
    }

    fn peek(&self, key: &(usize, u64)) -> Option<std::sync::Arc<MatBuf>> {
        self.map.get(key).map(|e| e.arc.clone())
    }

    fn promote(&mut self, key: (usize, u64)) {
        let Some(e) = self.map.get_mut(&key) else { return };
        if e.admitted { return; }
        let sz = (e.arc.len() * 2) as u64;
        // Wave 10 (RC4): book the remaining projection for promotions too, not
        // just pins; a refused entry stays probationary (still servable).
        if !crate::memory::matrix_insert_headroom_ok(sz) { return; }
        e.admitted = true;
        e.referenced = true;
        self.prob_bytes = self.prob_bytes.saturating_sub(sz);
        self.adm_bytes += sz;
        drop(e);
        self.order.push_back(key);
        TIER_ADMISSION_HITS.fetch_add(1, Relaxed);
    }

    /// Demand hit: admitted entries set the CLOCK referenced bit; a probation
    /// hit is the second touch and promotes to admitted. Never evicts/sweeps.
    /// Returns `(arc, pinned_now)` — pinned_now is true only for a
    /// current-generation pin (the wave-3 zero-restream serve class).
    fn get_ex(&mut self, key: &(usize, u64)) -> Option<(std::sync::Arc<MatBuf>, bool)> {
        let (arc, admitted, pinned_now) = {
            let e = self.map.get_mut(key)?;
            e.referenced = true;
            (e.arc.clone(), e.admitted, e.generation != 0 && e.generation == self.cur_gen)
        };
        if !admitted {
            self.promote(*key);
        }
        Some((arc, pinned_now))
    }

    fn get(&mut self, key: &(usize, u64)) -> Option<std::sync::Arc<MatBuf>> {
        self.get_ex(key).map(|(a, _)| a)
    }

    fn ghost_push(&mut self, key: (usize, u64)) {
        if !self.ghost_set.insert(key) { return; }
        self.ghost.push_back(key);
        while self.ghost.len() > 8192 {
            let Some(front) = self.ghost.pop_front() else { break };
            self.ghost_set.remove(&front);
        }
    }

    fn evict_probation(&mut self, victims: &mut Vec<std::sync::Arc<MatBuf>>) {
        while self.prob_bytes > self.prob_cap {
            let Some(front) = self.probation.pop_front() else { break };
            if !matches!(self.map.get(&front), Some(e) if !e.admitted) { continue; }
            if let Some(e) = self.map.remove(&front) {
                let sz = (e.arc.len() * 2) as u64;
                self.prob_bytes = self.prob_bytes.saturating_sub(sz);
                self.bytes = self.bytes.saturating_sub(sz);
                victims.push(e.arc);
                self.ghost_push(front);
            }
        }
    }

    /// Lazy CLOCK eviction, insert-time only, bounded to 128 steps per call so
    /// the cache lock is never held for a whole-cache sweep; referenced entries
    /// rotate once with the bit cleared. Soft-cap overshoot drains later.
    fn evict_admitted_lazy(&mut self, victims: &mut Vec<std::sync::Arc<MatBuf>>) {
        let adm_cap = self.cap.saturating_sub(self.prob_cap);
        let mut steps = 0usize;
        while self.adm_bytes > adm_cap && steps < 128 {
            steps += 1;
            let Some(front) = self.order.pop_front() else { break };
            enum Act { Rotate, Evict, Stale }
            let act = match self.map.get(&front) {
                // Current-generation pins are never evicted (wave-3 invariant);
                // demoted pins carry gen 0 and compete here normally.
                Some(e) if e.admitted => {
                    if e.generation != 0 && e.generation == self.cur_gen || e.referenced { Act::Rotate } else { Act::Evict }
                }
                _ => Act::Stale,
            };
            match act {
                Act::Rotate => {
                    if let Some(e) = self.map.get_mut(&front) { e.referenced = false; }
                    self.order.push_back(front);
                }
                Act::Evict => {
                    if let Some(e) = self.map.remove(&front) {
                        let sz = (e.arc.len() * 2) as u64;
                        self.adm_bytes = self.adm_bytes.saturating_sub(sz);
                        self.bytes = self.bytes.saturating_sub(sz);
                        victims.push(e.arc);
                    }
                }
                Act::Stale => {}
            }
        }
    }

    fn evict_for(&mut self, need: u64) -> Vec<std::sync::Arc<MatBuf>> {
        let mut victims: Vec<std::sync::Arc<MatBuf>> = Vec::new();
        if self.cap == 0 { return victims; }
        let target = self.cap.saturating_sub(need.min(self.cap));
        if self.bytes <= target { return victims; }
        self.evict_probation(&mut victims);
        let mut steps = 0usize;
        while self.bytes > target && steps < 4096 {
            steps += 1;
            let Some(front) = self.order.pop_front() else { break };
            enum Act { Rotate, Evict, Stale }
            let act = match self.map.get(&front) {
                Some(e) if e.admitted => {
                    if e.generation != 0 && e.generation == self.cur_gen || e.referenced { Act::Rotate } else { Act::Evict }
                }
                _ => Act::Stale,
            };
            match act {
                Act::Rotate => {
                    if let Some(e) = self.map.get_mut(&front) { e.referenced = false; }
                    self.order.push_back(front);
                }
                Act::Evict => {
                    if let Some(e) = self.map.remove(&front) {
                        let sz = (e.arc.len() * 2) as u64;
                        self.adm_bytes = self.adm_bytes.saturating_sub(sz);
                        self.bytes = self.bytes.saturating_sub(sz);
                        victims.push(e.arc);
                    }
                }
                Act::Stale => {}
            }
        }
        self.sync();
        victims
    }

    fn evict_unreferenced(&mut self, want: u64) -> Vec<std::sync::Arc<MatBuf>> {
        let mut victims: Vec<std::sync::Arc<MatBuf>> = Vec::new();
        if self.cap == 0 || want == 0 { return victims; }
        let mut freed = 0u64;
        while freed < want {
            let Some(front) = self.probation.pop_front() else { break };
            let Some(e) = self.map.get(&front) else { continue };
            if e.admitted { continue; }
            if let Some(e) = self.map.remove(&front) {
                let sz = (e.arc.len() * 2) as u64;
                self.prob_bytes = self.prob_bytes.saturating_sub(sz);
                self.bytes = self.bytes.saturating_sub(sz);
                freed += sz;
                victims.push(e.arc);
                self.ghost_push(front);
            }
        }
        let mut steps = 0usize;
        while freed < want && steps < 8192 {
            steps += 1;
            let Some(front) = self.order.pop_front() else { break };
            enum Act { Rotate, Evict, Stale }
            let act = match self.map.get(&front) {
                Some(e) if e.admitted => {
                    if e.generation != 0 && e.generation == self.cur_gen || e.referenced { Act::Rotate } else { Act::Evict }
                }
                _ => Act::Stale,
            };
            match act {
                Act::Rotate => {
                    if let Some(e) = self.map.get_mut(&front) { e.referenced = false; }
                    self.order.push_back(front);
                }
                Act::Evict => {
                    if let Some(e) = self.map.remove(&front) {
                        let sz = (e.arc.len() * 2) as u64;
                        self.adm_bytes = self.adm_bytes.saturating_sub(sz);
                        self.bytes = self.bytes.saturating_sub(sz);
                        freed += sz;
                        victims.push(e.arc);
                    }
                }
                Act::Stale => {}
            }
        }
        self.sync();
        victims
    }

    /// Anticipatory-pressure eviction (last resort within the cache): after a
    /// generation roll demotes current pins to gen-0 admitted, evict oldest
    /// admitted entries from the CLOCK front regardless of the referenced bit,
    /// then probation. The unreferenced-only passes above cannot free a
    /// decode-hot referenced set, so under pagefile pressure the OS would page
    /// these dirty anon bytes out instead — a zero-write cache drop plus a
    /// later identical-bytes re-read is strictly cheaper. Victims are dropped
    /// by the caller outside the lock; `Arc` clones held by TL/in-flight/ring
    /// keep the bytes alive and valid (residency-only, EXACTNESS §2).
    fn evict_forced(&mut self, want: u64) -> (Vec<std::sync::Arc<MatBuf>>, u64) {
        let mut victims: Vec<std::sync::Arc<MatBuf>> = Vec::new();
        if self.cap == 0 || want == 0 { return (victims, 0); }
        self.roll_generation();
        let mut freed = 0u64;
        while freed < want {
            let Some(front) = self.probation.pop_front() else { break };
            let Some(e) = self.map.get(&front) else { continue };
            if e.admitted { continue; }
            if let Some(e) = self.map.remove(&front) {
                let sz = (e.arc.len() * 2) as u64;
                self.prob_bytes = self.prob_bytes.saturating_sub(sz);
                self.bytes = self.bytes.saturating_sub(sz);
                freed += sz;
                victims.push(e.arc);
                self.ghost_push(front);
            }
        }
        let mut steps = 0usize;
        while freed < want && steps < 8192 {
            steps += 1;
            let Some(front) = self.order.pop_front() else { break };
            let evictable = matches!(self.map.get(&front), Some(e) if e.admitted && e.generation == 0);
            if evictable && let Some(e) = self.map.remove(&front) {
                let sz = (e.arc.len() * 2) as u64;
                self.adm_bytes = self.adm_bytes.saturating_sub(sz);
                self.bytes = self.bytes.saturating_sub(sz);
                freed += sz;
                victims.push(e.arc);
            }
        }
        self.sync();
        (victims, freed)
    }

    fn evict_to_fit(&mut self, nbytes: u64, victims: &mut Vec<std::sync::Arc<MatBuf>>) {
        let mut steps = 0usize;
        while self.cap > 0 && self.bytes.saturating_add(nbytes) > self.cap && steps < 8192 {
            steps += 1;
            let mut acted = false;
            while let Some(front) = self.probation.front().copied() {
                let prob = matches!(self.map.get(&front), Some(e) if !e.admitted);
                self.probation.pop_front();
                acted = true;
                if prob && let Some(e) = self.map.remove(&front) {
                    let sz = (e.arc.len() * 2) as u64;
                    self.prob_bytes = self.prob_bytes.saturating_sub(sz);
                    self.bytes = self.bytes.saturating_sub(sz);
                    victims.push(e.arc);
                    self.ghost_push(front);
                }
                break;
            }
            if acted {
                continue;
            }
            let Some(front) = self.order.pop_front() else { break };
            enum Act { Rotate, Evict, Stale }
            let act = match self.map.get(&front) {
                Some(e) if e.admitted => {
                    if e.generation != 0 && e.generation == self.cur_gen {
                        Act::Rotate
                    } else if e.referenced {
                        Act::Rotate
                    } else {
                        Act::Evict
                    }
                }
                _ => Act::Stale,
            };
            match act {
                Act::Rotate => {
                    if let Some(e) = self.map.get_mut(&front) {
                        if e.generation == 0 {
                            e.referenced = false;
                        }
                    }
                    self.order.push_back(front);
                    if steps > 4096 {
                        break;
                    }
                }
                Act::Evict => {
                    if let Some(e) = self.map.remove(&front) {
                        let sz = (e.arc.len() * 2) as u64;
                        self.adm_bytes = self.adm_bytes.saturating_sub(sz);
                        self.bytes = self.bytes.saturating_sub(sz);
                        victims.push(e.arc);
                    }
                }
                Act::Stale => {}
            }
        }
        self.sync();
    }

    fn evict_pressure(&mut self, want: u64) -> (Vec<std::sync::Arc<MatBuf>>, u64) {
        let mut victims = self.evict_unreferenced(want);
        let mut freed: u64 = victims.iter().map(|a| (a.len() * 2) as u64).sum();
        if freed < want {
            self.roll_generation();
            let v2 = self.evict_unreferenced(want - freed);
            freed += v2.iter().map(|a| (a.len() * 2) as u64).sum::<u64>();
            victims.extend(v2);
        }
        if freed < want {
            let v3 = self.evict_unreferenced(want - freed);
            freed += v3.iter().map(|a| (a.len() * 2) as u64).sum::<u64>();
            victims.extend(v3);
        }
        if freed < want {
            let (v4, f4) = self.evict_forced(want - freed);
            freed += f4;
            victims.extend(v4);
        }
        (victims, freed)
    }

    /// Insert a freshly loaded matrix. Returns victim `Arc`s for the caller to
    /// drop outside the cache lock. `pin` (wave 3, first-touch loads only):
    /// lands in the current pin generation — never probationary (probation was
    /// the wave-2 re-read factory: first touches evicted before their second
    /// touch) and never evicted until its generation rolls. Unpinned first
    /// touches keep the wave-1/2 path: probation unless ghost re-admission.
    /// A duplicate load racing a resident copy replaces bytes in place and
    /// keeps the existing segment (a resident pin stays pinned).
    fn insert(&mut self, key: (usize, u64), v: std::sync::Arc<MatBuf>, pin: bool) -> Vec<std::sync::Arc<MatBuf>> {
        // Wave 11: a zero-cap cache (mmap-slice shipping path) must not retain
        // dirty anonymous BF16 — callers hold the `Arc` directly; returning it
        // as a victim frees it on drop and keeps MATRIX_CACHE_BYTES at 0.
        if self.cap == 0 { return vec![v]; }
        let nbytes = (v.len() * 2) as u64;
        let mut victims: Vec<std::sync::Arc<MatBuf>> = Vec::new();
        if self.map.contains_key(&key) {
            let (old_arc, was_admitted, was_pinned) = {
                let e = self.map.get_mut(&key).expect("contains checked");
                let pinned = e.generation != 0 && e.generation == self.cur_gen;
                (std::mem::replace(&mut e.arc, v), e.admitted, pinned)
            };
            let old_sz = (old_arc.len() * 2) as u64;
            victims.push(old_arc);
            self.bytes = self.bytes.saturating_sub(old_sz) + nbytes;
            if was_pinned {
                self.pin_bytes = self.pin_bytes.saturating_sub(old_sz) + nbytes;
                if let Some(e) = self.map.get_mut(&key) { e.referenced = true; }
            } else if was_admitted {
                self.adm_bytes = self.adm_bytes.saturating_sub(old_sz) + nbytes;
                if let Some(e) = self.map.get_mut(&key) { e.referenced = true; }
            } else {
                self.prob_bytes = self.prob_bytes.saturating_sub(old_sz) + nbytes;
                self.promote(key);
            }
            self.sync();
            self.evict_admitted_lazy(&mut victims);
            self.sync();
            return victims;
        }
        // Wave-3 pin admission: governor gate (watchdog floor + 512 MiB, read-only
        // query) — a refused pin falls back to CLOCK/probation, never to a sleep.
        // Wave 4 pin pacing: pinning is admitted against the PROJECTED
        // remaining window growth (`pin_admission_ok` books the whole
        // un-materialized cache cap during a prefill epoch), not current
        // avail alone. A refusal serves this matrix from CLOCK/probation
        // unpinned (identical bytes, retention policy only), counted below;
        // no generation roll is triggered by a skipped pin, demand never
        // sleeps here, and pace/singleflight upstream are untouched.
        // Wave 10 (RC4): unified projection booking for ALL matrix-cache inserts
        // in PREFILL/DECODE, not just pins. A refused insert retains no anon
        // (the caller still serves the loaded `Arc` from demand reads).
        if !crate::memory::matrix_insert_headroom_ok(nbytes) {
            return victims;
        }
        let want_pin = pin && self.pin_cap > 0 && crate::memory::pin_admission_ok(nbytes);
        if pin && self.pin_cap > 0 && !want_pin {
            WS_PIN_SKIPPED_HEADROOM.fetch_add(1, Relaxed);
            WS_PIN_SKIPPED_HEADROOM_BYTES.fetch_add(nbytes, Relaxed);
        }
        if want_pin {
            if self.pin_bytes.saturating_add(nbytes) > self.pin_cap {
                // Window exceeds the pin region: roll (demote-only spill, counted)
                // and start a fresh generation. Matrices of the NEW generation
                // are again untouchable; only demoted outsiders compete in CLOCK.
                self.roll_generation();
            }
            self.evict_to_fit(nbytes, &mut victims);
            let generation = self.cur_gen;
            self.map.insert(key, CacheEntry { arc: v, referenced: true, admitted: true, generation });
            self.bytes += nbytes;
            self.pin_bytes += nbytes;
            self.sync();
            return victims;
        }
        let ghost_admit = self.ghost_set.remove(&key) && crate::memory::matrix_cache_admission_ok();
        if ghost_admit {
            TIER_ADMISSION_HITS.fetch_add(1, Relaxed);
        }
        self.evict_to_fit(nbytes, &mut victims);
        if self.cap > 0 && self.bytes.saturating_add(nbytes) > self.cap {
            self.sync();
            return victims;
        }
        self.map.insert(key, CacheEntry { arc: v, referenced: ghost_admit, admitted: ghost_admit, generation: 0 });
        self.bytes += nbytes;
        if ghost_admit {
            self.adm_bytes += nbytes;
            self.order.push_back(key);
        } else {
            self.prob_bytes += nbytes;
            self.probation.push_back(key);
            self.evict_probation(&mut victims);
        }
        self.sync();
        if ghost_admit {
            self.evict_admitted_lazy(&mut victims);
            self.sync();
        }
        victims
    }
}

/// Cache access helpers: victim freeing happens after the lock is released.
fn cache_get(cache: &std::sync::Mutex<MatrixCache>, key: &(usize, u64)) -> Option<std::sync::Arc<MatBuf>> {
    lock(cache).get(key)
}

/// Demand get reporting whether the hit was a current-generation pin.
fn cache_get_ex(cache: &std::sync::Mutex<MatrixCache>, key: &(usize, u64)) -> Option<(std::sync::Arc<MatBuf>, bool)> {
    lock(cache).get_ex(key)
}

fn cache_peek(cache: &std::sync::Mutex<MatrixCache>, key: &(usize, u64)) -> Option<std::sync::Arc<MatBuf>> {
    lock(cache).peek(key)
}

fn cache_contains(cache: &std::sync::Mutex<MatrixCache>, key: &(usize, u64)) -> bool {
    lock(cache).contains(key)
}

fn cache_insert(cache: &std::sync::Mutex<MatrixCache>, key: (usize, u64), v: std::sync::Arc<MatBuf>, pin: bool) {
    let victims = { lock(cache).insert(key, v, pin) };
    drop(victims);
}

/// One ring slot (O-CPUCACHE-002b): a state-machine cell holding one staged tier matrix `Arc`. The consumer's clone
/// outlives the slot state, so an ack never frees bytes under a reader. `key` is the matrix the slot holds; `last_use`
/// is a monotonic clock the stager uses for LRU eviction of READY slots.
struct RingSlot {
    state: AtomicU8,
    key: Mutex<Option<(usize, u64)>>,
    buf: Mutex<Option<Arc<MatBuf>>>,
    last_use: AtomicU64,
}

/// O-CPUCACHE-002b: double-buffer ring allocator + two stager threads, wired into the tier demand path.
///
/// The stagers (`BELOW_NORMAL` threads, 2) drain the single dedup queue, claim a slot (FREE, else the LRU
/// READY slot — the consumer's ack has released it), stage the matrix through the proven singleflight/pace path
/// (pace charged once inside `stage_matrix`), and publish the `Arc` into the slot as READY. The consumer
/// (`stage_matrix` demand path) acquires a READY slot (READY->IN_USE), reads its rows, and acks it back to READY
/// with the matrix retained for reuse (RING_REUSE). With no free slot the stagers stall and count it
/// (backpressure — a demanded matrix is never dropped, O-AISTUDIO-004). Slots are sized by the total ring byte
/// budget (`STRATA_RING_MIB`, default 64 MiB) over the tier's average matrix size — not a fixed count — and
/// claims evict LRU READY slots to stay within that budget; slots are anonymous RAM reused forever (never
/// freed: anon trim would pagefile); the live byte count is charged to the governor floor via `ring_bytes`.
/// `STRATA_RING_ENABLE=0` (or `STRATA_L3_STREAM_MIB=0`/`STRATA_RING_MIB=0`) disables the ring and falls back to
/// the matrix-cache/warm-thread path unchanged (warm queue is fallback-only, see `tier_warm_enqueue`).
struct TierRing {
    slots: Vec<RingSlot>,
    queue: Mutex<(std::collections::VecDeque<(usize, u64)>, std::collections::HashSet<(usize, u64)>)>,
    cv: Condvar,
    clock: AtomicU64,
    /// Total live-byte budget for ring slots (0 = unbounded legacy sizing).
    budget: u64,
}

impl TierRing {
    fn new(n: usize, budget: u64) -> Self {
        let n = n.clamp(2, 64);
        Self {
            slots: (0..n).map(|_| RingSlot {
                state: AtomicU8::new(RING_FREE),
                key: Mutex::new(None),
                buf: Mutex::new(None),
                last_use: AtomicU64::new(0),
            }).collect(),
            queue: Mutex::new((std::collections::VecDeque::new(), std::collections::HashSet::new())),
            cv: Condvar::new(),
            clock: AtomicU64::new(0),
            budget,
        }
    }

    /// Enqueue a matrix for the stager (dedup; bounded queue drops the oldest, hint semantics — the demand path's
    /// singleflight pread is the correctness backstop, so a dropped warm is only lost latency).
    fn enqueue(&self, key: (usize, u64)) {
        let mut q = lock(&self.queue);
        if q.1.insert(key) {
            q.0.push_back(key);
            if q.0.len() > 256 {
                if let Some(old) = q.0.pop_front() { q.1.remove(&old); }
            }
            self.cv.notify_one();
        }
    }

    fn try_free_claim(&self) -> Option<usize> {
        for (i, s) in self.slots.iter().enumerate() {
            if s.state.compare_exchange(RING_FREE, RING_FILLING, AcqRel, Acquire).is_ok() {
                *lock(&s.key) = None;
                if let Some(old) = lock(&s.buf).take() {
                    RING_BYTES.fetch_sub((old.len() * 2) as u64, Relaxed);
                }
                return Some(i);
            }
        }
        None
    }

    fn try_ready_claim(&self) -> Option<usize> {
        let mut best: Option<(usize, u64)> = None;
        for (i, s) in self.slots.iter().enumerate() {
            if s.state.load(Acquire) == RING_READY {
                let lu = s.last_use.load(Acquire);
                if best.is_none_or(|(_bi, bl)| lu < bl) { best = Some((i, lu)); }
            }
        }
        let (i, _) = best?;
        let s = &self.slots[i];
        if s.state.compare_exchange(RING_READY, RING_FILLING, AcqRel, Acquire).is_ok() {
            *lock(&s.key) = None;
            if let Some(old) = lock(&s.buf).take() {
                RING_BYTES.fetch_sub((old.len() * 2) as u64, Relaxed);
            }
            Some(i)
        } else { None }
    }

    /// Evict the LRU READY slot to FREE (dropping its bytes from the live count).
    fn evict_lru_ready(&self) -> bool {
        let mut best: Option<(usize, u64)> = None;
        for (i, s) in self.slots.iter().enumerate() {
            if s.state.load(Acquire) == RING_READY {
                let lu = s.last_use.load(Acquire);
                if best.is_none_or(|(_bi, bl)| lu < bl) { best = Some((i, lu)); }
            }
        }
        let Some((i, _)) = best else { return false };
        let s = &self.slots[i];
        if s.state.compare_exchange(RING_READY, RING_FREE, AcqRel, Acquire).is_ok() {
            *lock(&s.key) = None;
            if let Some(old) = lock(&s.buf).take() {
                RING_BYTES.fetch_sub((old.len() * 2) as u64, Relaxed);
            }
            true
        } else { false }
    }

    /// Claim a slot for a matrix of `est` bytes: first evict LRU READY slots
    /// until live bytes + `est` fit the ring budget (soft cap — a FREE slot is
    /// still used when READY victims are exhausted), then a FREE slot, else the
    /// LRU READY slot. None when every slot is FILLING/IN_USE (backpressure).
    fn claim_slot_for(&self, est: u64) -> Option<usize> {
        let mut steps = 0usize;
        while self.budget > 0
            && RING_BYTES.load(Relaxed).saturating_add(est) > self.budget
            && steps < 64
        {
            steps += 1;
            if !self.evict_lru_ready() { break; }
        }
        self.try_free_claim().or_else(|| self.try_ready_claim())
    }

    /// The stager loop (runs on two dedicated BELOW_NORMAL threads): drain the
    /// single dedup queue, stage each matrix into a slot. Pace is charged once,
    /// inside `stage_matrix` — the stager must not pre-charge here.
    fn stager_run(&self, tier: &PackedTier) {
        loop {
            let key = {
                let mut q = lock(&self.queue);
                loop {
                    if let Some(k) = q.0.pop_front() { q.1.remove(&k); break k; }
                    q = self.cv.wait(q).unwrap_or_else(|e| e.into_inner());
                }
            };
            let Some(&(off, len, _, _, _)) = tier.entries.get(&key) else { continue };
            if len == 0 || len * 2 > (32 << 20) { continue; }
            let bytes = (len * 2) as usize;
            if self.budget > 0 && (bytes as u64) > self.budget { continue; }
            // Zero-write fill gate, stager side: never claim/evict a ring slot
            // for a matrix the governor booking would refuse to retain — the
            // load would dirty anonymous pages for a serve the clean mmap
            // slice already answers identically. Skipped keys are dropped
            // (demand backstops every warm enqueue) and counted with the
            // loader-side gate in `report`.
            if !crate::memory::matrix_insert_headroom_ok(bytes as u64) {
                TIER_FILL_GATED_LOADS.fetch_add(1, Relaxed);
                TIER_FILL_GATED_BYTES.fetch_add(bytes as u64, Relaxed);
                continue;
            }
            // Wave 3: the ring is a first-touch path only. A matrix already
            // cache-resident (demand-loaded or previously staged) needs no slot,
            // no fill and no NTA — wave 2 claimed a slot, hit the cache inside
            // `stage_matrix`, and re-published the same Arc (16,603 fills vs
            // 5,324 loads). Skip counted; demand serves it from TL/cache.
            if tier.matrix_cache.as_ref().is_some_and(|c| cache_contains(c, &key)) {
                WS_RING_REPUBLISH_SKIPS.fetch_add(1, Relaxed);
                continue;
            }
            let Some(i) = self.claim_slot_for(bytes as u64) else {
                // Backpressure: no free slot. Re-queue and stall (counted), never drop the demand.
                RING_STALLS.fetch_add(1, Relaxed);
                self.enqueue(key);
                std::thread::sleep(std::time::Duration::from_micros(200));
                continue;
            };
            let slot = &self.slots[i];
            let already_seen = tier.seen_before(key);
            let published: Option<Arc<MatBuf>> = tier.stage_matrix(key, off, len, bytes, true);
            match published {
                Some(arc) => {
                    let nbytes = (arc.len() * 2) as u64;
                    // Wave 3 NTA policy: retained matrices get NO default NTA
                    // issuance (they are pinned/multi-token working set, not
                    // single-use streams). Only the bisect opt-in
                    // (`STRATA_NTA=1`) hints, and only on first-touch fills.
                    if nta_enabled() && !already_seen {
                        let before = NTA_PREFETCHES.load(Relaxed);
                        nta_prefetch_matrix(&arc);
                        WS_NTA_FIRST_TOUCH.fetch_add(NTA_PREFETCHES.load(Relaxed).saturating_sub(before), Relaxed);
                    } else {
                        WS_NTA_SKIPPED_RETAINED.fetch_add(1, Relaxed);
                    }
                    *lock(&slot.key) = Some(key);
                    *lock(&slot.buf) = Some(arc);
                    slot.last_use.store(self.clock.fetch_add(1, Relaxed), Relaxed);
                    slot.state.store(RING_READY, Release);
                    RING_FILLS.fetch_add(1, Relaxed);
                    RING_BYTES.fetch_add(nbytes, Relaxed);
                }
                None => { slot.state.store(RING_FREE, Release); }
            }
        }
    }

    /// Consumer acquire (the `stage_matrix` demand fast path): a READY slot holding `key` moves READY->IN_USE, hands
    /// back the `Arc`, and the consumer's ack returns it to READY with the matrix retained (reuse). None when the ring
    /// holds no READY copy (the caller falls through to the matrix cache / singleflight pread).
    fn acquire(&self, key: (usize, u64)) -> Option<Arc<MatBuf>> {
        for s in self.slots.iter() {
            if s.state.load(Acquire) != RING_READY { continue; }
            if !lock(&s.key).as_ref().is_some_and(|k| *k == key) { continue; }
            if s.state.compare_exchange(RING_READY, RING_IN_USE, AcqRel, Acquire).is_ok() {
                let arc: Option<Arc<MatBuf>> = lock(&s.buf).as_ref().cloned();
                // Consumer ack: hand the slot back (matrix retained for the next token's reuse).
                s.last_use.store(self.clock.fetch_add(1, Relaxed), Relaxed);
                s.state.store(RING_READY, Release);
                RING_ACKS.fetch_add(1, Relaxed);
                if let Some(a) = arc {
                    RING_REUSE.fetch_add(1, Relaxed);
                    return Some(a);
                }
                // Slot was recycled between READY and the clone: fall through.
            }
        }
        None
    }
}

struct EntData {
    bytes: &'static [u8],
    table: crate::klsb::ent::HuffTable,
}

fn fnv(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Whether a tier file of `len` bytes is arena-admissible at `avail` available RAM:
/// at most 12 GiB, at most a third of available RAM, with 8 GiB to spare (Pass 63),
/// AND within the reconciled headroom after the realistic fill+prefill surge
/// reserve (`fill_retained_estimate`, ~8 GiB) plus the half-headroom cushion.
/// The fraction bound is the permanent anti-spill guarantee: anonymous arena pages
/// are dirty and pageable, so when they (plus the file-cache working set of a
/// 120 GiB mmap universe) squeeze available RAM, the OS trims them to the pagefile
/// and every tier read re-faults them — the saturation/spill loop the 8 GiB
/// headroom alone did not prevent on a 32 GiB box (arena 9.5 GiB admitted at
/// 21 GiB available left 11.8 GiB and spilled). Wave 10 had replaced this hard
/// bound with the under-reserved reconciled headroom and re-admitted the 9.5 GiB
/// arena at ~20 GiB free; both bounds now apply. Same avail/3 shape as `pin_cap`.
fn arena_admissible_for(len: u64, avail: Option<u64>) -> bool {
    if len > (12u64 << 30) { return false; }
    if avail.is_some_and(|a| len > a / 3 || len + (8u64 << 30) > a) { return false; }
    if crate::memory::util_caps_enabled()
        && let Some(headroom) = crate::memory::reconciled_headroom_for(crate::memory::AnonCommit::TierArena)
    {
        return len <= headroom;
    }
    true
}

/// Whether a tier file of `len` bytes would be admitted to the RAM arena at open
/// (`STRATA_PACKED_TIER_RAM=0` opts out, `=1` is an explicit arena override for
/// high-RAM machines; otherwise the tightened bounds apply).
fn arena_admissible(len: u64) -> bool {
    match std::env::var("STRATA_PACKED_TIER_RAM").ok().as_deref().map(str::trim) {
        Some("0") => false,
        Some("1") => true,
        _ => arena_admissible_for(len, crate::memory::available_ram()),
    }
}

/// Largest-first candidate index whose file length is arena-admissible, if any.
fn pick_admissible(cands: &[(PathBuf, u64)], admissible: impl Fn(u64) -> bool) -> Option<usize> {
    cands.iter().position(|(_, len)| admissible(*len))
}

/// Load the tier for this model before any thread spawns (generate only). `STRATA_PACKED_TIER=0` disables,
/// a path overrides, and the default derives `<klsb>.packedtier` next to the sidecar. A missing file, a bad
/// header, or a routing-profile mismatch leaves the tier off: every miss then stays on the v4 bypass.
///
/// Default selection auto-picks the largest tier whose RAM-arena admission passes (Pass 63): the full
/// 38.5 GiB tier can never be arena-admitted (12 GiB cap), so on RAM-tight boxes it always fell back to
/// mmap fault churn while the 9.5 GiB `.packedtier.small` runs resident. Candidates in order: entropy
/// tier (DEFAULT ON, wave 8; `STRATA_ENTROPY_TIER=0` is the kill-switch), full tier, small tier. With
/// `STRATA_PACKED_TIER_RAM=0` (explicit arena opt-out) the same order applies over mmap opens, now with
/// the small-tier fallback the ram-off branch previously lacked. An explicit `STRATA_PACKED_TIER=<path>` wins.
pub(crate) fn init(m: &Model) {
    let mode = std::env::var("STRATA_PACKED_TIER").unwrap_or_default();
    let Some(ks) = m.w.g.klsb() else {
        let _ = TIER.set(None);
        return;
    };
    if mode == "0" {
        let _ = TIER.set(None);
        return;
    }
    let derived = |suffix: &str| {
        let mut p = ks.file_path().as_os_str().to_owned();
        p.push(suffix);
        PathBuf::from(p)
    };
    let ram_off = std::env::var_os("STRATA_PACKED_TIER_RAM").is_some_and(|v| v == "0");
    let opened = if mode.is_empty() || mode == "1" {
        let ent_on = std::env::var_os("STRATA_ENTROPY_TIER").is_none_or(|v| v != "0");
        if ram_off {
            if ent_on {
                PackedTier::open(&derived(".packedtier2"), m)
                    .or_else(|| PackedTier::open(&derived(".packedtier"), m))
                    // Wave 8: the ram-off branch previously never fell back to the small tier, so a
                    // missing/corrupt PKT2+full pair silently disabled the tier entirely.
                    .or_else(|| PackedTier::open(&derived(".packedtier.small"), m))
            } else {
                PackedTier::open(&derived(".packedtier"), m)
                    .or_else(|| PackedTier::open(&derived(".packedtier.small"), m))
            }
        } else {
            let mut cands: Vec<PathBuf> = Vec::new();
            if ent_on {
                cands.push(derived(".packedtier2"));
            }
            cands.push(derived(".packedtier"));
            cands.push(derived(".packedtier.small"));
            let cands: Vec<(PathBuf, u64)> = cands.into_iter()
                .filter_map(|p| std::fs::metadata(&p).ok().map(|md| (p, md.len())))
                .collect();
            match pick_admissible(&cands, arena_admissible) {
                Some(i) => {
                    let (p, len) = &cands[i];
                    eprintln!("packed tier: auto-selected {} ({} MiB, RAM-arena admissible; STRATA_PACKED_TIER overrides)", p.display(), len >> 20);
                    PackedTier::open(p, m)
                }
                None => {
                    // No arena admission (RAM fraction bound): fall back to an mmap tier. Wave 8: the
                    // entropy tier is tried first (its compressed mmap faults strictly fewer bytes per
                    // matrix than the raw small tier) — previously this branch never tried PKT2 at all,
                    // so a RAM-tight box that could not arena-admit PKT2 also never served it mmap'd.
                    // The full 38.5 GiB BF16 tier is still never auto-opened (universe audit
                    // 2026-12-25): it duplicates every expert already in Q4+sidecar and its fault/pread
                    // churn sustains disk reads + WS sawtooth. Explicit
                    // STRATA_PACKED_TIER=<path> still wins above.
                    let ent_mmap = ent_on.then(|| PackedTier::open(&derived(".packedtier2"), m)).flatten();
                    eprintln!("packed tier: no tier is RAM-arena admissible ({} MiB free; anonymous cap avail/3 + 8 GiB headroom) — using the {} mmap (hot subset; full tier never auto-opened)",
                        crate::memory::available_ram().map_or(0, |a| a >> 20),
                        if ent_mmap.is_some() { "entropy" } else { "small" });
                    ent_mmap.or_else(|| PackedTier::open(&derived(".packedtier.small"), m))
                }
            }
        }
    } else {
        PackedTier::open(&PathBuf::from(mode), m)
    };
    let _ = TIER.set(opened);
}

fn tier() -> Option<&'static PackedTier> {
    TIER.get().and_then(|t| *t)
}

/// Whether `init` activated a packed tier (PKT1 raw or PKT2 entropy) for this process.
pub(crate) fn active() -> bool {
    tier().is_some()
}

/// Whether the activated tier is the PKT2 entropy tier (wave-8 activity evidence for the summary:
/// `STRATA_ENTROPY_TIER` default-on is proven active iff this is true on a box with a PKT2 file).
#[allow(dead_code)]
pub fn ent_active() -> bool {
    tier().is_some_and(|t| t.ent.is_some())
}

/// Anonymous RAM committed by the tier's RAM arena (0 when the tier is mmap-backed or off).
pub(crate) fn arena_bytes() -> u64 {
    tier().map_or(0, |t| t.arena_len)
}

/// Tier file size when active (0 when off): part of the mapped footprint the
/// bounded-memory mode weighs against available RAM (Pass 63). The stored file
/// length (Pass 65): `bits.len()` counted u16 elements (half the PKT1 file) and
/// was empty for PKT2, undercounting every bounded-mode classification.
pub(crate) fn tier_bytes() -> u64 {
    tier().map_or(0, |t| t.file_len)
}

/// Allocation size for a large-page arena of `len` bytes (large pages are whole units).
fn large_alloc_size(len: usize, page: usize) -> usize {
    len.next_multiple_of(page.max(1))
}

/// Tier RAM-arena backing store: process-lifetime `len` zeroed bytes, never freed (same contract as the leaked
/// `Vec` this replaces). On Windows this first tries `MEM_LARGE_PAGES` allocation — 2 MiB pages instead of
/// 4 KiB over a ~9.5 GiB arena cut TLB reach 512x for the random row reads (`packed_dot` measured 11.3 vs
/// ~21 Gelem/s resident probe, Pass 25/19) — and falls back to the heap allocation when the
/// `SeLockMemoryPrivilege` privilege or the allocation itself is unavailable. Any failure is silent fallback.
fn alloc_arena(len: usize) -> Option<&'static mut [u8]> {
    #[cfg(windows)]
    if let Some(s) = alloc_large_pages(len) {
        return Some(s);
    }
    Some(Box::leak(alloc_heap_arena(len)?.into_boxed_slice()))
}

fn alloc_heap_arena(len: usize) -> Option<Vec<u8>> {
    let mut buf: Vec<u8> = Vec::new();
    buf.try_reserve_exact(len).ok()?;
    buf.resize(len, 0);
    Some(buf)
}

/// Best-effort `VirtualLock` of the heap tier arena (Windows): locked pages cannot be paged
/// out, so under fault pressure the OS trims standby/other pages instead of spilling arena
/// pages to the pagefile (the Pass 42 spill; large-page allocations are already non-pageable
/// and skip this). Locks in 64 MiB chunks because the process locking quota may refuse the
/// whole range at once; returns bytes locked before the first refusal.
#[cfg(windows)]
fn virtual_lock_arena(bytes: &[u8]) -> usize {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn VirtualLock(addr: *mut core::ffi::c_void, size: usize) -> i32;
        fn GetCurrentProcess() -> isize;
        fn GetProcessWorkingSetSize(h: isize, min: *mut usize, max: *mut usize) -> i32;
        fn SetProcessWorkingSetSizeEx(h: isize, min: usize, max: usize, flags: u32) -> i32;
        fn GetLastError() -> u32;
    }
    // Best-effort: raise the working-set maximum to the arena size (+2 GiB slack) keeping the
    // current minimum, so the lock quota admits the arena. Probes (Pass 44) showed agent-token
    // refusals (err 87/203, max stays ~1.3 MiB); where refused, locking proceeds within the
    // existing quota and simply stops at the first refused chunk (logged by the caller).
    unsafe {
        let h = GetCurrentProcess();
        let (mut cur_min, mut cur_max) = (0usize, 0usize);
        let have_cur = GetProcessWorkingSetSize(h, &mut cur_min, &mut cur_max) != 0;
        let target = bytes.len().saturating_add(2 << 30);
        let min = if have_cur && cur_min != usize::MAX { cur_min.min(target) } else { 0 };
        // flags=0 (soft max raise) first; HARDWS_MAX_ENABLE=4 retry enforces the
        // raised max on the fault path — safe here because target >= arena + 2 GiB
        // exceeds the locked floor. (flags=1 would be HARDWS_MIN_ENABLE: wrong.)
        if SetProcessWorkingSetSizeEx(h, min, target, 0) != 0 || SetProcessWorkingSetSizeEx(h, min, target, 4) != 0 {
            eprintln!("packed tier: working-set max raised to {} MiB for arena lock", target >> 20);
        } else {
            eprintln!("packed tier: working-set max raise refused (err {}); locking within current quota", GetLastError());
        }
    }
    const CHUNK: usize = 64 << 20;
    let mut locked = 0usize;
    while locked < bytes.len() {
        let n = CHUNK.min(bytes.len() - locked);
        let ok = unsafe { VirtualLock(bytes.as_ptr().add(locked) as *mut _, n) };
        if ok == 0 {
            break;
        }
        locked += n;
    }
    locked
}

#[cfg(not(windows))]
fn virtual_lock_arena(_bytes: &[u8]) -> usize {
    0
}

#[cfg(windows)]
fn alloc_large_pages(len: usize) -> Option<&'static mut [u8]> {
    #[repr(C)]
    struct LuidAndAttributes {
        luid: u64,
        attributes: u32,
    }
    #[repr(C)]
    struct TokenPrivileges {
        privilege_count: u32,
        privileges: [LuidAndAttributes; 1],
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> isize;
        fn GetLargePageMinimum() -> usize;
        fn VirtualAlloc(addr: *mut core::ffi::c_void, size: usize, alloc_type: u32, protect: u32) -> *mut core::ffi::c_void;
        fn GetLastError() -> u32;
        fn SetLastError(code: u32);
    }
    #[link(name = "advapi32")]
    unsafe extern "system" {
        fn OpenProcessToken(process: isize, access: u32, token: *mut isize) -> i32;
        fn LookupPrivilegeValueW(system: *const u16, name: *const u16, luid: *mut u64) -> i32;
        fn AdjustTokenPrivileges(token: isize, disable: i32, new_state: *const TokenPrivileges, len: u32,
                                 prev: *mut TokenPrivileges, ret_len: *mut u32) -> i32;
        fn CloseHandle(handle: isize) -> i32;
    }
    const TOKEN_QUERY: u32 = 0x0008;
    const TOKEN_ADJUST_PRIVILEGES: u32 = 0x0020;
    const SE_PRIVILEGE_ENABLED: u32 = 0x0000_0002;
    const ERROR_NOT_ALL_ASSIGNED: u32 = 1300;
    const MEM_COMMIT: u32 = 0x1000;
    const MEM_RESERVE: u32 = 0x2000;
    const MEM_LARGE_PAGES: u32 = 0x2000_0000;
    const PAGE_READWRITE: u32 = 0x04;
    unsafe {
        let page = GetLargePageMinimum();
        if page == 0 {
            eprintln!("packed tier: large-page minimum unavailable (err {}); using heap arena", GetLastError());
            return None;
        }
        let mut token: isize = 0;
        if OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &mut token) == 0 {
            eprintln!("packed tier: OpenProcessToken failed (err {}); using heap arena", GetLastError());
            return None;
        }
        // Null-terminated: LookupPrivilegeValueW reads a C string; without the terminator it scans
        // into trailing heap bytes and fails with ERROR_NO_SUCH_PRIVILEGE (1313) whenever they are
        // nonzero — the silent large-page failure behind Passes 33/42 heap fallbacks.
        let name: Vec<u16> = "SeLockMemoryPrivilege".encode_utf16().chain([0]).collect();
        let mut luid: u64 = 0;
        // SetLastError(0) first: a stale ERROR_NOT_ALL_ASSIGNED from an earlier failed API call in
        // this (long-lived) process otherwise false-fails the check after a successful adjust (Pass 42).
        SetLastError(0);
        let ok = LookupPrivilegeValueW(core::ptr::null(), name.as_ptr(), &mut luid) != 0
            && AdjustTokenPrivileges(token, 0, &TokenPrivileges {
                privilege_count: 1,
                privileges: [LuidAndAttributes { luid, attributes: SE_PRIVILEGE_ENABLED }],
            }, core::mem::size_of::<TokenPrivileges>() as u32, core::ptr::null_mut(), core::ptr::null_mut()) != 0
            && GetLastError() != ERROR_NOT_ALL_ASSIGNED;
        let priv_err = GetLastError();
        let _ = CloseHandle(token);
        if !ok {
            eprintln!("packed tier: SeLockMemoryPrivilege not enabled (err {priv_err}); using heap arena");
            return None;
        }
        let size = large_alloc_size(len, page);
        let ptr = VirtualAlloc(core::ptr::null_mut(), size, MEM_COMMIT | MEM_RESERVE | MEM_LARGE_PAGES, PAGE_READWRITE);
        if ptr.is_null() {
            eprintln!("packed tier: large-page allocation of {} MiB failed (err {}); using heap arena", size >> 20, GetLastError());
            return None;
        }
        // SAFETY: freshly committed zeroed pages, `size >= len` bytes, leaked for the process lifetime
        // (never freed, matching the Vec arena contract). The returned slice covers exactly `len` bytes;
        // the tail padding of the last large page simply stays part of the same allocation.
        let slice = unsafe { std::slice::from_raw_parts_mut(ptr.cast::<u8>(), len) };
        ARENA_LARGE.store(true, std::sync::atomic::Ordering::Relaxed);
        eprintln!("packed tier: RAM arena uses {} MiB large pages", page >> 20);
        Some(slice)
    }
}

/// Wave-8 prewarm activity counters (see the prewarm block in `PackedTier::open`): bytes streamed into
/// the OS cache at open, and opens whose prewarm was skipped by the admission gate.
static PREWARM_BYTES: AtomicU64 = AtomicU64::new(0);
static PREWARM_SKIPPED: AtomicU64 = AtomicU64::new(0);

/// (prewarm bytes streamed, prewarm admits skipped) for the summary; central wires.
#[allow(dead_code)]
pub fn prewarm_stats() -> (u64, u64) {
    (PREWARM_BYTES.load(Relaxed), PREWARM_SKIPPED.load(Relaxed))
}

impl PackedTier {
    fn open(path: &Path, m: &Model) -> Option<&'static PackedTier> {
        let Ok(mut file) = std::fs::File::open(path) else { return None };
        let len = file.metadata().ok()?.len();
        if len < (HEADER_FIXED + REC_STRIDE) as u64 {
            eprintln!("packed tier: {} is too small ({} B), ignoring", path.display(), len);
            return None;
        }
        // RAM arena (default on for tiers <= 12 GiB; `STRATA_PACKED_TIER_RAM=0` opts out): copy the tier
        // into anonymous RAM once at startup so generation reads resident pages instead of faulting random
        // 4 KiB mmap pages all run (disk-spike/thrash fix, Pass 23). Falls back to mmap on alloc/read failure.
        // Anonymous arena pages must never be the reason the box pages to disk: admission also requires
        // the arena plus 8 GiB headroom (see `arena_admissible`, shared with tier auto-selection).
        let ram_wanted = arena_admissible(len);
        #[cfg(windows)]
        if ram_wanted {
            // The arena fill reads the whole tier exactly once, sequentially: FILE_FLAG_SEQUENTIAL_SCAN
            // (0x08000000) streams it through larger reads and evicts behind, instead of the one-touch
            // ~9.5 GiB displacing standby pages the GPU pool upload faults next (Pass 39).
            use std::os::windows::fs::OpenOptionsExt;
            if let Ok(f) = std::fs::OpenOptions::new().read(true).custom_flags(0x0800_0000).open(path) {
                file = f;
            }
        }
        let load_mmap = |file: &std::fs::File| -> Option<(&'static [u8], Option<&'static Mmap>)> {
            match unsafe { Mmap::map(file) } {
                Ok(map) => {
                    let leaked: &'static Mmap = Box::leak(Box::new(map));
                    Some((&leaked[..], Some(leaked)))
                }
                Err(e) => {
                    eprintln!("packed tier: mapping {} failed ({e}), ignoring", path.display());
                    None
                }
            }
        };
        let (b, map_holder): (&'static [u8], Option<&'static Mmap>) = if ram_wanted {
            use std::io::Read;
            let arena: Option<&'static [u8]> = {
                #[cfg(windows)]
                {
                    if let Some(buf) = alloc_large_pages(len as usize) {
                        match file.read_exact(buf) {
                            Ok(()) => {
                                if ARENA_LARGE.load(std::sync::atomic::Ordering::Relaxed) {
                                    eprintln!("packed tier: {} MiB non-pageable large-page RAM arena", buf.len() >> 20);
                                }
                                Some(&*buf)
                            }
                            Err(_) => None,
                        }
                    } else {
                        alloc_heap_arena(len as usize).and_then(|mut v| {
                            let locked = virtual_lock_arena(&v);
                            if locked < v.len() {
                                eprintln!("packed tier: VirtualLock locked only {} MiB of {} MiB heap arena; using clean read-only mmap (no dirty pageable anon)", locked >> 20, v.len() >> 20);
                                return None;
                            }
                            match file.read_exact(&mut v) {
                                Ok(()) => Some(&*Box::leak(v.into_boxed_slice())),
                                Err(_) => None,
                            }
                        })
                    }
                }
                #[cfg(not(windows))]
                {
                    alloc_heap_arena(len as usize).and_then(|mut v| match file.read_exact(&mut v) {
                        Ok(()) => Some(Box::leak(v.into_boxed_slice())),
                        Err(_) => None,
                    })
                }
            };
            match arena {
                Some(bytes) => (bytes, None),
                None => {
                    // Fallback maps the tier for random access: reopen without the sequential hint.
                    #[cfg(windows)]
                    if let Ok(f) = std::fs::File::open(path) {
                        file = f;
                    }
                    load_mmap(&file)?
                }
            }
        } else {
            load_mmap(&file)?
        };
        let ram = map_holder.is_none();
        let ent = b[0..4] == *MAGIC2;
        if (!ent && b[0..4] != *MAGIC)
            || u32::from_le_bytes(b[4..8].try_into().unwrap()) != if ent { VERSION2 } else { VERSION } {
            eprintln!("packed tier: {} has a bad header, ignoring", path.display());
            return None;
        }
        crate::memory::set_anon_commit(crate::memory::AnonCommit::TierArena, if ram { len } else { 0 });
        let rec_base = if ent { ENT_FIXED } else { HEADER_FIXED };
        let stored_hash = u64::from_le_bytes(b[16..24].try_into().unwrap());
        let n_entries = u64::from_le_bytes(b[32..40].try_into().unwrap()) as usize;
        let header_bytes = u32::from_le_bytes(b[8..12].try_into().unwrap()) as u64;
        if n_entries == 0
            || header_bytes < (rec_base + n_entries * REC_STRIDE) as u64
            || header_bytes % ALIGN != 0
            || (header_bytes as usize) > b.len()
        {
            eprintln!("packed tier: {} has a bad index, ignoring", path.display());
            return None;
        }
        // The tier was ranked from a specific routing profile: a different profile puts a different
        // expert set on the GPU, so coverage is suboptimal — but every entry's bytes are exact for
        // its (entry_index, elem_base) key regardless of placement. Wave 2 fix: serve anyway with
        // a loud warning (a routine profile save used to disable the whole tier, forcing slow
        // bypass serving at ~1/3 speed); rebuild with `build-packed-tier` to re-rank.
        let count = m.cfg.n_layer.checked_mul(m.cfg.n_expert).unwrap_or(0) * 4;
        let profile_hash = std::fs::read(profile_path(m)).map(|p| fnv(&p[..p.len().min(count)])).unwrap_or(0);
        if stored_hash != profile_hash {
            eprintln!("packed tier: {} was built for a different routing profile — serving anyway (placement mismatch is perf-only; rebuild tier to re-rank)", path.display());
        }
        let table = if ent {
            let mut lengths = [0u8; crate::klsb::ent::NSYM];
            lengths.copy_from_slice(&b[HEADER_FIXED..HEADER_FIXED + crate::klsb::ent::NSYM]);
            let t = crate::klsb::ent::HuffTable::from_lengths(lengths);
            if t.kraft12() > 1 << crate::klsb::ent::MAX_LEN || t.lengths().iter().all(|&l| l == 0) {
                eprintln!("packed tier: {} has an invalid entropy table, ignoring", path.display());
                return None;
            }
            Some(t)
        } else {
            None
        };
        let total_elems = len / 2;
        let mut entries = HashMap::with_capacity(n_entries);
        for i in 0..n_entries {
            let at = rec_base + i * REC_STRIDE;
            let r = &b[at..at + REC_STRIDE];
            let entry_index = u32::from_le_bytes(r[0..4].try_into().unwrap()) as usize;
            let elem_base = u64::from_le_bytes(r[8..16].try_into().unwrap());
            let rows = u64::from_le_bytes(r[16..24].try_into().unwrap());
            let cols = u64::from_le_bytes(r[24..32].try_into().unwrap());
            let off = u64::from_le_bytes(r[32..40].try_into().unwrap());
            let len_elems = u64::from_le_bytes(r[40..48].try_into().unwrap());
            let seg_len = u32::from_le_bytes(r[56..60].try_into().unwrap()) as u64;
            let flags = u32::from_le_bytes(r[60..64].try_into().unwrap());
            let bad = if ent {
                flags & 1 == 0 || seg_len == 0 || off.checked_add(seg_len).is_none_or(|e| e > len)
            } else {
                off.checked_add(len_elems).is_none_or(|e| e > total_elems)
            };
            if rows == 0 || cols == 0 || rows * cols != len_elems || bad {
                eprintln!("packed tier: {} entry {i} is out of range, ignoring", path.display());
                return None;
            }
            entries.insert((entry_index, elem_base), (off, len_elems, rows, cols, if ent { seg_len } else { len_elems * 2 }));
        }
        // Sequential prewarm at open (load time, before token 0), DEFAULT ON (wave 8;
        // `STRATA_PACKED_TIER_PREWARM=0` is the kill-switch). Mmap-backed tiers only (a RAM-arena tier was
        // already copied whole above). Two fixes over the opt-in form: (1) the file is STREAMED through a
        // separate handle in 1 MiB reads instead of touching every mmap page — faulting the mapping pulled
        // the tier into the process working set, where the governor then trimmed it (and the sidecar pages
        // behind it) on quota; streamed reads land in the OS cache as clean standby pages the quota never
        // counts. (2) Admission gate: only files the arena policy would admit (<=12 GiB, <=avail/3,
        // +8 GiB headroom) are prewarmed, so an explicit 38 GiB full-tier mmap cannot add a multi-minute
        // load-time read on a RAM-tight box (counted in PREWARM_SKIPPED).
        if let Some(map) = map_holder {
            if std::env::var_os("STRATA_PACKED_TIER_PREWARM").is_none_or(|v| v != "0") {
                if arena_admissible_for(map.len() as u64, crate::memory::available_ram()) {
                    use std::io::Read;
                    let mut prewarmed = 0u64;
                    if let Ok(mut f) = std::fs::File::open(path) {
                        let mut buf = vec![0u8; 1 << 20];
                        loop {
                            match f.read(&mut buf) {
                                Ok(0) | Err(_) => break,
                                Ok(n) => {
                                    prewarmed += n as u64;
                                    std::hint::black_box(buf[0]);
                                }
                            }
                        }
                    }
                    PREWARM_BYTES.fetch_add(prewarmed, Relaxed);
                    eprintln!("packed tier: pre-warmed {} MiB sequentially at open (OS cache, streamed)", prewarmed >> 20);
                } else {
                    PREWARM_SKIPPED.fetch_add(1, Relaxed);
                }
            }
        }
        let (bits, ent_data): (&'static [u16], Option<EntData>) = if ent {
            (&[], Some(EntData { bytes: b, table: table.unwrap() }))
        } else {
            if (b.as_ptr() as usize) % 2 != 0 {
                eprintln!("packed tier: RAM arena misaligned, ignoring");
                return None;
            }
            // SAFETY: b is a leaked allocation/mapping living for the process lifetime, so the u16 view
            // outlives it; the alignment check above covers the arena-Vec case.
            (unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u16, b.len() / 2) }, None)
        };
        let bytes: u64 = entries.values().map(|e| e.4).sum();
        eprintln!("packed tier: {} mapped matrices, {} MiB from {}{}", entries.len(), bytes >> 20, path.display(), if ram { " (RAM arena)" } else { "" });
        // Bounded-mode pread serving (Pass 63): retain a handle for PKT1 mmap backing
        // when the footprint dwarfs available RAM; rows then stream through thread-local
        // buffers instead of faulting into the process working set.
        let src = if !ram && !ent { file.try_clone().ok() } else { None };
        // Root-cause fix (2026-12-25): mmap-slice serving faults tier pages into the
        // process working set per row; with the governor quota below the touched set
        // (~10 GiB quota vs a 39.5 GiB tier + 31 GiB GGUF + 55 GiB sidecar mapped),
        // trims evict pages that the next tokens refault — measured prefill ~1-2 tok/s
        // and decode at BF16-mmap class (p78 log: trim #1 immediately, tl/cache 0).
        // Bounded serving therefore defaults to pread into the CLOCK matrix cache +
        // staging ring (whole-matrix sequential reads; file pages stay in OS cache
        // outside the WS quota). The Wave-2 "paced-pread 1.67 vs mmap 3.45" parity
        // loss was the loader pace bucket (then 1.5 GiB/s, 256 MiB burst), not pread
        // itself — the pace bucket now runs at NVMe-class rate. STRATA_TIER_PREAD=0
        // restores mmap-slice serving (environments where quota trimming is refused).
        // Wave 11 (central): mmap-slice serving is the shipping default — it keeps
        // tier rows in file-backed clean pages (evictable with zero pagefile write),
        // whereas pread-into-matrix-cache materializes dirty anon that spills to SSD
        // at saturation. `STRATA_TIER_PREAD=1` opts into pread serving for bisection.
        let pread_env = std::env::var("STRATA_TIER_PREAD").unwrap_or_default();
        let bounded_here = crate::memory::bounded_mode(crate::weights::total_mapped_bytes() + len);
        let pread_ok = src.is_some() && bounded_here && pread_env != "0";
        if pread_ok {
            eprintln!("packed tier: bounded mode — serving rows via pread (matrix cache + ring; STRATA_TIER_PREAD=0 forces mmap slices)");
        } else if src.is_some() && bounded_here {
            eprintln!("packed tier: bounded mode — serving rows via mmap slices (file-backed clean pages; STRATA_TIER_PREAD=0 forces mmap slices)");
        }
        // Persistent scratch pool warmup (fill/warmup phase, before the matrix
        // cache cap below is sized): commit the bounded pool once here so
        // decode staging reuses buffers with zero alloc/free per token, and
        // book the bytes to `AnonCommit::Scratch` before `tier_cache_cap`
        // reads the reconciled headroom. Pread-backed tiers only — the only
        // path that stages whole matrices through `MatBuf::alloc`.
        if pread_ok {
            let warmed = warm_scratch_pool(&entries);
            if warmed > 0 {
                eprintln!("packed tier: scratch pool warmed {} MiB at open (bounded reuse, STRATA_SCRATCH_POOL_MIB)", warmed >> 20);
            }
        }
        let matrix_cache = pread_ok.then(|| {
            // Wave 3: cap sized to governor room (`tier_cache_cap`: avail/3 +
            // 8 GiB headroom, 6 GiB ceiling — the same fraction this file already
            // trusts for arena admission) instead of wave-2's avail/8-capped-2GiB,
            // which held ~1,024 of 4,860 matrices and re-streamed the rest every
            // token. 3/4 of the cap is the pin region (current-generation pins
            // never evict); the remainder is the CLOCK/probation set for demoted
            // and unpinned matrices. `STRATA_TIER_CACHE_MIB` overrides;
            // `STRATA_TIER_PIN=0` zeroes the pin region (bisect). The cache is
            // dirty anon RAM charged via `MATRIX_CACHE_BYTES`; admission is
            // additionally gated per-insert by `matrix_cache_admission_ok`.
            // Wave 11 (central): the bounded matrix cache is required to keep
            // working-set re-reads at 0 (a 0-cap cache caused 6408 re-reads /
            // 12.8 GiB). Its cap is bounded by the reconciled headroom and the
            // 8 GiB fill reserve, so at ~20 GiB free it stays ~2.8 GiB — small
            // enough to avoid dirty-anon spill with mmap-slice tier serving.
            // STRATA_TIER_CACHE_MIB overrides; STRATA_TIER_PIN=0 zeroes pins.
            let cap = tier_cache_cap();
            let pin_cap = if pin_enabled() { cap * 3 / 4 } else { 0 };
            // Wave 4: register the full cache cap as the prefill-window
            // materialization projection BEFORE any fill/prefill runs, so
            // the governor's private floor and pin admission book the whole
            // cumulative growth against headroom from the start. Wave 7: the
            // registered value is the unified-budget cap from
            // `tier_cache_cap` (clamped bytes in `WS_PIN_CAP_CLAMPED_BYTES`),
            // so every downstream booking inherits the floor + 1 GiB + MF
            // reservation without re-deriving it.
            crate::weights::register_prefill_projection_pin(cap);
            std::sync::Mutex::new(MatrixCache::new(cap, pin_cap))
        });
        let ring_budget = ring_mib().saturating_mul(1 << 20);
        let ring = (pread_ok && ring_enable()).then(|| {
            let slots = ring_slots_override().unwrap_or_else(|| {
                let avg = if entries.is_empty() {
                    2u64 << 20
                } else {
                    (entries.values().map(|e| e.4).sum::<u64>() / entries.len() as u64).max(64 << 10)
                };
                ((ring_budget / avg) as usize).clamp(2, 64)
            });
            TierRing::new(slots, ring_budget)
        });
        let tier: &'static PackedTier = Box::leak(Box::new(PackedTier {
            entries, bits, ent: ent_data, arena_len: if ram { len } else { 0 }, src, pread_ok, matrix_cache,
            inflight: std::sync::Mutex::new(std::collections::HashMap::new()),
            pace: std::sync::Mutex::new((256.0 * 1024.0 * 1024.0, std::time::Instant::now())),
            seen: std::sync::Mutex::new(SeenSet::new()),
            file_len: len,
            warm: std::sync::Mutex::new((std::collections::VecDeque::new(), std::collections::HashSet::new())),
            warm_cv: std::sync::Condvar::new(),
            ring,
        }));
        // O-CPUCACHE-002b/004: two ring stager threads on BELOW_NORMAL so their `pread`s overlap the expert
        // pool's compute without stealing a P-core from it, draining the one dedup queue. The warm queue/threads
        // are fallback-only when the ring is disabled (see `tier_warm_enqueue`).
        if let Some(ring) = tier.ring.as_ref() {
            for _ in 0..2 {
                let thread_tier = tier;
                let _ = std::thread::Builder::new().name("strata-tier-ring".into()).spawn(move || {
                    set_thread_below_normal();
                    ring.stager_run(thread_tier);
                });
            }
        }
        if pread_ok && tier.ring.is_none() {
            // Warming threads (Pass 64-speed): stage queued matrices ahead of
            // demand while the GPU computes; two threads keep pread latency
            // overlapped at deep-bound thread caps (measured optimum).
            for _ in 0..2 {
                let thread_tier = tier;
                let _ = std::thread::Builder::new().name("strata-tier-warm".into()).spawn(move || loop {
                    let key = {
                        let mut q = lock(&thread_tier.warm);
                        loop {
                            if let Some(k) = q.0.pop_front() { q.1.remove(&k); break k; }
                            q = thread_tier.warm_cv.wait(q).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    // stage_matrix checks residency/singleflight itself (Pass 65):
                    // a matrix demanded meanwhile coalesces instead of duplicating.
                    // Wave 2: same 32 MiB demand cap as row_pread; from_warm skips
                    // the TL get so a TL-resident but cache-evicted matrix is
                    // actually reinserted into the shared cache.
                    if let Some(&(off, len, _, _, _)) = thread_tier.entries.get(&key)
                        && len * 2 <= (32 << 20)
                    {
                        let _ = thread_tier.stage_matrix(key, off, len, (len * 2) as usize, true);
                    }
                });
            }
        }
        Some(tier)
    }

    fn row(&self, key: (usize, u64), r: usize, cols: usize) -> Option<Cow<'static, [u16]>> {
        let &(off, len, rows, _, seg_len) = self.entries.get(&key)?;
        if r >= rows as usize || r * cols + cols > len as usize {
            return None;
        }
        TIER_CALLS.fetch_add(1, Relaxed);
        TIER_ROWS.fetch_add(1, Relaxed);
        if let Some(ent) = &self.ent {
            // PKT2: decode just this row's 256-element blocks (measured slower per token than raw reads;
            // the tier's win is file/page-cache footprint — see todolist Pass 15).
            let seg = ent.bytes.get(off as usize..(off + seg_len) as usize)?;
            let mut v = vec![0u16; cols];
            crate::klsb::ent::decode_range(seg, &ent.table, r * cols, &mut v)?;
            return Some(Cow::Owned(v));
        }
        let at = off as usize + r * cols;
        Some(Cow::Borrowed(&self.bits[at..at + cols]))
    }

    /// Row `r` consumed synchronously by `f` (Pass 63 bounded serving): in bounded
    /// mode with PKT1 mmap backing, the whole matrix is `pread` into the shared
    /// CLOCK cache (Pass 65; thread-local single-entry stage cache in front) and
    /// the row is sliced from there — file pages never enter the process working
    /// set, so decode cannot fill RAM with tier pages and trigger spill/flush
    /// cycles. Any failure (oversized matrix, short read) falls back to the mmap
    /// slice path with identical bytes.
    fn row_with<R>(&self, key: (usize, u64), r: usize, cols: usize, f: impl FnOnce(&[u16]) -> R) -> Option<R> {
        // Tier audit #3/#5: the thread-local stage cache is checked BEFORE the `entries`
        // HashMap and before any atomic counter, so a TL-resident row costs a local 8-entry
        // scan and nothing else (previously every row paid a HashMap lookup + 2 atomics
        // before the TL check). Counters move to the per-chunk resolve path
        // (`tier_resolve` / `stage_lookup`); this legacy per-row entry point no longer
        // bumps `TIER_CALLS`/`TIER_ROWS` on a TL hit (the callers' `add_rows` still counts
        // token dots there). Bounds are validated against the staged matrix length, which
        // is exactly `rows * cols` of the entry.
        if self.pread_ok
            && let Some(arc) = tl_stage_get(self as *const Self as usize, key)
            && r.checked_mul(cols).and_then(|a| a.checked_add(cols)).is_some_and(|e| e <= arc.len())
        {
            let at = r * cols;
            return Some(f(&arc[at..at + cols]));
        }
        let &(off, len, rows, _, seg_len) = self.entries.get(&key)?;
        if r >= rows as usize || r * cols + cols > len as usize {
            return None;
        }
        TIER_CALLS.fetch_add(1, Relaxed);
        TIER_ROWS.fetch_add(1, Relaxed);
        // O-CPUCACHE-002b: the staging ring/matrix cache accelerates every file-backed tier (not just pread mode).
        // A matrix the ring stager pre-warmed is served straight from RAM with no mmap fault and no loader pacing;
        // a miss falls through to pread (if enabled) or the mmap slice. The served row bytes are identical on every
        // path (the ring/cache hold the same matrix bytes the slice/pread would), so this is placement-only and
        // never changes a token (F-LAM-A4-4).
        if self.pread_ok {
            if let Some(arc) = self.stage_lookup(key) {
                let at = r * cols;
                return Some(f(&arc[at..at + cols]));
            }
        }
        if self.pread_ok {
            match self.row_pread(key, off, len, r, cols, f) {
                RowPread::Hit(v) => return Some(v),
                RowPread::Miss(f) => return self.row_fallback(off, seg_len, r, cols, f),
            }
        }
        self.row_fallback(off, seg_len, r, cols, f)
    }

    /// Whether this matrix's staged load has already succeeded this run
    /// (wave-3 first-touch classification without recording a new load).
    fn seen_before(&self, key: (usize, u64)) -> bool {
        lock(&self.seen).contains(&key)
    }

    /// O-CPUCACHE-002b: lookup-only staging fast path (thread-local -> matrix cache
    /// -> ring), no `pread` and no loader pacing. Wave 3 order: the cache (pin
    /// region first by construction) is checked BEFORE the ring, so a resident
    /// matrix is served without a ring acquire/refill and a pinned hit is counted
    /// separately (`WS_PIN_HITS`). The ring remains the pre-warm staging buffer
    /// for matrices the stager filled but demand has not inserted yet; `None`
    /// means the caller falls through to pread (if enabled) or the mmap slice.
    fn stage_lookup(&self, key: (usize, u64)) -> Option<std::sync::Arc<MatBuf>> {
        let tier_id = self as *const Self as usize;
        if let Some(arc) = tl_stage_get(tier_id, key) {
            TIER_TL_HITS.fetch_add(1, Relaxed);
            return Some(arc);
        }
        if let Some(cache) = &self.matrix_cache
            && let Some((arc, pinned_now)) = cache_get_ex(cache, &key)
        {
            if pinned_now {
                WS_PIN_HITS.fetch_add(1, Relaxed);
            } else {
                TIER_CACHE_HITS.fetch_add(1, Relaxed);
            }
            tl_stage_set(tier_id, key, arc.clone());
            return Some(arc);
        }
        if let Some(ring) = &self.ring
            && let Some(arc) = ring.acquire(key)
        {
            tl_stage_set(tier_id, key, arc.clone());
            return Some(arc);
        }
        None
    }

    /// Slice-path row consumption (arena slice, PKT2 decode, or pread fallback):
    /// identical bytes to `row`, with the closure instead of a `Cow`.
    fn row_fallback<R>(&self, off: u64, seg_len: u64, r: usize, cols: usize, f: impl FnOnce(&[u16]) -> R) -> Option<R> {
        if let Some(ent) = &self.ent {
            let seg = ent.bytes.get(off as usize..(off + seg_len) as usize)?;
            return with_ent_row(seg, &ent.table, r * cols, cols, f);
        }
        let at = off as usize + r * cols;
        Some(f(&self.bits[at..at + cols]))
    }

    /// Tier loader pacing: shared token bucket bounding aggregate loader
    /// `pread` rate. Root-cause fix (2026-12-25): the old 1.5 GiB/s / 256 MiB
    /// burst capped cold-matrix streaming far below the UD85's ~3.6 GB/s and
    /// made pread serving lose to mmap-slice faulting (Wave-2 parity 1.67 vs
    /// 3.45 tok/s) — pacing, not pread, was the loss. Default is now NVMe-class
    /// 3072 MiB/s with a 256 MiB burst (`STRATA_LOADER_PACE_MIBPS` /
    /// `STRATA_LOADER_BURST_MIB` override; 0 disables). Cache-hit preads are
    /// RAM-speed copies that do not consume available RAM — the bucket bounds
    /// disk-miss bursts only (charged after TL/shared-cache miss, before the
    /// read; singleflight makes the loader unique per matrix, so charges never
    /// duplicate). Reservation (`pace_reserve`) never sleeps: the demand/token
    /// thread must not sleep on the bucket (the old code slept there, charged
    /// twice for ring-staged loads, and excluded the sleep from load timing).
    /// Background stagers repay their own debt in `stage_matrix`; demand
    /// waiters block on the singleflight instead.
    fn pace_cfg() -> (f64, f64) {
        static PACE_CFG: OnceLock<(f64, f64)> = OnceLock::new();
        *PACE_CFG.get_or_init(|| {
            let mib = |k: &str, d: f64| std::env::var(k).ok().and_then(|v| v.trim().parse::<f64>().ok()).filter(|v| *v >= 0.0).unwrap_or(d);
            let bounded = crate::memory::bounded_mode(crate::weights::total_mapped_bytes() + crate::klsb::packed_tier_bytes());
            let rate = mib("STRATA_LOADER_PACE_MIBPS", if bounded { 24.0 } else { 3072.0 }) * 1024.0 * 1024.0;
            let burst = mib("STRATA_LOADER_BURST_MIB", if bounded { 64.0 } else { 256.0 }) * 1024.0 * 1024.0;
            (if rate > 0.0 { rate } else { f64::INFINITY }, if burst > 0.0 { burst } else { f64::INFINITY })
        })
    }

    /// Reserve `bytes` of pace tokens; returns the debt to repay, never sleeps.
    /// Called before registering `Loading` (see `stage_matrix`): the charge is
    /// taken exactly once per true miss, and a post-registration re-check hit
    /// refunds it via `pace_refund`.
    fn pace_reserve(&self, bytes: usize) -> std::time::Duration {
        let (rate, burst) = Self::pace_cfg();
        if !rate.is_finite() {
            return std::time::Duration::ZERO;
        }
        let mut p = lock(&self.pace);
        let now = std::time::Instant::now();
        let elapsed = now.duration_since(p.1).as_secs_f64();
        p.1 = now;
        p.0 = (p.0 + elapsed * rate).min(burst);
        p.0 -= bytes as f64;
        if p.0 < 0.0 {
            std::time::Duration::from_secs_f64(-p.0 / rate)
        } else {
            std::time::Duration::ZERO
        }
    }

    /// Return a reservation (post-registration re-check hit: no load happened).
    fn pace_refund(&self, bytes: usize) {
        let (rate, burst) = Self::pace_cfg();
        if !rate.is_finite() {
            return;
        }
        let mut p = lock(&self.pace);
        p.0 = (p.0 + bytes as f64).min(burst);
    }

    /// Bounded-mode row source: whole-matrix `pread` into the shared matrix cache.
    /// `off` is an element offset into the whole-file `bits` view, so the matrix
    /// starts at file byte `off * 2`. Matrices over 32 MiB miss to the slice path.
    /// The closure is handed back unconsumed on every miss path.
    fn row_pread<R, F: FnOnce(&[u16]) -> R>(&self, key: (usize, u64), off: u64, len_elems: u64, r: usize, cols: usize, f: F) -> RowPread<R, F> {
        let Some(bytes) = len_elems.checked_mul(2) else { return RowPread::Miss(f) };
        if bytes > (32 << 20) {
            return RowPread::Miss(f);
        }
        match self.stage_matrix(key, off, len_elems, bytes as usize, false) {
            Some(arc) => {
                let at = r * cols;
                RowPread::Hit(f(&arc[at..at + cols]))
            }
            None => {
                TIER_FALLBACKS.fetch_add(1, Relaxed);
                RowPread::Miss(f)
            }
        }
    }

    /// Stage a whole tier matrix into the shared cache: hit returns the resident
    /// `Arc`; miss `pread`s the full span unlocked, inserts, returns. The lock is
    /// held only for lookup/insert, never across compute. None on any read failure
    /// (caller falls back to the mmap slice with identical bytes). Pass 65:
    /// thread-local single-entry cache first (no lock/hash per row), then the
    /// shared CLOCK cache, then singleflight coalescing so concurrent demand for
    /// one cold matrix stages it exactly once; the staging buffer is
    /// uninitialized until the read fills it (no 2 MiB zero-fill per miss).
    /// Singleflight waiters in bounded/pread mode block until the loader
    /// completes (bounded by the <=32 MiB matrix load, not a 500 µs skip that
    /// fired by construction and re-faulted the slice per row); backgrounds
    /// (`from_warm`) likewise coalesce indefinitely. Only the unbounded
    /// mmap-slice path keeps the 500 µs waiter-skip. Slice fallback from a
    /// waiter happens solely on loader failure; oversize matrices are rejected
    /// by `row_pread` before this call (unchanged). `Failed` expires after a
    /// per-token demand window (`FAILED_RETRY_CALLS` `TIER_CALLS`, attempt
    /// counted) admitting one bounded retry — a doomed matrix costs one
    /// attempt per window, not one per row and not never again. Pace tokens
    /// are reserved once per true miss before `Loading` is registered; the
    /// demand loader never sleeps its debt (backgrounds repay their own), and
    /// load timing starts before the reservation so it includes any pace wait.
    /// Warmers pass `from_warm` to skip the TL get (a TL hit would not reinsert
    /// into the shared cache, silently discarding the warming work) and to
    /// peek — never touch — the shared cache.
    fn stage_matrix(&self, key: (usize, u64), off: u64, len_elems: u64, bytes: usize, from_warm: bool) -> Option<std::sync::Arc<MatBuf>> {
        self.stage_matrix_try(key, off, len_elems, bytes, from_warm, 0)
    }

    fn stage_matrix_try(&self, key: (usize, u64), off: u64, len_elems: u64, bytes: usize, from_warm: bool, attempt: u32) -> Option<std::sync::Arc<MatBuf>> {
        debug_assert_eq!(bytes, (len_elems * 2) as usize);
        let tier_id = self as *const Self as usize;
        if !from_warm
            && let Some(arc) = tl_stage_get(tier_id, key)
        {
            TIER_TL_HITS.fetch_add(1, Relaxed);
            return Some(arc);
        }
        // Wave 3 order: TL -> matrix cache (pin region) -> ring -> pread. Resident
        // matrices — above all current-generation pins — are served straight from
        // the cache without a ring acquire; the ring (checked next, demand only)
        // covers stager fills not yet inserted. The stager's own `from_warm`
        // calls skip both fast paths except the cache peek below.
        if let Some(cache) = &self.matrix_cache {
            if from_warm {
                // Background re-validation only peeks — a warm check must not
                // mark never-demanded referenced/promote it.
                if let Some(arc) = cache_peek(cache, &key) {
                    tl_stage_set(tier_id, key, arc.clone());
                    return Some(arc);
                }
            } else if let Some((arc, pinned_now)) = cache_get_ex(cache, &key) {
                if pinned_now {
                    WS_PIN_HITS.fetch_add(1, Relaxed);
                } else {
                    TIER_CACHE_HITS.fetch_add(1, Relaxed);
                }
                tl_stage_set(tier_id, key, arc.clone());
                return Some(arc);
            }
        }
        if !from_warm
            && let Some(ring) = &self.ring
            && let Some(arc) = ring.acquire(key)
        {
            tl_stage_set(tier_id, key, arc.clone());
            return Some(arc);
        }
        let src = self.src.as_ref()?;
        // Zero-write fill gate (armed-canonical 1 MiB/s burst cap): a load the
        // governor booking (`matrix_insert_headroom_ok` — the same gate
        // `MatrixCache::insert` applies to retention) would refuse must not
        // dirty anonymous pages first, on decode demand as well as warm loads.
        // A gated load returns BEFORE singleflight registration (no pace
        // charge, no `Failed` state): `tier_resolve`/`row_pread` serve the
        // identical bytes from the clean read-only mmap slice, so the refused
        // matrix costs zero pagefile writes. The thread-local stage cache and
        // pooled free buffers are shed at the same moment (freed pages are
        // discarded, never written back; see `tl_pressure_clear` and
        // `scratch_pool_shed_to_floor`). The cache-cap peek releases its lock
        // before the booking call.
        if !crate::memory::matrix_insert_headroom_ok(bytes as u64)
        {
            TIER_FILL_GATED_LOADS.fetch_add(1, Relaxed);
            TIER_FILL_GATED_BYTES.fetch_add(bytes as u64, Relaxed);
            tl_pressure_clear();
            scratch_pool_shed_to_floor();
            return None;
        }
        // Load timing starts before the pace reservation/registration so the
        // reported load average includes any pace wait the loader repays.
        let load_t0 = std::time::Instant::now();
        let (inflight, is_loader, attempts, debt) = {
            let mut m = lock(&self.inflight);
            let mut next_attempts = attempt.saturating_add(1);
            loop {
                if let Some(a) = m.get(&key).cloned() {
                    let expired = match &*lock(&a.state) {
                        InflightState::Failed { calls, attempts: prev } if *prev < 3 || failed_expired(*calls) => Some(*prev),
                        _ => None,
                    };
                    if let Some(prev) = expired {
                        m.remove(&key);
                        TIER_FAILED_RETRIES.fetch_add(1, Relaxed);
                        next_attempts = prev.saturating_add(1).max(attempt.saturating_add(1));
                        continue;
                    }
                    break (a, false, 1, std::time::Duration::ZERO);
                }
                // Reserve pace tokens before registering Loading: exactly one
                // charge per true miss, taken atomically with registration so
                // no racing demand can double-charge the same matrix.
                let debt = self.pace_reserve(bytes);
                let a = std::sync::Arc::new(Inflight {
                    state: std::sync::Mutex::new(InflightState::Loading),
                    cv: std::sync::Condvar::new(),
                });
                m.insert(key, a.clone());
                break (a, true, next_attempts, debt);
            }
        };
        if !is_loader {
            // Bounded/pread mode (and background coalescing): block until the
            // loader publishes Ready/Failed — no slice fallback except loader
            // failure. The unbounded mmap-slice path keeps the 500 µs skip.
            let wait_t0 = std::time::Instant::now();
            let mut counted = false;
            let mut st = lock(&inflight.state);
            loop {
                match &*st {
                    InflightState::Ready(arc) => {
                        let arc = arc.clone();
                        drop(st);
                        if counted {
                            TIER_WAITER_US.fetch_add(wait_t0.elapsed().as_micros() as u64, Relaxed);
                        }
                        tl_stage_set(tier_id, key, arc.clone());
                        return Some(arc);
                    }
                    InflightState::Failed { attempts: att, .. } => {
                        if counted {
                            TIER_WAITER_US.fetch_add(wait_t0.elapsed().as_micros() as u64, Relaxed);
                        }
                        if *att < 3 && attempt < 2 {
                            drop(st);
                            {
                                let mut m = lock(&self.inflight);
                                if m.get(&key).is_some_and(|x| std::sync::Arc::ptr_eq(x, &inflight)) {
                                    m.remove(&key);
                                }
                            }
                            return self.stage_matrix_try(key, off, len_elems, bytes, from_warm, attempt.saturating_add(1));
                        }
                        TIER_WAITER_SKIPS.fetch_add(1, Relaxed);
                        return None;
                    }
                    InflightState::Loading => {}
                }
                if !counted {
                    counted = true;
                    TIER_WAITER_WAITS.fetch_add(1, Relaxed);
                }
                if self.pread_ok || from_warm {
                    st = inflight.cv.wait(st).unwrap_or_else(|e| e.into_inner());
                } else {
                    let (guard, timeout) = inflight.cv
                        .wait_timeout(st, std::time::Duration::from_micros(500))
                        .unwrap_or_else(|e| e.into_inner());
                    st = guard;
                    if timeout.timed_out() && matches!(&*st, InflightState::Loading) {
                        TIER_WAITER_US.fetch_add(wait_t0.elapsed().as_micros() as u64, Relaxed);
                        TIER_WAITER_SKIPS.fetch_add(1, Relaxed);
                        return None;
                    }
                }
            }
        }
        let mut guard = LoaderGuard { inflight: inflight.clone(), armed: true, attempts };
        // Re-check after registration: a thread preempted between the cache
        // check and registration must not duplicate the loader's pread. On a
        // hit the pace reservation is refunded (no load happened).
        let recheck = match &self.matrix_cache {
            Some(cache) => if from_warm { cache_peek(cache, &key) } else { cache_get_ex(cache, &key).map(|(a, _)| a) },
            None => None,
        };
        if let Some(arc) = recheck {
            self.pace_refund(bytes);
            *lock(&inflight.state) = InflightState::Ready(arc.clone());
            inflight.cv.notify_all();
            lock(&self.inflight).remove(&key);
            guard.armed = false;
            tl_stage_set(tier_id, key, arc.clone());
            return Some(arc);
        }
        // Background stagers repay their own reserved pace debt here on their
        // own threads; the demand loader never sleeps (its reservation stands
        // in the bucket, and waiters block on the singleflight meanwhile).
        if from_warm && !debt.is_zero() {
            TIER_PACE_US.fetch_add(debt.as_micros() as u64, Relaxed);
            std::thread::sleep(debt);
        }
        TIER_LOADS.fetch_add(1, Relaxed);
        let staged: Option<std::sync::Arc<MatBuf>> = (|| {
            if (MATBUF_LIVE_BYTES.load(Relaxed).saturating_add(bytes as u64) > matbuf_live_limit()
                || self.matrix_cache.as_ref().is_some_and(|c| {
                    let cc = lock(c);
                    cc.cap > 0 && cc.bytes.saturating_add(bytes as u64) > cc.cap
                }))
                && let Some(cache) = &self.matrix_cache
            {
                // Evict-for-room (deadlock fix, preserved): victims are dropped
                // here, outside the cache lock and BEFORE the alloc below.
                // Their buffers now return to the scratch pool instead of the
                // OS allocator, so this alloc reuses a victim buffer with zero
                // commit/free cycling; the eviction semantics (live bytes,
                // fb/skips) are unchanged.
                let victims = lock(cache).evict_for(bytes as u64);
                drop(victims);
            }
            let mut buf = MatBuf::alloc(len_elems as usize)?;
            buf.read_from(src, off * 2, bytes).ok()?;
            Some(std::sync::Arc::new(buf))
        })();
        // Load timing includes the pace reservation (and any background pace
        // sleep above): `load_t0` predates both registration and the load.
        TIER_LOAD_US.fetch_add(load_t0.elapsed().as_micros() as u64, Relaxed);
        match staged {
            Some(arc) => {
                // Wave-3 restream accounting: classify this read first-touch vs
                // re-read BEFORE insert. First touches pin into the current
                // generation (never re-read while the window is active); a
                // re-read here means spill after a roll (counted, bounded by
                // demoted bytes) and inserts unpinned into CLOCK.
                let first_touch = {
                    let load_bytes = (arc.len() * 2) as u64;
                    lock(&self.seen).note_load(key, load_bytes)
                };
                // Cache insert precedes Ready publication: a caller arriving
                // after the in-flight entry is removed still hits the cache.
                // Victim freeing happens outside the cache lock (`cache_insert`).
                if let Some(cache) = &self.matrix_cache {
                    cache_insert(cache, key, arc.clone(), first_touch);
                }
                *lock(&inflight.state) = InflightState::Ready(arc.clone());
                inflight.cv.notify_all();
                lock(&self.inflight).remove(&key);
                guard.armed = false;
                tl_stage_set(tier_id, key, arc.clone());
                Some(arc)
            }
            None => {
                // Failure retained with its attempt count and the current
                // per-token demand snapshot; it expires after the retry
                // window (see registration) instead of sticking forever.
                *lock(&inflight.state) = failed_state(attempts);
                inflight.cv.notify_all();
                guard.armed = false;
                None
            }
        }
    }
}

/// Outcome of a bounded `pread` attempt: the closure's value, or the unconsumed
/// closure for the slice fallback (Pass 63).
enum RowPread<R, F> {
    Hit(R),
    Miss(F),
}

/// The tier's BF16 row `r` for this expert slice, or None when the tier is off or does not hold the expert.
pub(crate) fn tier_row(slice: &KlsbSlice<'_>, r: usize, cols: usize) -> Option<Cow<'static, [u16]>> {
    let t = tier()?;
    t.row((slice.entry.entry_index, slice.elem_base), r, cols)
}

/// Row `r` consumed synchronously by `f` (bounded-mode `pread` serving; see
/// `PackedTier::row_with`). Returns the closure's value, or None when the tier is
/// off or does not hold the expert. Counters are bumped exactly once, as in `row`.
pub(crate) fn tier_row_with<R>(slice: &KlsbSlice<'_>, r: usize, cols: usize, f: impl FnOnce(&[u16]) -> R) -> Option<R> {
    let t = tier()?;
    t.row_with((slice.entry.entry_index, slice.elem_base), r, cols, f)
}

/// A tier matrix resolved once for a whole chunk/task (tier audit #3/#5): the entry
/// metadata, the staging lookup (TL -> ring -> matrix cache -> singleflight pread), and the
/// served-band counters all happen here, once, instead of per row. Rows of the chunk then
/// slice the identical bytes through [`TierHandle::with_row`] with no HashMap, no lock and
/// no atomics. `Staged` is the `(Arc<MatBuf>, off)` handle the audit asks for (`off` is
/// derived per row as `r * cols` into the matrix); `Slice` is the same matrix as a static
/// mmap/arena sub-slice; `Ent` carries the resolved PKT2 segment coordinates (the row is
/// decoded per row, but from the already-resolved segment, with identical bytes).
pub(crate) struct TierHandle {
    tier: &'static PackedTier,
    rows: usize,
    kind: TierKind,
}

enum TierKind {
    Staged(std::sync::Arc<MatBuf>),
    Slice(&'static [u16]),
    Ent { off: u64, seg_len: u64 },
}

impl TierHandle {
    /// Rows in the resolved matrix.
    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    /// Consume row `r` (`cols` wide) synchronously. Returns None (closure unconsumed
    /// semantics are the caller's: bounds were validated at resolve time for the matrix,
    /// and `r`/`cols` are re-checked here against the resolved shape).
    pub(crate) fn with_row<R>(&self, r: usize, cols: usize, f: impl FnOnce(&[u16]) -> R) -> Option<R> {
        if r >= self.rows {
            return None;
        }
        match &self.kind {
            TierKind::Staged(arc) => {
                let at = r.checked_mul(cols)?;
                Some(f(arc.get(at..at.checked_add(cols)?)?))
            }
            TierKind::Slice(bits) => {
                let at = r.checked_mul(cols)?;
                Some(f(bits.get(at..at.checked_add(cols)?)?))
            }
            TierKind::Ent { off, seg_len } => {
                let ent = self.tier.ent.as_ref()?;
                let seg = ent.bytes.get(*off as usize..(*off + *seg_len) as usize)?;
                with_ent_row(seg, &ent.table, r * cols, cols, f)
            }
        }
    }
}

/// Resolve one tier matrix for a chunk of rows (tier audit #3/#5): performs the entry
/// lookup, the TL/ring/cache staging lookup (or the singleflight pread in bounded mode),
/// and the per-resolve counters exactly once. Returns None when the tier is off or does
/// not hold the expert, so the caller falls back to the exact sidecar path with identical
/// rows. `cols` is the row width the caller will slice with; it must match the entry's.
pub(crate) fn tier_resolve(slice: &KlsbSlice<'_>, cols: usize) -> Option<TierHandle> {
    let t = tier()?;
    let key = (slice.entry.entry_index, slice.elem_base);
    let &(off, len, rows, tcols, seg_len) = t.entries.get(&key)?;
    if tcols as usize != cols || len != rows * tcols as u64 {
        return None;
    }
    TIER_RESOLVES.fetch_add(1, Relaxed);
    TIER_CALLS.fetch_add(1, Relaxed);
    note_resolve_window(key, (len * 2) as u64);
    if t.pread_ok && tl_stage_get(t as *const PackedTier as usize, key).is_some() {
        TIER_RESOLVE_TL_HITS.fetch_add(1, Relaxed);
    }
    if t.pread_ok && (len * 2) as usize <= (32 << 20) {
        let bytes = (len * 2) as usize;
        if let Some(arc) = t.stage_matrix(key, off, len, bytes, false) {
            return Some(TierHandle { tier: t, rows: rows as usize, kind: TierKind::Staged(arc) });
        }
        TIER_FALLBACKS.fetch_add(1, Relaxed);
    }
    if t.ent.is_some() {
        return Some(TierHandle { tier: t, rows: rows as usize, kind: TierKind::Ent { off, seg_len } });
    }
    let bits = t.bits.get(off as usize..(off + len) as usize)?;
    Some(TierHandle { tier: t, rows: rows as usize, kind: TierKind::Slice(bits) })
}

/// Enqueue a tier matrix for async staging (Pass 64-speed warming): the warming
/// thread `pread`s it into the shared cache ahead of demand. Pass 65: resident
/// matrices are skipped, in-queue duplicates coalesce via the key set, and the
/// queue is capped at 256 with drop-oldest — the Pass 64 queue (4096 entries,
/// no dedup, stale-head-first) staged up to 8 GiB of dead matrices into a 6 GiB
/// cache, evicting live entries. No-op when pread serving is off.
pub(crate) fn tier_warm_enqueue(entry_index: usize, elem_base: u64) {
    let Some(t) = tier() else { return };
    let key = (entry_index, elem_base);
    if !t.pread_ok && t.ent.is_none() && pvm_enabled() {
        if let Some(&(off, len, _, _, _)) = t.entries.get(&key)
            && let Some(bits) = t.bits.get(off as usize..(off + len) as usize)
        {
            pvm_warm(bits.as_ptr() as usize, bits.len() * 2);
        }
        return;
    }
    // Single dedup queue feeding the ring: whenever the ring exists it is the
    // ONLY consumer of warm enqueues (two stager threads drain it). The warm
    // queue is fallback-only, used solely when the ring is disabled
    // (`ring == None`, e.g. `STRATA_RING_ENABLE=0`) — enqueuing both made the
    // ring and warm threads race duplicate loads of the same matrix.
    // Wave 3: never enqueue a matrix the cache already holds — the stager skips
    // it as a republish anyway; skipping here also avoids the queue churn.
    if t.matrix_cache.as_ref().is_some_and(|c| cache_contains(c, &key)) {
        return;
    }
    if let Some(ring) = t.ring.as_ref() {
        ring.enqueue(key);
        return;
    }
    // Fallback warm thread (Pass 64): pread mode only; residency is a peek —
    // a warm enqueue must not mark a never-demanded matrix referenced/promote it.
    if !t.pread_ok {
        return;
    }
    if t.matrix_cache.as_ref().is_some_and(|c| cache_contains(c, &key)) {
        return;
    }
    let mut w = lock(&t.warm);
    if w.1.contains(&key) {
        return;
    }
    if w.0.len() >= 256
        && let Some(old) = w.0.pop_front()
    {
        w.1.remove(&old);
    }
    w.0.push_back(key);
    w.1.insert(key);
    t.warm_cv.notify_one();
}

/// Whether the tier holds this expert slice (the CPU-worker's prefetch skip and
/// other tier-aware callers; Pass 63).
pub(crate) fn tier_serves(entry_index: usize, elem_base: u64) -> bool {
    tier().is_some_and(|t| t.entries.contains_key(&(entry_index, elem_base)))
}

/// Per-token dot count for [`report`] (one dot per token per served row).
pub(crate) fn add_rows(n: usize) {
    TIER_ROWS.fetch_add(n as u64, Relaxed);
}

/// End-of-run summary (silent when the tier is off or served nothing).
pub(crate) fn report() {
    if let Some(t) = tier() {
        let calls = TIER_CALLS.load(Relaxed);
        let rows = TIER_ROWS.load(Relaxed);
        // Prefetch timeliness (O-CPUCACHE-005): pre-issued (tl + cache) hits over all served rows. A high share means
        // the warming/layer-ahead pipeline answered demand before it faulted; the complement is demand-loaded cold.
        let pre = TIER_TL_HITS.load(Relaxed) + TIER_CACHE_HITS.load(Relaxed) + WS_PIN_HITS.load(Relaxed);
        let served = pre + TIER_LOADS.load(Relaxed);
        let timely = if served > 0 { 100.0 * pre as f64 / served as f64 } else { 0.0 };
        crate::say!("packed tier: {calls} row groups / {rows} token dots served from {} mapped matrices (stage: tl {} / cache {} hits, {} loads avg {} us incl pace, waiter waits {} ({} us, skip {}), admission {}, failed retries {}, pace {} us, fallback {}, prefetch timely {:.1}%, ahead enq {}, chunk resolves {} (tl {})",
            t.entries.len(),
            TIER_TL_HITS.load(Relaxed), TIER_CACHE_HITS.load(Relaxed), TIER_LOADS.load(Relaxed),
            TIER_LOAD_US.load(Relaxed) / TIER_LOADS.load(Relaxed).max(1),
            TIER_WAITER_WAITS.load(Relaxed), TIER_WAITER_US.load(Relaxed), TIER_WAITER_SKIPS.load(Relaxed),
            TIER_ADMISSION_HITS.load(Relaxed), TIER_FAILED_RETRIES.load(Relaxed), TIER_PACE_US.load(Relaxed),
            TIER_FALLBACKS.load(Relaxed),
            timely, TIER_AHEAD_ENQ.load(Relaxed), TIER_RESOLVES.load(Relaxed), TIER_RESOLVE_TL_HITS.load(Relaxed));
        // O-CPUCACHE-002b/003/004 active evidence: ring fills/acks/stalls/reuse + live bytes, NTA single-use bytes,
        // and the coalesced PVM batches/ranges on the dedicated BELOW_NORMAL prefetch thread. Printed whenever the
        // tier ran so the A/B log carries the per-item counters.
        let ring_on = t.ring.is_some();
        crate::say!("cpucache: ring {} ({} slots/{} MiB budget, fills {}, acks {}, stalls {}, reuse {}, {} MiB live), NTA {} MiB ({} prefetches), PVM {} batches / {} ranges",
            if ring_on { "on" } else { "off" },
            t.ring.as_ref().map_or(0, |r| r.slots.len()),
            t.ring.as_ref().map_or(0, |r| r.budget >> 20),
            RING_FILLS.load(Relaxed), RING_ACKS.load(Relaxed), RING_STALLS.load(Relaxed), RING_REUSE.load(Relaxed),
            RING_BYTES.load(Relaxed) >> 20,
            NTA_BYTES.load(Relaxed) >> 20, NTA_PREFETCHES.load(Relaxed),
            PVM_BATCHES.load(Relaxed), PVM_RANGES.load(Relaxed));
        // Scratch-pool proof (anon-commit churn fix): pooled MiB live/freed,
        // one-time warmed bytes, steady-state reuse hits vs cold misses and
        // pool-full frees. Steady state target: misses stop growing, hits
        // track loads, dropped-to-allocator bytes stay 0.
        crate::say!("scratch pool: {} MiB pooled (cap {} MiB), warmed {} MiB at open, reuse hits {}, cold misses {}, freed-over-cap {} MiB, fill-gated loads {} ({} MiB served from clean slices), pressure-shed {} MiB",
            SCRATCH_POOL_BYTES.load(Relaxed) >> 20, scratch_pool_cap() >> 20,
            SCRATCH_WARMED_BYTES.load(Relaxed) >> 20,
            SCRATCH_HITS.load(Relaxed), SCRATCH_MISSES.load(Relaxed),
            SCRATCH_DROPPED_BYTES.load(Relaxed) >> 20,
            TIER_FILL_GATED_LOADS.load(Relaxed), TIER_FILL_GATED_BYTES.load(Relaxed) >> 20,
            SCRATCH_SHED_BYTES.load(Relaxed) >> 20);
        // Wave-3 restream verdict: first-touch vs RE-READ loads, run distinct,
        // active-window (epoch) max distinct, pin spills, and ring/NTA waste
        // eliminated. RE-READS = 0 is the no-residual target for the active
        // window; nonzero values are cross-generation spill only (see
        // `tier_cache_cap` bound) and are bounded by demoted bytes above.
        let (win_mats, win_bytes, win_epochs) = window_stats();
        // Wave-7 unified-budget refusal counters (pin-cap clamp at open +
        // exact-cache growth refusals from `experts::decode_stats`): the
        // counter-proof that discretionary growth was refused at the booking
        // sites instead of arriving at the watchdog. Refusals serve identical
        // bytes via CLOCK/probation/bypass fallbacks (residency only).
        let exact_ds = super::experts::decode_stats();
        crate::say!("packed ws: distinct {} mats / {} MiB, first-touch {} loads ({} MiB), RE-READS {} loads ({} MiB), window max {} mats / {} MiB over {} epochs, pin hits {}, pin rolls {} (demoted {} mats / {} MiB), pin skipped-headroom {} ({} MiB), ring republish skips {}, NTA skipped-retained {}, NTA first-touch {}, pin-cap clamped {} MiB, exact growth refused {} ({} MiB)",
            WS_DISTINCT_RUN.load(Relaxed), WS_DISTINCT_RUN_BYTES.load(Relaxed) >> 20,
            WS_FIRST_TOUCH_LOADS.load(Relaxed), WS_FIRST_TOUCH_BYTES.load(Relaxed) >> 20,
            WS_REREAD_LOADS.load(Relaxed), WS_REREAD_BYTES.load(Relaxed) >> 20,
            win_mats, win_bytes >> 20, win_epochs,
            WS_PIN_HITS.load(Relaxed),
            WS_PIN_ROLLS.load(Relaxed), WS_PIN_DEMOTED_MATS.load(Relaxed), WS_PIN_DEMOTED_BYTES.load(Relaxed) >> 20,
            WS_PIN_SKIPPED_HEADROOM.load(Relaxed), WS_PIN_SKIPPED_HEADROOM_BYTES.load(Relaxed) >> 20,
            WS_RING_REPUBLISH_SKIPS.load(Relaxed), WS_NTA_SKIPPED_RETAINED.load(Relaxed), WS_NTA_FIRST_TOUCH.load(Relaxed),
            WS_PIN_CAP_CLAMPED_BYTES.load(Relaxed) >> 20, exact_ds.growth_refused, exact_ds.growth_refused_bytes >> 20);
    }
}

/// CLI entry for `build-packed-tier`: ranks the frozen profile's experts the way the runtime does (count
/// descending, layer then expert on ties), skips the VRAM-resident top ranks, and writes the next `experts`
/// ranks as BF16 bits, verifying sample rows bitwise against the v4 decode while building.
pub(crate) fn build_cmd(model: &Path, klsb: Option<&Path>, skip: usize, experts: usize, out: Option<PathBuf>, entropy: bool) -> anyhow::Result<()> {
    let mut g = crate::gguf::Gguf::open(model)?;
    let kp: PathBuf = klsb.map(PathBuf::from)
        .or_else(|| std::env::var_os("KALEIDOSCOPE_KLSB").filter(|p| !p.is_empty()).map(PathBuf::from))
        .context("--klsb (or KALEIDOSCOPE_KLSB) is required to build a packed tier")?;
    let k = Klsb::open(&kp).with_context(|| format!("opening {}", kp.display()))?;
    k.validate_against(&g)?;
    g.attach_klsb(&kp)?;
    let m = Model::load(&g)?;
    build(&m, skip, experts, out, entropy)
}

struct Built {
    key: (usize, u64),
    rows: u64,
    cols: u64,
    bits: Vec<u16>,
    sum: u64,
}

fn build(m: &Model, skip: usize, take: usize, out: Option<PathBuf>, entropy: bool) -> anyhow::Result<()> {
    let Some(ks_side) = m.w.g.klsb() else { bail!("the model has no KLSB sidecar attached") };
    let n = m.cfg.n_expert;
    let pbytes = std::fs::read(profile_path(m)).context("no routing profile: run a generation with the sidecar first")?;
    let count = m.cfg.n_layer * n * 4;
    let profile_hash = fnv(&pbytes[..pbytes.len().min(count)]);
    let Some(profile) = RoutingProfile::parse(&pbytes, m.cfg.n_layer, n) else {
        bail!("the routing profile does not match this model's geometry");
    };
    let ranked = profile.ranked();
    if ranked.len() <= skip {
        bail!("no experts to pack: the profile ranks {} experts and --skip is {skip}", ranked.len());
    }
    let picks: Vec<(usize, usize)> = ranked
        .into_iter()
        .skip(skip)
        .take(if take == 0 { usize::MAX } else { take })
        .map(|(il, e, _)| (il, e))
        .collect();
    crate::say!("packed tier: building {} experts (ranks {}..{})", picks.len(), skip, skip + picks.len());
    let build_expert = |il: usize, e: usize| -> anyhow::Result<[Built; 3]> {
        let mut mats = Vec::with_capacity(3);
        for name in MATS {
            let t = m.w.layer(il, name)?.expert(e, n);
            let Some(s) = m.klsb_slice(&t) else { bail!("{} of blk.{il}.{name} has no sidecar slice", e) };
            let len = t.rows * t.cols;
            let cols = t.cols;
            let mut bits = vec![0u16; len];
            bits.par_chunks_mut(CHUNK)
                .enumerate()
                .for_each(|(ci, dst)| ks_side.reconstruct_bf16_bits(s.entry, s.q4, s.elem_base + (ci * CHUNK) as u64, dst));
            // Sample rows must agree with the exact decode bitwise: the tier only pays off if it never
            // changes a bit.
            let x: Vec<f32> = (0..cols).map(|i| ((i as u64).wrapping_mul(0x9e37_79b9) >> 40) as f32 / 1e6 - 500.0).collect();
            let mut y = vec![0f32; t.rows];
            s.exact_matvec(t.rows, cols, &x, &mut y, 1.0);
            for &r in &[0usize, t.rows / 2, t.rows - 1] {
                let p = super::experts::packed_dot(&bits[r * cols..(r + 1) * cols], &x);
                anyhow::ensure!(
                    p.to_bits() == y[r].to_bits(),
                    "packed tier: blk.{il}.{name} expert {e} row {r} diverges from the exact decode"
                );
            }
            mats.push(Built { key: (s.entry.entry_index, s.elem_base), rows: t.rows as u64, cols: cols as u64, sum: fnv(unsafe { std::slice::from_raw_parts(bits.as_ptr() as *const u8, bits.len() * 2) }), bits });
        }
        Ok([mats.remove(0), mats.remove(0), mats.remove(0)])
    };
    // PKT1 streams in batches below (bounded RAM even for full-coverage builds, Pass 61);
    // PKT2 entropy still collects everything first (shared Huffman table over all entries).
    let built: Vec<[Built; 3]> = if entropy {
        picks.par_iter().map(|&(il, e)| build_expert(il, e)).collect::<anyhow::Result<Vec<[Built; 3]>>>()?
    } else {
        Vec::new()
    };
    // Entropy pass (PKT2): one shared Huffman table over every entry's exponent symbols, segments encoded
    // from the same verified bits the raw tier would store.
    let (table, segs): (Option<crate::klsb::ent::HuffTable>, Vec<[Vec<u8>; 3]>) = if entropy {
        let mut freq = [0u64; crate::klsb::ent::NSYM];
        for m3 in &built { for b in m3 { crate::klsb::ent::freq_of(&b.bits, &mut freq); } }
        let table = crate::klsb::ent::HuffTable::build(&freq);
        let segs = built.iter().map(|m3| {
            let e = |b: &Built| crate::klsb::ent::encode_entry(&b.bits, &table);
            [e(&m3[0]), e(&m3[1]), e(&m3[2])]
        }).collect();
        (Some(table), segs)
    } else {
        (None, Vec::new())
    };
    let out_path = out.unwrap_or_else(|| {
        let mut p = ks_side.file_path().as_os_str().to_owned();
        p.push(if entropy { ".packedtier2" } else { ".packedtier" });
        PathBuf::from(p)
    });
    let rec_base = if entropy { ENT_FIXED } else { HEADER_FIXED };
    let header_bytes = ((rec_base + picks.len() * 3 * REC_STRIDE) as u64).div_ceil(ALIGN) * ALIGN;
    let raw_bytes: u64 = if entropy {
        built.iter().flat_map(|m3| m3.iter()).map(|b| b.bits.len() as u64 * 2).sum()
    } else {
        // Per expert: gate+up (n_ff_exp × n_embd each) + down (n_embd × n_ff_exp), ×2 bytes.
        picks.len() as u64 * 3 * m.cfg.n_embd as u64 * m.cfg.n_ff_exp as u64 * 2
    };
    let seg_bytes: u64 = segs.iter().flat_map(|m3| m3.iter()).map(|s| s.len() as u64).sum();
    let total: u64 = header_bytes + if entropy { seg_bytes } else { raw_bytes };
    crate::say!("packed tier: writing {} ({:.2} GiB) to {}", picks.len() * 3, total as f64 / (1 << 30) as f64, out_path.display());
    if entropy {
        let elems = raw_bytes / 2;
        crate::say!("packed tier: entropy coding at {:.2} bits/elem (raw 16.00, {:.1}%% of raw bytes)",
            seg_bytes as f64 * 8.0 / elems.max(1) as f64, 100.0 * seg_bytes as f64 / raw_bytes.max(1) as f64);
    }
    use std::io::{Seek, SeekFrom, Write};
    let mut w = std::io::BufWriter::with_capacity(8 << 20, std::fs::File::create(&out_path)?);
    if entropy {
        let mut head = Vec::with_capacity(header_bytes as usize);
        head.extend_from_slice(MAGIC2);
        head.extend_from_slice(&VERSION2.to_le_bytes());
        head.extend_from_slice(&(header_bytes as u32).to_le_bytes());
        head.extend_from_slice(&0u32.to_le_bytes());
        head.extend_from_slice(&profile_hash.to_le_bytes());
        head.extend_from_slice(&0u64.to_le_bytes());
        head.extend_from_slice(&(built.len() as u64 * 3).to_le_bytes());
        head.extend_from_slice(table.as_ref().unwrap().lengths());
        head.resize(ENT_FIXED, 0);
        let mut off = header_bytes;
        for (bi, m3) in built.iter().enumerate() {
            for (mi, b) in m3.iter().enumerate() {
                head.extend_from_slice(&(b.key.0 as u32).to_le_bytes());
                head.extend_from_slice(&0u32.to_le_bytes());
                head.extend_from_slice(&b.key.1.to_le_bytes());
                head.extend_from_slice(&b.rows.to_le_bytes());
                head.extend_from_slice(&b.cols.to_le_bytes());
                head.extend_from_slice(&off.to_le_bytes());
                head.extend_from_slice(&(b.bits.len() as u64).to_le_bytes());
                head.extend_from_slice(&b.sum.to_le_bytes());
                // Record spare (after sum): [56..60] segment length (PKT2), [60..64] flags (bit 0 = entropy coded).
                head.extend_from_slice(&(segs[bi][mi].len() as u32).to_le_bytes());
                head.extend_from_slice(&1u32.to_le_bytes());
                off += segs[bi][mi].len() as u64;
            }
        }
        head.resize(header_bytes as usize, 0);
        w.write_all(&head)?;
        for (bi, m3) in built.iter().enumerate() {
            for mi in 0..3 {
                let _ = m3[mi].rows;
                w.write_all(&segs[bi][mi])?;
            }
        }
    } else {
        // PKT1 streaming: payload first (batched, bounded RAM), index collected, header last.
        w.seek(SeekFrom::Start(header_bytes))?;
        struct IdxMeta { key: (usize, u64), rows: u64, cols: u64, off_elems: u64, len_elems: u64, sum: u64 }
        let mut index: Vec<IdxMeta> = Vec::with_capacity(picks.len() * 3);
        let mut off_elems = header_bytes / 2;
        for batch in picks.chunks(128) {
            let built_batch: Vec<[Built; 3]> = batch.par_iter().map(|&(il, e)| build_expert(il, e)).collect::<anyhow::Result<Vec<[Built; 3]>>>()?;
            for m3 in built_batch {
                for b in m3 {
                    // SAFETY: x86_64 is little-endian; the file format is little-endian u16 words.
                    w.write_all(unsafe { std::slice::from_raw_parts(b.bits.as_ptr() as *const u8, b.bits.len() * 2) })?;
                    index.push(IdxMeta { key: b.key, rows: b.rows, cols: b.cols, off_elems, len_elems: b.bits.len() as u64, sum: b.sum });
                    off_elems += b.bits.len() as u64;
                }
            }
        }
        let mut head = Vec::with_capacity(header_bytes as usize);
        head.extend_from_slice(MAGIC);
        head.extend_from_slice(&VERSION.to_le_bytes());
        head.extend_from_slice(&(header_bytes as u32).to_le_bytes());
        head.extend_from_slice(&0u32.to_le_bytes());
        head.extend_from_slice(&profile_hash.to_le_bytes());
        head.extend_from_slice(&0u64.to_le_bytes());
        head.extend_from_slice(&(index.len() as u64).to_le_bytes());
        for b in &index {
            head.extend_from_slice(&(b.key.0 as u32).to_le_bytes());
            head.extend_from_slice(&0u32.to_le_bytes());
            head.extend_from_slice(&b.key.1.to_le_bytes());
            head.extend_from_slice(&b.rows.to_le_bytes());
            head.extend_from_slice(&b.cols.to_le_bytes());
            head.extend_from_slice(&b.off_elems.to_le_bytes());
            head.extend_from_slice(&b.len_elems.to_le_bytes());
            head.extend_from_slice(&b.sum.to_le_bytes());
            head.extend_from_slice(&0u32.to_le_bytes());
            head.extend_from_slice(&0u32.to_le_bytes());
        }
        head.resize(header_bytes as usize, 0);
        w.seek(SeekFrom::Start(0))?;
        w.write_all(&head)?;
    }
    w.flush()?;
    let meta = std::fs::metadata(&out_path)?;
    crate::say!("packed tier: wrote {:.2} GiB to {} (verify it with the generation hash gates)", meta.len() as f64 / (1 << 30) as f64, out_path.display());
    Ok(())
}

/// Rebase one expert's idx entries to its rec span [idx[blk_start], idx[blk_end]) and prepend a
/// zero dummy entry when blk_start > 0 (the kernel's prev-block check reads blk_start-1).
/// Returns (idx_copy, base, span_end); None on malformed/out-of-range input. Records are stored
/// in block order (idx monotonic), so the span is contiguous. Reads only the small idx region —
/// the rec span itself copies lazily on first pin use (Pass 38).
fn pin_idx_parts(
    idx_s: &[u8],
    rec_len: usize,
    blk_start: u64,
    blk_end: u64,
    width: u8,
    rec_bytes: u64,
) -> Option<(Vec<u8>, usize, usize)> {
    let w = width as usize;
    if w != 4 && w != 8 {
        return None;
    }
    let read = |b: u64| -> Option<u64> {
        let at = (b as usize).checked_mul(w)?;
        let bytes = idx_s.get(at..at + w)?;
        Some(if w == 4 {
            u32::from_le_bytes(bytes.try_into().ok()?) as u64
        } else {
            u64::from_le_bytes(bytes.try_into().ok()?)
        })
    };
    if blk_end <= blk_start {
        return None;
    }
    let base = read(blk_start)?;
    let span_end = if blk_end * (w as u64) < idx_s.len() as u64 {
        read(blk_end)?
    } else {
        rec_bytes
    };
    if span_end < base || span_end as usize > rec_len {
        return None;
    }
    let mut idx_copy = Vec::with_capacity(((blk_end - blk_start) as usize + 2) * w);
    if blk_start > 0 {
        idx_copy.extend_from_slice(&[0u8; 8][..w]);
    }
    for b in blk_start..blk_end {
        let v = read(b)?;
        if v < base {
            return None;
        }
        idx_copy.extend_from_slice(&(v - base).to_le_bytes()[..w]);
    }
    idx_copy.extend_from_slice(&(span_end - base).to_le_bytes()[..w]);
    Some((idx_copy, base as usize, span_end as usize))
}

/// Copy one expert's idx+rec span for arena pinning (eager; tests). Returns (idx_copy, rec_span).
fn pin_slice_copy(
    idx_s: &[u8],
    rec_s: &[u8],
    blk_start: u64,
    blk_end: u64,
    width: u8,
    rec_bytes: u64,
) -> Option<(Vec<u8>, Vec<u8>)> {
    let (idx_copy, base, span_end) = pin_idx_parts(idx_s, rec_s.len(), blk_start, blk_end, width, rec_bytes)?;
    Some((idx_copy, rec_s[base..span_end].to_vec()))
}

fn pin_cap_max() -> u64 {
    if crate::memory::util_caps_enabled() { 8 << 30 } else { 4 << 30 }
}

/// RAM left untouched by an anonymous pin arena: OS, the mapped-file page-cache working set that
/// serves the sidecar/Q4 tail, and the rest of the desktop. `STRATA_KLSB_PIN_HEADROOM_MB` overrides.
fn pin_headroom_default() -> u64 {
    if crate::memory::util_caps_enabled() { 4 << 30 } else { 10 << 30 }
}

fn pin_headroom() -> u64 {
    std::env::var("STRATA_KLSB_PIN_HEADROOM_MB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map(|mb| mb << 20)
        .unwrap_or_else(pin_headroom_default)
}

/// Pin arena size cap in bytes. File-backed pages are clean and evictable to the cache file, so
/// they consume no anonymous commit and the tier arena is not subtracted; an anonymous copy must
/// leave the tier arena plus `headroom` untouched, or the combined commit pages to `pagefile.sys`.
/// Wave 10: the single reconciled headroom bounds the pin share after evict/matrix commitments
/// (now reserving the realistic fill+prefill surge and a half-headroom cushion).
fn pin_cap(avail: Option<u64>, tier_bytes: u64, headroom: u64, file_backed: bool) -> u64 {
    let avail = avail.unwrap_or(1 << 30);
    let by_ram = (avail / 3).min(pin_cap_max());
    let base = if file_backed {
        by_ram
    } else {
        by_ram.min(avail.saturating_sub(tier_bytes).saturating_sub(headroom))
    };
    match crate::memory::reconciled_headroom_for(crate::memory::AnonCommit::Pin) {
        Some(h) if crate::memory::util_caps_enabled() => base.min(h),
        _ => base,
    }
}

/// Wave-8 KLSB-pin activity counters: experts actually pinned and arena bytes committed by `pin_init`
/// (0 when the pin is off / cap is 0 / no profile). Read via `pin_stats`.
static PIN_EXPERTS: AtomicU64 = AtomicU64::new(0);
static PIN_ARENA_BYTES: AtomicU64 = AtomicU64::new(0);

/// (pinned experts, arena bytes) for the summary; central wires alongside `arena_ram_bytes` at load.
#[allow(dead_code)]
pub fn pin_stats() -> (u64, u64) {
    (PIN_EXPERTS.load(Relaxed), PIN_ARENA_BYTES.load(Relaxed))
}

/// Pin hot v4 idx+rec+Q4 spans so decode reads contiguous resident pages instead of faulting
/// scattered mmap records all generation (Pass 24). Storage is the anonymous RAM arena,
/// always (`file_backed = false` below — the Pass 28 `%TEMP%\strata-pin.dat` writable
/// mapping was removed in dea70ff because its materialized spans flushed to C: all run):
/// the arena is pre-sized, only the small rebased idx regions are written at init, and
/// rec/Q4 spans copy in on first use (Pass 38 — the eager copy faulted ~3.9 GiB of
/// scattered spans at startup and thrashed, Pass 36). Governor-charged (`AnonCommit::Pin`,
/// sized by `pin_cap`'s anonymous branch against the tier arena plus headroom), so its
/// commit is booked before the fill rather than paging out mid-run. Env:
/// `STRATA_KLSB_PIN_RAM=<expert count>` (wave 11: DEFAULT OFF in bounded mode — the anonymous
/// pin arena is dirty anon that spills to the pagefile at saturation; `=750` opts back in for
/// high-RAM machines; `=0` is explicit off), `STRATA_KLSB_PIN_SKIP=<rank offset>`
/// (default 2500 ≈ GPU pool + packed-tier coverage). Partial arena kept.
pub(crate) fn pin_init(m: &Model) {
    let want: usize = std::env::var("STRATA_KLSB_PIN_RAM")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(0);
    if want == 0 {
        return;
    }
    // Bounded memory mode (Pass 63 form, wave-8 fix): the file-backed pin materializes spans into a
    // writable mapping during decode — dirty pages that flush to disk all run, competing with demand
    // reads. The pre-wave-8 form therefore disabled the pin outright in bounded mode, which is the
    // shipping mode — the feature could never activate there. Bounded mode now selects the anonymous
    // arena instead (no writeback ever; `pin_cap`'s anonymous branch budgets it against the tier arena
    // plus the 10 GiB headroom, and stops at 0 when no commit budget exists), so the pin is sized by
    // the existing cap math rather than switched off.
    let bounded = crate::memory::bounded_mode(crate::weights::total_mapped_bytes() + tier_bytes());
    if bounded {
        eprintln!("klsb pin: bounded memory mode — pin uses the anonymous arena (no dirty file-backed spans during decode)");
    }
    let skip: usize = std::env::var("STRATA_KLSB_PIN_SKIP")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(2500);
    let file_backed = false;
    let Some(ks) = m.w.g.klsb() else { return };
    let Ok(pbytes) = std::fs::read(profile_path(m)) else {
        eprintln!("klsb pin: no routing profile, skipping");
        return;
    };
    let Some(profile) = RoutingProfile::parse(&pbytes, m.cfg.n_layer, m.cfg.n_expert) else {
        eprintln!("klsb pin: routing profile does not match model geometry, skipping");
        return;
    };
    let picks: Vec<(usize, usize)> = profile
        .ranked()
        .into_iter()
        .skip(skip)
        .take(want)
        .map(|(il, e, _)| (il, e))
        .collect();
    let cap: u64 = pin_cap(crate::memory::available_ram(), arena_bytes(), pin_headroom(), file_backed);
    crate::memory::set_anon_commit(crate::memory::AnonCommit::Pin, cap);
    if cap == 0 {
        eprintln!("klsb pin: no commit budget for an anonymous arena (tier {} MiB + headroom), skipping", arena_bytes() >> 20);
        return;
    }
    let mut idx_writes: Vec<(u32, Vec<u8>)> = Vec::new();
    let mut index: std::collections::HashMap<usize, Vec<crate::klsb::PinRange>> = std::collections::HashMap::new();
    let mut used: u64 = 0;
    let mut pinned_experts = 0usize;
    'outer: for &(il, e) in &picks {
        let mut ok = true;
        for name in MATS {
            let Ok(layer) = m.w.layer(il, name) else {
                ok = false;
                break;
            };
            let t = layer.expert(e, m.cfg.n_expert);
            let Some(s) = m.klsb_slice(&t) else {
                ok = false;
                break;
            };
            // Pin spans are opaque record/idx bytes + rebased index; the idx layout is
            // identical for v4/v6 and GPU kernels unpack v6 records from pinned spans
            // exactly as from mmap (Pass 60 — lifted from the Pass-49 v4-only gate).
            if s.entry.version != crate::klsb::VERSION_V4 && s.entry.version != crate::klsb::VERSION_V6 {
                ok = false;
                break;
            }
            let (idx_s, rec_s) = ks.entry_slices_strict(s.entry);
            let blk_start = s.elem_base / 256;
            let blk_end = blk_start + (t.rows * t.cols) as u64 / 256;
            let Some((idx_copy, base, span_end)) = pin_idx_parts(
                idx_s,
                rec_s.len(),
                blk_start,
                blk_end,
                s.entry.idx_width,
                s.entry.rec_bytes,
            ) else {
                ok = false;
                break;
            };
            let q4_lo = ((s.elem_base / 32) * 18) as usize;
            let q4_hi = (((s.elem_base + (t.rows * t.cols) as u64) / 32) * 18) as usize;
            let Some(q4_span) = s.q4.get(q4_lo..q4_hi) else {
                ok = false;
                break;
            };
            let rec_len = (span_end - base) as u32;
            let q4_len = q4_span.len() as u32;
            if used + (idx_copy.len() + rec_len as usize + q4_len as usize) as u64 > cap {
                eprintln!(
                    "klsb pin: arena cap reached ({} MiB), stopping at {pinned_experts} experts",
                    used >> 20
                );
                break 'outer;
            }
            let idx_off = used as u32;
            let idx_len = idx_copy.len() as u64;
            idx_writes.push((idx_off, idx_copy));
            used += idx_len;
            let rec_off = used as u32;
            used += rec_len as u64;
            let q4_off = used as u32;
            used += q4_len as u64;
            index
                .entry(s.entry.entry_index)
                .or_default()
                .push(crate::klsb::PinRange {
                    blk_start,
                    blk_end,
                    idx_off,
                    rec_off,
                    rec_len,
                    q4_off,
                    q4_len,
                    idx_width: s.entry.idx_width,
                    // SAFETY: rec_s/q4 slices name process-lifetime mmaps owned by the loaded
                    // Model; spans bounds-validated above. Copied into the arena on first use.
                    rec_src: crate::klsb::SrcPtr(unsafe { rec_s.as_ptr().add(base) }),
                    q4_src: crate::klsb::SrcPtr(unsafe { s.q4.as_ptr().add(q4_lo) }),
                });
        }
        if ok {
            pinned_experts += 1;
        }
    }
    for ranges in index.values_mut() {
        ranges.sort_by_key(|r| r.blk_start);
    }
    if pinned_experts == 0 {
        return;
    }
    // Storage is pre-sized now; only the small rebased idx regions are written at init. Rec/Q4
    // spans copy in lazily on first lookup, so enabling pin faults no scattered sidecar/GGUF
    // spans and writes no multi-GiB file at startup (the Pass 36 thrash abort).
    let mut storage = crate::klsb::PinStorage::Ram(vec![0u8; used as usize]);
    {
        let b = storage.bytes_mut();
        for (off, idx_copy) in &idx_writes {
            b[*off as usize..*off as usize + idx_copy.len()].copy_from_slice(idx_copy);
        }
    }
    let detail = String::new();
    eprintln!(
        "klsb pin: pinned {pinned_experts} experts ({} MiB idx+rec+Q4 {} pin arena{}, ranks {skip}..{}; rec/Q4 materialize on first use)",
        used >> 20,
        if matches!(storage, crate::klsb::PinStorage::File(_)) { "file-backed" } else { "RAM" },
        detail,
        skip + picks.len()
    );
    PIN_EXPERTS.store(pinned_experts as u64, Relaxed);
    PIN_ARENA_BYTES.store(used, Relaxed);
    crate::klsb::set_pin_arena(crate::klsb::PinArena::new(storage, index));
}

pub(crate) struct PfStageArena {
    views: Mutex<HashMap<PathBuf, Arc<Mmap>>>,
    cached_bytes: AtomicU64,
}

static PF_STAGE_ARENA: OnceLock<Option<PfStageArena>> = OnceLock::new();

pub(crate) fn pf_stage_arena() -> Option<&'static PfStageArena> {
    PF_STAGE_ARENA.get_or_init(|| {
        let mb: u64 = match std::env::var("STRATA_PF_STAGE_CACHE_MB") {
            Ok(v) => match v.trim().parse() { Ok(n) => n, Err(_) => return None },
            #[cfg(not(test))]
            Err(_) => 0,
            #[cfg(test)]
            Err(_) => 12288,
        };
        if mb == 0 { return None; }
        Some(PfStageArena { views: Mutex::new(HashMap::new()), cached_bytes: AtomicU64::new(0) })
    }).as_ref()
}

impl PfStageArena {
    pub(crate) fn used(&self) -> u64 { self.cached_bytes.load(Relaxed) }

    pub(crate) fn reset(&self) { self.cached_bytes.store(0, Relaxed); }

    pub(crate) fn note(&self, len: usize) { self.cached_bytes.fetch_add(len as u64, Relaxed); }

    pub(crate) fn view(&self, path: &Path) -> Option<Arc<Mmap>> {
        let mut views = lock(&self.views);
        if let Some(m) = views.get(path) { return Some(m.clone()); }
        let f = std::fs::File::open(path).ok()?;
        let m = Arc::new(unsafe { Mmap::map(&f) }.ok()?);
        views.insert(path.to_path_buf(), m.clone());
        Some(m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arena_admission_bounds_anonymous_share() {
        let gib = 1u64 << 30;
        // 32 GiB box, ~20-21 GiB available: the 9720 MiB small tier exceeds
        // avail/3 and len + 8 GiB headroom even when reconciled headroom is large -> mmap.
        assert!(!arena_admissible_for(9720 << 20, Some(20 * gib)));
        assert!(!arena_admissible_for(9 * gib, Some(21 * gib)));
        // 64 GiB box, ~50 GiB available: small tier admitted, full tier never (12 GiB cap).
        assert!(arena_admissible_for(9 * gib, Some(50 * gib)));
        assert!(!arena_admissible_for(38 * gib, Some(50 * gib)));
        // Headroom binds on small machines even under the fraction.
        assert!(!arena_admissible_for(2 * gib, Some(9 * gib)));
        assert!(arena_admissible_for(2 * gib, Some(12 * gib)));
        // Undetectable RAM admits (legacy policy).
        assert!(arena_admissible_for(9 * gib, None));
    }

    #[test]
    fn tier_pick_selects_largest_admissible() {
        let gib = 1u64 << 30;
        let cands: Vec<(PathBuf, u64)> = vec![
            (PathBuf::from("tier"), 38 * gib),
            (PathBuf::from("tier.small"), 9 * gib),
        ];
        // Full tier inadmissible (over the 12 GiB cap), small admissible: pick small.
        assert_eq!(pick_admissible(&cands, |l| l <= 12 * gib), Some(1));
        // Both admissible: largest first.
        assert_eq!(pick_admissible(&cands, |_| true), Some(0));
        // Neither: no pick (init falls back to the small mmap / legacy default).
        assert_eq!(pick_admissible(&cands, |_| false), None);
        assert_eq!(pick_admissible(&[], |_| true), None);
    }

    #[test]
    fn pin_slice_copy_rebases_and_spans() {
        let mut idx = Vec::new();
        for v in [0u64, 100, 260, 900] {
            idx.extend_from_slice(&v.to_le_bytes());
        }
        let rec: Vec<u8> = (0..900u32).map(|i| (i % 251) as u8).collect();
        let (idx_copy, rec_span) = pin_slice_copy(&idx, &rec, 1, 3, 8, 900).unwrap();
        assert_eq!(rec_span.len(), 800);
        assert_eq!(&rec_span[..4], &rec[100..104]);
        let read = |at: usize| u64::from_le_bytes(idx_copy[at..at + 8].try_into().unwrap());
        assert_eq!(read(0), 0); // dummy prev entry
        assert_eq!(read(8), 0); // blk1 rebased
        assert_eq!(read(16), 160); // blk2 rebased
        assert_eq!(read(24), 800); // end entry
        let (idx0, span0) = pin_slice_copy(&idx, &rec, 0, 2, 8, 900).unwrap();
        assert_eq!(span0.len(), 260);
        assert_eq!(u64::from_le_bytes(idx0[0..8].try_into().unwrap()), 0);
        assert_eq!(u64::from_le_bytes(idx0[8..16].try_into().unwrap()), 100);
        assert_eq!(u64::from_le_bytes(idx0[16..24].try_into().unwrap()), 260);
    }

    #[test]
    fn pin_cap_budgets_anonymous_against_tier_and_headroom() {
        let gib = 1u64 << 30;
        // File-backed: tier/headroom do not consume the cap (evictable clean pages, no anon commit).
        assert_eq!(pin_cap(Some(24 * gib), 10 * gib, 10 * gib, true), 8 * gib);
        assert_eq!(pin_cap(Some(6 * gib), 10 * gib, 10 * gib, true), 2 * gib);
        // Anonymous: avail/3, the 8 GiB ceiling, and avail - tier - headroom all bind.
        assert_eq!(pin_cap(Some(48 * gib), 10 * gib, 10 * gib, false), 8 * gib);
        assert_eq!(pin_cap(Some(24 * gib), 9 * gib, 10 * gib, false), 5 * gib); // min(24/3, 8, 24-9-10=5)
        assert_eq!(pin_cap(Some(20 * gib), 9 * gib, 10 * gib, false), 1 * gib);
        assert_eq!(pin_cap(Some(18 * gib), 9 * gib, 10 * gib, false), 0);
        assert_eq!(pin_cap(None, 0, 0, false), 1 * gib / 3);
        assert_eq!(pin_cap(None, 9 * gib, 10 * gib, false), 0);
    }

    /// Byte-compare pin arena serves against the validated-upload form on the real
    /// sidecar (Pass 51 follow-up: combined generation diverged at token 2 with pin on;
    /// this isolates whether pinned idx/rec/Q4 bytes themselves are correct).
    #[test]
    #[ignore = "needs RS_REAL_GGUF / RS_REAL_KLSB real files (mmap reads only, no generation)"]
    fn pin_lookup_matches_validated_upload_on_real_file() {
        let gguf_path = std::env::var("RS_REAL_GGUF").unwrap_or_else(|_| "../Qwen4-35B-A3B-Q4_0.gguf".to_owned());
        let klsb_path = std::env::var("RS_REAL_KLSB").unwrap_or_else(|_| "../Qwen4-35B-A3B-engram.v4.klsb".to_owned());
        // SAFETY: ignored tests are run explicitly, one at a time.
        unsafe { std::env::set_var("STRATA_KLSB_PIN_RAM", "750"); }
        let mut g = crate::gguf::Gguf::open(std::path::Path::new(&gguf_path)).expect("open gguf");
        g.attach_klsb(std::path::Path::new(&klsb_path)).expect("attach klsb");
        let m = crate::model::Model::load(&g).expect("load model");
        crate::klsb::pin_init(&m);
        let ks = m.w.g.klsb().expect("klsb attached");
        let arena = crate::klsb::pin_arena().expect("pin arena built");
        let mut checked = 0usize;
        'outer: for (entry_index, ranges) in &arena.index {
            let e = &ks.entries[*entry_index];
            let t = g.tensors.get(&e.name).expect("gguf tensor");
            let q4 = g.bytes(t);
            for r in ranges.iter().take(1) {
                let nblocks = r.blk_end - r.blk_start;
                let hit = crate::klsb::pin_lookup(*entry_index, r.blk_start).expect("pin hit");
                let range = ks
                    .validated_block_range_with(e, Some(q4), r.blk_start, nblocks, Some(e.idx_width))
                    .expect("validated range");
                assert_eq!(hit.rec_s, range.rec, "rec bytes {} blk {}", e.name, r.blk_start);
                assert_eq!(&hit.idx_s[..range.idx.len()], &range.idx[..], "idx entries {} blk {}", e.name, r.blk_start);
                let w = e.idx_width as usize;
                let sent = &hit.idx_s[range.idx.len()..range.idx.len() + w];
                let sentinel = if w == 4 {
                    u32::from_le_bytes(sent.try_into().unwrap()) as u64
                } else {
                    u64::from_le_bytes(sent.try_into().unwrap())
                };
                assert_eq!(sentinel, hit.rec_s.len() as u64, "sentinel {} blk {}", e.name, r.blk_start);
                assert_eq!(hit.q4_len, nblocks as usize * 144, "q4 len {} blk {}", e.name, r.blk_start);
                assert_eq!(
                    unsafe { std::slice::from_raw_parts(hit.q4p, hit.q4_len) },
                    &q4[(r.blk_start as usize) * 144..(r.blk_start as usize) * 144 + hit.q4_len],
                    "q4 span {} blk {}",
                    e.name,
                    r.blk_start
                );
                checked += 1;
                if checked >= 3 {
                    break 'outer;
                }
            }
        }
        assert!(checked > 0, "no pinned ranges checked");
        crate::say!("pin byte-compare checked {checked} ranges");
    }

    #[test]
    fn arena_alloc_serves_exact_len_and_rounds_large() {
        assert_eq!(large_alloc_size(1, 2 << 20), 2 << 20);
        assert_eq!(large_alloc_size(2 << 20, 2 << 20), 2 << 20);
        assert_eq!(large_alloc_size((2 << 20) + 1, 2 << 20), 4 << 20);
        assert_eq!(large_alloc_size(0, 2 << 20), 0);
        // Large pages when the privilege is held, heap fallback otherwise; either way exactly `len` writable bytes.
        let buf = alloc_arena(1 << 20).unwrap();
        assert_eq!(buf.len(), 1 << 20);
        buf[0] = 7;
        buf[buf.len() - 1] = 9;
        assert_eq!((buf[0], buf[buf.len() - 1]), (7, 9));
    }

    #[test]
    fn mat_buf_anon_alloc_and_live_bound() {
        let base = MATBUF_LIVE_BYTES.load(Relaxed);
        let n = 1024;
        let a = MatBuf::alloc(n).unwrap();
        let b = MatBuf::alloc(n).unwrap();
        assert_eq!(a.len(), n);
        assert_eq!(b.len(), n);
        assert_eq!(MATBUF_LIVE_BYTES.load(Relaxed), base + 4 * n as u64);
        drop(a);
        drop(b);
        assert_eq!(MATBUF_LIVE_BYTES.load(Relaxed), base);
        let over = (matbuf_live_limit() / 2 + (1 << 20)) as usize;
        assert!(MatBuf::alloc(over).is_none());
        assert_eq!(MATBUF_LIVE_BYTES.load(Relaxed), base);
        let c = MatBuf::alloc(n).unwrap();
        assert_eq!(c.len(), n);
    }
}

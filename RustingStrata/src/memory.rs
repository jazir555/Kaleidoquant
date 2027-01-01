//! Host RAM cap: `total physical RAM - margin`, or an explicit ceiling.
//!
//! The cap bounds memory the process owns outright (baked tensors, LoRA factors, parked conversation states). The
//! mmapped GGUF is page cache the OS can evict, so a model larger than RAM still loads and streams.

/// Total physical RAM in bytes, or `None` if undetectable. On Linux the memory limit of the process's cgroup when it
/// is lower: a container sees the host's MemTotal (issue #132), and its page cache counts toward the limit.
pub fn total_ram() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let m = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
        let kb = m.lines().find_map(|l| l.strip_prefix("MemTotal:")?.trim().strip_suffix("kB")?.trim().parse::<u64>().ok());
        if let Some(k) = kb {
            return Some(cgroup_limit().map_or(k << 10, |c| c.min(k << 10)));
        }
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemStatus {
            len: u32,
            load: u32,
            total: u64,
            avail: u64,
            rest: [u64; 5],
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(m: *mut MemStatus) -> i32;
        }
        let mut m = MemStatus { len: size_of::<MemStatus>() as u32, load: 0, total: 0, avail: 0, rest: [0; 5] };
        if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 && m.total > 0 {
            return Some(m.total);
        }
    }
    None
}

/// RAM that programs can still take (Linux MemAvailable or Windows ullAvailPhys), or `None`.
pub fn available_ram() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let m = std::fs::read_to_string("/proc/meminfo").ok()?;
        return m.lines().find_map(|l| l.strip_prefix("MemAvailable:")?.trim().strip_suffix("kB")?.trim().parse::<u64>().ok()).map(|k| k << 10);
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemStatus {
            len: u32,
            load: u32,
            total: u64,
            avail: u64,
            rest: [u64; 5],
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(m: *mut MemStatus) -> i32;
        }
        let mut m = MemStatus { len: size_of::<MemStatus>() as u32, load: 0, total: 0, avail: 0, rest: [0; 5] };
        if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 && m.avail > 0 {
            return Some(m.avail);
        }
    }
    #[allow(unreachable_code)]
    None
}

/// The memory limit of this process's cgroup: v2 `memory.max` of its own cgroup or one above it (a container sees
/// its own as the root), else v1 `memory.limit_in_bytes`. `None` without a limit.
#[cfg(target_os = "linux")]
fn cgroup_limit() -> Option<u64> {
    let own = std::fs::read_to_string("/proc/self/cgroup").ok()
        .and_then(|c| c.lines().find_map(|l| l.strip_prefix("0::").map(str::to_owned))).unwrap_or_default();
    let mut dir = std::path::PathBuf::from(format!("/sys/fs/cgroup{}", own.trim_end_matches('/')));
    let read = |p: std::path::PathBuf| std::fs::read_to_string(p).ok()?.trim().parse::<u64>().ok();
    let mut lim: Option<u64> = None;
    loop {
        if let Some(v) = read(dir.join("memory.max")) { lim = Some(lim.map_or(v, |l| l.min(v))); }
        if !dir.pop() || !dir.starts_with("/sys/fs/cgroup") { break; }
    }
    lim.or_else(|| read("/sys/fs/cgroup/memory/memory.limit_in_bytes".into()))
}

/// Bound this process's working set to `STRATA_WS_CAP_MB` (MiB) when the env var is set
/// and parses > 0 (Pass 62 disk-thrash bound): on Windows this sets the process maximum
/// working set via `SetProcessWorkingSetSizeEx` (soft cap, no quota flag — the OS trims
/// the process to fit instead of letting mapped-file faults saturate system RAM). On
/// Linux the cgroup limit is the bound (see `ram_cap`); returns whether a cap was applied.
pub fn apply_working_set_cap_from_env() -> bool {
    apply_working_set_cap_with_floor(0)
}

/// Like `apply_working_set_cap_from_env`, but the effective cap is floored at
/// `floor_bytes` (Pass 63): a cap below resident anonymous arena RAM makes the OS
/// trim arena pages to the pagefile, where every random expert read re-faults
/// them — the saturation this cap was meant to prevent. Callers pass the tier/pin
/// arena bytes after those arenas are resident.
pub fn apply_working_set_cap_with_floor(floor_bytes: u64) -> bool {
    let mb: u64 = match std::env::var("STRATA_WS_CAP_MB") {
        Ok(v) => v.trim().parse().unwrap_or(0),
        Err(_) => 0,
    };
    if mb == 0 {
        return false;
    }
    let want = (mb << 20).max(floor_bytes);
    if want != (mb << 20) {
        eprintln!("working-set cap: STRATA_WS_CAP_MB={mb} MiB is below resident arena RAM ({} MiB); raising the cap to the arena floor instead of spilling anonymous pages to disk", floor_bytes >> 20);
    }
    apply_working_set_cap(want)
}

fn apply_working_set_cap(max_bytes: u64) -> bool {
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn GetProcessWorkingSetSize(proc: *mut core::ffi::c_void, min: *mut usize, max: *mut usize) -> i32;
            fn SetProcessWorkingSetSizeEx(proc: *mut core::ffi::c_void, min: usize, max: usize, flags: u32) -> i32;
        }
        unsafe {
            let proc = GetCurrentProcess();
            let (mut cur_min, mut cur_max) = (0usize, 0usize);
            if GetProcessWorkingSetSize(proc, &mut cur_min, &mut cur_max) == 0 {
                cur_min = 0;
            }
            let want = max_bytes as usize;
            if cur_max != 0 && cur_max <= want {
                return false;
            }
            return SetProcessWorkingSetSizeEx(proc, cur_min, want, 0) != 0;
        }
    }
    #[allow(unreachable_code)]
    false
}

/// Bounded-memory mode predicate (Pass 63, permanent): the effective footprint
/// exceeds twice the available RAM, so decode fault traffic must be paced
/// (token-thread cap in `main::bounded_threads`) instead of saturating the disk
/// with concurrent random expert-span reads. Pure over its inputs for testing;
/// `None` availability (undetectable RAM) never engages it. The footprint fed
/// here is the RESIDENT estimate by default (`weights::resident_footprint_bytes`:
/// GGUF + sidecar fitted/rec + tier if open + anon caps — the clean 51 GiB
/// sidecar mmap VA is evictable page cache, not resident RAM, and counting it
/// forced bounded mode at a ~3.5 GiB true resident set); `mapped_bytes` args at
/// call sites still carry the legacy VA expression and are translated by
/// `effective_footprint` (raw VA restored under `STRATA_BOUNDED_FOOTPRINT=va`).
pub fn bounded_mode_for(footprint_bytes: u64, available: Option<u64>) -> bool {
    available.is_some_and(|a| footprint_bytes > a.saturating_mul(2))
}

/// The one footprint bounded mode weighs for a call site's legacy mapped-VA
/// argument: the resident estimate (`weights::footprint_bytes`), or the VA
/// argument itself under `STRATA_BOUNDED_FOOTPRINT=va`.
pub fn effective_footprint(mapped_bytes: u64) -> u64 {
    if crate::weights::bounded_footprint_va() { mapped_bytes } else { crate::weights::footprint_bytes() }
}

/// Keyed latch (wave 2): `runner` snapshots (mapped-VA key, available, effective
/// footprint) once per load via `latch_bounded_mode`; every later site with the
/// same mapped expression then agrees (creation-time ring_only vs per-adapt
/// budget vs prefill gates), instead of re-reading live RAM at dozens of moments
/// and flipping in the borderline band. Keyed by the mapped-VA argument so serve
/// reloads with a different model re-latch; mismatched keys fall back to live
/// values (pre-latch sites: tier open, early pools).
static BOUNDED_LATCH: std::sync::Mutex<Option<(u64, Option<u64>, u64)>> = std::sync::Mutex::new(None);

pub fn latch_bounded_mode(mapped_bytes: u64) {
    if let Ok(mut l) = BOUNDED_LATCH.lock() {
        *l = Some((mapped_bytes, available_ram(), effective_footprint(mapped_bytes)));
    }
}

fn latched(mapped_bytes: u64) -> Option<(u64, Option<u64>)> {
    BOUNDED_LATCH.lock().ok().and_then(|l| l.as_ref().filter(|(k, _, _)| *k == mapped_bytes).map(|(_, a, e)| (*e, *a)))
}

/// Effective (latched or live) footprint for a legacy mapped-VA argument.
pub fn bounded_effective_footprint(mapped_bytes: u64) -> u64 {
    match latched(mapped_bytes) {
        Some((e, _)) => e,
        None => effective_footprint(mapped_bytes),
    }
}

/// `bounded_mode_for` against the latched (or live) effective footprint and RAM.
pub fn bounded_mode(mapped_bytes: u64) -> bool {
    match latched(mapped_bytes) {
        Some((e, a)) => bounded_mode_for(e, a),
        None => bounded_mode_for(effective_footprint(mapped_bytes), available_ram()),
    }
}

/// Concurrent token-thread cap in bounded mode (Pass 63; raised Pass 64/65):
/// 12 when the mapped footprint exceeds 4x available RAM, 16 when it merely
/// exceeds 2x, else unbounded. The cap bounds fault/read concurrency; with
/// `pread` tier serving (no WS faults), byte-budgeted caches, token-bucket
/// read pacing (aggregate rates bounded regardless of thread count) and the
/// RAM watchdog as backstop, this rate is RAM-safe — verified by perf
/// counters (zero page writes at caps 4, 6, 8 and 12 on the warm-cache
/// production path). The production footprint (~5.5x on the 32 GiB dev box)
/// lands in the 12 band.
pub fn bounded_cap_for(mapped_bytes: u64, available: Option<u64>) -> usize {
    match available {
        Some(a) if mapped_bytes > a.saturating_mul(4) => 12,
        Some(a) if mapped_bytes > a.saturating_mul(2) => 16,
        _ => usize::MAX,
    }
}

/// Latched (or live) available-RAM thread cap: `bounded_cap_for(effective, avail)`.
pub fn bounded_cap(mapped_bytes: u64) -> usize {
    match latched(mapped_bytes) {
        Some((e, a)) => bounded_cap_for(e, a),
        None => bounded_cap_for(effective_footprint(mapped_bytes), available_ram()),
    }
}

/// Live governor extras (wave 2): `extra_bytes` was frozen into the governor
/// thread at first spawn, so serve reloads / later budget changes (exact CPU
/// cache, PLE, prompt-cache bump, evict cache) never reached the trim target.
/// `runner` publishes the full component sum every load via
/// `set_ws_governor_extra`; the evict reservation publishes itself.
static GOV_EXTRA: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static GOV_EVICT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Pinned host bytes the zero-copy bus path (`HostShare`, Pass 66 item 5) has registered with the device. The
/// governor adds this to its target each tick (it is published live by `HostShare::new`), so the bus arena never
/// pushes the working set into a pagefile spill. 0 when the bus path is off (the default).
static HOST_SHARE_PINNED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn set_ws_governor_extra(extra: u64) {
    GOV_EXTRA.store(extra, std::sync::atomic::Ordering::Relaxed);
}

pub fn set_ws_governor_evict(bytes: u64) {
    let allowance = EVICT_ALLOWANCE.load(std::sync::atomic::Ordering::Relaxed);
    let capped = if anon_reconcile_enabled() && allowance > 0 {
        bytes.min(allowance)
    } else {
        bytes
    };
    GOV_EVICT.store(capped, std::sync::atomic::Ordering::Relaxed);
    set_anon_commit(AnonCommit::Evict, capped);
}

/// Charge the zero-copy bus path's pinned host arena into the governor's working-set budget (Pass 66 item 5).
pub fn add_host_share_pinned(bytes: u64) {
    HOST_SHARE_PINNED.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
}

pub fn sub_host_share_pinned(bytes: u64) {
    HOST_SHARE_PINNED.fetch_sub(bytes.min(HOST_SHARE_PINNED.load(std::sync::atomic::Ordering::Relaxed)), std::sync::atomic::Ordering::Relaxed);
}

/// The pinned host bytes currently charged to the bus path.
pub fn host_share_pinned() -> u64 {
    HOST_SHARE_PINNED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Working-set trims the governor has applied ( Betelgeuse A2 R3: the oracle prefetch's headroom gate reads this —
/// a trimming working set means page-cache pressure, so speculative warming must stand down). Published for the
/// [ts] report's trim count.
static WS_TRIMS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The number of working-set trims the governor has applied so far.
pub fn ws_trim_count() -> u64 {
    WS_TRIMS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Emergency/escalation soft quota surges the governor fired after soft quota trims stopped shrinking the WS
/// (R2, Pass 66). A nonzero count with the WS still over target means the excess is un-trimmable (locked pages
/// or a re-fault hot set), not a quota mistake. Under `STRATA_GOV_HARD_TRIM=1` these are legacy `EmptyWorkingSet`
/// dumps for bisection.
static HARD_TRIMS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The number of emergency/escalation soft surges (or legacy hard trims) escalated to so far.
pub fn ws_hard_trim_count() -> u64 {
    HARD_TRIMS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Avail-emergency soft surges (saturation-zone branch only — the
/// load-time trim wave 3 eliminates by construction; the escalation path
/// above is a separate mechanism and keeps its own counter).
static EMERGENCY_TRIMS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Avail-emergency soft surges so far (target: 0 once projected fill
/// accounting is registered — see `effective_file_room`).
pub fn ws_emergency_trim_count() -> u64 {
    EMERGENCY_TRIMS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Host bytes LOCKED with the device (`cuMemHostRegister` / `cudaHostAlloc`) that a working-set trim cannot evict,
/// beyond the arena/extra/bus figures already counted (Pass 66 R2 trim-storm audit). Published by the CUDA backend
/// as model-file expert pages and pinned staging are registered/unregistered. The governor folds this into its
/// target so it never futilely trims below the locked floor (each futile trim is a "trim storm" tick that shrinks
/// nothing), and reports it in the trim log so locked-page bloat is distinguishable from re-faulted file pages.
static LOCKED_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// The last tick's working-set excess over target (`ws - target`, 0 when at/below): the trim-effectiveness signal
/// the [ts] report prints. A persistently large value with many trims means the trim cannot reclaim the WS (locked
/// pages or a re-fault hot set), not that the quota is wrong.
static WS_OVER_TARGET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Charge or release locked host bytes against the governor's trim floor (signed; negative releases).
pub fn add_locked_bytes(delta: i64) {
    if delta >= 0 {
        LOCKED_BYTES.fetch_add(delta as u64, std::sync::atomic::Ordering::Relaxed);
    } else {
        LOCKED_BYTES.fetch_sub((-delta) as u64, std::sync::atomic::Ordering::Relaxed);
    }
}

/// The total locked (un-trimmable) host bytes currently charged.
pub fn locked_bytes() -> u64 {
    LOCKED_BYTES.load(std::sync::atomic::Ordering::Relaxed)
}

/// The last governor tick's working-set excess over target (0 when at/below target).
pub fn ws_over_target() -> u64 {
    WS_OVER_TARGET.load(std::sync::atomic::Ordering::Relaxed)
}

/// Working-set bytes the governor's trims have measurably shed (pre/post trim WS
/// deltas; soft trims are credited at the next tick's measurement, emergency/escalation
/// surges on the immediate re-measure). The trim-shed-rate signal for the [ts] report: a
/// near-zero rate with many trims means fault-in is outrunning the quota step.
static WS_SHED_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Total working-set bytes measurably shed by governor trims so far.
pub fn ws_shed_bytes() -> u64 {
    WS_SHED_BYTES.load(std::sync::atomic::Ordering::Relaxed)
}

/// --- Materialization-window accounting (wave 3 fill, generalized wave 4,
/// extended through decode wave 5).
/// One refcounted window kind covers the whole materialization span:
/// the load fill (`note_fill_start`..`note_fill_end`, wave 3) and each
/// prompt prefill (`MaterializeGuard`, opened at prefill entry in
/// `gpu_model::prefill`, so nested cached-prefill segments share one epoch).
/// Wave 5: a prefill epoch with materialization still owed EXTENDS into
/// decode instead of closing (`mat_end`); the decode epoch closes on
/// quiescence of the materialization stock (governor-tick sampling in
/// `maybe_close_decode_window`) and re-opens on fresh growth
/// (`maybe_open_decode_window`), so decode pin/exact admissions are
/// projection-booked for the whole run — post-window emergency trims and
/// the pagefile spike they caused are eliminated by construction.
/// `note_fill_start` (called by `runner` before the packed-tier/GPU fill,
/// projection already registered) snapshots the emergency-trim base, the
/// projected resident total, the live matrix-cache bytes and the pagefile
/// usage; the matching end records actual process WS, the minimum avail
/// sampled during the window, the materialized (retained matrix-cache
/// growth) bytes, and the emergency trims that fired in the epoch. With
/// projection >= actual touch and the governor room sized by
/// `effective_file_room` (clean) plus the projected pin remainder charged
/// to the private floor (see `governor_accounting`), avail stays
/// >= floor+512 MiB through fill AND prefill — above the floor+128 MiB
/// emergency gate — so every window epoch's emergency delta is provably 0
/// (given admission pacing, see `pin_admission_ok`), not merely observed.
static MAT_DEPTH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Open epoch kind (wave 5): load fill, prefill, or decode. The decode epoch
/// is the generalized wave-4 prefill window EXTENDED through decode (see
/// `mat_end`): it stays open while materialization counters (packed matrix
/// cache + exact-cache resident + TL stage bytes) keep growing and closes
/// on quiescence (3 consecutive governor ticks below the growth epsilon),
/// so pin/exact admissions during decode serves are booked against the
/// whole remaining projection instead of the legacy per-insert gate.
pub(crate) const MAT_KIND_FILL: u8 = 1;
pub(crate) const MAT_KIND_PREFILL: u8 = 2;
pub(crate) const MAT_KIND_DECODE: u8 = 3;
static MAT_KIND: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

fn mat_kind() -> u8 {
    MAT_KIND.load(std::sync::atomic::Ordering::Relaxed)
}

/// Live exact-cache (capacity, resident) bytes.
fn exact_cache_live() -> (u64, u64) {
    let s = crate::model::klsb_cache_stats();
    (s.capacity_bytes, s.resident_bytes)
}

/// Decode-window projected growth still owed: pin projection remainder plus
/// exact-cache idle capacity (`weights::prefill_pin_remaining_bytes` +
/// capacity-minus-resident). Resident exact bytes can grow at most to
/// capacity regardless of admission rate, so this is the whole decode
/// materialization the governor must reserve (pure, unit-tested).
fn decode_projected_growth(pin_remaining: u64, exact_idle: u64) -> u64 {
    pin_remaining.saturating_add(exact_idle)
}

fn decode_pending_growth() -> u64 {
    if !crate::weights::fill_projection_enabled() {
        return 0;
    }
    let (cap, res) = exact_cache_live();
    decode_projected_growth(crate::weights::prefill_pin_remaining_bytes(), cap.saturating_sub(res))
}

/// Materialization stock for quiescence sampling: packed matrix-cache live
/// bytes + exact-cache resident + TL stage bytes (all live atomics).
fn mat_growth_sum() -> u64 {
    let (_, res) = exact_cache_live();
    live_matrix_cache_bytes().saturating_add(res).saturating_add(tl_cache_bytes())
}

/// Wave-5 decode-window state: last quiescence sample + quiet-tick streak,
/// the growth sum at the last decode close (re-open baseline), and the
/// decode epoch's own baselines/counters.
static MAT_LAST_GROWTH_SAMPLE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MAT_QUIET_TICKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MAT_CLOSE_GROWTH_SUM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MAT_DECODE_BASE_SUM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MAT_DECODE_EMERGENCY_BASE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MAT_DECODE_EMERGENCY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MAT_DECODE_MATERIALIZED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MAT_DECODE_PROJECTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Decode quiescence: growth below this per governor tick counts as quiet;
/// 3 quiet ticks close the epoch. Re-open needs 64 MiB of fresh growth.
const MAT_QUIET_GROWTH_MAX: u64 = 32 << 20;
const MAT_QUIET_TICKS_CLOSE: u64 = 3;
const MAT_REOPEN_GROWTH_MIN: u64 = 64 << 20;
/// Window start (expiry guard: a failed load/prefill that errors out before
/// its end hook must not leave the tightened admission / quota gates engaged
/// forever — they self-expire after 10 minutes, far beyond any real window).
/// Wave 5 decode epochs refresh this every governor tick
/// (`maybe_close_decode_window`), so the expiry only guards a dead governor;
/// quiescence, not expiry, closes a live decode epoch.
static PROCESS_T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
static FILL_STARTED_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn now_ms() -> u64 {
    PROCESS_T0.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// Whether a materialization window (fill or prefill) is currently active
/// (and unexpired). `fill_active_now` is kept as the wave-3 name for the
/// same predicate.
fn materialize_active_now() -> bool {
    MAT_DEPTH.load(std::sync::atomic::Ordering::Relaxed) > 0
        && now_ms().saturating_sub(FILL_STARTED_MS.load(std::sync::atomic::Ordering::Relaxed)) < 600_000
}

fn fill_active_now() -> bool {
    materialize_active_now()
}
static FILL_EMERGENCY_BASE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FILL_PROJECTED_RESIDENT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FILL_ACTUAL_WS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FILL_AVAIL_AT_END: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FILL_EMERGENCY_TRIMS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Wave 4 epoch counters (cumulative across fill + prefill epochs):
/// emergency trims summed over closed epochs, the last epoch's minimum
/// avail / materialized bytes / pagefile delta, and the epoch baselines.
static MAT_EMERGENCY_SUM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MAT_MIN_AVAIL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
static MAT_CACHE_BASE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MAT_MATERIALIZED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MAT_PAGEFILE_BASE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static MAT_PAGEFILE_DELTA: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Fold one avail sample into the open window epoch's minimum (governor tick
/// and admission queries). No-op outside an epoch.
fn note_window_avail(avail: u64) {
    if MAT_DEPTH.load(std::sync::atomic::Ordering::Relaxed) > 0 {
        MAT_MIN_AVAIL.fetch_min(avail, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Live packed-tier matrix-cache bytes (`MATRIX_CACHE_BYTES` in packed.rs).
fn live_matrix_cache_bytes() -> u64 {
    crate::klsb::packed::MATRIX_CACHE_BYTES.load(std::sync::atomic::Ordering::Relaxed)
}

/// Snapshot of the materialization-window accounting counters (see
/// `note_fill_start` / `MaterializeGuard`). Fill-epoch fields keep their
/// wave-3 names; wave-4 fields accumulate over fill + prefill epochs.
#[derive(Clone, Copy, Default)]
pub struct FillCounters {
    /// Projected resident bytes registered before the last closed epoch
    /// (0 = none taken yet).
    pub projected_resident: u64,
    /// Actual process working set measured at the last epoch end.
    pub actual_ws_at_fill_end: u64,
    /// System available RAM measured at the last epoch end.
    pub avail_at_fill_end: u64,
    /// Emergency soft surges that fired during the last fill epoch (target 0).
    pub emergency_trims_during_fill: u64,
    /// True between window start and its matching end (fill or prefill).
    pub fill_active: bool,
    /// Emergency soft surges summed over all closed window epochs (target 0).
    pub emergency_trims_during_window: u64,
    /// Minimum system avail sampled during the last closed epoch (u64::MAX
    /// before any epoch ran).
    pub min_avail_during_window: u64,
    /// Projected packed-tier cache cap registered for the prefill window.
    pub projected_pin: u64,
    /// Retained matrix-cache growth measured at the last epoch end
    /// (live bytes minus the epoch-start baseline; evictions during the
    /// epoch make this a floor on gross materialization).
    pub materialized_bytes: u64,
    /// Pagefile-usage growth during the last epoch (saturating; the
    /// emergency-trim proof is the counter above, this is its cost signal).
    pub pagefile_delta_during_window: u64,
    /// Wave 5: true while the extended decode epoch is open.
    pub decode_active: bool,
    /// Emergency soft surges fired during the open/last decode epoch (target 0;
    /// live-folded while open, frozen at decode close).
    pub emergency_trims_during_decode: u64,
    /// Materialization-stock growth (matrix + exact resident + TL) since the
    /// decode epoch opened (live while open, frozen at close; target: stops
    /// growing once the window closes on quiescence).
    pub decode_materialized_bytes: u64,
    /// Projected decode growth still owed at read time (pin remainder +
    /// exact idle capacity; 0 under the kill-switch or once materialized).
    pub projected_decode_growth: u64,
}

/// Current materialization-window accounting counters.
pub fn fill_counters() -> FillCounters {
    // Wave 5: fold the OPEN epoch's emergency delta in live (a decode epoch
    // may still be open at summary time; closed-epoch sums alone would
    // under-report it). Depth 0 => nothing open => closed sum is the total.
    let open = MAT_DEPTH.load(std::sync::atomic::Ordering::Relaxed) > 0;
    let live_emergency = if open {
        ws_emergency_trim_count().saturating_sub(FILL_EMERGENCY_BASE.load(std::sync::atomic::Ordering::Relaxed))
    } else {
        0
    };
    let decode_active = open && mat_kind() == MAT_KIND_DECODE && fill_active_now();
    FillCounters {
        projected_resident: FILL_PROJECTED_RESIDENT.load(std::sync::atomic::Ordering::Relaxed),
        actual_ws_at_fill_end: FILL_ACTUAL_WS.load(std::sync::atomic::Ordering::Relaxed),
        avail_at_fill_end: FILL_AVAIL_AT_END.load(std::sync::atomic::Ordering::Relaxed),
        emergency_trims_during_fill: FILL_EMERGENCY_TRIMS.load(std::sync::atomic::Ordering::Relaxed),
        fill_active: fill_active_now(),
        emergency_trims_during_window: MAT_EMERGENCY_SUM.load(std::sync::atomic::Ordering::Relaxed).saturating_add(live_emergency),
        min_avail_during_window: MAT_MIN_AVAIL.load(std::sync::atomic::Ordering::Relaxed),
        projected_pin: crate::weights::prefill_projection_pin_bytes(),
        materialized_bytes: MAT_MATERIALIZED.load(std::sync::atomic::Ordering::Relaxed),
        pagefile_delta_during_window: MAT_PAGEFILE_DELTA.load(std::sync::atomic::Ordering::Relaxed),
        decode_active,
        emergency_trims_during_decode: if decode_active {
            ws_emergency_trim_count().saturating_sub(MAT_DECODE_EMERGENCY_BASE.load(std::sync::atomic::Ordering::Relaxed))
        } else {
            MAT_DECODE_EMERGENCY.load(std::sync::atomic::Ordering::Relaxed)
        },
        decode_materialized_bytes: if decode_active {
            mat_growth_sum().saturating_sub(MAT_DECODE_BASE_SUM.load(std::sync::atomic::Ordering::Relaxed))
        } else {
            MAT_DECODE_MATERIALIZED.load(std::sync::atomic::Ordering::Relaxed)
        },
        projected_decode_growth: decode_pending_growth(),
    }
}

/// This process's working-set bytes (Windows `K32GetProcessMemoryInfo`; 0
/// where unmeasurable — the fill counter then reads 0, never a guess).
pub fn process_ws_bytes() -> u64 {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct ProcessMemoryCounters {
            cb: u32,
            page_fault_count: u32,
            peak_working_set_size: usize,
            working_set_size: usize,
            quota_peak_paged_pool_usage: usize,
            quota_paged_pool_usage: usize,
            quota_peak_non_paged_pool_usage: usize,
            quota_non_paged_pool_usage: usize,
            pagefile_usage: usize,
            peak_pagefile_usage: usize,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn K32GetProcessMemoryInfo(process: *mut core::ffi::c_void, counters: *mut ProcessMemoryCounters, cb: u32) -> i32;
        }
        let mut c = ProcessMemoryCounters {
            cb: size_of::<ProcessMemoryCounters>() as u32,
            page_fault_count: 0,
            peak_working_set_size: 0,
            working_set_size: 0,
            quota_peak_paged_pool_usage: 0,
            quota_paged_pool_usage: 0,
            quota_peak_non_paged_pool_usage: 0,
            quota_non_paged_pool_usage: 0,
            pagefile_usage: 0,
            peak_pagefile_usage: 0,
        };
        if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } != 0 {
            return c.working_set_size as u64;
        }
    }
    0
}

/// This process's pagefile usage in bytes (Windows; 0 where unmeasurable).
/// Wave-4 window cost signal: an emergency trim spikes pagefile writes, so
/// a zero pagefile delta corroborates the zero emergency-trim counter.
pub fn pagefile_bytes() -> u64 {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct ProcessMemoryCounters {
            cb: u32,
            page_fault_count: u32,
            peak_working_set_size: usize,
            working_set_size: usize,
            quota_peak_paged_pool_usage: usize,
            quota_paged_pool_usage: usize,
            quota_peak_non_paged_pool_usage: usize,
            quota_non_paged_pool_usage: usize,
            pagefile_usage: usize,
            peak_pagefile_usage: usize,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn K32GetProcessMemoryInfo(process: *mut core::ffi::c_void, counters: *mut ProcessMemoryCounters, cb: u32) -> i32;
        }
        let mut c = ProcessMemoryCounters {
            cb: size_of::<ProcessMemoryCounters>() as u32,
            page_fault_count: 0,
            peak_working_set_size: 0,
            working_set_size: 0,
            quota_peak_paged_pool_usage: 0,
            quota_paged_pool_usage: 0,
            quota_peak_non_paged_pool_usage: 0,
            quota_non_paged_pool_usage: 0,
            pagefile_usage: 0,
            peak_pagefile_usage: 0,
        };
        if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } != 0 {
            return c.pagefile_usage as u64;
        }
    }
    0
}

pub fn rc_diag_spawn() {
    if std::env::var("STRATA_RC_DIAG").ok().as_deref() != Some("1") { return; }
    let t0 = std::time::Instant::now();
    std::thread::spawn(move || loop {
        let pc = process_private_commit_bytes() >> 20;
        let pf = pagefile_bytes() >> 20;
        let av = available_ram().unwrap_or(0) >> 20;
        let mc = crate::klsb::packed::MATRIX_CACHE_BYTES.load(std::sync::atomic::Ordering::Relaxed) >> 20;
        let ar = crate::klsb::arena_ram_bytes() >> 20;
        eprintln!("RC_DIAG t={}ms pc={} pf={} av={} mc={} ar={}", t0.elapsed().as_millis(), pc, pf, av, mc, ar);
        std::thread::sleep(std::time::Duration::from_millis(250));
    });
}

fn process_private_commit_bytes() -> u64 {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct ProcessMemoryCountersEx {
            cb: u32,
            page_fault_count: u32,
            peak_working_set_size: usize,
            working_set_size: usize,
            quota_peak_paged_pool_usage: usize,
            quota_paged_pool_usage: usize,
            quota_peak_non_paged_pool_usage: usize,
            quota_non_paged_pool_usage: usize,
            pagefile_usage: usize,
            peak_pagefile_usage: usize,
            private_usage: usize,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn K32GetProcessMemoryInfo(process: *mut core::ffi::c_void, counters: *mut ProcessMemoryCountersEx, cb: u32) -> i32;
        }
        let mut c = ProcessMemoryCountersEx {
            cb: size_of::<ProcessMemoryCountersEx>() as u32,
            page_fault_count: 0,
            peak_working_set_size: 0,
            working_set_size: 0,
            quota_peak_paged_pool_usage: 0,
            quota_paged_pool_usage: 0,
            quota_peak_non_paged_pool_usage: 0,
            quota_non_paged_pool_usage: 0,
            pagefile_usage: 0,
            peak_pagefile_usage: 0,
            private_usage: 0,
        };
        if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } != 0 {
            return c.private_usage as u64;
        }
    }
    0
}

/// Open (or nest into) a materialization window epoch. On the outermost
/// entry: snapshot the emergency-trim base, the projected resident total,
/// the live matrix-cache baseline, the pagefile baseline, and the epoch
/// minimum avail. Nested calls (cached-prefill segments inside one prompt)
/// share the outermost epoch.
fn mat_begin(kind: u8) {
    if MAT_DEPTH.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
        FILL_EMERGENCY_BASE.store(ws_emergency_trim_count(), std::sync::atomic::Ordering::Relaxed);
        FILL_PROJECTED_RESIDENT.store(crate::weights::resident_footprint_bytes(), std::sync::atomic::Ordering::Relaxed);
        MAT_KIND.store(kind, std::sync::atomic::Ordering::Relaxed);
        MAT_CACHE_BASE.store(live_matrix_cache_bytes(), std::sync::atomic::Ordering::Relaxed);
        MAT_PAGEFILE_BASE.store(pagefile_bytes(), std::sync::atomic::Ordering::Relaxed);
        MAT_MIN_AVAIL.store(available_ram().unwrap_or(u64::MAX), std::sync::atomic::Ordering::Relaxed);
        FILL_STARTED_MS.store(now_ms(), std::sync::atomic::Ordering::Relaxed);
        // Wave 5: quiescence sampling starts at the epoch's stock (decode
        // epochs opened cold by the governor/admission paths included).
        let sum = mat_growth_sum();
        MAT_LAST_GROWTH_SAMPLE.store(sum, std::sync::atomic::Ordering::Relaxed);
        MAT_QUIET_TICKS.store(0, std::sync::atomic::Ordering::Relaxed);
        MAT_DECODE_BASE_SUM.store(sum, std::sync::atomic::Ordering::Relaxed);
        MAT_DECODE_EMERGENCY_BASE.store(ws_emergency_trim_count(), std::sync::atomic::Ordering::Relaxed);
        MAT_DECODE_PROJECTED.store(decode_pending_growth(), std::sync::atomic::Ordering::Relaxed);
    }
}

/// Close one nesting level; on the outermost exit, finalize the epoch:
/// measure actual WS + avail, fold the epoch's emergency trims into the
/// window sum, record materialized/pagefile growth, and log the verdict.
/// Wave 5: an outermost PREFILL close with materialization still owed
/// (pin remainder or exact idle capacity > 0) does not finalize — the
/// window EXTENDS into a decode epoch at the same depth-1 slot with the
/// prefill baselines kept (emergency base, min-avail, cache/pagefile
/// bases), so `pin_admission_ok`, `matrix_cache_admission_ok` and the
/// governor's window quota gate govern decode materialization too. The
/// decode epoch closes on quiescence (`maybe_close_decode_window`); the
/// artificially held depth-1 is released there, not by any guard.
fn mat_end(kind: u8) {
    let prev = MAT_DEPTH.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    if prev == 0 {
        // Unmatched end: nothing was open; restore the underflowed depth.
        MAT_DEPTH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return;
    }
    if prev > 1 {
        return; // inner nesting level closed; epoch continues
    }
    if kind == MAT_KIND_PREFILL && decode_pending_growth() > 0 {
        // Extend: restore depth 1, flip kind, snapshot decode baselines.
        MAT_DEPTH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        MAT_KIND.store(MAT_KIND_DECODE, std::sync::atomic::Ordering::Relaxed);
        let sum = mat_growth_sum();
        MAT_DECODE_BASE_SUM.store(sum, std::sync::atomic::Ordering::Relaxed);
        MAT_DECODE_EMERGENCY_BASE.store(ws_emergency_trim_count(), std::sync::atomic::Ordering::Relaxed);
        MAT_DECODE_PROJECTED.store(decode_pending_growth(), std::sync::atomic::Ordering::Relaxed);
        MAT_LAST_GROWTH_SAMPLE.store(sum, std::sync::atomic::Ordering::Relaxed);
        MAT_QUIET_TICKS.store(0, std::sync::atomic::Ordering::Relaxed);
        FILL_STARTED_MS.store(now_ms(), std::sync::atomic::Ordering::Relaxed);
        if let Some(a) = available_ram() { MAT_MIN_AVAIL.fetch_min(a, std::sync::atomic::Ordering::Relaxed); }
        let materialized = live_matrix_cache_bytes().saturating_sub(MAT_CACHE_BASE.load(std::sync::atomic::Ordering::Relaxed));
        eprintln!("materialize accounting (prefill): materialized {} MiB so far, projected decode growth {} MiB still owed — window extended into decode (closes on quiescence)",
            materialized >> 20, MAT_DECODE_PROJECTED.load(std::sync::atomic::Ordering::Relaxed) >> 20);
        return;
    }
    finalize_epoch(kind);
}

/// Finalize the open epoch (depth already released by the caller): measure
/// actual WS + avail, fold emergency trims, freeze decode counters when
/// closing a decode epoch, and log the verdict.
fn finalize_epoch(kind: u8) {
    let fill_epoch = kind == MAT_KIND_FILL;
    let actual = process_ws_bytes();
    let avail = available_ram().unwrap_or(0);
    if avail > 0 { MAT_MIN_AVAIL.fetch_min(avail, std::sync::atomic::Ordering::Relaxed); }
    let fired = ws_emergency_trim_count().saturating_sub(FILL_EMERGENCY_BASE.load(std::sync::atomic::Ordering::Relaxed));
    let materialized = live_matrix_cache_bytes().saturating_sub(MAT_CACHE_BASE.load(std::sync::atomic::Ordering::Relaxed));
    let pf_delta = pagefile_bytes().saturating_sub(MAT_PAGEFILE_BASE.load(std::sync::atomic::Ordering::Relaxed));
    FILL_ACTUAL_WS.store(actual, std::sync::atomic::Ordering::Relaxed);
    FILL_AVAIL_AT_END.store(avail, std::sync::atomic::Ordering::Relaxed);
    if fill_epoch {
        FILL_EMERGENCY_TRIMS.store(fired, std::sync::atomic::Ordering::Relaxed);
    }
    MAT_EMERGENCY_SUM.fetch_add(fired, std::sync::atomic::Ordering::Relaxed);
    MAT_MATERIALIZED.store(materialized, std::sync::atomic::Ordering::Relaxed);
    MAT_PAGEFILE_DELTA.store(pf_delta, std::sync::atomic::Ordering::Relaxed);
    if kind == MAT_KIND_DECODE {
        let sum = mat_growth_sum();
        MAT_DECODE_EMERGENCY.store(
            ws_emergency_trim_count().saturating_sub(MAT_DECODE_EMERGENCY_BASE.load(std::sync::atomic::Ordering::Relaxed)),
            std::sync::atomic::Ordering::Relaxed);
        MAT_DECODE_MATERIALIZED.store(sum.saturating_sub(MAT_DECODE_BASE_SUM.load(std::sync::atomic::Ordering::Relaxed)), std::sync::atomic::Ordering::Relaxed);
        MAT_CLOSE_GROWTH_SUM.store(sum, std::sync::atomic::Ordering::Relaxed);
    }
    let floor = (watchdog_floor_mb() << 20) as u64;
    let headroom = avail.saturating_sub(floor + (128 << 20));
    let min_avail = MAT_MIN_AVAIL.load(std::sync::atomic::Ordering::Relaxed);
    let label = match kind {
        MAT_KIND_FILL => "fill",
        MAT_KIND_DECODE => "decode",
        _ => "prefill",
    };
    if fill_epoch {
        eprintln!("fill accounting: projected resident {} MiB, actual ws {} MiB, avail at fill end {} MiB ({} MiB over the emergency threshold), emergency soft surges during fill: {}",
            FILL_PROJECTED_RESIDENT.load(std::sync::atomic::Ordering::Relaxed) >> 20, actual >> 20, avail >> 20, headroom >> 20, fired);
        if fired > 0 {
            eprintln!("fill accounting: WARNING {} emergency soft surge(s) fired during fill — projection undercounted the touch (see counters: projected vs actual ws above)", fired);
        }
    }
    eprintln!("materialize accounting ({}): projected resident {} MiB, projected pin {} MiB, materialized {} MiB, actual ws {} MiB, min avail {} MiB, avail at end {} MiB ({} MiB over the emergency threshold), emergency soft surges during window epoch: {}, pagefile delta {} MiB",
        label,
        FILL_PROJECTED_RESIDENT.load(std::sync::atomic::Ordering::Relaxed) >> 20,
        crate::weights::prefill_projection_pin_bytes() >> 20, materialized >> 20, actual >> 20,
        if min_avail == u64::MAX { 0 } else { min_avail >> 20 }, avail >> 20, headroom >> 20, fired, pf_delta >> 20);
    if kind == MAT_KIND_DECODE {
        eprintln!("materialize accounting (decode): decode emergency trims {}, decode materialized {} MiB, projected decode growth at open {} MiB",
            MAT_DECODE_EMERGENCY.load(std::sync::atomic::Ordering::Relaxed),
            MAT_DECODE_MATERIALIZED.load(std::sync::atomic::Ordering::Relaxed) >> 20,
            MAT_DECODE_PROJECTED.load(std::sync::atomic::Ordering::Relaxed) >> 20);
    }
}

/// Wave-5 decode quiescence (governor tick, 1 s): sample the
/// materialization stock; while a decode epoch is open, refresh the expiry
/// clock every tick (the 10-minute expiry then only guards a dead
/// governor) and close the epoch after `MAT_QUIET_TICKS_CLOSE` consecutive
/// ticks with growth below `MAT_QUIET_GROWTH_MAX`. Closing releases the
/// depth-1 the prefill extension held and finalizes counters.
fn maybe_close_decode_window() {
    if MAT_DEPTH.load(std::sync::atomic::Ordering::Relaxed) == 0 || mat_kind() != MAT_KIND_DECODE {
        return;
    }
    FILL_STARTED_MS.store(now_ms(), std::sync::atomic::Ordering::Relaxed);
    // Depth > 1 means a MaterializeGuard is nested inside this epoch (a
    // governor-opened decode epoch spanning a prefill): never close under
    // a live guard — its drop would underflow the depth bookkeeping.
    if MAT_DEPTH.load(std::sync::atomic::Ordering::Relaxed) != 1 {
        return;
    }
    let cur = mat_growth_sum();
    let prev = MAT_LAST_GROWTH_SAMPLE.swap(cur, std::sync::atomic::Ordering::Relaxed);
    let quiet = if cur.saturating_sub(prev) < MAT_QUIET_GROWTH_MAX {
        MAT_QUIET_TICKS.load(std::sync::atomic::Ordering::Relaxed) + 1
    } else {
        0
    };
    MAT_QUIET_TICKS.store(quiet, std::sync::atomic::Ordering::Relaxed);
    if quiet >= MAT_QUIET_TICKS_CLOSE {
        // Claim the close (1 -> 0); a concurrent nested begin wins instead.
        if MAT_DEPTH.compare_exchange(1, 0, std::sync::atomic::Ordering::Relaxed, std::sync::atomic::Ordering::Relaxed).is_ok() {
            finalize_epoch(MAT_KIND_DECODE);
        }
    }
}

/// Wave-5 decode re-open (governor tick / admission query): with no epoch
/// open, fresh materialization growth since the last decode close (or
/// never-closed pending projection under avail pressure below
/// floor+2 GiB) opens a decode epoch so admissions are projection-booked
/// again instead of one-by-one legacy. No-op under the kill-switch.
fn maybe_open_decode_window(avail: Option<u64>) {
    if MAT_DEPTH.load(std::sync::atomic::Ordering::Relaxed) > 0 || !crate::weights::fill_projection_enabled() {
        return;
    }
    let Some(a) = avail else { return };
    if a >= (watchdog_floor_mb() << 20).saturating_add(2u64 << 30) {
        return;
    }
    let close_sum = MAT_CLOSE_GROWTH_SUM.load(std::sync::atomic::Ordering::Relaxed);
    let grown = mat_growth_sum().saturating_sub(close_sum) >= MAT_REOPEN_GROWTH_MIN;
    let pending = close_sum == 0 && decode_pending_growth() > 0;
    if grown || pending {
        mat_begin(MAT_KIND_DECODE);
    }
}

/// Begin a fill accounting window (wave 3; now the fill epoch of the
/// generalized materialization window — see the section header). Called by
/// `runner` once the projection is registered, before any fill.
pub fn note_fill_start() {
    crate::klsb::packed::scratch_pool_shed_to_floor();
    mat_begin(MAT_KIND_FILL);
}

/// End the fill epoch: measure actual WS + avail, count the emergency trims
/// that fired during fill, and log the verdict lines. Called by `runner`
/// after the GPU/CPU load fill completes. Prefill epochs open separately
/// afterwards (`MaterializeGuard`); the window counters accumulate.
pub fn note_fill_end() {
    mat_end(MAT_KIND_FILL);
}

/// Begin a prefill materialization epoch (wave 4). Prefer
/// `MaterializeGuard` at call sites so every exit path closes the epoch.
pub fn note_materialize_start() {
    mat_begin(MAT_KIND_PREFILL);
}

/// End one prefill materialization nesting level (see
/// `note_materialize_start`); the epoch finalizes on the outermost close.
pub fn note_materialize_end() {
    mat_end(MAT_KIND_PREFILL);
}

/// RAII materialization-window guard (wave 4): opens a prefill epoch on
/// construction and closes it on drop, so `?` early returns cannot leak an
/// epoch. One guard in `prefill_with` covers every prompt path funnelling
/// through it (plain, cached segments, pipelined); `prefill_cached_with`
/// adds the outer guard so its segments share one epoch. Admission pacing
/// (`pin_admission_ok`) is the enforcement; the guard only scopes the
/// counters and the governor's window gates.
pub struct MaterializeGuard;

impl MaterializeGuard {
    pub fn new() -> Self {
        note_materialize_start();
        Self
    }
}

impl Drop for MaterializeGuard {
    fn drop(&mut self) {
        note_materialize_end();
    }
}

/// Live bytes of caches the governor previously omitted (wave 3 accounting):
/// the packed tier's thread-local stage cache (`TL_STAGE`, packed.rs) and the
/// expert-cache KLSB upload cache (expert_cache.rs). Their owners publish the
/// current total here (`set_tl_cache_bytes` / `set_upload_cache_bytes`); the
/// governor charges both into its private (un-trimmable) floor. TL entries are
/// `Arc` clones also held by the shared matrix cache, so the sum is a
/// conservative upper bound (over-flooring only trims less, never spills anon).
static TL_CACHE_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static UPLOAD_CACHE_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn set_tl_cache_bytes(bytes: u64) {
    TL_CACHE_BYTES.store(bytes, std::sync::atomic::Ordering::Relaxed);
}

pub fn set_upload_cache_bytes(bytes: u64) {
    UPLOAD_CACHE_BYTES.store(bytes, std::sync::atomic::Ordering::Relaxed);
}

pub fn tl_cache_bytes() -> u64 {
    TL_CACHE_BYTES.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn upload_cache_bytes() -> u64 {
    UPLOAD_CACHE_BYTES.load(std::sync::atomic::Ordering::Relaxed)
}

/// RAM-watchdog floor in MiB (`STRATA_RAM_FLOOR_MB`, default 2048, clamped
/// 512-16384): the single source for the watchdog, the governor's avail
/// tightening and the matrix-cache admission gate. Read-only everywhere —
/// nothing may lower or override the floor the watchdog enforces.
pub fn watchdog_floor_mb() -> u64 {
    std::env::var("STRATA_RAM_FLOOR_MB")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(2048)
        .clamp(512, 16384)
}

/// Margin above the watchdog floor where the disk trips arm (`avail <
/// floor + 512 MiB`). Discretionary anon budgets never book into that zone.
pub const ANON_SATURATION_MARGIN: u64 = 512 << 20;

/// Bisection kill-switches: each disables one wave-10 change without touching
/// the watchdog floor. `=1` restores the prior behavior for that change.
pub fn bisect_off(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v.trim() == "1")
}

pub fn anon_reconcile_enabled() -> bool { !bisect_off("STRATA_NO_ANON_RECONCILE") }
pub fn gov_recovery_enabled() -> bool { !bisect_off("STRATA_NO_GOV_RECOVERY") }
pub fn unified_booking_enabled() -> bool { !bisect_off("STRATA_NO_UNIFIED_BOOKING") }
pub fn wd_gating_enabled() -> bool { !bisect_off("STRATA_NO_WD_GATING") }
pub fn util_caps_enabled() -> bool { !bisect_off("STRATA_NO_UTIL_CAPS") }

/// `STRATA_GOV_HARD_TRIM=1` restores the legacy `EmptyWorkingSet` governor trims
/// for bisection (default OFF: emergency/escalation surges use soft quota trim).
pub fn gov_hard_trim_kill_switch() -> bool { bisect_off("STRATA_GOV_HARD_TRIM") }

/// The ONE fill-retained estimate shared by the reconciled anon budget
/// (`memory.rs`), exact-cache sizing (`main.rs`) and tier/pin caps
/// (`klsb/packed.rs`), replacing three inconsistent formulas (RC6): 1/8 of the
/// registered projected clean fill touch, clamped to [6 GiB, 8 GiB] when a
/// projection is registered. The 8 GiB ceiling is benchmarked to the clean
/// run's observed fill+prefill surge (`avail_at_fill_end 11668` vs
/// `min_avail_during_prefill 3742` ≈ 7.9 GiB) plus the GPU staging/pread
/// bounce-ring footprint; reserving only 4 GiB let the 9720 MiB anon tier
/// arena be admitted and drove dirty anon pages to the pagefile at saturation.
/// Scales with the projection so small models reserve less. 0 when no
/// projection is registered (kill-switch or pre-registration).
/// `STRATA_FILL_RETAINED_MB` overrides for bisection (0 disables the reserve).
pub fn fill_retained_estimate() -> u64 {
    if let Some(mb) = std::env::var("STRATA_FILL_RETAINED_MB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
    {
        return mb.saturating_mul(1 << 20);
    }
    if !crate::weights::fill_projection_enabled() { return 0; }
    let clean = crate::weights::fill_projection_clean_bytes();
    if clean == 0 { return 0; }
    (clean / 8).clamp(6 << 30, 8 << 30)
}

/// Fixed commitment order for the single reconciled anon budget: evict buffer
/// first (predicted before `load_split_from`, reconciled via GOV_EVICT), then
/// the tier's RAM arena, matrix cache and persistent scratch pool, the
/// anonymous pin arena, and the exact BF16 expert cache. The scratch pool
/// (packed.rs `warm_scratch_pool`) is committed at tier open, BEFORE the
/// matrix cache cap is sized, so matrix/pin/exact bookings subtract it as a
/// prior commitment instead of double-booking the same headroom; its live
/// pooled bytes are published on every pool push/pop and charged to the
/// governor target through the tick's `arena` term. Watchdog thresholds are
/// untouched — this only books already-committed pool bytes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AnonCommit {
    Evict,
    TierArena,
    Matrix,
    Scratch,
    Pin,
    Exact,
}

static ANON_COMMIT_EVICT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ANON_COMMIT_TIER_ARENA: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ANON_COMMIT_MATRIX: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ANON_COMMIT_SCRATCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ANON_COMMIT_PIN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ANON_COMMIT_EXACT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Published remaining discretionary-anon headroom (u64::MAX until published,
/// u64::MAX under the `STRATA_NO_ANON_RECONCILE=1` kill-switch).
static ANON_HEADROOM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
/// Reconciled evict share the existing GOV_EVICT path may claim (published
/// before `load_split_from` so `expert_cache::keep_evicted` cannot overshoot).
static EVICT_ALLOWANCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn commit_atomic(slot: AnonCommit) -> &'static std::sync::atomic::AtomicU64 {
    match slot {
        AnonCommit::Evict => &ANON_COMMIT_EVICT,
        AnonCommit::TierArena => &ANON_COMMIT_TIER_ARENA,
        AnonCommit::Matrix => &ANON_COMMIT_MATRIX,
        AnonCommit::Scratch => &ANON_COMMIT_SCRATCH,
        AnonCommit::Pin => &ANON_COMMIT_PIN,
        AnonCommit::Exact => &ANON_COMMIT_EXACT,
    }
}

pub fn set_anon_commit(slot: AnonCommit, bytes: u64) {
    commit_atomic(slot).store(bytes, std::sync::atomic::Ordering::Relaxed);
}

pub fn anon_commit(slot: AnonCommit) -> u64 {
    commit_atomic(slot).load(std::sync::atomic::Ordering::Relaxed)
}

/// Pure reconciled-budget arithmetic: one avail snapshot minus floor, the
/// saturation margin, the shared fill-retained estimate and prior commitments.
/// Monotone in `avail`, anti-monotone in every commitment, saturating at 0.
pub fn reconcile_anon_budget_pure(avail: u64, floor: u64, fill_retained: u64, commitments: &[u64]) -> u64 {
    let reserve = floor.saturating_add(ANON_SATURATION_MARGIN).saturating_add(fill_retained);
    let committed = commitments.iter().fold(0u64, |s, &c| s.saturating_add(c));
    avail.saturating_sub(reserve).saturating_sub(committed)
}

/// Publish the ONE reconciled anon budget from a single avail snapshot.
/// `baked` is the heap-owned baked/LoRA estimate; `evict_estimate` is the
/// predicted `expert_cache::keep_evicted` allocation (computed in `main.rs`
/// before tier/pin/exact sizing). Returns the remaining headroom, or
/// `u64::MAX` under the kill-switch (callers fall back to legacy caps).
pub fn reconcile_anon_budget(baked: u64, evict_estimate: u64) -> u64 {
    if !anon_reconcile_enabled() { return u64::MAX; }
    let avail = available_ram().unwrap_or(0);
    let floor = watchdog_floor_mb() << 20;
    let headroom = reconcile_anon_budget_pure(avail, floor, fill_retained_estimate(), &[baked, evict_estimate]);
    EVICT_ALLOWANCE.store(evict_estimate, std::sync::atomic::Ordering::Relaxed);
    set_anon_commit(AnonCommit::Evict, evict_estimate);
    ANON_HEADROOM.store(headroom, std::sync::atomic::Ordering::Relaxed);
    headroom
}

pub fn published_anon_headroom() -> Option<u64> {
    if !anon_reconcile_enabled() { return None; }
    match ANON_HEADROOM.load(std::sync::atomic::Ordering::Relaxed) {
        u64::MAX => None,
        h => Some(h),
    }
}

/// Remaining reconciled headroom for one commitment slot in fixed order
/// (evict/baked -> tier arena/matrix -> pin -> exact). Each site subtracts
/// commitments already published for other slots; later slots get a reserved
/// share (`min(budget/4, 1 GiB)` each) so the first site cannot consume the
/// entire budget and starve pin/exact retention. Only HALF the reconciled
/// headroom is discretionary anon; the other half stays free as a surge
/// cushion above `fill_retained_estimate` for GPU staging, the pinned pread
/// bounce ring and clean-fill fluctuation, keeping total discretionary anon
/// <= ~5 GiB at 20 GiB free instead of filling the entire headroom.
fn discretionary_anon_budget(headroom: u64) -> u64 {
    (headroom / 12) * 5
}

pub fn reconciled_headroom_for(slot: AnonCommit) -> Option<u64> {
    let h = published_anon_headroom()?;
    let budget = discretionary_anon_budget(h);
    let arena = anon_commit(AnonCommit::TierArena);
    let matrix = anon_commit(AnonCommit::Matrix);
    let scratch = anon_commit(AnonCommit::Scratch);
    let pin = anon_commit(AnonCommit::Pin);
    let exact = anon_commit(AnonCommit::Exact);
    let reserve = (budget / 4).min(1 << 30);
    let mut room = budget;
    match slot {
        AnonCommit::Evict | AnonCommit::TierArena => {}
        AnonCommit::Matrix => room = room.saturating_sub(arena).saturating_sub(matrix)
            .saturating_sub(scratch).saturating_sub(pin).saturating_sub(exact).saturating_sub(reserve),
        // Sized once at tier open, before the matrix cap: prior commitments
        // are arena+matrix (reserve kept); pin/exact book after it.
        AnonCommit::Scratch => room = room.saturating_sub(arena).saturating_sub(matrix)
            .saturating_sub(reserve),
        AnonCommit::Pin => room = room.saturating_sub(arena).saturating_sub(matrix)
            .saturating_sub(scratch).saturating_sub(exact).saturating_sub(reserve),
        AnonCommit::Exact => room = room.saturating_sub(arena).saturating_sub(matrix)
            .saturating_sub(scratch).saturating_sub(pin),
    }
    Some(room)
}

/// Matrix-cache admission gate (wave 3): admit/stage tier matrices only while
/// available RAM sits above watchdog floor + 512 MiB. Hint/policy only — a
/// refused admission falls back to demand reads; the watchdog floor itself is
/// never lowered by this gate.
/// Load-fill window (wave 3): during the FILL epoch
/// (`note_fill_start`..`note_fill_end`), admission additionally requires the
/// headroom above floor+512 MiB to cover the whole projected clean fill
/// touch, so cache growth can never consume the bytes the fill itself is
/// about to fault in. During a PREFILL epoch this gate keeps only the legacy
/// avail check — pin pacing there is `pin_admission_ok`'s job, and its
/// projection is the pin/cache cap, not the (already faulted) clean touch.
/// Post-window the legacy gate applies unchanged (decode legitimately
/// hovers near floor+512 MiB in bounded mode).
pub fn matrix_cache_admission_ok() -> bool {
    let floor = watchdog_floor_mb() << 20;
    available_ram().is_some_and(|a| {
        note_window_avail(a);
        if a <= floor.saturating_add(512 << 20) { return false; }
        if fill_active_now() && mat_kind() == MAT_KIND_DECODE && a < floor.saturating_add(1u64 << 30) { return false; }
        if fill_active_now() && mat_kind() == MAT_KIND_FILL
            && crate::weights::fill_projection_enabled() {
            let projected = crate::weights::fill_projection_clean_bytes();
            if projected > 0 && a.saturating_sub(floor.saturating_add(512 << 20)) < projected { return false; }
        }
        // Wave 5 decode epoch: stage/admit only while avail minus the whole
        // remaining decode projection (pin remainder + exact idle) stays at
        // or above floor+512 MiB — the same booking `pin_admission_ok`
        // applies, so cumulative decode materialization is self-limiting
        // instead of crossing the emergency gate one insert at a time.
        if unified_booking_enabled()
            && fill_active_now()
            && (mat_kind() == MAT_KIND_DECODE || mat_kind() == MAT_KIND_PREFILL)
            && !window_projection_booking(a, floor, 0)
        {
            return false;
        }
        true
    })
}

/// Pure pin-headroom rule (wave 4): admit one pin insert of `nbytes` iff
/// available RAM minus the projected REMAINING window growth stays at or
/// above floor + 512 MiB margin (the emergency gate is floor+128 MiB, so
/// admission stops pinning a full 512 MiB before it can ever fire).
/// `growth` is the whole un-materialized projection (`projected_total`
/// minus live cache bytes, at least this insert) — booking it up front is
/// what makes cumulative prefill materialization self-limiting: inserts
/// admitted one-by-one against CURRENT avail (wave 3) each looked fine
/// while the prefill's remaining distinct matrices (2,649 mats / 5,298 MiB
/// in the wave-3 verification run) silently consumed the headroom the
/// fill had left. With no projection registered, growth is this insert.
fn pin_headroom_ok(avail: u64, floor: u64, projected_total: u64, live: u64, nbytes: u64) -> bool {
    let margin = floor.saturating_add(512 << 20);
    if avail <= margin { return false; }
    let growth = if projected_total > 0 {
        projected_total.saturating_sub(live).max(nbytes)
    } else {
        nbytes
    };
    avail.saturating_sub(growth) >= margin
}

/// Decode-epoch booking horizon (wave 7, pure): how much of the remaining
/// decode projection (pin remainder + exact idle) one admission must book
/// against `pin_headroom_ok`. At healthy avail the wave-6 1 GiB cap stands
/// (whole-remainder booking there refused every pin whose CLOCK serve then
/// re-read — the wave-5 regression). Below floor+2 GiB the WHOLE remainder
/// is booked: at that pressure, admitting pins against a 1 GiB horizon let
/// unbounded anon materialization drive avail into the floor (wave-6 iter1
/// pagefile spike), and at ~16.6 GiB free the sustainable working set is
/// what lets a run COMPLETE instead of aborting at the floor.
fn decode_booking_horizon(remainder: u64, avail: u64, floor: u64) -> u64 {
    if !unified_booking_enabled() {
        const CAP: u64 = 1 << 30;
        return if avail < floor.saturating_add(2u64 << 30) { remainder } else { remainder.min(CAP) };
    }
    let dynamic = avail.saturating_sub(floor).saturating_sub(1u64 << 30) / 2;
    remainder.min(dynamic.max(1u64 << 30))
}

/// Unified projection booking over the remaining window growth (pin remainder
/// plus exact idle capacity) for ALL matrix-cache admissions in PREFILL/DECODE,
/// pins and non-pins alike. Booking the smoothed horizon against floor+512 MiB
/// stops probationary/promotion retains from crossing the saturation zone
/// (RC4). `nbytes` is this insert's own anon cost.
fn window_projection_booking(avail: u64, floor: u64, nbytes: u64) -> bool {
    let (exact_cap, exact_res) = exact_cache_live();
    let projected_total = crate::weights::prefill_projection_pin_bytes().saturating_add(exact_cap);
    let live = live_matrix_cache_bytes().saturating_add(exact_res);
    let remainder = projected_total.saturating_sub(live);
    let horizon = decode_booking_horizon(remainder, avail, floor);
    pin_headroom_ok(avail, floor, live.saturating_add(horizon), live, nbytes)
}

/// Admission gate for ALL matrix-cache inserts and promotions. In PREFILL/
/// DECODE this applies `pin_headroom_ok` over the remaining projection (not
/// just pins); FILL and post-window use the legacy gate.
pub fn matrix_insert_headroom_ok(nbytes: u64) -> bool {
    if !unified_booking_enabled() {
        return matrix_cache_admission_ok();
    }
    let floor = watchdog_floor_mb() << 20;
    let Some(avail) = available_ram() else { return false };
    note_window_avail(avail);
    if fill_active_now()
        && crate::weights::fill_projection_enabled()
        && (mat_kind() == MAT_KIND_PREFILL || mat_kind() == MAT_KIND_DECODE)
    {
        if mat_kind() == MAT_KIND_DECODE && avail < floor.saturating_add(1u64 << 30) {
            return false;
        }
        return window_projection_booking(avail, floor, nbytes);
    }
    matrix_cache_admission_ok()
}

/// Pin-insert admission (wave 4): a first-touch matrix pins into the
/// current generation only if `pin_headroom_ok` passes against the live
/// projection — during a prefill epoch the whole remaining projected
/// cache cap (`weights::prefill_projection_pin_bytes`); during the fill
/// epoch the wave-3 clean-touch gate (`matrix_cache_admission_ok`);
/// during the wave-5 decode epoch the pin remainder PLUS exact-cache idle
/// capacity (see `decode_pending_growth`); outside any window the legacy
/// per-insert floor+512 MiB gate with this insert booked — except that a
/// pending projection under pressure (avail < floor+2 GiB) first opens
/// the decode epoch (`maybe_open_decode_window`) and books against it.
/// A refusal never sleeps demand and never bypasses pace/singleflight:
/// the caller serves the identical bytes from the CLOCK/probation set
/// unpinned (see packed `MatrixCache::insert`). Returns false when avail
/// is unmeasurable (legacy fail-closed).
pub fn pin_admission_ok(nbytes: u64) -> bool {
    let floor = watchdog_floor_mb() << 20;
    let Some(avail) = available_ram() else { return false };
    note_window_avail(avail);
    if !crate::weights::fill_projection_enabled() {
        return avail > floor.saturating_add(512 << 20);
    }
    if fill_active_now() {
        if mat_kind() == MAT_KIND_FILL {
            return matrix_cache_admission_ok();
        }
        if mat_kind() == MAT_KIND_DECODE {
            // Wave 6 (central, zero-regression fix): decode-epoch booking capped
            // at 1 GiB of remaining-projection growth. Wave 5 booked the WHOLE
            // remaining projection here (double-reserving against the governor
            // target's `pin_projected` charge) — 2,244 pin refusals whose
            // CLOCK-evicted matrices were re-read (273 loads, regression vs the
            // waves-3/4 zero). Iteration 1 booked per-insert only — re-reads 0
            // restored but in-run pagefile peak rose +933 MiB (unbounded anon
            // materialization). Capped booking splits the difference:
            // cumulative protection from the target/quota + a 1 GiB admission
            // horizon against floor+512 MiB. Prefill/fill epochs keep
            // whole-remainder booking. Wave 7: below floor+2 GiB the
            // horizon becomes the WHOLE remainder (`decode_booking_horizon`)
            // so low-avail materialization stops before anon growth can
            // drive avail to the floor; at/above floor+2 GiB the wave-6
            // 1 GiB cap is unchanged.
            return window_projection_booking(avail, floor, nbytes);
        }
        return pin_headroom_ok(avail, floor, crate::weights::prefill_projection_pin_bytes(), live_matrix_cache_bytes(), nbytes);
    }
    // Wave 5: no epoch open but materialization still owed under pressure —
    // open the decode epoch (governor tick would too) and book this insert
    // against the whole remaining projection from the first decode serve.
    maybe_open_decode_window(Some(avail));
    if fill_active_now() && mat_kind() == MAT_KIND_DECODE {
        // Wave 6/7: same decode booking as the epoch branch above (1 GiB
        // horizon at healthy avail, whole remainder below floor+2 GiB).
        return window_projection_booking(avail, floor, nbytes);
    }
    pin_headroom_ok(avail, floor, 0, 0, nbytes)
}

/// Minimum sheddable clean excess (WS minus the private/locked estimate) for an
/// emergency/escalation soft quota surge to be worth its refault cost: below
/// this the WS is mostly un-trimmable anon/locked pages and a surge only thrashes.
const HARD_CLEAN_EXCESS_MIN: usize = 512 << 20;

/// Governor quota step for one tick (wave 3): under avail pressure step by
/// `clamp(excess/2, 256 MiB, 1 GiB)` so the quota sheds at least half the
/// excess (capped) instead of a flat 256 MiB that fault-in (>=768 MiB/s)
/// outruns, forcing periodic full dumps. Without pressure keep the gentle
/// 256 MiB step.
fn quota_step(excess: usize, under_pressure: bool) -> usize {
    if !under_pressure { return 256 << 20; }
    (excess / 2).clamp(256 << 20, 512 << 20)
}

/// Anti-thrash post-trim cool-down (wave 7, pure): after a quota/surge trim,
/// suppress further governor trims for this long — 6 s base + 1 s per GiB
/// shed in one step + 2 s per consecutive ineffective trim (shed→refault
/// rebound), capped at 30 s. Suppression ESCALATES on ineffectiveness and
/// never increases the shed rate: the iter3 failure (quota shed, serves
/// immediately refault, disk thrash with avail hovering above the floor)
/// is broken by waiting, not by shedding harder. Released early only when
/// avail recovers above the engagement band (see the tick gate). The 6 s
/// base (spec floor was 2 s) keeps paced trims strictly below the
/// watchdog's 6-trims/30 s thrash threshold: paced shedding on a
/// progressing run can never trip it; only the unsuppressed emergency
/// cadence (repeated near-floor emergencies) can — which is the abort
/// case, not a pacing artifact.
fn trim_cooldown(step_bytes: usize, ineffective_streak: u32) -> std::time::Duration {
    let base = if gov_recovery_enabled() { 2u64 } else { 6u64 };
    let secs = base + (step_bytes as u64 >> 30) + 2 * ineffective_streak as u64;
    std::time::Duration::from_secs(secs.min(30))
}

/// Governor target accounting (wave 3), pure over its inputs. Returns
/// `(target, untrimmable, private_anon)` in bytes:
/// - `extra` is the `GOV_EXTRA` capacity sum; `klsb_idle_capacity` (capacity
///   minus resident of the exact expert cache, read live) converts its cached
///   portion from capacity to resident live bytes.
/// - the evict-cache reservation (`evict`) is counted ONCE: when its buffer is
///   page-locked via `pin_host_rw` those bytes are already in `locked`, so the
///   overlap `min(evict, locked)` is subtracted from the locked term instead
///   of charging the same anon buffer twice.
/// - locked *file* pages live inside the file room (`effective_file_room`:
///   projected clean touch, else legacy 8 GiB): the target is
///   `max(private + file_room, untrimmable)`, so locked file pages consume file
///   room instead of being granted room on top of it (double-count).
/// - `tl_upload` charges the TL stage + upload caches (see above).
/// - `pin_projected` (wave 4) charges the projected-but-not-yet-materialized
///   packed-tier cache remainder to the private floor: the target then
///   reserves the whole prefill pin working set from window start
///   (`private + pin_projected == max(live cache, projected cap)` since the
///   live part already rides inside `arena`), so the governor neither fights
///   the materialization it admitted nor trims below it. Admission pacing
///   (`pin_admission_ok`) bounds the growth itself; this term only keeps the
///   target honest while it happens.
fn governor_accounting(arena: u64, extra: u64, evict: u64, host: u64, locked: u64, klsb_idle_capacity: u64, tl_upload: u64, pin_projected: u64, file_room: u64) -> (u64, u64, u64) {
    let extra_eff = extra.saturating_sub(klsb_idle_capacity);
    let locked_only = locked.saturating_sub(evict.min(locked));
    let private_anon = arena
        .saturating_add(pin_projected)
        .saturating_add(extra_eff)
        .saturating_add(host)
        .saturating_add(evict)
        .saturating_add(tl_upload);
    let untrimmable = private_anon.saturating_add(locked_only);
    let target = private_anon.saturating_add(file_room).max(untrimmable);
    (target, untrimmable, private_anon)
}

/// Genuine un-trimmable anon/locked bytes for the hard-trim clean-excess test
/// (wave 10, pure): the `governor_accounting` private floor WITHOUT `tl_upload`
/// (TL stage arcs are `Arc` clones already counted in `arena` via
/// `MATRIX_CACHE_BYTES`, memory.rs:859-861) and with the evict/locked overlap
/// counted once. Never used as the trim target (which stays conservative);
/// only gates whether genuine file-backed clean WS exists to reclaim.
fn genuine_untrimmable(arena: u64, extra: u64, evict: u64, host: u64, locked: u64, klsb_idle_capacity: u64, pin_projected: u64) -> u64 {
    let extra_eff = extra.saturating_sub(klsb_idle_capacity);
    let locked_only = locked.saturating_sub(evict.min(locked));
    arena.saturating_add(pin_projected)
        .saturating_add(extra_eff)
        .saturating_add(host)
        .saturating_add(evict)
        .saturating_add(locked_only)
}

/// File-page room for the governor target (pure, unit-tested; wave-3
/// load-trim elimination). With a registered projection
/// (`weights::fill_projection_clean_bytes`, 0 under the kill-switch or
/// before `runner` registers it) the room is the projected clean touch —
/// floored at 2 GiB so the avail-tightening floor (`untrimmable + 2 GiB`)
/// can never exceed the target — clamped to the current headroom above
/// watchdog floor + 512 MiB admission margin: the target therefore never
/// budgets more clean growth than avail can absorb without crossing the
/// emergency gate (floor+128 MiB). Without a projection the legacy fixed
/// 8 GiB room applies, clamped the same way.
///
/// By-construction argument for the fill window: registration happens
/// before fill, `runner` bounds deferrable materialization (exact-cache
/// capacity/preload) so projected total growth fits the headroom at fill
/// start, and this clamp keeps `target = private + room` within avail.
/// Clean touch beyond the room is recycled by ordinary soft quota (the OS
/// working-set manager enforces a lowered `quota_cur` continuously, and
/// the tightening branch engages soft shedding from floor+2 GiB avail —
/// over a GiB above the emergency gate, at the 1 GiB/tick quota step), so
/// avail never reaches floor+128 MiB while the window is governed:
/// emergency soft surges during fill are 0 by arithmetic, conditioned only
/// on the wave-3 fault-rate bound (fill fault-in <= ~1 quota step per
/// governor tick, itself 1 s) already assumed by the pressure-scaled step.
pub(crate) fn effective_file_room(projected_clean: u64, avail: Option<u64>, floor_bytes: u64) -> u64 {
    const LEGACY_ROOM: u64 = 8 << 30;
    const MIN_ROOM: u64 = 2 << 30;
    const MARGIN: u64 = 512 << 20;
    let want = if projected_clean > 0 { projected_clean.max(MIN_ROOM) } else { LEGACY_ROOM };
    match avail {
        Some(a) => want.min(a.saturating_sub(floor_bytes.saturating_add(MARGIN)))
            .min((a / 3).max(MIN_ROOM)),
        None => want,
    }
}

/// Sustainable governor target (wave 7, pure): while a materialization
/// window is active and measured avail sits below floor+4 GiB, the target
/// may not bless growth beyond the CURRENT working set plus measured
/// headroom: `target = min(target, ws_now + (avail − floor − 1 GiB))`,
/// floored at `untrimmable` (trimming counted anon/locked bytes would spill
/// them — worse than the pressure it relieves). Invariant: whenever
/// measurable and `ws_now + headroom >= untrimmable`,
/// `target − ws_now <= avail − floor − 1 GiB` — the WS can only grow into
/// headroom that measurably exists, instead of the process-local projection
/// alone blessing a 12,880 MiB target avail cannot sustain. Inert at
/// healthy avail (>= floor+4 GiB) and outside windows (the floor+2 GiB
/// tightening below still applies there).
fn sustainable_target_cap(target: u64, ws_now: u64, avail: Option<u64>, floor: u64, untrimmable: u64, window_active: bool) -> u64 {
    if !window_active { return target; }
    let Some(a) = avail else { return target; };
    if a >= floor.saturating_add(4u64 << 30) { return target; }
    let margin = if gov_recovery_enabled() { 256u64 << 20 } else { 1u64 << 30 };
    let headroom = a.saturating_sub(floor).saturating_sub(margin);
    let cap = ws_now.saturating_add(headroom).max(untrimmable);
    target.min(cap)
}

const ANON_SAFE_CLEAN_ROOM: u64 = 512 << 20;
const ANON_THRASH_REBOUND_LIMIT: u64 = 4;

fn anon_safe_target(target: u64, private_commit: u64, clean_room: u64) -> u64 {
    target.max(private_commit.saturating_add(clean_room))
}

fn anon_safe_shed_ok(ws: u64, private_commit: u64, clean_room: u64, rebounds: u64) -> bool {
    rebounds < ANON_THRASH_REBOUND_LIMIT
        && ws > private_commit.saturating_add(clean_room).saturating_add(HARD_CLEAN_EXCESS_MIN as u64)
}

/// Watchdog/governor wave-7 counters (atomic-only: the watchdog poll path
/// reads trim counters, never locks; the governor increments these).
static WATCHDOG_POLLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WATCHDOG_TRIP_BELOW_FLOOR: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WATCHDOG_TRIP_PAGEFILE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WATCHDOG_TRIP_THRASH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WATCHDOG_TRIP_NO_MEASURE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WATCHDOG_TRIP_DISK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WATCHDOG_TRIP_ANON_THRASH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WATCHDOG_SPILL_MITIGATIONS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Anticipatory pressure-eviction accounting (`pressure_relief_now`): calls and
/// discretionary-anon bytes actually freed. Published in the trip report.
static PRESSURE_EVICT_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PRESSURE_EVICT_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Minimum avail sampled by the watchdog across the whole run (`u64::MAX`
/// before the first poll). Unlike the window-scoped `MAT_MIN_AVAIL` this is
/// folded on EVERY poll, window or not.
static WATCHDOG_AVAIL_MIN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
/// Set once the run enters the decode loop; the cumulative read-amplification trip
/// starts its read baseline here so fill + prefill sequential pread is not counted as
/// a decode read storm.
static DECODE_STARTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn mark_decode_started() {
    DECODE_STARTED.store(true, std::sync::atomic::Ordering::Relaxed);
}

pub fn decode_started() -> bool {
    DECODE_STARTED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Anticipatory discretionary-cache relief (residency-only, bytes-identical):
/// free up to `want` bytes of CLEAN/discretionary host caches — packed-tier
/// matrix cache (+ ring + scratch pool), then expert upload / pf-stage caches —
/// BEFORE the OS pages dirty anon out to the pagefile. Dropping a cache `Arc`
/// frees resident anon with zero disk writes; a later demand re-reads the same
/// file bytes. Called by the governor tick on pagefile-growth/avail pressure
/// and by `main` at decode open. `STRATA_NO_PRESSURE_EVICT=1` disables.
pub fn pressure_relief_now(want: u64) -> u64 {
    if want == 0 || bisect_off("STRATA_NO_PRESSURE_EVICT") { return 0; }
    let freed_packed = crate::klsb::packed::evict_pressure(want);
    let freed_exp = if freed_packed < want { crate::expert_cache::evict_pressure(want - freed_packed) } else { 0 };
    let freed = freed_packed.saturating_add(freed_exp);
    PRESSURE_EVICT_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    PRESSURE_EVICT_BYTES.fetch_add(freed, std::sync::atomic::Ordering::Relaxed);
    freed
}

/// Governor trims judged ineffective (WS did not fall within 1/8 of target
/// by the next tick — shed pages refaulted): the shed→refault cycle count
/// the anti-thrash cool-down escalates on (`trim_cooldown`).
static WS_REFUALT_REBOUNDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Governor ticks (1 s each) spent with the target clamped by
/// `sustainable_target_cap` (graceful-degradation time, in seconds).
static WS_DEGRADED_SECS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Watchdog polls taken so far.
pub fn watchdog_poll_count() -> u64 {
    WATCHDOG_POLLS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Watchdog trips by reason: (below-floor, pagefile-growth, thrash,
/// no-measure, disk-activity). A trip exits the process immediately, so these are
/// defensive/test-visible rather than a post-mortem channel.
pub fn watchdog_trip_counts() -> (u64, u64, u64, u64, u64) {
    (
        WATCHDOG_TRIP_BELOW_FLOOR.load(std::sync::atomic::Ordering::Relaxed),
        WATCHDOG_TRIP_PAGEFILE.load(std::sync::atomic::Ordering::Relaxed),
        WATCHDOG_TRIP_THRASH.load(std::sync::atomic::Ordering::Relaxed),
        WATCHDOG_TRIP_NO_MEASURE.load(std::sync::atomic::Ordering::Relaxed),
        WATCHDOG_TRIP_DISK.load(std::sync::atomic::Ordering::Relaxed),
    )
}

pub fn watchdog_anon_thrash_trips() -> u64 {
    WATCHDOG_TRIP_ANON_THRASH.load(std::sync::atomic::Ordering::Relaxed)
}

/// Number of proactive spill-mitigation surges fired by the watchdog before a
/// hard trip (wave 11; always 0 — the watchdog hard-trips directly on spill).
pub fn watchdog_spill_mitigations() -> u64 {
    WATCHDOG_SPILL_MITIGATIONS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Minimum avail the watchdog has sampled (u64::MAX before any poll).
pub fn watchdog_avail_min() -> u64 {
    WATCHDOG_AVAIL_MIN.load(std::sync::atomic::Ordering::Relaxed)
}

/// Governor trims judged ineffective (shed→refault rebounds) so far.
pub fn ws_refault_rebound_count() -> u64 {
    WS_REFUALT_REBOUNDS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Seconds the governor spent target-clamped by the sustainable cap.
pub fn governor_degraded_secs() -> u64 {
    WS_DEGRADED_SECS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Direct avail read for the watchdog (wave 7): unlike `available_ram`, a
/// SUCCESSFUL query returning 0 is `Some(0)` — true exhaustion — not
/// conflated with query failure (`None`). Lock-free like `available_ram`
/// (one Win32 call / one /proc read, no shared state), kept separate so
/// the watchdog path touches no governor/window/latch state at all.
fn watchdog_avail() -> Option<u64> {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemStatus {
            len: u32,
            load: u32,
            total: u64,
            avail: u64,
            rest: [u64; 5],
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(m: *mut MemStatus) -> i32;
        }
        let mut m = MemStatus { len: size_of::<MemStatus>() as u32, load: 0, total: 0, avail: 0, rest: [0; 5] };
        if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 {
            return Some(m.avail);
        }
    }
    #[cfg(target_os = "linux")]
    {
        let t = std::fs::read_to_string("/proc/meminfo").ok()?;
        return t.lines().find_map(|l| l.strip_prefix("MemAvailable:")?.trim().strip_suffix("kB")?.trim().parse::<u64>().ok()).map(|k| k << 10);
    }
    #[allow(unreachable_code)]
    None
}

/// System-wide CURRENT pagefile-in-use bytes (the actual bytes paged out to
/// disk — the SSD-wear signal), or `None` where unmeasurable.
///
/// Wave 11 (permanent pagefile-thrash fix): the previous implementation used
/// `ullTotalPageFile − ullAvailPageFile`, which is the SYSTEM COMMIT CHARGE,
/// not pagefile usage — it grows on every `VirtualAlloc`/fault-in (working-set
/// establishment) with zero disk writes, which is why the growth trip false-
/// tripped three times and had to be gated to the saturation zone (leaving
/// genuine spill unobserved there). Windows `NtQuerySystemInformation` class 18
/// (`SystemPageFileInformation`) reports `TotalInUse` (pages actually paged
/// out to the pagefile) per pagefile — verified 6085 MiB vs WMI
/// `Win32_PageFileUsage.CurrentUsage` 6092 MiB and PeakUsage 21529 MiB exact
/// match on this box. That value ONLY grows when the memory manager WRITES to
/// disk, so it is a direct, false-positive-free disk-wear signal.
pub fn pagefile_current_bytes() -> Option<u64> {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct SystemPagefileInformation {
            next_entry_offset: u32,
            total_size: u32,
            total_in_use: u32,
            peak_usage: u32,
            page_file_name: [u8; 8],
        }
        #[link(name = "ntdll")]
        unsafe extern "system" {
            fn NtQuerySystemInformation(
                info_class: u32,
                buf: *mut std::ffi::c_void,
                len: u32,
                out_len: *mut u32,
            ) -> i32;
        }
        const SYSTEM_PAGEFILE_INFORMATION: u32 = 18;
        const STATUS_INFO_LENGTH_MISMATCH: i32 = 0xC0000004u32 as i32;
        const STATUS_BUFFER_TOO_SMALL: i32 = 0xC0000023u32 as i32;
        let mut cap: u32 = 4096;
        let mut stack = [0u8; 4096];
        let mut heap: Vec<u8> = Vec::new();
        loop {
            let mut out = 0u32;
            let st = unsafe {
                NtQuerySystemInformation(
                    SYSTEM_PAGEFILE_INFORMATION,
                    if cap as usize <= stack.len() { stack.as_mut_ptr() } else { heap.as_mut_ptr() } as *mut std::ffi::c_void,
                    cap,
                    &mut out,
                )
            };
            if st == 0 {
                let ptr = if cap as usize <= stack.len() { stack.as_ptr() } else { heap.as_ptr() };
                let mut total_in_use_pages = 0u64;
                let mut off = 0usize;
                while off + size_of::<SystemPagefileInformation>() <= out as usize {
                    let p = unsafe { &*(ptr.add(off) as *const SystemPagefileInformation) };
                    total_in_use_pages += p.total_in_use as u64;
                    if p.next_entry_offset == 0 { break; }
                    off += p.next_entry_offset as usize;
                }
                const PAGE_SIZE: u64 = 4096;
                return Some(total_in_use_pages * PAGE_SIZE);
            }
            if st != STATUS_INFO_LENGTH_MISMATCH && st != STATUS_BUFFER_TOO_SMALL {
                return None;
            }
            cap = if out > cap { out } else { cap.saturating_mul(2) };
            if cap > 1 << 20 { return None; }
            if cap as usize > stack.len() {
                if heap.len() < cap as usize { heap.resize(cap as usize, 0); }
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        let t = std::fs::read_to_string("/proc/meminfo").ok()?;
        let kb = |key: &str| t.lines().find_map(|l| l.strip_prefix(key)?.trim().strip_suffix("kB")?.trim().parse::<u64>().ok());
        if let (Some(total), Some(free)) = (kb("SwapTotal:"), kb("SwapFree:")) {
            return Some(total.saturating_sub(free) << 10);
        }
    }
    #[allow(unreachable_code)]
    None
}

const WD_POLL_MS: u64 = 100;
const WD_POLL_US: u64 = 100_000;
const WD_BURST_US: u64 = 300_000;
const WD_READ_PEAK_US: u64 = 1_000_000;
const WD_SUSTAINED_US: u64 = 2_000_000;
const WD_THRASH_US: u64 = 6_000_000;
const WD_READ_LONG_US: u64 = 10_000_000;
const WD_FAIL_US: u64 = 2_000_000;
const WD_HISTORY_POLLS: usize = 128;

const WD_SPILL_GROWTH_MAX: u64 = 96 << 20;
const WD_PAGEFILE_SUSTAINED_MAX: u64 = 192 << 20;
const WD_SPILL_ACUTE_2S: u64 = 768 << 20;
const WD_SPILL_ACUTE_6S: u64 = 1536 << 20;
const WD_WRITE_RATE_BPS: u64 = 1 << 20;
const WD_READ_SUSTAINED_BPS: u64 = 1500 << 20;
const WD_READ_PEAK_BPS: u64 = 2500 << 20;
const WD_READ_LONG_BPS: u64 = 1500 << 20;
const WD_READ_OPS_BPS: u64 = 5_000;
const WD_READ_OPS_ELEVATED_BPS: u64 = 4_000;
const WD_ENGINE_RANDOM_READ_MIN_BPS: u64 = 64 << 20;
const WD_ENGINE_EXTREME_READ_BPS: u64 = 1500 << 20;
const WD_LETTERS: [u8; 6] = [b'C', b'D', b'E', b'F', b'G', b'H'];
const WD_MAX_DISKS: usize = 6;
const _: () = assert!(WD_MAX_DISKS == WD_LETTERS.len());
const WD_DISK_SATURATED_BUSY_PCT: u64 = 95;
const WD_AVAIL_COLLAPSE_MAX: u64 = 1 << 30;
const WD_THRASH_TRIMS_MIN: u64 = 4;
const WD_THRASH_REBOUNDS_MIN: u64 = 3;
const WD_ENGINE_PROC_WRITE_MIN_BPS: u64 = 64 << 10;
const WD_C_SAT_WRITE_BPS: u64 = 256 << 20;
const WD_C_SAT_BURST_WRITE_BPS: u64 = 512 << 20;
const WD_C_READ_SAT_BPS: u64 = 512 << 20;

fn watchdog_disabled() -> bool {
    std::env::var("STRATA_WATCHDOG").ok().as_deref().map(str::trim) == Some("0")
}

#[derive(Clone, Copy, Default)]
struct PerDiskPoint {
    read: Option<u64>,
    write: Option<u64>,
    busy: Option<u64>,
    _read_ops: Option<u64>,
}

#[derive(Clone, Copy, Default)]
struct WdPoint {
    avail: Option<u64>,
    pf: Option<u64>,
    sys_read: Option<u64>,
    sys_write: Option<u64>,
    sys_busy: Option<u64>,
    sys_elapsed: Option<u64>,
    proc_read: Option<u64>,
    proc_read_ops: Option<u64>,
    proc_write: Option<u64>,
    top_write: u64,
    private_commit: u64,
    mat_bytes: u64,
    scratch_bytes: u64,
    tl_bytes: u64,
    exact_res: u64,
    matbuf_live: u64,
    trims: u64,
    shed: u64,
    rebounds: u64,
    disks: [PerDiskPoint; WD_MAX_DISKS],
    disk_letters: [u8; WD_MAX_DISKS],
}

#[derive(Clone)]
struct WdTrip {
    reason: &'static str,
    source: String,
}

fn wd_start_idx(hist: &std::collections::VecDeque<WdPoint>, window_us: u64) -> Option<(usize, u64)> {
    let back = hist.back()?;
    let now_e = back.sys_elapsed?;
    if hist.front().and_then(|p| p.sys_elapsed).is_some_and(|f| now_e > f) {
        let mut best: Option<(usize, u64)> = None;
        for (idx, p) in hist.iter().enumerate() {
            let Some(e) = p.sys_elapsed else { continue };
            if e > now_e { continue; }
            let span = now_e - e;
            if span >= window_us && best.map_or(true, |(_, b)| span < b) {
                best = Some((idx, span));
            }
        }
        return best;
    }
    let polls = ((window_us + WD_POLL_US - 1) / WD_POLL_US).max(1) as usize;
    if hist.len() > polls {
        Some((hist.len() - 1 - polls, polls as u64 * WD_POLL_US))
    } else {
        None
    }
}

fn wd_delta_us<F: Fn(&WdPoint) -> Option<u64>>(hist: &std::collections::VecDeque<WdPoint>, window_us: u64, f: F) -> Option<(u64, u64)> {
    let (idx, span) = wd_start_idx(hist, window_us)?;
    let now = f(hist.back()?)?;
    let then = f(&hist[idx])?;
    Some((now.saturating_sub(then), span))
}

fn wd_rate_exceeds_us<F: Fn(&WdPoint) -> Option<u64>>(hist: &std::collections::VecDeque<WdPoint>, window_us: u64, f: F, rate_bps: u64) -> bool {
    match wd_delta_us(hist, window_us, f) {
        Some((d, span)) if span > 0 => (d as u128) * 1_000_000 > (rate_bps as u128) * (span as u128),
        _ => false,
    }
}

fn wd_peak_delta_us<F: Fn(&WdPoint) -> Option<u64>>(hist: &std::collections::VecDeque<WdPoint>, window_us: u64, f: F) -> Option<(u64, u64)> {
    if hist.len() < 3 { return None; }
    let (idx, span) = wd_start_idx(hist, window_us)?;
    if hist[idx].sys_elapsed.is_none() || hist.get(idx.checked_sub(1)?).and_then(|p| p.sys_elapsed).is_none() { return None; }
    let now = f(hist.back()?)?;
    let then = f(&hist[idx])?;
    Some((now.saturating_sub(then), span))
}

fn wd_peak_rate_exceeds_us<F: Fn(&WdPoint) -> Option<u64>>(hist: &std::collections::VecDeque<WdPoint>, window_us: u64, f: F, rate_bps: u64) -> bool {
    match wd_peak_delta_us(hist, window_us, f) {
        Some((d, span)) if span > 0 => (d as u128) * 1_000_000 > (rate_bps as u128) * (span as u128),
        _ => false,
    }
}

fn wd_rate_mibps_us(delta: u64, span_us: u64) -> f64 {
    if span_us == 0 { 0.0 } else { delta as f64 / (span_us as f64 / 1_000_000.0) / (1 << 20) as f64 }
}

fn wd_window_rate<F: Fn(&WdPoint) -> Option<u64>>(hist: &std::collections::VecDeque<WdPoint>, window_us: u64, f: F) -> f64 {
    match wd_delta_us(hist, window_us, f) {
        Some((d, span)) => wd_rate_mibps_us(d, span),
        None => 0.0,
    }
}

fn wd_busy_pct<F: Fn(&WdPoint) -> Option<u64>>(hist: &std::collections::VecDeque<WdPoint>, window_us: u64, f: F) -> u64 {
    match wd_delta_us(hist, window_us, f) {
        Some((b, span)) if span > 0 => b.saturating_mul(100).saturating_div(span).min(100),
        _ => 0,
    }
}

fn wd_delta_at_us<F: Fn(&WdPoint) -> Option<u64>>(hist: &std::collections::VecDeque<WdPoint>, end: usize, window_us: u64, f: F) -> Option<(u64, u64)> {
    let back = hist.get(end)?;
    let now_e = back.sys_elapsed?;
    let now = f(back)?;
    for i in (0..end).rev() {
        let Some(p) = hist.get(i) else { continue };
        let Some(e) = p.sys_elapsed else { continue };
        if e > now_e { continue; }
        let span = now_e - e;
        if span >= window_us {
            let then = f(p)?;
            return Some((now.saturating_sub(then), span));
        }
    }
    None
}

fn wd_exceeds_at_us<F: Fn(&WdPoint) -> Option<u64>>(hist: &std::collections::VecDeque<WdPoint>, end: usize, window_us: u64, f: F, rate_bps: u64) -> bool {
    match wd_delta_at_us(hist, end, window_us, f) {
        Some((d, span)) if span > 0 => (d as u128) * 1_000_000 > (rate_bps as u128) * (span as u128),
        _ => false,
    }
}

fn wd_engine_write_burst(hist: &std::collections::VecDeque<WdPoint>) -> bool {
    let end = hist.len().saturating_sub(1);
    let proc_burst = wd_exceeds_at_us(hist, end, WD_BURST_US, |p| p.proc_write, WD_ENGINE_PROC_WRITE_MIN_BPS);
    let proc_sustained = wd_exceeds_at_us(hist, end, WD_SUSTAINED_US, |p| p.proc_write, WD_ENGINE_PROC_WRITE_MIN_BPS);
    proc_burst || proc_sustained
}

fn wd_engine_random_read_sig(hist: &std::collections::VecDeque<WdPoint>, window_us: u64, peak: bool) -> bool {
    let ops = |bps: u64| if peak {
        wd_peak_rate_exceeds_us(hist, window_us, |p| p.proc_read_ops, bps)
    } else {
        wd_rate_exceeds_us(hist, window_us, |p| p.proc_read_ops, bps)
    };
    let proc_read_mibps = if peak {
        wd_peak_delta_us(hist, window_us, |p| p.proc_read).map_or(0.0, |(d, span)| wd_rate_mibps_us(d, span))
    } else {
        wd_window_rate(hist, window_us, |p| p.proc_read)
    };
    (ops(WD_READ_OPS_BPS) && proc_read_mibps > (WD_ENGINE_RANDOM_READ_MIN_BPS >> 20) as f64)
        || (ops(WD_READ_OPS_ELEVATED_BPS) && proc_read_mibps > (WD_ENGINE_EXTREME_READ_BPS >> 20) as f64)
}

fn wd_streak_us(since: Option<std::time::Instant>, now: std::time::Instant) -> u64 {
    since.map_or(0, |t| now.duration_since(t).as_micros() as u64)
}

fn wd_saturated(avail: Option<u64>, floor: u64) -> bool {
    avail.is_some_and(|a| a < floor.saturating_add(1u64 << 30))
}

fn wd_near_floor(avail: Option<u64>, floor: u64) -> bool {
    avail.is_some_and(|a| a < floor.saturating_add(ANON_SATURATION_MARGIN))
}

#[cfg(windows)]
fn disk_models() -> &'static std::collections::HashMap<u8, String> {
    static MODELS: std::sync::OnceLock<std::collections::HashMap<u8, String>> = std::sync::OnceLock::new();
    MODELS.get_or_init(|| {
        use std::collections::HashMap;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn CreateFileW(name: *const u16, access: u32, share: u32, sec: *mut std::ffi::c_void, disp: u32, flags: u32, templ: *mut std::ffi::c_void) -> *mut std::ffi::c_void;
            fn DeviceIoControl(dev: *mut std::ffi::c_void, code: u32, inp: *const std::ffi::c_void, in_size: u32, outp: *mut std::ffi::c_void, out_size: u32, ret: *mut u32, ov: *mut std::ffi::c_void) -> i32;
            fn CloseHandle(h: *mut std::ffi::c_void) -> i32;
        }
        let mut m: HashMap<u8, String> = HashMap::new();
        for letter in WD_LETTERS {
            unsafe {
                let path: Vec<u16> = format!("\\\\.\\{}:", letter as char).encode_utf16().chain(std::iter::once(0)).collect();
                let h = CreateFileW(path.as_ptr(), 0, 0x0000_0003, std::ptr::null_mut(), 3, 0, std::ptr::null_mut());
                if h.is_null() || h == usize::MAX as *mut std::ffi::c_void { continue; }
                let mut buf = vec![0u8; 4096];
                let query: [u32; 3] = [0, 0, 0];
                let mut ret: u32 = 0;
                let ok = DeviceIoControl(h, 0x002D_1400, query.as_ptr() as *const std::ffi::c_void, std::mem::size_of_val(&query) as u32, buf.as_mut_ptr() as *mut std::ffi::c_void, buf.len() as u32, &mut ret, std::ptr::null_mut());
                CloseHandle(h);
                if ok == 0 || ret < 28 { continue; }
                let off = u32::from_ne_bytes(buf[16..20].try_into().unwrap_or([0; 4])) as usize;
                if off == 0 || off >= ret as usize { continue; }
                let mut end = off;
                while end < (ret as usize).min(buf.len()) && buf[end] != 0 { end += 1; }
                if let Ok(s) = std::str::from_utf8(&buf[off..end]) {
                    let s = s.trim();
                    if !s.is_empty() { m.insert(letter, s.to_string()); }
                }
            }
        }
        m
    })
}

#[cfg(not(windows))]
fn disk_models() -> &'static std::collections::HashMap<u8, String> {
    static MODELS: std::sync::OnceLock<std::collections::HashMap<u8, String>> = std::sync::OnceLock::new();
    MODELS.get_or_init(std::collections::HashMap::new)
}

fn disk_label(letter: u8) -> String {
    match disk_models().get(&letter) {
        Some(model) if !model.is_empty() => format!("{}: {}", letter as char, model),
        _ => format!("{}:", letter as char),
    }
}

fn wd_evaluate(hist: &std::collections::VecDeque<WdPoint>, floor: u64, fail_us: u64, unhealthy_us: u64, engine_active: bool) -> Option<WdTrip> {
    let trip = |reason: &'static str, source: &str| Some(WdTrip { reason, source: source.to_string() });
    if fail_us >= WD_FAIL_US { return trip("telemetry-unavailable", "RAM floor breach"); }
    if unhealthy_us >= WD_FAIL_US { return trip("ram-floor-breach", "RAM floor breach"); }
    let now = hist.back().copied().unwrap_or_default();
    let engine_burst = wd_engine_write_burst(hist);
    if wd_delta_us(hist, WD_SUSTAINED_US, |p| p.pf).is_some_and(|(d, _)| d > WD_SPILL_ACUTE_2S)
        || wd_delta_us(hist, WD_THRASH_US, |p| p.pf).is_some_and(|(d, _)| d > WD_SPILL_ACUTE_6S)
    {
        return trip("pagefile-spill", "acute pagefile spill");
    }
    if wd_near_floor(now.avail, floor) {
        if wd_delta_us(hist, WD_SUSTAINED_US, |p| p.pf).is_some_and(|(d, _)| d > WD_SPILL_GROWTH_MAX)
            || wd_delta_us(hist, WD_THRASH_US, |p| p.pf).is_some_and(|(d, _)| d > WD_PAGEFILE_SUSTAINED_MAX)
        {
            return trip("pagefile-spill", "pagefile spill");
        }
        let trims = wd_delta_us(hist, WD_THRASH_US, |p| Some(p.trims)).map_or(0, |(d, _)| d);
        let shed = wd_delta_us(hist, WD_THRASH_US, |p| Some(p.shed)).map_or(0, |(d, _)| d);
        let rebounds = wd_delta_us(hist, WD_THRASH_US, |p| Some(p.rebounds)).map_or(0, |(d, _)| d);
        if (trims >= WD_THRASH_TRIMS_MIN && shed < trims.saturating_mul(64 << 20))
            || rebounds >= WD_THRASH_REBOUNDS_MIN
        {
            return trip("anon-commit-thrash", "anon commit thrash");
        }
    }
    let busy_pct = wd_busy_pct(hist, WD_SUSTAINED_US, |p| p.sys_busy);
    if wd_near_floor(now.avail, floor) && busy_pct > WD_DISK_SATURATED_BUSY_PCT {
        return trip("disk-saturation", "disk saturation");
    }
    if wd_rate_exceeds_us(hist, WD_READ_LONG_US, |p| p.sys_read, WD_READ_LONG_BPS) {
        return trip("system-disk-read-storm", "system disk read storm");
    }
    if wd_rate_exceeds_us(hist, WD_SUSTAINED_US, |p| p.sys_read, WD_READ_SUSTAINED_BPS)
        && wd_engine_random_read_sig(hist, WD_SUSTAINED_US, false)
    {
        return trip("system-disk-read-storm", "system disk read storm");
    }
    if wd_peak_rate_exceeds_us(hist, WD_READ_PEAK_US, |p| p.sys_read, WD_READ_PEAK_BPS)
        && wd_engine_random_read_sig(hist, WD_READ_PEAK_US, true)
    {
        return trip("system-disk-read-storm", "system disk read storm");
    }
    for (slot, &letter) in now.disk_letters.iter().enumerate() {
        if letter == 0 { continue; }
        let saturated = wd_saturated(now.avail, floor);
        let near_floor = wd_near_floor(now.avail, floor);
        let sustained_gated = if letter == b'C' {
            saturated
        } else {
            saturated && (engine_active || near_floor)
        };
        let label = disk_label(letter);
        let dbusy = |w: u64| wd_busy_pct(hist, w, |p| p.disks[slot].busy);
        let b2 = dbusy(WD_SUSTAINED_US);
        if letter == b'C'
            && (saturated || wd_delta_us(hist, WD_SUSTAINED_US, |p| p.pf).is_some_and(|(d, _)| d > (1024 << 20)))
            && wd_rate_exceeds_us(hist, WD_SUSTAINED_US, |p| p.disks[slot].read, WD_C_READ_SAT_BPS)
            && b2 > WD_DISK_SATURATED_BUSY_PCT
        {
            let rate = wd_window_rate(hist, WD_SUSTAINED_US, |p| p.disks[slot].read);
            return Some(WdTrip { reason: "disk-saturation", source: format!("{} read-saturation {:.1} MiB/s/2s busy {}%", label, rate, b2.min(100)) });
        }
        if sustained_gated && b2 > WD_DISK_SATURATED_BUSY_PCT {
            return Some(WdTrip { reason: "disk-saturation", source: format!("{} busy-storm {}%", label, b2.min(100)) });
        }
        if letter == b'C'
            && wd_rate_exceeds_us(hist, WD_SUSTAINED_US, |p| p.disks[slot].write, WD_C_SAT_WRITE_BPS)
            && b2 > WD_DISK_SATURATED_BUSY_PCT
        {
            let rate = wd_window_rate(hist, WD_SUSTAINED_US, |p| p.disks[slot].write);
            return Some(WdTrip { reason: "c-write-saturation", source: format!("{} write-saturation {:.1} MiB/s/2s busy {}%", label, rate, b2.min(100)) });
        }
        if letter == b'C'
            && wd_peak_rate_exceeds_us(hist, WD_BURST_US, |p| p.disks[slot].write, WD_C_SAT_BURST_WRITE_BPS)
            && wd_peak_rate_exceeds_us(hist, WD_READ_PEAK_US, |p| p.disks[slot].write, WD_C_SAT_BURST_WRITE_BPS / 2)
            && dbusy(WD_BURST_US) > WD_DISK_SATURATED_BUSY_PCT
        {
            let rate = wd_window_rate(hist, WD_BURST_US, |p| p.disks[slot].write);
            return Some(WdTrip { reason: "c-write-saturation", source: format!("{} write-saturation(300ms-burst) {:.1} MiB/s busy {}%", label, rate, dbusy(WD_BURST_US).min(100)) });
        }
        if engine_burst && wd_rate_exceeds_us(hist, WD_SUSTAINED_US, |p| p.disks[slot].write, WD_WRITE_RATE_BPS) {
            let rate = wd_window_rate(hist, WD_SUSTAINED_US, |p| p.disks[slot].write);
            return Some(WdTrip { reason: "system-disk-write-storm", source: format!("{} write-storm {:.1} MiB/s/2s busy {}%", label, rate, b2.min(100)) });
        }
        if wd_rate_exceeds_us(hist, WD_SUSTAINED_US, |p| p.disks[slot].read, WD_READ_SUSTAINED_BPS)
            && wd_engine_random_read_sig(hist, WD_SUSTAINED_US, false)
        {
            let rate = wd_window_rate(hist, WD_SUSTAINED_US, |p| p.disks[slot].read);
            return Some(WdTrip { reason: "system-disk-read-storm", source: format!("{} read-storm {:.1} MiB/s busy {}%", label, rate, b2.min(100)) });
        }
        if engine_burst
            && wd_peak_rate_exceeds_us(hist, WD_BURST_US, |p| p.disks[slot].write, WD_WRITE_RATE_BPS)
            && wd_peak_rate_exceeds_us(hist, WD_READ_PEAK_US, |p| p.disks[slot].write, WD_WRITE_RATE_BPS / 2)
        {
            let rate = wd_window_rate(hist, WD_BURST_US, |p| p.disks[slot].write);
            return Some(WdTrip { reason: "system-disk-write-storm", source: format!("{} write-storm(300ms-burst) {:.1} MiB/s busy {}%", label, rate, dbusy(WD_BURST_US).min(100)) });
        }
        if wd_peak_rate_exceeds_us(hist, WD_READ_PEAK_US, |p| p.disks[slot].read, WD_READ_PEAK_BPS)
            && wd_engine_random_read_sig(hist, WD_READ_PEAK_US, true)
        {
            let rate = wd_window_rate(hist, WD_READ_PEAK_US, |p| p.disks[slot].read);
            return Some(WdTrip { reason: "system-disk-read-storm", source: format!("{} read-storm(1s-peak) {:.1} MiB/s busy {}%", label, rate, dbusy(WD_READ_PEAK_US).min(100)) });
        }
    }
    if engine_burst && wd_rate_exceeds_us(hist, WD_SUSTAINED_US, |p| p.sys_write, WD_WRITE_RATE_BPS) {
        let rate = wd_window_rate(hist, WD_SUSTAINED_US, |p| p.sys_write);
        return Some(WdTrip { reason: "system-disk-write-storm", source: format!("system disk write-storm {:.1} MiB/s/2s", rate) });
    }
    if engine_burst
        && wd_peak_rate_exceeds_us(hist, WD_BURST_US, |p| p.sys_write, WD_WRITE_RATE_BPS)
        && wd_peak_rate_exceeds_us(hist, WD_READ_PEAK_US, |p| p.sys_write, WD_WRITE_RATE_BPS / 2)
    {
        let rate = wd_window_rate(hist, WD_BURST_US, |p| p.sys_write);
        return Some(WdTrip { reason: "system-disk-write-storm", source: format!("system disk write-storm(300ms-burst) {:.1} MiB/s", rate) });
    }
    let avail_drop = match (now.avail, wd_start_idx(hist, WD_SUSTAINED_US).and_then(|(i, _)| hist.get(i)).and_then(|p| p.avail)) {
        (Some(a), Some(t)) => t.saturating_sub(a),
        _ => 0,
    };
    if wd_near_floor(now.avail, floor) && avail_drop > WD_AVAIL_COLLAPSE_MAX {
        return trip("ram-collapse", "RAM floor breach");
    }
    None
}

fn wd_trip_report(trip: WdTrip, hist: &std::collections::VecDeque<WdPoint>, floor_mb: u64, uptime_s: u64) -> String {
    let now = hist.back().copied().unwrap_or_default();
    let sys_read = wd_window_rate(hist, WD_SUSTAINED_US, |p| p.sys_read);
    let sys_write = wd_window_rate(hist, WD_SUSTAINED_US, |p| p.sys_write);
    let peak_read = wd_window_rate(hist, WD_READ_PEAK_US, |p| p.sys_read);
    let burst_write = wd_window_rate(hist, WD_BURST_US, |p| p.sys_write);
    let proc_read = wd_window_rate(hist, WD_SUSTAINED_US, |p| p.proc_read);
    let proc_write = wd_window_rate(hist, WD_SUSTAINED_US, |p| p.proc_write);
    let proc_ops = match wd_delta_us(hist, WD_SUSTAINED_US, |p| p.proc_read_ops) {
        Some((d, span)) if span > 0 => d as f64 / (span as f64 / 1_000_000.0),
        _ => 0.0,
    };
    let busy_pct = wd_busy_pct(hist, WD_SUSTAINED_US, |p| p.sys_busy).min(100);
    let pf_delta_2s = wd_delta_us(hist, WD_SUSTAINED_US, |p| p.pf).map_or(0, |(d, _)| d) >> 20;
    let pf_delta_6s = wd_delta_us(hist, WD_THRASH_US, |p| p.pf).map_or(0, |(d, _)| d) >> 20;
    let avail_delta_2s = match (now.avail, wd_start_idx(hist, WD_SUSTAINED_US).and_then(|(i, _)| hist.get(i)).and_then(|p| p.avail)) {
        (Some(a), Some(t)) => t.saturating_sub(a) >> 20,
        _ => 0,
    };
    let commit_delta_6s = wd_delta_us(hist, WD_THRASH_US, |p| Some(p.private_commit)).map_or(0, |(d, _)| d) >> 20;
    let mat_delta_6s = wd_delta_us(hist, WD_THRASH_US, |p| Some(p.mat_bytes)).map_or(0, |(d, _)| d) >> 20;
    let scratch_delta_6s = wd_delta_us(hist, WD_THRASH_US, |p| Some(p.scratch_bytes)).map_or(0, |(d, _)| d) >> 20;
    let tl_delta_6s = wd_delta_us(hist, WD_THRASH_US, |p| Some(p.tl_bytes)).map_or(0, |(d, _)| d) >> 20;
    let exact_delta_6s = wd_delta_us(hist, WD_THRASH_US, |p| Some(p.exact_res)).map_or(0, |(d, _)| d) >> 20;
    let (scratch_hits, scratch_misses, scratch_dropped, _matbuf_live_now) = crate::klsb::packed::scratch_stats();
    let trims_6s = wd_delta_us(hist, WD_THRASH_US, |p| Some(p.trims)).map_or(0, |(d, _)| d);
    let shed_per_trim = if trims_6s > 0 { (wd_delta_us(hist, WD_THRASH_US, |p| Some(p.shed)).map_or(0, |(d, _)| d) >> 20) / trims_6s } else { 0 };
    let rebounds_6s = wd_delta_us(hist, WD_THRASH_US, |p| Some(p.rebounds)).map_or(0, |(d, _)| d);
    let mut disks_seg = String::new();
    for (slot, &letter) in now.disk_letters.iter().enumerate() {
        if letter == 0 { continue; }
        let dr = wd_window_rate(hist, WD_SUSTAINED_US, |p| p.disks[slot].read);
        let dw = wd_window_rate(hist, WD_SUSTAINED_US, |p| p.disks[slot].write);
        let wb = wd_window_rate(hist, WD_BURST_US, |p| p.disks[slot].write);
        let db = wd_busy_pct(hist, WD_SUSTAINED_US, |p| p.disks[slot].busy).min(100);
        let cumw = now.disks[slot].write.unwrap_or(0) >> 20;
        disks_seg.push_str(&format!("{}: r={:.1} w={:.1} busy={}% cumW={}MiB wb300={:.1} ", letter as char, dr, dw, db, cumw, wb));
    }
    let disks_seg = disks_seg.trim_end().to_string();
    let (top_name, top_bps) = top_writer();
    let top_mibps = if wd_start_idx(hist, WD_SUSTAINED_US).is_some() {
        wd_window_rate(hist, WD_SUSTAINED_US, |p| Some(p.top_write))
    } else {
        top_bps as f64 / (1 << 20) as f64
    };
    let self_share = if sys_write > 0.0 { (proc_write / sys_write * 100.0).min(999.0) } else { 0.0 };
    let top_share = if sys_write > 0.0 { (top_mibps / sys_write * 100.0).min(999.0) } else { 0.0 };
    let cap_mibps = WD_WRITE_RATE_BPS as f64 / (1 << 20) as f64;
    let ext_note = if !wd_engine_write_burst(hist) && (sys_write > cap_mibps || burst_write > cap_mibps) {
        let suffix = if trip.reason == "c-write-saturation" { "systemic C: write-saturation abort" } else { "no write-storm abort" };
        format!(", external-only-write={:.1} MiB/s ({})", burst_write.max(sys_write), suffix)
    } else {
        String::new()
    };
    let (tier_fb, tier_loads, tier_skips, tier_rereads, tier_pvm) = crate::klsb::packed::fault_stats();
    let xs = crate::klsb::experts::exact_cache_stats();
    format!(
        "*** RAM WATCHDOG TRIP [{}] — DOMINANT SOURCE: {} | sys-disk read={:.1} MiB/s write={:.1} MiB/s busy={}% 1s-peak-read={:.1} MiB/s 300ms-burst-write={:.1} MiB/s | RAM avail={} MiB floor={} MiB (2s drop={} MiB) | pagefile-in-use={} MiB (2s +{} MiB, 6s +{} MiB) | process read={:.1} MiB/s ({:.0} ops/s) write={:.1} MiB/s private-commit={} MiB (6s +{} MiB) | writers self={:.1} MiB/s ({:.0}%) top-ext {} {:.1} MiB/s ({:.0}%, process-global not per-disk{}) | governor trims={} shed={} MiB/trim rebounds={} | pressure-evict calls={} freed={}MiB | tier fb={} loads={} skips={} rereads={} pvm={} | exact hits={} misses={} evict={} adm={} preloads={} res={}MiB | anon-slots matrix-live={}MiB (+{}MiB/6s) scratch-pool={}MiB (+{}MiB/6s) tl={}MiB (+{}MiB/6s) exact-res-delta={}MiB matbuf-live={}MiB scratch hits={} misses={} dropped={}MiB | disks: {} | uptime={}s | STRATA_WATCHDOG=0 disables | EXIT-3 REPORT",
        trip.reason, trip.source, sys_read, sys_write, busy_pct, peak_read, burst_write,
        now.avail.unwrap_or(0) >> 20, floor_mb, avail_delta_2s,
        now.pf.unwrap_or(0) >> 20, pf_delta_2s, pf_delta_6s,
        proc_read, proc_ops, proc_write, now.private_commit >> 20, commit_delta_6s, proc_write, self_share, top_name, top_mibps, top_share, ext_note,
        trims_6s, shed_per_trim, rebounds_6s,
        PRESSURE_EVICT_CALLS.load(std::sync::atomic::Ordering::Relaxed),
        PRESSURE_EVICT_BYTES.load(std::sync::atomic::Ordering::Relaxed) >> 20,
        tier_fb, tier_loads, tier_skips, tier_rereads, tier_pvm,
        xs.hits, xs.misses, xs.evictions, xs.admissions, xs.preloads, xs.resident_bytes >> 20,
        now.mat_bytes >> 20, mat_delta_6s, now.scratch_bytes >> 20, scratch_delta_6s,
        now.tl_bytes >> 20, tl_delta_6s, exact_delta_6s, now.matbuf_live >> 20,
        scratch_hits, scratch_misses, scratch_dropped >> 20,
        disks_seg, uptime_s,
    )
}

#[cfg(windows)]
fn process_io_detail() -> Option<(u64, u64, u64)> {
    #[repr(C)]
    struct IoCounters {
        read_ops: u64,
        write_ops: u64,
        other_ops: u64,
        read_bytes: u64,
        write_bytes: u64,
        other_bytes: u64,
    }
    unsafe extern "system" {
        fn GetProcessIoCounters(process: *mut std::ffi::c_void, counters: *mut IoCounters) -> i32;
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
    }
    let mut c = IoCounters { read_ops: 0, write_ops: 0, other_ops: 0, read_bytes: 0, write_bytes: 0, other_bytes: 0 };
    unsafe {
        if GetProcessIoCounters(GetCurrentProcess(), &mut c) != 0 {
            Some((c.read_bytes, c.read_ops, c.write_bytes))
        } else {
            None
        }
    }
}

#[cfg(not(windows))]
fn process_io_detail() -> Option<(u64, u64, u64)> {
    None
}

#[cfg(windows)]
fn system_disk_sample() -> Option<((u64, u64, u64, u64), Vec<(u8, f64, f64, f64, f64)>)> {
    use std::sync::{Mutex, OnceLock};
    struct Pdh {
        query: *mut std::ffi::c_void,
        read: *mut std::ffi::c_void,
        write: *mut std::ffi::c_void,
        busy: *mut std::ffi::c_void,
        disks: Vec<(u8, *mut std::ffi::c_void, *mut std::ffi::c_void, *mut std::ffi::c_void, *mut std::ffi::c_void)>,
    }
    unsafe impl Send for Pdh {}
    unsafe impl Sync for Pdh {}
    #[link(name = "pdh")]
    unsafe extern "system" {
        fn PdhOpenQueryW(source: *const u16, user: usize, query: *mut *mut std::ffi::c_void) -> i32;
        fn PdhAddEnglishCounterW(query: *mut std::ffi::c_void, path: *const u16, user: usize, counter: *mut *mut std::ffi::c_void) -> i32;
        fn PdhCollectQueryData(query: *mut std::ffi::c_void) -> i32;
        fn PdhGetFormattedCounterValue(counter: *mut std::ffi::c_void, format: u32, ty: *mut u32, value: *mut [u64; 2]) -> i32;
    }
    fn wide(s: &str) -> Vec<u16> { s.encode_utf16().chain(std::iter::once(0)).collect() }
    static PDH: OnceLock<Mutex<Option<Pdh>>> = OnceLock::new();
    static LAST_COLLECT: OnceLock<Mutex<Option<std::time::Instant>>> = OnceLock::new();
    let mut guard = PDH.get_or_init(|| Mutex::new(None)).lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        let mut q: *mut std::ffi::c_void = std::ptr::null_mut();
        unsafe {
            if PdhOpenQueryW(std::ptr::null(), 0, &mut q) != 0 { return None; }
            let mut p = Pdh { query: q, read: std::ptr::null_mut(), write: std::ptr::null_mut(), busy: std::ptr::null_mut(), disks: Vec::new() };
            let paths = [
                (wide(r"\PhysicalDisk(_Total)\Disk Read Bytes/sec"), &mut p.read),
                (wide(r"\PhysicalDisk(_Total)\Disk Write Bytes/sec"), &mut p.write),
                (wide(r"\PhysicalDisk(_Total)\% Disk Time"), &mut p.busy),
            ];
            for (path, out) in paths {
                if PdhAddEnglishCounterW(q, path.as_ptr(), 0, out) != 0 { return None; }
            }
            // Letter-major enumeration (C:/D:/E: first, every index tried).
            // `PdhAddEnglishCounterW` does NOT validate instance existence —
            // it succeeds for e.g. "0 C:" when C: is disk 2, and the failure
            // only surfaces at format time — so binding the first added
            // candidate per letter deadens every letter not on disk 0
            // (observed: only D: ever reported). Keep ALL candidates and
            // bind, per poll, the first whose values actually format.
            for letter in WD_LETTERS {
                for inst in (0..16u32).map(|idx| format!("{} {}:", idx, letter as char))
                    .chain(std::iter::once(format!("{}:", letter as char)))
                {
                    let mut dr = std::ptr::null_mut();
                    let mut dw = std::ptr::null_mut();
                    let mut db = std::ptr::null_mut();
                    let mut dop = std::ptr::null_mut();
                    let pr = wide(&format!(r"\PhysicalDisk({})\Disk Read Bytes/sec", inst));
                    let pw = wide(&format!(r"\PhysicalDisk({})\Disk Write Bytes/sec", inst));
                    let pb = wide(&format!(r"\PhysicalDisk({})\% Disk Time", inst));
                    let po = wide(&format!(r"\PhysicalDisk({})\Disk Reads/sec", inst));
                    if PdhAddEnglishCounterW(q, pr.as_ptr(), 0, &mut dr) == 0
                        && PdhAddEnglishCounterW(q, pw.as_ptr(), 0, &mut dw) == 0
                        && PdhAddEnglishCounterW(q, pb.as_ptr(), 0, &mut db) == 0
                        && PdhAddEnglishCounterW(q, po.as_ptr(), 0, &mut dop) == 0
                    {
                        p.disks.push((letter, dr, dw, db, dop));
                    }
                }
            }
            p.disks.sort_by_key(|(l, _, _, _, _)| *l);
            *guard = Some(p);
            let q = guard.as_ref().unwrap().query;
            if PdhCollectQueryData(q) != 0 { *guard = None; return None; }
        }
        *LAST_COLLECT.get_or_init(|| Mutex::new(None)).lock().unwrap_or_else(|e| e.into_inner()) = Some(std::time::Instant::now());
        return None;
    }
    let p = guard.as_ref()?;
    // Measured collect interval: PDH rates are averaged over the interval
    // since the previous collect, so crediting a fixed 500 ms per poll
    // undercounts cumulatives whenever the poll thread is delayed (decode
    // saturates every core) — exactly when storms peak. Scale by real dt
    // (clamped against clock jumps); identical math at the nominal cadence.
    let dt_us: u64 = {
        let now = std::time::Instant::now();
        let mut last = LAST_COLLECT.get_or_init(|| Mutex::new(None)).lock().unwrap_or_else(|e| e.into_inner());
        let dt = last.map_or(WD_POLL_US, |t| now.duration_since(t).as_micros() as u64);
        *last = Some(now);
        dt.clamp(50_000, 30_000_000)
    };
    unsafe {
        if PdhCollectQueryData(p.query) != 0 { return None; }
        let val = |c: *mut std::ffi::c_void| -> Option<f64> {
            let mut v = [0u64; 2];
            if PdhGetFormattedCounterValue(c, 0x00000200, std::ptr::null_mut(), &mut v) != 0 { return None; }
            Some(f64::from_bits(v[1]))
        };
        let r = val(p.read)?;
        let w = val(p.write)?;
        let b = val(p.busy)?;
        let mut per: Vec<(u8, f64, f64, f64, f64)> = Vec::new();
        for &(letter, cr, cw, cb, co) in &p.disks {
            if per.iter().any(|(l, _, _, _, _)| *l == letter) { continue; }
            if let (Some(rd), Some(wd), Some(bd), Some(od)) = (val(cr), val(cw), val(cb), val(co)) {
                per.push((letter, rd.max(0.0), wd.max(0.0), bd.max(0.0).min(100.0), od.max(0.0)));
            }
        }
        let busy_scaled = (b.max(0.0).min(100.0) * dt_us as f64 / 100.0) as u64;
        Some(((r.max(0.0) as u64, w.max(0.0) as u64, busy_scaled, dt_us), per))
    }
}

#[cfg(windows)]
fn system_disk_io_counters() -> Option<(u64, u64, u64, u64)> {
    system_disk_sample().map(|(t, _)| t)
}

static TOP_WRITER_BPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TOP_WRITE_CUM_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TOP_WRITER_NAME: std::sync::OnceLock<std::sync::Mutex<String>> = std::sync::OnceLock::new();

fn top_writer() -> (String, u64) {
    let name = TOP_WRITER_NAME.get_or_init(|| std::sync::Mutex::new("unknown".to_string())).lock().unwrap_or_else(|e| e.into_inner()).clone();
    (name, TOP_WRITER_BPS.load(std::sync::atomic::Ordering::Relaxed))
}

fn top_writer_cum_bytes() -> u64 {
    TOP_WRITE_CUM_BYTES.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(windows)]
fn wd_top_writer_base_name(inst: &str) -> String {
    let base = inst.split('#').next().unwrap_or(inst);
    let trimmed = if base.len() >= 4 && base.as_bytes()[base.len() - 4..].eq_ignore_ascii_case(b".exe") {
        &base[..base.len() - 4]
    } else {
        base
    };
    trimmed.chars().take(64).collect()
}

#[cfg(windows)]
fn wd_top_writer_record(name: String, val: f64, dt_us: u64) {
    use std::sync::Mutex;
    TOP_WRITER_BPS.store(val as u64, std::sync::atomic::Ordering::Relaxed);
    TOP_WRITE_CUM_BYTES.fetch_add((val * dt_us as f64 / 1_000_000.0) as u64, std::sync::atomic::Ordering::Relaxed);
    let lock = TOP_WRITER_NAME.get_or_init(|| Mutex::new("unknown".to_string()));
    let mut slot = lock.lock().unwrap_or_else(|e| e.into_inner());
    *slot = name;
}

#[cfg(windows)]
fn top_writer_sample() {
    use std::sync::{Mutex, OnceLock};
    struct ProcPdh {
        query: *mut std::ffi::c_void,
        counters: Vec<(String, *mut std::ffi::c_void)>,
    }
    unsafe impl Send for ProcPdh {}
    unsafe impl Sync for ProcPdh {}
    #[link(name = "pdh")]
    unsafe extern "system" {
        fn PdhOpenQueryW(source: *const u16, user: usize, query: *mut *mut std::ffi::c_void) -> i32;
        fn PdhCloseQuery(query: *mut std::ffi::c_void) -> i32;
        fn PdhAddEnglishCounterW(query: *mut std::ffi::c_void, path: *const u16, user: usize, counter: *mut *mut std::ffi::c_void) -> i32;
        fn PdhExpandWildCardPathW(source: *const u16, wildcard: *const u16, buffer: *mut u16, length: *mut u32, flags: u32) -> i32;
        fn PdhCollectQueryData(query: *mut std::ffi::c_void) -> i32;
        fn PdhGetFormattedCounterValue(counter: *mut std::ffi::c_void, format: u32, ty: *mut u32, value: *mut [u64; 2]) -> i32;
    }
    fn wide(s: &str) -> Vec<u16> { s.encode_utf16().chain(std::iter::once(0)).collect() }
    static PDH_PROC: OnceLock<Mutex<Option<ProcPdh>>> = OnceLock::new();
    static LAST_TOP_SAMPLE: OnceLock<Mutex<Option<std::time::Instant>>> = OnceLock::new();
    let mut guard = PDH_PROC.get_or_init(|| Mutex::new(None)).lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        let mut q: *mut std::ffi::c_void = std::ptr::null_mut();
        unsafe {
            if PdhOpenQueryW(std::ptr::null(), 0, &mut q) != 0 { top_writer_sample_iocounters(); return; }
            let wild = wide(r"\Process(*)\IO Write Bytes/sec");
            let mut cap: u32 = 4096;
            let mut buf: Vec<u16> = vec![0u16; cap as usize];
            let mut len: u32 = cap;
            let more_data = 0x800007D2u32 as i32;
            let mut rc = PdhExpandWildCardPathW(std::ptr::null(), wild.as_ptr(), buf.as_mut_ptr(), &mut len, 0);
            for _ in 0..3 {
                if rc != more_data { break; }
                cap = len.max(4096).saturating_add(256);
                if cap > 1 << 20 { break; }
                buf.resize(cap as usize, 0);
                len = cap;
                rc = PdhExpandWildCardPathW(std::ptr::null(), wild.as_ptr(), buf.as_mut_ptr(), &mut len, 0);
            }
            if rc != 0 {
                PdhCloseQuery(q);
                top_writer_sample_iocounters();
                return;
            }
            let mut counters: Vec<(String, *mut std::ffi::c_void)> = Vec::new();
            let mut off = 0usize;
            while off + 1 < buf.len() && buf[off] != 0 {
                let end = buf[off..].iter().position(|&c| c == 0).map(|p| off + p).unwrap_or(buf.len());
                if let Ok(s) = String::from_utf16(&buf[off..end]) {
                    if let Some(open) = s.find('(') && let Some(close) = s[open..].find(')') {
                        let inst = &s[open + 1..open + close];
                        if inst != "_Total" && !inst.is_empty() {
                            let path: Vec<u16> = s.encode_utf16().chain(std::iter::once(0)).collect();
                            let mut c: *mut std::ffi::c_void = std::ptr::null_mut();
                            if PdhAddEnglishCounterW(q, path.as_ptr(), 0, &mut c) == 0 && !c.is_null() {
                                counters.push((wd_top_writer_base_name(inst), c));
                                if counters.len() >= 512 { break; }
                            }
                        }
                    }
                }
                off = end + 1;
            }
            if counters.is_empty() {
                PdhCloseQuery(q);
                top_writer_sample_iocounters();
                return;
            }
            if PdhCollectQueryData(q) != 0 {
                PdhCloseQuery(q);
                top_writer_sample_iocounters();
                return;
            }
            *LAST_TOP_SAMPLE.get_or_init(|| Mutex::new(None)).lock().unwrap_or_else(|e| e.into_inner()) = Some(std::time::Instant::now());
            *guard = Some(ProcPdh { query: q, counters });
        }
    }
    let p = match guard.as_ref() { Some(p) => p, None => { top_writer_sample_iocounters(); return; } };
    let dt_us: u64 = {
        let now = std::time::Instant::now();
        let mut last = LAST_TOP_SAMPLE.get_or_init(|| Mutex::new(None)).lock().unwrap_or_else(|e| e.into_inner());
        let dt = last.map_or(WD_POLL_US * 10, |t| now.duration_since(t).as_micros() as u64);
        *last = Some(now);
        dt.clamp(50_000, 30_000_000)
    };
    let mut top: Option<(String, f64)> = None;
    unsafe {
        if PdhCollectQueryData(p.query) == 0 {
            let mut agg: std::collections::HashMap<String, f64> = std::collections::HashMap::new();
            for (name, c) in &p.counters {
                let mut v = [0u64; 2];
                if PdhGetFormattedCounterValue(*c, 0x00000200, std::ptr::null_mut(), &mut v) != 0 { continue; }
                let val = f64::from_bits(v[1]).max(0.0);
                if val > 0.0 { *agg.entry(name.clone()).or_insert(0.0) += val; }
            }
            top = agg.into_iter().max_by(|a, b| a.1.total_cmp(&b.1));
        }
    }
    if let Some((name, val)) = top && val > 0.0 {
        wd_top_writer_record(name, val, dt_us);
    } else {
        top_writer_sample_iocounters();
    }
}

#[cfg(windows)]
fn top_writer_sample_iocounters() {
    use std::sync::{Mutex, OnceLock};
    #[repr(C)]
    #[derive(Default)]
    struct IoCounters {
        read_ops: u64, write_ops: u64, other_ops: u64,
        read_bytes: u64, write_bytes: u64, other_bytes: u64,
    }
    #[repr(C)]
    struct ProcessEntry32W {
        dwSize: u32, cnt_usage: u32, th32_process_id: u32, th32_default_heap_id: usize,
        th32_module_id: u32, cnt_threads: u32, th32_parent_process_id: u32,
        pc_pri_class_base: i32, dw_flags: u32, sz_exe_file: [u16; 260],
    }
    unsafe extern "system" {
        fn CreateToolhelp32Snapshot(dw_flags: u32, th32_process_id: u32) -> *mut std::ffi::c_void;
        fn Process32FirstW(snapshot: *mut std::ffi::c_void, entry: *mut ProcessEntry32W) -> i32;
        fn Process32NextW(snapshot: *mut std::ffi::c_void, entry: *mut ProcessEntry32W) -> i32;
        fn OpenProcess(desired_access: u32, inherit: i32, process_id: u32) -> *mut std::ffi::c_void;
        fn GetProcessIoCounters(process: *mut std::ffi::c_void, counters: *mut IoCounters) -> i32;
        fn GetCurrentProcessId() -> u32;
        fn CloseHandle(handle: *mut std::ffi::c_void) -> i32;
    }
    static PREV: OnceLock<Mutex<std::collections::HashMap<u32, (String, u64)>>> = OnceLock::new();
    static LAST: OnceLock<Mutex<Option<std::time::Instant>>> = OnceLock::new();
    let now = std::time::Instant::now();
    let dt_us: u64 = {
        let mut last = LAST.get_or_init(|| Mutex::new(None)).lock().unwrap_or_else(|e| e.into_inner());
        let dt = last.map_or(WD_POLL_US * 10, |t| now.duration_since(t).as_micros() as u64);
        *last = Some(now);
        dt.clamp(50_000, 30_000_000)
    };
    let mut prev = PREV.get_or_init(|| Mutex::new(std::collections::HashMap::new())).lock().unwrap_or_else(|e| e.into_inner());
    let mut agg: std::collections::HashMap<String, f64> = std::collections::HashMap::new();
    let mut live: std::collections::HashMap<u32, (String, u64)> = std::collections::HashMap::new();
    unsafe {
        let self_pid = GetCurrentProcessId();
        let snap = CreateToolhelp32Snapshot(2, 0);
        if snap.is_null() || snap as isize == -1 { return; }
        let mut e = ProcessEntry32W {
            dwSize: std::mem::size_of::<ProcessEntry32W>() as u32,
            cnt_usage: 0, th32_process_id: 0, th32_default_heap_id: 0,
            th32_module_id: 0, cnt_threads: 0, th32_parent_process_id: 0,
            pc_pri_class_base: 0, dw_flags: 0, sz_exe_file: [0; 260],
        };
        if Process32FirstW(snap, &mut e) != 0 {
            loop {
                let pid = e.th32_process_id;
                let nul = e.sz_exe_file.iter().position(|&c| c == 0).unwrap_or(260);
                let name = wd_top_writer_base_name(&String::from_utf16_lossy(&e.sz_exe_file[..nul]));
                let h = OpenProcess(0x1000, 0, pid);
                if !h.is_null() {
                    let mut io = IoCounters::default();
                    if GetProcessIoCounters(h, &mut io) != 0 {
                        live.insert(pid, (name.clone(), io.write_bytes));
                        if pid != self_pid {
                            if let Some((_, before)) = prev.get(&pid) {
                                let d = io.write_bytes.saturating_sub(*before);
                                if d > 0 { *agg.entry(name).or_insert(0.0) += d as f64 * 1_000_000.0 / dt_us as f64; }
                            }
                        }
                    }
                    CloseHandle(h);
                }
                if Process32NextW(snap, &mut e) == 0 { break; }
            }
        }
        CloseHandle(snap);
    }
    *prev = live;
    if let Some((name, val)) = agg.into_iter().max_by(|a, b| a.1.total_cmp(&b.1)) && val > 0.0 {
        wd_top_writer_record(name, val, dt_us);
    }
}

#[cfg(not(windows))]
fn top_writer_sample() {}

#[cfg(not(windows))]
fn system_disk_sample() -> Option<((u64, u64, u64, u64), Vec<(u8, f64, f64, f64, f64)>)> {
    None
}

#[cfg(not(windows))]
fn system_disk_io_counters() -> Option<(u64, u64, u64, u64)> {
    None
}

pub fn standalone_watchdog_floor_mb() -> u64 {
    std::env::var("STRATA_RAM_FLOOR_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(512).clamp(512, 16384)
}

pub fn run_standalone_watchdog() {
    static STOP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if watchdog_disabled() {
        eprintln!("*** RAM WATCHDOG DISABLED (STRATA_WATCHDOG=0) — disk UNPROTECTED");
        return;
    }
    spawn_ram_watchdog_with_floor(standalone_watchdog_floor_mb());
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn SetConsoleCtrlHandler(handler: Option<extern "system" fn(u32) -> i32>, add: i32) -> i32;
        }
        extern "system" fn h(ctrl: u32) -> i32 {
            if matches!(ctrl, 0 | 1 | 2 | 5 | 6) {
                STOP.store(true, std::sync::atomic::Ordering::Relaxed);
                1
            } else {
                0
            }
        }
        unsafe { let _ = SetConsoleCtrlHandler(Some(h), 1); }
    }
    #[cfg(unix)]
    {
        extern "C" fn h(_: i32) { STOP.store(true, std::sync::atomic::Ordering::Relaxed); }
        unsafe extern "C" { fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize; }
        unsafe { signal(2, h); }
        unsafe { signal(15, h); }
    }
    while !STOP.load(std::sync::atomic::Ordering::Relaxed) {
        std::thread::sleep(std::time::Duration::from_millis(200));
    }
    eprintln!("RAM watchdog: stopped");
}

static WATCHDOG_SPAWNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static WATCHDOG_THREAD_SPAWNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WATCHDOG_PANIC_RECOVERIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn watchdog_spawned() -> bool {
    WATCHDOG_SPAWNED.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn watchdog_thread_spawn_count() -> u64 {
    WATCHDOG_THREAD_SPAWNS.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn watchdog_panic_recoveries() -> u64 {
    WATCHDOG_PANIC_RECOVERIES.load(std::sync::atomic::Ordering::Relaxed)
}

fn wd_try_claim_watchdog(flag: &std::sync::atomic::AtomicBool) -> bool {
    !flag.swap(true, std::sync::atomic::Ordering::Relaxed)
}

struct WdSpawnGuard;

impl Drop for WdSpawnGuard {
    fn drop(&mut self) {
        WATCHDOG_SPAWNED.store(false, std::sync::atomic::Ordering::Relaxed);
    }
}

fn wd_guarded_poll<F: FnOnce() -> (Option<WdTrip>, bool)>(bad_since: &mut Option<std::time::Instant>, now: std::time::Instant, body: F) -> Option<WdTrip> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(body)) {
        Ok((trip, evaluate_ok)) => {
            if evaluate_ok {
                *bad_since = None;
                trip
            } else {
                if bad_since.is_none() { *bad_since = Some(now); }
                if wd_streak_us(*bad_since, now) >= WD_FAIL_US {
                    Some(WdTrip { reason: "telemetry-unavailable", source: "RAM floor breach".to_string() })
                } else {
                    trip
                }
            }
        }
        Err(_) => {
            WATCHDOG_PANIC_RECOVERIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if bad_since.is_none() { *bad_since = Some(now); }
            eprintln!("RAM watchdog: poll panicked (bad for {} us of {}); watchdog thread continues polling", wd_streak_us(*bad_since, now), WD_FAIL_US);
            if wd_streak_us(*bad_since, now) >= WD_FAIL_US {
                Some(WdTrip { reason: "telemetry-unavailable", source: "RAM floor breach".to_string() })
            } else {
                None
            }
        }
    }
}

pub fn spawn_ram_watchdog_standalone() {
    spawn_ram_watchdog_with_floor(standalone_watchdog_floor_mb());
}

pub fn spawn_ram_watchdog() {
    spawn_ram_watchdog_with_floor(watchdog_floor_mb());
}

fn wd_worker_loop(floor_mb: u64, floor_bytes: u64) {
        #[cfg(windows)]
        {
            // Best-effort priority bump: decode saturates every core, and a
            // starved poll stretches every rate window. THREAD_PRIORITY_HIGHEST
            // keeps the trip-critical path ahead of compute and IO workers;
            // failure ignored.
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn GetCurrentThread() -> *mut std::ffi::c_void;
                fn SetThreadPriority(thread: *mut std::ffi::c_void, priority: i32) -> i32;
            }
            unsafe { let _ = SetThreadPriority(GetCurrentThread(), 2); }
        }
        let started = std::time::Instant::now();
        let mut unhealthy_since: Option<std::time::Instant> = None;
        let mut fail_since: Option<std::time::Instant> = None;
        #[cfg(windows)]
        let (mut disk_none_since, mut disk_empty_since, mut disk_missing_since): (Option<std::time::Instant>, Option<std::time::Instant>, Option<std::time::Instant>) = (None, None, None);
        let mut panic_since: Option<std::time::Instant> = None;
        let mut hist: std::collections::VecDeque<WdPoint> = std::collections::VecDeque::new();
        let mut sys_cum = (0u64, 0u64, 0u64, 0u64);
        let mut disk_cum: std::collections::HashMap<u8, (u64, u64, u64, u64)> = std::collections::HashMap::new();
        // Fixed letter->slot mapping (C..H positions): stable across polls
        // even if a disk appears mid-run, unlike sorted-cum-key assignment.
        let build_points = |cum: &std::collections::HashMap<u8, (u64, u64, u64, u64)>| -> ([PerDiskPoint; WD_MAX_DISKS], [u8; WD_MAX_DISKS]) {
            let mut pts = [PerDiskPoint::default(); WD_MAX_DISKS];
            let mut lets = [0u8; WD_MAX_DISKS];
            for (slot, letter) in WD_LETTERS.iter().enumerate() {
                if let Some(c) = cum.get(letter) {
                    pts[slot] = PerDiskPoint { read: Some(c.0), write: Some(c.1), busy: Some(c.2), _read_ops: Some(c.3) };
                    lets[slot] = *letter;
                }
            }
            (pts, lets)
        };
        loop {
            std::thread::sleep(std::time::Duration::from_millis(WD_POLL_MS));
            WATCHDOG_POLLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let trip_opt = wd_guarded_poll(&mut panic_since, std::time::Instant::now(), || {
            let avail = watchdog_avail();
            let pf = pagefile_current_bytes();
            let (proc_read, proc_read_ops, proc_write) = process_io_detail().map_or((None, None, None), |(r, o, w)| (Some(r), Some(o), Some(w)));
            // Panic in the sampler must not silently blind the watchdog: a
            // caught panic counts as a failed sample (disk streak below).
            let sampled = std::panic::catch_unwind(std::panic::AssertUnwindSafe(system_disk_sample)).ok().flatten();
            let (disk_none_now, disk_empty_now, disk_missing_now) = match &sampled {
                None => (true, false, false),
                Some((_, per)) => (
                    false,
                    per.is_empty(),
                    disk_cum.keys().any(|l| !per.iter().any(|(pl, _, _, _, _)| pl == l)),
                ),
            };
            #[cfg(windows)]
            {
                let t_i = std::time::Instant::now();
                if disk_none_now { if disk_none_since.is_none() { disk_none_since = Some(t_i); } } else { disk_none_since = None; }
                if disk_empty_now { if disk_empty_since.is_none() { disk_empty_since = Some(t_i); } } else { disk_empty_since = None; }
                if disk_missing_now { if disk_missing_since.is_none() { disk_missing_since = Some(t_i); } } else { disk_missing_since = None; }
            }
            let _ = (disk_none_now, disk_empty_now, disk_missing_now);
            let (sys_read, sys_write, sys_busy, sys_elapsed, disk_points, disk_letters) = match sampled {
                Some(((r, w, b, e), per)) => {
                    sys_cum.0 = sys_cum.0.saturating_add(r.saturating_mul(e) / 1_000_000);
                    sys_cum.1 = sys_cum.1.saturating_add(w.saturating_mul(e) / 1_000_000);
                    sys_cum.2 = sys_cum.2.saturating_add(b);
                    sys_cum.3 = sys_cum.3.saturating_add(e);
                    for (letter, rd, wd, bd, od) in &per {
                        let c = disk_cum.entry(*letter).or_insert((0, 0, 0, 0));
                        c.0 = c.0.saturating_add((*rd as u64).saturating_mul(e) / 1_000_000);
                        c.1 = c.1.saturating_add((*wd as u64).saturating_mul(e) / 1_000_000);
                        c.2 = c.2.saturating_add((*bd * e as f64 / 100.0) as u64);
                        c.3 = c.3.saturating_add((*od as u64).saturating_mul(e) / 1_000_000);
                    }
                    let (pts, lets) = build_points(&disk_cum);
                    (Some(sys_cum.0), Some(sys_cum.1), Some(sys_cum.2), Some(sys_cum.3), pts, lets)
                }
                // Carry forward last cumulatives (frozen deltas) instead of
                // None points that poison every window for 14 polls after
                // recovery; the disk streaks above trip telemetry-unavailable
                // if the outage persists. None only before the first success.
                None if sys_cum.3 > 0 => {
                    let (pts, lets) = build_points(&disk_cum);
                    (Some(sys_cum.0), Some(sys_cum.1), Some(sys_cum.2), Some(sys_cum.3), pts, lets)
                }
                None => (None, None, None, None, [PerDiskPoint::default(); WD_MAX_DISKS], [0u8; WD_MAX_DISKS]),
            };
            let now_i = std::time::Instant::now();
            match avail {
                Some(a) => {
                    fail_since = None;
                    WATCHDOG_AVAIL_MIN.fetch_min(a, std::sync::atomic::Ordering::Relaxed);
                    if a < floor_bytes {
                        if unhealthy_since.is_none() { unhealthy_since = Some(now_i); }
                    } else {
                        unhealthy_since = None;
                    }
                }
                None => {
                    if fail_since.is_none() { fail_since = Some(now_i); }
                    if unhealthy_since.is_none() { unhealthy_since = Some(now_i); }
                }
            }
            hist.push_back(WdPoint {
                avail, pf, sys_read, sys_write, sys_busy, sys_elapsed,
                proc_read, proc_read_ops, proc_write,
                top_write: top_writer_cum_bytes(),
                private_commit: process_private_commit_bytes(),
                mat_bytes: live_matrix_cache_bytes(),
                scratch_bytes: crate::klsb::packed::SCRATCH_POOL_BYTES.load(std::sync::atomic::Ordering::Relaxed),
                tl_bytes: tl_cache_bytes(),
                exact_res: exact_cache_live().1,
                matbuf_live: crate::klsb::packed::scratch_stats().3,
                trims: ws_trim_count() + ws_hard_trim_count(),
                shed: ws_shed_bytes(),
                rebounds: ws_refault_rebound_count(),
                disks: disk_points,
                disk_letters,
            });
            if hist.len() > WD_HISTORY_POLLS { hist.pop_front(); }
            // Telemetry failure is never silent passage: avail failures AND
            // disk-telemetry failures (sample None / zero enumerated disks /
            // a previously-seen disk gone missing) feed the same fail streak
            // `wd_evaluate` trips telemetry-unavailable on.
            #[cfg(windows)]
            let eval_fail = wd_streak_us(fail_since, now_i).max(wd_streak_us(disk_none_since, now_i)).max(wd_streak_us(disk_empty_since, now_i)).max(wd_streak_us(disk_missing_since, now_i));
            #[cfg(not(windows))]
            let eval_fail = wd_streak_us(fail_since, now_i);
            let unhealthy_us = wd_streak_us(unhealthy_since, now_i);
            let engine_active = fill_active_now() || decode_started();
            let evaluated = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                wd_evaluate(&hist, floor_bytes, eval_fail, unhealthy_us, engine_active)
            }));
            match evaluated { Ok(t) => (t, true), Err(_) => (None, false) }
            });
            if trip_opt.is_none() && watchdog_poll_count() % 10 == 0 { top_writer_sample(); }
            if let Some(trip) = trip_opt {
                match trip.reason {
                    "ram-floor-breach" | "telemetry-unavailable" | "ram-collapse" => &WATCHDOG_TRIP_BELOW_FLOOR,
                    "pagefile-spill" => &WATCHDOG_TRIP_PAGEFILE,
                    "anon-commit-thrash" => &WATCHDOG_TRIP_ANON_THRASH,
                    _ => &WATCHDOG_TRIP_DISK,
                }.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                // Exit is unconditional once a rule fires: a report-format
                // panic degrades to a minimal trip line, never a skipped exit.
                let report = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    wd_trip_report(trip.clone(), &hist, floor_mb, started.elapsed().as_secs())
                })).unwrap_or_else(|_| format!("*** RAM WATCHDOG TRIP [{}] — DOMINANT SOURCE: {} | EXIT-3 REPORT", trip.reason, trip.source));
                eprintln!("{report}");
                std::process::exit(3);
            }
        }
}

fn spawn_ram_watchdog_with_floor(floor_mb: u64) {
    if !wd_try_claim_watchdog(&WATCHDOG_SPAWNED) {
        return;
    }
    if watchdog_disabled() {
        eprintln!("*** RAM WATCHDOG DISABLED (STRATA_WATCHDOG=0) — disk UNPROTECTED");
        return;
    }
    let floor_bytes: u64 = floor_mb << 20;
    let spawned = std::thread::Builder::new().name("strata-ram-watchdog".into()).spawn(move || {
        let _spawn_guard = WdSpawnGuard;
        loop {
            match std::thread::Builder::new().name("strata-ram-watchdog-worker".into()).spawn(move || wd_worker_loop(floor_mb, floor_bytes)) {
                Ok(handle) => match handle.join() {
                    Ok(()) => break,
                    Err(_) => {
                        WATCHDOG_PANIC_RECOVERIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        eprintln!("RAM watchdog: poll thread panicked; respawning");
                        std::thread::sleep(std::time::Duration::from_millis(100));
                    }
                },
                Err(e) => {
                    eprintln!("RAM watchdog: worker spawn failed ({e}); respawning");
                    std::thread::sleep(std::time::Duration::from_millis(100));
                }
            }
        }
    });
    if spawned.is_ok() {
        WATCHDOG_THREAD_SPAWNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    match spawned {
        Ok(_) => eprintln!("RAM watchdog: armed (floor {} MiB, poll 100 ms, unconditional, source-agnostic systemic saturation rules: ram-floor-breach, pagefile-spill, disk-saturation, system-disk-read-storm, system-disk-write-storm, per-disk(C:/D:/E:) read/write/busy storms, anon-commit-thrash, ram-collapse, telemetry-unavailable; STRATA_WATCHDOG=0 disables)", floor_mb),
        Err(e) => {
            WATCHDOG_SPAWNED.store(false, std::sync::atomic::Ordering::Relaxed);
            eprintln!("*** RAM WATCHDOG SPAWN FAILED ({e}) — disk UNPROTECTED until armed; will retry on next runner entry");
        }
    }
}

/// Spawn the working-set governor (Windows; no-op elsewhere, returns false).
/// The governor is the SINGLE owner of the WS quota in bounded mode (Pass 63
/// round-2 audits): `STRATA_WS_CAP_MB` folds into its target instead of a
/// competing one-shot writer, spawn is once-per-process, and the first tick runs
/// immediately (re-asserting after any load-time trim reset the quota). Every
/// 1 s it measures the true working set (`K32GetProcessMemoryInfo` — NOT
/// `GetProcessWorkingSetSize`, which returns min/max *quotas*) and, when WS
/// exceeds the live target by 25%, sets the quota toward it. Wave 2 fix for
/// err 203 (ERROR_ENVVAR_NOT_FOUND) on quota raises: the governor first
/// ENABLES `SeIncreaseWorkingSetPrivilege`/`SeIncreaseQuotaPrivilege` in the
/// process token (granted-but-disabled by default; raising the max quota
/// requires it), then tries trim variants in order — `SetEx(qmin, target, 0)`
/// (qmin floored at the 204800 default minimum; a literal 0 min is rejected
/// with err 87 where a quota floor exists), `SetEx(0, target, 0)`,
/// `SetProcessWorkingSetSize(qmin, target)` — remembers the first that works
/// and logs it; total failure is logged once (the RAM watchdog still bounds
/// the run). Verified in-sandbox 2026-12-24: SetEx with min=current quota
/// minimum succeeds where min=0 fails.
/// Target = live anonymous arena RAM (floored there so trimming never spills
/// arena pages) + `extra_bytes` (baked tensors + expert-cache/parked budgets +
/// misc pools, supplied by the caller) + 5 GiB file-page room (wave 2: 3 GiB
/// with a +12.5% trigger trimmed every second and evicted pages decode then
/// re-faulted; 5 GiB measured 3.45 tok/s calm with trim variant 1 active;
/// 7 GiB died to the watchdog once and 10 GiB at 2,700 MiB available —
/// 5 GiB is the measured ceiling, watchdog as hard bound); an env cap can
/// only tighten it, never below arena + extra + 2 GiB (Pass 65 — the old floor
/// omitted `extra`, so an env cap could spill baked/cache anon pages). Applied
/// trims are counted and logged at most once a minute (Pass 65; previously
/// silent, trim-thrash undiagnosable). Backstop only: bounded-mode
/// `pread` serving keeps file pages out of the WS on the hot path. Thread lives
/// until process exit.
pub fn spawn_ws_governor(extra_bytes: u64) -> bool {
    // Publish first (wave 2): later calls (serve reloads) still update the
    // live extra even though the thread spawns only once.
    set_ws_governor_extra(extra_bytes);
    static SPAWNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if SPAWNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct CountersEx {
            cb: u32,
            page_fault_count: u32,
            peak_ws: usize,
            ws: usize,
            quota_peak_paged: usize,
            quota_paged: usize,
            quota_peak_nonpaged: usize,
            quota_nonpaged: usize,
            pagefile_usage: usize,
            peak_pagefile: usize,
            private_usage: usize,
        }
        let spawn = std::thread::Builder::new().name("strata-ws-governor".into()).spawn(move || {
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn GetCurrentProcess() -> *mut core::ffi::c_void;
                fn GetProcessWorkingSetSize(proc: *mut core::ffi::c_void, min: *mut usize, max: *mut usize) -> i32;
                fn SetProcessWorkingSetSizeEx(proc: *mut core::ffi::c_void, min: usize, max: usize, flags: u32) -> i32;
                fn SetProcessWorkingSetSize(proc: *mut core::ffi::c_void, min: usize, max: usize) -> i32;
                fn K32GetProcessMemoryInfo(proc: *mut core::ffi::c_void, counters: *mut CountersEx, cb: u32) -> i32;
                fn GetLastError() -> u32;
            }
            // `STRATA_GOV_HARD_TRIM=1` bisection kill-switch only: the legacy
            // EmptyWorkingSet dump. Default OFF — emergency/escalation surges
            // use soft quota trim (SetProcessWorkingSetSizeEx) instead, so
            // dirty anon pages are never forced into the pagefile.
            #[link(name = "psapi")]
            unsafe extern "system" {
                fn EmptyWorkingSet(proc: *mut core::ffi::c_void) -> i32;
            }
            #[link(name = "advapi32")]
            unsafe extern "system" {
                fn OpenProcessToken(proc: *mut core::ffi::c_void, access: u32, tok: *mut *mut core::ffi::c_void) -> i32;
                fn LookupPrivilegeValueW(system: *const u16, name: *const u16, luid: *mut (u32, i32)) -> i32;
                fn AdjustTokenPrivileges(tok: *mut core::ffi::c_void, disable_all: i32, new_state: *const u32, len: u32, prev: *mut core::ffi::c_void, ret_len: *mut u32) -> i32;
            }
            // Enable WS-quota privileges (wave 2, err-203 fix; see doc above).
            unsafe {
                #[repr(C)]
                struct TokenPrivs { count: u32, low: u32, high: i32, attr: u32 }
                let mut tok: *mut core::ffi::c_void = core::ptr::null_mut();
                if OpenProcessToken(GetCurrentProcess(), 0x28, &mut tok) != 0 {
                    for name in ["SeIncreaseWorkingSetPrivilege", "SeIncreaseQuotaPrivilege"] {
                        let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
                        let mut luid = (0u32, 0i32);
                        if LookupPrivilegeValueW(core::ptr::null(), wide.as_ptr(), &mut luid) != 0 {
                            let mut tp = TokenPrivs { count: 1, low: luid.0, high: luid.1, attr: 2 };
                            let ok = AdjustTokenPrivileges(tok, 0, &mut tp as *mut TokenPrivs as *const u32, std::mem::size_of::<TokenPrivs>() as u32, core::ptr::null_mut(), core::ptr::null_mut());
                            let err = GetLastError();
                            if ok != 0 && err == 0 {
                                eprintln!("working-set governor: {name} enabled");
                            } else {
                                eprintln!("working-set governor: {name} not enabled (ok={ok} err={err}; 1300=not assigned in token)");
                            }
                        }
                    }
                }
            }
            let hard_trim_kill_switch = gov_hard_trim_kill_switch();
            // Soft quota trim (same primitive as the normal path): lower the
            // max WS quota to `quota`, preserving the current minimum (or
            // 204800 when absent/above quota). The OS sheds clean file-backed
            // pages preferentially — zero dirty-anon pagefile write-out —
            // unlike EmptyWorkingSet, which dumps all pages including anon.
            let soft_quota_trim = |proc: *mut core::ffi::c_void, quota: usize| -> bool {
                unsafe {
                    let (mut cur_min, mut _cur_max) = (0usize, 0usize);
                    if GetProcessWorkingSetSize(proc, &mut cur_min, &mut _cur_max) == 0 {
                        cur_min = 0;
                    }
                    let qmin = if cur_min == usize::MAX || cur_min == 0 || cur_min > quota {
                        204800usize.min(quota)
                    } else {
                        cur_min
                    };
                    SetProcessWorkingSetSizeEx(proc, qmin, quota, 0) != 0
                }
            };
            let mut logged_fail = false;
            let mut trims: u64 = 0;
            let mut variant: u8 = 0;
            let mut last_log: Option<std::time::Instant> = None;
            // R2 (Pass 66): per-trim ws-delta + emergency/escalation surge state.
            // `last_trim_ws` is the WS measured at the last soft trim;
            // `ineffective` counts consecutive trims that failed to shrink it;
            // after a sustained storm, surge the soft quota down to `target`
            // and measure whether it reclaims anything.
            let mut last_trim_ws: usize = 0;
            let mut ineffective: u32 = 0;
            let mut hard_trims: u64 = 0;
            // Cooldown between emergency/escalation surges: firing repeatedly
            // would thrash the file-backed pages decode is actively reading
            // (evict -> re-fault -> more pressure). At most one surge per 30 s
            // on the escalation path, and only after a sustained storm
            // (5 ineffective soft trims).
            let mut last_hard: Option<std::time::Instant> = None;
            // Wave-7 anti-thrash cool-down (see `trim_cooldown`): after any
            // soft/surge trim, further quota trims are suppressed until this
            // instant (released early only if avail recovers above
            // floor+3 GiB — engagement + 1 GiB hysteresis). The
            // avail-emergency soft surge above is NOT suppressed: it is the
            // last-resort recovery inside the watchdog grace, not quota shed.
            let mut suppress_until: Option<std::time::Instant> = None;
            let mut decode_trim_fired = false;
            let mut pf_prev: Option<u64> = None;
            let mut prev_avail: Option<u64> = None;
            let mut last_evict_log: Option<std::time::Instant> = None;
            // Current applied WS quota (gradual lowering state, disk-spike fix
            // 2026-12-25): 0 = not yet set by a trim. Reset to 0 on ANY surge
            // (wave 3): a quota carried across an emergency re-measure is stale
            // against the fresh WS and re-trims from a fiction.
            let mut quota_cur: usize = 0;
            // Last tick-start WS measurement, for shed accounting (credited
            // once per tick here, plus immediately on a surge re-measure).
            let mut shed_baseline: usize = 0;
            loop {
                unsafe {
                    let proc = GetCurrentProcess();
                    let mut c = CountersEx {
                        cb: std::mem::size_of::<CountersEx>() as u32,
                        page_fault_count: 0, peak_ws: 0, ws: 0, quota_peak_paged: 0,
                        quota_paged: 0, quota_peak_nonpaged: 0, quota_nonpaged: 0,
                        pagefile_usage: 0, peak_pagefile: 0, private_usage: 0,
                    };
                    if K32GetProcessMemoryInfo(proc, &mut c, c.cb) != 0 {
                        // Packed-tier persistent scratch pool (packed.rs): free
                        // pooled matrix buffers are committed anon disjoint from
                        // the live matrix cache bytes inside `arena_ram_bytes`
                        // (a buffer is either live-in-cache or free-in-pool),
                        // so charge them here in the `arena` term — this flows
                        // into both `governor_accounting` (target/private floor)
                        // and `genuine_untrimmable` below, keeping the governor
                        // from trimming pooled pages it must never shed. The
                        // pool is bounded and pre-committed at warmup, so the
                        // charge is flat in steady state; avail trough improves
                        // from eliminated commit churn, not from any threshold
                        // change (watchdog floor/gates untouched).
                        let arena = crate::klsb::arena_ram_bytes()
                            .saturating_add(crate::klsb::packed::SCRATCH_POOL_BYTES.load(std::sync::atomic::Ordering::Relaxed));
                        // Live extras (wave 2): runner publishes per load. The bus path's pinned host arena
                        // (Pass 66 item 5) is charged here too, so the governor never trims it into the pagefile.
                        // `locked` (Pass 66 R2) folds in the cuMemHostRegister/cudaHostAlloc bytes a trim cannot
                        // evict, so the target reflects the true un-trimmable floor instead of inviting futile trims.
                        let locked = LOCKED_BYTES.load(std::sync::atomic::Ordering::Relaxed);
                        // Wave-3 accounting (governor_accounting): GOV_EXTRA publishes
                        // the exact-cache CAPACITY; convert that portion to resident
                        // live bytes here (idle = capacity-resident, cheap atomics in
                        // klsb_cache_stats), count the evict reservation once against
                        // its pin_host_rw locked bytes, and keep locked file pages
                        // inside the 5 GiB file room. TL/upload caches charge here.
                        let klsb_idle = {
                            let s = crate::model::klsb_cache_stats();
                            s.capacity_bytes.saturating_sub(s.resident_bytes)
                        };
                        let tl_upload = TL_CACHE_BYTES.load(std::sync::atomic::Ordering::Relaxed)
                            .saturating_add(UPLOAD_CACHE_BYTES.load(std::sync::atomic::Ordering::Relaxed));
                        // Read avail/floor before accounting: the file room is
                        // projection-sized and headroom-clamped (wave 3).
                        let floor_mb: u64 = watchdog_floor_mb();
                        let mut avail_now = available_ram();
                        if let Some(a) = avail_now { note_window_avail(a); }
                        // Wave 5 decode window lifecycle (governor tick): close
                        // on quiescence / re-open on fresh growth under pressure.
                        maybe_close_decode_window();
                        if MAT_DEPTH.load(std::sync::atomic::Ordering::Relaxed) == 0 {
                            maybe_open_decode_window(avail_now);
                        }
                        {
                            let pf_now = pagefile_current_bytes();
                            let grew = match (pf_now, pf_prev) {
                                (Some(n), Some(p)) => n.saturating_sub(p),
                                _ => 0,
                            };
                            pf_prev = pf_now;
                            let floor_b = floor_mb << 20;
                            let avail_drop = match (avail_now, prev_avail) {
                                (Some(a), Some(p)) => p.saturating_sub(a),
                                _ => 0,
                            };
                            // Anticipatory band: act while avail is still up to
                            // floor+2 GiB (a full GiB above the floor+512 MiB
                            // emergency zone) on any pagefile-in-use growth or a
                            // fast avail drop — reclaiming discretionary caches
                            // costs zero writes, waiting costs pagefile writes.
                            let band2 = floor_b.saturating_add(2u64 << 30);
                            let shortfall = avail_now.map(|a| band2.saturating_sub(a)).unwrap_or(0);
                            let low_avail = avail_now.is_some_and(|a| a < floor_b.saturating_add(4u64 << 30));
                            let pf_pressure = grew > (4 << 20) && low_avail;
                            let avail_pressure = avail_now.is_some_and(|a| a < band2) && (avail_drop > (64 << 20) || shortfall > (512 << 20));
                            if (fill_active_now() || decode_started()) && !bisect_off("STRATA_NO_PRESSURE_EVICT") && (pf_pressure || avail_pressure) {
                                let want = grew.saturating_mul(4).saturating_add(avail_drop).saturating_add(shortfall / 2).clamp(256 << 20, 2u64 << 30);
                                let freed = pressure_relief_now(want);
                                if last_evict_log.is_none_or(|t| t.elapsed() >= std::time::Duration::from_secs(5)) {
                                    last_evict_log = Some(std::time::Instant::now());
                                    eprintln!("working-set governor: pressure relief want {} MiB freed {} MiB (pf grew {} MiB/tick, avail {:?} MiB, drop {} MiB)", want >> 20, freed >> 20, grew >> 20, avail_now.map(|a| a >> 20), avail_drop >> 20);
                                }
                            }
                            prev_avail = avail_now;
                        }
                        // Wave-4 projected prefill pin remainder: live cache bytes
                        // already ride inside `arena`, so charge only the
                        // un-materialized projection here (see governor_accounting).
                        // Wave 5 decode epoch: ALSO charge the exact-cache idle
                        // capacity (`klsb_idle` = capacity - resident, charged
                        // live-only via extra_eff above) so decode exact growth
                        // toward capacity is reserved in the target from epoch
                        // open — projected growth = pin remainder + exact idle.
                        let pin_projected = crate::weights::prefill_pin_remaining_bytes();
                        let pin_projected = if fill_active_now() && mat_kind() == MAT_KIND_DECODE {
                            pin_projected.saturating_add(klsb_idle)
                        } else {
                            pin_projected
                        };
                        let (mut target, untrimmable, _private_anon) = governor_accounting(
                            arena,
                            GOV_EXTRA.load(std::sync::atomic::Ordering::Relaxed),
                            GOV_EVICT.load(std::sync::atomic::Ordering::Relaxed),
                            HOST_SHARE_PINNED.load(std::sync::atomic::Ordering::Relaxed),
                            locked,
                            klsb_idle,
                            tl_upload,
                            pin_projected,
                            effective_file_room(crate::weights::fill_projection_clean_bytes(), avail_now, floor_mb << 20),
                        );
                        // Env cap folds in as a tightening-only ceiling (floored at
                        // untrimmable + 2 GiB so it can never spill counted anon).
                        if let Ok(v) = std::env::var("STRATA_WS_CAP_MB")
                            && let Ok(mb) = v.trim().parse::<u64>()
                            && mb > 0
                        {
                            target = target.min((mb << 20).max(untrimmable.saturating_add(2u64 << 30)));
                        }
                        // System-avail-aware tightening (root-cause fix 2026-12-25):
                        // converting standby pages to WS during load fill drains
                        // ullAvailPhys even while WS sits below target+25%, so the
                        // watchdog could trip with this governor idle (observed:
                        // avail 1200 MiB, zero trims, WS under target). When system
                        // available RAM falls below floor+2 GiB, tighten the target by
                        // the shortfall (floored at arena+extra+2 GiB) so the trim
                        // below engages and returns file pages to standby.
                        let target = {
                            let want = (floor_mb << 20) + (2u64 << 30);
                            match avail_now {
                                Some(avail) if avail < want => {
                                    let short = want - avail;
                                    target.saturating_sub(short).max(untrimmable.saturating_add(2u64 << 30))
                                }
                                _ => target,
                            }
                        };
                        // Wave-7 sustainable target: in a materialization
                        // window below floor+4 GiB avail, the target may
                        // only bless WS growth into measured headroom
                        // (target = min(target, ws + avail−floor−1 GiB),
                        // floored at untrimmable) — the 12,880 MiB target
                        // avail could not sustain is what drove the
                        // wave-6 aborts. Clamped ticks accumulate
                        // degradation time.
                        let target_before_cap = target;
                        let target = sustainable_target_cap(target, c.ws as u64, avail_now, floor_mb << 20, untrimmable, fill_active_now());
                        if target < target_before_cap {
                            WS_DEGRADED_SECS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                        let private_commit = c.private_usage as u64;
                        let rebounds = ws_refault_rebound_count();
                        // Sheddable-clean accounting floor: the RESIDENT private
                        // estimate (`genuine_anon`), NOT raw private commit.
                        // `private_usage` counts non-resident WDDM-backed VA
                        // (~10.4 GiB invariant on the canonical GPU run), so
                        // flooring clean excess at it understates clean file WS
                        // by that much — at ws 16365 MiB / commit 15795 MiB every
                        // shed gate (`ws > commit + 512 MiB + 512 MiB`) was
                        // arithmetically dead and trims stayed 0 while the OS
                        // paged dirty anon out. `genuine_anon` charges arena +
                        // pin remainder + resident extra + evict + locked
                        // (overlap once); the quota target floors below
                        // (`untrimmable`, tightening `+2 GiB`) still protect it.
                        // Legacy branch (recovery off) keeps the commit floor.
                        let genuine_anon = genuine_untrimmable(
                            arena,
                            GOV_EXTRA.load(std::sync::atomic::Ordering::Relaxed),
                            GOV_EVICT.load(std::sync::atomic::Ordering::Relaxed),
                            HOST_SHARE_PINNED.load(std::sync::atomic::Ordering::Relaxed),
                            locked,
                            klsb_idle,
                            pin_projected,
                        );
                        let shed_floor = if gov_recovery_enabled() { genuine_anon.saturating_add(tl_upload) } else { private_commit };
                        let target = anon_safe_target(target, shed_floor, ANON_SAFE_CLEAN_ROOM) as usize;
                        // Trim-effectiveness signal (Pass 66 R2): the live working-set excess over target, published
                        // for the [ts] report. Large + many trims == the trim cannot reclaim the WS (locked pages or
                        // a re-fault hot set), which is the trim-storm diagnosis, not a quota mistake.
                        WS_OVER_TARGET.store(c.ws.saturating_sub(target) as u64, std::sync::atomic::Ordering::Relaxed);
                        // Shed accounting: credit last tick's soft-trim drop once.
                        if shed_baseline > 0 && c.ws < shed_baseline {
                            WS_SHED_BYTES.fetch_add((shed_baseline - c.ws) as u64, std::sync::atomic::Ordering::Relaxed);
                        }
                        shed_baseline = c.ws;
                        // Sheddable clean excess: WS minus the GENUINE resident
                        // private/locked estimate (`genuine_anon`, above). The
                        // conservative `untrimmable` double-counts TL stage arcs
                        // (already in `arena`) and locked/evict overlap; flooring
                        // at raw private commit additionally charges the
                        // non-resident WDDM VA (see `shed_floor`).
                        let mut clean_excess = c.ws.saturating_sub(if gov_recovery_enabled() {
                            genuine_anon.saturating_add(tl_upload) as usize
                        } else {
                            untrimmable.max(private_commit) as usize
                        });
                        // Avail-emergency soft surge (wave 10 / RC2 + trim-mechanism fix):
                        // inside the saturation zone (avail < floor + 512 MiB), lower
                        // the WS quota by half the clean excess (floored at `target`)
                        // so it steps rather than one-shot dumping. Soft quota trim lets
                        // the OS shed clean file-backed pages preferentially; `target`
                        // already reserves the genuine anon/locked floor, so dirty anon
                        // is NOT forced to the pagefile (the SSD wear the watchdog
                        // exists to prevent). Cooldown 2 s (was 5 s); never suppressed
                        // by trim_cooldown. The watchdog floor itself is never
                        // overridden — sustained exhaustion still aborts.
                        // `STRATA_GOV_HARD_TRIM=1` restores the legacy EmptyWorkingSet
                        // dump for bisection.
                        let emergency_gate = if gov_recovery_enabled() {
                            (floor_mb << 20) + ANON_SATURATION_MARGIN
                        } else {
                            (floor_mb << 20) + (128u64 << 20)
                        };
                        let emergency_cooldown = if gov_recovery_enabled() { 2 } else { 5 };
                        let emergency_drop = if avail_now.is_some_and(|av| av < (floor_mb << 20) + (128u64 << 20)) {
                            clean_excess / 2
                        } else {
                            (clean_excess / 2).min(512usize << 20)
                        };
                        let emergency_quota = c.ws.saturating_sub(emergency_drop).max(target);
                        if let Some(av) = avail_now
                            && av < emergency_gate
                            && clean_excess >= HARD_CLEAN_EXCESS_MIN
                            && anon_safe_shed_ok(c.ws as u64, shed_floor, ANON_SAFE_CLEAN_ROOM, rebounds)
                            && last_hard.is_none_or(|t| t.elapsed() >= std::time::Duration::from_secs(emergency_cooldown))
                            && (if hard_trim_kill_switch {
                                EmptyWorkingSet(proc) != 0
                            } else {
                                soft_quota_trim(proc, emergency_quota)
                            })
                        {
                            hard_trims += 1;
                            last_hard = Some(std::time::Instant::now());
                            HARD_TRIMS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            EMERGENCY_TRIMS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if hard_trim_kill_switch {
                                eprintln!("working-set governor: avail-emergency hard trim #{} (EmptyWorkingSet, STRATA_GOV_HARD_TRIM=1); avail {} MiB, ws {} MiB, target {} MiB", hard_trims, av >> 20, c.ws >> 20, target >> 20);
                            } else {
                                eprintln!("working-set governor: avail-emergency soft trim #{} (quota lowered to {} MiB); avail {} MiB, ws {} MiB, target {} MiB", hard_trims, emergency_quota >> 20, av >> 20, c.ws >> 20, target >> 20);
                            }
                            // Quota state is stale across a surge — re-measure NOW
                            // before any soft trim this tick (the soft gate below
                            // reads the fresh c.ws/avail). Carry `emergency_quota`
                            // forward so the normal step below can only lower the
                            // quota further, never raise it back above the surge.
                            quota_cur = if hard_trim_kill_switch { 0 } else { emergency_quota };
                            last_trim_ws = 0;
                            ineffective = 0;
                            let pre_ws = c.ws;
                            let mut c2 = CountersEx {
                                cb: std::mem::size_of::<CountersEx>() as u32,
                                page_fault_count: 0, peak_ws: 0, ws: 0, quota_peak_paged: 0,
                                quota_paged: 0, quota_peak_nonpaged: 0, quota_nonpaged: 0,
                                pagefile_usage: 0, peak_pagefile: 0, private_usage: 0,
                            };
                            if K32GetProcessMemoryInfo(proc, &mut c2, c2.cb) != 0 {
                                WS_SHED_BYTES.fetch_add(pre_ws.saturating_sub(c2.ws) as u64, std::sync::atomic::Ordering::Relaxed);
                                c = c2;
                                shed_baseline = c.ws;
                                WS_OVER_TARGET.store(c.ws.saturating_sub(target) as u64, std::sync::atomic::Ordering::Relaxed);
                                avail_now = available_ram();
                                clean_excess = c.ws.saturating_sub(if gov_recovery_enabled() { genuine_anon.saturating_add(tl_upload) as usize } else { untrimmable.max(c.private_usage as u64) as usize });
                            }
                        }
                        // Soft-trim gate (disk-spike fix 2026-12-25): only lower the quota
                        // when system avail is actually below floor+256 MiB. Trimming on
                        // WS excess alone (avail healthy) just writes dirty anon to the
                        // pagefile and evicts clean pages decode is about to refault —
                        // the intermittent spike-settle sawtooth seen in Task Manager.
                        // Bounded-mode avail legitimately hovers ~2.4 GiB in decode, so
                        // the gate must sit near the floor, not at floor+2 GiB.
                        // Wave-3 fill window, generalized wave 4: while ANY
                        // materialization window is active (fill OR prefill —
                        // `fill_active_now` is the generalized predicate) and
                        // avail tightening has already engaged (avail < floor+2 GiB,
                        // target tightened below the projection room), ordinary soft
                        // quota applies as soon as WS exceeds the tightened target —
                        // over a GiB above the emergency gate, so shedding starts
                        // with >= ~1.75 GiB of avail buffer instead of 128 MiB. This
                        // is quota-to-target only (never below `untrimmable`), the
                        // same soft path as below; post-window the gate is unchanged.
                        // Wave 4 closes the wave-3 residual: prefill epochs now hold
                        // the window open, so this quota path (previously fill-only,
                        // expiring at fill end) also covers prefill materialization.
                        // Wave 6 iter3 tried engaging at floor+4 GiB (from +2 GiB)
                        // to survive low-avail starts; user observed massive disk
                        // activity + RAM pressure during that run (shed/refault
                        // thrash), no log output — REVERTED to +2 GiB. Low-avail
                        // robustness needs governor redesign (wave 7), not an
                        // earlier quota gate: at ~16.6 GiB free the sustainable
                        // WS is below the fill+prefill trajectory and the watchdog
                        // abort (protective, no spill) is the correct outcome
                        // until admission genuinely shrinks the working set.
                        let fill_quota_due = fill_active_now()
                            && crate::weights::fill_projection_enabled()
                            && c.ws > target
                            && avail_now.is_some_and(|a| a < (floor_mb << 20) + (2u64 << 30));
                        // Wave-7 anti-thrash suppression: after a trim,
                        // shed→refault oscillation is broken by waiting
                        // (`trim_cooldown`, escalating on ineffective
                        // trims), released early only when avail recovers
                        // above floor+3 GiB (engagement + 1 GiB hysteresis:
                        // the fill_quota gate engages at floor+2 GiB, the
                        // post-window soft gate at floor+256 MiB).
                        let trim_suppressed = suppress_until.is_some_and(|t| std::time::Instant::now() < t)
                            && avail_now.is_some_and(|a| a < (floor_mb << 20) + (3u64 << 30));
                        if !fill_active_now() { decode_trim_fired = false; }
                        let decode_open_due = fill_active_now()
                            && mat_kind() == MAT_KIND_DECODE
                            && !decode_trim_fired
                            && clean_excess >= (256 << 20)
                            && c.ws + (512 << 20) > target
                            && avail_now.is_some_and(|a| a < (floor_mb << 20) + (2u64 << 30));
                        if ((c.ws > target + target / 4
                            && avail_now.is_some_and(|a| a < (floor_mb << 20) + (256u64 << 20)))
                            || fill_quota_due
                            || decode_open_due)
                            && (decode_open_due || !trim_suppressed)
                            && (anon_safe_shed_ok(c.ws as u64, shed_floor, ANON_SAFE_CLEAN_ROOM, rebounds)
                                || (decode_open_due && anon_safe_shed_ok(c.ws as u64, shed_floor, ANON_SAFE_CLEAN_ROOM, rebounds)))
                        {
                            if decode_open_due { decode_trim_fired = true; }
                            // R2 (Pass 66): per-trim ws-delta + surge escalation. If the last soft trim did not
                            // shrink the WS (within 1/8 of target), count it ineffective; after a sustained storm
                            // (5 consecutive) AND a 30 s cooldown, lower the soft quota to `target` (or the legacy
                            // EmptyWorkingSet dump under STRATA_GOV_HARD_TRIM=1) and measure whether it reclaims
                            // anything. A surge that still leaves the WS over target proves the excess is
                            // un-trimmable (locked pages or a re-fault hot set), not a quota mistake. The cooldown
                            // keeps surges from thrashing the file pages decode reads.
                            if last_trim_ws > 0 && c.ws + target / 8 >= last_trim_ws {
                                ineffective += 1;
                                // Wave 7: shed→refault rebound — counted, and
                                // the cool-down below escalates on the streak
                                // (never a larger shed step).
                                WS_REFUALT_REBOUNDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            } else {
                                ineffective = 0;
                            }
                            let hard_due = last_hard.is_none_or(|t| t.elapsed() >= std::time::Duration::from_secs(30));
                            // Wave 3: escalate only on LARGE clean excess (WS minus
                            // the private/locked estimate) — a surge cannot reclaim
                            // un-trimmable pages and only forces their refault.
                            if ineffective >= 5 && hard_due
                                && clean_excess >= HARD_CLEAN_EXCESS_MIN
                                && anon_safe_shed_ok(c.ws as u64, shed_floor, ANON_SAFE_CLEAN_ROOM, rebounds)
                                && avail_now.is_some_and(|a| a < (floor_mb << 20) + (1u64 << 30))
                            {
                                ineffective = 0;
                                let escalation_ok = if hard_trim_kill_switch {
                                    EmptyWorkingSet(proc) != 0
                                } else {
                                    soft_quota_trim(proc, target)
                                };
                                if escalation_ok {
                                    hard_trims += 1;
                                    last_hard = Some(std::time::Instant::now());
                                    HARD_TRIMS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    suppress_until = Some(std::time::Instant::now() + trim_cooldown(quota_step(c.ws.saturating_sub(target), true), ineffective));
                                    if hard_trim_kill_switch {
                                        eprintln!("working-set governor: hard trim #{} (EmptyWorkingSet, STRATA_GOV_HARD_TRIM=1) after ineffective soft trims; ws {} MiB, target {} MiB", hard_trims, c.ws >> 20, target >> 20);
                                    } else {
                                        eprintln!("working-set governor: soft surge #{} (quota lowered to {} MiB) after ineffective soft trims; ws {} MiB, target {} MiB", hard_trims, target >> 20, c.ws >> 20, target >> 20);
                                    }
                                    // Re-measure before the soft trim below, so it
                                    // steps from the fresh WS. Carry `target` forward
                                    // so the normal step cannot raise the quota back
                                    // above the surge (legacy dump resets to 0).
                                    quota_cur = if hard_trim_kill_switch { 0 } else { target };
                                    last_trim_ws = 0;
                                    let pre_ws = c.ws;
                                    let mut c2 = CountersEx {
                                        cb: std::mem::size_of::<CountersEx>() as u32,
                                        page_fault_count: 0, peak_ws: 0, ws: 0, quota_peak_paged: 0,
                                        quota_paged: 0, quota_peak_nonpaged: 0, quota_nonpaged: 0,
                                        pagefile_usage: 0, peak_pagefile: 0, private_usage: 0,
                                    };
                                    if K32GetProcessMemoryInfo(proc, &mut c2, c2.cb) != 0 {
                                        WS_SHED_BYTES.fetch_add(pre_ws.saturating_sub(c2.ws) as u64, std::sync::atomic::Ordering::Relaxed);
                                        c = c2;
                                        shed_baseline = c.ws;
                                        WS_OVER_TARGET.store(c.ws.saturating_sub(target) as u64, std::sync::atomic::Ordering::Relaxed);
                                        avail_now = available_ram();
                                    }
                                }
                            }
                            last_trim_ws = c.ws;
                            let (mut cur_min, mut _cur_max) = (0usize, 0usize);
                            if GetProcessWorkingSetSize(proc, &mut cur_min, &mut _cur_max) == 0 {
                                cur_min = 0;
                            }
                            // A literal 0 minimum is rejected (err 87) where a
                            // quota floor exists; 204800 is the observed
                            // default minimum quota.
                            // Gradual quota lowering (disk-spike fix 2026-12-25; wave-3
                            // step): step the quota down toward target by
                            // clamp(excess/2, 256 MiB, 1 GiB) under avail pressure
                            // instead of a flat 256 MiB — fault-in runs >=768 MiB/s,
                            // so a flat step can never catch up and periodically
                            // forces a full quota surge. Half-the-excess
                            // (capped at 1 GiB) sheds faster than faults arrive
                            // while still avoiding a one-shot cut's write/read
                            // spike pair. Raises apply immediately.
                            let step = if decode_open_due {
                                c.ws.saturating_sub(target).min(clean_excess)
                            } else {
                                quota_step(
                                    c.ws.saturating_sub(target),
                                    avail_now.is_some_and(|a| a < (floor_mb << 20) + (2u64 << 30)),
                                )
                            };
                            if quota_cur == 0 || quota_cur > target + step {
                                quota_cur = (if quota_cur == 0 { c.ws } else { quota_cur }).saturating_sub(step).max(target);
                            } else if quota_cur < target {
                                quota_cur = target;
                            }
                            let quota = quota_cur;
                            let qmin = if cur_min == usize::MAX || cur_min > quota || cur_min == 0 {
                                204800usize.min(quota)
                            } else {
                                cur_min
                            };
                            // Variant fallback (wave 2): first success wins and
                            // is remembered; logged once per variant discovery.
                            let mut ok = false;
                            let mut used = variant;
                            if variant == 0 || variant == 1 {
                                if SetProcessWorkingSetSizeEx(proc, qmin, quota, 0) != 0 { ok = true; used = 1; }
                            }
                            if !ok && (variant == 0 || variant == 2) {
                                if SetProcessWorkingSetSizeEx(proc, 0, quota, 0) != 0 { ok = true; used = 2; }
                            }
                            if !ok && (variant == 0 || variant == 3) {
                                if SetProcessWorkingSetSize(proc, qmin, quota) != 0 { ok = true; used = 3; }
                            }
                            if ok {
                                if variant == 0 {
                                    variant = used;
                                    eprintln!("working-set governor: trim variant {variant} active (target {} MiB)", target >> 20);
                                }
                                trims += 1;
                                WS_TRIMS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                suppress_until = Some(std::time::Instant::now() + trim_cooldown(step, ineffective));
                                if last_log.is_none_or(|t| t.elapsed() >= std::time::Duration::from_secs(60)) {
                                    last_log = Some(std::time::Instant::now());
                                    eprintln!("working-set governor: trim #{trims}: ws {} MiB above target {} MiB (arena {} MiB, locked {} MiB), quota lowered", c.ws >> 20, target >> 20, arena >> 20, locked >> 20);
                                }
                            } else if !logged_fail {
                                logged_fail = true;
                                eprintln!("working-set governor: all trim variants refused (target {} MiB, err {})", target >> 20, GetLastError());
                            }
                        }
                    }
                }
                std::thread::sleep(std::time::Duration::from_secs(1));
            }
        });
        spawn.is_ok()
    }
    #[cfg(not(windows))]
    false
}

/// Usable cap in bytes: `max_ram` if nonzero, else `total - margin`. `None` means unlimited (RAM undetectable).
pub fn ram_cap(margin: u64, max_ram: u64) -> Option<u64> {
    if max_ram > 0 {
        return Some(max_ram);
    }
    Some(total_ram()?.saturating_sub(margin))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ws_cap_unset_is_noop() {
        // Env unset in the test harness by default: must not touch the working set.
        if std::env::var_os("STRATA_WS_CAP_MB").is_none() {
            assert!(!apply_working_set_cap_from_env());
        }
    }

    #[test]
    fn bounded_cap_scales_with_footprint() {
        let gib = 1u64 << 30;
        assert_eq!(bounded_cap_for(120 * gib, Some(21 * gib)), 12);
        assert_eq!(bounded_cap_for(50 * gib, Some(21 * gib)), 16);
        assert_eq!(bounded_cap_for(30 * gib, Some(21 * gib)), usize::MAX);
        assert_eq!(bounded_cap_for(u64::MAX, None), usize::MAX);
    }

    #[test]
    fn bounded_mode_threshold() {
        let gib = 1u64 << 30;
        assert!(!bounded_mode_for(82 * gib, Some(64 * gib)));
        assert!(bounded_mode_for(82 * gib, Some(32 * gib)));
        assert!(!bounded_mode_for(u64::MAX, None));
        assert!(!bounded_mode_for(0, Some(0)));
    }

    #[test]
    fn explicit_max_ram_wins() {
        assert_eq!(ram_cap(512 << 20, 8 << 30), Some(8 << 30));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cgroup_limit_caps_total() {
        if let (Some(t), Some(c)) = (total_ram(), cgroup_limit()) { assert!(t <= c); }
    }

    #[test]
    fn quota_step_scales_with_excess_under_pressure() {
        let mib = 1usize << 20;
        assert_eq!(quota_step(100 * mib, true), 256 * mib);
        assert_eq!(quota_step(2 * 1024 * mib, true), 512 * mib);
        assert_eq!(quota_step(8 * 1024 * mib, true), 512 * mib);
        assert_eq!(quota_step(8 * 1024 * mib, false), 256 * mib);
    }

    #[test]
    fn governor_accounting_counts_evict_once_and_locked_inside_file_room() {
        let gib: u64 = 1 << 30;
        // Evict buffer page-locked (in locked): charged once, not twice.
        let (target, untrimmable, private) = governor_accounting(0, 0, gib, 0, gib, 0, 0, 0, 8 * gib);
        assert_eq!((private, untrimmable), (gib, gib));
        assert_eq!(target, gib + 8 * gib);
        // Locked file pages consume file room instead of stacking on it.
        let (target, untrimmable, private) = governor_accounting(0, 0, 0, 0, 3 * gib, 0, 0, 0, 8 * gib);
        assert_eq!((private, untrimmable), (0, 3 * gib));
        assert_eq!(target, 8 * gib);
        // Locked beyond the room floors the target at untrimmable.
        let (target, untrimmable, _) = governor_accounting(0, 0, 0, 0, 9 * gib, 0, 0, 0, 8 * gib);
        assert_eq!((target, untrimmable), (9 * gib, 9 * gib));
        // Capacity converts to resident live bytes (idle capacity dropped).
        let (_, _, private) = governor_accounting(gib, 10 * gib, 0, 0, 0, 4 * gib, 2 * gib, 0, 8 * gib);
        assert_eq!(private, gib + 6 * gib + 2 * gib);
        // Wave 4: the projected pin remainder charges to the private floor
        // exactly once (live cache bytes ride inside `arena`; the caller
        // passes projection-minus-live), reserving the prefill working set.
        let (target, untrimmable, private) = governor_accounting(gib, 0, 0, 0, 0, 0, 0, 3 * gib, 8 * gib);
        assert_eq!(private, gib + 3 * gib);
        assert_eq!(untrimmable, gib + 3 * gib);
        assert_eq!(target, gib + 3 * gib + 8 * gib);
    }

    #[test]
    fn pin_headroom_books_the_whole_remaining_projection() {
        let gib: u64 = 1 << 30;
        let mib: u64 = 1 << 20;
        let floor = 2048 * mib;
        let margin = floor + 512 * mib;
        // Healthy headroom books the full 6 GiB cap and still admits.
        assert!(pin_headroom_ok(10 * gib, floor, 6 * gib, 0, 2 * mib));
        // Short headroom refuses from the FIRST insert: cumulative
        // materialization is self-limiting, never one-by-one to the gate.
        assert!(!pin_headroom_ok(8 * gib, floor, 6 * gib, 0, 2 * mib));
        // Growth already materialized (live) shrinks the booked remainder.
        assert!(pin_headroom_ok(8 * gib, floor, 6 * gib, 5 * gib, 2 * mib));
        // At/below floor+margin nothing pins, however small the insert.
        assert!(!pin_headroom_ok(margin, floor, 0, 0, 1));
        assert!(!pin_headroom_ok(floor + 128 * mib, floor, 0, 0, 1));
        // No projection: only this insert is booked against the margin.
        assert!(pin_headroom_ok(margin + 2 * mib, floor, 0, 0, 2 * mib));
        assert!(!pin_headroom_ok(margin + mib, floor, 0, 0, 2 * mib));
        // Live overshoot past the soft cap saturates the remainder at 0,
        // leaving just this insert booked.
        assert!(pin_headroom_ok(margin + 2 * mib, floor, gib, 2 * gib, 2 * mib));
    }

    #[test]
    fn effective_file_room_projects_and_clamps_to_headroom() {
        let gib: u64 = 1 << 30;
        let floor = 2048u64 << 20;
        // No projection (kill-switch/pre-registration): legacy 8 GiB room.
        assert_eq!(effective_file_room(0, None, floor), 8 * gib);
        // Registered projection sizes the room (floored at 2 GiB).
        assert_eq!(effective_file_room(5 * gib, None, floor), 5 * gib);
        assert_eq!(effective_file_room(100 << 20, None, floor), 2 * gib);
        // Headroom clamp: excess projection is cut to headroom and to a third of avail.
        let avail = floor + 10 * gib;
        assert_eq!(effective_file_room(20 * gib, Some(avail), floor), avail / 3);
        assert_eq!(effective_file_room(20 * gib, Some(floor + gib), floor), gib - (512 << 20));
        // At/below floor+margin the room collapses to 0 (target = untrimmable):
        // maximum shedding exactly when avail approaches the emergency gate.
        assert_eq!(effective_file_room(5 * gib, Some(floor + (256 << 20)), floor), 0);
        // Legacy path clamps identically (no projection registered).
        assert_eq!(effective_file_room(0, Some(floor + 3 * gib), floor), 2 * gib);
    }

    #[test]
    fn decode_growth_books_pin_remainder_plus_exact_idle() {
        assert_eq!(decode_projected_growth(0, 0), 0);
        assert_eq!(decode_projected_growth(600, 250), 850);
        // Saturating: a full pin projection plus full exact capacity never wraps.
        assert_eq!(decode_projected_growth(u64::MAX - 1, 10), u64::MAX);
        // Governor-side the booked sum charges the private floor exactly once
        // (it arrives via the existing `pin_projected` term; live bytes ride
        // inside `arena`, exact resident rides inside `extra_eff`).
        let gib: u64 = 1 << 30;
        let (target, untrimmable, private) = governor_accounting(gib, 0, 0, 0, 0, 0, 0, 3 * gib + gib / 4, 0);
        assert_eq!(private, gib + 3 * gib + gib / 4);
        assert_eq!(untrimmable, target);
        // Admission-side the combined total books pin remainder + exact idle:
        // total = pin projection + exact capacity, live = matrix + exact
        // resident. Healthy headroom admits; short headroom refuses from the
        // first insert (pin remainder alone would admit: 1 GiB < 8-2.5 GiB
        // headroom, but the extra 5.5 GiB exact idle pushes past it).
        let mib: u64 = 1 << 30 >> 10;
        let floor = 2048 * mib;
        assert!(pin_headroom_ok(8 * gib, floor, gib + 2 * gib, 0, mib));
        assert!(!pin_headroom_ok(8 * gib, floor, gib + 6 * gib, gib / 2, mib));
    }

    #[test]
    fn anon_safe_governor_bounds_never_shed_dirty_anon() {
        let gib: u64 = 1 << 30;
        assert_eq!(discretionary_anon_budget(12 * gib), 5 * gib);
        assert_eq!(discretionary_anon_budget(u64::MAX), (u64::MAX / 12) * 5);
        let mib: u64 = 1 << 20;
        let room = 512 * mib;
        let private_commit = 12 * gib;
        assert_eq!(anon_safe_target(10 * gib, private_commit, room), private_commit + room);
        assert_eq!(anon_safe_target(14 * gib, private_commit, room), 14 * gib);
        assert_eq!(anon_safe_target(u64::MAX, u64::MAX, room), u64::MAX);
        let ws = private_commit + room + HARD_CLEAN_EXCESS_MIN as u64;
        assert!(!anon_safe_shed_ok(ws, private_commit, room, 0));
        assert!(anon_safe_shed_ok(ws + 1, private_commit, room, 0));
        assert!(!anon_safe_shed_ok(ws + gib, private_commit, room, ANON_THRASH_REBOUND_LIMIT));
        assert!(anon_safe_shed_ok(ws + gib, private_commit, room, ANON_THRASH_REBOUND_LIMIT - 1));
        assert!(!anon_safe_shed_ok(20 * gib, 19 * gib, room, 0));
    }

    fn wd_hist(n: usize, point: WdPoint) -> std::collections::VecDeque<WdPoint> {
        (0..n).map(|_| point).collect()
    }

    #[test]
    fn generalized_watchdog_fires_on_every_systemic_dimension() {
        let mib: u64 = 1 << 20;
        let gib: u64 = 1 << 30;
        let floor = 512 * mib;
        let base = WdPoint {
            avail: Some(8 * gib),
            pf: Some(1000 * mib),
            sys_read: Some(0),
            sys_write: Some(0),
            sys_busy: Some(0),
            sys_elapsed: Some(0),
            proc_read: Some(0),
            proc_read_ops: Some(0),
            proc_write: Some(0),
            top_write: 0,
            private_commit: 10 * gib,
            trims: 0,
            shed: 0,
            rebounds: 0, mat_bytes: 0, scratch_bytes: 0, tl_bytes: 0, exact_res: 0, matbuf_live: 0, disks: Default::default(), disk_letters: [0; WD_MAX_DISKS],
        };
        let h = wd_hist(WD_HISTORY_POLLS, base);
        assert!(wd_evaluate(&h, floor, 0, 0, false).is_none());
        assert!(wd_evaluate(&h, floor, WD_FAIL_US, 0, false).unwrap().reason == "telemetry-unavailable");
        assert!(wd_evaluate(&h, floor, 0, WD_FAIL_US, false).unwrap().reason == "ram-floor-breach");

        let mut p = base;
        p.avail = Some(floor + 256 * mib);
        let mut h = wd_hist(WD_HISTORY_POLLS, p);
        for (i, s) in h.iter_mut().enumerate() {
            s.pf = Some(if i < WD_HISTORY_POLLS - (WD_SUSTAINED_US / WD_POLL_US) as usize { 880 * mib } else { 1000 * mib });
        }
        assert!(wd_evaluate(&h, floor, 0, 0, false).unwrap().reason == "pagefile-spill");

        let mut h = wd_hist(WD_HISTORY_POLLS, p);
        for (i, s) in h.iter_mut().enumerate() {
            s.sys_busy = Some((i as u64) * 99 * 1_000);
            s.sys_elapsed = Some((i as u64) * WD_POLL_US);
        }
        assert!(wd_evaluate(&h, floor, 0, 0, false).unwrap().reason == "disk-saturation");

        let mut h = wd_hist(WD_HISTORY_POLLS, p);
        for (i, s) in h.iter_mut().enumerate() {
            s.sys_read = Some((i as u64) * 200 * mib);
            s.proc_read = Some((i as u64) * 200 * mib);
            s.proc_read_ops = Some((i as u64) * 6_000);
            s.sys_busy = Some((i as u64) * 60 * 1_000);
            s.sys_elapsed = Some((i as u64) * WD_POLL_US);
        }
        let t = wd_evaluate(&h, floor, 0, 0, false).unwrap();
        assert_eq!(t.reason, "system-disk-read-storm");
        assert_eq!(t.source.as_str(), "system disk read storm");
        assert!(wd_trip_report(t.clone(), &h, floor >> 20, 10).contains("*** RAM WATCHDOG TRIP [system-disk-read-storm]"));
        assert!(wd_trip_report(t, &h, floor >> 20, 10).contains("DOMINANT SOURCE: system disk read storm"));

        let mut h = wd_hist(WD_HISTORY_POLLS, p);
        for (i, s) in h.iter_mut().enumerate() {
            s.sys_read = Some((i as u64) * 500 * mib);
            s.proc_read = Some((i as u64) * 200 * mib);
            s.proc_read_ops = Some((i as u64) * 30_000);
        }
        assert_eq!(wd_evaluate(&h, floor, 0, 0, false).unwrap().reason, "system-disk-read-storm");

        let mut h = wd_hist(WD_HISTORY_POLLS, p);
        for (i, s) in h.iter_mut().enumerate() {
            s.sys_write = Some((i as u64) * 30 * mib);
            s.proc_write = Some((i as u64) * 30 * mib);
            s.proc_read_ops = Some(0);
            s.sys_elapsed = Some((i as u64) * WD_POLL_US);
        }
        assert_eq!(wd_evaluate(&h, floor, 0, 0, false).unwrap().reason, "system-disk-write-storm");

        let mut h = wd_hist(WD_HISTORY_POLLS, p);
        for (i, s) in h.iter_mut().enumerate() {
            if i < WD_HISTORY_POLLS - (WD_THRASH_US / WD_POLL_US) as usize { s.trims = 0; s.shed = 0; s.rebounds = 0; }
            else { s.trims = 4; s.shed = 0; s.rebounds = 3; }
        }
        assert_eq!(wd_evaluate(&h, floor, 0, 0, false).unwrap().reason, "anon-commit-thrash");

        let mut h = wd_hist(WD_HISTORY_POLLS, p);
        for (i, s) in h.iter_mut().enumerate() {
            s.avail = Some(if i < WD_HISTORY_POLLS - (WD_SUSTAINED_US / WD_POLL_US) as usize { floor + 256 * mib + 5 * gib } else { floor + 256 * mib });
        }
        assert_eq!(wd_evaluate(&h, floor, 0, 0, false).unwrap().reason, "ram-collapse");
    }

    #[test]
    fn watchdog_trip_report_identifies_source_and_all_telemetry() {
        let mib: u64 = 1 << 20;
        let gib: u64 = 1 << 30;
        let floor = 512 * mib;
        let p = WdPoint {
            avail: Some(floor + 128 * mib),
            pf: Some(2200 * mib),
            sys_read: Some(400 * mib * 500),
            sys_write: Some(20 * mib * 500),
            sys_busy: Some(40 * 500_000),
            sys_elapsed: Some(100 * 500_000),
            proc_read: Some(10 * mib * 500),
            proc_read_ops: Some(2_000 * 500),
            proc_write: Some(mib * 500),
            top_write: 0,
            private_commit: 11 * gib,
            trims: 3,
            shed: 150 * mib,
            rebounds: 1,
            mat_bytes: 0, scratch_bytes: 0, tl_bytes: 0, exact_res: 0, matbuf_live: 0,
            disks: Default::default(),
            disk_letters: [0; WD_MAX_DISKS],
        };
        let h = wd_hist(WD_HISTORY_POLLS, p);
        let trip = WdTrip { reason: "system-disk-read-storm", source: "system disk read storm".to_string() };
        let r = wd_trip_report(trip, &h, floor >> 20, 42);
        for token in ["*** RAM WATCHDOG TRIP [system-disk-read-storm]", "DOMINANT SOURCE: system disk read storm",
            "sys-disk read=", "busy=", "RAM avail=", "floor=", "pagefile-in-use=",
            "process read=", "private-commit=", "governor trims=", "EXIT-3 REPORT", "STRATA_WATCHDOG=0"] {
            assert!(r.contains(token), "missing {token} in {r}");
        }
    }

    #[test]
    fn generalized_watchdog_never_trips_healthy_high_utilization() {
        let gib: u64 = 1 << 30;
        let floor = 512 << 20;
        let mut p = WdPoint { avail: Some(14 * gib), pf: Some(3 * gib), sys_read: Some(400 * (1 << 20) * 500), sys_busy: Some(20 * 500_000), sys_elapsed: Some(100 * 500_000), trims: 20, shed: 20 * (64 << 20), ..Default::default() };
        p.sys_write = Some(2 * (1 << 20) * 500);
        for _ in 0..WD_HISTORY_POLLS - 1 { p.pf = Some(3 * gib); }
        let h = wd_hist(WD_HISTORY_POLLS, p);
        assert!(wd_evaluate(&h, floor, 0, 0, false).is_none());
    }

    #[test]
    fn watchdog_sustained_window_trips_storms_within_three_seconds() {
        let mib: u64 = 1 << 20;
        let gib: u64 = 1 << 30;
        let floor = 512 * mib;
        let point = |avail: Option<u64>| WdPoint {
            avail,
            pf: Some(1000 * mib),
            sys_read: Some(0),
            sys_write: Some(0),
            sys_busy: Some(0),
            sys_elapsed: Some(0),
            proc_read: Some(0),
            proc_read_ops: Some(0),
            proc_write: Some(0),
            top_write: 0,
            private_commit: 10 * gib,
            trims: 0,
            shed: 0,
            rebounds: 0, mat_bytes: 0, scratch_bytes: 0, tl_bytes: 0, exact_res: 0, matbuf_live: 0, disks: Default::default(), disk_letters: [0; WD_MAX_DISKS],
        };
        let sat = Some(floor + 256 * mib);
        assert_eq!(WD_SUSTAINED_US, 2_000_000);
        assert_eq!(WD_THRASH_US, 6_000_000);
        assert_eq!(WD_POLL_US, 100_000);

        let h: std::collections::VecDeque<WdPoint> = (0..21).map(|i| {
            let mut p = point(sat);
            p.sys_elapsed = Some((i as u64) * WD_POLL_US);
            p.sys_read = Some((i as u64) * 160 * mib);
            p.proc_read = Some((i as u64) * 160 * mib);
            p.proc_read_ops = Some((i as u64) * 6_000);
            p.sys_busy = Some((i as u64) * 60 * 1_000);
            p
        }).collect();
        let t = wd_evaluate(&h, floor, 0, 0, false).unwrap();
        assert_eq!(t.reason, "system-disk-read-storm");
        let report = wd_trip_report(t, &h, floor >> 20, 3);
        assert!(report.contains("*** RAM WATCHDOG TRIP [system-disk-read-storm] — DOMINANT SOURCE: system disk read storm"));
        assert!(report.contains("sys-disk read=1600.0 MiB/s"));
        assert!(report.contains("EXIT-3 REPORT"));

        let h: std::collections::VecDeque<WdPoint> = (0..21).map(|i| {
            let mut p = point(sat);
            p.sys_elapsed = Some((i as u64) * WD_POLL_US);
            p.sys_write = Some((i as u64) * 6 * mib);
            p.proc_write = Some((i as u64) * 6 * mib);
            p
        }).collect();
        assert_eq!(wd_evaluate(&h, floor, 0, 0, false).unwrap().reason, "system-disk-write-storm");

        let h: std::collections::VecDeque<WdPoint> = (0..21).map(|i| {
            let mut p = point(sat);
            p.sys_elapsed = Some((i as u64) * WD_POLL_US);
            p.sys_busy = Some((i as u64) * 99 * 1_000);
            p
        }).collect();
        assert_eq!(wd_evaluate(&h, floor, 0, 0, false).unwrap().reason, "disk-saturation");

        let h: std::collections::VecDeque<WdPoint> = (0..21).map(|i| {
            let mut p = point(sat);
            p.sys_elapsed = Some((i as u64) * WD_POLL_US);
            p.pf = Some(1000 * mib + (i as u64) * 8 * mib);
            p
        }).collect();
        assert_eq!(wd_evaluate(&h, floor, 0, 0, false).unwrap().reason, "pagefile-spill");

        let h: std::collections::VecDeque<WdPoint> = (0..21).map(|i| {
            let mut p = point(sat);
            p.sys_elapsed = Some((i as u64) * WD_POLL_US);
            if i == 0 { p.avail = Some(floor + 256 * mib + 2 * gib); }
            p
        }).collect();
        assert_eq!(wd_evaluate(&h, floor, 0, 0, false).unwrap().reason, "ram-collapse");

        let h: std::collections::VecDeque<WdPoint> = (0..61).map(|i| {
            let mut p = point(sat);
            p.sys_elapsed = Some((i as u64) * WD_POLL_US);
            p.trims = (i as u64) / 15;
            p.rebounds = (i as u64) / 20;
            p
        }).collect();
        assert_eq!(h.len(), 61);
        assert_eq!(wd_evaluate(&h, floor, 0, 0, false).unwrap().reason, "anon-commit-thrash");
    }

    #[test]
    fn watchdog_sustained_window_ignores_prefill_transients() {
        let mib: u64 = 1 << 20;
        let gib: u64 = 1 << 30;
        let floor = 512 * mib;
        let point = |avail: Option<u64>| WdPoint {
            avail,
            pf: Some(1000 * mib),
            sys_read: Some(0),
            sys_write: Some(0),
            sys_busy: Some(0),
            sys_elapsed: Some(0),
            proc_read: Some(0),
            proc_read_ops: Some(0),
            proc_write: Some(0),
            top_write: 0,
            private_commit: 10 * gib,
            trims: 0,
            shed: 0,
            rebounds: 0, mat_bytes: 0, scratch_bytes: 0, tl_bytes: 0, exact_res: 0, matbuf_live: 0, disks: Default::default(), disk_letters: [0; WD_MAX_DISKS],
        };
        let sat = Some(floor + 256 * mib);

        let h: std::collections::VecDeque<WdPoint> = (0..21).map(|i| {
            let mut p = point(sat);
            p.sys_elapsed = Some((i as u64) * WD_POLL_US);
            p.sys_read = Some((i as u64) * 40 * mib);
            p.proc_read = Some((i as u64) * 40 * mib);
            p.proc_read_ops = Some((i as u64) * 200);
            p.sys_busy = Some((i as u64) * 65 * 1_000);
            p
        }).collect();
        assert!(wd_evaluate(&h, floor, 0, 0, false).is_none());

        let h: std::collections::VecDeque<WdPoint> = (0..21).map(|i| {
            let mut p = point(Some(14 * gib));
            p.sys_read = Some((i as u64) * 160 * mib);
            p.proc_read = Some((i as u64) * 160 * mib);
            p.proc_read_ops = Some((i as u64) * 6_000);
            p.sys_elapsed = Some((i as u64) * WD_POLL_US);
            p
        }).collect();
        let t = wd_evaluate(&h, floor, 0, 0, false).unwrap();
        assert_eq!(t.reason, "system-disk-read-storm");

        let h: std::collections::VecDeque<WdPoint> = (0..21).map(|i| {
            let mut p = point(sat);
            p.sys_elapsed = Some((i as u64) * WD_POLL_US);
            p.sys_read = Some((i as u64) * 729 * mib / 10);
            p.sys_busy = Some((i as u64) * 63 * 1_000);
            p.proc_read_ops = Some((i as u64) * 100);
            p.disks[0] = PerDiskPoint {
                read: Some((i as u64) * 729 * mib / 10),
                write: Some(0),
                busy: Some((i as u64) * 63 * 1_000),
                _read_ops: Some((i as u64) * 100),
            };
            p.disk_letters[0] = b'C';
            p
        }).collect();
        assert!(wd_evaluate(&h, floor, 0, 0, false).is_none());

        let h: std::collections::VecDeque<WdPoint> = (0..21).map(|i| {
            let mut p = point(sat);
            p.sys_elapsed = Some((i as u64) * WD_POLL_US);
            p.sys_read = Some(if i == 0 { 0 } else { 275 * mib });
            p.sys_busy = Some(if i == 0 { 0 } else { WD_POLL_US });
            p
        }).collect();
        assert!(wd_evaluate(&h, floor, 0, 0, false).is_none());

        let h: std::collections::VecDeque<WdPoint> = (0..21).map(|i| {
            let mut p = point(sat);
            p.sys_elapsed = Some((i as u64) * WD_POLL_US);
            p.sys_write = Some((i as u64) * (WD_WRITE_RATE_BPS / 10));
            p.pf = Some(1000 * mib + (i as u64) * 2 * mib);
            p
        }).collect();
        assert!(wd_evaluate(&h, floor, 0, 0, false).is_none());

        let h: std::collections::VecDeque<WdPoint> = (0..5).map(|i| {
            let mut p = point(Some(floor + 256 * mib + 512 * mib));
            if i > 0 { p.avail = sat; }
            p
        }).collect();
        assert!(wd_evaluate(&h, floor, 0, 0, false).is_none());

        let h: std::collections::VecDeque<WdPoint> = (0..61).map(|i| {
            let mut p = point(sat);
            p.sys_elapsed = Some((i as u64) * WD_POLL_US);
            p.trims = (i as u64) / 30;
            p.shed = ((i as u64) / 30) * 128 * mib;
            p
        }).collect();
        assert!(wd_evaluate(&h, floor, 0, 0, false).is_none());
    }

    #[test]
    fn watchdog_fast_window_ignores_prefill_transients() {
        let mib: u64 = 1 << 20;
        let gib: u64 = 1 << 30;
        let floor = 512 * mib;
        let sat = Some(floor + 256 * mib);
        let point = |avail: Option<u64>| WdPoint {
            avail,
            pf: Some(1000 * mib),
            sys_read: Some(0),
            sys_write: Some(0),
            sys_busy: Some(0),
            sys_elapsed: Some(0),
            proc_read: Some(0),
            proc_read_ops: Some(0),
            proc_write: Some(0),
            top_write: 0,
            private_commit: 10 * gib,
            trims: 0,
            shed: 0,
            rebounds: 0, mat_bytes: 0, scratch_bytes: 0, tl_bytes: 0, exact_res: 0, matbuf_live: 0, disks: Default::default(), disk_letters: [0; WD_MAX_DISKS],
        };
        let prev_decode = DECODE_STARTED.swap(true, std::sync::atomic::Ordering::Relaxed);

        let h: std::collections::VecDeque<WdPoint> = (0..21).map(|i| {
            let mut p = point(sat);
            p.sys_elapsed = Some((i as u64) * WD_POLL_US);
            p.sys_read = Some((i as u64) * 55 * mib);
            p.proc_read = Some((i as u64) * 55 * mib);
            p.proc_read_ops = Some((i as u64) * 200);
            p.sys_busy = Some((i as u64) * 65 * 1_000);
            p
        }).collect();
        assert!(wd_evaluate(&h, floor, 0, 0, false).is_none());

        let h: std::collections::VecDeque<WdPoint> = (0..21).map(|i| {
            let mut p = point(sat);
            p.sys_elapsed = Some((i as u64) * WD_POLL_US);
            p.sys_read = Some((i as u64) * 744 * mib / 10);
            p.proc_read = Some((i as u64) * 744 * mib / 10);
            p.proc_read_ops = Some((i as u64) * 905 / 10);
            p.sys_busy = Some((i as u64) * 27 * 1_000);
            p.disks[0] = PerDiskPoint {
                read: Some((i as u64) * 744 * mib / 10),
                write: Some(0),
                busy: Some((i as u64) * 27 * 1_000),
                _read_ops: Some((i as u64) * 905 / 10),
            };
            p.disk_letters[0] = b'C';
            p
        }).collect();
        assert!(wd_evaluate(&h, floor, 0, 0, true).is_none());

        let h: std::collections::VecDeque<WdPoint> = (0..21).map(|i| {
            let mut p = point(sat);
            p.sys_elapsed = Some((i as u64) * WD_POLL_US);
            p.sys_read = Some(if i <= 16 { 0 } else { ((i - 16) as u64) * 200 * mib });
            p.proc_read_ops = Some((i as u64) * 905 / 10);
            p.sys_busy = Some((i as u64) * 27 * 1_000);
            p
        }).collect();
        assert!(wd_evaluate(&h, floor, 0, 0, true).is_none());

        let h: std::collections::VecDeque<WdPoint> = (0..21).map(|i| {
            let mut p = point(sat);
            p.sys_elapsed = Some((i as u64) * WD_POLL_US);
            p.sys_read = Some((i as u64) * 55 * mib);
            p.sys_busy = Some((i as u64) * 95 * 1_000);
            p
        }).collect();
        assert!(wd_evaluate(&h, floor, 0, 0, false).is_none());

        let h: std::collections::VecDeque<WdPoint> = (0..21).map(|i| {
            let mut p = point(sat);
            p.sys_elapsed = Some((i as u64) * WD_POLL_US);
            p.disks[0] = PerDiskPoint {
                read: Some((i as u64) * 30 * mib),
                write: Some(0),
                busy: Some((i as u64) * 77 * 1_000),
                _read_ops: Some((i as u64) * 2_000),
            };
            p.disk_letters[0] = b'C';
            p
        }).collect();
        assert!(wd_evaluate(&h, floor, 0, 0, true).is_none());

        DECODE_STARTED.store(prev_decode, std::sync::atomic::Ordering::Relaxed);
    }

    #[test]
    fn watchdog_burst_window_trips_subsecond_storms() {
        let mib: u64 = 1 << 20;
        let gib: u64 = 1 << 30;
        let floor = 512 * mib;
        assert_eq!(WD_BURST_US, 300_000);
        assert_eq!(WD_READ_PEAK_US, 1_000_000);
        let point = |avail: Option<u64>| WdPoint {
            avail,
            pf: Some(1000 * mib),
            sys_read: Some(0),
            sys_write: Some(0),
            sys_busy: Some(0),
            sys_elapsed: Some(0),
            proc_read: Some(0),
            proc_read_ops: Some(0),
            proc_write: Some(0),
            top_write: 0,
            private_commit: 10 * gib,
            trims: 0,
            shed: 0,
            rebounds: 0, mat_bytes: 0, scratch_bytes: 0, tl_bytes: 0, exact_res: 0, matbuf_live: 0, disks: Default::default(), disk_letters: [0; WD_MAX_DISKS],
        };
        let sat = Some(floor + 256 * mib);

        let w = |i: usize| -> u64 {
            if i <= 14 { (i as u64) * 3 * mib }
            else if i <= 17 { 42 * mib }
            else { (42 + 6 * (i as u64 - 17)) * mib }
        };
        let h: std::collections::VecDeque<WdPoint> = (0..21).map(|i| {
            let mut p = point(sat);
            p.sys_elapsed = Some((i as u64) * WD_POLL_US);
            p.sys_write = Some(w(i));
            p.proc_write = Some(w(i));
            p
        }).collect();
        let t = wd_evaluate(&h, floor, 0, 0, false).unwrap();
        assert_eq!(t.reason, "system-disk-write-storm");
        let report = wd_trip_report(t, &h, floor >> 20, 3);
        assert!(report.contains("*** RAM WATCHDOG TRIP [system-disk-write-storm] — DOMINANT SOURCE: system disk write-storm 30.0 MiB/s/2s"));
        assert!(report.contains("1s-peak-read=0.0 MiB/s 300ms-burst-write=60.0 MiB/s"));

        let h: std::collections::VecDeque<WdPoint> = (0..21).map(|i| {
            let mut p = point(sat);
            p.sys_elapsed = Some((i as u64) * WD_POLL_US);
            p.sys_read = Some(if i <= 16 { 0 } else { ((i - 16) as u64) * 900 * mib });
            p.proc_read = Some(if i <= 16 { 0 } else { ((i - 16) as u64) * 900 * mib });
            p.sys_busy = Some(if i <= 16 { 0 } else { ((i - 16) as u64) * 99 * 1_000 });
            p.proc_read_ops = Some(if i <= 16 { 0 } else { ((i - 16) as u64) * 2_000 });
            p
        }).collect();
        assert_eq!(wd_evaluate(&h, floor, 0, 0, false).unwrap().reason, "system-disk-read-storm");

        let h: std::collections::VecDeque<WdPoint> = (0..21).map(|i| {
            let mut p = point(sat);
            p.sys_elapsed = Some((i as u64) * WD_POLL_US);
            p.sys_read = Some((i as u64) * 55 * mib);
            p.sys_busy = Some((i as u64) * 65 * 1_000);
            p.proc_read_ops = Some((i as u64) * 200);
            p
        }).collect();
        assert!(wd_evaluate(&h, floor, 0, 0, false).is_none());

        let h: std::collections::VecDeque<WdPoint> = (0..21).map(|i| {
            let mut p = point(Some(14 * gib));
            p.sys_write = Some(w(i));
            p.proc_write = Some(w(i));
            p.sys_elapsed = Some((i as u64) * WD_POLL_US);
            p
        }).collect();
        assert_eq!(wd_evaluate(&h, floor, 0, 0, false).unwrap().reason, "system-disk-write-storm");
    }

    #[test]
    fn wd_start_idx_prefers_nearest_span_and_resists_jitter() {
        let p = |e: u64| WdPoint { sys_elapsed: Some(e), ..Default::default() };
        let mut h: std::collections::VecDeque<WdPoint> = [0, 400_000, 900_000, 1_300_000, 1_700_000, 2_100_000]
            .iter().map(|&e| p(e)).collect();
        assert_eq!(wd_start_idx(&h, WD_BURST_US), Some((4, 400_000)));
        assert_eq!(wd_start_idx(&h, WD_READ_PEAK_US), Some((2, 1_200_000)));
        assert_eq!(wd_start_idx(&h, WD_SUSTAINED_US), Some((0, 2_100_000)));
        h.push_back(p(2_200_000));
        assert_eq!(wd_start_idx(&h, WD_BURST_US), Some((4, 500_000)));
    }

    #[test]
    fn watchdog_burst_detects_short_write_burst_under_jittery_polls() {
        let mib: u64 = 1 << 20;
        let gib: u64 = 1 << 30;
        let floor = 512 * mib;
        let elapsed = [0, 100_000, 200_000, 300_000, 1_100_000, 1_200_000, 1_300_000, 1_400_000];
        let cumw = [0, 0, 0, 0, 0, 200_000, 400_000, 600_000];
        let h: std::collections::VecDeque<WdPoint> = (0..elapsed.len()).map(|i| WdPoint {
            avail: Some(14 * gib),
            pf: Some(1000 * mib),
            sys_write: Some(cumw[i]),
            sys_elapsed: Some(elapsed[i]),
            proc_write: Some(cumw[i]),
            ..Default::default()
        }).collect();
        assert_eq!(wd_start_idx(&h, WD_BURST_US), Some((4, 300_000)));
        let t = wd_evaluate(&h, floor, 0, 0, false).unwrap();
        assert_eq!(t.reason, "system-disk-write-storm");
        assert!(t.source.contains("300ms-burst"), "source: {}", t.source);
    }

    #[test]
    fn watchdog_trip_report_averages_top_ext_over_matching_2s_window() {
        let mib: u64 = 1 << 20;
        let gib: u64 = 1 << 30;
        let floor = 512 * mib;
        let h: std::collections::VecDeque<WdPoint> = (0..21).map(|i| WdPoint {
            avail: Some(floor + 256 * mib),
            pf: Some(1000 * mib),
            sys_read: Some(0),
            sys_write: Some((i as u64) * 8 * mib / 10),
            sys_busy: Some(0),
            sys_elapsed: Some((i as u64) * WD_POLL_US),
            proc_read: Some(0),
            proc_read_ops: Some(0),
            proc_write: Some((i as u64) * 2 * mib / 10),
            top_write: (i as u64) * 4 * mib / 10,
            private_commit: 10 * gib,
            trims: 0, shed: 0, rebounds: 0,
            ..Default::default()
        }).collect();
        let trip = WdTrip { reason: "system-disk-write-storm", source: "system disk write-storm 1.6 MiB/s/2s".to_string() };
        let report = wd_trip_report(trip, &h, floor >> 20, 3);
        assert!(report.contains("top-ext unknown 4.0 MiB/s (50%, process-global not per-disk)"), "report: {report}");
    }

    #[test]
    fn watchdog_per_disk_storms_trip_with_disk_identity() {
        let mib: u64 = 1 << 20;
        let gib: u64 = 1 << 30;
        let floor = 512 * mib;
        let sat = Some(floor + 256 * mib);
        let ramp = |step: u64| -> Vec<u64> { (0..21).map(|i| (i as u64) * step).collect() };
        let hist = |avail: Option<u64>, letter: u8, reads: &[u64], writes: &[u64], busys: &[u64], opss: &[u64]| {
            let mut h: std::collections::VecDeque<WdPoint> = std::collections::VecDeque::new();
            for i in 0..21 {
                let mut p = WdPoint {
                    avail,
                    pf: Some(1000 * mib),
                    sys_read: Some(0),
                    sys_write: Some(0),
                    sys_busy: Some(0),
                    sys_elapsed: Some((i as u64) * WD_POLL_US),
                    proc_read: Some(reads[i]),
                    proc_read_ops: Some(opss[i]),
                    proc_write: Some(writes[i]),
                    top_write: 0,
                    private_commit: 10 * gib,
                    trims: 0,
                    shed: 0,
                    rebounds: 0,
                    mat_bytes: 0, scratch_bytes: 0, tl_bytes: 0, exact_res: 0, matbuf_live: 0,
                    disks: Default::default(),
                    disk_letters: [0; WD_MAX_DISKS],
                };
                p.disks[0] = PerDiskPoint { read: Some(reads[i]), write: Some(writes[i]), busy: Some(busys[i]), _read_ops: Some(opss[i]) };
                p.disk_letters[0] = letter;
                h.push_back(p);
            }
            h
        };
        let z: Vec<u64> = vec![0; 21];

        let h = hist(sat, b'E', &z, &ramp(4 * mib), &z, &z);
        let t = wd_evaluate(&h, floor, 0, 0, true).unwrap();
        assert_eq!(t.reason, "system-disk-write-storm");
        assert!(t.source.contains("E:"), "source: {}", t.source);
        assert!(t.source.contains("write-storm 40.0 MiB/s"), "source: {}", t.source);
        let report = wd_trip_report(t.clone(), &h, floor >> 20, 3);
        assert!(report.contains("disks: E: r=0.0 w=40.0"));
        assert!(report.contains("cumW=80MiB"));

        let h = hist(Some(14 * gib), b'E', &z, &ramp(4 * mib), &z, &z);
        let t = wd_evaluate(&h, floor, 0, 0, false).unwrap();
        assert_eq!(t.reason, "system-disk-write-storm");
        assert!(t.source.contains("E:"), "source: {}", t.source);
        assert!(t.source.contains("write-storm 40.0 MiB/s"), "source: {}", t.source);

        let h = hist(sat, b'E', &z, &ramp(4 * mib), &z, &z);
        assert_eq!(wd_evaluate(&h, floor, 0, 0, false).unwrap().reason, "system-disk-write-storm");

        let h = hist(sat, b'E', &z, &ramp(3 * mib), &z, &z);
        let t = wd_evaluate(&h, floor, 0, 0, true).unwrap();
        assert!(t.source.contains("write-storm 30.0 MiB/s"), "source: {}", t.source);

        let burst: Vec<u64> = (0..21).map(|i| if i <= 16 { 0 } else { ((i - 16) as u64) * mib / 5 }).collect();
        let h = hist(Some(14 * gib), b'E', &z, &burst, &z, &z);
        let t = wd_evaluate(&h, floor, 0, 0, false).unwrap();
        assert!(t.source.contains("E:"), "source: {}", t.source);
        assert!(t.source.contains("write-storm(300ms-burst) 2.0 MiB/s"), "source: {}", t.source);

        let h = hist(Some(14 * gib), b'E', &z, &ramp(mib / 5), &z, &z);
        let t = wd_evaluate(&h, floor, 0, 0, false).unwrap();
        assert!(t.source.contains("E:"), "source: {}", t.source);
        assert!(t.source.contains("write-storm 2.0 MiB/s"), "source: {}", t.source);

        let h = hist(Some(14 * gib), b'E', &z, &ramp(2 * mib / 5), &z, &z);
        let t = wd_evaluate(&h, floor, 0, 0, false).unwrap();
        assert!(t.source.contains("write-storm 4.0 MiB/s"), "source: {}", t.source);

        let h = hist(Some(14 * gib), b'D', &z, &ramp(8 * mib / 5), &z, &z);
        let t = wd_evaluate(&h, floor, 0, 0, false).unwrap();
        assert!(t.source.contains("D:"), "source: {}", t.source);
        assert!(t.source.contains("write-storm 16.0 MiB/s"), "source: {}", t.source);

        let h = hist(Some(14 * gib), b'C', &z, &ramp(8 * mib / 5), &z, &z);
        let t = wd_evaluate(&h, floor, 0, 0, false).unwrap();
        assert!(t.source.contains("C:"), "source: {}", t.source);
        assert!(t.source.contains("write-storm 16.0 MiB/s"), "source: {}", t.source);

        let h = hist(sat, b'C', &z, &ramp(6 * mib / 5), &z, &z);
        let t = wd_evaluate(&h, floor, 0, 0, false).unwrap();
        assert!(t.source.contains("write-storm 12.0 MiB/s"), "source: {}", t.source);

        let h = hist(sat, b'C', &z, &ramp(6 * mib), &z, &z);
        let t = wd_evaluate(&h, floor, 0, 0, false).unwrap();
        assert_eq!(t.reason, "system-disk-write-storm");
        assert!(t.source.contains("C:"), "source: {}", t.source);
        assert!(t.source.contains("write-storm 60.0 MiB/s"), "source: {}", t.source);

        let w18: Vec<u64> = (0..21).map(|i| if i <= 14 { 0 } else { ((i - 14) as u64) * 6 * mib }).collect();
        let h = hist(sat, b'E', &z, &w18, &z, &z);
        let t = wd_evaluate(&h, floor, 0, 0, true).unwrap();
        assert_eq!(t.reason, "system-disk-write-storm");
        assert!(t.source.contains("E:"), "source: {}", t.source);
        assert!(t.source.contains("write-storm 18.0 MiB/s"), "source: {}", t.source);
        assert!(wd_trip_report(t, &h, floor >> 20, 3).contains("cumW=36MiB"));

        let mut h = hist(Some(14 * gib), b'E', &z, &w18, &z, &z);
        h.pop_front();
        h.pop_front();
        let t = wd_evaluate(&h, floor, 0, 0, false).unwrap();
        assert_eq!(t.reason, "system-disk-write-storm");
        assert!(t.source.contains("E:"), "source: {}", t.source);
        assert!(t.source.contains("write-storm(300ms-burst) 60.0 MiB/s"), "source: {}", t.source);

        let wc: Vec<u64> = (0..21).map(|i| if i <= 17 { 0 } else { ((i - 17) as u64) * 13 * mib / 10 }).collect();
        let mut h = hist(Some(14 * gib), b'C', &z, &wc, &z, &z);
        h.pop_front();
        h.pop_front();
        let t = wd_evaluate(&h, floor, 0, 0, false).unwrap();
        assert!(t.source.contains("C:"), "source: {}", t.source);
        assert!(t.source.contains("write-storm(300ms-burst) 13.0 MiB/s"), "source: {}", t.source);

        let h = hist(sat, b'E', &ramp(200 * mib), &z, &ramp(60 * 1_000), &ramp(6_000));
        let t = wd_evaluate(&h, floor, 0, 0, true).unwrap();
        assert_eq!(t.reason, "system-disk-read-storm");
        assert!(t.source.contains("E:"), "source: {}", t.source);
        assert!(t.source.contains("read-storm 2000.0 MiB/s"), "source: {}", t.source);

        let h = hist(Some(14 * gib), b'E', &ramp(220 * mib), &z, &ramp(65 * 1_000), &ramp(100));
        assert!(wd_evaluate(&h, floor, 0, 0, false).is_none());

        let h = hist(Some(14 * gib), b'E', &ramp(8 * mib), &z, &ramp(65 * 1_000), &ramp(2_000));
        assert!(wd_evaluate(&h, floor, 0, 0, false).is_none());

        let h = hist(Some(14 * gib), b'C', &ramp(8 * mib), &z, &ramp(65 * 1_000), &ramp(2_000));
        assert!(wd_evaluate(&h, floor, 0, 0, false).is_none());
    }

    fn wd_ext_hist(total: usize, bursts: &[usize], step: u64) -> std::collections::VecDeque<WdPoint> {
        let mut cumw = 0u64;
        (0..total).map(|i| {
            if bursts.iter().any(|&s| i >= s && i < s + 3) { cumw += step; }
            let mut disks = [PerDiskPoint::default(); WD_MAX_DISKS];
            disks[0] = PerDiskPoint { read: Some(0), write: Some(cumw), busy: Some(0), _read_ops: Some(0) };
            let mut disk_letters = [0u8; WD_MAX_DISKS];
            disk_letters[0] = b'C';
            WdPoint {
                avail: Some(14 << 30),
                pf: Some(1000 << 20),
                sys_read: Some(0),
                sys_write: Some(cumw),
                sys_busy: Some(0),
                sys_elapsed: Some((i as u64) * WD_POLL_US),
                proc_read: Some(0),
                proc_read_ops: Some(0),
                proc_write: Some(0),
                top_write: 0,
                private_commit: 10 << 30,
                trims: 0,
                shed: 0,
                rebounds: 0,
                disks,
                disk_letters,
                ..Default::default()
            }
        }).collect()
    }

    #[test]
    fn watchdog_external_only_writes_do_not_trip() {
        let mib = 1u64 << 20;
        let floor = 512 * mib;
        let h = wd_ext_hist(31, &[10], 170 * mib / 1000);
        let at_peak: std::collections::VecDeque<WdPoint> = h.iter().take(13).copied().collect();
        assert!((wd_window_rate(&at_peak, WD_BURST_US, |p| p.disks[0].write) - 1.7).abs() < 0.01);
        assert_eq!(wd_window_rate(&at_peak, WD_SUSTAINED_US, |p| p.sys_write), 0.0);
        assert!(wd_peak_rate_exceeds_us(&at_peak, WD_BURST_US, |p| p.disks[0].write, WD_WRITE_RATE_BPS));
        assert!(wd_peak_rate_exceeds_us(&at_peak, WD_READ_PEAK_US, |p| p.disks[0].write, WD_WRITE_RATE_BPS / 2));
        for n in 1..=h.len() {
            let prefix: std::collections::VecDeque<WdPoint> = h.iter().take(n).copied().collect();
            assert!(wd_evaluate(&prefix, floor, 0, 0, false).is_none(), "tripped at poll {n}");
        }
        let mut noisy = h.clone();
        for (i, p) in noisy.iter_mut().enumerate() { p.proc_write = Some((i as u64) * 2 * 1024); }
        assert!(wd_evaluate(&noisy, floor, 0, 0, false).is_none(), "stderr-scale proc_write must not count as engine-caused");

        let h = wd_ext_hist(31, &[10, 20], 170 * mib / 1000);
        for n in 1..=h.len() {
            let prefix: std::collections::VecDeque<WdPoint> = h.iter().take(n).copied().collect();
            assert!(wd_evaluate(&prefix, floor, 0, 0, false).is_none(), "repeated external bursts tripped at poll {n}");
        }
        let h: std::collections::VecDeque<WdPoint> = (0..31).map(|i| {
            let mut p = wd_ext_hist(1, &[], 0).pop_front().unwrap();
            let w = (i as u64) * 2 * mib;
            p.sys_write = Some(w);
            p.disks[0].write = Some(w);
            p
        }).collect();
        assert!(wd_evaluate(&h, floor, 0, 0, false).is_none(), "external-only sustained write must not trip");
        assert!(wd_trip_report(WdTrip { reason: "ram-floor-breach", source: "RAM floor breach".to_string() }, &h, floor >> 20, 3)
            .contains("external-only-write="), "external-only attribution note missing");
    }

    #[test]
    fn watchdog_engine_caused_burst_trips_immediately() {
        let mib = 1u64 << 20;
        let floor = 512 * mib;
        let mut h = wd_ext_hist(31, &[10], 170 * mib / 1000);
        for p in h.iter_mut() { p.proc_write = p.sys_write; }
        let prefix: std::collections::VecDeque<WdPoint> = h.iter().take(13).copied().collect();
        let t = wd_evaluate(&prefix, floor, 0, 0, false).unwrap();
        assert_eq!(t.reason, "system-disk-write-storm");
        assert!(t.source.contains("write-storm(300ms-burst)"), "source: {}", t.source);

        let mut h = wd_ext_hist(61, &[58], 170 * mib / 1000);
        for (i, p) in h.iter_mut().enumerate() {
            p.private_commit += (i as u64) * 80 * mib / 60;
            p.proc_write = p.sys_write;
        }
        let t = wd_evaluate(&h, floor, 0, 0, false).unwrap();
        assert_eq!(t.reason, "system-disk-write-storm");
        assert!(t.source.contains("write-storm(300ms-burst)"), "source: {}", t.source);

        let mut h = wd_ext_hist(61, &[58], 170 * mib / 1000);
        for (i, p) in h.iter_mut().enumerate() {
            p.pf = Some(p.pf.unwrap_or(0) + (i as u64) * 64 * mib / 60);
            p.proc_write = p.sys_write;
        }
        let t = wd_evaluate(&h, floor, 0, 0, false).unwrap();
        assert_eq!(t.reason, "system-disk-write-storm");
        assert!(t.source.contains("write-storm(300ms-burst)"), "source: {}", t.source);
    }

    #[test]
    fn watchdog_external_write_burst_with_commit_growth_does_not_trip() {
        let mib = 1u64 << 20;
        let floor = 512 * mib;
        let mut h = wd_ext_hist(61, &[10, 30, 58], 170 * mib / 1000);
        for (i, p) in h.iter_mut().enumerate() {
            p.private_commit = (4 << 30) + (i as u64) * 180 * mib;
            p.pf = Some(1000 << 20);
        }
        for n in 1..=h.len() {
            let prefix: std::collections::VecDeque<WdPoint> = h.iter().take(n).copied().collect();
            assert!(wd_evaluate(&prefix, floor, 0, 0, false).is_none(), "tripped at poll {n}");
        }
        assert!(wd_trip_report(WdTrip { reason: "ram-floor-breach", source: "RAM floor breach".to_string() }, &h, floor >> 20, 3)
            .contains("external-only-write="), "external-only attribution note missing");

        for (i, p) in h.iter_mut().enumerate() {
            p.avail = Some(floor + 64 * mib);
            p.pf = Some((1000 << 20) + (i as u64) * 16 * mib);
        }
        let t = wd_evaluate(&h, floor, 0, 0, false).unwrap();
        assert_eq!(t.reason, "pagefile-spill");
    }

    #[test]
    fn watchdog_engine_sustained_write_trips_within_three_seconds() {
        let mib = 1u64 << 20;
        let floor = 512 * mib;
        let h: std::collections::VecDeque<WdPoint> = (0..31).map(|i| {
            WdPoint {
                avail: Some(14 << 30),
                pf: Some(1000 << 20),
                sys_write: Some((i as u64) * 2 * mib),
                sys_elapsed: Some((i as u64) * WD_POLL_US),
                proc_write: Some((i as u64) * 2 * mib),
                private_commit: 10 << 30,
                ..Default::default()
            }
        }).collect();
        let mut trip_at = None;
        for n in 1..=h.len() {
            let prefix: std::collections::VecDeque<WdPoint> = h.iter().take(n).copied().collect();
            if let Some(t) = wd_evaluate(&prefix, floor, 0, 0, false) {
                assert!(n <= 30, "sustained trip too late at poll {n}");
                assert_eq!(t.reason, "system-disk-write-storm");
                assert!(t.source.contains("write-storm") && t.source.contains("20.0 MiB/s"), "source: {}", t.source);
                trip_at = Some(n);
                break;
            }
        }
        assert!(trip_at.is_some());
    }

    #[test]
    fn reconcile_anon_budget_is_monotone() {
        let mib: u64 = 1 << 20;
        let gib: u64 = 1 << 30;
        let floor = 2 * gib;
        let fill = 8 * gib; // realistic fill-retained reserve (~7.9 GiB surge)
        let avail = 21 * gib + 512 * mib; // 21,568 MiB
        let commitments = [1536 * mib, 6042 * mib];
        let base = reconcile_anon_budget_pure(avail, floor, fill, &commitments);
        let more_avail = reconcile_anon_budget_pure(24 * gib, floor, fill, &commitments);
        assert!(more_avail > base);
        assert_eq!(reconcile_anon_budget_pure(4 * gib, floor, fill, &[0, 0]), 0);
        // Anti-monotone in every commitment, fill-retained and floor.
        assert_eq!(base, 3686 * mib);
        let more = [1536 * mib, 6042 * mib, gib];
        assert_eq!(reconcile_anon_budget_pure(avail, floor, fill, &more), base - gib);
        assert_eq!(reconcile_anon_budget_pure(avail, floor, fill + gib, &commitments), base - gib);
        assert_eq!(reconcile_anon_budget_pure(avail, floor + gib, fill, &commitments), base - gib);
    }

    #[test]
    fn sustainable_cap_clamps_to_measured_headroom() {
        let mib: u64 = 1 << 20;
        let gib: u64 = 1 << 30;
        let floor = 2048 * mib;
        // Window active, avail floor+2 GiB: headroom 2 GiB - 256 MiB = 1.75 GiB.
        assert_eq!(sustainable_target_cap(12 * gib, 8 * gib, Some(floor + 2 * gib), floor, 5 * gib, true), 8 * gib + 7 * gib / 4);
        // Window active, avail floor+1 GiB: headroom 1 GiB - 256 MiB = 768 MiB.
        assert_eq!(sustainable_target_cap(12 * gib, 8 * gib, Some(floor + gib), floor, 5 * gib, true), 8 * gib + 3 * gib / 4);
        // Healthy avail (>= floor+4 GiB): inert.
        assert_eq!(sustainable_target_cap(12 * gib, 8 * gib, Some(floor + 4 * gib), floor, 5 * gib, true), 12 * gib);
        assert_eq!(sustainable_target_cap(12 * gib, 8 * gib, Some(floor + 5 * gib), floor, 5 * gib, true), 12 * gib);
        // No window / unmeasurable: inert.
        assert_eq!(sustainable_target_cap(12 * gib, 8 * gib, Some(floor + gib), floor, 5 * gib, false), 12 * gib);
        assert_eq!(sustainable_target_cap(12 * gib, 8 * gib, None, floor, 5 * gib, true), 12 * gib);
        // Never below untrimmable (counted anon/locked must not be shed).
        assert_eq!(sustainable_target_cap(12 * gib, 8 * gib, Some(floor), floor, 10 * gib, true), 10 * gib);
        // Target already below the cap: unchanged.
        assert_eq!(sustainable_target_cap(7 * gib, 8 * gib, Some(floor + 2 * gib), floor, 5 * gib, true), 7 * gib);
    }

    #[test]
    fn decode_horizon_is_smooth_without_cliff() {
        let mib: u64 = 1 << 20;
        let gib: u64 = 1 << 30;
        let floor = 2048 * mib;
        // Smooth min(remainder, max(1 GiB, (avail-floor-1 GiB)/2)): no cliff.
        assert_eq!(decode_booking_horizon(3 * gib, floor + 3 * gib, floor), gib);
        assert_eq!(decode_booking_horizon(3 * gib, floor + 2 * gib, floor), gib);
        assert_eq!(decode_booking_horizon(512 * mib, floor + 3 * gib, floor), 512 * mib);
        assert_eq!(decode_booking_horizon(3 * gib, floor + 11 * gib, floor), 3 * gib);
        assert_eq!(decode_booking_horizon(3 * gib, floor + 2 * gib - 1, floor), gib);
        assert_eq!(decode_booking_horizon(3 * gib, floor + gib, floor), gib);
        assert_eq!(decode_booking_horizon(0, floor, floor), 0);
    }

    #[test]
    fn trim_cooldown_scales_and_caps() {
        let mib = 1usize << 20;
        let gib = 1usize << 30;
        assert_eq!(trim_cooldown(256 * mib, 0), std::time::Duration::from_secs(2));
        assert_eq!(trim_cooldown(gib, 0), std::time::Duration::from_secs(3));
        assert_eq!(trim_cooldown(gib, 3), std::time::Duration::from_secs(9));
        assert_eq!(trim_cooldown(8 * gib, 20), std::time::Duration::from_secs(30));
        // Monotone in both inputs (escalation never sheds faster).
        assert!(trim_cooldown(gib, 1) > trim_cooldown(gib, 0));
        assert!(trim_cooldown(2 * gib, 0) > trim_cooldown(gib, 0));
    }

    #[test]
    fn genuine_untrimmable_excludes_tl_arc_double_count() {
        let gib: u64 = 1 << 30;
        // 4 GiB arena + 6 GiB evict locked + 2 GiB TL arcs (clones of arena):
        // genuine anon excludes the 2 GiB TL double-count and the evict/locked overlap.
        assert_eq!(genuine_untrimmable(4 * gib, 0, 6 * gib, 0, 6 * gib, 0, 0), 10 * gib);
        let (_, untrimmable, _) = governor_accounting(4 * gib, 0, 6 * gib, 0, 6 * gib, 0, 2 * gib, 0, 8 * gib);
        assert_eq!(untrimmable, 12 * gib);
    }

    #[test]
    fn watchdog_measurements_do_not_panic() {
        let _ = watchdog_avail();
        let _ = pagefile_current_bytes();
        let _ = process_io_detail();
        let _ = system_disk_io_counters();
        #[cfg(windows)]
        {
            assert!(watchdog_avail().is_some());
            assert!(pagefile_current_bytes().is_some());
            let _ = process_io_detail().unwrap();
            if let Some((_, disks)) = system_disk_sample() {
                assert!(!disks.is_empty());
                assert!(disks.iter().all(|(l, _, _, _, _)| l.is_ascii_uppercase()));
            }
        }
    }

    #[test]
    fn watchdog_spawn_claim_is_idempotent() {
        let flag = std::sync::atomic::AtomicBool::new(false);
        assert!(wd_try_claim_watchdog(&flag));
        assert!(!wd_try_claim_watchdog(&flag));
        assert!(!wd_try_claim_watchdog(&flag));
        let prev = std::env::var("STRATA_WATCHDOG").ok();
        unsafe { std::env::set_var("STRATA_WATCHDOG", "0"); }
        let spawns0 = watchdog_thread_spawn_count();
        spawn_ram_watchdog();
        spawn_ram_watchdog();
        unsafe {
            match &prev {
                Some(v) => std::env::set_var("STRATA_WATCHDOG", v),
                None => std::env::remove_var("STRATA_WATCHDOG"),
            }
        }
        assert_eq!(watchdog_thread_spawn_count(), spawns0);
        assert!(watchdog_spawned());
        WATCHDOG_SPAWNED.store(false, std::sync::atomic::Ordering::Relaxed);
    }

    #[test]
    fn watchdog_poll_panic_recovers_and_later_storm_trips() {
        fn panicky() -> (Option<WdTrip>, bool) {
            panic!("synthetic poll-body panic");
        }
        let mib: u64 = 1 << 20;
        let gib: u64 = 1 << 30;
        let floor = 512 * mib;
        let t0 = std::time::Instant::now();
        let mut bad: Option<std::time::Instant> = None;
        let recoveries0 = watchdog_panic_recoveries();
        assert!(wd_guarded_poll(&mut bad, t0, panicky).is_none());
        assert!(bad.is_some());
        assert_eq!(watchdog_panic_recoveries(), recoveries0 + 1);
        let h: std::collections::VecDeque<WdPoint> = (0..21).map(|i| {
            let mut p = WdPoint { avail: Some(14 * gib), ..Default::default() };
            p.sys_write = Some((i as u64) * 6 * mib);
            p.proc_write = Some((i as u64) * 6 * mib);
            p.sys_elapsed = Some((i as u64) * WD_POLL_US);
            p
        }).collect();
        let t = wd_guarded_poll(&mut bad, t0, || (wd_evaluate(&h, floor, 0, 0, false), true)).unwrap();
        assert_eq!(t.reason, "system-disk-write-storm");
        assert!(bad.is_none());
        let mut trip = None;
        for k in 0..3 {
            trip = wd_guarded_poll(&mut bad, t0 + std::time::Duration::from_secs(k), panicky);
        }
        assert_eq!(trip.unwrap().reason, "telemetry-unavailable");
        let mut bad2: Option<std::time::Instant> = None;
        let mut trip = None;
        for k in 0..3 {
            trip = wd_guarded_poll(&mut bad2, t0 + std::time::Duration::from_secs(k), || (None, false));
        }
        assert_eq!(trip.unwrap().reason, "telemetry-unavailable");
    }

    #[test]
    fn watchdog_generate_fill_write_burst_trips_verbatim() {
        let mib: u64 = 1 << 20;
        let gib: u64 = 1 << 30;
        let floor_mb = 2048u64;
        let mut h: std::collections::VecDeque<WdPoint> = std::collections::VecDeque::new();
        for i in 0..21 {
            let mut p = WdPoint {
                avail: Some(14 * gib),
                pf: Some(1000 * mib),
                sys_read: Some(0),
                sys_write: Some((i as u64) * 4 * mib),
                sys_busy: Some(0),
                sys_elapsed: Some((i as u64) * WD_POLL_US),
                proc_read: Some(0),
                proc_read_ops: Some(0),
                proc_write: Some((i as u64) * 4 * mib),
                top_write: 0,
                private_commit: 10 * gib,
                trims: 0,
                shed: 0,
                rebounds: 0,
                mat_bytes: 0, scratch_bytes: 0, tl_bytes: 0, exact_res: 0, matbuf_live: 0,
                disks: Default::default(),
                disk_letters: [0; WD_MAX_DISKS],
            };
            p.disks[0] = PerDiskPoint { read: Some(0), write: Some((i as u64) * 4 * mib), busy: Some(0), _read_ops: Some(0) };
            p.disk_letters[0] = b'E';
            h.push_back(p);
        }
        let t = wd_evaluate(&h, floor_mb << 20, 0, 0, true).unwrap();
        assert_eq!(t.reason, "system-disk-write-storm");
        assert!(t.source.contains("E:"), "source: {}", t.source);
        assert!(t.source.contains("write-storm 40.0 MiB/s"), "source: {}", t.source);
        let r = wd_trip_report(t, &h, floor_mb, 3);
        assert!(r.starts_with("*** RAM WATCHDOG TRIP [system-disk-write-storm] \u{2014} DOMINANT SOURCE: "), "report: {r}");
        assert!(r.contains("write-storm 40.0 MiB/s"), "report: {r}");
        assert!(r.contains("disks: E: r=0.0 w=40.0"), "report: {r}");
        assert!(r.contains("cumW=80MiB"), "report: {r}");
        assert!(r.ends_with("EXIT-3 REPORT"), "report: {r}");
    }

    #[test]
    fn watchdog_engine_random_refault_storm_trips_within_three_seconds() {
        let mib: u64 = 1 << 20;
        let gib: u64 = 1 << 30;
        let floor = 512 * mib;
        let h: std::collections::VecDeque<WdPoint> = (0..21).map(|i| WdPoint {
            avail: Some(14 * gib),
            pf: Some(1000 * mib),
            sys_read: Some((i as u64) * 160 * mib),
            sys_busy: Some((i as u64) * 60 * 1_000),
            sys_elapsed: Some((i as u64) * WD_POLL_US),
            proc_read: Some((i as u64) * 160 * mib),
            proc_read_ops: Some((i as u64) * 6_000),
            ..Default::default()
        }).collect();
        let t = wd_evaluate(&h, floor, 0, 0, false).unwrap();
        assert_eq!(t.reason, "system-disk-read-storm");
        assert_eq!(t.source, "system disk read storm");

        let h: std::collections::VecDeque<WdPoint> = (0..21).map(|i| WdPoint {
            avail: Some(14 * gib),
            pf: Some(1000 * mib),
            sys_read: Some((i as u64) * 160 * mib),
            sys_elapsed: Some((i as u64) * WD_POLL_US),
            proc_read: Some((i as u64) * 160 * mib),
            proc_read_ops: Some((i as u64) * 4_500),
            ..Default::default()
        }).collect();
        assert_eq!(wd_evaluate(&h, floor, 0, 0, false).unwrap().reason, "system-disk-read-storm");

        let h: std::collections::VecDeque<WdPoint> = (0..21).map(|i| WdPoint {
            avail: Some(14 * gib),
            pf: Some(1000 * mib),
            sys_read: Some(if i <= 16 { 0 } else { ((i - 16) as u64) * 900 * mib }),
            sys_elapsed: Some((i as u64) * WD_POLL_US),
            proc_read: Some(if i <= 16 { 0 } else { ((i - 16) as u64) * 900 * mib }),
            proc_read_ops: Some(if i <= 16 { 0 } else { ((i - 16) as u64) * 2_000 }),
            ..Default::default()
        }).collect();
        assert_eq!(wd_evaluate(&h, floor, 0, 0, false).unwrap().reason, "system-disk-read-storm");
    }

    #[test]
    fn watchdog_fast_sequential_and_external_reads_do_not_trip() {
        let mib: u64 = 1 << 20;
        let gib: u64 = 1 << 30;
        let floor = 512 * mib;

        let h: std::collections::VecDeque<WdPoint> = (0..21).map(|i| WdPoint {
            avail: Some(14 * gib),
            pf: Some(1000 * mib),
            sys_read: Some((i as u64) * 220 * mib),
            sys_busy: Some((i as u64) * 201 * 1_000),
            sys_elapsed: Some((i as u64) * WD_POLL_US),
            proc_read: Some((i as u64) * 220 * mib),
            proc_read_ops: Some((i as u64) * 100),
            ..Default::default()
        }).collect();
        assert!(wd_evaluate(&h, floor, 0, 0, false).is_none());

        let h: std::collections::VecDeque<WdPoint> = (0..21).map(|i| {
            let mut p = WdPoint {
                avail: Some(14 * gib),
                pf: Some(1000 * mib),
                sys_read: Some((i as u64) * 200 * mib),
                sys_busy: Some((i as u64) * 201 * 1_000),
                sys_elapsed: Some((i as u64) * WD_POLL_US),
                proc_read: Some((i as u64) * 4 * mib),
                proc_read_ops: Some((i as u64) * 51),
                ..Default::default()
            };
            p.disks[0] = PerDiskPoint {
                read: Some((i as u64) * 200 * mib),
                write: Some(0),
                busy: Some((i as u64) * 100 * 1_000),
                _read_ops: Some((i as u64) * 20_000),
            };
            p.disk_letters[0] = b'C';
            p
        }).collect();
        assert!(wd_evaluate(&h, floor, 0, 0, true).is_none());

        let mut h2 = h;
        for p in h2.iter_mut() { p.avail = Some(floor + 256 * mib); }
        assert_eq!(wd_evaluate(&h2, floor, 0, 0, true).unwrap().reason, "disk-saturation");

        let mut h3 = h2;
        for p in h3.iter_mut() {
            p.avail = Some(14 * gib);
            p.sys_write = p.sys_read;
            p.proc_write = Some(p.proc_read.unwrap_or(0));
        }
        assert_eq!(wd_evaluate(&h3, floor, 0, 0, true).unwrap().reason, "system-disk-write-storm");
    }

    #[test]
    fn watchdog_generalized_long_read_storm_trips_low_ops_sequential() {
        let mib: u64 = 1 << 20;
        let gib: u64 = 1 << 30;
        let floor = 512 * mib;
        let point = |i: usize, rate_mibps: u64, ops: u64| WdPoint {
            avail: Some(14 * gib),
            pf: Some(1000 * mib),
            sys_read: Some((i as u64) * rate_mibps * mib / 10),
            sys_busy: Some((i as u64) * 100 * 1_000),
            sys_elapsed: Some((i as u64) * WD_POLL_US),
            proc_read: Some((i as u64) * rate_mibps * mib / 10),
            proc_read_ops: Some((i as u64) * ops / 10),
            private_commit: 10 * gib,
            ..Default::default()
        };

        let h: std::collections::VecDeque<WdPoint> = (0..WD_HISTORY_POLLS).map(|i| point(i, 1800, 100)).collect();
        assert_eq!(wd_evaluate(&h, floor, 0, 0, false).unwrap().reason, "system-disk-read-storm");

        let short: std::collections::VecDeque<WdPoint> = (0..100).map(|i| point(i, 1800, 100)).collect();
        assert!(wd_evaluate(&short, floor, 0, 0, false).is_none());

        let burst: std::collections::VecDeque<WdPoint> = (0..41).map(|i| point(i, 1800, 100)).collect();
        assert!(wd_evaluate(&burst, floor, 0, 0, false).is_none());

        let cleared: std::collections::VecDeque<WdPoint> = (0..WD_HISTORY_POLLS).map(|i| point(i.min(40), 1800, 100)).collect();
        assert!(wd_evaluate(&cleared, floor, 0, 0, false).is_none());
    }

    #[test]
    fn watchdog_generalized_saturation_normalizes_busy_and_tolerates_desktop_noise() {
        let mib: u64 = 1 << 20;
        let gib: u64 = 1 << 30;
        let floor = 512 * mib;
        let h: std::collections::VecDeque<WdPoint> = (0..WD_HISTORY_POLLS).map(|i| {
            let mut p = WdPoint {
                avail: Some(14 * gib),
                pf: Some(1000 * mib),
                sys_read: Some((i as u64) * 13 * mib),
                sys_busy: Some((i as u64) * 100 * 1_000),
                sys_elapsed: Some((i as u64) * WD_POLL_US),
                proc_read: Some((i as u64) * 4 * mib),
                proc_read_ops: Some((i as u64) * 51),
                private_commit: 10 * gib,
                ..Default::default()
            };
            p.disks[0] = PerDiskPoint { read: Some((i as u64) * 13 * mib), write: Some(0), busy: Some((i as u64) * 100 * 1_000), _read_ops: Some((i as u64) * 51) };
            p.disk_letters[0] = b'C';
            p
        }).collect();
        assert!(wd_evaluate(&h, floor, 0, 0, true).is_none());

        let mut near = h.clone();
        for p in near.iter_mut() { p.avail = Some(floor + 256 * mib); }
        assert_eq!(wd_evaluate(&near, floor, 0, 0, true).unwrap().reason, "disk-saturation");

        let mut multi = h;
        for p in multi.iter_mut() {
            p.avail = Some(floor + 256 * mib);
            p.sys_busy = Some(p.sys_elapsed.unwrap_or(0) * 201 / 100);
            p.disks = [PerDiskPoint::default(); WD_MAX_DISKS];
            p.disk_letters = [0; WD_MAX_DISKS];
        }
        assert_eq!(wd_evaluate(&multi, floor, 0, 0, false).unwrap().reason, "disk-saturation");

        for p in multi.iter_mut() { p.sys_busy = Some(p.sys_elapsed.unwrap_or(0) * 94 / 100); }
        assert!(wd_evaluate(&multi, floor, 0, 0, false).is_none());
    }

    #[test]
    fn watchdog_generalized_fast_refault_and_systemic_trips_preserved() {
        let mib: u64 = 1 << 20;
        let gib: u64 = 1 << 30;
        let floor = 512 * mib;
        for polls in [21, 31] {
            let h: std::collections::VecDeque<WdPoint> = (0..polls).map(|i| WdPoint {
                avail: Some(14 * gib),
                pf: Some(1000 * mib),
                sys_read: Some((i as u64) * 160 * mib),
                sys_busy: Some((i as u64) * 60 * 1_000),
                sys_elapsed: Some((i as u64) * WD_POLL_US),
                proc_read: Some((i as u64) * 160 * mib),
                proc_read_ops: Some((i as u64) * 6_000),
                private_commit: 10 * gib,
                ..Default::default()
            }).collect();
            let t = wd_evaluate(&h, floor, 0, 0, false).unwrap();
            assert_eq!(t.reason, "system-disk-read-storm");
            assert_eq!(t.source, "system disk read storm");
        }

        let h: std::collections::VecDeque<WdPoint> = (0..21).map(|i| WdPoint {
            avail: Some(14 * gib),
            pf: Some(1000 * mib),
            sys_write: Some((i as u64) * 6 * mib),
            proc_write: Some((i as u64) * 6 * mib),
            sys_elapsed: Some((i as u64) * WD_POLL_US),
            private_commit: 10 * gib,
            ..Default::default()
        }).collect();
        assert_eq!(wd_evaluate(&h, floor, 0, 0, false).unwrap().reason, "system-disk-write-storm");
        assert_eq!(wd_evaluate(&h, floor, WD_FAIL_US, 0, false).unwrap().reason, "telemetry-unavailable");

        let mut near = h;
        for p in near.iter_mut() { p.avail = Some(floor + 64 * mib); }
        assert_eq!(wd_evaluate(&near, floor, 0, WD_FAIL_US, false).unwrap().reason, "ram-floor-breach");
    }

    #[test]
    fn margin_is_subtracted() {
        if let Some(t) = total_ram() {
            assert_eq!(ram_cap(1 << 30, 0), Some(t.saturating_sub(1 << 30)));
        }
    }

    #[test]
    fn c_write_saturation_trips_with_zero_engine_write_and_healthy_ram() {
        let mib: u64 = 1 << 20;
        let gib: u64 = 1 << 30;
        let floor = 512 * mib;
        let step = 32 * mib;
        let h: std::collections::VecDeque<WdPoint> = (0..31).map(|i| {
            let cum = (i as u64) * step;
            let busy = (i as u64) * WD_POLL_US;
            let mut d = [PerDiskPoint::default(); WD_MAX_DISKS];
            d[0] = PerDiskPoint { read: Some(0), write: Some(cum), busy: Some(busy), _read_ops: Some(0) };
            let mut l = [0u8; WD_MAX_DISKS];
            l[0] = b'C';
            WdPoint {
                avail: Some(14 * gib),
                pf: Some(1000 * mib),
                sys_read: Some(0),
                sys_write: Some(cum),
                sys_busy: Some(busy),
                sys_elapsed: Some((i as u64) * WD_POLL_US),
                proc_read: Some(0),
                proc_read_ops: Some(0),
                proc_write: Some(0),
                top_write: cum,
                private_commit: 10 * gib,
                disks: d,
                disk_letters: l,
                ..Default::default()
            }
        }).collect();
        let mut trip_at = None;
        for n in 1..=h.len() {
            let prefix: std::collections::VecDeque<WdPoint> = h.iter().take(n).copied().collect();
            if let Some(t) = wd_evaluate(&prefix, floor, 0, 0, false) {
                assert!(n <= 30, "C: saturation trip too late at poll {n}");
                assert_eq!(t.reason, "c-write-saturation");
                assert!(t.source.contains("C:") && t.source.contains("write-saturation") && t.source.contains("MiB/s/2s"), "source: {}", t.source);
                let report = wd_trip_report(t, &prefix, floor >> 20, 3);
                assert!(report.contains("*** RAM WATCHDOG TRIP [c-write-saturation] — DOMINANT SOURCE: C:"), "report: {report}");
                assert!(report.contains("write-saturation 320.0 MiB/s/2s busy 100%"), "report: {report}");
                assert!(report.contains("writers self=0.0 MiB/s (0%)"), "report: {report}");
                assert!(report.contains("top-ext"), "report: {report}");
                assert!(report.contains("external-only-write="), "report: {report}");
                assert!(report.contains("systemic C: write-saturation abort"), "report: {report}");
                assert!(report.contains("EXIT-3 REPORT"), "report: {report}");
                trip_at = Some(n);
                break;
            }
        }
        assert!(trip_at.is_some());
    }

    #[test]
    fn c_write_saturation_burst_trips_without_two_second_sustain() {
        let mib: u64 = 1 << 20;
        let gib: u64 = 1 << 30;
        let floor = 512 * mib;
        let step = 64 * mib;
        let h: std::collections::VecDeque<WdPoint> = (0..21).map(|i| {
            let cum = if i <= 12 { 0 } else { ((i - 12) as u64) * step };
            let busy = if i <= 12 { 0 } else { ((i - 12) as u64) * WD_POLL_US };
            let mut d = [PerDiskPoint::default(); WD_MAX_DISKS];
            d[0] = PerDiskPoint { read: Some(0), write: Some(cum), busy: Some(busy), _read_ops: Some(0) };
            let mut l = [0u8; WD_MAX_DISKS];
            l[0] = b'C';
            WdPoint {
                avail: Some(14 * gib),
                pf: Some(1000 * mib),
                sys_read: Some(0),
                sys_write: Some(cum),
                sys_busy: Some(busy),
                sys_elapsed: Some((i as u64) * WD_POLL_US),
                proc_read: Some(0),
                proc_read_ops: Some(0),
                proc_write: Some(0),
                top_write: cum,
                private_commit: 10 * gib,
                disks: d,
                disk_letters: l,
                ..Default::default()
            }
        }).collect();
        let t = wd_evaluate(&h, floor, 0, 0, false).unwrap();
        assert_eq!(t.reason, "c-write-saturation");
        assert!(t.source.contains("C:") && t.source.contains("write-saturation(300ms-burst)"), "source: {}", t.source);
    }

    #[test]
    fn c_write_saturation_ignores_benign_desktop_noise() {
        let mib: u64 = 1 << 20;
        let gib: u64 = 1 << 30;
        let floor = 512 * mib;
        let make = |cw: u64, cb: u64, top: u64, sysb: u64, i: usize| {
            let mut d = [PerDiskPoint::default(); WD_MAX_DISKS];
            d[0] = PerDiskPoint { read: Some(0), write: Some(cw), busy: Some(cb), _read_ops: Some(0) };
            let mut l = [0u8; WD_MAX_DISKS];
            l[0] = b'C';
            WdPoint {
                avail: Some(14 * gib),
                pf: Some(1000 * mib),
                sys_read: Some(0),
                sys_write: Some(cw),
                sys_busy: Some(sysb),
                sys_elapsed: Some((i as u64) * WD_POLL_US),
                proc_read: Some(0),
                proc_read_ops: Some(0),
                proc_write: Some(0),
                top_write: top,
                private_commit: 10 * gib,
                disks: d,
                disk_letters: l,
                ..Default::default()
            }
        };
        let idle: std::collections::VecDeque<WdPoint> = (0..61).map(|i| {
            make((i as u64) * (2 * mib / 10), (i as u64) * 2_000, (i as u64) * (12 * mib / 10), (i as u64) * 2_000, i)
        }).collect();
        for n in 1..=idle.len() {
            let prefix: std::collections::VecDeque<WdPoint> = idle.iter().take(n).copied().collect();
            assert!(wd_evaluate(&prefix, floor, 0, 0, false).is_none(), "benign desktop noise tripped at poll {n}");
        }

        let flush: std::collections::VecDeque<WdPoint> = (0..61).map(|i| {
            let extra = if i == 30 { 113 * mib } else { 0 };
            let extra_busy = if i == 30 { WD_POLL_US } else { 0 };
            make((i as u64) * (2 * mib / 10) + extra, (i as u64) * 2_000 + extra_busy, (i as u64) * (12 * mib / 10), (i as u64) * 2_000 + extra_busy, i)
        }).collect();
        for n in 1..=flush.len() {
            let prefix: std::collections::VecDeque<WdPoint> = flush.iter().take(n).copied().collect();
            assert!(wd_evaluate(&prefix, floor, 0, 0, false).is_none(), "isolated buffered flush tripped at poll {n}");
        }

        let canon_flush: std::collections::VecDeque<WdPoint> = (0..41).map(|i| {
            let steps = (i as u64).saturating_sub(18);
            make(steps * (90 * mib / 10), steps * 97_000, (i as u64) * (11 * mib / 10), steps * 97_000, i)
        }).collect();
        for n in 1..=canon_flush.len() {
            let prefix: std::collections::VecDeque<WdPoint> = canon_flush.iter().take(n).copied().collect();
            assert!(wd_evaluate(&prefix, floor, 0, 0, false).is_none(), "canonical n64 write churn tripped at poll {n}");
        }

        let fast: std::collections::VecDeque<WdPoint> = (0..31).map(|i| {
            make((i as u64) * (100 * mib / 10), (i as u64) * 30_000, (i as u64) * (100 * mib / 10), (i as u64) * 30_000, i)
        }).collect();
        for n in 1..=fast.len() {
            let prefix: std::collections::VecDeque<WdPoint> = fast.iter().take(n).copied().collect();
            assert!(wd_evaluate(&prefix, floor, 0, 0, false).is_none(), "non-saturated fast C: writes tripped at poll {n}");
        }

        let reads: std::collections::VecDeque<WdPoint> = (0..31).map(|i| {
            let mut p = make(0, (i as u64) * WD_POLL_US, 0, (i as u64) * WD_POLL_US, i);
            if let Some(d) = p.disks.get_mut(0) { d.read = Some((i as u64) * (30 * mib / 10)); }
            p
        }).collect();
        for n in 1..=reads.len() {
            let prefix: std::collections::VecDeque<WdPoint> = reads.iter().take(n).copied().collect();
            assert!(wd_evaluate(&prefix, floor, 0, 0, false).is_none(), "external reads at 100% C: busy tripped at poll {n}");
        }
    }

    #[test]
    fn existing_engine_gated_and_systemic_trips_unchanged() {
        let mib: u64 = 1 << 20;
        let gib: u64 = 1 << 30;
        let floor = 512 * mib;
        let near = floor + 256 * mib;
        let c_hist = |avail: u64, cw: u64, cb: u64, procw: u64| {
            let h: std::collections::VecDeque<WdPoint> = (0..WD_HISTORY_POLLS).map(|i| {
                let mut d = [PerDiskPoint::default(); WD_MAX_DISKS];
                d[0] = PerDiskPoint { read: Some(0), write: Some((i as u64) * cw), busy: Some((i as u64) * cb), _read_ops: Some(0) };
                let mut l = [0u8; WD_MAX_DISKS];
                l[0] = b'C';
                WdPoint {
                    avail: Some(avail),
                    pf: Some(1000 * mib),
                    sys_read: Some(0),
                    sys_write: Some((i as u64) * cw),
                    sys_busy: Some((i as u64) * cb),
                    sys_elapsed: Some((i as u64) * WD_POLL_US),
                    proc_read: Some(0),
                    proc_read_ops: Some(0),
                    proc_write: Some((i as u64) * procw),
                    private_commit: 10 * gib,
                    disks: d,
                    disk_letters: l,
                    ..Default::default()
                }
            }).collect();
            h
        };
        assert!(wd_evaluate(&c_hist(14 * gib, 0, 0, 0), floor, 0, 0, false).is_none());
        assert_eq!(wd_evaluate(&c_hist(14 * gib, 2 * mib / 10, 0, 2 * mib / 10), floor, 0, 0, false).unwrap().reason, "system-disk-write-storm");
        assert_eq!(wd_evaluate(&c_hist(14 * gib, 2 * mib / 10, 0, 0), floor, WD_FAIL_US, 0, false).unwrap().reason, "telemetry-unavailable");
        assert_eq!(wd_evaluate(&c_hist(14 * gib, 2 * mib / 10, 0, 0), floor, 0, WD_FAIL_US, false).unwrap().reason, "ram-floor-breach");
        assert_eq!(wd_evaluate(&c_hist(near, WD_C_SAT_WRITE_BPS / 10, WD_POLL_US, 0), floor, 0, 0, false).unwrap().reason, "disk-saturation");
        assert_eq!(wd_evaluate(&c_hist(near, 2 * mib / 10, WD_POLL_US, 0), floor, 0, 0, false).unwrap().reason, "disk-saturation");

        let mut spill = c_hist(near, 0, 0, 0);
        for (i, p) in spill.iter_mut().enumerate() {
            p.pf = Some(if i < WD_HISTORY_POLLS - (WD_SUSTAINED_US / WD_POLL_US) as usize { 880 * mib } else { 1000 * mib });
        }
        assert_eq!(wd_evaluate(&spill, floor, 0, 0, false).unwrap().reason, "pagefile-spill");

        let mut thrash = c_hist(near, 0, 0, 0);
        for (i, p) in thrash.iter_mut().enumerate() { p.rebounds = (i as u64) / 20; }
        assert_eq!(wd_evaluate(&thrash, floor, 0, 0, false).unwrap().reason, "anon-commit-thrash");

        let mut collapse = c_hist(near, 0, 0, 0);
        for (i, p) in collapse.iter_mut().enumerate() {
            p.avail = Some(if i < WD_HISTORY_POLLS - (WD_SUSTAINED_US / WD_POLL_US) as usize { near + 2 * gib } else { near });
        }
        assert_eq!(wd_evaluate(&collapse, floor, 0, 0, false).unwrap().reason, "ram-collapse");

        let read_storm: std::collections::VecDeque<WdPoint> = (0..101).map(|i| {
            WdPoint {
                avail: Some(14 * gib),
                pf: Some(1000 * mib),
                sys_read: Some((i as u64) * 1600 * mib / 10),
                sys_busy: Some((i as u64) * 60 * 1_000),
                sys_elapsed: Some((i as u64) * WD_POLL_US),
                private_commit: 10 * gib,
                ..Default::default()
            }
        }).collect();
        assert_eq!(wd_evaluate(&read_storm, floor, 0, 0, false).unwrap().reason, "system-disk-read-storm");
    }

    #[test]
    fn watchdog_acute_pagefile_spill_trips_ungated_with_healthy_ram() {
        let mib: u64 = 1 << 20;
        let gib: u64 = 1 << 30;
        let floor = 512 * mib;
        let h: std::collections::VecDeque<WdPoint> = (0..21).map(|i| WdPoint {
            avail: Some(14 * gib),
            pf: Some(if i == 0 { 1000 * mib } else { 1800 * mib }),
            sys_elapsed: Some((i as u64) * WD_POLL_US),
            private_commit: 10 * gib,
            ..Default::default()
        }).collect();
        let t = wd_evaluate(&h, floor, 0, 0, false).unwrap();
        assert_eq!(t.reason, "pagefile-spill");
        assert_eq!(t.source, "acute pagefile spill");
        let report = wd_trip_report(t, &h, floor >> 20, 3);
        assert!(report.contains("*** RAM WATCHDOG TRIP [pagefile-spill]"), "report: {report}");
        assert!(report.contains("EXIT-3 REPORT"), "report: {report}");
    }

    #[test]
    fn watchdog_c_read_saturation_trips_under_saturation_and_not_when_healthy() {
        let mib: u64 = 1 << 20;
        let gib: u64 = 1 << 30;
        let floor = 512 * mib;
        let make = |avail: u64| -> std::collections::VecDeque<WdPoint> {
            (0..21).map(|i| {
                let mut d = [PerDiskPoint::default(); WD_MAX_DISKS];
                d[0] = PerDiskPoint { read: Some((i as u64) * 60 * mib), write: Some(0), busy: Some((i as u64) * WD_POLL_US), _read_ops: Some(0) };
                let mut l = [0u8; WD_MAX_DISKS];
                l[0] = b'C';
                WdPoint {
                    avail: Some(avail),
                    pf: Some(1000 * mib),
                    sys_elapsed: Some((i as u64) * WD_POLL_US),
                    private_commit: 10 * gib,
                    disks: d,
                    disk_letters: l,
                    ..Default::default()
                }
            }).collect()
        };
        let t = wd_evaluate(&make(floor + 256 * mib), floor, 0, 0, false).unwrap();
        assert_eq!(t.reason, "disk-saturation");
        assert!(t.source.contains("C:") && t.source.contains("read-saturation 600.0 MiB/s/2s busy 100%"), "source: {}", t.source);
        assert!(wd_evaluate(&make(14 * gib), floor, 0, 0, false).is_none());
    }
}

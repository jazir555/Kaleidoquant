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
    GOV_EVICT.store(bytes, std::sync::atomic::Ordering::Relaxed);
}

/// Charge the zero-copy bus path's pinned host arena into the governor's working-set budget (Pass 66 item 5).
pub fn add_host_share_pinned(bytes: u64) {
    HOST_SHARE_PINNED.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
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

/// Hard (EmptyWorkingSet) trims the governor escalated to after soft quota trims stopped shrinking the WS
/// (R2, Pass 66). A nonzero count with the WS still over target means the excess is un-trimmable (locked pages
/// or a re-fault hot set), not a quota mistake.
static HARD_TRIMS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The number of hard (EmptyWorkingSet) trims escalated to so far.
pub fn ws_hard_trim_count() -> u64 {
    HARD_TRIMS.load(std::sync::atomic::Ordering::Relaxed)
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
/// deltas; soft trims are credited at the next tick's measurement, hard trims on
/// the immediate re-measure). The trim-shed-rate signal for the [ts] report: a
/// near-zero rate with many trims means fault-in is outrunning the quota step.
static WS_SHED_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Total working-set bytes measurably shed by governor trims so far.
pub fn ws_shed_bytes() -> u64 {
    WS_SHED_BYTES.load(std::sync::atomic::Ordering::Relaxed)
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

/// Matrix-cache admission gate (wave 3): admit/stage tier matrices only while
/// available RAM sits above watchdog floor + 512 MiB. Hint/policy only — a
/// refused admission falls back to demand reads; the watchdog floor itself is
/// never lowered by this gate.
pub fn matrix_cache_admission_ok() -> bool {
    available_ram().is_some_and(|a| a > (watchdog_floor_mb() << 20).saturating_add(512u64 << 20))
}

/// Minimum sheddable clean excess (WS minus the private/locked estimate) for a
/// hard `EmptyWorkingSet` trim to be worth its refault cost: below this the WS
/// is mostly un-trimmable anon/locked pages and a full dump only thrashes.
const HARD_CLEAN_EXCESS_MIN: usize = 512 << 20;

/// Governor quota step for one tick (wave 3): under avail pressure step by
/// `clamp(excess/2, 256 MiB, 1 GiB)` so the quota sheds at least half the
/// excess (capped) instead of a flat 256 MiB that fault-in (>=768 MiB/s)
/// outruns, forcing periodic full dumps. Without pressure keep the gentle
/// 256 MiB step.
fn quota_step(excess: usize, under_pressure: bool) -> usize {
    if !under_pressure { return 256 << 20; }
    (excess / 2).clamp(256 << 20, 1usize << 30)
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
/// - locked *file* pages live inside the 8 GiB file room: the target is
///   `max(private + 8 GiB, untrimmable)`, so locked file pages consume file
///   room instead of being granted room on top of it (double-count).
/// - `tl_upload` charges the TL stage + upload caches (see above).
fn governor_accounting(arena: u64, extra: u64, evict: u64, host: u64, locked: u64, klsb_idle_capacity: u64, tl_upload: u64) -> (u64, u64, u64) {
    let extra_eff = extra.saturating_sub(klsb_idle_capacity);
    let locked_only = locked.saturating_sub(evict.min(locked));
    let private_anon = arena
        .saturating_add(extra_eff)
        .saturating_add(host)
        .saturating_add(evict)
        .saturating_add(tl_upload);
    let untrimmable = private_anon.saturating_add(locked_only);
    let target = private_anon.saturating_add(8u64 << 30).max(untrimmable);
    (target, untrimmable, private_anon)
}

/// RAM-pressure watchdog (wave 2): a hard automated kill BEFORE pagefile
/// spill. The governor trims the working set, but total committed anon
/// (matrix cache, arenas, staging buffers) plus OS/app pressure can still
/// exhaust available RAM — at that point the memory manager writes dirty
/// anon pages to the pagefile (the saturation/spill loop bounded mode exists
/// to prevent). This thread samples available RAM every 500 ms in bounded
/// mode and exits the process (code 3) after ~2 s sustained below the floor
/// (default 2048 MiB, `STRATA_RAM_FLOOR_MB` overrides, clamped 512-16384;
/// 3072 measured false-tripping legit settle bursts in-sandbox where other
/// apps fluctuate available RAM by ±2 GiB — 2048 still leaves >= 1.5 GiB
/// above spill onset at observed fall rates),
/// while seconds of headroom remain at observed consumption rates.
/// Unconditional on success paths: it never fires above the floor.
pub fn spawn_ram_watchdog() {
    static SPAWNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if SPAWNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let floor_mb: u64 = watchdog_floor_mb();
    let _ = std::thread::Builder::new().name("strata-ram-watchdog".into()).spawn(move || {
        // Sustained-below-floor grace (root-cause fix 2026-12-25): abort only after
        // 4 consecutive below-floor polls (~2 s, spanning at least one 1 s governor
        // trim tick). Load-time fill bursts dip avail transiently while the governor
        // trims file pages back to standby; a single-sample abort killed healthy
        // runs 39 MiB below the floor before the first recovery tick.
        let mut below = 0u32;
        loop {
            std::thread::sleep(std::time::Duration::from_millis(500));
            if let Some(a) = available_ram()
                && a < floor_mb << 20
            {
                below += 1;
                if below >= 4 {
                    eprintln!("*** RAM WATCHDOG: available RAM {} MiB below floor {} MiB for {} polls — aborting before pagefile spill (raise STRATA_RAM_FLOOR_MB to tolerate more pressure)", a >> 20, floor_mb, below);
                    std::process::exit(3);
                }
            } else {
                below = 0;
            }
        }
    });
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
            // R2 (Pass 66): hard-trim escalation fallback. EmptyWorkingSet forcibly empties the working set; used
            // only after the soft quota trims stop shrinking it (locked pages / re-fault hot set). It lives in
            // psapi.lib (Psapi.dll), not kernel32, so it gets its own link block.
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
            let mut logged_fail = false;
            let mut trims: u64 = 0;
            let mut variant: u8 = 0;
            let mut last_log: Option<std::time::Instant> = None;
            // R2 (Pass 66): per-trim ws-delta + hard-trim escalation state. `last_trim_ws` is the WS measured at the
            // last soft trim; `ineffective` counts consecutive trims that failed to shrink it; after 3, escalate to
            // EmptyWorkingSet (a hard trim) and measure whether it reclaims anything.
            let mut last_trim_ws: usize = 0;
            let mut ineffective: u32 = 0;
            let mut hard_trims: u64 = 0;
            // Cooldown between hard trims: EmptyWorkingSet evicts the file-backed pages decode is actively reading
            // (tier/model), so firing it repeatedly would thrash (evict -> re-fault -> more pressure). At most one
            // hard trim per 30 s, and only after a sustained storm (5 ineffective soft trims).
            let mut last_hard: Option<std::time::Instant> = None;
            // Current applied WS quota (gradual lowering state, disk-spike fix
            // 2026-12-25): 0 = not yet set by a trim. Reset to 0 on ANY hard
            // trim (wave 3): a quota carried across EmptyWorkingSet is stale
            // against the re-measured WS and re-trims from a fiction.
            let mut quota_cur: usize = 0;
            // Last tick-start WS measurement, for shed accounting (credited
            // once per tick here, plus immediately on a hard-trim re-measure).
            let mut shed_baseline: usize = 0;
            loop {
                unsafe {
                    let proc = GetCurrentProcess();
                    let mut c = CountersEx {
                        cb: std::mem::size_of::<CountersEx>() as u32,
                        page_fault_count: 0, peak_ws: 0, ws: 0, quota_peak_paged: 0,
                        quota_paged: 0, quota_peak_nonpaged: 0, quota_nonpaged: 0,
                        pagefile_usage: 0, peak_pagefile: 0,
                    };
                    if K32GetProcessMemoryInfo(proc, &mut c, c.cb) != 0 {
                        let arena = crate::klsb::arena_ram_bytes();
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
                        let (mut target, untrimmable, _private_anon) = governor_accounting(
                            arena,
                            GOV_EXTRA.load(std::sync::atomic::Ordering::Relaxed),
                            GOV_EVICT.load(std::sync::atomic::Ordering::Relaxed),
                            HOST_SHARE_PINNED.load(std::sync::atomic::Ordering::Relaxed),
                            locked,
                            klsb_idle,
                            tl_upload,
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
                        let floor_mb: u64 = watchdog_floor_mb();
                        let mut avail_now = available_ram();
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
                        let target = target as usize;
                        // Trim-effectiveness signal (Pass 66 R2): the live working-set excess over target, published
                        // for the [ts] report. Large + many trims == the trim cannot reclaim the WS (locked pages or
                        // a re-fault hot set), which is the trim-storm diagnosis, not a quota mistake.
                        WS_OVER_TARGET.store(c.ws.saturating_sub(target) as u64, std::sync::atomic::Ordering::Relaxed);
                        // Shed accounting: credit last tick's soft-trim drop once.
                        if shed_baseline > 0 && c.ws < shed_baseline {
                            WS_SHED_BYTES.fetch_add((shed_baseline - c.ws) as u64, std::sync::atomic::Ordering::Relaxed);
                        }
                        shed_baseline = c.ws;
                        // Sheddable clean excess: WS minus the private/locked estimate.
                        // Hard trims gate on this (wave 3) so a dump is never spent
                        // when the WS is mostly un-trimmable anon/locked pages.
                        let mut clean_excess = c.ws.saturating_sub(untrimmable as usize);
                        // Avail-emergency hard trim (root-cause fix 2026-12-25): soft
                        // quota lowering sheds WS pages lazily and cannot recover
                        // ullAvailPhys inside the watchdog's ~2 s grace when load fill
                        // converts standby->WS faster than trims run. When system avail
                        // approaches the watchdog floor, EmptyWorkingSet immediately
                        // (5 s cooldown): the WS is overwhelmingly clean file pages
                        // (GGUF/sidecar/tier), which return to standby at once; the
                        // small dirty-anon share refaults once, bounded. The watchdog
                        // floor itself is never overridden — sustained exhaustion
                        // still aborts.
                        if let Some(av) = avail_now
                            && av < (floor_mb << 20) + (128u64 << 20)
                            && clean_excess >= HARD_CLEAN_EXCESS_MIN
                            && last_hard.is_none_or(|t| t.elapsed() >= std::time::Duration::from_secs(5))
                            && EmptyWorkingSet(proc) != 0
                        {
                            hard_trims += 1;
                            last_hard = Some(std::time::Instant::now());
                            HARD_TRIMS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            eprintln!("working-set governor: avail-emergency hard trim #{} (EmptyWorkingSet); avail {} MiB, ws {} MiB, target {} MiB", hard_trims, av >> 20, c.ws >> 20, target >> 20);
                            // Wave 3: quota state is stale across a hard trim — reset
                            // it and re-measure NOW before any soft trim this tick
                            // (the soft gate below reads the fresh c.ws/avail).
                            quota_cur = 0;
                            last_trim_ws = 0;
                            ineffective = 0;
                            let pre_ws = c.ws;
                            let mut c2 = CountersEx {
                                cb: std::mem::size_of::<CountersEx>() as u32,
                                page_fault_count: 0, peak_ws: 0, ws: 0, quota_peak_paged: 0,
                                quota_paged: 0, quota_peak_nonpaged: 0, quota_nonpaged: 0,
                                pagefile_usage: 0, peak_pagefile: 0,
                            };
                            if K32GetProcessMemoryInfo(proc, &mut c2, c2.cb) != 0 {
                                WS_SHED_BYTES.fetch_add(pre_ws.saturating_sub(c2.ws) as u64, std::sync::atomic::Ordering::Relaxed);
                                c = c2;
                                shed_baseline = c.ws;
                                WS_OVER_TARGET.store(c.ws.saturating_sub(target) as u64, std::sync::atomic::Ordering::Relaxed);
                                avail_now = available_ram();
                                clean_excess = c.ws.saturating_sub(untrimmable as usize);
                            }
                        }
                        // Soft-trim gate (disk-spike fix 2026-12-25): only lower the quota
                        // when system avail is actually below floor+256 MiB. Trimming on
                        // WS excess alone (avail healthy) just writes dirty anon to the
                        // pagefile and evicts clean pages decode is about to refault —
                        // the intermittent spike-settle sawtooth seen in Task Manager.
                        // Bounded-mode avail legitimately hovers ~2.4 GiB in decode, so
                        // the gate must sit near the floor, not at floor+2 GiB.
                        if c.ws > target + target / 4
                            && avail_now.is_some_and(|a| a < (floor_mb << 20) + (256u64 << 20))
                        {
                            // R2 (Pass 66): per-trim ws-delta + hard-trim escalation. If the last soft trim did not
                            // shrink the WS (within 1/8 of target), count it ineffective; after a sustained storm
                            // (5 consecutive) AND a 30 s cooldown, escalate to EmptyWorkingSet (a hard trim) and
                            // measure whether it reclaims anything. A hard trim that still leaves the WS over target
                            // proves the excess is un-trimmable (locked pages or a re-fault hot set), not a quota
                            // mistake. The cooldown keeps EmptyWorkingSet from thrashing the file pages decode reads.
                            if last_trim_ws > 0 && c.ws + target / 8 >= last_trim_ws {
                                ineffective += 1;
                            } else {
                                ineffective = 0;
                            }
                            let hard_due = last_hard.is_none_or(|t| t.elapsed() >= std::time::Duration::from_secs(30));
                            // Wave 3: escalate only on LARGE clean excess (WS minus
                            // the private/locked estimate) — a dump cannot reclaim
                            // un-trimmable pages and only forces their refault.
                            if ineffective >= 5 && hard_due
                                && clean_excess >= HARD_CLEAN_EXCESS_MIN
                                && avail_now.is_some_and(|a| a < (floor_mb << 20) + (1u64 << 30))
                            {
                                ineffective = 0;
                                if EmptyWorkingSet(proc) != 0 {
                                    hard_trims += 1;
                                    last_hard = Some(std::time::Instant::now());
                                    HARD_TRIMS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    eprintln!("working-set governor: hard trim #{} (EmptyWorkingSet) after ineffective soft trims; ws {} MiB, target {} MiB", hard_trims, c.ws >> 20, target >> 20);
                                    // Wave 3: reset quota state and re-measure before
                                    // the soft trim below, so it steps from the fresh
                                    // WS instead of the pre-dump measurement.
                                    quota_cur = 0;
                                    last_trim_ws = 0;
                                    let pre_ws = c.ws;
                                    let mut c2 = CountersEx {
                                        cb: std::mem::size_of::<CountersEx>() as u32,
                                        page_fault_count: 0, peak_ws: 0, ws: 0, quota_peak_paged: 0,
                                        quota_paged: 0, quota_peak_nonpaged: 0, quota_nonpaged: 0,
                                        pagefile_usage: 0, peak_pagefile: 0,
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
                            // forces a full EmptyWorkingSet dump. Half-the-excess
                            // (capped at 1 GiB) sheds faster than faults arrive
                            // while still avoiding a one-shot cut's write/read
                            // spike pair. Raises apply immediately.
                            let step = quota_step(
                                c.ws.saturating_sub(target),
                                avail_now.is_some_and(|a| a < (floor_mb << 20) + (2u64 << 30)),
                            );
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
        assert_eq!(quota_step(2 * 1024 * mib, true), 1024 * mib);
        assert_eq!(quota_step(8 * 1024 * mib, true), 1024 * mib);
        assert_eq!(quota_step(8 * 1024 * mib, false), 256 * mib);
    }

    #[test]
    fn governor_accounting_counts_evict_once_and_locked_inside_file_room() {
        let gib: u64 = 1 << 30;
        // Evict buffer page-locked (in locked): charged once, not twice.
        let (target, untrimmable, private) = governor_accounting(0, 0, gib, 0, gib, 0, 0);
        assert_eq!((private, untrimmable), (gib, gib));
        assert_eq!(target, gib + 8 * gib);
        // Locked file pages consume file room instead of stacking on it.
        let (target, untrimmable, private) = governor_accounting(0, 0, 0, 0, 3 * gib, 0, 0);
        assert_eq!((private, untrimmable), (0, 3 * gib));
        assert_eq!(target, 8 * gib);
        // Locked beyond the room floors the target at untrimmable.
        let (target, untrimmable, _) = governor_accounting(0, 0, 0, 0, 9 * gib, 0, 0);
        assert_eq!((target, untrimmable), (9 * gib, 9 * gib));
        // Capacity converts to resident live bytes (idle capacity dropped).
        let (_, _, private) = governor_accounting(gib, 10 * gib, 0, 0, 0, 4 * gib, 2 * gib);
        assert_eq!(private, gib + 6 * gib + 2 * gib);
    }

    #[test]
    fn margin_is_subtracted() {
        if let Some(t) = total_ram() {
            assert_eq!(ram_cap(1 << 30, 0), Some(t.saturating_sub(1 << 30)));
        }
    }
}

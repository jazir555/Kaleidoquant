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

/// Bounded-memory mode predicate (Pass 63, permanent): the mapped file footprint
/// (GGUF + sidecar + tier) exceeds twice the available RAM, so decode fault
/// traffic must be paced (token-thread cap in `main::bounded_threads`) instead of
/// saturating the disk with concurrent random expert-span reads. Pure over its
/// inputs for testing; `None` availability (undetectable RAM) never engages it.
pub fn bounded_mode_for(mapped_bytes: u64, available: Option<u64>) -> bool {
    available.is_some_and(|a| mapped_bytes > a.saturating_mul(2))
}

/// Keyed latch (wave 2): `runner` snapshots (mapped, available) once per load
/// via `latch_bounded_mode`; every later site with the same mapped expression
/// then agrees (creation-time ring_only vs per-adapt budget vs prefill gates),
/// instead of re-reading live RAM at dozens of moments and flipping in the
/// borderline band. Keyed by mapped footprint so serve reloads with a
/// different model re-latch; mismatched keys fall back to live values
/// (pre-latch sites: tier open, early pools).
static BOUNDED_LATCH: std::sync::Mutex<Option<(u64, Option<u64>)>> = std::sync::Mutex::new(None);

pub fn latch_bounded_mode(mapped_bytes: u64) {
    if let Ok(mut l) = BOUNDED_LATCH.lock() {
        *l = Some((mapped_bytes, available_ram()));
    }
}

fn latched_avail(mapped_bytes: u64) -> Option<Option<u64>> {
    BOUNDED_LATCH.lock().ok().and_then(|l| l.as_ref().filter(|(k, _)| *k == mapped_bytes).map(|(_, a)| *a))
}

/// `bounded_mode_for` against the latched (or live) available RAM.
pub fn bounded_mode(mapped_bytes: u64) -> bool {
    match latched_avail(mapped_bytes) {
        Some(a) => bounded_mode_for(mapped_bytes, a),
        None => bounded_mode_for(mapped_bytes, available_ram()),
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

/// Latched (or live) available-RAM thread cap: `bounded_cap_for(mapped, avail)`.
pub fn bounded_cap(mapped_bytes: u64) -> usize {
    match latched_avail(mapped_bytes) {
        Some(a) => bounded_cap_for(mapped_bytes, a),
        None => bounded_cap_for(mapped_bytes, available_ram()),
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

/// RAM-pressure watchdog (wave 2): a hard automated kill BEFORE pagefile
/// spill. The governor trims the working set, but total committed anon
/// (matrix cache, arenas, staging buffers) plus OS/app pressure can still
/// exhaust available RAM — at that point the memory manager writes dirty
/// anon pages to the pagefile (the saturation/spill loop bounded mode exists
/// to prevent). This thread samples available RAM every 500 ms in bounded
/// mode and exits the process (code 3) the moment it crosses the floor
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
    let floor_mb: u64 = std::env::var("STRATA_RAM_FLOOR_MB")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(2048)
        .clamp(512, 16384);
    let _ = std::thread::Builder::new().name("strata-ram-watchdog".into()).spawn(move || loop {
        std::thread::sleep(std::time::Duration::from_millis(500));
        if let Some(a) = available_ram()
            && a < floor_mb << 20
        {
            eprintln!("*** RAM WATCHDOG: available RAM {} MiB below floor {} MiB — aborting before pagefile spill (raise STRATA_RAM_FLOOR_MB to tolerate more pressure)", a >> 20, floor_mb);
            std::process::exit(3);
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
                        let extra_bytes = GOV_EXTRA.load(std::sync::atomic::Ordering::Relaxed)
                            + GOV_EVICT.load(std::sync::atomic::Ordering::Relaxed)
                            + HOST_SHARE_PINNED.load(std::sync::atomic::Ordering::Relaxed);
                        let mut target = arena + extra_bytes + (5u64 << 30);
                        // Env cap folds in as a tightening-only ceiling (floored at
                        // arena + extra + 2 GiB so it can never spill counted anon).
                        if let Ok(v) = std::env::var("STRATA_WS_CAP_MB")
                            && let Ok(mb) = v.trim().parse::<u64>()
                            && mb > 0
                        {
                            target = target.min((mb << 20).max(arena + extra_bytes + (2u64 << 30)));
                        }
                        let target = target as usize;
                        if c.ws > target + target / 4 {
                            let (mut cur_min, mut _cur_max) = (0usize, 0usize);
                            if GetProcessWorkingSetSize(proc, &mut cur_min, &mut _cur_max) == 0 {
                                cur_min = 0;
                            }
                            // A literal 0 minimum is rejected (err 87) where a
                            // quota floor exists; 204800 is the observed
                            // default minimum quota.
                            let qmin = if cur_min == usize::MAX || cur_min > target || cur_min == 0 {
                                204800usize.min(target)
                            } else {
                                cur_min
                            };
                            // Variant fallback (wave 2): first success wins and
                            // is remembered; logged once per variant discovery.
                            let mut ok = false;
                            let mut used = variant;
                            if variant == 0 || variant == 1 {
                                if SetProcessWorkingSetSizeEx(proc, qmin, target, 0) != 0 { ok = true; used = 1; }
                            }
                            if !ok && (variant == 0 || variant == 2) {
                                if SetProcessWorkingSetSizeEx(proc, 0, target, 0) != 0 { ok = true; used = 2; }
                            }
                            if !ok && (variant == 0 || variant == 3) {
                                if SetProcessWorkingSetSize(proc, qmin, target) != 0 { ok = true; used = 3; }
                            }
                            if ok {
                                if variant == 0 {
                                    variant = used;
                                    eprintln!("working-set governor: trim variant {variant} active (target {} MiB)", target >> 20);
                                }
                                trims += 1;
                                if last_log.is_none_or(|t| t.elapsed() >= std::time::Duration::from_secs(60)) {
                                    last_log = Some(std::time::Instant::now());
                                    eprintln!("working-set governor: trim #{trims}: ws {} MiB above target {} MiB (arena {} MiB), quota lowered", c.ws >> 20, target >> 20, arena >> 20);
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
    fn margin_is_subtracted() {
        if let Some(t) = total_ram() {
            assert_eq!(ram_cap(1 << 30, 0), Some(t.saturating_sub(1 << 30)));
        }
    }
}

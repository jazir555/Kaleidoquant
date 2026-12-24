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

/// `bounded_mode_for` against the live available RAM.
pub fn bounded_mode(mapped_bytes: u64) -> bool {
    bounded_mode_for(mapped_bytes, available_ram())
}

/// Concurrent token-thread cap in bounded mode (Pass 63; raised Pass 64):
/// 8 when the mapped footprint exceeds 4x available RAM, 12 when it merely
/// exceeds 2x, else unbounded. The cap bounds fault/read concurrency; with
/// `pread` tier serving (no WS faults) and byte-budgeted caches this rate is
/// RAM-safe — verified by perf counters (zero page writes at caps 4, 6 and 8
/// on the warm-cache production path; cap 12 measured slower under contention
/// and was reverted — 8 is the measured optimum on the 32 GiB dev box).
pub fn bounded_cap_for(mapped_bytes: u64, available: Option<u64>) -> usize {
    match available {
        Some(a) if mapped_bytes > a.saturating_mul(4) => 8,
        Some(a) if mapped_bytes > a.saturating_mul(2) => 12,
        _ => usize::MAX,
    }
}

/// Live available-RAM thread cap: `bounded_cap_for(mapped, available_ram())`.
pub fn bounded_cap(mapped_bytes: u64) -> usize {
    bounded_cap_for(mapped_bytes, available_ram())
}

/// Spawn the working-set governor (Windows; no-op elsewhere, returns false).
/// The governor is the SINGLE owner of the WS quota in bounded mode (Pass 63
/// round-2 audits): `STRATA_WS_CAP_MB` folds into its target instead of a
/// competing one-shot writer, spawn is once-per-process, and the first tick runs
/// immediately (re-asserting after any load-time trim reset the quota). Every
/// 4 s it measures the true working set (`K32GetProcessMemoryInfo` — NOT
/// `GetProcessWorkingSetSize`, which returns min/max *quotas*) and, when WS
/// exceeds the live target by 25%, sets the quota toward it with a sanitized
/// minimum (`SIZE_MAX` sentinel -> 0, clamped <= target; failures logged once).
/// Target = live anonymous arena RAM (floored there so trimming never spills
/// arena pages) + `extra_bytes` (baked tensors + expert-cache/parked budgets +
/// misc pools, supplied by the caller) + 6 GiB file-page room; an env cap can
/// only tighten it, never below arena + 2 GiB. Backstop only: bounded-mode
/// `pread` serving keeps file pages out of the WS on the hot path. Thread lives
/// until process exit.
pub fn spawn_ws_governor(extra_bytes: u64) -> bool {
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
                fn K32GetProcessMemoryInfo(proc: *mut core::ffi::c_void, counters: *mut CountersEx, cb: u32) -> i32;
                fn GetLastError() -> u32;
            }
            let mut logged_fail = false;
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
                        let mut target = arena + extra_bytes + (6u64 << 30);
                        // Env cap folds in as a tightening-only ceiling (floored at
                        // arena + 2 GiB so it can never spill arena pages).
                        if let Ok(v) = std::env::var("STRATA_WS_CAP_MB")
                            && let Ok(mb) = v.trim().parse::<u64>()
                            && mb > 0
                        {
                            target = target.min(((mb << 20).max(arena + (2u64 << 30))).max(arena + (2u64 << 30)));
                        }
                        let target = target as usize;
                        if c.ws > target + target / 4 {
                            let (mut cur_min, mut _cur_max) = (0usize, 0usize);
                            if GetProcessWorkingSetSize(proc, &mut cur_min, &mut _cur_max) == 0 {
                                cur_min = 0;
                            }
                            if cur_min == usize::MAX || cur_min > target {
                                cur_min = 0;
                            }
                            if SetProcessWorkingSetSizeEx(proc, cur_min, target, 0) == 0 && !logged_fail {
                                logged_fail = true;
                                eprintln!("working-set governor: SetProcessWorkingSetSizeEx to {} MiB refused (err {})", target >> 20, GetLastError());
                            }
                        }
                    }
                }
                std::thread::sleep(std::time::Duration::from_secs(4));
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
        assert_eq!(bounded_cap_for(120 * gib, Some(21 * gib)), 8);
        assert_eq!(bounded_cap_for(50 * gib, Some(21 * gib)), 12);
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

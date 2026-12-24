#include "llama-mmap.h"

#include "llama-impl.h"

#include "ggml.h"

#include <cstring>
#include <cstdlib>
#include <cctype>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <condition_variable>
#include <deque>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <cerrno>
#include <algorithm>

#ifdef __has_include
    #if __has_include(<unistd.h>)
        #include <unistd.h>
        #include <fcntl.h>
        #include <sys/stat.h>
        #include <sys/uio.h>
        #if defined(_POSIX_MAPPED_FILES)
            #include <sys/mman.h>
        #endif
        #if defined(_POSIX_MEMLOCK_RANGE)
            #include <sys/resource.h>
        #endif
    #endif
#endif

#if defined(__linux__)
    #include <sys/ioctl.h>
#endif

#if defined(_WIN32)
    #define WIN32_LEAN_AND_MEAN
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <malloc.h>
    #include <windows.h>
    #include <io.h>
    #include <psapi.h>
#endif

#if defined(__APPLE__)
#include <TargetConditionals.h>
#endif

#ifdef _WIN32
#    define llama_mmap_ftell _ftelli64
#    define llama_mmap_fseek _fseeki64
#else
#    define llama_mmap_ftell ftello
#    define llama_mmap_fseek fseeko
#endif

// TODO: consider moving to llama-impl.h if needed in more places
#if defined(_WIN32)
static std::string llama_format_win_err(DWORD err) {
    LPSTR buf;
    size_t size = FormatMessageA(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                                 NULL, err, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT), (LPSTR)&buf, 0, NULL);
    if (!size) {
        return "FormatMessageA failed";
    }
    std::string ret(buf, size);
    LocalFree(buf);
    return ret;
}
#endif

// Host memory and file residency policy, ported from RustingStrata (memory.rs, weights.rs).
// Windows is the primary target of this fork; POSIX branches are guarded to the platforms
// that provide the APIs.

static bool llama_env_flag(const char * name) {
    const char * v = getenv(name);
    return v && *v && strcmp(v, "0") != 0;
}

static uint64_t llama_env_u64(const char * name, uint64_t def = 0) {
    const char * v = getenv(name);
    if (!v || !*v) {
        return def;
    }
    return strtoull(v, nullptr, 10);
}

#if defined(__linux__)
static uint64_t llama_meminfo_kb(const char * key) {
    FILE * f = fopen("/proc/meminfo", "r");
    if (!f) {
        return 0;
    }
    char line[256];
    uint64_t res = 0;
    const size_t key_len = strlen(key);
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, key, key_len) == 0) {
            res = strtoull(line + key_len, nullptr, 10) << 10;
            break;
        }
    }
    fclose(f);
    return res;
}
#endif

uint64_t llama_host_ram_total() {
    static const uint64_t total = []() -> uint64_t {
#if defined(_WIN32)
        MEMORYSTATUSEX st{};
        st.dwLength = sizeof(st);
        return GlobalMemoryStatusEx(&st) ? (uint64_t) st.ullTotalPhys : 0;
#elif defined(__linux__)
        return llama_meminfo_kb("MemTotal:");
#else
        const long pages = sysconf(_SC_PHYS_PAGES);
        const long page  = sysconf(_SC_PAGESIZE);
        return pages > 0 && page > 0 ? (uint64_t) pages * (uint64_t) page : 0;
#endif
    }();
    return total;
}

uint64_t llama_host_ram_available() {
#if defined(_WIN32)
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    return GlobalMemoryStatusEx(&st) ? (uint64_t) st.ullAvailPhys : 0;
#elif defined(__linux__)
    return llama_meminfo_kb("MemAvailable:");
#else
    return 0;
#endif
}

static std::atomic<uint64_t> llama_mapped{0};

void llama_mapped_bytes_add(size_t n) {
    llama_mapped.fetch_add((uint64_t) n, std::memory_order_relaxed);
}

void llama_mapped_bytes_sub(size_t n) {
    llama_mapped.fetch_sub((uint64_t) n, std::memory_order_relaxed);
}

uint64_t llama_mapped_bytes() {
    return llama_mapped.load(std::memory_order_relaxed);
}

// whether the mapped model files fit in RAM with 4 GiB to spare (STRATA_PRELOAD overrides)
bool llama_mapped_fits_ram() {
    const char * preload = getenv("STRATA_PRELOAD");
    if (preload) {
        return strcmp(preload, "0") != 0;
    }
    const uint64_t total = llama_host_ram_total();
    if (total == 0) {
        return false;
    }
    const uint64_t avail = llama_host_ram_available();
    const uint64_t budget = avail > 0 ? std::min(avail, total) : total;
    return llama_mapped_bytes() + (4ull << 30) <= budget;
}

bool llama_bounded_mode(uint64_t mapped_bytes) {
    const uint64_t avail = llama_host_ram_available();
    if (avail == 0) {
        return false;
    }
    const uint64_t x2 = avail > std::numeric_limits<uint64_t>::max() / 2 ? std::numeric_limits<uint64_t>::max() : avail * 2;
    return mapped_bytes > x2;
}

size_t llama_bounded_thread_cap(uint64_t mapped_bytes) {
    const uint64_t avail = llama_host_ram_available();
    if (avail == 0) {
        return std::numeric_limits<size_t>::max();
    }
    const uint64_t max = std::numeric_limits<uint64_t>::max();
    const uint64_t x2 = avail > max / 2 ? max : avail * 2;
    const uint64_t x4 = avail > max / 4 ? max : avail * 4;
    if (mapped_bytes > x4) {
        return 4;
    }
    if (mapped_bytes > x2) {
        return 6;
    }
    return std::numeric_limits<size_t>::max();
}

// cap the process working set (soft cap: the OS trims the process to fit instead
// of letting mapped-file faults saturate system RAM)
static bool llama_apply_working_set_cap(uint64_t max_bytes) {
#if defined(_WIN32)
    HANDLE proc = GetCurrentProcess();
    SIZE_T cur_min = 0;
    SIZE_T cur_max = 0;
    if (!GetProcessWorkingSetSize(proc, &cur_min, &cur_max)) {
        cur_min = 0;
    }
    const SIZE_T want = (SIZE_T) std::min<uint64_t>(max_bytes, (uint64_t) std::numeric_limits<SIZE_T>::max());
    if (cur_max != 0 && cur_max <= want) {
        return false;
    }
    return SetProcessWorkingSetSizeEx(proc, cur_min, want, 0) != 0;
#else
    GGML_UNUSED(max_bytes);
    return false;
#endif
}

bool llama_apply_working_set_cap_from_env(uint64_t floor_bytes) {
    const uint64_t mb = llama_env_u64("STRATA_WS_CAP_MB");
    if (mb == 0) {
        return false;
    }
    const uint64_t want0 = mb > (std::numeric_limits<uint64_t>::max() >> 20) ? std::numeric_limits<uint64_t>::max() : mb << 20;
    const uint64_t want  = std::max(want0, floor_bytes);
    if (want != want0) {
        LLAMA_LOG_WARN("working-set cap: STRATA_WS_CAP_MB=%" PRIu64 " MiB is below resident arena RAM (%" PRIu64 " MiB); raising the cap to the arena floor\n",
                mb, floor_bytes >> 20);
    }
    return llama_apply_working_set_cap(want);
}

void llama_trim_working_set() {
#if defined(_WIN32)
    SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T) -1, (SIZE_T) -1);
#endif
}

#if defined(_WIN32)
// psapi is not linked by this build: resolve K32GetProcessMemoryInfo at runtime
using llama_get_proc_memory_info_t = BOOL (WINAPI *)(HANDLE, PROCESS_MEMORY_COUNTERS *, DWORD);
static llama_get_proc_memory_info_t llama_get_proc_memory_info() {
    static const auto fn = (llama_get_proc_memory_info_t) (void *) GetProcAddress(
            LoadLibraryW(L"psapi.dll"), "K32GetProcessMemoryInfo");
    return fn;
}
#endif

// 4 s working-set governor: the single owner of the WS quota in bounded mode.
// Target = live private (arena) bytes + extra + 6 GiB file-page room; an env cap
// only tightens it, never below arena + 2 GiB. Thread lives until process exit.
bool llama_spawn_ws_governor(uint64_t extra_bytes) {
    static std::atomic<bool> spawned{false};
    if (spawned.exchange(true)) {
        return false;
    }
#if defined(_WIN32)
    std::thread([extra_bytes]() {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        bool logged_fail = false;
        const auto get_mem_info = llama_get_proc_memory_info();
        for (;;) {
            HANDLE proc = GetCurrentProcess();
            PROCESS_MEMORY_COUNTERS_EX c{};
            c.cb = sizeof(c);
            if (get_mem_info && get_mem_info(proc, (PROCESS_MEMORY_COUNTERS *) &c, c.cb)) {
                const uint64_t arena  = (uint64_t) c.PrivateUsage;
                uint64_t target = arena + extra_bytes + (6ull << 30);
                const uint64_t mb = llama_env_u64("STRATA_WS_CAP_MB");
                if (mb > 0) {
                    const uint64_t env_target = mb > (std::numeric_limits<uint64_t>::max() >> 20) ? std::numeric_limits<uint64_t>::max() : mb << 20;
                    target = std::min(target, std::max(env_target, arena + (2ull << 30)));
                }
                const SIZE_T want = (SIZE_T) std::min<uint64_t>(target, (uint64_t) std::numeric_limits<SIZE_T>::max());
                if ((uint64_t) c.WorkingSetSize > target + target / 4) {
                    SIZE_T cur_min = 0;
                    SIZE_T cur_max = 0;
                    if (!GetProcessWorkingSetSize(proc, &cur_min, &cur_max)) {
                        cur_min = 0;
                    }
                    if (cur_min == (SIZE_T) -1 || cur_min > want) {
                        cur_min = 0;
                    }
                    if (!SetProcessWorkingSetSizeEx(proc, cur_min, want, 0) && !logged_fail) {
                        logged_fail = true;
                        LLAMA_LOG_WARN("working-set governor: SetProcessWorkingSetSizeEx to %zu MiB refused (err %lu)\n",
                                (size_t) (want >> 20), (unsigned long) GetLastError());
                    }
                }
            }
            std::this_thread::sleep_for(std::chrono::seconds(4));
        }
    }).detach();
    return true;
#else
    GGML_UNUSED(extra_bytes);
    return false;
#endif
}

// file system probing: network-fs detection and the btrfs compression advisory

struct llama_fs_probe {
    std::string fs; // file system type name, empty when unknown
    int btrfs_compressed = -1; // 1 yes, 0 no, -1 unknown or not btrfs
};

#if !defined(_WIN32)
static const std::string & llama_mountinfo() {
    static const std::string mounts = []() {
        std::string res;
        FILE * f = fopen("/proc/self/mountinfo", "r");
        if (!f) {
            return res;
        }
        char chunk[4096];
        size_t n;
        while ((n = fread(chunk, 1, sizeof(chunk), f)) > 0) {
            res.append(chunk, n);
        }
        fclose(f);
        return res;
    }();
    return mounts;
}

static std::string llama_mount_line(const std::string & p, const std::string & mounts) {
    std::string best;
    size_t best_len = 0;
    size_t pos = 0;
    while (pos < mounts.size()) {
        size_t eol = mounts.find('\n', pos);
        const std::string line = mounts.substr(pos, eol == std::string::npos ? std::string::npos : eol - pos);
        pos = eol == std::string::npos ? mounts.size() : eol + 1;
        const size_t sep = line.find(" - ");
        if (sep == std::string::npos) {
            continue;
        }
        const std::string pre = line.substr(0, sep);
        std::string mount;
        int field = 0;
        size_t f = 0;
        while (f < pre.size()) {
            const size_t sp = pre.find(' ', f);
            if (field++ == 4) {
                mount = pre.substr(f, sp == std::string::npos ? std::string::npos : sp - f);
                break;
            }
            f = sp == std::string::npos ? pre.size() : sp + 1;
        }
        if (!mount.empty() && p.compare(0, mount.size(), mount) == 0 && mount.size() > best_len) {
            best_len = mount.size();
            best = line;
        }
    }
    return best;
}

static std::string llama_fs_type_in(const std::string & p, const std::string & mounts) {
    const std::string line = llama_mount_line(p, mounts);
    const size_t sep = line.find(" - ");
    if (sep == std::string::npos) {
        return {};
    }
    const std::string after = line.substr(sep + 3);
    const size_t sp = after.find(' ');
    return after.substr(0, sp);
}

static std::string llama_canonical_path(const char * path) {
    char * rp = realpath(path, nullptr);
    if (!rp) {
        return path;
    }
    std::string res(rp);
    free(rp);
    return res;
}

static bool llama_btrfs_compressed_in(const std::string & p, const std::string & mounts) {
    const std::string line = llama_mount_line(p, mounts);
    const size_t sep = line.find(" - ");
    if (sep == std::string::npos) {
        return false;
    }
    const std::string after = line.substr(sep + 3);
    const size_t sp = after.find(' ');
    if (sp == std::string::npos || after.substr(0, sp) != "btrfs") {
        return false;
    }
    // fields after the fs type: source, then the super-block options
    const std::string rest = after.substr(sp + 1);
    const size_t sp2 = rest.find(' ');
    if (sp2 == std::string::npos) {
        return false;
    }
    const std::string opts = rest.substr(sp2 + 1);
    size_t f = 0;
    while (f <= opts.size()) {
        const size_t comma = opts.find(',', f);
        const std::string opt = opts.substr(f, comma == std::string::npos ? std::string::npos : comma - f);
        if (opt.rfind("compress", 0) == 0) {
            return true;
        }
        if (comma == std::string::npos) {
            break;
        }
        f = comma + 1;
    }
    return false;
}

#if defined(__linux__)
static bool llama_file_uncompressed(const char * path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        return false;
    }
    const unsigned long FS_IOC_GETFLAGS = 0x80086601;
    const uint32_t FS_NOCOMP_FL  = 0x400;
    const uint32_t FS_NOCOW_FL   = 0x800000;
    uint64_t flags = 0; // the kernel writes an int; a long-sized buffer is safe either way
    const bool ok = ioctl(fd, FS_IOC_GETFLAGS, &flags) == 0 && ((uint32_t) flags & (FS_NOCOMP_FL | FS_NOCOW_FL)) != 0;
    close(fd);
    return ok;
}
#endif
#endif

static llama_fs_probe llama_probe_fs(const char * path) {
    llama_fs_probe probe;
#if defined(_WIN32)
    char full[4096];
    const DWORD n = GetFullPathNameA(path, sizeof(full), full, nullptr);
    if (n == 0 || n >= sizeof(full)) {
        return probe;
    }
    std::string root(full, n);
    if (root.size() >= 2 && root[0] == '\\' && root[1] == '\\') {
        // UNC: \\server\share\... -> \\server\share
        const size_t p1 = root.find('\\', 2);
        const size_t p2 = p1 == std::string::npos ? std::string::npos : root.find('\\', p1 + 1);
        root = root.substr(0, p2 == std::string::npos ? root.size() : p2);
        if (root.back() != '\\') {
            root += '\\';
        }
    } else if (root.size() >= 3 && root[1] == ':') {
        root = root.substr(0, 3);
    }
    if (GetDriveTypeA(root.c_str()) == DRIVE_REMOTE) {
        probe.fs = "remote";
        return probe;
    }
    char fs_name[64] = {0};
    if (GetVolumeInformationA(root.c_str(), nullptr, 0, nullptr, nullptr, nullptr, fs_name, sizeof(fs_name))) {
        probe.fs = fs_name;
        for (auto & c : probe.fs) {
            c = (char) tolower((unsigned char) c);
        }
        // WinBtrfs volumes report "btrfs", but Windows exposes no compression attribute
        // for them, so the advisory stays silent here (btrfs_compressed == -1).
    }
#else
    const std::string p = llama_canonical_path(path);
    const std::string & mounts = llama_mountinfo();
    if (mounts.empty()) {
        return probe;
    }
    probe.fs = llama_fs_type_in(p, mounts);
    if (probe.fs == "btrfs") {
        probe.btrfs_compressed = llama_btrfs_compressed_in(p, mounts) ? 1 : 0;
    }
#endif
    return probe;
}

bool llama_path_is_network_fs(const char * path) {
    if (getenv("STRATA_PRELOAD")) {
        return false;
    }
    const llama_fs_probe probe = llama_probe_fs(path);
    if (probe.fs.empty()) {
        return false;
    }
    if (probe.fs == "remote") {
        return true;
    }
    static const char * const net[] = { "cifs", "smb3", "smbfs", "nfs", "nfs4", "9p", "ceph", "glusterfs" };
    for (const char * t : net) {
        if (probe.fs == t) {
            return true;
        }
    }
    return probe.fs.rfind("fuse.", 0) == 0;
}

void llama_warn_compressed_fs(const char * path, uint64_t mapped_bytes) {
    static std::atomic<bool> warned{false};
    if (warned.load(std::memory_order_relaxed)) {
        return;
    }
    const char * preload = getenv("STRATA_PRELOAD");
    if (preload && strcmp(preload, "0") != 0) {
        return;
    }
    const uint64_t total = llama_host_ram_total();
    const uint64_t avail = llama_host_ram_available();
    const uint64_t budget = avail > 0 && total > 0 ? std::min(avail, total) : total;
    if (budget != 0 && mapped_bytes + (4ull << 30) <= budget) {
        return; // fits in RAM: the page cache keeps it, compression does not re-read
    }
    const llama_fs_probe probe = llama_probe_fs(path);
    if (probe.btrfs_compressed != 1) {
        return;
    }
#if defined(__linux__)
    if (llama_file_uncompressed(path)) {
        return;
    }
#endif
    warned.store(true, std::memory_order_relaxed);
    LLAMA_LOG_WARN("note: %s is on a btrfs mount with compression and does not fit in RAM, so reading it from the drive is slow. "
            "Copy it into a folder with `chattr +m` or `chattr +C`, or onto another file system.\n", path);
}

// table read mode policy: pread / O_DIRECT / mmap by RAM fit and file system

llama_table_read_config llama_table_read_config_from_env() {
    llama_table_read_config config;
    if (const char * v = getenv("STRATA_DIRECT_ROWS")) {
        config.direct_rows = strcmp(v, "0") != 0 ? 1 : 0;
    }
    config.preload_ple = llama_env_flag("STRATA_PRELOAD_PLE");
    return config;
}

llama_table_read_policy llama_table_read_policy_resolve(
        llama_table_read_mode requested, const llama_table_read_config & config,
        bool fits_ram, bool is_zfs, bool direct_supported) {
    llama_table_read_policy policy;
    policy.requested = requested;
    switch (requested) {
        case LLAMA_TABLE_READ_AUTO:
            if (config.direct_rows == 1 && direct_supported) {
                policy.mode = LLAMA_TABLE_READ_DIRECT;
            } else if (config.direct_rows >= 0) {
                policy.mode = LLAMA_TABLE_READ_PREAD;
            } else if (direct_supported && !fits_ram && is_zfs) {
                policy.mode = LLAMA_TABLE_READ_DIRECT;
            } else {
                policy.mode = LLAMA_TABLE_READ_PREAD;
            }
            break;
        case LLAMA_TABLE_READ_DIRECT:
            policy.mode = direct_supported ? LLAMA_TABLE_READ_DIRECT : LLAMA_TABLE_READ_PREAD;
            break;
        case LLAMA_TABLE_READ_PREAD:
            policy.mode = LLAMA_TABLE_READ_PREAD;
            break;
        case LLAMA_TABLE_READ_MMAP:
            policy.mode = LLAMA_TABLE_READ_MMAP;
            break;
    }
    policy.direct_rows       = config.direct_rows;
    policy.page_cache_prewarm = policy.mode != LLAMA_TABLE_READ_DIRECT;
    policy.preload_ple        = config.preload_ple && policy.page_cache_prewarm;
    return policy;
}

llama_table_read_policy llama_table_read_policy_for(const char * path, llama_table_read_mode requested) {
    const llama_table_read_config config = llama_table_read_config_from_env();
    bool fits = false;
    bool zfs  = false;
    if (requested == LLAMA_TABLE_READ_AUTO && config.direct_rows < 0) {
        fits = llama_mapped_fits_ram();
        zfs  = !fits && llama_probe_fs(path).fs == "zfs";
    }
#if defined(__linux__)
    const bool direct_supported = true;
#else
    // O_DIRECT table reads are only plumbed on Linux in this fork (RS: cfg!(linux))
    const bool direct_supported = false;
#endif
    return llama_table_read_policy_resolve(requested, config, fits, zfs, direct_supported);
}

// reads mapped bytes into the page cache without waiting; defined with the mapping code below
static void llama_will_need(const void * addr, size_t size);
static void llama_prefetch_now(llama_memory_ranges mr);

#if defined(_POSIX_MAPPED_FILES)
// madvise over the page-aligned part of [base, base + len)
static void llama_madvise_pages(const void * base, size_t len, int advice) {
    static const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    if (page == 0 || len == 0) {
        return;
    }
    const uintptr_t p = (uintptr_t) base;
    const uintptr_t a = (p + page - 1) & ~(uintptr_t)(page - 1);
    const uintptr_t e = (p + len) & ~(uintptr_t)(page - 1);
    if (e > a) {
        madvise((void *) a, e - a, advice);
    }
}
#endif

static void llama_will_need(const void * addr, size_t size) {
#if defined(_WIN32) && _WIN32_WINNT >= 0x0601
    // Windows has no madvise: PrefetchVirtualMemory queues the reads of the whole range at once
    using prefetch_virtual_memory_t = BOOL (WINAPI *)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
    static const auto pPrefetchVirtualMemory = (prefetch_virtual_memory_t) (void *)
            GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "PrefetchVirtualMemory");
    if (!pPrefetchVirtualMemory || !addr || size == 0) {
        return;
    }
    static const SIZE_T page = [] {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        return (SIZE_T) si.dwPageSize;
    }();
    if (page == 0) {
        return;
    }
    const uintptr_t p = (uintptr_t) addr;
    const uintptr_t a = p & ~(uintptr_t)(page - 1);
    const uintptr_t e = (p + size + page - 1) & ~(uintptr_t)(page - 1);
    WIN32_MEMORY_RANGE_ENTRY entry;
    entry.VirtualAddress = (PVOID) a;
    entry.NumberOfBytes  = (SIZE_T) (e - a);
    pPrefetchVirtualMemory(GetCurrentProcess(), 1, &entry, 0);
#elif defined(_POSIX_MAPPED_FILES)
    // one madvise call reads at most one readahead window: step 128 KiB so a long range is not skipped
    char * a = (char *) ((uintptr_t) addr & ~(uintptr_t) 4095);
    char * const end = (char *) ((uintptr_t) addr + size);
    while (a < end) {
        const size_t l = std::min<size_t>((size_t) (end - a), 128 << 10);
        if (madvise(a, l, MADV_WILLNEED) != 0) {
            break;
        }
        a += l;
    }
#else
    GGML_UNUSED(addr);
    GGML_UNUSED(size);
#endif
}

static void llama_prefetch_now(llama_memory_ranges mr) {
    llama_prefetch(std::move(mr));
}

// bounded, low-priority prefetch queue: hints are dropped on overflow, never queued
// unboundedly, so a backlog cannot compete with demand faults for the drive
namespace {

struct llama_prefetch_queue {
    static constexpr size_t max_batches = 64;

    std::mutex mutex;
    std::condition_variable cond;
    std::deque<llama_memory_ranges> batches;
    bool stop = false;
    std::thread worker;

    llama_prefetch_queue() {
        worker = std::thread([this]() {
#if defined(_WIN32)
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#elif defined(__linux__) || defined(__APPLE__)
            nice(5); // read-ahead must never steal a core from the driving thread
#endif
            for (;;) {
                llama_memory_ranges batch;
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    cond.wait(lock, [this]() { return stop || !batches.empty(); });
                    if (batches.empty()) {
                        if (stop) {
                            return;
                        }
                        continue;
                    }
                    batch = std::move(batches.front());
                    batches.pop_front();
                }
                llama_prefetch_now(std::move(batch));
            }
        });
    }

    ~llama_prefetch_queue() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        cond.notify_all();
        if (worker.joinable()) {
            worker.join();
        }
    }

    void send(llama_memory_ranges batch) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (batches.size() >= max_batches) {
                return; // hint only: a dropped batch degrades to plain demand faults
            }
            batches.push_back(std::move(batch));
        }
        cond.notify_one();
    }
};

llama_prefetch_queue & llama_prefetch_queue_instance() {
    static llama_prefetch_queue queue;
    return queue;
}

} // namespace

// background page-cache preload: 4 threads over 2 MiB pieces, cancellable

namespace {

struct llama_preload_piece {
    const void * addr;
    size_t size;
};

struct llama_preload_state {
    std::mutex mutex;
    std::vector<std::pair<const void *, size_t>> ranges; // addr, size
    std::atomic<bool> started{false};
    std::atomic<bool> cancel{false};
    std::atomic<int>  active{0};
    std::atomic<size_t> cursor{0};
};

llama_preload_state & llama_preload() {
    static llama_preload_state state;
    return state;
}

} // namespace

void llama_preload_register_range(const void * addr, size_t size, size_t first, size_t last) {
    if (addr == nullptr || size == 0 || last <= first) {
        return;
    }
    first = std::min(first, size);
    last  = std::min(last, size);
    if (last <= first) {
        return;
    }
    llama_preload_state & st = llama_preload();
    std::lock_guard<std::mutex> lock(st.mutex);
    if (st.ranges.empty() && st.active.load() == 0) {
        // a new load cycle: re-arm a previous cycle so its state cannot block this one
        st.started.store(false);
        st.cancel.store(false);
        st.cursor.store(0);
    }
    st.ranges.emplace_back((const char *) addr + first, last - first);
}

void llama_preload_start() {
    llama_preload_state & st = llama_preload();
    bool expected = false;
    if (!st.started.compare_exchange_strong(expected, true)) {
        return;
    }
    if (!llama_mapped_fits_ram()) {
        return;
    }

    std::vector<llama_preload_piece> pieces;
    {
        std::lock_guard<std::mutex> lock(st.mutex);
        for (const auto & range : st.ranges) {
            const size_t piece = 2ull << 20;
            for (size_t off = 0; off < range.second; off += piece) {
                pieces.push_back({ (const char *) range.first + off, std::min(piece, range.second - off) });
            }
        }
        // the ranges are consumed by this start: a later registration cycle can re-arm
        st.ranges.clear();
    }
    if (pieces.empty()) {
        return;
    }

    const unsigned hw = std::thread::hardware_concurrency();
    const size_t avail = hw > 0 ? hw : 1;
    size_t k = std::min<size_t>(4, avail);
    const uint64_t env_k = llama_env_u64("STRATA_PRELOAD_THREADS");
    if (env_k > 0) {
        k = (size_t) std::min<uint64_t>(env_k, avail);
    }

    auto shared = std::make_shared<std::vector<llama_preload_piece>>(std::move(pieces));
    for (size_t i = 0; i < k; ++i) {
        st.active.fetch_add(1);
        try {
            std::thread([&st, shared]() {
#if defined(_WIN32)
                SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#elif defined(__linux__) || defined(__APPLE__)
                nice(5);
#endif
                for (;;) {
                    if (st.cancel.load(std::memory_order_relaxed)) {
                        break;
                    }
                    const size_t idx = st.cursor.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= shared->size()) {
                        break;
                    }
                    const llama_preload_piece & p = (*shared)[idx];
                    llama_will_need(p.addr, p.size);
                }
                st.active.fetch_sub(1);
            }).detach();
        } catch (...) {
            st.active.fetch_sub(1);
        }
    }
}

void llama_preload_cancel() {
    llama_preload_state & st = llama_preload();
    st.cancel.store(true);
    std::lock_guard<std::mutex> lock(st.mutex);
    st.ranges.clear();
}

bool llama_preload_in_progress() {
    return llama_preload().active.load() > 0;
}

// llama_file


struct llama_file::impl {
#if defined(_WIN32)
    // Keep the buffered handle as the logical cursor; the direct handle only issues aligned I/O.
    HANDLE fp_win32        = INVALID_HANDLE_VALUE;
    HANDLE fp_win32_direct = INVALID_HANDLE_VALUE;

    std::string GetErrorMessageWin32(DWORD error_code) const {
        std::string ret;
        LPSTR lpMsgBuf = NULL;
        DWORD bufLen = FormatMessageA(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS,
                                    NULL, error_code, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT), (LPSTR)&lpMsgBuf, 0, NULL);
        if (!bufLen) {
            ret = format("Win32 error code: %lx", error_code);
        } else {
            ret = lpMsgBuf;
            LocalFree(lpMsgBuf);
        }

        while (!ret.empty() && (ret.back() == '\r' || ret.back() == '\n')) {
            ret.pop_back();
        }

        return ret;
    }

    impl(const char * fname, const char * mode, const bool use_direct_io = false) : fname(fname) {
        init_buffered_io(mode);
        if (use_direct_io && std::strcmp(mode, "rb") == 0) {
            DWORD error = ERROR_SUCCESS;
            if (!init_direct_io(error)) {
                LLAMA_LOG_WARN("Failed to open file '%s' with unbuffered I/O: %s. Falling back to buffered I/O\n",
                               fname, GetErrorMessageWin32(error).c_str());
            }
        }
    }

    bool init_direct_io(DWORD& error) {
        error = ERROR_SUCCESS;
        alignment = 1;

        fp_win32_direct = ReOpenFile(
            fp_win32,
            GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            FILE_FLAG_NO_BUFFERING);

        if (fp_win32_direct == INVALID_HANDLE_VALUE) {
            error = GetLastError();
            return false;
        }

        const bool ok = [&]() -> bool {
#if defined(NTDDI_VERSION) && defined(NTDDI_WIN8) && (NTDDI_VERSION >= NTDDI_WIN8)
            FILE_STORAGE_INFO storage_info{};
            if (!GetFileInformationByHandleEx(
                    fp_win32_direct,
                    FileStorageInfo,
                    &storage_info,
                    static_cast<DWORD>(sizeof(storage_info)))) {
                error = GetLastError();
                return false;
            }

            alignment = std::max<size_t>({
                static_cast<size_t>(storage_info.LogicalBytesPerSector),
                static_cast<size_t>(storage_info.PhysicalBytesPerSectorForAtomicity),
                static_cast<size_t>(storage_info.PhysicalBytesPerSectorForPerformance),
                static_cast<size_t>(storage_info.FileSystemEffectivePhysicalBytesPerSectorForAtomicity)
            });
#else
            error = ERROR_NOT_SUPPORTED;
            return false;
#endif
            // Required for bit-mask rounding and aligned allocation schemes.
            if (alignment <= 1 || (alignment & (alignment - 1)) != 0) {
                error = ERROR_NOT_SUPPORTED;
                return false;
            }

            // ReOpenFile creates a distinct handle; explicitly start direct I/O at offset 0.
            LARGE_INTEGER zero{};
            if (!SetFilePointerEx(fp_win32_direct, zero, nullptr, FILE_BEGIN)) {
                error = GetLastError();
                return false;
            }

            return true;
        }();

        if (!ok) {
            CloseHandle(fp_win32_direct);
            fp_win32_direct = INVALID_HANDLE_VALUE;
            alignment = 1;
            return false;
        }

        LLAMA_LOG_INFO("%s: file '%s' opened with unbuffered I/O (alignment: %zu bytes)\n",
                       __func__, fname.c_str(), alignment);
        return true;
    }

    void init_buffered_io(const char * mode) {
        fp = ggml_fopen(fname.c_str(), mode);
        if (fp == NULL) {
            throw std::runtime_error(format("failed to open %s: %s", fname.c_str(), strerror(errno)));
        }
        fp_win32 = (HANDLE) _get_osfhandle(_fileno(fp));
        seek(0, SEEK_END);
        size = tell();
        seek(0, SEEK_SET);
    }

    impl(FILE * file) : fname("(file*)"), owns_fp(false) {
        fp = file;
        fp_win32 = (HANDLE) _get_osfhandle(_fileno(fp));
        seek(0, SEEK_END);
        size = tell();
        seek(0, SEEK_SET);
    }

    size_t tell() const {
        LARGE_INTEGER li;
        li.QuadPart = 0;
        BOOL ret = SetFilePointerEx(fp_win32, li, &li, FILE_CURRENT);
        if (!ret) {
            throw std::runtime_error(format("tell error: %s", GetErrorMessageWin32(GetLastError()).c_str()));
        }

        return li.QuadPart;
    }

    void seek(size_t offset, int whence) const {
        static_assert(SEEK_SET == FILE_BEGIN, "SEEK_SET != FILE_BEGIN");
        static_assert(SEEK_CUR == FILE_CURRENT, "SEEK_CUR != FILE_CURRENT");
        static_assert(SEEK_END == FILE_END, "SEEK_END != FILE_END");

        LARGE_INTEGER li;
        li.QuadPart = offset;
        BOOL ret = SetFilePointerEx(fp_win32, li, NULL, whence);
        if (!ret) {
            throw std::runtime_error(format("seek error: %s", GetErrorMessageWin32(GetLastError()).c_str()));
        }
    }

    void read_raw_unsafe(void * ptr, size_t len) {
        if (len == 0) {
            return;
        }

        const size_t read_offset = tell();
        if (read_offset > size) {
            throw std::runtime_error("unexpectedly reached end of file");
        }

        if (!has_direct_io()) {
            const size_t read_size = std::min(len, size - read_offset);
            size_t bytes_read = 0;
            while (bytes_read < read_size) {
                const DWORD to_read = (DWORD) std::min<size_t>(read_size - bytes_read, MAXDWORD);
                DWORD chunk_read = 0;
                BOOL result = ReadFile(fp_win32, reinterpret_cast<char *>(ptr) + bytes_read,
                                       to_read, &chunk_read, NULL);
                if (!result) {
                    throw std::runtime_error(format("read error: %s", GetErrorMessageWin32(GetLastError()).c_str()));
                }
                if (chunk_read < to_read) {
                    throw std::runtime_error("unexpectedly reached end of file");
                }

                bytes_read += chunk_read;
            }
            return;
        }

        DWORD error = ERROR_SUCCESS;
        if ((read_offset & (alignment - 1)) != 0 ||
            (len & (alignment - 1)) != 0 ||
            (reinterpret_cast<uintptr_t>(ptr) & (alignment - 1)) != 0) {
            error = ERROR_INVALID_PARAMETER;
        } else {
            LARGE_INTEGER li;
            li.QuadPart = read_offset;
            if (!SetFilePointerEx(fp_win32_direct, li, NULL, FILE_BEGIN)) {
                error = GetLastError();
            }
        }

        size_t bytes_read = 0;
        const size_t max_read_size = (size_t) MAXDWORD & ~(alignment - 1);
        while (error == ERROR_SUCCESS && bytes_read < len) {
            const DWORD to_read = (DWORD) std::min(len - bytes_read, max_read_size);
            DWORD chunk_read = 0;
            BOOL result = ReadFile(fp_win32_direct, reinterpret_cast<char *>(ptr) + bytes_read,
                                   to_read, &chunk_read, NULL);
            if (!result) {
                error = GetLastError();
                if (error == ERROR_HANDLE_EOF && bytes_read == size - read_offset) {
                    error = ERROR_SUCCESS;
                    break;
                }
                break;
            }

            bytes_read += chunk_read;
            if (chunk_read < to_read) {
                if (bytes_read == size - read_offset) {
                    break;
                }
                error = ERROR_HANDLE_EOF;
            }
        }

        if (error == ERROR_INVALID_PARAMETER || error == ERROR_INVALID_USER_BUFFER || error == ERROR_NOACCESS) {
            LLAMA_LOG_WARN("%s: file '%s' falling back to buffered I/O due to %s\n",
                           __func__, fname.c_str(), GetErrorMessageWin32(error).c_str());
            CloseHandle(fp_win32_direct);
            fp_win32_direct = INVALID_HANDLE_VALUE;
            alignment = 1;
            seek(read_offset, SEEK_SET);
            read_raw_unsafe(ptr, len);
            return;
        }
        if (error != ERROR_SUCCESS) {
            throw std::runtime_error(format("read error: %s", GetErrorMessageWin32(error).c_str()));
        }

        seek(len > size - read_offset ? size : read_offset + len, SEEK_SET);
    }

    void read_aligned_chunk(void * dest, size_t len) {
        if (len == 0) {
            return;
        }

        const size_t offset = tell();
        if (offset > size || len > size - offset) {
            throw std::runtime_error("unexpectedly reached end of file");
        }

        const size_t aligned_offset = offset & ~(alignment - 1);
        const size_t offset_from_alignment = offset - aligned_offset;
        const size_t bytes_to_read = (offset_from_alignment + len + alignment - 1) & ~(alignment - 1);
        const size_t buffer_size = std::min<size_t>(bytes_to_read, LLAMA_DIRECT_IO_BUFFER_SIZE);

        struct aligned_buffer_deleter {
            void operator()(void * p) const { _aligned_free(p); }
        };
        std::unique_ptr<void, aligned_buffer_deleter> buffer(_aligned_malloc(buffer_size, alignment));
        if (!buffer) {
            LLAMA_LOG_WARN("%s: Falling back to buffered I/O due to %s\n",
                           __func__, GetErrorMessageWin32(ERROR_NOT_ENOUGH_MEMORY).c_str());
            CloseHandle(fp_win32_direct);
            fp_win32_direct = INVALID_HANDLE_VALUE;
            alignment = 1;
            seek(offset, SEEK_SET);
            read_raw_unsafe(dest, len);
            return;
        }

        seek(aligned_offset, SEEK_SET);

        size_t skip   = offset_from_alignment;
        size_t copied = 0;
        for (size_t done = 0; done < bytes_to_read; ) {
            const size_t n = std::min(buffer_size, bytes_to_read - done);
            read_raw_unsafe(buffer.get(), n);

            const size_t chunk_skip = std::min(skip, n);
            const size_t count = std::min(n - chunk_skip, len - copied);
            memcpy(reinterpret_cast<char *>(dest) + copied, reinterpret_cast<char *>(buffer.get()) + chunk_skip, count);

            copied += count;
            skip   -= chunk_skip;
            done   += n;
        }

        seek(offset + len, SEEK_SET);
    }

    void read_raw(void * ptr, size_t len) {
        if (len == 0) {
            return;
        }

        const size_t offset = tell();
        if (offset > size || len > size - offset) {
            throw std::runtime_error("unexpectedly reached end of file");
        }

        if (has_direct_io()) {
            read_aligned_chunk(ptr, len);
        } else {
            read_raw_unsafe(ptr, len);
        }
    }

    uint32_t read_u32() {
        uint32_t val;
        read_raw(&val, sizeof(val));
        return val;
    }

    void write_raw(const void * ptr, size_t len) const {
        size_t bytes_written = 0;
        while (bytes_written < len) {
            size_t chunk_size = std::min<size_t>(len - bytes_written, LLAMA_DIRECT_IO_BUFFER_SIZE);
            DWORD chunk_written = 0;
            BOOL result = WriteFile(fp_win32, reinterpret_cast<char const*>(ptr) + bytes_written, chunk_size, &chunk_written, NULL);
            if (!result) {
                throw std::runtime_error(format("write error: %s", GetErrorMessageWin32(GetLastError()).c_str()));
            }
            if (chunk_written < chunk_size || chunk_written == 0) {
                throw std::runtime_error("unexpectedly failed to write bytes");
            }

            bytes_written += chunk_written;
        }
    }

    void write_u32(uint32_t val) const {
        write_raw(&val, sizeof(val));
    }

    bool has_direct_io() const {
        return fp_win32_direct != INVALID_HANDLE_VALUE && alignment > 1;
    }

    ~impl() {
        if (fp_win32_direct != INVALID_HANDLE_VALUE) {
            CloseHandle(fp_win32_direct);
        }
        if (fp && owns_fp) {
            std::fclose(fp);
        }
    }
    std::string fname;
#else
    impl(const char * fname, const char * mode, [[maybe_unused]] const bool use_direct_io = false) : fname(fname) {
#ifdef __linux__
        // Try unbuffered I/O for read only
        if (use_direct_io && std::strcmp(mode, "rb") == 0) {
            if (init_fd()) {
                LLAMA_LOG_INFO("%s: file '%s' opened with direct I/O (alignment: %zu bytes)\n",
                               __func__, fname, alignment);
                return;
            }
            LLAMA_LOG_WARN("Failed to open file '%s' with unbuffered I/O: %s. Falling back to buffered I/O\n",
                           fname, strerror(errno));
        }
#endif
        init_fp(mode);
    }

#ifdef __linux__
    bool init_fd() {
        fd = open(fname.c_str(), O_RDONLY | O_DIRECT);

        if (fd != -1) {
            struct stat file_stats{};
            fstat(fd, &file_stats);

            size = file_stats.st_size;
            alignment = file_stats.st_blksize;

            off_t ret = lseek(fd, 0, SEEK_SET);
            if (ret == -1) {
                throw std::runtime_error(format("seek error: %s", strerror(errno)));
            }
            return true;
        }
        return false;
    }
#endif

    void init_fp(const char * mode) {
        fp = ggml_fopen(fname.c_str(), mode);
        if (fp == NULL) {
            throw std::runtime_error(format("failed to open %s: %s", fname.c_str(), strerror(errno)));
        }
        seek(0, SEEK_END);
        size = tell();
        seek(0, SEEK_SET);
    }

    impl(FILE * file) : fname("(file*)"), owns_fp(false) {
        fp = file;
        seek(0, SEEK_END);
        size = tell();
        seek(0, SEEK_SET);
    }

    size_t tell() const {
        if (fd == -1) {
            off_t ret = llama_mmap_ftell(fp);
            if (ret == -1) {
                throw std::runtime_error(format("ftell error: %s", strerror(errno)));
            }

            return (size_t) ret;
        }

        off_t pos = lseek(fd, 0, SEEK_CUR);
        if (pos == -1) {
            throw std::runtime_error(format("lseek error: %s", strerror(errno)));
        }
        return (size_t) pos;
    }

    void seek(size_t offset, int whence) const {
        off_t ret = 0;
        if (fd == -1) {
            ret = llama_mmap_fseek(fp, offset, whence);
        } else {
            ret = lseek(fd, offset, whence);
        }
        if (ret == -1) {
            throw std::runtime_error(format("seek error: %s", strerror(errno)));
        }
    }

    void read_raw_unsafe(void * ptr, size_t len) {
        if (len == 0) {
            return;
        }
        errno = 0;
        if (fd == -1) {
            const size_t read_offset = tell();
            const size_t to_read = std::min(len, size - read_offset);

            std::size_t ret = std::fread(ptr, to_read, 1, fp);
            if (ferror(fp)) {
                throw std::runtime_error(format("read error: %s", strerror(errno)));
            }
            if (to_read > 0 && ret != 1) {
                throw std::runtime_error("unexpectedly reached end of file");
            }
        } else {
            size_t bytes_read = 0;
            while (bytes_read < len) {
                const size_t to_read = len - bytes_read;
                ssize_t ret = ::read(fd, reinterpret_cast<char *>(ptr) + bytes_read, to_read);

                if (ret == -1) {
                    if (errno == EINTR) {
                        continue;
                    }
                    if (errno == EFAULT || errno == EINVAL || errno == EIO) {
                        LLAMA_LOG_WARN("%s: file '%s' falling back to buffered I/O due to %s\n",
                                       __func__, fname.c_str(), strerror(errno));
                        const size_t read_offset = tell();
                        close(fd);
                        fd = -1;
                        alignment = 1;
                        init_fp("rb");
                        seek(read_offset, SEEK_SET);
                        read_raw_unsafe(static_cast<char *>(ptr) + bytes_read, to_read);
                        return;
                    }
                    throw std::runtime_error(format("read error: %s", strerror(errno)));
                }
                if (ret == 0) {
                    off_t pos = lseek(fd, 0, SEEK_CUR);
                    if (pos != -1 && (size_t) pos == size) {
                        std::memset(reinterpret_cast<char *>(ptr) + bytes_read, 0, len - bytes_read);
                        return;
                    }
                    throw std::runtime_error("unexpectedly reached end of file");
                }

                bytes_read += (size_t) ret;
            }
        }
    }

    void read_aligned_chunk(void * dest, size_t len) {
        size_t offset = tell();
        off_t aligned_offset = offset & ~(alignment - 1);
        off_t offset_from_alignment = offset - aligned_offset;
        size_t bytes_to_read = (offset_from_alignment + len + alignment - 1) & ~(alignment - 1);

        // stage through a bounded buffer, so that a large tensor is not held in memory twice while it loads
        const size_t buffer_size = std::min<size_t>(bytes_to_read, LLAMA_DIRECT_IO_BUFFER_SIZE);

        void * raw_buffer = nullptr;
        int ret = posix_memalign(&raw_buffer, alignment, buffer_size);
        if (ret != 0) {
            LLAMA_LOG_WARN("%s: file '%s' falling back to buffered I/O due to %s\n",
                           __func__, fname.c_str(), strerror(ret));
            close(fd);
            fd = -1;
            alignment = 1;
            init_fp("rb");
            seek(offset, SEEK_SET);
            read_raw_unsafe(dest, len);
            return;
        }

        struct aligned_buffer_deleter {
            void operator()(void * p) const { free(p); }
        };
        std::unique_ptr<void, aligned_buffer_deleter> buffer(raw_buffer);

        seek(aligned_offset, SEEK_SET);

        size_t skip   = offset_from_alignment;
        size_t copied = 0;
        for (size_t done = 0; done < bytes_to_read; ) {
            const size_t n = std::min(buffer_size, bytes_to_read - done);
            read_raw_unsafe(buffer.get(), n);

            const size_t count = std::min(n - skip, len - copied);
            memcpy(reinterpret_cast<char *>(dest) + copied, reinterpret_cast<char *>(buffer.get()) + skip, count);

            copied += count;
            skip    = 0;
            done   += n;
        }

        seek(offset + len, SEEK_SET);
    }

    void read_raw(void * ptr, size_t len) {
        if (has_direct_io()) {
            read_aligned_chunk(ptr, len);
        } else {
            read_raw_unsafe(ptr, len);
        }
    }

    uint32_t read_u32() {
        uint32_t ret;
        read_raw(&ret, sizeof(ret));
        return ret;
    }

    void write_raw(const void * ptr, size_t len) const {
        if (len == 0) {
            return;
        }
        errno = 0;
        size_t ret = std::fwrite(ptr, len, 1, fp);
        if (ret != 1) {
            throw std::runtime_error(format("write error: %s", strerror(errno)));
        }
    }

    void write_u32(uint32_t val) const {
        write_raw(&val, sizeof(val));
    }

    bool has_direct_io() const {
        return fd != -1 && alignment > 1;
    }

    ~impl() {
        if (fd != -1) {
            close(fd);
        } else if (fp && owns_fp) {
            std::fclose(fp);
        }
    }
    int fd = -1;
    std::string fname;
#endif

    size_t read_alignment() const {
        return alignment;
    }

    size_t alignment = 1;

    FILE * fp{};
    size_t size{};
    bool owns_fp = true;
};

llama_file::llama_file(const char * fname, const char * mode, const bool use_direct_io) :
    pimpl(std::make_unique<impl>(fname, mode, use_direct_io)) {}

llama_file::llama_file(FILE * file) : pimpl(std::make_unique<impl>(file)) {}

llama_file::~llama_file() = default;

size_t llama_file::tell() const { return pimpl->tell(); }
size_t llama_file::size() const { return pimpl->size; }

size_t llama_file::read_alignment() const { return pimpl->read_alignment(); }
bool llama_file::has_direct_io() const { return pimpl->has_direct_io(); }

const char * llama_file::path() const { return pimpl->fname.c_str(); }

int llama_file::file_id() const {
#ifdef _WIN32
    return _fileno(pimpl->fp);
#else
    if (pimpl->fd != -1) {
        return pimpl->fd;
    }
#if defined(fileno)
    return fileno(pimpl->fp);
#else
    return ::fileno(pimpl->fp);
#endif
#endif
}

void llama_file::seek(size_t offset, int whence) const { pimpl->seek(offset, whence); }
void llama_file::read_raw(void * ptr, size_t len) { pimpl->read_raw(ptr, len); }
void llama_file::read_raw_unsafe(void * ptr, size_t len) { pimpl->read_raw_unsafe(ptr, len); }

uint32_t llama_file::read_u32() { return pimpl->read_u32(); }

void llama_file::write_raw(const void * ptr, size_t len) const { pimpl->write_raw(ptr, len); }
void llama_file::write_u32(uint32_t val) const { pimpl->write_u32(val); }

// llama_mmap

#if defined(_POSIX_MAPPED_FILES) || defined(_WIN32)
// merge `ranges` and return their complement within [0, limit)
static llama_mmap::ranges ranges_complement(llama_mmap::ranges ranges, size_t limit) {
    llama_mmap::ranges res;
    std::sort(ranges.begin(), ranges.end());

    size_t pos = 0;
    for (const auto & range : ranges) {
        const size_t beg = std::min(range.first,  limit);
        const size_t end = std::min(range.second, limit);
        if (beg > pos) {
            res.emplace_back(pos, beg);
        }
        pos = std::max(pos, end);
    }
    if (pos < limit) {
        res.emplace_back(pos, limit);
    }

    return res;
}
#endif

struct llama_mmap::impl {
#ifdef _POSIX_MAPPED_FILES
    std::vector<std::pair<size_t, size_t>> mapped_fragments;

    impl(struct llama_file * file, size_t prefetch, bool numa, const llama_mmap::ranges & lazy_ranges) {
        size = file->size();
        int fd = file->file_id();
        int flags = MAP_SHARED;
        if (numa) { prefetch = 0; }
#ifdef __linux__
        if (posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL)) {
            LLAMA_LOG_WARN("warning: posix_fadvise(.., POSIX_FADV_SEQUENTIAL) failed: %s\n",
                    strerror(errno));
        }
        // MAP_POPULATE would fault in the lazy ranges too
        if (prefetch && lazy_ranges.empty()) { flags |= MAP_POPULATE; }
#endif
        addr = mmap(NULL, file->size(), PROT_READ, flags, fd, 0);
        if (addr == MAP_FAILED) {
            throw std::runtime_error(format("mmap failed: %s", strerror(errno)));
        }

        // page-aligned madvise over [beg, end), clamped to the file
        auto advise = [&](size_t beg, size_t end, int advice, const char * name) {
            const size_t page_size = sysconf(_SC_PAGESIZE);
            beg = beg & ~(page_size - 1);
            end = std::min((end + page_size - 1) & ~(page_size - 1), file->size());
            if (beg >= end) {
                return;
            }
            if (posix_madvise((char *) addr + beg, end - beg, advice)) {
                LLAMA_LOG_WARN("warning: posix_madvise(.., %s) failed: %s\n", name, strerror(errno));
            }
        };

        if (prefetch > 0) {
            for (const auto & range : ranges_complement(lazy_ranges, std::min(file->size(), prefetch))) {
                advise(range.first, range.second, POSIX_MADV_WILLNEED, "POSIX_MADV_WILLNEED");
            }
        }
        for (const auto & range : lazy_ranges) {
            advise(range.first, range.second, POSIX_MADV_RANDOM, "POSIX_MADV_RANDOM");
        }
        if (numa) {
            if (posix_madvise(addr, file->size(), POSIX_MADV_RANDOM)) {
                LLAMA_LOG_WARN("warning: posix_madvise(.., POSIX_MADV_RANDOM) failed: %s\n",
                        strerror(errno));
            }
        }

        mapped_fragments.emplace_back(0, file->size());
    }

    static void align_range(size_t * first, size_t * last, size_t page_size) {
        size_t offset_in_page = *first & (page_size - 1);
        size_t offset_to_page = offset_in_page == 0 ? 0 : page_size - offset_in_page;
        *first += offset_to_page;

        *last = *last & ~(page_size - 1);

        if (*last <= *first) {
            *last = *first;
        }
    }

    void unmap_fragment(size_t first, size_t last) {
        int page_size = sysconf(_SC_PAGESIZE);
        align_range(&first, &last, page_size);
        size_t len = last - first;

        if (len == 0) {
            return;
        }

        GGML_ASSERT(first % page_size == 0);
        GGML_ASSERT(last % page_size == 0);
        GGML_ASSERT(last > first);

        void * next_page_start = (uint8_t *) addr + first;

        if (munmap(next_page_start, len)) {
            LLAMA_LOG_WARN("warning: munmap failed: %s\n", strerror(errno));
        }

        std::vector<std::pair<size_t, size_t>> new_mapped_fragments;
        for (const auto & frag : mapped_fragments) {
            if (frag.first < first && frag.second > last) {
                new_mapped_fragments.emplace_back(frag.first, first);
                new_mapped_fragments.emplace_back(last, frag.second);
            } else if (frag.first < first && frag.second > first) {
                new_mapped_fragments.emplace_back(frag.first, first);
            } else if (frag.first < last && frag.second > last) {
                new_mapped_fragments.emplace_back(last, frag.second);
            } else if (frag.first >= first && frag.second <= last) {
            } else {
                new_mapped_fragments.push_back(frag);
            }
        }
        mapped_fragments = std::move(new_mapped_fragments);
    }

    ~impl() {
        for (const auto & frag : mapped_fragments) {
            if (munmap((char *) addr + frag.first, frag.second - frag.first)) {
                LLAMA_LOG_WARN("warning: munmap failed: %s\n", strerror(errno));
            }
        }
    }
#elif defined(_WIN32)
    HANDLE hMapping = nullptr;

    impl(struct llama_file * file, size_t prefetch, bool numa, const llama_mmap::ranges & lazy_ranges) {
        GGML_UNUSED(numa);

        size = file->size();

        HANDLE hFile = (HANDLE) _get_osfhandle(file->file_id());

        hMapping = CreateFileMappingA(hFile, NULL, PAGE_READONLY, 0, 0, NULL);

        if (hMapping == NULL) {
            DWORD error = GetLastError();
            throw std::runtime_error(format("CreateFileMappingA failed: %s", llama_format_win_err(error).c_str()));
        }

        addr = MapViewOfFile(hMapping, FILE_MAP_READ, 0, 0, 0);
        DWORD error = GetLastError();

        if (addr == NULL) {
            CloseHandle(hMapping);
            throw std::runtime_error(format("MapViewOfFile failed: %s", llama_format_win_err(error).c_str()));
        }

        if (prefetch > 0) {
#if _WIN32_WINNT >= 0x602
            BOOL (WINAPI *pPrefetchVirtualMemory) (HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
            HMODULE hKernel32 = GetModuleHandleW(L"kernel32.dll");

            pPrefetchVirtualMemory = (decltype(pPrefetchVirtualMemory))(void *) GetProcAddress(hKernel32, "PrefetchVirtualMemory");

            if (pPrefetchVirtualMemory) {
                std::vector<WIN32_MEMORY_RANGE_ENTRY> entries;
                for (const auto & range : ranges_complement(lazy_ranges, std::min(size, prefetch))) {
                    WIN32_MEMORY_RANGE_ENTRY entry;
                    entry.VirtualAddress = (char *) addr + range.first;
                    entry.NumberOfBytes  = (SIZE_T) (range.second - range.first);
                    entries.push_back(entry);
                }
                if (!entries.empty() &&
                        !pPrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR) entries.size(), entries.data(), 0)) {
                    LLAMA_LOG_WARN("warning: PrefetchVirtualMemory failed: %s\n",
                            llama_format_win_err(GetLastError()).c_str());
                }
            }
#else
            LLAMA_LOG_DEBUG("skipping PrefetchVirtualMemory because _WIN32_WINNT < 0x602\n");
#endif
        }
    }

    void unmap_fragment(size_t first, size_t last) {
        GGML_UNUSED(first);
        GGML_UNUSED(last);
    }

    ~impl() {
        if (hMapping) {
            if (addr) {
                if (!UnmapViewOfFile(addr)) {
                    LLAMA_LOG_WARN("warning: UnmapViewOfFile failed: %s\n",
                            llama_format_win_err(GetLastError()).c_str());
                }
            }
            if (!CloseHandle(hMapping)) {
                LLAMA_LOG_WARN("warning: CloseHandle failed: %s\n",
                        llama_format_win_err(GetLastError()).c_str());
            }
        }
    }
#else
    impl(struct llama_file * file, size_t prefetch, bool numa, const llama_mmap::ranges & lazy_ranges) {
        GGML_UNUSED(file);
        GGML_UNUSED(prefetch);
        GGML_UNUSED(numa);
        GGML_UNUSED(lazy_ranges);

        throw std::runtime_error("mmap not supported");
    }

    void unmap_fragment(size_t first, size_t last) {
        GGML_UNUSED(first);
        GGML_UNUSED(last);

        throw std::runtime_error("mmap not supported");
    }
#endif

    void * addr;
    size_t size;
};

llama_mmap::llama_mmap(struct llama_file * file, size_t prefetch, bool numa,
        const ranges & lazy_ranges) : pimpl(std::make_unique<impl>(file, prefetch, numa, lazy_ranges)) {
    // RAM-policy accounting: every llama_mmap is a mapped model (or sidecar) file
    llama_mapped_bytes_add(pimpl->size);
}
llama_mmap::~llama_mmap() {
    if (pimpl) {
        llama_mapped_bytes_sub(pimpl->size);
    }
}

size_t llama_mmap::size() const { return pimpl->size; }
void * llama_mmap::addr() const { return pimpl->addr; }

void llama_mmap::unmap_fragment(size_t first, size_t last) { pimpl->unmap_fragment(first, last); }

void llama_mmap::prefetch(size_t first, size_t last) {
    if (last <= first || !addr()) {
        return;
    }
    llama_prefetch_queue_instance().send({ { (const char *) addr() + first, last - first } });
}

// page lifecycle of ranges whose bytes now live on the GPU: the host copy must not
// outlive the experts that decode still reads from the file (RS weights.rs cold/drop_cached)
void llama_mmap::cold(size_t first, size_t last) {
    if (last <= first || !addr() || llama_mapped_fits_ram()) {
        return;
    }
#if defined(_POSIX_MAPPED_FILES)
#if defined(__linux__)
    const int advice = getenv("STRATA_COLD_KEEP") ? MADV_COLD : MADV_DONTNEED;
#else
    const int advice = MADV_DONTNEED;
#endif
    llama_madvise_pages((const char *) addr() + first, last - first, advice);
#elif defined(_WIN32)
    // no per-range madvise on Windows: evict the process working set (file pages stay
    // in the system standby list, so re-faults are cheap) - closest available equivalent
    GGML_UNUSED(first);
    GGML_UNUSED(last);
    EmptyWorkingSet(GetCurrentProcess());
#else
    GGML_UNUSED(first);
    GGML_UNUSED(last);
#endif
}

void llama_mmap::drop_cached(size_t first, size_t last) {
    if (last <= first || !addr()) {
        return;
    }
    if (llama_mapped_fits_ram() || getenv("STRATA_NO_PAGEOUT")) {
        cold(first, last);
        return;
    }
#if defined(_POSIX_MAPPED_FILES)
#if defined(__linux__)
    llama_madvise_pages((const char *) addr() + first, last - first, MADV_PAGEOUT);
#else
    llama_madvise_pages((const char *) addr() + first, last - first, MADV_DONTNEED);
#endif
#elif defined(_WIN32)
    // DiscardVirtualMemory decommits the range's pages where the OS allows it; the
    // working-set trim then evicts what remains of the file-backed view.
    using discard_virtual_memory_t = BOOL (WINAPI *)(PVOID, SIZE_T);
    static const auto pDiscardVirtualMemory = (discard_virtual_memory_t) (void *)
            GetProcAddress(GetModuleHandleW(L"kernelbase.dll"), "DiscardVirtualMemory");
    static const SIZE_T page = [] {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        return (SIZE_T) si.dwPageSize;
    }();
    if (pDiscardVirtualMemory && page > 0) {
        const uintptr_t p = (uintptr_t) (const char *) addr() + first;
        const uintptr_t a = (p + page - 1) & ~(uintptr_t)(page - 1);
        const uintptr_t e = ((uintptr_t) (const char *) addr() + last) & ~(uintptr_t)(page - 1);
        if (e > a) {
            pDiscardVirtualMemory((PVOID) a, (SIZE_T) (e - a));
        }
    }
    EmptyWorkingSet(GetCurrentProcess());
#else
    GGML_UNUSED(first);
    GGML_UNUSED(last);
#endif
}

#if defined(_POSIX_MEMLOCK_RANGE) || defined(_WIN32)
const bool llama_mmap::SUPPORTED  = true;
#else
const bool llama_mmap::SUPPORTED  = false;
#endif

// llama_mlock

struct llama_mlock::impl {
#ifdef _POSIX_MEMLOCK_RANGE
    static size_t lock_granularity() {
        return (size_t) sysconf(_SC_PAGESIZE);
    }

    bool raw_lock(const void * addr, size_t size) const {
        if (!mlock(addr, size)) {
            return true;
        }

#ifdef __APPLE__
#define MLOCK_SUGGESTION \
        "Try increasing the sysctl values 'vm.user_wire_limit' and 'vm.global_user_wire_limit' and/or " \
        "decreasing 'vm.global_no_user_wire_amount'.  Also try increasing RLIMIT_MEMLOCK (ulimit -l).\n"
#else
#define MLOCK_SUGGESTION \
        "Try increasing RLIMIT_MEMLOCK ('ulimit -l' as root).\n"
#endif

        char* errmsg = std::strerror(errno);
        bool suggest = (errno == ENOMEM);
#if defined(TARGET_OS_VISION) || defined(TARGET_OS_TV) || defined(_AIX) || defined(__HAIKU__)
        // visionOS/tvOS/Haiku don't support RLIMIT_MEMLOCK
        // Skip resource limit checks on these platforms
        suggest = false;
#else
        struct rlimit lock_limit;
        if (suggest && getrlimit(RLIMIT_MEMLOCK, &lock_limit)) {
            suggest = false;
        }
        if (suggest && ((uint64_t)lock_limit.rlim_max > (uint64_t)lock_limit.rlim_cur + size)) {
            suggest = false;
        }
#endif

        LLAMA_LOG_WARN("warning: failed to mlock %zu-byte buffer (after previously locking %zu bytes): %s\n%s",
                size, this->size, errmsg, suggest ? MLOCK_SUGGESTION : "");
        return false;
    }

    static void raw_unlock(void * addr, size_t size) {
        if (munlock(addr, size)) {
            LLAMA_LOG_WARN("warning: failed to munlock buffer: %s\n", std::strerror(errno));
        }
    }
#elif defined(_WIN32)
    static size_t lock_granularity() {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        return (size_t) si.dwPageSize;
    }

    bool raw_lock(void * ptr, size_t len) const {
        for (int tries = 1; ; tries++) {
            if (VirtualLock(ptr, len)) {
                return true;
            }
            if (tries == 2) {
                LLAMA_LOG_WARN("warning: failed to VirtualLock %zu-byte buffer (after previously locking %zu bytes): %s\n",
                    len, size, llama_format_win_err(GetLastError()).c_str());
                return false;
            }

            SIZE_T min_ws_size, max_ws_size;
            if (!GetProcessWorkingSetSize(GetCurrentProcess(), &min_ws_size, &max_ws_size)) {
                LLAMA_LOG_WARN("warning: GetProcessWorkingSetSize failed: %s\n",
                        llama_format_win_err(GetLastError()).c_str());
                return false;
            }
            size_t increment = len + 1048576;
            min_ws_size += increment;
            max_ws_size += increment;
            if (!SetProcessWorkingSetSize(GetCurrentProcess(), min_ws_size, max_ws_size)) {
                LLAMA_LOG_WARN("warning: SetProcessWorkingSetSize failed: %s\n",
                        llama_format_win_err(GetLastError()).c_str());
                return false;
            }
        }
    }

    static void raw_unlock(void * ptr, size_t len) {
        if (!VirtualUnlock(ptr, len)) {
            LLAMA_LOG_WARN("warning: failed to VirtualUnlock buffer: %s\n",
                    llama_format_win_err(GetLastError()).c_str());
        }
    }
#else
    static size_t lock_granularity() {
        return (size_t) 65536;
    }

    bool raw_lock(const void * addr, size_t len) const {
        LLAMA_LOG_WARN("warning: mlock not supported on this system\n");
        return false;
    }

    static void raw_unlock(const void * addr, size_t len) {}
#endif

    impl() : addr(NULL), size(0), failed_already(false) {}

    void init(void * ptr) {
        GGML_ASSERT(addr == NULL && size == 0);
        addr = ptr;
    }

    void grow_to(size_t target_size) {
        GGML_ASSERT(addr);
        if (failed_already) {
            return;
        }
        size_t granularity = lock_granularity();
        target_size = (target_size + granularity - 1) & ~(granularity - 1);
        if (target_size > size) {
            if (raw_lock((uint8_t *) addr + size, target_size - size)) {
                size = target_size;
            } else {
                failed_already = true;
            }
        }
    }

    void * addr;
    size_t size;

    bool failed_already;
};

llama_mlock::llama_mlock() : pimpl(std::make_unique<impl>()) {}
llama_mlock::~llama_mlock() = default;

void llama_mlock::init(void * ptr) { pimpl->init(ptr); }
void llama_mlock::grow_to(size_t target_size) { pimpl->grow_to(target_size); }

#if defined(_POSIX_MEMLOCK_RANGE) || defined(_WIN32)
const bool llama_mlock::SUPPORTED = true;
#else
const bool llama_mlock::SUPPORTED = false;
#endif

void llama_prefetch(llama_memory_ranges mr) {
#if defined(__linux__) || defined(__APPLE__) || (defined(_WIN32) && _WIN32_WINNT >= 0x602)
    if (mr.empty()) {
        return;
    }

#if defined(_WIN32)
    using prefetch_virtual_memory_t = BOOL (WINAPI *)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
    static const auto pPrefetchVirtualMemory = (prefetch_virtual_memory_t) (void *) GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "PrefetchVirtualMemory");
    if (!pPrefetchVirtualMemory) {
        return;
    }

    static const long page_size = [] {
        SYSTEM_INFO info;
        GetSystemInfo(&info);
        return (long) info.dwPageSize;
    }();
#else
    static const long page_size = sysconf(_SC_PAGESIZE);
#endif
    if (page_size <= 0) {
        return;
    }

    const size_t page = (size_t) page_size;
    std::sort(mr.begin(), mr.end(), [](const llama_memory_range & a, const llama_memory_range & b) {
        return (uintptr_t) a.addr < (uintptr_t) b.addr;
    });

    uintptr_t begin = 0, end = 0;
    size_t n_ranges = 0;
    for (const auto & range : mr) {
        if (!range.addr || range.size == 0) {
            continue;
        }
        const uintptr_t pointer = (uintptr_t) range.addr;
        const uintptr_t first = pointer / page * page;
        const uintptr_t last = (pointer + range.size + page - 1) / page * page;
        if (end && first > end) {
            mr[n_ranges++] = { (const void *) begin, end - begin };
            end = 0;
        }
        if (!end) {
            begin = first;
        }
        end = std::max(end, last);
    }
    if (end) {
        mr[n_ranges++] = { (const void *) begin, end - begin };
    }
    mr.resize(n_ranges);
#if defined(_WIN32)
    // prefetch the merged ranges in one call, so the reads can be issued concurrently
    std::vector<WIN32_MEMORY_RANGE_ENTRY> entries;
    entries.reserve(mr.size());
    for (const auto & range : mr) {
        entries.push_back({ const_cast<PVOID>(range.addr), (SIZE_T) range.size });
    }
    if (!entries.empty() && !pPrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR) entries.size(), entries.data(), 0)) {
        LLAMA_LOG_WARN("llama_prefetch: PrefetchVirtualMemory failed: %s\n",
                llama_format_win_err(GetLastError()).c_str());
    }
#else
    for (const auto & range : mr) {
        // TODO: in a follow-up, use posix_madvise(.., POSIX_MADV_WILLNEED) to match the rest of this file
        if (madvise(const_cast<void *>(range.addr), range.size, MADV_WILLNEED) != 0) {
            LLAMA_LOG_WARN("llama_prefetch: madvise(MADV_WILLNEED) failed: %s\n", strerror(errno));
            return;
        }
    }
#endif
#else
    GGML_UNUSED(mr);
#endif
}

// large-page / random / dontdump advice for a read-only sidecar mapping
// (RS weights.rs advise_sidecar_mapping: HUGEPAGE 14, RANDOM 1, DONTDUMP 16)
void llama_advise_sidecar_mapping(const void * addr, size_t size) {
#if defined(__linux__) && defined(_POSIX_MAPPED_FILES)
    static const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    if (page == 0 || size == 0 || !addr) {
        return;
    }
    const uintptr_t p = (uintptr_t) addr;
    const uintptr_t a = (p + page - 1) & ~(uintptr_t)(page - 1);
    const uintptr_t e = (p + size) & ~(uintptr_t)(page - 1);
    if (e <= a) {
        return;
    }
    madvise((void *) a, e - a, MADV_HUGEPAGE);
    madvise((void *) a, e - a, MADV_RANDOM);
    madvise((void *) a, e - a, MADV_DONTDUMP);
#else
    GGML_UNUSED(addr);
    GGML_UNUSED(size);
#endif
}

// coalesced span row reader: positioned reads over a llama_file that merge the
// page-aligned windows of the requested rows and issue one read per span
// (RS weights.rs DirectRows::read_many / read_rows)

struct llama_span_reader::impl {
    llama_file * file;
    std::vector<uint8_t> scratch;
    impl(struct llama_file * file) : file(file) {}
};

llama_span_reader::llama_span_reader(struct llama_file * file) : pimpl(std::make_unique<impl>(file)) {}
llama_span_reader::~llama_span_reader() = default;

// positioned read that does not disturb the file's logical cursor
static void llama_read_at(struct llama_file * file, uint64_t offset, void * dst, size_t len) {
    uint8_t * const out = (uint8_t *) dst;
#if defined(_WIN32)
    HANDLE h = (HANDLE) _get_osfhandle(file->file_id());
    size_t done = 0;
    while (done < len) {
        OVERLAPPED ov{};
        const uint64_t cur = offset + done;
        ov.Offset     = (DWORD) cur;
        ov.OffsetHigh = (DWORD) (cur >> 32);
        DWORD got = 0;
        if (!ReadFile(h, out + done, (DWORD) (len - done), &got, &ov)) {
            const DWORD err = GetLastError();
            if (err == ERROR_HANDLE_EOF || err == ERROR_BROKEN_PIPE || err == ERROR_NO_DATA) {
                break;
            }
            throw std::runtime_error(format("span read at %" PRIu64 " failed: %s",
                    cur, llama_format_win_err(err).c_str()));
        }
        if (got == 0) {
            break;
        }
        done += got;
    }
    if (done < len) {
        throw std::runtime_error(format("span read at %" PRIu64 " hit EOF after %zu of %zu bytes",
                offset, done, len));
    }
#elif defined(_POSIX_VERSION)
    const int fd = file->file_id();
    size_t done = 0;
    while (done < len) {
        ssize_t n;
        do {
            n = pread(fd, out + done, len - done, (off_t) (offset + done));
        } while (n < 0 && errno == EINTR);
        if (n <= 0) {
            break;
        }
        done += (size_t) n;
    }
    if (done < len) {
        throw std::runtime_error(format("span read at %" PRIu64 " hit EOF after %zu of %zu bytes",
                offset, done, len));
    }
#else
    GGML_UNUSED(file);
    GGML_UNUSED(offset);
    GGML_UNUSED(dst);
    GGML_UNUSED(len);
    throw std::runtime_error("span reads are not supported on this platform");
#endif
}

void llama_span_reader::read(uint64_t offset, void * dst, size_t len) {
    llama_read_at(pimpl->file, offset, dst, len);
}

void llama_span_reader::read_rows(uint64_t table_offset, size_t row_size, const size_t * rows, size_t n_rows, void * dst) {
    if (n_rows == 0) {
        return;
    }
    if (row_size == 0) {
        throw std::runtime_error("llama_span_reader: row size is zero");
    }
    constexpr uint64_t PAGE = 4096;

    struct plan {
        size_t   idx;
        uint64_t a;            // page-aligned window start
        uint64_t end;          // page-aligned window end
        uint64_t required_end; // exact end of the row bytes
        size_t   start_in;     // row offset inside the window
    };
    std::vector<plan> plans;
    plans.reserve(n_rows);
    for (size_t i = 0; i < n_rows; ++i) {
        const uint64_t r = (uint64_t) rows[i];
        if (r > (std::numeric_limits<uint64_t>::max() - table_offset) / row_size) {
            throw std::runtime_error("llama_span_reader: row offset overflow");
        }
        const uint64_t off = table_offset + r * row_size;
        const uint64_t end = off + row_size;
        if (end < off) {
            throw std::runtime_error("llama_span_reader: row end overflow");
        }
        plans.push_back(plan {
            i,
            off & ~(PAGE - 1),
            (end + PAGE - 1) & ~(PAGE - 1),
            end,
            (size_t) (off & (PAGE - 1)),
        });
    }
    std::sort(plans.begin(), plans.end(), [](const plan & x, const plan & y) {
        if (x.a != y.a) return x.a < y.a;
        if (x.end != y.end) return x.end < y.end;
        return x.idx < y.idx;
    });

    struct span {
        uint64_t a;
        uint64_t end;
        uint64_t required_end;
        size_t   start;
        size_t   count;
        size_t   scratch_off;
    };
    std::vector<span> spans;
    size_t total = 0;
    for (size_t i = 0; i < plans.size(); ) {
        span s{ plans[i].a, plans[i].end, plans[i].required_end, i, 1, total };
        uint64_t end = s.end;
        uint64_t req = s.required_end;
        ++i;
        while (i < plans.size() && plans[i].a <= end) {
            end = std::max(end, plans[i].end);
            req = std::max(req, plans[i].required_end);
            ++i;
            ++s.count;
        }
        total += (size_t) (end - s.a);
        spans.push_back(s);
    }

    // one page-aligned scratch for all spans; each span reads only the bytes its rows need
    pimpl->scratch.resize(total + 4096);
    const uintptr_t mis = (uintptr_t) pimpl->scratch.data() & (uintptr_t) (4096 - 1);
    const size_t align_off = mis == 0 ? 0 : 4096 - (size_t) mis;
    for (const auto & s : spans) {
        const size_t span_len = (size_t) (s.end - s.a);
        const size_t required = (size_t) (s.required_end - s.a);
        if (align_off + s.scratch_off + span_len > pimpl->scratch.size()) {
            throw std::runtime_error("llama_span_reader: scratch size overflow");
        }
        uint8_t * const base = pimpl->scratch.data() + align_off + s.scratch_off;
        llama_read_at(pimpl->file, s.a, base, required);
        for (size_t j = s.start; j < s.start + s.count; ++j) {
            const plan & p = plans[j];
            uint8_t * const row_dst = (uint8_t *) dst + p.idx * row_size;
            memcpy(row_dst, base + (size_t) (p.a - s.a) + p.start_in, row_size);
        }
    }
}

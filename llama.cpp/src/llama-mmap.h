#pragma once

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>
#include <cstdio>

// staging buffer size for direct I/O reads, 64MB works well for NVMe drives
#define LLAMA_DIRECT_IO_BUFFER_SIZE (64 * 1024 * 1024)

struct llama_file;
struct llama_mmap;
struct llama_mlock;

using llama_files  = std::vector<std::unique_ptr<llama_file>>;
using llama_mmaps  = std::vector<std::unique_ptr<llama_mmap>>;
using llama_mlocks = std::vector<std::unique_ptr<llama_mlock>>;

struct llama_file {
    llama_file(const char * fname, const char * mode, bool use_direct_io = false);
    llama_file(FILE * file);
    ~llama_file();

    size_t tell() const;
    size_t size() const;

    int file_id() const; // fileno overload

    void seek(size_t offset, int whence) const;

    void read_raw(void * ptr, size_t len);
    void read_raw_unsafe(void * ptr, size_t len);
    void read_aligned_chunk(void * dest, size_t size);
    uint32_t read_u32();

    void write_raw(const void * ptr, size_t len) const;
    void write_u32(uint32_t val) const;

    size_t read_alignment() const;
    const char * path() const;
    bool has_direct_io() const;
private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_mmap {
    // list of [first, last) byte ranges within a file
    using ranges = std::vector<std::pair<size_t, size_t>>;

    llama_mmap(const llama_mmap &) = delete;
    llama_mmap(struct llama_file * file, size_t prefetch = (size_t) -1, bool numa = false,
               const ranges & lazy_ranges = {});
    ~llama_mmap();

    size_t size() const;
    void * addr() const;

    void unmap_fragment(size_t first, size_t last);

    // queue reads of [first, last) into the page cache without waiting
    void prefetch(size_t first, size_t last);

    // page lifecycle of ranges that have been copied elsewhere (GPU upload)
    void cold(size_t first, size_t last);
    void drop_cached(size_t first, size_t last);

    static const bool SUPPORTED;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_mlock {
    llama_mlock();
    ~llama_mlock();

    void init(void * ptr);
    void grow_to(size_t target_size);

    static const bool SUPPORTED;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_memory_range {
    const void * addr;
    size_t size;
};

using llama_memory_ranges = std::vector<llama_memory_range>;

// Prefetch the host pages covering these memory ranges.
void llama_prefetch(llama_memory_ranges mr);

// Host memory and model-file residency policy (ported from RustingStrata memory.rs / weights.rs).

// Physical RAM in bytes, 0 when unknown.
uint64_t llama_host_ram_total();
// Available physical RAM in bytes, 0 when unknown.
uint64_t llama_host_ram_available();

// Bytes of model files currently mapped by the process.
void llama_mapped_bytes_add(size_t n);
void llama_mapped_bytes_sub(size_t n);
uint64_t llama_mapped_bytes();

// Whether the mapped model files fit in RAM with 4 GiB headroom (STRATA_PRELOAD overrides).
bool llama_mapped_fits_ram();

// Bounded-memory mode: the mapped footprint exceeds twice the available RAM, so
// fault/read concurrency must be paced instead of saturating the disk.
bool llama_bounded_mode(uint64_t mapped_bytes);
// Token-thread cap in bounded mode: 4 above 4x available RAM, 6 above 2x, else SIZE_MAX.
size_t llama_bounded_thread_cap(uint64_t mapped_bytes);

// Cap the process working set from STRATA_WS_CAP_MB, never below floor_bytes.
bool llama_apply_working_set_cap_from_env(uint64_t floor_bytes = 0);
// 4 s working-set governor (Windows; no-op elsewhere). Target is the arena
// floor plus extra_bytes plus 6 GiB of file-page room; STRATA_WS_CAP_MB only tightens it.
bool llama_spawn_ws_governor(uint64_t extra_bytes);
// Trim the process working set once (Windows).
void llama_trim_working_set();

// True when path is on a network file system (cifs/smb/nfs/9p/ceph/gluster/fuse).
bool llama_path_is_network_fs(const char * path);

// Warn once when a model that does not fit RAM is on a compressed btrfs mount.
void llama_warn_compressed_fs(const char * path, uint64_t mapped_bytes);

enum llama_table_read_mode {
    LLAMA_TABLE_READ_AUTO,
    LLAMA_TABLE_READ_PREAD,
    LLAMA_TABLE_READ_DIRECT,
    LLAMA_TABLE_READ_MMAP,
};

struct llama_table_read_config {
    int  direct_rows = -1; // -1: unset, 0: off, 1: on (STRATA_DIRECT_ROWS)
    bool preload_ple = false; // STRATA_PRELOAD_PLE opt-in
};

struct llama_table_read_policy {
    llama_table_read_mode requested = LLAMA_TABLE_READ_AUTO;
    llama_table_read_mode mode      = LLAMA_TABLE_READ_PREAD;
    int  direct_rows     = -1;
    bool preload_ple     = false;
    bool page_cache_prewarm = true;
};

llama_table_read_config llama_table_read_config_from_env();
llama_table_read_policy llama_table_read_policy_resolve(
        llama_table_read_mode requested, const llama_table_read_config & config,
        bool fits_ram, bool is_zfs, bool direct_supported);
llama_table_read_policy llama_table_read_policy_for(const char * path, llama_table_read_mode requested);

// Coalesced span row reader: positioned reads over a llama_file, merging
// adjacent ranges into page-sized spans.
struct llama_span_reader {
    explicit llama_span_reader(struct llama_file * file);
    ~llama_span_reader();

    // read [offset, offset + len) into dst
    void read(uint64_t offset, void * dst, size_t len);
    // read rows of row_size bytes at the given row indices
    void read_rows(uint64_t table_offset, size_t row_size, const size_t * rows, size_t n_rows, void * dst);

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

// Deferred background page-cache preload over mapped model files: register the
// ranges at mapping time, start after GPU upload, cancel non-blockingly.
void llama_preload_register_range(const void * addr, size_t size, size_t first, size_t last);
void llama_preload_start();
void llama_preload_cancel();
bool llama_preload_in_progress();

// Large-page/random/dontdump advice for a read-only sidecar mapping.
void llama_advise_sidecar_mapping(const void * addr, size_t size);

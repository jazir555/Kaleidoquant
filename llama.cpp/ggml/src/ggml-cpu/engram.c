// Kaleidoscope engram runtime (see engram.h).
// Sidecar format: KAL7 header "<4sBB16sII", layout patch, then entries
// {u16 name_len, u32 orig_type, name, {u32 len, u32 crc, blob} x2} with
// KQ48 blob first, KAL4 second.  Blob header: "<4sQHI" (magic, seg_len,
// block, payload_crc).  Tile decode reuses kaleido_accel.c decoders.

#include "engram.h"

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <windows.h>
typedef CRITICAL_SECTION engram_mutex_t;
#define ENGRAM_MUTEX_INIT(cs) InitializeCriticalSection(cs)
#define ENGRAM_LOCK(cs) EnterCriticalSection(cs)
#define ENGRAM_UNLOCK(cs) LeaveCriticalSection(cs)
#else
#include <pthread.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
typedef pthread_mutex_t engram_mutex_t;
// Recursive: acquire paths may re-enter the lock (has_virtual_tensor -> acquire_row).
static inline void engram_mutex_init_recursive(pthread_mutex_t * m) {
    pthread_mutexattr_t a;
    pthread_mutexattr_init(&a);
    pthread_mutexattr_settype(&a, PTHREAD_MUTEX_RECURSIVE);
    pthread_mutex_init(m, &a);
    pthread_mutexattr_destroy(&a);
}
#define ENGRAM_MUTEX_INIT(m) engram_mutex_init_recursive(m)
#define ENGRAM_LOCK(m) pthread_mutex_lock(m)
#define ENGRAM_UNLOCK(m) pthread_mutex_unlock(m)
#endif

// ---- prefetch worker thread / condvar abstraction ----
#if defined(_WIN32)
static CONDITION_VARIABLE g_pf_cv;
#define PF_CV_INIT()        InitializeConditionVariable(&g_pf_cv)
#define PF_WAIT()           ConditionVariableWait(&g_pf_cv, &g_pf_lock, INFINITE)
#define PF_SIGNAL()         WakeConditionVariable(&g_pf_cv)
#define PF_THREAD_RET       DWORD WINAPI
#define PF_THREAD_BODY(fn)  static DWORD WINAPI fn(void * arg)
#else
#include <pthread.h>
static pthread_cond_t g_pf_cv = PTHREAD_COND_INITIALIZER;
#define PF_CV_INIT()        do { } while (0)
#define PF_WAIT()           pthread_cond_wait(&g_pf_cv, &g_pf_lock)
#define PF_SIGNAL()         pthread_cond_signal(&g_pf_cv)
#define PF_THREAD_RET       void *
#define PF_THREAD_BODY(fn)  static void * fn(void * arg)
#endif

// kaleido_accel.c exports (bitstream state + segment decoders)
void * bw_new(void); void bw_free(void *);
void * br_new(void); void br_free(void *);
void br_set_buf(void *, const uint8_t *, size_t);
size_t br_pos(void *);
int decode_kq48_chunk(void * br, const uint16_t * predbits, const double * d4per32,
                      const int32_t * q4, uint16_t * d8bits_out, int32_t * q8_out,
                      int64_t n, int64_t B);
int decode_kal4_chunk(void * br, const uint16_t * d8bits, const int32_t * q8,
                      uint16_t * u16_out, int64_t n, int64_t B);
int br_error(void * p);
int br_at_end(void * p);

// ---------- small helpers ----------

static uint32_t crc_tab8[8][256];
static int crc_tab_ready = 0;
// Slicing-by-8 CRC32: ~4-8x the byte-at-a-time loop on large payloads.
static uint32_t engram_crc32(const uint8_t * buf, size_t len, uint32_t crc) {
    if (!crc_tab_ready) {
        for (uint32_t n = 0; n < 256; n++) {
            uint32_t c = n;
            for (int k = 0; k < 8; k++) c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            crc_tab8[0][n] = c;
        }
        for (uint32_t n = 0; n < 256; n++)
            for (int k = 1; k < 8; k++)
                crc_tab8[k][n] = (crc_tab8[k - 1][n] >> 8) ^ crc_tab8[0][crc_tab8[k - 1][n] & 0xFF];
        crc_tab_ready = 1;
    }
    crc ^= 0xFFFFFFFFu;
    while (len >= 8) {
        uint32_t v = crc ^ *(const uint32_t *) buf;
        crc = crc_tab8[7][v & 0xFF]        ^ crc_tab8[6][(v >> 8) & 0xFF]  ^
              crc_tab8[5][(v >> 16) & 0xFF] ^ crc_tab8[4][(v >> 24) & 0xFF] ^
              crc_tab8[3][buf[4]] ^ crc_tab8[2][buf[5]] ^ crc_tab8[1][buf[6]] ^ crc_tab8[0][buf[7]];
        buf += 8; len -= 8;
    }
    for (size_t i = 0; i < len; i++) crc = crc_tab8[0][(crc ^ buf[i]) & 0xFF] ^ (crc >> 8);
    return crc ^ 0xFFFFFFFFu;
}
static int g_skip_crc = 0; // KALEIDOSCOPE_ENGRAM_SKIP_CRC=1

static double half_to_double_(uint16_t h) {
    int sign = (h >> 15) & 1;
    int exp  = (h >> 10) & 31;
    int frac = h & 1023;
    if (exp == 0) {
        if (frac == 0) return sign ? -0.0 : 0.0;
        double v = ldexp((double) frac, -24);
        return sign ? -v : v;
    }
    if (exp == 31) return frac ? NAN : (sign ? -INFINITY : INFINITY);
    double v = ldexp((double) (1024 + frac), exp - 25);
    return sign ? -v : v;
}

static uint16_t double_to_half_(double x) {
    if (!(x > 0.0)) return 0;
    if (!isfinite(x)) return 0x7c00u;
    int e;
    double m = frexp(x, &e);
    int exp_field = e - 1;
    if (exp_field >= -14) {
        long frac = lrint((2.0 * m - 1.0) * 1024.0);
        if (frac == 1024) { frac = 0; exp_field++; }
        if (exp_field > 15) return 0x7c00u;
        return (uint16_t) (((exp_field + 15) << 10) | (int) frac);
    }
    long frac = lrint(x * 16777216.0);
    if (frac >= 1024) return 0x0400u;
    return (uint16_t) (frac > 0 ? frac : 0);
}

// ---------- registry / index ----------

typedef struct {
    char    * base_name;    // tensor name without "#idx" suffix
    int64_t   seg_start;    // element offset of this tile in the tensor
    int64_t   seg_len;
    uint64_t  off48, len48, off4, len4;
    uint32_t  crc48_payload, crc4_payload;
} EngramSeg;

typedef struct {
    char     * name;
    EngramSeg * segs;
    int        nseg;
    int64_t    total;       // total elements (sum of seg lens)
    const void * reg_base;  // Q4 tensor data pointer (registered at load)
    int64_t    reg_ne0;
    size_t     reg_row_bytes;
    size_t     reg_span;    // total Q4 bytes of the tensor
    int        is_expert;   // MoE expert tensor ("_exps"): sparse, evict first
    // Virtual mode: exact BF16 rows live in an existing BF16 file; the
    // "emitted" GGUF is a small header-only manifest resolving here.
    const uint16_t * src_base; // BF16 tensor data in the source file, or NULL
    int64_t    src_elems;      // element count of the source tensor
    // KLSB mode: structural-bounce sidecar regions (pointers into the mapping)
    // v2/v4/v6: per-block records + raw index stream (idx_width bytes each).
    const uint8_t  * klsb_rec;
    const uint8_t  * klsb_idx;
    uint64_t klsb_rec_bytes;
    int64_t klsb_nelems;
    uint8_t klsb_idx_width;  // 4 or 8
    uint8_t klsb_version;    // KLSB_VER_*
    uint8_t klsb_flags;      // KLSB_FLAG_*
    // Dense pinning: RAM copies of rec/idx/Q4-span for tensors touched every
    // token (non-expert, small footprint). NULL until lazily pinned.
    uint8_t  * ram_rec;
    uint64_t * ram_idx;
    uint8_t  * ram_q4;
    int64_t klsb_slab_elems; // elems per expert slab (0 if not expert tensor)
    int     klsb_nexp;
} EngramTensor;

typedef struct {
    int       used;
    int       tensor_idx;
    int       seg_idx;
    uint16_t * data;        // seg_len BF16 values
    int64_t   elems;
    volatile int pins;
    volatile int gen;
    uint64_t  stamp;
} TileSlot;

static EngramTensor * g_tensors = NULL;
static int            g_ntensors = 0;
static TileSlot *     g_cache = NULL;
static int            g_nslots = 0;
static uint64_t       g_tick = 0;
static int *          g_slot_hash = NULL;   // open-addressing: (tensor_idx,seg_idx) -> slot idx+1
#define ENGRAM_HASH_SIZE 8192
static int            g_regs_sorted = 0;
static int            g_regs_dirty = 1;
static FILE *         g_kal = NULL;
static const char *   g_kal_path = NULL;
static int            g_active = 0;
static int            g_virtual = 0; // BF16-file-backed virtual mode (no decode)
static int engram_find_tensor_locked(const uint8_t * p);
static void         * g_virtual_base = NULL;
static size_t         g_virtual_size = 0;
static int            g_klsb = 0;    // structural-bounce (.klsb) mode
static int            g_pin_dense = -1; // lazy RAM pinning of dense tensors (env KLSB_PIN_DENSE, default on)
static uint64_t       g_pin_budget = 12ull << 30; // env KLSB_PIN_BUDGET_MB
static uint64_t       g_pin_bytes = 0;
static FILE *         g_trace = NULL; // KLSB_TRACE: expert touch sequence (u16 tidx, u16 expert) runs
typedef struct {
    uint8_t * rec;
    uint64_t * idx;
    uint8_t * q4;
    size_t bytes;
    uint64_t rec_len; // record bytes held by this segment (view rec_bytes)
    int pins;        // atomic pin count
    int state;       // atomic: 0 empty, 1 filling, 2 ready, 3 dying
    int clock_used;  // atomic CLOCK second-chance flag
} SegSlot;
static SegSlot *      g_segs = NULL;
static uint64_t       g_seg_bytes = 0; // guarded by g_lock
static int            g_seg_clock = 0; // guarded by g_lock
static uint64_t       g_seg_budget = 0; // shared total (env KLSB_SEG_CACHE_MB); 0 = disabled (default, proven slower than mmap path)
static long           g_fills_active = 0; // atomic: concurrent segment fills (cap 4)
static void         * g_klsb_base = NULL;
static size_t         g_klsb_size = 0;
static engram_mutex_t g_lock;
static int            g_lock_ready = 0;

// ---- prefetch scheduler state (Phase 1: compute follows data) ----
// Global segment ids give every (tensor,seg) a dense index for queue
// dedup and profiling counters: gid = g_seg_gid_base[tensor] + seg.
static int       * g_seg_gid_base = NULL;  // per tensor
static int         g_total_segs = 0;
static uint8_t   * g_seg_state = NULL;     // 0 idle, 1 queued, 2 decoding, 3 done-resident
static uint32_t  * g_seg_hits = NULL;      // profiling counters (Phase 4)
#define PF_QUEUE_SIZE 16384
static int       * g_pf_queue = NULL;      // ring of global seg ids
static int         g_pf_head = 0, g_pf_tail = 0, g_pf_count = 0;
static engram_mutex_t g_pf_lock;
static int         g_pf_workers = 0;
static int         g_lookahead = 4;        // KALEIDOSCOPE_ENGRAM_LOOKAHEAD
static int         g_tier_q8_only = 0;     // KALEIDOSCOPE_ENGRAM_TIER=q8 (Phase 5 draft tier)
static const char * g_profile_path = NULL; // KALEIDOSCOPE_ENGRAM_PROFILE (Phase 4)
static int         g_debug = 0;            // KALEIDOSCOPE_ENGRAM_DEBUG=1
static uint64_t    g_acquire_count = 0;
static uint64_t    g_hint_hits = 0;
static uint64_t    g_decode_count = 0;
void engram_start_workers(int nw);
void engram_profile_dump(void);
static void engram_enqueue_locked(int tensor_idx, int seg_idx); // g_lock must be held

static void lock_once(void) {
    if (!g_lock_ready) { ENGRAM_MUTEX_INIT(&g_lock); g_lock_ready = 1; }
}

static int read_exact(FILE * f, void * buf, size_t n) {
    return fread(buf, 1, n, f) == n ? 0 : -1;
}

static EngramTensor * find_tensor(const char * name) {
    for (int i = 0; i < g_ntensors; i++) {
        if (strcmp(g_tensors[i].name, name) == 0) return &g_tensors[i];
    }
    return NULL;
}

static int cmp_reg_base(const void * a, const void * b) {
    const void * pa = ((const EngramTensor *) a)->reg_base;
    const void * pb = ((const EngramTensor *) b)->reg_base;
    if (pa < pb) return -1;
    if (pa > pb) return 1;
    return 0;
}

int ggml_engram_init(const char * kal_path) {
    lock_once();
    if (g_active) return 0;
    FILE * f = fopen(kal_path, "rb");
    if (!f) return -1;
    uint8_t hdr[30];
    if (read_exact(f, hdr, 30) != 0) { fclose(f); return -1; }
    if (memcmp(hdr, "KAL7", 4) != 0 || hdr[4] != 1) { fclose(f); return -1; }
    uint32_t plen, count;
    memcpy(&plen, hdr + 22, 4);
    memcpy(&count, hdr + 26, 4);
    if (fseek(f, (long) plen, SEEK_CUR) != 0) { fclose(f); return -1; }

    EngramTensor * tens = NULL;
    int ntens = 0, tens_cap = 0;
    for (uint32_t e = 0; e < count; e++) {
        uint16_t nlen; uint32_t otype;
        if (read_exact(f, &nlen, 2) || read_exact(f, &otype, 4)) goto fail;
        char * nm = (char *) malloc(nlen + 1);
        if (!nm || read_exact(f, nm, nlen)) { free(nm); goto fail; }
        nm[nlen] = 0;
        // base name: strip trailing "#<digits>"
        char * base = nm;
        char * hash = strrchr(nm, '#');
        if (hash && hash[1]) {
            int digits = 1;
            for (char * p = hash + 1; *p; p++) if (*p < '0' || *p > '9') digits = 0;
            if (digits) *hash = 0;
        }
        uint64_t offs[2], lens[2];
        uint32_t pcrc[2];
        int64_t seg_len = 0;
        for (int k = 0; k < 2; k++) {
            uint32_t blen, bcrc;
            if (read_exact(f, &blen, 4) || read_exact(f, &bcrc, 4)) { free(nm); goto fail; }
            offs[k] = (uint64_t) ftell(f);
            lens[k] = blen;
            uint8_t bh[18];
            if (read_exact(f, bh, 18)) { free(nm); goto fail; }
            if (k == 0) memcpy(&seg_len, bh + 4, 8);
            memcpy(&pcrc[k], bh + 14, 4);
            if (fseek(f, (long) (offs[k] + blen), SEEK_SET) != 0) { free(nm); goto fail; }
        }
        EngramTensor * t = find_tensor(base);
        // find_tensor searches g_tensors (not yet published); search local list manually
        t = NULL;
        for (int i = 0; i < ntens; i++) if (strcmp(tens[i].name, base) == 0) { t = &tens[i]; break; }
        if (!t) {
            if (ntens >= tens_cap) {
                tens_cap = tens_cap ? tens_cap * 2 : 1024;
                tens = (EngramTensor *) realloc(tens, tens_cap * sizeof(EngramTensor));
                if (!tens) { free(nm); goto fail; }
            }
            t = &tens[ntens++];
            memset(t, 0, sizeof(*t));
            t->name = strdup(base);
            t->is_expert = strstr(base, "_exps") != NULL;
        }
        t->segs = (EngramSeg *) realloc(t->segs, (t->nseg + 1) * sizeof(EngramSeg));
        EngramSeg * sg = &t->segs[t->nseg++];
        memset(sg, 0, sizeof(*sg));
        sg->base_name = strdup(base);
        sg->seg_start = t->total;
        sg->seg_len = seg_len;
        sg->off48 = offs[0]; sg->len48 = lens[0];
        sg->off4 = offs[1]; sg->len4 = lens[1];
        sg->crc48_payload = pcrc[0];
        sg->crc4_payload = pcrc[1];
        t->total += seg_len;
        free(nm);
    }
    g_tensors = tens;
    g_ntensors = ntens;
    g_kal = f;
    g_kal_path = strdup(kal_path);

    // tile cache sizing: KALEIDOSCOPE_ENGRAM_CACHE_MB (default 16384 MiB);
    // slots hold ~8 MiB tiles (4M BF16 elems), allocated lazily.
    size_t cache_mb = 16384;
    const char * env = getenv("KALEIDOSCOPE_ENGRAM_CACHE_MB");
    if (env) cache_mb = (size_t) strtoul(env, NULL, 10);
    g_nslots = (int) (cache_mb / 8);
    if (g_nslots < 256) g_nslots = 256;
    if (g_nslots > 8192) g_nslots = 8192;
    if ((env = getenv("KALEIDOSCOPE_ENGRAM_DEBUG")) && env[0] == '1') g_debug = 1;
    g_cache = (TileSlot *) calloc(g_nslots, sizeof(TileSlot));
    g_slot_hash = (int *) calloc(ENGRAM_HASH_SIZE, sizeof(int));
    if (!g_cache) { g_active = 0; return -1; }
    (void) cache_mb; // slots allocated lazily at tile size; cap enforced by count*avg
    g_active = 1;

    // ---- scheduler/profiling setup (Phases 1, 4, 5) ----
    {
        const char * e;
        if ((e = getenv("KALEIDOSCOPE_ENGRAM_SKIP_CRC")) && e[0] == '1') g_skip_crc = 1;
        if ((e = getenv("KALEIDOSCOPE_ENGRAM_TIER")) && strcmp(e, "q8") == 0) g_tier_q8_only = 1;
        if ((e = getenv("KALEIDOSCOPE_ENGRAM_LOOKAHEAD"))) { int v = atoi(e); if (v > 0 && v <= 64) g_lookahead = v; }
        if ((e = getenv("KALEIDOSCOPE_ENGRAM_PROFILE")) && e[0]) g_profile_path = e;

        g_seg_gid_base = (int *) calloc((size_t) (g_ntensors > 0 ? g_ntensors : 1), sizeof(int));
        for (int i = 0; i < g_ntensors; i++) { g_seg_gid_base[i] = g_total_segs; g_total_segs += g_tensors[i].nseg; }
        g_seg_state = (uint8_t *)  calloc((size_t) (g_total_segs > 0 ? g_total_segs : 1), 1);
        g_seg_hits  = (uint32_t *) calloc((size_t) (g_total_segs > 0 ? g_total_segs : 1), sizeof(uint32_t));

        ENGRAM_MUTEX_INIT(&g_pf_lock);
        PF_CV_INIT();
        g_pf_queue = (int *) calloc(PF_QUEUE_SIZE, sizeof(int));

        int nw = 4;
        if ((e = getenv("KALEIDOSCOPE_ENGRAM_PREFETCH_THREADS"))) { int v = atoi(e); if (v >= 0 && v <= 32) nw = v; }
        g_pf_workers = nw;
        engram_start_workers(nw);
        if (g_profile_path) atexit(engram_profile_dump);
    }
    fprintf(stderr, "[engram] active: %d tensors, %d tiles (sidecar %s) tier=%s crc=%s workers=%d lookahead=%d\n",
            g_ntensors, g_total_segs, kal_path, g_tier_q8_only ? "q8-draft" : "exact",
            g_skip_crc ? "skip" : "verify", g_pf_workers, g_lookahead);
    return 0;

fail:
    fclose(f);
    for (int i = 0; i < ntens; i++) { free(tens[i].name); free(tens[i].segs); }
    free(tens);
    return -1;
}

// Virtual mode: the emitted GGUF is a small header-only manifest; exact
// BF16 rows are served directly from the source BF16 file (mmap, zero
// decode). map_str lines: "name\toffset\telems" (absolute file offset of
// the tensor's BF16 data), newline-separated.
int ggml_engram_init_virtual(const char * bf16_path, const char * map_str) {
    { const char * e = getenv("KALEIDOSCOPE_ENGRAM_DEBUG"); if (e && e[0] == '1') g_debug = 1; }
    if (g_virtual) return 0; // loader may retry loads (device fitting); idempotent
    if (!bf16_path || !map_str) return -1;
    void * base = NULL;
    size_t size = 0;
#if defined(_WIN32)
    HANDLE hf = CreateFileA(bf16_path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hf == INVALID_HANDLE_VALUE) return -1;
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(hf, &sz)) { CloseHandle(hf); return -1; }
    size = (size_t) sz.QuadPart;
    HANDLE hm = CreateFileMappingA(hf, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!hm) { CloseHandle(hf); return -1; }
    base = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(hm);
    CloseHandle(hf);
#else
    int fd = open(bf16_path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return -1; }
    size = (size_t) st.st_size;
    base = mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
#endif
    if (!base) return -1;
    g_virtual_base = base;
    g_virtual_size = size;

    // parse manifest into g_tensors
    char * buf = strdup(map_str);
    if (!buf) return -1;
    int cap = 0;
    char * save = NULL;
    for (char * line = strtok_r(buf, "\n", &save); line; line = strtok_r(NULL, "\n", &save)) {
        char name[256];
        long long off = 0, elems = 0;
        if (sscanf(line, "%255[^\t]\t%lld\t%lld", name, &off, &elems) != 3) continue;
        if (off < 0 || (size_t) off + (size_t) elems * 2 > size) continue;
        if (g_ntensors >= cap) {
            cap = cap ? cap * 2 : 1024;
            g_tensors = (EngramTensor *) realloc(g_tensors, (size_t) cap * sizeof(EngramTensor));
            if (!g_tensors) { free(buf); return -1; }
        }
        EngramTensor * t = &g_tensors[g_ntensors++];
        memset(t, 0, sizeof(*t));
        t->name = strdup(name);
        t->src_base = (const uint16_t *) ((const char *) base + off);
        t->src_elems = (int64_t) elems;
        t->is_expert = strstr(name, "_exps") != NULL;
    }
    free(buf);
    if (g_ntensors == 0) return -1;
    g_virtual = 1;
    g_active = 1;
    fprintf(stderr, "[engram] virtual active: %d tensors served from %s\n", g_ntensors, bf16_path);
    return 0;
}

// KLSB mode: structural-bounce sidecar. Entries carry, per GGUF tensor,
// the fixed-stride lex-offset stream (lo bytes + escape bitmap + index +
// absolute-u16 pool). Parse header+entries; tensors resolve by name via
// the existing registry; rows decode in quants.c (fused vec_dot) or via
// klsb_decode_range (get_rows materialization).
static void * engram_map_ro(const char * path, size_t * out_size) {
    void * base = NULL;
    size_t size = 0;
#if defined(_WIN32)
    HANDLE hf = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hf == INVALID_HANDLE_VALUE) return NULL;
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(hf, &sz)) { CloseHandle(hf); return NULL; }
    size = (size_t) sz.QuadPart;
    HANDLE hm = CreateFileMappingA(hf, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!hm) { CloseHandle(hf); return NULL; }
    base = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(hm);
    CloseHandle(hf);
#else
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return NULL; }
    size = (size_t) st.st_size;
    base = mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
#endif
    if (!base) return NULL;
    *out_size = size;
    return base;
}

static float klsb_half_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000)) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while (!(mant & 0x400)) { mant <<= 1; exp--; }
            mant &= 0x3FF;
            bits = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float f; memcpy(&f, &bits, 4); return f;
}

static uint32_t klsb_bf16_ceil_f32_e(uint32_t u) {
    uint32_t sign = u & 0x80000000u;
    uint32_t mag = u & 0x7FFFFFFFu;
    uint32_t bump = (!sign && (mag & 0xFFFFu)) ? 0x10000u : 0u;
    return ((mag & 0xFFFF0000u) + bump) | sign;
}

static int32_t klsb_lex16_e(uint16_t u) {
    return (u & 0x8000u) ? (int32_t)(-1 - (int32_t)(u & 0x7FFFu)) : (int32_t)(u & 0x7FFFu);
}

static const uint8_t * g_klsb_lut_ptr = NULL;
static const uint8_t * g_klsb_lut_hi_ptr = NULL;
static const uint8_t * g_klsb_onehot_ptr = NULL;

const uint8_t * ggml_klsb_ll_lut(void) { return g_klsb_lut_ptr; }
const uint8_t * ggml_klsb_ll_lut_hi(void) { return g_klsb_lut_hi_ptr; }
const uint8_t * ggml_klsb_onehot(void) { return g_klsb_onehot_ptr; }

int ggml_engram_init_klsb(const char * klsb_path) {
    { const char * e = getenv("KALEIDOSCOPE_ENGRAM_DEBUG"); if (e && e[0] == '1') g_debug = 1; }
    if (g_klsb) return 0;          // idempotent (loader retries)
    if (g_active) return -1;       // another mode owns the runtime
    if (!klsb_path) return -1;
    lock_once();
    size_t size = 0;
    void * base = engram_map_ro(klsb_path, &size);
    if (!base || size < 20) return -1;
    const uint8_t * p = (const uint8_t *) base;
    const uint8_t * end = p + size;
    if (memcmp(p, "KLSB", 4) != 0) return -1;
    uint32_t ver, nent;
    memcpy(&ver, p + 4, 4);
    memcpy(&nent, p + 8, 4);
    if (ver != KLSB_VER_V2 && ver != KLSB_VER_V4 && ver != KLSB_VER_V6) {
        fprintf(stderr, "[engram] klsb: unsupported version %u (need 2, 4 or 6)\n", ver);
        return -1;
    }
    const uint8_t * cur = p + 20;
    int cap = 0;
    for (uint32_t i = 0; i < nent; i++) {
        if (cur + 4 + 8 > end) return -1;
        uint16_t nl; uint8_t nd, fl;
        memcpy(&nl, cur, 2); memcpy(&nd, cur + 2, 1); memcpy(&fl, cur + 3, 1); cur += 4;
        (void) fl; // entry flags byte is ignored (the f3 word carries the flags)
        if (nd > 8) return -1;
        if (cur + 8 + 8 * (size_t) nd + 48 + nl > end) return -1;
        uint64_t ne; memcpy(&ne, cur, 8); cur += 8;
        uint64_t dims_tmp[8] = {0};
        memcpy(dims_tmp, cur, 8 * (size_t) nd); cur += 8 * nd;
        uint64_t f6[6]; memcpy(f6, cur, 48); cur += 48;
        // f0 rec_off, f1 idx_off, f2 idx width (v4/v6), f3 flags (v4/v6), f4 rec_bytes
        const uint64_t rec = f6[0], idx = f6[1], rec_bytes = f6[4];
        uint64_t idx_width = 8, flags = 0;
        if (ver == KLSB_VER_V2) {
            if (f6[2] != 0 || f6[3] != 0) return -1;
        } else {
            idx_width = f6[2];
            flags = f6[3];
            if (idx_width != 4 && idx_width != 8) return -1;
            if (flags & ~(uint64_t) (KLSB_FLAG_BITMAP_MODE | KLSB_FLAG_COMPACT_POOL | KLSB_FLAG_QWIDTH)) return -1;
            if (ver == KLSB_VER_V6) {
                if ((flags & KLSB_FLAG_QWIDTH) == 0 || (flags & KLSB_FLAG_COMPACT_POOL) == 0 ||
                    (flags & KLSB_FLAG_BITMAP_MODE) != 0) return -1;
            } else if (flags & KLSB_FLAG_QWIDTH) return -1;
            if (idx_width == 4 && rec_bytes > 0xFFFFFFFFull) return -1;
        }
        if (ne % 32 != 0) return -1;
        if (nd >= 1 && dims_tmp[0] % 32 != 0) return -1;
        uint64_t prod = 1;
        for (uint8_t di = 0; di < nd; di++) {
            if (dims_tmp[di] != 0 && prod > UINT64_MAX / dims_tmp[di]) return -1;
            prod *= dims_tmp[di];
        }
        if (prod != ne) return -1;
        int64_t nblocks = (int64_t) ((ne + 255) / 256);
        if (rec > size || rec_bytes > (uint64_t) size - rec) return -1;
        if (idx > size || (uint64_t) nblocks * idx_width > (uint64_t) size - idx) return -1;
        char * name = (char *) malloc((size_t) nl + 1);
        if (!name) return -1;
        memcpy(name, cur, nl); name[nl] = 0; cur += nl;
        if (g_ntensors >= cap) {
            cap = cap ? cap * 2 : 1024;
            g_tensors = (EngramTensor *) realloc(g_tensors, (size_t) cap * sizeof(EngramTensor));
            if (!g_tensors) { free(name); return -1; }
        }
        EngramTensor * t = &g_tensors[g_ntensors++];
        memset(t, 0, sizeof(*t));
        t->name = name;
        t->klsb_rec = p + rec;
        t->klsb_idx = p + idx;
        t->klsb_rec_bytes = rec_bytes;
        t->klsb_nelems = (int64_t) ne;
        t->klsb_idx_width = (uint8_t) idx_width;
        t->klsb_version = (uint8_t) ver;
        t->klsb_flags = (uint8_t) flags;
        t->is_expert = strstr(name, "_exps") != NULL;
        if (t->is_expert && nd == 3 && dims_tmp[2] > 0 && ne % dims_tmp[2] == 0) {
            t->klsb_slab_elems = (int64_t) (ne / dims_tmp[2]);
            t->klsb_nexp = (int) dims_tmp[2];
        }
    }
    if (g_ntensors == 0) return -1;
    g_segs = (SegSlot *) calloc((size_t) g_ntensors * 256, sizeof(SegSlot));
    // Global lex-anchor split byte LUTs: ll(d4bits, q) for all 65536 fp16
    // scales, stored as lo-byte and hi-byte tables (16 consecutive bytes per
    // scale in each) so the fused kernel gathers with 2 shuffles per half.
    {
        static uint8_t klsb_lut_lo[65536 * 16];
        static uint8_t klsb_lut_hi[65536 * 16];
        static uint8_t klsb_onehot[16 * 32];
        static int klsb_lut_built = 0;
        if (!klsb_lut_built) {
            for (uint32_t db = 0; db < 65536; db++) {
                float d = klsb_half_to_f32((uint16_t) db);
                for (int qq = 0; qq < 16; qq++) {
                    float lo_f = ((float)(qq - 8) - 0.5f) * d;
                    uint32_t lb; memcpy(&lb, &lo_f, 4);
                    /* anchor BITS (not lex): bf16_ceil(lo) bit pattern; the
                     * fused kernel reconstructs bits = anchor + (delta^mask)-mask
                     * where delta = lw-lex(anchor) is stored in the sidecar. */
                    uint16_t ab = (uint16_t) (klsb_bf16_ceil_f32_e(lb) >> 16);
                    klsb_lut_lo[(db << 4) + qq] = (uint8_t) (ab & 0xFF);
                    klsb_lut_hi[(db << 4) + qq] = (uint8_t) (ab >> 8);
                }
            }
            memset(klsb_onehot, 0, sizeof(klsb_onehot));
            for (int lane = 0; lane < 16; lane++) {
                klsb_onehot[lane * 32 + 2 * lane] = 0xFF;
                klsb_onehot[lane * 32 + 2 * lane + 1] = 0xFF;
            }
            klsb_lut_built = 1;
        }
        g_klsb_lut_ptr = klsb_lut_lo;
        g_klsb_lut_hi_ptr = klsb_lut_hi;
        g_klsb_onehot_ptr = klsb_onehot;
    }
    if (g_pin_dense < 0) {
        const char * pe = getenv("KLSB_PIN_DENSE");
        // Default OFF: measured no gen gain (OS cache already holds dense);
        // RAM is better spent on the expert segment cache.
        g_pin_dense = (pe && strcmp(pe, "1") == 0) ? 1 : 0;
        const char * pb = getenv("KLSB_PIN_BUDGET_MB");
        if (pb) { long long mb = atoll(pb); if (mb > 0) g_pin_budget = (uint64_t) mb << 20; }
        const char * sb = getenv("KLSB_SEG_CACHE_MB");
        if (sb) { long long mb = atoll(sb); g_seg_budget = mb > 0 ? (uint64_t) mb << 20 : 0; }
    }
    { const char * tp = getenv("KLSB_TRACE"); if (tp && tp[0]) { g_trace = fopen(tp, "wb"); if (g_trace) setvbuf(g_trace, NULL, _IOFBF, 1 << 20); } }
    g_klsb_base = base;
    g_klsb_size = size;
    g_klsb = 1;
    g_active = 1;
    fprintf(stderr, "[engram] klsb active: %d tensors from %s\n", g_ntensors, klsb_path);
    return 0;
}

// KLSB lookup: resolve a Q4 row pointer to its sidecar view + row index.
// TLS one-entry hint (rows are consumed sequentially per thread); falls
// back to the locked registry binary search on miss.
typedef struct {
    const uint8_t * base;
    size_t span;
    size_t row_bytes;
    ggml_klsb_view v;
    int tidx;
    int64_t slab_elems;
} KlsbHint;
static _Thread_local KlsbHint g_klsb_hint;

static void klsb_trace_hit(int tidx, int64_t slab_elems, int64_t row_elem) {
    if (!g_trace || slab_elems <= 0) return;
    int expert = (int) (row_elem / slab_elems);
    static _Thread_local int last_t = -1, last_e = -1;
    if (tidx == last_t && expert == last_e) return;
    last_t = tidx; last_e = expert;
    uint16_t rec[2] = { (uint16_t) tidx, (uint16_t) expert };
    ENGRAM_LOCK(&g_lock);
    fwrite(rec, 2, 2, g_trace);
    ENGRAM_UNLOCK(&g_lock);
}

// ---- Expert segment cache (shared) ----
// One slot per (tensor, expert) slab (~1M elems, ~2 MB as Q4+records),
// filled by sequential memcpy from the mmap on miss (outside the lock),
// CLOCK-evicted under a byte budget (env KLSB_SEG_CACHE_MB, default 20 GiB;
// 0 disables). Hit path is lock-free: atomic state + pin count, recheck
// after pinning. Routing is concentrated (trace: hot set ~12K segments),
// so one shared copy per segment in ~20 GB serves steady state with
// near-zero fills. Slot states: 0 empty, 1 filling, 2 ready, 3 dying.

// CLOCK eviction, called under g_lock. Never waits: a candidate that
// turns out pinned/in-use is restored to ready and skipped (readers are
// in short vec_dot calls; the next fill attempt will retry). This bounds
// holder blocking to one scan and burns no CPU spinning.
static int seg_evict_for(uint64_t need) {
    int total = g_ntensors * 256;
    while (g_seg_bytes + need > g_seg_budget) {
        int freed = 0;
        for (int tries = 0; tries < total * 2 && !freed; tries++) {
            int cand = g_seg_clock;
            g_seg_clock = (g_seg_clock + 1) % total;
            SegSlot * cs = &g_segs[cand];
            if (__atomic_load_n(&cs->state, __ATOMIC_RELAXED) != 2) continue;
            if (__atomic_exchange_n(&cs->clock_used, 0, __ATOMIC_RELAXED)) continue;
            if (__atomic_load_n(&cs->pins, __ATOMIC_RELAXED) > 0) continue;
            __atomic_store_n(&cs->state, 3, __ATOMIC_RELEASE);
            if (__atomic_load_n(&cs->pins, __ATOMIC_ACQUIRE) > 0) {
                __atomic_store_n(&cs->state, 2, __ATOMIC_RELEASE); // raced a pin: restore, skip
                continue;
            }
            free(cs->rec); free(cs->idx); free(cs->q4);
            cs->rec = NULL; cs->idx = NULL; cs->q4 = NULL;
            g_seg_bytes -= cs->bytes;
            cs->bytes = 0;
            __atomic_store_n(&cs->state, 0, __ATOMIC_RELEASE);
            freed = 1;
        }
        if (!freed) return 0;
    }
    return 1;
}

// TLS run-length pinning: a thread holds its current segment's pin across
// consecutive vec_dot calls (rows of one expert), so the atomic pin ops
// happen once per expert run (~1K/token) instead of per row (~1M/token).
static _Thread_local SegSlot * tls_held = NULL;
static _Thread_local int tls_tidx = -1, tls_expert = -1;
static void tls_hold(SegSlot * s, int tidx, int expert) {
    if (tls_held && tls_held != s)
        __atomic_sub_fetch(&tls_held->pins, 1, __ATOMIC_RELAXED);
    tls_held = s; tls_tidx = tidx; tls_expert = expert;
}

// Width-aware read of one raw index entry (u32 or u64 little-endian).
static inline uint64_t klsb_idx_at(const uint8_t * idx, uint8_t width, int64_t b) {
    const uint8_t * p = idx + (size_t) b * width;
    if (width == 4) { uint32_t u; memcpy(&u, p, 4); return u; }
    { uint64_t u; memcpy(&u, p, 8); return u; }
}

// Acquire (pin) the segment covering row_elem of tensor tidx. On success
// fills *v with segment-relative pointers and returns 1; on any failure
// leaves *v as the tensor view and returns 0. Caller must release via
// ggml_klsb_release_view.
static int klsb_seg_acquire(int tidx, EngramTensor * t, int64_t row_elem, ggml_klsb_view * v) {
    int64_t slab = t->klsb_slab_elems;
    if (!g_segs || !slab || (slab & 255) || g_seg_budget == 0) return 0;
    int expert = (int) (row_elem / slab);
    if (expert < 0 || expert >= 256 || expert >= t->klsb_nexp) return 0;
    if (tls_held && tls_tidx == tidx && tls_expert == expert &&
        __atomic_load_n(&tls_held->state, __ATOMIC_ACQUIRE) == 2) {
        v->rec = tls_held->rec; v->idx = tls_held->idx; v->qbase = tls_held->q4;
        v->elem0_base = (int64_t) expert * slab;
        v->idx_width = 8; v->version = t->klsb_version; v->flags = t->klsb_flags;
        v->rec_bytes = tls_held->rec_len;
        // Segment views are addressed block-relatively: the idx stream holds
        // only blk_cnt entries, so nelems must be the segment extent or the
        // span resolver would read idx[blk_cnt] past the copy.
        v->nelems = slab;
        v->seg = tls_held;
        return 1;
    }
    int si = tidx * 256 + expert;
    SegSlot * s = &g_segs[si];
    int retries = 0;
    for (;;) {
        int st = __atomic_load_n(&s->state, __ATOMIC_ACQUIRE);
        if (st == 2) {
            __atomic_add_fetch(&s->pins, 1, __ATOMIC_RELAXED);
            if (__atomic_load_n(&s->state, __ATOMIC_ACQUIRE) == 2) {
                tls_hold(s, tidx, expert);
                __atomic_store_n(&s->clock_used, 1, __ATOMIC_RELAXED);
                v->rec = s->rec; v->idx = s->idx; v->qbase = s->q4;
                v->elem0_base = (int64_t) expert * slab;
                v->idx_width = 8; v->version = t->klsb_version; v->flags = t->klsb_flags;
                v->rec_bytes = s->rec_len;
                v->nelems = slab; // segment extent: idx holds only blk_cnt entries
                v->seg = s;
                return 1;
            }
            __atomic_sub_fetch(&s->pins, 1, __ATOMIC_RELAXED);
            if (++retries > 3) return 0;
            continue;
        }
        if (st == 1 || st == 3) return 0; // filling/dying elsewhere: mmap view this call
        // empty: try to become the filler
        int64_t first_blk = ((int64_t) expert * slab) >> 8;
        int64_t blk_cnt = slab >> 8;
        uint64_t nblocks = (uint64_t) ((t->klsb_nelems + 255) / 256);
        uint64_t rec_start = klsb_idx_at(t->klsb_idx, t->klsb_idx_width, first_blk);
        uint64_t rec_end = (first_blk + blk_cnt < (int64_t) nblocks)
            ? klsb_idx_at(t->klsb_idx, t->klsb_idx_width, first_blk + blk_cnt) : t->klsb_rec_bytes;
        if (rec_end < rec_start || rec_end > t->klsb_rec_bytes) return 0;
        uint64_t rec_len = rec_end - rec_start;
        uint64_t idx_len = (uint64_t) blk_cnt * 8;
        uint64_t q4_off = (uint64_t) ((expert * slab) >> 5) * 18;
        uint64_t q4_len = (uint64_t) (slab >> 5) * 18;
        uint64_t need = rec_len + idx_len + q4_len;
        if (need > g_seg_budget) return 0;
        // Bound concurrent fills: at most 4 threads memcpy-filling at once;
        // everyone else falls back to the mmap view instead of pile-up.
        if (__atomic_add_fetch(&g_fills_active, 1, __ATOMIC_RELAXED) > 4) {
            __atomic_sub_fetch(&g_fills_active, 1, __ATOMIC_RELAXED);
            return 0;
        }
        ENGRAM_LOCK(&g_lock);
        if (__atomic_load_n(&s->state, __ATOMIC_RELAXED) != 0) {
            ENGRAM_UNLOCK(&g_lock);
            __atomic_sub_fetch(&g_fills_active, 1, __ATOMIC_RELAXED);
            continue;
        }
        if (!seg_evict_for(need)) {
            ENGRAM_UNLOCK(&g_lock);
            __atomic_sub_fetch(&g_fills_active, 1, __ATOMIC_RELAXED);
            return 0;
        }
        __atomic_store_n(&s->state, 1, __ATOMIC_RELAXED);
        ENGRAM_UNLOCK(&g_lock);
        // fill outside the lock (parallel fills for distinct segments)
        uint8_t * rrec = (uint8_t *) malloc((size_t) rec_len);
        uint64_t * ridx = (uint64_t *) malloc((size_t) idx_len);
        uint8_t * rq4 = (uint8_t *) malloc((size_t) q4_len);
        if (!rrec || !ridx || !rq4) {
            free(rrec); free(ridx); free(rq4);
            __atomic_store_n(&s->state, 0, __ATOMIC_RELEASE);
            __atomic_sub_fetch(&g_fills_active, 1, __ATOMIC_RELAXED);
            return 0;
        }
        memcpy(rrec, t->klsb_rec + rec_start, (size_t) rec_len);
        for (int64_t i = 0; i < blk_cnt; i++)
            ridx[i] = klsb_idx_at(t->klsb_idx, t->klsb_idx_width, first_blk + i) - rec_start;
        memcpy(rq4, (const uint8_t *) t->reg_base + q4_off, (size_t) q4_len);
        __atomic_sub_fetch(&g_fills_active, 1, __ATOMIC_RELAXED);
        s->rec = rrec; s->idx = ridx; s->q4 = rq4;
        s->bytes = (size_t) need;
        s->rec_len = rec_len;
        ENGRAM_LOCK(&g_lock);
        g_seg_bytes += need;
        ENGRAM_UNLOCK(&g_lock);
        __atomic_store_n(&s->clock_used, 1, __ATOMIC_RELAXED);
        __atomic_store_n(&s->state, 2, __ATOMIC_RELEASE);
        __atomic_add_fetch(&s->pins, 1, __ATOMIC_RELAXED);
        if (__atomic_load_n(&s->state, __ATOMIC_ACQUIRE) != 2) {
            __atomic_sub_fetch(&s->pins, 1, __ATOMIC_RELAXED);
            return 0;
        }
        tls_hold(s, tidx, expert);
        v->rec = s->rec; v->idx = s->idx; v->qbase = s->q4;
        v->elem0_base = (int64_t) expert * slab;
        v->idx_width = 8; v->version = t->klsb_version; v->flags = t->klsb_flags;
        v->rec_bytes = rec_len;
        v->nelems = slab; // segment extent: idx holds only blk_cnt entries
        v->seg = s;
        return 1;
    }
}

void ggml_klsb_release_view(ggml_klsb_view * v) {
    if (!v || !v->seg) return;
    SegSlot * s = (SegSlot *) v->seg;
    v->seg = NULL;
    if (s == tls_held) return; // TLS retains the pin until segment switch
    __atomic_sub_fetch(&s->pins, 1, __ATOMIC_RELAXED);
}

int ggml_klsb_lookup(const void * vx, ggml_klsb_view * out, int64_t * row_out) {
    if (!g_klsb || !vx) return 0;
    const uint8_t * p = (const uint8_t *) vx;
    if (g_klsb_hint.base && p >= g_klsb_hint.base && p < g_klsb_hint.base + g_klsb_hint.span) {
        int64_t row = (int64_t) ((p - g_klsb_hint.base) / g_klsb_hint.row_bytes);
        if (p != g_klsb_hint.base + (size_t) row * g_klsb_hint.row_bytes) return 0;
        klsb_trace_hit(g_klsb_hint.tidx, g_klsb_hint.slab_elems, row * g_klsb_hint.v.ne0);
        *out = g_klsb_hint.v;
        (*out).seg = NULL; (*out).elem0_base = 0;
        if (g_seg_budget != 0 && g_klsb_hint.slab_elems > 0)
            klsb_seg_acquire(g_klsb_hint.tidx, &g_tensors[g_klsb_hint.tidx], row * (*out).ne0, out);
        *row_out = row;
        return 1;
    }
    lock_once();
    ENGRAM_LOCK(&g_lock);
    int idx = engram_find_tensor_locked(p);
    if (idx < 0 || !g_tensors[idx].klsb_rec) { ENGRAM_UNLOCK(&g_lock); return 0; }
    EngramTensor * t = &g_tensors[idx];
    int64_t row = (int64_t) ((p - (const uint8_t *) t->reg_base) / t->reg_row_bytes);
    int ok = (t->reg_base && p == (const uint8_t *) t->reg_base + (size_t) row * t->reg_row_bytes);
    ggml_klsb_view v;
    if (ok) {
        // Lazy dense pinning: tensors touched every token (non-expert) are
        // copied once into RAM (sidecar records+idx and the Q4 span) so the
        // hot kernel reads DRAM, not page faults through a 102 GB mmap.
        // Copy happens under g_lock on first touch; hint-path threads keep
        // using their (still valid) mmap views meanwhile.
        if (g_pin_dense == 1 && !t->is_expert && !t->ram_rec && t->reg_span > 0) {
            uint64_t nb = (uint64_t) ((t->klsb_nelems + 255) / 256);
            uint64_t fp = t->klsb_rec_bytes + 8 * nb + (uint64_t) t->reg_span;
            if (fp <= (1536ull << 20) && g_pin_bytes + fp <= g_pin_budget) {
                uint8_t * rrec = (uint8_t *) malloc((size_t) t->klsb_rec_bytes);
                uint64_t * ridx = (uint64_t *) malloc((size_t) (8 * nb));
                uint8_t * rq4 = (uint8_t *) malloc(t->reg_span);
                if (rrec && ridx && rq4) {
                    memcpy(rrec, t->klsb_rec, (size_t) t->klsb_rec_bytes);
                    for (uint64_t bi = 0; bi < nb; bi++)
                        ridx[bi] = klsb_idx_at(t->klsb_idx, t->klsb_idx_width, (int64_t) bi);
                    memcpy(rq4, t->reg_base, t->reg_span);
                    t->ram_rec = rrec; t->ram_idx = ridx; t->ram_q4 = rq4;
                    g_pin_bytes += fp;
                    fprintf(stderr, "[klsb-pin] %s pinned (%llu MB, total %llu MB)\n",
                            t->name, (unsigned long long) (fp >> 20),
                            (unsigned long long) (g_pin_bytes >> 20));
                } else {
                    free(rrec); free(ridx); free(rq4);
                }
            }
        }
        if (t->ram_rec) {
            v.rec = t->ram_rec; v.idx = (const uint8_t *) t->ram_idx; v.qbase = t->ram_q4;
            v.idx_width = 8;
        } else {
            v.rec = t->klsb_rec; v.idx = t->klsb_idx;
            v.qbase = (const uint8_t *) t->reg_base;
            v.idx_width = t->klsb_idx_width;
        }
        v.seg = NULL; v.elem0_base = 0;
        v.rec_bytes = t->klsb_rec_bytes;
        v.version = t->klsb_version; v.flags = t->klsb_flags;
        v.ne0 = t->reg_ne0; v.nelems = t->klsb_nelems;
        g_klsb_hint.base = (const uint8_t *) t->reg_base;
        g_klsb_hint.span = t->reg_span;
        g_klsb_hint.row_bytes = t->reg_row_bytes;
        g_klsb_hint.v = v;
        g_klsb_hint.tidx = idx;
        g_klsb_hint.slab_elems = t->klsb_slab_elems;
        klsb_trace_hit(idx, t->klsb_slab_elems, row * t->reg_ne0);
    }
    ENGRAM_UNLOCK(&g_lock);
    if (!ok) return 0;
    if (g_seg_budget != 0 && t->klsb_slab_elems > 0) klsb_seg_acquire(idx, t, row * t->reg_ne0, &v);
    *out = v;
    *row_out = row;
    return 1;
}

// Row materializer for get_rows (embedding lookups): decode one Q4 row
// into a thread-local buffer. Single outstanding acquire per thread.
void klsb_decode_range(const ggml_klsb_view * v, int64_t elem0, int n, uint16_t * out);
static _Thread_local uint16_t * g_klsb_tls = NULL;
static _Thread_local size_t g_klsb_tls_cap = 0;
static const uint16_t * klsb_materialize_row(const uint8_t * p, int n) {
    ggml_klsb_view v; int64_t row;
    if (!ggml_klsb_lookup(p, &v, &row)) return NULL;
    if (n < 0 || n > v.ne0) { ggml_klsb_release_view(&v); return NULL; }
    if ((size_t) n > g_klsb_tls_cap) {
        uint16_t * nb = (uint16_t *) realloc(g_klsb_tls, (size_t) n * sizeof(uint16_t));
        if (!nb) { ggml_klsb_release_view(&v); return NULL; }
        g_klsb_tls = nb;
        g_klsb_tls_cap = (size_t) n;
    }
    klsb_decode_range(&v, row * v.ne0, n, g_klsb_tls);
    ggml_klsb_release_view(&v);
    return g_klsb_tls;
}

int ggml_engram_active(void) { return g_active; }

int ggml_engram_is_virtual_name(const char * name) {
    if (!g_virtual || !name) return 0;
    lock_once();
    ENGRAM_LOCK(&g_lock);
    EngramTensor * t = find_tensor(name);
    int is_virtual = t && t->src_base != NULL;
    ENGRAM_UNLOCK(&g_lock);
    return is_virtual;
}

int ggml_engram_has_virtual_tensor(const void * vx) {
    if (!g_virtual || !vx) return 0;
    lock_once();
    ENGRAM_LOCK(&g_lock);
    int idx = engram_find_tensor_locked((const uint8_t *) vx);
    int has = idx >= 0 && g_tensors[idx].src_base != NULL;
    ENGRAM_UNLOCK(&g_lock);
    return has;
}

void ggml_engram_register(const void * base, const char * name, int64_t ne0, size_t row_bytes, size_t span_bytes) {
    if (!g_active || !base || !name) return;
    ENGRAM_LOCK(&g_lock);
    EngramTensor * t = find_tensor(name);
    if (g_debug) { fprintf(stderr, "[engram-reg] %s base=%p found=%d\n", name, base, t != NULL); }
    if (t) { // always update: loader may recreate tensors (fit retries, new mapping)
        t->reg_base = base;
        t->reg_ne0 = ne0;
        t->reg_row_bytes = row_bytes;
        t->reg_span = span_bytes;
        g_regs_dirty = 1;
    }
    ENGRAM_UNLOCK(&g_lock);
}

// ---------- tile decode ----------

// Per-thread sidecar handle: avoids fopen/fseek setup per tile and keeps
// file-position state private to each decoder thread (Phase 2).
static _Thread_local FILE * g_tls_kf = NULL;
static FILE * tls_kal(void) {
    if (!g_tls_kf) g_tls_kf = fopen(g_kal_path, "rb");
    return g_tls_kf;
}
static int tls_read_at(uint64_t off, void * buf, size_t n) {
    FILE * kf = tls_kal();
    if (!kf) return -1;
#if defined(_WIN32)
    if (_fseeki64(kf, (int64_t) off, SEEK_SET) != 0) return -1;
#else
    if (fseeko(kf, (off_t) off, SEEK_SET) != 0) return -1;
#endif
    return fread(buf, 1, n, kf) == n ? 0 : -1;
}

static int decode_tile(EngramTensor * t, EngramSeg * sg, uint16_t * out_bf16) {
    const int64_t seg_len = sg->seg_len;
    const int64_t nb = seg_len / 32;
    const uint8_t * q4base = (const uint8_t *) t->reg_base + (sg->seg_start / 32) * 18;

    uint8_t * body48 = (uint8_t *) malloc((size_t) sg->len48);
    uint8_t * body4  = g_tier_q8_only ? NULL : (uint8_t *) malloc((size_t) sg->len4);
    int32_t * q8flat = (int32_t *) malloc((size_t) seg_len * sizeof(int32_t));
    uint16_t * d8bits = (uint16_t *) malloc((size_t) nb * sizeof(uint16_t));
    if (!body48 || (!g_tier_q8_only && !body4) || !q8flat || !d8bits) goto oom;

    if (tls_read_at(sg->off48 + 18, body48, (size_t) (sg->len48 - 18)) != 0) goto oom;
    if (!g_tier_q8_only && tls_read_at(sg->off4 + 18, body4, (size_t) (sg->len4 - 18)) != 0) goto oom;

    const int64_t chunk = 1 << 20; // multiple of 256
    uint32_t crc = 0;
    // scratch hoisted out of the chunk loop (Phase 2)
    double * d4per = (double *) malloc((size_t) (chunk / 32) * sizeof(double));
    uint16_t * pred = (uint16_t *) malloc((size_t) (chunk / 32) * sizeof(uint16_t));
    int32_t * q4s = (int32_t *) malloc((size_t) chunk * sizeof(int32_t));
    if (!d4per || !pred || !q4s) { free(d4per); free(pred); free(q4s); goto oom; }
    void * brA = br_new();
    br_set_buf(brA, body48, (size_t) (sg->len48 - 18));
    for (int64_t s = 0; s < seg_len; s += chunk) {
        const int64_t m = seg_len - s < chunk ? seg_len - s : chunk;
        const int64_t mblk = m / 32;
        for (int64_t b = 0; b < mblk; b++) {
            const uint8_t * blk = q4base + ((s / 32) + b) * 18;
            uint16_t dbits; memcpy(&dbits, blk, 2);
            double d4 = half_to_double_(dbits);
            d4per[b] = d4;
            double pv = d4 * (7.0 / 127.0);
            pred[b] = (isfinite(d4) && d4 > 0) ? double_to_half_(pv > 65504.0 ? 65504.0 : pv) : 0;
            const uint8_t * qs = blk + 2;
#if defined(__AVX2__)
            // Register-order unpack (Phase 6 runtime side): nibbles go
            // straight into int32 lanes, no scalar repack loop.
            {
                const __m128i mask = _mm_set1_epi8(0x0F);
                const __m256i eight = _mm256_set1_epi32(8);
                const __m128i v0 = _mm_loadl_epi64((const __m128i *) qs);
                const __m128i v1 = _mm_loadl_epi64((const __m128i *) (qs + 8));
                _mm256_storeu_si256((__m256i *) (q4s + b * 32),
                    _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_and_si128(v0, mask)), eight));
                _mm256_storeu_si256((__m256i *) (q4s + b * 32 + 8),
                    _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_and_si128(v1, mask)), eight));
                _mm256_storeu_si256((__m256i *) (q4s + b * 32 + 16),
                    _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(v0, 4), mask)), eight));
                _mm256_storeu_si256((__m256i *) (q4s + b * 32 + 24),
                    _mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(v1, 4), mask)), eight));
            }
#else
            for (int j = 0; j < 16; j++) q4s[b * 32 + j] = (qs[j] & 0xF) - 8;
            for (int j = 16; j < 32; j++) q4s[b * 32 + j] = (qs[j - 16] >> 4) - 8;
#endif
        }
        int rc = decode_kq48_chunk(brA, pred, d4per, q4s, d8bits + s / 32, q8flat + s, m, 256);
        if (rc != 0 || br_error(brA)) { br_free(brA); free(d4per); free(pred); free(q4s); goto oom; }
        if (!g_skip_crc) for (int64_t b = s / 32; b < (s + m) / 32; b++) {
            uint8_t packed[34];
            memcpy(packed, &d8bits[b], 2);
            for (int j = 0; j < 32; j++) packed[2 + j] = (uint8_t) (q8flat[b * 32 + j] & 0xFF);
            crc = engram_crc32(packed, 34, crc);
        }
    }
    br_free(brA);
    free(d4per); free(pred); free(q4s);
    if (!g_skip_crc && crc != sg->crc48_payload) goto oom;

    if (g_tier_q8_only) {
        // Phase 5 draft tier: BF16(d8 * q8/127) without the KAL4 refinement
        // stream. Approximate (Q8-class) — for drafting/profiling only,
        // token-exactness requires the default exact tier.
        for (int64_t b = 0; b < nb; b++) {
            double d8 = half_to_double_(d8bits[b]);
            for (int j = 0; j < 32; j++) {
                double v = d8 * ((double) q8flat[b * 32 + j] / 127.0);
                out_bf16[b * 32 + j] = double_to_half_(v);
            }
        }
        free(body48); free(body4); free(q8flat); free(d8bits);
        return 0;
    }

    void * brB = br_new();
    br_set_buf(brB, body4, (size_t) (sg->len4 - 18));
    for (int64_t s = 0; s < seg_len; s += chunk) {
        const int64_t m = seg_len - s < chunk ? seg_len - s : chunk;
        int rc = decode_kal4_chunk(brB, d8bits + s / 32, q8flat + s, out_bf16 + s, m, 256);
        if (rc != 0 || br_error(brB)) { br_free(brB); goto oom; }
    }
    br_free(brB);
    if (!g_skip_crc && engram_crc32((const uint8_t *) out_bf16, (size_t) seg_len * 2, 0) != sg->crc4_payload) goto oom;
    free(body48); free(body4); free(q8flat); free(d8bits);
    return 0;

oom:
    free(body48); free(body4); free(q8flat); free(d8bits);
    return -1;
}


static uint32_t engram_hash_key(int tensor_idx, int seg_idx) {
    uint32_t h = (uint32_t) tensor_idx * 2654435761u;
    h ^= (uint32_t) seg_idx * 40503u;
    h ^= h >> 16;
    return h;
}
static int engram_hash_find(int tensor_idx, int seg_idx) {
    if (!g_slot_hash) return -1;
    uint32_t h = engram_hash_key(tensor_idx, seg_idx) & (ENGRAM_HASH_SIZE - 1);
    for (int probe = 0; probe < ENGRAM_HASH_SIZE; probe++) {
        int v = g_slot_hash[(h + probe) & (ENGRAM_HASH_SIZE - 1)];
        if (v == 0) return -1;
        TileSlot * sl = &g_cache[v - 1];
        if (sl->used && sl->data && sl->tensor_idx == tensor_idx && sl->seg_idx == seg_idx) return v - 1;
    }
    return -1;
}
static void engram_hash_insert(int slot_idx) {
    if (!g_slot_hash) return;
    TileSlot * sl = &g_cache[slot_idx];
    uint32_t h = engram_hash_key(sl->tensor_idx, sl->seg_idx) & (ENGRAM_HASH_SIZE - 1);
    for (int probe = 0; probe < ENGRAM_HASH_SIZE; probe++) {
        int pos = (h + probe) & (ENGRAM_HASH_SIZE - 1);
        if (g_slot_hash[pos] == 0 || g_slot_hash[pos] == slot_idx + 1) { g_slot_hash[pos] = slot_idx + 1; return; }
    }
}
static void engram_hash_remove(int slot_idx) {
    if (!g_slot_hash) return;
    uint32_t h = engram_hash_key(g_cache[slot_idx].tensor_idx, g_cache[slot_idx].seg_idx) & (ENGRAM_HASH_SIZE - 1);
    for (int probe = 0; probe < ENGRAM_HASH_SIZE; probe++) {
        int pos = (h + probe) & (ENGRAM_HASH_SIZE - 1);
        if (g_slot_hash[pos] == slot_idx + 1) { g_slot_hash[pos] = 0; return; }
        if (g_slot_hash[pos] == 0) return;
    }
}

// ---------- prefetch scheduler (Phase 1) ----------
// Lock ordering: g_lock > g_pf_lock. Workers pop under g_pf_lock, then
// claim/decode under g_lock discipline identical to the acquire path.

static void engram_enqueue_locked(int tensor_idx, int seg_idx) {
    if (!g_seg_state || tensor_idx < 0 || seg_idx < 0) return;
    EngramTensor * t = &g_tensors[tensor_idx];
    if (seg_idx >= t->nseg) return;
    int gid = g_seg_gid_base[tensor_idx] + seg_idx;
    if (g_seg_state[gid] != 0) return; // queued/decoding/resident: dedup
    ENGRAM_LOCK(&g_pf_lock);
    if (g_pf_count >= PF_QUEUE_SIZE) { ENGRAM_UNLOCK(&g_pf_lock); return; }
    g_seg_state[gid] = 1;
    g_pf_queue[g_pf_tail] = gid;
    g_pf_tail = (g_pf_tail + 1) % PF_QUEUE_SIZE;
    g_pf_count++;
    PF_SIGNAL();
    ENGRAM_UNLOCK(&g_pf_lock);
}

static void engram_lookahead_locked(int tensor_idx, int seg_idx) {
    for (int k = 1; k <= g_lookahead; k++) engram_enqueue_locked(tensor_idx, seg_idx + k);
}

// Decode one tile into a reserved cache slot (worker thread context).
// Skips silently if the tile is resident, in flight, or no slot is free.
// Returns 1 if the tile was requeued (tensor not registered yet), else 0.
static int engram_prefetch_tile(int tensor_idx, int seg_idx) {
    EngramTensor * t = &g_tensors[tensor_idx];
    EngramSeg * sg = &t->segs[seg_idx];
    int gid = g_seg_gid_base[tensor_idx] + seg_idx;
    TileSlot * slot = NULL;
    ENGRAM_LOCK(&g_lock);
    if (!t->reg_base) {
        // Not registered yet (still loading): requeue at tail, worker backs off.
        g_seg_state[gid] = 1;
        ENGRAM_LOCK(&g_pf_lock);
        if (g_pf_count < PF_QUEUE_SIZE) {
            g_pf_queue[g_pf_tail] = gid;
            g_pf_tail = (g_pf_tail + 1) % PF_QUEUE_SIZE;
            g_pf_count++;
            PF_SIGNAL();
        } else {
            g_seg_state[gid] = 0;
        }
        ENGRAM_UNLOCK(&g_pf_lock);
        ENGRAM_UNLOCK(&g_lock);
        return 1;
    }
    int found = engram_hash_find(tensor_idx, seg_idx);
    if (found >= 0) {
        if (g_cache[found].data) g_seg_state[gid] = 3;
        ENGRAM_UNLOCK(&g_lock);
        return 0; // resident or in flight elsewhere
    }
    // Two-class eviction: expert tiles are sparse/re-routed per token, dense
    // tiles are swept every token -- always evict experts before dense.
    {
        TileSlot * best_exp = NULL, * best_any = NULL;
        uint64_t bs_exp = UINT64_MAX, bs_any = UINT64_MAX;
        for (int i = 0; i < g_nslots; i++) {
            if (!g_cache[i].used) { slot = &g_cache[i]; best_exp = best_any = NULL; break; }
            if (g_cache[i].pins == 0 && g_cache[i].data) {
                if (g_cache[i].stamp < bs_any) { bs_any = g_cache[i].stamp; best_any = &g_cache[i]; }
                if (g_tensors[g_cache[i].tensor_idx].is_expert && g_cache[i].stamp < bs_exp) { bs_exp = g_cache[i].stamp; best_exp = &g_cache[i]; }
            }
        }
        if (!slot) slot = best_exp ? best_exp : best_any;
    }
    if (!slot) { g_seg_state[gid] = 0; ENGRAM_UNLOCK(&g_lock); return 0; }
    if (slot->used) {
        __atomic_store_n(&slot->used, 0, __ATOMIC_RELEASE);
        __atomic_fetch_add(&slot->gen, 1, __ATOMIC_ACQ_REL);
        __atomic_thread_fence(__ATOMIC_ACQ_REL);
        if (__atomic_load_n(&slot->pins, __ATOMIC_ACQUIRE) != 0) {
            __atomic_store_n(&slot->used, 1, __ATOMIC_RELEASE);
            g_seg_state[gid] = 0;
            ENGRAM_UNLOCK(&g_lock);
            return 0;
        }
        engram_hash_remove((int) (slot - g_cache));
        free(slot->data);
        slot->data = NULL;
    }
    slot->used = 1; slot->tensor_idx = tensor_idx; slot->seg_idx = seg_idx;
    slot->elems = sg->seg_len; slot->pins = 0; slot->stamp = ++g_tick;
    engram_hash_insert((int) (slot - g_cache));
    g_seg_state[gid] = 2;
    ENGRAM_UNLOCK(&g_lock);

    uint16_t * buf = (uint16_t *) malloc((size_t) sg->seg_len * sizeof(uint16_t));
    if (!buf || decode_tile(t, sg, buf) != 0) {
        free(buf);
        ENGRAM_LOCK(&g_lock);
        if (slot->tensor_idx == tensor_idx && slot->seg_idx == seg_idx && !slot->data) {
            engram_hash_remove((int) (slot - g_cache));
            slot->used = 0; slot->pins = 0;
        }
        g_seg_state[gid] = 0;
        ENGRAM_UNLOCK(&g_lock);
        return 0;
    }
    ENGRAM_LOCK(&g_lock);
    if (slot->tensor_idx == tensor_idx && slot->seg_idx == seg_idx && slot->used) {
        slot->data = buf;
        engram_hash_insert((int) (slot - g_cache));
        if (gid >= 0) { g_seg_state[gid] = 3; g_decode_count++; }
        if (g_seg_hits) g_seg_hits[gid]++; // prefetch counts as a touch for hot-shadow scoring
        g_seg_state[gid] = 3;
    } else {
        free(buf);
        g_seg_state[gid] = 0;
    }
    ENGRAM_UNLOCK(&g_lock);
    return 0;
}

PF_THREAD_BODY(engram_worker_main) {
    (void) arg;
    for (;;) {
        ENGRAM_LOCK(&g_pf_lock);
        while (g_pf_count == 0) PF_WAIT();
        int gid = g_pf_queue[g_pf_head];
        g_pf_head = (g_pf_head + 1) % PF_QUEUE_SIZE;
        g_pf_count--;
        ENGRAM_UNLOCK(&g_pf_lock);
        // resolve gid -> (tensor, seg)
        int lo = 0, hi = g_ntensors - 1, tensor_idx = -1;
        while (lo <= hi) {
            int mid = (lo + hi) / 2;
            if (gid < g_seg_gid_base[mid]) hi = mid - 1;
            else if (gid >= g_seg_gid_base[mid] + g_tensors[mid].nseg) lo = mid + 1;
            else { tensor_idx = mid; break; }
        }
        if (tensor_idx < 0) continue;
        int seg_idx = gid - g_seg_gid_base[tensor_idx];
        ENGRAM_LOCK(&g_lock);
        if (g_seg_state[gid] != 1) { ENGRAM_UNLOCK(&g_lock); continue; } // acquired/decoded meanwhile
        g_seg_state[gid] = 2;
        ENGRAM_UNLOCK(&g_lock);
        if (engram_prefetch_tile(tensor_idx, seg_idx) == 1) {
#if defined(_WIN32)
            Sleep(10); // tensors still registering; avoid spin
#else
            usleep(10000);
#endif
        }
    }
#if defined(_WIN32)
    return 0;
#else
    return NULL;
#endif
}

void engram_start_workers(int nw) {
    for (int i = 0; i < nw; i++) {
#if defined(_WIN32)
        HANDLE h = CreateThread(NULL, 0, engram_worker_main, NULL, 0, NULL);
        if (h) CloseHandle(h);
#else
        pthread_t th;
        if (pthread_create(&th, NULL, engram_worker_main, NULL) == 0) pthread_detach(th);
#endif
    }
    // Launch prefetch: enqueue the full DENSE working set in file (layer)
    // order so workers decode ahead of the prompt sweep; experts are sparse
    // (routed per token) and stay demand+lookahead driven. Prefetching
    // experts too (KALEIDOSCOPE_ENGRAM_PREFETCH_ALL=1) wastes decode/CPU on
    // tiles a given prompt never routes to.
    {
        const char * e = getenv("KALEIDOSCOPE_ENGRAM_PREFETCH_ALL");
        int all = (e && e[0] == '1');
        ENGRAM_LOCK(&g_lock);
        for (int i = 0; i < g_ntensors; i++) {
            if (all || !g_tensors[i].is_expert) {
                for (int s = 0; s < g_tensors[i].nseg; s++) engram_enqueue_locked(i, s);
            } else {
                engram_enqueue_locked(i, 0);
                engram_enqueue_locked(i, 1);
            }
        }
        ENGRAM_UNLOCK(&g_lock);
    }
}

void engram_profile_dump(void) {
    if (!g_profile_path || !g_seg_hits) return;
    ENGRAM_LOCK(&g_lock);
    FILE * f = fopen(g_profile_path, "w");
    if (f) {
        for (int i = 0; i < g_ntensors; i++) {
            EngramTensor * t = &g_tensors[i];
            for (int s = 0; s < t->nseg; s++) {
                fprintf(f, "%s\t%d\t%lld\t%u\n", t->name, s, (long long) t->segs[s].seg_start,
                        g_seg_hits[g_seg_gid_base[i] + s]);
            }
        }
        fclose(f);
    }
    ENGRAM_UNLOCK(&g_lock);
}

static int * g_reg_order = NULL;      // tensor indices sorted by reg_base

static int cmp_reg_order(const void * a, const void * b) {
    const void * pa = g_tensors[*(const int *) a].reg_base;
    const void * pb = g_tensors[*(const int *) b].reg_base;
    if (pa < pb) return -1;
    if (pa > pb) return 1;
    return 0;
}

static void engram_ensure_sorted_locked(void) {
    if (!g_regs_dirty) return;
    if (!g_reg_order) g_reg_order = (int *) malloc((size_t) (g_ntensors > 0 ? g_ntensors : 1) * sizeof(int));
    int n = 0;
    for (int i = 0; i < g_ntensors; i++) if (g_tensors[i].reg_base) g_reg_order[n++] = i;
    qsort(g_reg_order, (size_t) n, sizeof(int), cmp_reg_order);
    g_regs_sorted = n;
    g_regs_dirty = 0;
}

// binary search regs for pointer p; returns tensor index or -1 (lock held)
static int engram_find_tensor_locked(const uint8_t * p) {
    engram_ensure_sorted_locked();
    int lo = 0, hi = g_regs_sorted;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        EngramTensor * t = &g_tensors[g_reg_order[mid]];
        const uint8_t * b = (const uint8_t *) t->reg_base;
        if (p < b) { hi = mid; }
        else if (p >= b + t->reg_span) { lo = mid + 1; }
        else { return g_reg_order[mid]; }
    }
    return -1;
}

typedef struct {
    TileSlot * slot;
    int        tensor_idx;
    int        seg_idx;
    int64_t    seg_start;
    int64_t    seg_len;
} EngramHint;
static _Thread_local EngramHint g_hint;

// Virtual-mode thread-local hint: last tensor resolved on this thread.
// Rows are served straight from the BF16 source file -- no lock, no copy.
typedef struct {
    const uint16_t * src;
    const uint8_t *  base;
    size_t           span;
    size_t           row_bytes;
    int64_t          ne0;
    int64_t          src_elems;
} EngramVHint;
static _Thread_local EngramVHint g_vhint;

const uint16_t * ggml_engram_acquire_row(const void * vx, int n) {
    if (!g_active) return NULL;
    const uint8_t * p = (const uint8_t *) vx;

    if (g_klsb) return klsb_materialize_row(p, n);

    if (g_virtual && g_vhint.src) {
        if (p >= g_vhint.base && p < g_vhint.base + g_vhint.span && n <= g_vhint.ne0) {
            const int64_t elem_off = ((int64_t) (p - g_vhint.base) / (int64_t) g_vhint.row_bytes) * g_vhint.ne0;
            if (elem_off + n <= g_vhint.src_elems) {
                return g_vhint.src + elem_off;
            }
        }
    }

    // lock-free hint fast path (generation-guarded pin)
    if (g_hint.slot && g_hint.slot->used) {
        TileSlot * sl = g_hint.slot;
        const int g1 = __atomic_load_n(&sl->gen, __ATOMIC_ACQUIRE);
        __atomic_fetch_add(&sl->pins, 1, __ATOMIC_ACQ_REL);
        const int ok = __atomic_load_n(&sl->used, __ATOMIC_ACQUIRE) && sl->data && sl->tensor_idx == g_hint.tensor_idx && sl->seg_idx == g_hint.seg_idx;
        const int g2 = __atomic_load_n(&sl->gen, __ATOMIC_ACQUIRE);
        if (ok && g1 == g2) {
            EngramTensor * t = &g_tensors[g_hint.tensor_idx];
            const int64_t row_idx = (int64_t) ((p - (const uint8_t *) t->reg_base) / t->reg_row_bytes);
            const int64_t elem_off = row_idx * t->reg_ne0;
            if (elem_off >= g_hint.seg_start && elem_off < g_hint.seg_start + g_hint.seg_len && n <= t->reg_ne0) {
                g_hint_hits++;
                return sl->data + (elem_off - g_hint.seg_start);
            }
        }
        __atomic_fetch_sub(&sl->pins, 1, __ATOMIC_ACQ_REL);
        g_hint.slot = NULL;
    }

retry_acquire:
    ;
    EngramTensor * t = NULL;
    int tensor_idx = -1, seg_idx = -1;
    int64_t elem_off = 0;
    TileSlot * slot = NULL;
    ENGRAM_LOCK(&g_lock);
    tensor_idx = engram_find_tensor_locked(p);
    if (tensor_idx < 0) {
        if (!g_virtual) { // virtual mode: silent NULL (BF16 wrapper falls back to stock)
            const EngramTensor * near_t = NULL;
            for (int i = 0; i < g_regs_sorted; i++) {
                EngramTensor * ct = &g_tensors[g_reg_order[i]];
                if (ct->reg_base && (const uint8_t *) ct->reg_base <= p) near_t = ct;
                else if (ct->reg_base && (const uint8_t *) ct->reg_base > p) break;
            }
            fprintf(stderr, "[engram] dbg: no tensor for vx=%p regs_sorted=%d first=%p last=%p near=%s span=%zu base=%p\n",
                    vx, g_regs_sorted,
                    g_regs_sorted ? g_tensors[g_reg_order[0]].reg_base : 0,
                    g_regs_sorted ? g_tensors[g_reg_order[g_regs_sorted - 1]].reg_base : 0,
                    near_t ? near_t->name : "(none)", near_t ? near_t->reg_span : (size_t) 0,
                    near_t ? near_t->reg_base : 0);
        }
        ENGRAM_UNLOCK(&g_lock); return NULL;
    }
    t = &g_tensors[tensor_idx];
    if (n > t->reg_ne0) { fprintf(stderr, "[engram] dbg: n=%d > ne0=%lld tensor=%s\n", n, (long long) t->reg_ne0, t->name); ENGRAM_UNLOCK(&g_lock); return NULL; }
    const int64_t row_idx = (int64_t) ((p - (const uint8_t *) t->reg_base) / t->reg_row_bytes);
    elem_off = row_idx * t->reg_ne0;
    if (g_virtual) {
        const uint16_t * vrow = NULL;
        if (t->src_base && elem_off + n <= t->src_elems) {
            vrow = t->src_base + elem_off;
            g_vhint.src = t->src_base;
            g_vhint.base = (const uint8_t *) t->reg_base;
            g_vhint.span = t->reg_span;
            g_vhint.row_bytes = t->reg_row_bytes;
            g_vhint.ne0 = t->reg_ne0;
            g_vhint.src_elems = t->src_elems;
        }
        ENGRAM_UNLOCK(&g_lock);
        if (!vrow) fprintf(stderr, "[engram] FATAL: virtual row unavailable tensor=%s elem=%lld n=%d\n", t->name, (long long) elem_off, n);
        return vrow;
    }
    // binary search segments by seg_start
    {
        int lo = 0, hi = t->nseg;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (elem_off < t->segs[mid].seg_start) hi = mid;
            else if (elem_off >= t->segs[mid].seg_start + t->segs[mid].seg_len) lo = mid + 1;
            else { seg_idx = mid; break; }
        }
    }
    if (seg_idx < 0) { fprintf(stderr, "[engram] dbg: no seg tensor=%s elem_off=%lld nseg=%d total=%lld n=%d\n", t->name, (long long) elem_off, t->nseg, (long long) t->total, n); ENGRAM_UNLOCK(&g_lock); return NULL; }
    EngramSeg * sg = &t->segs[seg_idx];
    const int gid = g_seg_hits ? g_seg_gid_base[tensor_idx] + seg_idx : -1;
    if (gid >= 0) g_seg_hits[gid]++;
    if (g_debug && (++g_acquire_count % 8192) == 0) {
        fprintf(stderr, "[engram-dbg] acquires=%llu hint_hits=%llu decodes=%llu queued=%d\n",
                (unsigned long long) g_acquire_count, (unsigned long long) g_hint_hits,
                (unsigned long long) g_decode_count, g_pf_count);
        fflush(stderr);
    }
    int found = engram_hash_find(tensor_idx, seg_idx);
    if (found >= 0) {
        slot = &g_cache[found];
        __atomic_fetch_add(&slot->pins, 1, __ATOMIC_ACQ_REL);
        slot->stamp = ++g_tick;
        const uint16_t * row = slot->data + (elem_off - sg->seg_start);
        g_hint.slot = slot; g_hint.tensor_idx = tensor_idx; g_hint.seg_idx = seg_idx;
        g_hint.seg_start = sg->seg_start; g_hint.seg_len = sg->seg_len;
        if (gid >= 0) { g_seg_state[gid] = 3; /* lookahead enqueued on miss path only (less lock nesting) */ }
        ENGRAM_UNLOCK(&g_lock);
        return row;
    }
    // another thread is decoding this tile: wait for it instead of duplicating work
    {
        int inflight = engram_hash_find(tensor_idx, seg_idx); // hash_find requires data; probe raw below
        (void) inflight;
        // raw probe: entry may exist with data==NULL (decode in flight)
        uint32_t h = engram_hash_key(tensor_idx, seg_idx) & (ENGRAM_HASH_SIZE - 1);
        int is_inflight = 0;
        for (int probe = 0; probe < ENGRAM_HASH_SIZE; probe++) {
            int v = g_slot_hash[(h + probe) & (ENGRAM_HASH_SIZE - 1)];
            if (v == 0) break;
            TileSlot * sl = &g_cache[v - 1];
            if (sl->used && sl->tensor_idx == tensor_idx && sl->seg_idx == seg_idx) {
                if (!sl->data) is_inflight = 1;
                break;
            }
        }
        if (is_inflight) {
            ENGRAM_UNLOCK(&g_lock);
#if defined(_WIN32)
            Sleep(1);
#else
            usleep(1000);
#endif
            goto retry_acquire;
        }
    }
    // reserve a slot for decode (evict LRU unpinned, or first free)
    // Two-class eviction: expert tiles are sparse/re-routed per token, dense
    // tiles are swept every token -- always evict experts before dense.
    {
        TileSlot * best_exp = NULL, * best_any = NULL;
        uint64_t bs_exp = UINT64_MAX, bs_any = UINT64_MAX;
        for (int i = 0; i < g_nslots; i++) {
            if (!g_cache[i].used) { slot = &g_cache[i]; best_exp = best_any = NULL; break; }
            if (g_cache[i].pins == 0 && g_cache[i].data) {
                if (g_cache[i].stamp < bs_any) { bs_any = g_cache[i].stamp; best_any = &g_cache[i]; }
                if (g_tensors[g_cache[i].tensor_idx].is_expert && g_cache[i].stamp < bs_exp) { bs_exp = g_cache[i].stamp; best_exp = &g_cache[i]; }
            }
        }
        if (!slot) slot = best_exp ? best_exp : best_any;
    }
    if (slot && slot->used) {
        // Invalidate first (used=0, gen++), then re-check pins before
        // freeing. A hint reader that passed its generation recheck has
        // already incremented pins before the recheck, so the pins load
        // here observes it and we must not free.
        __atomic_store_n(&slot->used, 0, __ATOMIC_RELEASE);
        __atomic_fetch_add(&slot->gen, 1, __ATOMIC_ACQ_REL);
        __atomic_thread_fence(__ATOMIC_ACQ_REL);
        if (__atomic_load_n(&slot->pins, __ATOMIC_ACQUIRE) == 0) {
            engram_hash_remove((int) (slot - g_cache));
            free(slot->data);
            slot->data = NULL;
        } else {
            __atomic_store_n(&slot->used, 1, __ATOMIC_RELEASE);
            slot = NULL; // pinned meanwhile; decode uncached below
        }
    }
    if (slot) {
        slot->used = 1; slot->tensor_idx = tensor_idx; slot->seg_idx = seg_idx;
        slot->elems = sg->seg_len; slot->pins = 1; slot->stamp = ++g_tick;
        engram_hash_insert((int) (slot - g_cache)); // publish reservation for waiters
    }
    if (gid >= 0) { g_seg_state[gid] = 2; engram_lookahead_locked(tensor_idx, seg_idx); }
    ENGRAM_UNLOCK(&g_lock);

    uint16_t * buf = (uint16_t *) malloc((size_t) sg->seg_len * sizeof(uint16_t));
    if (!buf) return NULL;
    if (decode_tile(t, sg, buf) != 0) {
        fprintf(stderr, "[engram] tile decode failed for %s seg %d\n", t->name, seg_idx);
        free(buf);
        if (slot) {
            ENGRAM_LOCK(&g_lock);
            if (slot->tensor_idx == tensor_idx && slot->seg_idx == seg_idx && !slot->data) {
                engram_hash_remove((int) (slot - g_cache));
                slot->used = 0; slot->pins = 0;
            }
            if (gid >= 0) g_seg_state[gid] = 0;
            ENGRAM_UNLOCK(&g_lock);
        }
        return NULL;
    }
    if (slot) {
        ENGRAM_LOCK(&g_lock);
        if (slot->data && slot->tensor_idx == tensor_idx && slot->seg_idx == seg_idx) {
            __atomic_fetch_add(&slot->pins, 1, __ATOMIC_ACQ_REL);
            slot->stamp = ++g_tick;
            const uint16_t * row = slot->data + (elem_off - sg->seg_start);
            g_hint.slot = slot; g_hint.tensor_idx = tensor_idx; g_hint.seg_idx = seg_idx;
            g_hint.seg_start = sg->seg_start; g_hint.seg_len = sg->seg_len;
            ENGRAM_UNLOCK(&g_lock);
            free(buf);
            return row;
        }
        slot->data = buf;
        engram_hash_insert((int) (slot - g_cache));
        if (gid >= 0) { g_seg_state[gid] = 3; g_decode_count++; }
        const uint16_t * row = buf + (elem_off - sg->seg_start);
        g_hint.slot = slot; g_hint.tensor_idx = tensor_idx; g_hint.seg_idx = seg_idx;
        g_hint.seg_start = sg->seg_start; g_hint.seg_len = sg->seg_len;
        ENGRAM_UNLOCK(&g_lock);
        return row;
    }
    // no slot available (all pinned): return uncached tile slice.
    // (release_row cannot free an interior pointer; acceptable rare leak.)
    if (gid >= 0) { ENGRAM_LOCK(&g_lock); g_seg_state[gid] = 3; ENGRAM_UNLOCK(&g_lock); }
    return buf + (elem_off - sg->seg_start);
}

void ggml_engram_release_row(const uint16_t * p) {
    if (!p) return;
    if (g_klsb) return; // thread-local scratch buffer; nothing to unpin
    if (g_hint.slot && g_hint.slot->data && p >= g_hint.slot->data && p < g_hint.slot->data + g_hint.slot->elems) {
        __atomic_store_n(&g_hint.slot->stamp, __atomic_fetch_add(&g_tick, 1, __ATOMIC_RELAXED) + 1, __ATOMIC_RELAXED);
        __atomic_fetch_sub(&g_hint.slot->pins, 1, __ATOMIC_ACQ_REL);
        return;
    }
    ENGRAM_LOCK(&g_lock);
    for (int i = 0; i < g_nslots; i++) {
        TileSlot * sl = &g_cache[i];
        if (sl->used && sl->data && p >= sl->data && p < sl->data + sl->elems) {
            if (sl->pins > 0) sl->pins--;
            ENGRAM_UNLOCK(&g_lock);
            return;
        }
    }
    ENGRAM_UNLOCK(&g_lock);
}

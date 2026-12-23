/* engram_klsb_msvc.c — MSVC/CUDA builds only.
 *
 * Real KLSB (structural-bounce) CPU support for the GPU build so that
 * Q4_0 tensors left resident on the CPU still reconstruct bit-exactly
 * (fused AVX2 kernel in quants.c reads these LUTs + views; get_rows
 * materializes via klsb_decode_range). The KAL7 tile decoders, virtual
 * mode, prefetch scheduler and segment cache stay inactive (they need
 * GCC-only baseline; unused on this path).
 *
 * No atomics: the registry is built at load before worker threads start;
 * lookups use a per-thread hint (read-only afterwards).
 */
#include "engram.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

typedef struct {
    char     * name;
    const uint8_t  * reg_base;
    int64_t    reg_ne0;
    size_t     reg_row_bytes;
    size_t     reg_span;
    const uint8_t  * klsb_rec;
    const uint8_t  * klsb_idx;   // raw index bytes: idx_width per block, LE
    uint64_t   klsb_rec_bytes;
    int64_t    klsb_nelems;
    uint8_t    klsb_idx_width;
    uint8_t    klsb_version;
    uint8_t    klsb_flags;
    int        is_expert;
    int        used;
} KlTensor;

static KlTensor * g_t = NULL;
static int        g_nt = 0;
static int        g_cap = 0;
static int        g_active = 0;
static size_t     g_sidecar_size = 0;

static const uint8_t * g_lut_lo = NULL;
static const uint8_t * g_lut_hi = NULL;
static const uint8_t * g_onehot = NULL;

static uint8_t g_lut_lo_buf[65536 * 16];
static uint8_t g_lut_hi_buf[65536 * 16];
static uint8_t g_onehot_buf[16 * 32];

static float kl_half_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000)) << 16;
    uint32_t exp = (h >> 10) & 0x1F, mant = h & 0x3FF, bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else { exp = 1; while (!(mant & 0x400)) { mant <<= 1; exp--; } mant &= 0x3FF;
               bits = sign | ((exp + 112) << 23) | (mant << 13); }
    } else if (exp == 31) bits = sign | 0x7F800000u | (mant << 13);
    else bits = sign | ((exp + 112) << 23) | (mant << 13);
    float f; memcpy(&f, &bits, 4); return f;
}
static uint32_t kl_bf16_ceil_f32(uint32_t u) {
    uint32_t sign = u & 0x80000000u, mag = u & 0x7FFFFFFFu;
    uint32_t bump = (!sign && (mag & 0xFFFFu)) ? 0x10000u : 0u;
    return ((mag & 0xFFFF0000u) + bump) | sign;
}

static void * map_ro(const char * path, size_t * out_size) {
#if defined(_WIN32)
    HANDLE hf = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hf == INVALID_HANDLE_VALUE) return NULL;
    LARGE_INTEGER sz; if (!GetFileSizeEx(hf, &sz)) { CloseHandle(hf); return NULL; }
    *out_size = (size_t) sz.QuadPart;
    HANDLE hm = CreateFileMappingA(hf, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!hm) { CloseHandle(hf); return NULL; }
    void * base = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(hm); CloseHandle(hf);
    return base;
#else
    (void) path; (void) out_size; return NULL;
#endif
}

static KlTensor * find_by_name(const char * name) {
    for (int i = 0; i < g_nt; i++)
        if (g_t[i].used && strcmp(g_t[i].name, name) == 0) return &g_t[i];
    return NULL;
}

int ggml_engram_init_klsb(const char * klsb_path) {
    if (g_active) return 0;
    if (!klsb_path) return -1;
    size_t size = 0;
    void * base = map_ro(klsb_path, &size);
    if (!base || size < 20) return -1;
    const uint8_t * p = (const uint8_t *) base, * end = p + size;
    if (memcmp(p, "KLSB", 4) != 0) return -1;
    uint32_t ver, nent; memcpy(&ver, p + 4, 4); memcpy(&nent, p + 8, 4);
    if (ver != KLSB_VER_V2 && ver != KLSB_VER_V4 && ver != KLSB_VER_V6) {
        fprintf(stderr, "[engram] klsb: unsupported version %u (need 2, 4 or 6)\n", ver);
        return -1;
    }
    const uint8_t * cur = p + 20;
    for (uint32_t i = 0; i < nent; i++) {
        if (cur + 12 > end) return -1;
        uint16_t nl; uint8_t nd, fl;
        memcpy(&nl, cur, 2); memcpy(&nd, cur + 2, 1); memcpy(&fl, cur + 3, 1); cur += 4;
        (void) fl; // entry flags byte is ignored (the f3 word carries the flags)
        if (nd > 8) return -1;
        if (cur + 8 + 8 * (size_t) nd + 48 + nl > end) return -1;
        uint64_t ne; memcpy(&ne, cur, 8); cur += 8;
        uint64_t dims[8] = {0};
        memcpy(dims, cur, 8 * (size_t) nd); cur += 8 * nd;
        uint64_t f6[6]; memcpy(f6, cur, 48); cur += 48;
        const uint64_t rec = f6[0], idx = f6[1], rec_bytes = f6[4];
        uint64_t idx_width = 8, flags = 0;
        if (ver == KLSB_VER_V2) {
            if (f6[2] != 0 || f6[3] != 0) return -1;
        } else {
            idx_width = f6[2];
            flags = f6[3];
            if (idx_width != 4 && idx_width != 8) return -1;
            if (flags & ~(uint64_t)(KLSB_FLAG_BITMAP_MODE | KLSB_FLAG_COMPACT_POOL | KLSB_FLAG_QWIDTH)) return -1;
            if (ver == KLSB_VER_V6) {
                if ((flags & KLSB_FLAG_QWIDTH) == 0 || (flags & KLSB_FLAG_COMPACT_POOL) == 0 ||
                    (flags & KLSB_FLAG_BITMAP_MODE) != 0) return -1;
            } else if (flags & KLSB_FLAG_QWIDTH) return -1;
            if (idx_width == 4 && rec_bytes > 0xFFFFFFFFull) return -1;
        }
        if (ne % 32 != 0) return -1;
        if (nd >= 1 && dims[0] % 32 != 0) return -1;
        uint64_t prod = 1;
        for (uint8_t di = 0; di < nd; di++) {
            if (dims[di] != 0 && prod > UINT64_MAX / dims[di]) return -1;
            prod *= dims[di];
        }
        if (prod != ne) return -1;
        int64_t nblocks = (int64_t)((ne + 255) / 256);
        if (rec > size || rec_bytes > (uint64_t) size - rec) return -1;
        if (idx > size || (uint64_t) nblocks * idx_width > (uint64_t) size - idx) return -1;
        char * name = (char *) malloc((size_t) nl + 1);
        if (!name) return -1;
        memcpy(name, cur, nl); name[nl] = 0; cur += nl;
        if (g_nt >= g_cap) {
            g_cap = g_cap ? g_cap * 2 : 1024;
            g_t = (KlTensor *) realloc(g_t, (size_t) g_cap * sizeof(KlTensor));
            if (!g_t) { free(name); return -1; }
        }
        KlTensor * t = &g_t[g_nt++];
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
        t->used = 1;
    }
    if (g_nt == 0) return -1;
    /* anchor-bit LUTs (same layout the fused kernel gathers) */
    for (uint32_t db = 0; db < 65536; db++) {
        float d = kl_half_to_f32((uint16_t) db);
        for (int qq = 0; qq < 16; qq++) {
            float lo_f = ((float)(qq - 8) - 0.5f) * d;
            uint32_t lb; memcpy(&lb, &lo_f, 4);
            uint16_t ab = (uint16_t)(kl_bf16_ceil_f32(lb) >> 16);
            g_lut_lo_buf[(db << 4) + qq] = (uint8_t)(ab & 0xFF);
            g_lut_hi_buf[(db << 4) + qq] = (uint8_t)(ab >> 8);
        }
    }
    memset(g_onehot_buf, 0, sizeof(g_onehot_buf));
    for (int lane = 0; lane < 16; lane++) {
        g_onehot_buf[lane * 32 + 2 * lane] = 0xFF;
        g_onehot_buf[lane * 32 + 2 * lane + 1] = 0xFF;
    }
    g_lut_lo = g_lut_lo_buf; g_lut_hi = g_lut_hi_buf; g_onehot = g_onehot_buf;
    g_sidecar_size = size;
    g_active = 1;
    fprintf(stderr, "[engram] klsb(msvc) active: %d tensors\n", g_nt);
    return 0;
}

void ggml_engram_register(const void * base, const char * name, int64_t ne0, size_t row_bytes, size_t span) {
    if (!g_active) return;
    KlTensor * t = name ? find_by_name(name) : NULL;
    if (!t) return;
    t->reg_base = (const uint8_t *) base;
    t->reg_ne0 = ne0;
    t->reg_row_bytes = row_bytes;
    t->reg_span = span;
}

const uint8_t * ggml_klsb_ll_lut(void)    { return g_lut_lo; }
const uint8_t * ggml_klsb_ll_lut_hi(void) { return g_lut_hi; }
const uint8_t * ggml_klsb_onehot(void)    { return g_onehot; }

typedef struct {
    const uint8_t * base;
    size_t span;
    size_t row_bytes;
    ggml_klsb_view v;
} Hint;
static __declspec(thread) Hint g_hint;

int ggml_klsb_lookup(const void * vx, ggml_klsb_view * out, int64_t * row_out) {
    if (!g_active || !vx) return 0;
    const uint8_t * p = (const uint8_t *) vx;
    if (g_hint.base && p >= g_hint.base && p < g_hint.base + g_hint.span) {
        int64_t row = (int64_t)((p - g_hint.base) / g_hint.row_bytes);
        if (p != g_hint.base + (size_t) row * g_hint.row_bytes) return 0;
        *out = g_hint.v; *row_out = row;
        return 1;
    }
    for (int i = 0; i < g_nt; i++) {
        KlTensor * t = &g_t[i];
        if (!t->used || !t->reg_base) continue;
        if (p < t->reg_base || p >= t->reg_base + t->reg_span) continue;
        int64_t row = (int64_t)((p - t->reg_base) / t->reg_row_bytes);
        if (p != t->reg_base + (size_t) row * t->reg_row_bytes) return 0;
        ggml_klsb_view v;
        v.rec = t->klsb_rec; v.idx = t->klsb_idx; v.qbase = t->reg_base;
        v.ne0 = t->reg_ne0; v.nelems = t->klsb_nelems;
        v.rec_bytes = t->klsb_rec_bytes;
        v.idx_width = t->klsb_idx_width; v.version = t->klsb_version; v.flags = t->klsb_flags;
        v.elem0_base = 0; v.seg = NULL;
        g_hint.base = t->reg_base; g_hint.span = t->reg_span;
        g_hint.row_bytes = t->reg_row_bytes; g_hint.v = v;
        *out = v; *row_out = row;
        return 1;
    }
    return 0;
}

void klsb_decode_range(const ggml_klsb_view * v, int64_t elem0, int n, uint16_t * out);

static __declspec(thread) uint16_t * g_rowbuf = NULL;
static __declspec(thread) size_t     g_rowcap = 0;

const uint16_t * ggml_engram_acquire_row(const void * vx, int n) {
    ggml_klsb_view v; int64_t row;
    if (!ggml_klsb_lookup(vx, &v, &row)) return NULL;
    if (n < 0 || n > v.ne0) return NULL;
    if ((size_t) n > g_rowcap) {
        uint16_t * nb = (uint16_t *) realloc(g_rowbuf, (size_t) n * sizeof(uint16_t));
        if (!nb) return NULL;
        g_rowbuf = nb; g_rowcap = (size_t) n;
    }
    klsb_decode_range(&v, row * v.ne0, n, g_rowbuf);
    return g_rowbuf;
}
void ggml_engram_release_row(const uint16_t * p) { (void) p; }
void ggml_klsb_release_view(ggml_klsb_view * v)  { (void) v; }

int ggml_engram_active(void) { return g_active; } /* disables tiled/repack paths */
int ggml_engram_has_virtual_tensor(const void * v) { (void) v; return 0; }
int ggml_engram_is_virtual_name(const char * n)    { (void) n; return 0; }
int ggml_engram_init(const char * p)               { (void) p; return -1; }
int ggml_engram_init_virtual(const char * a, const char * b) { (void) a; (void) b; return -1; }

/* kaleido_accel decoders (KAL7 path) unused here */
int decode_kq48_chunk(void * br, const uint16_t * predbits, const double * d4per32,
                      const uint8_t * q4s, uint16_t * d8bits_out, int32_t * q8_out,
                      int64_t n, int32_t B) {
    (void) br; (void) predbits; (void) d4per32; (void) q4s;
    (void) d8bits_out; (void) q8_out; (void) n; (void) B; return -1;
}
int decode_kal4_chunk(void * br, const uint16_t * d8bits, const int32_t * q8,
                      uint16_t * out_bf16, int64_t n, int32_t B) {
    (void) br; (void) d8bits; (void) q8; (void) out_bf16; (void) n; (void) B; return -1;
}

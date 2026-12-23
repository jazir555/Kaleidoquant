#pragma once

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

// Kaleidoscope engram runtime: run a Q4_0 GGUF directly while reading
// exact-BF16 corrections from a KAL7 sidecar on demand (tile cache).
// Activated via ggml_engram_activate() from the model loader when
// KALEIDOSCOPE_ENGRAM=<sidecar.kal7> is set.  When active, Q4_0
// vec_dot reconstructs exact BF16 rows from (Q4 block + sidecar tile)
// and accumulates with the stock BF16 kernel: token-identical to
// running the original BF16 file, with no upfront decompression.

int  ggml_engram_activate(const char * kal_path);   // 0 ok, -1 fail (inactive)
int  ggml_engram_init_klsb(const char * klsb_path); // structural bounce sidecar (.klsb)
int  ggml_engram_activate_klsb(const char * klsb_path);
int  ggml_engram_init_virtual(const char * bf16_path, const char * map_str);
int  ggml_engram_has_virtual_tensor(const void * vx); // 1 if vx belongs to a virtualized tensor
int  ggml_engram_is_virtual_name(const char * name);  // 1 if name is virtualized
int  ggml_engram_activate_virtual(const char * bf16_path, const char * map_str);
int  ggml_engram_active(void);
void ggml_engram_register(const void * base, const char * name, int64_t ne0, size_t row_bytes, size_t span_bytes);

// Returns pinned exact BF16 row bits for the Q4 row at `vx` (n elems),
// or NULL if not engram-backed.  Pair with ggml_engram_release_row().
const uint16_t * ggml_engram_acquire_row(const void * vx, int n);
void             ggml_engram_release_row(const uint16_t * p);

// .klsb structural-bounce view of one GGUF tensor (pointers into the
// sidecar mapping).  Used by the fused vec_dot kernel in quants.c.
// v2 layout: one record stream per tensor; record[b] at rec + idx[b] is
// [escape bitmap 32 B | lo offset bytes 256 B | absolute BF16 pool u16s].
// v4/v6 records are variable length; resolve the span with rec_bytes and
// idx_width (see klsb_decode_range in quants.c).
#define KLSB_VER_V2 2
#define KLSB_VER_V4 4
#define KLSB_VER_V6 6

#define KLSB_FLAG_BITMAP_MODE  0x1
#define KLSB_FLAG_COMPACT_POOL 0x2
#define KLSB_FLAG_QWIDTH       0x4

typedef struct {
    const uint8_t  * rec;    // interleaved per-256-block records
    const uint8_t  * idx;    // per-block byte offsets into rec stream,
                             // idx_width bytes LE each (never cast to u64*)
    const uint8_t  * qbase;  // tensor Q4_0 data base (registered reg_base)
    int64_t ne0;             // row length (elements)
    int64_t nelems;          // total elements
    uint64_t rec_bytes;      // record-stream length (tensor rec_bytes, or the
                             // segment record length for segment-cache views)
    int64_t elem0_base;      // segment cache: global elem offset of this view's
                             // rec/idx/qbase origin (0 for tensor views)
    uint8_t idx_width;       // 4 or 8 (segment views widen to 8)
    uint8_t version;         // KLSB_VER_*
    uint8_t flags;           // KLSB_FLAG_*
    void * seg;              // pinned cache segment (release via release_view)
} ggml_klsb_view;

// Width-aware index read: raw index bytes are u32 or u64 little-endian.
static inline uint64_t ggml_klsb_read_idx(const ggml_klsb_view * v, int64_t blk) {
    const uint8_t * p = v->idx + (size_t) blk * v->idx_width;
    if (v->idx_width == 4) {
        uint32_t u;
        memcpy(&u, p, sizeof(u));
        return u;
    }
    uint64_t u;
    memcpy(&u, p, sizeof(u));
    return u;
}

// Release a view's pinned segment (no-op if none). Callers that obtained a
// view from ggml_klsb_lookup must call this when done with the view.
void ggml_klsb_release_view(ggml_klsb_view * v);

// Resolve the .klsb entry covering Q4 row pointer `vx`.  Returns 1 on hit
// (fills *out and *row_out with the row index), 0 on miss.
int ggml_klsb_lookup(const void * vx, ggml_klsb_view * out, int64_t * row_out);

// Global lex-anchor LUTs (65536 scales x 16 q values), built at activation.
// Split byte tables: lo bytes and hi bytes of the i16 lex anchor.
const uint8_t * ggml_klsb_ll_lut(void);
const uint8_t * ggml_klsb_ll_lut_hi(void);

// One-hot blend masks for escape patching: [lane 0..15][32 bytes], entry has
// 0xFF at bytes 2*lane, 2*lane+1 and 0 elsewhere (blendv_epi8 masks).
const uint8_t * ggml_klsb_onehot(void);

#ifdef __cplusplus
}
#endif

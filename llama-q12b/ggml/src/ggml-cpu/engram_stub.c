/* engram_stub.c — MSVC/CUDA builds only.
 *
 * The exact (bit-for-bit) runtime — KLSB sidecar + KAL7 engram tiles +
 * the kaleido_accel decoders — is GCC/Clang-only (uses __int128 and
 * __atomic_* builtins) and is built into the MinGW CPU binary. The CUDA
 * build compiles this stub instead so the ggml-cpu backend links while
 * the exact path is simply inactive (env vars ignored). GPU offload of
 * Q4_0/other types proceeds through the normal CUDA backend.
 */
#include "engram.h"
#include <stddef.h>

/* ggml-cpu.c defines ggml_engram_activate / _activate_klsb /
 * _activate_virtual as wrappers; only the init/query entry points live here. */
int  ggml_engram_init(const char * p)                { (void) p; return -1; }
int  ggml_engram_init_klsb(const char * p)           { (void) p; return -1; }
int  ggml_engram_init_virtual(const char * a, const char * b) { (void) a; (void) b; return -1; }
int  ggml_engram_has_virtual_tensor(const void * v)  { (void) v; return 0; }
int  ggml_engram_is_virtual_name(const char * n)     { (void) n; return 0; }
int  ggml_engram_active(void)                        { return 0; }
void ggml_engram_register(const void * b, const char * n, int64_t ne0, size_t rb, size_t sp) {
    (void) b; (void) n; (void) ne0; (void) rb; (void) sp;
}
const uint16_t * ggml_engram_acquire_row(const void * vx, int n) { (void) vx; (void) n; return NULL; }
void             ggml_engram_release_row(const uint16_t * p)     { (void) p; }

int ggml_klsb_lookup(const void * vx, ggml_klsb_view * out, int64_t * row_out) {
    (void) vx; (void) out; (void) row_out; return 0;
}
const uint8_t * ggml_klsb_ll_lut(void)    { return NULL; }
const uint8_t * ggml_klsb_ll_lut_hi(void) { return NULL; }
const uint8_t * ggml_klsb_onehot(void)    { return NULL; }
void ggml_klsb_release_view(ggml_klsb_view * v) { (void) v; }

/* kaleido_accel.c entry points referenced by engram.c (unused here). */
int decode_kq48_chunk(void * br, const uint16_t * predbits, const double * d4per32,
                      const uint8_t * q4s, uint16_t * d8bits_out, int32_t * q8_out,
                      int64_t n, int32_t B) {
    (void) br; (void) predbits; (void) d4per32; (void) q4s;
    (void) d8bits_out; (void) q8_out; (void) n; (void) B;
    return -1;
}
int decode_kal4_chunk(void * br, const uint16_t * d8bits, const int32_t * q8,
                      uint16_t * out_bf16, int64_t n, int32_t B) {
    (void) br; (void) d8bits; (void) q8; (void) out_bf16; (void) n; (void) B;
    return -1;
}

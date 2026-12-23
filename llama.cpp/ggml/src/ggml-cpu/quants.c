#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

#include "ggml-cpu-impl.h"
#include "simd-mappings.h"
#include "vec.h"
#include "ggml-quants.h"
#include "quants.h"

#include "arch-fallback.h"

#include <string.h>
#include <assert.h>
#include <float.h>
#include <stdlib.h> // for qsort
#include <stdio.h>  // for GGML_ASSERT

#if defined(_MSC_VER)
#include <intrin.h>
static __inline int kaleido_msvc_clz32(unsigned int x) {
    unsigned long i;
    _BitScanReverse(&i, x);   // caller guarantees x != 0
    return 31 - (int) i;
}
#define __builtin_clz(x) kaleido_msvc_clz32((unsigned int)(x))
#endif

#define GROUP_MAX_EPS 1e-15f
#define GROUP_MAX_EPS_IQ3_XXS 1e-8f
#define GROUP_MAX_EPS_IQ2_S 1e-8f
#define GROUP_MAX_EPS_IQ1_M 1e-7f
#define GROUP_MAX_EPS_IQ1_S 1e-12f

#define UNUSED GGML_UNUSED

void quantize_row_q1_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q1_0_ref(x, y, k);
}

void quantize_row_q2_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q2_0_ref(x, y, k);
}

void quantize_row_q12h(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q12h_ref(x, y, k);
}

void quantize_row_q11b(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q11b_ref(x, y, k);
}

void quantize_row_q12kv(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q12kv_ref(x, y, k);
}

void quantize_row_q4_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q4_0_ref(x, y, k);
}

void quantize_row_q4_1(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q4_1_ref(x, y, k);
}

void quantize_row_q5_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q5_0_ref(x, y, k);
}

void quantize_row_q5_1(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q5_1_ref(x, y, k);
}

void quantize_row_q8_0_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q8_0_ref(x, y, k);
}

void quantize_row_q8_1_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q8_1_ref(x, y, k);
}

void quantize_row_mxfp4(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_mxfp4_ref(x, y, k);
}

void quantize_row_nvfp4(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_nvfp4_ref(x, y, k);
}

void quantize_row_f8_e4m3(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_f8_e4m3_ref(x, y, k);
}

//
// 2-6 bit quantization in super-blocks
//

//========================- 2-bit (de)-quantization

void quantize_row_q2_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    quantize_row_q2_K_ref(x, vy, k);
}

//========================= 3-bit (de)-quantization

void quantize_row_q3_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    quantize_row_q3_K_ref(x, vy, k);
}

// ====================== 4-bit (de)-quantization

void quantize_row_q4_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    block_q4_K * GGML_RESTRICT y = vy;
    quantize_row_q4_K_ref(x, y, k);
}

// ====================== 5-bit (de)-quantization

void quantize_row_q5_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    block_q5_K * GGML_RESTRICT y = vy;
    quantize_row_q5_K_ref(x, y, k);
}

// ====================== 6-bit (de)-quantization

void quantize_row_q6_K(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    block_q6_K * GGML_RESTRICT y = vy;
    quantize_row_q6_K_ref(x, y, k);
}

// ====================== Ternary (de)-quantization (BitNet b1.58 and TriLMs)

void quantize_row_tq1_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    block_tq1_0 * GGML_RESTRICT y = vy;
    quantize_row_tq1_0_ref(x, y, k);
}

void quantize_row_tq2_0(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    assert(k % QK_K == 0);
    block_tq2_0 * GGML_RESTRICT y = vy;
    quantize_row_tq2_0_ref(x, y, k);
}

//===================================== Q8_K ==============================================

void quantize_row_q8_K_generic(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    quantize_row_q8_K_ref(x, y, k);
}

//===================================== Dot products =================================

void ggml_vec_dot_q1_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK1_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q1_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    float sumf = 0.0;

    for (int i = 0; i < nb; i++) {
        const float d0 = GGML_CPU_FP16_TO_FP32(x[i].d);

        float sumi = 0.0f;

        for (int k = 0; k < 4; k++) {
            const block_q8_0 * GGML_RESTRICT yb = &y[i * 4 + k];
            const float d1 = GGML_CPU_FP16_TO_FP32(yb->d);
            int sumi_block = 0;

            const uint8_t * GGML_RESTRICT bits = &x[i].qs[k * 4];
            const int8_t  * GGML_RESTRICT qy   = yb->qs;

            for (int b = 0; b < 4; ++b, qy += 8) {
                const unsigned mask = bits[b];
                sumi_block += ((mask & 0x01) ? qy[0] : -qy[0])
                           +  ((mask & 0x02) ? qy[1] : -qy[1])
                           +  ((mask & 0x04) ? qy[2] : -qy[2])
                           +  ((mask & 0x08) ? qy[3] : -qy[3])
                           +  ((mask & 0x10) ? qy[4] : -qy[4])
                           +  ((mask & 0x20) ? qy[5] : -qy[5])
                           +  ((mask & 0x40) ? qy[6] : -qy[6])
                           +  ((mask & 0x80) ? qy[7] : -qy[7]);
            }

            sumi += d1 * sumi_block;
        }

        sumf += d0 * sumi;
    }

    *s = sumf;
}

// Q12H x BF16: vec_dot_type is BF16, so src1 activations arrive BF16-rounded
// exactly as in the stock BF16-weight path.
#if defined(__AVX2__)
// Fused single-pass kernel (optimized): vectorized unpack (same code as the
// scratch dequantizer) feeding FMA directly -- no scratch round-trip.
// Accumulation replicates ggml_vec_dot_bf16's AVX2 path exactly (c1..c4 over
// 32-wide groups, mul+add, same reduction) with weights unpacked on the fly
// to exact BF16 bits -- bit-identical results.
#include <immintrin.h>
void ggml_vec_dot_q12h_f32(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK12H;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q12h * GGML_RESTRICT x = vx;
    const ggml_bf16_t * GGML_RESTRICT y = (const ggml_bf16_t *) vy;

#define Q12H_LOAD8(p) _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(p))), 16))

    __m256 c1 = _mm256_setzero_ps();
    __m256 c2 = _mm256_setzero_ps();
    __m256 c3 = _mm256_setzero_ps();
    __m256 c4 = _mm256_setzero_ps();

    const __m128i dup_shuf0 = _mm_setr_epi8(0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7);
    const __m256i mask_lo = _mm256_setr_epi16(0x000F,0,0x000F,0,0x000F,0,0x000F,0,0x000F,0,0x000F,0,0x000F,0,0x000F,0);
    const __m256i mask_hi = _mm256_setr_epi16(0,0x000F,0,0x000F,0,0x000F,0,0x000F,0,0x000F,0,0x000F,0,0x000F,0,0x000F);
    const __m256i sign_bit = _mm256_set1_epi16((short) 0x0080);
    const __m256i mant_m   = _mm256_set1_epi16(0x007F);
    const __m256i mask_ff  = _mm256_set1_epi16(0x00FF);

    for (int i = 0; i < nb; i++) {
        const uint8_t * GGML_RESTRICT sm  = x[i].sm;
        const uint8_t * GGML_RESTRICT nib = x[i].nib;
        const int shift = (x[i].lut[0] == Q12H_MODE_SHIFT);
        const __m256i v_base = _mm256_set1_epi16((short) x[i].lut[1]);
        const __m128i lut128 = _mm_loadu_si128((const __m128i *) x[i].lut);
        const __m256i tbl = _mm256_set_m128i(lut128, lut128);
        // exception slots (LUT mode; all 0xFF in shift mode)
        uint8_t  epos_[4];
        uint16_t eval_[4];
        int nexc = 0;
        if (!shift) {
            for (int t = 0; t < 4; t++) {
                if (x[i].epos[t] == 0xFF) break;
                epos_[nexc] = x[i].epos[t];
                eval_[nexc] = x[i].eval[t];
                nexc++;
            }
        }
        for (int gb = 0; gb < qk; gb += 32) {
            const int gi = i * qk + gb;
            for (int half = 0; half < 2; half++) {
                const int j = gb + half * 16;
                const __m256i sm16 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *) (sm + j)));
                const __m256i nib_dup = _mm256_cvtepu8_epi16(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i *) (nib + (j >> 1))), dup_shuf0));
                const __m256i nib16 = _mm256_or_si256(_mm256_and_si256(nib_dup, mask_lo),
                                                      _mm256_and_si256(_mm256_srli_epi16(nib_dup, 4), mask_hi));
                __m256i exp16;
                if (shift) {
                    exp16 = _mm256_add_epi16(nib16, v_base);
                } else {
                    exp16 = _mm256_and_si256(_mm256_shuffle_epi8(tbl, nib16), mask_ff);
                }
                __m256i bits = _mm256_or_si256(
                    _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(sm16, sign_bit), 8),
                                    _mm256_slli_epi16(exp16, 7)),
                    _mm256_and_si256(sm16, mant_m));
                if (nexc) {
                    uint16_t tmp16[16];
                    _mm256_storeu_si256((__m256i *) tmp16, bits);
                    for (int t = 0; t < nexc; t++) {
                        if (epos_[t] >= j && epos_[t] < j + 16) {
                            tmp16[epos_[t] - j] = eval_[t];
                        }
                    }
                    bits = _mm256_loadu_si256((const __m256i *) tmp16);
                }
                const __m128i lo128 = _mm256_castsi256_si128(bits);
                const __m128i hi128 = _mm256_extracti128_si256(bits, 1);
                const __m256 xv0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(lo128), 16));
                const __m256 xv1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(hi128), 16));
                const __m256 yv0 = Q12H_LOAD8(y + gi + half * 16);
                const __m256 yv1 = Q12H_LOAD8(y + gi + half * 16 + 8);
                if (half == 0) {
                    c1 = _mm256_add_ps(_mm256_mul_ps(xv0, yv0), c1);
                    c2 = _mm256_add_ps(_mm256_mul_ps(xv1, yv1), c2);
                } else {
                    c3 = _mm256_add_ps(_mm256_mul_ps(xv0, yv0), c3);
                    c4 = _mm256_add_ps(_mm256_mul_ps(xv1, yv1), c4);
                }
            }
        }
    }

    __m128 g;
    c1 = _mm256_add_ps(_mm256_add_ps(c1, c3), _mm256_add_ps(c2, c4));
    g = _mm_add_ps(_mm256_extractf128_ps(c1, 1), _mm256_castps256_ps128(c1));
    g = _mm_add_ps(g, _mm_movehl_ps(g, g));
    g = _mm_add_ss(g, _mm_movehdup_ps(g));
    *s = _mm_cvtss_f32(g);

#undef Q12H_LOAD8
}
#else
// Fallback: dequantize the row to exact BF16 bits in a thread-local scratch
// buffer, then accumulate with the stock ggml_vec_dot_bf16 -- identical
// values and accumulation order to a BF16 tensor.
#if defined(__AVX2__)
#include <immintrin.h>
#endif
void ggml_vec_dot_q12h_f32(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK12H;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q12h * GGML_RESTRICT x = vx;

    static _Thread_local ggml_bf16_t * scratch     = NULL;
    static _Thread_local size_t        scratch_cap = 0;
    if ((size_t) n > scratch_cap) {
        free(scratch);
        scratch_cap = (size_t) n;
        scratch = (ggml_bf16_t *) malloc(scratch_cap * sizeof(ggml_bf16_t));
        GGML_ASSERT(scratch != NULL);
    }

    for (int i = 0; i < nb; i++) {
        ggml_bf16_t * GGML_RESTRICT xb = scratch + (size_t) i * qk;
        const uint8_t * GGML_RESTRICT sm  = x[i].sm;
        const uint8_t * GGML_RESTRICT nib = x[i].nib;
#if defined(__AVX2__)
        const int shift = (x[i].lut[0] == Q12H_MODE_SHIFT);
        const __m256i v_base = _mm256_set1_epi16((short) x[i].lut[1]);
        const __m128i lut128 = _mm_loadu_si128((const __m128i *) x[i].lut);
        const __m128i dup_shuf = _mm_setr_epi8(0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7);
        const __m256i mask_lo = _mm256_setr_epi16(0x000F,0,0x000F,0,0x000F,0,0x000F,0,0x000F,0,0x000F,0,0x000F,0,0x000F,0);
        const __m256i mask_hi = _mm256_setr_epi16(0,0x000F,0,0x000F,0,0x000F,0,0x000F,0,0x000F,0,0x000F,0,0x000F,0,0x000F);
        const __m256i sign_bit = _mm256_set1_epi16((short) 0x0080);
        const __m256i mant_m   = _mm256_set1_epi16(0x007F);
        for (int j = 0; j < qk; j += 16) {
            const __m256i sm16 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *) (sm + j)));
            const __m256i nib_dup = _mm256_cvtepu8_epi16(_mm_shuffle_epi8(_mm_loadu_si128((const __m128i *) (nib + (j >> 1))), dup_shuf));
            const __m256i nib16 = _mm256_or_si256(_mm256_and_si256(nib_dup, mask_lo),
                                                  _mm256_and_si256(_mm256_srli_epi16(nib_dup, 4), mask_hi));
            __m256i exp16;
            if (shift) {
                exp16 = _mm256_add_epi16(nib16, v_base);
            } else {
                const __m256i tbl = _mm256_set_m128i(lut128, lut128);
                const __m256i gathered = _mm256_shuffle_epi8(tbl, nib16);
                exp16 = _mm256_and_si256(gathered, _mm256_set1_epi16(0x00FF));
            }
            const __m256i bits = _mm256_or_si256(
                _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(sm16, sign_bit), 8),
                                _mm256_slli_epi16(exp16, 7)),
                _mm256_and_si256(sm16, mant_m));
            _mm256_storeu_si256((__m256i *) (xb + j), bits);
        }
        if (!shift) {
            for (int t = 0; t < 4; t++) {
                const uint8_t p = x[i].epos[t];
                if (p == 0xFF) break;
                memcpy(&xb[p], &x[i].eval[t], sizeof(ggml_bf16_t));
            }
        }
#else
        if (x[i].lut[0] == Q12H_MODE_SHIFT) {
            const int base = x[i].lut[1];
            for (int j = 0; j < qk; j++) {
                const uint8_t  off  = (j & 1) ? (nib[j >> 1] >> 4) : (nib[j >> 1] & 0xF);
                const uint16_t bits = (uint16_t) (((sm[j] >> 7) << 15) | ((base + off) << 7) | (sm[j] & 0x7F));
                memcpy(&xb[j], &bits, sizeof(bits));
            }
        } else {
            for (int j = 0; j < qk; j++) {
                const uint8_t  ix   = (j & 1) ? (nib[j >> 1] >> 4) : (nib[j >> 1] & 0xF);
                const uint16_t bits = (uint16_t) (((sm[j] >> 7) << 15) | (x[i].lut[ix] << 7) | (sm[j] & 0x7F));
                memcpy(&xb[j], &bits, sizeof(bits));
            }
            for (int t = 0; t < 4; t++) {
                const uint8_t p = x[i].epos[t];
                if (p == 0xFF) break;
                memcpy(&xb[p], &x[i].eval[t], sizeof(ggml_bf16_t));
            }
        }
#endif
    }

    ggml_vec_dot_bf16(n, s, bs, scratch, bx, (const ggml_bf16_t *) vy, by, nrc);
}
#endif

// Q11B x BF16 (exact): vec_dot_type is BF16. Dequantize the row (one slice)
// to exact BF16 bits via the reference dequantizer + exact F32->BF16
// truncation, then accumulate with stock ggml_vec_dot_bf16 -- identical
// values and accumulation order to a BF16 tensor.
void ggml_vec_dot_q11b_f32(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK11B == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    static _Thread_local float       * ftmp     = NULL;
    static _Thread_local ggml_bf16_t * scratch  = NULL;
    static _Thread_local size_t        cap      = 0;
    if ((size_t) n > cap) {
        free(ftmp);
        free(scratch);
        cap = (size_t) n;
        ftmp    = (float *)       malloc(cap * sizeof(float));
        scratch = (ggml_bf16_t *) malloc(cap * sizeof(ggml_bf16_t));
        GGML_ASSERT(ftmp != NULL && scratch != NULL);
    }

    dequantize_row_q11b((const block_q11b *) vx, ftmp, n);
    for (int j = 0; j < n; j++) {
        uint32_t u;
        memcpy(&u, &ftmp[j], sizeof(u));
        const uint16_t bits = (uint16_t) (u >> 16);
        memcpy(&scratch[j], &bits, sizeof(bits));
    }

    ggml_vec_dot_bf16(n, s, bs, scratch, bx, (const ggml_bf16_t *) vy, by, nrc);
}

void ggml_vec_dot_q12kv_f32(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_Q12KV == 0);
    assert(nrc == 1);
    UNUSED(nrc); UNUSED(bx); UNUSED(by); UNUSED(bs);
    const int nb = n / QK_Q12KV;
    const block_q12kv * GGML_RESTRICT x = vx;
    const float * GGML_RESTRICT y = (const float * GGML_RESTRICT) vy;
    double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
    for (int i = 0; i < nb; ++i) {
        float xb[QK_Q12KV];
        const float * yb = y + i * QK_Q12KV;
        dequantize_row_q12kv(&x[i], xb, QK_Q12KV);
        for (int j = 0; j < QK_Q12KV; j += 4) {
            acc0 += (double)(xb[j    ] * yb[j    ]);
            acc1 += (double)(xb[j + 1] * yb[j + 1]);
            acc2 += (double)(xb[j + 2] * yb[j + 2]);
            acc3 += (double)(xb[j + 3] * yb[j + 3]);
        }
    }
    *s = (float)(acc0 + acc1 + acc2 + acc3);
}

// ---- Kaleidoscope structural (.klsb) Q4_0 vec_dot --------------------------
// Fused single-pass decode: exact BF16 weight bits are reconstructed on the
// fly from the Q4_0 blocks (in the tensor mmap) + .klsb sidecar regions
// (integer-only bounce), feeding the identical c1..c4 accumulation as
// ggml_vec_dot_q12h_f32 / stock ggml_vec_dot_bf16 -- bit-identical logits.
// Batched (nrc>1) or ragged rows fall back to materialize + stock BF16.

#include "engram.h"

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

static uint32_t klsb_bf16_floor_f32(uint32_t u) {
    uint32_t sign = u & 0x80000000u;
    uint32_t mag = u & 0x7FFFFFFFu;
    uint32_t bump = (sign && (mag & 0xFFFFu)) ? 0x10000u : 0u;
    return ((mag & 0xFFFF0000u) + bump) | sign;
}

static uint32_t klsb_bf16_ceil_f32(uint32_t u) {
    uint32_t sign = u & 0x80000000u;
    uint32_t mag = u & 0x7FFFFFFFu;
    uint32_t bump = (!sign && (mag & 0xFFFFu)) ? 0x10000u : 0u;
    return ((mag & 0xFFFF0000u) + bump) | sign;
}

static int32_t klsb_lex16(uint16_t u) {
    return (u & 0x8000u) ? (int32_t)(-1 - (int32_t)(u & 0x7FFFu)) : (int32_t)(u & 0x7FFFu);
}

static uint16_t klsb_unlex(int32_t l) {
    return (uint16_t)(l < 0 ? (0x8000u | (uint32_t)(-1 - l)) : (uint32_t) l);
}

// Scalar range decode for get_rows materialization (called via
// ggml_engram_acquire_row's klsb branch in engram.c and the vec_dot
// fallback paths).  v2 keeps the original layout; v4/v6 resolve each
// block's record span from the width-aware index and decode it exactly
// like the Rust reference (validate_v4_record / walk_v4_block_bits).

// Per-q lo bit widths for v6, indexed by the Q4 nibble qn = q + 8.
static const uint8_t klsb_v6_qwidth[16] = { 8, 6, 6, 6, 6, 7, 7, 8, 8, 8, 7, 7, 6, 6, 6, 5 };

static inline int klsb_bit_get(const uint8_t * bmp, int local) {
    return (bmp[local >> 3] >> (7 - (local & 7))) & 1;
}

static inline void klsb_bit_set(uint8_t * bmp, int local) {
    bmp[local >> 3] |= (uint8_t) (1u << (7 - (local & 7)));
}

static inline int klsb_pop8(uint8_t x) {
    int n = 0;
    while (x) { x &= (uint8_t) (x - 1); n++; }
    return n;
}

// Little-endian packed bit read (LSB-first), width <= 7.
static inline uint32_t klsb_bitpack_get_le(const uint8_t * src, size_t bit_off, int width) {
    const size_t byte = bit_off >> 3;
    const int shift = (int) (bit_off & 7);
    uint32_t v = src[byte];
    if (shift + width > 8) v |= (uint32_t) src[byte + 1] << 8;
    return (v >> shift) & ((1u << width) - 1u);
}

typedef struct {
    uint8_t  esc[32];   // merged escape bitmap (q0 mask + exception table)
    uint8_t  lo[256];   // lo offsets in ascending non-escape order
    uint16_t pool[256]; // decoded escape pool in ascending escape order
    int      esc_count;
} KlsbBlock;

// Resolve one record span (v4/v6 semantics): bounds, monotonicity, and the
// last block ending at rec_bytes.
static int klsb_record_span(const ggml_klsb_view * v, int64_t blk, const uint8_t ** rec, size_t * rec_len) {
    const int64_t nblocks = (v->nelems + 255) / 256;
    if (blk < 0 || blk >= nblocks) return -1;
    const uint64_t cur = ggml_klsb_read_idx(v, blk);
    const uint64_t next = (blk + 1 < nblocks) ? ggml_klsb_read_idx(v, blk + 1) : v->rec_bytes;
    if (blk == 0 && cur != 0) return -1;
    if (blk > 0 && ggml_klsb_read_idx(v, blk - 1) > cur) return -1;
    if (cur > next || next > v->rec_bytes) return -1;
    *rec = v->rec + cur;
    *rec_len = (size_t) (next - cur);
    return 0;
}

// Q4_0 q==0 escape mask (stored nibble == 8) for one block. Padding elements
// past nelems are never q0 escapes. Returns the escape count.
static int klsb_q0_mask(const uint8_t * qbase, int64_t blk, int real, uint8_t * bmp) {
    int count = 0;
    memset(bmp, 0, 32);
    for (int g = 0; g < real / 32; g++) {
        const uint8_t * qs = qbase + (blk * 8 + g) * 18 + 2;
        for (int j = 0; j < 16; j++) {
            if ((qs[j] & 0x0F) == 8) { klsb_bit_set(bmp, g * 32 + j);      count++; }
            if ((qs[j] >> 4)   == 8) { klsb_bit_set(bmp, g * 32 + 16 + j); count++; }
        }
    }
    return count;
}

// Merge the sparse exception table into the escape bitmap.
static int klsb_merge_exc(uint8_t * bmp, const uint8_t * exc, int exc_count, int real) {
    for (int i = 0; i < exc_count; i++) {
        const int pl = exc[i];
        if (i > 0 && exc[i] <= exc[i - 1]) return -1;
        if (pl >= real) return -1;
        if (klsb_bit_get(bmp, pl)) return -1;
        klsb_bit_set(bmp, pl);
    }
    return 0;
}

// Compact escape pool: hdr[u24] = n_esc(9) | width(3) << 9 | base_hi7(7) << 12,
// then sign bits, hi7 deltas, low bytes. Returns n_esc or -1.
static int klsb_pool_decode(const uint8_t * pl, size_t plen, int expected, uint16_t * scratch) {
    if (plen < 3) return -1;
    const uint32_t hdr = (uint32_t) pl[0] | ((uint32_t) pl[1] << 8) | ((uint32_t) pl[2] << 16);
    if ((hdr >> 19) != 0) return -1;
    const int n_esc = (int) (hdr & 0x1FF);
    const int width = (int) ((hdr >> 9) & 0x7);
    const int base_hi7 = (int) ((hdr >> 12) & 0x7F);
    if (n_esc == 0 || n_esc > 256) return -1;
    if (expected >= 0 && n_esc != expected) return -1;
    const size_t sign_len = ((size_t) n_esc + 7) / 8;
    const size_t hi_len = ((size_t) n_esc * (size_t) width + 7) / 8;
    if (plen != 3 + sign_len + hi_len + (size_t) n_esc) return -1;
    const uint8_t * sign = pl + 3;
    const uint8_t * hi = sign + sign_len;
    const uint8_t * low = hi + hi_len;
    for (int i = 0; i < n_esc; i++) {
        const uint32_t s = (sign[i >> 3] >> (i & 7)) & 1;
        const uint32_t delta = width ? klsb_bitpack_get_le(hi, (size_t) i * (size_t) width, width) : 0;
        const uint32_t hi7 = (uint32_t) base_hi7 + delta;
        if (hi7 > 0x7F) return -1;
        scratch[i] = (uint16_t) ((s << 15) | (hi7 << 8) | low[i]);
    }
    return n_esc;
}

// Validate and unpack one v4/v6 record into esc/lo/pool. Returns 0 on success.
static int klsb_prepare_block(const ggml_klsb_view * v, int64_t blk,
                              const uint8_t * rec, size_t rec_len, KlsbBlock * b) {
    const int64_t block_start = blk << 8;
    const int64_t real64 = v->nelems - block_start;
    const int real = real64 > 256 ? 256 : (real64 > 0 ? (int) real64 : 0);
    if (real % 32 != 0) return -1;

    if (v->flags & KLSB_FLAG_BITMAP_MODE) { // v4 explicit bitmap
        if (rec_len < 32) return -1;
        memcpy(b->esc, rec, 32);
        int esc = 0;
        for (int i = 0; i < 32; i++) esc += klsb_pop8(b->esc[i]);
        for (int local = real; local < 256; local++) if (klsb_bit_get(b->esc, local)) return -1;
        if (v->flags & KLSB_FLAG_COMPACT_POOL) {
            const size_t lo_len = (size_t) (256 - esc);
            if (rec_len < 32 + lo_len) return -1;
            if (esc == 0) {
                if (rec_len != 32 + lo_len) return -1;
            } else if (klsb_pool_decode(rec + 32 + lo_len, rec_len - 32 - lo_len, esc, b->pool) != esc) {
                return -1;
            }
            memcpy(b->lo, rec + 32, lo_len);
        } else {
            if (rec_len != 32 + (size_t) (256 - esc) + 2 * (size_t) esc) return -1;
            memcpy(b->lo, rec + 32, (size_t) (256 - esc));
            memcpy(b->pool, rec + 32 + (256 - esc), 2 * (size_t) esc);
        }
        b->esc_count = esc;
        return 0;
    }

    const int q0 = klsb_q0_mask(v->qbase, blk, real, b->esc);

    if (v->version == KLSB_VER_V6) {
        if (rec_len < 2) return -1;
        const int nexc = (int) (rec[0] | ((int) rec[1] << 8));
        if (nexc > 256 - q0) return -1;
        if (rec_len < 2 + (size_t) nexc) return -1;
        if (klsb_merge_exc(b->esc, rec + 2, nexc, real) != 0) return -1;
        const int esc_count = q0 + nexc;
        const uint8_t * packed = rec + 2 + nexc;
        const size_t packed_len = rec_len - 2 - nexc;
        const int real_groups = real / 32;
        uint64_t acc = 0;
        int acc_bits = 0;
        size_t bytepos = 0, bitpos = 0;
        int lo_off = 0;
        for (int g = 0; g < 8; g++) {
            const uint8_t * qs = (g < real_groups) ? v->qbase + (blk * 8 + g) * 18 + 2 : NULL;
            for (int p = 0; p < 32; p++) {
                const int local = g * 32 + p;
                const int esc = klsb_bit_get(b->esc, local);
                int w;
                if (esc) {
                    w = 0;
                } else if (g < real_groups) {
                    const int nib = (p < 16) ? (qs[p] & 0x0F) : (qs[p - 16] >> 4);
                    w = klsb_v6_qwidth[nib];
                } else {
                    w = 8; // padding positions of a short final block
                }
                while (acc_bits < w) {
                    if (bytepos >= packed_len) return -1;
                    acc |= (uint64_t) packed[bytepos] << acc_bits;
                    bytepos++;
                    acc_bits += 8;
                }
                b->lo[lo_off] = (uint8_t) (acc & ((1u << w) - 1u));
                lo_off += 1 - esc;
                acc >>= w;
                acc_bits -= w;
                bitpos += (size_t) w;
            }
        }
        const size_t pool_start = 2 + (size_t) nexc + (bitpos + 7) / 8;
        if (rec_len < pool_start) return -1;
        if (esc_count == 0) {
            if (rec_len != pool_start) return -1;
        } else if (klsb_pool_decode(rec + pool_start, rec_len - pool_start, esc_count, b->pool) != esc_count) {
            return -1;
        }
        b->esc_count = esc_count;
        return 0;
    }

    // v4 q0 mode
    if (v->flags & KLSB_FLAG_COMPACT_POOL) {
        const size_t pool_start = (size_t) (256 - q0);
        int exc_count = 0;
        if (q0 == 0 && rec_len == 256) {
            exc_count = 0;
        } else {
            if (rec_len < pool_start + 3) return -1;
            const uint32_t hdr = (uint32_t) rec[pool_start] |
                ((uint32_t) rec[pool_start + 1] << 8) | ((uint32_t) rec[pool_start + 2] << 16);
            const int n_esc = (int) (hdr & 0x1FF);
            if (n_esc < q0 || n_esc > 256) return -1;
            exc_count = n_esc - q0;
            if (klsb_pool_decode(rec + pool_start, rec_len - pool_start, n_esc, b->pool) != n_esc) return -1;
        }
        if ((size_t) exc_count + (size_t) (256 - q0 - exc_count) > rec_len) return -1;
        if (klsb_merge_exc(b->esc, rec, exc_count, real) != 0) return -1;
        memcpy(b->lo, rec + exc_count, (size_t) (256 - q0 - exc_count));
        b->esc_count = q0 + exc_count;
        return 0;
    }
    if (rec_len < 256 + (size_t) q0) return -1;
    const size_t rem = rec_len - 256 - (size_t) q0;
    if (rem % 2 != 0) return -1;
    const int exc_count = (int) (rem / 2);
    if (q0 + exc_count > 256) return -1;
    if (klsb_merge_exc(b->esc, rec, exc_count, real) != 0) return -1;
    const size_t lo_len = (size_t) (256 - q0 - exc_count);
    memcpy(b->lo, rec + exc_count, lo_len);
    memcpy(b->pool, rec + exc_count + lo_len, 2 * (size_t) (q0 + exc_count));
    b->esc_count = q0 + exc_count;
    return 0;
}

// Walk one prepared block's real elements in ascending order, copying the
// [g_from, g_to) intersection into out[ge - out_base].
static void klsb_walk_block(const ggml_klsb_view * v, int64_t blk, const KlsbBlock * b,
                            int64_t g_from, int64_t g_to, int64_t out_base, uint16_t * out) {
    const int64_t block_start = blk << 8;
    const int64_t real64 = v->nelems - block_start;
    const int real = real64 > 256 ? 256 : (real64 > 0 ? (int) real64 : 0);
    int rank = 0, lo_off = 0;
    for (int g = 0; g < real / 32; g++) {
        const uint8_t * qb = v->qbase + (blk * 8 + g) * 18;
        uint16_t d4; memcpy(&d4, qb, 2);
        const float d = klsb_half_to_f32(d4);
        uint16_t anchors[16];
        for (int qq = 0; qq < 16; qq++) {
            const float lo_f = ((float) (qq - 8) - 0.5f) * d;
            uint32_t lb; memcpy(&lb, &lo_f, 4);
            anchors[qq] = (uint16_t) (klsb_bf16_ceil_f32(lb) >> 16);
        }
        for (int p = 0; p < 32; p++) {
            const int local = g * 32 + p;
            const int64_t ge = block_start + local;
            uint16_t bits;
            if (klsb_bit_get(b->esc, local)) {
                bits = b->pool[rank++];
            } else {
                const int delta = b->lo[lo_off++];
                const int qn = (p < 16) ? (qb[2 + p] & 0x0F) : (qb[2 + p - 16] >> 4);
                const uint16_t anchor = anchors[qn];
                const int32_t mask = (anchor >> 15) ? -1 : 0;
                bits = (uint16_t) ((int32_t) anchor + ((delta ^ mask) - mask));
            }
            if (ge >= g_from && ge < g_to) out[ge - out_base] = bits;
        }
    }
}

void klsb_decode_range(const ggml_klsb_view * v, int64_t elem0, int n, uint16_t * out) {
    const int64_t base = v->elem0_base; // segment-relative addressing
    int64_t e = elem0;
    const int64_t e_end = elem0 + n;
    if (v->version == KLSB_VER_V2) {
        while (e < e_end) {
            const int64_t er = e - base;
            const int64_t blk = er >> 8;
            const int64_t blk_start = blk << 8;
            const uint8_t * recp = v->rec + ggml_klsb_read_idx(v, blk);
            const uint8_t * bmrow = recp;
            const uint8_t * lobase = recp + 32;
            const uint16_t * pool = (const uint16_t *) (recp + 288);
            int rank = 0;
            for (int64_t i2 = blk_start; i2 < er; i2++) {
                int bp = (int) (i2 - blk_start);
                if ((bmrow[bp >> 3] >> (7 - (bp & 7))) & 1) rank++;
            }
            const int64_t blk_end = (blk_start + 256 < e_end - base) ? blk_start + 256 : e_end - base;
            float d = 0.0f;
            int32_t ll_tab[16];
            int64_t cur_grp = -1;
            for (; e - base < blk_end; e++) {
                const int64_t er2 = e - base;
                const int64_t grp = er2 >> 5;
                if (grp != cur_grp) {
                    cur_grp = grp;
                    const uint8_t * qb = v->qbase + grp * 18;
                    uint16_t d4bits; memcpy(&d4bits, qb, 2);
                    d = klsb_half_to_f32(d4bits);
                    for (int qq = 0; qq < 16; qq++) {
                        float lo_f = ((float) (qq - 8) - 0.5f) * d;
                        uint32_t lb; memcpy(&lb, &lo_f, 4);
                        ll_tab[qq] = klsb_lex16((uint16_t) (klsb_bf16_ceil_f32(lb) >> 16));
                    }
                }
                const int pos = (int) (er2 & 31);
                const uint8_t * qbytes = v->qbase + grp * 18 + 2;
                int32_t q = (pos < 16) ? ((qbytes[pos] & 0x0F) - 8) : ((qbytes[pos - 16] >> 4) - 8);
                int bp = (int) (er2 - blk_start);
                int bit = (bmrow[bp >> 3] >> (7 - (bp & 7))) & 1;
                if (bit) {
                    out[e - elem0] = pool[rank++];
                } else {
                    out[e - elem0] = klsb_unlex(ll_tab[q + 8] + (int32_t) lobase[er2 - blk_start]);
                }
            }
        }
        return;
    }
    KlsbBlock b;
    while (e < e_end) {
        const int64_t er = e - base;
        const int64_t blk = er >> 8;
        const uint8_t * rec;
        size_t rec_len;
        if (klsb_record_span(v, blk, &rec, &rec_len) != 0 ||
            klsb_prepare_block(v, blk, rec, rec_len, &b) != 0) {
            fprintf(stderr, "[klsb] FATAL: malformed v%u record at block %lld\n",
                    (unsigned) v->version, (long long) blk);
            abort();
        }
        const int64_t seg_end = e_end - base;
        int64_t blk_end = (blk + 1) << 8;
        if (blk_end > seg_end) blk_end = seg_end;
        klsb_walk_block(v, blk, &b, er, blk_end, elem0 - base, out);
        e = base + blk_end;
    }
}

static volatile long g_klsb_fallback_logged = 0;

// One-time notice: v4/v6 rows are decoded by the exact scalar materializer
// instead of the fused kernel, which only understands the v2 layout.
static void klsb_log_fallback_once(unsigned ver) {
#if defined(_MSC_VER)
    if (_InterlockedExchange(&g_klsb_fallback_logged, 1) != 0) return;
#else
    if (__atomic_exchange_n(&g_klsb_fallback_logged, 1, __ATOMIC_RELAXED) != 0) return;
#endif
    fprintf(stderr, "[klsb] sidecar v%u: fused kernel not implemented for this version; "
                    "using materialize + BF16 fallback (exact, slower)\n", ver);
}

void ggml_vec_dot_q4_0_klsb(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    GGML_UNUSED(bx);
    if (nrc != 1 || (n % 256) != 0) {
        const uint16_t * rp = ggml_engram_acquire_row(vx, n);
        if (!rp) {
            fprintf(stderr, "[klsb] FATAL: no sidecar row for vx=%p n=%d nrc=%d\n", vx, n, nrc);
            abort();
        }
        ggml_vec_dot_bf16(n, s, bs, (const ggml_bf16_t *) rp, 0, (const ggml_bf16_t *) vy, by, nrc);
        ggml_engram_release_row(rp);
        return;
    }
    ggml_klsb_view v;
    int64_t row = 0;
    if (!ggml_klsb_lookup(vx, &v, &row)) {
        fprintf(stderr, "[klsb] FATAL: no sidecar entry for vx=%p n=%d\n", vx, n);
        abort();
    }
    if (v.version != KLSB_VER_V2) {
        // The fused kernel below decodes the v2 record layout only. v4/v6
        // rows go through the exact scalar materializer instead; never
        // silently decode them with the v2 layout.
        klsb_log_fallback_once((unsigned) v.version);
        const uint16_t * rp = ggml_engram_acquire_row(vx, n);
        if (!rp) {
            fprintf(stderr, "[klsb] FATAL: no sidecar row for vx=%p n=%d nrc=%d\n", vx, n, nrc);
            abort();
        }
        ggml_vec_dot_bf16(n, s, bs, (const ggml_bf16_t *) rp, 0, (const ggml_bf16_t *) vy, by, nrc);
        ggml_engram_release_row(rp);
        ggml_klsb_release_view(&v);
        return;
    }
#if defined(__AVX2__)
    const ggml_bf16_t * GGML_RESTRICT y = (const ggml_bf16_t *) vy;
    const int64_t elem0 = row * v.ne0 - v.elem0_base; // segment-relative when cached
    const uint8_t * GGML_RESTRICT ll_lut_lo = ggml_klsb_ll_lut();
    const uint8_t * GGML_RESTRICT ll_lut_hi = ggml_klsb_ll_lut_hi();
    const uint8_t * GGML_RESTRICT onehot = ggml_klsb_onehot();
    __m256 c1 = _mm256_setzero_ps();
    __m256 c2 = _mm256_setzero_ps();
    __m256 c3 = _mm256_setzero_ps();
    __m256 c4 = _mm256_setzero_ps();

# define KLSB_LOAD8(p) _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(p))), 16))

    const __m256i vmask_lo16 = _mm256_set1_epi16(0x000F);
    const __m256i vsub8_i16 = _mm256_set1_epi16(8);
    const __m256i vmask7fff16 = _mm256_set1_epi16(0x7FFF);
    // packus(qpos,qpos) yields quarters [q0-3,q4-7,q0-3,q4-7, q8-11,q12-15,
    // q8-11,q12-15]; this permute picks [0,1,4,5] into the low 128 bits.
    const __m256i vperm_idx = _mm256_set_epi32(5, 4, 5, 4, 5, 4, 1, 0);

    for (int64_t blk_elem = 0; blk_elem < n; blk_elem += 256) {
        const int64_t blk = (elem0 + blk_elem) >> 8;
        const uint8_t * recp = v.rec + ggml_klsb_read_idx(&v, blk);
        const uint8_t * bmrow = recp;
        const uint16_t * pool = (const uint16_t *) (recp + 288);
        int rank = 0;
        // Prefetch 32 blocks ahead on the two remaining streams (sidecar
        // record + Q4): one block of work (~256 elems) is far shorter than
        // a page-fault latency, so short-distance prefetch never hides it.
        if (blk_elem + 32 * 256 < n) {
            const int64_t pf_blk = blk + 32;
            const uint8_t * pf_rec = v.rec + ggml_klsb_read_idx(&v, pf_blk);
            _mm_prefetch((const char *) pf_rec, _MM_HINT_T0);
            _mm_prefetch((const char *) (pf_rec + 64), _MM_HINT_T0);
            _mm_prefetch((const char *) (pf_rec + 128), _MM_HINT_T0);
            _mm_prefetch((const char *) (pf_rec + 192), _MM_HINT_T0);
            _mm_prefetch((const char *) (pf_rec + 256), _MM_HINT_T0);
            _mm_prefetch((const char *) (pf_rec + 288), _MM_HINT_T0);
            _mm_prefetch((const char *) (v.idx + (size_t) pf_blk * v.idx_width), _MM_HINT_T0);
            _mm_prefetch((const char *) (v.qbase + ((elem0 + blk_elem + 32 * 256) >> 5) * 18), _MM_HINT_T0);
        }
        for (int g32 = 0; g32 < 8; g32++) {
            const int64_t e0 = blk_elem + g32 * 32;
            const uint8_t * qb = v.qbase + ((elem0 + e0) >> 5) * 18;
            uint16_t d4bits; memcpy(&d4bits, qb, 2);
            // Split byte tables (16 lo bytes / 16 hi bytes for this scale),
            // each duplicated across both 128-bit lanes for pshufb gather.
            const __m128i tLo128 = _mm_loadu_si128((const __m128i *) (ll_lut_lo + ((size_t) d4bits << 4)));
            const __m128i tHi128 = _mm_loadu_si128((const __m128i *) (ll_lut_hi + ((size_t) d4bits << 4)));
            const __m256i tblLo = _mm256_inserti128_si256(_mm256_castsi128_si256(tLo128), tLo128, 1);
            const __m256i tblHi = _mm256_inserti128_si256(_mm256_castsi128_si256(tHi128), tHi128, 1);
            const uint8_t * qbytes = qb + 2;
            const __m256i qb16 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *) qbytes));
            const __m256i qlo16 = _mm256_sub_epi16(_mm256_and_si256(qb16, vmask_lo16), vsub8_i16);
            const __m256i qhi16 = _mm256_sub_epi16(_mm256_and_si256(_mm256_srli_epi16(qb16, 4), vmask_lo16), vsub8_i16);
            for (int half = 0; half < 2; half++) {
                const __m256i q16 = half ? qhi16 : qlo16;
                const uint8_t * lob = recp + 32 + g32 * 32 + half * 16;
                // Byte-table gather: qpos 0..15 packed to bytes (low 128 =
                // lanes 0..15 after permute), 2 pshufb gathers, expand to i16.
                const __m256i idx16 = _mm256_add_epi16(q16, vsub8_i16);              // 0..15
                const __m256i idxb = _mm256_permutevar8x32_epi32(
                    _mm256_packus_epi16(idx16, idx16), vperm_idx);
                const __m256i ll_lo_b = _mm256_shuffle_epi8(tblLo, idxb);
                const __m256i ll_hi_b = _mm256_shuffle_epi8(tblHi, idxb);
                const __m256i ll16 = _mm256_or_si256(
                    _mm256_cvtepu8_epi16(_mm256_castsi256_si128(ll_lo_b)),
                    _mm256_slli_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(ll_hi_b)), 8));
                // Bits-space reconstruction: sidecar delta is lex-space
                // lw-lex(anchor); anchor LUT holds bf16 BITS. For sign=0:
                // bits = anchor+delta. For sign=1: lex = -1-mag, so bits =
                // anchor-delta. Unified: bits = anchor + (delta^mask)-mask.
                const __m256i off16 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *) lob));
                const __m256i negm = _mm256_srai_epi16(ll16, 15);
                __m256i bits = _mm256_sub_epi16(
                    _mm256_add_epi16(ll16, _mm256_xor_si256(off16, negm)), negm);
                const int bbyte = (g32 * 32 + half * 16) >> 3;
                // Branchless-in-register escape patch: one-hot blendv per set
                // bitmap bit (mask table, pool value broadcast) — no tmp16
                // store/patch/reload round-trip, no store-forward stall.
                {
                    uint32_t mm0 = bmrow[bbyte];
                    uint32_t mm1 = bmrow[bbyte + 1];
                    if (mm0) {
                        do {
                            int lz = __builtin_clz(mm0) - 24;
                            bits = _mm256_blendv_epi8(bits,
                                _mm256_set1_epi16((int16_t) pool[rank++]),
                                _mm256_loadu_si256((const __m256i *) (onehot + lz * 32)));
                            mm0 &= ~(1u << (7 - lz));
                        } while (mm0);
                    }
                    if (mm1) {
                        do {
                            int lz = __builtin_clz(mm1) - 24;
                            bits = _mm256_blendv_epi8(bits,
                                _mm256_set1_epi16((int16_t) pool[rank++]),
                                _mm256_loadu_si256((const __m256i *) (onehot + (8 + lz) * 32)));
                            mm1 &= ~(1u << (7 - lz));
                        } while (mm1);
                    }
                }
                const __m128i lo128 = _mm256_castsi256_si128(bits);
                const __m128i hi128 = _mm256_extracti128_si256(bits, 1);
                const __m256 xv0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(lo128), 16));
                const __m256 xv1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(hi128), 16));
                const int64_t gi = e0 + half * 16;
                const __m256 yv0 = KLSB_LOAD8(y + gi);
                const __m256 yv1 = KLSB_LOAD8(y + gi + 8);
                if (half == 0) {
                    c1 = _mm256_add_ps(_mm256_mul_ps(xv0, yv0), c1);
                    c2 = _mm256_add_ps(_mm256_mul_ps(xv1, yv1), c2);
                } else {
                    c3 = _mm256_add_ps(_mm256_mul_ps(xv0, yv0), c3);
                    c4 = _mm256_add_ps(_mm256_mul_ps(xv1, yv1), c4);
                }
            }
        }
    }

    __m128 g;
    c1 = _mm256_add_ps(_mm256_add_ps(c1, c3), _mm256_add_ps(c2, c4));
    g = _mm_add_ps(_mm256_extractf128_ps(c1, 1), _mm256_castps256_ps128(c1));
    g = _mm_add_ps(g, _mm_movehl_ps(g, g));
    g = _mm_add_ss(g, _mm_movehdup_ps(g));
    *s = _mm_cvtss_f32(g);
    ggml_klsb_release_view(&v);

# undef KLSB_LOAD8
#else
    {
        const uint16_t * rp = ggml_engram_acquire_row(vx, n);
        if (!rp) {
            fprintf(stderr, "[klsb] FATAL: no sidecar row for vx=%p n=%d\n", vx, n);
            abort();
        }
        ggml_vec_dot_bf16(n, s, bs, (const ggml_bf16_t *) rp, 0, (const ggml_bf16_t *) vy, by, nrc);
        ggml_engram_release_row(rp);
        ggml_klsb_release_view(&v);
    }
#endif
}

void ggml_vec_dot_q2_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK2_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q2_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        const float d0 = GGML_CPU_FP16_TO_FP32(x[i].d);

        float sumi = 0.0f;

        // group 64: one Q2_0 block (64 weights) maps to two Q8_0 blocks (2 * 32 = 64)
        for (int k = 0; k < 2; k++) {
            const block_q8_0 * GGML_RESTRICT yb = &y[i * 2 + k];
            const float d1 = GGML_CPU_FP16_TO_FP32(yb->d);
            int sumi_block = 0;

            const uint8_t * GGML_RESTRICT qs = &x[i].qs[k * 8];
            const int8_t  * GGML_RESTRICT qy = yb->qs;

            for (int b = 0; b < 8; ++b) {
                const uint8_t byte = qs[b];
                // Extract 4 two-bit values, map {0,1,2,3} -> {-1,0,1,2}
                sumi_block += ((int)((byte >> 0) & 3) - 1) * qy[b*4 + 0];
                sumi_block += ((int)((byte >> 2) & 3) - 1) * qy[b*4 + 1];
                sumi_block += ((int)((byte >> 4) & 3) - 1) * qy[b*4 + 2];
                sumi_block += ((int)((byte >> 6) & 3) - 1) * qy[b*4 + 3];
            }

            sumi += d1 * sumi_block;
        }

        sumf += d0 * sumi;
    }

    *s = sumf;
}

void ggml_vec_dot_q4_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q4_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const int v0 = (x[ib].qs[j] & 0x0F) - 8;
            const int v1 = (x[ib].qs[j] >>   4) - 8;

            sumi0 += (v0 * y[ib].qs[j]);
            sumi1 += (v1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += sumi*GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d);
    }

    *s = sumf;
}

// TODO: add WASM SIMD
void ggml_vec_dot_q4_1_q8_1_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_1;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q4_1 * GGML_RESTRICT x = vx;
    const block_q8_1 * GGML_RESTRICT y = vy;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const int v0 = (x[ib].qs[j] & 0x0F);
            const int v1 = (x[ib].qs[j] >>   4);

            sumi0 += (v0 * y[ib].qs[j]);
            sumi1 += (v1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += (GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d))*sumi + GGML_CPU_FP16_TO_FP32(x[ib].m)*GGML_CPU_FP16_TO_FP32(y[ib].s);
    }

    *s = sumf;
}

void ggml_vec_dot_mxfp4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_MXFP4 == 0);
    static_assert(QK_MXFP4 == QK8_0, "QK_MXFP4 and QK8_0 must be the same");

    const block_mxfp4 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    const int nb = n / QK_MXFP4;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        const float d = GGML_CPU_FP16_TO_FP32(y[ib].d)*GGML_E8M0_TO_FP32_HALF(x[ib].e);

        int sumi1 = 0;
        int sumi2 = 0;
        for (int j = 0; j < QK_MXFP4/2; ++j) {
            sumi1 += y[ib].qs[j +          0] * kvalues_mxfp4[x[ib].qs[j] & 0xf];
            sumi2 += y[ib].qs[j + QK_MXFP4/2] * kvalues_mxfp4[x[ib].qs[j] >>  4];
        }
        sumf += d * (sumi1 + sumi2);
    }
    *s = sumf;
}

// NVFP4: super-block of 64 elements = 4 sub-blocks of 16 = 2 q8_0 blocks
void ggml_vec_dot_nvfp4_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_NVFP4 == 0);

    const block_nvfp4 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    const int nb = n / QK_NVFP4;

    float sumf = 0;

    for (int ib = 0; ib < nb; ++ib) {
        for (int s_idx = 0; s_idx < 4; ++s_idx) {
            const float d = ggml_ue4m3_to_fp32(x[ib].d[s_idx]);
            const int q8_block = s_idx / 2;
            const int q8_off   = (s_idx % 2) * QK_NVFP4_SUB;
            const float dy = GGML_CPU_FP16_TO_FP32(y[2*ib + q8_block].d);

            int sumi_lo = 0, sumi_hi = 0;
            for (int j = 0; j < QK_NVFP4_SUB/2; ++j) {
                const uint8_t qv = x[ib].qs[s_idx*(QK_NVFP4_SUB/2) + j];
                sumi_lo += y[2*ib + q8_block].qs[q8_off + j +               0] * kvalues_mxfp4[qv & 0xf];
                sumi_hi += y[2*ib + q8_block].qs[q8_off + j + QK_NVFP4_SUB/2] * kvalues_mxfp4[qv >>  4];
            }

            sumf += dy * d * (sumi_lo + sumi_hi);
        }
    }
    *s = sumf;
}

void ggml_vec_dot_f8_e4m3_f32_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const ggml_fp8_e4m3_t * GGML_RESTRICT x = vx;
    const float * GGML_RESTRICT y = vy;

    float sumf = 0.0f;
    int pos = 0;
#if defined(GGML_SIMD) && !defined(__ARM_FEATURE_SVE) && !defined(__riscv_v_intrinsic)
    GGML_F32_VEC sum[GGML_F32_ARR] = { GGML_F32_VEC_ZERO };
    const int np = n - n % GGML_F32_STEP;
    for (; pos < np; pos += GGML_F32_STEP) {
        for (int j = 0; j < GGML_F32_ARR; ++j) {
            const int offset = pos + j*GGML_F32_EPR;
            float values[GGML_F32_EPR];
            for (int k = 0; k < GGML_F32_EPR; ++k) {
                values[k] = ggml_table_f32_f8_e4m3[x[offset + k].bits];
            }
            const GGML_F32_VEC ax = GGML_F32_VEC_LOAD(values);
            sum[j] = GGML_F32_VEC_FMA(sum[j], ax, GGML_F32_VEC_LOAD(y + offset));
        }
    }
    GGML_F32_VEC_REDUCE(sumf, sum);
#endif
    for (; pos < n; ++pos) {
        sumf += ggml_table_f32_f8_e4m3[x[pos].bits] * y[pos];
    }
    *s = sumf;
}

void ggml_vec_dot_q5_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_0;
    const int nb = n / qk;

    int ib = 0;
    float sumf = 0;

    assert(n % qk == 0);
    assert(qk == QK5_0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q5_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    for (; ib < nb; ++ib) {
        uint32_t qh;
        memcpy(&qh, x[ib].qh, sizeof(qh));

        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const uint8_t xh_0 = ((qh & (1u << (j + 0 ))) >> (j + 0 )) << 4;
            const uint8_t xh_1 = ((qh & (1u << (j + 16))) >> (j + 12));

            const int32_t x0 = (int8_t)(((x[ib].qs[j] & 0x0F) | xh_0) - 16);
            const int32_t x1 = (int8_t)(((x[ib].qs[j] >>   4) | xh_1) - 16);

            sumi0 += (x0 * y[ib].qs[j]);
            sumi1 += (x1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += (GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d)) * sumi;
    }

    *s = sumf;
}

void ggml_vec_dot_q5_1_q8_1_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_1;
    const int nb = n / qk;

    int ib = 0;
    float sumf = 0;

    assert(n % qk == 0);
    assert(qk == QK5_1);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q5_1 * GGML_RESTRICT x = vx;
    const block_q8_1 * GGML_RESTRICT y = vy;

    for (; ib < nb; ++ib) {
        uint32_t qh;
        memcpy(&qh, x[ib].qh, sizeof(qh));

        int sumi0 = 0;
        int sumi1 = 0;

        for (int j = 0; j < qk/2; ++j) {
            const uint8_t xh_0 = ((qh >> (j +  0)) << 4) & 0x10;
            const uint8_t xh_1 = ((qh >> (j + 12))     ) & 0x10;

            const int32_t x0 = (x[ib].qs[j] & 0xF) | xh_0;
            const int32_t x1 = (x[ib].qs[j] >>  4) | xh_1;

            sumi0 += (x0 * y[ib].qs[j]);
            sumi1 += (x1 * y[ib].qs[j + qk/2]);
        }

        int sumi = sumi0 + sumi1;
        sumf += (GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d))*sumi + GGML_CPU_FP16_TO_FP32(x[ib].m)*GGML_CPU_FP16_TO_FP32(y[ib].s);
    }

    *s = sumf;
}

void ggml_vec_dot_q8_0_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    const int qk = QK8_0;
    const int nb = n / qk;

    assert(n % qk == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q8_0 * GGML_RESTRICT x = vx;
    const block_q8_0 * GGML_RESTRICT y = vy;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        int sumi = 0;

        for (int j = 0; j < qk; j++) {
            sumi += x[ib].qs[j]*y[ib].qs[j];
        }

        sumf += sumi*(GGML_CPU_FP16_TO_FP32(x[ib].d)*GGML_CPU_FP16_TO_FP32(y[ib].d));
    }

    *s = sumf;
}

void ggml_vec_dot_tq1_0_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_tq1_0 * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    const uint8_t pow3[6] = {1, 3, 9, 27, 81, 243};

    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
        int sum = 0;

        for (size_t j = 0; j < sizeof(x->qs) - sizeof(x->qs) % 32; j += 32) {
            for (size_t l = 0; l < 5; ++l) {
                for (size_t m = 0; m < 32; ++m) {
                    uint8_t q = x[i].qs[j + m] * pow3[l];
                    uint16_t xi = ((uint16_t) q * 3) >> 8;
                    sum += (xi - 1) * y[i].qs[j*5 + l*32 + m];
                }
            }
        }
        for (size_t j = sizeof(x->qs) - sizeof(x->qs) % 32; j < sizeof(x->qs); j += 16) {
            for (size_t l = 0; l < 5; ++l) {
                for (size_t m = 0; m < 16; ++m) {
                    uint8_t q = x[i].qs[j + m] * pow3[l];
                    uint16_t xi = ((uint16_t) q * 3) >> 8;
                    sum += (xi - 1) * y[i].qs[j*5 + l*16 + m];
                }
            }
        }

        for (size_t l = 0; l < 4; ++l) {
            for (size_t j = 0; j < sizeof(x->qh); ++j) {
                uint8_t q = x[i].qh[j] * pow3[l];
                uint16_t xi = ((uint16_t) q * 3) >> 8;
                sum += (xi - 1) * y[i].qs[sizeof(x->qs)*5 + l*sizeof(x->qh) + j];
            }
        }

        sumf += (float) sum * (GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d);
    }

    *s = sumf;
}

void ggml_vec_dot_tq2_0_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_tq2_0 * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;
    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
        int32_t sumi = 0;

        for (size_t j = 0; j < sizeof(x->qs); j += 32) {
            for (size_t l = 0; l < 4; ++l) {
                for (size_t k = 0; k < 32; ++k) {
                    sumi += y[i].qs[j*4 + l*32 + k] * (((x[i].qs[j + k] >> (l*2)) & 3) - 1);
                }
            }
        }

        const float d = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);

        sumf += (float) sumi * d;
    }

    *s = sumf;
}

void ggml_vec_dot_q2_K_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q2_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;

    for (int i = 0; i < nb; ++i) {

        const uint8_t * q2 = x[i].qs;
        const  int8_t * q8 = y[i].qs;
        const uint8_t * sc = x[i].scales;

        int summs = 0;
        for (int j = 0; j < 16; ++j) {
            summs += y[i].bsums[j] * (sc[j] >> 4);
        }

        const float dall = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dmin = y[i].d * GGML_CPU_FP16_TO_FP32(x[i].dmin);

        int isum = 0;
        int is = 0;
        int d;
        for (int k = 0; k < QK_K/128; ++k) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                d = sc[is++] & 0xF;
                int isuml = 0;
                for (int l =  0; l < 16; ++l) isuml += q8[l] * ((q2[l] >> shift) & 3);
                isum += d * isuml;
                d = sc[is++] & 0xF;
                isuml = 0;
                for (int l = 16; l < 32; ++l) isuml += q8[l] * ((q2[l] >> shift) & 3);
                isum += d * isuml;
                shift += 2;
                q8 += 32;
            }
            q2 += 32;
        }
        sumf += dall * isum - dmin * summs;
    }
    *s = sumf;
}

void ggml_vec_dot_q3_K_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;

    const block_q3_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    // scalar version
    // This function is written like this so the compiler can manage to vectorize most of it
    // Using -Ofast, GCC and clang manage to produce code that is within a factor of 2 or so from the
    // manually vectorized version above. Every other version I tried would run at least 4 times slower.
    // The ideal situation would be if we could just write the code once, and the compiler would
    // automatically produce the best possible set of machine instructions, instead of us having to manually
    // write vectorized versions for AVX, ARM_NEON, etc.

    int8_t  aux8[QK_K];
    int16_t aux16[8];
    float   sums [8];
    int32_t aux32[8];
    memset(sums, 0, 8*sizeof(float));

    uint32_t auxs[4];
    const int8_t * scales = (const int8_t*)auxs;

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * GGML_RESTRICT q3 = x[i].qs;
        const uint8_t * GGML_RESTRICT hm = x[i].hmask;
        const  int8_t * GGML_RESTRICT q8 = y[i].qs;
        memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * GGML_RESTRICT a = aux8;
        uint8_t m = 1;
        for (int j = 0; j < QK_K; j += 128) {
            for (int l = 0; l < 32; ++l) a[l] = q3[l] & 3;
            for (int l = 0; l < 32; ++l) a[l] -= (hm[l] & m ? 0 : 4);
            a += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) a[l] = (q3[l] >> 2) & 3;
            for (int l = 0; l < 32; ++l) a[l] -= (hm[l] & m ? 0 : 4);
            a += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) a[l] = (q3[l] >> 4) & 3;
            for (int l = 0; l < 32; ++l) a[l] -= (hm[l] & m ? 0 : 4);
            a += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) a[l] = (q3[l] >> 6) & 3;
            for (int l = 0; l < 32; ++l) a[l] -= (hm[l] & m ? 0 : 4);
            a += 32; m <<= 1;
            q3 += 32;
        }
        a = aux8;

        memcpy(auxs, x[i].scales, 12);
        uint32_t tmp = auxs[2];
        auxs[2] = ((auxs[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        auxs[3] = ((auxs[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        auxs[0] = (auxs[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        auxs[1] = (auxs[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        for (int j = 0; j < QK_K/16; ++j) {
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += (scales[j] - 32) * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += (scales[j] - 32) * aux16[l];
            q8 += 8; a += 8;
        }
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void ggml_vec_dot_q4_K_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q4_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    uint32_t utmp[4];

    const uint8_t * scales = (const uint8_t*)&utmp[0];
    const uint8_t * mins   = (const uint8_t*)&utmp[2];

    int8_t  aux8[QK_K];
    int16_t aux16[8];
    float   sums [8];
    int32_t aux32[8];
    memset(sums, 0, 8*sizeof(float));

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * GGML_RESTRICT q4 = x[i].qs;
        const  int8_t * GGML_RESTRICT q8 = y[i].qs;
        memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * GGML_RESTRICT a = aux8;
        for (int j = 0; j < QK_K/64; ++j) {
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l] & 0xF);
            a += 32;
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l]  >> 4);
            a += 32; q4 += 32;
        }
        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        int sumi = 0;
        for (int j = 0; j < QK_K/16; ++j) sumi += y[i].bsums[j] * mins[j/2];
        a = aux8;
        int is = 0;
        for (int j = 0; j < QK_K/32; ++j) {
            int32_t scale = scales[is++];
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
        }
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
        const float dmin = GGML_CPU_FP16_TO_FP32(x[i].dmin) * y[i].d;
        sumf -= dmin * sumi;
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void ggml_vec_dot_q5_K_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy,  size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q5_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    uint32_t utmp[4];

    const uint8_t * scales = (const uint8_t*)&utmp[0];
    const uint8_t * mins   = (const uint8_t*)&utmp[2];

    int8_t  aux8[QK_K];
    int16_t aux16[8];
    float   sums [8];
    int32_t aux32[8];
    memset(sums, 0, 8*sizeof(float));

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * GGML_RESTRICT q4 = x[i].qs;
        const uint8_t * GGML_RESTRICT hm = x[i].qh;
        const  int8_t * GGML_RESTRICT q8 = y[i].qs;
        memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * GGML_RESTRICT a = aux8;
        uint8_t m = 1;
        for (int j = 0; j < QK_K/64; ++j) {
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l] & 0xF);
            for (int l = 0; l < 32; ++l) a[l] += (hm[l] & m ? 16 : 0);
            a += 32; m <<= 1;
            for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l]  >> 4);
            for (int l = 0; l < 32; ++l) a[l] += (hm[l] & m ? 16 : 0);
            a += 32; m <<= 1;
            q4 += 32;
        }
        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        int sumi = 0;
        for (int j = 0; j < QK_K/16; ++j) sumi += y[i].bsums[j] * mins[j/2];
        a = aux8;
        int is = 0;
        for (int j = 0; j < QK_K/32; ++j) {
            int32_t scale = scales[is++];
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
        }
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
        const float dmin = GGML_CPU_FP16_TO_FP32(x[i].dmin) * y[i].d;
        sumf -= dmin * sumi;
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void ggml_vec_dot_q6_K_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_q6_K * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    int8_t  aux8[QK_K];
    int16_t aux16[8];
    float   sums [8];
    int32_t aux32[8];
    memset(sums, 0, 8*sizeof(float));

    float sumf = 0;
    for (int i = 0; i < nb; ++i) {
        const uint8_t * GGML_RESTRICT q4 = x[i].ql;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const  int8_t * GGML_RESTRICT q8 = y[i].qs;
        memset(aux32, 0, 8*sizeof(int32_t));
        int8_t * GGML_RESTRICT a = aux8;
        for (int j = 0; j < QK_K; j += 128) {
            for (int l = 0; l < 32; ++l) {
                a[l +  0] = (int8_t)((q4[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                a[l + 32] = (int8_t)((q4[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                a[l + 64] = (int8_t)((q4[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                a[l + 96] = (int8_t)((q4[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            }
            a  += 128;
            q4 += 64;
            qh += 32;
        }
        a = aux8;
        int is = 0;
        for (int j = 0; j < QK_K/16; ++j) {
            int scale = x[i].scales[is++];
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; ++l) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; ++l) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
        }
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];
    }
    for (int l = 0; l < 8; ++l) sumf += sums[l];
    *s = sumf;
}

void ggml_vec_dot_iq2_xxs_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq2_xxs * GGML_RESTRICT x = vx;
    const block_q8_K    * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    uint32_t aux32[2];
    const uint8_t * aux8 = (const uint8_t *)aux32;

    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint16_t * GGML_RESTRICT q2 = x[i].qs;
        const int8_t   * GGML_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            memcpy(aux32, q2, 2*sizeof(uint32_t));
            q2 += 4;
            const uint32_t ls = 2*(aux32[1] >> 28) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2xxs_grid + aux8[l]);
                const uint8_t  signs = ksigns_iq2xs[(aux32[1] >> 7*l) & 127];
                for (int j = 0; j < 8; ++j) {
                    sumi += grid[j] * q8[j] * (signs & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            bsum += sumi * ls;
        }
        sumf += d * bsum;
    }
    *s = 0.125f * sumf;
}

void ggml_vec_dot_iq2_xs_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq2_xs * GGML_RESTRICT x = vx;
    const block_q8_K   * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint16_t * GGML_RESTRICT q2 = x[i].qs;
        const uint8_t  * GGML_RESTRICT sc = x[i].scales;
        const int8_t   * GGML_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            const uint16_t ls1 = 2*(sc[ib32] & 0xf) + 1;
            const uint16_t ls2 = 2*(sc[ib32] >>  4) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 2; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2xs_grid + (q2[l] & 511));
                const uint8_t  signs = ksigns_iq2xs[q2[l] >> 9];
                for (int j = 0; j < 8; ++j) {
                    sumi += grid[j] * q8[j] * (signs & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            bsum += sumi * ls1;
            sumi = 0;
            for (int l = 2; l < 4; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2xs_grid + (q2[l] & 511));
                const uint8_t  signs = ksigns_iq2xs[q2[l] >> 9];
                for (int j = 0; j < 8; ++j) {
                    sumi += grid[j] * q8[j] * (signs & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            bsum += sumi * ls2;
            q2 += 4;
        }
        sumf += d * bsum;
    }
    *s = 0.125f * sumf;
}

void ggml_vec_dot_iq2_s_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq2_s * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;
    for (int i = 0; i < nb; i++) {

        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const int8_t  * q8 = y[i].qs;
        const uint8_t * qs = x[i].qs;
        const uint8_t * qh = x[i].qh;
        const uint8_t * signs = qs + QK_K/8;

        int bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            int ls1 = 1 + 2*(x[i].scales[ib32] & 0xf);
            int ls2 = 1 + 2*(x[i].scales[ib32] >>  4);
            int sumi1 = 0, sumi2 = 0;
            for (int l = 0; l < 2; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2s_grid + (qs[l] | (qh[ib32] << (8-2*l) & 0x300)));
                for (int j = 0; j < 8; ++j) {
                    sumi1 += q8[j] * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            for (int l = 2; l < 4; ++l) {
                const uint8_t * grid = (const uint8_t *)(iq2s_grid + (qs[l] | (qh[ib32] << (8-2*l) & 0x300)));
                for (int j = 0; j < 8; ++j) {
                    sumi2 += q8[j] * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1 : 1);
                }
                q8 += 8;
            }
            bsum += ls1 * sumi1 + ls2 * sumi2;
            qs += 4;
            signs += 4;
        }

        sumf += d * bsum;
    }

    *s = 0.125f * sumf;
}

void ggml_vec_dot_iq3_xxs_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq3_xxs * GGML_RESTRICT x = vx;
    const block_q8_K    * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    uint32_t aux32;

    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint8_t * GGML_RESTRICT q3 = x[i].qs;
        const uint8_t * GGML_RESTRICT gas = x[i].qs + QK_K/4;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            memcpy(&aux32, gas, sizeof(uint32_t)); gas += sizeof(uint32_t);
            const uint32_t ls = 2*(aux32 >> 28) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid1 = (const uint8_t *)(iq3xxs_grid + q3[2*l+0]);
                const uint8_t * grid2 = (const uint8_t *)(iq3xxs_grid + q3[2*l+1]);
                const uint8_t  signs = ksigns_iq2xs[(aux32 >> 7*l) & 127];
                for (int j = 0; j < 4; ++j) {
                    sumi += grid1[j] * q8[j+0] * (signs & kmask_iq2xs[j+0] ? -1 : 1);
                    sumi += grid2[j] * q8[j+4] * (signs & kmask_iq2xs[j+4] ? -1 : 1);
                }
                q8 += 8;
            }
            q3 += 8;
            bsum += sumi * ls;
        }
        sumf += d * bsum;
    }
    *s = 0.25f * sumf;
}

void ggml_vec_dot_iq3_s_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq3_s * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0.f;
    for (int i = 0; i < nb; ++i) {
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        const uint8_t * GGML_RESTRICT qs = x[i].qs;
        const uint8_t * GGML_RESTRICT qh = x[i].qh;
        const uint8_t * GGML_RESTRICT signs = x[i].signs;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;
        int32_t bsum = 0;
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            const uint32_t ls1 = 2*(x[i].scales[ib32/2] & 0xf) + 1;
            const uint32_t ls2 = 2*(x[i].scales[ib32/2] >>  4) + 1;
            int32_t sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid1 = (const uint8_t *)(iq3s_grid + (qs[2*l+0] | ((qh[ib32+0] << (8-2*l)) & 256)));
                const uint8_t * grid2 = (const uint8_t *)(iq3s_grid + (qs[2*l+1] | ((qh[ib32+0] << (7-2*l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    sumi += grid1[j] * q8[j+0] * (signs[l] & kmask_iq2xs[j+0] ? -1 : 1);
                    sumi += grid2[j] * q8[j+4] * (signs[l] & kmask_iq2xs[j+4] ? -1 : 1);
                }
                q8 += 8;
            }
            qs += 8;
            signs += 4;
            bsum += sumi * ls1;
            sumi = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t * grid1 = (const uint8_t *)(iq3s_grid + (qs[2*l+0] | ((qh[ib32+1] << (8-2*l)) & 256)));
                const uint8_t * grid2 = (const uint8_t *)(iq3s_grid + (qs[2*l+1] | ((qh[ib32+1] << (7-2*l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    sumi += grid1[j] * q8[j+0] * (signs[l] & kmask_iq2xs[j+0] ? -1 : 1);
                    sumi += grid2[j] * q8[j+4] * (signs[l] & kmask_iq2xs[j+4] ? -1 : 1);
                }
                q8 += 8;
            }
            qs += 8;
            signs += 4;
            bsum += sumi * ls2;
        }
        sumf += d * bsum;
    }
    *s = sumf;
}

void ggml_vec_dot_iq1_s_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq1_s * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;
    for (int i = 0; i < nb; i++) {

        const int8_t   * q8 = y[i].qs;
        const uint8_t  * qs = x[i].qs;
        const uint16_t * qh = x[i].qh;

        int sumi = 0, sumi1 = 0;
        for (int ib = 0; ib < QK_K/32; ++ib) {
            const int ls = 2*((qh[ib] >> 12) & 7) + 1;
            const int delta = qh[ib] & 0x8000 ? -1 : 1;
            int lsum = 0;
            for (int l = 0; l < 4; ++l) {
                const int8_t * grid = (const int8_t *)(iq1s_grid + (qs[l] | (((qh[ib] >> 3*l) & 7) << 8)));
                for (int j = 0; j < 8; ++j) {
                    lsum += q8[j] * grid[j];
                }
                q8 += 8;
            }
            sumi  += ls * lsum;
            sumi1 += ls * delta * (y[i].bsums[2*ib+0] + y[i].bsums[2*ib+1]);
            qs += 4;
        }

        sumf += GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d * (sumi + IQ1S_DELTA * sumi1);
    }

    *s = sumf;
}

void ggml_vec_dot_iq1_m_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_K == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_iq1_m * GGML_RESTRICT x = vx;
    const block_q8_K  * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    iq1m_scale_t scale;

    int sum1[2], sum2[2], delta[4];

    float sumf = 0;
    for (int i = 0; i < nb; i++) {

        const int8_t   * q8 = y[i].qs;
        const uint8_t  * qs = x[i].qs;
        const uint8_t  * qh = x[i].qh;
        const uint16_t * sc = (const uint16_t *)x[i].scales;

        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);

        int sumi1 = 0, sumi2 = 0;
        for (int ib = 0; ib < QK_K/32; ++ib) {
            delta[0] = qh[0] & 0x08 ? -1 : 1;
            delta[1] = qh[0] & 0x80 ? -1 : 1;
            delta[2] = qh[1] & 0x08 ? -1 : 1;
            delta[3] = qh[1] & 0x80 ? -1 : 1;
            sum1[0] = sum1[1] = sum2[0] = sum2[1] = 0;
            for (int l = 0; l < 4; ++l) {
                const int8_t * grid = (const int8_t *)(iq1s_grid + (qs[l] | (((uint16_t)qh[l/2] << (8 - 4*(l%2))) & 0x700)));
                int lsum1 = 0, lsum2 = 0;
                for (int j = 0; j < 8; ++j) {
                    lsum1 += q8[j] * grid[j];
                    lsum2 += q8[j];
                }
                q8 += 8;
                sum1[l/2] += lsum1;
                sum2[l/2] += lsum2*delta[l];
            }

            const int ls1 = 2*((sc[ib/2] >> (6*(ib%2)+0)) & 0x7) + 1;
            const int ls2 = 2*((sc[ib/2] >> (6*(ib%2)+3)) & 0x7) + 1;

            sumi1 += sum1[0] * ls1 + sum1[1] * ls2;
            sumi2 += sum2[0] * ls1 + sum2[1] * ls2;
            qs += 4;
            qh += 2;
        }

        sumf += GGML_CPU_FP16_TO_FP32(scale.f16) * y[i].d * (sumi1 + IQ1M_DELTA * sumi2);
    }

    *s = sumf;
}

void ggml_vec_dot_iq4_nl_q8_0_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK4_NL == 0);
    static_assert(QK4_NL == QK8_0, "QK4_NL and QK8_0 must be the same");

    const block_iq4_nl * GGML_RESTRICT x = vx;
    const block_q8_0   * GGML_RESTRICT y = vy;

    const int nb = n / QK4_NL;

    int ib = 0;
    float sumf = 0;

    for (; ib < nb; ++ib) {
        const float d = GGML_CPU_FP16_TO_FP32(y[ib].d)*GGML_CPU_FP16_TO_FP32(x[ib].d);
        int sumi1 = 0, sumi2 = 0;
        for (int j = 0; j < QK4_NL/2; ++j) {
            sumi1 += y[ib].qs[j+       0] * kvalues_iq4nl[x[ib].qs[j] & 0xf];
            sumi2 += y[ib].qs[j+QK4_NL/2] * kvalues_iq4nl[x[ib].qs[j] >>  4];
        }
        sumf += d * (sumi1 + sumi2);
    }
    *s = sumf;
}

void ggml_vec_dot_iq4_xs_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);
    assert(n % QK_K == 0);

    const block_iq4_xs * GGML_RESTRICT x = vx;
    const block_q8_K   * GGML_RESTRICT y = vy;

    const int nb = n / QK_K;

    float sumf = 0;
    for (int ibl = 0; ibl < nb; ++ibl) {
        const float d4d8 = GGML_CPU_FP16_TO_FP32(x[ibl].d) * y[ibl].d;
        uint16_t h = x[ibl].scales_h;
        const uint8_t * qs = x[ibl].qs;
        const int8_t  * q8 = y[ibl].qs;
        for (int ib = 0; ib < QK_K/32; ib += 2) {
            const uint8_t ls1 = (x[ibl].scales_l[ib/2] & 0xf) | ((h << 4) & 0x30);
            const uint8_t ls2 = (x[ibl].scales_l[ib/2] >>  4) | ((h << 2) & 0x30);
            h >>= 4;
            const float d1 = d4d8*(ls1 - 32);
            const float d2 = d4d8*(ls2 - 32);
            int sumi1 = 0, sumi2 = 0;
            for (int j = 0; j < 16; ++j) {
                sumi1 += q8[j+ 0] * kvalues_iq4nl[qs[j] & 0xf];
                sumi2 += q8[j+16] * kvalues_iq4nl[qs[j] >>  4];
            }
            sumf += d1 * (sumi1 + sumi2);
            qs += 16;
            q8 += 32;
            sumi1 = sumi2 = 0;
            for (int j = 0; j < 16; ++j) {
                sumi1 += q8[j+ 0] * kvalues_iq4nl[qs[j] & 0xf];
                sumi2 += q8[j+16] * kvalues_iq4nl[qs[j] >>  4];
            }
            sumf += d2 * (sumi1 + sumi2);
            qs += 16;
            q8 += 32;
        }
    }
    *s = sumf;
}

// ============================ 4-bit non-linear quants

void quantize_row_iq4_nl(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    assert(k % QK4_NL == 0);
    quantize_row_iq4_nl_ref(x, y, k);
}

void quantize_row_iq4_xs(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_K == 0);
    quantize_iq4_xs(x, y, 1, k, NULL);
}

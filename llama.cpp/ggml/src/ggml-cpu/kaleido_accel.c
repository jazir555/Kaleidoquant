#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define PROF_TSC() __rdtsc()
#else
#define PROF_TSC() 0ULL
#endif

#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

// Section cycle counters for decoder profiling (prof_get ids):
// 0 kq48 pred loop, 1 kq48 bounds+escbits, 2 kq48 unpack, 3 kq48 escvals,
// 4 kal4 bounds loop, 5 kal4 unpack, 6 kal4 escape/rest
static uint64_t prof_cycles[7];
EXPORT uint64_t prof_get(int id) { return (id >= 0 && id < 7) ? prof_cycles[id] : 0; }
EXPORT void prof_reset(void) { for (int i = 0; i < 7; i++) prof_cycles[i] = 0; }

typedef struct {
    uint8_t *out;
    size_t cap;
    size_t len;
    unsigned __int128 acc;
    int nbits;
    int err;
} BW;

typedef struct {
    const uint8_t *buf;
    size_t len;
    size_t pos;
    unsigned __int128 acc;
    int nbits;
    int err;
} BR;

static int bitlen128(unsigned __int128 x) {
    uint64_t hi = (uint64_t) (x >> 64);
    if (hi) return 128 - __builtin_clzll(hi);
    uint64_t lo = (uint64_t) x;
    return lo ? 64 - __builtin_clzll(lo) : 0;
}

static int bw_write(BW *bw, uint64_t v, int bits) {
    if (bw->err) return -1;
    if (bits == 0) return 0;
    if (bits < 0 || bits > 64) { bw->err = 1; return -1; }
    unsigned __int128 mask = (bits == 64) ? ~(unsigned __int128)0 : ((((unsigned __int128)1) << bits) - 1);
    bw->acc |= (((unsigned __int128)v) & mask) << bw->nbits;
    bw->nbits += bits;
    while (bw->nbits >= 8) {
        if (bw->len >= bw->cap) { bw->err = 1; return -1; }
        bw->out[bw->len++] = (uint8_t)(bw->acc & 255u);
        bw->acc >>= 8;
        bw->nbits -= 8;
    }
    return 0;
}

static uint64_t br_read(BR *br, int bits) {
    if (br->err) return 0;
    if (bits == 0) return 0;
    if (bits < 0 || bits > 64) { br->err = 1; return 0; }
    while (br->nbits < bits) {
        if (br->pos >= br->len) { br->err = 1; return 0; }
        br->acc |= ((unsigned __int128)br->buf[br->pos++]) << br->nbits;
        br->nbits += 8;
    }
    unsigned __int128 mask = (bits == 64) ? ~(unsigned __int128)0 : ((((unsigned __int128)1) << bits) - 1);
    uint64_t v = (uint64_t)(br->acc & mask);
    br->acc >>= bits;
    br->nbits -= bits;
    return v;
}

// Bulk byte reader (escape int8 values): extract bytes from the accumulator
// directly instead of per-byte br_read(8) calls.
static int br_read_u8_bulk(BR *br, uint8_t *out, int64_t n) {
    if (br->err) return -1;
    for (int64_t i = 0; i < n; i++) {
        while (br->nbits < 8) {
            if (br->pos >= br->len) { br->err = 1; return -1; }
            br->acc |= ((unsigned __int128) br->buf[br->pos++]) << br->nbits;
            br->nbits += 8;
        }
        out[i] = (uint8_t) (br->acc & 0xFFu);
        br->acc >>= 8;
        br->nbits -= 8;
    }
    return br->err ? -1 : 0;
}

// Bulk single-bit reader for escape/flag arrays: refill 8 bytes at a time
// and extract bits from the accumulator directly (avoids per-bit br_read
// call + mask/shift overhead). invert=1 stores bit^1 (KQ48 escape flags).
static int br_read_bits(BR *br, uint8_t *out, int64_t n, int invert) {
    if (br->err) return -1;
    for (int64_t i = 0; i < n; i++) {
        while (br->nbits < 8) {
            if (br->pos >= br->len) { br->err = 1; return -1; }
            br->acc |= ((unsigned __int128) br->buf[br->pos++]) << br->nbits;
            br->nbits += 8;
        }
        uint64_t b = (uint64_t) (br->acc & 1u);
        br->acc >>= 1;
        br->nbits -= 1;
        out[i] = (uint8_t) (b ^ (uint64_t) invert);
    }
    return br->err ? -1 : 0;
}

static int prod_needs_flush(unsigned __int128 prod, int64_t K);
static void init_div_magic(void);

static int pack_mixed(BW *bw, const int32_t *offs, const int32_t *rads, int64_t n) {
    init_div_magic();
    unsigned __int128 acc = 0;
    unsigned __int128 prod = 1;
    const unsigned __int128 LIM = ((unsigned __int128)1) << 64;
    for (int64_t i = 0; i < n; i++) {
        int64_t K = rads[i];
        if (K <= 1) continue;
        if (prod_needs_flush(prod, K)) {
            if (prod > 1 && bw_write(bw, (uint64_t)acc, bitlen128(prod - 1))) return -1;
            acc = 0;
            prod = 1;
        }
        acc = acc * (unsigned __int128)K + (uint64_t)(uint32_t)offs[i];
        prod *= (unsigned __int128)K;
    }
    if (prod > 1 && bw_write(bw, (uint64_t)acc, bitlen128(prod - 1))) return -1;
    return 0;
}

// Reciprocal-multiplication division for unpack_mixed: magic[K] =
// ceil(2^64/K) for K in [2, 65536]; q_est = mulhi(acc, magic) is within
// one of the true quotient, corrected by the loops in divmod_fast().
#define DIV_MAGIC_MAX 65536
static uint64_t div_magic[DIV_MAGIC_MAX + 1];
static uint64_t div_thresh[DIV_MAGIC_MAX + 1]; // floor(2^64/K): flush iff prod > thresh
static volatile int div_magic_ready = 0;

static void init_div_magic(void) {
    if (__atomic_load_n(&div_magic_ready, __ATOMIC_ACQUIRE)) return;
    for (uint64_t k = 2; k <= DIV_MAGIC_MAX; k++) {
        unsigned __int128 q = (((unsigned __int128) 1) << 64) / k;
        unsigned __int128 r = (((unsigned __int128) 1) << 64) % k;
        div_thresh[k] = (uint64_t) q;
        div_magic[k] = (uint64_t) (q + (r ? 1 : 0));
    }
    __atomic_store_n(&div_magic_ready, 1, __ATOMIC_RELEASE);
}

// Flush condition prod > floor(2^64/K) without a 128-bit division
// (identical segmentation to the original LIM/K check).
static inline int prod_needs_flush(unsigned __int128 prod, int64_t K) {
    if (K <= DIV_MAGIC_MAX) {
        return (prod >> 64) != 0 || (uint64_t) prod > div_thresh[K];
    }
    return prod > (((unsigned __int128) 1) << 64) / (unsigned __int128) K;
}

// a = q*K + r via reciprocal multiplication (exact; correction loop
// terminates in <=2 iterations for the ceil-magic).
static inline void divmod_fast(uint64_t a, uint64_t K, uint64_t *q_out, uint64_t *r_out) {
    uint64_t q = (uint64_t) (((unsigned __int128) a * div_magic[K]) >> 64);
    __int128 r = (__int128) a - (__int128) q * K;
    while (r < 0) { q--; r += K; }
    while ((uint64_t) r >= K) { q++; r -= K; }
    *q_out = q;
    *r_out = (uint64_t) r;
}

static int unpack_mixed(BR *br, const int32_t *rads, int64_t n, int32_t *out) {
    init_div_magic();
    if (n < 0 || n > 4096) { br->err = 1; return -1; }
    for (int64_t i = 0; i < n; i++) out[i] = 0;
    int64_t idxs[4096];
    int32_t ks[4096];
    int64_t cnt = 0;
    unsigned __int128 prod = 1;
    const unsigned __int128 LIM = ((unsigned __int128)1) << 64;
    for (int64_t i = 0; i < n; i++) {
        int64_t K = rads[i];
        if (K <= 1) continue;
        if (prod_needs_flush(prod, K)) {
            if (cnt > 0) {
                unsigned __int128 acc = br_read(br, bitlen128(prod - 1));
                if (br->err) return -1;
                for (int64_t j = cnt - 1; j >= 0; j--) {
                    uint64_t Kj = (uint64_t)ks[j];
                    if ((Kj & (Kj - 1)) == 0) { /* power-of-two radix: shift/mask, no div */
                        out[idxs[j]] = (int32_t)((uint64_t)acc & (Kj - 1));
                        acc >>= __builtin_ctzll(Kj);
                    } else if (Kj <= DIV_MAGIC_MAX) { /* reciprocal multiplication */
                        uint64_t q, r;
                        divmod_fast((uint64_t) acc, Kj, &q, &r);
                        out[idxs[j]] = (int32_t) r;
                        acc = q;
                    } else {
                        out[idxs[j]] = (int32_t)((uint64_t)acc % Kj);
                        acc /= Kj;
                    }
                }
            }
            cnt = 0;
            prod = 1;
        }
        idxs[cnt] = i;
        ks[cnt] = (int32_t)K;
        cnt++;
        prod *= (unsigned __int128)K;
    }
    if (cnt > 0 && prod > 1) {
        unsigned __int128 acc = br_read(br, bitlen128(prod - 1));
        if (br->err) return -1;
        for (int64_t j = cnt - 1; j >= 0; j--) {
            uint64_t Kj = (uint64_t)ks[j];
            if ((Kj & (Kj - 1)) == 0) {
                out[idxs[j]] = (int32_t)((uint64_t)acc & (Kj - 1));
                acc >>= __builtin_ctzll(Kj);
            } else if (Kj <= DIV_MAGIC_MAX) {
                uint64_t q, r;
                divmod_fast((uint64_t) acc, Kj, &q, &r);
                out[idxs[j]] = (int32_t) r;
                acc = q;
            } else {
                out[idxs[j]] = (int32_t)((uint64_t)acc % Kj);
                acc /= Kj;
            }
        }
    }
    return br->err ? -1 : 0;
}

static double half_to_double(uint16_t h) {
    int sign = (h >> 15) & 1;
    int exp = (h >> 10) & 31;
    int frac = h & 1023;
    if (exp == 0) {
        if (frac == 0) return sign ? -0.0 : 0.0;
        double v = ldexp((double)frac, -24);
        return sign ? -v : v;
    }
    if (exp == 31) {
        if (frac) return NAN;
        return sign ? -INFINITY : INFINITY;
    }
    double v = ldexp((double)(1024 + frac), exp - 25);
    return sign ? -v : v;
}

static uint16_t bf16_floor_code_slow(double x) {
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    int sign = (int)((u >> 63) & 1u);
    int exp64 = (int)((u >> 52) & 0x7ffu);
    uint64_t mant = u & ((1ULL << 52) - 1ULL);
    int is_nan = (exp64 == 2047 && mant != 0);
    int is_inf = (exp64 == 2047 && mant == 0);
    int is_zero = (exp64 == 0 && mant == 0);
    if (is_nan || (is_inf && sign)) return 0xFF80u;
    if (is_inf) return 0x7F80u;
    int exp_bf = exp64 - 896;
    uint16_t t = 0;
    int inex = 0;
    if (exp_bf >= 1 && exp_bf <= 254) {
        t = (uint16_t)((sign << 15) | (exp_bf << 7) | (uint16_t)(mant >> 45));
        inex = (mant & ((1ULL << 45) - 1ULL)) != 0;
    } else if (exp_bf >= 255 && !is_nan && !is_inf) {
        t = (uint16_t)((sign << 15) | 0x7F7Fu);
        inex = 1;
    } else if (exp_bf <= 0 && !is_zero) {
        int sh = 46 - exp_bf;
        uint64_t imp = exp64 > 0 ? (1ULL << 52) : 0ULL;
        uint64_t fm = imp | mant;
        uint64_t codebits = 0;
        int lost_nonzero = 1;
        if (sh < 64) {
            codebits = fm >> sh;
            uint64_t lostmask = (sh == 0) ? 0ULL : (((1ULL << sh) - 1ULL));
            lost_nonzero = (fm & lostmask) != 0;
        }
        t = (uint16_t)((sign << 15) | (uint16_t)codebits);
        inex = (sh >= 64) || lost_nonzero;
    }
    if (is_zero) t = (uint16_t)(sign << 15);
    if (sign && inex) t = (uint16_t)(t + 1u);
    return t;
}

// Fast path for normal finite inputs (the overwhelmingly common case in
// kal_bounds): identical result to bf16_floor_code_slow for exp_bf in
// [1,254]; edges (subnormal/inf/nan/zero) fall through to the slow path.
static inline uint16_t bf16_floor_code(double x) {
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    int exp_bf = (int) ((u >> 52) & 0x7ffu) - 896;
    if (exp_bf >= 1 && exp_bf <= 254) {
        int sign = (int) (u >> 63);
        uint16_t t = (uint16_t) ((sign << 15) | (exp_bf << 7) |
                                 (uint16_t) ((u & ((1ULL << 52) - 1ULL)) >> 45));
        if (sign && (u & ((1ULL << 45) - 1ULL))) t = (uint16_t) (t + 1u);
        return t;
    }
    return bf16_floor_code_slow(x);
}

static int32_t lex_of_bf16_code(uint16_t c) {
    if (c & 0x8000u) return -1 - (int32_t)(c & 0x7fffu);
    return (int32_t)(c & 0x7fffu);
}

static int32_t bf16_floor_lex(double x) { return lex_of_bf16_code(bf16_floor_code(x)); }
static int32_t bf16_ceil_lex(double x) { return lex_of_bf16_code((uint16_t)(bf16_floor_code(-x) ^ 0x8000u)); }

static int32_t lex_of_u16(uint16_t u) {
    int32_t mag = (int32_t)(u & 0x7fffu);
    return (u & 0x8000u) ? (-1 - mag) : mag;
}

static uint16_t lex_to_u16(int32_t lex) {
    if (lex < 0) return (uint16_t)(0x8000u | (uint32_t)(-1 - lex));
    return (uint16_t)lex;
}

static void kal_bounds(double d8, int32_t q, int *is_nz, int32_t *ll, int32_t *lh) {
    int valid = isfinite(d8) && d8 > 0.0;
    *is_nz = (valid && q != 0) ? 1 : 0;
    // q==0: ll/lh are never consumed (inb elements are a subset of is_nz;
    // escape bits only clear inb). Skip the two BF16 floor conversions.
    if (!valid || q == 0) { *ll = 0; *lh = 0; return; }
    double lo = ((double)q - 0.5) * d8;
    double hi = ((double)q + 0.5) * d8;
    *ll = bf16_ceil_lex(lo);
    *lh = bf16_floor_lex(hi);
}

static int best_etop_for(const uint16_t *vals, int64_t n) {
    int cnt[256];
    memset(cnt, 0, sizeof(cnt));
    for (int64_t i = 0; i < n; i++) {
        int e = (vals[i] >> 7) & 0xff;
        if (e == 0xff) e = 254;
        cnt[e]++;
    }
    int win = 0;
    for (int e = 0; e < 7; e++) win += cnt[e];
    int best_hits = win;
    int best_etop = 6;
    for (int et = 7; et <= 254; et++) {
        win += cnt[et] - cnt[et - 7];
        if (win >= best_hits) { best_hits = win; best_etop = et; }
    }
    return best_etop;
}

EXPORT void *bw_new(void) { void *p = calloc(1, sizeof(BW)); return p; }
EXPORT void bw_free(void *p) { free(p); }
EXPORT void bw_init(void *p) { if (p) memset(p, 0, sizeof(BW)); }
EXPORT void bw_set_buf(void *p, uint8_t *out, size_t cap) {
    BW *bw = (BW *)p;
    if (!bw) return;
    bw->out = out; bw->cap = cap; bw->len = 0; bw->err = 0;
}
EXPORT size_t bw_len(void *p) { BW *bw = (BW *)p; return bw ? bw->len : 0; }
EXPORT int bw_finish(void *p) {
    BW *bw = (BW *)p;
    if (!bw || bw->err) return -1;
    if (bw->nbits > 0) {
        if (bw->len >= bw->cap) { bw->err = 1; return -1; }
        bw->out[bw->len++] = (uint8_t)(bw->acc & 255u);
        bw->acc = 0;
        bw->nbits = 0;
    }
    return (int)bw->len;
}

EXPORT void *br_new(void) { void *p = calloc(1, sizeof(BR)); return p; }
EXPORT void br_free(void *p) { free(p); }
EXPORT void br_init(void *p) { if (p) memset(p, 0, sizeof(BR)); }
EXPORT void br_set_buf(void *p, const uint8_t *buf, size_t len) {
    BR *br = (BR *)p;
    if (!br) return;
    br->buf = buf; br->len = len; br->pos = 0; br->err = 0;
}
EXPORT size_t br_pos(void *p) { BR *br = (BR *)p; return br ? br->pos : 0; }
EXPORT int br_error(void *p) { BR *br = (BR *)p; return br ? br->err : 1; }
EXPORT int br_at_end(void *p) { BR *br = (BR *)p; return br && !br->err && br->pos == br->len && br->acc == 0; }

EXPORT int encode_kq48_chunk(void *bw_, const uint16_t *d8bits, const uint16_t *predbits,
                             const int32_t *q8, const int32_t *qlo, const int32_t *qhi,
                             const uint8_t *inb, int64_t n, int64_t B) {
    BW *bw = (BW *)bw_;
    if (!bw || bw->err || n < 0 || B <= 0 || B > 4096 || (B % 32) != 0) return -1;
    int32_t offs[4096];
    int32_t rads[4096];
    for (int64_t s = 0; s < n; s += B) {
        int64_t e = s + B; if (e > n) e = n;
        int64_t b0 = s / 32, b1 = e / 32;
        uint64_t _pt0 = PROF_TSC();
        for (int64_t b = b0; b < b1; b++) {
            int pred = predbits[b];
            int actual = d8bits[b];
            int delta = actual - pred;
            if (delta == 0) { if (bw_write(bw, 0, 2)) return -1; }
            else if (delta == 1) { if (bw_write(bw, 1, 2)) return -1; }
            else if (delta == -1) { if (bw_write(bw, 2, 2)) return -1; }
            else { if (bw_write(bw, 3, 2) || bw_write(bw, (uint64_t)actual, 16)) return -1; }
        }
        int has_esc = 0;
        for (int64_t i = s; i < e; i++) if (!inb[i]) { has_esc = 1; break; }
        if (bw_write(bw, has_esc ? 1 : 0, 1)) return -1;
        if (has_esc) {
            for (int64_t i = s; i < e; i++) if (bw_write(bw, inb[i] ? 0 : 1, 1)) return -1;
        }
        int64_t m = 0;
        for (int64_t i = s; i < e; i++) {
            if (inb[i]) { offs[m] = q8[i] - qlo[i]; rads[m] = qhi[i] - qlo[i] + 1; m++; }
        }
        if (pack_mixed(bw, offs, rads, m)) return -1;
        for (int64_t i = s; i < e; i++) {
            if (!inb[i] && bw_write(bw, (uint64_t)(q8[i] & 0xff), 8)) return -1;
        }
    }
    return bw->err ? -1 : 0;
}

EXPORT int encode_kal4_chunk(void *bw_, const uint16_t *u16, const uint16_t *d8bits,
                             const int32_t *q8, int64_t n, int64_t B) {
    BW *bw = (BW *)bw_;
    if (!bw || bw->err || n < 0 || B <= 0 || B > 4096) return -1;
    int32_t offs[4096];
    int32_t rads[4096];
    uint8_t inb[4096];
    uint16_t rem[4096];
    uint16_t nz[4096];
    uint8_t rem_is_nz[4096];
    for (int64_t s = 0; s < n; s += B) {
        int64_t e = s + B; if (e > n) e = n;
        int64_t blen = e - s;
        int has_nz_esc = 0;
        for (int64_t i = s; i < e; i++) {
            double d8 = half_to_double(d8bits[i >> 5]);
            int is_nz; int32_t ll, lh;
            kal_bounds(d8, q8[i], &is_nz, &ll, &lh);
            int32_t lw = lex_of_u16(u16[i]);
            int is_fin = ((u16[i] & 0x7fffu) < 0x7f80u) ? 1 : 0;
            int inn = (is_nz && is_fin && lh >= ll && lw >= ll && lw <= lh) ? 1 : 0;
            inb[i - s] = (uint8_t)inn;
            rem_is_nz[i - s] = (uint8_t)is_nz;
            if (is_nz && !inn) has_nz_esc = 1;
            if (inn) { offs[0] = 0; }
            (void)offs; (void)rads;
        }
        if (bw_write(bw, has_nz_esc ? 1 : 0, 1)) return -1;
        if (has_nz_esc) {
            for (int64_t i = s; i < e; i++) {
                if (rem_is_nz[i - s] && bw_write(bw, inb[i - s] ? 0 : 1, 1)) return -1;
            }
        }
        int64_t m = 0;
        for (int64_t i = s; i < e; i++) {
            if (inb[i - s]) {
                double d8 = half_to_double(d8bits[i >> 5]);
                int is_nz; int32_t ll, lh;
                kal_bounds(d8, q8[i], &is_nz, &ll, &lh);
                int32_t lw = lex_of_u16(u16[i]);
                offs[m] = lw - ll;
                rads[m] = lh - ll + 1;
                m++;
            }
        }
        if (pack_mixed(bw, offs, rads, m)) return -1;
        int64_t rem_len = 0;
        for (int64_t i = s; i < e; i++) if (!inb[i - s]) rem[rem_len++] = u16[i];
        if (rem_len > 0) {
            int all_zero = 1;
            int64_t zero_cnt = 0;
            for (int64_t i = 0; i < rem_len; i++) {
                if (rem[i] != 0) all_zero = 0; else zero_cnt++;
            }
            if (all_zero) {
                if (bw_write(bw, 1, 1)) return -1;
            } else {
                if (bw_write(bw, 0, 1)) return -1;
                int64_t thresh = rem_len / 8;
                if (thresh < 1) thresh = 1;
                int use_zero_bit = zero_cnt > thresh ? 1 : 0;
                if (bw_write(bw, use_zero_bit ? 1 : 0, 1)) return -1;
                int64_t nz_len = 0;
                if (use_zero_bit) {
                    for (int64_t i = 0; i < rem_len; i++) {
                        if (bw_write(bw, rem[i] == 0 ? 1 : 0, 1)) return -1;
                        if (rem[i] != 0) nz[nz_len++] = rem[i];
                    }
                } else {
                    for (int64_t i = 0; i < rem_len; i++) nz[nz_len++] = rem[i];
                }
                int best_etop = best_etop_for(nz, nz_len);
                if (bw_write(bw, (uint64_t)best_etop, 8)) return -1;
                for (int64_t i = 0; i < nz_len; i++) {
                    uint16_t v = nz[i];
                    int sign = (v >> 15) & 1;
                    int exp8 = (v >> 7) & 0xff;
                    int mant = v & 0x7f;
                    int d = best_etop - exp8;
                    if (d >= 0 && d <= 6) {
                        if (bw_write(bw, (uint64_t)d, 3)) return -1;
                    } else {
                        if (bw_write(bw, 7, 3) || bw_write(bw, (uint64_t)exp8, 8)) return -1;
                    }
                    if (bw_write(bw, (uint64_t)sign, 1) || bw_write(bw, (uint64_t)mant, 7)) return -1;
                }
            }
        }
        (void)blen;
    }
    return bw->err ? -1 : 0;
}

// floor/ceil via truncating cast + adjust (exact for |t| <= 1e9, avoids
// libm floor/ceil calls). Clamping identical to the original code.
static int32_t floor_clamped(double t) {
    if (t < -1000000000.0) t = -1000000000.0;
    if (t > 1000000000.0) t = 1000000000.0;
    int64_t v = (int64_t) t;
    if ((double) v > t) v--;
    return (int32_t) v;
}

static int32_t ceil_clamped(double t) {
    if (t < -1000000000.0) t = -1000000000.0;
    if (t > 1000000000.0) t = 1000000000.0;
    int64_t v = (int64_t) t;
    if ((double) v < t) v++;
    return (int32_t) v;
}

// inv_d8 = 1/d8 precomputed per 32-block by the caller (multiplication
// replaces two divisions; the +-1e-9 bias in the formulas absorbs the
// <1e-12 reciprocal rounding difference vs division).
static void q4_to_q8_bounds_one(double d4, int32_t q4, double d8, double inv_d8,
                                int *valid, int32_t *qlo, int32_t *qhi) {
    int ok = isfinite(d4) && d4 > 0.0 && isfinite(d8) && d8 > 0.0;
    *valid = ok;
    double safe_d4 = ok ? d4 : 0.0;
    double lo4 = ((double)q4 - 0.5) * safe_d4;
    double hi4 = ((double)q4 + 0.5) * safe_d4;
    if (q4 == -8) {
        *qlo = -127;
    } else {
        int32_t v = floor_clamped(lo4 * inv_d8 + 0.5 - 1e-9);
        *qlo = v < -127 ? -127 : v;
    }
    if (q4 == 7) {
        *qhi = 127;
    } else {
        int32_t v = ceil_clamped(hi4 * inv_d8 - 0.5 + 1e-9);
        *qhi = v > 127 ? 127 : v;
    }
    if (*qhi < *qlo) *qhi = *qlo;
}

EXPORT int decode_kq48_chunk(void *br_, const uint16_t *predbits, const double *d4per32,
                             const int32_t *q4, uint16_t *d8bits_out, int32_t *q8_out,
                             int64_t n, int64_t B) {
    BR *br = (BR *)br_;
    if (!br || br->err || n < 0 || B <= 0 || B > 4096 || (B % 32) != 0) return -1;
    int32_t qlo[4096];
    int32_t qhi[4096];
    uint8_t valid_[4096];
    uint8_t inb[4096];
    int32_t offs[4096];
    for (int64_t s = 0; s < n; s += B) {
        int64_t e = s + B; if (e > n) e = n;
        int64_t b0 = s / 32, b1 = e / 32;
        uint64_t _pt0 = PROF_TSC();
        for (int64_t b = b0; b < b1; b++) {
            int pred = predbits[b];
            uint64_t code = br_read(br, 2);
            if (br->err) return -1;
            int64_t val;
            if (code == 0) val = pred;
            else if (code == 1) val = (int64_t)pred + 1;
            else if (code == 2) val = (int64_t)pred - 1;
            else val = (int64_t)br_read(br, 16);
            if (br->err || val < 0 || val > 0xffff) return -1;
            d8bits_out[b] = (uint16_t)val;
        }
        prof_cycles[0] += PROF_TSC() - _pt0;
        uint64_t _pt1 = PROF_TSC();
        uint64_t has_esc = br_read(br, 1);
        if (br->err) return -1;
        if (has_esc) {
            if (br_read_bits(br, inb, e - s, 1)) return -1;
        }
        // Bounds only for inb elements (radixes are consumed only for those;
        // validity is a per-block property). Per-block lo/hi tables for the
        // 16 possible q4 values replace per-element multiply work.
        for (int64_t b = b0; b < b1; b++) {
            double d8 = half_to_double(d8bits_out[b]);
            double d4 = d4per32[b];
            int ok = isfinite(d4) && d4 > 0.0 && isfinite(d8) && d8 > 0.0;
            double inv_d8 = ok ? 1.0 / d8 : 1.0;
            double safe_d4 = ok ? d4 : 0.0;
            int64_t i = b * 32 < s ? s : b * 32;
            int64_t i1 = e < (b + 1) * 32 ? e : (b + 1) * 32;
#if defined(__AVX2__)
            if (ok) {
                __m256d sd4 = _mm256_set1_pd(safe_d4);
                __m256d invv = _mm256_set1_pd(inv_d8);
                __m256d halfv = _mm256_set1_pd(0.5);
                __m256d c1e9 = _mm256_set1_pd(1000000000.0);
                __m256d nc1e9 = _mm256_set1_pd(-1000000000.0);
                __m256d bias_lo = _mm256_set1_pd(0.5 - 1e-9);
                __m256d bias_hi = _mm256_set1_pd(-0.5 + 1e-9);
                for (; i + 3 < i1; i += 4) {
                    __m128i q128 = _mm_loadu_si128((const __m128i *) (q4 + i));
                    __m256d qd = _mm256_cvtepi32_pd(q128);
                    __m256d lov = _mm256_mul_pd(_mm256_mul_pd(_mm256_sub_pd(qd, halfv), sd4), invv);
                    __m256d hiv = _mm256_mul_pd(_mm256_mul_pd(_mm256_add_pd(qd, halfv), sd4), invv);
                    lov = _mm256_add_pd(_mm256_min_pd(_mm256_max_pd(lov, nc1e9), c1e9), bias_lo);
                    hiv = _mm256_add_pd(_mm256_min_pd(_mm256_max_pd(hiv, nc1e9), c1e9), bias_hi);
                    __m256i lov_i = _mm256_castsi128_si256(_mm256_cvtpd_epi32(_mm256_floor_pd(lov)));
                    __m256i hiv_i = _mm256_castsi128_si256(_mm256_cvtpd_epi32(_mm256_ceil_pd(hiv)));
                    lov_i = _mm256_max_epi32(lov_i, _mm256_set1_epi32(-127));
                    hiv_i = _mm256_min_epi32(hiv_i, _mm256_set1_epi32(127));
                    __m256i qv = _mm256_castsi128_si256(q128);
                    lov_i = _mm256_blendv_epi8(lov_i, _mm256_set1_epi32(-127),
                                               _mm256_cmpeq_epi32(qv, _mm256_set1_epi32(-8)));
                    hiv_i = _mm256_blendv_epi8(hiv_i, _mm256_set1_epi32(127),
                                               _mm256_cmpeq_epi32(qv, _mm256_set1_epi32(7)));
                    hiv_i = _mm256_max_epi32(hiv_i, lov_i);
                    int32_t tmp_lo[4], tmp_hi[4];
                    _mm_storeu_si128((__m128i *) tmp_lo, _mm256_castsi256_si128(lov_i));
                    _mm_storeu_si128((__m128i *) tmp_hi, _mm256_castsi256_si128(hiv_i));
                    for (int j = 0; j < 4; j++) {
                        if (!has_esc) inb[i - s + j] = 1;
                        if (!has_esc || inb[i - s + j]) {
                            qlo[i - s + j] = tmp_lo[j];
                            qhi[i - s + j] = tmp_hi[j];
                        }
                    }
                }
            }
#endif
            if (i < i1) {
                double lo4t[16], hi4t[16];
                for (int qv = -8; qv <= 7; qv++) {
                    lo4t[qv + 8] = ((double) qv - 0.5) * safe_d4;
                    hi4t[qv + 8] = ((double) qv + 0.5) * safe_d4;
                }
                for (; i < i1; i++) {
                    if (has_esc) {
                        if (!inb[i - s]) continue;
                        if (!ok) return -1;
                    } else {
                        inb[i - s] = (uint8_t) ok;
                        if (!ok) continue;
                    }
                    int q4v = q4[i];
                    int32_t qlo_v, qhi_v;
                    if (q4v == -8) qlo_v = -127;
                    else { int32_t v = floor_clamped(lo4t[q4v + 8] * inv_d8 + 0.5 - 1e-9); qlo_v = v < -127 ? -127 : v; }
                    if (q4v == 7) qhi_v = 127;
                    else { int32_t v = ceil_clamped(hi4t[q4v + 8] * inv_d8 - 0.5 + 1e-9); qhi_v = v > 127 ? 127 : v; }
                    if (qhi_v < qlo_v) qhi_v = qlo_v;
                    qlo[i - s] = qlo_v;
                    qhi[i - s] = qhi_v;
                }
            }
        }
        prof_cycles[1] += PROF_TSC() - _pt1;
        int32_t rads[4096];
        int64_t m = 0;
        int64_t in_idx[4096];
        for (int64_t i = s; i < e; i++) {
            if (inb[i - s]) { in_idx[m] = i - s; rads[m] = qhi[i - s] - qlo[i - s] + 1; m++; }
        }
        uint64_t _pt2 = PROF_TSC();
        int _urc = unpack_mixed(br, rads, m, offs);
        prof_cycles[2] += PROF_TSC() - _pt2;
        if (_urc) return -1;
        for (int64_t j = 0; j < m; j++) {
            int64_t li = in_idx[j];
            q8_out[s + li] = qlo[li] + offs[j];
        }
        {
            uint64_t _pt3 = PROF_TSC();
            int64_t cnt = 0;
            for (int64_t i = s; i < e; i++) if (!inb[i - s]) cnt++;
            uint8_t tmp_[4096];
            if (br_read_u8_bulk(br, tmp_, cnt)) return -1;
            int64_t cur = 0;
            for (int64_t i = s; i < e; i++) if (!inb[i - s]) {
                uint32_t v = tmp_[cur++];
                q8_out[i] = v >= 128 ? (int32_t)v - 256 : (int32_t)v;
            }
            prof_cycles[3] += PROF_TSC() - _pt3;
        }
    }
    return br->err ? -1 : 0;
}

static uint16_t double_to_half_nonneg(double x);

// Fused Q4_0 block decode + KQ48 decode: computes d4/pred/q4s from packed
// Q4_0 bytes in C (bit-identical to the Python decode_ggml_q4_0_blocks +
// pred_bits path), then delegates to decode_kq48_chunk.
EXPORT int decode_kq48_from_q4(void *br_, const uint8_t *q4bytes, uint16_t *d8bits_out,
                               int32_t *q8_out, int64_t n, int64_t B) {
    if (!br_ || !q4bytes || n < 0 || (n % 32) != 0) return -1;
    const int64_t nb = n / 32;
    double *d4buf = (double *) malloc((size_t) (nb > 0 ? nb : 1) * sizeof(double));
    uint16_t *predbuf = (uint16_t *) malloc((size_t) (nb > 0 ? nb : 1) * sizeof(uint16_t));
    int32_t *q4buf = (int32_t *) malloc((size_t) (n > 0 ? n : 1) * sizeof(int32_t));
    if (!d4buf || !predbuf || !q4buf) { free(d4buf); free(predbuf); free(q4buf); return -1; }
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *blk = q4bytes + b * 18;
        uint16_t dbits;
        memcpy(&dbits, blk, 2);
        double d4 = half_to_double(dbits);
        d4buf[b] = d4;
        uint16_t pred = 0;
        if (isfinite(d4) && d4 > 0.0) {
            double v = d4 * (7.0 / 127.0);
            if (v > 65504.0) v = 65504.0;
            pred = double_to_half_nonneg(v);
        }
        predbuf[b] = pred;
        const uint8_t *qs = blk + 2;
        for (int j = 0; j < 16; j++) q4buf[b * 32 + j] = (qs[j] & 0xF) - 8;
        for (int j = 16; j < 32; j++) q4buf[b * 32 + j] = (qs[j - 16] >> 4) - 8;
    }
    int rc = decode_kq48_chunk(br_, predbuf, d4buf, q4buf, d8bits_out, q8_out, n, B);
    free(d4buf);
    free(predbuf);
    free(q4buf);
    return rc;
}

#if defined(__AVX2__)
// Vectorized bf16_floor_lex for 4 doubles. Caller guarantees all lanes are
// normal-range (exp_bf in [1,254]) via bf16_exp_ok_vec; semantics identical
// to the scalar bf16_floor_lex on that domain.
static inline __m256i bf16_floor_lex_vec(__m256d x) {
    __m256i u = _mm256_castpd_si256(x);
    __m256i sign = _mm256_srli_epi64(u, 63);
    __m256i exp_bf = _mm256_sub_epi64(_mm256_and_si256(_mm256_srli_epi64(u, 52), _mm256_set1_epi64x(0x7ff)),
                                     _mm256_set1_epi64x(896));
    __m256i mant = _mm256_and_si256(u, _mm256_set1_epi64x((1ULL << 52) - 1ULL));
    __m256i t = _mm256_or_si256(_mm256_slli_epi64(sign, 15),
                                _mm256_or_si256(_mm256_slli_epi64(exp_bf, 7), _mm256_srli_epi64(mant, 45)));
    __m256i inex = _mm256_and_si256(sign, _mm256_cmpgt_epi64(_mm256_and_si256(mant, _mm256_set1_epi64x((1ULL << 45) - 1ULL)),
                                                             _mm256_setzero_si256()));
    t = _mm256_add_epi64(t, inex);
    __m256i mag = _mm256_and_si256(t, _mm256_set1_epi64x(0x7fff));
    __m256i neg01 = _mm256_and_si256(_mm256_srli_epi64(t, 15), _mm256_set1_epi64x(1));
    __m256i negmask = _mm256_sub_epi64(_mm256_setzero_si256(), neg01); // 0 or ~0 per lane
    return _mm256_blendv_epi8(mag, _mm256_sub_epi64(_mm256_set1_epi64x(-1), mag), negmask);
}

static inline __m256i bf16_ceil_lex_vec(__m256d x) {
    __m256d nx = _mm256_xor_pd(x, _mm256_set1_pd(-0.0));
    return _mm256_sub_epi64(_mm256_set1_epi64x(-1), bf16_floor_lex_vec(nx));
}

static inline int bf16_exp_ok_vec(__m256d x) {
    __m256i u = _mm256_castpd_si256(x);
    __m256i exp_bf = _mm256_sub_epi64(_mm256_and_si256(_mm256_srli_epi64(u, 52), _mm256_set1_epi64x(0x7ff)),
                                     _mm256_set1_epi64x(896));
    __m256i m = _mm256_and_si256(_mm256_cmpgt_epi64(exp_bf, _mm256_setzero_si256()),
                                 _mm256_cmpgt_epi64(_mm256_set1_epi64x(254), exp_bf));
    return _mm256_movemask_pd(_mm256_castsi256_pd(m)) == 0xF;
}
#endif

EXPORT int decode_kal4_chunk(void *br_, const uint16_t *d8bits, const int32_t *q8,
                             uint16_t *u16_out, int64_t n, int64_t B) {
    BR *br = (BR *)br_;
    if (!br || br->err || n < 0 || B <= 0 || B > 4096) return -1;
    int32_t rem_idx[4096];
    int32_t nz_idx[4096];
    uint8_t is_nz_arr[4096];
    uint8_t inb[4096];
    int32_t ll_arr[4096];
    int32_t lh_arr[4096];
    for (int64_t s = 0; s < n; s += B) {
        int64_t e = s + B; if (e > n) e = n;
        uint64_t _kt0 = PROF_TSC();
        for (int64_t bb = s / 32; bb <= (e - 1) / 32; bb++) {
            double d8 = half_to_double(d8bits[bb]);
            int64_t i0 = bb * 32 < s ? s : bb * 32;
            int64_t i1 = e < (bb + 1) * 32 ? e : (bb + 1) * 32;
            int64_t i = i0;
#if defined(__AVX2__)
            if (isfinite(d8) && d8 > 0.0) {
                __m256d d8v = _mm256_set1_pd(d8);
                __m256d halfv = _mm256_set1_pd(0.5);
                for (; i + 3 < i1; i += 4) {
                    __m128i q128 = _mm_loadu_si128((const __m128i *) (q8 + i));
                    __m256d qd = _mm256_cvtepi32_pd(q128);
                    __m256d lo = _mm256_mul_pd(_mm256_sub_pd(qd, halfv), d8v);
                    __m256d hi = _mm256_mul_pd(_mm256_add_pd(qd, halfv), d8v);
                    if (!bf16_exp_ok_vec(lo) || !bf16_exp_ok_vec(hi)) break;
                    __m256i llv = bf16_ceil_lex_vec(lo);
                    __m256i lhv = bf16_floor_lex_vec(hi);
                    __m256i q64 = _mm256_cvtepi32_epi64(q128);
                    __m256i iszero = _mm256_cmpeq_epi64(q64, _mm256_setzero_si256());
                    llv = _mm256_blendv_epi8(llv, _mm256_setzero_si256(), iszero);
                    lhv = _mm256_blendv_epi8(lhv, _mm256_setzero_si256(), iszero);
                    int64_t ll64[4], lh64[4];
                    _mm256_storeu_si256((__m256i *) ll64, llv);
                    _mm256_storeu_si256((__m256i *) lh64, lhv);
                    for (int j = 0; j < 4; j++) {
                        ll_arr[i - s + j] = (int32_t) ll64[j];
                        lh_arr[i - s + j] = (int32_t) lh64[j];
                        is_nz_arr[i - s + j] = (uint8_t) (q8[i + j] != 0);
                        inb[i - s + j] = is_nz_arr[i - s + j];
                    }
                }
            }
#endif
            for (; i < i1; i++) {
                int is_nz; int32_t ll, lh;
                kal_bounds(d8, q8[i], &is_nz, &ll, &lh);
                is_nz_arr[i - s] = (uint8_t)is_nz;
                ll_arr[i - s] = ll;
                lh_arr[i - s] = lh;
                inb[i - s] = (uint8_t)is_nz;
            }
        }
        prof_cycles[4] += PROF_TSC() - _kt0;
        uint64_t _kt1 = PROF_TSC();
        uint64_t has_nz_esc = br_read(br, 1);
        if (br->err) return -1;
        if (has_nz_esc) {
            int64_t cnt = 0;
            for (int64_t i = s; i < e; i++) if (is_nz_arr[i - s]) cnt++;
            uint8_t bits_[4096];
            if (br_read_bits(br, bits_, cnt, 0)) return -1;
            int64_t cur = 0;
            for (int64_t i = s; i < e; i++) {
                if (is_nz_arr[i - s] && bits_[cur++]) inb[i - s] = 0;
            }
        }
        int32_t rads[4096];
        int32_t offs[4096];
        int64_t m = 0;
        int64_t in_idx[4096];
        for (int64_t i = s; i < e; i++) {
            if (inb[i - s]) { in_idx[m] = i - s; rads[m] = lh_arr[i - s] - ll_arr[i - s] + 1; m++; }
        }
        uint64_t _kt2 = PROF_TSC();
        int _urc2 = unpack_mixed(br, rads, m, offs);
        uint64_t _k_unpack_cyc = PROF_TSC() - _kt2;
        prof_cycles[5] += _k_unpack_cyc;
        if (_urc2) return -1;
        for (int64_t j = 0; j < m; j++) {
            int64_t li = in_idx[j];
            u16_out[s + li] = lex_to_u16(ll_arr[li] + offs[j]);
        }
        int64_t rem_len = 0;
        for (int64_t i = s; i < e; i++) if (!inb[i - s]) rem_idx[rem_len++] = (int32_t)i;
        if (rem_len > 0) {
            uint64_t allzero = br_read(br, 1);
            if (br->err) return -1;
            if (allzero) {
                for (int64_t j = 0; j < rem_len; j++) u16_out[rem_idx[j]] = 0;
            } else {
                uint64_t use_zero_bit = br_read(br, 1);
                if (br->err) return -1;
                int64_t nz_len = 0;
                if (use_zero_bit) {
                    uint8_t zbits[4096];
                    if (br_read_bits(br, zbits, rem_len, 0)) return -1;
                    for (int64_t j = 0; j < rem_len; j++) {
                        if (zbits[j]) u16_out[rem_idx[j]] = 0;
                        else nz_idx[nz_len++] = rem_idx[j];
                    }
                } else {
                    for (int64_t j = 0; j < rem_len; j++) nz_idx[nz_len++] = rem_idx[j];
                }
                uint64_t best_etop = br_read(br, 8);
                if (br->err || best_etop < 6 || best_etop > 254) return -1;
                for (int64_t j = 0; j < nz_len; j++) {
                    uint64_t code = br_read(br, 3);
                    if (br->err) return -1;
                    uint64_t exp8 = code < 7 ? (best_etop - code) : br_read(br, 8);
                    uint64_t sign = br_read(br, 1);
                    uint64_t mant = br_read(br, 7);
                    if (br->err) return -1;
                    u16_out[nz_idx[j]] = (uint16_t)((sign << 15) | (exp8 << 7) | mant);
                }
            }
        }
        prof_cycles[6] += (PROF_TSC() - _kt1) - _k_unpack_cyc;
    }
    return br->err ? -1 : 0;
}

/* --- Fast Q4/Q8 quantization and KQ48 encode (bounds computed in C) --- */

static double bf16_to_double(uint16_t u) {
    uint32_t bits = ((uint32_t)u) << 16;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return (double)f;
}

static uint16_t double_to_half_nonneg(double x) {
    if (!(x > 0.0)) return 0;
    if (!isfinite(x)) return 0x7c00u;
    int e;
    double m = frexp(x, &e); /* x = m * 2^e, m in [0.5,1) */
    int exp_field = e - 1;    /* unbiased exponent */
    if (exp_field >= -14) {
        double scaled = (2.0 * m - 1.0) * 1024.0;
        long frac = lrint(scaled); /* RN-even */
        if (frac == 1024) { frac = 0; exp_field++; }
        if (exp_field > 15) return 0x7c00u;
        return (uint16_t)(((exp_field + 15) << 10) | (int)frac);
    }
    double scaled = x * 16777216.0; /* 2^24 */
    long frac = lrint(scaled);
    if (frac >= 1024) return 0x0400u;
    if (frac <= 0) return 0;
    return (uint16_t)frac;
}

static uint16_t scale_to_half_bits(double amax, double div) {
    double x = amax / div;
    if (!isfinite(x) || !(x > 0.0)) return 0;
    if (x > 65504.0) x = 65504.0;
    return double_to_half_nonneg(x);
}

static int32_t quantize_one(uint16_t u, double d, int valid, int qmin, int qmax) {
    if (!valid) return 0;
    double w = bf16_to_double(u);
    double wc;
    if (isnan(w)) wc = 0.0;
    else if (isinf(w)) wc = (w < 0 ? (double)qmin * d : (double)qmax * d);
    else wc = w;
    double r = nearbyint(wc / d);
    if (r < (double)qmin) r = (double)qmin;
    if (r > (double)qmax) r = (double)qmax;
    return (int32_t)r;
}

EXPORT int quantize_q4q8_chunk(const uint16_t *u16, int64_t n,
                               uint16_t *d4bits, int32_t *q4,
                               uint16_t *d8bits, int32_t *q8) {
    if (n < 0 || (n % 32) != 0) return -1;
    for (int64_t b = 0; b < n; b += 32) {
        double amax = 0.0;
        for (int64_t j = 0; j < 32; j++) {
            uint16_t u = u16[b + j];
            if ((u & 0x7fffu) < 0x7f80u) {
                double av = fabs(bf16_to_double(u));
                if (av > amax) amax = av;
            }
        }
        uint16_t d4b = scale_to_half_bits(amax, 7.0);
        uint16_t d8b = scale_to_half_bits(amax, 127.0);
        double d4 = half_to_double(d4b);
        double d8 = half_to_double(d8b);
        int v4 = isfinite(d4) && d4 > 0.0;
        int v8 = isfinite(d8) && d8 > 0.0;
        d4bits[b >> 5] = d4b;
        d8bits[b >> 5] = d8b;
        for (int64_t j = 0; j < 32; j++) {
            q4[b + j] = quantize_one(u16[b + j], d4, v4, -8, 7);
            q8[b + j] = quantize_one(u16[b + j], d8, v8, -127, 127);
        }
    }
    return 0;
}

EXPORT int quantize_q8_chunk(const uint16_t *u16, int64_t n,
                             uint16_t *d8bits, int32_t *q8) {
    if (n < 0 || (n % 32) != 0) return -1;
    for (int64_t b = 0; b < n; b += 32) {
        double amax = 0.0;
        for (int64_t j = 0; j < 32; j++) {
            uint16_t u = u16[b + j];
            if ((u & 0x7fffu) < 0x7f80u) {
                double av = fabs(bf16_to_double(u));
                if (av > amax) amax = av;
            }
        }
        uint16_t d8b = scale_to_half_bits(amax, 127.0);
        double d8 = half_to_double(d8b);
        int v8 = isfinite(d8) && d8 > 0.0;
        d8bits[b >> 5] = d8b;
        for (int64_t j = 0; j < 32; j++) q8[b + j] = quantize_one(u16[b + j], d8, v8, -127, 127);
    }
    return 0;
}

EXPORT int encode_kq48_chunk_v2(void *bw_, const uint16_t *d4bits, const int32_t *q4,
                                const uint16_t *d8bits, const int32_t *q8,
                                int64_t n, int64_t B) {
    BW *bw = (BW *)bw_;
    if (!bw || bw->err || n < 0 || B <= 0 || B > 4096 || (B % 32) != 0) return -1;
    int32_t offs[4096];
    int32_t rads[4096];
    int32_t qlo[4096];
    int32_t qhi[4096];
    uint8_t inb[4096];
    for (int64_t s = 0; s < n; s += B) {
        int64_t e = s + B; if (e > n) e = n;
        int64_t b0 = s / 32, b1 = e / 32;
        for (int64_t b = b0; b < b1; b++) {
            double d4 = half_to_double(d4bits[b]);
            uint16_t pred = 0;
            if (isfinite(d4) && d4 > 0.0) {
                double v = d4 * (7.0 / 127.0);
                if (v > 65504.0) v = 65504.0;
                pred = double_to_half_nonneg(v);
            }
            int actual = d8bits[b];
            int delta = actual - (int)pred;
            if (delta == 0) { if (bw_write(bw, 0, 2)) return -1; }
            else if (delta == 1) { if (bw_write(bw, 1, 2)) return -1; }
            else if (delta == -1) { if (bw_write(bw, 2, 2)) return -1; }
            else { if (bw_write(bw, 3, 2) || bw_write(bw, (uint64_t)actual, 16)) return -1; }
        }
        int has_esc = 0;
        for (int64_t b = s / 32; b <= (e - 1) / 32; b++) {
            double d4 = half_to_double(d4bits[b]);
            double d8 = half_to_double(d8bits[b]);
            double inv_d8 = (isfinite(d4) && d4 > 0.0 && isfinite(d8) && d8 > 0.0) ? 1.0 / d8 : 1.0;
            for (int64_t i = b * 32 < s ? s : b * 32; i < e && i < (b + 1) * 32; i++) {
                int valid;
                q4_to_q8_bounds_one(d4, q4[i], d8, inv_d8, &valid, &qlo[i - s], &qhi[i - s]);
                int inn = valid && q8[i] >= qlo[i - s] && q8[i] <= qhi[i - s];
                inb[i - s] = (uint8_t)(inn ? 1 : 0);
                if (!inn) has_esc = 1;
            }
        }
        if (bw_write(bw, has_esc ? 1 : 0, 1)) return -1;
        if (has_esc) {
            for (int64_t i = s; i < e; i++) if (bw_write(bw, inb[i - s] ? 0 : 1, 1)) return -1;
        }
        int64_t m = 0;
        for (int64_t i = s; i < e; i++) {
            if (inb[i - s]) { offs[m] = q8[i] - qlo[i - s]; rads[m] = qhi[i - s] - qlo[i - s] + 1; m++; }
        }
        if (pack_mixed(bw, offs, rads, m)) return -1;
        for (int64_t i = s; i < e; i++) {
            if (!inb[i - s] && bw_write(bw, (uint64_t)(q8[i] & 0xff), 8)) return -1;
        }
    }
    return bw->err ? -1 : 0;
}

/* --- Q12H encode/decode (412-byte blocks, independent per 256 values) --- */

static int cmp_exp_order(const void *pa, const void *pb, void *ctx) {
    const int32_t *cnt = (const int32_t *)ctx;
    int a = *(const int *)pa;
    int b = *(const int *)pb;
    if (cnt[a] != cnt[b]) return cnt[b] - cnt[a];
    return a - b;
}

EXPORT int q12h_encode_chunk(const uint16_t *u16, int64_t n, uint8_t *out, int32_t *block_ok) {
    if (n < 0 || (n % 256) != 0) return -1;
    int64_t nb = n / 256;
    for (int64_t blk = 0; blk < nb; blk++) {
        uint8_t *o = out + blk * 412;
        memset(o, 0, 412);
        block_ok[blk] = 0;
        const uint16_t *u = u16 + blk * 256;
        int32_t cnt[256];
        memset(cnt, 0, sizeof(cnt));
        int emin = 255, emax = 0, has_ff = 0;
        uint8_t exps[256];
        for (int j = 0; j < 256; j++) {
            int e = (u[j] >> 7) & 0xff;
            exps[j] = (uint8_t)e;
            if (e == 0xff) has_ff = 1;
            cnt[e]++;
            if (e < emin) emin = e;
            if (e > emax) emax = e;
            o[156 + j] = (uint8_t)(((u[j] >> 8) & 0x80u) | (u[j] & 0x7fu));
        }
        if (has_ff) continue;
        uint8_t *lut = o;
        uint8_t *epos = o + 16;
        uint16_t *eval_ = (uint16_t *)(o + 20);
        uint8_t *nib = o + 28;
        int shift = (emax - emin <= 15 && emin >= 8 && emax <= 254);
        if (shift) {
            lut[0] = 0xff;
            lut[1] = (uint8_t)emin;
            for (int j = 16; j < 20; j++) epos[j - 16] = 0xff;
            for (int j = 0; j < 256; j += 2) {
                int lo = exps[j] - emin;
                int hi = exps[j + 1] - emin;
                nib[j >> 1] = (uint8_t)((hi << 4) | lo);
            }
            block_ok[blk] = 1;
            continue;
        }
        int present[256];
        int d = 0;
        for (int e = 0; e < 256; e++) if (cnt[e] > 0) present[d++] = e;
        if (d == 0) continue;
        /* sort present by (-count, exp): insertion sort, d is small */
        for (int i = 1; i < d; i++) {
            int v = present[i];
            int j = i - 1;
            while (j >= 0 && (cnt[present[j]] < cnt[v] || (cnt[present[j]] == cnt[v] && present[j] > v))) {
                present[j + 1] = present[j];
                j--;
            }
            present[j + 1] = v;
        }
        int topn = d < 16 ? d : 16;
        int top16[16];
        for (int i = 0; i < topn; i++) top16[i] = present[i];
        if (d > 16) {
            int e255 = exps[255];
            int in_top = 0;
            for (int i = 0; i < 16; i++) if (top16[i] == e255) in_top = 1;
            if (!in_top) {
                if (cnt[top16[15]] == 1) top16[15] = e255;
                else continue;
            }
        }
        int32_t inv[256];
        for (int e = 0; e < 256; e++) inv[e] = -1;
        for (int i = 0; i < topn; i++) {
            lut[i] = (uint8_t)top16[i];
            inv[top16[i]] = i;
        }
        for (int i = topn; i < 16; i++) lut[i] = (uint8_t)top16[0];
        for (int j = 0; j < 4; j++) epos[j] = 0xff;
        int ne = 0;
        int fail = 0;
        uint8_t nibbles[256];
        for (int j = 0; j < 256; j++) {
            int ix = inv[exps[j]];
            if (ix < 0) {
                if (ne >= 4 || j == 255) { fail = 1; break; }
                epos[ne] = (uint8_t)j;
                eval_[ne] = u[j];
                ne++;
                nibbles[j] = 0;
            } else {
                nibbles[j] = (uint8_t)ix;
            }
        }
        if (fail) continue;
        for (int j = 0; j < 256; j += 2) nib[j >> 1] = (uint8_t)((nibbles[j + 1] << 4) | nibbles[j]);
        (void)cmp_exp_order;
        block_ok[blk] = 1;
    }
    return 0;
}

EXPORT int q12h_decode_chunk(const uint8_t *blocks, int64_t n, uint16_t *u16_out) {
    if (n < 0 || (n % 256) != 0) return -1;
    int64_t nb = n / 256;
    for (int64_t blk = 0; blk < nb; blk++) {
        const uint8_t *o = blocks + blk * 412;
        const uint8_t *lut = o;
        const uint8_t *epos = o + 16;
        const uint16_t *eval_ = (const uint16_t *)(o + 20);
        const uint8_t *nib = o + 28;
        const uint8_t *sm = o + 156;
        int shift = (lut[0] == 0xff);
        int base = shift ? lut[1] : 0;
        uint16_t *u = u16_out + blk * 256;
        for (int j = 0; j < 256; j++) {
            int ix = (j & 1) == 0 ? (nib[j >> 1] & 0x0f) : (nib[j >> 1] >> 4);
            int exp8 = shift ? (base + ix) : lut[ix];
            u[j] = (uint16_t)(((sm[j] & 0x80u) << 8) | (exp8 << 7) | (sm[j] & 0x7fu));
        }
        for (int p = 0; p < 4; p++) {
            if (epos[p] == 0xff) break;
            u[epos[p]] = eval_[p];
        }
    }
    return 0;
}

/* --- Q11B encode (372-byte blocks), row-slice pools --- */

EXPORT int q11b_encode_rows_chunk(const uint16_t *u16, int64_t n, int64_t ne0, uint8_t *out) {
    if (n < 0 || ne0 <= 0 || (ne0 % 256) != 0 || (n % ne0) != 0) return -1;
    const int64_t nb_slice = ne0 / 256;
    const int64_t nrows = n / ne0;
    for (int64_t r = 0; r < nrows; r++) {
        uint8_t *slice_out = out + r * nb_slice * 372;
        memset(slice_out, 0, (size_t) nb_slice * 372);
        const uint16_t *urow = u16 + r * ne0;
        int64_t pool_used = 0;
        const int64_t pool_cap = nb_slice * 8;
        for (int64_t b = 0; b < nb_slice; b++) {
            uint8_t *o = slice_out + b * 372;
            const uint16_t *u = urow + b * 256;
            int32_t cnt[256];
            memset(cnt, 0, sizeof(cnt));
            uint8_t exps[256];
            for (int j = 0; j < 256; j++) {
                int e = (u[j] >> 7) & 0xff;
                if (e == 0xff) return -2;
                exps[j] = (uint8_t) e;
                cnt[e]++;
                o[116 + j] = (uint8_t) (((u[j] >> 15) & 1) << 7) | (u[j] & 0x7f);
            }
            int win = 0;
            for (int e = 0; e < 7; e++) win += cnt[e];
            int best_hits = win;
            int best_etop = 6;
            for (int et = 7; et <= 254; et++) {
                win += cnt[et] - cnt[et - 7];
                if (win >= best_hits) { best_hits = win; best_etop = et; }
            }
            o[4] = (uint8_t) best_etop;
            int32_t pool_off = (int32_t) (pool_used - 8 * b);
            memcpy(o, &pool_off, 4);
            int local_esc = 0;
            for (int g = 0; g < 8; g++) {
                if (g > 0) o[5 + g - 1] = (uint8_t) local_esc;
                uint32_t p0 = 0, p1 = 0, p2 = 0;
                for (int lane = 0; lane < 32; lane++) {
                    const int e = exps[g * 32 + lane];
                    const int d = best_etop - e;
                    uint32_t code;
                    if (d >= 0 && d < 7) {
                        code = (uint32_t) d;
                    } else {
                        code = 7u;
                        if (pool_used >= pool_cap) return -3;
                        slice_out[(pool_used >> 3) * 372 + 12 + (pool_used & 7)] = (uint8_t) e;
                        pool_used++;
                        local_esc++;
                    }
                    p0 |= ((code & 1u) << lane);
                    p1 |= (((code >> 1) & 1u) << lane);
                    p2 |= (((code >> 2) & 1u) << lane);
                }
                memcpy(o + 20 + (3 * g + 0) * 4, &p0, 4);
                memcpy(o + 20 + (3 * g + 1) * 4, &p1, 4);
                memcpy(o + 20 + (3 * g + 2) * 4, &p2, 4);
            }
        }
    }
    return 0;
}

EXPORT int q11b_decode_rows_chunk(const uint8_t *blocks, int64_t n, int64_t ne0, uint16_t *u16_out) {
    if (n < 0 || ne0 <= 0 || (ne0 % 256) != 0 || (n % ne0) != 0) return -1;
    const int64_t nb_slice = ne0 / 256;
    const int64_t nrows = n / ne0;
    for (int64_t r = 0; r < nrows; r++) {
        const uint8_t *slice = blocks + r * nb_slice * 372;
        uint16_t *urow = u16_out + r * ne0;
        for (int64_t b = 0; b < nb_slice; b++) {
            const uint8_t *o = slice + b * 372;
            const uint8_t *sm = o + 116;
            const uint32_t *bp = (const uint32_t *) (o + 20);
            int32_t pool_off;
            memcpy(&pool_off, o, 4);
            const int etop = o[4];
            int local_esc = 0;
            uint16_t *u = urow + b * 256;
            for (int g = 0; g < 8; g++) {
                const uint32_t p0 = bp[3 * g + 0], p1 = bp[3 * g + 1], p2 = bp[3 * g + 2];
                for (int lane = 0; lane < 32; lane++) {
                    const uint32_t code = ((p0 >> lane) & 1u) | (((p1 >> lane) & 1u) << 1) | (((p2 >> lane) & 1u) << 2);
                    int exp8;
                    if (code < 7u) {
                        exp8 = etop - (int) code;
                    } else {
                        const int64_t flat_q = 8 * b + (int64_t) pool_off + local_esc++;
                        exp8 = slice[(flat_q >> 3) * 372 + 12 + (flat_q & 7)];
                    }
                    const int idx = g * 32 + lane;
                    u[idx] = (uint16_t) (((sm[idx] & 0x80u) << 8) | (exp8 << 7) | (sm[idx] & 0x7fu));
                }
            }
        }
    }
    return 0;
}

/* --- KLSB structural-bounce encoder chunk -------------------------------
 * Per element: ll/lh from (d4, q) via exact float32 products + integer
 * bf16 floor/ceil; off = lw - ll. In-range small offsets (0..255) go to
 * lo[]; everything else (incl. rare out-of-window elements from fp16-
 * rounded d4) goes to the pool as absolute BF16 bits (Q12H eval[] style).
 * Precondition: m % 256 == 0; pool_out capacity >= 2*m bytes.
 * Writes: lo_out[m], bitmap_out[(m/256)*32], cnts_out[m/256] (int64),
 * pool_out[2*n_esc]. *out_esc = escaped elements, *out_oow = outside-window.
 * v4 packed-record encoder below derives q==0 escapes directly from q4flat.
 */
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

EXPORT int klsb_encode_chunk(const uint16_t *u16, const uint16_t *d4bits, const int32_t *q4flat,
                             int64_t m, uint8_t *lo_out, uint8_t *bitmap_out,
                             int64_t *cnts_out, uint8_t *pool_out,
                             int64_t *out_esc, int64_t *out_oow) {
    int64_t nb = m >> 8;
    int64_t esc_total = 0, oow_total = 0;
    memset(bitmap_out, 0, (size_t)(nb * 32));
    uint16_t *pool16 = (uint16_t *) pool_out;
    for (int64_t blk = 0; blk < nb; blk++) {
        int rank = 0;
        uint8_t *bmrow = bitmap_out + blk * 32;
        for (int g32 = 0; g32 < 8; g32++) {
            int64_t gi0 = (blk * 8 + g32) * 32;
            float d = klsb_half_to_f32(d4bits[gi0 >> 5]);
            int32_t ll_tab[16], lh_tab[16];
            uint16_t anchor_tab[16];
            for (int qq = 0; qq < 16; qq++) {
                float lo_f = ((float)(qq - 8) - 0.5f) * d;
                float hi_f = ((float)(qq - 8) + 0.5f) * d;
                uint32_t lb, hb;
                memcpy(&lb, &lo_f, 4); memcpy(&hb, &hi_f, 4);
                anchor_tab[qq] = (uint16_t)(klsb_bf16_ceil_f32(lb) >> 16);
                ll_tab[qq] = klsb_lex16(anchor_tab[qq]);
                lh_tab[qq] = klsb_lex16((uint16_t)(klsb_bf16_floor_f32(hb) >> 16));
            }
            for (int i = 0; i < 32; i++) {
                int64_t gi = gi0 + i;
                int32_t q = q4flat[gi];
                int32_t ll = ll_tab[q + 8];
                int32_t lh = lh_tab[q + 8];
                int32_t lw = klsb_lex16(u16[gi]);
                if (lw < ll || lw > lh) oow_total++;
                int32_t off = lw - ll;
                lo_out[gi] = (uint8_t)(off & 0xFF);
                if (off < 0 || off > 255) {
                    int bitpos = g32 * 32 + i;
                    bmrow[bitpos >> 3] |= (uint8_t)(1u << (7 - (bitpos & 7)));
                    pool16[esc_total++] = u16[gi];
                    rank++;
                }
            }
        }
        cnts_out[blk] = rank;
    }
    *out_esc = esc_total;
    *out_oow = oow_total;
    return 0;
}

/* --- KLSB v4 q==0-aware compact record encoder ---------------------------
 * Escapes = every real element with q4flat == 0 (Q4 q == 0) plus sparse
 * exceptions (non-q0 elements whose lex offset falls outside [0,255]).
 * Layout per 256 block: exc_pos[u8; nexc] | lo[256 - nq0 - nexc] | pool[u16; nq0+nexc]
 * with length 256 + nq0 + 2*nexc. Padded elements (index >= m_real) are
 * non-escaped and write a zero lo byte.
 * Precondition: m % 256 == 0, m_real % 32 == 0, m_real <= m.
 * Writes packed records to rec_out (rec_cap bytes), rec_sizes[nb].
 */
static int klsb_compact_pool_write(const uint16_t *vals, int n, uint8_t *out) {
    if (n == 0) return 0;
    int base = 127, maxhi = 0;
    for (int i = 0; i < n; i++) {
        int hi = (vals[i] >> 8) & 0x7f;
        if (hi < base) base = hi;
        if (hi > maxhi) maxhi = hi;
    }
    int width = 0;
    if (maxhi > base) {
        int r = maxhi - base;
        while ((1 << width) <= r) width++;
    }
    uint32_t h = ((uint32_t) n & 0x1ffu) | (((uint32_t) width & 7u) << 9)
               | (((uint32_t) base & 0x7fu) << 12);
    out[0] = (uint8_t) (h & 0xff);
    out[1] = (uint8_t) ((h >> 8) & 0xff);
    out[2] = (uint8_t) ((h >> 16) & 0xff);
    int sign_len = (n + 7) >> 3;
    int hi_len = (n * width + 7) >> 3;
    uint8_t *sign = out + 3;
    uint8_t *hi_b = sign + sign_len;
    uint8_t *low = hi_b + hi_len;
    memset(sign, 0, (size_t) sign_len);
    memset(hi_b, 0, (size_t) hi_len);
    for (int i = 0; i < n; i++) {
        uint16_t v = vals[i];
        if ((v >> 15) & 1) sign[i >> 3] |= (uint8_t) (1u << (i & 7));
        uint32_t d = (uint32_t) (((v >> 8) & 0x7f) - base);
        int bit = i * width;
        int b = bit >> 3;
        uint32_t sh = d << (bit & 7);
        while (sh) {
            hi_b[b] |= (uint8_t) (sh & 0xff);
            sh >>= 8;
            b++;
        }
        low[i] = (uint8_t) (v & 0xff);
    }
    return 3 + sign_len + hi_len + n;
}

static int klsb_encode_chunk_v4_impl(const uint16_t *u16, const uint16_t *d4bits, const int32_t *q4flat,
                                     int64_t m, int64_t m_real, uint8_t *rec_out, int64_t rec_cap,
                                     int64_t *rec_sizes, int64_t *out_rec_bytes,
                                     int64_t *out_oow, int64_t *out_exc, int compact_pool) {
    int64_t nb = m >> 8;
    int64_t rec_pos = 0, oow_total = 0, exc_total = 0;
    for (int64_t blk = 0; blk < nb; blk++) {
        uint8_t exc[256];
        uint8_t lo[256];
        uint16_t pool[256];
        int nexc = 0, nlo = 0, npool = 0;
        int64_t block_base = blk * 256;
        for (int g32 = 0; g32 < 8; g32++) {
            int64_t local_base = (int64_t) g32 * 32;
            int64_t gi0 = block_base + local_base;
            if (gi0 >= m_real) {
                for (int i = 0; i < 32; i++) lo[nlo++] = 0;
                continue;
            }
            float d = klsb_half_to_f32(d4bits[gi0 >> 5]);
            int32_t ll_tab[16], lh_tab[16];
            uint16_t anchor_tab[16];
            for (int qq = 0; qq < 16; qq++) {
                float lo_f = ((float)(qq - 8) - 0.5f) * d;
                float hi_f = ((float)(qq - 8) + 0.5f) * d;
                uint32_t lb, hb;
                memcpy(&lb, &lo_f, 4); memcpy(&hb, &hi_f, 4);
                anchor_tab[qq] = (uint16_t)(klsb_bf16_ceil_f32(lb) >> 16);
                ll_tab[qq] = klsb_lex16(anchor_tab[qq]);
                lh_tab[qq] = klsb_lex16((uint16_t)(klsb_bf16_floor_f32(hb) >> 16));
            }
            for (int i = 0; i < 32; i++) {
                int64_t gi = gi0 + i;
                int local = (int) local_base + i;
                int32_t q = q4flat[gi];
                int32_t ll = ll_tab[q + 8];
                int32_t lh = lh_tab[q + 8];
                int32_t lw = klsb_lex16(u16[gi]);
                if (lw < ll || lw > lh) oow_total++;
                int32_t off = lw - ll;
                int is_q0 = (q == 0);
                uint16_t anchor = anchor_tab[q + 8];
                int cross = ((anchor & 0x8000u) != 0) && off >= 0
                    && ((uint32_t) off > (uint32_t)(anchor & 0x7fffu));
                int is_exc = (!is_q0) && (off < 0 || off > 255 || cross);
                if (is_q0 || is_exc) {
                    if (is_exc) exc[nexc++] = (uint8_t) local;
                    pool[npool++] = u16[gi];
                } else {
                    lo[nlo++] = (uint8_t)(off & 0xFF);
                }
            }
        }
        if (npool != nexc + (256 - nexc - nlo)) return -3;
        int64_t pool_bytes = 2 * (int64_t) npool;
        if (compact_pool && npool > 0) {
            int base = 127, maxhi = 0;
            for (int i = 0; i < npool; i++) {
                int hi = (pool[i] >> 8) & 0x7f;
                if (hi < base) base = hi;
                if (hi > maxhi) maxhi = hi;
            }
            int width = 0;
            if (maxhi > base) {
                int r = maxhi - base;
                while ((1 << width) <= r) width++;
            }
            pool_bytes = 3 + (npool + 7) / 8 + (npool * width + 7) / 8 + npool;
        }
        int64_t rec_len = (int64_t) nexc + nlo + pool_bytes;
        if (rec_pos + rec_len > rec_cap) return -2;
        uint8_t *p = rec_out + rec_pos;
        memcpy(p, exc, (size_t) nexc); p += nexc;
        memcpy(p, lo, (size_t) nlo); p += nlo;
        if (compact_pool) {
            p += klsb_compact_pool_write(pool, npool, p);
        } else {
            for (int i = 0; i < npool; i++) {
                uint16_t v = pool[i];
                *p++ = (uint8_t)(v & 0xFF);
                *p++ = (uint8_t)(v >> 8);
            }
        }
        if (p != rec_out + rec_pos + rec_len) return -3;
        rec_sizes[blk] = rec_len;
        rec_pos += rec_len;
        exc_total += nexc;
    }
    *out_rec_bytes = rec_pos;
    *out_oow = oow_total;
    *out_exc = exc_total;
    return 0;
}

EXPORT int klsb_encode_chunk_v4(const uint16_t *u16, const uint16_t *d4bits, const int32_t *q4flat,
                                int64_t m, int64_t m_real, uint8_t *rec_out, int64_t rec_cap,
                                int64_t *rec_sizes, int64_t *out_rec_bytes,
                                int64_t *out_oow, int64_t *out_exc) {
    return klsb_encode_chunk_v4_impl(u16, d4bits, q4flat, m, m_real, rec_out, rec_cap,
                                     rec_sizes, out_rec_bytes, out_oow, out_exc, 0);
}

EXPORT int klsb_encode_chunk_v4_pool(const uint16_t *u16, const uint16_t *d4bits, const int32_t *q4flat,
                                     int64_t m, int64_t m_real, uint8_t *rec_out, int64_t rec_cap,
                                     int64_t *rec_sizes, int64_t *out_rec_bytes,
                                     int64_t *out_oow, int64_t *out_exc) {
    return klsb_encode_chunk_v4_impl(u16, d4bits, q4flat, m, m_real, rec_out, rec_cap,
                                     rec_sizes, out_rec_bytes, out_oow, out_exc, 1);
}


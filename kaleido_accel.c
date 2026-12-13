#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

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
    int n = 0;
    while (x) { n++; x >>= 1; }
    return n;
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

static int pack_mixed(BW *bw, const int32_t *offs, const int32_t *rads, int64_t n) {
    unsigned __int128 acc = 0;
    unsigned __int128 prod = 1;
    const unsigned __int128 LIM = ((unsigned __int128)1) << 64;
    for (int64_t i = 0; i < n; i++) {
        int64_t K = rads[i];
        if (K <= 1) continue;
        if (prod > LIM / (unsigned __int128)K) {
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

static int unpack_mixed(BR *br, const int32_t *rads, int64_t n, int32_t *out) {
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
        if (prod > LIM / (unsigned __int128)K) {
            if (cnt > 0) {
                unsigned __int128 acc = br_read(br, bitlen128(prod - 1));
                if (br->err) return -1;
                for (int64_t j = cnt - 1; j >= 0; j--) {
                    uint64_t Kj = (uint64_t)ks[j];
                    if ((Kj & (Kj - 1)) == 0) { /* power-of-two radix: shift/mask, no div */
                        out[idxs[j]] = (int32_t)((uint64_t)acc & (Kj - 1));
                        acc >>= __builtin_ctzll(Kj);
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

static uint16_t bf16_floor_code(double x) {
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
    if (!valid) { *ll = 0; *lh = 0; return; }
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

static void q4_to_q8_bounds_one(double d4, int32_t q4, double d8, int *valid, int32_t *qlo, int32_t *qhi) {
    int ok = isfinite(d4) && d4 > 0.0 && isfinite(d8) && d8 > 0.0;
    *valid = ok;
    double safe_d4 = ok ? d4 : 0.0;
    double safe_d8 = ok ? d8 : 1.0;
    double lo4 = ((double)q4 - 0.5) * safe_d4;
    double hi4 = ((double)q4 + 0.5) * safe_d4;
    if (q4 == -8) {
        *qlo = -127;
    } else {
        double t = floor(lo4 / safe_d8 + 0.5 - 1e-9);
        if (t < -1000000000.0) t = -1000000000.0;
        if (t > 1000000000.0) t = 1000000000.0;
        int32_t v = (int32_t)t;
        *qlo = v < -127 ? -127 : v;
    }
    if (q4 == 7) {
        *qhi = 127;
    } else {
        double t = ceil(hi4 / safe_d8 - 0.5 + 1e-9);
        if (t < -1000000000.0) t = -1000000000.0;
        if (t > 1000000000.0) t = 1000000000.0;
        int32_t v = (int32_t)t;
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
        for (int64_t b = b0; b < b1; b++) {
            double d8 = half_to_double(d8bits_out[b]);
            double d4 = d4per32[b];
            for (int64_t i = b * 32; i < e && i < (b + 1) * 32; i++) {
                int v;
                q4_to_q8_bounds_one(d4, q4[i], d8, &v, &qlo[i - s], &qhi[i - s]);
                valid_[i - s] = (uint8_t)v;
            }
        }
        uint64_t has_esc = br_read(br, 1);
        if (br->err) return -1;
        if (has_esc) {
            for (int64_t i = s; i < e; i++) {
                uint64_t bit = br_read(br, 1);
                if (br->err) return -1;
                inb[i - s] = bit ? 0 : 1;
                if (inb[i - s] && !valid_[i - s]) return -1;
            }
        } else {
            for (int64_t i = s; i < e; i++) inb[i - s] = valid_[i - s];
        }
        int32_t rads[4096];
        int64_t m = 0;
        int64_t in_idx[4096];
        for (int64_t i = s; i < e; i++) {
            if (inb[i - s]) { in_idx[m] = i - s; rads[m] = qhi[i - s] - qlo[i - s] + 1; m++; }
        }
        if (unpack_mixed(br, rads, m, offs)) return -1;
        for (int64_t j = 0; j < m; j++) {
            int64_t li = in_idx[j];
            q8_out[s + li] = qlo[li] + offs[j];
        }
        for (int64_t i = s; i < e; i++) {
            if (!inb[i - s]) {
                uint64_t v = br_read(br, 8);
                if (br->err) return -1;
                q8_out[i] = v >= 128 ? (int32_t)v - 256 : (int32_t)v;
            }
        }
    }
    return br->err ? -1 : 0;
}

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
        for (int64_t bb = s / 32; bb <= (e - 1) / 32; bb++) {
            double d8 = half_to_double(d8bits[bb]);
            for (int64_t i = bb * 32 < s ? s : bb * 32; i < e && i < (bb + 1) * 32; i++) {
                int is_nz; int32_t ll, lh;
                kal_bounds(d8, q8[i], &is_nz, &ll, &lh);
                is_nz_arr[i - s] = (uint8_t)is_nz;
                ll_arr[i - s] = ll;
                lh_arr[i - s] = lh;
                inb[i - s] = (uint8_t)is_nz;
            }
        }
        uint64_t has_nz_esc = br_read(br, 1);
        if (br->err) return -1;
        if (has_nz_esc) {
            for (int64_t i = s; i < e; i++) {
                if (is_nz_arr[i - s]) {
                    uint64_t bit = br_read(br, 1);
                    if (br->err) return -1;
                    if (bit) inb[i - s] = 0;
                }
            }
        }
        int32_t rads[4096];
        int32_t offs[4096];
        int64_t m = 0;
        int64_t in_idx[4096];
        for (int64_t i = s; i < e; i++) {
            if (inb[i - s]) { in_idx[m] = i - s; rads[m] = lh_arr[i - s] - ll_arr[i - s] + 1; m++; }
        }
        if (unpack_mixed(br, rads, m, offs)) return -1;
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
                    for (int64_t j = 0; j < rem_len; j++) {
                        uint64_t bit = br_read(br, 1);
                        if (br->err) return -1;
                        if (bit) u16_out[rem_idx[j]] = 0;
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
        for (int64_t i = s; i < e; i++) {
            double d4 = half_to_double(d4bits[i >> 5]);
            double d8 = half_to_double(d8bits[i >> 5]);
            int valid;
            q4_to_q8_bounds_one(d4, q4[i], d8, &valid, &qlo[i - s], &qhi[i - s]);
            int inn = valid && q8[i] >= qlo[i - s] && q8[i] <= qhi[i - s];
            inb[i - s] = (uint8_t)(inn ? 1 : 0);
            if (!inn) has_esc = 1;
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

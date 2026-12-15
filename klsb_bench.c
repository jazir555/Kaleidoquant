/* klsb_bench.c — streaming structural-bounce decoder benchmark.
 * Reads a .klsb sidecar + the paired Q4_0 GGUF, reconstructs the exact
 * BF16 stream chunk by chunk (integer-only path, same math as the encoder),
 * folds a checksum, and reports throughput. Deliberately scalar/simple:
 * this measures the *structural* decode cost floor, vs the entropy-coded
 * KAL7 path (~0.17-0.25 GB/s). A fused ggml kernel would hide this cost
 * entirely under the matmul; standalone decode is the honest upper bound.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#define OFF64(x) ((long long)(x))

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static float fp16_to_f32_bits(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000)) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // subnormal fp16 -> normalize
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

static uint32_t f32bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static uint32_t bf16_floor_f32(uint32_t u) {
    uint32_t sign = u & 0x80000000u;
    uint32_t mag = u & 0x7FFFFFFFu;
    uint32_t bump = (sign && (mag & 0xFFFFu)) ? 0x10000u : 0u;
    return ((mag & 0xFFFF0000u) + bump) | sign;
}
static uint32_t bf16_ceil_f32(uint32_t u) {
    uint32_t sign = u & 0x80000000u;
    uint32_t mag = u & 0x7FFFFFFFu;
    uint32_t bump = (!sign && (mag & 0xFFFFu)) ? 0x10000u : 0u;
    return ((mag & 0xFFFF0000u) + bump) | sign;
}
static int32_t lex16(uint16_t u) {
    return (u & 0x8000u) ? (int32_t)(-1 - (int32_t)(u & 0x7FFFu)) : (int32_t)(u & 0x7FFFu);
}
static uint16_t unlex(int32_t l) {
    return (uint16_t)(l < 0 ? (0x8000u | (uint32_t)(-1 - l)) : (uint32_t)l);
}

/* ---- minimal GGUF header parse (enough to locate Q4_0 tensors) ---- */
static int read_exact(FILE * f, void * buf, size_t n) {
    return fread(buf, 1, n, f) == n;
}
static int rd_u32(FILE * f, uint32_t * v) { return read_exact(f, v, 4); }
static int rd_u64(FILE * f, uint64_t * v) { return read_exact(f, v, 8); }
static int rd_str(FILE * f, char ** out) {
    uint64_t len; if (!rd_u64(f, &len) || len > (1u << 20)) return 0;
    char * s = (char *) malloc(len + 1);
    if (!read_exact(f, s, len)) { free(s); return 0; }
    s[len] = 0; *out = s; return 1;
}
static int skip_mv(FILE * f, uint32_t t) {
    switch (t) {
    case 0: case 1: case 7: { uint8_t x; return read_exact(f, &x, 1); }
    case 2: case 3: { uint16_t x; return read_exact(f, &x, 2); }
    case 4: case 5: case 6: { uint32_t x; return read_exact(f, &x, 4); }
    case 10: case 11: case 12: { uint64_t x; return read_exact(f, &x, 8); }
    case 8: { char * s; if (!rd_str(f, &s)) return 0; free(s); return 1; }
    case 9: {
        uint32_t et; uint64_t ln;
        if (!rd_u32(f, &et) || !rd_u64(f, &ln)) return 0;
        for (uint64_t i = 0; i < ln; i++) if (!skip_mv(f, et)) return 0;
        return 1;
    }
    default: return 0;
    }
}

typedef struct { char * name; uint64_t off; uint32_t type; } qtensor;

/* Parse a GGUF header; returns tensors (optionally only type==2) + data_start. FILE* positioned at end of header. */
static int parse_gguf(FILE * f, int only_q4, qtensor ** out_t, size_t * out_n, uint64_t * out_ds) {
    uint32_t magic, ver; uint64_t nt, nm;
    if (!rd_u32(f, &magic) || !rd_u32(f, &ver) || !rd_u64(f, &nt) || !rd_u64(f, &nm)) return 0;
    uint64_t align = 32;
    for (uint64_t i = 0; i < nm; i++) {
        char * s; if (!rd_str(f, &s)) return 0;
        uint32_t et; if (!rd_u32(f, &et)) { free(s); return 0; }
        if (!strcmp(s, "general.alignment") && et == 4) {
            uint32_t v; if (!rd_u32(f, &v)) { free(s); return 0; } align = v;
        } else if (!skip_mv(f, et)) { free(s); return 0; }
        free(s);
    }
    qtensor * t = (qtensor *) calloc(nt, sizeof(qtensor));
    size_t n = 0;
    for (uint64_t i = 0; i < nt; i++) {
        char * name; if (!rd_str(f, &name)) return 0;
        uint32_t nd; if (!rd_u32(f, &nd)) return 0;
        for (uint32_t d = 0; d < nd; d++) { uint64_t x; if (!rd_u64(f, &x)) return 0; }
        uint32_t type; uint64_t off;
        if (!rd_u32(f, &type) || !rd_u64(f, &off)) return 0;
        if (!only_q4 || type == 2) { t[n].name = name; t[n].off = off; t[n].type = type; n++; }
        else free(name);
    }
    long p = ftell(f);
    *out_ds = ((uint64_t) p + align - 1) & ~(align - 1);
    *out_t = t; *out_n = n;
    return 1;
}

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s file.klsb q4.gguf [max_tensors] [reps] [--verify bf16.gguf]\n", argv[0]); return 2; }
    int max_tensors = argc > 3 ? atoi(argv[3]) : 0;
    int reps = argc > 4 ? atoi(argv[4]) : 1;
    const char * verify_path = NULL;
    for (int a = 1; a + 1 < argc; a++) if (!strcmp(argv[a], "--verify")) verify_path = argv[a + 1];

    FILE * fk = fopen(argv[1], "rb");
    FILE * fq = fopen(argv[2], "rb");
    if (!fk || !fq) { fprintf(stderr, "open failed\n"); return 1; }

    qtensor * qt = NULL; size_t nqt = 0; uint64_t qdata_start = 0;
    if (!parse_gguf(fq, 1, &qt, &nqt, &qdata_start)) { fprintf(stderr, "q4 gguf parse failed\n"); return 1; }

    FILE * fb = NULL; qtensor * bt = NULL; size_t nbt = 0; uint64_t bdata_start = 0;
    if (verify_path) {
        fb = fopen(verify_path, "rb");
        if (!fb) { fprintf(stderr, "open verify file failed\n"); return 1; }
        if (!parse_gguf(fb, 0, &bt, &nbt, &bdata_start)) { fprintf(stderr, "bf16 gguf parse failed\n"); return 1; }
    }

    /* --- KLSB header + entries --- */
    char mg[5] = {0};
    uint32_t kver, kn; uint64_t kdata;
    if (!read_exact(fk, mg, 4) || !rd_u32(fk, &kver) || !rd_u32(fk, &kn) || !rd_u64(fk, &kdata)) return 1;
    if (memcmp(mg, "KLSB", 4) != 0 || kver != 2) { fprintf(stderr, "bad klsb header (need v2)\n"); return 1; }
    typedef struct { char * name; uint64_t n, rec, idx, recbytes; } kentry;
    kentry * ke = (kentry *) calloc(kn, sizeof(kentry));
    for (uint32_t i = 0; i < kn; i++) {
        uint16_t nl; uint32_t nd = 0; uint8_t flags;
        if (!read_exact(fk, &nl, 2) || !read_exact(fk, &nd, 1) || !read_exact(fk, &flags, 1)) return 1;
        uint64_t ne; if (!rd_u64(fk, &ne)) return 1;
        for (uint32_t d = 0; d < nd; d++) { uint64_t x; if (!rd_u64(fk, &x)) return 1; }
        uint64_t f6[6]; if (!read_exact(fk, f6, 48)) return 1;
        char * name = (char *) malloc(nl + 1);
        if (!read_exact(fk, name, nl)) return 1; name[nl] = 0;
        ke[i].name = name; ke[i].n = ne;
        ke[i].rec = f6[0]; ke[i].idx = f6[1]; ke[i].recbytes = f6[4];
    }
    if (max_tensors) kn = kn < (uint32_t) max_tensors ? kn : (uint32_t) max_tensors;

    const int64_t CH = 4 << 20;
    uint8_t * q4b = (uint8_t *) malloc((size_t)(CH / 32) * 18);
    uint8_t * recbytes = (uint8_t *) malloc((size_t)(CH / 256) * 800 + 4096);
    uint64_t * idx = (uint64_t *) malloc((CH / 256) * 8);
    uint16_t * out = (uint16_t *) malloc(CH * 2);
    uint16_t * refbuf = (uint16_t *) malloc(CH * 2);
    uint64_t n_mism = 0; int first_bad_set = 0;
    char first_bad_name[256] = ""; uint64_t first_bad_elem = 0;
    uint16_t first_bad_got = 0, first_bad_want = 0;

    double total_dt = 0; uint64_t ck = 0; uint64_t tot_elems = 0; uint64_t tot_read = 0;
    for (int rep = 0; rep < reps; rep++) {
        double t0 = now_s();
        for (uint32_t ei = 0; ei < kn; ei++) {
            kentry * e = &ke[ei];
            qtensor * t = NULL;
            for (size_t j = 0; j < nqt; j++) if (!strcmp(qt[j].name, e->name)) { t = &qt[j]; break; }
            if (!t) { fprintf(stderr, "tensor %s not in q4 file (nqt=%zu first=%s)\n", e->name, nqt, nqt ? qt[0].name : "?"); continue; }
            qtensor * btt = NULL;
            if (fb) {
                for (size_t j = 0; j < nbt; j++) if (!strcmp(bt[j].name, e->name)) { btt = &bt[j]; break; }
                if (!btt) { fprintf(stderr, "tensor %s not in bf16 file\n", e->name); n_mism = UINT64_MAX; continue; }
            }
            tot_elems += e->n;
            tot_read += e->recbytes + 8 * ((e->n + 255) / 256);
            _fseeki64(fq, OFF64(qdata_start + t->off), SEEK_SET);
            uint64_t done = 0;
            while (done < e->n) {
                int64_t m_real = (int64_t) ((e->n - done) < (uint64_t) CH ? (e->n - done) : (uint64_t) CH);
                int64_t m_pad = ((m_real + 255) / 256) * 256;
                if (fread(q4b, 1, (size_t)(m_real / 32) * 18, fq) != (size_t)(m_real / 32) * 18) return 1;
                int64_t nb = m_pad / 256;
                _fseeki64(fk, OFF64(e->idx + 8 * (done / 256)), SEEK_SET);
                if (fread(idx, 8, (size_t) nb, fk) != (size_t) nb) return 1;
                int64_t rec_start = (int64_t) idx[0];
                int64_t rec_end;
                uint64_t b1 = done / 256 + nb;
                if (b1 < (e->n + 255) / 256) {
                    uint64_t nx; _fseeki64(fk, OFF64(e->idx + 8 * b1), SEEK_SET);
                    if (fread(&nx, 8, 1, fk) != 1) return 1;
                    rec_end = (int64_t) nx;
                } else rec_end = (int64_t) e->recbytes;
                if (rec_end > rec_start) {
                    _fseeki64(fk, OFF64(e->rec + rec_start), SEEK_SET);
                    if (fread(recbytes, 1, (size_t)(rec_end - rec_start), fk) != (size_t)(rec_end - rec_start)) return 1;
                }
                /* reconstruct with per-group ll tables (16 entries/group) */
                for (int64_t blk = 0; blk < nb; blk++) {
                    const uint8_t * recp = recbytes + (idx[blk] - rec_start);
                    int rank = 0;
                    const uint8_t * bmrow = recp;
                    const uint8_t * lobase = recp + 32;
                    const uint16_t * pool = (const uint16_t *) (recp + 288);
                    for (int g32 = 0; g32 < 8; g32++) {
                        int64_t gi0 = (blk * 8 + g32) * 32;
                        if (gi0 >= m_pad) break;
                        const uint8_t * qb = q4b + (gi0 >> 5) * 18;
                        uint16_t d4bits; memcpy(&d4bits, qb, 2);
                        float d = fp16_to_f32_bits(d4bits);
                        int32_t ll_tab[16];
                        for (int qq = 0; qq < 16; qq++) {
                            float lo_f = ((float)(qq - 8) - 0.5f) * d;
                            ll_tab[qq] = lex16((uint16_t)(bf16_ceil_f32(f32bits(lo_f)) >> 16));
                        }
                        const uint8_t * qbytes = qb + 2;
                        int lim = 32;
                        int64_t rem = m_pad - gi0;
                        if (rem < lim) lim = (int) rem;
                        for (int i = 0; i < lim; i++) {
                            int64_t gi = gi0 + i;
                            int32_t q = (i < 16) ? ((qbytes[i] & 0x0F) - 8) : ((qbytes[i - 16] >> 4) - 8);
                            int bitpos = g32 * 32 + i;
                            int32_t offv = lobase[bitpos];
                            int bit = (bmrow[bitpos >> 3] >> (7 - (bitpos & 7))) & 1;
                            if (bit) {
                                /* absolute-escape: pool holds raw BF16 bits (u16) */
                                out[gi] = pool[rank];
                                rank++;
                            } else {
                                out[gi] = unlex(ll_tab[q + 8] + offv);
                            }
                        }
                    }
                }
                if (fb) {
                    _fseeki64(fb, OFF64(bdata_start + btt->off + done * 2), SEEK_SET);
                    if (fread(refbuf, 2, (size_t) m_real, fb) != (size_t) m_real) return 1;
                    for (int64_t i = 0; i < m_real; i++) {
                        if (out[i] != refbuf[i]) {
                            if (!first_bad_set) {
                                first_bad_set = 1;
                                snprintf(first_bad_name, sizeof(first_bad_name), "%s", e->name);
                                first_bad_elem = done + (uint64_t) i;
                                first_bad_got = out[i]; first_bad_want = refbuf[i];
                            }
                            n_mism++;
                        }
                    }
                }
                for (int64_t i = 0; i < m_real; i++) ck += out[i];
                done += (uint64_t) m_real;
            }
        }
        total_dt += now_s() - t0;
    }
    double dt = total_dt / reps;
    double ge = (double) tot_elems / reps, gr = (double) tot_read / reps;
    printf("[klsb-bench] %.1f Melem/s  %.2f GB/s decoded  %.2f GB/s sidecar-read  (ck=%llu, reps=%d)\n",
           ge / dt / 1e6, 2.0 * ge / dt / 1e9, gr / dt / 1e9, (unsigned long long)ck, reps);
    if (fb) {
        if (n_mism == 0) {
            printf("[klsb-verify] ALL %llu elems BIT-EXACT vs %s\n",
                   (unsigned long long)(tot_elems / (reps ? reps : 1)), verify_path);
            return 0;
        }
        printf("[klsb-verify] FAIL mismatches=%llu first: %s elem %llu got=%04x want=%04x\n",
               (unsigned long long) n_mism, first_bad_name,
               (unsigned long long) first_bad_elem, first_bad_got, first_bad_want);
        return 1;
    }
    return 0;
}

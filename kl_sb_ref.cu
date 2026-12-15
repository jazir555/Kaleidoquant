/* kl_sb_ref.cu — standalone test of the reference-order KLSB kernel on one tensor.
 * Build: nvcc -ccbin "<msvc bin>" -O3 -arch=sm_89 kl_sb_ref.cu -o kl_sb_ref.exe
 * Run:   kl_sb_ref.exe q4.gguf q4_off klsb rec_off idx_off rec_bytes ne0 nrows ncols
 */
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <cstring>
#include <intrin.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__device__ __forceinline__ uint16_t klsb_bf16_ceil_bits_d(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t sign = u & 0x80000000u, mag = u & 0x7FFFFFFFu;
    uint32_t bump = (!sign && (mag & 0xFFFFu)) ? 0x10000u : 0u;
    return (uint16_t)((((mag & 0xFFFF0000u) + bump) | sign) >> 16);
}
static inline uint16_t klsb_bf16_ceil_bits_h(float x) {
    uint32_t u; memcpy(&u, &x, 4);
    uint32_t sign = u & 0x80000000u, mag = u & 0x7FFFFFFFu;
    uint32_t bump = (!sign && (mag & 0xFFFFu)) ? 0x10000u : 0u;
    return (uint16_t)((((mag & 0xFFFF0000u) + bump) | sign) >> 16);
}

__device__ __forceinline__ float klsb_dot_lane(const uint8_t * q4row,
        const uint8_t * rec, const uint64_t * idx, int rowblk, int ne0, int p,
        const void * x, int x_f32, long long xbase) {
    float acc = 0.f;
    int ng = ne0 >> 5;
    for (int g = 0; g < ng; g++) {
        int b = g >> 3, gi = g & 7;
        const uint8_t * rp = rec + idx[rowblk + b];
        const uint8_t * bmp = rp, * lob = rp + 32;
        const uint16_t * pool = (const uint16_t *)(rp + 288);
        const uint8_t * qb = q4row + (long long)g * 18;
        uint16_t d4 = (uint16_t)qb[0] | ((uint16_t)qb[1] << 8);
        float d = __half2float(__ushort_as_half(d4));
        int qn = (p < 16) ? (qb[2 + p] & 0x0F) : (qb[2 + p - 16] >> 4);
        uint16_t anchor = klsb_bf16_ceil_bits_d(((float)(qn - 8) - 0.5f) * d);
        int e = gi * 32 + p;
        int delta = lob[e];
        int16_t mask = (anchor >> 15) ? (int16_t)-1 : (int16_t)0;
        uint16_t bits = (uint16_t)((int)anchor + ((delta ^ mask) - mask));
        uint32_t G = ((uint32_t)bmp[gi * 4] << 24) | ((uint32_t)bmp[gi * 4 + 1] << 16) |
                     ((uint32_t)bmp[gi * 4 + 2] << 8) | (uint32_t)bmp[gi * 4 + 3];
        int base = 0;
        for (int by = 0; by < gi * 4; by++) base += __popc((unsigned)bmp[by]);
        int within = (p == 0) ? 0 : __popc(G >> (32 - p));
        int set = (G >> (31 - p)) & 1;
        if (set) bits = pool[base + within];
        float wv = __uint_as_float(((uint32_t)bits) << 16);
        long long xi = xbase + (long long)g * 32 + p;
        float xv = x_f32 ? ((const float *)x)[xi]
                         : __uint_as_float(((uint32_t)((const uint16_t *)x)[xi]) << 16);
        acc = __fadd_rn(__fmul_rn(wv, xv), acc);
    }
    return acc;
}

__global__ void klsb_ref_kernel(const uint8_t * __restrict__ q4base,
                                uint8_t ** __restrict__ recs,
                                uint64_t ** __restrict__ idxs,
                                const long long * __restrict__ q4off,
                                const long long * __restrict__ dstoff,
                                const long long * __restrict__ xbase,
                                const void * __restrict__ x, int x_f32,
                                float * __restrict__ dst, int ne0, int rows,
                                long long npairs, int WPB) {
    int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    long long gidx = (long long)blockIdx.x * WPB + w;
    if (gidx >= (long long)rows * npairs) return;
    int row = (int)(gidx % rows);
    long long pair = gidx / rows;
    const uint8_t * q4row = q4base + q4off[pair] + (long long)row * ne0 / 32 * 18;
    int rowblk = row * (ne0 >> 8);
    float acc = klsb_dot_lane(q4row, recs[pair], idxs[pair], rowblk, ne0, lane,
                              x, x_f32, xbase[pair]);
    __shared__ float sh[32 * 8];
    sh[w * 32 + lane] = acc;
    __syncwarp();
    if (lane == 0) {
        float c[8];
        for (int k = 0; k < 8; k++) {
            float a0 = sh[w * 32 + k], a1 = sh[w * 32 + 16 + k];
            float a2 = sh[w * 32 + 8 + k], a3 = sh[w * 32 + 24 + k];
            c[k] = __fadd_rn(__fadd_rn(a0, a1), __fadd_rn(a2, a3));
        }
        float g0 = __fadd_rn(c[0], c[4]), g1 = __fadd_rn(c[1], c[5]);
        float g2 = __fadd_rn(c[2], c[6]), g3 = __fadd_rn(c[3], c[7]);
        dst[dstoff[pair] + row] = __fadd_rn(__fadd_rn(g0, g2), __fadd_rn(g1, g3));
    }
}

/* CPU reference: same order, scalar, no FMA */
static float cpu_ref_row(const uint8_t * q4row, const uint8_t * rec, const uint64_t * idx,
                         int rowblk, int ne0, const uint16_t * x, long long xbase) {
    float acc[32];
    for (int p = 0; p < 32; p++) acc[p] = 0.f;
    int ng = ne0 >> 5;
    for (int g = 0; g < ng; g++) {
        int b = g >> 3, gi = g & 7;
        const uint8_t * rp = rec + idx[rowblk + b];
        const uint8_t * bmp = rp, * lob = rp + 32;
        const uint16_t * pool = (const uint16_t *)(rp + 288);
        const uint8_t * qb = q4row + (long long)g * 18;
        uint16_t d4 = (uint16_t)qb[0] | ((uint16_t)qb[1] << 8);
        float d; { __half hh; memcpy(&hh, &d4, 2); d = __half2float(hh); }
        int base = 0;
        for (int by = 0; by < gi * 4; by++) base += __popcnt((unsigned)bmp[by]);
        for (int p = 0; p < 32; p++) {
            int qn = (p < 16) ? (qb[2 + p] & 0x0F) : (qb[2 + p - 16] >> 4);
            uint16_t anchor = klsb_bf16_ceil_bits_h(((float)(qn - 8) - 0.5f) * d);
            int e = gi * 32 + p;
            int delta = lob[e];
            int16_t mask = (anchor >> 15) ? (int16_t)-1 : (int16_t)0;
            uint16_t bits = (uint16_t)((int)anchor + ((delta ^ mask) - mask));
            int set = (bmp[e >> 3] >> (7 - (e & 7))) & 1;
            if (set) { int within = 0; for (int q = 0; q < p; q++) within += (bmp[(gi*32+q)>>3] >> (7-((gi*32+q)&7))) & 1; bits = pool[base + within]; }
            float wv; uint32_t bu = ((uint32_t)bits) << 16; memcpy(&wv, &bu, 4);
            uint16_t xh = x[xbase + (long long)g * 32 + p];
            float xv; uint32_t xu = ((uint32_t)xh) << 16; memcpy(&xv, &xu, 4);
            float m = wv * xv;
            acc[p] = acc[p] + m;
        }
    }
    float c[8];
    for (int k = 0; k < 8; k++) c[k] = (acc[k] + acc[16 + k]) + (acc[8 + k] + acc[24 + k]);
    float g0 = c[0] + c[4], g1 = c[1] + c[5], g2 = c[2] + c[6], g3 = c[3] + c[7];
    return (g0 + g2) + (g1 + g3);
}

static void read_at(FILE * f, uint64_t off, void * buf, size_t n) {
    _fseeki64(f, (long long) off, SEEK_SET);
    if (fread(buf, 1, n, f) != n) { fprintf(stderr, "short read at %llu n=%zu\n", (unsigned long long)off, n); exit(1); }
}

int main(int argc, char ** argv) {
    if (argc < 10) { fprintf(stderr, "args: q4.gguf q4_off klsb rec_off idx_off rec_bytes ne0 nrows ncols\n"); return 1; }
    const char * q4p = argv[1];
    uint64_t q4_off = strtoull(argv[2], 0, 10);
    const char * klp = argv[3];
    uint64_t rec_off = strtoull(argv[4], 0, 10);
    uint64_t idx_off = strtoull(argv[5], 0, 10);
    uint64_t rec_bytes = strtoull(argv[6], 0, 10);
    int ne0 = atoi(argv[7]), nrows = atoi(argv[8]), ncols = atoi(argv[9]);
    uint64_t nblocks = (uint64_t) ne0 * nrows / 256;
    size_t q4_len = (size_t) ne0 * nrows / 32 * 18;

    std::vector<uint8_t> q4(q4_len);
    FILE * fq = fopen(q4p, "rb"); if (!fq) { perror("q4"); return 1; }
    read_at(fq, q4_off, q4.data(), q4_len); fclose(fq);

    std::vector<uint64_t> idx(nblocks);
    FILE * fk = fopen(klp, "rb"); if (!fk) { perror("klsb"); return 1; }
    read_at(fk, idx_off, idx.data(), nblocks * 8);
    uint64_t base = idx[0];
    std::vector<uint8_t> rec((size_t)(idx[nblocks - 1] - base) + 4096);
    size_t span = (size_t)(rec_bytes - base);
    if (span > rec.size()) rec.resize(span);
    read_at(fk, rec_off + base, rec.data(), span); fclose(fk);
    fprintf(stderr, "idx base=%llu last=%llu nblocks=%llu span=%zu rec_bytes=%llu\n",
            (unsigned long long)base, (unsigned long long)idx[nblocks-1], (unsigned long long)nblocks, span, (unsigned long long)rec_bytes);
    /* rebase idx */
    for (uint64_t i = 0; i < nblocks; i++) idx[i] -= base;

    /* x: deterministic bf16 random, then host f32 copy for cpu_ref */
    std::vector<uint16_t> xh((size_t) ncols * ne0);
    for (size_t i = 0; i < xh.size(); i++) {
        float v = ((int)((i * 2654435761u) % 2001) - 1000) / 997.0f;
        uint32_t u; memcpy(&u, &v, 4);
        xh[i] = (uint16_t)(u >> 16);
    }

    uint8_t * d_q4 = 0, * d_rec = 0; uint64_t * d_idx = 0; uint16_t * d_x = 0; float * d_dst = 0;
    uint8_t ** d_recs = 0; uint64_t ** d_idxs = 0;
    long long * d_q4o = 0, * d_off = 0, * d_xb = 0;
    cudaMalloc(&d_q4, q4_len);
    cudaMalloc(&d_rec, span);
    cudaMalloc(&d_idx, nblocks * 8);
    cudaMalloc(&d_x, xh.size() * 2);
    cudaMalloc(&d_dst, (size_t) ncols * nrows * 4);
    cudaMemcpy(d_q4, q4.data(), q4_len, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rec, rec.data(), span, cudaMemcpyHostToDevice);
    cudaMemcpy(d_idx, idx.data(), nblocks * 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);

    std::vector<uint8_t *> hrec(ncols, d_rec);
    std::vector<uint64_t *> hidx(ncols, d_idx);
    std::vector<long long> hq4(ncols, 0), hoff(ncols), hxb(ncols);
    for (int c = 0; c < ncols; c++) { hoff[c] = (long long) c * nrows; hxb[c] = (long long) c * ne0; }
    cudaMalloc(&d_recs, ncols * sizeof(void *));
    cudaMalloc(&d_idxs, ncols * sizeof(void *));
    cudaMalloc(&d_q4o, ncols * sizeof(long long));
    cudaMalloc(&d_off, ncols * sizeof(long long));
    cudaMalloc(&d_xb, ncols * sizeof(long long));
    cudaMemcpy(d_recs, hrec.data(), ncols * sizeof(void *), cudaMemcpyHostToDevice);
    cudaMemcpy(d_idxs, hidx.data(), ncols * sizeof(void *), cudaMemcpyHostToDevice);
    cudaMemcpy(d_q4o, hq4.data(), ncols * sizeof(long long), cudaMemcpyHostToDevice);
    cudaMemcpy(d_off, hoff.data(), ncols * sizeof(long long), cudaMemcpyHostToDevice);
    cudaMemcpy(d_xb, hxb.data(), ncols * sizeof(long long), cudaMemcpyHostToDevice);

    int WPB = 8;
    long long total = (long long) nrows * ncols;
    long long blocks = (total + WPB - 1) / WPB;
    klsb_ref_kernel<<<(unsigned) blocks, WPB * 32>>>(
        d_q4, d_recs, d_idxs, d_q4o, d_off, d_xb, d_x, 0, d_dst, ne0, nrows, ncols, WPB);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err)); return 2; }

    std::vector<float> out((size_t) ncols * nrows);
    cudaMemcpy(out.data(), d_dst, out.size() * 4, cudaMemcpyDeviceToHost);
    int bad = 0, checked = 0;
    for (int c = 0; c < ncols; c++) {
        for (int r = 0; r < nrows; r++) {
            if (r >= 400 && r < nrows - 2) continue;
            float ref = cpu_ref_row(q4.data() + (long long) r * ne0 / 32 * 18,
                                    rec.data(), idx.data(), r * (ne0 >> 8), ne0, xh.data(), hxb[c]);
            float got = out[(size_t) c * nrows + r];
            uint32_t ur, ug; memcpy(&ur, &ref, 4); memcpy(&ug, &got, 4);
            checked++;
            if (ur != ug) { if (bad < 8) fprintf(stderr, "MISMATCH c=%d r=%d ref=%a got=%a\n", c, r, ref, got); bad++; }
        }
    }
    fprintf(stderr, "checked=%d mismatches=%d %s\n", checked, bad, bad ? "FAIL" : "PASS");
    return bad ? 3 : 0;
}

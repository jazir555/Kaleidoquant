/* kl_sb_mv.cu — fused exact KLSB matvec on CUDA.
 *
 * dst[row] = sum_j exact_bf16(w[row][j]) * x[j], where w is reconstructed
 * bit-exactly from Q4_0 blocks + KLSB v2 records (same integer path as the
 * CPU kernel), then accumulated in f32. One thread per 32-element Q4 group;
 * escape rank is resolved by prefix popcount over the block bitmap.
 *
 * Build: nvcc -ccbin <msvc bin> -O3 -arch=sm_89 kl_sb_mv.cu -o kl_sb_mv.exe
 * Run:   kl_sb_mv.exe q4.gguf q4_off klsb rec_off idx_off ne0 nrows
 */
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__device__ __forceinline__ uint16_t bf16_ceil_bits(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t sign = u & 0x80000000u, mag = u & 0x7FFFFFFFu;
    uint32_t bump = (!sign && (mag & 0xFFFFu)) ? 0x10000u : 0u;
    return (uint16_t)((((mag & 0xFFFF0000u) + bump) | sign) >> 16);
}
__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(((uint32_t)b) << 16);
}

/* one block per output row; threads = ne0/32 groups */
__global__ void klsb_mv_kernel(const uint8_t * __restrict__ q4,
                               const uint8_t * __restrict__ rec,
                               const uint64_t * __restrict__ idx,
                               const uint16_t * __restrict__ x,
                               float * __restrict__ dst,
                               int ne0) {
    extern __shared__ float red[];
    int row = blockIdx.x;
    int ng  = ne0 >> 5;                 /* 32-elem groups per row */
    long long row_q4 = (long long)row * ne0 / 32 * 18;
    float part = 0.f;
    for (int g = threadIdx.x; g < ng; g += blockDim.x) {
        int b = g >> 3;                 /* 256-elem block within row */
        int gi = g & 7;                 /* group within block */
        const uint8_t * rp = rec + idx[(long long)row * (ne0 >> 8) + b];
        const uint8_t * bmp = rp;
        const uint8_t * lob = rp + 32;
        const uint16_t * pool = (const uint16_t *)(rp + 288);
        /* rank base: escapes in elements [0, gi*32) of this block */
        int base = 0;
        int nbits = gi * 32;
        for (int by = 0; by < (nbits >> 3); by++)
            base += __popc((unsigned)bmp[by]);
        int within = 0;
        const uint8_t * qb = q4 + row_q4 + (long long)g * 18;
        uint16_t d4bits = (uint16_t)qb[0] | ((uint16_t)qb[1] << 8);
        float d = __half2float(__ushort_as_half(d4bits));
        int elem0 = gi * 32;
        for (int i = 0; i < 32; i++) {
            int qn = (i < 16) ? (qb[2 + i] & 0x0F) : (qb[2 + i - 16] >> 4);
            uint16_t anchor = bf16_ceil_bits(((float)(qn - 8) - 0.5f) * d);
            int e = elem0 + i;
            int delta = lob[e];
            int16_t mask = (anchor >> 15) ? (int16_t)-1 : (int16_t)0;
            uint16_t bits = (uint16_t)((int)anchor + ((delta ^ mask) - mask));
            int set = (bmp[e >> 3] >> (7 - (e & 7))) & 1;
            if (set) bits = pool[base + within++];
            part += bf16_to_f32(bits) * bf16_to_f32(x[g * 32 + i]);
        }
    }
    red[threadIdx.x] = part;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) dst[row] = red[0];
}

static bool rd(FILE * f, long long off, void * buf, size_t n) {
    if (_fseeki64(f, off, SEEK_SET) != 0) return false;
    return fread(buf, 1, n, f) == n;
}

int main(int argc, char ** argv) {
    if (argc < 8) { fprintf(stderr, "usage: %s q4.gguf q4_off klsb rec_off idx_off ne0 nrows\n", argv[0]); return 2; }
    const char * q4p = argv[1]; long long q4off = _atoi64(argv[2]);
    const char * kp  = argv[3]; long long recoff = _atoi64(argv[4]); long long idxoff = _atoi64(argv[5]);
    int ne0 = atoi(argv[6]); long long nrows = _atoi64(argv[7]);
    if (ne0 % 256) { fprintf(stderr, "ne0 must be mult of 256\n"); return 2; }

    long long total = nrows * ne0;
    long long nblocks_all = total / 256;
    FILE * fq = fopen(q4p, "rb"), * fk = fopen(kp, "rb");
    if (!fq || !fk) { fprintf(stderr, "open\n"); return 1; }

    uint64_t * idx = (uint64_t *)malloc((size_t)nblocks_all * 8);
    if (!rd(fk, idxoff, idx, (size_t)nblocks_all * 8)) { fprintf(stderr, "idx\n"); return 1; }
    uint64_t base = idx[0];
    uint64_t span = idx[nblocks_all - 1] - base + 800;
    for (long long b = 0; b < nblocks_all; b++) idx[b] -= base;
    uint8_t * h_q4 = (uint8_t *)malloc((size_t)total / 32 * 18);
    uint8_t * h_rec = (uint8_t *)malloc((size_t)span);
    if (!rd(fq, q4off, h_q4, (size_t)total / 32 * 18)) { fprintf(stderr, "q4\n"); return 1; }
    if (!rd(fk, recoff + (long long)base, h_rec, (size_t)span)) { fprintf(stderr, "rec\n"); return 1; }

    uint8_t * d_q4; uint8_t * d_rec; uint64_t * d_idx; __half * d_x; float * d_dst;
    cudaMalloc(&d_q4, (size_t)total / 32 * 18);
    cudaMalloc(&d_rec, (size_t)span);
    cudaMalloc(&d_idx, (size_t)nblocks_all * 8);
    cudaMalloc(&d_x, (size_t)ne0 * 2);
    cudaMalloc(&d_dst, (size_t)nrows * 4);
    cudaMemcpy(d_q4, h_q4, (size_t)total / 32 * 18, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rec, h_rec, (size_t)span, cudaMemcpyHostToDevice);
    cudaMemcpy(d_idx, idx, (size_t)nblocks_all * 8, cudaMemcpyHostToDevice);
    { uint16_t * hx = (uint16_t *)malloc((size_t)ne0 * 2);
      for (int j = 0; j < ne0; j++) hx[j] = 0x3F80; /* bf16 1.0 */
      cudaMemcpy(d_x, hx, (size_t)ne0 * 2, cudaMemcpyHostToDevice); free(hx); }

    int threads = ne0 >> 5; if (threads > 256) threads = 256;
    size_t shmem = (size_t)threads * sizeof(float);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int r = 0; r < 5; r++)
        klsb_mv_kernel<<<(unsigned)nrows, threads, shmem>>>(d_q4, d_rec, d_idx,
            (const uint16_t *)d_x, d_dst, ne0);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms = 0; cudaEventElapsedTime(&ms, e0, e1); ms /= 5.0f;
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) { fprintf(stderr, "kernel: %s\n", cudaGetErrorString(err)); return 1; }

    float * dst = (float *)malloc((size_t)nrows * 4);
    cudaMemcpy(dst, d_dst, (size_t)nrows * 4, cudaMemcpyDeviceToHost);
    double ge = (double)total;
    printf("[klsb-mv] nrows=%lld ne0=%d  %.2f ms  %.1f Gelem/s  %.1f GFLOP/s  dst[0..3]=%.6f %.6f %.6f %.6f\n",
           nrows, ne0, ms, ge / (ms * 1e6), 2.0 * ge / (ms * 1e6),
           dst[0], dst[1], dst[2], dst[3]);
    return 0;
}

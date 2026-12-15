/* kl_sb_gpu.cu — KLSB v2 exact reconstruction on CUDA (standalone test).
 * Proves exactness is GPU-implementable bit-for-bit and measures throughput.
 * Build: nvcc -O3 -arch=sm_89 kl_sb_gpu.cu -o kl_sb_gpu.exe
 * Run:   kl_sb_gpu.exe q4.gguf q4_off klsb rec_off idx_off bf16.gguf bf16_off n_elems
 */
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__device__ __forceinline__ uint16_t bf16_ceil_bits(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t sign = u & 0x80000000u;
    uint32_t mag  = u & 0x7FFFFFFFu;
    uint32_t bump = (!sign && (mag & 0xFFFFu)) ? 0x10000u : 0u;
    uint32_t r = ((mag & 0xFFFF0000u) + bump) | sign;
    return (uint16_t)(r >> 16);
}

/* One thread per 256-element block; rec points at contiguous records,
 * idx[b] is the byte offset of block b within the record stream. */
__global__ void klsb_recon_kernel(const uint8_t * __restrict__ q4,
                                  const uint8_t * __restrict__ rec,
                                  const uint64_t * __restrict__ idx,
                                  uint16_t * __restrict__ out,
                                  long long nblocks) {
    long long b = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nblocks) return;
    const uint8_t * rp = rec + idx[b];
    const uint8_t * bmp = rp;
    const uint8_t * lob = rp + 32;
    const uint16_t * pool = (const uint16_t *)(rp + 288);
    const uint8_t * q4b = q4 + b * 8 * 18;
    int rank = 0;
    for (int g = 0; g < 8; g++) {
        const uint8_t * qb = q4b + g * 18;
        uint16_t d4bits = (uint16_t)qb[0] | ((uint16_t)qb[1] << 8);
        float d = __half2float(__ushort_as_half(d4bits));
        for (int i = 0; i < 32; i++) {
            int qn = (i < 16) ? (qb[2 + i] & 0x0F) : (qb[2 + i - 16] >> 4);
            int qi = qn - 8;
            uint16_t anchor = bf16_ceil_bits(((float)qi - 0.5f) * d);
            int elem = g * 32 + i;
            int delta = lob[elem];
            int16_t mask = (anchor >> 15) ? (int16_t)-1 : (int16_t)0;
            uint16_t bits = (uint16_t)((int)anchor + ((delta ^ mask) - mask));
            int set = (bmp[elem >> 3] >> (7 - (elem & 7))) & 1;
            if (set) bits = pool[rank++];
            out[b * 256 + elem] = bits;
        }
    }
}

static bool rd(FILE * f, long long off, void * buf, size_t n) {
    if (_fseeki64(f, off, SEEK_SET) != 0) return false;
    return fread(buf, 1, n, f) == n;
}

int main(int argc, char ** argv) {
    if (argc < 9) {
        fprintf(stderr, "usage: %s q4.gguf q4_off klsb rec_off idx_off bf16.gguf bf16_off n_elems\n", argv[0]);
        return 2;
    }
    const char * q4p = argv[1]; long long q4off = _atoi64(argv[2]);
    const char * kp  = argv[3]; long long recoff = _atoi64(argv[4]); long long idxoff = _atoi64(argv[5]);
    const char * bp  = argv[6]; long long bfoff = _atoi64(argv[7]);
    long long n = _atoi64(argv[8]);
    long long nblocks = n / 256;

    FILE * fq = fopen(q4p, "rb");
    FILE * fk = fopen(kp, "rb");
    FILE * fb = fopen(bp, "rb");
    if (!fq || !fk || !fb) { fprintf(stderr, "open failed\n"); return 1; }

    uint64_t * idx = (uint64_t *)malloc((size_t)nblocks * 8);
    if (!rd(fk, idxoff, idx, (size_t)nblocks * 8)) { fprintf(stderr, "idx read\n"); return 1; }
    uint64_t span = idx[nblocks - 1] - idx[0] + 800;
    uint64_t base = idx[0];
    for (long long b = 0; b < nblocks; b++) idx[b] -= base;

    uint8_t  * h_q4  = (uint8_t *)malloc((size_t)nblocks * 8 * 18);
    uint8_t  * h_rec = (uint8_t *)malloc((size_t)span);
    uint16_t * h_out = (uint16_t *)malloc((size_t)n * 2);
    uint16_t * h_ref = (uint16_t *)malloc((size_t)n * 2);
    if (!h_q4 || !h_rec || !h_out || !h_ref) { fprintf(stderr, "oom\n"); return 1; }
    if (!rd(fq, q4off, h_q4, (size_t)nblocks * 8 * 18)) { fprintf(stderr, "q4 read\n"); return 1; }
    if (!rd(fk, recoff + (long long)base, h_rec, (size_t)span)) { fprintf(stderr, "rec read\n"); return 1; }
    if (!rd(fb, bfoff, h_ref, (size_t)n * 2)) { fprintf(stderr, "bf16 read\n"); return 1; }

    uint8_t * d_q4; uint8_t * d_rec; uint64_t * d_idx; uint16_t * d_out;
    cudaMalloc(&d_q4, (size_t)nblocks * 8 * 18);
    cudaMalloc(&d_rec, (size_t)span);
    cudaMalloc(&d_idx, (size_t)nblocks * 8);
    cudaMalloc(&d_out, (size_t)n * 2);
    cudaMemcpy(d_q4, h_q4, (size_t)nblocks * 8 * 18, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rec, h_rec, (size_t)span, cudaMemcpyHostToDevice);
    cudaMemcpy(d_idx, idx, (size_t)nblocks * 8, cudaMemcpyHostToDevice);

    int threads = 128;
    long long grids = (nblocks + threads - 1) / threads;
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int r = 0; r < 5; r++)
        klsb_recon_kernel<<<(unsigned)grids, threads>>>(d_q4, d_rec, d_idx, d_out, nblocks);
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms = 0; cudaEventElapsedTime(&ms, e0, e1); ms /= 5.0f;
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) { fprintf(stderr, "kernel: %s\n", cudaGetErrorString(err)); return 1; }
    cudaMemcpy(h_out, d_out, (size_t)n * 2, cudaMemcpyDeviceToHost);

    long long bad = 0, first = -1;
    for (long long i = 0; i < n; i++)
        if (h_out[i] != h_ref[i]) { if (first < 0) first = i; bad++; }
    double msps = (double)n / (ms * 1e3);
    printf("[klsb-gpu] n=%lld  %.2f ms  %.1f Melem/s  %s", n, ms, msps,
           bad ? "MISMATCH" : "BIT-EXACT");
    if (bad) printf("  bad=%lld first=%lld got=%04x want=%04x", bad, first,
                    h_out[first], h_ref[first]);
    printf("\n");
    return bad ? 1 : 0;
}

/* klsb-cuda.cuh — KLSB sidecar registry + fused exact matvec for ggml-cuda.
 *
 * Included once, from ggml-cuda.cu. When KALEIDOSCOPE_KLSB is set and a
 * Q4_0 mul_mat's tensor is present in the sidecar, reconstructs exact BF16
 * weights from Q4 blocks + v2 records on the GPU and accumulates in f32.
 * Only the single-vector decode shape (ne11 == 1, contiguous) is handled;
 * everything else falls through to the stock CUDA kernels.
 */
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "common.cuh"

__device__ __forceinline__ uint16_t klsb_bf16_ceil_bits(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t sign = u & 0x80000000u, mag = u & 0x7FFFFFFFu;
    uint32_t bump = (!sign && (mag & 0xFFFFu)) ? 0x10000u : 0u;
    return (uint16_t)((((mag & 0xFFFF0000u) + bump) | sign) >> 16);
}

/* Batched exact matvec (ncols up to KLSB_MAXCOLS): verifies k draft tokens
 * against one reconstruction pass over the weights -- the amortization that
 * makes speculative decoding "land instantly". dst[c*stride + row]. */
#define KLSB_MAXCOLS 8

__global__ void klsb_mm_kernel(const uint8_t * __restrict__ q4,
                               const uint8_t * __restrict__ rec,
                               const uint64_t * __restrict__ idx,
                               const void * __restrict__ x, int x_f32,
                               float * __restrict__ dst, int ne0, int ncols,
                               long long dst_stride) {
    extern __shared__ float red[];   /* KLSB_MAXCOLS * blockDim.x */
    int row = blockIdx.x;
    int ng  = ne0 >> 5;
    long long row_q4 = (long long)row * ne0 / 32 * 18;
    float part[KLSB_MAXCOLS];
    #pragma unroll
    for (int c = 0; c < KLSB_MAXCOLS; c++) part[c] = 0.f;
    for (int g = threadIdx.x; g < ng; g += blockDim.x) {
        int b = g >> 3, gi = g & 7;
        const uint8_t * rp = rec + idx[(long long)row * (ne0 >> 8) + b];
        const uint8_t * bmp = rp, * lob = rp + 32;
        const uint16_t * pool = (const uint16_t *)(rp + 288);
        int base = 0, nbits = gi * 32;
        for (int by = 0; by < (nbits >> 3); by++) base += __popc((unsigned)bmp[by]);
        int within = 0;
        const uint8_t * qb = q4 + row_q4 + (long long)g * 18;
        uint16_t d4 = (uint16_t)qb[0] | ((uint16_t)qb[1] << 8);
        float d = __half2float(__ushort_as_half(d4));
        int elem0 = gi * 32;
        float w[32];
        for (int i = 0; i < 32; i++) {
            int qn = (i < 16) ? (qb[2 + i] & 0x0F) : (qb[2 + i - 16] >> 4);
            uint16_t anchor = klsb_bf16_ceil_bits(((float)(qn - 8) - 0.5f) * d);
            int e = elem0 + i;
            int delta = lob[e];
            int16_t mask = (anchor >> 15) ? (int16_t)-1 : (int16_t)0;
            uint16_t bits = (uint16_t)((int)anchor + ((delta ^ mask) - mask));
            int set = (bmp[e >> 3] >> (7 - (e & 7))) & 1;
            if (set) bits = pool[base + within++];
            w[i] = __uint_as_float(((uint32_t)bits) << 16);
        }
        for (int c = 0; c < ncols; c++) {
            long long off = (long long)c * ne0 + g * 32;
            float s = 0.f;
            if (x_f32) { const float * xf = (const float *)x;
                for (int i = 0; i < 32; i++) s += w[i] * xf[off + i];
            } else { const uint16_t * xb = (const uint16_t *)x;
                for (int i = 0; i < 32; i++) s += w[i] * __uint_as_float(((uint32_t)xb[off + i]) << 16);
            }
            part[c] += s;
        }
    }
    #pragma unroll
    for (int c = 0; c < KLSB_MAXCOLS; c++) red[c * blockDim.x + threadIdx.x] = part[c];
    __syncthreads();
    for (int c = 0; c < ncols; c++) {
        for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (threadIdx.x < s) red[c * blockDim.x + threadIdx.x] += red[c * blockDim.x + threadIdx.x + s];
            __syncthreads();
        }
        if (threadIdx.x == 0) dst[(long long)c * dst_stride + row] = red[c * blockDim.x];
    }
}

namespace klsb_cuda {

struct Slab {                 /* per-expert VRAM cache (hot-expert residency) */
    uint8_t  * rec = nullptr;
    uint64_t * idx = nullptr;
    uint64_t bytes = 0;
    bool     ready = false;
};

struct Entry {
    std::string name;
    const uint8_t  * rec_host = nullptr;
    const uint64_t * idx_host = nullptr;
    uint64_t rec_bytes = 0;
    uint64_t nblocks = 0;
    uint8_t  * dev_rec = nullptr;
    uint64_t * dev_idx = nullptr;
    bool uploading = false;
    bool ready = false;
    /* expert geometry (mul_mat_id): tensor dims [ne0, ne1, nexp] */
    int64_t ne0 = 0, ne1 = 0, nexp = 0, bps = 0; /* bps = blocks per expert slab */
    std::vector<Slab> slabs;
};

static std::vector<Entry> g_entries;
static const uint8_t * g_base = nullptr; /* mmap of the sidecar (demand-paged) */
static int g_state = 0;                  /* 0 uninit, 1 active, -1 disabled */

/* Read-only file mapping so the 73.8 GB sidecar is demand-paged, never
 * loaded into RAM wholesale. Slices are copied to VRAM per tensor. */
static const uint8_t * map_ro(const char * path, long long * out_sz) {
    HANDLE hf = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hf == INVALID_HANDLE_VALUE) return nullptr;
    LARGE_INTEGER li; if (!GetFileSizeEx(hf, &li)) { CloseHandle(hf); return nullptr; }
    *out_sz = li.QuadPart;
    HANDLE hm = CreateFileMappingA(hf, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!hm) { CloseHandle(hf); return nullptr; }
    void * v = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(hm); CloseHandle(hf);
    return (const uint8_t *) v;
}

static bool init_from_env() {
    if (g_state != 0) return g_state > 0;
    const char * path = getenv("KALEIDOSCOPE_KLSB");
    if (!path || !path[0]) { g_state = -1; return false; }
    long long sz = 0;
    const uint8_t * p = map_ro(path, &sz);
    if (!p || sz < 20) { g_state = -1; return false; }
    g_base = p;
    const uint8_t * end = p + sz;
    if (memcmp(p, "KLSB", 4) != 0) { g_state = -1; return false; }
    uint32_t ver, nent; memcpy(&ver, p + 4, 4); memcpy(&nent, p + 8, 4);
    if (ver != 2) {
        /* Refuse loudly: the CUDA KLSB kernels decode the v2 record layout
         * only. v4/v6 records would be misdecoded, so do not silently fall
         * through to the lossy stock kernels without saying so. */
        fprintf(stderr,
                "[klsb-cuda] FATAL: sidecar version %u is not supported by the CUDA KLSB kernels "
                "(only v2); refusing to decode. Use the CPU backend for v4/v6, or convert the sidecar.\n",
                ver);
        g_state = -1; return false;
    }
    const uint8_t * cur = p + 20;
    for (uint32_t i = 0; i < nent; i++) {
        if (cur + 12 > end) { g_state = -1; return false; }
        uint16_t nl; uint8_t nd, fl;
        memcpy(&nl, cur, 2); memcpy(&nd, cur + 2, 1); memcpy(&fl, cur + 3, 1); cur += 4;
        if (nd > 8 || fl != 0) { g_state = -1; return false; }
        if (cur + 8 + 8 * (size_t) nd + 48 + nl > end) { g_state = -1; return false; }
        uint64_t ne; memcpy(&ne, cur, 8); cur += 8;
        uint64_t dims[8] = {0};
        memcpy(dims, cur, 8 * (size_t) nd); cur += 8 * nd;
        uint64_t f6[6]; memcpy(f6, cur, 48); cur += 48;
        const uint64_t rec = f6[0], idx = f6[1], rec_bytes = f6[4];
        Entry e;
        e.ne0 = (int64_t) dims[0]; e.ne1 = (int64_t) dims[1];
        e.nexp = (nd >= 3) ? (int64_t) dims[2] : 1;
        e.bps = (e.nexp > 1) ? (e.ne0 * e.ne1 / 256) : 0;
        if (e.nexp > 1) e.slabs.resize((size_t) e.nexp);
        e.name.assign((const char *) cur, nl); cur += nl;
        e.rec_host = p + rec;
        e.idx_host = (const uint64_t *)(p + idx);
        e.rec_bytes = rec_bytes;
        e.nblocks = (ne + 255) / 256;
        g_entries.push_back(std::move(e));
    }
    g_state = 1;
    fprintf(stderr, "[klsb-cuda] registry: %zu tensors from %s\n", g_entries.size(), path);
    return true;
}

/* Graph splitting decorates names, e.g. "CUDA0#blk.0.attn_q.weight#0".
 * Strip the backend/instance decoration to recover the GGUF tensor name. */
static std::string norm_name(const char * name) {
    std::string s = name ? name : "";
    size_t a = s.find('#');
    if (a == std::string::npos) return s;
    size_t b = s.rfind('#');
    if (b > a + 1) return s.substr(a + 1, b - a - 1);
    return s;
}

static Entry * find(const char * name) {
    if (!name) return nullptr;
    for (auto & e : g_entries) if (e.name == name) return &e;
    std::string n = norm_name(name);
    for (auto & e : g_entries) if (e.name == n) return &e;
    return nullptr;
}

static bool ensure_device(Entry * e, cudaStream_t st) {
    if (e->ready) return true;
    if (!e->uploading) {
        e->uploading = true;
        if (cudaMalloc(&e->dev_rec, (size_t) e->rec_bytes) != cudaSuccess) { e->uploading = false; return false; }
        if (cudaMalloc(&e->dev_idx, (size_t)(e->nblocks * 8)) != cudaSuccess) { e->uploading = false; return false; }
        /* records are contiguous from idx[0]; rebase idx relative to idx[0] */
        uint64_t base = e->idx_host[0];
        cudaMemcpyAsync(e->dev_rec, e->rec_host + base, (size_t) e->rec_bytes, cudaMemcpyHostToDevice, st);
        std::vector<uint64_t> ridx((size_t) e->nblocks);
        for (uint64_t i = 0; i < e->nblocks; i++) ridx[(size_t) i] = e->idx_host[i] - base;
        cudaMemcpyAsync(e->dev_idx, ridx.data(), (size_t)(e->nblocks * 8), cudaMemcpyHostToDevice, st);
        cudaStreamSynchronize(st);
        e->ready = true;
        return true;
    }
    return false;
}

/* Per-pair descriptors passed by value in kernel parameters (sm_70+ allows
 * up to 32 KB of kernel params): no shared device staging buffers, so
 * nothing can be overwritten while an earlier launch is still running on
 * the stream. Chunked at KLSB_MAX_PAIRS pairs per launch. */
#define KLSB_MAX_PAIRS 512
struct KlsbPairsArg {
    uint8_t * rec[KLSB_MAX_PAIRS];
    uint64_t * idx[KLSB_MAX_PAIRS];
    long long q4off[KLSB_MAX_PAIRS];
    long long dstoff[KLSB_MAX_PAIRS];
    long long xbase[KLSB_MAX_PAIRS];
};
static_assert(sizeof(KlsbPairsArg) < 30000, "kernel param limit");

__global__ void klsb_ref_kernel(const uint8_t * __restrict__ q4base,
                                KlsbPairsArg arg,
                                const void * __restrict__ x, int x_f32,
                                float * __restrict__ dst, int ne0, int rows,
                                long long npairs, int WPB, long long p0);

static bool launch_ref(cudaStream_t st, const uint8_t * q4base, int ne0, int rows,
                       const std::vector<uint8_t *> & rec, const std::vector<uint64_t *> & idx,
                       const std::vector<long long> & q4off, const std::vector<long long> & dstoff,
                       const std::vector<long long> & xbase, const void * x, int x_f32,
                       float * dst, int64_t pairs) {
    if (pairs < 1 || rows < 1) return false;
    const int WPB = 8;
    for (int64_t p0 = 0; p0 < pairs; p0 += KLSB_MAX_PAIRS) {
        int64_t bn = (pairs - p0) < KLSB_MAX_PAIRS ? (pairs - p0) : KLSB_MAX_PAIRS;
        KlsbPairsArg arg;
        for (int64_t i = 0; i < bn; i++) {
            arg.rec[(size_t) i]    = rec[(size_t) (p0 + i)];
            arg.idx[(size_t) i]    = idx[(size_t) (p0 + i)];
            arg.q4off[(size_t) i]  = q4off[(size_t) (p0 + i)];
            arg.dstoff[(size_t) i] = dstoff[(size_t) (p0 + i)];
            arg.xbase[(size_t) i]  = xbase[(size_t) (p0 + i)];
        }
        long long total = (long long) rows * bn;
        long long blocks = (total + WPB - 1) / WPB;
        klsb_ref_kernel<<<(unsigned) blocks, WPB * 32, 0, st>>>(
            q4base, arg, x, x_f32, dst, ne0, rows, bn, WPB, p0);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
}

static void log_once(const char * reason, const ggml_tensor * t) {
    static std::vector<std::string> seen;
    std::string k = std::string(reason) + "|" + (t && t->name ? t->name : "?");
    for (auto & s : seen) if (s == k) return;
    seen.push_back(k);
    fprintf(stderr, "[klsb-cuda] FALLBACK(%s) tensor=%s type=%d ne=[%lld,%lld] src1_ne1=%lld\n",
            reason, t && t->name ? t->name : "?", t ? (int)t->type : -1,
            t ? (long long)t->ne[0] : -1, t ? (long long)t->ne[1] : -1,
            t ? (long long)t->ne[1] : -1);
}

static bool try_mul_mat(cudaStream_t st, const ggml_tensor * src0,
                        const ggml_tensor * src1, ggml_tensor * dst) {
    if (src0->type != GGML_TYPE_Q4_0) return false;
    if (dst->type != GGML_TYPE_F32) return false;
    int64_t ne0 = src0->ne[0], ne1 = src0->ne[1];
    if (ne0 % 256 || ne1 <= 0) { log_once("ne0%256", src0); return false; }
    if (src1->type != GGML_TYPE_BF16 && src1->type != GGML_TYPE_F32) { log_once("src1type", src0); return false; }
    int64_t ncols = src1->ne[1];
    if (ncols < 1 || src1->ne[0] != ne0) { log_once("ncols", src0); return false; }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) { log_once("noncontig", src0); return false; }
    if (!init_from_env()) return false;
    Entry * e = find(src0->name);
    if (!e) { log_once("noentry", src0); return false; }
    if (!ensure_device(e, st)) return false;

    int x_f32 = (src1->type == GGML_TYPE_F32) ? 1 : 0;
    long long dst_stride = (long long)(dst->nb[1] / sizeof(float));
    std::vector<uint8_t *> rec((size_t) ncols, e->dev_rec);
    std::vector<uint64_t *> idxp((size_t) ncols, e->dev_idx);
    std::vector<long long> q4o((size_t) ncols, 0), dsto((size_t) ncols), xb((size_t) ncols);
    for (int64_t c = 0; c < ncols; c++) { dsto[(size_t) c] = c * dst_stride; xb[(size_t) c] = c * ne0; }
    return launch_ref(st, (const uint8_t *) src0->data, (int) ne0, (int) ne1,
                      rec, idxp, q4o, dsto, xb, (const void *) src1->data, x_f32,
                      (float *) dst->data, ncols);
}

/* ggml_compute_fp32_to_bf16 from ggml-impl.h: RNE, NaNs forced quiet.
 * The CPU kernel's vec_dot_type is BF16, so activations arrive BF16-rounded;
 * CUDA src1 is F32, so convert identically before the dot. */
__device__ __forceinline__ float klsb_round_f32_to_bf16(float s) {
    uint32_t u = __float_as_uint(s);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return __uint_as_float((uint32_t)((u >> 16) | 64u) << 16);
    }
    uint32_t b = (u + (0x7fffu + ((u >> 16) & 1u))) >> 16;
    return __uint_as_float(b << 16);
}

/* ---- Reference-order exact dot (matches ggml_vec_dot_q4_0_klsb bitwise) ----
 * 32 lane accumulators (c1..c4 over 8-lane halves), each summed sequentially
 * over ascending 32-groups with separate round-to-nearest mul and add (no
 * FMA contraction); then the fixed binomial tree. One warp per (row, pair);
 * lane p owns element position p across groups. */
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
        uint16_t anchor = klsb_bf16_ceil_bits(((float)(qn - 8) - 0.5f) * d);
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
        float xv = x_f32 ? klsb_round_f32_to_bf16(((const float *)x)[xi])
                         : __uint_as_float(((uint32_t)((const uint16_t *)x)[xi]) << 16);
        acc = __fadd_rn(__fmul_rn(wv, xv), acc);
    }
    return acc;
}

__global__ void klsb_ref_kernel(const uint8_t * __restrict__ q4base,
                                KlsbPairsArg arg,
                                const void * __restrict__ x, int x_f32,
                                float * __restrict__ dst, int ne0, int rows,
                                long long npairs, int WPB, long long p0) {
    int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    long long gidx = (long long)blockIdx.x * WPB + w;
    if (gidx >= (long long)rows * npairs) return;
    int row = (int)(gidx % rows);
    int pair = (int)(gidx / rows);
    const uint8_t * q4row = q4base + arg.q4off[pair] + (long long)row * ne0 / 32 * 18;
    int rowblk = row * (ne0 >> 8);
    float acc = klsb_dot_lane(q4row, arg.rec[pair], arg.idx[pair], rowblk, ne0, lane,
                              x, x_f32, arg.xbase[pair]);
    __shared__ float sh[32 * 8];
    sh[w * 32 + lane] = acc;
    __syncwarp();
    if (lane == 0) {
        float c[8];
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            float a0 = sh[w * 32 + k], a1 = sh[w * 32 + 16 + k];
            float a2 = sh[w * 32 + 8 + k], a3 = sh[w * 32 + 24 + k];
            c[k] = __fadd_rn(__fadd_rn(a0, a1), __fadd_rn(a2, a3));
        }
        float g0 = __fadd_rn(c[0], c[4]), g1 = __fadd_rn(c[1], c[5]);
        float g2 = __fadd_rn(c[2], c[6]), g3 = __fadd_rn(c[3], c[7]);
        dst[arg.dstoff[pair] + row] = __fadd_rn(__fadd_rn(g0, g2), __fadd_rn(g1, g3));
    }
}

/* ---- Expert decode kernel (mul_mat_id, n_tokens == 1) ----
 * grid = (ne0 rows of an expert, n_slots). Block (row, slot) computes
 * dst[slot*dst_stride + row] = dot(expert[slot][row], x), where the expert
 * is selected by ids[slot] and its sidecar slab is pointed per-slot. */
__global__ void klsb_mmid_kernel(const uint8_t * __restrict__ q4base,
                                 uint8_t ** __restrict__ slot_rec,
                                 uint64_t ** __restrict__ slot_idx,
                                 const long long * __restrict__ slot_q4off,
                                 const long long * __restrict__ dstoff,
                                 const void * __restrict__ x, int x_f32,
                                 float * __restrict__ dst, int ne0, int n_slots,
                                 int use_rowblk_dummy) {
    extern __shared__ float red[];
    int row  = blockIdx.x;
    int slot = blockIdx.y;
    int tok  = blockIdx.z;                 /* token (activation column) */
    int pair = tok * n_slots + slot;
    const uint8_t * rec = slot_rec[pair];
    const uint64_t * idx = slot_idx[pair];
    const uint8_t * q4  = q4base + slot_q4off[pair];
    int ng = ne0 >> 5;
    long long row_q4 = (long long)row * ne0 / 32 * 18;
    int rowblk = row * (ne0 >> 8);
    float part = 0.f;
    for (int g = threadIdx.x; g < ng; g += blockDim.x) {
        int b = g >> 3, gi = g & 7;
        const uint8_t * rp = rec + idx[rowblk + b];
        const uint8_t * bmp = rp, * lob = rp + 32;
        const uint16_t * pool = (const uint16_t *)(rp + 288);
        int base = 0, nbits = gi * 32;
        for (int by = 0; by < (nbits >> 3); by++) base += __popc((unsigned)bmp[by]);
        int within = 0;
        const uint8_t * qb = q4 + row_q4 + (long long)g * 18;
        uint16_t d4 = (uint16_t)qb[0] | ((uint16_t)qb[1] << 8);
        float d = __half2float(__ushort_as_half(d4));
        int elem0 = gi * 32;
        for (int i = 0; i < 32; i++) {
            int qn = (i < 16) ? (qb[2 + i] & 0x0F) : (qb[2 + i - 16] >> 4);
            uint16_t anchor = klsb_bf16_ceil_bits(((float)(qn - 8) - 0.5f) * d);
            int e = elem0 + i;
            int delta = lob[e];
            int16_t mask = (anchor >> 15) ? (int16_t)-1 : (int16_t)0;
            uint16_t bits = (uint16_t)((int)anchor + ((delta ^ mask) - mask));
            int set = (bmp[e >> 3] >> (7 - (e & 7))) & 1;
            if (set) bits = pool[base + within++];
            float wv = __uint_as_float(((uint32_t)bits) << 16);
            long long xi = (long long)tok * ne0 + g * 32 + i;
            float xv = x_f32 ? ((const float *)x)[xi]
                             : __uint_as_float(((uint32_t)((const uint16_t *)x)[xi]) << 16);
            part += wv * xv;
        }
    }
    red[threadIdx.x] = part;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) dst[dstoff[pair] + row] = red[0];
    (void) use_rowblk_dummy;
}

static uint64_t g_slab_budget = 6ull << 30; /* env KLSB_VRAM_CACHE_MB */
static uint64_t g_slab_bytes = 0;
static bool     g_slab_init = false;

static bool upload_slab(Entry * e, int ex, cudaStream_t st) {
    Slab & s = e->slabs[(size_t) ex];
    if (s.ready) return true;
    uint64_t b0 = (uint64_t) ex * (uint64_t) e->bps;
    uint64_t b1 = b0 + (uint64_t) e->bps;
    uint64_t rec0 = e->idx_host[b0];
    uint64_t rec1 = (b1 < e->nblocks) ? e->idx_host[b1] : e->rec_bytes;
    uint64_t rec_len = rec1 - rec0;
    uint64_t nblk = (uint64_t) e->bps;
    uint64_t need = rec_len + nblk * 8;
    if (!g_slab_init) {
        const char * mb = getenv("KLSB_VRAM_CACHE_MB");
        if (mb) { long long v = atoll(mb); g_slab_budget = v > 0 ? (uint64_t) v << 20 : 0; }
        g_slab_init = true;
    }
    if (g_slab_bytes + need > g_slab_budget) return false;
    if (cudaMalloc(&s.rec, (size_t) rec_len) != cudaSuccess) return false;
    if (cudaMalloc(&s.idx, (size_t)(nblk * 8)) != cudaSuccess) { cudaFree(s.rec); s.rec = nullptr; return false; }
    cudaMemcpyAsync(s.rec, e->rec_host + rec0, (size_t) rec_len, cudaMemcpyHostToDevice, st);
    std::vector<uint64_t> ridx((size_t) nblk);
    for (uint64_t i = 0; i < nblk; i++) ridx[(size_t) i] = e->idx_host[b0 + i] - rec0;
    cudaMemcpyAsync(s.idx, ridx.data(), (size_t)(nblk * 8), cudaMemcpyHostToDevice, st);
    cudaStreamSynchronize(st);
    s.bytes = need; s.ready = true; g_slab_bytes += need;
    return true;
}

/* Exact mul_mat_id (any token count). dst[token,slot,:] per pair. */
static bool try_mul_mat_id(cudaStream_t st, const ggml_tensor * src0,
                           const ggml_tensor * src1, const ggml_tensor * ids,
                           ggml_tensor * dst) {
    if (src0->type != GGML_TYPE_Q4_0 || dst->type != GGML_TYPE_F32) return false;
    int64_t ne0 = src0->ne[0], ne1 = src0->ne[1], nexp = src0->ne[2];
    if (nexp <= 1 || ne0 % 256 || ne1 <= 0) return false;
    if (src1->type != GGML_TYPE_BF16 && src1->type != GGML_TYPE_F32) return false;
    int64_t n_tok = src1->ne[1];
    if (src1->ne[0] != ne0 || n_tok < 1) return false;
    if (ids->type != GGML_TYPE_I32) return false;
    if (ids->ne[0] * ids->ne[1] != (int64_t)(ids->ne[0]) * n_tok) return false;
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(dst) || !ggml_is_contiguous(src1)) return false;
    if (!init_from_env()) return false;
    Entry * e = find(src0->name);
    if (!e || e->nexp != nexp || e->bps == 0) { log_once("mmid_entry", src0); return false; }

    int n_slots = (int) ids->ne[0];
    int64_t pairs = n_tok * n_slots;
    if (n_slots < 1 || n_slots > 64 || pairs > 8192) return false;
    std::vector<int32_t> hid((size_t) pairs);
    if (cudaMemcpy(hid.data(), ids->data, (size_t) pairs * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    if (!ensure_device(e, st)) return false;

    /* upload every used slab first so we can point invalid pairs at a live one */
    uint8_t * any_rec = nullptr; uint64_t * any_idx = nullptr; long long any_q4 = 0;
    for (int64_t p = 0; p < pairs; p++) {
        int ex = hid[(size_t) p];
        if (ex < 0) continue;
        if (ex >= nexp) return false;
        if (!upload_slab(e, ex, st)) { log_once("slab_budget", src0); return false; }
        if (!any_rec) { any_rec = e->slabs[(size_t) ex].rec; any_idx = e->slabs[(size_t) ex].idx;
                        any_q4 = (long long) ex * (long long) src0->nb[2]; }
    }
    if (!any_rec) return false; /* all -1 */

    long long slot_stride = (long long)(dst->nb[1] / sizeof(float));
    long long tok_stride  = (long long)(dst->nb[2] / sizeof(float));
    std::vector<uint8_t *> hrec((size_t) pairs);
    std::vector<uint64_t *> hidx((size_t) pairs);
    std::vector<long long> hq4((size_t) pairs), hoff((size_t) pairs), hxb((size_t) pairs);
    std::vector<int64_t> invalid;
    for (int64_t p = 0; p < pairs; p++) {
        int ex = hid[(size_t) p];
        int64_t tok = p / n_slots, slot = p % n_slots;
        hoff[(size_t) p] = tok * tok_stride + slot * slot_stride;
        hxb[(size_t) p]  = tok * ne0;
        if (ex < 0) { hrec[(size_t) p] = any_rec; hidx[(size_t) p] = any_idx;
                      hq4[(size_t) p] = any_q4; invalid.push_back(p); continue; }
        hrec[(size_t) p] = e->slabs[(size_t) ex].rec;
        hidx[(size_t) p] = e->slabs[(size_t) ex].idx;
        hq4[(size_t) p]  = (long long) ex * (long long) src0->nb[2];
    }
    int x_f32 = (src1->type == GGML_TYPE_F32) ? 1 : 0;
    if (!launch_ref(st, (const uint8_t *) src0->data, (int) ne0, (int) ne1,
                    hrec, hidx, hq4, hoff, hxb, (const void *) src1->data, x_f32,
                    (float *) dst->data, pairs)) return false;
    for (int64_t p : invalid)
        cudaMemsetAsync((float *) dst->data + hoff[(size_t) p], 0, (size_t) ne1 * sizeof(float), st);
    return true;
}

} // namespace klsb_cuda

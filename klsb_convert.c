/* klsb_convert.c — convert a KLSB v1 sidecar to v2 (interleaved records).
 *
 * v1 layout per tensor: four separate streams (lo bytes, escape bitmap,
 * u32 pool index, u16 absolute-escape pool). The fused runtime touches all
 * four plus the Q4 stream: five fault/TLB streams over a >RAM footprint.
 *
 * v2 layout per tensor: one record stream + the (tiny, sequential) index.
 *   record[b] = bmp[32] | lo[256] | pool[2*popcount(bmp)]   (variable size)
 *   idx[b]    = byte offset of record[b] relative to rec_off
 * Record size averages 288 + ~46 pool bytes; pool length is derivable from
 * the bitmap popcount, idx gives record starts for random access.
 *
 * Entry layout is unchanged (60 + 8*ndim + name); the six u64 fields are
 * reinterpreted for v2 as: rec_off, idx_off, 0, 0, rec_bytes, crc32.
 *
 * Pure data movement: no recomputation of offsets/bounds. CRC carried over.
 *
 * Usage: klsb_convert in.klsb(v1) out.klsb(v2)
 * Build: gcc -O2 -o klsb_convert.exe klsb_convert.c   (MinGW-w64)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

static int read_exact(FILE * f, void * buf, size_t n) {
    return n == 0 || fread(buf, 1, n, f) == n;
}
static int rd_u16(FILE * f, uint16_t * v) { return read_exact(f, v, 2); }
static int rd_u32(FILE * f, uint32_t * v) { return read_exact(f, v, 4); }
static int rd_u64(FILE * f, uint64_t * v) { return read_exact(f, v, 8); }

typedef struct {
    char * name;
    uint16_t name_len;
    uint8_t ndim;
    uint64_t dims[8];
    uint64_t n;
    uint64_t lo, bmp, idx, hi, hi_bytes, crc;   /* v1 fields */
    uint64_t rec_off, idx_off, rec_bytes;       /* v2 fields */
} Entry;

static uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1) & ~(a - 1); }

#define BLKS_PER_SUPER 16384
#define OFF64(x) ((long long)(x))
#define OUT_CAP (1u << 24)

static int wr_u16(FILE * f, uint16_t v) { return fwrite(&v, 2, 1, f) == 1; }
static int wr_u32(FILE * f, uint32_t v) { return fwrite(&v, 4, 1, f) == 1; }
static int wr_u64(FILE * f, uint64_t v) { return fwrite(&v, 8, 1, f) == 1; }

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s in.klsb(v1) out.klsb(v2)\n", argv[0]); return 2; }
    const char * in_path = argv[1], * out_path = argv[2];

    FILE * fin = fopen(in_path, "rb");
    if (!fin) { fprintf(stderr, "open in failed\n"); { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; } }
    setvbuf(fin, NULL, _IOFBF, 1 << 20);

    char mg[4];
    uint32_t ver, nent;
    uint64_t data_off;
    if (!read_exact(fin, mg, 4) || !rd_u32(fin, &ver) || !rd_u32(fin, &nent) || !rd_u64(fin, &data_off)) { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; }
    if (memcmp(mg, "KLSB", 4) != 0 || ver != 1) { fprintf(stderr, "bad input header (need KLSB v1)\n"); { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; } }

    Entry * es = (Entry *) calloc(nent, sizeof(Entry));
    if (!es) { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; }
    uint64_t entries_size = 0;
    for (uint32_t i = 0; i < nent; i++) {
        Entry * e = &es[i];
        uint8_t fl;
        if (!rd_u16(fin, &e->name_len) || !read_exact(fin, &e->ndim, 1) || !read_exact(fin, &fl, 1)) { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; }
        if (e->ndim > 8) { fprintf(stderr, "ndim>8\n"); { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; } }
        if (!rd_u64(fin, &e->n)) { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; }
        for (int d = 0; d < e->ndim; d++) if (!rd_u64(fin, &e->dims[d])) { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; }
        if (!rd_u64(fin, &e->lo) || !rd_u64(fin, &e->bmp) || !rd_u64(fin, &e->idx) ||
            !rd_u64(fin, &e->hi) || !rd_u64(fin, &e->hi_bytes) || !rd_u64(fin, &e->crc)) { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; }
        e->name = (char *) malloc((size_t) e->name_len + 1);
        if (!read_exact(fin, e->name, e->name_len)) { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; }
        e->name[e->name_len] = 0;
        entries_size += 60 + 8 * (uint64_t) e->ndim + e->name_len;
    }

    FILE * fout = fopen(out_path, "wb");
    if (!fout) { fprintf(stderr, "open out failed\n"); { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; } }
    setvbuf(fout, NULL, _IOFBF, 1 << 20);

    uint64_t v2_data_off = align_up(20 + entries_size, 256);
    if (_fseeki64(fout, OFF64(v2_data_off), SEEK_SET) != 0) { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; }

    uint8_t * lo_buf = (uint8_t *) malloc((size_t) BLKS_PER_SUPER * 256);
    uint8_t * bmp_buf = (uint8_t *) malloc((size_t) BLKS_PER_SUPER * 32);
    uint32_t * idx_buf = (uint32_t *) malloc((size_t) BLKS_PER_SUPER * 4);
    uint8_t * out_buf = (uint8_t *) malloc(OUT_CAP);
    uint8_t * hi_buf = NULL; size_t hi_cap = 0;
    uint64_t * idx_all = NULL; size_t idx_all_cap = 0;
    if (!lo_buf || !bmp_buf || !idx_buf || !out_buf) { fprintf(stderr, "oom\n"); { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; } }

    uint64_t cursor = v2_data_off;
    for (uint32_t ti = 0; ti < nent; ti++) {
        Entry * e = &es[ti];
        uint64_t nb = (e->n + 255) / 256;
        cursor = align_up(cursor, 8);
        e->rec_off = cursor;
        if (_fseeki64(fout, OFF64(cursor), SEEK_SET) != 0) { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; }
        if (nb > idx_all_cap) {
            idx_all = (uint64_t *) realloc(idx_all, (size_t) nb * 8);
            idx_all_cap = (size_t) nb;
            if (!idx_all) { fprintf(stderr, "oom idx\n"); { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; } }
        }
        uint64_t rec_pos = 0;
        uint64_t blk_done = 0;
        while (blk_done < nb) {
            uint64_t bs = BLKS_PER_SUPER;
            if (blk_done + bs > nb) bs = nb - blk_done;
            uint64_t e_start = blk_done * 256;
            uint64_t e_real = bs * 256;
            if (e_start + e_real > e->n) e_real = e->n - e_start;
            if (_fseeki64(fin, OFF64(e->lo + e_start), SEEK_SET) != 0) { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; }
            if (!read_exact(fin, lo_buf, (size_t) e_real)) { fprintf(stderr, "lo read fail %s\n", e->name); { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; } }
            if (e_real < bs * 256) memset(lo_buf + e_real, 0, (size_t) (bs * 256 - e_real));
            if (_fseeki64(fin, OFF64(e->bmp + blk_done * 32), SEEK_SET) != 0) { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; }
            if (!read_exact(fin, bmp_buf, (size_t) bs * 32)) { fprintf(stderr, "bmp read fail %s\n", e->name); { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; } }
            if (_fseeki64(fin, OFF64(e->idx + blk_done * 4), SEEK_SET) != 0) { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; }
            if (!read_exact(fin, idx_buf, (size_t) bs * 4)) { fprintf(stderr, "idx read fail %s\n", e->name); { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; } }
            uint64_t hi_start = idx_buf[0];
            uint64_t hi_end;
            if (blk_done + bs < nb) {
                uint32_t nx;
                if (_fseeki64(fin, OFF64(e->idx + (blk_done + bs) * 4), SEEK_SET) != 0) { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; }
                if (!read_exact(fin, &nx, 4)) { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; }
                hi_end = nx;
            } else hi_end = e->hi_bytes;
            size_t hi_need = (size_t) (hi_end - hi_start);
            if (hi_need > hi_cap) {
                uint8_t * nbp = (uint8_t *) realloc(hi_buf, hi_need);
                if (!nbp) { fprintf(stderr, "oom hi\n"); { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; } }
                hi_buf = nbp; hi_cap = hi_need;
            }
            if (hi_need) {
                if (_fseeki64(fin, OFF64(e->hi + hi_start), SEEK_SET) != 0) { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; }
                if (!read_exact(fin, hi_buf, hi_need)) { fprintf(stderr, "hi read fail %s\n", e->name); { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; } }
            }
            size_t out_len = 0;
            for (uint64_t b = 0; b < bs; b++) {
                uint64_t pool_off = (uint64_t) idx_buf[b] - hi_start;
                uint64_t pool_len = (b + 1 < bs ? idx_buf[b + 1] : (uint32_t) hi_end) - idx_buf[b];
                size_t rec_need = 288 + (size_t) pool_len;
                if (out_len + rec_need > OUT_CAP) {
                    if (fwrite(out_buf, 1, out_len, fout) != out_len) { fprintf(stderr, "write fail\n"); { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; } }
                    out_len = 0;
                }
                idx_all[blk_done + b] = rec_pos;
                memcpy(out_buf + out_len, bmp_buf + b * 32, 32);
                memcpy(out_buf + out_len + 32, lo_buf + b * 256, 256);
                if (pool_len) memcpy(out_buf + out_len + 288, hi_buf + pool_off, (size_t) pool_len);
                out_len += rec_need;
                rec_pos += rec_need;
                /* record offsets are u64 in v2 idx (largest tensor ~27 GiB records) */
            }
            if (out_len && fwrite(out_buf, 1, out_len, fout) != out_len) { fprintf(stderr, "write fail\n"); { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; } }
            blk_done += bs;
        }
        e->rec_bytes = rec_pos;
        cursor = align_up(e->rec_off + rec_pos, 8);
        e->idx_off = cursor;
        if (_fseeki64(fout, OFF64(cursor), SEEK_SET) != 0) { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; }
        if (nb && fwrite(idx_all, 8, (size_t) nb, fout) != (size_t) nb) { fprintf(stderr, "idx write fail\n"); { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; } }
        cursor = align_up(cursor + 8 * nb, 8);
        if ((ti + 1) % 50 == 0 || ti + 1 == nent)
            fprintf(stderr, "[convert] tensor %u/%u (%s) rec=%llu B\n", ti + 1, nent, e->name,
                    (unsigned long long) rec_pos);
    }

    /* header + entries */
    if (_fseeki64(fout, 0, SEEK_SET) != 0) { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; }
    if (fwrite("KLSB", 1, 4, fout) != 4) { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; }
    if (!wr_u32(fout, 2) || !wr_u32(fout, nent) || !wr_u64(fout, v2_data_off)) { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; }
    for (uint32_t i = 0; i < nent; i++) {
        Entry * e = &es[i];
        uint8_t fl0 = 0;
        if (!wr_u16(fout, e->name_len) || fwrite(&e->ndim, 1, 1, fout) != 1 || fwrite(&fl0, 1, 1, fout) != 1) { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; }
        if (!wr_u64(fout, e->n)) { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; }
        for (int d = 0; d < e->ndim; d++) if (!wr_u64(fout, e->dims[d])) { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; }
        if (!wr_u64(fout, e->rec_off) || !wr_u64(fout, e->idx_off) || !wr_u64(fout, 0) ||
            !wr_u64(fout, 0) || !wr_u64(fout, e->rec_bytes) || !wr_u64(fout, e->crc)) { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; }
        if (fwrite(e->name, 1, e->name_len, fout) != e->name_len) { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; }
    }
    if (fflush(fout) != 0) { fprintf(stderr, "FAIL line %d\n", __LINE__); return 1; }
    long long fsz = _ftelli64(fout);
    fclose(fout);
    fclose(fin);
    fprintf(stderr, "[PASS] converted %s -> %s (%lld bytes)\n", in_path, out_path, fsz);
    return 0;
}

// Shared helpers for the exact KLSB Q4_0 kernels (see src/cuda/kernels.cu `klsb_*` and src/klsb.rs).
layout(buffer_reference, std430, buffer_reference_align = 8) buffer U64 { uint64_t v[]; };

// Exact f16 bits -> f32 (integer only, no f16 capability).
float klsb_h2f(uint h) {
    uint sign = (h & 0x8000u) << 16u;
    uint e = (h >> 10u) & 0x1fu;
    uint m = h & 0x3ffu;
    if (e == 0u) {
        if (m == 0u) return uintBitsToFloat(sign);
        uint be = 113u;
        while ((m & 0x400u) == 0u) { m <<= 1u; be -= 1u; }
        return uintBitsToFloat(sign | (be << 23u) | ((m & 0x3ffu) << 13u));
    }
    if (e == 31u) return uintBitsToFloat(sign | 0x7f800000u | (m << 13u));
    return uintBitsToFloat(sign | ((e + 112u) << 23u) | (m << 13u));
}

uint klsb_bf16_ceil_bits(float x) {
    uint u = floatBitsToUint(x);
    uint sign = u & 0x80000000u, mag = u & 0x7fffffffu;
    uint bump = (sign == 0u && (mag & 0xffffu) != 0u) ? 0x10000u : 0u;
    return (((mag & 0xffff0000u) + bump) | sign) >> 16u;
}

float klsb_round_f32_to_bf16(float s) {
    uint u = floatBitsToUint(s);
    uint b;
    if ((u & 0x7fffffffu) > 0x7f800000u) b = (u >> 16u) | 64u;
    else b = (u + (0x7fffu + ((u >> 16u) & 1u))) >> 16u;
    return uintBitsToFloat(b << 16u);
}

// Reconstructed weight for lane p of the 32-element Q4_0 group starting at slice-flat element `sflat` (v2).
float klsb_w_lane_v2(U8 q4, U8 rec, U64 idx, uint64_t sflat, uint64_t elem_base, uint64_t block_base, uint p) {
    uint64_t ge = elem_base + sflat;
    uint64_t b = (ge >> 8u) - block_base;
    uint64_t off = U64(uint64_t(idx) + b * 8u).v[0];
    U8 rp = U8(uint64_t(rec) + off);
    uint gi = uint((ge >> 5u) & 7u);
    uint d4 = uint(q4.v[0]) | (uint(q4.v[1]) << 8u);
    float d = klsb_h2f(d4);
    uint qn = (p < 16u) ? (uint(q4.v[2u + p]) & 0x0fu) : (uint(q4.v[2u + p - 16u]) >> 4u);
    precise float af = (float(qn) - 8.0 - 0.5) * d;
    uint anchor = klsb_bf16_ceil_bits(af);
    uint delta = uint(rp.v[32u + gi * 32u + p]);
    int mask = ((anchor >> 15u) != 0u) ? -1 : 0;
    uint bits = uint(int(anchor) + ((int(delta) ^ mask) - mask)) & 0xffffu;
    uint G = (uint(rp.v[gi * 4u]) << 24u) | (uint(rp.v[gi * 4u + 1u]) << 16u)
           | (uint(rp.v[gi * 4u + 2u]) << 8u) | uint(rp.v[gi * 4u + 3u]);
    if (((G >> (31u - p)) & 1u) != 0u) {
        uint base = 0u;
        for (uint by = 0u; by < gi * 4u; by++) base += uint(bitCount(uint(rp.v[by])));
        uint within = (p == 0u) ? 0u : uint(bitCount(G >> (32u - p)));
        uint poff = 288u + 2u * (base + within);
        bits = uint(rp.v[poff]) | (uint(rp.v[poff + 1u]) << 8u);
    }
    return uintBitsToFloat(bits << 16u);
}

// Fixed reference tree over 32 lane accumulators (separate add order, no FMA).
float klsb_reduce_tree(float p[32]) {
    float cv[8];
    for (uint k = 0u; k < 8u; k++) {
        float a0 = p[k], a1 = p[16u + k], a2 = p[8u + k], a3 = p[24u + k];
        cv[k] = (a0 + a1) + (a2 + a3);
    }
    float g0 = cv[0] + cv[4u], g1 = cv[1] + cv[5u];
    float g2 = cv[2] + cv[6u], g3 = cv[3] + cv[7u];
    return (g0 + g2) + (g1 + g3);
}

// ---- KLSB v4 device decode (mirrors kernels.cu) ----
const uint KLSB_F_V4 = 1u;
const uint KLSB_F_BITMAP = 2u;
const uint KLSB_F_COMPACT = 4u;
const uint KLSB_F_IDX32 = 8u;

uint klsb_shfl(uint v, uint src) {
    uint base = gl_SubgroupInvocationID & ~31u;
    return subgroupShuffle(v, base + src);
}

uint klsb_warp_sum_u(uint v) {
    for (uint o = 16u; o > 0u; o >>= 1u) v += subgroupShuffleXor(v, o);
    return v;
}

uint klsb_prefix_excl(uint pc, uint lane) {
    uint v = pc;
    for (uint o = 1u; o < 32u; o <<= 1u) {
        uint x = subgroupShuffle(v, (gl_SubgroupInvocationID & ~31u) + (lane >= o ? lane - o : lane));
        if (lane >= o) v += x;
    }
    return v - pc;
}

uint64_t klsb_idx_at(U64 idx, uint64_t b, uint flags) {
    if ((flags & KLSB_F_IDX32) != 0u) {
        U8 p = U8(uint64_t(idx) + b * 4u);
        return uint64_t(uint(p.v[0]) | (uint(p.v[1]) << 8u) | (uint(p.v[2]) << 16u) | (uint(p.v[3]) << 24u));
    }
    U8 p = U8(uint64_t(idx) + b * 8u);
    uint64_t v = 0ul;
    [[unroll]] for (uint i = 0u; i < 8u; i++) v |= uint64_t(uint(p.v[i])) << (8u * i);
    return v;
}

struct KlsbV4Block {
    uint flags;
    uint esc_byte;
    uint esc_pref;
    uint lo_off;
    uint pool_off;
    uint sign_off;
    uint hi_off;
    uint low_off;
    uint width;
    uint base_hi7;
    uint has_pool;
    uint64_t rp;
};

struct KlsbV4Cache {
    uint64_t key;
    KlsbV4Block b;
};

void klsb_v4_parse_hdr(inout KlsbV4Block b, uint64_t rp, uint off) {
    U8 p = U8(rp);
    uint h = uint(p.v[off]) | (uint(p.v[off + 1u]) << 8u) | (uint(p.v[off + 2u]) << 16u);
    uint n_esc = h & 0x1ffu;
    uint width = (h >> 9u) & 7u;
    uint base = (h >> 12u) & 0x7fu;
    b.pool_off = off;
    b.width = width;
    b.base_hi7 = base;
    b.sign_off = off + 3u;
    b.hi_off = b.sign_off + ((n_esc + 7u) >> 3u);
    b.low_off = b.hi_off + ((n_esc * width + 7u) >> 3u);
    b.has_pool = 1u;
}

void klsb_v4_prepare(out KlsbV4Block b, U8 rec, U64 idx, uint64_t idx_blk, uint64_t q4blk_addr,
                     uint flags, uint64_t entry_blk, uint64_t n_elems, uint lane) {
    uint64_t cur = klsb_idx_at(idx, idx_blk, flags);
    uint64_t next = klsb_idx_at(idx, idx_blk + 1u, flags);
    uint64_t len = next - cur;
    b.rp = uint64_t(rec) + cur;
    b.flags = flags;
    b.width = 0u; b.base_hi7 = 0u; b.has_pool = 0u;
    b.sign_off = 0u; b.hi_off = 0u; b.low_off = 0u;
    U8 rp = U8(b.rp);
    bool compact = (flags & KLSB_F_COMPACT) != 0u;
    if ((flags & KLSB_F_BITMAP) != 0u) {
        b.esc_byte = uint(rp.v[lane]);
        b.lo_off = 32u;
        uint pc = uint(bitCount(b.esc_byte));
        b.esc_pref = klsb_prefix_excl(pc, lane);
        uint total = klsb_warp_sum_u(pc);
        b.pool_off = 288u - total;
        if (compact) {
            if (total != 0u) klsb_v4_parse_hdr(b, b.rp, b.pool_off);
            else { b.has_pool = 0u; }
        } else { b.has_pool = 1u; }
    } else {
        uint real_groups = 8u;
        if (n_elems != 0ul) {
            uint64_t bs = entry_blk * 256ul;
            if (bs >= n_elems) real_groups = 0u;
            else {
                uint64_t rem = n_elems - bs;
                uint real = uint(rem < 256ul ? rem : 256ul);
                real_groups = real >> 5u;
            }
        }
        uint byte = 0u;
        uint group = lane >> 2u, q = lane & 3u;
        if (group < real_groups) {
            U8 qb = U8(q4blk_addr + uint64_t(group) * 18u);
            bool hi = q >= 2u;
            uint base = (q & 1u) * 8u;
            [[unroll]] for (uint j = 0u; j < 8u; j++) {
                uint v = uint(qb.v[2u + base + j]);
                uint nib = hi ? (v >> 4u) : (v & 0xfu);
                if (nib == 8u) byte |= 1u << (7u - j);
            }
        }
        uint q0_byte = byte;
        uint q0_count = klsb_warp_sum_u(uint(bitCount(q0_byte)));
        uint n_exc = 0u;
        if (compact) {
            uint po = 256u - q0_count;
            b.pool_off = po;
            if (q0_count == 0u && len == 256ul) {
                n_exc = 0u; b.has_pool = 0u; b.width = 0u; b.base_hi7 = 0u;
            } else {
                klsb_v4_parse_hdr(b, b.rp, po);
                uint n_esc = uint(rp.v[po]) | (uint(rp.v[po + 1u]) << 8u) | (uint(rp.v[po + 2u]) << 16u);
                n_esc &= 0x1ffu;
                n_exc = n_esc - q0_count;
            }
        } else {
            n_exc = uint((len - 256ul - uint64_t(q0_count)) >> 1u);
            b.pool_off = 256u - q0_count;
            b.has_pool = 1u;
        }
        b.lo_off = n_exc;
        uint esc_byte = q0_byte;
        for (uint i = 0u; i < n_exc; i++) {
            uint pos = uint(rp.v[i]);
            if ((pos >> 3u) == lane) esc_byte |= 1u << (7u - (pos & 7u));
        }
        b.esc_byte = esc_byte;
        uint pc = uint(bitCount(esc_byte));
        b.esc_pref = klsb_prefix_excl(pc, lane);
    }
}

uint klsb_v4_pool_word(KlsbV4Block b, uint rank) {
    U8 rp = U8(b.rp);
    if ((b.flags & KLSB_F_COMPACT) == 0u) {
        uint off = b.pool_off + 2u * rank;
        return uint(rp.v[off]) | (uint(rp.v[off + 1u]) << 8u);
    }
    uint s = (uint(rp.v[b.sign_off + (rank >> 3u)]) >> (rank & 7u)) & 1u;
    uint delta = 0u;
    if (b.width != 0u) {
        uint bit = rank * b.width;
        uint bo = b.hi_off + (bit >> 3u);
        uint sh = bit & 7u;
        uint v = uint(rp.v[bo]);
        if (sh + b.width > 8u) v |= uint(rp.v[bo + 1u]) << 8u;
        delta = (v >> sh) & ((1u << b.width) - 1u);
    }
    uint low = uint(rp.v[b.low_off + rank]);
    uint hi = b.base_hi7 + delta;
    return (s << 15u) | ((hi & 0x7fu) << 8u) | low;
}

float klsb_v4_group_lane(KlsbV4Block b, U8 qb, uint gi, uint p, uint lane) {
    uint d4 = uint(qb.v[0]) | (uint(qb.v[1]) << 8u);
    float d = klsb_h2f(d4);
    uint qn = (p < 16u) ? (uint(qb.v[2u + p]) & 0x0fu) : (uint(qb.v[2u + p - 16u]) >> 4u);
    precise float af = (float(qn) - 8.0 - 0.5) * d;
    uint anchor = klsb_bf16_ceil_bits(af);
    uint local = gi * 32u + p;
    uint bi = local >> 3u;
    uint eb = klsb_shfl(b.esc_byte, bi);
    uint pref = klsb_shfl(b.esc_pref, bi);
    uint bitpos = 7u - (local & 7u);
    uint rank_before = pref + uint(bitCount(eb >> (bitpos + 1u)));
    uint bits;
    if (((eb >> bitpos) & 1u) != 0u) {
        bits = klsb_v4_pool_word(b, rank_before);
    } else {
        U8 rp = U8(b.rp);
        uint delta = uint(rp.v[b.lo_off + local - rank_before]);
        int mask = ((anchor >> 15u) != 0u) ? -1 : 0;
        bits = uint(int(anchor) + ((int(delta) ^ mask) - mask)) & 0xffffu;
    }
    return uintBitsToFloat(bits << 16u);
}

// v2/v4 weight lookup for lane p of the group starting at slice-flat `sflat`.
float klsb_w_lane_ext(inout KlsbV4Cache c, U8 qb, U8 rec, U64 idx, uint64_t sflat, uint64_t elem_base,
                      uint64_t block_base, U8 q4b, uint flags, uint64_t n_elems, uint lane) {
    if ((flags & KLSB_F_V4) == 0u) return klsb_w_lane_v2(qb, rec, idx, sflat, elem_base, block_base, lane);
    uint64_t ge = elem_base + sflat;
    uint64_t blk = (ge >> 8u) - block_base;
    if (c.key != blk) {
        uint64_t q4blk = uint64_t(q4b) + blk * 144ul;
        klsb_v4_prepare(c.b, rec, idx, blk, q4blk, flags, ge >> 8u, n_elems, lane);
        c.key = blk;
    }
    uint gi = uint((ge >> 5u) & 7u);
    return klsb_v4_group_lane(c.b, qb, gi, lane, lane);
}

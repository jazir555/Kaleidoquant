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

// Reconstructed weight for lane p of the 32-element Q4_0 group starting at slice-flat element `sflat`.
float klsb_w_lane(U8 q4, U8 rec, U64 idx, uint64_t sflat, uint64_t elem_base, uint64_t block_base, uint p) {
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

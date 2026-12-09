#!/usr/bin/env python3
"""
Kaleidoscope GGUF (KAL7 / KAL6)
Lossless progressive expansion leveraging q12h:
  - Direct lossless BF16 <-> Q11B / Q12H
  - Progressive Q4_0 -> Q8_0 -> Q11B/Q12H -> bit-exact BF16 (KAL7)
  - Progressive Q8_0 -> Q11B/Q12H -> bit-exact BF16 (KAL7)
  - Legacy KAL6 (Q4_0 -> F32 -> KAL3) restore compatibility

Usage:
  python kaleidoscope_quant.py --self-test
  python kaleidoscope_quant.py pack-q12 model-bf16.gguf -o model-q12.gguf
  python kaleidoscope_quant.py quantize model-bf16.gguf -o model-q4_0.gguf -k model.kal7
  python kaleidoscope_quant.py quantize model-bf16.gguf --existing-q4 existing-q4_0.gguf -k model.kal7
  python kaleidoscope_quant.py restore model-q4_0.gguf model.kal7 -o restored.gguf --tier 4
  python kaleidoscope_quant.py quantize-q8 model-bf16.gguf -o model-q8_0.gguf -k model.kal7
  python kaleidoscope_quant.py restore-q8 model-q8_0.gguf model.kal7 -o restored.gguf --tier 4
"""

import argparse
import hashlib
import io
import math
import struct
import sys
import zlib
import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
KAL_SIDECAR_MAGIC = b"KAL6"
KAL_HEADER_MAGIC = b"KAL3"
KAL4_HEADER_MAGIC = b"KAL4"
KQ48_HEADER_MAGIC = b"KQ48"
KAL7_SIDECAR_MAGIC = b"KAL7"
KAL7_BASE_Q4_0 = 1
KAL7_BASE_Q8_0 = 2
Q12_PREF_AUTO = 0
Q12_PREF_Q12H = 1
Q12_PREF_Q11B = 2
U64_LIMIT = 1 << 64
MAX_META_PATCH_BYTES = 64 * 1024 * 1024  # 64 MB cap against decompression bombs

class CodecError(Exception):
    pass

# Complete GGML type table: type_id -> (block_elements, block_bytes)
GGML_TYPES = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    24: (1, 1),     # I8
    25: (1, 2),     # I16
    26: (1, 4),     # I32
    27: (1, 8),     # I64
    28: (1, 8),     # F64
    30: (1, 2),     # BF16
    43: (256, 412), # Q12H (lossless 12.875 bpw)
    44: (256, 372), # Q11B (lossless 11.625 bpw)
    45: (32, 52),   # Q12KV (13.000 bpw)
}

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30
GGML_TYPE_Q12H = 43
GGML_TYPE_Q11B = 44
GGML_TYPE_Q12KV = 45

LLAMA_FTYPE_Q4_0 = 2
LLAMA_FTYPE_Q8_0 = 7
LLAMA_FTYPE_BF16 = 32
LLAMA_FTYPE_Q12H = 42
LLAMA_FTYPE_Q11B = 43

MVT_UINT32 = 4
MVT_INT32 = 5
MVT_FLOAT32 = 6
MVT_BOOL = 7
MVT_STRING = 8
MVT_ARRAY = 9

_SCALAR_FMTS = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h",
    4: "<I", 5: "<i", 6: "<f", 7: "<?",
    10: "<Q", 11: "<q", 12: "<d",
}

# ==============================================================================
# GGUF v3 Binary Parser & Writer
# ==============================================================================
def _read_exact(f, n):
    b = f.read(n)
    if len(b) != n:
        raise CodecError(f"Unexpected EOF: wanted {n} bytes, got {len(b)}")
    return b

def _read_str(f):
    (n,) = struct.unpack("<Q", _read_exact(f, 8))
    if n > (1 << 28):
        raise CodecError(f"String length DoS guard: {n}")
    try:
        return _read_exact(f, n).decode("utf-8")
    except UnicodeDecodeError as e:
        raise CodecError(f"Invalid UTF-8 string in stream: {e}") from e

def _write_str(f, s):
    b = s.encode("utf-8")
    f.write(struct.pack("<Q", len(b)))
    f.write(b)

def _read_mv(f, t, depth=0):
    if depth > 4:
        raise CodecError("Nested metadata array too deep")
    if t in _SCALAR_FMTS:
        fmt = _SCALAR_FMTS[t]
        return struct.unpack(fmt, _read_exact(f, struct.calcsize(fmt)))[0]
    if t == MVT_STRING:
        return _read_str(f)
    if t == MVT_ARRAY:
        et, ln = struct.unpack("<IQ", _read_exact(f, 12))
        if ln > 10_000_000:
            raise CodecError(f"Array length DoS guard: {ln}")
        return (et, [_read_mv(f, et, depth + 1) for _ in range(ln)])
    raise CodecError(f"Unsupported metadata type {t}")

def _write_mv(f, t, v):
    if t in _SCALAR_FMTS:
        f.write(struct.pack(_SCALAR_FMTS[t], v))
    elif t == MVT_STRING:
        _write_str(f, v)
    elif t == MVT_ARRAY:
        et, items = v
        f.write(struct.pack("<IQ", et, len(items)))
        for it in items:
            _write_mv(f, et, it)
    else:
        raise CodecError(f"Unsupported metadata type {t}")

def ggml_nbytes(t, dims):
    if t not in GGML_TYPES:
        raise CodecError(f"Unknown ggml_type {t}")
    if len(dims) == 0:
        raise CodecError("0-dim tensor invalid in GGUF")
    for d in dims:
        if d <= 0:
            raise CodecError(f"Non-positive tensor dimension {d}")
    bs, tb = GGML_TYPES[t]
    n = math.prod(dims)  # arbitrary-precision int: immune to uint64/int64 wraparound
    if n % bs != 0:
        raise CodecError(f"Tensor numel {n} not divisible by block size {bs} for type {t}")
    return (n // bs) * tb

def read_gguf(src):
    if isinstance(src, (bytes, bytearray)):
        total_len = len(src)
        f = io.BytesIO(src)
    else:
        f = src
        f.seek(0, 2)
        total_len = f.tell()
        f.seek(0)

    if _read_exact(f, 4) != GGUF_MAGIC:
        raise CodecError("Bad GGUF magic")
    ver, tc, kc = struct.unpack("<IQQ", _read_exact(f, 20))
    if ver != GGUF_VERSION:
        raise CodecError(f"Unsupported GGUF version {ver}")
    if tc > 1_000_000 or kc > 1_000_000:
        raise CodecError("Header count DoS guard")

    meta, align, seen_keys = [], 32, set()
    for _ in range(kc):
        k = _read_str(f)
        if k in seen_keys:
            raise CodecError(f"Duplicate metadata key: {k}")
        seen_keys.add(k)
        (t,) = struct.unpack("<I", _read_exact(f, 4))
        v = _read_mv(f, t)
        meta.append((k, t, v))
        if k == "general.alignment":
            align = int(v)
            if align <= 0 or (align & (align - 1)) != 0:
                raise CodecError(f"Invalid alignment {align}")

    infos, seen_names = [], set()
    for _ in range(tc):
        nm = _read_str(f)
        if nm in seen_names:
            raise CodecError(f"Duplicate tensor name: {nm}")
        seen_names.add(nm)
        (nd,) = struct.unpack("<I", _read_exact(f, 4))
        if not (1 <= nd <= 8):
            raise CodecError(f"Invalid n_dims={nd}")
        dims = list(struct.unpack(f"<{nd}Q", _read_exact(f, 8 * nd)))
        tp, off = struct.unpack("<IQ", _read_exact(f, 12))
        nbytes = ggml_nbytes(tp, dims)
        if nbytes > total_len:
            raise CodecError(f"Tensor {nm} nbytes={nbytes} exceeds file size={total_len}")
        infos.append({"name": nm, "dims": dims, "type": tp, "offset": off, "nbytes": nbytes})

    ds = ((f.tell() + align - 1) // align) * align
    tensors = []
    for inf in infos:
        pos = ds + inf["offset"]
        if pos + inf["nbytes"] > total_len:
            raise CodecError(f"Tensor {inf['name']} exceeds file size")
        f.seek(pos)
        tensors.append({
            "name": inf["name"],
            "dims": inf["dims"],
            "type": inf["type"],
            "data": _read_exact(f, inf["nbytes"]),
        })
    return {"alignment": align, "metadata": meta, "tensors": tensors}

def write_gguf(meta, tensors, align=32):
    out = io.BytesIO()
    out.write(GGUF_MAGIC)
    out.write(struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(meta)))
    for k, t, v in meta:
        _write_str(out, k)
        out.write(struct.pack("<I", t))
        _write_mv(out, t, v)
    off = 0
    for t in tensors:
        _write_str(out, t["name"])
        d = t["dims"]
        out.write(struct.pack("<I", len(d)))
        out.write(struct.pack(f"<{len(d)}Q", *d))
        out.write(struct.pack("<IQ", t["type"], off))
        off += ((len(t["data"]) + align - 1) // align) * align
    out.write(b"\x00" * (((out.tell() + align - 1) // align) * align - out.tell()))
    for t in tensors:
        out.write(t["data"])
        out.write(b"\x00" * (((len(t["data"]) + align - 1) // align) * align - len(t["data"])))
    return out.getvalue()

# ==============================================================================
# Exact Bitwise BF16 / Directed-Rounding Helpers & Bitstream I/O
# ==============================================================================
def f32_to_bf16_u16_safe(arr):
    u32 = np.asarray(arr, dtype=np.float32).view(np.uint32)
    return np.where(
        (u32 & 0x7FFFFFFF) > 0x7F800000,
        ((u32 >> 16) | 0x0040).astype(np.uint16),
        ((u32 + (((u32 >> 16) & 1) + 0x7FFF)) >> 16).astype(np.uint16),
    )

def bf16_u16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)

def f64_to_bf16_floor(arr):
    arr = np.asarray(arr, dtype=np.float64)
    u64 = arr.view(np.uint64)
    sign = (u64 >> np.uint64(63)) & np.uint64(1)
    exp64 = ((u64 >> np.uint64(52)) & np.uint64(0x7FF)).astype(np.int32)
    mant64 = u64 & np.uint64((1 << 52) - 1)
    is_nan = (exp64 == 2047) & (mant64 != 0)
    is_inf = (exp64 == 2047) & (mant64 == 0)
    is_zero = (exp64 == 0) & (mant64 == 0)
    exp_bf = exp64 - 896

    t = np.zeros(arr.shape, dtype=np.uint16)
    inex = np.zeros(arr.shape, dtype=bool)

    mn = (exp_bf >= 1) & (exp_bf <= 254)
    t[mn] = (
        (sign[mn].astype(np.uint16) << 15)
        | (exp_bf[mn].astype(np.uint16) << 7)
        | (mant64[mn] >> np.uint64(45)).astype(np.uint16)
    )
    inex[mn] = (mant64[mn] & np.uint64((1 << 45) - 1)) != 0

    mo = (exp_bf >= 255) & (~is_nan) & (~is_inf)
    t[mo], inex[mo] = (sign[mo].astype(np.uint16) << 15) | 0x7F7F, True

    ms = (exp_bf <= 0) & (~is_zero)
    sh = 46 - exp_bf[ms]
    shu = np.clip(sh, 0, 63).astype(np.uint64)
    imp = np.where(exp64[ms] > 0, np.uint64(1 << 52), np.uint64(0))
    fm = imp | mant64[ms]
    t[ms] = (sign[ms].astype(np.uint16) << 15) | np.where(sh < 64, fm >> shu, np.uint64(0)).astype(np.uint16)
    lost_mask = np.where(sh < 64, (np.uint64(1) << shu) - np.uint64(1), np.uint64(0xFFFFFFFFFFFFFFFF))
    inex[ms] = (sh >= 64) | ((fm & lost_mask) != 0)

    t[is_zero] = sign[is_zero].astype(np.uint16) << 15
    res = np.where((sign == 1) & inex, t + np.uint16(1), t)
    return np.where(
        is_nan | (is_inf & (sign == 1)),
        np.uint16(0xFF80),
        np.where(is_inf & (sign == 0), np.uint16(0x7F80), res),
    )

def f64_to_bf16_ceil(arr):
    return f64_to_bf16_floor(-np.asarray(arr, dtype=np.float64)) ^ np.uint16(0x8000)

def bf16_to_lex(u16):
    u = u16.astype(np.int32)
    return np.where((u & 0x8000) != 0, -1 - (u & 0x7FFF), u & 0x7FFF)

def lex_to_bf16(lex):
    neg = lex < 0
    return np.where(neg, 0x8000 | (-1 - lex), lex).astype(np.uint16)

class BitWriter:
    def __init__(self):
        self.buf, self.acc, self.nbits = bytearray(), 0, 0
    def write(self, v, b):
        if b == 0:
            return
        self.acc |= (int(v) & ((1 << b) - 1)) << self.nbits
        self.nbits += b
        while self.nbits >= 8:
            self.buf.append(self.acc & 0xFF)
            self.acc >>= 8
            self.nbits -= 8
    def finish(self):
        if self.nbits > 0:
            self.buf.append(self.acc & 0xFF)
        return bytes(self.buf)

class BitReader:
    def __init__(self, d):
        self.data, self.pos, self.acc, self.nbits, self.nbytes = d, 0, 0, 0, len(d)
    def read(self, b):
        if b == 0:
            return 0
        while self.nbits < b:
            if self.pos >= self.nbytes:
                raise CodecError("Unexpected EOF in bitstream")
            self.acc |= self.data[self.pos] << self.nbits
            self.pos += 1
            self.nbits += 8
        v = self.acc & ((1 << b) - 1)
        self.acc >>= b
        self.nbits -= b
        return v
    def verify_exhausted(self):
        if self.pos != self.nbytes or self.acc != 0:
            raise CodecError("Trailing garbage or non-zero padding bits")

def write_dz(bw, E, M, R):
    if E == 0 and M == 0:
        bw.write(0b01111, 5)
        return
    d = R - E
    if 0 <= d <= 2:
        bw.write(d, 2)
    elif 3 <= d <= 6:
        bw.write(0b011 | ((d - 3) << 3), 5)
    elif 7 <= d <= 14:
        bw.write(0b0111 | ((d - 7) << 4), 7)
    else:
        bw.write(0b11111 | (E << 5), 13)
    bw.write(M, 7)

def read_dz(br, R):
    p = br.read(2)
    if p <= 2:
        return R - p, br.read(7)
    if br.read(1) == 0:
        return R - (3 + br.read(2)), br.read(7)
    if br.read(1) == 0:
        return R - (7 + br.read(3)), br.read(7)
    if br.read(1) == 0:
        return 0, 0
    return br.read(8), br.read(7)

def _sanitize_bounds64(lo64, hi64):
    lo = np.where(np.isnan(lo64), -np.inf, np.asarray(lo64, dtype=np.float64))
    hi = np.where(np.isnan(hi64), np.inf, np.asarray(hi64, dtype=np.float64))
    return np.minimum(lo, hi), np.maximum(lo, hi)

# ==============================================================================
# KAL3 Lossless Residual Stream (uint64-safe lanes + 64-bit N + CRC32)
# ==============================================================================
def encode_kal3(u16, lo64, hi64, B=32):
    N = len(u16)
    lo_s, hi_s = _sanitize_bounds64(lo64, hi64)
    lw_a = bf16_to_lex(u16)
    ll_a = bf16_to_lex(f64_to_bf16_ceil(lo_s))
    lh_a = bf16_to_lex(f64_to_bf16_floor(hi_s))
    S = ((u16 >> 15) & 1).astype(np.int32)
    E = ((u16 >> 7) & 0xFF).astype(np.int32)
    M = (u16 & 0x7F).astype(np.int32)
    ab = np.where(np.isfinite(np.maximum(np.abs(lo_s), np.abs(hi_s))), np.maximum(np.abs(lo_s), np.abs(hi_s)), 0.0)
    Edz = ((f64_to_bf16_floor(ab) >> 7) & 0xFF).astype(np.int32)

    bw = BitWriter()
    for s in range(0, N, B):
        e = min(s + B, N)
        bm = float(np.max(ab[s:e]))
        Er = int((f64_to_bf16_floor(np.array([bm]))[0] >> 7) & 0xFF)
        if bm == 0.0 and np.all(u16[s:e] == 0):
            bw.write(1, 1)
            continue
        bw.write(0, 1)
        dz = (ll_a[s:e] <= 0) & (lh_a[s:e] >= 0)
        esc_a = (~dz) & ((lh_a[s:e] < ll_a[s:e]) | (lw_a[s:e] < ll_a[s:e]) | (lw_a[s:e] > lh_a[s:e]))
        he = bool(np.any(esc_a))
        bw.write(1 if he else 0, 1)

        lanes, acc, prod = [], 0, 1
        for idx, i in enumerate(range(s, e)):
            li, hi, lw = int(ll_a[i]), int(lh_a[i]), int(lw_a[i])
            if dz[idx]:
                bw.write(int(S[i]), 1)
                write_dz(bw, int(E[i]), int(M[i]), int(Edz[i]))
            else:
                ec = bool(esc_a[idx])
                if he:
                    bw.write(1 if ec else 0, 1)
                if not ec:
                    K = hi - li + 1
                    if prod > (U64_LIMIT // K):
                        if prod > 1:
                            lanes.append((acc, (prod - 1).bit_length()))
                        acc, prod = 0, 1
                    acc = acc * K + (lw - li)
                    prod *= K
                else:
                    bw.write(int(S[i]), 1)
                    write_dz(bw, int(E[i]), int(M[i]), Er)
        if prod > 1:
            lanes.append((acc, (prod - 1).bit_length()))
        for a, b in lanes:
            bw.write(a, b)

    return struct.pack("<4sQHI", KAL_HEADER_MAGIC, N, B, zlib.crc32(u16.tobytes()) & 0xFFFFFFFF) + bw.finish()

def decode_kal3(blob, lo64, hi64):
    if len(blob) < 18:
        raise CodecError("KAL3 header too short")
    mg, N, B, crc = struct.unpack("<4sQHI", blob[:18])
    if mg != KAL_HEADER_MAGIC or not (1 <= B <= 4096) or N != len(lo64) or N != len(hi64):
        raise CodecError("Bad KAL3 header or length mismatch")
    lo_s, hi_s = _sanitize_bounds64(lo64, hi64)
    ll_a = bf16_to_lex(f64_to_bf16_ceil(lo_s))
    lh_a = bf16_to_lex(f64_to_bf16_floor(hi_s))
    ab = np.where(np.isfinite(np.maximum(np.abs(lo_s), np.abs(hi_s))), np.maximum(np.abs(lo_s), np.abs(hi_s)), 0.0)
    Edz = ((f64_to_bf16_floor(ab) >> 7) & 0xFF).astype(np.int32)

    br = BitReader(blob[18:])
    out = np.empty(N, dtype=np.uint16)
    for s in range(0, N, B):
        e = min(s + B, N)
        bm = float(np.max(ab[s:e]))
        Er = int((f64_to_bf16_floor(np.array([bm]))[0] >> 7) & 0xFF)
        if br.read(1) == 1:
            out[s:e] = 0
            continue
        he = (br.read(1) == 1)
        dz = (ll_a[s:e] <= 0) & (lh_a[s:e] >= 0)
        lanes, ci, cK, prod = [], [], [], 1
        for idx, i in enumerate(range(s, e)):
            li, hi = int(ll_a[i]), int(lh_a[i])
            if dz[idx]:
                S = br.read(1)
                E, M = read_dz(br, int(Edz[i]))
                out[i] = (S << 15) | (E << 7) | M
            else:
                ec = (br.read(1) == 1) if he else False
                if not ec:
                    K = hi - li + 1
                    if prod > (U64_LIMIT // K):
                        if prod > 1:
                            lanes.append((ci, cK, (prod - 1).bit_length()))
                        else:
                            for ii in ci:
                                out[ii] = lex_to_bf16(np.int32(int(ll_a[ii])))
                        ci, cK, prod = [], [], 1
                    ci.append(i)
                    cK.append(K)
                    prod *= K
                else:
                    S = br.read(1)
                    E, M = read_dz(br, Er)
                    out[i] = (S << 15) | (E << 7) | M
        if ci:
            if prod > 1:
                lanes.append((ci, cK, (prod - 1).bit_length()))
            else:
                for ii in ci:
                    out[ii] = lex_to_bf16(np.int32(int(ll_a[ii])))
        for idxs, Ks, lb in lanes:
            acc = br.read(lb)
            for i, K in zip(reversed(idxs), reversed(Ks)):
                acc, off = divmod(acc, K)
                out[i] = lex_to_bf16(np.int32(int(ll_a[i]) + off))

    br.verify_exhausted()
    if (zlib.crc32(out.tobytes()) & 0xFFFFFFFF) != crc:
        raise CodecError("KAL3 CRC mismatch")
    return out

# ==============================================================================
# Native GGML Q4_0 & Progressive Q8/Q12 Nibble Packing
# ==============================================================================
def pack_nib(v):
    v = np.asarray(v, dtype=np.uint8).reshape(-1)
    if len(v) % 2:
        v = np.append(v, np.uint8(0))
    return (v[0::2] | (v[1::2] << 4)).tobytes()

def unpack_nib(b, N):
    raw = np.frombuffer(b, dtype=np.uint8)
    expected = (N + 1) // 2
    if len(raw) != expected:
        raise CodecError(f"Expected {expected} nibble bytes, got {len(raw)}")
    o = np.empty(expected * 2, dtype=np.int32)
    o[0::2], o[1::2] = raw & 0xF, (raw >> 4) & 0xF
    return o[:N]

_Q4_0_DTYPE = np.dtype([("d", "<f2"), ("qs", "u1", (16,))])
_Q8_0_DTYPE = np.dtype([("d", "<f2"), ("qs", "i1", (32,))])
_Q12H_DTYPE = np.dtype([
    ("lut", "u1", (16,)),
    ("epos", "u1", (4,)),
    ("eval", "<u2", (4,)),
    ("nib", "u1", (128,)),
    ("sm", "u1", (256,)),
])
_Q11B_DTYPE = np.dtype([
    ("pool_off", "<i4"),
    ("e_top", "u1"),
    ("prefix_esc", "u1", (7,)),
    ("esc_pool", "u1", (8,)),
    ("bp", "<u4", (24,)),
    ("sm", "u1", (256,)),
])

def _quantize_linear_blocks(w64, qmin, qmax, scale_div, label):
    w64 = np.asarray(w64, dtype=np.float64).reshape(-1)
    if len(w64) % 32 != 0:
        raise CodecError(f"{label} tensor numel {len(w64)} not divisible by 32")
    wb = w64.reshape(-1, 32)
    fin_mask = np.isfinite(wb)
    amax = np.max(np.where(fin_mask, np.abs(wb), 0.0), axis=1)
    d_f16 = np.minimum(amax / scale_div, 65504.0).astype(np.float16)
    d64 = d_f16.astype(np.float64)[:, None]
    valid = np.isfinite(d64) & (d64 != 0.0)
    safe_d = np.where(valid, d64, 1.0)
    w_clamped = np.nan_to_num(wb, nan=0.0, posinf=qmax * safe_d, neginf=qmin * safe_d)
    q = np.where(valid, np.clip(np.round(w_clamped / safe_d), qmin, qmax), 0).astype(np.int32)
    return d_f16, q

def encode_ggml_q4_0_blocks(w64):
    d_f16, q = _quantize_linear_blocks(w64, -8, 7, 7.0, "Q4_0")
    u = (q + 8).astype(np.uint8)
    out = np.empty(len(d_f16), dtype=_Q4_0_DTYPE)
    out["d"] = d_f16
    out["qs"] = (u[:, :16] & 0xF) | ((u[:, 16:] & 0xF) << 4)
    return out.tobytes()

def decode_ggml_q4_0_blocks(raw, N):
    if N % 32 != 0:
        raise CodecError(f"Q4_0 tensor numel {N} not divisible by 32")
    nb = N // 32
    if len(raw) != nb * 18:
        raise CodecError("Truncated/corrupt Q4_0 tensor bytes")
    arr = np.frombuffer(raw, dtype=_Q4_0_DTYPE)
    d = arr["d"].astype(np.float64)
    qs = arr["qs"]
    q = np.empty((nb, 32), dtype=np.int32)
    q[:, :16], q[:, 16:] = (qs & 0x0F).astype(np.int32) - 8, (qs >> 4).astype(np.int32) - 8
    return d, q

def _compute_safe_q12_bounds(d_rep, q4_signed, w64=None, t2=None, t3=None):
    good_d = np.isfinite(d_rep) & (d_rep != 0.0)
    safe_d = np.where(good_d, d_rep, 0.0)
    abs_d = np.abs(safe_d)
    lo4 = q4_signed.reshape(-1) * safe_d - 0.5 * abs_d
    s8 = np.where(good_d, abs_d / 16.0, 1.0)
    s12 = np.where(good_d, abs_d / 256.0, 1.0)
    if w64 is not None:
        w_safe = np.nan_to_num(w64, nan=0.0, posinf=0.0, neginf=0.0)
        r1 = np.where(good_d, np.clip(np.floor((w_safe - lo4) / s8), 0, 15), 8).astype(np.int32)
        lo8 = lo4 + r1 * np.where(good_d, abs_d / 16.0, 0.0)
        r2 = np.where(good_d, np.clip(np.floor((w_safe - lo8) / s12), 0, 15), 8).astype(np.int32)
        lo12 = lo8 + r2 * np.where(good_d, abs_d / 256.0, 0.0)
        return r1, r2, lo12, lo12 + np.where(good_d, abs_d / 256.0, 0.0)
    else:
        N = len(d_rep)
        r1, r2 = unpack_nib(t2, N), unpack_nib(t3, N)
        lo12 = lo4 + r1 * np.where(good_d, abs_d / 16.0, 0.0) + r2 * np.where(good_d, abs_d / 256.0, 0.0)
        return r1, r2, lo12, lo12 + np.where(good_d, abs_d / 256.0, 0.0)

# ==============================================================================
# Native GGML Q8_0, Q12H (43), and Q11B (44) Codecs (Bit-Exact q12h Alignment)
# ==============================================================================
def encode_ggml_q8_0_blocks(w64):
    d_f16, q = _quantize_linear_blocks(w64, -127, 127, 127.0, "Q8_0")
    out = np.empty(len(d_f16), dtype=_Q8_0_DTYPE)
    out["d"] = d_f16
    out["qs"] = q.astype(np.int8)
    return out.tobytes()

def decode_ggml_q8_0_blocks(raw, N):
    if N % 32 != 0:
        raise CodecError(f"Q8_0 tensor numel {N} not divisible by 32")
    nb = N // 32
    if len(raw) != nb * 34:
        raise CodecError(f"Truncated/corrupt Q8_0 tensor bytes: got {len(raw)}, expected {nb * 34}")
    arr = np.frombuffer(raw, dtype=_Q8_0_DTYPE)
    d = arr["d"].astype(np.float64)
    q = arr["qs"].astype(np.int32)
    return d, q

def _best_shift7_etop_batch(exp8_blocks):
    """Find best e_top in [6..254] maximizing Shift-7 hits [e_top-6 .. e_top] per row (ties -> largest e_top)."""
    nb = exp8_blocks.shape[0]
    cnt = np.zeros((nb, 256), dtype=np.int32)
    np.add.at(cnt, (np.arange(nb)[:, None], exp8_blocks), 1)
    cs = np.zeros((nb, 256), dtype=np.int32)
    cs[:, 1:] = np.cumsum(cnt[:, :255], axis=1)
    win = cs[:, 7:256] - cs[:, 0:249]  # indices 0..248 map to e_top = 6..254
    return (254 - np.argmax(win[:, ::-1], axis=1)).astype(np.int32)

def encode_ggml_q12h(u16):
    """Encode uint16 BF16 array into GGML_TYPE_Q12H (v2 shift-offset + v1 LUT/4-exc). Returns bytes or None."""
    u16 = np.ascontiguousarray(u16, dtype=np.uint16).reshape(-1)
    N = len(u16)
    if N % 256 != 0:
        return None
    nb = N // 256
    u_blk = u16.reshape(nb, 256)
    exp8 = ((u_blk >> 7) & 0xFF).astype(np.int32)
    if np.any(exp8 == 0xFF):
        return None

    out = np.empty(nb, dtype=_Q12H_DTYPE)
    out["sm"] = ((((u_blk >> 15) & 1) << 7) | (u_blk & 0x7F)).astype(np.uint8)
    out["epos"] = 0xFF
    out["eval"] = 0

    emin = exp8.min(axis=1)
    emax = exp8.max(axis=1)
    shift_mask = (emax - emin <= 15) & (emin >= 8) & (emax <= 254)

    if np.any(shift_mask):
        out["lut"][shift_mask] = 0
        out["lut"][shift_mask, 0] = 0xFF
        out["lut"][shift_mask, 1] = emin[shift_mask].astype(np.uint8)
        off = (exp8[shift_mask] - emin[shift_mask, None]).astype(np.uint8)
        out["nib"][shift_mask] = off[:, 0::2] | (off[:, 1::2] << 4)

    for b in np.flatnonzero(~shift_mask):
        e_b = exp8[b]
        u_b = u_blk[b]
        cnt = np.bincount(e_b, minlength=256)
        present = np.flatnonzero(cnt > 0)
        order = sorted(present.tolist(), key=lambda e: (-int(cnt[e]), e))
        top16 = order[:16]
        if len(order) > 16 and e_b[255] not in top16:
            # Keep index 255 out of epos[4] (0xFF sentinel compatibility with ggml CPU/Vulkan patches).
            if cnt[top16[15]] == 1:
                top16[15] = int(e_b[255])
            else:
                return None
        lut = np.empty(16, dtype=np.uint8)
        inv = np.full(256, 255, dtype=np.int32)
        for s in range(16):
            val = top16[s] if s < len(top16) else top16[0]
            lut[s] = val
            if s < len(top16):
                inv[val] = s
        if lut[0] == 0xFF:
            return None
        ix = inv[e_b]
        exc_pos = np.flatnonzero(ix == 255)
        if len(exc_pos) > 4 or 255 in exc_pos:
            return None
        for s, p in enumerate(exc_pos):
            out["epos"][b, s] = int(p)
            out["eval"][b, s] = int(u_b[p])
        ix_safe = np.where(ix == 255, 0, ix).astype(np.uint8)
        out["lut"][b] = lut
        out["nib"][b] = ix_safe[0::2] | (ix_safe[1::2] << 4)

    raw = out.tobytes()
    if not np.array_equal(decode_ggml_q12h(raw, N), u16):
        return None
    return raw

def decode_ggml_q12h(raw, N):
    if N % 256 != 0:
        raise CodecError(f"Q12H tensor numel {N} not divisible by 256")
    nb = N // 256
    if len(raw) != nb * 412:
        raise CodecError(f"Truncated/corrupt Q12H tensor bytes: got {len(raw)}, expected {nb * 412}")
    arr = np.frombuffer(raw, dtype=_Q12H_DTYPE)
    lut = arr["lut"]
    epos = arr["epos"]
    eval_u16 = arr["eval"]
    nib = arr["nib"]
    sm = arr["sm"].astype(np.uint16)

    ix = np.empty((nb, 256), dtype=np.uint8)
    ix[:, 0::2] = nib & 0x0F
    ix[:, 1::2] = nib >> 4

    is_shift = lut[:, 0] == 0xFF
    exp8 = np.empty((nb, 256), dtype=np.uint16)
    if np.any(is_shift):
        base = lut[is_shift, 1:2].astype(np.uint16)
        exp8[is_shift] = base + ix[is_shift].astype(np.uint16)
    if np.any(~is_shift):
        if np.any(lut[~is_shift] == 0xFF):
            raise CodecError("Q12H LUT contains forbidden 0xFF exponent")
        exp8[~is_shift] = np.take_along_axis(lut[~is_shift], ix[~is_shift], axis=1).astype(np.uint16)

    u16 = ((sm & 0x80) << 8) | (exp8 << 7) | (sm & 0x7F)
    has_exc = (~is_shift) & (epos[:, 0] != 0xFF)
    for b in np.flatnonzero(has_exc):
        for s in range(4):
            p = int(epos[b, s])
            if p == 0xFF:
                break
            v = int(eval_u16[b, s])
            if ((v >> 7) & 0xFF) == 0xFF:
                raise CodecError("Q12H exception value contains forbidden 0xFF exponent")
            u16[b, p] = v
    return u16.reshape(-1)

def encode_ggml_q11b(u16, dims):
    """Encode uint16 BF16 array into GGML_TYPE_Q11B slice-wise (2D or 3D MoE). Returns bytes or None."""
    u16 = np.ascontiguousarray(u16, dtype=np.uint16).reshape(-1)
    if len(dims) not in (2, 3) or dims[0] % 256 != 0 or len(u16) % 256 != 0:
        return None
    if np.any(((u16 >> 7) & 0xFF) == 0xFF):
        return None
    n_slices = int(dims[2]) if len(dims) == 3 else 1
    elems_per_slice = len(u16) // n_slices
    if elems_per_slice % 256 != 0:
        return None
    nb_slice = elems_per_slice // 256
    shifts = np.arange(32, dtype=np.uint32)
    out = np.empty(n_slices * nb_slice, dtype=_Q11B_DTYPE)

    for s in range(n_slices):
        u_blk = u16[s * elems_per_slice : (s + 1) * elems_per_slice].reshape(nb_slice, 256)
        exp8 = ((u_blk >> 7) & 0xFF).astype(np.int32)
        best_etop = _best_shift7_etop_batch(exp8)
        d = best_etop[:, None] - exp8
        in_win = (d >= 0) & (d < 7)
        esc_mask = ~in_win
        esc_per_g = esc_mask.reshape(nb_slice, 8, 32).sum(axis=2)
        block_esc = esc_per_g.sum(axis=1).astype(np.int64)
        total_esc = int(block_esc.sum())
        if total_esc > nb_slice * 8:
            return None

        code = np.where(in_win, d, 7).astype(np.uint32).reshape(nb_slice, 8, 32)
        p0 = np.bitwise_or.reduce((code & 1) << shifts, axis=2)
        p1 = np.bitwise_or.reduce(((code >> 1) & 1) << shifts, axis=2)
        p2 = np.bitwise_or.reduce(((code >> 2) & 1) << shifts, axis=2)
        bp = np.stack([p0, p1, p2], axis=2).reshape(nb_slice, 24)

        pool_start = np.cumsum(block_esc) - block_esc
        pool_off = (pool_start - 8 * np.arange(nb_slice, dtype=np.int64)).astype(np.int32)
        esc_pool_flat = np.zeros(nb_slice * 8, dtype=np.uint8)
        if total_esc > 0:
            esc_pool_flat[:total_esc] = exp8[esc_mask].astype(np.uint8)

        sl = out[s * nb_slice : (s + 1) * nb_slice]
        sl["pool_off"] = pool_off
        sl["e_top"] = best_etop.astype(np.uint8)
        sl["prefix_esc"] = np.cumsum(esc_per_g, axis=1)[:, :7].astype(np.uint8)
        sl["esc_pool"] = esc_pool_flat.reshape(nb_slice, 8)
        sl["bp"] = bp
        sl["sm"] = ((((u_blk >> 15) & 1) << 7) | (u_blk & 0x7F)).astype(np.uint8)

    raw = out.tobytes()
    if not np.array_equal(decode_ggml_q11b(raw, len(u16)), u16):
        return None
    return raw

def decode_ggml_q11b(raw, N):
    if N % 256 != 0:
        raise CodecError(f"Q11B tensor numel {N} not divisible by 256")
    nb = N // 256
    if len(raw) != nb * 372:
        raise CodecError(f"Truncated/corrupt Q11B tensor bytes: got {len(raw)}, expected {nb * 372}")
    arr = np.frombuffer(raw, dtype=_Q11B_DTYPE)
    e_top = arr["e_top"]
    esc_pool = arr["esc_pool"]
    if np.any(e_top < 6) or np.any(e_top == 0xFF):
        raise CodecError("Q11B e_top out of valid [6..254] range")
    if np.any(esc_pool == 0xFF):
        raise CodecError("Q11B esc_pool contains forbidden 0xFF exponent")

    bp = arr["bp"].reshape(nb, 8, 3)
    shifts = np.arange(32, dtype=np.uint32)
    p0, p1, p2 = bp[:, :, 0:1], bp[:, :, 1:2], bp[:, :, 2:3]
    code = (((p0 >> shifts) & 1) | (((p1 >> shifts) & 1) << 1) | (((p2 >> shifts) & 1) << 2)).reshape(nb, 256)
    esc_mask = code == 7
    exp8 = e_top[:, None].astype(np.int32) - code.astype(np.int32)
    if np.any(esc_mask):
        local_esc = np.cumsum(esc_mask, axis=1) - 1
        b_idx, j_idx = np.nonzero(esc_mask)
        flat_q = 8 * b_idx + arr["pool_off"][b_idx].astype(np.int64) + local_esc[b_idx, j_idx]
        if np.any(flat_q < 0) or np.any(flat_q >= nb * 8):
            raise CodecError("Q11B escape pool pointer out of bounds")
        exp8[b_idx, j_idx] = esc_pool.reshape(-1)[flat_q]

    sm = arr["sm"].astype(np.uint16)
    u16 = ((sm & 0x80) << 8) | (exp8.astype(np.uint16) << 7) | (sm & 0x7F)
    return u16.reshape(-1)

def encode_best_q12(u16, dims, pref=Q12_PREF_AUTO):
    """Encode BF16 u16 into best lossless Q12 representation (Q11B, Q12H, or BF16 fallback)."""
    u16 = np.ascontiguousarray(u16, dtype=np.uint16).reshape(-1)
    if len(dims) >= 2 and dims[0] % 256 == 0:
        if pref in (Q12_PREF_AUTO, Q12_PREF_Q11B):
            q11 = encode_ggml_q11b(u16, dims)
            if q11 is not None:
                return GGML_TYPE_Q11B, q11
        if pref in (Q12_PREF_AUTO, Q12_PREF_Q12H, Q12_PREF_Q11B):
            q12 = encode_ggml_q12h(u16)
            if q12 is not None:
                return GGML_TYPE_Q12H, q12
    return GGML_TYPE_BF16, u16.tobytes()

def decode_q12_tensor(ttype, raw, N):
    if ttype == GGML_TYPE_Q11B:
        return decode_ggml_q11b(raw, N)
    if ttype == GGML_TYPE_Q12H:
        return decode_ggml_q12h(raw, N)
    if ttype == GGML_TYPE_BF16:
        arr = np.frombuffer(raw, dtype=np.uint16)
        if len(arr) != N:
            raise CodecError(f"BF16 tensor length mismatch: got {len(arr)}, expected {N}")
        return arr
    raise CodecError(f"Unsupported Q12 tensor type {ttype}")

def _parse_q12_pref(pref):
    if isinstance(pref, str):
        try:
            return {"auto": Q12_PREF_AUTO, "q12h": Q12_PREF_Q12H, "q11b": Q12_PREF_Q11B}[pref.lower()]
        except KeyError as e:
            raise CodecError(f"Unknown Q12 preference {pref!r}") from e
    if pref in (Q12_PREF_AUTO, Q12_PREF_Q12H, Q12_PREF_Q11B):
        return int(pref)
    raise CodecError(f"Unknown Q12 preference {pref!r}")

def pack_q12_gguf(bf16_gguf_bytes, pref=Q12_PREF_AUTO, verify=True):
    """Pack a BF16 GGUF directly into a lossless Q11B/Q12H GGUF (with automatic BF16 fallback)."""
    g = read_gguf(bf16_gguf_bytes)
    out_tensors = []
    has_q11 = has_q12 = False
    for t in g["tensors"]:
        name, dims, ttype, raw = t["name"], t["dims"], t["type"], t["data"]
        if ttype == GGML_TYPE_BF16 and len(dims) >= 2 and dims[0] % 256 == 0:
            u16 = np.frombuffer(raw, dtype=np.uint16)
            ct, cdata = encode_best_q12(u16, dims, pref=pref)
            if ct == GGML_TYPE_Q11B:
                has_q11 = True
            elif ct == GGML_TYPE_Q12H:
                has_q12 = True
            out_tensors.append({"name": name, "dims": dims, "type": ct, "data": cdata})
        else:
            out_tensors.append(t)
    ftype = LLAMA_FTYPE_Q11B if has_q11 else (LLAMA_FTYPE_Q12H if has_q12 else None)
    meta = [
        (k, mvt, ftype if (k == "general.file_type" and ftype is not None) else v)
        for k, mvt, v in g["metadata"]
    ]
    q12_gguf = write_gguf(meta, out_tensors, align=g["alignment"])
    if verify:
        g_chk = read_gguf(q12_gguf)
        for orig_t, enc_t in zip(g["tensors"], g_chk["tensors"]):
            if orig_t["type"] == GGML_TYPE_BF16 and enc_t["type"] in (GGML_TYPE_Q11B, GGML_TYPE_Q12H, GGML_TYPE_BF16):
                u_rec = decode_q12_tensor(enc_t["type"], enc_t["data"], math.prod(orig_t["dims"]))
                if not np.array_equal(u_rec, np.frombuffer(orig_t["data"], dtype=np.uint16)):
                    raise CodecError(f"Q12 round-trip verification failed on {orig_t['name']}")
    return q12_gguf

def unpack_q12_gguf(q12_gguf_bytes, orig_meta=None, orig_align=None):
    """Dequantize Q11B/Q12H tensors in a GGUF back to exact BF16."""
    g = read_gguf(q12_gguf_bytes)
    out_tensors = []
    for t in g["tensors"]:
        if t["type"] in (GGML_TYPE_Q11B, GGML_TYPE_Q12H):
            u16 = decode_q12_tensor(t["type"], t["data"], math.prod(t["dims"]))
            out_tensors.append({"name": t["name"], "dims": t["dims"], "type": GGML_TYPE_BF16, "data": u16.tobytes()})
        else:
            out_tensors.append(t)
    meta = orig_meta if orig_meta is not None else [
        (k, mvt, LLAMA_FTYPE_BF16 if k == "general.file_type" else v) for k, mvt, v in g["metadata"]
    ]
    align = orig_align if orig_align is not None else g["alignment"]
    return write_gguf(meta, out_tensors, align=align)

# ==============================================================================
# KAL4: Q12H/Q11B-Windowed Lossless Residual Stream (Q8_0 -> BF16)
# ==============================================================================
def _pack_mixed_radix_lanes(bw, offsets, radices):
    acc, prod, lanes = 0, 1, []
    for off, K in zip(offsets, radices):
        K = int(K)
        if K <= 1:
            continue
        if prod > (U64_LIMIT // K):
            lanes.append((acc, (prod - 1).bit_length()))
            acc, prod = 0, 1
        acc = acc * K + int(off)
        prod *= K
    if prod > 1:
        lanes.append((acc, (prod - 1).bit_length()))
    for a, b in lanes:
        bw.write(a, b)

def _unpack_mixed_radix_lanes(br, radices):
    groups, cur, prod = [], [], 1
    for idx, K in enumerate(radices):
        K = int(K)
        if K <= 1:
            continue
        if prod > (U64_LIMIT // K):
            groups.append((cur, (prod - 1).bit_length()))
            cur, prod = [], 1
        cur.append((idx, K))
        prod *= K
    if prod > 1:
        groups.append((cur, (prod - 1).bit_length()))
    out = [0] * len(radices)
    for items, lb in groups:
        acc = br.read(lb)
        for idx, K in reversed(items):
            acc, off = divmod(acc, K)
            out[idx] = off
    return out

def _compute_q8_0_lex_bounds(d8_rep, q8_flat):
    valid_d = np.isfinite(d8_rep) & (d8_rep > 0.0)
    is_nz_bin = valid_d & (q8_flat != 0)
    safe_d = np.where(valid_d, d8_rep, 0.0)
    lo8 = (q8_flat - 0.5) * safe_d
    hi8 = (q8_flat + 0.5) * safe_d
    ll_a = bf16_to_lex(f64_to_bf16_ceil(lo8))
    lh_a = bf16_to_lex(f64_to_bf16_floor(hi8))
    return is_nz_bin, ll_a, lh_a

def encode_kal4(u16, d8_rep, q8_flat, B=256):
    """Encode exact BF16 u16 conditioned on Q8_0 (d8_rep, q8_flat) with Shift-7 exponent windowing."""
    u16 = np.ascontiguousarray(u16, dtype=np.uint16).reshape(-1)
    N = len(u16)
    is_nz_bin, ll_a, lh_a = _compute_q8_0_lex_bounds(d8_rep, q8_flat)
    lw_a = bf16_to_lex(u16)
    is_fin = (u16 & np.uint16(0x7FFF)) < np.uint16(0x7F80)
    in_b_all = is_nz_bin & is_fin & (lh_a >= ll_a) & (lw_a >= ll_a) & (lw_a <= lh_a)

    bw = BitWriter()
    for s in range(0, N, B):
        e = min(s + B, N)
        nz_blk = is_nz_bin[s:e]
        in_blk = in_b_all[s:e]
        has_nz_esc = bool(np.any(nz_blk & (~in_blk)))
        bw.write(1 if has_nz_esc else 0, 1)
        if has_nz_esc:
            for idx in np.flatnonzero(nz_blk):
                bw.write(0 if in_blk[idx] else 1, 1)

        in_idxs = np.flatnonzero(in_blk) + s
        if len(in_idxs):
            offsets = lw_a[in_idxs] - ll_a[in_idxs]
            radices = lh_a[in_idxs] - ll_a[in_idxs] + 1
            _pack_mixed_radix_lanes(bw, offsets.tolist(), radices.tolist())

        rem_idxs = np.flatnonzero(~in_blk) + s
        if len(rem_idxs):
            rem_u16 = u16[rem_idxs]
            if np.all(rem_u16 == 0):
                bw.write(1, 1)
            else:
                bw.write(0, 1)
                zero_cnt = int(np.sum(rem_u16 == 0))
                use_zero_bit = zero_cnt > max(1, len(rem_u16) // 8)
                bw.write(1 if use_zero_bit else 0, 1)
                if use_zero_bit:
                    for v in rem_u16:
                        bw.write(1 if v == 0 else 0, 1)
                    nz_u16 = rem_u16[rem_u16 != 0]
                else:
                    nz_u16 = rem_u16
                exps = ((nz_u16 >> 7) & 0xFF).astype(np.int32)
                # Keep e_top in [6..254] even if all non-zero escapes are 0xFF (Inf/NaN).
                exps_clamped = np.where(exps == 0xFF, 254, exps)
                best_etop = int(_best_shift7_etop_batch(exps_clamped[None, :])[0])
                bw.write(best_etop, 8)
                for v in nz_u16.tolist():
                    sign = (v >> 15) & 1
                    exp8 = (v >> 7) & 0xFF
                    mant = v & 0x7F
                    d = best_etop - exp8
                    if 0 <= d <= 6:
                        bw.write(d, 3)
                    else:
                        bw.write(7, 3)
                        bw.write(exp8, 8)
                    bw.write(sign, 1)
                    bw.write(mant, 7)

    return struct.pack("<4sQHI", KAL4_HEADER_MAGIC, N, B, zlib.crc32(u16.tobytes()) & 0xFFFFFFFF) + bw.finish()

def decode_kal4(blob, d8_rep, q8_flat):
    if len(blob) < 18:
        raise CodecError("KAL4 header too short")
    mg, N, B, crc = struct.unpack("<4sQHI", blob[:18])
    if mg != KAL4_HEADER_MAGIC or not (1 <= B <= 4096) or N != len(d8_rep) or N != len(q8_flat):
        raise CodecError("Bad KAL4 header or length mismatch")
    is_nz_bin, ll_a, lh_a = _compute_q8_0_lex_bounds(d8_rep, q8_flat)

    br = BitReader(blob[18:])
    out = np.empty(N, dtype=np.uint16)
    for s in range(0, N, B):
        e = min(s + B, N)
        nz_blk = is_nz_bin[s:e]
        has_nz_esc = (br.read(1) == 1)
        in_blk = nz_blk.copy()
        if has_nz_esc:
            for idx in np.flatnonzero(nz_blk):
                if br.read(1) == 1:
                    in_blk[idx] = False

        in_idxs = np.flatnonzero(in_blk) + s
        if len(in_idxs):
            radices = (lh_a[in_idxs] - ll_a[in_idxs] + 1).tolist()
            offs = _unpack_mixed_radix_lanes(br, radices)
            for i, off in zip(in_idxs.tolist(), offs):
                out[i] = lex_to_bf16(np.int32(int(ll_a[i]) + off))

        rem_idxs = np.flatnonzero(~in_blk) + s
        if len(rem_idxs):
            if br.read(1) == 1:
                out[rem_idxs] = 0
            else:
                use_zero_bit = (br.read(1) == 1)
                if use_zero_bit:
                    nz_idxs = []
                    for i in rem_idxs.tolist():
                        if br.read(1) == 1:
                            out[i] = 0
                        else:
                            nz_idxs.append(i)
                else:
                    nz_idxs = rem_idxs.tolist()
                best_etop = br.read(8)
                if not (6 <= best_etop <= 254):
                    raise CodecError(f"Invalid KAL4 e_top={best_etop}")
                for i in nz_idxs:
                    code = br.read(3)
                    exp8 = (best_etop - code) if code < 7 else br.read(8)
                    sign = br.read(1)
                    mant = br.read(7)
                    out[i] = (sign << 15) | (exp8 << 7) | mant

    br.verify_exhausted()
    if (zlib.crc32(out.tobytes()) & 0xFFFFFFFF) != crc:
        raise CodecError("KAL4 CRC mismatch")
    return out

# ==============================================================================
# KQ48: Lossless Conditional Stream (GGML Q4_0 -> GGML Q8_0)
# ==============================================================================
def _pred_q8_scale_u16(d4):
    if not np.isfinite(d4) or d4 <= 0.0:
        return 0
    return int(np.float16(min(d4 * (7.0 / 127.0), 65504.0)).view(np.uint16))

def _compute_q4_to_q8_bounds(d4_rep, q4_flat, d8_rep):
    valid = np.isfinite(d4_rep) & (d4_rep > 0.0) & np.isfinite(d8_rep) & (d8_rep > 0.0)
    safe_d4 = np.where(valid, d4_rep, 0.0)
    safe_d8 = np.where(valid, d8_rep, 1.0)
    lo4 = (q4_flat - 0.5) * safe_d4
    hi4 = (q4_flat + 0.5) * safe_d4
    q8_lo = np.where(q4_flat == -8, -127, np.maximum(-127, np.floor(lo4 / safe_d8 + 0.5 - 1e-9).astype(np.int32)))
    q8_hi = np.where(q4_flat == 7, 127, np.minimum(127, np.ceil(hi4 / safe_d8 - 0.5 + 1e-9).astype(np.int32)))
    q8_hi = np.maximum(q8_lo, q8_hi)
    return valid, q8_lo, q8_hi

def encode_kal_q4_to_q8(d4_f64, q4_signed, q8_bytes, B=256):
    """Losslessly encode exact GGML Q8_0 block bytes conditioned on GGML Q4_0 (d4_f64, q4_signed)."""
    N = q4_signed.size
    if N % 32 != 0 or B % 32 != 0 or not (32 <= B <= 4096):
        raise CodecError(f"KQ48 invalid dimensions N={N}, B={B}")
    nb32 = N // 32
    if len(d4_f64) != nb32 or len(q8_bytes) != nb32 * 34:
        raise CodecError("KQ48 input length mismatch")

    q8_arr = np.frombuffer(q8_bytes, dtype=_Q8_0_DTYPE)
    d8_u16 = q8_arr["d"].view(np.uint16)
    q8_flat = q8_arr["qs"].astype(np.int32).reshape(-1)
    q4_flat = q4_signed.reshape(-1)
    d4_rep = np.repeat(d4_f64, 32)
    d8_rep = np.repeat(q8_arr["d"].astype(np.float64), 32)

    valid_all, q8_lo, q8_hi = _compute_q4_to_q8_bounds(d4_rep, q4_flat, d8_rep)
    in_b_all = valid_all & (q8_flat >= q8_lo) & (q8_flat <= q8_hi)

    bw = BitWriter()
    for s in range(0, N, B):
        e = min(s + B, N)
        for b in range(s // 32, e // 32):
            pred = _pred_q8_scale_u16(float(d4_f64[b]))
            actual = int(d8_u16[b])
            delta = actual - pred
            if delta == 0:
                bw.write(0, 2)
            elif delta == 1:
                bw.write(1, 2)
            elif delta == -1:
                bw.write(2, 2)
            else:
                bw.write(3, 2)
                bw.write(actual, 16)

        in_blk = in_b_all[s:e]
        has_esc = bool(np.any(~in_blk))
        bw.write(1 if has_esc else 0, 1)
        if has_esc:
            for ok in in_blk.tolist():
                bw.write(0 if ok else 1, 1)

        in_idxs = np.flatnonzero(in_blk) + s
        if len(in_idxs):
            offsets = q8_flat[in_idxs] - q8_lo[in_idxs]
            radices = q8_hi[in_idxs] - q8_lo[in_idxs] + 1
            _pack_mixed_radix_lanes(bw, offsets.tolist(), radices.tolist())

        esc_idxs = np.flatnonzero(~in_blk) + s
        for i in esc_idxs.tolist():
            bw.write(int(q8_flat[i]) & 0xFF, 8)

    return struct.pack("<4sQHI", KQ48_HEADER_MAGIC, N, B, zlib.crc32(q8_bytes) & 0xFFFFFFFF) + bw.finish()

def decode_kal_q4_to_q8(blob, d4_f64, q4_signed):
    """Reconstruct exact GGML Q8_0 block bytes from Q4_0 (d4_f64, q4_signed) + KQ48 stream."""
    if len(blob) < 18:
        raise CodecError("KQ48 header too short")
    mg, N, B, crc = struct.unpack("<4sQHI", blob[:18])
    if mg != KQ48_HEADER_MAGIC or B % 32 != 0 or not (32 <= B <= 4096) or N != q4_signed.size or N % 32 != 0:
        raise CodecError("Bad KQ48 header or length mismatch")
    nb32 = N // 32
    if len(d4_f64) != nb32:
        raise CodecError("KQ48 d4 block count mismatch")

    d4_rep = np.repeat(d4_f64, 32)
    q4_flat = q4_signed.reshape(-1)
    br = BitReader(blob[18:])
    d8_u16 = np.empty(nb32, dtype=np.uint16)
    q8_out = np.empty(N, dtype=np.int32)

    for s in range(0, N, B):
        e = min(s + B, N)
        b0, b1 = s // 32, e // 32
        for b in range(b0, b1):
            pred = _pred_q8_scale_u16(float(d4_f64[b]))
            code = br.read(2)
            if code == 0:
                val = pred
            elif code == 1:
                val = pred + 1
            elif code == 2:
                val = pred - 1
            else:
                val = br.read(16)
            if not (0 <= val <= 0xFFFF):
                raise CodecError(f"Decoded invalid f16 scale bit pattern {val}")
            d8_u16[b] = val

        d8_blk_f64 = np.repeat(d8_u16[b0:b1].view("<f2").astype(np.float64), 32)
        valid_blk, q8_lo, q8_hi = _compute_q4_to_q8_bounds(d4_rep[s:e], q4_flat[s:e], d8_blk_f64)
        has_esc = (br.read(1) == 1)
        if has_esc:
            in_blk = np.array([br.read(1) == 0 for _ in range(e - s)], dtype=bool)
            if np.any(in_blk & (~valid_blk)):
                raise CodecError("Corrupt KQ48: non-escaped entry with invalid scale")
        else:
            in_blk = valid_blk

        in_local = np.flatnonzero(in_blk)
        if len(in_local):
            radices = (q8_hi[in_local] - q8_lo[in_local] + 1).tolist()
            offs = _unpack_mixed_radix_lanes(br, radices)
            for idx_loc, off in zip(in_local.tolist(), offs):
                q8_out[s + idx_loc] = int(q8_lo[idx_loc]) + off

        esc_local = np.flatnonzero(~in_blk)
        for idx_loc in esc_local.tolist():
            v = br.read(8)
            q8_out[s + idx_loc] = v - 256 if v >= 128 else v

    br.verify_exhausted()
    out = np.empty(nb32, dtype=_Q8_0_DTYPE)
    out["d"] = d8_u16.view("<f2")
    out["qs"] = q8_out.reshape(nb32, 32).astype(np.int8)
    raw_q8 = out.tobytes()
    if (zlib.crc32(raw_q8) & 0xFFFFFFFF) != crc:
        raise CodecError("KQ48 CRC mismatch")
    return raw_q8

# ==============================================================================
# KAL6 / KAL7 Authenticated Sidecar Containers
# ==============================================================================
def _gguf_binding_digest(tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t["name"].encode("utf-8"))
        h.update(struct.pack("<II", t["type"], len(t["dims"])))
        h.update(struct.pack(f"<{len(t['dims'])}Q", *t["dims"]))
        h.update(t["data"])
    return h.digest()[:16]

_q4_binding_digest = _gguf_binding_digest

def _serialize_meta_raw(meta, align):
    buf = io.BytesIO()
    buf.write(struct.pack("<II", align, len(meta)))
    for k, t, v in meta:
        _write_str(buf, k)
        buf.write(struct.pack("<I", t))
        _write_mv(buf, t, v)
    return buf.getvalue()

def _encode_layout_patch(bf_meta, bf_align, bf_names, q4_meta, q4_align, q4_names, raw_fallbacks):
    raw_bf_m = _serialize_meta_raw(bf_meta, bf_align)
    raw_q4_m = _serialize_meta_raw(q4_meta, q4_align)
    meta_diff = raw_bf_m != raw_q4_m
    order_diff = bf_names != q4_names
    if not meta_diff and not order_diff and not raw_fallbacks:
        return b"\x00"
    buf = io.BytesIO()
    buf.write(struct.pack("<BB", 1 if meta_diff else 0, 1 if order_diff else 0))
    if meta_diff:
        buf.write(struct.pack("<I", len(raw_bf_m)))
        buf.write(raw_bf_m)
    if order_diff:
        buf.write(struct.pack("<I", len(bf_names)))
        for nm in bf_names:
            _write_str(buf, nm)
    buf.write(struct.pack("<I", len(raw_fallbacks)))
    for nm, (orig_t, orig_dims, orig_data) in raw_fallbacks.items():
        _write_str(buf, nm)
        buf.write(struct.pack("<II", orig_t, len(orig_dims)))
        buf.write(struct.pack(f"<{len(orig_dims)}Q", *orig_dims))
        buf.write(struct.pack("<I", len(orig_data)))
        buf.write(orig_data)
    return b"\x01" + zlib.compress(buf.getvalue(), level=6)

def _decode_layout_patch(patch_bytes, q4_meta, q4_align, q4_names):
    if patch_bytes == b"\x00":
        return q4_meta, q4_align, q4_names, {}
    if not patch_bytes or patch_bytes[0] != 1:
        raise CodecError("Invalid layout patch")
    dobj = zlib.decompressobj()
    try:
        raw = dobj.decompress(patch_bytes[1:], MAX_META_PATCH_BYTES)
        if not dobj.eof or dobj.unconsumed_tail:
            raise CodecError("Layout patch exceeds zip-bomb limit or has unconsumed tail")
    except zlib.error as e:
        raise CodecError(f"Corrupt layout patch: {e}") from e

    f = io.BytesIO(raw)
    meta_diff, order_diff = struct.unpack("<BB", _read_exact(f, 2))
    if meta_diff:
        (mlen,) = struct.unpack("<I", _read_exact(f, 4))
        m_io = io.BytesIO(_read_exact(f, mlen))
        bf_align, kc = struct.unpack("<II", _read_exact(m_io, 8))
        bf_meta = []
        for _ in range(kc):
            k = _read_str(m_io)
            (t,) = struct.unpack("<I", _read_exact(m_io, 4))
            v = _read_mv(m_io, t)
            bf_meta.append((k, t, v))
        if m_io.tell() != mlen:
            raise CodecError("Trailing bytes in meta block")
    else:
        bf_meta, bf_align = q4_meta, q4_align

    if order_diff:
        (nc,) = struct.unpack("<I", _read_exact(f, 4))
        bf_names = [_read_str(f) for _ in range(nc)]
    else:
        bf_names = q4_names

    (fc,) = struct.unpack("<I", _read_exact(f, 4))
    raw_fallbacks = {}
    for _ in range(fc):
        nm = _read_str(f)
        orig_t, nd = struct.unpack("<II", _read_exact(f, 8))
        if not (1 <= nd <= 8):
            raise CodecError(f"Invalid fallback n_dims={nd}")
        orig_dims = list(struct.unpack(f"<{nd}Q", _read_exact(f, 8 * nd)))
        (dlen,) = struct.unpack("<I", _read_exact(f, 4))
        raw_fallbacks[nm] = (orig_t, orig_dims, _read_exact(f, dlen))
    if f.tell() != len(raw):
        raise CodecError("Trailing bytes in layout patch")
    return bf_meta, bf_align, bf_names, raw_fallbacks

def _write_sidecar_entries(body, sidecar_dict, keys):
    for name, sc in sidecar_dict.items():
        nb = name.encode("utf-8")
        body.write(struct.pack("<HI", len(nb), sc["orig_type"]))
        body.write(nb)
        for key in keys:
            b = sc[key]
            body.write(struct.pack("<II", len(b), zlib.crc32(b) & 0xFFFFFFFF))
            body.write(b)

def _read_sidecar_entries(raw_body, pos, count, keys, label):
    sidecar = {}
    for _ in range(count):
        if pos + 6 > len(raw_body):
            raise CodecError(f"Truncated {label} entry")
        nlen, orig_type = struct.unpack("<HI", raw_body[pos : pos + 6])
        pos += 6
        if pos + nlen > len(raw_body):
            raise CodecError(f"Truncated {label} tensor name")
        try:
            name = raw_body[pos : pos + nlen].decode("utf-8")
        except UnicodeDecodeError as e:
            raise CodecError(f"Invalid UTF-8 tensor name: {e}") from e
        pos += nlen
        if name in sidecar:
            raise CodecError(f"Duplicate tensor {name}")
        entry = {"orig_type": orig_type}
        for key in keys:
            if pos + 8 > len(raw_body):
                raise CodecError(f"Truncated {label} tier header")
            blen, exp_crc = struct.unpack("<II", raw_body[pos : pos + 8])
            pos += 8
            if pos + blen > len(raw_body):
                raise CodecError(f"Truncated {label} tier payload")
            data = raw_body[pos : pos + blen]
            pos += blen
            if (zlib.crc32(data) & 0xFFFFFFFF) != exp_crc:
                raise CodecError(f"CRC mismatch on tensor {name} tier {key}")
            entry[key] = data
        sidecar[name] = entry
    if pos != len(raw_body):
        raise CodecError(f"Trailing bytes in {label}")
    return sidecar

def serialize_kal6(q4_gguf_bytes, sidecar_dict, layout_patch):
    g_q4 = read_gguf(q4_gguf_bytes)
    binding = _gguf_binding_digest(g_q4["tensors"])
    body = io.BytesIO()
    body.write(struct.pack("<4s16sII", KAL_SIDECAR_MAGIC, binding, len(layout_patch), len(sidecar_dict)))
    body.write(layout_patch)
    _write_sidecar_entries(body, sidecar_dict, ("t2", "t3", "t4"))
    raw_body = body.getvalue()
    return raw_body + hashlib.sha256(raw_body).digest()

def deserialize_kal6(kal_bytes, q4_gguf_bytes):
    if len(kal_bytes) < 28 + 32:
        raise CodecError("KAL6 file too short")
    raw_body, trailer_sha = kal_bytes[:-32], kal_bytes[-32:]
    if hashlib.sha256(raw_body).digest() != trailer_sha:
        raise CodecError("KAL6 whole-file SHA-256 check failed")
    magic, binding, plen, count = struct.unpack("<4s16sII", raw_body[:28])
    if magic != KAL_SIDECAR_MAGIC:
        raise CodecError("Bad KAL6 magic")
    g_q4 = read_gguf(q4_gguf_bytes)
    if binding != _gguf_binding_digest(g_q4["tensors"]):
        raise CodecError("Model-binding mismatch: .kal6 does not match this Q4_0 GGUF")
    pos = 28
    if pos + plen > len(raw_body):
        raise CodecError("Truncated layout patch")
    layout_patch = raw_body[pos : pos + plen]
    pos += plen
    sidecar = _read_sidecar_entries(raw_body, pos, count, ("t2", "t3", "t4"), "KAL6")
    return sidecar, layout_patch, g_q4

def _kal7_keys_for_base(base_mode):
    if base_mode == KAL7_BASE_Q8_0:
        return ("t_bf16",)
    if base_mode == KAL7_BASE_Q4_0:
        return ("t_q8", "t_bf16")
    raise CodecError(f"Unsupported KAL7 base_mode={base_mode}")

def serialize_kal7(base_gguf_bytes, base_mode, q12_pref, sidecar_dict, layout_patch):
    g_base = read_gguf(base_gguf_bytes)
    binding = _gguf_binding_digest(g_base["tensors"])
    keys = _kal7_keys_for_base(base_mode)
    body = io.BytesIO()
    body.write(struct.pack("<4sBB16sII", KAL7_SIDECAR_MAGIC, base_mode, q12_pref, binding, len(layout_patch), len(sidecar_dict)))
    body.write(layout_patch)
    _write_sidecar_entries(body, sidecar_dict, keys)
    raw_body = body.getvalue()
    return raw_body + hashlib.sha256(raw_body).digest()

def deserialize_kal7(kal_bytes, base_gguf_bytes):
    if len(kal_bytes) < 30 + 32:
        raise CodecError("KAL7 file too short")
    raw_body, trailer_sha = kal_bytes[:-32], kal_bytes[-32:]
    if hashlib.sha256(raw_body).digest() != trailer_sha:
        raise CodecError("KAL7 whole-file SHA-256 check failed")
    magic, base_mode, q12_pref, binding, plen, count = struct.unpack("<4sBB16sII", raw_body[:30])
    if magic != KAL7_SIDECAR_MAGIC:
        raise CodecError("Bad KAL7 magic")
    keys = _kal7_keys_for_base(base_mode)
    g_base = read_gguf(base_gguf_bytes)
    if binding != _gguf_binding_digest(g_base["tensors"]):
        raise CodecError("Model-binding mismatch: .kal7 does not match this base GGUF")
    pos = 30
    if pos + plen > len(raw_body):
        raise CodecError("Truncated layout patch")
    layout_patch = raw_body[pos : pos + plen]
    pos += plen
    sidecar = _read_sidecar_entries(raw_body, pos, count, keys, "KAL7")
    return base_mode, q12_pref, sidecar, layout_patch, g_base

# ==============================================================================
# Top-Level Quantize & Progressive Restore API (Q8_0 -> Q11B/Q12H -> BF16 & KAL6 Q4_0)
# ==============================================================================
def _emit_q12_or_bf16_gguf(tier, bf_meta, bf_align, bf_names, q12_pref, sidecar, t_map, raw_fallbacks, decode_u16_fn):
    out_map = {}
    has_q11 = has_q12 = False
    for name, t in t_map.items():
        if name in sidecar:
            dims = t["dims"]
            sc = sidecar[name]
            u16_rec = decode_u16_fn(t, sc)
            if tier == 3:
                ct, cdata = encode_best_q12(u16_rec, dims, pref=q12_pref)
                if ct == GGML_TYPE_Q11B:
                    has_q11 = True
                elif ct == GGML_TYPE_Q12H:
                    has_q12 = True
                out_map[name] = {"name": name, "dims": dims, "type": ct, "data": cdata}
            else:
                out_map[name] = {"name": name, "dims": dims, "type": sc["orig_type"], "data": u16_rec.tobytes()}
        elif name in raw_fallbacks:
            ot, od, odata = raw_fallbacks[name]
            out_map[name] = {"name": name, "dims": od, "type": ot, "data": odata}
        else:
            out_map[name] = t

    for nm, (ot, od, odata) in raw_fallbacks.items():
        if nm not in out_map:
            out_map[nm] = {"name": nm, "dims": od, "type": ot, "data": odata}

    if tier == 3:
        ftype = LLAMA_FTYPE_Q11B if has_q11 else (LLAMA_FTYPE_Q12H if has_q12 else None)
        meta_q12 = [
            (k, mvt, ftype if (k == "general.file_type" and ftype is not None) else v)
            for k, mvt, v in bf_meta
        ]
        return write_gguf(meta_q12, [out_map[nm] for nm in bf_names], align=bf_align)
    return write_gguf(bf_meta, [out_map[nm] for nm in bf_names], align=bf_align)

def _verify_kal7_roundtrip(bf16_gguf_bytes, base_gguf, kal_bytes, restore_fn, g_bf):
    bf_sha = hashlib.sha256(bf16_gguf_bytes).digest()
    restored = restore_fn(base_gguf, kal_bytes, tier=4)
    if hashlib.sha256(restored).digest() != bf_sha:
        raise CodecError("End-to-end BF16 GGUF SHA-256 verification failed!")
    q12_gguf = restore_fn(base_gguf, kal_bytes, tier=3)
    unpacked = unpack_q12_gguf(q12_gguf, orig_meta=g_bf["metadata"], orig_align=g_bf["alignment"])
    if hashlib.sha256(unpacked).digest() != bf_sha:
        raise CodecError("End-to-end Tier-3 Q12(Q11B/Q12H)->BF16 SHA-256 verification failed!")

def _quantize_kal7_base(bf16_gguf_bytes, base_mode, existing_base_bytes=None, q12_pref="auto", verify=True):
    pref_id = _parse_q12_pref(q12_pref)
    g_bf = read_gguf(bf16_gguf_bytes)
    g_ex = read_gguf(existing_base_bytes) if existing_base_bytes else None
    g_ex_map = {t["name"]: t for t in g_ex["tensors"]} if g_ex else {}

    target_type = GGML_TYPE_Q4_0 if base_mode == KAL7_BASE_Q4_0 else GGML_TYPE_Q8_0
    target_ftype = LLAMA_FTYPE_Q4_0 if base_mode == KAL7_BASE_Q4_0 else LLAMA_FTYPE_Q8_0
    label = "Q4" if base_mode == KAL7_BASE_Q4_0 else "Q8"

    base_tensors, sidecar, raw_fallbacks = [], {}, {}
    for t in g_bf["tensors"]:
        name, dims, ttype, raw = t["name"], t["dims"], t["type"], t["data"]
        if ttype == GGML_TYPE_BF16 and len(dims) >= 2 and dims[0] % 32 == 0:
            N = math.prod(dims)
            u16 = np.frombuffer(raw, dtype=np.uint16)
            w64 = bf16_u16_to_f32(u16).astype(np.float64)
            if existing_base_bytes is not None:
                if name not in g_ex_map:
                    raise CodecError(f"Existing {label} GGUF missing tensor {name}")
                qt = g_ex_map[name]
                if qt["dims"] != dims:
                    raise CodecError(f"Existing {label} tensor {name} dims mismatch: {qt['dims']} != {dims}")
                if qt["type"] != target_type:
                    base_tensors.append(qt)
                    raw_fallbacks[name] = (ttype, dims, raw)
                    continue
                base_bytes = qt["data"]
            else:
                base_bytes = encode_ggml_q4_0_blocks(w64) if base_mode == KAL7_BASE_Q4_0 else encode_ggml_q8_0_blocks(w64)

            base_tensors.append({"name": name, "dims": dims, "type": target_type, "data": base_bytes})
            if base_mode == KAL7_BASE_Q4_0:
                d4_f64, q4_signed = decode_ggml_q4_0_blocks(base_bytes, N)
                q8_bytes = encode_ggml_q8_0_blocks(w64)
                d8_f64, q8_signed = decode_ggml_q8_0_blocks(q8_bytes, N)
                sidecar[name] = {
                    "orig_type": ttype,
                    "t_q8": encode_kal_q4_to_q8(d4_f64, q4_signed, q8_bytes, B=256),
                    "t_bf16": encode_kal4(u16, np.repeat(d8_f64, 32), q8_signed.reshape(-1), B=256),
                }
            else:
                d8_f64, q8_signed = decode_ggml_q8_0_blocks(base_bytes, N)
                sidecar[name] = {
                    "orig_type": ttype,
                    "t_bf16": encode_kal4(u16, np.repeat(d8_f64, 32), q8_signed.reshape(-1), B=256),
                }
        else:
            base_tensors.append(t)
            if existing_base_bytes is not None:
                qt = g_ex_map.get(name)
                if qt is None or qt["type"] != ttype or qt["dims"] != dims or qt["data"] != raw:
                    raw_fallbacks[name] = (ttype, dims, raw)

    if existing_base_bytes is not None:
        base_gguf = existing_base_bytes
        base_meta, base_align = g_ex["metadata"], g_ex["alignment"]
        base_names = [t["name"] for t in g_ex["tensors"]]
    else:
        base_meta = [(k, mvt, target_ftype if k == "general.file_type" else v) for k, mvt, v in g_bf["metadata"]]
        base_align = g_bf["alignment"]
        base_gguf = write_gguf(base_meta, base_tensors, align=base_align)
        base_names = [t["name"] for t in base_tensors]

    bf_names = [t["name"] for t in g_bf["tensors"]]
    layout_patch = _encode_layout_patch(
        g_bf["metadata"], g_bf["alignment"], bf_names, base_meta, base_align, base_names, raw_fallbacks
    )
    kal_bytes = serialize_kal7(base_gguf, base_mode, pref_id, sidecar, layout_patch)
    if verify:
        restore_fn = restore_gguf if base_mode == KAL7_BASE_Q4_0 else restore_q8_gguf
        _verify_kal7_roundtrip(bf16_gguf_bytes, base_gguf, kal_bytes, restore_fn, g_bf)
        if base_mode == KAL7_BASE_Q4_0:
            q8_from_q4 = restore_gguf(base_gguf, kal_bytes, tier=2)
            g_t2 = read_gguf(q8_from_q4)
            for t in g_t2["tensors"]:
                if t["name"] in sidecar and t["type"] != GGML_TYPE_Q8_0:
                    raise CodecError(f"Tier-2 Q8_0 verification failed on {t['name']}: got type {t['type']}")
    return base_gguf, kal_bytes

def quantize_q8_gguf(bf16_gguf_bytes, existing_q8_gguf_bytes=None, q12_pref="auto", verify=True):
    """Quantize BF16 GGUF to runnable Q8_0 GGUF + KAL7 sidecar (losslessly expandable to Q11B/Q12H and BF16)."""
    return _quantize_kal7_base(
        bf16_gguf_bytes, KAL7_BASE_Q8_0, existing_base_bytes=existing_q8_gguf_bytes, q12_pref=q12_pref, verify=verify
    )

def restore_q8_gguf(q8_gguf_bytes, kal_bytes, tier=4):
    """Restore tier=2 (Q8_0), tier=3 (lossless Q11B/Q12H), or tier=4 (exact BF16) GGUF from Q8_0 + KAL7."""
    base_mode, q12_pref, sidecar, layout_patch, g = deserialize_kal7(kal_bytes, q8_gguf_bytes)
    if base_mode != KAL7_BASE_Q8_0:
        raise CodecError(f"Expected Q8_0-based KAL7 (base_mode=2), got {base_mode}")
    q8_names = [t["name"] for t in g["tensors"]]
    bf_meta, bf_align, bf_names, raw_fallbacks = _decode_layout_patch(
        layout_patch, g["metadata"], g["alignment"], q8_names
    )
    t_map = {t["name"]: t for t in g["tensors"]}

    if tier == 2:
        return write_gguf(g["metadata"], [t_map[nm] for nm in q8_names], align=g["alignment"])
    if tier not in (3, 4):
        raise CodecError(f"Invalid tier={tier} for Q8_0 KAL7 (choose 2=Q8_0, 3=Q12(Q11B/Q12H), 4=BF16)")

    def _decode_from_q8(t, sc):
        d8_f64, q8_signed = decode_ggml_q8_0_blocks(t["data"], math.prod(t["dims"]))
        return decode_kal4(sc["t_bf16"], np.repeat(d8_f64, 32), q8_signed.reshape(-1))

    return _emit_q12_or_bf16_gguf(tier, bf_meta, bf_align, bf_names, q12_pref, sidecar, t_map, raw_fallbacks, _decode_from_q8)

def quantize_gguf(bf16_gguf_bytes, existing_q4_gguf_bytes=None, q12_pref="auto", verify=True):
    """Quantize BF16 GGUF to runnable Q4_0 GGUF + KAL7 sidecar (Q4_0 -> Q8_0 -> Q11B/Q12H -> BF16)."""
    return _quantize_kal7_base(
        bf16_gguf_bytes, KAL7_BASE_Q4_0, existing_base_bytes=existing_q4_gguf_bytes, q12_pref=q12_pref, verify=verify
    )

def _quantize_kal6_legacy(bf16_gguf_bytes, existing_q4_gguf_bytes=None, verify=True):
    g_bf = read_gguf(bf16_gguf_bytes)
    g_q4_parsed = read_gguf(existing_q4_gguf_bytes) if existing_q4_gguf_bytes else None
    g_q4_map = {t["name"]: t for t in g_q4_parsed["tensors"]} if g_q4_parsed else {}
    q4_tensors, sidecar, raw_fallbacks = [], {}, {}

    for t in g_bf["tensors"]:
        name, dims, ttype, raw = t["name"], t["dims"], t["type"], t["data"]
        if ttype == GGML_TYPE_BF16 and len(dims) >= 2 and dims[0] % 32 == 0:
            N = math.prod(dims)
            u16 = np.frombuffer(raw, dtype=np.uint16)
            w64 = bf16_u16_to_f32(u16).astype(np.float64)
            if existing_q4_gguf_bytes is not None:
                qt = g_q4_map.get(name)
                if qt is None or qt["type"] != GGML_TYPE_Q4_0 or qt["dims"] != dims:
                    raise CodecError(f"Existing Q4 tensor {name} missing or mismatch")
                q4_bytes = qt["data"]
            else:
                q4_bytes = encode_ggml_q4_0_blocks(w64)
            d_f64, q4_signed = decode_ggml_q4_0_blocks(q4_bytes, N)
            r1, r2, lo12, hi12 = _compute_safe_q12_bounds(np.repeat(d_f64, 32), q4_signed, w64=w64)
            q4_tensors.append({"name": name, "dims": dims, "type": GGML_TYPE_Q4_0, "data": q4_bytes})
            sidecar[name] = {
                "orig_type": ttype,
                "t2": pack_nib(r1),
                "t3": pack_nib(r2),
                "t4": encode_kal3(u16, lo12, hi12, B=32),
            }
        else:
            q4_tensors.append(t)
            if existing_q4_gguf_bytes is not None:
                qt = g_q4_map.get(name)
                if qt is None or qt["type"] != ttype or qt["dims"] != dims or qt["data"] != raw:
                    raw_fallbacks[name] = (ttype, dims, raw)

    if existing_q4_gguf_bytes is not None:
        q4_gguf = existing_q4_gguf_bytes
        q4_meta, q4_align = g_q4_parsed["metadata"], g_q4_parsed["alignment"]
        q4_names = [t["name"] for t in g_q4_parsed["tensors"]]
    else:
        q4_meta = [(k, mvt, LLAMA_FTYPE_Q4_0 if k == "general.file_type" else v) for k, mvt, v in g_bf["metadata"]]
        q4_align = g_bf["alignment"]
        q4_gguf = write_gguf(q4_meta, q4_tensors, align=q4_align)
        q4_names = [t["name"] for t in q4_tensors]

    bf_names = [t["name"] for t in g_bf["tensors"]]
    layout_patch = _encode_layout_patch(
        g_bf["metadata"], g_bf["alignment"], bf_names, q4_meta, q4_align, q4_names, raw_fallbacks
    )
    kal_bytes = serialize_kal6(q4_gguf, sidecar, layout_patch)
    if verify:
        restored = restore_gguf(q4_gguf, kal_bytes, tier=4)
        if hashlib.sha256(restored).digest() != hashlib.sha256(bf16_gguf_bytes).digest():
            raise CodecError("End-to-end KAL6 GGUF SHA-256 verification failed!")
    return q4_gguf, kal_bytes

def _restore_kal6_legacy(q4_gguf_bytes, kal_bytes, tier=4):
    sidecar, layout_patch, g = deserialize_kal6(kal_bytes, q4_gguf_bytes)
    q4_names = [t["name"] for t in g["tensors"]]
    bf_meta, bf_align, bf_names, raw_fallbacks = _decode_layout_patch(
        layout_patch, g["metadata"], g["alignment"], q4_names
    )
    t_map = {t["name"]: t for t in g["tensors"]}

    out_map = {}
    for name, t in t_map.items():
        if name in sidecar and tier != 1:
            dims, raw = t["dims"], t["data"]
            N = math.prod(dims)
            d_f64, q4_signed = decode_ggml_q4_0_blocks(raw, N)
            d_rep = np.repeat(d_f64, 32)
            sc = sidecar[name]
            if tier == 2:
                r1, _, _, _ = _compute_safe_q12_bounds(d_rep, q4_signed, t2=sc["t2"], t3=sc["t3"])
                good_d = np.isfinite(d_rep) & (d_rep != 0.0)
                safe_d = np.where(good_d, d_rep, 0.0)
                lo4 = q4_signed.reshape(-1) * safe_d - 0.5 * np.abs(safe_d)
                w_q8 = lo4 + (r1 + 0.5) * (np.abs(safe_d) / 16.0)
                out_map[name] = {"name": name, "dims": dims, "type": GGML_TYPE_F32, "data": w_q8.astype(np.float32).tobytes()}
            elif tier == 3:
                _, _, lo12, hi12 = _compute_safe_q12_bounds(d_rep, q4_signed, t2=sc["t2"], t3=sc["t3"])
                w_q12 = (0.5 * (lo12 + hi12)).astype(np.float32)
                out_map[name] = {"name": name, "dims": dims, "type": GGML_TYPE_F32, "data": w_q12.tobytes()}
            elif tier == 4:
                _, _, lo12, hi12 = _compute_safe_q12_bounds(d_rep, q4_signed, t2=sc["t2"], t3=sc["t3"])
                u16_rec = decode_kal3(sc["t4"], lo12, hi12)
                out_map[name] = {"name": name, "dims": dims, "type": sc["orig_type"], "data": u16_rec.tobytes()}
            else:
                raise CodecError(f"Invalid tier={tier}")
        elif tier == 4 and name in raw_fallbacks:
            ot, od, odata = raw_fallbacks[name]
            out_map[name] = {"name": name, "dims": od, "type": ot, "data": odata}
        else:
            out_map[name] = t

    if tier == 4:
        for nm, (ot, od, odata) in raw_fallbacks.items():
            if nm not in out_map:
                out_map[nm] = {"name": nm, "dims": od, "type": ot, "data": odata}
        return write_gguf(bf_meta, [out_map[nm] for nm in bf_names], align=bf_align)
    elif tier in (2, 3):
        meta_out = [(k, mvt, 0 if k == "general.file_type" else v) for k, mvt, v in g["metadata"]]
        return write_gguf(meta_out, [out_map[nm] for nm in q4_names], align=g["alignment"])
    else:
        return write_gguf(g["metadata"], [out_map[nm] for nm in q4_names], align=g["alignment"])

def restore_gguf(q4_gguf_bytes, kal_bytes, tier=4):
    """Restore tier=1 (Q4_0), tier=2 (Q8_0), tier=3 (lossless Q11B/Q12H), or tier=4 (BF16) GGUF."""
    if len(kal_bytes) >= 4 and kal_bytes[:4] == KAL_SIDECAR_MAGIC:
        return _restore_kal6_legacy(q4_gguf_bytes, kal_bytes, tier=tier)

    base_mode, q12_pref, sidecar, layout_patch, g = deserialize_kal7(kal_bytes, q4_gguf_bytes)
    if base_mode != KAL7_BASE_Q4_0:
        raise CodecError(f"Expected Q4_0-based KAL7 (base_mode=1), got {base_mode}")
    q4_names = [t["name"] for t in g["tensors"]]
    bf_meta, bf_align, bf_names, raw_fallbacks = _decode_layout_patch(
        layout_patch, g["metadata"], g["alignment"], q4_names
    )
    t_map = {t["name"]: t for t in g["tensors"]}

    if tier == 1:
        return write_gguf(g["metadata"], [t_map[nm] for nm in q4_names], align=g["alignment"])

    if tier == 2:
        out_map = {}
        for name, t in t_map.items():
            if name in sidecar:
                dims = t["dims"]
                N = math.prod(dims)
                d4_f64, q4_signed = decode_ggml_q4_0_blocks(t["data"], N)
                q8_bytes = decode_kal_q4_to_q8(sidecar[name]["t_q8"], d4_f64, q4_signed)
                out_map[name] = {"name": name, "dims": dims, "type": GGML_TYPE_Q8_0, "data": q8_bytes}
            else:
                out_map[name] = t
        meta_q8 = [(k, mvt, LLAMA_FTYPE_Q8_0 if k == "general.file_type" else v) for k, mvt, v in g["metadata"]]
        return write_gguf(meta_q8, [out_map[nm] for nm in q4_names], align=g["alignment"])

    if tier not in (3, 4):
        raise CodecError(f"Invalid tier={tier} (choose 1=Q4_0, 2=Q8_0, 3=Q12(Q11B/Q12H), 4=BF16)")

    def _decode_from_q4(t, sc):
        N = math.prod(t["dims"])
        d4_f64, q4_signed = decode_ggml_q4_0_blocks(t["data"], N)
        q8_bytes = decode_kal_q4_to_q8(sc["t_q8"], d4_f64, q4_signed)
        d8_f64, q8_signed = decode_ggml_q8_0_blocks(q8_bytes, N)
        return decode_kal4(sc["t_bf16"], np.repeat(d8_f64, 32), q8_signed.reshape(-1))

    return _emit_q12_or_bf16_gguf(tier, bf_meta, bf_align, bf_names, q12_pref, sidecar, t_map, raw_fallbacks, _decode_from_q4)

# ==============================================================================
# Self-Test Suite & CLI
# ==============================================================================
def run_self_test():
    rng = np.random.default_rng(2026)
    def mk_bf(n):
        raw = np.where(rng.random(n) < 0.002, rng.normal(0, 0.16, n), rng.normal(0, 0.02, n)).astype(np.float32)
        return f32_to_bf16_u16_safe(raw).tobytes()

    all_u16 = np.arange(65536, dtype=np.uint16)
    with np.errstate(invalid="ignore"):
        f_all = bf16_u16_to_f32(all_u16).astype(np.float64)
    f_val = f_all[~np.isnan(f_all)]
    f_fin = np.sort(f_val[np.isfinite(f_val)])
    probe = np.concatenate([f_val, np.nextafter(f_val, -np.inf), np.nextafter(f_val, np.inf), 0.5 * (f_fin[:-1] + f_fin[1:])])
    assert np.all(bf16_u16_to_f32(f64_to_bf16_floor(probe)).astype(np.float64) <= probe)
    assert np.all(bf16_u16_to_f32(f64_to_bf16_ceil(probe)).astype(np.float64) >= probe)

    # 1. Verify Q12H (v2 shift-offset + v1 LUT + exceptions) and Q11B (2D & 3D MoE slice-wise)
    u_wide = np.frombuffer(mk_bf(64 * 256), dtype=np.uint16).copy()
    u_wide[:256] = (120 << 7) | (np.arange(256, dtype=np.uint16) & 0x7F)
    for k in range(19):
        u_wide[k] = ((100 + k) << 7) | (k & 0x7F)
    q12h_bytes = encode_ggml_q12h(u_wide)
    assert q12h_bytes is not None and np.array_equal(decode_ggml_q12h(q12h_bytes, len(u_wide)), u_wide)
    u_fail = u_wide.copy(); u_fail[19] = (121 << 7) | 1
    assert encode_ggml_q12h(u_fail) is None
    u_inf = u_wide.copy(); u_inf[0] = 0x7F80
    assert encode_ggml_q12h(u_inf) is None

    u_moe = np.frombuffer(mk_bf(256 * 8 * 3), dtype=np.uint16).copy()
    q11b_bytes = encode_ggml_q11b(u_moe, [256, 8, 3])
    assert q11b_bytes is not None and np.array_equal(decode_ggml_q11b(q11b_bytes, len(u_moe)), u_moe)
    u_ovf = np.full(256, (120 << 7), dtype=np.uint16); u_ovf[:10] = (90 << 7)
    assert encode_ggml_q11b(u_ovf, [256, 1]) is None
    print("[PASS] Q12H (v1 LUT+4exc & v2 shift) and Q11B (2D & 3D MoE slice-wise) bit-exact!")

    # 2. Verify full GGUF Q8_0 -> Q11B/Q12H -> BF16 progressive expansion (Step 1)
    w_q = mk_bf(256 * 128)
    w_moe = mk_bf(256 * 8 * 3)
    w_nasty = np.frombuffer(mk_bf(256 * 128), dtype=np.uint16).copy()
    w_nasty[:8] = np.array([0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0xFFFF, 0x4900, 0x0001], dtype=np.uint16)
    meta = [
        ("general.architecture", MVT_STRING, "llama"),
        ("general.file_type", MVT_UINT32, 32),
        ("llama.neg_zero", MVT_FLOAT32, -0.0),
        ("tokenizer.ggml.tokens", MVT_ARRAY, (MVT_STRING, ["<s>", "</s>", "test"])),
    ]
    orig = write_gguf(meta, [
        {"name": "blk.0.attn_norm.weight", "dims": [128], "type": GGML_TYPE_BF16, "data": mk_bf(128)},
        {"name": "blk.0.attn_q.weight", "dims": [256, 128], "type": GGML_TYPE_BF16, "data": w_q},
        {"name": "blk.0.ffn_gate_exps.weight", "dims": [256, 8, 3], "type": GGML_TYPE_BF16, "data": w_moe},
        {"name": "blk.0.ffn_down.weight", "dims": [256, 128], "type": GGML_TYPE_BF16, "data": w_nasty.tobytes()},
        {"name": "blk.0.aux_q4k", "dims": [256], "type": 12, "data": b"\x55" * 144},
    ], align=32)

    q8_g, kal7_q8 = quantize_q8_gguf(orig, q12_pref="auto", verify=True)
    g8_t2 = read_gguf(restore_q8_gguf(q8_g, kal7_q8, tier=2))
    g8_t3 = read_gguf(restore_q8_gguf(q8_g, kal7_q8, tier=3))
    assert g8_t2["tensors"][1]["type"] == GGML_TYPE_Q8_0
    assert g8_t3["tensors"][1]["type"] == GGML_TYPE_Q11B
    assert g8_t3["tensors"][2]["type"] == GGML_TYPE_Q11B
    assert g8_t3["tensors"][3]["type"] == GGML_TYPE_BF16
    q_weights = 256 * 128 + 256 * 8 * 3 + 256 * 128
    print(
        f"[PASS] Q8_0 -> Q11B/Q12H -> BF16 roundtrip SHA-256 exact! "
        f"Total Q8+KAL7 bpw = {8.50 + 8 * len(kal7_q8) / q_weights:.3f}"
    )

    # 3. Verify full GGUF Q4_0 -> Q8_0 -> Q11B/Q12H -> BF16 progressive expansion (Step 2)
    q4_g, kal7_q4 = quantize_gguf(orig, q12_pref="auto", verify=True)
    g4_t1 = read_gguf(restore_gguf(q4_g, kal7_q4, tier=1))
    g4_t2 = read_gguf(restore_gguf(q4_g, kal7_q4, tier=2))
    g4_t3 = read_gguf(restore_gguf(q4_g, kal7_q4, tier=3))
    assert g4_t1["tensors"][1]["type"] == GGML_TYPE_Q4_0
    assert g4_t2["tensors"][1]["type"] == GGML_TYPE_Q8_0
    assert g4_t2["tensors"][2]["type"] == GGML_TYPE_Q8_0
    assert g4_t3["tensors"][1]["type"] == GGML_TYPE_Q11B
    assert g4_t3["tensors"][2]["type"] == GGML_TYPE_Q11B
    assert g4_t3["tensors"][3]["type"] == GGML_TYPE_BF16
    print(
        f"[PASS] Q4_0 -> Q8_0 -> Q11B/Q12H -> BF16 roundtrip SHA-256 exact! "
        f"Total Q4+KAL7 bpw = {4.50 + 8 * len(kal7_q4) / q_weights:.3f} "
        f"(T1={g4_t1['tensors'][1]['type']}, T2={g4_t2['tensors'][1]['type']}, T3={g4_t3['tensors'][1]['type']})"
    )

    # 4. Verify --existing-q4 (promoted norm + mixed unquantized fallback + reordered + align=64 + -0.0 meta + imatrix shift)
    g_orig = read_gguf(orig)
    norm_f32 = bf16_u16_to_f32(np.frombuffer(g_orig["tensors"][0]["data"], dtype=np.uint16)).tobytes()
    q4_map = {t["name"]: t for t in read_gguf(q4_g)["tensors"]}
    # Simulate imatrix-perturbed q4 & scale on blk.0.attn_q.weight
    q4_mod_d = bytearray(q4_map["blk.0.attn_q.weight"]["data"])
    q4_mod_d[2] ^= 0x01  # perturb nibble (simulates imatrix q4 shift)
    q4_mod_d[0] ^= 0x04  # perturb d4 f16 scale
    llama_meta = meta + [("general.quantization_version", MVT_UINT32, 2), ("general.alignment", MVT_UINT32, 64)]
    llama_meta = [(k, t, LLAMA_FTYPE_Q4_0 if k == "general.file_type" else (+0.0 if k == "llama.neg_zero" else v)) for k, t, v in llama_meta]
    llama_q4 = write_gguf(llama_meta, [
        q4_map["blk.0.ffn_down.weight"],
        {"name": "blk.0.attn_norm.weight", "dims": [128], "type": GGML_TYPE_F32, "data": norm_f32},
        q4_map["blk.0.aux_q4k"],
        {"name": "blk.0.ffn_gate_exps.weight", "dims": [256, 8, 3], "type": GGML_TYPE_BF16, "data": w_moe},
        {"name": "blk.0.attn_q.weight", "dims": [256, 128], "type": GGML_TYPE_Q4_0, "data": bytes(q4_mod_d)},
    ], align=64)
    _, kal7_ex4 = quantize_gguf(orig, existing_q4_gguf_bytes=llama_q4, q12_pref="q12h", verify=True)
    g4_ex_t3 = read_gguf(restore_gguf(llama_q4, kal7_ex4, tier=3))
    assert g4_ex_t3["tensors"][1]["type"] == GGML_TYPE_Q12H
    print("[PASS] Existing llama-quantize Q4_0 (imatrix shift + promoted norm + mixed tensor + align=64) SHA-256 exact!")

    # 5. Direct Q12 pack/unpack and legacy KAL6 compatibility
    direct_q12 = pack_q12_gguf(orig, pref=Q12_PREF_AUTO, verify=True)
    assert hashlib.sha256(unpack_q12_gguf(direct_q12, orig_meta=g_orig["metadata"], orig_align=32)).digest() == hashlib.sha256(orig).digest()
    q4_leg, kal6_leg = _quantize_kal6_legacy(orig, verify=True)
    assert hashlib.sha256(restore_gguf(q4_leg, kal6_leg, tier=4)).digest() == hashlib.sha256(orig).digest()
    print("[PASS] Direct Q11B/Q12H packer & legacy KAL6 restore compatibility verified!")

    # 6. Security & tamper probes (KAL6, KAL7 Q4, KAL7 Q8, zip-bomb)
    for label, fn, arg0, blob in [
        ("KAL6", restore_gguf, q4_leg, kal6_leg),
        ("KAL7-Q4", restore_gguf, q4_g, kal7_q4),
        ("KAL7-Q8", restore_q8_gguf, q8_g, kal7_q8),
    ]:
        bad = bytearray(blob); bad[40] ^= 0x01
        try:
            fn(arg0, bytes(bad), tier=4)
            raise AssertionError(f"Tampered {label} should have failed")
        except CodecError:
            pass
    bomb = b"\x01" + zlib.compress(b"\x00" * (MAX_META_PATCH_BYTES + 1024), level=9)
    try:
        _decode_layout_patch(bomb, meta, 32, ["a"])
        raise AssertionError("Zip bomb should have failed")
    except CodecError:
        pass
    print("[PASS] Security & corruption probes (tampered KAL6/KAL7 + zip-bomb) caught cleanly!")

def main():
    p = argparse.ArgumentParser(description="Kaleidoscope GGUF (Q4_0 -> Q8_0 -> Q11B/Q12H -> lossless BF16)")
    p.add_argument("--self-test", action="store_true", help="Run built-in exhaustive verification suite")
    sub = p.add_subparsers(dest="cmd")

    pq12 = sub.add_parser("pack-q12", help="Pack BF16 GGUF directly into lossless Q11B/Q12H GGUF")
    pq12.add_argument("bf16_gguf", help="Input BF16 GGUF path")
    pq12.add_argument("-o", "--output", required=True, help="Output Q11B/Q12H GGUF path")
    pq12.add_argument("--q12-pref", choices=["auto", "q12h", "q11b"], default="auto", help="Preferred Q12 format")
    pq12.add_argument("--no-verify", action="store_true", help="Skip roundtrip verification")

    pq8 = sub.add_parser("quantize-q8", help="Quantize BF16 GGUF to Q8_0 GGUF + KAL7 sidecar")
    pq8.add_argument("bf16_gguf", help="Input BF16 GGUF path")
    pq8.add_argument("-o", "--out-q8", help="Output Q8_0 GGUF path (omitted if --existing-q8 is used)")
    pq8.add_argument("-k", "--out-kal", required=True, help="Output .kal7 sidecar path")
    pq8.add_argument("--existing-q8", help="Attach sidecar to an existing Q8_0 GGUF instead of creating a new one")
    pq8.add_argument("--q12-pref", choices=["auto", "q12h", "q11b"], default="auto", help="Preferred Tier-3 Q12 format")
    pq8.add_argument("--no-verify", action="store_true", help="Skip SHA-256 roundtrip verification")

    pr8 = sub.add_parser("restore-q8", help="Restore Q8_0/Q12(Q11B/Q12H)/BF16 GGUF from Q8_0 GGUF + KAL7 sidecar")
    pr8.add_argument("q8_gguf", help="Input Q8_0 GGUF path")
    pr8.add_argument("kal", help="Input .kal7 sidecar path")
    pr8.add_argument("-o", "--output", required=True, help="Output GGUF path")
    pr8.add_argument("--tier", type=int, choices=[2, 3, 4], default=4, help="2=Q8_0, 3=Q12(Q11B/Q12H), 4=Exact BF16")

    pq = sub.add_parser("quantize", help="Quantize BF16 GGUF to Q4_0 GGUF + KAL7 sidecar (Q4_0->Q8_0->Q11B/Q12H->BF16)")
    pq.add_argument("bf16_gguf", help="Input BF16 GGUF path")
    pq.add_argument("-o", "--out-q4", help="Output Q4_0 GGUF path (omitted if --existing-q4 is used)")
    pq.add_argument("-k", "--out-kal", required=True, help="Output .kal7 sidecar path")
    pq.add_argument("--existing-q4", help="Attach sidecar to an existing Q4_0 GGUF instead of creating a new one")
    pq.add_argument("--q12-pref", choices=["auto", "q12h", "q11b"], default="auto", help="Preferred Tier-3 Q12 format")
    pq.add_argument("--no-verify", action="store_true", help="Skip SHA-256 roundtrip verification")

    pr = sub.add_parser("restore", help="Restore Q4_0/Q8_0/Q12(Q11B/Q12H)/BF16 GGUF from Q4_0 GGUF + KAL7/KAL6 sidecar")
    pr.add_argument("q4_gguf", help="Input Q4_0 GGUF path")
    pr.add_argument("kal", help="Input .kal7 (or legacy .kal6) sidecar path")
    pr.add_argument("-o", "--output", required=True, help="Output GGUF path")
    pr.add_argument("--tier", type=int, choices=[1, 2, 3, 4], default=4, help="1=Q4_0, 2=Q8_0, 3=Q12(Q11B/Q12H), 4=Exact BF16")

    args = p.parse_args()
    if args.self_test:
        run_self_test()
        return

    if args.cmd == "pack-q12":
        with open(args.bf16_gguf, "rb") as f:
            bf_bytes = f.read()
        out_bytes = pack_q12_gguf(bf_bytes, pref=_parse_q12_pref(args.q12_pref), verify=not args.no_verify)
        with open(args.output, "wb") as f:
            f.write(out_bytes)
        print(f"Packed lossless Q12 GGUF ({len(out_bytes):,} bytes) -> {args.output}")

    elif args.cmd == "quantize-q8":
        with open(args.bf16_gguf, "rb") as f:
            bf_bytes = f.read()
        ex_bytes = None
        if args.existing_q8:
            with open(args.existing_q8, "rb") as f:
                ex_bytes = f.read()
        elif not args.out_q8:
            p.error("Provide either -o/--out-q8 or --existing-q8")
        q8_bytes, kal_bytes = quantize_q8_gguf(
            bf_bytes, existing_q8_gguf_bytes=ex_bytes, q12_pref=args.q12_pref, verify=not args.no_verify
        )
        if args.out_q8 and not args.existing_q8:
            with open(args.out_q8, "wb") as f:
                f.write(q8_bytes)
        with open(args.out_kal, "wb") as f:
            f.write(kal_bytes)
        print(
            f"Wrote KAL7 ({len(kal_bytes):,} bytes)"
            + (f" and Q8_0 GGUF ({len(q8_bytes):,} bytes)" if args.out_q8 and not args.existing_q8 else "")
        )

    elif args.cmd == "restore-q8":
        with open(args.q8_gguf, "rb") as f:
            q8_bytes = f.read()
        with open(args.kal, "rb") as f:
            kal_bytes = f.read()
        out_bytes = restore_q8_gguf(q8_bytes, kal_bytes, tier=args.tier)
        with open(args.output, "wb") as f:
            f.write(out_bytes)
        print(f"Restored tier {args.tier} GGUF ({len(out_bytes):,} bytes) -> {args.output}")

    elif args.cmd == "quantize":
        with open(args.bf16_gguf, "rb") as f:
            bf_bytes = f.read()
        ex_bytes = None
        if args.existing_q4:
            with open(args.existing_q4, "rb") as f:
                ex_bytes = f.read()
        elif not args.out_q4:
            p.error("Provide either -o/--out-q4 or --existing-q4")
        q4_bytes, kal_bytes = quantize_gguf(
            bf_bytes, existing_q4_gguf_bytes=ex_bytes, q12_pref=args.q12_pref, verify=not args.no_verify
        )
        if args.out_q4 and not args.existing_q4:
            with open(args.out_q4, "wb") as f:
                f.write(q4_bytes)
        with open(args.out_kal, "wb") as f:
            f.write(kal_bytes)
        print(
            f"Wrote KAL7 ({len(kal_bytes):,} bytes)"
            + (f" and Q4_0 GGUF ({len(q4_bytes):,} bytes)" if args.out_q4 and not args.existing_q4 else "")
        )

    elif args.cmd == "restore":
        with open(args.q4_gguf, "rb") as f:
            q4_bytes = f.read()
        with open(args.kal, "rb") as f:
            kal_bytes = f.read()
        out_bytes = restore_gguf(q4_bytes, kal_bytes, tier=args.tier)
        with open(args.output, "wb") as f:
            f.write(out_bytes)
        print(f"Restored tier {args.tier} GGUF ({len(out_bytes):,} bytes) -> {args.output}")
    else:
        p.print_help()
        sys.exit(1)

if __name__ == "__main__":
    main()
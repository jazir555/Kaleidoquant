#!/usr/bin/env python3
"""Streaming Kaleidoscope Q4_0 lossless quantization for very large GGUF files.

This driver keeps the exact KAL7/KQ48/KAL4 wire formats from
kaleidoscope_quant.py, but processes one tensor/chunk at a time and writes
output files incrementally.  The hot bitstream loops are compiled in
kaleido_accel.c (MSYS2 GCC).  No GPU is used.
"""

import argparse
import ctypes
import hashlib
import math
import os
import struct
import sys
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kaleidoscope_quant as k

_HERE = Path(__file__).resolve().parent
_DLL = _HERE / "kaleido_accel.dll"


def _load_lib():
    if sys.platform.startswith("win"):
        for cand in (r"C:\msys64\mingw64\bin", r"C:\msys64\usr\bin"):
            if os.path.isdir(cand):
                try:
                    os.add_dll_directory(cand)
                except OSError:
                    pass
    lib = None
    for _attempt in range(10):
        try:
            lib = ctypes.CDLL(str(_DLL))
            break
        except OSError:
            if _attempt == 9:
                raise
            time.sleep(0.5)
    vp = ctypes.c_void_p
    lib.bw_init.argtypes = [vp]
    lib.bw_set_buf.argtypes = [vp, vp, ctypes.c_size_t]
    lib.bw_len.restype = ctypes.c_size_t
    lib.bw_len.argtypes = [vp]
    lib.bw_finish.restype = ctypes.c_int
    lib.bw_finish.argtypes = [vp]
    lib.encode_kq48_chunk.restype = ctypes.c_int
    lib.encode_kq48_chunk.argtypes = [vp, vp, vp, vp, vp, vp, vp, ctypes.c_int64, ctypes.c_int64]
    lib.encode_kal4_chunk.restype = ctypes.c_int
    lib.encode_kal4_chunk.argtypes = [vp, vp, vp, vp, ctypes.c_int64, ctypes.c_int64]
    lib.br_init.argtypes = [vp]
    lib.br_set_buf.argtypes = [vp, vp, ctypes.c_size_t]
    lib.br_pos.restype = ctypes.c_size_t
    lib.br_pos.argtypes = [vp]
    lib.br_error.restype = ctypes.c_int
    lib.br_error.argtypes = [vp]
    lib.br_at_end.restype = ctypes.c_int
    lib.br_at_end.argtypes = [vp]
    lib.decode_kq48_chunk.restype = ctypes.c_int
    lib.decode_kq48_chunk.argtypes = [vp, vp, vp, vp, vp, vp, ctypes.c_int64, ctypes.c_int64]
    lib.decode_kq48_from_q4.restype = ctypes.c_int
    lib.decode_kq48_from_q4.argtypes = [vp, vp, vp, vp, ctypes.c_int64, ctypes.c_int64]
    lib.decode_kal4_chunk.restype = ctypes.c_int
    lib.decode_kal4_chunk.argtypes = [vp, vp, vp, vp, ctypes.c_int64, ctypes.c_int64]
    lib.quantize_q4q8_chunk.restype = ctypes.c_int
    lib.quantize_q4q8_chunk.argtypes = [vp, ctypes.c_int64, vp, vp, vp, vp]
    lib.quantize_q8_chunk.restype = ctypes.c_int
    lib.quantize_q8_chunk.argtypes = [vp, ctypes.c_int64, vp, vp]
    lib.encode_kq48_chunk_v2.restype = ctypes.c_int
    lib.encode_kq48_chunk_v2.argtypes = [vp, vp, vp, vp, vp, ctypes.c_int64, ctypes.c_int64]
    lib.q12h_encode_chunk.restype = ctypes.c_int
    lib.q12h_encode_chunk.argtypes = [vp, ctypes.c_int64, vp, vp]
    lib.q12h_decode_chunk.restype = ctypes.c_int
    lib.q12h_decode_chunk.argtypes = [vp, ctypes.c_int64, vp]
    lib.klsb_encode_chunk.restype = ctypes.c_int
    lib.klsb_encode_chunk.argtypes = [vp, vp, vp, ctypes.c_int64, vp, vp, vp, vp, vp, vp]
    try:
        lib.klsb_encode_chunk_v4.restype = ctypes.c_int
        lib.klsb_encode_chunk_v4.argtypes = [
            vp, vp, vp, ctypes.c_int64, ctypes.c_int64,
            vp, ctypes.c_int64, vp, vp, vp, vp,
        ]
    except AttributeError:
        pass
    try:
        lib.klsb_encode_chunk_v4_pool.restype = ctypes.c_int
        lib.klsb_encode_chunk_v4_pool.argtypes = [
            vp, vp, vp, ctypes.c_int64, ctypes.c_int64,
            vp, ctypes.c_int64, vp, vp, vp, vp,
        ]
    except AttributeError:
        pass
    return lib


def align_up(v, a):
    return ((v + a - 1) // a) * a


LIB = _load_lib()

KAL_HDR_FMT = "<4sBB16sII"
KAL_HDR_SIZE = 30
BLOB_HDR_FMT = "<4sQHI"
VP = ctypes.c_void_p


def _ptr(a):
    return a.ctypes.data_as(VP)


class BWState:
    def __init__(self):
        self.buf = ctypes.create_string_buffer(128)
        self.p = ctypes.addressof(self.buf)
        LIB.bw_init(self.p)


class BRState:
    def __init__(self):
        self.buf = ctypes.create_string_buffer(128)
        self.p = ctypes.addressof(self.buf)
        LIB.br_init(self.p)


# --------------------------------------------------------------------------
# GGUF header streaming helpers
# --------------------------------------------------------------------------

def read_gguf_header(f):
    magic = k._read_exact(f, 4)
    if magic != k.GGUF_MAGIC:
        raise k.CodecError("Bad GGUF magic")
    version, ntensors, nmeta = struct.unpack("<IQQ", k._read_exact(f, 20))
    if version != 3:
        raise k.CodecError(f"Only GGUF v3 is supported, got v{version}")
    meta = []
    meta_dict = {}
    for _ in range(nmeta):
        key = k._read_str(f)
        (et,) = struct.unpack("<I", k._read_exact(f, 4))
        v = k._read_mv(f, et)
        meta.append((key, et, v))
        meta_dict[key] = v
    infos_raw = []
    for _ in range(ntensors):
        name = k._read_str(f)
        (nd,) = struct.unpack("<I", k._read_exact(f, 4))
        if not (1 <= nd <= 8):
            raise k.CodecError(f"Invalid n_dims={nd}")
        dims = list(struct.unpack(f"<{nd}Q", k._read_exact(f, 8 * nd)))
        ttype, offset = struct.unpack("<IQ", k._read_exact(f, 12))
        infos_raw.append({"name": name, "dims": dims, "type": ttype, "offset": offset})
    align = int(meta_dict.get("general.alignment", 32))
    header_end = f.tell()
    data_start = align_up(header_end, align)
    infos = []
    for info in infos_raw:
        nbytes = k.ggml_nbytes(info["type"], info["dims"])
        infos.append({**info, "nbytes": nbytes})
    return {
        "version": version,
        "meta": meta,
        "meta_dict": meta_dict,
        "align": align,
        "infos": infos,
        "data_start": data_start,
        "header_end": header_end,
    }


def serialize_header(meta, infos, align):
    import io

    buf = io.BytesIO()
    buf.write(k.GGUF_MAGIC)
    buf.write(struct.pack("<IQQ", 3, len(infos), len(meta)))
    for key, et, v in meta:
        k._write_str(buf, key)
        buf.write(struct.pack("<I", et))
        k._write_mv(buf, et, v)
    for t in infos:
        k._write_str(buf, t["name"])
        dims = list(t["dims"])
        buf.write(struct.pack("<I", len(dims)))
        buf.write(struct.pack(f"<{len(dims)}Q", *dims))
        buf.write(struct.pack("<IQ", t["type"], t.get("offset", 0)))
    return buf.getvalue()


def aligned_offsets(infos, align):
    offsets = []
    cur = 0
    for t in infos:
        off = align_up(cur, align)
        offsets.append(off)
        cur = off + ggml_nbytes_sp(t)
    return offsets


def ggml_nbytes_sp(t):
    # t may be an output-info dict with explicit out_nbytes.
    if "out_nbytes" in t:
        return int(t["out_nbytes"])
    return k.ggml_nbytes(t["type"], t["dims"])


def read_exact_into(f, n):
    data = f.read(n)
    if len(data) != n:
        raise k.CodecError(f"Unexpected EOF: wanted {n} bytes, got {len(data)}")
    return data


def pred_bits(d4_f64):
    d4 = np.asarray(d4_f64, dtype=np.float64).reshape(-1)
    out = np.zeros(d4.size, dtype=np.uint16)
    valid = np.isfinite(d4) & (d4 > 0)
    if np.any(valid):
        vals = np.minimum(d4[valid] * (7.0 / 127.0), 65504.0)
        out[valid] = vals.astype(np.float16).view(np.uint16)
    return out


def pack_q4(d_f16, q):
    out = np.empty(len(d_f16), dtype=k._Q4_0_DTYPE)
    u = (np.asarray(q, dtype=np.int32) + 8).astype(np.uint8)
    out["d"] = d_f16
    out["qs"] = (u[:, :16] & 0xF) | ((u[:, 16:] & 0xF) << 4)
    return out.tobytes()


def pack_q8(d_f16, q):
    out = np.empty(len(d_f16), dtype=k._Q8_0_DTYPE)
    out["d"] = d_f16
    out["qs"] = np.asarray(q).astype(np.int8)
    return out.tobytes()


def pack_q4_from_bits(d4bits, q4flat):
    out = np.empty(len(d4bits), dtype=k._Q4_0_DTYPE)
    u = (np.asarray(q4flat, dtype=np.int32).reshape(-1, 32) + 8).astype(np.uint8)
    out["d"] = np.asarray(d4bits, dtype=np.uint16).view("<f2")
    out["qs"] = (u[:, :16] & 0xF) | ((u[:, 16:] & 0xF) << 4)
    return out.tobytes()


def pack_q8_from_bits(d8bits, q8flat):
    out = np.empty(len(d8bits), dtype=k._Q8_0_DTYPE)
    out["d"] = np.asarray(d8bits, dtype=np.uint16).view("<f2")
    out["qs"] = np.asarray(q8flat, dtype=np.int32).reshape(-1, 32).astype(np.int8)
    return out.tobytes()


def is_eligible(info):
    return (
        info["type"] == k.GGML_TYPE_BF16
        and len(info["dims"]) >= 2
        and info["dims"][0] % 32 == 0
    )


def binding_update_name(h, name, ttype, dims):
    name_b = name.encode("utf-8")
    h.update(name_b)
    h.update(struct.pack("<II", ttype, len(dims)))
    h.update(struct.pack(f"<{len(dims)}Q", *dims))


# --------------------------------------------------------------------------
# Streaming quantize
# --------------------------------------------------------------------------

def _patch_blob(kal, container_pos, blob_pos, body_pos, body_len, magic, n, crc_payload):
    header = struct.pack(BLOB_HDR_FMT,
                         magic, n, 256, crc_payload)
    # The two blob header formats are identical except for the magic bytes.
    kal.seek(blob_pos)
    kal.write(header)
    crc = zlib.crc32(header)
    kal.seek(body_pos)
    remaining = body_len
    while remaining > 0:
        chunk = kal.read(min(8 << 20, remaining))
        if not chunk:
            raise k.CodecError("Unexpected EOF while CRC-ing sidecar blob")
        crc = zlib.crc32(chunk, crc)
        remaining -= len(chunk)
    blob_len = 18 + body_len
    kal.seek(container_pos)
    kal.write(struct.pack("<II", blob_len, crc & 0xFFFFFFFF))
    kal.seek(blob_pos + blob_len)
    return blob_len


def quantize_streaming(bf16_path, q4_path, kal_path, chunk_elems=1 << 20, segment_elems=1 << 29):
    if chunk_elems % 256 != 0:
        raise ValueError("chunk_elems must be a multiple of 256")
    if segment_elems % 256 != 0:
        raise ValueError("segment_elems must be a multiple of 256")
    t0 = time.time()
    with open(bf16_path, "rb", buffering=0) as fin:
        hdr = read_gguf_header(fin)
        align = hdr["align"]
        meta = hdr["meta"]
        infos = hdr["infos"]
        in_data_start = hdr["data_start"]

        out_infos = []
        eligible_flags = []
        for info in infos:
            elig = is_eligible(info)
            eligible_flags.append(elig)
            if elig:
                out_infos.append({
                    "name": info["name"], "dims": list(info["dims"]),
                    "type": k.GGML_TYPE_Q4_0,
                    "out_nbytes": k.ggml_nbytes(k.GGML_TYPE_Q4_0, info["dims"]),
                })
            else:
                out_infos.append({
                    "name": info["name"], "dims": list(info["dims"]),
                    "type": info["type"], "out_nbytes": info["nbytes"],
                })

        base_meta = [
            (key, et, k.LLAMA_FTYPE_Q4_0 if key == "general.file_type" else v)
            for key, et, v in meta
        ]
        # Header length is independent of offset values (fixed-width fields).
        dummy = [dict(t, offset=0) for t in out_infos]
        header_len = len(serialize_header(base_meta, dummy, align))
        data_start = align_up(header_len, align)
        offsets = aligned_offsets(out_infos, align)
        for t, off in zip(out_infos, offsets):
            t["offset"] = off

        layout_patch = k._encode_layout_patch(
            meta, align, [t["name"] for t in infos],
            base_meta, align, [t["name"] for t in out_infos], {},
        )
        entry_count = int(sum(
            (int(math.prod(t["dims"])) + segment_elems - 1) // segment_elems
            for t, elig in zip(infos, eligible_flags) if elig
        ))

        binding = hashlib.sha256()
        q4out = open(q4_path, "w+b", buffering=0)
        kal = open(kal_path, "w+b", buffering=0)
        try:
            # Q4 GGUF header.
            q4out.write(serialize_header(base_meta, out_infos, align))
            pad = data_start - q4out.tell()
            if pad > 0:
                q4out.write(b"\x00" * pad)

            # KAL7 header placeholder + layout patch.
            kal.write(b"\x00" * KAL_HDR_SIZE)
            kal.write(layout_patch)
            kal_body_end = kal.tell()

            for idx, info in enumerate(infos):
                out = out_infos[idx]
                name = info["name"]
                dims = info["dims"]
                out_nbytes = int(out["out_nbytes"])
                binding_update_name(binding, name, out["type"], dims)
                q4out.seek(data_start + out["offset"])

                if eligible_flags[idx]:
                    n_total = int(math.prod(dims))
                    in_off = in_data_start + info["offset"]
                    seg_count = (n_total + segment_elems - 1) // segment_elems
                    for seg_idx in range(seg_count):
                        seg_start = seg_idx * segment_elems
                        n = min(segment_elems, n_total - seg_start)
                        entry_name = name if seg_count == 1 else f"{name}#{seg_idx}"
                        name_b = entry_name.encode("utf-8")
                        kal.seek(kal_body_end)
                        kal.write(struct.pack("<HI", len(name_b), info["type"]))
                        kal.write(name_b)

                        # ---- Pass 1: Q4 base + KQ48 (Q4 -> exact Q8) ----
                        cpos = kal.tell(); kal.write(b"\x00" * 8)
                        bpos = kal.tell(); kal.write(b"\x00" * 18)
                        body_pos = kal.tell()
                        crc_q8 = 0
                        bw = BWState()
                        fin.seek(in_off + seg_start * 2)
                        for s in range(0, n, chunk_elems):
                            m = min(chunk_elems, n - s)
                            data = read_exact_into(fin, m * 2)
                            u16 = np.ascontiguousarray(np.frombuffer(data, dtype=np.uint16))
                            nb = m // 32
                            d4bits = np.empty(nb, dtype=np.uint16)
                            q4flat = np.empty(m, dtype=np.int32)
                            d8bits = np.empty(nb, dtype=np.uint16)
                            q8flat = np.empty(m, dtype=np.int32)
                            rc = LIB.quantize_q4q8_chunk(
                                _ptr(u16), m, _ptr(d4bits), _ptr(q4flat), _ptr(d8bits), _ptr(q8flat)
                            )
                            if rc != 0:
                                raise k.CodecError(f"C Q4/Q8 quantize failed for tensor {name!r}")
                            q4bytes = pack_q4_from_bits(d4bits, q4flat)
                            q4out.write(q4bytes)
                            binding.update(q4bytes)
                            q8bytes = pack_q8_from_bits(d8bits, q8flat)
                            crc_q8 = zlib.crc32(q8bytes, crc_q8)
                            cap = 8 * m + 4096
                            buf = np.empty(cap, dtype=np.uint8)
                            LIB.bw_set_buf(bw.p, _ptr(buf), cap)
                            rc = LIB.encode_kq48_chunk_v2(
                                bw.p, _ptr(d4bits), _ptr(q4flat), _ptr(d8bits), _ptr(q8flat), m, 256,
                            )
                            if rc != 0:
                                raise k.CodecError(f"KQ48 C encode failed for tensor {name!r}")
                            if s + m < n:
                                kal.write(buf[: LIB.bw_len(bw.p)].tobytes())
                            else:
                                total = LIB.bw_finish(bw.p)
                                if total < 0:
                                    raise k.CodecError(f"KQ48 C finish failed for tensor {name!r}")
                                kal.write(buf[:total].tobytes())
                        body_len = kal.tell() - body_pos
                        if body_len + 18 > 0xFFFFFFFF:
                            raise k.CodecError(f"KQ48 blob too large for KAL7 entry: {name!r} segment {seg_idx}")
                        _patch_blob(kal, cpos, bpos, body_pos, body_len, k.KQ48_HEADER_MAGIC, n, crc_q8 & 0xFFFFFFFF)
                        kal_body_end = kal.tell()

                        # ---- Pass 2: KAL4 (Q8 -> exact BF16) ----
                        cpos = kal.tell(); kal.write(b"\x00" * 8)
                        bpos = kal.tell(); kal.write(b"\x00" * 18)
                        body_pos = kal.tell()
                        crc_u16 = 0
                        bw = BWState()
                        fin.seek(in_off + seg_start * 2)
                        for s in range(0, n, chunk_elems):
                            m = min(chunk_elems, n - s)
                            data = read_exact_into(fin, m * 2)
                            crc_u16 = zlib.crc32(data, crc_u16)
                            u16 = np.ascontiguousarray(np.frombuffer(data, dtype=np.uint16))
                            d8bits = np.empty(m // 32, dtype=np.uint16)
                            q8flat = np.empty(m, dtype=np.int32)
                            rc = LIB.quantize_q8_chunk(_ptr(u16), m, _ptr(d8bits), _ptr(q8flat))
                            if rc != 0:
                                raise k.CodecError(f"C Q8 quantize failed for tensor {name!r}")
                            cap = 8 * m + 4096
                            buf = np.empty(cap, dtype=np.uint8)
                            LIB.bw_set_buf(bw.p, _ptr(buf), cap)
                            rc = LIB.encode_kal4_chunk(bw.p, _ptr(u16), _ptr(d8bits), _ptr(q8flat), m, 256)
                            if rc != 0:
                                raise k.CodecError(f"KAL4 C encode failed for tensor {name!r}")
                            if s + m < n:
                                kal.write(buf[: LIB.bw_len(bw.p)].tobytes())
                            else:
                                total = LIB.bw_finish(bw.p)
                                if total < 0:
                                    raise k.CodecError(f"KAL4 C finish failed for tensor {name!r}")
                                kal.write(buf[:total].tobytes())
                        body_len = kal.tell() - body_pos
                        if body_len + 18 > 0xFFFFFFFF:
                            raise k.CodecError(f"KAL4 blob too large for KAL7 entry: {name!r} segment {seg_idx}")
                        _patch_blob(kal, cpos, bpos, body_pos, body_len, k.KAL4_HEADER_MAGIC, n, crc_u16 & 0xFFFFFFFF)
                        kal_body_end = kal.tell()
                else:
                    # Verbatim copy for ineligible tensors.
                    nbytes = int(info["nbytes"])
                    fin.seek(in_data_start + info["offset"])
                    remaining = nbytes
                    while remaining > 0:
                        take = min(8 << 20, remaining)
                        data = read_exact_into(fin, take)
                        q4out.write(data)
                        binding.update(data)
                        remaining -= take

                pad_len = align_up(out_nbytes, align) - out_nbytes
                if pad_len > 0:
                    q4out.write(b"\x00" * pad_len)
                if (idx + 1) % 25 == 0 or idx + 1 == len(infos):
                    print(f"[stream] quantized tensor {idx + 1}/{len(infos)} ({name}) "
                          f"elapsed={time.time() - t0:.1f}s", flush=True)

            # Sidecar header with the streaming binding digest.
            kal.seek(0)
            kal.write(struct.pack(
                KAL_HDR_FMT, k.KAL7_SIDECAR_MAGIC, k.KAL7_BASE_Q4_0, k.Q12_PREF_AUTO,
                binding.digest()[:16], len(layout_patch), entry_count,
            ))
            # Whole-file SHA-256 trailer over the body written so far.
            sha = hashlib.sha256()
            kal.seek(0)
            remaining = kal_body_end
            while remaining > 0:
                chunk = kal.read(min(8 << 20, remaining))
                if not chunk:
                    raise k.CodecError("Unexpected EOF hashing sidecar")
                sha.update(chunk)
                remaining -= len(chunk)
            kal.seek(kal_body_end)
            kal.write(sha.digest())
            kal.truncate(kal_body_end + 32)
        finally:
            q4out.close()
            kal.close()
    elapsed = time.time() - t0
    q4_size = os.path.getsize(q4_path)
    kal_size = os.path.getsize(kal_path)
    print(f"[PASS] streaming quantize wrote Q4_0 GGUF ({q4_size:,} bytes) and KAL7 sidecar "
          f"({kal_size:,} bytes) in {elapsed:.1f}s")
    return {"q4_size": q4_size, "kal_size": kal_size, "elapsed": elapsed}


# --------------------------------------------------------------------------
# Structural bounce sidecar (.klsb) — fixed-stride, bit-exact, integer-only
# --------------------------------------------------------------------------

_KLSB_MAGIC = b"KLSB"
_KLSB_VERSION = 1
_KLSB_VERSION_V2 = 2
_KLSB_VERSION_V3 = 3
_KLSB_VERSION_V4 = 4
_KLSB_VERSION_V5 = 5
_KLSB_BLOCK = 256
_KLSB_HDR = struct.Struct("<4sIIQ")
# v5 = v4 records unchanged, plus an exact-restore metadata block between the
# header and the tensor entries: q4 binding SHA-256, original BF16 file
# SHA-256, raw original GGUF header bytes, non-zero pad-run manifest, original
# file size.  A whole-sidecar SHA-256 trailer (KAL7-style) is appended at EOF.
_KLSB_HDR_V5 = struct.Struct("<4sIIQ32s32sQQQQII")
_KLSB_V4_FLAG_BITMAP = 1
_KLSB_V4_FLAG_COMPACT_POOL = 2
_KLSB_COMPACT_POOL_HDR = 3
_KLSB_VERSION_V6 = 6
_KLSB_V6_FLAG_QWIDTH = 4
# v6: v4 q0-derived records with the escape pool always compact and the lo
# offsets bit-packed at per-q widths (index q+8). Mirrors the single source in
# RustingStrata/build.rs (generated into klsb.rs V6_QWIDTH + kernels.cu substitution);
# drift is caught by byte-identical Rust/Python builds. Widths are measured maxima:
# max offset by q is symmetric (18/33/39/46/56/72/102/212 for |q|=7..1) on
# production tensors; any element exceeding its class width becomes an
# exception escape instead, so correctness never depends on this table.
_KLSB_V6_QWIDTH = np.array(
    [8, 6, 6, 6, 6, 7, 7, 8, 8, 8, 7, 7, 6, 6, 6, 5], dtype=np.int64)


def _bf16_floor_f32bits(u):
    u = np.ascontiguousarray(u, dtype=np.uint32)
    sign = u & np.uint32(0x80000000)
    mag = u & np.uint32(0x7FFFFFFF)
    has_frac = (mag & np.uint32(0x0000FFFF)) != 0
    bump = np.where((sign != 0) & has_frac, np.uint32(0x10000), np.uint32(0))
    return ((mag & np.uint32(0xFFFF0000)) + bump) | sign


def _bf16_ceil_f32bits(u):
    u = np.ascontiguousarray(u, dtype=np.uint32)
    sign = u & np.uint32(0x80000000)
    mag = u & np.uint32(0x7FFFFFFF)
    has_frac = (mag & np.uint32(0x0000FFFF)) != 0
    bump = np.where((sign == 0) & has_frac, np.uint32(0x10000), np.uint32(0))
    return ((mag & np.uint32(0xFFFF0000)) + bump) | sign


def _klsb_parse_q4(q4b, m):
    nb = m // 32
    raw = np.frombuffer(q4b, dtype=np.uint8).reshape(nb, 18)
    d4bits = raw[:, :2].copy().view('<u2').reshape(nb)
    qs = raw[:, 2:18]
    q = np.empty((nb, 32), dtype=np.int32)
    q[:, :16] = (qs & 0x0F).astype(np.int32) - 8
    q[:, 16:] = (qs >> 4).astype(np.int32) - 8
    return d4bits, q.reshape(-1)


def _klsb_bounds(d4bits, q4flat):
    d = d4bits.view('<f2').astype(np.float32)
    d32 = np.repeat(d, 32)
    q = q4flat.astype(np.float32)
    lo = (q - np.float32(0.5)) * d32
    hi = (q + np.float32(0.5)) * d32
    llb = (_bf16_ceil_f32bits(lo.view(np.uint32)) >> 16).astype(np.uint16)
    lhb = (_bf16_floor_f32bits(hi.view(np.uint32)) >> 16).astype(np.uint16)
    return k.bf16_to_lex(llb), k.bf16_to_lex(lhb)


def _klsb_encode_chunk_c(u16, d4bits, q4flat):
    m = u16.size
    lo_b = np.empty(m, dtype=np.uint8)
    nb = m // 256
    bitmap = np.zeros((nb, 32), dtype=np.uint8)
    cnts = np.empty(nb, dtype=np.int64)
    pool = np.empty(2 * m, dtype=np.uint8)
    esc = ctypes.c_int64(0)
    oow = ctypes.c_int64(0)
    rc = LIB.klsb_encode_chunk(
        _ptr(np.ascontiguousarray(u16)), _ptr(np.ascontiguousarray(d4bits)),
        _ptr(np.ascontiguousarray(q4flat)), m,
        _ptr(lo_b), _ptr(bitmap), _ptr(cnts), _ptr(pool),
        ctypes.byref(esc), ctypes.byref(oow))
    if rc != 0:
        raise k.CodecError(f"KLSB C encode failed rc={rc}")
    hi_b = pool[: 2 * int(esc.value)].tobytes()
    return lo_b, bitmap, cnts, hi_b, int(oow.value)


def _klsb_encode_chunk(u16, d4bits, q4flat):
    # The v4 symbol marks an up-to-date accelerator that also fixes v2 lex deltas;
    # stale DLLs (pre-v3 experimental bits-space encoder) fall back to numpy.
    if hasattr(LIB, "klsb_encode_chunk_v4"):
        try:
            return _klsb_encode_chunk_c(u16, d4bits, q4flat)
        except (AttributeError, OSError):
            pass
    return _klsb_encode_chunk_np(u16, d4bits, q4flat)


def _klsb_encode_chunk_np(u16, d4bits, q4flat):
    if np.any(d4bits & 0x8000):
        raise k.CodecError("KLSB: negative d4 scale")
    if np.any(((d4bits >> 10) & 0x1F) == 0x1F):
        raise k.CodecError("KLSB: non-finite d4 scale")
    ll, lh = _klsb_bounds(d4bits, q4flat)
    lw = k.bf16_to_lex(u16)
    off = (lw - ll).astype(np.int32)
    lo_b = (off & 0xFF).astype(np.uint8)
    # Escape = absolute BF16 u16 in the pool (Q12H eval[] pattern). Covers
    # both wide offsets (off > 255) and the rare out-of-window elements caused
    # by fp16-rounded d4 shifting the lex window by a few units.
    esc = (off < 0) | (off > 255)
    n_oow = int(((lw < ll) | (lw > lh)).sum())
    bitmap = np.packbits(esc.reshape(-1, _KLSB_BLOCK), axis=1)
    cnts = esc.reshape(-1, _KLSB_BLOCK).sum(axis=1)
    hi_b = u16[esc].astype('<u2').tobytes() if bool(esc.any()) else b""
    return lo_b, bitmap, cnts, hi_b, n_oow


def _klsb_compact_pool_bytes(vals):
    vals = np.ascontiguousarray(vals, dtype='<u2').reshape(-1)
    n = int(vals.size)
    if n == 0:
        return b""
    hi = ((vals >> 8) & np.uint16(0x7f)).astype(np.uint32)
    base = int(hi.min())
    mx = int(hi.max())
    width = 0 if mx == base else (mx - base).bit_length()
    header = (n & 0x1ff) | ((width & 7) << 9) | ((base & 0x7f) << 12)
    signs = ((vals >> 15) & np.uint16(1)).astype(np.uint8)
    sign_b = np.packbits(signs, bitorder='little').tobytes()
    if width:
        deltas = (hi - np.uint32(base)).astype(np.uint32)
        bits = ((deltas[:, None] >> np.arange(width, dtype=np.uint32)) & 1).astype(np.uint8).reshape(-1)
        hi_b = np.packbits(bits, bitorder='little').tobytes()
    else:
        hi_b = b""
    low_b = (vals & np.uint16(0xff)).astype(np.uint8).tobytes()
    return header.to_bytes(3, "little") + sign_b + hi_b + low_b


def _klsb_encode_chunk_v4_c(u16, d4bits, q4flat, m_real, compact_pool=False):
    m = int(u16.size)
    nb = m // 256
    rec_cap = nb * 800
    rec_out = np.empty(rec_cap, dtype=np.uint8)
    rec_sizes = np.empty(nb, dtype=np.int64)
    out_rec_bytes = ctypes.c_int64(0)
    out_oow = ctypes.c_int64(0)
    out_exc = ctypes.c_int64(0)
    u16c = np.ascontiguousarray(u16, dtype=np.uint16)
    d4c = np.ascontiguousarray(d4bits, dtype=np.uint16)
    q4c = np.ascontiguousarray(q4flat, dtype=np.int32)
    fn = LIB.klsb_encode_chunk_v4_pool if compact_pool else LIB.klsb_encode_chunk_v4
    rc = fn(
        _ptr(u16c), _ptr(d4c), _ptr(q4c), m, int(m_real),
        _ptr(rec_out), rec_cap, _ptr(rec_sizes), ctypes.byref(out_rec_bytes),
        ctypes.byref(out_oow), ctypes.byref(out_exc))
    if rc != 0:
        raise k.CodecError(f"KLSB v4 C encode failed rc={rc}")
    nbytes = int(out_rec_bytes.value)
    return rec_out[:nbytes].tobytes(), rec_sizes, int(out_oow.value), int(out_exc.value)


def _klsb_encode_chunk_v4_np(u16, d4bits, q4flat, m_real, compact_pool=False):
    m = int(u16.size)
    nb = m // 256
    if m % 256 != 0 or m_real % 32 != 0 or m_real > m:
        raise k.CodecError("KLSB v4: invalid chunk dimensions")
    if np.any(d4bits[: m_real // 32] & 0x8000):
        raise k.CodecError("KLSB: negative d4 scale")
    if np.any(((d4bits[: m_real // 32] >> 10) & 0x1F) == 0x1F):
        raise k.CodecError("KLSB: non-finite d4 scale")
    valid = np.arange(m, dtype=np.int64) < int(m_real)
    ll, lh = _klsb_bounds(d4bits, q4flat)
    d32 = np.repeat(d4bits.view('<f2').astype(np.float32), 32)
    lo_f = (q4flat.astype(np.float32) - np.float32(0.5)) * d32
    anchor_bits = (_bf16_ceil_f32bits(lo_f.view(np.uint32)) >> 16).astype(np.uint16)
    lw = k.bf16_to_lex(u16)
    off = (lw - ll).astype(np.int32)
    q0 = (q4flat == 0) & valid
    out_of_range = (off < 0) | (off > 255)
    cross = ((anchor_bits & np.uint16(0x8000)) != 0) & (off >= 0) & (
        off.astype(np.int64) > (anchor_bits & np.uint16(0x7fff)).astype(np.int64))
    exc = (~q0) & valid & (out_of_range | cross)
    esc = q0 | exc
    n_oow = int((((lw < ll) | (lw > lh)) & valid).sum())
    lo_full = np.zeros(m, dtype=np.uint8)
    real_non = (~esc) & valid
    lo_full[real_non] = (off[real_non] & 0xFF).astype(np.uint8)
    esc2 = esc.reshape(nb, 256)
    exc2 = exc.reshape(nb, 256)
    q0c = q0.reshape(nb, 256).sum(axis=1).astype(np.int64)
    excc = exc2.sum(axis=1).astype(np.int64)
    nesc = q0c + excc
    rec_sizes = 256 + q0c + 2 * excc
    starts = np.concatenate(([0], np.cumsum(rec_sizes)[:-1])).astype(np.int64)
    out = np.empty(int(rec_sizes.sum()), dtype=np.uint8)
    if int(excc.sum()):
        erows, ecols = np.nonzero(exc2)
        erank = np.arange(erows.size, dtype=np.int64) - np.repeat(np.cumsum(excc) - excc, excc)
        out[starts[erows] + erank] = ecols.astype(np.uint8)
    sel = ~esc2
    losizes = (256 - nesc).astype(np.int64)
    rrows, rcols = np.nonzero(sel)
    if rrows.size:
        lrank = np.arange(rrows.size, dtype=np.int64) - np.repeat(np.cumsum(losizes) - losizes, losizes)
        lo_vals = lo_full.reshape(nb, 256)[sel]
        out[starts[rrows] + excc[rrows] + lrank] = lo_vals
    if int(nesc.sum()):
        u2 = u16.reshape(nb, 256)
        vals = u2[esc2]
        pbase = np.repeat((starts + 256 - q0c).astype(np.int64), nesc)
        prank = np.arange(vals.size, dtype=np.int64) - np.repeat(np.cumsum(nesc) - nesc, nesc)
        pb = pbase + 2 * prank
        out[pb] = (vals & 0xFF).astype(np.uint8)
        out[pb + 1] = (vals >> 8).astype(np.uint8)
    if not compact_pool:
        return out.tobytes(), rec_sizes, n_oow, int(excc.sum())
    # Repack each q0 record's raw pool into the compact per-block pool payload.
    new_sizes = np.empty(nb, dtype=np.int64)
    new_starts = np.empty(nb, dtype=np.int64)
    parts = []
    pos = 0
    u2 = u16.reshape(nb, 256)
    for b in range(nb):
        raw_st = int(starts[b])
        prefix_len = 256 - int(q0c[b])
        new_starts[b] = pos
        prefix = out[raw_st:raw_st + prefix_len].tobytes()
        if int(nesc[b]):
            vals = u2[b][esc2[b]]
            payload = _klsb_compact_pool_bytes(vals)
        else:
            payload = b""
        parts.append(prefix)
        parts.append(payload)
        blen = prefix_len + len(payload)
        new_sizes[b] = blen
        pos += blen
    return b"".join(parts), new_sizes, n_oow, int(excc.sum())


def _klsb_encode_chunk_v4(u16, d4bits, q4flat, m_real, compact_pool=False):
    if hasattr(LIB, "klsb_encode_chunk_v4"):
        try:
            if not compact_pool or hasattr(LIB, "klsb_encode_chunk_v4_pool"):
                return _klsb_encode_chunk_v4_c(u16, d4bits, q4flat, m_real, compact_pool)
        except (AttributeError, OSError):
            pass
    return _klsb_encode_chunk_v4_np(u16, d4bits, q4flat, m_real, compact_pool)


def _klsb_pack_lo_block(vals, widths):
    """LSB-first bit-pack of lo offsets at per-element widths (<=8)."""
    vals = np.asarray(vals, dtype=np.int64)
    widths = np.asarray(widths, dtype=np.int64)
    total = int(widths.sum())
    if total == 0:
        return b""
    bits = np.zeros(total, dtype=np.uint8)
    starts = np.cumsum(widths) - widths
    bitpos = np.arange(8, dtype=np.int64)[None, :]
    pos = starts[:, None] + bitpos
    mask = bitpos < widths[:, None]
    bitvals = ((vals[:, None] >> bitpos) & 1).astype(np.uint8)
    bits[pos[mask]] = bitvals[mask]
    return np.packbits(bits, bitorder='little').tobytes()


def _klsb_encode_chunk_v6_np(u16, d4bits, q4flat, m_real):
    """v6 chunk encoder (numpy): records are
    [nexc u16 LE][exc_pos bytes][lo bit-packed][compact pool payload].
    Escapes = q==0 plus exceptions (out-of-range / anchor-cross / lo offset
    exceeding its per-q width). Returns (recs, rec_sizes, n_oow, nesc_total)."""
    m = int(u16.size)
    nb = m // 256
    if m % 256 != 0 or m_real % 32 != 0 or m_real > m:
        raise k.CodecError("KLSB v6: invalid chunk dimensions")
    if np.any(d4bits[: m_real // 32] & 0x8000):
        raise k.CodecError("KLSB: negative d4 scale")
    if np.any(((d4bits[: m_real // 32] >> 10) & 0x1F) == 0x1F):
        raise k.CodecError("KLSB: non-finite d4 scale")
    valid = np.arange(m, dtype=np.int64) < int(m_real)
    ll, lh = _klsb_bounds(d4bits, q4flat)
    d32 = np.repeat(d4bits.view('<f2').astype(np.float32), 32)
    lo_f = (q4flat.astype(np.float32) - np.float32(0.5)) * d32
    anchor_bits = (_bf16_ceil_f32bits(lo_f.view(np.uint32)) >> 16).astype(np.uint16)
    lw = k.bf16_to_lex(u16)
    off = (lw - ll).astype(np.int32)
    q0 = (q4flat == 0) & valid
    wq_all = _KLSB_V6_QWIDTH[(q4flat.astype(np.int64) + 8)]
    out_of_range = (off < 0) | (off > 255)
    cross = ((anchor_bits & np.uint16(0x8000)) != 0) & (off >= 0) & (
        off.astype(np.int64) > (anchor_bits & np.uint16(0x7fff)).astype(np.int64))
    overflow = valid & (off >= (1 << wq_all).astype(np.int32))
    exc = (~q0) & valid & (out_of_range | cross | overflow)
    esc = q0 | exc
    n_oow = int((((lw < ll) | (lw > lh)) & valid).sum())
    esc2 = esc.reshape(nb, 256)
    exc2 = exc.reshape(nb, 256)
    u2 = u16.reshape(nb, 256)
    off2 = off.reshape(nb, 256)
    w2 = wq_all.reshape(nb, 256)
    valid2 = valid.reshape(nb, 256)
    rec_sizes = np.empty(nb, dtype=np.int64)
    parts = []
    for b in range(nb):
        exc_cols = np.flatnonzero(exc2[b]).astype(np.uint8)
        lo_mask = ~esc2[b]
        lo_vals = np.where(valid2[b][lo_mask], off2[b][lo_mask] & 0xFF, 0).astype(np.int64)
        packed = _klsb_pack_lo_block(lo_vals, w2[b][lo_mask])
        if int(esc2[b].sum()):
            payload = _klsb_compact_pool_bytes(u2[b][esc2[b]])
        else:
            payload = b""
        rec = (struct.pack("<H", int(exc_cols.size)) + exc_cols.tobytes()
               + packed + payload)
        parts.append(rec)
        rec_sizes[b] = len(rec)
    return b"".join(parts), rec_sizes, n_oow, int(esc.sum())


def _klsb_selftest():
    rng = np.random.default_rng(20261214)
    ng = 8192
    d4bits = rng.integers(0, 0x7C00, size=ng, dtype=np.uint16)
    q4flat = rng.integers(-8, 8, size=ng * 32, dtype=np.int32)
    ll, lh = _klsb_bounds(d4bits, q4flat)
    d = d4bits.view('<f2').astype(np.float64)
    d32 = np.repeat(d, 32)
    qf = q4flat.astype(np.float64)
    ll_ref = k.bf16_to_lex(k.f64_to_bf16_ceil((qf - 0.5) * d32))
    lh_ref = k.bf16_to_lex(k.f64_to_bf16_floor((qf + 0.5) * d32))
    if not (np.array_equal(ll, ll_ref) and np.array_equal(lh, lh_ref)):
        raise k.CodecError("KLSB self-test FAILED: integer bounds disagree with f64 path")
    print("[klsb] self-test OK (integer bounds == f64 bounds, 8192 groups)", flush=True)


def _klsb_entry_size(name, ndim):
    return 60 + 8 * ndim + len(name.encode("utf-8"))


def _klsb_write_tensor_v2(fout, fq, fb, qinfo, binfo, qstart, bstart,
                          rec_off, chunk_elems):
    """v2 writer: interleaved records [bmp32|lo256|pool] written sequentially
    at rec_off; the u32 idx array (record offsets rel. to rec_off) follows
    the records. Returns (crc, rec_bytes, idx_off, hi_bytes, n_oow)."""
    n = int(math.prod(qinfo["dims"]))
    fq.seek(qstart + qinfo["offset"])
    fb.seek(bstart + binfo["offset"])
    crc = 0
    done = 0
    rec_pos = 0
    hi_total = 0
    tot_oow = 0
    idx_chunks = []
    fout.seek(rec_off)
    while done < n:
        m_real = min(chunk_elems, n - done)
        m_pad = (m_real + 255) // 256 * 256
        pad = m_pad - m_real
        q4b = read_exact_into(fq, (m_real // 32) * 18)
        raw = read_exact_into(fb, m_real * 2)
        crc = zlib.crc32(raw, crc)
        u16 = np.frombuffer(raw, dtype='<u2').copy()
        d4bits, q4flat = _klsb_parse_q4(q4b, m_real)
        if pad:
            u16 = np.pad(u16, (0, pad))
            d4bits = np.pad(d4bits, (0, pad // 32))
            q4flat = np.pad(q4flat, (0, pad))
        lo_b, bitmap, cnts, hi_b, n_oow = _klsb_encode_chunk(u16, d4bits, q4flat)
        tot_oow += n_oow
        if pad:
            lo_b = lo_b.copy()
            lo_b[m_real:] = 0
        nb = m_pad // 256
        rec_sizes = 288 + 2 * cnts
        starts_rel = np.concatenate(([0], np.cumsum(rec_sizes)[:-1])).astype(np.uint64)
        out = np.zeros(int(rec_sizes.sum()), dtype=np.uint8)
        bmp_pos = (starts_rel.astype(np.int64)[:, None] + np.arange(32)).ravel()
        out[bmp_pos] = bitmap.ravel()
        lo_pos = (starts_rel.astype(np.int64)[:, None] + 32 + np.arange(256)).ravel()
        out[lo_pos] = lo_b.ravel()
        n_esc = int(cnts.sum())
        if n_esc:
            block_of = np.repeat(np.arange(nb), cnts)
            rank = np.arange(n_esc) - np.repeat(np.cumsum(cnts) - cnts, cnts)
            base_pos = starts_rel[block_of].astype(np.int64) + 288 + 2 * rank
            hb = np.frombuffer(hi_b, dtype=np.uint8)
            out[base_pos] = hb[0::2]
            out[base_pos + 1] = hb[1::2]
        fout.write(out.tobytes())
        idx_chunks.append(starts_rel + np.uint64(rec_pos))
        rec_pos += int(rec_sizes.sum())
        hi_total += 2 * n_esc
        done += m_real
    pass  # record offsets are u64 in the v2 idx stream
    idx_off = align_up(rec_off + rec_pos, 8)
    fout.seek(idx_off)
    for c in idx_chunks:
        fout.write(c.tobytes())
    return crc & 0xFFFFFFFF, rec_pos, idx_off, hi_total, tot_oow


def _klsb_write_tensor_v4(fout, fq, fb, qinfo, binfo, qstart, bstart,
                          rec_off, chunk_elems, compact_pool=False, sha=None):
    """v4 q==0-aware writer: packed records exc_pos|lo_compact|pool with per-tensor
    u32 (or u64 fallback) index. Returns (crc, rec_bytes, idx_off, hi_bytes, n_oow, idx_width).
    When `sha` is given, every BF16 byte read is folded into it in file order
    (used by the v5 single-pass build)."""
    n = int(math.prod(qinfo["dims"]))
    fq.seek(qstart + qinfo["offset"])
    fb.seek(bstart + binfo["offset"])
    crc = 0
    done = 0
    rec_pos = 0
    hi_total = 0
    tot_oow = 0
    idx_chunks = []
    fout.seek(rec_off)
    while done < n:
        m_real = min(chunk_elems, n - done)
        m_pad = (m_real + 255) // 256 * 256
        pad = m_pad - m_real
        q4b = read_exact_into(fq, (m_real // 32) * 18)
        raw = read_exact_into(fb, m_real * 2)
        crc = zlib.crc32(raw, crc)
        if sha is not None:
            sha.update(raw)
        u16 = np.frombuffer(raw, dtype='<u2').copy()
        d4bits, q4flat = _klsb_parse_q4(q4b, m_real)
        if pad:
            u16 = np.pad(u16, (0, pad))
            d4bits = np.pad(d4bits, (0, pad // 32))
            q4flat = np.pad(q4flat, (0, pad))
        recs, rec_sizes, n_oow, _nexc = _klsb_encode_chunk_v4(
            u16, d4bits, q4flat, m_real, compact_pool=compact_pool)
        tot_oow += n_oow
        nb = m_pad // 256
        rec_sizes = np.asarray(rec_sizes, dtype=np.int64)
        starts_rel = np.concatenate(([0], np.cumsum(rec_sizes)[:-1])).astype(np.uint64)
        fout.write(recs)
        idx_chunks.append(starts_rel + np.uint64(rec_pos))
        rec_pos += len(recs)
        if pad:
            valid = np.arange(m_pad, dtype=np.int64) < m_real
            q0c = int(((q4flat == 0) & valid).sum())
        else:
            q0c = int((q4flat == 0).sum())
        hi_total += 2 * (q0c + _nexc)
        done += m_real
    idx_off = align_up(rec_off + rec_pos, 8)
    fout.seek(idx_off)
    idx_width = 4 if rec_pos <= 0xFFFFFFFF else 8
    dtype = '<u4' if idx_width == 4 else '<u8'
    for c in idx_chunks:
        fout.write(c.astype(dtype).tobytes())
    return crc & 0xFFFFFFFF, rec_pos, idx_off, hi_total, tot_oow, idx_width


def _klsb_write_tensor_v6(fout, fq, fb, qinfo, binfo, qstart, bstart,
                          rec_off, chunk_elems):
    """v6 writer: q0-derived records with per-q-width bit-packed lo and
    compact escape pools ([nexc u16][exc_pos][lo packed][pool])."""
    n = int(math.prod(qinfo["dims"]))
    fq.seek(qstart + qinfo["offset"])
    fb.seek(bstart + binfo["offset"])
    crc = 0
    done = 0
    rec_pos = 0
    hi_total = 0
    tot_oow = 0
    idx_chunks = []
    fout.seek(rec_off)
    while done < n:
        m_real = min(chunk_elems, n - done)
        m_pad = (m_real + 255) // 256 * 256
        pad = m_pad - m_real
        q4b = read_exact_into(fq, (m_real // 32) * 18)
        raw = read_exact_into(fb, m_real * 2)
        crc = zlib.crc32(raw, crc)
        u16 = np.frombuffer(raw, dtype='<u2').copy()
        d4bits, q4flat = _klsb_parse_q4(q4b, m_real)
        if pad:
            u16 = np.pad(u16, (0, pad))
            d4bits = np.pad(d4bits, (0, pad // 32))
            q4flat = np.pad(q4flat, (0, pad))
        recs, rec_sizes, n_oow, nesc_tot = _klsb_encode_chunk_v6_np(
            u16, d4bits, q4flat, m_real)
        tot_oow += n_oow
        rec_sizes = np.asarray(rec_sizes, dtype=np.int64)
        starts_rel = np.concatenate(([0], np.cumsum(rec_sizes)[:-1])).astype(np.uint64)
        fout.write(recs)
        idx_chunks.append(starts_rel + np.uint64(rec_pos))
        rec_pos += len(recs)
        hi_total += 2 * nesc_tot
        done += m_real
    idx_off = align_up(rec_off + rec_pos, 8)
    fout.seek(idx_off)
    idx_width = 4 if rec_pos <= 0xFFFFFFFF else 8
    dtype = '<u4' if idx_width == 4 else '<u8'
    for c in idx_chunks:
        fout.write(c.astype(dtype).tobytes())
    return crc & 0xFFFFFFFF, rec_pos, idx_off, hi_total, tot_oow, idx_width


def _klsb_pack_entry_v4(name, dims, n, rec_off, idx_off, rec_bytes, crc, idx_width, flags=0):
    nb = name.encode("utf-8")
    out = bytearray()
    out += struct.pack("<HBB", len(nb), len(dims), 0)
    out += struct.pack("<Q", n)
    for d in dims:
        out += struct.pack("<Q", int(d))
    out += struct.pack("<QQQQQQ", rec_off, idx_off, int(idx_width), int(flags), rec_bytes, crc)
    out += nb
    return bytes(out)


def _klsb_pack_entry_v2(name, dims, n, rec_off, idx_off, rec_bytes, crc):
    nb = name.encode("utf-8")
    out = bytearray()
    out += struct.pack("<HBB", len(nb), len(dims), 0)
    out += struct.pack("<Q", n)
    for d in dims:
        out += struct.pack("<Q", int(d))
    out += struct.pack("<QQQQQQ", rec_off, idx_off, 0, 0, rec_bytes, crc)
    out += nb
    return bytes(out)


def _klsb_pack_entry(name, dims, n, lo_off, bmp_off, idx_off, hi_off, hi_bytes, crc):
    nb = name.encode("utf-8")
    out = bytearray()
    out += struct.pack("<HBB", len(nb), len(dims), 0)
    out += struct.pack("<Q", n)
    for d in dims:
        out += struct.pack("<Q", int(d))
    out += struct.pack("<QQQQQQ", lo_off, bmp_off, idx_off, hi_off, hi_bytes, crc)
    out += nb
    return bytes(out)


def _klsb_write_tensor(fout, fq, fb, qinfo, binfo, qstart, bstart,
                       lo_off, bmp_off, idx_off, hi_off, chunk_elems):
    n = int(math.prod(qinfo["dims"]))
    fq.seek(qstart + qinfo["offset"])
    fb.seek(bstart + binfo["offset"])
    crc = 0
    done = 0
    hi_pos = 0
    tot_oow = 0
    while done < n:
        m_real = min(chunk_elems, n - done)
        m_pad = (m_real + 255) // 256 * 256
        pad = m_pad - m_real
        q4b = read_exact_into(fq, (m_real // 32) * 18)
        raw = read_exact_into(fb, m_real * 2)
        crc = zlib.crc32(raw, crc)
        u16 = np.frombuffer(raw, dtype='<u2').copy()
        d4bits, q4flat = _klsb_parse_q4(q4b, m_real)
        if pad:
            u16 = np.pad(u16, (0, pad))
            d4bits = np.pad(d4bits, (0, pad // 32))
            q4flat = np.pad(q4flat, (0, pad))
        lo_b, bitmap, cnts, hi_b, n_oow = _klsb_encode_chunk(u16, d4bits, q4flat)
        tot_oow += n_oow
        fout.seek(lo_off + done)
        fout.write(lo_b[:m_real].tobytes())
        b0 = done // 256
        fout.seek(bmp_off + 32 * b0)
        fout.write(bitmap.tobytes())
        starts = (hi_pos + 2 * np.concatenate(([0], np.cumsum(cnts)[:-1]))).astype(np.uint32)
        fout.seek(idx_off + 4 * b0)
        fout.write(starts.tobytes())
        if hi_b:
            fout.seek(hi_off + hi_pos)
            fout.write(hi_b)
        hi_pos += 2 * int(cnts.sum())
        done += m_real
    if hi_pos > 0xFFFFFFFF:
        raise k.CodecError("KLSB: esc arena exceeds u32 offsets")
    return crc & 0xFFFFFFFF, hi_pos, tot_oow


def build_klsb(q4_path, bf16_path, out_path, chunk_elems=4 << 20, only=None,
               version=_KLSB_VERSION_V4, compact_pool=True):
    _klsb_selftest()
    if compact_pool and version not in (_KLSB_VERSION_V4, _KLSB_VERSION_V5, _KLSB_VERSION_V6):
        raise k.CodecError("--compact-pool is only supported for v4/v5/v6")
    if version == _KLSB_VERSION_V6 and not compact_pool:
        raise k.CodecError("--v6 requires --compact-pool (v6 records always carry compact pools)")
    if version == _KLSB_VERSION_V5 and only:
        raise k.CodecError("v5 exact-restore sidecar requires full tensor coverage (no --only)")
    t0 = time.time()
    with open(q4_path, "rb", buffering=0) as fq, open(bf16_path, "rb", buffering=0) as fb:
        qh = read_gguf_header(fq)
        bh = read_gguf_header(fb)
        qmap = {t["name"]: t for t in qh["infos"]}
        bmap = {t["name"]: t for t in bh["infos"]}
        order = [t["name"] for t in qh["infos"] if t["type"] == k.GGML_TYPE_Q4_0]
        if only:
            order = [nm for nm in order if nm in only]
        v5 = None
        if version == _KLSB_VERSION_V5:
            missing = [t["name"] for t in bh["infos"] if t["name"] not in qmap]
            if missing:
                raise k.CodecError(
                    f"v5: {len(missing)} original tensor(s) missing from Q4 file, e.g. {missing[0]!r}")
            if [t["name"] for t in bh["infos"]] != [t["name"] for t in qh["infos"]]:
                raise k.CodecError("v5: tensor name order differs between BF16 and Q4 files")
            prev_end = 0
            for bt in bh["infos"]:
                t_start = bh["data_start"] + int(bt["offset"])
                if t_start < prev_end:
                    raise k.CodecError(
                        f"v5: non-monotonic/overlapping BF16 tensor offset for {bt['name']!r} "
                        f"({t_start} < {prev_end})")
                prev_end = t_start + int(bt["nbytes"])
                qt = qmap[bt["name"]]
                if list(qt["dims"]) != list(bt["dims"]):
                    raise k.CodecError(f"v5: dims mismatch for {bt['name']!r} between BF16 and Q4 files")
                if qt["type"] == k.GGML_TYPE_Q4_0:
                    if bt["type"] != k.GGML_TYPE_BF16 or int(math.prod(bt["dims"])) % 32 != 0:
                        raise k.CodecError(
                            f"v5: Q4_0 tensor {bt['name']!r} source must be BF16 with n%32==0")
                else:
                    if qt["type"] != bt["type"] or int(qt["nbytes"]) != int(bt["nbytes"]):
                        raise k.CodecError(
                            f"v5: copied tensor {bt['name']!r} type/size mismatch between BF16 and Q4 files")
            file_size = os.path.getsize(bf16_path)
            fb.seek(0)
            orig_hdr_bytes = read_exact_into(fb, bh["header_end"])
            pad_runs = _klsb_scan_pad_runs(fb, bh, file_size)
            v5 = {
                "hdr_bytes": orig_hdr_bytes,
                "manifest": _klsb_pack_manifest(pad_runs),
                "binding": _stream_binding_digest(q4_path, qh, full=True),
                "file_size": file_size,
            }
            if pad_runs:
                print(f"[klsb] v5: captured {len(pad_runs)} non-zero padding run(s) "
                      f"({sum(len(r) for _o, r in pad_runs):,} B)", flush=True)
        entries_size = sum(_klsb_entry_size(nm, len(qmap[nm]["dims"])) for nm in order)
        if version == _KLSB_VERSION_V5:
            data_off = align_up(
                _KLSB_HDR_V5.size + len(v5["hdr_bytes"]) + len(v5["manifest"]) + entries_size, 256)
        else:
            data_off = align_up(_KLSB_HDR.size + entries_size, 256)
        fout = open(out_path, "w+b", buffering=0)
        try:
            fout.seek(data_off)
            cursor = data_off
            entry_blobs = []
            tot_elems = 0
            tot_hi = 0
            tot_oow_all = 0
            if version == _KLSB_VERSION_V5:
                # Single in-order walk of the BF16 file: SHA-256 is folded into
                # the encode loop (the loop already reads every Q4_0 tensor's
                # bytes in file order); only padding gaps and copied-tensor
                # regions are read separately.  No separate full-file pass.
                sha = hashlib.sha256()
                sha.update(v5["hdr_bytes"])
                pos = len(v5["hdr_bytes"])
                for ti, bt in enumerate(bh["infos"]):
                    name = bt["name"]
                    t_start = bh["data_start"] + int(bt["offset"])
                    _hash_gap(fb, sha, pos, t_start)
                    qt = qmap[name]
                    t_end = t_start + int(bt["nbytes"])
                    if qt["type"] == k.GGML_TYPE_Q4_0:
                        n = int(math.prod(qt["dims"]))
                        nblocks = (n + 255) // 256
                        rec_off = align_up(cursor, 8)
                        crc, rec_bytes, idx_off, hi_total, n_oow, idx_width = _klsb_write_tensor_v4(
                            fout, fq, fb, qt, bt, qh["data_start"], bh["data_start"],
                            rec_off, chunk_elems, compact_pool=compact_pool, sha=sha)
                        if n_oow:
                            print(f"[klsb] {name}: {n_oow} out-of-window elems (absolute escapes)", flush=True)
                        flags = _KLSB_V4_FLAG_COMPACT_POOL if compact_pool else 0
                        entry_blobs.append(_klsb_pack_entry_v4(name, qt["dims"], n, rec_off,
                                                                idx_off, rec_bytes, crc, idx_width, flags))
                        tot_elems += n
                        tot_hi += hi_total
                        tot_oow_all += n_oow
                        cursor = align_up(idx_off + idx_width * nblocks, 8)
                    else:
                        fb.seek(t_start)
                        remaining = int(bt["nbytes"])
                        while remaining > 0:
                            chunk = read_exact_into(fb, min(8 << 20, remaining))
                            sha.update(chunk)
                            remaining -= len(chunk)
                    # pos tracks the RAW tensor end so the next _hash_gap covers
                    # the tail-padding span [t_end, align_up(t_end)) exactly once.
                    pos = t_end
                    if (ti + 1) % 20 == 0 or ti + 1 == len(bh["infos"]):
                        print(f"[klsb] tensor {ti + 1}/{len(bh['infos'])} ({name}) "
                              f"elapsed={time.time() - t0:.1f}s", flush=True)
                _hash_gap(fb, sha, pos, v5["file_size"])
                v5["sha"] = sha.digest()
            loop_order = () if version == _KLSB_VERSION_V5 else order
            for ti, name in enumerate(loop_order):
                qt = qmap[name]
                bt = bmap[name]
                n = int(math.prod(qt["dims"]))
                nblocks = (n + 255) // 256
                if version in (_KLSB_VERSION_V4, _KLSB_VERSION_V6):
                    rec_off = align_up(cursor, 8)
                    if version == _KLSB_VERSION_V6:
                        crc, rec_bytes, idx_off, hi_total, n_oow, idx_width = _klsb_write_tensor_v6(
                            fout, fq, fb, qt, bt, qh["data_start"], bh["data_start"],
                            rec_off, chunk_elems)
                        flags = _KLSB_V4_FLAG_COMPACT_POOL | _KLSB_V6_FLAG_QWIDTH
                    else:
                        crc, rec_bytes, idx_off, hi_total, n_oow, idx_width = _klsb_write_tensor_v4(
                            fout, fq, fb, qt, bt, qh["data_start"], bh["data_start"],
                            rec_off, chunk_elems, compact_pool=compact_pool)
                        flags = _KLSB_V4_FLAG_COMPACT_POOL if compact_pool else 0
                    if n_oow:
                        print(f"[klsb] {name}: {n_oow} out-of-window elems (absolute escapes)", flush=True)
                    entry_blobs.append(_klsb_pack_entry_v4(name, qt["dims"], n, rec_off,
                                                            idx_off, rec_bytes, crc, idx_width, flags))
                    tot_elems += n
                    tot_hi += hi_total
                    tot_oow_all += n_oow
                    cursor = align_up(idx_off + idx_width * nblocks, 8)
                elif version in (2, 3):
                    rec_off = align_up(cursor, 8)
                    crc, rec_bytes, idx_off, hi_total, n_oow = _klsb_write_tensor_v2(
                        fout, fq, fb, qt, bt, qh["data_start"], bh["data_start"],
                        rec_off, chunk_elems)
                    if n_oow:
                        print(f"[klsb] {name}: {n_oow} out-of-window elems (absolute escapes)", flush=True)
                    entry_blobs.append(_klsb_pack_entry_v2(name, qt["dims"], n, rec_off,
                                                            idx_off, rec_bytes, crc))
                    tot_elems += n
                    tot_hi += hi_total
                    tot_oow_all += n_oow
                    cursor = align_up(idx_off + 8 * nblocks, 8)
                else:
                    lo_off = cursor
                    bmp_off = lo_off + n
                    idx_off = align_up(bmp_off + 32 * nblocks, 4)
                    hi_off = idx_off + 4 * nblocks
                    crc, hi_total, n_oow = _klsb_write_tensor(fout, fq, fb, qt, bt,
                                                       qh["data_start"], bh["data_start"],
                                                       lo_off, bmp_off, idx_off, hi_off, chunk_elems)
                    if hi_total > 0xFFFFFFFF:
                        raise k.CodecError(f"KLSB: hi stream for {name!r} exceeds u32 offsets")
                    if n_oow:
                        print(f"[klsb] {name}: {n_oow} out-of-window elems (absolute escapes)", flush=True)
                    entry_blobs.append(_klsb_pack_entry(name, qt["dims"], n, lo_off, bmp_off,
                                                        idx_off, hi_off, hi_total, crc))
                    tot_elems += n
                    tot_hi += hi_total
                    tot_oow_all += n_oow
                    cursor = align_up(hi_off + hi_total, 8)
                if (ti + 1) % 20 == 0 or ti + 1 == len(order):
                    print(f"[klsb] tensor {ti + 1}/{len(order)} ({name}) elapsed={time.time() - t0:.1f}s", flush=True)
            records_end = fout.tell() if entry_blobs else data_off
            fout.seek(0)
            if version == _KLSB_VERSION_V5:
                fout.write(_KLSB_HDR_V5.pack(
                    _KLSB_MAGIC, version, len(order), data_off,
                    v5["binding"], v5["sha"], len(v5["hdr_bytes"]), int(bh["data_start"]),
                    len(v5["manifest"]), v5["file_size"], 0, 0))
                fout.write(v5["hdr_bytes"])
                fout.write(v5["manifest"])
            else:
                fout.write(_KLSB_HDR.pack(_KLSB_MAGIC, version, len(order), data_off))
            for b in entry_blobs:
                fout.write(b)
            if version == _KLSB_VERSION_V5:
                # Whole-sidecar SHA-256 trailer (KAL7-style) over [0, records_end).
                sha = hashlib.sha256()
                fout.seek(0)
                remaining = records_end
                while remaining > 0:
                    chunk = fout.read(min(8 << 20, remaining))
                    if not chunk:
                        raise k.CodecError("Unexpected EOF hashing v5 sidecar")
                    sha.update(chunk)
                    remaining -= len(chunk)
                fout.seek(records_end)
                fout.write(sha.digest())
                fout.truncate(records_end + 32)
        finally:
            fout.close()
    size = os.path.getsize(out_path)
    print(f"[PASS] klsb wrote {out_path} ({size:,} bytes, {tot_elems:,} elems, "
          f"esc_pool {tot_hi:,} B, out-of-window {tot_oow_all:,}) in {time.time() - t0:.1f}s", flush=True)
    return {"size": size, "elems": tot_elems, "hi_bytes": tot_hi, "oow": tot_oow_all,
            "elapsed": time.time() - t0}


def rewrite_klsb_q0(q4_path, klsb_path, out_path, chunk_elems=4 << 20, only=None,
                    version=_KLSB_VERSION_V4):
    """Rewrite a KLSB sidecar's records in q0-derived v4 form (format optimization).

    Bitmap-mode records carry a 32 B/block escape bitmap; q0-derived records
    recover escape positions from the Q4 data itself (q==0 plus out-of-window
    exceptions) and store only the exception positions, so they are smaller
    by ~32 B/block minus a few exception bytes (measured 6-9% on production
    tensors) with identical decoded BF16 bytes: per-tensor CRCs are preserved
    and re-verified during the rewrite. Output is plain KLSB v4 (flags =
    COMPACT_POOL), readable by the existing Python/Rust decoders unchanged.
    With version=_KLSB_VERSION_V6 the output instead carries v6 records
    (per-q-width bit-packed lo + compact pools, ~5-10% smaller than v4
    compact); v6 is currently decoded by this Python driver only -- the Rust
    engine needs the width table + unpack before production use.
    v5 sidecars are rejected (the exact-restore metadata block would be lost).
    """
    if chunk_elems % 256 != 0:
        raise ValueError("chunk_elems must be a multiple of 256")
    if version not in (_KLSB_VERSION_V4, _KLSB_VERSION_V6):
        raise k.CodecError("klsb-rewrite-q0: version must be v4 or v6")
    t0 = time.time()
    with open(q4_path, "rb", buffering=0) as fq, open(klsb_path, "rb", buffering=0) as fk:
        entries, meta5 = _klsb_open_entries(fk)
        if meta5 is not None:
            raise k.CodecError("klsb-rewrite-q0: v5 sidecars are not supported (metadata would be lost)")
        qh = read_gguf_header(fq)
        qmap = {t["name"]: t for t in qh["infos"]}
        if only:
            entries = [e for e in entries if e["name"] in only]
        entries_size = sum(_klsb_entry_size(e["name"], len(e["dims"])) for e in entries)
        data_off = align_up(_KLSB_HDR.size + entries_size, 256)
        fout = open(out_path, "w+b", buffering=0)
        try:
            fout.seek(data_off)
            cursor = data_off
            blobs = []
            tot_old = 0
            tot_new = 0
            for ti, e in enumerate(entries):
                name = e["name"]
                qinfo = qmap[name]
                nblocks = (int(e["n"]) + 255) // 256
                rec_off = align_up(cursor, 8)
                fout.seek(rec_off)
                crc = 0
                rec_pos = 0
                idx_parts = []
                for done, u16 in _klsb_decode_tensor(fk, fq, e, qinfo, qh["data_start"], chunk_elems):
                    m_real = int(u16.size)
                    m_pad = (m_real + 255) // 256 * 256
                    up = np.pad(u16, (0, m_pad - m_real)) if m_pad != m_real else u16
                    fq.seek(qh["data_start"] + qinfo["offset"] + (done // 32) * 18)
                    q4b = read_exact_into(fq, (m_real // 32) * 18)
                    d4bits, q4flat = _klsb_parse_q4(q4b, m_real)
                    if m_pad != m_real:
                        d4bits = np.pad(d4bits, (0, (m_pad - m_real) // 32))
                        q4flat = np.pad(q4flat, (0, m_pad - m_real))
                    if version == _KLSB_VERSION_V6:
                        recs, rec_sizes, _n_oow, _nesc = _klsb_encode_chunk_v6_np(
                            up, d4bits, q4flat, m_real)
                    else:
                        recs, rec_sizes, _n_oow, _nexc = _klsb_encode_chunk_v4(
                            up, d4bits, q4flat, m_real, compact_pool=True)
                    crc = zlib.crc32(u16.astype('<u2').tobytes(), crc)
                    fout.write(recs)
                    starts = np.cumsum(rec_sizes) - rec_sizes
                    idx_parts.append((starts + rec_pos).astype(np.uint64))
                    rec_pos += len(recs)
                if (crc & 0xFFFFFFFF) != int(e["crc"]):
                    raise k.CodecError(
                        f"klsb-rewrite-q0: CRC mismatch on {name!r} (decoded bytes differ from entry CRC)")
                idx_off = align_up(rec_off + rec_pos, 8)
                fout.seek(idx_off)
                idx_width = 4 if rec_pos <= 0xFFFFFFFF else 8
                dtype = '<u4' if idx_width == 4 else '<u8'
                for part in idx_parts:
                    fout.write(part.astype(dtype).tobytes())
                blobs.append(_klsb_pack_entry_v4(
                    name, e["dims"], int(e["n"]), rec_off, idx_off, rec_pos,
                    (crc & 0xFFFFFFFF), idx_width,
                    _KLSB_V4_FLAG_COMPACT_POOL
                    | (_KLSB_V6_FLAG_QWIDTH if version == _KLSB_VERSION_V6 else 0)))
                if e.get("rec_bytes"):
                    tot_old += int(e["rec_bytes"])
                else:  # v1 split streams: lo + bitmap + idx + pool bytes
                    tot_old += int(e["n"]) + 36 * nblocks + int(e.get("hi_bytes", 0))
                tot_new += rec_pos
                cursor = align_up(idx_off + idx_width * nblocks, 8)
                if (ti + 1) % 20 == 0 or ti + 1 == len(entries):
                    print(f"[rewrite-q0] tensor {ti + 1}/{len(entries)} ({name}) "
                          f"elapsed={time.time() - t0:.1f}s", flush=True)
            fout.seek(0)
            fout.write(_KLSB_HDR.pack(_KLSB_MAGIC, version, len(entries), data_off))
            for b in blobs:
                fout.write(b)
        finally:
            fout.close()
    size = os.path.getsize(out_path)
    saving = (tot_old - tot_new) / tot_old * 100 if tot_old else 0.0
    print(f"[PASS] rewrite-q0 wrote {out_path} ({size:,} bytes; records "
          f"{tot_old:,} -> {tot_new:,} B, {saving:.2f}% smaller) in {time.time() - t0:.1f}s", flush=True)
    return {"size": size, "old_rec": tot_old, "new_rec": tot_new, "elapsed": time.time() - t0}


def _klsb_read_exact(f, n, what):
    b = f.read(n)
    if len(b) < n:
        raise k.CodecError(f"truncated KLSB entry ({what}: wanted {n} bytes, got {len(b)})")
    return b


def _klsb_read_entry(f, ver):
    name_len, ndim, flags = struct.unpack("<HBB", _klsb_read_exact(f, 4, "entry header"))
    n_elems, = struct.unpack("<Q", _klsb_read_exact(f, 8, "n_elems"))
    dims = struct.unpack(f"<{ndim}Q", _klsb_read_exact(f, 8 * ndim, "dims")) if ndim else ()
    f0, f1, f2, f3, f4, crc = struct.unpack("<QQQQQQ", _klsb_read_exact(f, 48, "entry fields"))
    name = _klsb_read_exact(f, name_len, "entry name").decode("utf-8")
    e = dict(name=name, dims=list(dims), n=int(n_elems), ver=int(ver), crc=int(crc))
    if ver in (_KLSB_VERSION_V4, _KLSB_VERSION_V5, _KLSB_VERSION_V6):
        if f2 not in (4, 8):
            raise k.CodecError(f"KLSB v{ver} tensor {name!r}: invalid index width {f2}")
        allowed = _KLSB_V4_FLAG_BITMAP | _KLSB_V4_FLAG_COMPACT_POOL
        if ver == _KLSB_VERSION_V6:
            allowed |= _KLSB_V6_FLAG_QWIDTH
            if f3 & _KLSB_V4_FLAG_BITMAP:
                raise k.CodecError(f"KLSB v6 tensor {name!r}: bitmap mode unsupported")
        if f3 & ~allowed:
            raise k.CodecError(f"KLSB v{ver} tensor {name!r}: unsupported flags {f3}")
        e.update(rec_off=f0, idx_off=f1, rec_bytes=f4, idx_width=int(f2),
                 flags=int(f3), bitmap_mode=bool(f3 & _KLSB_V4_FLAG_BITMAP),
                 compact_pool=bool(f3 & _KLSB_V4_FLAG_COMPACT_POOL),
                 qwidth_pack=bool(f3 & _KLSB_V6_FLAG_QWIDTH),
                 lo_off=0, bmp_off=0, hi_off=0, hi_bytes=0)
    elif ver in (2, 3):
        # f0=rec_off, f1=idx_off, f2=f3=0, f4=rec_bytes
        # (v3 = same record layout, bits-space delta semantics)
        e.update(rec_off=f0, idx_off=f1, rec_bytes=f4, idx_width=8, flags=0,
                 lo_off=0, bmp_off=0, hi_off=0, hi_bytes=0)
    else:
        e.update(lo_off=f0, bmp_off=f1, idx_off=f2, hi_off=f3, hi_bytes=f4,
                 rec_off=0, rec_bytes=0)
    return e


def _klsb_read_header(f):
    f.seek(0)
    hdr = f.read(_KLSB_HDR.size)
    if len(hdr) < _KLSB_HDR.size:
        raise k.CodecError("truncated KLSB header")
    magic, ver, n, data_off = _KLSB_HDR.unpack(hdr)
    if magic != _KLSB_MAGIC or ver not in (_KLSB_VERSION, _KLSB_VERSION_V2, _KLSB_VERSION_V3,
                                          _KLSB_VERSION_V4, _KLSB_VERSION_V6):
        raise k.CodecError("not a KLSB v1/v2/v3/v4/v6 sidecar")
    return [_klsb_read_entry(f, ver) for _ in range(n)]


def _read_klsb_v5(f):
    f.seek(0)
    hdr = f.read(_KLSB_HDR_V5.size)
    if len(hdr) < _KLSB_HDR_V5.size:
        raise k.CodecError("truncated KLSB v5 header")
    (magic, ver, n, data_off, binding, sha256, hdr_len, orig_data_start,
     man_len, file_size, _flags, _res) = _KLSB_HDR_V5.unpack(hdr)
    if magic != _KLSB_MAGIC or ver != _KLSB_VERSION_V5:
        raise k.CodecError("not a KLSB v5 sidecar")
    orig_hdr_bytes = read_exact_into(f, hdr_len)
    manifest_blob = read_exact_into(f, man_len)
    entries = [_klsb_read_entry(f, _KLSB_VERSION_V5) for _ in range(n)]
    return {
        "binding": bytes(binding), "orig_sha256": bytes(sha256),
        "orig_hdr_bytes": orig_hdr_bytes, "orig_data_start": int(orig_data_start),
        "pad_runs": _klsb_unpack_manifest(manifest_blob),
        "orig_file_size": int(file_size), "data_off": int(data_off),
        "entries": entries,
    }


def _klsb_open_entries(f):
    """Peek the sidecar version; return (entries, v5_meta_or_None)."""
    f.seek(0)
    head = f.read(8)
    if len(head) < 8 or head[:4] != _KLSB_MAGIC:
        raise k.CodecError("not a KLSB sidecar")
    ver = struct.unpack("<I", head[4:8])[0]
    if ver == _KLSB_VERSION_V5:
        meta = _read_klsb_v5(f)
        return meta["entries"], meta
    return _klsb_read_header(f), None


def _hash_gap(fb, sha, lo, hi):
    """Chunked in-order SHA-256 of a padding gap [lo, hi)."""
    if hi <= lo:
        return
    fb.seek(lo)
    pos = lo
    while pos < hi:
        data = read_exact_into(fb, min(8 << 20, hi - pos))
        sha.update(data)
        pos += len(data)


def _klsb_scan_pad_runs(fb, bhdr, file_size):
    """Non-zero byte runs in GGUF padding regions (header pad, inter-tensor
    gaps, trailing bytes) that a header-replay restore must reproduce.
    Chunked at 8 MiB so non-standard GGUFs with large padding holes are safe."""
    runs = []
    intervals = []
    if bhdr["data_start"] > bhdr["header_end"]:
        intervals.append((bhdr["header_end"], bhdr["data_start"]))
    # Sort by offset so out-of-order headers cannot produce bogus spans; the
    # tail interval then correctly follows the highest-offset tensor.
    infos = sorted(bhdr["infos"], key=lambda t: int(t["offset"]))
    for i, t in enumerate(infos):
        end = bhdr["data_start"] + int(t["offset"]) + int(t["nbytes"])
        nxt = (bhdr["data_start"] + int(infos[i + 1]["offset"])) if i + 1 < len(infos) else file_size
        if nxt > end:
            intervals.append((end, nxt))
    for lo, hi in intervals:
        fb.seek(lo)
        pos = lo
        while pos < hi:
            data = read_exact_into(fb, min(8 << 20, hi - pos))
            nz = np.frombuffer(data, dtype=np.uint8) != 0
            if bool(nz.any()):
                idx = np.flatnonzero(nz)
                breaks = np.flatnonzero(np.diff(idx) > 1)
                starts = np.concatenate(([idx[0]], idx[breaks + 1]))
                ends = np.concatenate((idx[breaks], [idx[-1]]))
                for s, e in zip(starts, ends):
                    runs.append((pos + int(s), data[int(s):int(e) + 1]))
            pos += len(data)
    return runs


def _klsb_pack_manifest(runs):
    out = bytearray(struct.pack("<I", len(runs)))
    for off, raw in runs:
        out += struct.pack("<QI", off, len(raw))
        out += raw
    return bytes(out)


def _klsb_unpack_manifest(blob):
    (count,) = struct.unpack("<I", blob[:4])
    pos = 4
    runs = []
    for _ in range(count):
        off, ln = struct.unpack("<QI", blob[pos:pos + 12])
        pos += 12
        if pos + ln > len(blob):
            raise k.CodecError("KLSB v5: truncated pad manifest")
        runs.append((off, blob[pos:pos + ln]))
        pos += ln
    return runs


def _klsb_decode_chunk(d4bits, q4flat, lo_b, bitmap, idx_rel, hi_seg):
    ll, _lh = _klsb_bounds(d4bits, q4flat)
    lw = (ll + lo_b.astype(np.int32)).astype(np.int32)
    if hi_seg.size:
        bits = np.unpackbits(bitmap, axis=1)
        bsel = bits.astype(bool)
        if bool(bsel.any()):
            pool_u16 = np.frombuffer(hi_seg, dtype='<u2')
            within = (np.cumsum(bits, axis=1, dtype=np.int64) - bits).reshape(-1)
            base = np.repeat(idx_rel.astype(np.int64), 256)
            bytepos = (base + 2 * within)[bsel.reshape(-1)]
            lw[bsel.reshape(-1)] = k.bf16_to_lex(pool_u16[(bytepos // 2).astype(np.intp)])
    return k.lex_to_bf16(lw)


def _klsb_decode_chunk_v2(d4bits, q4flat, lo_b, bitmap, starts_rel, recbytes):
    ll, _lh = _klsb_bounds(d4bits, q4flat)
    lw = (ll + lo_b.astype(np.int32)).astype(np.int32)
    bits = np.unpackbits(bitmap, axis=1)
    bsel = bits.astype(bool)
    if bool(bsel.any()):
        rank = (np.cumsum(bits, axis=1, dtype=np.int64) - bits)
        pos = (starts_rel[:, None].astype(np.int64) + 288 + 2 * rank)[bsel]
        pool_u16 = (recbytes[pos].astype(np.uint16)
                    | (recbytes[pos + 1].astype(np.uint16) << 8))
        lw[bsel.reshape(-1)] = k.bf16_to_lex(pool_u16)
    return k.lex_to_bf16(lw)




def _klsb_decode_tensor_v2(fk, fq, entry, qinfo, qdata_start, chunk_elems):
    n = entry["n"]
    nblocks = (n + 255) // 256
    fq.seek(qdata_start + qinfo["offset"])
    done = 0
    while done < n:
        m_real = min(chunk_elems, n - done)
        m_pad = (m_real + 255) // 256 * 256
        pad = m_pad - m_real
        q4b = read_exact_into(fq, (m_real // 32) * 18)
        d4bits, q4flat = _klsb_parse_q4(q4b, m_real)
        if pad:
            d4bits = np.pad(d4bits, (0, pad // 32))
            q4flat = np.pad(q4flat, (0, pad))
        nb = m_pad // 256
        b0 = done // 256
        fk.seek(entry["idx_off"] + 8 * b0)
        idx = np.frombuffer(read_exact_into(fk, 8 * nb), dtype='<u8').astype(np.int64)
        if b0 + nb < nblocks:
            fk.seek(entry["idx_off"] + 8 * (b0 + nb))
            rec_end, = struct.unpack("<Q", read_exact_into(fk, 8))
        else:
            rec_end = entry["rec_bytes"]
        starts_rel = idx - idx[0]
        fk.seek(entry["rec_off"] + int(idx[0]))
        recbytes = np.frombuffer(read_exact_into(fk, int(rec_end - idx[0])), dtype=np.uint8)
        bitmap = recbytes[(starts_rel[:, None] + np.arange(32)).ravel()].reshape(nb, 32)
        lo_b = recbytes[(starts_rel[:, None] + 32 + np.arange(256)).ravel()].copy()
        u16 = _klsb_decode_chunk_v2(d4bits, q4flat, lo_b, bitmap, starts_rel, recbytes)
        yield done, u16[:m_real]
        done += m_real


def _klsb_decode_chunk_v4_compact(d4bits, q4flat, m_real, recbytes, starts_rel,
                                  rec_lens, q0mode):
    nb = int(starts_rel.size)
    m_pad = nb * 256
    valid = np.arange(m_pad, dtype=np.int64) < int(m_real)
    rb_size = int(recbytes.size)
    starts_rel = starts_rel.astype(np.int64)
    rec_lens = rec_lens.astype(np.int64)
    rec_ends = starts_rel + rec_lens
    if np.any(starts_rel < 0) or np.any(rec_lens < 0) or np.any(rec_ends > rb_size):
        raise k.CodecError("KLSB v4 compact pool: record range out of bounds")
    if q0mode:
        q0m = ((q4flat == 0) & valid).reshape(nb, 256)
        q0c = q0m.sum(axis=1).astype(np.int64)
        esc2 = np.zeros((nb, 256), dtype=bool)
        esc_count = q0c.copy()
        prefix_len = 256 - q0c
    else:
        if np.any(rec_lens < 32):
            raise k.CodecError("KLSB v4 compact pool: bitmap record too short")
        bmp_pos = (starts_rel[:, None] + np.arange(32, dtype=np.int64)).ravel()
        bmp = recbytes[bmp_pos].reshape(nb, 32)
        esc2 = np.unpackbits(bmp, axis=1).astype(bool)
        esc_count = esc2.sum(axis=1).astype(np.int64)
        if m_real < m_pad:
            real_in_last = int(m_real) - (nb - 1) * 256
            if real_in_last < 256 and bool(esc2[-1, real_in_last:].any()):
                raise k.CodecError("KLSB v4 compact pool: escape bit beyond real elements")
        prefix_len = 32 + (256 - esc_count)
    if np.any(rec_lens < prefix_len):
        raise k.CodecError("KLSB v4 compact pool: record shorter than prefix")
    pool_start = starts_rel + prefix_len
    empty = (esc_count == 0) & (rec_lens == prefix_len)
    nonempty = ~empty
    nesc = np.zeros(nb, dtype=np.int64)
    width = np.zeros(nb, dtype=np.int64)
    base = np.zeros(nb, dtype=np.int64)
    if np.any(nonempty):
        ps = pool_start[nonempty]
        if np.any(ps + _KLSB_COMPACT_POOL_HDR > rb_size) or np.any(ps + _KLSB_COMPACT_POOL_HDR > rec_ends[nonempty]):
            raise k.CodecError("KLSB v4 compact pool: truncated pool header")
        h0 = recbytes[ps].astype(np.uint32)
        h1 = recbytes[ps + 1].astype(np.uint32)
        h2 = recbytes[ps + 2].astype(np.uint32)
        h = h0 | (h1 << 8) | (h2 << 16)
        if np.any((h >> 19) != 0):
            raise k.CodecError("KLSB v4 compact pool: reserved header bits set")
        ne = (h & np.uint32(0x1ff)).astype(np.int64)
        wi = ((h >> np.uint32(9)) & np.uint32(7)).astype(np.int64)
        ba = ((h >> np.uint32(12)) & np.uint32(0x7f)).astype(np.int64)
        if np.any((ne == 0) | (ne > 256)):
            raise k.CodecError("KLSB v4 compact pool: escape count out of range")
        nesc[nonempty] = ne
        width[nonempty] = wi
        base[nonempty] = ba
    if q0mode:
        if np.any(nesc < q0c):
            raise k.CodecError("KLSB v4 compact pool: escape count below q0 count")
    else:
        if np.any(nesc != esc_count):
            raise k.CodecError("KLSB v4 compact pool: bitmap escape count mismatch")
    plen = np.zeros(nb, dtype=np.int64)
    has = nesc > 0
    if np.any(has):
        plen[has] = (_KLSB_COMPACT_POOL_HDR + (nesc[has] + 7) // 8
                     + (nesc[has] * width[has] + 7) // 8 + nesc[has])
    if np.any(rec_lens != prefix_len + plen):
        raise k.CodecError("KLSB v4 compact pool: malformed record framing")
    if q0mode:
        nexc = nesc - q0c
        if np.any(q0c + nexc > 256):
            raise k.CodecError("KLSB v4 compact pool: escape count > 256")
        esc_count = nesc.copy()
        esc2 = q0m.copy()
        total_exc = int(nexc.sum())
        if total_exc:
            block_of = np.repeat(np.arange(nb, dtype=np.int64), nexc)
            rank = np.arange(total_exc, dtype=np.int64) - np.repeat(np.cumsum(nexc) - nexc, nexc)
            pos = recbytes[starts_rel[block_of] + rank].astype(np.int64)
            if np.any(pos >= 256):
                raise k.CodecError("KLSB v4 compact pool: malformed exception position")
            esc2[block_of, pos] = True
            if int(esc2.sum()) != int(q0c.sum() + nexc.sum()):
                raise k.CodecError("KLSB v4 compact pool: malformed exception table")
        exc = nexc
        lo_base = starts_rel + exc
    else:
        exc = np.zeros(nb, dtype=np.int64)
        lo_base = starts_rel + 32
    losizes = 256 - esc_count
    full_lo = np.zeros((nb, 256), dtype=np.uint8)
    sel = ~esc2
    rows, cols = np.nonzero(sel)
    if rows.size:
        lrank = np.arange(rows.size, dtype=np.int64) - np.repeat(np.cumsum(losizes) - losizes, losizes)
        lo_pos = lo_base[rows] + lrank
        if np.any(lo_pos < 0) or np.any(lo_pos >= rb_size):
            raise k.CodecError("KLSB v4 compact pool: malformed compact lo range")
        full_lo[rows, cols] = recbytes[lo_pos]
    ll, _lh = _klsb_bounds(d4bits, q4flat)
    lw = (ll + full_lo.reshape(-1).astype(np.int32)).astype(np.int32)
    erows, ecols = np.nonzero(esc2)
    if erows.size:
        erank = np.arange(erows.size, dtype=np.int64) - np.repeat(np.cumsum(nesc) - nesc, nesc)
        sign_len = (nesc + 7) // 8
        hi_len = (nesc * width + 7) // 8
        sign_pos = pool_start[erows] + _KLSB_COMPACT_POOL_HDR + (erank >> 3)
        if np.any(sign_pos < 0) or np.any(sign_pos >= rb_size):
            raise k.CodecError("KLSB v4 compact pool: sign bits out of range")
        sign = ((recbytes[sign_pos].astype(np.uint32) >> (erank & 7).astype(np.uint32)) & 1)
        w = width[erows]
        bit = erank * w
        hshift = (bit & 7).astype(np.uint32)
        hi_pos0 = pool_start[erows] + _KLSB_COMPACT_POOL_HDR + sign_len[erows] + (bit >> 3)
        need2 = (hshift + w.astype(np.uint32)) > 8
        hi_pos1 = np.where(need2, hi_pos0 + 1, hi_pos0)
        if np.any(hi_pos0 < 0) or np.any(hi_pos0 >= rb_size) or np.any(hi_pos1 < 0) or np.any(hi_pos1 >= rb_size):
            raise k.CodecError("KLSB v4 compact pool: hi7 bits out of range")
        word = recbytes[hi_pos0].astype(np.uint32) | (recbytes[hi_pos1].astype(np.uint32) << 8)
        mask = np.where(w > 0, (np.uint32(1) << w.astype(np.uint32)) - np.uint32(1), np.uint32(0))
        delta = np.where(w > 0, (word >> hshift) & mask, np.uint32(0)).astype(np.int64)
        hi = base[erows] + delta
        if np.any(hi > 0x7f):
            raise k.CodecError("KLSB v4 compact pool: decoded hi7 out of range")
        low_pos = pool_start[erows] + _KLSB_COMPACT_POOL_HDR + sign_len[erows] + hi_len[erows] + erank
        if np.any(low_pos < 0) or np.any(low_pos >= rb_size):
            raise k.CodecError("KLSB v4 compact pool: low bytes out of range")
        low = recbytes[low_pos].astype(np.uint16)
        pool_u16 = ((sign.astype(np.uint16) << 15)
                    | (hi.astype(np.uint16) << 8)
                    | low)
        lw[erows * 256 + ecols] = k.bf16_to_lex(pool_u16)
    return k.lex_to_bf16(lw)


def _klsb_decode_chunk_v6_compact(d4bits, q4flat, m_real, recbytes, starts_rel,
                                  rec_lens):
    """v6 records: [nexc u16 LE][exc_pos][per-q-width bit-packed lo][pool].
    Escape set = q==0 positions plus the stored exception positions."""
    nb = int(starts_rel.size)
    m_pad = nb * 256
    valid = np.arange(m_pad, dtype=np.int64) < int(m_real)
    rb_size = int(recbytes.size)
    starts_rel = starts_rel.astype(np.int64)
    rec_lens = rec_lens.astype(np.int64)
    rec_ends = starts_rel + rec_lens
    if np.any(starts_rel < 0) or np.any(rec_lens < 2) or np.any(rec_ends > rb_size):
        raise k.CodecError("KLSB v6: record range out of bounds")
    nexc = (recbytes[starts_rel].astype(np.int64)
            | (recbytes[starts_rel + 1].astype(np.int64) << 8))
    q0m = ((q4flat == 0) & valid).reshape(nb, 256)
    q0c = q0m.sum(axis=1).astype(np.int64)
    if np.any(nexc > 256 - q0c):
        raise k.CodecError("KLSB v6: exception count exceeds block")
    esc2 = q0m.copy()
    total_exc = int(nexc.sum())
    if total_exc:
        block_of = np.repeat(np.arange(nb, dtype=np.int64), nexc)
        rank = np.arange(total_exc, dtype=np.int64) - np.repeat(np.cumsum(nexc) - nexc, nexc)
        pos = recbytes[starts_rel[block_of] + 2 + rank].astype(np.int64)
        if np.any(pos >= 256):
            raise k.CodecError("KLSB v6: malformed exception position")
        esc2[block_of, pos] = True
        if int(esc2.sum()) != int(q0c.sum() + nexc.sum()):
            raise k.CodecError("KLSB v6: malformed exception table")
    esc_count = q0c + nexc
    widths_all = _KLSB_V6_QWIDTH[(q4flat.astype(np.int64) + 8)].reshape(nb, 256)
    lo_mask = ~esc2
    lo_bits = (widths_all * lo_mask).sum(axis=1).astype(np.int64)
    lo_len = (lo_bits + 7) // 8
    lo_base = starts_rel + 2 + nexc
    pool_start = lo_base + lo_len
    prefix_len = 2 + nexc + lo_len
    if np.any(rec_lens < prefix_len):
        raise k.CodecError("KLSB v6: record shorter than prefix")
    nesc = np.zeros(nb, dtype=np.int64)
    width = np.zeros(nb, dtype=np.int64)
    base = np.zeros(nb, dtype=np.int64)
    has = esc_count > 0
    if np.any(has):
        ps = pool_start[has]
        if np.any(ps + _KLSB_COMPACT_POOL_HDR > rb_size) or np.any(ps + _KLSB_COMPACT_POOL_HDR > rec_ends[has]):
            raise k.CodecError("KLSB v6: truncated pool header")
        h0 = recbytes[ps].astype(np.uint32)
        h1 = recbytes[ps + 1].astype(np.uint32)
        h2 = recbytes[ps + 2].astype(np.uint32)
        h = h0 | (h1 << 8) | (h2 << 16)
        if np.any((h >> 19) != 0):
            raise k.CodecError("KLSB v6: reserved pool header bits set")
        ne = (h & np.uint32(0x1ff)).astype(np.int64)
        wi = ((h >> np.uint32(9)) & np.uint32(7)).astype(np.int64)
        ba = ((h >> np.uint32(12)) & np.uint32(0x7f)).astype(np.int64)
        if np.any((ne == 0) | (ne > 256)):
            raise k.CodecError("KLSB v6: pool escape count out of range")
        if np.any(ne != esc_count[has]):
            raise k.CodecError("KLSB v6: pool escape count mismatch")
        nesc[has] = ne
        width[has] = wi
        base[has] = ba
    plen = np.zeros(nb, dtype=np.int64)
    if np.any(has):
        plen[has] = (_KLSB_COMPACT_POOL_HDR + (nesc[has] + 7) // 8
                     + (nesc[has] * width[has] + 7) // 8 + nesc[has])
    if np.any(rec_lens != prefix_len + plen):
        raise k.CodecError("KLSB v6: malformed record framing")
    full_lo = np.zeros((nb, 256), dtype=np.uint8)
    bitpos = np.arange(8, dtype=np.int64)[None, :]
    for b in range(nb):
        nbits = int(lo_bits[b])
        if nbits == 0:
            continue
        seg = recbytes[lo_base[b]:lo_base[b] + lo_len[b]]
        bits = np.unpackbits(seg, bitorder='little')[:nbits]
        wb = widths_all[b][lo_mask[b]]
        starts_b = np.cumsum(wb) - wb
        posidx = starts_b[:, None] + bitpos
        wmask = bitpos < wb[:, None]
        gathered = np.where(wmask, bits[np.minimum(posidx, nbits - 1)], 0)
        vals = (gathered.astype(np.int64) << bitpos).sum(axis=1)
        full_lo[b][lo_mask[b]] = vals.astype(np.uint8)
    ll, _lh = _klsb_bounds(d4bits, q4flat)
    lw = (ll + full_lo.reshape(-1).astype(np.int32)).astype(np.int32)
    erows, ecols = np.nonzero(esc2)
    if erows.size:
        erank = np.arange(erows.size, dtype=np.int64) - np.repeat(np.cumsum(nesc) - nesc, nesc)
        sign_len = (nesc + 7) // 8
        hi_len = (nesc * width + 7) // 8
        sign_pos = pool_start[erows] + _KLSB_COMPACT_POOL_HDR + (erank >> 3)
        if np.any(sign_pos < 0) or np.any(sign_pos >= rb_size):
            raise k.CodecError("KLSB v6: sign bits out of range")
        sign = ((recbytes[sign_pos].astype(np.uint32) >> (erank & 7).astype(np.uint32)) & 1)
        w = width[erows]
        bit = erank * w
        hshift = (bit & 7).astype(np.uint32)
        hi_pos0 = pool_start[erows] + _KLSB_COMPACT_POOL_HDR + sign_len[erows] + (bit >> 3)
        need2 = (hshift + w.astype(np.uint32)) > 8
        hi_pos1 = np.where(need2, hi_pos0 + 1, hi_pos0)
        if np.any(hi_pos0 < 0) or np.any(hi_pos0 >= rb_size) or np.any(hi_pos1 < 0) or np.any(hi_pos1 >= rb_size):
            raise k.CodecError("KLSB v6: hi7 bits out of range")
        word = recbytes[hi_pos0].astype(np.uint32) | (recbytes[hi_pos1].astype(np.uint32) << 8)
        mask = np.where(w > 0, (np.uint32(1) << w.astype(np.uint32)) - np.uint32(1), np.uint32(0))
        delta = np.where(w > 0, (word >> hshift) & mask, np.uint32(0)).astype(np.int64)
        hi = base[erows] + delta
        if np.any(hi > 0x7f):
            raise k.CodecError("KLSB v6: decoded hi7 out of range")
        low_pos = pool_start[erows] + _KLSB_COMPACT_POOL_HDR + sign_len[erows] + hi_len[erows] + erank
        if np.any(low_pos < 0) or np.any(low_pos >= rb_size):
            raise k.CodecError("KLSB v6: low bytes out of range")
        low = recbytes[low_pos].astype(np.uint16)
        pool_u16 = ((sign.astype(np.uint16) << 15)
                    | (hi.astype(np.uint16) << 8)
                    | low)
        lw[erows * 256 + ecols] = k.bf16_to_lex(pool_u16)
    return k.lex_to_bf16(lw)


def _klsb_decode_chunk_v4(d4bits, q4flat, m_real, recbytes, starts_rel, rec_lens,
                          q0mode, compact_pool=False, qwidth_pack=False):
    if qwidth_pack:
        return _klsb_decode_chunk_v6_compact(
            d4bits, q4flat, m_real, recbytes, starts_rel, rec_lens)
    if compact_pool:
        return _klsb_decode_chunk_v4_compact(
            d4bits, q4flat, m_real, recbytes, starts_rel, rec_lens, q0mode)
    nb = int(starts_rel.size)
    m_pad = nb * 256
    valid = np.arange(m_pad, dtype=np.int64) < int(m_real)
    if q0mode:
        q0m = ((q4flat == 0) & valid).reshape(nb, 256)
        q0c = q0m.sum(axis=1).astype(np.int64)
        delta = rec_lens.astype(np.int64) - 256 - q0c
        if np.any(delta < 0) or np.any((delta & 1) != 0):
            raise k.CodecError("KLSB v4: malformed record framing (q0 compact)")
        nexc = delta // 2
        if np.any(q0c + nexc > 256):
            raise k.CodecError("KLSB v4: malformed record framing (escape count > 256)")
        esc2 = q0m.copy()
        total_exc = int(nexc.sum())
        if total_exc:
            block_of = np.repeat(np.arange(nb, dtype=np.int64), nexc)
            rank = np.arange(total_exc, dtype=np.int64) - np.repeat(np.cumsum(nexc) - nexc, nexc)
            pos = recbytes[starts_rel[block_of] + rank].astype(np.int64)
            if np.any(pos >= 256):
                raise k.CodecError("KLSB v4: malformed exception position")
            esc2[block_of, pos] = True
            if int(esc2.sum()) != int(q0c.sum() + nexc.sum()):
                raise k.CodecError("KLSB v4: malformed exception table (duplicate or q==0 position)")
        esc_count = q0c + nexc
        losizes = (256 - esc_count).astype(np.int64)
        lo_base = starts_rel + nexc
        pool_base = starts_rel + 256 - q0c
    else:
        bmp = recbytes[(starts_rel[:, None] + np.arange(32)).ravel()].reshape(nb, 32)
        esc2 = np.unpackbits(bmp, axis=1).astype(bool)
        esc_count = esc2.sum(axis=1).astype(np.int64)
        if np.any(rec_lens.astype(np.int64) != 288 + esc_count):
            raise k.CodecError("KLSB v4: malformed bitmap record framing")
        if m_real < m_pad:
            real_in_last = int(m_real) - (nb - 1) * 256
            if real_in_last < 256 and bool(esc2[-1, real_in_last:].any()):
                raise k.CodecError("KLSB v4: escape bit beyond real elements")
        losizes = (256 - esc_count).astype(np.int64)
        lo_base = starts_rel + 32
        pool_base = starts_rel + 32 + losizes
    full_lo = np.zeros((nb, 256), dtype=np.uint8)
    sel = ~esc2
    rows, cols = np.nonzero(sel)
    if rows.size:
        lrank = np.arange(rows.size, dtype=np.int64) - np.repeat(np.cumsum(losizes) - losizes, losizes)
        lo_pos = lo_base[rows] + lrank
        if np.any(lo_pos >= recbytes.size):
            raise k.CodecError("KLSB v4: malformed compact lo range")
        full_lo[rows, cols] = recbytes[lo_pos]
    ll, _lh = _klsb_bounds(d4bits, q4flat)
    lw = (ll + full_lo.reshape(-1).astype(np.int32)).astype(np.int32)
    erows, ecols = np.nonzero(esc2)
    if erows.size:
        nesc = esc2.sum(axis=1).astype(np.int64)
        erank = np.arange(erows.size, dtype=np.int64) - np.repeat(np.cumsum(nesc) - nesc, nesc)
        ppos = pool_base[erows] + 2 * erank
        if np.any(ppos + 1 >= recbytes.size):
            raise k.CodecError("KLSB v4: malformed pool range")
        pool_u16 = (recbytes[ppos].astype(np.uint16)
                    | (recbytes[ppos + 1].astype(np.uint16) << 8))
        lw[erows * 256 + ecols] = k.bf16_to_lex(pool_u16)
    return k.lex_to_bf16(lw)


def _klsb_decode_tensor_v4(fk, fq, entry, qinfo, qdata_start, chunk_elems):
    n = entry["n"]
    nblocks = (n + 255) // 256
    idx_width = int(entry.get("idx_width", 8))
    idx_dtype = '<u4' if idx_width == 4 else '<u8'
    q0mode = not bool(entry.get("bitmap_mode", False))
    fq.seek(qdata_start + qinfo["offset"])
    done = 0
    while done < n:
        m_real = min(chunk_elems, n - done)
        m_pad = (m_real + 255) // 256 * 256
        pad = m_pad - m_real
        q4b = read_exact_into(fq, (m_real // 32) * 18)
        d4bits, q4flat = _klsb_parse_q4(q4b, m_real)
        if pad:
            d4bits = np.pad(d4bits, (0, pad // 32))
            q4flat = np.pad(q4flat, (0, pad))
        nb = m_pad // 256
        b0 = done // 256
        fk.seek(entry["idx_off"] + idx_width * b0)
        idx = np.frombuffer(read_exact_into(fk, idx_width * nb), dtype=idx_dtype).astype(np.int64)
        if b0 + nb < nblocks:
            fk.seek(entry["idx_off"] + idx_width * (b0 + nb))
            if idx_width == 4:
                rec_end, = struct.unpack("<I", read_exact_into(fk, 4))
            else:
                rec_end, = struct.unpack("<Q", read_exact_into(fk, 8))
        else:
            rec_end = entry["rec_bytes"]
        starts_rel = idx - idx[0]
        fk.seek(entry["rec_off"] + int(idx[0]))
        recbytes = np.frombuffer(read_exact_into(fk, int(rec_end - idx[0])), dtype=np.uint8)
        ends = np.concatenate((starts_rel[1:], np.array([recbytes.size], dtype=np.int64)))
        rec_lens = ends - starts_rel
        if np.any(rec_lens < 0):
            raise k.CodecError("KLSB v4: non-monotonic index")
        u16 = _klsb_decode_chunk_v4(
            d4bits, q4flat, m_real, recbytes, starts_rel, rec_lens, q0mode,
            compact_pool=bool(entry.get("compact_pool", False)),
            qwidth_pack=bool(entry.get("qwidth_pack", False)))
        yield done, u16[:m_real]
        done += m_real


def _klsb_decode_tensor(fk, fq, entry, qinfo, qdata_start, chunk_elems):
    """Generator of (elem_offset, u16_array) chunks decoding one tensor."""
    if entry.get("ver") in (_KLSB_VERSION_V4, _KLSB_VERSION_V5, _KLSB_VERSION_V6):
        yield from _klsb_decode_tensor_v4(fk, fq, entry, qinfo, qdata_start, chunk_elems)
        return
    if entry.get("ver") in (2, 3):
        yield from _klsb_decode_tensor_v2(fk, fq, entry, qinfo, qdata_start, chunk_elems)
        return
    n = entry["n"]
    nblocks = (n + 255) // 256
    fq.seek(qdata_start + qinfo["offset"])
    done = 0
    while done < n:
        m_real = min(chunk_elems, n - done)
        m_pad = (m_real + 255) // 256 * 256
        pad = m_pad - m_real
        q4b = read_exact_into(fq, (m_real // 32) * 18)
        d4bits, q4flat = _klsb_parse_q4(q4b, m_real)
        if pad:
            d4bits = np.pad(d4bits, (0, pad // 32))
            q4flat = np.pad(q4flat, (0, pad))
        nb = m_pad // 256
        b0 = done // 256
        fk.seek(entry["lo_off"] + done)
        lo_b = np.frombuffer(read_exact_into(fk, m_real), dtype=np.uint8).copy()
        if pad:
            lo_b = np.pad(lo_b, (0, pad))
        fk.seek(entry["bmp_off"] + 32 * b0)
        bitmap = np.frombuffer(read_exact_into(fk, 32 * nb), dtype=np.uint8).reshape(nb, 32)
        fk.seek(entry["idx_off"] + 4 * b0)
        idx = np.frombuffer(read_exact_into(fk, 4 * nb), dtype='<u4').astype(np.int64)
        if b0 + nb < nblocks:
            fk.seek(entry["idx_off"] + 4 * (b0 + nb))
            hi_end, = struct.unpack("<I", read_exact_into(fk, 4))
        else:
            hi_end = entry["hi_bytes"]
        idx_rel = idx - idx[0]
        fk.seek(entry["hi_off"] + int(idx[0]))
        hi_seg = np.frombuffer(read_exact_into(fk, int(hi_end - idx[0])), dtype=np.uint8)
        u16 = _klsb_decode_chunk(d4bits, q4flat, lo_b, bitmap, idx_rel, hi_seg)
        yield done, u16[:m_real]
        done += m_real


def verify_klsb(q4_path, klsb_path, bf16_path=None, chunk_elems=4 << 20, only=None, exact=False):
    with open(q4_path, "rb", buffering=0) as fq, open(klsb_path, "rb", buffering=0) as fk:
        qh = read_gguf_header(fq)
        qmap = {t["name"]: t for t in qh["infos"]}
        entries, _meta5 = _klsb_open_entries(fk)
        fb = open(bf16_path, "rb", buffering=0) if bf16_path else None
        bh = read_gguf_header(fb) if fb else None
        bmap = {t["name"]: t for t in bh["infos"]} if bh else {}
        bad = 0
        tot_elems = 0
        for e in entries:
            if only and e["name"] not in only:
                continue
            if e["name"] not in qmap:
                print(f"[klsb-verify] {e['name']}: MISSING from q4 file", flush=True)
                bad += 1
                continue
            crc = 0
            mism = 0
            for off0, u16 in _klsb_decode_tensor(fk, fq, e, qmap[e["name"]], qh["data_start"], chunk_elems):
                b = u16.astype('<u2').tobytes()
                crc = zlib.crc32(b, crc)
                if fb is not None and exact:
                    fb.seek(bh["data_start"] + bmap[e["name"]]["offset"] + off0 * 2)
                    ref = np.frombuffer(read_exact_into(fb, len(b)), dtype='<u2')
                    mism += int((ref != u16).sum())
            ok_crc = (crc & 0xFFFFFFFF) == e["crc"]
            status = "OK" if (ok_crc and mism == 0) else ("CRC-MISMATCH" if not ok_crc else f"BYTE-MISMATCH({mism})")
            print(f"[klsb-verify] {e['name']}: {status}", flush=True)
            if not ok_crc or mism:
                bad += 1
            tot_elems += e["n"]
        if fb:
            fb.close()
    print(f"[klsb-verify] {tot_elems:,} elems checked, {bad} bad tensors", flush=True)
    return 1 if bad else 0


def restore_klsb_streaming(q4_path, klsb_path, out_path, chunk_elems=4 << 20, verify_sha=True):
    """Exact BF16 restore from a Q4 GGUF + KLSB v5 sidecar (no BF16 file needed).

    Replays the original GGUF header bytes captured at build time, decodes
    KLSB tensors with per-tensor CRC checks, copies ineligible tensors
    verbatim from the Q4 file, re-applies any non-zero padding runs from the
    pad manifest, and (by default) verifies the restored whole-file SHA-256
    against the value recorded in the sidecar.
    """
    import io

    t0 = time.time()
    with open(klsb_path, "rb", buffering=0) as fk:
        meta = _read_klsb_v5(fk)
        if verify_sha:
            size = os.path.getsize(klsb_path)
            sha = hashlib.sha256()
            fk.seek(0)
            remaining = size - 32
            while remaining > 0:
                chunk = fk.read(min(8 << 20, remaining))
                if not chunk:
                    raise k.CodecError("Unexpected EOF hashing v5 sidecar")
                sha.update(chunk)
                remaining -= len(chunk)
            trailer = fk.read(32)
            if sha.digest() != trailer:
                raise k.CodecError("KLSB v5 whole-file SHA-256 mismatch (sidecar corrupt)")
            print("[PASS] KLSB v5 sidecar SHA-256 trailer verified", flush=True)
    with open(q4_path, "rb", buffering=0) as fq, open(klsb_path, "rb", buffering=0) as fk:
        qhdr = read_gguf_header(fq)
        qmap = {t["name"]: t for t in qhdr["infos"]}
        if _stream_binding_digest(q4_path, qhdr, full=True) != meta["binding"]:
            raise k.CodecError("KLSB v5: Q4 binding SHA-256 mismatch")
        print("[PASS] KLSB v5 Q4 binding digest matches", flush=True)
        emap = {e["name"]: e for e in meta["entries"]}
        bhdr = read_gguf_header(io.BytesIO(meta["orig_hdr_bytes"]))
        if bhdr["data_start"] != meta["orig_data_start"]:
            raise k.CodecError("KLSB v5: replayed header data_start disagrees with sidecar")
        out_sha = hashlib.sha256()
        # Inline hashing is valid only when the whole file is written strictly
        # sequentially: no pad-manifest patches and every tensor starts exactly
        # where the previous one ended.  Otherwise fall back to a read-back pass.
        inline = not meta["pad_runs"]
        inline_pos = 0
        if inline:
            pos = bhdr["data_start"]
            for info in bhdr["infos"]:
                target = bhdr["data_start"] + int(info["offset"])
                if target != pos:
                    inline = False
                    break
                nbytes = int(info["nbytes"])
                pos = target + nbytes + align_up(nbytes, bhdr["align"]) - nbytes
            if pos > meta["orig_file_size"]:
                inline = False
            else:
                inline_pos = pos
        with open(out_path, "w+b", buffering=0) as fo:
            fo.write(meta["orig_hdr_bytes"])
            pad0 = bhdr["data_start"] - len(meta["orig_hdr_bytes"])
            if pad0 > 0:
                fo.write(b"\x00" * pad0)
            if inline:
                out_sha.update(meta["orig_hdr_bytes"])
                if pad0 > 0:
                    out_sha.update(b"\x00" * pad0)
            for idx, info in enumerate(bhdr["infos"]):
                name = info["name"]
                fo.seek(bhdr["data_start"] + info["offset"])
                if name in emap:
                    e = emap[name]
                    if name not in qmap:
                        raise k.CodecError(f"KLSB v5: tensor {name!r} missing from Q4 file")
                    if int(e["n"]) * 2 != int(info["nbytes"]):
                        raise k.CodecError(f"KLSB v5: tensor {name!r} size disagrees with header")
                    crc = 0
                    for _off0, u16 in _klsb_decode_tensor(
                        fk, fq, e, qmap[name], qhdr["data_start"], chunk_elems
                    ):
                        raw = u16.astype("<u2").tobytes()
                        crc = zlib.crc32(raw, crc)
                        fo.write(raw)
                        if inline:
                            out_sha.update(raw)
                    if (crc & 0xFFFFFFFF) != e["crc"]:
                        raise k.CodecError(f"KLSB v5: CRC mismatch for {name!r}")
                else:
                    if name not in qmap:
                        raise k.CodecError(f"KLSB v5: tensor {name!r} missing from Q4 file")
                    qi = qmap[name]
                    fq.seek(qhdr["data_start"] + qi["offset"])
                    remaining = int(info["nbytes"])
                    while remaining > 0:
                        data = read_exact_into(fq, min(8 << 20, remaining))
                        fo.write(data)
                        if inline:
                            out_sha.update(data)
                        remaining -= len(data)
                tail_pad = align_up(int(info["nbytes"]), bhdr["align"]) - int(info["nbytes"])
                if tail_pad > 0:
                    fo.write(b"\x00" * tail_pad)
                    if inline:
                        out_sha.update(b"\x00" * tail_pad)
                if (idx + 1) % 25 == 0 or idx + 1 == len(bhdr["infos"]):
                    print(f"[klsb-restore] tensor {idx + 1}/{len(bhdr['infos'])} ({name}) "
                          f"elapsed={time.time() - t0:.1f}s", flush=True)
            for off, raw in meta["pad_runs"]:
                fo.seek(off)
                fo.write(raw)
            fo.truncate(meta["orig_file_size"])
            if inline:
                trail = meta["orig_file_size"] - inline_pos
                while trail > 0:
                    take = min(8 << 20, trail)
                    out_sha.update(b"\x00" * take)
                    trail -= take
            else:
                fo.seek(0)
                remaining = meta["orig_file_size"]
                while remaining > 0:
                    chunk = fo.read(min(8 << 20, remaining))
                    if not chunk:
                        raise k.CodecError("Unexpected EOF hashing restored file")
                    out_sha.update(chunk)
                    remaining -= len(chunk)
        got = out_sha.digest()
        size = os.path.getsize(out_path)
        if verify_sha:
            if got != meta["orig_sha256"]:
                raise k.CodecError("KLSB v5: full-file SHA-256 mismatch after restore")
            print(f"[PASS] KLSB v5 restore is byte-identical to the original BF16 GGUF "
                  f"(SHA-256 {got.hex()}, {size:,} bytes, {time.time() - t0:.1f}s)", flush=True)
        else:
            print(f"[klsb-restore] wrote {size:,} bytes in {time.time() - t0:.1f}s "
                  f"(SHA-256 {got.hex()}; verification skipped)", flush=True)
    return {"size": size, "sha256": got.hex(), "elapsed": time.time() - t0}


def bench_klsb(q4_path, klsb_path, max_tensors=None, reps=1, chunk_elems=4 << 20):
    with open(q4_path, "rb", buffering=0) as fq, open(klsb_path, "rb", buffering=0) as fk:
        qh = read_gguf_header(fq)
        qmap = {t["name"]: t for t in qh["infos"]}
        entries, _meta5 = _klsb_open_entries(fk)
        if max_tensors:
            entries = entries[:max_tensors]
        elems = sum(e["n"] for e in entries)
        sidecar_read = sum(
            (e["rec_bytes"] + int(e.get("idx_width", 8)) * ((e["n"] + 255) // 256))
            if e.get("ver") in (2, 3, _KLSB_VERSION_V4, _KLSB_VERSION_V5, _KLSB_VERSION_V6)
            else (e["n"] + 36 * ((e["n"] + 255) // 256) + e["hi_bytes"])
            for e in entries)
        ck = 0
        dt_total = 0.0
        for _r in range(reps):
            t0 = time.perf_counter()
            for e in entries:
                for _off0, u16 in _klsb_decode_tensor(fk, fq, e, qmap[e["name"]], qh["data_start"], chunk_elems):
                    ck ^= int(u16.sum(dtype=np.uint64)) & 0xFFFFFFFFFFFFFFFF
            dt_total += time.perf_counter() - t0
        dt = dt_total / reps
        print(f"[klsb-bench] {elems/dt/1e6:.1f} Melem/s  {2*elems/dt/1e9:.2f} GB/s decoded  "
              f"{sidecar_read/dt/1e9:.2f} GB/s sidecar  (ck={ck:#x}, reps={reps})", flush=True)


# --------------------------------------------------------------------------
# Streaming validation
# --------------------------------------------------------------------------

class BodyReader:
    """Random-access sidecar blob body with a C BitReader state."""

    def __init__(self, path, body_offset, body_len, handle=None):
        if handle is not None:
            self.f = handle
            self._own = False
        else:
            self.f = open(path, "rb", buffering=0)
            self._own = True
        self.f.seek(body_offset)
        self.remaining_file = int(body_len)
        self.buf = bytearray()
        self.state = BRState()

    def close(self):
        if self._own:
            self.f.close()

    def ensure(self, needed):
        while len(self.buf) < needed and self.remaining_file > 0:
            take = min(8 << 20, self.remaining_file, max(65536, needed - len(self.buf)))
            data = self.f.read(take)
            if not data:
                raise k.CodecError("Unexpected EOF in sidecar blob body")
            self.buf += data
            self.remaining_file -= len(data)

    def pull_all(self):
        while self.remaining_file > 0:
            take = min(8 << 20, self.remaining_file)
            data = self.f.read(take)
            if not data:
                raise k.CodecError("Unexpected EOF in sidecar blob body")
            self.buf += data
            self.remaining_file -= len(data)

    def set_buf(self):
        arr = np.frombuffer(self.buf, dtype=np.uint8)
        LIB.br_set_buf(self.state.p, _ptr(arr), arr.size)
        return arr

    def consume(self):
        consumed = LIB.br_pos(self.state.p)
        del self.buf[:consumed]

    def finish(self):
        self.pull_all()
        arr = self.set_buf()
        if LIB.br_at_end(self.state.p) and LIB.br_pos(self.state.p) == arr.size:
            return
        # Padding-tolerant: extent-packed sidecars (repack_sidecar.py) pad
        # blobs to 4 KiB with zeros after the bitstream. Accept iff the
        # unconsumed residue is entirely zero bytes.
        pos = LIB.br_pos(self.state.p)
        if pos <= arr.size and not np.any(arr[pos:]):
            return
        raise k.CodecError("Sidecar blob bitstream did not exhaust cleanly")


def _read_sidecar_index(kal_path, q4_meta, q4_align, q4_names):
    with open(kal_path, "rb", buffering=0) as f:
        hdr = f.read(KAL_HDR_SIZE)
        if len(hdr) != KAL_HDR_SIZE:
            raise k.CodecError("Truncated KAL7 header")
        magic, base_mode, pref, binding, plen, count = struct.unpack(KAL_HDR_FMT, hdr)
        if magic != k.KAL7_SIDECAR_MAGIC or base_mode != k.KAL7_BASE_Q4_0:
            raise k.CodecError("Not a KAL7 Q4-base sidecar")
        patch = read_exact_into(f, plen)
        bf_meta, bf_align, bf_names, raw_fb = k._decode_layout_patch(patch, q4_meta, q4_align, q4_names)
        entries = {}
        for _ in range(count):
            raw = read_exact_into(f, 6)
            nlen, orig_type = struct.unpack("<HI", raw)
            name_b = read_exact_into(f, nlen)
            name = name_b.decode("utf-8")
            blobs = {}
            for key in ("t_q8", "t_bf16"):
                blob_len, blob_crc = struct.unpack("<II", read_exact_into(f, 8))
                blob_off = f.tell()
                _magic, seg_len, _bb, payload_crc = struct.unpack(
                    BLOB_HDR_FMT, read_exact_into(f, 18))
                blobs[key] = {"offset": blob_off, "len": blob_len, "crc": blob_crc,
                              "seg_len": int(seg_len), "payload_crc": int(payload_crc)}
                f.seek(blob_off + blob_len)
            entries[name] = {"orig_type": orig_type, "blobs": blobs}
    return {
        "binding": binding, "pref": pref, "patch": patch,
        "bf_meta": bf_meta, "bf_align": bf_align, "bf_names": bf_names,
        "raw_fallbacks": raw_fb, "entries": entries,
    }


def _stream_binding_digest(q4_path, hdr, full=False):
    h = hashlib.sha256()
    with open(q4_path, "rb", buffering=0) as f:
        for info in hdr["infos"]:
            binding_update_name(h, info["name"], info["type"], info["dims"])
            f.seek(hdr["data_start"] + info["offset"])
            remaining = int(info["nbytes"])
            while remaining > 0:
                data = read_exact_into(f, min(8 << 20, remaining))
                h.update(data)
                remaining -= len(data)
    return h.digest() if full else h.digest()[:16]


def _stream_equal(fa, fb, nbytes):
    remaining = int(nbytes)
    while remaining > 0:
        take = min(8 << 20, remaining)
        da = read_exact_into(fa, take)
        db = read_exact_into(fb, take)
        if da != db:
            return False
        remaining -= take
    return True


def _blob_crc_and_header(kal_path, blob):
    crc = 0
    with open(kal_path, "rb", buffering=0) as f:
        f.seek(blob["offset"])
        remaining = int(blob["len"])
        while remaining > 0:
            data = read_exact_into(f, min(8 << 20, remaining))
            crc = zlib.crc32(data, crc)
            remaining -= len(data)
    return crc & 0xFFFFFFFF


def validate_streaming(orig_path, q4_path, kal_path, chunk_elems=1 << 20,
                       check_sidecar_sha=True):
    if chunk_elems % 256 != 0:
        raise ValueError("chunk_elems must be a multiple of 256")
    t0 = time.time()
    with open(orig_path, "rb", buffering=0) as forg, \
            open(q4_path, "rb", buffering=0) as fq4:
        ohdr = read_gguf_header(forg)
        qhdr = read_gguf_header(fq4)
        q4_by_name = {t["name"]: t for t in qhdr["infos"]}
        if [t["name"] for t in ohdr["infos"]] != [t["name"] for t in qhdr["infos"]]:
            raise k.CodecError("Original/Q4 tensor order mismatch")
        index = _read_sidecar_index(
            kal_path, qhdr["meta"], qhdr["align"], [t["name"] for t in qhdr["infos"]]
        )
        if index["bf_names"] != [t["name"] for t in ohdr["infos"]]:
            raise k.CodecError("Sidecar layout patch tensor-name mismatch")
        entries = index["entries"]

        # Binding digest over the Q4 GGUF as written.
        binding = _stream_binding_digest(q4_path, qhdr)
        if binding != index["binding"]:
            raise k.CodecError("KAL7 binding digest mismatch")
        print("[PASS] KAL7 binding digest matches streaming Q4 GGUF hash", flush=True)

        if check_sidecar_sha:
            size = os.path.getsize(kal_path)
            sha = hashlib.sha256()
            with open(kal_path, "rb", buffering=0) as f:
                remaining = size - 32
                while remaining > 0:
                    data = f.read(min(8 << 20, remaining))
                    if not data:
                        raise k.CodecError("Unexpected EOF hashing sidecar")
                    sha.update(data)
                    remaining -= len(data)
                trailer = f.read(32)
            if sha.digest() != trailer:
                raise k.CodecError("KAL7 whole-file SHA-256 mismatch")
            print("[PASS] KAL7 whole-file SHA-256 trailer verified", flush=True)

        for idx, info in enumerate(ohdr["infos"]):
            name = info["name"]
            dims = info["dims"]
            qinfo = q4_by_name[name]
            if list(qinfo["dims"]) != list(dims):
                raise k.CodecError(f"Tensor {name!r} dims mismatch")
            seg_entries = []
            seg_keys = []
            if name in entries:
                seg_entries = [entries[name]]
                seg_keys = [name]
            else:
                si = 0
                while f"{name}#{si}" in entries:
                    seg_keys.append(f"{name}#{si}")
                    seg_entries.append(entries[f"{name}#{si}"])
                    si += 1
            if not seg_entries:
                forg.seek(ohdr["data_start"] + info["offset"])
                fq4.seek(qhdr["data_start"] + qinfo["offset"])
                if not _stream_equal(forg, fq4, info["nbytes"]):
                    raise k.CodecError(f"Copied tensor {name!r} bytes differ")
                continue

            n_total = int(math.prod(dims))
            forg.seek(ohdr["data_start"] + info["offset"])
            fq4.seek(qhdr["data_start"] + qinfo["offset"])
            seg_start = 0
            for entry, entry_name in zip(seg_entries, seg_keys):
                if entry["orig_type"] != info["type"]:
                    raise k.CodecError(f"Tensor {name!r} sidecar orig_type mismatch")
                b48 = entry["blobs"]["t_q8"]
                b4 = entry["blobs"]["t_bf16"]
                with open(kal_path, "rb", buffering=0) as f:
                    f.seek(b48["offset"])
                    magic48, n48, bb48, crc48_hdr = struct.unpack(
                        BLOB_HDR_FMT, read_exact_into(f, 18))
                    f.seek(b4["offset"])
                    magic4, n4, bb4, crc4_hdr = struct.unpack(
                        BLOB_HDR_FMT, read_exact_into(f, 18))
                seg_len = int(n48)
                if magic48 != k.KQ48_HEADER_MAGIC or bb48 != 256 or seg_len <= 0 or seg_start + seg_len > n_total:
                    raise k.CodecError(f"Tensor {name!r} KQ48 blob header mismatch")
                if magic4 != k.KAL4_HEADER_MAGIC or n4 != seg_len or bb4 != 256:
                    raise k.CodecError(f"Tensor {name!r} KAL4 blob header mismatch")

                reader48 = BodyReader(kal_path, b48["offset"] + 18, b48["len"] - 18)
                reader4 = BodyReader(kal_path, b4["offset"] + 18, b4["len"] - 18)
                crc_q8 = 0
                crc_u16 = 0
                try:
                    for s in range(0, seg_len, chunk_elems):
                        m = min(chunk_elems, seg_len - s)
                        gpos = seg_start + s
                        data = read_exact_into(forg, m * 2)
                        u16 = np.ascontiguousarray(np.frombuffer(data, dtype=np.uint16))
                        d8b_exp = np.empty(m // 32, dtype=np.uint16)
                        q8exp = np.empty(m, dtype=np.int32)
                        rc = LIB.quantize_q8_chunk(_ptr(u16), m, _ptr(d8b_exp), _ptr(q8exp))
                        if rc != 0:
                            raise k.CodecError(f"C Q8 quantize failed during validation of {name!r}")
                        expected_q8 = pack_q8_from_bits(d8b_exp, q8exp)

                        q4chunk = read_exact_into(fq4, (m // 32) * 18)
                        d8bits_out = np.empty(m // 32, dtype=np.uint16)
                        q8out = np.empty(m, dtype=np.int32)
                        reader48.ensure(16 * m + 65536)
                        arr = reader48.set_buf()
                        rc = LIB.decode_kq48_from_q4(
                            reader48.state.p, _ptr(np.frombuffer(q4chunk, dtype=np.uint8)),
                            _ptr(d8bits_out), _ptr(q8out), m, 256,
                        )
                        if rc != 0 or LIB.br_error(reader48.state.p):
                            raise k.CodecError(f"KQ48 C decode failed for tensor {name!r}")
                        del arr
                        reader48.consume()
                        rec_q8 = pack_q8_from_bits(d8bits_out, q8out)
                        if rec_q8 != expected_q8:
                            raise k.CodecError(f"Tier-2 Q8 bytes differ for tensor {name!r} at {gpos}")
                        crc_q8 = zlib.crc32(rec_q8, crc_q8)

                        u16_out = np.empty(m, dtype=np.uint16)
                        reader4.ensure(16 * m + 65536)
                        arr = reader4.set_buf()
                        rc = LIB.decode_kal4_chunk(
                            reader4.state.p, _ptr(d8bits_out), _ptr(q8out), _ptr(u16_out), m, 256
                        )
                        if rc != 0 or LIB.br_error(reader4.state.p):
                            raise k.CodecError(f"KAL4 C decode failed for tensor {name!r}")
                        del arr
                        reader4.consume()
                        if not np.array_equal(u16_out, u16):
                            raise k.CodecError(f"Tier-4 BF16 bits differ for tensor {name!r} at {gpos}")
                        crc_u16 = zlib.crc32(data, crc_u16)
                    reader48.finish()
                    reader4.finish()
                finally:
                    reader48.close()
                    reader4.close()
                if (crc_q8 & 0xFFFFFFFF) != crc48_hdr:
                    raise k.CodecError(f"Tensor {name!r} KQ48 payload CRC mismatch")
                if (crc_u16 & 0xFFFFFFFF) != crc4_hdr:
                    raise k.CodecError(f"Tensor {name!r} KAL4 payload CRC mismatch")
                if _blob_crc_and_header(kal_path, b48) != b48["crc"]:
                    raise k.CodecError(f"Tensor {name!r} KQ48 container CRC mismatch")
                if _blob_crc_and_header(kal_path, b4) != b4["crc"]:
                    raise k.CodecError(f"Tensor {name!r} KAL4 container CRC mismatch")
                seg_start += seg_len
            if seg_start != n_total:
                raise k.CodecError(f"Tensor {name!r} sidecar segments cover {seg_start} of {n_total} elements")
            if (idx + 1) % 25 == 0 or idx + 1 == len(ohdr["infos"]):
                print(f"[stream] validated tensor {idx + 1}/{len(ohdr['infos'])} ({name}) "
                      f"tier2+tier4 elapsed={time.time() - t0:.1f}s", flush=True)

    elapsed = time.time() - t0
    print(f"[PASS] streaming validation: tier-2 Q8 bytes and tier-4 BF16 bits are exact "
          f"for every tensor ({elapsed:.1f}s)")
    return {"elapsed": elapsed}


def _q12h_check_task(task):
    path, data_start, offset, name, start, m = task
    with open(path, "rb", buffering=0) as f:
        f.seek(data_start + offset + start * 2)
        data = read_exact_into(f, m * 2)
    u = np.ascontiguousarray(np.frombuffer(data, dtype=np.uint16))
    nb = m // 256
    enc = np.empty(nb * 412, dtype=np.uint8)
    ok = np.empty(nb, dtype=np.int32)
    rc = LIB.q12h_encode_chunk(_ptr(u), m, _ptr(enc), _ptr(ok))
    if rc != 0:
        raise k.CodecError(f"C Q12H encode failed for {name!r} at {start}")
    dec = np.empty(m, dtype=np.uint16)
    rc = LIB.q12h_decode_chunk(_ptr(enc), m, _ptr(dec))
    if rc != 0:
        raise k.CodecError(f"C Q12H decode failed for {name!r} at {start}")
    mask = np.repeat(ok.astype(bool), 256)
    if not np.array_equal(dec[mask], u[mask]):
        raise k.CodecError(f"Q12H tier3 mismatch in {name!r} at {start}")
    ok_blocks = int(ok.sum())
    return (ok_blocks * 256, nb - ok_blocks)


def _hb_worker_init(hb_path):
    """Pool worker initializer: self-exit if the main process stops
    touching the heartbeat file (orphan prevention after hard kills --
    daemon pool workers otherwise linger on Windows)."""
    import threading

    def _watch():
        while True:
            time.sleep(2)
            try:
                if time.time() - os.path.getmtime(hb_path) > 30:
                    os._exit(3)
            except OSError:
                pass

    threading.Thread(target=_watch, daemon=True).start()


def _hb_start(hb_path):
    """Touch hb_path every 2 s from a daemon thread; returns stop()."""
    import threading
    stop = threading.Event()

    def _touch():
        while not stop.is_set():
            try:
                with open(hb_path, "a"):
                    pass
                os.utime(hb_path, None)
            except OSError:
                pass
            stop.wait(2)

    threading.Thread(target=_touch, daemon=True).start()
    return stop.set


class _hb_pool:
    """ProcessPoolExecutor context manager with heartbeat orphan watchdog."""

    def __init__(self, hb_path, nworkers):
        self.hb_path = hb_path
        self.nworkers = nworkers

    def __enter__(self):
        from concurrent.futures import ProcessPoolExecutor
        self._stop = _hb_start(self.hb_path)
        self._pool = ProcessPoolExecutor(
            max_workers=self.nworkers,
            initializer=_hb_worker_init,
            initargs=(self.hb_path,),
        )
        return self._pool

    def __exit__(self, *exc):
        try:
            self._pool.__exit__(*exc)
        finally:
            self._stop()
            try:
                os.remove(self.hb_path)
            except OSError:
                pass
        return False


def validate_tier3_q12h(orig_path, chunk_elems=1 << 20, workers=0):
    """Parallel C-accelerated Q12H encode/decode exactness check."""
    if chunk_elems % 256 != 0:
        raise ValueError("chunk_elems must be a multiple of 256")
    t0 = time.time()
    tasks = []
    with open(orig_path, "rb", buffering=0) as f:
        hdr = read_gguf_header(f)
        for info in hdr["infos"]:
            if info["type"] != k.GGML_TYPE_BF16 or len(info["dims"]) < 2 or info["dims"][0] % 256 != 0:
                continue
            n = int(math.prod(info["dims"]))
            for s in range(0, n, chunk_elems):
                m = min(chunk_elems, n - s)
                if m % 256 != 0:
                    m = (m // 256) * 256
                if m <= 0:
                    continue
                tasks.append((orig_path, hdr["data_start"], int(info["offset"]), info["name"], int(s), int(m)))
    checked = 0
    fallback_blocks = 0
    if workers == 1:
        for task in tasks:
            c, fb = _q12h_check_task(task)
            checked += c
            fallback_blocks += fb
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        nworkers = workers or min(20, os.cpu_count() or 1)
        done = 0
        with _hb_pool(orig_path + ".heartbeat", nworkers) as pool:
            futs = [pool.submit(_q12h_check_task, task) for task in tasks]
            for fut in as_completed(futs):
                c, fb = fut.result()
                checked += c
                fallback_blocks += fb
                done += 1
                if done % 500 == 0 or done == len(tasks):
                    print(f"[stream] Q12H tier3 validated {done}/{len(tasks)} chunks "
                          f"elapsed={time.time() - t0:.1f}s", flush=True)
    elapsed = time.time() - t0
    print(f"[PASS] streaming Q12H tier-3 check: {checked:,} values round-trip exactly; "
          f"{fallback_blocks} block(s) fall back to BF16 in tier 3 ({elapsed:.1f}s)")
    return {"checked": checked, "fallback_blocks": fallback_blocks, "elapsed": elapsed}


def _restore_segment_task(task):
    (q4_path, kal_path, out_path, q4_off, out_off, seg_len, b48_off, b48_len,
     b4_off, b4_len, crc48_hdr, crc4_hdr, chunk_elems, name) = task
    fq = open(q4_path, "rb", buffering=0)
    fo = open(out_path, "r+b", buffering=0)
    r48 = BodyReader(kal_path, b48_off + 18, b48_len - 18)
    r4 = BodyReader(kal_path, b4_off + 18, b4_len - 18)
    crc_q8 = 0
    crc_u16 = 0
    try:
        fq.seek(q4_off)
        fo.seek(out_off)
        for s in range(0, seg_len, chunk_elems):
            m = min(chunk_elems, seg_len - s)
            q4chunk = read_exact_into(fq, (m // 32) * 18)
            d8bits_out = np.empty(m // 32, dtype=np.uint16)
            q8out = np.empty(m, dtype=np.int32)
            r48.ensure(8 * m + 65536)
            arr48 = r48.set_buf()
            rc = LIB.decode_kq48_from_q4(
                r48.state.p, _ptr(np.frombuffer(q4chunk, dtype=np.uint8)),
                _ptr(d8bits_out), _ptr(q8out), m, 256,
            )
            if rc != 0 or LIB.br_error(r48.state.p):
                raise k.CodecError(f"KQ48 C decode failed for tensor {name!r}")
            del arr48
            r48.consume()
            crc_q8 = zlib.crc32(pack_q8_from_bits(d8bits_out, q8out), crc_q8)
            u16_out = np.empty(m, dtype=np.uint16)
            r4.ensure(8 * m + 65536)
            arr4 = r4.set_buf()
            rc = LIB.decode_kal4_chunk(
                r4.state.p, _ptr(d8bits_out), _ptr(q8out), _ptr(u16_out), m, 256
            )
            if rc != 0 or LIB.br_error(r4.state.p):
                raise k.CodecError(f"KAL4 C decode failed for tensor {name!r}")
            del arr4
            r4.consume()
            chunk_bytes = u16_out.tobytes()
            crc_u16 = zlib.crc32(chunk_bytes, crc_u16)
            fo.write(chunk_bytes)
        r48.finish()
        r4.finish()
    finally:
        r48.close()
        r4.close()
        fq.close()
        fo.close()
    if (crc_q8 & 0xFFFFFFFF) != crc48_hdr:
        raise k.CodecError(f"Tensor {name!r} KQ48 payload CRC mismatch")
    if (crc_u16 & 0xFFFFFFFF) != crc4_hdr:
        raise k.CodecError(f"Tensor {name!r} KAL4 payload CRC mismatch")
    return (name, seg_len)


def _restore_batch_task(batch):
    """Decode a run of consecutive segments with persistent file handles."""
    total_elems = 0
    fq = fo = kal48 = kal4 = None
    try:
        for (q4_path, kal_path, out_path, q4_off, out_off, seg_len, b48_off, b48_len,
             b4_off, b4_len, crc48_hdr, crc4_hdr, chunk_elems, name) in batch:
            if fq is None:
                fq = open(q4_path, "rb", buffering=0)
                fo = open(out_path, "r+b", buffering=0)
                kal48 = open(kal_path, "rb", buffering=0)
                kal4 = open(kal_path, "rb", buffering=0)
            r48 = BodyReader(kal_path, b48_off + 18, b48_len - 18, handle=kal48)
            r4 = BodyReader(kal_path, b4_off + 18, b4_len - 18, handle=kal4)
            crc_q8 = 0
            crc_u16 = 0
            try:
                fq.seek(q4_off)
                fo.seek(out_off)
                for s in range(0, seg_len, chunk_elems):
                    m = min(chunk_elems, seg_len - s)
                    q4chunk = read_exact_into(fq, (m // 32) * 18)
                    d8bits_out = np.empty(m // 32, dtype=np.uint16)
                    q8out = np.empty(m, dtype=np.int32)
                    r48.ensure(8 * m + 65536)
                    arr48 = r48.set_buf()
                    rc = LIB.decode_kq48_from_q4(
                        r48.state.p, _ptr(np.frombuffer(q4chunk, dtype=np.uint8)),
                        _ptr(d8bits_out), _ptr(q8out), m, 256,
                    )
                    if rc != 0 or LIB.br_error(r48.state.p):
                        raise k.CodecError(f"KQ48 C decode failed for tensor {name!r}")
                    del arr48
                    r48.consume()
                    crc_q8 = zlib.crc32(pack_q8_from_bits(d8bits_out, q8out), crc_q8)
                    u16_out = np.empty(m, dtype=np.uint16)
                    r4.ensure(8 * m + 65536)
                    arr4 = r4.set_buf()
                    rc = LIB.decode_kal4_chunk(
                        r4.state.p, _ptr(d8bits_out), _ptr(q8out), _ptr(u16_out), m, 256
                    )
                    if rc != 0 or LIB.br_error(r4.state.p):
                        raise k.CodecError(f"KAL4 C decode failed for tensor {name!r}")
                    del arr4
                    r4.consume()
                    chunk_bytes = u16_out.tobytes()
                    crc_u16 = zlib.crc32(chunk_bytes, crc_u16)
                    fo.write(chunk_bytes)
                r48.finish()
                r4.finish()
            finally:
                r48.close()
                r4.close()
            if (crc_q8 & 0xFFFFFFFF) != crc48_hdr:
                raise k.CodecError(f"Tensor {name!r} KQ48 payload CRC mismatch")
            if (crc_u16 & 0xFFFFFFFF) != crc4_hdr:
                raise k.CodecError(f"Tensor {name!r} KAL4 payload CRC mismatch")
            total_elems += seg_len
    finally:
        for fh in (fq, fo, kal48, kal4):
            if fh is not None:
                fh.close()
    return (len(batch), total_elems)


def _preallocate_parallel(path, lo, hi, nthreads=16):
    """Zero-fill [lo, hi) of an existing file in parallel slices.

    Contiguous extents make later random seek-writes several times faster
    than a sparse file (measured 0.85 vs 0.22 GB/s at 4 GiB scale), and
    multi-threaded zero-fill saturates aggregate write bandwidth
    (~0.76 GB/s) vs ~190 s single-threaded NTFS truncate zero-fill.
    """
    import threading
    if hi <= lo:
        return
    n = max(1, min(nthreads, os.cpu_count() or 1))
    bounds = [lo + (hi - lo) * i // n for i in range(n + 1)]
    chunk = b"\x00" * (1 << 22)

    def _fill(a, b):
        with open(path, "r+b", buffering=0) as f:
            pos = a
            while pos < b:
                w = chunk if b - pos >= len(chunk) else chunk[:b - pos]
                f.seek(pos)
                f.write(w)
                pos += len(w)

    ths = [threading.Thread(target=_fill, args=(bounds[i], bounds[i + 1]))
           for i in range(n)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()


def restore_streaming_parallel(q4_path, kal_path, out_path, chunk_elems=4 << 20,
                               workers=0, skip_binding=False):
    """Parallel tier-4 restore; segments decode in worker processes.

    Inference never uses this path: llama.cpp runs the plain Q4_0 GGUF at
    native Q4 speed and never touches the sidecar.  This restore exists to
    prove (and materialize) bit-exact BF16 on demand.
    """
    if chunk_elems % 256 != 0:
        raise ValueError("chunk_elems must be a multiple of 256")
    t0 = time.time()
    with open(q4_path, "rb", buffering=0) as fq4:
        qhdr = read_gguf_header(fq4)
        q4_by_name = {t["name"]: t for t in qhdr["infos"]}
        index = _read_sidecar_index(
            kal_path, qhdr["meta"], qhdr["align"], [t["name"] for t in qhdr["infos"]]
        )
        entries = index["entries"]
        bf_meta = index["bf_meta"]
        bf_align = index["bf_align"]
        bf_names = index["bf_names"]
        raw_fb = index["raw_fallbacks"]
        if not skip_binding:
            if _stream_binding_digest(q4_path, qhdr) != index["binding"]:
                raise k.CodecError("KAL7 binding digest mismatch")
            print("[PASS] KAL7 binding digest matches Q4 GGUF", flush=True)

        out_infos = []
        for name in bf_names:
            if name in raw_fb:
                ot, odims, _odata = raw_fb[name]
                out_infos.append({"name": name, "dims": list(odims), "type": ot,
                                  "out_nbytes": k.ggml_nbytes(ot, odims)})
            elif name in entries or f"{name}#0" in entries:
                seg0 = entries.get(name) or entries[f"{name}#0"]
                dims = list(q4_by_name[name]["dims"])
                out_infos.append({"name": name, "dims": dims, "type": seg0["orig_type"],
                                  "out_nbytes": int(math.prod(dims)) * 2})
            else:
                qi = q4_by_name[name]
                out_infos.append({"name": name, "dims": list(qi["dims"]), "type": qi["type"],
                                  "out_nbytes": int(qi["nbytes"])})
        dummy = [dict(t, offset=0) for t in out_infos]
        header_len = len(serialize_header(bf_meta, dummy, bf_align))
        data_start = align_up(header_len, bf_align)
        for t, off in zip(out_infos, aligned_offsets(out_infos, bf_align)):
            t["offset"] = off
        total_size = data_start + (out_infos[-1]["offset"] + align_up(int(out_infos[-1]["out_nbytes"]), bf_align) if out_infos else 0)

        # Create output, write header, pre-size (zero-filled) for segment writes.
        with open(out_path, "w+b", buffering=0) as fout:
            fout.write(serialize_header(bf_meta, out_infos, bf_align))
            pad = data_start - fout.tell()
            if pad > 0:
                fout.write(b"\x00" * pad)
            # Sparse extend (seek-write last byte). Parallel zero-fill
            # preallocation was measured net-negative at 97 GB scale
            # (627 s setup; drive writeback throttles to ~0.16 GB/s long-run).
            if total_size > 0:
                fout.seek(total_size - 1)
                fout.write(b"\x00")

        # Build segment tasks (blob headers already captured by the index scan).
        tasks = []
        copies = []  # (name, out_file_offset, kind, payload)
        if True:
            for info in out_infos:
                name = info["name"]
                out_off = data_start + info["offset"]
                seg_entries = []
                if name in entries:
                    seg_entries = [entries[name]]
                else:
                    si = 0
                    while f"{name}#{si}" in entries:
                        seg_entries.append(entries[f"{name}#{si}"])
                        si += 1
                if seg_entries:
                    qinfo = q4_by_name[name]
                    q_tensor_off = qhdr["data_start"] + qinfo["offset"]
                    seg_start = 0
                    for entry in seg_entries:
                        b48 = entry["blobs"]["t_q8"]
                        b4 = entry["blobs"]["t_bf16"]
                        seg_len = b48["seg_len"]
                        crc48_hdr = b48["payload_crc"]
                        crc4_hdr = b4["payload_crc"]
                        tasks.append((
                            q4_path, kal_path, out_path,
                            q_tensor_off + (seg_start // 32) * 18,
                            out_off + seg_start * 2,
                            int(seg_len), int(b48["offset"]), int(b48["len"]),
                            int(b4["offset"]), int(b4["len"]),
                            int(crc48_hdr), int(crc4_hdr), int(chunk_elems), name,
                        ))
                        seg_start += int(seg_len)
                elif name in raw_fb:
                    copies.append((name, out_off, "raw", raw_fb[name][2]))
                else:
                    qi = q4_by_name[name]
                    copies.append((name, out_off, "copy",
                                   (qhdr["data_start"] + qi["offset"], int(qi["nbytes"]))))

        nworkers = workers or min(20, os.cpu_count() or 1)
        done_elems = 0
        done_tasks = 0
        total_elems = sum(t[5] for t in tasks)
        # Batch consecutive tiles per worker: sequential IO + persistent handles.
        batch_tiles = 256 if len(tasks) > 2000 else 1
        batches = [tasks[i:i + batch_tiles] for i in range(0, len(tasks), batch_tiles)]
        print(f"[restore] {len(tasks)} segments in {len(batches)} batches, {total_elems:,} elements, "
              f"workers={nworkers}, binding+setup elapsed={time.time() - t0:.1f}s", flush=True)
        if nworkers == 1:
            for batch in batches:
                _nb, seg_elems = _restore_batch_task(batch)
                done_elems += seg_elems
                done_tasks += _nb
                if done_tasks % 500 == 0 or done_tasks >= len(tasks):
                    print(f"[restore] {done_tasks}/{len(tasks)} segments "
                          f"elapsed={time.time() - t0:.1f}s", flush=True)
        else:
            from concurrent.futures import ProcessPoolExecutor, as_completed

            with _hb_pool(out_path + ".heartbeat", nworkers) as pool:
                futs = [pool.submit(_restore_batch_task, batch) for batch in batches]
                for fut in as_completed(futs):
                    _nb, seg_elems = fut.result()
                    done_elems += seg_elems
                    done_tasks += _nb
                    if done_tasks % 500 == 0 or done_tasks >= len(tasks):
                        print(f"[restore] {done_tasks}/{len(tasks)} segments "
                              f"elapsed={time.time() - t0:.1f}s", flush=True)

        # Sequential verbatim copies (small F32/copied tensors).
        if copies:
            with open(out_path, "r+b", buffering=0) as fout:
                for _name, out_off, kind, payload in copies:
                    fout.seek(out_off)
                    if kind == "raw":
                        fout.write(payload)
                    else:
                        src_off, nbytes = payload
                        fq4.seek(src_off)
                        remaining = nbytes
                        while remaining > 0:
                            data = read_exact_into(fq4, min(8 << 20, remaining))
                            fout.write(data)
                            remaining -= len(data)
    elapsed = time.time() - t0
    size = os.path.getsize(out_path)
    rate = total_elems / elapsed if elapsed > 0 else 0.0
    print(f"[PASS] parallel tier-4 restore wrote BF16 GGUF ({size:,} bytes) in {elapsed:.1f}s "
          f"({rate / 1e6:.1f} Melem/s)")
    return {"size": size, "elapsed": elapsed, "elems": total_elems}


def _tier3_segment_task(task):
    (q4_path, kal_path, out_path, q4_off, out_off, seg_len, b48_off, b48_len,
     b4_off, b4_len, chunk_elems, mode, name) = task
    fq = open(q4_path, "rb", buffering=0)
    fo = open(out_path, "r+b", buffering=0)
    r48 = BodyReader(kal_path, b48_off + 18, b48_len - 18)
    r4 = BodyReader(kal_path, b4_off + 18, b4_len - 18)
    try:
        fq.seek(q4_off)
        fo.seek(out_off)
        for s in range(0, seg_len, chunk_elems):
            m = min(chunk_elems, seg_len - s)
            q4chunk = read_exact_into(fq, (m // 32) * 18)
            d8o = np.empty(m // 32, dtype=np.uint16)
            q8o = np.empty(m, dtype=np.int32)
            r48.ensure(8 * m + 65536)
            arr48 = r48.set_buf()
            rc = LIB.decode_kq48_from_q4(
                r48.state.p, _ptr(np.frombuffer(q4chunk, dtype=np.uint8)),
                _ptr(d8o), _ptr(q8o), m, 256,
            )
            if rc != 0 or LIB.br_error(r48.state.p):
                raise k.CodecError(f"KQ48 C decode failed for tensor {name!r}")
            del arr48
            r48.consume()
            u16_out = np.empty(m, dtype=np.uint16)
            r4.ensure(8 * m + 65536)
            arr4 = r4.set_buf()
            rc = LIB.decode_kal4_chunk(
                r4.state.p, _ptr(d8o), _ptr(q8o), _ptr(u16_out), m, 256
            )
            if rc != 0 or LIB.br_error(r4.state.p):
                raise k.CodecError(f"KAL4 C decode failed for tensor {name!r}")
            del arr4
            r4.consume()
            u16_out = np.ascontiguousarray(u16_out)
            if mode == "bf16":
                fo.write(u16_out.tobytes())
            else:
                nb = m // 256
                enc = np.empty(nb * 412, dtype=np.uint8)
                ok = np.empty(nb, dtype=np.int32)
                rc = LIB.q12h_encode_chunk(_ptr(u16_out), m, _ptr(enc), _ptr(ok))
                if rc != 0 or not np.all(ok):
                    raise k.CodecError(f"Q12H encode failed for tensor {name!r} at {s}")
                fo.write(enc.tobytes())
        r48.finish()
        r4.finish()
    finally:
        r48.close()
        r4.close()
        fq.close()
        fo.close()
    return (name, seg_len)


def _tier3_batch_task(batch, tmp_out=None, collect=False):
    """Decode+encode a run of consecutive segments with persistent handles.
    tmp_out given: write encoded chunks (relative to batch base offset)
    sequentially to that temp file. collect=True: return encoded chunks in
    memory [(offset, bytes), ...] for the ordered-writer pipeline."""
    total_elems = 0
    results = [] if collect else None
    batch_base = batch[0][4] if (tmp_out and batch) else 0
    fq = fo = kal48 = kal4 = None
    try:
        for (q4_path, kal_path, out_path, q4_off, out_off, seg_len, b48_off, b48_len,
             b4_off, b4_len, chunk_elems, mode, name) in batch:
            if fq is None:
                fq = open(q4_path, "rb", buffering=0)
                if not collect:
                    fo = open(tmp_out, "w+b", buffering=0) if tmp_out else open(out_path, "r+b", buffering=0)
                kal48 = open(kal_path, "rb", buffering=0)
                kal4 = open(kal_path, "rb", buffering=0)
            r48 = BodyReader(kal_path, b48_off + 18, b48_len - 18, handle=kal48)
            r4 = BodyReader(kal_path, b4_off + 18, b4_len - 18, handle=kal4)
            try:
                fq.seek(q4_off)
                if collect:
                    cur = out_off
                else:
                    fo.seek(out_off - batch_base)
                for s in range(0, seg_len, chunk_elems):
                    m = min(chunk_elems, seg_len - s)
                    q4chunk = read_exact_into(fq, (m // 32) * 18)
                    d8o = np.empty(m // 32, dtype=np.uint16)
                    q8o = np.empty(m, dtype=np.int32)
                    r48.ensure(8 * m + 65536)
                    arr48 = r48.set_buf()
                    rc = LIB.decode_kq48_from_q4(
                        r48.state.p, _ptr(np.frombuffer(q4chunk, dtype=np.uint8)),
                        _ptr(d8o), _ptr(q8o), m, 256,
                    )
                    if rc != 0 or LIB.br_error(r48.state.p):
                        raise k.CodecError(f"KQ48 C decode failed for tensor {name!r}")
                    del arr48
                    r48.consume()
                    u16_out = np.empty(m, dtype=np.uint16)
                    r4.ensure(8 * m + 65536)
                    arr4 = r4.set_buf()
                    rc = LIB.decode_kal4_chunk(
                        r4.state.p, _ptr(d8o), _ptr(q8o), _ptr(u16_out), m, 256
                    )
                    if rc != 0 or LIB.br_error(r4.state.p):
                        raise k.CodecError(f"KAL4 C decode failed for tensor {name!r}")
                    del arr4
                    r4.consume()
                    u16_out = np.ascontiguousarray(u16_out)
                    if mode == "bf16":
                        data = u16_out.tobytes()
                    else:
                        nb = m // 256
                        enc = np.empty(nb * 412, dtype=np.uint8)
                        ok = np.empty(nb, dtype=np.int32)
                        rc = LIB.q12h_encode_chunk(_ptr(u16_out), m, _ptr(enc), _ptr(ok))
                        if rc != 0 or not np.all(ok):
                            raise k.CodecError(f"Q12H encode failed for tensor {name!r} at {s}")
                        data = enc.tobytes()
                    if collect:
                        results.append((cur, data))
                        cur += len(data)
                    else:
                        fo.write(data)
                r48.finish()
                r4.finish()
            finally:
                r48.close()
                r4.close()
            total_elems += seg_len
    finally:
        for fh in (fq, fo, kal48, kal4):
            if fh is not None:
                fh.close()
    if collect:
        return (len(batch), total_elems, results)
    if tmp_out:
        return (len(batch), total_elems, tmp_out)
    return (len(batch), total_elems)


def emit_tier3_streaming(q4_path, kal_path, out_path, chunk_elems=4 << 20,
                         workers=0, skip_binding=False):
    """Parallel tier-3 emit: Q4+sidecar -> GGUF with Q12H tensors (exact BF16
    values, 12.875 bpw) where ne0%256==0, BF16 elsewhere."""
    if chunk_elems % 256 != 0:
        raise ValueError("chunk_elems must be a multiple of 256")
    t0 = time.time()
    with open(q4_path, "rb", buffering=0) as fq4:
        qhdr = read_gguf_header(fq4)
        q4_by_name = {t["name"]: t for t in qhdr["infos"]}
        index = _read_sidecar_index(
            kal_path, qhdr["meta"], qhdr["align"], [t["name"] for t in qhdr["infos"]]
        )
        entries = index["entries"]
        bf_names = index["bf_names"]
        raw_fb = index["raw_fallbacks"]
        if not skip_binding:
            if _stream_binding_digest(q4_path, qhdr) != index["binding"]:
                raise k.CodecError("KAL7 binding digest mismatch")
            print("[PASS] KAL7 binding digest matches Q4 GGUF", flush=True)
        bf_align = index["bf_align"]
        out_meta = [
            (key, et, 42 if key == "general.file_type" else v)
            for key, et, v in index["bf_meta"]
        ]
        if not any(key == "general.file_type" for key, _, _ in out_meta):
            out_meta.append(("general.file_type", k.MVT_UINT32, 42))

        def seg_entries_for(name):
            if name in entries:
                return [entries[name]]
            lst = []
            si = 0
            while f"{name}#{si}" in entries:
                lst.append(entries[f"{name}#{si}"])
                si += 1
            return lst

        out_infos = []
        modes = {}
        for name in bf_names:
            if name in raw_fb:
                ot, odims, _odata = raw_fb[name]
                out_infos.append({"name": name, "dims": list(odims), "type": ot,
                                  "out_nbytes": k.ggml_nbytes(ot, odims)})
                modes[name] = "copy"
                continue
            seg_entries = seg_entries_for(name)
            if seg_entries:
                dims = list(q4_by_name[name]["dims"])
                n = int(math.prod(dims))
                if dims[0] % 256 == 0 and n % 256 == 0:
                    modes[name] = "q12"
                    out_infos.append({"name": name, "dims": dims, "type": k.GGML_TYPE_Q12H,
                                      "out_nbytes": (n // 256) * 412})
                else:
                    modes[name] = "bf16"
                    out_infos.append({"name": name, "dims": dims, "type": k.GGML_TYPE_BF16,
                                      "out_nbytes": n * 2})
            else:
                qi = q4_by_name[name]
                modes[name] = "copy"
                out_infos.append({"name": name, "dims": list(qi["dims"]), "type": qi["type"],
                                  "out_nbytes": int(qi["nbytes"])})
        dummy = [dict(t, offset=0) for t in out_infos]
        header_len = len(serialize_header(out_meta, dummy, bf_align))
        data_start = align_up(header_len, bf_align)
        for t, off in zip(out_infos, aligned_offsets(out_infos, bf_align)):
            t["offset"] = off
        total_size = data_start + (out_infos[-1]["offset"] + align_up(int(out_infos[-1]["out_nbytes"]), bf_align) if out_infos else 0)

        with open(out_path, "w+b", buffering=0) as fout:
            fout.write(serialize_header(out_meta, out_infos, bf_align))
            pad = data_start - fout.tell()
            if pad > 0:
                fout.write(b"\x00" * pad)
            # Sparse extend (seek-write last byte). Parallel zero-fill
            # preallocation was measured net-negative at 97 GB scale
            # (627 s setup; drive writeback throttles to ~0.16 GB/s long-run).
            if total_size > 0:
                fout.seek(total_size - 1)
                fout.write(b"\x00")

        tasks = []
        copies = []
        if True:
            for info in out_infos:
                name = info["name"]
                out_off = data_start + info["offset"]
                if modes[name] == "copy":
                    if name in raw_fb:
                        copies.append((name, out_off, "raw", raw_fb[name][2]))
                    else:
                        qi = q4_by_name[name]
                        copies.append((name, out_off, "copy",
                                       (qhdr["data_start"] + qi["offset"], int(qi["nbytes"]))))
                    continue
                qinfo = q4_by_name[name]
                q_tensor_off = qhdr["data_start"] + qinfo["offset"]
                seg_start = 0
                for entry in seg_entries_for(name):
                    b48 = entry["blobs"]["t_q8"]
                    b4 = entry["blobs"]["t_bf16"]
                    seg_len = int(b48["seg_len"])
                    if modes[name] == "q12":
                        seg_out_off = out_off + (seg_start // 256) * 412
                    else:
                        seg_out_off = out_off + seg_start * 2
                    tasks.append((
                        q4_path, kal_path, out_path,
                        q_tensor_off + (seg_start // 32) * 18,
                        seg_out_off, seg_len,
                        int(b48["offset"]), int(b48["len"]),
                        int(b4["offset"]), int(b4["len"]),
                        int(chunk_elems), modes[name], name,
                    ))
                    seg_start += seg_len

        nworkers = workers or min(20, os.cpu_count() or 1)
        batch_tiles = 256 if len(tasks) > 2000 else 1
        batches = [tasks[i:i + batch_tiles] for i in range(0, len(tasks), batch_tiles)]
        print(f"[tier3] {len(tasks)} segments in {len(batches)} batches, workers={nworkers}, "
              f"binding+setup elapsed={time.time() - t0:.1f}s", flush=True)
        done = 0
        if nworkers == 1:
            for batch in batches:
                _nb, _ne = _tier3_batch_task(batch)
                done += _nb
                if done % 500 == 0 or done >= len(tasks):
                    print(f"[tier3] {done}/{len(tasks)} elapsed={time.time() - t0:.1f}s", flush=True)
        else:
            # Direct-write pipeline (best measured, 565 s): workers seek-write
            # their batches. Measured slower alternatives: in-memory collect
            # ordered writers (~1200 s, pickle transfer bound) and temp-file
            # pipeline (~900 s, extra 194 GB temp I/O). Emit is storage-bound
            # (~310 MB/s effective on this drive); decoder CPU floor is ~90 s.
            from concurrent.futures import ProcessPoolExecutor, as_completed

            with _hb_pool(out_path + ".heartbeat", nworkers) as pool:
                futs = [pool.submit(_tier3_batch_task, batch) for batch in batches]
                for fut in as_completed(futs):
                    _nb, _ne = fut.result()
                    done += _nb
                    if done % 500 == 0 or done >= len(tasks):
                        print(f"[tier3] {done}/{len(tasks)} elapsed={time.time() - t0:.1f}s", flush=True)

        if copies:
            with open(out_path, "r+b", buffering=0) as fout:
                for _name, out_off, kind, payload in copies:
                    fout.seek(out_off)
                    if kind == "raw":
                        fout.write(payload)
                    else:
                        src_off, nbytes = payload
                        fq4.seek(src_off)
                        remaining = nbytes
                        while remaining > 0:
                            data = read_exact_into(fq4, min(8 << 20, remaining))
                            fout.write(data)
                            remaining -= len(data)
    elapsed = time.time() - t0
    size = os.path.getsize(out_path)
    print(f"[PASS] tier-3 Q12H GGUF written ({size:,} bytes) in {elapsed:.1f}s")
    return {"size": size, "elapsed": elapsed}


def restore_streaming(q4_path, kal_path, out_path, chunk_elems=1 << 20):
    """Streaming tier-4 restore: Q4 GGUF + KAL7 sidecar -> exact BF16 GGUF."""
    if chunk_elems % 256 != 0:
        raise ValueError("chunk_elems must be a multiple of 256")
    t0 = time.time()
    with open(q4_path, "rb", buffering=0) as fq4:
        qhdr = read_gguf_header(fq4)
        q4_by_name = {t["name"]: t for t in qhdr["infos"]}
        index = _read_sidecar_index(
            kal_path, qhdr["meta"], qhdr["align"], [t["name"] for t in qhdr["infos"]]
        )
        entries = index["entries"]
        bf_meta = index["bf_meta"]
        bf_align = index["bf_align"]
        bf_names = index["bf_names"]
        raw_fb = index["raw_fallbacks"]
        if _stream_binding_digest(q4_path, qhdr) != index["binding"]:
            raise k.CodecError("KAL7 binding digest mismatch")
        print("[PASS] KAL7 binding digest matches Q4 GGUF", flush=True)

        out_infos = []
        for name in bf_names:
            if name in raw_fb:
                ot, odims, _odata = raw_fb[name]
                out_infos.append({"name": name, "dims": list(odims), "type": ot,
                                  "out_nbytes": k.ggml_nbytes(ot, odims)})
            elif name in entries or any(f"{name}#0" in entries for _ in [0]) or f"{name}#0" in entries:
                seg0 = entries.get(name) or entries[f"{name}#0"]
                dims = list(q4_by_name[name]["dims"])
                out_infos.append({"name": name, "dims": dims, "type": seg0["orig_type"],
                                  "out_nbytes": int(math.prod(dims)) * 2})
            else:
                qi = q4_by_name[name]
                out_infos.append({"name": name, "dims": list(qi["dims"]), "type": qi["type"],
                                  "out_nbytes": int(qi["nbytes"])})
        dummy = [dict(t, offset=0) for t in out_infos]
        header_len = len(serialize_header(bf_meta, dummy, bf_align))
        data_start = align_up(header_len, bf_align)
        for t, off in zip(out_infos, aligned_offsets(out_infos, bf_align)):
            t["offset"] = off

        with open(out_path, "w+b", buffering=0) as fout:
            fout.write(serialize_header(bf_meta, out_infos, bf_align))
            pad = data_start - fout.tell()
            if pad > 0:
                fout.write(b"\x00" * pad)
            for idx, info in enumerate(out_infos):
                name = info["name"]
                target = data_start + info["offset"]
                if fout.tell() < target:
                    fout.write(b"\x00" * (target - fout.tell()))
                seg_entries = []
                seg_keys = []
                if name in entries:
                    seg_entries = [entries[name]]
                    seg_keys = [name]
                else:
                    si = 0
                    while f"{name}#{si}" in entries:
                        seg_keys.append(f"{name}#{si}")
                        seg_entries.append(entries[f"{name}#{si}"])
                        si += 1
                if seg_entries:
                    qinfo = q4_by_name[name]
                    fq4.seek(qhdr["data_start"] + qinfo["offset"])
                    for entry in seg_entries:
                        b48 = entry["blobs"]["t_q8"]
                        b4 = entry["blobs"]["t_bf16"]
                        with open(kal_path, "rb", buffering=0) as f:
                            f.seek(b48["offset"])
                            _m48, seg_len, _b48, crc48_hdr = struct.unpack(
                                BLOB_HDR_FMT, read_exact_into(f, 18))
                            f.seek(b4["offset"])
                            _m4, _n4, _b4len, crc4_hdr = struct.unpack(
                                BLOB_HDR_FMT, read_exact_into(f, 18))
                        reader48 = BodyReader(kal_path, b48["offset"] + 18, b48["len"] - 18)
                        reader4 = BodyReader(kal_path, b4["offset"] + 18, b4["len"] - 18)
                        crc_q8 = 0
                        crc_u16 = 0
                        try:
                            for s in range(0, seg_len, chunk_elems):
                                m = min(chunk_elems, seg_len - s)
                                q4chunk = read_exact_into(fq4, (m // 32) * 18)
                                d8bits_out = np.empty(m // 32, dtype=np.uint16)
                                q8out = np.empty(m, dtype=np.int32)
                                reader48.ensure(16 * m + 65536)
                                arr48 = reader48.set_buf()
                                rc = LIB.decode_kq48_from_q4(
                                    reader48.state.p, _ptr(np.frombuffer(q4chunk, dtype=np.uint8)),
                                    _ptr(d8bits_out), _ptr(q8out), m, 256,
                                )
                                if rc != 0 or LIB.br_error(reader48.state.p):
                                    raise k.CodecError(f"KQ48 C decode failed for tensor {name!r}")
                                del arr48
                                reader48.consume()
                                crc_q8 = zlib.crc32(pack_q8_from_bits(d8bits_out, q8out), crc_q8)
                                u16_out = np.empty(m, dtype=np.uint16)
                                reader4.ensure(16 * m + 65536)
                                arr4 = reader4.set_buf()
                                rc = LIB.decode_kal4_chunk(
                                    reader4.state.p, _ptr(d8bits_out), _ptr(q8out), _ptr(u16_out), m, 256
                                )
                                if rc != 0 or LIB.br_error(reader4.state.p):
                                    raise k.CodecError(f"KAL4 C decode failed for tensor {name!r}")
                                del arr4
                                reader4.consume()
                                chunk_bytes = u16_out.tobytes()
                                crc_u16 = zlib.crc32(chunk_bytes, crc_u16)
                                fout.write(chunk_bytes)
                            reader48.finish()
                            reader4.finish()
                        finally:
                            reader48.close()
                            reader4.close()
                        if (crc_q8 & 0xFFFFFFFF) != crc48_hdr:
                            raise k.CodecError(f"Tensor {name!r} KQ48 payload CRC mismatch")
                        if (crc_u16 & 0xFFFFFFFF) != crc4_hdr:
                            raise k.CodecError(f"Tensor {name!r} KAL4 payload CRC mismatch")
                elif name in raw_fb:
                    fout.write(raw_fb[name][2])
                else:
                    qi = q4_by_name[name]
                    fq4.seek(qhdr["data_start"] + qi["offset"])
                    remaining = int(qi["nbytes"])
                    while remaining > 0:
                        data = read_exact_into(fq4, min(8 << 20, remaining))
                        fout.write(data)
                        remaining -= len(data)
                pad_len = align_up(int(info["out_nbytes"]), bf_align) - int(info["out_nbytes"])
                if pad_len > 0:
                    fout.write(b"\x00" * pad_len)
                if (idx + 1) % 25 == 0 or idx + 1 == len(out_infos):
                    print(f"[stream] restored tensor {idx + 1}/{len(out_infos)} ({name}) "
                          f"elapsed={time.time() - t0:.1f}s", flush=True)
    elapsed = time.time() - t0
    size = os.path.getsize(out_path)
    print(f"[PASS] streaming tier-4 restore wrote BF16 GGUF ({size:,} bytes) in {elapsed:.1f}s")
    return {"size": size, "elapsed": elapsed}


def _resegment_encode_blob(bw, fn, args):
    n_elems = args[-2]
    cap = 8 * int(n_elems) + 4096
    buf = np.empty(int(cap), dtype=np.uint8)
    LIB.bw_set_buf(bw.p, _ptr(buf), int(cap))
    rc = fn(bw.p, *args)
    if rc != 0:
        raise k.CodecError("C encode failed during re-segmentation")
    total = LIB.bw_finish(bw.p)
    if total < 0:
        raise k.CodecError("C encode finish failed during re-segmentation")
    return buf[:total].tobytes()


def _resegment_tile_task(task):
    (bf16_path, bf16_off, q4_path, q4_off, entry_name, orig_type, tile_len) = task
    with open(bf16_path, "rb", buffering=0) as f:
        f.seek(bf16_off)
        data = read_exact_into(f, tile_len * 2)
    u16 = np.ascontiguousarray(np.frombuffer(data, dtype=np.uint16))
    nb = tile_len // 32
    d8bits = np.empty(nb, dtype=np.uint16)
    q8flat = np.empty(tile_len, dtype=np.int32)
    rc = LIB.quantize_q8_chunk(_ptr(u16), tile_len, _ptr(d8bits), _ptr(q8flat))
    if rc != 0:
        raise k.CodecError("C Q8 quantize failed during re-segmentation")
    q8bytes = pack_q8_from_bits(d8bits, q8flat)
    with open(q4_path, "rb", buffering=0) as f:
        f.seek(q4_off)
        q4chunk = read_exact_into(f, nb * 18)
    d4_f64, q4s = k.decode_ggml_q4_0_blocks(q4chunk, tile_len)
    d4bits = np.ascontiguousarray(d4_f64.astype(np.float16).view(np.uint16))
    q4flat = np.ascontiguousarray(q4s.reshape(-1).astype(np.int32))

    bw = BWState()
    body48 = _resegment_encode_blob(
        bw, LIB.encode_kq48_chunk_v2,
        (_ptr(d4bits), _ptr(q4flat), _ptr(d8bits), _ptr(q8flat), tile_len, 256))
    hdr48 = struct.pack(BLOB_HDR_FMT, k.KQ48_HEADER_MAGIC, tile_len, 256,
                        zlib.crc32(q8bytes) & 0xFFFFFFFF)
    blob48 = hdr48 + body48

    bw = BWState()
    body4 = _resegment_encode_blob(
        bw, LIB.encode_kal4_chunk,
        (_ptr(u16), _ptr(d8bits), _ptr(q8flat), tile_len, 256))
    hdr4 = struct.pack(BLOB_HDR_FMT, k.KAL4_HEADER_MAGIC, tile_len, 256,
                       zlib.crc32(data) & 0xFFFFFFFF)
    blob4 = hdr4 + body4

    name_b = entry_name.encode("utf-8")
    out = bytearray()
    out += struct.pack("<HI", len(name_b), orig_type)
    out += name_b
    out += struct.pack("<II", len(blob48), zlib.crc32(blob48) & 0xFFFFFFFF)
    out += blob48
    out += struct.pack("<II", len(blob4), zlib.crc32(blob4) & 0xFFFFFFFF)
    out += blob4
    return bytes(out)


def resegment_sidecar(bf16_path, q4_path, kal_v1_path, kal_v2_path,
                      tile_elems=4 << 20, workers=0):
    """Re-encode the sidecar at tile granularity (engram v2)."""
    if tile_elems % 256 != 0:
        raise ValueError("tile_elems must be a multiple of 256")
    t0 = time.time()
    with open(kal_v1_path, "rb", buffering=0) as f:
        hdr = f.read(KAL_HDR_SIZE)
        magic, base_mode, pref, binding, plen, _count = struct.unpack(KAL_HDR_FMT, hdr)
        patch = read_exact_into(f, plen)
    with open(bf16_path, "rb", buffering=0) as f:
        bhdr = read_gguf_header(f)
    with open(q4_path, "rb", buffering=0) as f:
        qhdr = read_gguf_header(f)
    q_by_name = {t["name"]: t for t in qhdr["infos"]}

    tasks = []
    for info in bhdr["infos"]:
        if not is_eligible(info):
            continue
        name = info["name"]
        n = int(math.prod(info["dims"]))
        ntiles = (n + tile_elems - 1) // tile_elems
        qinfo = q_by_name[name]
        for ti in range(ntiles):
            start = ti * tile_elems
            m = min(tile_elems, n - start)
            entry_name = name if ntiles == 1 else f"{name}#{ti}"
            tasks.append((
                str(bf16_path),
                bhdr["data_start"] + info["offset"] + start * 2,
                str(q4_path),
                qhdr["data_start"] + qinfo["offset"] + (start // 32) * 18,
                entry_name,
                int(info["type"]),
                int(m),
            ))
    nworkers = workers or min(20, os.cpu_count() or 1)
    print(f"[resegment] {len(tasks)} tiles of <={tile_elems} elems, workers={nworkers}", flush=True)

    with open(kal_v2_path, "w+b", buffering=0) as fout:
        fout.write(b"\x00" * KAL_HDR_SIZE)
        fout.write(patch)
        body_end = fout.tell()
        done = 0
        if nworkers == 1:
            results = (_resegment_tile_task(t) for t in tasks)
            for entry_bytes in results:
                fout.write(entry_bytes)
                body_end += len(entry_bytes)
                done += 1
                if done % 500 == 0 or done == len(tasks):
                    print(f"[resegment] {done}/{len(tasks)} elapsed={time.time() - t0:.1f}s", flush=True)
        else:
            from concurrent.futures import ProcessPoolExecutor

            with _hb_pool(kal_v2_path + ".heartbeat", nworkers) as pool:
                for entry_bytes in pool.map(_resegment_tile_task, tasks, chunksize=4):
                    fout.write(entry_bytes)
                    body_end += len(entry_bytes)
                    done += 1
                    if done % 500 == 0 or done == len(tasks):
                        print(f"[resegment] {done}/{len(tasks)} elapsed={time.time() - t0:.1f}s", flush=True)
        fout.seek(0)
        fout.write(struct.pack(KAL_HDR_FMT, k.KAL7_SIDECAR_MAGIC, base_mode, pref,
                               binding, len(patch), len(tasks)))
        sha = hashlib.sha256()
        fout.seek(0)
        remaining = body_end
        while remaining > 0:
            data = fout.read(min(8 << 20, remaining))
            if not data:
                raise k.CodecError("Unexpected EOF hashing v2 sidecar")
            sha.update(data)
            remaining -= len(data)
        fout.seek(body_end)
        fout.write(sha.digest())
        fout.truncate(body_end + 32)
    size = os.path.getsize(kal_v2_path)
    print(f"[PASS] engram v2 sidecar written ({size:,} bytes, {len(tasks)} entries) "
          f"in {time.time() - t0:.1f}s")
    return {"size": size, "entries": len(tasks), "elapsed": time.time() - t0}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pq = sub.add_parser("quantize")
    pq.add_argument("bf16")
    pq.add_argument("-o", "--out-q4", required=True)
    pq.add_argument("-k", "--out-kal", required=True)
    pq.add_argument("--chunk-elems", type=int, default=1 << 20)
    pq.add_argument("--segment-elems", type=int, default=1 << 29)
    pv = sub.add_parser("validate")
    pv.add_argument("orig")
    pv.add_argument("q4")
    pv.add_argument("kal")
    pv.add_argument("--chunk-elems", type=int, default=1 << 20)
    pv.add_argument("--skip-sidecar-sha", action="store_true")
    pq12 = sub.add_parser("validate-q12h")
    pq12.add_argument("orig")
    pq12.add_argument("--chunk-elems", type=int, default=4 << 20)
    pq12.add_argument("--workers", type=int, default=0)
    pr = sub.add_parser("restore")
    pr.add_argument("q4")
    pr.add_argument("kal")
    pr.add_argument("-o", "--out", required=True)
    pr.add_argument("--chunk-elems", type=int, default=4 << 20)
    pr.add_argument("--workers", type=int, default=0)
    pr.add_argument("--skip-binding", action="store_true")
    pt3 = sub.add_parser("tier3")
    pt3.add_argument("q4")
    pt3.add_argument("kal")
    pt3.add_argument("-o", "--out", required=True)
    pt3.add_argument("--chunk-elems", type=int, default=4 << 20)
    pt3.add_argument("--workers", type=int, default=0)
    pt3.add_argument("--skip-binding", action="store_true")
    prs = sub.add_parser("resegment")
    prs.add_argument("bf16")
    prs.add_argument("q4")
    prs.add_argument("kal_v1")
    prs.add_argument("-o", "--out", required=True)
    prs.add_argument("--tile-elems", type=int, default=4 << 20)
    prs.add_argument("--workers", type=int, default=0)
    pkb = sub.add_parser("klsb")
    pkb.add_argument("q4")
    pkb.add_argument("bf16")
    pkb.add_argument("-o", "--out", required=True)
    pkb.add_argument("--chunk-elems", type=int, default=4 << 20)
    pkb.add_argument("--only", default="")
    pkb.add_argument("--v4", action="store_true", help="write v4 q==0-aware compact sidecar (default)")
    pkb.add_argument("--v5", action="store_true",
                     help="write v5 exact-restore sidecar (v4 records + original-header/"
                          "binding/SHA-256/pad metadata; requires full coverage)")
    pkb.add_argument("--v6", action="store_true",
                     help="write v6 sidecar (q0 records, per-q-width bit-packed lo, compact pools; Python decoder only)")
    pkb.add_argument("--compact-pool", action=argparse.BooleanOptionalAction, default=True,
                     help="compact v4 escape-pool payload (flag bit1; default on, measured hi-widths 1-4 bits make plain 16-bit escapes never win)")
    pkb.add_argument("--v2", action="store_true", help="write interleaved-record v2 sidecar")
    pkb.add_argument("--v1", action="store_true", help="write historical v1 sidecar")
    pkv = sub.add_parser("klsb-verify")
    pkv.add_argument("q4")
    pkv.add_argument("klsb")
    pkv.add_argument("bf16", nargs="?")
    pkv.add_argument("--chunk-elems", type=int, default=4 << 20)
    pkv.add_argument("--only", default="")
    pkv.add_argument("--exact", action="store_true")
    pbn = sub.add_parser("klsb-bench")
    pbn.add_argument("q4")
    pbn.add_argument("klsb")
    pbn.add_argument("--tensors", type=int, default=0)
    pbn.add_argument("--reps", type=int, default=1)
    pbn.add_argument("--chunk-elems", type=int, default=4 << 20)
    pkr = sub.add_parser("klsb-restore")
    pkr.add_argument("q4")
    pkr.add_argument("klsb")
    pkr.add_argument("-o", "--out", required=True)
    pkr.add_argument("--chunk-elems", type=int, default=4 << 20)
    pkr.add_argument("--skip-sha", action="store_true", help="skip whole-file SHA-256 verification")
    pkq = sub.add_parser("klsb-rewrite-q0")
    pkq.add_argument("q4")
    pkq.add_argument("klsb")
    pkq.add_argument("-o", "--out", required=True)
    pkq.add_argument("--chunk-elems", type=int, default=4 << 20)
    pkq.add_argument("--only", default="")
    pkq.add_argument("--v6", action="store_true",
                     help="write v6 records (per-q-width bit-packed lo) instead of v4")
    args = ap.parse_args(argv)
    if args.cmd == "quantize":
        quantize_streaming(args.bf16, args.out_q4, args.out_kal, chunk_elems=args.chunk_elems,
                           segment_elems=args.segment_elems)
    elif args.cmd == "validate-q12h":
        validate_tier3_q12h(args.orig, chunk_elems=args.chunk_elems, workers=args.workers)
    elif args.cmd == "restore":
        restore_streaming_parallel(args.q4, args.kal, args.out, chunk_elems=args.chunk_elems,
                                   workers=args.workers, skip_binding=args.skip_binding)
    elif args.cmd == "tier3":
        emit_tier3_streaming(args.q4, args.kal, args.out, chunk_elems=args.chunk_elems,
                             workers=args.workers, skip_binding=args.skip_binding)
    elif args.cmd == "resegment":
        resegment_sidecar(args.bf16, args.q4, args.kal_v1, args.out,
                          tile_elems=args.tile_elems, workers=args.workers)
    elif args.cmd == "klsb":
        if (args.v5 or args.v6) and (args.v1 or args.v2) or (args.v5 and args.v6):
            ap.error("--v5/--v6 cannot be combined with --v1/--v2 or each other")
        only = {s for s in args.only.split(",") if s} or None
        version = (_KLSB_VERSION_V6 if args.v6 else
                   (_KLSB_VERSION_V5 if args.v5
                    else (1 if args.v1 else (2 if args.v2 else _KLSB_VERSION_V4))))
        build_klsb(args.q4, args.bf16, args.out, chunk_elems=args.chunk_elems, only=only,
                   version=version, compact_pool=args.compact_pool)
    elif args.cmd == "klsb-verify":
        only = {s for s in args.only.split(",") if s} or None
        return verify_klsb(args.q4, args.klsb, args.bf16, chunk_elems=args.chunk_elems,
                           only=only, exact=args.exact)
    elif args.cmd == "klsb-bench":
        bench_klsb(args.q4, args.klsb, max_tensors=args.tensors or None,
                  reps=args.reps, chunk_elems=args.chunk_elems)
    elif args.cmd == "klsb-restore":
        restore_klsb_streaming(args.q4, args.klsb, args.out, chunk_elems=args.chunk_elems,
                               verify_sha=not args.skip_sha)
    elif args.cmd == "klsb-rewrite-q0":
        only = {s for s in args.only.split(",") if s} or None
        rewrite_klsb_q0(args.q4, args.klsb, args.out, chunk_elems=args.chunk_elems, only=only,
                        version=_KLSB_VERSION_V6 if args.v6 else _KLSB_VERSION_V4)
    else:
        validate_streaming(args.orig, args.q4, args.kal, chunk_elems=args.chunk_elems,
                           check_sidecar_sha=not args.skip_sidecar_sha)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

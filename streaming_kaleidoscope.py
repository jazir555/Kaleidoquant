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
        for cand in (r"C:\msys64\usr\bin",):
            if os.path.isdir(cand):
                try:
                    os.add_dll_directory(cand)
                except OSError:
                    pass
    lib = ctypes.CDLL(str(_DLL))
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
# Streaming validation
# --------------------------------------------------------------------------

class BodyReader:
    """Random-access sidecar blob body with a C BitReader state."""

    def __init__(self, path, body_offset, body_len):
        self.f = open(path, "rb", buffering=0)
        self.f.seek(body_offset)
        self.remaining_file = int(body_len)
        self.buf = bytearray()
        self.state = BRState()

    def close(self):
        self.f.close()

    def ensure(self, needed):
        while len(self.buf) < needed and self.remaining_file > 0:
            take = min(1 << 20, self.remaining_file, max(65536, needed - len(self.buf)))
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
        arr = np.frombuffer(bytes(self.buf), dtype=np.uint8)
        LIB.br_set_buf(self.state.p, _ptr(arr), arr.size)
        return arr

    def consume(self):
        consumed = LIB.br_pos(self.state.p)
        del self.buf[:consumed]

    def finish(self):
        self.pull_all()
        arr = self.set_buf()
        if not LIB.br_at_end(self.state.p) or LIB.br_pos(self.state.p) != arr.size:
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
                blobs[key] = {"offset": f.tell(), "len": blob_len, "crc": blob_crc}
                f.seek(f.tell() + blob_len)
            entries[name] = {"orig_type": orig_type, "blobs": blobs}
    return {
        "binding": binding, "pref": pref, "patch": patch,
        "bf_meta": bf_meta, "bf_align": bf_align, "bf_names": bf_names,
        "raw_fallbacks": raw_fb, "entries": entries,
    }


def _stream_binding_digest(q4_path, hdr):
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
    return h.digest()[:16]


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
                        d4_f64, q4s = k.decode_ggml_q4_0_blocks(q4chunk, m)
                        pred = pred_bits(d4_f64)
                        d8bits_out = np.empty(m // 32, dtype=np.uint16)
                        q8out = np.empty(m, dtype=np.int32)
                        reader48.ensure(16 * m + 65536)
                        arr = reader48.set_buf()
                        rc = LIB.decode_kq48_chunk(
                            reader48.state.p, _ptr(pred),
                            _ptr(np.ascontiguousarray(d4_f64, dtype=np.float64)),
                            _ptr(np.ascontiguousarray(q4s.reshape(-1).astype(np.int32))),
                            _ptr(d8bits_out), _ptr(q8out), m, 256,
                        )
                        if rc != 0 or LIB.br_error(reader48.state.p):
                            raise k.CodecError(f"KQ48 C decode failed for tensor {name!r}")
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
        with ProcessPoolExecutor(max_workers=nworkers) as pool:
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
    args = ap.parse_args(argv)
    if args.cmd == "quantize":
        quantize_streaming(args.bf16, args.out_q4, args.out_kal, chunk_elems=args.chunk_elems,
                           segment_elems=args.segment_elems)
    elif args.cmd == "validate-q12h":
        validate_tier3_q12h(args.orig, chunk_elems=args.chunk_elems, workers=args.workers)
    else:
        validate_streaming(args.orig, args.q4, args.kal, chunk_elems=args.chunk_elems,
                           check_sidecar_sha=not args.skip_sidecar_sha)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

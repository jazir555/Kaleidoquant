#!/usr/bin/env python3
"""Streaming BF16 GGUF -> Q12H GGUF packer (lossless kaleidoscope tier-3).

Reuses kaleidoscope_quant.encode_ggml_q12h per chunk, writing the output
GGUF incrementally (no whole-file materialization). Tensors are packed with
GGML_TYPE_Q12H(43) iff BF16-typed, ndim>=2 and dims[0] % 256 == 0 (same rule
as kaleidoscope_quant.pack_q12_gguf); everything else is copied raw.
Chunks encode in parallel workers; the writer consumes them in order.

Usage: pack_q12h_stream.py in-bf16.gguf -o out-q12h.gguf [--workers N]
       [--chunk-elems N] [--only name1,name2]   (subset smoke test only)
"""
import argparse
import math
import os
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kaleidoscope_quant as kq

GGUF_MAGIC = b"GGUF"
TYPE_SIZES = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22),
              7: (32, 24), 8: (32, 34), 9: (32, 36), 10: (256, 84),
              11: (256, 110), 12: (256, 144), 13: (256, 176),
              14: (256, 210), 15: (256, 292), 24: (1, 1), 25: (1, 2),
              26: (1, 4), 27: (1, 8), 28: (1, 8), 30: (1, 2)}
VAL_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
FTYPE_Q12H = 42
TYPE_Q12H = 43
TYPE_BF16 = 30


def align_up(x, a):
    return (x + a - 1) & ~(a - 1) if a & (a - 1) == 0 else ((x + a - 1) // a) * a


class Reader:
    def __init__(self, f):
        self.f = f

    def read(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError(f"short read: wanted {n}, got {len(b)}")
        return b

    def u32(self):
        return struct.unpack("<I", self.read(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.read(8))[0]

    def string(self):
        n = self.u64()
        return self.read(n).decode("utf-8")


def skip_value(r, vt):
    if vt == 8:  # string
        r.string()
    elif vt == 9:  # array
        et = r.u32()
        ln = r.u64()
        if et == 8:
            for _ in range(ln):
                r.string()
        elif et == 9:
            raise ValueError("nested arrays unsupported")
        else:
            r.read(VAL_SIZES[et] * ln)
    else:
        r.read(VAL_SIZES[vt])


def parse_header(path):
    with open(path, "rb") as f:
        r = Reader(f)
        assert r.read(4) == GGUF_MAGIC
        version = r.u32()
        n_tensors = r.u64()
        n_kv = r.u64()
        kv_start = f.tell()
        alignment = 32
        ftype_off = None
        for _ in range(n_kv):
            key = r.string()
            vt = r.u32()
            vpos = f.tell()
            if key == "general.alignment" and vt == 4:
                alignment = r.u32()
            elif key == "general.file_type" and vt == 4:
                ftype_off = vpos
                r.read(4)
            else:
                skip_value(r, vt)
        kv_end = f.tell()
        f.seek(kv_start)
        kv_raw = bytearray(f.read(kv_end - kv_start))
        tensors = []
        for _ in range(n_tensors):
            name = r.string()
            ndim = r.u32()
            dims = [r.u64() for _ in range(ndim)]
            ttype = r.u32()
            off = r.u64()
            tensors.append(dict(name=name, dims=dims, type=ttype, offset=off))
        data_start = align_up(f.tell(), alignment)
    if ftype_off is not None:
        struct.pack_into("<I", kv_raw, ftype_off - kv_start, FTYPE_Q12H)
    return dict(version=version, n_tensors=n_tensors, n_kv=n_kv, kv_raw=bytes(kv_raw),
                alignment=alignment, tensors=tensors, data_start=data_start)


def tensor_bytes(t):
    n = math.prod(t["dims"]) if t["dims"] else 1
    be, bb = TYPE_SIZES[t["type"]]
    if n % be:
        raise ValueError(f"{t['name']}: {n} elems not divisible by block {be}")
    return n // be * bb


def is_packable(t):
    return t["type"] == TYPE_BF16 and len(t["dims"]) >= 2 and t["dims"][0] % 256 == 0


def enc_chunk(task):
    path, off, nelems = task
    with open(path, "rb") as f:
        f.seek(off)
        raw = f.read(nelems * 2)
    if len(raw) != nelems * 2:
        raise EOFError("short BF16 chunk read")
    u16 = np.frombuffer(raw, dtype="<u2")
    enc = kq.encode_ggml_q12h(u16)
    if enc is None:
        raise RuntimeError("Q12H encode failed (None) for chunk")
    return enc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bf16")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk-elems", type=int, default=4 << 20)
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    t0 = time.time()
    hdr = parse_header(args.bf16)
    alignment = hdr["alignment"]
    tensors = hdr["tensors"]
    if args.only:
        keep = set(args.only.split(","))
        tensors = [t for t in tensors if t["name"] in keep]

    for t in tensors:
        t["packed"] = is_packable(t)
        n = math.prod(t["dims"]) if t["dims"] else 1
        t["n"] = n
        t["out_bytes"] = (n // 256) * 412 if t["packed"] else tensor_bytes(t)

    # header size -> data_start (offsets are relative to data_start)
    hdr_size = 24 + len(hdr["kv_raw"])
    for t in tensors:
        hdr_size += 8 + len(t["name"].encode()) + 4 + 8 * len(t["dims"]) + 4 + 8
    data_start = align_up(hdr_size, alignment)
    cur = 0
    for t in tensors:
        t["out_off"] = cur
        cur = align_up(cur + t["out_bytes"], alignment)

    tmp = args.out + ".tmp"
    fout = open(tmp, "w+b", buffering=0)
    try:
        fout.write(GGUF_MAGIC)
        fout.write(struct.pack("<IQQ", hdr["version"], len(tensors), hdr["n_kv"]))
        fout.write(hdr["kv_raw"])
        for t in tensors:
            nb_name = t["name"].encode()
            fout.write(struct.pack("<Q", len(nb_name)) + nb_name)
            fout.write(struct.pack("<I", len(t["dims"])))
            for d in t["dims"]:
                fout.write(struct.pack("<Q", d))
            fout.write(struct.pack("<I", TYPE_Q12H if t["packed"] else t["type"]))
            fout.write(struct.pack("<Q", t["out_off"]))
        fout.seek(data_start)

        fin = open(args.bf16, "rb", buffering=0)
        try:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                for ti, t in enumerate(tensors):
                    src = hdr["data_start"] + t["offset"]
                    fout.seek(data_start + t["out_off"])
                    if t["packed"]:
                        tasks = []
                        done = 0
                        while done < t["n"]:
                            m = min(args.chunk_elems, t["n"] - done)
                            tasks.append((args.bf16, src + done * 2, m))
                            done += m
                        futs = [ex.submit(enc_chunk, tk) for tk in tasks]
                        for fu in futs:
                            fout.write(fu.result())
                    else:
                        fin.seek(src)
                        left = t["out_bytes"]
                        while left:
                            chunk = fin.read(min(left, 8 << 20))
                            if not chunk:
                                raise EOFError(f"short copy on {t['name']}")
                            fout.write(chunk)
                            left -= len(chunk)
                    if (ti + 1) % 20 == 0 or ti + 1 == len(tensors):
                        print(f"[pack-q12h-stream] tensor {ti+1}/{len(tensors)} "
                              f"({t['name']}) elapsed={time.time()-t0:.1f}s", flush=True)
        finally:
            fin.close()
    except BaseException:
        fout.close()
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    fout.close()
    os.rename(tmp, args.out)
    size = os.path.getsize(args.out)
    print(f"[PASS] packed {args.out} ({size:,} bytes) in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Re-segment a KAL7 sidecar to tile granularity (engram v2).

Streams the original BF16 + existing Q4_0 GGUF once, re-encoding each
tile (default 4M elements) into fresh KQ48 + KAL4 blobs with the C
accelerator.  The Q4 GGUF and binding digest are unchanged; only the
sidecar entry segmentation changes (name#i entries per tile), which
bounds engram-store prefix-decode latency to one tile.
"""

import argparse
import ctypes
import hashlib
import math
import struct
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kaleidoscope_quant as k
import streaming_kaleidoscope as s


def _encode_blob(bw, fn, args):
    cap = 8 * args[-2] + 4096 if fn is s.LIB.encode_kal4_chunk else 8 * args[-2] + 4096
    buf = np.empty(int(cap), dtype=np.uint8)
    s.LIB.bw_set_buf(bw.p, s._ptr(buf), int(cap))
    rc = fn(bw.p, *args)
    if rc != 0:
        raise k.CodecError("C encode failed during re-segmentation")
    total = s.LIB.bw_finish(bw.p)
    if total < 0:
        raise k.CodecError("C encode finish failed during re-segmentation")
    return buf[:total].tobytes()


def _tile_task(task):
    (bf16_path, bf16_off, q4_path, q4_off, entry_name, orig_type, tile_len) = task
    with open(bf16_path, "rb", buffering=0) as f:
        f.seek(bf16_off)
        data = s.read_exact_into(f, tile_len * 2)
    u16 = np.ascontiguousarray(np.frombuffer(data, dtype=np.uint16))
    nb = tile_len // 32
    d8bits = np.empty(nb, dtype=np.uint16)
    q8flat = np.empty(tile_len, dtype=np.int32)
    rc = s.LIB.quantize_q8_chunk(s._ptr(u16), tile_len, s._ptr(d8bits), s._ptr(q8flat))
    if rc != 0:
        raise k.CodecError("C Q8 quantize failed during re-segmentation")
    q8bytes = s.pack_q8_from_bits(d8bits, q8flat)
    with open(q4_path, "rb", buffering=0) as f:
        f.seek(q4_off)
        q4chunk = s.read_exact_into(f, nb * 18)
    d4_f64, q4s = k.decode_ggml_q4_0_blocks(q4chunk, tile_len)
    d4bits = np.ascontiguousarray(
        d4_f64.astype(np.float16).view(np.uint16))
    q4flat = np.ascontiguousarray(q4s.reshape(-1).astype(np.int32))

    bw = s.BWState()
    body48 = _encode_blob(bw, s.LIB.encode_kq48_chunk_v2,
                          (s._ptr(d4bits), s._ptr(q4flat), s._ptr(d8bits), s._ptr(q8flat), tile_len, 256))
    hdr48 = struct.pack(s.BLOB_HDR_FMT, k.KQ48_HEADER_MAGIC, tile_len, 256,
                        zlib.crc32(q8bytes) & 0xFFFFFFFF)
    blob48 = hdr48 + body48

    bw = s.BWState()
    body4 = _encode_blob(bw, s.LIB.encode_kal4_chunk,
                         (s._ptr(u16), s._ptr(d8bits), s._ptr(q8flat), tile_len, 256))
    hdr4 = struct.pack(s.BLOB_HDR_FMT, k.KAL4_HEADER_MAGIC, tile_len, 256,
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


def resegment(bf16_path, q4_path, kal_v1_path, kal_v2_path, tile_elems=4 << 20, workers=0):
    t0 = time.time()
    with open(kal_v1_path, "rb", buffering=0) as f:
        hdr = f.read(s.KAL_HDR_SIZE)
        magic, base_mode, pref, binding, plen, _count = struct.unpack(s.KAL_HDR_FMT, hdr)
        patch = s.read_exact_into(f, plen)
    with open(bf16_path, "rb", buffering=0) as f:
        bhdr = s.read_gguf_header(f)
    with open(q4_path, "rb", buffering=0) as f:
        qhdr = s.read_gguf_header(f)
    q_by_name = {t["name"]: t for t in qhdr["infos"]}

    tasks = []
    for info in bhdr["infos"]:
        if not s.is_eligible(info):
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
    nworkers = workers or min(20, __import__("os").cpu_count() or 1)
    print(f"[resegment] {len(tasks)} tiles of <={tile_elems} elems, workers={nworkers}", flush=True)

    with open(kal_v2_path, "w+b", buffering=0) as fout:
        fout.write(b"\x00" * s.KAL_HDR_SIZE)
        fout.write(patch)
        body_end = fout.tell()
        done = 0
        with ProcessPoolExecutor(max_workers=nworkers) as pool:
            for entry_bytes in pool.map(_tile_task, tasks, chunksize=4):
                fout.write(entry_bytes)
                body_end += len(entry_bytes)
                done += 1
                if done % 500 == 0 or done == len(tasks):
                    print(f"[resegment] {done}/{len(tasks)} tiles elapsed={time.time() - t0:.1f}s", flush=True)
        fout.seek(0)
        fout.write(struct.pack(s.KAL_HDR_FMT, k.KAL7_SIDECAR_MAGIC, base_mode, pref,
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
    size = __import__("os").path.getsize(kal_v2_path)
    print(f"[PASS] engram v2 sidecar written ({size:,} bytes, {len(tasks)} entries) "
          f"in {time.time() - t0:.1f}s")
    return {"size": size, "entries": len(tasks), "elapsed": time.time() - t0}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bf16")
    ap.add_argument("q4")
    ap.add_argument("kal_v1")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--tile-elems", type=int, default=4 << 20)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args(argv)
    resegment(args.bf16, args.q4, args.kal_v1, args.out,
              tile_elems=args.tile_elems, workers=args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

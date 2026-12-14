#!/usr/bin/env python3
"""EngramStore: lazy exact-BF16 materialization from a Kaleidoscope
Q4_0 GGUF + KAL7 sidecar pair.

The sidecar is treated as a deterministic-address engram store (cf.
DeepSeek's Engram conditional-memory module, arXiv:2601.07372):
every weight tile has a stable address (tensor, element offset), so a
runtime can prefetch/materialize exact BF16 tiles on demand, cache hot
tiles (e.g. MoE experts), and feed stock BF16 kernels.  Inference with
materialized tiles running stock BF16 kernels is bit-identical to
running the original BF16 file in the same runtime.

Random access granularity: KAL7 bitstreams are sequential per segment,
so a tile at segment offset X costs a decode of the segment prefix up
to the tile end.  Segment size is the latency knob (smaller segments =
bounded prefix decode, more entries).
"""

import math
import struct
import threading
import time
import zlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import kaleidoscope_quant as k
import streaming_kaleidoscope as s


class EngramStore:
    def __init__(self, q4_path, kal_path, cache_bytes=2 << 30, chunk_elems=1 << 20):
        self.q4_path = str(q4_path)
        self.kal_path = str(kal_path)
        self.chunk_elems = int(chunk_elems)
        self.cache_bytes = int(cache_bytes)
        self._cache = OrderedDict()
        self._cache_bytes = 0
        self._lock = threading.Lock()
        self._prefetch_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="engram-prefetch")
        self._stats = {"hits": 0, "misses": 0, "decode_elems": 0, "decode_seconds": 0.0}

        with open(self.q4_path, "rb", buffering=0) as f:
            self.qhdr = s.read_gguf_header(f)
        self.q4_by_name = {t["name"]: t for t in self.qhdr["infos"]}
        index = s._read_sidecar_index(
            self.kal_path, self.qhdr["meta"], self.qhdr["align"],
            [t["name"] for t in self.qhdr["infos"]],
        )
        self.entries = index["entries"]
        self.binding = index["binding"]
        # Build per-tensor segment maps: name -> list of (seg_start, seg_len, entry)
        self.segments = {}
        with open(self.kal_path, "rb", buffering=0) as f:
            for key, entry in self.entries.items():
                if "#" in key and key.rsplit("#", 1)[1].isdigit():
                    base = key.rsplit("#", 1)[0]
                else:
                    base = key
                b48 = entry["blobs"]["t_q8"]
                f.seek(b48["offset"])
                _magic, seg_len, _bb, _crc = struct.unpack(
                    s.BLOB_HDR_FMT, s.read_exact_into(f, 18))
                self.segments.setdefault(base, []).append((int(seg_len), entry))
        for base, lst in self.segments.items():
            lst.sort(key=lambda x: -x[0])  # placeholder; order fixed below
        # Entries were inserted in sidecar order = segment order; rebuild starts.
        self.seg_map = {}
        for base, lst in self.segments.items():
            starts = []
            cur = 0
            ordered = []
            # Recover insertion order from entries dict order for this base.
            keys = [kk for kk in self.entries
                    if (kk.rsplit("#", 1)[0] if "#" in kk and kk.rsplit("#", 1)[1].isdigit() else kk) == base]
            len_by_key = {}
            with open(self.kal_path, "rb", buffering=0) as f:
                for kk in keys:
                    e = self.entries[kk]
                    f.seek(e["blobs"]["t_q8"]["offset"])
                    _m, sl, _b, _c = struct.unpack(s.BLOB_HDR_FMT, s.read_exact_into(f, 18))
                    len_by_key[kk] = int(sl)
            for kk in keys:
                ordered.append((cur, len_by_key[kk], self.entries[kk]))
                cur += len_by_key[kk]
            self.seg_map[base] = ordered

    # -- internal helpers -------------------------------------------------
    def _find_segment(self, name, elem_pos):
        for seg_start, seg_len, entry in self.seg_map.get(name, []):
            if seg_start <= elem_pos < seg_start + seg_len:
                return seg_start, seg_len, entry
        return None

    def _decode_range(self, name, start, end):
        """Decode exact BF16 elements [start, end) of tensor `name`."""
        qinfo = self.q4_by_name[name]
        q_tensor_off = self.qhdr["data_start"] + qinfo["offset"]
        out = np.empty(end - start, dtype=np.uint16)
        pos = start
        while pos < end:
            found = self._find_segment(name, pos)
            if found is None:
                raise k.CodecError(f"No sidecar segment for {name!r} at {pos}")
            seg_start, seg_len, entry = found
            seg_end = min(seg_start + seg_len, end)
            b48 = entry["blobs"]["t_q8"]
            b4 = entry["blobs"]["t_bf16"]
            r48 = s.BodyReader(self.kal_path, b48["offset"] + 18, b48["len"] - 18)
            r4 = s.BodyReader(self.kal_path, b4["offset"] + 18, b4["len"] - 18)
            t_dec = time.time()
            try:
                with open(self.q4_path, "rb", buffering=0) as fq:
                    fq.seek(q_tensor_off + (seg_start // 32) * 18)
                    local = seg_start
                    while local < seg_end:
                        m = min(self.chunk_elems, seg_end - local)
                        q4chunk = s.read_exact_into(fq, (m // 32) * 18)
                        d4_f64, q4s = k.decode_ggml_q4_0_blocks(q4chunk, m)
                        pred = s.pred_bits(d4_f64)
                        d8o = np.empty(m // 32, dtype=np.uint16)
                        q8o = np.empty(m, dtype=np.int32)
                        r48.ensure(8 * m + 65536)
                        arr48 = r48.set_buf()
                        rc = s.LIB.decode_kq48_chunk(
                            r48.state.p, s._ptr(pred),
                            s._ptr(np.ascontiguousarray(d4_f64, dtype=np.float64)),
                            s._ptr(np.ascontiguousarray(q4s.reshape(-1).astype(np.int32))),
                            s._ptr(d8o), s._ptr(q8o), m, 256,
                        )
                        if rc != 0 or s.LIB.br_error(r48.state.p):
                            raise k.CodecError(f"KQ48 decode failed for {name!r}")
                        del arr48
                        r48.consume()
                        u16_out = np.empty(m, dtype=np.uint16)
                        r4.ensure(8 * m + 65536)
                        arr4 = r4.set_buf()
                        rc = s.LIB.decode_kal4_chunk(
                            r4.state.p, s._ptr(d8o), s._ptr(q8o), s._ptr(u16_out), m, 256
                        )
                        if rc != 0 or s.LIB.br_error(r4.state.p):
                            raise k.CodecError(f"KAL4 decode failed for {name!r}")
                        del arr4
                        r4.consume()
                        lo = max(local, start)
                        hi = min(local + m, end)
                        if hi > lo:
                            out[lo - start:hi - start] = u16_out[lo - local:hi - local]
                        local += m
            finally:
                r48.close()
                r4.close()
            with self._lock:
                self._stats["decode_elems"] += seg_end - seg_start
                self._stats["decode_seconds"] += time.time() - t_dec
            pos = seg_end
        return out

    # -- public API --------------------------------------------------------
    def get_range(self, name, start, length):
        """Exact BF16 uint16 tile [start, start+length) of tensor `name` (LRU-cached)."""
        start = int(start)
        length = int(length)
        if start % 32 != 0:
            raise ValueError("start must be aligned to 32 elements")
        key = (name, start, length)
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                self._stats["hits"] += 1
                return hit.copy()
            self._stats["misses"] += 1
        data = self._decode_range(name, start, start + length)
        nbytes = data.nbytes
        if nbytes <= self.cache_bytes:
            with self._lock:
                self._cache[key] = data
                self._cache_bytes += nbytes
                while self._cache_bytes > self.cache_bytes and self._cache:
                    _k, v = self._cache.popitem(last=False)
                    self._cache_bytes -= v.nbytes
        return data.copy()

    def prefetch(self, name, start, length):
        """Asynchronously materialize a tile (deterministic addressing)."""
        return self._prefetch_pool.submit(self.get_range, name, int(start), int(length))

    def stats(self):
        with self._lock:
            return dict(self._stats, cached_tiles=len(self._cache), cached_bytes=self._cache_bytes)

    def verify_binding(self):
        return s._stream_binding_digest(self.q4_path, self.qhdr) == self.binding

    def close(self):
        self._prefetch_pool.shutdown(wait=True)


if __name__ == "__main__":
    import sys

    q4 = sys.argv[1] if len(sys.argv) > 1 else "Qwen4-35B-A3B-Q4_0.gguf"
    kal = sys.argv[2] if len(sys.argv) > 2 else "Qwen4-35B-A3B.kal7"
    orig = sys.argv[3] if len(sys.argv) > 3 else "Qwen4-35B-A3B-BF16.gguf"
    store = EngramStore(q4, kal)
    print("binding_ok", store.verify_binding(), flush=True)

    with open(orig, "rb", buffering=0) as f:
        ohdr = s.read_gguf_header(f)
    oinfo = {t["name"]: t for t in ohdr["infos"]}

    def check(name, start, length, label):
        t0 = time.time()
        tile = store.get_range(name, start, length)
        dt = time.time() - t0
        with open(orig, "rb", buffering=0) as f:
            f.seek(ohdr["data_start"] + oinfo[name]["offset"] + start * 2)
            ref = np.frombuffer(s.read_exact_into(f, length * 2), dtype=np.uint16)
        ok = np.array_equal(tile, ref)
        print(f"{label}: elems={length:,} cold={dt:.2f}s ({length / dt / 1e6:.1f} Melem/s) exact={ok}", flush=True)
        t0 = time.time()
        tile2 = store.get_range(name, start, length)
        dt2 = time.time() - t0
        print(f"{label} (cached): {dt2 * 1000:.1f} ms exact={np.array_equal(tile2, ref)}", flush=True)
        return ok

    ok1 = check("token_embd.weight", 0, 1 << 20, "token_embd[0:1M]")
    ok2 = check("token_embd.weight", 100 << 20, 1 << 20, "token_embd[100M:+1M] (prefix decode)")
    # One MoE expert: blk.0.ffn_gate_exps.weight dims [2048, 512, 256]; expert 7 contiguous.
    ok3 = check("blk.0.ffn_gate_exps.weight", 7 * 2048 * 512, 2048 * 512, "gate_exps expert7")
    # Prefetch path
    fut = store.prefetch("blk.0.ffn_up_exps.weight", 3 * 2048 * 512, 2048 * 512)
    tile = fut.result()
    with open(orig, "rb", buffering=0) as f:
        f.seek(ohdr["data_start"] + oinfo["blk.0.ffn_up_exps.weight"]["offset"] + 3 * 2048 * 512 * 2)
        ref = np.frombuffer(s.read_exact_into(f, 2048 * 512 * 2), dtype=np.uint16)
    ok4 = np.array_equal(tile, ref)
    print(f"prefetched up_exps expert3 exact={ok4}", flush=True)
    print("stats", store.stats())
    print("ALL_EXACT", ok1 and ok2 and ok3 and ok4)
    store.close()

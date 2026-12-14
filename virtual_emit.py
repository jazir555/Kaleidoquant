#!/usr/bin/env python3
"""Virtual tier-3 emit: produce a header-only Q12H GGUF whose matmul
tensors resolve at runtime into an existing BF16 file (patched
llama.cpp: kaleidoscope.virtual_bf16 / kaleidoscope.virtual_map KVs,
served by ggml_engram_activate_virtual via acquire_row).

The emitted file is ~100 KB (header + small copy-mode tensors such as
norms, embedded for real) instead of 97 GB: matmul tensor data is NOT
written -- the runtime reads exact BF16 rows directly from the source
BF16 file (mmap). Emit time is dominated by header/index parsing
(seconds), independent of model size. Tokens are bit-identical to the
materialized tier-3/BF16 runs (same BF16 rows, stock BF16 kernel).

Usage: python virtual_emit.py <q4.gguf> <engram.kal7> <bf16.gguf> -o <out.gguf>
"""
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import streaming_kaleidoscope as s
import kaleidoscope_quant as k


def virtual_emit(q4_path, kal_path, bf16_path, out_path):
    t0 = time.time()
    bf16_abs = os.path.abspath(bf16_path)
    with open(bf16_path, "rb", buffering=0) as fb:
        bhdr = s.read_gguf_header(fb)
    bf16_off = {t["name"]: bhdr["data_start"] + t["offset"] for t in bhdr["infos"]}

    with open(q4_path, "rb", buffering=0) as fq4:
        qhdr = s.read_gguf_header(fq4)
        q4_by_name = {t["name"]: t for t in qhdr["infos"]}
        index = s._read_sidecar_index(
            kal_path, qhdr["meta"], qhdr["align"], [t["name"] for t in qhdr["infos"]]
        )
        entries = index["entries"]
        bf_names = index["bf_names"]
        raw_fb = index["raw_fallbacks"]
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
            lst, si = [], 0
            while f"{name}#{si}" in entries:
                lst.append(entries[f"{name}#{si}"])
                si += 1
            return lst

        out_infos = []
        modes = {}
        manifest = []
        copies = []  # (out_off, src_kind, payload)
        for name in bf_names:
            if name in raw_fb:
                ot, odims, odata = raw_fb[name]
                info = {"name": name, "dims": list(odims), "type": ot,
                        "out_nbytes": k.ggml_nbytes(ot, odims)}
                out_infos.append(info)
                modes[name] = "copy"
                copies.append((info, "raw", odata))
                continue
            seg_entries = seg_entries_for(name)
            if seg_entries:
                dims = list(q4_by_name[name]["dims"])
                n = int(math.prod(dims))
                if name not in bf16_off:
                    raise k.CodecError(f"tensor {name!r} missing from BF16 source")
                if dims[0] % 256 == 0 and n % 256 == 0:
                    modes[name] = "q12"
                    info = {"name": name, "dims": dims, "type": k.GGML_TYPE_Q12H,
                            "out_nbytes": (n // 256) * 412}
                else:
                    modes[name] = "bf16"
                    info = {"name": name, "dims": dims, "type": k.GGML_TYPE_BF16,
                            "out_nbytes": n * 2}
                out_infos.append(info)
                manifest.append(f"{name}\t{bf16_off[name]}\t{n}")
            else:
                qi = q4_by_name[name]
                info = {"name": name, "dims": list(qi["dims"]), "type": qi["type"],
                        "out_nbytes": int(qi["nbytes"])}
                out_infos.append(info)
                modes[name] = "copy"
                copies.append((info, "file", (qhdr["data_start"] + qi["offset"], int(qi["nbytes"]))))

        out_meta.append(("kaleidoscope.virtual_bf16", k.MVT_STRING, bf16_abs))
        out_meta.append(("kaleidoscope.virtual_map", k.MVT_STRING, "\n".join(manifest)))

        # Layout: embedded copy tensors packed contiguously first (sequential
        # writes; scattered writes into a sparse 97 GB file cost ~0.5 s each
        # in NTFS extent allocation). Virtual tensors get nominal offsets
        # after the copy region (beyond EOF; the loader only registers the
        # pointer ranges, the runtime never dereferences them).
        copy_infos = [t for t in out_infos if modes[t["name"]] == "copy"]
        virt_infos = [t for t in out_infos if modes[t["name"]] != "copy"]
        dummy = [dict(t, offset=0) for t in out_infos]
        header_len = len(s.serialize_header(out_meta, dummy, bf_align))
        data_start = s.align_up(header_len, bf_align)
        off = 0
        for t in copy_infos + virt_infos:
            t["offset"] = off
            off += s.align_up(int(t["out_nbytes"]), bf_align)
        copy_total = sum(s.align_up(int(t["out_nbytes"]), bf_align) for t in copy_infos)
        # Header tensor order must match offset order (gguf validates
        # cumulative sequential offsets in listed order).
        out_infos = copy_infos + virt_infos

        with open(out_path, "w+b", buffering=0) as fout:
            fout.write(s.serialize_header(out_meta, out_infos, bf_align))
            pad = data_start - fout.tell()
            if pad > 0:
                fout.write(b"\x00" * pad)
            for info, kind, payload in copies:
                fout.seek(data_start + info["offset"])
                if kind == "raw":
                    fout.write(payload)
                else:
                    src_off, nbytes = payload
                    fq4.seek(src_off)
                    remaining = nbytes
                    while remaining > 0:
                        data = s.read_exact_into(fq4, min(8 << 20, remaining))
                        fout.write(data)
                        remaining -= len(data)
            # Sparse-extend to nominal total size so the loader's
            # file-bounds validation passes for virtual tensors (their
            # pages are never touched; runtime resolves into BF16 file).
            fout.seek(data_start + off - 1)
            fout.write(b"\x00")

    size = os.path.getsize(out_path)
    print(f"[virtual-emit] wrote {out_path} ({size:,} bytes apparent, "
          f"{len(manifest)} virtualized tensors, {len(copies)} embedded copies) "
          f"in {time.time()-t0:.1f}s")
    return {"size": size, "virtualized": len(manifest), "copies": len(copies)}


def main(argv):
    if len(argv) != 5 or argv[3] != "-o":
        print(__doc__)
        return 2
    virtual_emit(argv[0], argv[1], argv[2], argv[4])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

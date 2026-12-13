#!/usr/bin/env python3
"""Phase 3/4 offline sidecar tools for Kaleidoscope engram (KAL7).

repack:     rewrite a v2 sidecar with entries grouped by layer (extent
            packing) and every blob zero-padded to a 4 KiB boundary
            (entry CRC recomputed over header+body+pad). Loader- and
            decoder-compatible: bitstream decoders stop after seg_len
            symbols, trailing pad bytes are ignored.
hot-shadow: rewrite with hot tensors (from a runtime profile TSV
            produced via KALEIDOSCOPE_ENGRAM_PROFILE) first, cold tail
            after; segment order inside each tensor is preserved
            (runtime reconstructs seg_start cumulatively per tensor).

Both preserve the KAL7 header patch verbatim, so the Q4 binding,
layout patch and tensor order metadata are unchanged.
"""

import struct
import sys
import zlib

HDR_FMT = "<4sBB16sII"
HDR_SIZE = struct.calcsize(HDR_FMT)  # 30
ENTRY_PAD = 4096


def parse_index(path):
    """Return (header_bytes, patch, entries) with blob file offsets."""
    with open(path, "rb", buffering=0) as f:
        hdr = f.read(HDR_SIZE)
        magic, ver, flags, _dig, plen, count = struct.unpack(HDR_FMT, hdr)
        if magic != b"KAL7":
            raise ValueError("not a KAL7 sidecar")
        patch = f.read(plen)
        entries = []
        for _ in range(count):
            raw = f.read(6)
            nlen, otype = struct.unpack("<HI", raw)
            name = f.read(nlen).decode("utf-8")
            blobs = []
            for _k in range(2):
                blen, bcrc = struct.unpack("<II", f.read(8))
                boff = f.tell()
                blobs.append({"off": boff, "len": blen, "crc": bcrc})
                f.seek(boff + blen)
            entries.append({"name": name, "orig_type": otype, "blobs": blobs})
    return hdr, patch, entries


def split_name(name):
    """'blk.3.ffn_gate_exps.weight#12' -> ('blk.3.ffn_gate_exps.weight', 12).
    Unsegmented names get index None."""
    if "#" in name:
        base, _, suf = name.rpartition("#")
        if suf.isdigit():
            return base, int(suf)
    return name, None


_KIND_RANK = [
    ("token_embd", 0), ("output_norm", 1), ("output.weight", 2),
    ("input_layernorm", 3), ("attn_q", 4), ("attn_k", 5), ("attn_v", 6),
    ("attn_o", 7), ("attn_norm", 8), ("post_attention_norm", 9),
    ("ffn_gate_exps", 10), ("ffn_up_exps", 11), ("ffn_down_exps", 12),
    ("shared_expert", 13), ("ffn_gate", 14), ("ffn_up", 15), ("ffn_down", 16),
]


def tensor_sort_key(base):
    import re
    m = re.match(r"blk\.(\d+)\.", base)
    layer = int(m.group(1)) if m else 10 ** 6
    rank = 50
    for sub, r in _KIND_RANK:
        if sub in base:
            rank = r
            break
    return (layer, rank, base)


def group_entries(entries):
    """base tensor -> entries sorted by segment index."""
    groups = {}
    for e in entries:
        base, idx = split_name(e["name"])
        e = dict(e, base=base, seg_idx=idx)
        groups.setdefault(base, []).append(e)
    for base in groups:
        groups[base].sort(key=lambda e: (e["seg_idx"] is None, e["seg_idx"] or 0))
    return groups


def write_sidecar(src_path, dst_path, ordered_entries, pad_align=ENTRY_PAD):
    """Copy blobs (streaming) in the given entry order, zero-padding each
    blob to pad_align bytes and recomputing its entry CRC."""
    with open(src_path, "rb", buffering=0) as src, open(dst_path, "wb", buffering=0) as dst:
        hdr = src.read(HDR_SIZE)
        _m, _v, _f, _d, plen, _c = struct.unpack(HDR_FMT, hdr)
        dst.write(hdr)
        dst.write(src.read(plen))
        chunk = 8 << 20
        for e in ordered_entries:
            name_b = e["name"].encode("utf-8")
            dst.write(struct.pack("<HI", len(name_b), e["orig_type"]))
            dst.write(name_b)
            for b in e["blobs"]:
                pad = (-b["len"]) % pad_align if pad_align else 0
                crc = 0
                src.seek(b["off"])
                remaining = b["len"]
                dst.write(struct.pack("<II", b["len"] + pad, 0))  # crc placeholder
                while remaining > 0:
                    data = src.read(min(chunk, remaining))
                    if not data:
                        raise ValueError("unexpected EOF copying blob")
                    crc = zlib.crc32(data, crc)
                    dst.write(data)
                    remaining -= len(data)
                if pad:
                    zeros = b"\x00" * pad
                    crc = zlib.crc32(zeros, crc)
                    dst.write(zeros)
                dst.seek(-(b["len"] + pad + 8), 1)
                dst.write(struct.pack("<II", b["len"] + pad, crc & 0xFFFFFFFF))
                dst.seek(b["len"] + pad, 1)  # +8 already advanced by CRC write
    return len(ordered_entries)


def cmd_repack(argv):
    src, dst = argv[0], argv[1]
    _hdr, _patch, entries = parse_index(src)
    groups = group_entries(entries)
    ordered = []
    for base in sorted(groups, key=tensor_sort_key):
        ordered.extend(groups[base])
    n = write_sidecar(src, dst, ordered)
    print(f"repacked {n} entries -> {dst} (layer-grouped, 4 KiB blob alignment)")
    return 0


def cmd_hot_shadow(argv):
    src, profile_path, dst = argv[0], argv[1], argv[2]
    hot_frac = 0.8
    if "--hot-frac" in argv:
        hot_frac = float(argv[argv.index("--hot-frac") + 1])
    scores = {}
    with open(profile_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 4:
                continue
            name, _seg, _start, hits = parts
            base, _idx = split_name(name)
            scores[base] = scores.get(base, 0) + int(hits)
    total = sum(scores.values()) or 1
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    hot, acc = set(), 0
    for base, s in ranked:
        hot.add(base)
        acc += s
        if acc >= hot_frac * total:
            break
    _hdr, _patch, entries = parse_index(src)
    groups = group_entries(entries)
    ordered = []
    for base in sorted(groups, key=lambda b: (b not in hot, tensor_sort_key(b))):
        ordered.extend(groups[base])
    n = write_sidecar(src, dst, ordered)
    print(f"hot-shadow: {len(hot)}/{len(groups)} tensors hot "
          f"({acc}/{total} profiled hits), {n} entries -> {dst}")
    return 0


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    cmd = argv[0]
    if cmd == "repack":
        return cmd_repack(argv[1:])
    if cmd == "hot-shadow":
        return cmd_hot_shadow(argv[1:])
    print(f"unknown command {cmd!r}")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

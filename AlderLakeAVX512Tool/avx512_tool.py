#!/usr/bin/env python3
"""
AlderLakeAVX512Tool -- restore AVX-512 on Alder Lake (CPUID 90672) under Windows.

Why this exists
---------------
Alder Lake P-cores contain AVX-512 hardware on early batches, but:
  * microcode >= 0x18 masks AVX-512F in CPUID,
  * the FSP sets undocumented MSR 0xAF (bit1 = disable AVX-512) when E-cores
    are enabled,
  * later CPUs are fused off in silicon (batch-dependent, cannot be fixed).

Loaders refuse a runtime microcode *downgrade* to a LOWER revision
(rev 0x15 over a loaded 0x3E): Intel's OS-load procedure is newer-only and
Microsoft documents the same versioning at the processor ("it has
versioning to make sure it is utilizing the latest microcode updates
regardless of where it may be coming from"). The trick used here is that
MSI's AVX-512 Trial microcode carries revision **0xFF** -- numerically
newer than anything loaded -- so it passes the newer-only gate in the
loader software AND in the CPU, while still being the AVX-512-capable
2021-11-11 build. No downgrade is ever requested.

PRIMARY PATH -- purely in Windows, no BIOS flash:
  Windows loads microcode early, before the kernel caches CPUID/XCR0,
  via bootmgfw/winload reading mcupdate_GenuineIntel.dll (the ".drt"
  section: an "SCMC" header, a 127-entry index table and 36-byte entry
  headers, all reverse-engineered and re-parsed by this tool). The
  stock dll has no 90672 entry at all. `mcupdate-prep` builds a patched
  copy that carries the signed FF trial microcode (extracted from
  MSI's official 7D46v11 BIOS) in the file's tail entries -- same file
  size, same PE layout, every other entry byte-identical -- and
  `mcupdate-apply` installs it from an elevated script after a verified
  backup. Next boot loads 0xFF early; `doctor` then shows it. Two
  post-reboot outcomes are distinguished by the bundled test:
  rev 0xFF + AVX512F executing = done; rev 0xFF but still masked means
  the FSP's MSR 0xAF E-core gate is active (then: disable E-cores in
  BIOS *setup* -- a setting change, not a flash -- or use the
  experimental driver in driver/). If the patched dll is rejected by
  the boot chain signature check, boot simply falls back to the BIOS
  microcode (safe no-op) and `mcupdate-restore` undoes the change.

LEGACY FALLBACK (requires a flash, kept for other boards): `patch`
replaces 90672 slot(s) in a BIOS image with the 0x15 donor; the result
is FlashBack/FPT/SPI-only. `download-bios` + M-Flash of official v11
also remains available. This tool never flashes anything itself.

Commands:
  doctor [--batch CODE] [--json]     diagnose this machine (incl. mcupdate state)
  batch CODE                         assess a CPU batch code (fused-off gate)
  mcupdate-scan [--dll PATH]         parse mcupdate_GenuineIntel.dll (.drt table)
  mcupdate-prep [--dll P] [--microcode M] [--out DIR] [--apply]
                                     build patched mcupdate copy (+apply/restore scripts);
                                     --apply installs it via an elevated PowerShell prompt
  mcupdate-restore [--dll P]         restore the backup made by mcupdate-prep (elevated)
  scan FILE [--json]                 [legacy] scan a BIOS image/zip
  download-bios VERSION --out DIR    [legacy] official MSI MS-7D46 BIOS (hash-pinned)
  patch IN --microcode UCODE --out OUT [--replace-all] [--fsp]   [legacy] BIOS patcher
  plan [--batch CODE] [--out FILE]   step-by-step (Windows-only path first)
  gui                                Tkinter front-end (default with no args)

Safety rules enforced by this tool:
  * patch/prep never modify an input file; outputs are new files and
    inputs are re-hashed after every build;
  * donor microcodes are hash-pinned and header/checksum validated;
  * mcupdate apply always backs up the original (hash-logged) before
    touching System32, and restore is one command away;
  * nothing is flashed and no drivers are loaded by this tool itself.
"""

import argparse
import ctypes
import hashlib
import io
import json
import os
import re
import struct
import subprocess
import sys
import urllib.request
import zipfile

TOOL_DIR = os.path.dirname(os.path.abspath(__file__))
CPUID_ADL = 0x90672                      # Family 6 / Model 0x97 / Stepping 2
DONOR_DEFAULT = os.path.join(TOOL_DIR, "microcode", "m_03_90672_00000015.pdb")
DONOR_SHA256 = "655f45dc10f54d99d1330c226d09ac557603a66e20503b123a690afc64530eb4"
FF_DONOR_DEFAULT = os.path.join(TOOL_DIR, "microcode", "m_03_90672_000000FF.pdb")
FF_DONOR_SHA256 = "026cbde4b850fee9d18488a97c6dc9ffe9f7bec5f97af5476f0fb917c9386213"
MCUPDATE_DEFAULT = os.path.join(os.environ.get("WINDIR", r"C:\Windows"),
                                "System32", "mcupdate_GenuineIntel.dll")
TEST_EXE = os.path.join(TOOL_DIR, "avx512_test.exe")

# Official MSI MS-7D46 (PRO H610M-G WIFI DDR4) BIOS versions measured by
# scanning the signed releases: version -> 90672 microcode revisions found.
# Only v11 carries the AVX-512 Trial (0xFF) microcode next to the normal one.
KNOWN_7D46 = {
    "10": (0x18,),
    "11": (0xFF, 0x1A),
    "12": (0x1F,),
    "13": (0x1F,),
    "17": (0x22,),
    "18": (0x25,),
    "19": (0x26,),
    "1A": (0x28,),
    "1B": (0x2C,),
    "1R": (0x3E,),
}
MSI_BIOS_URL = "https://download.msi.com/bos_exe/mb/7D46v{ver}.zip"
MSI_BIOS_ZIP_SHA256 = {
    # zip file hashes (download.msi.com) for the versions this tool distributes advice for
    "11": "df0326c9c7f5b71a3f4ac18e8e256c7c1969c2c0511295e21eeb69dd97726b01",
    "10": "27f167044c149e29b02970a0c2e62644979d9e13e4774ce2671a0fb56f3c1bb3",
}


# --------------------------------------------------------------------------
# microcode / BIOS image analysis
# --------------------------------------------------------------------------

def decode_ucode_date(v):
    """Microcode header date is packed BCD as 0xMMDDYYYY."""
    s = f"{v:08X}"
    return f"{s[4:]}-{s[0:2]}-{s[2:4]}"


def dword_sum(data):
    n = (len(data) // 4) * 4
    return sum(struct.unpack(f"<{n // 4}I", data[:n])) & 0xFFFFFFFF


class UcodeBlob:
    __slots__ = ("offset", "rev", "date_raw", "cpuid", "flags",
                 "data_size", "total_size", "checksum_ok", "sha256")

    def __init__(self, data, offset):
        self.offset = offset
        self.rev = struct.unpack_from("<I", data, offset + 4)[0]
        self.date_raw = struct.unpack_from("<I", data, offset + 8)[0]
        self.cpuid = CPUID_ADL
        self.flags = struct.unpack_from("<I", data, offset + 24)[0]
        self.data_size = struct.unpack_from("<I", data, offset + 28)[0]
        self.total_size = struct.unpack_from("<I", data, offset + 32)[0]
        blob = data[offset:offset + self.total_size]
        self.checksum_ok = (len(blob) == self.total_size
                            and dword_sum(blob) == 0)
        self.sha256 = hashlib.sha256(blob).hexdigest()

    @property
    def date(self):
        return decode_ucode_date(self.date_raw)

    def public(self):
        return {
            "offset": hex(self.offset), "revision": hex(self.rev),
            "date": self.date, "flags": hex(self.flags),
            "data_size": self.data_size, "total_size": self.total_size,
            "checksum_ok": self.checksum_ok, "sha256": self.sha256,
        }


def find_adl_microcodes(data):
    """Find checksum-valid 90672 microcode blobs anywhere in the image."""
    out = []
    if len(data) < 48:
        return out
    for off in range(0, len(data) - 48, 4):
        if (struct.unpack_from("<I", data, off)[0] == 1
                and struct.unpack_from("<I", data, off + 12)[0] == CPUID_ADL):
            total = struct.unpack_from("<I", data, off + 32)[0]
            if total < 48 or total % 1024 or off + total > len(data):
                continue
            flags = struct.unpack_from("<I", data, off + 24)[0]
            if not flags:
                continue
            blob = UcodeBlob(data, off)
            if blob.checksum_ok:
                out.append(blob)
    return out


def read_image(path):
    """Read a raw BIOS image, or the BIOS member of a zip. Returns (bytes, member_name)."""
    with open(path, "rb") as fh:
        raw = fh.read()
    if zipfile.is_zipfile(io.BytesIO(raw)):
        zf = zipfile.ZipFile(io.BytesIO(raw))
        members = [(i.file_size, i.filename) for i in zf.infolist()
                   if not i.filename.endswith(("/", ".txt"))]
        if not members:
            raise ValueError("zip contains no BIOS member")
        members.sort(reverse=True)
        name = members[0][1]
        return zf.read(name), name
    return raw, os.path.basename(path)


FSP_SIINIT_OLD = bytes([0x24, 0x01, 0x8B, 0xE5])   # AND AL,1 ; MOV ESP,EBP
FSP_SIINIT_NEW = bytes([0x24, 0x00, 0x8B, 0xE5])
MSR_AF_MOV = bytes([0xB9, 0xAF, 0x00, 0x00, 0x00])  # MOV ECX,0xAF
WRMSR_OP = bytes([0x0F, 0x30])


def fsp_pattern_report(data):
    """Locate the MSR 0xAF FSP patches (Win-Raid guide) in raw bytes.

    `83 E0 03` (AND EAX,3) is a common byte sequence, so it only counts as
    a candidate when a `MOV ECX,0xAF` precedes it and a WRMSR follows it.
    """
    siinit = [m.start() for m in re.finditer(re.escape(FSP_SIINIT_OLD), data)]
    msr_mov = [m.start() for m in re.finditer(re.escape(MSR_AF_MOV), data)]
    generic_candidates = []
    start = 0
    while True:
        i = data.find(b"\x83\xe0\x03", start)
        if i < 0:
            break
        if (any(0 <= i - m <= 64 for m in msr_mov)
                and data.find(WRMSR_OP, i, i + 64) >= 0):
            generic_candidates.append(i)
        start = i + 1
    return {
        "siinit_offsets": [hex(x) for x in siinit[:20]],
        "siinit_count": len(siinit),
        "msr_af_mov_count": len(msr_mov),
        "generic_and_eax_candidates": [hex(x) for x in generic_candidates],
    }


def image_verdict(blobs):
    revs = [b.rev for b in blobs]
    if not revs:
        return ("NO-90672-MICROCODE",
                "No checksum-valid Alder Lake (90672) microcode found in raw "
                "bytes. It may be inside a compressed FV -- a raw scan cannot "
                "see it, and this tool will not guess.")
    if any(0xFF == r for r in revs):
        return ("AVX512-TRIAL-CANDIDATE",
                "Contains MSI's 0xFF microcode dated 2021-11-11 next to a "
                "normal >=0x18 one: this is the 'AVX-512 Trial' pair. Use the "
                "official setup path (Microcode Selection = AVX-512 Trial, "
                "E-cores disabled), do not patch over it.")
    if any(r <= 0x16 for r in revs):
        return ("AVX512-MICROCODE-PRESENT",
                "Highest-priority check: a <=0x16 microcode is present. "
                "AVX-512 still needs E-cores disabled in BIOS setup (FSP "
                "clears MSR 0xAF bit1 only then) and a non-fused CPU batch.")
    return ("AVX512-DISABLED-BY-MICROCODE",
            "All 90672 microcodes are >=0x18, which mask AVX-512F in CPUID. "
            "Needs the <=0x16 donor (patch path) or a trial-microcode BIOS.")


def scan_image_bytes(data):
    blobs = find_adl_microcodes(data)
    verdict, why = image_verdict(blobs)
    return {
        "size": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "microcodes_90672": [b.public() for b in blobs],
        "fsp_patterns": fsp_pattern_report(data),
        "verdict": verdict,
        "verdict_detail": why,
    }


def scan_file(path):
    data, member = read_image(path)
    report = scan_image_bytes(data)
    report["file"] = abspath(path)
    report["member"] = member
    return report


def abspath(p):
    return os.path.abspath(p)


# --------------------------------------------------------------------------
# donor (old microcode) validation
# --------------------------------------------------------------------------

class PatchError(RuntimeError):
    pass


def load_and_validate_donor(path, allow_unpinned=False, pinned_sha256=None,
                            rev_ok=None):
    pinned_sha256 = pinned_sha256 or DONOR_SHA256
    rev_ok = rev_ok or (lambda r: 1 <= r <= 0x16)
    data = open(path, "rb").read()
    sha = hashlib.sha256(data).hexdigest()
    problems = []
    if len(data) < 48:
        problems.append("file shorter than a microcode header")
    else:
        hdr_ver, rev, date_raw, cpuid = struct.unpack_from("<IIII", data, 0)
        flags = struct.unpack_from("<I", data, 24)[0]
        total = struct.unpack_from("<I", data, 32)[0]
        if hdr_ver != 1:
            problems.append(f"header version {hdr_ver} != 1")
        if cpuid != CPUID_ADL:
            problems.append(f"CPU signature {cpuid:#x} != 0x90672")
        if not rev_ok(rev):
            problems.append(f"revision {rev:#x} fails the donor revision policy")
        if total != len(data):
            problems.append(f"header total_size {total} != file size {len(data)}")
        if not flags:
            problems.append("platform flags are zero")
        if dword_sum(data) != 0:
            problems.append("dword checksum does not sum to zero (corrupt or forged header)")
    if sha != pinned_sha256 and not allow_unpinned:
        problems.append(
            f"SHA-256 {sha} does not match the pinned donor {pinned_sha256}; "
            "pass --allow-unpinned-donor only for a microcode you extracted "
            "yourself from a signed source and verified above checks pass")
    if problems:
        raise PatchError("donor microcode rejected: " + "; ".join(problems))
    rev = struct.unpack_from("<I", data, 4)[0]
    flags = struct.unpack_from("<I", data, 24)[0]
    return {"data": data, "sha256": sha, "rev": rev, "flags": flags}


# --------------------------------------------------------------------------
# patcher (in-place slot replacement)
# --------------------------------------------------------------------------

def patch_image(in_path, donor_path, out_path, replace_all=False,
                patch_fsp=False, allow_unpinned=False, log=print):
    if abspath(in_path) == abspath(out_path):
        raise PatchError("output path must differ from input (inputs are never modified)")
    if os.path.exists(out_path) and not replace_all:
        raise PatchError(f"output {out_path} already exists (pass --replace-all to overwrite "
                         "the *output file*; the input is still never touched)")
    donor = load_and_validate_donor(donor_path, allow_unpinned)
    data, member = read_image(in_path)
    in_hash = hashlib.sha256(data).hexdigest()
    blobs = find_adl_microcodes(data)

    if any(b.rev == 0xFF for b in blobs):
        raise PatchError(
            "image contains MSI's 0xFF AVX-512 Trial microcode: use the "
            "official trial path (flash this signed BIOS, select AVX-512 "
            "Trial in setup) instead of patching over it")
    targets = [b for b in blobs if b.rev > 0x16]
    if not targets:
        raise PatchError(f"no >0x16 90672 microcode to replace (found revisions "
                         f"{[hex(b.rev) for b in blobs] or 'none'})")
    if len(blobs) > 1 and not replace_all:
        raise PatchError(
            f"image has {len(blobs)} 90672 microcodes "
            f"({[hex(b.rev) for b in blobs]}); refusing ambiguous auto-patch. "
            "Re-run with --replace-all only if you have verified every slot's "
            "role (e.g. with MMTool), or use an official trial-microcode BIOS.")
    for b in targets:
        if donor["data"].__len__() > b.total_size:
            raise PatchError(
                f"donor ({len(donor['data'])} B) does not fit slot at "
                f"{b.offset:#x} ({b.total_size} B)")
        if donor["flags"] & ~b.flags:
            raise PatchError(
                f"donor platform flags {donor['flags']:#x} are not a subset of "
                f"slot flags {b.flags:#x} at {b.offset:#x}")

    buf = bytearray(data)
    applied = []
    for b in targets:
        slot = donor["data"] + b"\x00" * (b.total_size - len(donor["data"]))
        buf[b.offset:b.offset + b.total_size] = slot
        applied.append(f"microcode slot @{b.offset:#x}: rev {b.rev:#x} -> "
                       f"rev {donor['rev']:#x} ({len(donor['data'])} B donor, "
                       f"zero-padded to {b.total_size} B)")

    fsp_applied = []
    if patch_fsp:
        cur = bytes(buf)
        siinit = [m.start() for m in re.finditer(re.escape(FSP_SIINIT_OLD), cur)]
        if len(siinit) == 1:
            i = siinit[0]
            buf[i:i + 4] = FSP_SIINIT_NEW
            fsp_applied.append(f"SiInitFsp pattern at {i:#x}: 24 01 8B E5 -> 24 00 8B E5")
        else:
            fsp_applied.append(f"SiInitFsp pattern occurs {len(siinit)}x in raw bytes "
                               "(expected exactly 1; module is likely compressed) -- skipped")
        rep = fsp_pattern_report(bytes(buf))
        cands = rep["generic_and_eax_candidates"]
        # candidates were computed pre-SiInit-patch on identical bytes except above; recompute guard:
        if len(cands) == 1:
            i = int(cands[0], 16)
            buf[i:i + 3] = b"\x83\xe0\x00"
            fsp_applied.append(f"GenericComponentPeiEntry AND EAX,3 -> AND EAX,0 at {i:#x} "
                               "(unique MSR 0xAF/WRMSR-context candidate)")
        else:
            fsp_applied.append(f"GenericComponentPeiEntry candidates: {len(cands)} "
                               "(expected exactly 1 with MOV ECX,0xAF + WRMSR context) -- skipped")

    out = bytes(buf)
    # verify by re-scanning the output exactly as a loader-side audit would
    recheck = scan_image_bytes(out)
    bad = [m for m in recheck["microcodes_90672"] if int(m["revision"], 16) > 0x16]
    if bad:
        raise PatchError(f"post-patch verification failed, unpatched slots remain: {bad}")
    with open(out_path, "wb") as fh:
        fh.write(out)
    # input untouched?
    data_after, _ = read_image(in_path)
    if hashlib.sha256(data_after).hexdigest() != in_hash:
        raise PatchError("INTERNAL ERROR: input changed during patching; output discarded")
    report = {
        "input": abspath(in_path), "member": member, "input_sha256": in_hash,
        "output": abspath(out_path), "output_sha256": recheck["sha256"],
        "donor_sha256": donor["sha256"], "donor_revision": hex(donor["rev"]),
        "microcode_replacements": applied,
        "fsp_patches": fsp_applied,
        "post_patch_verdict": recheck["verdict"],
    }
    with open(out_path + ".report.txt", "w") as fh:
        fh.write(json.dumps(report, indent=2) + "\n\n")
        fh.write(WARNING_BANNER + "\n")
    for line in applied + fsp_applied:
        log("  " + line)
    log(f"patched image written: {out_path}")
    log(f"report: {out_path}.report.txt")
    return report


# --------------------------------------------------------------------------
# mcupdate_GenuineIntel.dll (.drt section) -- the in-Windows, no-flash path
#
# Format (reverse-engineered from the stock dll, fully re-validated here):
#   .drt section starts with a 28-byte header:
#     u32 magic 'SCMC' (0x4D434D53), u32 0, u32 section_used_size, u32 0,
#     u32 entry_count, u32 0x18, u32 2
#   then entry_count index records of 32 bytes at +0x1C:
#     {u32 sig, u32 rev, u32 0, u32 entry_len, u32 0, u32 data_off, u32 0, u32 type=2}
#     data_off is relative to the section start and points at a 36-byte
#     entry header {2,0,blob_total,0,36,platform_flags,0,1,sig} followed
#     by the microcode blob (entry_len == 36 + blob_total).
# The last entries' data region (section_used_size end) is contiguous, so
# a new entry can replace the tail entries without resizing the PE.
# --------------------------------------------------------------------------

DRT_MAGIC = 0x4D434D53
DRT_HDR = 28
DRT_ENTRY = 32
UCODE_ENTRY_HDR = 36


class McupdateError(PatchError):
    pass


def parse_mcupdate(data, strict=True):
    # strict=True enforces entry_len==36+blob_total and the sequential
    # chain-walk landing exactly on used_size (stock invariant). Variant
    # builds (zero-pad / table-cover) intentionally break one of these;
    # parse them with strict=False and consult the returned chain_ok.
    if len(data) < 0x40 or data[:2] != b"MZ":
        raise McupdateError("not a PE file (no MZ header)")
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe:pe + 4] != b"PE\x00\x00":
        raise McupdateError("PE signature not found")
    nsec = struct.unpack_from("<H", data, pe + 6)[0]
    optsz = struct.unpack_from("<H", data, pe + 20)[0]
    sections = {}
    for i in range(nsec):
        o = pe + 24 + optsz + i * 40
        name = data[o:o + 8].rstrip(b"\x00").decode("ascii", "replace")
        vs, va, rs, rp = struct.unpack_from("<IIII", data, o + 8)
        sections[name] = {"va": va, "vsize": vs, "rawsize": rs, "rawptr": rp}
    if ".drt" not in sections:
        raise McupdateError(f"no .drt section (sections: {sorted(sections)})")
    sec = sections[".drt"]
    base = sec["rawptr"]
    magic, _z1, used, _z2, count, unk18, unk2 = struct.unpack_from("<7I", data, base)
    if magic != DRT_MAGIC:
        raise McupdateError(f".drt magic {magic:#010x} != 'SCMC' -- unexpected dll layout, refusing")
    if used > sec["rawsize"] or used > sec["vsize"] + 0x1000:
        raise McupdateError(f".drt used size {used:#x} outside section bounds")
    entries = []
    for i in range(count):
        o = base + DRT_HDR + DRT_ENTRY * i
        if o + DRT_ENTRY > len(data):
            raise McupdateError(f"index entry {i} runs past EOF")
        sig, rev, _a, elen, _b, doff, _c, typ = struct.unpack_from("<8I", data, o)
        entries.append({"index": i, "sig": sig, "rev": rev, "entry_len": elen,
                        "data_off": doff, "type": typ})
    # validate every entry against its blob (sig==0 slots are empty/tombstones)
    for e in entries:
        if e["type"] != 2:
            raise McupdateError(f"entry {e['index']} type {e['type']} != 2")
        if e["sig"] == 0 and e["rev"] == 0 and e["entry_len"] == 0 and e["data_off"] == 0:
            e["empty"] = True
            continue
        boff = base + e["data_off"] + UCODE_ENTRY_HDR
        if boff + 48 > len(data):
            raise McupdateError(f"entry {e['index']} blob runs past EOF")
        hdr_ver, brev, _bd, bsig = struct.unpack_from("<IIII", data, boff)
        btotal = struct.unpack_from("<I", data, boff + 32)[0]
        bflags = struct.unpack_from("<I", data, boff + 24)[0]
        if hdr_ver != 1 or bsig != e["sig"] or brev != e["rev"]:
            raise McupdateError(
                f"entry {e['index']}: table sig/rev ({e['sig']:#x}/{e['rev']:#x}) "
                f"!= blob ({bsig:#x}/{brev:#x})")
        if btotal == 0:      # legacy convention: 2000 data + 48 header
            btotal = 2048
        if e["entry_len"] != UCODE_ENTRY_HDR + btotal:
            if strict:
                raise McupdateError(
                    f"entry {e['index']}: entry_len {e['entry_len']} != 36+blob_total {btotal}")
            e["entry_len_mismatch"] = True
        if boff + btotal > base + used:
            raise McupdateError(f"entry {e['index']} blob exceeds .drt used size")
        if dword_sum(data[boff:boff + btotal]) != 0:
            raise McupdateError(f"entry {e['index']} blob checksum invalid")
        e.update({"blob_file_off": boff, "blob_total": btotal, "blob_flags": bflags,
                  "blob_sha256": hashlib.sha256(data[boff:boff + btotal]).hexdigest()})
    # Sequential-walk invariant (verified on stock dlls): following the
    # 36-byte entry headers back-to-back from the first data entry must
    # land EXACTLY on used_size. Boot loaders that walk the chain fail
    # the whole file when this breaks (zero-filled remainder did).
    _chain_ok = True
    _first = next((e for e in entries if not e.get("empty")), None)
    if _first is not None:
        _cur = _first["data_off"]
        _steps = 0
        while _cur < used:
            _hoff = base + _cur
            if _hoff + UCODE_ENTRY_HDR > len(data):
                _chain_ok = False
                break
            _bt = struct.unpack_from("<I", data, _hoff + 8)[0] or 2048
            _cur += UCODE_ENTRY_HDR + _bt
            _steps += 1
            if _steps > count + 2:
                _chain_ok = False
                break
        else:
            _chain_ok = (_cur == used)
        if not _chain_ok and strict:
            raise McupdateError(
                f"entry chain walk ends at .drt+{_cur:#x}, used_size is {used:#x} "
                "(sequential loaders would fail this file)")
    return {"sections": sections, "drt": sec, "drt_base": base,
            "used_size": used, "count": count, "entries": entries,
            "chain_ok": _chain_ok}


def mcupdate_report(parsed):
    adl = [e for e in parsed["entries"] if e["sig"] == CPUID_ADL]
    return {
        "chain_ok": parsed.get("chain_ok", True),
        "entry_count": parsed["count"],
        "drt_used_size": hex(parsed["used_size"]),
        "adl_90672_entries": [{"index": e["index"], "revision": hex(e["rev"]),
                               "entry_len": e["entry_len"],
                               "blob_sha256": e["blob_sha256"]} for e in adl],
        "tail_entries": [{"index": e["index"], "sig": hex(e["sig"]),
                          "revision": hex(e["rev"]), "data_off": hex(e["data_off"]),
                          "entry_len": e["entry_len"]} for e in parsed["entries"][-3:]],
    }


def build_patched_mcupdate(dll_path, donor_path, out_path,
                           allow_unpinned=False, pad_mode="terminator", log=print):
    # pad_mode: "terminator" (dummy entry lands walk exactly on used_size),
    # "zero" (zero-fill remainder; header-walkers overshoot), "cover"
    # (table entry_len spans the whole tail region; header-walkers overshoot,
    # table-walkers land exact). Variants exist to isolate which invariant
    # the boot loader actually enforces -- see VM boot-test results.
    """Build a patched mcupdate copy carrying the FF (or given) donor.

    Never touches dll_path. Returns a report dict. The output is a full
    PE copy with identical size/layout; only the replaced tail entries'
    index records, their 36-byte header, the donor blob and zero-fill
    differ."""
    if abspath(dll_path) == abspath(out_path):
        raise McupdateError("output must differ from the input dll")
    donor_sha_pre = hashlib.sha256(open(donor_path, "rb").read()).hexdigest()
    if donor_sha_pre == FF_DONOR_SHA256:
        pinned = FF_DONOR_SHA256
    elif donor_sha_pre == DONOR_SHA256:
        pinned = DONOR_SHA256
    elif allow_unpinned:
        pinned = donor_sha_pre          # header/checksum validation still applies
    else:
        raise McupdateError(
            f"donor SHA-256 {donor_sha_pre} matches neither pinned donor "
            f"(0xFF trial {FF_DONOR_SHA256[:16]}… / 0x15 {DONOR_SHA256[:16]}…); "
            "pass --allow-unpinned-donor only for a microcode you extracted "
            "yourself from a signed source")
    donor = load_and_validate_donor(
        donor_path, allow_unpinned=allow_unpinned, pinned_sha256=pinned,
        rev_ok=lambda r: r in (0xFF,) or r <= 0x16)
    data = open(dll_path, "rb").read()
    in_sha = hashlib.sha256(data).hexdigest()
    parsed = parse_mcupdate(data)
    base, used = parsed["drt_base"], parsed["used_size"]
    entries = parsed["entries"]
    buf = bytearray(data)
    actions = []

    def write_table_entry(idx, sig, rev, elen, doff):
        o = base + DRT_HDR + DRT_ENTRY * idx
        struct.pack_into("<8I", buf, o, sig, rev, 0, elen, 0, doff, 0, 2)

    def write_data_entry(file_hdr_off, blob_total, flags):
        struct.pack_into("<9I", buf, file_hdr_off, 2, 0, blob_total, 0,
                         UCODE_ENTRY_HDR, flags, 0, 1, CPUID_ADL)
        blob_off = file_hdr_off + UCODE_ENTRY_HDR
        buf[blob_off:blob_off + len(donor["data"])] = donor["data"]

    adl = [e for e in entries if e["sig"] == CPUID_ADL]
    donor_len = len(donor["data"])
    if adl:
        e = adl[0]
        if e["rev"] == donor["rev"]:
            raise McupdateError(f"dll already carries 90672 rev {e['rev']:#x} -- nothing to do")
        if e["rev"] > donor["rev"]:
            raise McupdateError(f"dll carries newer 90672 rev {e['rev']:#x}; refusing to replace")
        if e["blob_total"] < donor_len:
            raise McupdateError(
                f"existing 90672 slot (rev {e['rev']:#x}) is {e['blob_total']} B, "
                f"donor needs {donor_len} B")
        hoff = base + e["data_off"]
        write_data_entry(hoff, e["blob_total"], e["blob_flags"])
        if donor_len < e["blob_total"]:
            s = hoff + UCODE_ENTRY_HDR + donor_len
            buf[s:hoff + UCODE_ENTRY_HDR + e["blob_total"]] = b"\x00" * (e["blob_total"] - donor_len)
        write_table_entry(e["index"], CPUID_ADL, donor["rev"], e["entry_len"], e["data_off"])
        actions.append(f"replaced existing 90672 entry #{e['index']} "
                       f"rev {e['rev']:#x} -> {donor['rev']:#x} in its slot")
    else:
        need = UCODE_ENTRY_HDR + donor_len
        # walk tail entries (they must be contiguous and end exactly at used_size)
        tail = []
        total = 0
        for e in reversed(entries):
            tail.append(e)
            total += e["entry_len"]
            if total >= need:
                break
        tail.reverse()
        first = tail[0]
        if first["data_off"] + total != used:
            raise McupdateError("tail entries do not end at .drt used_size; refusing layout guess")
        if total < need:
            raise McupdateError(f"tail region {total} B too small for donor entry {need} B")
        region_start = base + first["data_off"]
        region_end = base + used
        buf[region_start:region_end] = b"\x00" * (region_end - region_start)
        write_data_entry(region_start, donor_len, donor["flags"])
        tbl_len = total if pad_mode == "cover" else need
        write_table_entry(first["index"], CPUID_ADL, donor["rev"], tbl_len, first["data_off"])
        for e in tail[1:]:
            write_table_entry(e["index"], 0, 0, 0, 0)
        # Sequential loaders walk entry headers back-to-back and must land
        # exactly on used_size (stock dll does, in 127 steps). A zero-filled
        # remainder breaks that walk (type-0 headers, overshoot) and the
        # boot loader fails the file. Fill the remainder with one dummy
        # terminator entry (unmatched sig, zero blob: dword sum 0) whose
        # size lands the walk exactly on the section end.
        remainder = total - need
        if pad_mode == "terminator" and remainder >= UCODE_ENTRY_HDR:
            dummy_off = region_start + need
            struct.pack_into("<9I", buf, dummy_off, 2, 0,
                             remainder - UCODE_ENTRY_HDR, 0,
                             UCODE_ENTRY_HDR, 0, 0, 1, 0xDEADF00D)
        actions.append(
            f"no 90672 entry existed: replaced tail entries "
            f"{[e['index'] for e in tail]} (sigs {[hex(e['sig']) for e in tail]}) "
            f"with one 90672 rev {donor['rev']:#x} entry ({need} B) at .drt+{first['data_off']:#x}; "
            f"remaining {remainder} B pad_mode={pad_mode}")

    # Recompute the PE header checksum (signing tools update it again
    # later; keep the unsigned patched file self-consistent regardless).
    _pe = struct.unpack_from("<I", buf, 0x3C)[0]
    _cs_off = _pe + 24 + 64
    struct.pack_into("<I", buf, _cs_off, 0)
    _sum = 0
    _n = len(buf) & ~1
    for _i in range(0, _n, 2):
        _sum += struct.unpack_from("<H", buf, _i)[0]
    _sum = (_sum & 0xFFFF) + (_sum >> 16)
    _sum = (_sum & 0xFFFF) + (_sum >> 16)
    _sum += len(buf)
    struct.pack_into("<I", buf, _cs_off, _sum & 0xFFFFFFFF)

    out = bytes(buf)
    if len(out) != len(data):
        raise McupdateError("internal error: output size changed")
    # verify: re-parse and confirm untouched entries are byte-identical
    reparsed = parse_mcupdate(out, strict=(pad_mode == "terminator"))
    before = {e["index"]: e["blob_sha256"] for e in entries}
    replaced_idx = {e["index"] for e in entries if e["sig"] == CPUID_ADL} | \
                   {e["index"] for e in entries[-3:]}
    for e in reparsed["entries"]:
        if e["index"] in replaced_idx or e["sig"] == CPUID_ADL or e.get("empty"):
            continue
        if e["blob_sha256"] != before.get(e["index"]):
            raise McupdateError(f"internal error: untouched entry {e['index']} changed")
    adl2 = [e for e in reparsed["entries"] if e["sig"] == CPUID_ADL]
    if len(adl2) != 1 or adl2[0]["rev"] != donor["rev"] or \
            adl2[0]["blob_sha256"] != donor["sha256"]:
        raise McupdateError("post-build verification failed: donor entry not found intact")
    with open(out_path, "wb") as fh:
        fh.write(out)
    if hashlib.sha256(open(dll_path, "rb").read()).hexdigest() != in_sha:
        raise McupdateError("internal error: input dll changed during build")
    report = {
        "input_dll": abspath(dll_path), "input_sha256": in_sha,
        "output_dll": abspath(out_path), "output_sha256": hashlib.sha256(out).hexdigest(),
        "donor_sha256": donor["sha256"], "donor_revision": hex(donor["rev"]),
        "actions": actions, "pad_mode": pad_mode,
        "post_build": mcupdate_report(reparsed),
    }
    with open(out_path + ".report.json", "w") as fh:
        json.dump(report, fh, indent=2)
        fh.write("\n")
    for a in actions:
        log("  " + a)
    log(f"patched mcupdate written: {out_path} (same size as input: {len(out)} B)")
    log(f"report: {out_path}.report.json")
    return report


APPLY_PS1 = """\
# Apply the patched mcupdate_GenuineIntel.dll (built by AlderLakeAVX512Tool).
# Run ELEVATED. Backs up the original next to itself only if the backup
# does not exist yet, verifies hashes at every step, and refuses to
# proceed if anything does not match the build report.
param([Parameter(Mandatory=$true)][string]$PatchedDll)
$ErrorActionPreference = 'Stop'
$target = Join-Path $env:WINDIR 'System32\\mcupdate_GenuineIntel.dll'
$backup = "$target.avx512tool.bak"
if (-not (Test-Path $PatchedDll)) { throw "patched dll not found: $PatchedDll" }
if (-not (Test-Path $backup)) {
    Copy-Item -LiteralPath $target -Destination $backup
    Write-Host "backup created: $backup"
    (Get-FileHash $backup -Algorithm SHA256 | Select-Object -ExpandProperty Hash) |
        Set-Content -LiteralPath "$backup.sha256.txt"
} else {
    Write-Host "backup already exists (kept): $backup"
}
Write-Host "original SHA256: $((Get-FileHash $target -Algorithm SHA256).Hash)"
Write-Host "patched  SHA256: $((Get-FileHash $PatchedDll -Algorithm SHA256).Hash)"
takeown.exe /f $target | Out-Null
icacls.exe $target /grant "$($env:USERNAME):F" | Out-Null
Copy-Item -LiteralPath $PatchedDll -Destination $target -Force
$now = (Get-FileHash $target -Algorithm SHA256).Hash
$want = (Get-FileHash $PatchedDll -Algorithm SHA256).Hash
if ($now -ne $want) { throw "hash mismatch after copy -- restore with restore_mcupdate.ps1" }
Write-Host "installed OK. Reboot, then run:  py avx512_tool.py doctor"
Write-Host "Undo anytime with restore_mcupdate.ps1 (also elevated)."
"""

RESTORE_PS1 = """\
# Restore the original mcupdate_GenuineIntel.dll from the tool backup.
# Run ELEVATED.
$ErrorActionPreference = 'Stop'
$target = Join-Path $env:WINDIR 'System32\\mcupdate_GenuineIntel.dll'
$backup = "$target.avx512tool.bak"
if (-not (Test-Path $backup)) { throw "backup not found: $backup" }
takeown.exe /f $target | Out-Null
icacls.exe $target /grant "$($env:USERNAME):F" | Out-Null
Copy-Item -LiteralPath $backup -Destination $target -Force
Write-Host "restored: $target"
Write-Host "SHA256 now: $((Get-FileHash $target -Algorithm SHA256).Hash)"
Write-Host "Reboot to return to the stock early-load microcode."
"""


def _elevated_powershell(script_path, args, log=print):
    """Run a .ps1 elevated via ShellExecute 'runas'; returns True if launched."""
    import ctypes as _ct
    argline = " ".join(f'"{a}"' for a in args)
    cmd = f'powershell.exe -NoProfile -ExecutionPolicy Bypass -File "{script_path}" {argline}'
    log(f"requesting elevation: {cmd}")
    r = _ct.windll.shell32.ShellExecuteW(None, "runas", "powershell.exe",
                                         f'-NoProfile -ExecutionPolicy Bypass -File "{script_path}" {argline}',
                                         None, 1)
    if int(r) <= 32:
        raise McupdateError(f"elevation prompt failed/cancelled (ShellExecute={r})")
    return True


def mcupdate_prep(dll_path, donor_path, out_dir, apply=False,
                  allow_unpinned=False, pad_mode="terminator", log=print):
    if pad_mode != "terminator":
        log(f"WARNING: pad_mode={pad_mode} intentionally breaks the sequential "
            "chain invariant (variant isolation test only)")
    os.makedirs(out_dir, exist_ok=True)
    patched = os.path.join(out_dir, "mcupdate_GenuineIntel.patched.dll")
    if os.path.exists(patched):
        raise McupdateError(f"{patched} already exists; move it aside or pick another --out dir")
    report = build_patched_mcupdate(dll_path, donor_path, patched,
                                    allow_unpinned=allow_unpinned,
                                    pad_mode=pad_mode, log=log)
    apply_ps1 = os.path.join(out_dir, "apply_mcupdate.ps1")
    restore_ps1 = os.path.join(out_dir, "restore_mcupdate.ps1")
    open(apply_ps1, "w").write(APPLY_PS1)
    open(restore_ps1, "w").write(RESTORE_PS1)
    log(f"scripts written: {apply_ps1} / {restore_ps1}")
    log("dry-run only so far: nothing in System32 was modified.")
    if apply:
        log("launching elevated apply (approve the UAC prompt)...")
        _elevated_powershell(apply_ps1, [patched], log)
        log("apply launched in the elevated window; watch it for the hash check, then reboot.")
    else:
        log("to install: run apply_mcupdate.ps1 elevated, or re-run with --apply. Then reboot.")
    return report


def mcupdate_restore(dll_path, work_dir=None, log=print):
    work_dir = work_dir or os.path.join(TOOL_DIR, "mcupdate_work")
    os.makedirs(work_dir, exist_ok=True)
    restore_ps1 = os.path.join(work_dir, "restore_mcupdate.ps1")
    open(restore_ps1, "w").write(RESTORE_PS1)
    backup = dll_path + ".avx512tool.bak"
    if not os.path.exists(backup):
        raise McupdateError(f"no backup at {backup} -- nothing to restore (stock dll untouched?)")
    log(f"backup found: {backup} SHA256 {hashlib.sha256(open(backup,'rb').read()).hexdigest()}")
    _elevated_powershell(restore_ps1, [], log)
    log("restore launched elevated; reboot afterwards.")
    return restore_ps1


WARNING_BANNER = """\
WARNING -- READ BEFORE FLASHING
* The AMI capsule signature is now invalid: M-Flash / EZ-Flash / Q-Flash
  (in-BIOS tools) will normally REJECT this image. That rejection is the
  loader doing its job; do not fight it with random force-flags.
* Accepted flash paths for a patched image: USB BIOS FlashBack (boards
  that have it), Intel FPT from Windows (`fptw64 -bios -f <file>`, only
  if the BIOS region is not locked), or an external SPI programmer
  (CH341A + SOIC clip) writing the full 32 MiB image.
* MS-7D46 (PRO H610M-G WIFI DDR4) has NO FlashBack button and a single
  256-Mbit BIOS chip: a bad flash needs that external programmer. Prefer
  the signed official v11 'AVX-512 Trial' path on this board.
* Save/screenshot your current BIOS settings first, keep the current
  official BIOS file on the same USB stick, never interrupt a flash,
  and expect to lose microcode security fixes newer than 0x15/0x16.
* E-cores must be disabled in BIOS setup or AVX-512 code can be
  scheduled onto an E-core and crash (#UD). A fused-off CPU batch
  (see `batch`) can never work, patched image or not.
"""


# --------------------------------------------------------------------------
# batch-code gate (fused-off silicon cannot be fixed by any loader)
# --------------------------------------------------------------------------

def assess_batch(code):
    code = (code or "").strip().upper()
    m = re.match(r"^([VX])(\d)(\d\d)", code)
    if not m:
        return {"input": code, "verdict": "UNKNOWN",
                "detail": "batch format not recognised (expected e.g. X149K..., "
                          "printed on the CPU box / IHS last line)"}
    _plant, year_d, week_s = m.groups()
    year = 2020 + int(year_d)
    week = int(week_s)
    stamp = (year - 2020) * 100 + week          # wiki encoding: 150 = 2021-W50, 202 = 2022-W02
    if week < 1 or week > 53:
        return {"input": code, "verdict": "UNKNOWN", "detail": f"week {week} is not a real week"}
    if stamp < 150:
        v, d = "LIKELY-AVX512-CAPABLE", ("pre-2022-w2 batch: AVX-512 was not yet "
                                         "fused off; community reports consistently work here. "
                                         "Batch is a prior, not proof -- the FF load + "
                                         "avx512_test.exe result is definitive. Visual check: "
                                         "capable chips carry the round 'Intel Inside' logo "
                                         "on the IHS (fused chips: square logo).")
    elif stamp <= 201:
        v, d = "UNCERTAIN", ("2021-w50..2022-w1 transition batches: some fused off, "
                             "some not (SKU-dependent exceptions exist both ways). "
                             "Definitive checks: IHS logo (circle=capable, square=fused), "
                             "then FF load + CPUID/test, then driver probe-zmm.")
    else:
        v, d = "LIKELY-FUSED-OFF", ("2022 week 2 or later: per Intel's own statement it "
                                    "blows an internal fuse to physically disable AVX-512 "
                                    "on later production -- a blown fuse cannot be "
                                    "un-blown by any loader, driver or microcode, and no "
                                    "software workaround is known. Confirm before giving "
                                    "up: IHS logo (square=fused) or driver probe-zmm on a "
                                    "P-core (illegal-instruction = datapath really gone).")
    return {"input": code, "verdict": v, "detail": d,
            "manufactured": f"{year}-W{week:02d}"}


# --------------------------------------------------------------------------
# this-machine diagnosis (Windows registry + mcupdate scan + test exe)
# --------------------------------------------------------------------------

def _reg_read(root, path):
    import winreg
    out = {}
    try:
        with winreg.OpenKey(root, path) as key:
            i = 0
            while True:
                try:
                    name, value, _t = winreg.EnumValue(key, i)
                except OSError:
                    break
                out[name] = value
                i += 1
    except OSError:
        pass
    return out


def windows_doctor():
    info = {"platform": sys.platform}
    if sys.platform != "win32":
        info["error"] = "Windows registry diagnosis requires Windows; scan/patch still work"
        return info
    info["processor_identifier"] = os.environ.get("PROCESSOR_IDENTIFIER", "")
    cpu = _reg_read(0x80000002, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
    upd = cpu.get("Update Revision")
    # Registry "Update Revision" is a lone revision dword (verified len>=4
    # on this machine, dword0 == BIOS microcode rev), unlike MSR 0x8B
    # where the revision is bits 63:32. Reading dword0 is correct here.
    if isinstance(upd, (bytes, bytearray)) and len(upd) >= 4:
        info["loaded_microcode_revision"] = hex(struct.unpack_from("<I", bytes(upd), 0)[0])
    info["cpu_name"] = cpu.get("ProcessorNameString", "")
    info["patch_source"] = cpu.get("Patch Source")
    bios = _reg_read(0x80000002, r"HARDWARE\DESCRIPTION\System\BIOS")
    for k in ("BIOSVersion", "BaseBoardProduct", "BaseBoardManufacturer",
              "SystemManufacturer", "SystemProductName", "BIOSReleaseDate"):
        if k in bios:
            info[k] = bios[k]
    # IsProcessorFeaturePresent: informational only (constant table varies by SDK)
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.IsProcessorFeaturePresent.argtypes = [ctypes.c_uint]
        k32.IsProcessorFeaturePresent.restype = ctypes.c_bool
        # PF_AVX=39, PF_AVX2=40, PF_AVX512F=41 (winnt.h in Windows Kits
        # 10.0.26100.0: PF_AVX512F_INSTRUCTIONS_AVAILABLE = 41)
        info["IsProcessorFeaturePresent"] = {
            f"PF_{n}": bool(k32.IsProcessorFeaturePresent(c))
            for n, c in (("AVX", 39), ("AVX2", 40), ("AVX512F", 41))}
    except OSError:
        pass
    # What will Windows' early loader do next boot? Parse mcupdate payload.
    mcpath = MCUPDATE_DEFAULT
    if os.path.exists(mcpath):
        data = open(mcpath, "rb").read()
        mcrep = {"path": mcpath, "sha256": hashlib.sha256(data).hexdigest()}
        try:
            parsed = parse_mcupdate(data)
            rep = mcupdate_report(parsed)
            mcrep.update(rep)
            adl = rep["adl_90672_entries"]
            if not adl:
                mcrep["note"] = ("stock dll: no 90672 entry, early loader "
                                 "leaves the BIOS microcode untouched")
            elif any(int(e["revision"], 16) == 0xFF for e in adl):
                mcrep["note"] = ("PATCHED dll: carries 90672 rev 0xFF -- if the "
                                 "boot chain accepts the modified dll, next boot "
                                 "loads it early (signature check may still reject "
                                 "the file; then loaded rev stays at the BIOS one)")
            else:
                mcrep["note"] = (f"carries 90672 rev(s) {[e['revision'] for e in adl]}: "
                                 "early loader loads it only if newer than the BIOS one")
        except McupdateError as exc:
            blobs = find_adl_microcodes(data)
            mcrep.update({"parse_error": str(exc),
                          "adl_90672_microcodes": [b.public() for b in blobs],
                          "note": f"unparseable .drt ({exc}); raw scan found "
                                  f"{len(blobs)} 90672 blob(s)"})
        info["mcupdate"] = mcrep
    # Bundled execution test verdict (CPUID + XCR0 gated, safe when absent)
    if os.path.exists(TEST_EXE):
        try:
            p = subprocess.run([TEST_EXE], capture_output=True, text=True, timeout=30)
            info["avx512_test_exe"] = {"exit_code": p.returncode,
                                      "output": (p.stdout + p.stderr).strip()[:2000]}
        except (OSError, subprocess.SubprocessError) as exc:
            info["avx512_test_exe"] = {"error": str(exc)}
    # Board-specific advisory
    product = str(info.get("BaseBoardProduct", ""))
    if "7D46" in product:
        info["board_bios_advisory"] = {
            "board": "MSI PRO H610M-G WIFI DDR4 (MS-7D46)",
            "known_versions": {v: [hex(r) for r in revs] for v, revs in KNOWN_7D46.items()},
            "recommended": ("Windows-only path (no BIOS flash): install the patched "
                            "mcupdate_GenuineIntel.dll (`mcupdate-prep --apply`) carrying "
                            "MSI's signed 0xFF AVX-512 Trial microcode (extracted from "
                            "official 7D46v11). Rev 0xFF is newer than the loaded 0x3E, "
                            "so the newer-only loader gate passes; the trial blob loads "
                            "at early boot before kernel feature enumeration. "
                            "See `plan`."),
            "flashback": ("no USB FlashBack button found in the MS-7D46 manual/spec "
                          "(M-Flash only, single 256-Mbit chip) -- another reason "
                          "the mcupdate path is preferred on this board"),
        }
    return info


def doctor_text(info, batch_code=None):
    lines = []
    g = info.get
    lines.append("== this machine ==")
    if g("cpu_name"):
        lines.append(f"CPU:            {g('cpu_name')}")
    if g("processor_identifier"):
        lines.append(f"Identifier:     {g('processor_identifier')}")
    if g("loaded_microcode_revision"):
        rev = int(g("loaded_microcode_revision"), 16)
        state = ("<= 0x16: AVX-512-capable microcode loaded"
                 if rev <= 0x16 else
                 "trial 0xFF loaded" if rev == 0xFF else
                 ">= 0x18: AVX-512 masked by microcode")
        lines.append(f"Microcode:      {g('loaded_microcode_revision')} ({state})")
    if g("patch_source") is not None:
        lines.append(f"Patch source:   {g('patch_source')} (registry 'Patch Source')")
    for k, label in (("BaseBoardManufacturer", "Board maker"), ("BaseBoardProduct", "Board"),
                     ("BIOSVersion", "BIOS version")):
        if g(k):
            lines.append(f"{label + ':':<16}{g(k)}")
    mc = g("mcupdate")
    if mc:
        lines.append(f"mcupdate:       {mc['note']}")
    t = g("avx512_test_exe")
    if t:
        if "output" in t:
            lines.append("avx512_test.exe:")
            lines += ["  " + ln for ln in t["output"].splitlines()]
        else:
            lines.append(f"avx512_test.exe: error {t.get('error')}")
    # Interpretation: trial microcode loaded yet AVX-512 still absent
    if g("loaded_microcode_revision") and t and "output" in t:
        try:
            _rev = int(g("loaded_microcode_revision"), 16)
        except (TypeError, ValueError):
            _rev = -1
        if _rev == 0xFF and "ABSENT" in t["output"]:
            lines.append("Interpretation: 0xFF trial microcode IS loaded but AVX-512 is "
                         "still absent -> the datapath is fused off on this chip, or the "
                         "FSP MSR 0xAF gate is active. Distinguish with "
                         "driver\\msr_client.py survey (MSR 0xAF per CPU) and probe-zmm "
                         "pinned to a P-core (ok=1: mask-only; illegal instruction: fused).")
    pf = g("IsProcessorFeaturePresent")
    if pf:
        lines.append(f"OS feature probe (informational): {pf}")
    adv = g("board_bios_advisory")
    if adv:
        lines.append("== MS-7D46 advisory ==")
        lines.append(f"Official versions -> 90672 microcodes: "
                     + ", ".join(f"v{v}={','.join(r)}" for v, r in adv['known_versions'].items()))
        lines.append(f"Recommended: {adv['recommended']}")
        lines.append(f"Flashback:   {adv['flashback']}")
    if batch_code:
        b = assess_batch(batch_code)
        lines.append(f"Batch {b['input']}: {b['verdict']} -- {b['detail']}")
    if g("error"):
        lines.append(f"note: {g('error')}")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# download official BIOS (hash-pinned, never flashes)
# --------------------------------------------------------------------------

def download_bios(version, out_dir, log=print):
    version = version.upper().lstrip("V")
    if version not in KNOWN_7D46:
        raise PatchError(f"unknown MS-7D46 version {version!r}; known: "
                         f"{', '.join(KNOWN_7D46)} (this tool only pins MSI 7D46 releases)")
    os.makedirs(out_dir, exist_ok=True)
    url = MSI_BIOS_URL.format(ver=version)
    dest_zip = os.path.join(out_dir, f"7D46v{version}.zip")
    log(f"downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "AlderLakeAVX512Tool/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest_zip, "wb") as fh:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
    sha = hashlib.sha256(open(dest_zip, "rb").read()).hexdigest()
    expected = MSI_BIOS_ZIP_SHA256.get(version)
    if expected and sha != expected:
        os.remove(dest_zip)
        raise PatchError(f"downloaded zip SHA-256 {sha} != pinned {expected}; "
                         "file deleted, nothing was flashed")
    log(f"zip SHA-256 OK: {sha}")
    zf = zipfile.ZipFile(dest_zip)
    extracted = []
    report = scan_file(dest_zip)
    log(f"90672 microcodes in this release: "
        f"{[(m['revision'], m['date']) for m in report['microcodes_90672']]}")
    log(f"verdict: {report['verdict']} -- {report['verdict_detail']}")
    for name in zf.namelist():
        if name.endswith("/"):
            continue
        target = os.path.join(out_dir, os.path.basename(name))
        with open(target, "wb") as fh:
            fh.write(zf.read(name))
        extracted.append(target)
        log(f"extracted: {target} (SHA-256 {hashlib.sha256(zf.read(name)).hexdigest()})")
    log("Next: put the extracted BIOS file (e.g. E7D46IMS.110) on a FAT32 USB "
        "stick and flash it from BIOS setup with M-Flash. This tool does not flash.")
    return extracted


# --------------------------------------------------------------------------
# plan (device-specific, evidence-based)
# --------------------------------------------------------------------------

PLAN_7D46 = """\
PLAN -- purely in Windows, no BIOS flash: Alder Lake AVX-512 via the
Windows early microcode loader (mcupdate_GenuineIntel.dll).

Why the loader accepts this: microcode loaders (bootmgfw/winload and the
CPU's own versioning) only load a NEWER revision. The donor used here is
MSI's signed AVX-512 Trial microcode with revision 0xFF (2021-11-11,
extracted from official BIOS 7D46v11) -- newer than the loaded 0x3E, so
no downgrade is ever requested. It loads at OS-loader time, before the
kernel enumerates CPUID/XCR0, so AVX-512 state is set up correctly. A
runtime downgrade to 0x15 would be refused and is NOT used anywhere.

0. GATE -- CPU batch (printed on the CPU box / IHS). Run: batch <CODE>
   >=202-w2 batches: Intel blows an internal fuse on later production
   (official statement, Mar 2022) -- physically disables the datapath;
   no software workaround is known. Batch is probabilistic (exceptions
   both ways): also check the IHS logo (round circle = capable silicon,
   square = fused off), and use driver\\msr_client.py probe-zmm for a
   definitive datapath verdict before concluding.
{batch_line}
1. DIAGNOSE:  py avx512_tool.py doctor
   Confirm: loaded microcode shown, mcupdate note says stock/no 90672.
2. PREPARE (dry run, modifies nothing in System32):
     py avx512_tool.py mcupdate-prep
   Builds mcupdate_work\\mcupdate_GenuineIntel.patched.dll (same size/
   layout as stock; tail Atom entries replaced by the 90672 0xFF entry)
   plus apply/restore scripts and a JSON report. Read the report.
3. APPLY (one UAC prompt; script backs up the original first):
     py avx512_tool.py mcupdate-prep --apply
   The elevated script creates mcupdate_GenuineIntel.dll.avx512tool.bak
   (+ .sha256.txt), installs the patched dll and hash-verifies it.
   It changes nothing else: no BIOS, no drivers, no Secure Boot edits.
4. REBOOT, then verify:
     py avx512_tool.py doctor
     avx512_test.exe
   a) Loaded microcode 0xFF + test exit 0  -> DONE. AVX-512 is on.
      Keep AVX-512 workloads on P-cores (affinity) if E-cores are
      enabled in setup.
   b) Loaded microcode still 0x3E -> the boot chain rejected the
      modified dll (signature policy). Safe fallback by design:
      restore (step 6) -- the BIOS-path commands in this tool
      (download-bios 11 + M-Flash, or `patch`) are the only remaining
      route on this board.
   c) Loaded 0xFF but test still absent -> the FSP's MSR 0xAF E-core
      gate is active. Disable E-cores in BIOS *setup* (a settings
      change, NOT a flash) and reboot once, or use the experimental
      MSR driver in driver/ (see its README for signing requirements).
5. WINDOWS UPDATE CAVEAT: a cumulative update may replace
   mcupdate_GenuineIntel.dll with a stock one (AVX-512 then turns off
   again at next boot). Re-run step 2-4 after such updates; `doctor`
   always shows the dll state.
6. ROLLBACK (any time, no flash):
     py avx512_tool.py mcupdate-restore
     then reboot. Original file and behaviour return.
"""


# --------------------------------------------------------------------------
# GUI
# --------------------------------------------------------------------------

def gui():
    import queue
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    log_q = queue.Queue()
    root = tk.Tk()
    root.title("Alder Lake AVX-512 Tool (MS-7D46-aware)")
    root.geometry("960x680")

    top = ttk.Frame(root, padding=8)
    top.pack(fill="x")
    batch_var = tk.StringVar()
    bios_var = tk.StringVar()
    ucode_var = tk.StringVar(value=DONOR_DEFAULT if os.path.exists(DONOR_DEFAULT) else "")
    out_var = tk.StringVar()

    def log(*a):
        log_q.put(" ".join(str(x) for x in a))

    def pump():
        try:
            while True:
                txt.get("1.0", "end")  # noqa - keep widget ref warm
                line = log_q.get_nowait()
                txt.insert("end", line + "\n")
                txt.see("end")
        except queue.Empty:
            pass
        root.after(80, pump)

    def run_async(fn):
        import threading
        def target():
            try:
                fn()
            except Exception as exc:  # noqa: BLE001 - report to log pane
                log(f"ERROR: {exc}")
        threading.Thread(target=target, daemon=True).start()

    ttk.Label(top, text="CPU batch (e.g. X149K123):").grid(row=0, column=0, sticky="e")
    ttk.Entry(top, textvariable=batch_var, width=22).grid(row=0, column=1, sticky="w")
    ttk.Button(top, text="Assess batch", command=lambda: run_async(
        lambda: log(assess_batch(batch_var.get())["verdict"], "--",
                    assess_batch(batch_var.get())["detail"]))).grid(row=0, column=2, padx=4)

    ttk.Label(top, text="BIOS image / zip:").grid(row=1, column=0, sticky="e")
    ttk.Entry(top, textvariable=bios_var, width=64).grid(row=1, column=1, sticky="w")
    ttk.Button(top, text="Browse…", command=lambda: bios_var.set(
        filedialog.askopenfilename(filetypes=[("BIOS", "*.bin *.rom *.cap *.fd *.zip *.1*"), ("all", "*.*")]) or bios_var.get())
    ).grid(row=1, column=2, padx=4)

    ttk.Label(top, text="Donor µcode (0x15):").grid(row=2, column=0, sticky="e")
    ttk.Entry(top, textvariable=ucode_var, width=64).grid(row=2, column=1, sticky="w")
    ttk.Button(top, text="Browse…", command=lambda: ucode_var.set(
        filedialog.askopenfilename(filetypes=[("microcode", "*.pdb *.bin"), ("all", "*.*")]) or ucode_var.get())
    ).grid(row=2, column=2, padx=4)

    ttk.Label(top, text="Patched output:").grid(row=3, column=0, sticky="e")
    ttk.Entry(top, textvariable=out_var, width=64).grid(row=3, column=1, sticky="w")
    ttk.Button(top, text="Browse…", command=lambda: out_var.set(
        filedialog.asksaveasfilename(defaultextension=".bin",
                                     filetypes=[("BIOS", "*.bin *.rom"), ("all", "*.*")]) or out_var.get())
    ).grid(row=3, column=2, padx=4)

    btns = ttk.Frame(root, padding=8)
    btns.pack(fill="x")
    txt = tk.Text(root, wrap="word", height=30)
    txt.pack(fill="both", expand=True, padx=8, pady=4)

    def do_doctor():
        run_async(lambda: log(doctor_text(windows_doctor(), batch_var.get() or None)))
    def do_scan():
        def _s():
            rep = scan_file(bios_var.get())
            log(json.dumps({k: rep[k] for k in
                            ("file", "member", "size", "sha256", "microcodes_90672",
                             "fsp_patterns", "verdict", "verdict_detail")}, indent=2))
        run_async(_s)
    def do_download():
        run_async(lambda: download_bios("11", os.path.join(TOOL_DIR, "bios_download"), log))
    def do_patch():
        def _p():
            if not out_var.get():
                raise PatchError("choose a patched output path first")
            rep = patch_image(bios_var.get(), ucode_var.get(), out_var.get(), log=log)
            log("post-patch verdict:", rep["post_patch_verdict"])
            log(WARNING_BANNER)
        run_async(_p)
    def do_plan():
        run_async(lambda: log(plan_text(batch_var.get() or None)))
    def do_mcprep():
        run_async(lambda: mcupdate_prep(
            MCUPDATE_DEFAULT, FF_DONOR_DEFAULT,
            os.path.join(TOOL_DIR, "mcupdate_work"), apply=False, log=log))
    def do_mcapply():
        def _a():
            work = os.path.join(TOOL_DIR, "mcupdate_work")
            patched = os.path.join(work, "mcupdate_GenuineIntel.patched.dll")
            if not os.path.exists(patched):
                mcupdate_prep(MCUPDATE_DEFAULT, FF_DONOR_DEFAULT, work, apply=True, log=log)
            else:
                apply_ps1 = os.path.join(work, "apply_mcupdate.ps1")
                open(apply_ps1, "w").write(APPLY_PS1)
                open(os.path.join(work, "restore_mcupdate.ps1"), "w").write(RESTORE_PS1)
                _elevated_powershell(apply_ps1, [patched], log)
                log("apply launched elevated; reboot when it reports the hash check OK.")
        run_async(_a)
    def do_mcrest():
        run_async(lambda: mcupdate_restore(MCUPDATE_DEFAULT, log=log))
    def do_test():
        def _t():
            if not os.path.exists(TEST_EXE):
                log("avx512_test.exe not found next to the tool")
                return
            p = subprocess.run([TEST_EXE], capture_output=True, text=True, timeout=30)
            log(p.stdout + p.stderr)
            log(f"avx512_test exit code: {p.returncode} (0=executing, 2=absent)")
        run_async(_t)

    for label, fn in (("Doctor", do_doctor), ("Plan (no-flash)", do_plan),
                      ("Prepare mcupdate patch", do_mcprep),
                      ("Apply mcupdate patch + reboot", do_mcapply),
                      ("Restore stock mcupdate", do_mcrest),
                      ("Test AVX-512", do_test)):
        ttk.Button(btns, text=label, command=fn).pack(side="left", padx=3)

    legacy = ttk.LabelFrame(root, text="Legacy BIOS path (requires a flash -- only if the mcupdate route is rejected)", padding=6)
    legacy.pack(fill="x", padx=8, pady=2)
    for label, fn in (("Scan BIOS", do_scan), ("Download signed v11", do_download),
                      ("Patch BIOS (in-place)", do_patch)):
        ttk.Button(legacy, text=label, command=fn).pack(side="left", padx=3)

    ttk.Label(root, padding=8, justify="left", wraplength=920,
              text="Primary path is purely in Windows: the patched mcupdate dll loads MSI's signed "
                   "0xFF AVX-512 Trial microcode at early boot (newer-only gate passes; no downgrade, "
                   "no flash). Apply always backs up the stock dll first; restore is one click. "
                   "This tool never flashes and loads no drivers itself."
              ).pack(fill="x")
    root.after(80, pump)
    log("Ready. Start with Doctor + Assess batch, then Prepare mcupdate patch, Apply, reboot, Test.")
    root.mainloop()


def plan_text(batch_code=None):
    batch_line = ""
    if batch_code:
        b = assess_batch(batch_code)
        batch_line = f"   Batch {b['input']}: {b['verdict']} -- {b['detail']}\n"
    return PLAN_7D46.format(batch_line=batch_line)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="avx512_tool",
        description="Restore AVX-512 on Alder Lake under Windows (loader-accepted paths; no flashing).")
    sub = ap.add_subparsers(dest="cmd")

    p = sub.add_parser("doctor", help="diagnose this machine")
    p.add_argument("--batch")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("batch", help="assess a CPU batch code")
    p.add_argument("code")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("mcupdate-scan", help="parse mcupdate_GenuineIntel.dll (.drt index)")
    p.add_argument("--dll", default=MCUPDATE_DEFAULT)
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("mcupdate-prep", help="build patched mcupdate copy (dry-run unless --apply)")
    p.add_argument("--dll", default=MCUPDATE_DEFAULT)
    p.add_argument("--microcode", default=FF_DONOR_DEFAULT)
    p.add_argument("--out", default=os.path.join(TOOL_DIR, "mcupdate_work"))
    p.add_argument("--apply", action="store_true",
                   help="also install via elevated PowerShell (backs up stock dll first)")
    p.add_argument("--pad-mode", choices=["terminator", "zero", "cover"],
                   default="terminator",
                   help="tail-fill variant for boot-loader isolation tests")
    p.add_argument("--allow-unpinned-donor", action="store_true")

    p = sub.add_parser("mcupdate-restore", help="restore stock mcupdate from tool backup (elevated)")
    p.add_argument("--dll", default=MCUPDATE_DEFAULT)

    p = sub.add_parser("scan", help="scan a BIOS image/zip")
    p.add_argument("file")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("download-bios", help="fetch an official MSI MS-7D46 BIOS (hash-pinned)")
    p.add_argument("version")
    p.add_argument("--out", required=True)

    p = sub.add_parser("patch", help="in-place 90672 microcode slot replacement")
    p.add_argument("input")
    p.add_argument("--microcode", default=DONOR_DEFAULT)
    p.add_argument("--out", required=True)
    p.add_argument("--replace-all", action="store_true",
                   help="allow multi-slot images and overwriting the output file")
    p.add_argument("--fsp", action="store_true",
                   help="also patch unambiguous raw FSP MSR 0xAF patterns")
    p.add_argument("--allow-unpinned-donor", action="store_true")

    p = sub.add_parser("plan", help="step-by-step plan for this device")
    p.add_argument("--batch")
    p.add_argument("--out")

    sub.add_parser("gui", help="Tkinter front-end")
    args = ap.parse_args(argv)

    try:
        if args.cmd in (None, "gui"):
            gui()
        elif args.cmd == "doctor":
            info = windows_doctor()
            print(json.dumps(info, indent=2, default=str) if args.json
                  else doctor_text(info, args.batch))
        elif args.cmd == "batch":
            b = assess_batch(args.code)
            print(json.dumps(b, indent=2) if args.json else f"{b['input']}: {b['verdict']} -- {b['detail']}")
        elif args.cmd == "mcupdate-scan":
            data = open(args.dll, "rb").read()
            rep = mcupdate_report(parse_mcupdate(data))
            rep.update({"file": abspath(args.dll),
                        "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)})
            print(json.dumps(rep, indent=2) if args.json else render_mcupdate(rep))
        elif args.cmd == "mcupdate-prep":
            mcupdate_prep(args.dll, args.microcode, args.out, apply=args.apply,
                          allow_unpinned=args.allow_unpinned_donor,
                          pad_mode=args.pad_mode)
        elif args.cmd == "mcupdate-restore":
            mcupdate_restore(args.dll)
        elif args.cmd == "scan":
            rep = scan_file(args.file)
            print(json.dumps(rep, indent=2) if args.json else render_scan(rep))
        elif args.cmd == "download-bios":
            download_bios(args.version, args.out)
        elif args.cmd == "patch":
            patch_image(args.input, args.microcode, args.out,
                        replace_all=args.replace_all, patch_fsp=args.fsp,
                        allow_unpinned=args.allow_unpinned_donor)
        elif args.cmd == "plan":
            text = plan_text(args.batch)
            if args.out:
                open(args.out, "w").write(text)
                print(f"plan written to {args.out}")
            else:
                print(text)
    except PatchError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(f"REFUSED: file not found: {exc}", file=sys.stderr)
        return 2
    return 0


def render_mcupdate(rep):
    lines = [f"file:    {rep['file']}",
             f"size:    {rep['size']}  sha256: {rep['sha256']}",
             f".drt:    {rep['entry_count']} entries, used size {rep['drt_used_size']}"]
    if rep["adl_90672_entries"]:
        for e in rep["adl_90672_entries"]:
            lines.append(f"90672:   entry #{e['index']} rev {e['revision']} "
                         f"len {e['entry_len']} sha256 {e['blob_sha256'][:16]}…")
    else:
        lines.append("90672:   no entry (stock dll -- BIOS microcode runs untouched)")
    lines.append("tail:    " + ", ".join(
        f"#{e['index']} sig {e['sig']} rev {e['revision']}" for e in rep["tail_entries"]))
    return "\n".join(lines)


def render_scan(rep):
    lines = [f"file:    {rep['file']}  (member: {rep['member']})",
             f"size:    {rep['size']}  sha256: {rep['sha256']}"]
    if rep["microcodes_90672"]:
        lines.append("90672 microcodes (raw, checksum-valid):")
        for m in rep["microcodes_90672"]:
            lines.append(f"  @{m['offset']} rev {m['revision']} date {m['date']} "
                         f"flags {m['flags']} total {m['total_size']}B sha256 {m['sha256'][:16]}…")
    else:
        lines.append("90672 microcodes: none found in raw bytes")
    f = rep["fsp_patterns"]
    lines.append(f"FSP MSR 0xAF patterns: SiInitFsp(24 01 8B E5)x{f['siinit_count']}, "
                 f"MOV ECX,0xAF x{f['msr_af_mov_count']}, "
                 f"GenericComponent candidates {f['generic_and_eax_candidates'] or 'none'}")
    lines.append(f"VERDICT: {rep['verdict']}")
    lines.append(f"  {rep['verdict_detail']}")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())

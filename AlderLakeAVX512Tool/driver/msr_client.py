#!/usr/bin/env python3
"""User-mode client for AldAvx512Drv.sys (experimental path only).

Commands:
  survey                      MSR 0x8B (microcode rev) + MSR 0xAF per CPU
  clear-af                    clear MSR 0xAF bits 0..1 on all CPUs (reports old)
  load-ucode FILE             load microcode blob on all CPUs (newer-only policy
                              enforced by the driver unless --allow-downgrade)
  read-msr 0xAF               read one MSR on the calling CPU (affinity not set)

Requires the driver service running (see Sign-And-Install.ps1). This
script itself must run elevated to open the device.
"""

import argparse
import ctypes
import os
import struct
import sys

DEV = r"\\.\AldAvx512"
CTL = lambda fn, rdwr: (0x22 << 16) | (rdwr << 14) | (fn << 2)  # device 0x22, function 0x800+
IOCTL_READ_MSR = CTL(0x800, 1)
IOCTL_WRITE_MSR = CTL(0x801, 2)
IOCTL_READ_MSR_ALL = CTL(0x802, 1)
IOCTL_CLEAR_AF = CTL(0x803, 2)
IOCTL_LOAD_UCODE = CTL(0x804, 2)
IOCTL_PROBE_ZMM = CTL(0x805, 1)
ALLOW_DOWNGRADE_MAGIC = 0x4156BEEF


def open_dev():
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.restype = ctypes.c_void_p
    k32.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_ulong, ctypes.c_ulong,
                                ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong,
                                ctypes.c_void_p]
    k32.DeviceIoControl.restype = ctypes.c_bool
    k32.DeviceIoControl.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p,
                                    ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong,
                                    ctypes.POINTER(ctypes.c_ulong), ctypes.c_void_p]
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    h = k32.CreateFileW(DEV, 0xC0000000, 0, None, 3, 0, None)  # GENERIC_RW, OPEN_EXISTING
    if not h or h == ctypes.c_void_p(-1).value:
        err = ctypes.get_last_error()
        raise OSError(err, f"CreateFile {DEV} failed (driver loaded? elevated? err={err})")
    return k32, h


def ioctl(k32, h, code, inbuf, outsize):
    out = ctypes.create_string_buffer(outsize)
    inb = ctypes.create_string_buffer(inbuf, len(inbuf)) if inbuf else None
    written = ctypes.c_ulong(0)
    ok = k32.DeviceIoControl(ctypes.c_void_p(h), code, inb, len(inbuf) if inbuf else 0,
                             out, outsize, ctypes.byref(written), None)
    if not ok:
        raise OSError(ctypes.get_last_error(), f"DeviceIoControl {code:#x} failed")
    return out.raw[:written.value]


def read_all(k32, h, msr):
    raw = ioctl(k32, h, IOCTL_READ_MSR_ALL, struct.pack("<II", msr, 0), 8 + 64 * 12)
    count, m = struct.unpack_from("<II", raw, 0)
    vals = []
    for i in range(min(count, 64)):
        cpu, val = struct.unpack_from("<IQ", raw, 8 + i * 12)
        vals.append((cpu, val))
    return sorted(vals)


def main():
    ap = argparse.ArgumentParser(description="AldAvx512Drv client (experimental)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("survey")
    sub.add_parser("clear-af")
    p = sub.add_parser("load-ucode")
    p.add_argument("file")
    p.add_argument("--allow-downgrade", action="store_true",
                   help="EXPERIMENTAL: permit loading a LOWER revision than currently loaded")
    p = sub.add_parser("read-msr")
    p.add_argument("msr")
    p = sub.add_parser("probe-zmm", help="definitive datapath probe on one pinned CPU")
    p.add_argument("--cpu", type=int, default=0,
                   help="logical CPU to pin to (must be a P-core; ADL P-cores are typically 0..15)")
    args = ap.parse_args()

    k32, h = open_dev()
    try:
        if args.cmd == "survey":
            for cpu, val in read_all(k32, h, 0x8B):
                print(f"CPU {cpu:2d}: microcode rev (MSR 0x8B>>32) = {val >> 32:#x}")
            print()
            for cpu, val in read_all(k32, h, 0xAF):
                print(f"CPU {cpu:2d}: MSR 0xAF = {val:#x} "
                      f"(bit0 AVX2+512 off={val & 1}, bit1 AVX512 off={(val >> 1) & 1})")
        elif args.cmd == "clear-af":
            raw = ioctl(k32, h, IOCTL_CLEAR_AF, b"", 8 + 64 * 12)
            count, _m = struct.unpack_from("<II", raw, 0)
            for i in range(min(count, 64)):
                cpu, val = struct.unpack_from("<IQ", raw, 8 + i * 12)
                print(f"CPU {cpu:2d}: MSR 0xAF was {val:#x} -> {val & ~3:#x}")
            print("NOTE: execution gating cleared, but if the kernel enumerated "
                  "without AVX512F (microcode >=0x18 at boot), ZMM xstate is not "
                  "enabled -- pinning/affinity alone cannot fix that. The "
                  "mcupdate path (early load) is the sound route.")
        elif args.cmd == "load-ucode":
            blob = open(args.file, "rb").read()
            flags = ALLOW_DOWNGRADE_MAGIC if args.allow_downgrade else 0
            req = struct.pack("<II", flags, len(blob)) + blob
            raw = ioctl(k32, h, IOCTL_LOAD_UCODE, req, 8 + 64 * 20)
            count, status = struct.unpack_from("<II", raw, 0)
            print(f"load status={status} cpus={count}")
            for i in range(min(count, 64)):
                cpu, before, after = struct.unpack_from("<IQQ", raw, 8 + i * 20)
                print(f"CPU {cpu:2d}: rev {before >> 32:#x} -> {after >> 32:#x}")
        elif args.cmd == "probe-zmm":
            # Pin to the requested logical CPU so the driver probes THAT core.
            k32.GetCurrentThread.restype = ctypes.c_void_p
            th = k32.GetCurrentThread()
            mask_prev = k32.SetThreadAffinityMask(ctypes.c_void_p(th), 1 << args.cpu)
            try:
                raw = ioctl(k32, h, IOCTL_PROBE_ZMM, b"", 24)
            finally:
                if mask_prev:
                    k32.SetThreadAffinityMask(ctypes.c_void_p(th), mask_prev)
            ok, cpu, xcr0, af = struct.unpack_from("<IIQQ", raw, 0)
            print(f"probe on CPU {cpu}: ok={ok} XCR0_before={xcr0:#x} MSR0xAF_before={af:#x}")
            if ok == 1:
                print("VERDICT: 512-bit datapath EXECUTES on this core despite masking "
                      "-> fuse is mask-only; a runtime force mode is physically possible "
                      "(see README limits).")
            elif ok == 2:
                print("VERDICT: instruction executed but result wrong -- datapath broken/disabled.")
            else:
                print("VERDICT: illegal instruction -> datapath fused off (or E-core!). "
                      "No software workaround exists on this core; retest pinned to a "
                      "confirmed P-core before concluding.")
        elif args.cmd == "read-msr":
            msr = int(args.msr, 0)
            raw = ioctl(k32, h, IOCTL_READ_MSR, struct.pack("<II", msr, 0), 8)
            print(f"MSR {msr:#x} = {struct.unpack_from('<Q', raw, 0)[0]:#x}")
    finally:
        k32.CloseHandle(ctypes.c_void_p(h))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""User-mode client for patched AldAvx512Drv.sys (experimental research tool).

Commands:
  survey                      MSR 0x8B (microcode rev) + MSR 0xAF per CPU
  clear-af                    clear MSR 0xAF bits 0..1 on all CPUs (reports old)
  load-ucode FILE             load microcode blob on all CPUs (newer-only unless --allow-downgrade)
  read-msr MSR                read one MSR on the calling CPU (reports #GP cleanly)
  probe-zmm [--cpu N | --all] staged XSETBV / kmovw / zmm0..1 / zmm16..17 probe
"""

import argparse
import ctypes
import struct
import sys

DEV = r"\\.\AldAvx512"
CTL = lambda fn, rdwr: (0x22 << 16) | (rdwr << 14) | (fn << 2)
IOCTL_READ_MSR = CTL(0x800, 1)
IOCTL_WRITE_MSR = CTL(0x801, 2)
IOCTL_READ_MSR_ALL = CTL(0x802, 1)
IOCTL_CLEAR_AF = CTL(0x803, 2)
IOCTL_LOAD_UCODE = CTL(0x804, 2)
IOCTL_PROBE_ZMM = CTL(0x805, 1)
ALLOW_DOWNGRADE_MAGIC = 0x4156BEEF

MAX_CPUS = 64
MSR_ALL_SIZE = 8 + MAX_CPUS * 16      # 1032 B
LOAD_RES_SIZE = 8 + MAX_CPUS * 24     # 1544 B
PROBE_RES_FMT = "<IIIIIIIIIIQQIIIIIIIIQII"
PROBE_RES_SIZE = struct.calcsize(PROBE_RES_FMT)  # 104 B

EXC_NAMES = {
    0: "OK",
    0xC000001D: "STATUS_ILLEGAL_INSTRUCTION (#UD)",
    0xC0000096: "STATUS_PRIVILEGED_INSTRUCTION (#GP)",
    0xC00000BB: "STATUS_NOT_SUPPORTED",
}
STAGE_NAMES = {
    0: "none",
    1: "read_pre",
    2: "wrmsr_af",
    3: "xsetbv_0xE0",
    4: "probe_kmov",
    5: "probe_zmm_lo",
    6: "probe_zmm_hi",
    7: "restore",
    8: "probe_zmm_hi_vl",
}


def fmt_exc(code):
    return EXC_NAMES.get(code, f"{code:#010x}")


def open_dev():
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.restype = ctypes.c_void_p
    k32.CreateFileW.argtypes = [
        ctypes.c_wchar_p, ctypes.c_ulong, ctypes.c_ulong,
        ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p,
    ]
    k32.DeviceIoControl.restype = ctypes.c_bool
    k32.DeviceIoControl.argtypes = [
        ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong,
        ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong), ctypes.c_void_p,
    ]
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    h = k32.CreateFileW(DEV, 0xC0000000, 0, None, 3, 0, None)
    if not h or h == ctypes.c_void_p(-1).value:
        err = ctypes.get_last_error()
        raise OSError(err, f"CreateFile {DEV} failed (driver loaded? elevated? err={err})")
    return k32, h


def ioctl(k32, h, code, inbuf, outsize):
    out = ctypes.create_string_buffer(outsize)
    inb = ctypes.create_string_buffer(inbuf, len(inbuf)) if inbuf else None
    written = ctypes.c_ulong(0)
    ok = k32.DeviceIoControl(
        ctypes.c_void_p(h), code, inb, len(inbuf) if inbuf else 0,
        out, outsize, ctypes.byref(written), None,
    )
    if not ok:
        raise OSError(ctypes.get_last_error(), f"DeviceIoControl {code:#x} failed")
    return out.raw[:written.value]


def read_all(k32, h, msr):
    raw = ioctl(k32, h, IOCTL_READ_MSR_ALL, struct.pack("<II", msr, 0), MSR_ALL_SIZE)
    count, _m = struct.unpack_from("<II", raw, 0)
    vals = []
    for i in range(min(count, MAX_CPUS)):
        cpu, exc, val = struct.unpack_from("<IIQ", raw, 8 + i * 16)
        vals.append((cpu, exc, val))
    return sorted(vals)


def probe_one(k32, h, cpu):
    raw = ioctl(k32, h, IOCTL_PROBE_ZMM, struct.pack("<II", cpu, 0), PROBE_RES_SIZE)
    vals = struct.unpack(PROBE_RES_FMT, raw)
    keys = (
        "cpu", "passed", "first_fail_stage", "exc",
        "cpuid7_ebx_before", "cpuid7_ebx_after",
        "cpuidD_eax_before", "cpuidD_eax_after",
        "cpuid1_ecx", "xsetbv_indiv",
        "xcr0_before", "af_before",
        "xsetbv_exc", "kmov_exc", "zmm_lo_exc", "zmm_hi_exc",
        "wrmsr_af_exc", "kmov_res", "match_lo", "match_hi", "restore_exc",
        "zmm_hi_vl_exc", "match_hi_vl",
    )
    return dict(zip(keys, vals))


def print_probe(r):
    f_before = (r["cpuid7_ebx_before"] >> 16) & 1
    f_after = (r["cpuid7_ebx_after"] >> 16) & 1
    d_before = (r["cpuidD_eax_before"] >> 5) & 7
    d_after = (r["cpuidD_eax_after"] >> 5) & 7
    osxsave = (r["cpuid1_ecx"] >> 27) & 1
    print(f"CPU {r['cpu']:2d}: passed={r['passed']:#05x}  "
          f"first_fail={STAGE_NAMES.get(r['first_fail_stage'], r['first_fail_stage'])} "
          f"({fmt_exc(r['exc'])})")
    print(f"  OSXSAVE={osxsave}  XCR0_before={r['xcr0_before']:#x}  MSR_0xAF_before={r['af_before']:#x}  "
          f"wrmsr_af={fmt_exc(r['wrmsr_af_exc'])}")
    print(f"  CPUID.7.0:EBX.AVX512F  before={f_before} after={f_after}  "
          f"(raw {r['cpuid7_ebx_before']:#010x} -> {r['cpuid7_ebx_after']:#010x})")
    print(f"  CPUID.0Dh.0:EAX[7:5]   before={d_before:#x} after={d_after:#x}  "
          f"(raw {r['cpuidD_eax_before']:#010x} -> {r['cpuidD_eax_after']:#010x})")
    print(f"  XSETBV indiv={r['xsetbv_indiv']:#x}  xsetbv(0xE0)={fmt_exc(r['xsetbv_exc'])}")
    print(f"  kmovw={fmt_exc(r['kmov_exc'])} (res={r['kmov_res']:#06x})  "
          f"zmm_lo={fmt_exc(r['zmm_lo_exc'])} match={r['match_lo']}  "
          f"zmm_hi={fmt_exc(r['zmm_hi_exc'])} match={r['match_hi']}")
    print(f"  zmm_hi_vl={fmt_exc(r['zmm_hi_vl_exc'])} match={r['match_hi_vl']}")
    rx = r["restore_exc"] & 0xFFFFFFFF
    ra = (r["restore_exc"] >> 32) & 0xFFFFFFFF
    if rx or ra:
        print(f"  WARNING restore faults: xsetbv={fmt_exc(rx)} wrmsr_af={fmt_exc(ra)}")

    # Verdict synthesis from PassedMask / FirstFailStage / ExceptionCode.
    passed = r["passed"]
    stage = r["first_fail_stage"]
    exc = r["exc"]
    if (passed & (1 << 4)) and (passed & (1 << 5)) and (passed & (1 << 6)):
        print("VERDICT: 512-bit datapath executes despite CPUID masking")
    elif stage == 3:
        print(f"VERDICT: XCR0 enablement blocked at XSETBV ({fmt_exc(exc)}) - datapath not judged by this probe")
    elif stage in (5, 6) and exc == 0xC000001D:
        if r.get("match_hi_vl"):
            print("VERDICT: 512-bit EVEX gated/fused but 256-bit AVX512VL (ymm16/17) executes - fuse kills 512-bit datapath only")
        else:
            print("VERDICT: EVEX illegal instruction (#UD) - ZMM datapath gated/fused")
    elif stage == 4 and exc == 0xC000001D:
        extra = " | note: AVX512VL upper-bank probe executed+matched" if r.get("match_hi_vl") else ""
        print(f"VERDICT: opmask illegal instruction (#UD) - opmask path gated{extra}")
    elif stage == 8 and exc == 0xC000001D:
        print("VERDICT: AVX512VL illegal instruction (#UD) on upper bank - EVEX decode gated beyond 512-bit width")
    elif stage == 1:
        print(f"VERDICT: pre-stage fault reading MSR 0xAF/XCR0 ({fmt_exc(exc)})")
    elif stage == 2:
        print(f"VERDICT: MSR 0xAF write fault ({fmt_exc(exc)})")
    else:
        print("VERDICT: see stage table above (match bits separate executed-vs-correct)")


def main():
    ap = argparse.ArgumentParser(description="AldAvx512Drv client (experimental)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("survey")
    sub.add_parser("clear-af")
    p = sub.add_parser("load-ucode")
    p.add_argument("file")
    p.add_argument("--allow-downgrade", action="store_true")
    p = sub.add_parser("read-msr")
    p.add_argument("msr")
    p = sub.add_parser("probe-zmm")
    p.add_argument("--cpu", type=int, default=0)
    p.add_argument("--all", action="store_true", help="probe all logical CPUs reported by survey")
    args = ap.parse_args()

    k32, h = open_dev()
    try:
        if args.cmd == "survey":
            for cpu, exc, val in read_all(k32, h, 0x8B):
                if exc:
                    print(f"CPU {cpu:2d}: MSR 0x8B fault: {fmt_exc(exc)}")
                else:
                    print(f"CPU {cpu:2d}: microcode rev (MSR 0x8B>>32) = {val >> 32:#x}")
            print()
            for cpu, exc, val in read_all(k32, h, 0xAF):
                if exc:
                    print(f"CPU {cpu:2d}: MSR 0xAF fault: {fmt_exc(exc)}")
                else:
                    print(f"CPU {cpu:2d}: MSR 0xAF = {val:#x} "
                          f"(bit0 AVX2+512 off={val & 1}, bit1 AVX512 off={(val >> 1) & 1})")

        elif args.cmd == "clear-af":
            raw = ioctl(k32, h, IOCTL_CLEAR_AF, b"", MSR_ALL_SIZE)
            count, _m = struct.unpack_from("<II", raw, 0)
            for i in range(min(count, MAX_CPUS)):
                cpu, exc, val = struct.unpack_from("<IIQ", raw, 8 + i * 16)
                if exc:
                    print(f"CPU {cpu:2d}: clear MSR 0xAF fault: {fmt_exc(exc)} (old={val:#x})")
                else:
                    print(f"CPU {cpu:2d}: MSR 0xAF was {val:#x} -> {val & ~3:#x}")

        elif args.cmd == "load-ucode":
            with open(args.file, "rb") as fh:
                blob = fh.read()
            flags = ALLOW_DOWNGRADE_MAGIC if args.allow_downgrade else 0
            req = struct.pack("<II", flags, len(blob)) + blob
            raw = ioctl(k32, h, IOCTL_LOAD_UCODE, req, LOAD_RES_SIZE)
            count, status = struct.unpack_from("<II", raw, 0)
            print(f"load status={status} cpus={count}")
            for i in range(min(count, MAX_CPUS)):
                cpu, exc, before, after = struct.unpack_from("<IIQQ", raw, 8 + i * 24)
                print(f"CPU {cpu:2d}: rev {before:#x} -> {after:#x}  [{fmt_exc(exc)}]")

        elif args.cmd == "read-msr":
            msr = int(args.msr, 0)
            raw = ioctl(k32, h, IOCTL_READ_MSR, struct.pack("<II", msr, 0), 16)
            val, exc, _r = struct.unpack_from("<QII", raw, 0)
            if exc:
                print(f"MSR {msr:#x} fault: {fmt_exc(exc)}")
            else:
                print(f"MSR {msr:#x} = {val:#x}")

        elif args.cmd == "probe-zmm":
            if args.all:
                cpus = [cpu for cpu, _e, _v in read_all(k32, h, 0x8B)]
            else:
                cpus = [args.cpu]
            for cpu in cpus:
                print_probe(probe_one(k32, h, cpu))
                if len(cpus) > 1:
                    print()
    finally:
        k32.CloseHandle(ctypes.c_void_p(h))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
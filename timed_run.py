#!/usr/bin/env python3
"""Run a command with a hard timeout and optional I/O budget; kill the
whole process tree on expiry.

Usage: python timed_run.py <timeout_s> [--max-io-gb N] [--max-write-gb N] -- <cmd...>
Exit codes: 124 timeout, 125 I/O budget exceeded.

The I/O watchdog polls per-process transfer counters (Windows
GetProcessIoCounters) across the whole process tree every second and
kills the tree when total read+write (or write-only) bytes exceed the
cap -- runaway jobs can never wear out the drive. Defaults come from
$env:KALEIDOSCOPE_MAX_IO_GB / $env:KALEIDOSCOPE_MAX_WRITE_GB (0/absent =
unlimited). Reference budgets: tier3 emit ~180 GB total IO; sidecar
repack ~100 GB. Use for all long jobs (emit, restore, repack, benches);
pool workers additionally self-exit via the heartbeat watchdog in
streaming_kaleidoscope._hb_pool when the main process dies.
"""
import ctypes
import os
import signal
import subprocess
import sys
import time


def kill_tree(pid):
    if sys.platform.startswith("win"):
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                       capture_output=True)
    else:
        try:
            os.killpg(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


class IOCounters(ctypes.Structure):
    _fields_ = [
        ("ReadOperations", ctypes.c_ulonglong),
        ("WriteOperations", ctypes.c_ulonglong),
        ("OtherOperations", ctypes.c_ulonglong),
        ("ReadTransferCount", ctypes.c_ulonglong),
        ("WriteTransferCount", ctypes.c_ulonglong),
        ("OtherTransferCount", ctypes.c_ulonglong),
    ]


def tree_pids(root_pid):
    """All descendant pids of root (Toolhelp snapshot)."""
    if not sys.platform.startswith("win"):
        return [root_pid]
    k32 = ctypes.windll.kernel32
    snap = k32.CreateToolhelp32Snapshot(0x2, 0)  # TH32CS_SNAPPROCESS
    if not snap or snap == ctypes.c_void_p(-1).value:
        return [root_pid]

    class PROCESSENTRY32(ctypes.Structure):
        _fields_ = [
            ("dwSize", ctypes.c_ulong),
            ("cntUsage", ctypes.c_ulong),
            ("th32ProcessID", ctypes.c_ulong),
            ("th32DefaultHeapID", ctypes.c_void_p),
            ("th32ModuleID", ctypes.c_ulong),
            ("cntThreads", ctypes.c_ulong),
            ("th32ParentProcessID", ctypes.c_ulong),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", ctypes.c_ulong),
            ("szExeFile", ctypes.c_char * 260),
        ]

    parent = {}
    pe = PROCESSENTRY32()
    pe.dwSize = ctypes.sizeof(pe)
    ok = k32.Process32First(snap, ctypes.byref(pe))
    while ok:
        parent[pe.th32ProcessID] = pe.th32ParentProcessID
        ok = k32.Process32Next(snap, ctypes.byref(pe))
    k32.CloseHandle(snap)
    result = [root_pid]
    frontier = [root_pid]
    while frontier:
        nxt = []
        for pid, ppid in parent.items():
            if ppid in frontier and pid not in result:
                result.append(pid)
                nxt.append(pid)
        frontier = nxt
    return result


def io_totals(root_pid):
    """(read_bytes, write_bytes) summed over the process tree, or None."""
    if not sys.platform.startswith("win"):
        return None
    k32 = ctypes.windll.kernel32
    get_io = k32.GetProcessIoCounters
    get_io.argtypes = [ctypes.c_void_p, ctypes.POINTER(IOCounters)]
    get_io.restype = ctypes.c_int
    total_r = total_w = 0
    for pid in tree_pids(root_pid):
        h = k32.OpenProcess(0x1000 | 0x0400, False, pid)  # LIMITED + QUERY
        if not h:
            continue
        c = IOCounters()
        if get_io(h, ctypes.byref(c)):
            total_r += c.ReadTransferCount
            total_w += c.WriteTransferCount
        k32.CloseHandle(h)
    return total_r, total_w


def main():
    argv = sys.argv[1:]
    max_io_gb = float(os.environ.get("KALEIDOSCOPE_MAX_IO_GB") or 0)
    max_write_gb = float(os.environ.get("KALEIDOSCOPE_MAX_WRITE_GB") or 0)
    args = []
    i = 0
    while i < len(argv) and argv[i] != "--":
        if argv[i] == "--max-io-gb":
            max_io_gb = float(argv[i + 1]); i += 2
        elif argv[i] == "--max-write-gb":
            max_write_gb = float(argv[i + 1]); i += 2
        else:
            args.append(argv[i]); i += 1
    if i >= len(argv) or len(args) != 1:
        print(__doc__)
        return 2
    timeout = float(args[0])
    cmd = argv[i + 1:]
    if not cmd:
        print(__doc__)
        return 2
    kwargs = {}
    if not sys.platform.startswith("win"):
        kwargs["start_new_session"] = True
    p = subprocess.Popen(cmd, **kwargs)
    t0 = time.time()
    while True:
        rc = p.poll()
        if rc is not None:
            if max_io_gb > 0 or max_write_gb > 0:
                t = io_totals(p.pid)
                if t:
                    print(f"[timed_run] done rc={rc} io_read={t[0]/1e9:.2f}GB "
                          f"io_write={t[1]/1e9:.2f}GB", flush=True)
            return rc
        if time.time() - t0 > timeout:
            print(f"[timed_run] TIMEOUT after {timeout:g}s -- killing pid {p.pid} tree",
                  flush=True)
            kill_tree(p.pid)
            return 124
        if max_io_gb > 0 or max_write_gb > 0:
            t = io_totals(p.pid)
            if t:
                total, written = t[0] + t[1], t[1]
                if max_io_gb > 0 and total > max_io_gb * 1e9:
                    print(f"[timed_run] I/O BUDGET EXCEEDED: {total/1e9:.2f}GB "
                          f"(read {t[0]/1e9:.2f} + write {written/1e9:.2f}) "
                          f"> cap {max_io_gb:g}GB -- killing pid {p.pid} tree",
                          flush=True)
                    kill_tree(p.pid)
                    return 125
                if max_write_gb > 0 and written > max_write_gb * 1e9:
                    print(f"[timed_run] WRITE BUDGET EXCEEDED: {written/1e9:.2f}GB "
                          f"> cap {max_write_gb:g}GB -- killing pid {p.pid} tree",
                          flush=True)
                    kill_tree(p.pid)
                    return 125
        time.sleep(0.5)


if __name__ == "__main__":
    sys.exit(main())

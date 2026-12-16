#!/usr/bin/env python3
"""Run a command with a hard timeout and optional I/O budget; kill the
whole process tree on expiry.

Usage: python tools/timed_run.py <timeout_s> [--max-io-gb N] [--max-write-gb N] -- <cmd...>
Exit codes: 124 timeout, 125 I/O budget exceeded, otherwise the child's exit code.

The I/O watchdog polls per-process transfer counters (Windows
GetProcessIoCounters) across the whole process tree every half second and
kills the tree when total read+write (or write-only) bytes exceed the
cap -- runaway jobs can never wear out the drive. Defaults come from
$env:KALEIDOSCOPE_MAX_IO_GB / $env:KALEIDOSCOPE_MAX_WRITE_GB (0/absent =
unlimited). The watchdog's own messages go to stderr so stdout stays a
clean payload for tools that stream text or JSON.

Examples (build/verify/generate are long or I/O-heavy jobs; bound them):
  python tools/timed_run.py 7200 --max-io-gb 250 -- target/release/klsb_tool build --q4 Qwen4-Q4_0.gguf --bf16 Qwen4-BF16.gguf --out Qwen4.v2.klsb
  python tools/timed_run.py 7200 --max-io-gb 250 -- target/release/klsb_tool verify --q4 Qwen4-Q4_0.gguf --bf16 Qwen4-BF16.gguf --klsb Qwen4.v2.klsb
  python tools/timed_run.py 1800 --max-io-gb 120 -- target/release/rustingstrata generate --model Qwen4-Q4_0.gguf --klsb Qwen4.v2.klsb --prompt "The capital of France is" -n 64 --temp 0
  python tools/timed_run.py 60 -- python -c "import time; time.sleep(5)"

On Windows the tree is killed with `taskkill /T /F` after a Toolhelp
snapshot is used for counting; on POSIX the child is started in its own
session and killed with SIGKILL to the process group. I/O counters are
Windows-only (as in the Kaleidoscope quant parent); POSIX still enforces
the timeout. Use for all long jobs; prefer this wrapper over a bare
subprocess timeout so descendants cannot outlive the parent.
"""
import ctypes
import os
import signal
import subprocess
import sys
import time


NATIVE_WIN = sys.platform.startswith("win") or os.name == "nt"
CYGWIN = sys.platform.startswith("cygwin")
HAS_WIN_API = NATIVE_WIN or CYGWIN


def _win_pid(pid):
    """Translate a Cygwin pid to its Windows pid; native Windows pids pass through."""
    if not CYGWIN:
        return pid
    try:
        with open(f"/proc/{pid}/winpid", "r") as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def kill_tree(pid):
    if NATIVE_WIN:
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                       capture_output=True)
    elif CYGWIN:
        wpid = _win_pid(pid)
        if wpid is not None:
            subprocess.run(["taskkill", "/PID", str(wpid), "/T", "/F"],
                           capture_output=True)
        try:
            os.killpg(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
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


def _kernel32():
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    except AttributeError:
        # Cygwin's Python exposes kernel32 through plain CDLL.
        k32 = ctypes.CDLL("kernel32.dll", use_errno=True)
    k32.CreateToolhelp32Snapshot.argtypes = [ctypes.c_ulong, ctypes.c_ulong]
    k32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    k32.Process32First.argtypes = [ctypes.c_void_p, ctypes.POINTER(PROCESSENTRY32)]
    k32.Process32First.restype = ctypes.c_int
    k32.Process32Next.argtypes = [ctypes.c_void_p, ctypes.POINTER(PROCESSENTRY32)]
    k32.Process32Next.restype = ctypes.c_int
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    k32.CloseHandle.restype = ctypes.c_int
    k32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    k32.OpenProcess.restype = ctypes.c_void_p
    k32.GetProcessIoCounters.argtypes = [ctypes.c_void_p, ctypes.POINTER(IOCounters)]
    k32.GetProcessIoCounters.restype = ctypes.c_int
    return k32


def tree_pids(root_pid):
    """All descendant pids of root (Toolhelp snapshot; Cygwin pids translated)."""
    if not HAS_WIN_API:
        return [root_pid]
    win_root = _win_pid(root_pid)
    if win_root is None:
        return [root_pid]
    root_pid = win_root
    k32 = _kernel32()
    snap = k32.CreateToolhelp32Snapshot(0x2, 0)  # TH32CS_SNAPPROCESS
    if not snap or snap == ctypes.c_void_p(-1).value:
        return [root_pid]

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
    if not HAS_WIN_API:
        return None
    k32 = _kernel32()
    total_r = total_w = 0
    for pid in tree_pids(root_pid):
        h = k32.OpenProcess(0x1000 | 0x0400, False, pid)  # LIMITED + QUERY
        if not h:
            continue
        c = IOCounters()
        if k32.GetProcessIoCounters(h, ctypes.byref(c)):
            total_r += c.ReadTransferCount
            total_w += c.WriteTransferCount
        k32.CloseHandle(h)
    return total_r, total_w


def _print_help():
    print(__doc__)


def main():
    argv = sys.argv[1:]
    if not argv or argv[0] in ("-h", "--help"):
        _print_help()
        return 0 if argv else 2

    max_io_gb = float(os.environ.get("KALEIDOSCOPE_MAX_IO_GB") or 0)
    max_write_gb = float(os.environ.get("KALEIDOSCOPE_MAX_WRITE_GB") or 0)
    args = []
    i = 0
    while i < len(argv) and argv[i] != "--":
        if argv[i] in ("-h", "--help"):
            _print_help()
            return 0
        if argv[i] == "--max-io-gb":
            if i + 1 >= len(argv):
                print("timed_run: --max-io-gb needs a value", file=sys.stderr)
                return 2
            max_io_gb = float(argv[i + 1])
            i += 2
        elif argv[i] == "--max-write-gb":
            if i + 1 >= len(argv):
                print("timed_run: --max-write-gb needs a value", file=sys.stderr)
                return 2
            max_write_gb = float(argv[i + 1])
            i += 2
        else:
            args.append(argv[i])
            i += 1
    if i >= len(argv) or len(args) != 1:
        _print_help()
        return 2
    timeout = float(args[0])
    cmd = argv[i + 1:]
    if not cmd:
        _print_help()
        return 2

    kwargs = {}
    if not NATIVE_WIN:
        kwargs["start_new_session"] = True
    try:
        p = subprocess.Popen(cmd, **kwargs)
    except OSError as e:
        print(f"timed_run: cannot start {cmd[0]!r}: {e}", file=sys.stderr)
        return 127

    def reap():
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                p.kill()
            except OSError:
                pass

    t0 = time.time()
    while True:
        rc = p.poll()
        if rc is not None:
            if max_io_gb > 0 or max_write_gb > 0:
                t = io_totals(p.pid)
                if t:
                    print(f"[timed_run] done rc={rc} io_read={t[0]/1e9:.2f}GB "
                          f"io_write={t[1]/1e9:.2f}GB", file=sys.stderr, flush=True)
            return rc
        if time.time() - t0 > timeout:
            print(f"[timed_run] TIMEOUT after {timeout:g}s -- killing pid {p.pid} tree",
                  file=sys.stderr, flush=True)
            kill_tree(p.pid)
            reap()
            return 124
        if max_io_gb > 0 or max_write_gb > 0:
            t = io_totals(p.pid)
            if t:
                total, written = t[0] + t[1], t[1]
                if max_io_gb > 0 and total > max_io_gb * 1e9:
                    print(f"[timed_run] I/O BUDGET EXCEEDED: {total/1e9:.2f}GB "
                          f"(read {t[0]/1e9:.2f} + write {written/1e9:.2f}) "
                          f"> cap {max_io_gb:g}GB -- killing pid {p.pid} tree",
                          file=sys.stderr, flush=True)
                    kill_tree(p.pid)
                    reap()
                    return 125
                if max_write_gb > 0 and written > max_write_gb * 1e9:
                    print(f"[timed_run] WRITE BUDGET EXCEEDED: {written/1e9:.2f}GB "
                          f"> cap {max_write_gb:g}GB -- killing pid {p.pid} tree",
                          file=sys.stderr, flush=True)
                    kill_tree(p.pid)
                    reap()
                    return 125
        time.sleep(0.5)


if __name__ == "__main__":
    sys.exit(main())

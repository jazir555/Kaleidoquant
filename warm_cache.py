#!/usr/bin/env python3
"""Post-reboot page-cache warmer for large GGUF files.

Streams the file(s) sequentially once so their pages are resident (as
far as RAM allows) before inference, turning cold demand page-faults
during prompt processing into pre-touch hits. Run after reboot or
whenever the cache is cold:

    python warm_cache.py Qwen4-35B-A3B-Q12H.gguf

Note: with a 97 GB file on a 32 GB machine only part stays resident;
the in-runtime PrefetchVirtualMemory path (patched llama.cpp) covers
the rest just-in-time. This script removes the worst of the cold
fault storm for the hot working set and warms OS readahead state.
"""

import argparse
import os
import sys
import time


def warm(path, chunk_mb=8, progress_every=10 << 30):
    size = os.path.getsize(path)
    t0 = time.time()
    done = 0
    next_mark = progress_every
    with open(path, "rb", buffering=0) as f:
        while True:
            data = f.read(chunk_mb << 20)
            if not data:
                break
            done += len(data)
            if done >= next_mark:
                elapsed = time.time() - t0
                print(f"[warm] {done / 1e9:.1f}/{size / 1e9:.1f} GB "
                      f"({done / elapsed / 1e9:.2f} GB/s) elapsed={elapsed:.0f}s", flush=True)
                next_mark += progress_every
    elapsed = time.time() - t0
    print(f"[PASS] warmed {path}: {size:,} bytes in {elapsed:.1f}s "
          f"({size / elapsed / 1e9:.2f} GB/s)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--chunk-mb", type=int, default=8)
    args = ap.parse_args(argv)
    for p in args.files:
        warm(p, chunk_mb=args.chunk_mb)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

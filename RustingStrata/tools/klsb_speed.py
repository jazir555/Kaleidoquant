#!/usr/bin/env python3
"""Compare greedy RustingStrata GPU generation on a reference quant and Q4 + KLSB.

Each timed invocation starts from a private copy of the same routing profiles.
Without --profiles the first pair starts from empty profiles. The second pair
uses the profiles learned by the first. Never writes the user's routing profiles.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

TIMED_RUN = Path(__file__).with_name("timed_run.py")


def run(args, binary, name, model, cache):
    env = os.environ.copy()
    env.pop("KALEIDOSCOPE_KLSB", None)
    env.pop("STRATA_KPROF", None)
    env.pop("STRATA_KLSB_PROF", None)
    base = env.get("XDG_CACHE_HOME") or env.get("LOCALAPPDATA") or Path.home() / ".cache"
    env.setdefault("STRATA_CUBIN_CACHE_DIR", str(Path(base) / "rusting_strata"))
    env["XDG_CACHE_HOME"] = str(cache)
    cmd = [sys.executable, str(TIMED_RUN), str(args.timeout), "--max-io-gb", "400", "--",
           binary, "generate", "--gpu", "--backend", "cuda", "--model", model,
           "--prompt", args.prompt, "--temp", "0", "-n", str(args.n), "--chunk", str(args.chunk)]
    if name != "reference":
        cmd.extend(["--klsb", args.klsb])
    start = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True)
    elapsed = time.perf_counter() - start
    log = proc.stderr.decode(errors="replace")
    print(log, file=sys.stderr, flush=True)
    proc.check_returncode()
    timing = re.search(r"prompt (\d+) tok ([\d.]+) tok/s \| gen (\d+) tok ([\d.]+) tok/s", log)
    if not timing:
        raise RuntimeError(f"{name} did not report prompt and generation timing")
    pp, pp_rate, gen, gen_rate = timing.groups()
    return dict(prompt_tokens=int(pp), prompt_tps=float(pp_rate), gen_tokens=int(gen),
                gen_tps=float(gen_rate), wall_seconds=round(elapsed, 3),
                stdout_sha256=hashlib.sha256(proc.stdout).hexdigest())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--q4", required=True)
    ap.add_argument("--klsb", required=True)
    ap.add_argument("--reference", required=True, help="First shard of the reference GGUF")
    ap.add_argument("--bin", default="target/release/rustingstrata")
    ap.add_argument("--before-bin", help="Also measure a pre-change binary on the same sidecar")
    ap.add_argument("--profiles", type=Path, help="Seed from this directory of profile-*.f32 files")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("-n", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--timeout", type=int, default=600)
    args = ap.parse_args()
    variants = [("reference", args.reference, args.bin)]
    if args.before_bin:
        variants.append(("before", args.q4, args.before_bin))
    variants.append(("lossless", args.q4, args.bin))
    with tempfile.TemporaryDirectory(prefix="klsb-speed-") as tmp:
        root = Path(tmp)
        if args.profiles and not any(args.profiles.glob("profile-*.f32")):
            ap.error("--profiles contains no routing profiles")
        for phase in (["seeded"] if args.profiles else ["empty", "learned"]):
            results = {}
            for name, model, binary in variants:
                cache = root / phase / name
                dest = cache / "rusting_strata"
                dest.mkdir(parents=True)
                if phase != "empty":
                    seed = args.profiles or root / "empty" / ("reference" if name == "reference" else "lossless") / "rusting_strata"
                    for profile in seed.glob("profile-*.f32"):
                        shutil.copyfile(profile, dest / profile.name)
                results[name] = run(args, binary, name, model, cache)
            rate = results["lossless"]["gen_tps"]
            results["lossless_over_reference"] = round(rate / results["reference"]["gen_tps"], 4)
            if args.before_bin:
                results["lossless_speedup"] = round(rate / results["before"]["gen_tps"], 4)
                results["same_lossless_output"] = results["before"]["stdout_sha256"] == results["lossless"]["stdout_sha256"]
            print(json.dumps({phase: results}), flush=True)


if __name__ == "__main__":
    main()

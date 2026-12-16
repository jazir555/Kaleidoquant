#!/usr/bin/env python3
"""KLSB parity/hash checker for `rustingstrata generate` output.

Runs the KLSB-backed greedy generation and compares the continuation text
against a reference BF16 run (`--ref-model` or `--ref-cmd`) or a recorded
SHA-256 (`--expect-sha256`).

Command built for the KLSB run:
  <bin> generate --model <q4.gguf> --klsb <sidecar.klsb>
         --prompt <text> -n <N> --temp 0 [--extra ...]
`rustingstrata generate` has no --greedy flag; `--temp 0` is greedy.

Payload choice (documented and reported in the JSON summary):
  * stdout bytes of the generate command are the payload (progress and
    timing lines go to stderr); the prompt is not echoed by the current CLI,
    but if stdout starts with the exact UTF-8 prompt bytes it is stripped
    unless --keep-prompt-echo is given.
  * each --stop-marker truncates the payload at its first occurrence.
  * continuation_sha256 is SHA-256 over the remaining raw bytes (no newline
    or whitespace normalization, no text re-encoding).
  * generate does not print token ids today. If a future command prints a
    JSON object/line with a "token_ids" or "tokens" integer array, or
    `token_ids=[...]`, token_ids_sha256 is SHA-256 of the decimal ids joined
    by commas; otherwise it is null.

Examples:
  python tools/klsb_parity.py --q4 Qwen4-35B-A3B-Q4_0.gguf
      --klsb Qwen4-35B-A3B-engram.v2.klsb
      --ref-model Qwen4-35B-A3B.bf16.gguf --n 64 --timeout 1800
  python tools/klsb_parity.py --q4 Q4.gguf --klsb sidecar.v2.klsb
      --expect-sha256 7ee39a5190278751d34798a89e8d6e21ca7cb97db697da5af76682d0ae030ef3
  python tools/klsb_parity.py --q4 Q4.gguf --klsb sidecar.v2.klsb
      --extra "--gpu --threads 12" --json target/klsb-parity.json
  # A custom reference command is split with shell-like quoting:
  python tools/klsb_parity.py ... --ref-cmd "llama-cli -m model.bf16.gguf ..."

Exit status: 0 match, 1 mismatch/command failure, 2 usage error.
Stdlib-only Python 3. Timeout/kill uses tools/timed_run.py when present,
else a subprocess timeout with a process-tree kill fallback.
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import shlex
import signal
import subprocess
import sys
import time

DEFAULT_PROMPT = "The capital of France is"
DEFAULT_N = 64
TOOL_DIR = pathlib.Path(__file__).resolve().parent
TIMED_RUN = TOOL_DIR / "timed_run.py"
HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
TOKEN_LINE_RE = re.compile(r"\btoken_ids\s*[:=]\s*\[([0-9,\s]*)\]")


def split_args(s):
    """Split a flag string without eating Windows backslashes."""
    if not s or not s.strip():
        return []
    if os.name == "nt":
        toks = shlex.split(s, posix=False)
        out = []
        for t in toks:
            if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'":
                t = t[1:-1]
            out.append(t)
        return out
    return shlex.split(s)


def kill_tree(pid):
    if sys.platform.startswith("win"):
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                       capture_output=True)
    else:
        try:
            os.killpg(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def run_command(cmd, timeout, max_io_gb, max_write_gb):
    """Run cmd; return dict(rc, stdout, stderr, elapsed, timed_out, io_exceeded)."""
    use_watchdog = TIMED_RUN.exists() and (
        timeout > 0 or max_io_gb is not None or max_write_gb is not None
    )
    argv = list(cmd)
    if use_watchdog:
        watchdog_timeout = timeout if timeout > 0 else 31536000.0
        prefix = [sys.executable, str(TIMED_RUN), f"{watchdog_timeout:g}"]
        if max_io_gb is not None:
            prefix += ["--max-io-gb", f"{max_io_gb:g}"]
        if max_write_gb is not None:
            prefix += ["--max-write-gb", f"{max_write_gb:g}"]
        argv = prefix + ["--"] + argv

    t0 = time.time()
    if use_watchdog or timeout <= 0:
        try:
            r = subprocess.run(
                argv,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=(timeout + 120) if timeout > 0 and use_watchdog else None,
            )
        except subprocess.TimeoutExpired as e:
            return {
                "rc": 124,
                "stdout": e.stdout or b"",
                "stderr": e.stderr or b"",
                "elapsed": time.time() - t0,
                "timed_out": True,
                "io_exceeded": False,
            }
        rc = r.returncode
        return {
            "rc": rc,
            "stdout": r.stdout,
            "stderr": r.stderr,
            "elapsed": time.time() - t0,
            "timed_out": rc == 124 and use_watchdog,
            "io_exceeded": rc == 125 and use_watchdog,
        }

    kwargs = {}
    if not sys.platform.startswith("win"):
        kwargs["start_new_session"] = True
    p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kwargs)
    try:
        out, err = p.communicate(timeout=timeout)
        return {
            "rc": p.returncode,
            "stdout": out,
            "stderr": err,
            "elapsed": time.time() - t0,
            "timed_out": False,
            "io_exceeded": False,
        }
    except subprocess.TimeoutExpired:
        kill_tree(p.pid)
        try:
            out, err = p.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
            out, err = p.communicate()
        return {
            "rc": 124,
            "stdout": out or b"",
            "stderr": err or b"",
            "elapsed": time.time() - t0,
            "timed_out": True,
            "io_exceeded": False,
        }


def extract_continuation(raw, prompt, strip_echo, stop_markers):
    """Return (payload_bytes, prompt_echo_stripped, truncation_index or None)."""
    data = raw
    echo_stripped = False
    if strip_echo:
        pb = prompt.encode("utf-8")
        if pb and data.startswith(pb):
            data = data[len(pb):]
            echo_stripped = True
    cut = None
    for marker in stop_markers:
        mb = marker.encode("utf-8")
        if not mb:
            continue
        at = data.find(mb)
        if at != -1 and (cut is None or at < cut):
            cut = at
    if cut is not None:
        data = data[:cut]
    return data, echo_stripped, cut


def _token_ids_from_text(text):
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("{") and line.endswith("}"):
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                obj = None
            if isinstance(obj, dict):
                for key in ("token_ids", "tokens"):
                    val = obj.get(key)
                    if isinstance(val, list) and all(
                        isinstance(x, int) and not isinstance(x, bool) for x in val
                    ):
                        return val
        m = TOKEN_LINE_RE.search(line)
        if m:
            body = m.group(1).strip()
            if not body:
                return []
            try:
                return [int(x.strip()) for x in body.split(",") if x.strip()]
            except ValueError:
                pass
    return None


def extract_token_ids(stdout, stderr):
    for raw in (stdout, stderr):
        ids = _token_ids_from_text(raw.decode("utf-8", "replace"))
        if ids is not None:
            return ids
    return None


def first_difference(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    if len(a) != len(b):
        return n
    return None


def main():
    ap = argparse.ArgumentParser(
        description="Check KLSB vs BF16 greedy continuation parity for rustingstrata generate.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--q4", required=True, help="Q4_0 GGUF model file")
    ap.add_argument("--klsb", required=True, help="KLSB v2 sidecar")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT,
                    help=f"prompt text (default: {DEFAULT_PROMPT!r})")
    ap.add_argument("-n", "--n", type=int, default=DEFAULT_N,
                    help=f"tokens to generate (default: {DEFAULT_N})")
    ap.add_argument("--bin", default="target/release/rustingstrata",
                    help="rustingstrata command/path; a non-path string is split into argv tokens")
    ap.add_argument("--extra", default="",
                    help="extra arguments for the KLSB run (e.g. \"--gpu --threads 12\")")
    ref = ap.add_mutually_exclusive_group()
    ref.add_argument("--ref-cmd", default=None,
                     help="full reference command (shell-like quoted), e.g. a BF16 llama.cpp run")
    ref.add_argument("--ref-model", default=None,
                     help="reference BF16 GGUF; builds <bin> generate --model <bf16> ... --temp 0")
    ap.add_argument("--ref-extra", default="",
                    help="extra arguments for the --ref-model command")
    ap.add_argument("--expect-sha256", default=None,
                    help="expected SHA-256 of the extracted continuation bytes")
    ap.add_argument("--timeout", type=float, default=0.0,
                    help="per-run timeout in seconds; 0 disables (default: 0)")
    ap.add_argument("--max-io-gb", type=float, default=None,
                    help="pass to tools/timed_run.py as total I/O cap in GB")
    ap.add_argument("--max-write-gb", type=float, default=None,
                    help="pass to tools/timed_run.py as write I/O cap in GB")
    ap.add_argument("--stop-marker", action="append", default=[],
                    help="truncate continuation at this string (repeatable)")
    ap.add_argument("--keep-prompt-echo", action="store_true",
                    help="do not strip a leading exact copy of the prompt from stdout")
    ap.add_argument("--json", dest="json_out", default=None,
                    help="write JSON summary to PATH ('-' prints only JSON to stdout)")
    raw_argv = sys.argv[1:]
    fixed_argv = []
    i = 0
    while i < len(raw_argv):
        if raw_argv[i] in ("--extra", "--ref-extra") and i + 1 < len(raw_argv):
            fixed_argv.append(raw_argv[i] + "=" + raw_argv[i + 1])
            i += 2
        else:
            fixed_argv.append(raw_argv[i])
            i += 1
    args = ap.parse_args(fixed_argv)

    if args.ref_cmd is None and args.ref_model is None and args.expect_sha256 is None:
        ap.error("give at least one of --ref-cmd, --ref-model or --expect-sha256")
    expect = None
    if args.expect_sha256 is not None:
        expect = args.expect_sha256.strip().lower()
        if not HEX_RE.match(expect):
            ap.error("--expect-sha256 must be 64 hexadecimal characters")
    if args.n <= 0:
        ap.error("--n must be positive")
    if args.timeout < 0:
        ap.error("--timeout must be >= 0")

    bin_prefix = split_args(args.bin)
    if not bin_prefix:
        ap.error("--bin is empty")

    def prompt_flags():
        if args.prompt.startswith("-"):
            return [f"--prompt={args.prompt}"]
        return ["--prompt", args.prompt]

    klsb_cmd = bin_prefix + [
        "generate",
        "--model", args.q4,
        "--klsb", args.klsb,
        *prompt_flags(),
        "-n", str(args.n),
        "--temp", "0",
        *split_args(args.extra),
    ]

    ref_cmd = None
    ref_desc = None
    if args.ref_cmd is not None:
        ref_cmd = split_args(args.ref_cmd)
        if not ref_cmd:
            ap.error("--ref-cmd is empty")
        ref_desc = args.ref_cmd
    elif args.ref_model is not None:
        ref_cmd = bin_prefix + [
            "generate",
            "--model", args.ref_model,
            *prompt_flags(),
            "-n", str(args.n),
            "--temp", "0",
            *split_args(args.ref_extra),
        ]
        ref_desc = " ".join(ref_cmd)

    run = run_command(klsb_cmd, args.timeout, args.max_io_gb, args.max_write_gb)
    failures = []
    if run["timed_out"]:
        failures.append(f"KLSB run timed out after {args.timeout:g}s (rc 124)")
    elif run["io_exceeded"]:
        failures.append("KLSB run exceeded the I/O budget (rc 125)")
    elif run["rc"] != 0:
        failures.append(f"KLSB run failed with rc={run['rc']}")

    pay, echo_stripped, cut = extract_continuation(
        run["stdout"], args.prompt, not args.keep_prompt_echo, args.stop_marker
    )
    cont_sha = hashlib.sha256(pay).hexdigest()
    tok_ids = extract_token_ids(run["stdout"], run["stderr"])
    tok_sha = None
    if tok_ids is not None:
        tok_sha = hashlib.sha256(
            ",".join(str(x) for x in tok_ids).encode("ascii")
        ).hexdigest()

    summary = {
        "ok": False,
        "prompt": args.prompt,
        "n": args.n,
        "q4": args.q4,
        "klsb": args.klsb,
        "klsb_command": klsb_cmd,
        "timeout_s": args.timeout,
        "timed_out": run["timed_out"],
        "io_exceeded": run["io_exceeded"],
        "returncode": run["rc"],
        "elapsed_s": round(run["elapsed"], 3),
        "raw_stdout_bytes": len(run["stdout"]),
        "raw_stdout_sha256": hashlib.sha256(run["stdout"]).hexdigest(),
        "prompt_echo_stripped": echo_stripped,
        "stop_marker_cut": cut,
        "continuation_bytes": len(pay),
        "continuation_sha256": cont_sha,
        "token_ids_count": None if tok_ids is None else len(tok_ids),
        "token_ids_sha256": tok_sha,
        "expected_sha256": expect,
        "reference_kind": "cmd" if args.ref_cmd is not None else ("model" if args.ref_model is not None else None),
        "reference_command": ref_desc,
        "failures": failures,
    }

    if expect is not None and cont_sha != expect:
        failures.append(f"sha256 mismatch: got {cont_sha}, expected {expect}")

    if ref_cmd is not None:
        rrun = run_command(ref_cmd, args.timeout, args.max_io_gb, args.max_write_gb)
        ref_pay, ref_echo, ref_cut = extract_continuation(
            rrun["stdout"], args.prompt, not args.keep_prompt_echo, args.stop_marker
        )
        ref_sha = hashlib.sha256(ref_pay).hexdigest()
        match = (rrun["rc"] == 0 and not rrun["timed_out"] and not rrun["io_exceeded"]
                 and pay == ref_pay)
        summary["reference"] = {
            "returncode": rrun["rc"],
            "timed_out": rrun["timed_out"],
            "io_exceeded": rrun["io_exceeded"],
            "elapsed_s": round(rrun["elapsed"], 3),
            "raw_stdout_bytes": len(rrun["stdout"]),
            "prompt_echo_stripped": ref_echo,
            "stop_marker_cut": ref_cut,
            "continuation_bytes": len(ref_pay),
            "continuation_sha256": ref_sha,
            "match": match,
        }
        if rrun["timed_out"]:
            failures.append(f"reference run timed out after {args.timeout:g}s (rc 124)")
        elif rrun["io_exceeded"]:
            failures.append("reference run exceeded the I/O budget (rc 125)")
        elif rrun["rc"] != 0:
            failures.append(f"reference run failed with rc={rrun['rc']}")
        elif pay != ref_pay:
            at = first_difference(pay, ref_pay)
            summary["reference"]["first_diff_byte"] = at
            summary["reference"]["klsb_prefix"] = pay[:at].decode("utf-8", "replace")[-40:] if at else ""
            failures.append(
                f"continuation mismatch: klsb {len(pay)} B vs reference {len(ref_pay)} B, "
                f"first difference at byte {at}"
            )

    summary["ok"] = not failures
    summary["failures"] = failures

    if args.json_out == "-":
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        if args.json_out:
            path = pathlib.Path(args.json_out)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n",
                            encoding="utf-8")
        print(f"[klsb_parity] command: {' '.join(klsb_cmd)}")
        print(f"[klsb_parity] klsb rc={run['rc']} elapsed={run['elapsed']:.2f}s "
              f"continuation={len(pay)} B sha256={cont_sha}")
        if tok_ids is not None:
            print(f"[klsb_parity] token_ids={len(tok_ids)} sha256={tok_sha}")
        else:
            print("[klsb_parity] token_ids: not present in output")
        if "reference" in summary:
            r = summary["reference"]
            print(f"[klsb_parity] reference rc={r['returncode']} "
                  f"continuation={r['continuation_bytes']} B sha256={r['continuation_sha256']} "
                  f"match={r['match']}")
        if expect is not None:
            print(f"[klsb_parity] expected sha256={expect} match={cont_sha == expect}")
        if args.json_out:
            print(f"[klsb_parity] json: {args.json_out}")
        if failures:
            for f in failures:
                print(f"[klsb_parity] FAIL: {f}", file=sys.stderr)
            stderr_tail = run["stderr"].decode("utf-8", "replace")[-2000:]
            if stderr_tail:
                print("[klsb_parity] klsb stderr tail:", file=sys.stderr)
                print(stderr_tail, file=sys.stderr)
        else:
            print("[klsb_parity] OK")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

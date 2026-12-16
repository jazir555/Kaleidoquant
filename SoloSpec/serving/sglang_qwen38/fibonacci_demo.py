# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Record the two SGLang servers separately or replay a saved pair without a GPU."""

import argparse
import json
from pathlib import Path
import sys
import time
from urllib.request import Request, urlopen
from uuid import uuid4

from check_litetree import check_rounds, read_generation
from launch import TARGET, TARGET_REVISION, TARGET_SHA256

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pytorch"))
from solospec import ADAPTER_ID, LITETREE_REVISION
from solospec.replay import FIBONACCI_PROMPT


SERVER_SETTINGS = (
    "version", "tp_size", "max_running_requests", "dtype", "quantization", "kv_cache_dtype",
    "prefill_attention_backend", "decode_attention_backend", "fp4_gemm_runner_backend",
    "disable_radix_cache", "cuda_graph_bs_decode", "random_seed", "stream_interval", "incremental_streaming_output",
    "enable_deterministic_inference", "sampling_backend", "disable_overlap_schedule",
)


def check_server(info, mode, model):
    # The comparison uses a mounted copy of the same NVFP4 snapshot in both servers.
    if Path(info["model_path"]).resolve() != model.resolve():
        raise ValueError("Run the recorder in the server container and pass its model directory to --tokenizer.")
    if info["tp_size"] != 1 or info["max_running_requests"] != 1:
        raise ValueError("Use one GPU and --max-running-requests 1 for this demo.")
    if info.get("dllm_algorithm") != (None if mode == "ar" else "LinearSpec") or info.get("speculative_algorithm"):
        raise ValueError(f"The server's decoding mode does not match {mode}.")
    if not info.get("disable_radix_cache") or info.get("incremental_streaming_output"):
        raise ValueError("Use --disable-radix-cache and the default cumulative stream.")
    if mode == "ar" and not (info.get("enable_deterministic_inference") and info.get("sampling_backend") == "pytorch"):
        raise ValueError("Seeded AR needs --enable-deterministic-inference --sampling-backend pytorch.")


def generate(url, tokenizer, prompt, sampling):
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    input_ids = tokenizer(text, add_special_tokens=False).input_ids
    rid = uuid4().hex
    body = {"rid": rid, "input_ids": input_ids, "stream": True, "sampling_params": {**sampling, "stream_interval": 1}}
    request = Request(url + "/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
    events = []

    def collect(event, ids):
        events.append({"time": time.perf_counter() - start, "ids": ids, "text": event["text"]})

    start = time.perf_counter()
    with urlopen(request, timeout=300) as response:
        final, sizes = read_generation(response, rid, sampling["max_new_tokens"], on_update=collect)
    end = time.perf_counter() - start
    if final["meta_info"]["prompt_tokens"] != len(input_ids) or events[-1]["text"] != final["text"]:
        raise ValueError("Prompt count or final text disagrees with the generation stream.")
    return rid, input_ids, final, sizes, events, end


def record(args):
    from torch.cuda import get_device_name
    from transformers import AutoTokenizer
    from solospec.litetree_head import ADAPTER_SHA256, HEAD_SHA256, file_sha256, resolve_pair

    url = args.url.rstrip("/")
    with urlopen(url + "/get_server_info", timeout=30) as response:
        info = json.load(response)
    check_server(info, args.mode, args.tokenizer)
    settings = {key: info[key] for key in SERVER_SETTINGS}
    if args.stats:
        import yaml

        config = yaml.safe_load(Path(info["dllm_algorithm_config"]).read_text(encoding="utf-8"))
        if Path(config["stats_file"]).resolve() != args.stats.resolve():
            raise ValueError("--stats must point to this server's stats file.")
        resolve_pair(Path(config["lora_path"]).resolve())
    for name, expected in TARGET_SHA256.items():
        if file_sha256(args.tokenizer / name) != expected:
            raise ValueError(f"{name} does not match the pinned NVFP4 target.")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    sampling = {"temperature": 1.0, "top_k": 20, "top_p": 1.0, "sampling_seed": args.seed, "max_new_tokens": 256}
    generate(url, tokenizer, "Write a Python function that squares an integer.", {**sampling, "max_new_tokens": 8})
    offset = args.stats.stat().st_size if args.stats and args.stats.exists() else 0
    rid, input_ids, final, sizes, events, elapsed = generate(url, tokenizer, FIBONACCI_PROMPT, sampling)
    if args.mode == "ar" and any(n != 1 for n in sizes):
        raise ValueError("AR stream events must each supply one token. Retry against an idle server.")
    finish = final["meta_info"]["finish_reason"]
    lane = {
        "mode": args.mode, "target": TARGET, "target_revision": TARGET_REVISION,
        "prompt": FIBONACCI_PROMPT, "input_ids": input_ids, "thinking": False, "sampling": sampling,
        "hardware": get_device_name(), "events": events, "elapsed_seconds": elapsed,
        "completion_tokens": sum(sizes), "finish_reason": finish["type"],
        "stop_token_id": finish.get("matched") if type(finish.get("matched")) is int else None,
        "server": settings,
    }
    if args.mode == "solospec":
        provider = Path(__file__).resolve().with_name("litetree_provider.py")
        rounds = []

        def collect_round(record):
            source = Path(record["tree_lattice"][len("file:"):]).resolve()
            if source != provider or record.get("forward_passes") != 2:
                raise ValueError("Expected the Qwen LiteTree provider and two passes in every trace row.")
            rounds.append({"tokens": record["tokens"], "forward_passes": record["forward_passes"]})

        lane["verified_rounds"] = check_rounds(args.stats, offset, rid, final, sizes, on_round=collect_round)
        lane["rounds"] = rounds
        lane["provider_sha256"] = file_sha256(provider)
        lane["adapter"] = ADAPTER_ID
        lane["adapter_revision"] = LITETREE_REVISION
        lane["adapter_sha256"] = ADAPTER_SHA256
        lane["head_sha256"] = HEAD_SHA256
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(lane, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f'{args.mode}: {sum(sizes)} tokens in {elapsed:.3f} s ({sum(sizes) / elapsed:.1f} client end-to-end tokens/s)')


def pair_recordings(ar, spec):
    if ar["mode"] != "ar" or spec["mode"] != "solospec":
        raise ValueError("Expected an AR recording and a SoloSpec recording, in that order.")
    for key in ("target", "target_revision", "input_ids", "prompt", "thinking", "sampling", "hardware"):
        if ar[key] != spec[key]:
            raise ValueError(f"The recordings disagree on {key}.")
    different_by_design = {"enable_deterministic_inference", "sampling_backend", "disable_overlap_schedule"}
    for key in SERVER_SETTINGS:
        if key not in different_by_design and ar["server"][key] != spec["server"][key]:
            raise ValueError(f"The two servers disagree on {key}.")
    for lane in (ar, spec):
        events = lane["events"]
        if not events or lane["completion_tokens"] < 1 or sum(len(e["ids"]) for e in events) != lane["completion_tokens"]:
            raise ValueError("Recording disagrees with its completion-token count.")
        times = [e["time"] for e in events]
        if times != sorted(times) or not 0 <= times[0] <= times[-1] <= lane["elapsed_seconds"]:
            raise ValueError("Invalid client arrival times in recording.")
    emitted = [len(e["ids"]) for e in spec["events"] if e["ids"]]
    if any(len(e["ids"]) > 1 for e in ar["events"]) or spec["verified_rounds"] != len(emitted):
        raise ValueError("Expected one token per AR event and one verified tree per SoloSpec event.")
    rounds = spec["rounds"]
    if (len(rounds) != len(emitted) or any(r["forward_passes"] != 2 for r in rounds)
            or [r["tokens"] for r in rounds[:-1]] != emitted[:-1] or rounds[-1]["tokens"] < emitted[-1]):
        raise ValueError("The two-pass trace disagrees with the emitted SoloSpec blocks.")
    return {
        "engine": "sglang", "target": ar["target"], "prompt": ar["prompt"],
        "hardware": ar["hardware"], "sampling": ar["sampling"],
        "ar": ar["events"], "blocks": spec["events"], "ar_end": ar["elapsed_seconds"],
        "spec_end": spec["elapsed_seconds"], "verified_rounds": spec["verified_rounds"],
        "ar_finish_reason": ar["finish_reason"], "spec_finish_reason": spec["finish_reason"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    capture = modes.add_parser("record", help="Run in the container of the active server.")
    capture.add_argument("mode", choices=("ar", "solospec"))
    capture.add_argument("--url", default="http://127.0.0.1:30000")
    capture.add_argument("--tokenizer", type=Path, required=True, help="Mounted NVFP4 model and tokenizer directory.")
    capture.add_argument("--stats", type=Path, help="stats.jsonl from the SoloSpec server.")
    capture.add_argument("--seed", type=int, default=1234)
    capture.add_argument("--output", type=Path, required=True)
    replay = modes.add_parser("render", help="Draw the animation from measured token arrivals.")
    replay.add_argument("--ar", type=Path, required=True)
    replay.add_argument("--solospec", type=Path, required=True)
    replay.add_argument("--gif", type=Path, help="Write an animated GIF (requires Pillow).")
    replay.add_argument("--svg", type=Path, help="Write the animated SVG used in the README.")
    replay.add_argument("--font", help="Optional monospace TrueType font.")
    args = parser.parse_args()
    if args.action == "record":
        if (args.mode == "solospec") != (args.stats is not None):
            parser.error("Supply --stats only for the SoloSpec server.")
        record(args)
    else:
        outputs = [p.resolve() for p in (args.gif, args.svg) if p is not None]
        if not outputs or len(set(outputs)) != len(outputs) or {args.ar.resolve(), args.solospec.resolve()}.intersection(outputs):
            parser.error("Give --gif or --svg a separate output path for each format.")
        ar = json.loads(args.ar.read_text(encoding="utf-8"))
        spec = json.loads(args.solospec.read_text(encoding="utf-8"))
        run = pair_recordings(ar, spec)
        for output in outputs:
            output.parent.mkdir(parents=True, exist_ok=True)
        if args.gif:
            from solospec.terminal_gif import render, terminal_font
            render(run, args.gif, terminal_font(args.font))
        if args.svg:
            from solospec.terminal_svg import render_svg
            render_svg(run, args.svg)


if __name__ == "__main__":
    main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Check token stops before, at and after the generation limit inside a Qwen LiteTree block."""

import argparse
import json
import sys
import uuid
from pathlib import Path
from urllib.request import Request, urlopen

from check_litetree import check_rounds, read_generation

PROMPT = "Write a Python function that returns the n-th Fibonacci number using memoization, with a short docstring."


def generate(args, sampling, limit, stop=None):
    rid = uuid.uuid4().hex
    params = dict(sampling, max_new_tokens=limit, stream_interval=1)
    if stop is not None:
        params["stop_token_ids"] = [stop]
    payload = {"rid": rid, "text": args.prompt, "sampling_params": params, "stream": True}
    request = Request(args.url.rstrip("/") + "/generate", json.dumps(payload).encode(),
                      {"Content-Type": "application/json"})
    offset = args.stats.stat().st_size if args.stats.is_file() else 0
    with urlopen(request, timeout=300) as response:
        reply, blocks = read_generation(response, rid, limit)
    reason = reply["meta_info"]["finish_reason"]
    stopped = stop is not None and reason["type"] == "stop"
    if stopped and reason.get("matched") != stop:
        raise ValueError(f"Expected stop token {stop}, received {reason}.")
    check_rounds(args.stats, offset, rid, reply, blocks, require_interior_stop=stopped)
    return reply["output_ids"], reason["type"], blocks


def interior_stops(ids, blocks, *, minimum=1):
    """Choose a token whose first occurrence has neighbors in the same emitted block."""
    start = 1
    positions = []
    for count in blocks:
        end = start + count - 1
        for pos in range(start + 1, end):
            if ids.index(ids[pos - 1]) == pos - 1:
                positions.append(pos)
                break
        if len(positions) == 3:
            break
        start = end + 1
    if len(positions) < minimum:
        raise ValueError(f"Found {len(positions)} eligible blocks, need {minimum}. "
                         "Each must contain a first-occurrence token with a neighbor on both sides.")
    return positions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--stats", type=Path, required=True, help="The running server's stats.jsonl file.")
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    results = []
    for sampling in [{"temperature": 0}, {"temperature": 1, "sampling_seed": args.seed, "top_k": 20, "top_p": 0.95}]:
        reference, _, blocks = generate(args, sampling, 48)
        positions = interior_stops(reference, blocks, minimum=3 if args.prompt == PROMPT else 1)
        stop_rounds = 0
        for position in positions:
            stop = reference[position - 1]
            for limit in [position - 1, position, position + 1]:
                ids, reason, checked_blocks = generate(args, sampling, limit, stop)
                stop_rounds += len(checked_blocks)
                expected = "stop" if position < limit else "length"
                if ids != reference[:min(position, limit)] or reason != expected:
                    raise ValueError(f"At temperature {sampling['temperature']}, token {stop} first appears "
                                     f"at position {position} with limit {limit}. Expected {expected} at "
                                     f"{min(position, limit)} tokens, received {reason} at {len(ids)} tokens.")
        results.append({"temperature": sampling["temperature"], "stop_positions": positions,
                        "passed_cases": 3 * len(positions), "reference_verification_rounds": len(blocks),
                        "stop_request_verification_rounds": stop_rounds})
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError) as exc:
        sys.exit(str(exc))

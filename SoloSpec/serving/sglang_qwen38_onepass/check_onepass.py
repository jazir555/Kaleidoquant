# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Check a streamed one-pass request against its packed verifier trace."""

import argparse
import json
import sys
import uuid
from pathlib import Path
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serving.sglang_qwen38.check_litetree import read_generation


def check_rounds(stats, offset, rid, reply, block_lengths):
    with stats.open("rb") as stream:
        stream.seek(offset)
        records = [r for line in stream if line.endswith(b"\n") and (r := json.loads(line)).get("request_id") == rid]
    if len(records) != len(block_lengths) or not records:
        raise ValueError(f"The stream emitted {len(block_lengths)} blocks but the trace recorded {len(records)}. "
                         "Check the server's stats file and send the request to an idle server.")
    if reply["meta_info"].get("cached_tokens") != 0:
        raise ValueError("This one-pass profile disables prefix caching and should report zero cached tokens.")
    count = reply["meta_info"].get("spec_verify_ct")
    if count is not None and count != len(records):
        raise ValueError("The native verification count disagrees with the trace.")
    branched = 0
    ids = reply["output_ids"]
    start = 0
    for index, (record, emitted) in enumerate(zip(records, block_lengths)):
        end = start + emitted
        if end > len(ids):
            raise ValueError("The emitted block exceeds the number of output tokens.")
        lanes = record.get("packed_lanes") or {}
        if (record.get("qwen_onepass_litetree") is not True or record.get("forward_passes") != 1
                or record.get("physical_verify_width") != 32 or record.get("refiner_width") != 31
                or record.get("packed_physical_rows") != 64 or lanes.get("gdn_offsets") != [0, 32, 64]
                or lanes.get("same_pending_token_and_position") is not True or lanes.get("same_prefix_state") is not True
                or lanes.get("draft_soft_start") != 33 or lanes.get("has_soft_carry") is not (index > 0)
                or lanes.get("initial_state_slots") != [0, 1] or lanes.get("checkpoint_slots") != [0, 1]
                or lanes.get("private_prefix_copies_equal") is not True):
            raise ValueError(f"Block {index + 1} did not use the 64-row packed one-pass route.")
        committed = record.get("tokens")
        if type(committed) is not int or not 1 <= emitted <= committed <= 32 or (index + 1 < len(records) and committed != emitted):
            raise ValueError(f"The verified token count disagrees with emitted block {index + 1}.")
        nodes = record["learned_verifier_nodes"]
        if index == 0:
            if nodes != 0 or committed != 1:
                raise ValueError("Expected a one-token cold start before the first learned tree.")
            start = end
            continue
        parents = record.get("verifier_parents")
        tokens = record.get("verifier_tokens")
        depths = record.get("verifier_depths")
        if (type(nodes) is not int or not 1 <= nodes <= 32 or not isinstance(parents, list) or len(parents) != 32
                or parents[0] != -1 or any(type(p) is not int or not 0 <= p < i for i, p in enumerate(parents[1:], 1))):
            raise ValueError(f"Missing or invalid learned verifier topology for block {index + 1}.")
        if (not isinstance(depths, list) or len(depths) != 32 or type(depths[0]) is not int or depths[0] != 0
                or any(type(depths[i]) is not int or depths[i] != depths[parents[i]] + 1 for i in range(1, 32))):
            raise ValueError(f"Verifier depths disagree with the parent links in block {index + 1}.")
        if (not isinstance(tokens, list) or len(tokens) != 32
                or any(type(t) is not int or not 0 <= t < 248320 for t in tokens) or tokens[0] != ids[start]):
            raise ValueError(f"The verified tree must begin with the first emitted token of block {index + 1}.")
        path_ends = {0}
        for token in ids[start + 1:end]:
            path_ends = {i for i in range(1, nodes) if parents[i] in path_ends and tokens[i] == token}
            if not path_ends:
                raise ValueError(f"The emitted tokens do not follow a learned path in block {index + 1}.")
        start = end
        branched += len(set(parents[1:nodes])) < nodes - 1
    if start != len(ids):
        raise ValueError("The observed blocks do not cover all emitted tokens.")
    return {"packed_forwards": len(records), "cold_start_blocks": 1,
            "learned_verifier_blocks": len(records) - 1, "branched_verifier_blocks": branched}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--stats", type=Path, required=True, help="The running server's stats.jsonl file.")
    parser.add_argument("--prompt", default="Complete the sequence: one, two, three,")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()
    if args.temperature < 0 or args.max_new_tokens < 1:
        parser.error("Use a nonnegative temperature and a positive output limit.")
    rid = uuid.uuid4().hex
    sampling = dict(temperature=args.temperature, max_new_tokens=args.max_new_tokens, stream_interval=1)
    if args.temperature:
        sampling.update(sampling_seed=args.seed, top_k=20, top_p=0.95)
    payload = {"rid": rid, "text": args.prompt, "sampling_params": sampling, "stream": True}
    request = Request(args.url.rstrip("/") + "/generate", json.dumps(payload).encode(), {"Content-Type": "application/json"})
    offset = args.stats.stat().st_size if args.stats.is_file() else 0
    with urlopen(request, timeout=300) as response:
        reply, blocks = read_generation(response, rid, args.max_new_tokens)
    rounds = check_rounds(args.stats, offset, rid, reply, blocks)
    print(json.dumps({"request_id": rid, "text": reply["text"], "completion_tokens": len(reply["output_ids"]),
                      "stream_block_lengths": blocks, **rounds}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, ValueError) as error:
        sys.exit(str(error))

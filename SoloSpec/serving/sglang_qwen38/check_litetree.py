# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Stream one SGLang request and verify the learned head supplied each emitted block."""

import argparse
import json
import sys
import uuid
from pathlib import Path
from urllib.request import Request, urlopen


def read_generation(stream, rid, limit, *, on_update=None):
    previous_ids = []
    previous_text = ""
    block_lengths = []
    final = None
    done = False
    for raw in stream:
        line = raw.strip()
        if not line or line.startswith(b":"):
            continue
        if done or not line.startswith(b"data:"):
            raise ValueError("Unexpected data in SGLang's generation stream.")
        data = line[len(b"data:"):].strip()
        if data == b"[DONE]":
            done = True
            continue
        if final is not None:
            raise ValueError("Received output after the terminal generation event.")
        event = json.loads(data)
        if "error" in event:
            error = event["error"]
            raise ValueError(f"SGLang generation failed: {error.get('message', error) if isinstance(error, dict) else error}")
        meta = event["meta_info"]
        ids = event["output_ids"]
        if meta["id"] != rid:
            raise ValueError("The server returned a different request ID.")
        if (not isinstance(ids, list) or any(type(token) is not int or token < 0 for token in ids)
                or type(meta["completion_tokens"]) is not int or len(ids) != meta["completion_tokens"]
                or len(ids) > limit or ids[:len(previous_ids)] != previous_ids):
            raise ValueError("Expected cumulative output IDs matching the reported token counts.")
        count = len(ids) - len(previous_ids)
        if count:
            block_lengths.append(count)
        if on_update is not None and (count or event["text"] != previous_text):
            on_update(event, ids[len(previous_ids):])
            previous_text = event["text"]
        previous_ids = ids
        reason = meta["finish_reason"]
        if reason is not None:
            if reason.get("type") not in {"stop", "length"}:
                raise ValueError(f"Generation terminated unexpectedly: {reason}")
            if reason["type"] == "length" and len(ids) != limit:
                raise ValueError("The length-limited response ended before the requested limit.")
            final = event
    if not done or final is None or not block_lengths:
        raise ValueError("Expected a complete SGLang stream with generated tokens.")
    return final, block_lengths


def check_rounds(stats, offset, rid, reply, block_lengths, *, require_interior_stop=False, on_round=None):
    records = []
    with stats.open("rb") as stream:
        if offset:
            stream.seek(offset - 1)
            if stream.read(1) != b"\n":
                stream.readline()
        for line in stream:
            if line.endswith(b"\n"):
                record = json.loads(line)
                if record.get("request_id") == rid:
                    records.append(record)
    if len(records) != len(block_lengths):
        raise ValueError(f"Observed {len(block_lengths)} output blocks but found {len(records)} route records. "
                         "Check the stats path and rerun against an idle server with cumulative streaming.")
    native_count = reply["meta_info"].get("spec_verify_ct")
    if native_count is not None and (type(native_count) is not int or native_count != len(records)):
        raise ValueError("The server's native verification count disagrees with the route records.")
    for index, (record, emitted) in enumerate(zip(records, block_lengths)):
        route = record.get("tree_lattice", "")
        if not (isinstance(route, str) and route.startswith("file:") and route.endswith("/litetree_provider.py")):
            raise ValueError(f"The learned head did not supply block {index + 1}.")
        committed = record["tokens"]
        # The last tree can extend past EOS or the request limit. SGLang clips only that block.
        if (type(committed) is not int or committed < emitted
                or (index < len(records) - 1 and committed != emitted)):
            raise ValueError(f"The token count in route record {index + 1} disagrees with the emitted block.")
        if on_round is not None:
            on_round(record)
    if require_interior_stop and (not block_lengths or not 1 < block_lengths[-1] < records[-1]["tokens"]):
        raise ValueError("The stop token needs a predecessor and a verified successor in its own final block.")
    return len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--stats", type=Path, required=True, help="The running server's stats.jsonl file.")
    parser.add_argument("--prompt", default="Complete the sequence: one, two, three,")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()
    if args.max_new_tokens < 1 or args.temperature < 0:
        parser.error("Use a positive token limit and a nonnegative temperature.")
    rid = uuid.uuid4().hex
    params = {"temperature": args.temperature, "max_new_tokens": args.max_new_tokens, "stream_interval": 1}
    if args.temperature > 0:
        params.update(sampling_seed=args.seed, top_k=20, top_p=0.95)
    payload = json.dumps({"rid": rid, "text": args.prompt, "sampling_params": params, "stream": True}).encode()
    offset = args.stats.stat().st_size if args.stats.is_file() else 0
    request = Request(args.url.rstrip("/") + "/generate", payload, {"Content-Type": "application/json"})
    with urlopen(request, timeout=300) as response:
        reply, block_lengths = read_generation(response, rid, args.max_new_tokens)
    rounds = check_rounds(args.stats, offset, rid, reply, block_lengths)
    print(json.dumps({"request_id": rid, "text": reply["text"], "completion_tokens": reply["meta_info"]["completion_tokens"],
                      "stream_block_lengths": block_lengths, "verification_rounds": rounds,
                      "learned_head_rounds": rounds, "fallback_rounds": 0}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError) as exc:
        sys.exit(str(exc))

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Run Qwen3.8-27B with and without its draft adapter and replay the greedy outputs."""

import argparse
from functools import partial
from pathlib import Path
import time

import torch

from . import ADAPTER_ID, BASE_ID
from .adapters import load_model
from .replay import save_replay
from .rollout import blocks, encode_prompt, eos_token_ids


@torch.inference_mode()
def capture_runs(model, tokenizer, prompt, max_new_tokens):
    prefix = encode_prompt(model, tokenizer, prompt)
    baseline, speculative = [], []
    stop_ids = eos_token_ids(model, tokenizer)
    ar_terminal = None
    spec_stops = []
    torch.cuda.synchronize(prefix.device)
    start = time.perf_counter()
    with model.disable_adapter():
        inputs, cache, output = prefix, None, None
        for _ in range(max_new_tokens):
            output = model(input_ids=inputs, past_key_values=cache, use_cache=True, logits_to_keep=1)
            inputs = output.logits[:, -1].argmax(-1, keepdim=True)
            token = int(inputs.item())
            if token in stop_ids:
                ar_terminal = token
                break
            baseline.append({"time": time.perf_counter() - start, "ids": [token]})
            cache = output.past_key_values
    torch.cuda.synchronize(prefix.device)
    ar_end = time.perf_counter() - start
    del output, cache
    start = time.perf_counter()
    for block in blocks(model, tokenizer, prefix, width=32, max_new_tokens=max_new_tokens, on_eos=spec_stops.append):
        speculative.append({"time": time.perf_counter() - start, "ids": block.emitted,
                            "proposal": block.proposal[0].tolist(), "next": block.bonus})
    torch.cuda.synchronize(prefix.device)
    spec_end = time.perf_counter() - start

    sequences = []
    for events in (baseline, speculative):
        ids = []
        for event in events:
            ids.extend(event["ids"])
            event["text"] = tokenizer.decode(ids, skip_special_tokens=False)
        sequences.append(ids)
    spec_terminal = next(iter(spec_stops), None)
    return {"prompt": prompt, "ar": baseline, "blocks": speculative, "ar_end": ar_end, "spec_end": spec_end,
            "matches": sequences[0] == sequences[1] and ar_terminal == spec_terminal,
            "ar_terminal_id": ar_terminal, "verifier_terminal_id": spec_terminal}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=BASE_ID)
    parser.add_argument("--model-revision", help="Hub revision for the base model.")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--pair",
                         help="Official checkpoint directory or Hub ID (default), verified by adapter and head hashes. "
                              "Use --adapter for a trainer-saved LoRA.")
    weights.add_argument("--adapter",
                         help="Custom LoRA directory or Hub ID for chain verification. The official Hub ID "
                              "and local directories with litetree/ load the verified pair.")
    parser.add_argument("--revision", "--adapter-revision", help="Hub revision for the checkpoint or custom LoRA.")
    parser.add_argument("--prompt", help="Run once. Without a prompt, enter prompts interactively.")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--trace", type=Path, help="Write a standalone HTML replay for one --prompt.")
    parser.add_argument("--check", action="store_true", help="Fail on any greedy token-ID difference.")
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.trace and args.prompt is None:
        parser.error("--trace requires --prompt")
    source = args.adapter if args.adapter is not None else args.pair
    if source is None:
        source = ADAPTER_ID
    if args.adapter is None or source == ADAPTER_ID or (Path(source).expanduser() / "litetree").is_dir():
        from .litetree_replay import capture_tree_runs, load_tree_model

        model, tokenizer, scorer = load_tree_model(args.model, args.model_revision, source, args.revision)
        capture = partial(capture_tree_runs, model, tokenizer, scorer)
    else:
        model, tokenizer = load_model(args.model, args.adapter, revision=args.model_revision,
                                      adapter_revision=args.revision)
        capture = partial(capture_runs, model, tokenizer)
    while True:
        try:
            prompt = args.prompt if args.prompt is not None else input("Qwen3.8 prompt (empty to quit)> ")
        except EOFError:
            break
        if not prompt.strip():
            if args.prompt is not None:
                parser.error("provide a nonempty prompt")
            break
        run = capture(prompt, args.max_new_tokens)
        events = run["blocks"]
        print(events[-1]["text"] if events else "")
        calls = sum(not event.get("prefill", False) for event in events)
        print(f'{sum(len(event["ids"]) for event in events)} tokens in {calls} verifier calls. '
              f'Greedy IDs match AR: {run["matches"]}.')
        if args.trace:
            save_replay(run, args.trace)
        if args.check and not run["matches"]:
            raise SystemExit("Greedy output differed. Inspect the trace for the first differing token.")
        if args.prompt is not None:
            break


if __name__ == "__main__":
    main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Record a greedy Qwen3.8-27B comparison using the released SoloSpec checkpoint."""

import argparse
import time
from pathlib import Path

import torch

from . import ADAPTER_ID, BASE_ID
from .adapters import load_model
from .litetree_head import ADAPTER_SHA256, HEAD_SHA256, load_scorer, resolve_pair
from .litetree_kernels import build_tree
from .replay import FIBONACCI_PROMPT as PROMPT, save_replay
from .rollout import encode_prompt, eos_token_ids, split_at_eos


def _clock(device):
    torch.cuda.synchronize(device)
    return time.perf_counter()


def _verify_nodes(model, prefix, tokens, parents, pad_id):
    """Evaluate every tree node in one batch of independent causal paths."""
    paths = [[0]]
    for node, parent in enumerate(parents[1:], 1):
        paths.append([*paths[parent], node])
    internal = set(parents[1:])
    leaves = [path for i, path in enumerate(paths) if i not in internal]
    longest = max(map(len, leaves))
    prefix_len = prefix.shape[1]
    batch = prefix.new_full((len(leaves), prefix_len + longest), pad_id)
    batch[:, :prefix_len] = prefix
    positions = {}
    for row, path in enumerate(leaves):
        batch[row, prefix_len:prefix_len + len(path)] = prefix.new_tensor([tokens[i] for i in path])
        for col, node in enumerate(path):
            positions.setdefault(node, (row, col))
    # Right padding is strictly after the queried logits. Each leaf has its own recurrent state.
    with model.disable_adapter():
        logits = model(input_ids=batch, use_cache=False, logits_to_keep=longest).logits
    rows, cols = zip(*(positions[i] for i in range(len(tokens))))
    return logits[rows, cols, :].argmax(-1).tolist()


def _walk(tokens, parents, predictions):
    children = {(parent, tokens[node]): node for node, parent in enumerate(parents[1:], 1)}
    path = [0]
    while (child := children.get((path[-1], predictions[path[-1]]))) is not None:
        path.append(child)
    return path, predictions[path[-1]]


def _ar(model, prefix, stop_ids, limit):
    events = []
    inputs, cache = prefix, None
    start = _clock(prefix.device)
    terminal = None
    with model.disable_adapter():
        for _ in range(limit):
            output = model(input_ids=inputs, past_key_values=cache, use_cache=True, logits_to_keep=1)
            token = int(output.logits[0, -1].argmax())
            if token in stop_ids:
                terminal = token
                break
            events.append({"ids": [token], "time": time.perf_counter() - start})
            inputs, cache = prefix.new_tensor([[token]]), output.past_key_values
    return events, _clock(prefix.device) - start, terminal


def _draft_tree(model, scorer, prefix, cache, root, mask_id):
    block = prefix.new_full((1, 32), mask_id)
    block[0, 0] = root
    embeddings = model.get_input_embeddings()(block)
    mask = embeddings.new_zeros((1, 1, 32, prefix.shape[1] + 32))
    taps = []

    def capture_hidden(_, args):
        taps.append(args[0][0, 1:, :].detach().contiguous())

    hook = model.get_output_embeddings().register_forward_pre_hook(capture_hidden)
    try:
        logits = model(inputs_embeds=embeddings, past_key_values=cache, attention_mask=mask, use_cache=True).logits
    finally:
        hook.remove()
    if len(taps) != 1 or taps[0].shape != (31, 5120):
        raise RuntimeError("Could not locate the Qwen3.8-27B draft LM-head input.")
    logits = logits[0, 1:].float()
    logits[:, mask_id] = -float("inf")
    log_p, ids = logits.log_softmax(-1).topk(20)
    scores = scorer.scores(ids, log_p, block[0, 0], taps[0])
    return [values.tolist() for values in build_tree(scores, ids, root)]


def _tree_decode(model, scorer, prefix, mask_id, stop_ids, limit):
    events = []
    blocks = []
    pending = None
    visible = 0
    terminal = None
    start = _clock(prefix.device)
    while visible < limit:
        with model.disable_adapter():
            base = model(input_ids=prefix, use_cache=True, logits_to_keep=1)
        if pending is None:
            pending = int(base.logits[0, -1].argmax())
            if pending in stop_ids:
                terminal = pending
                break
            events.append({"ids": [pending], "time": time.perf_counter() - start, "prefill": True})
            visible += 1
            if visible == limit:
                break
        tokens, parents, depths = _draft_tree(model, scorer, prefix, base.past_key_values, pending, mask_id)
        predictions = _verify_nodes(model, prefix, tokens, parents, mask_id)
        accepted, bonus = _walk(tokens, parents, predictions)
        path = [tokens[i] for i in accepted]
        # The root was visible at prefill or as the previous block's bonus.
        new, terminal = split_at_eos([*path[1:], bonus][:limit - visible], stop_ids)
        visible += len(new)
        events.append({"ids": new, "time": time.perf_counter() - start})
        blocks.append({"tokens": tokens, "parents": parents, "depths": depths, "accepted_nodes": accepted,
                       "target_next": predictions, "bonus": bonus})
        if terminal is not None or visible == limit:
            break
        prefix = torch.cat((prefix, prefix.new_tensor([path])), dim=1)
        pending = bonus
    return events, _clock(prefix.device) - start, terminal, blocks


def _decode_events(tokenizer, events):
    ids = []
    for event in events:
        ids.extend(event["ids"])
        event["text"] = tokenizer.decode(ids, skip_special_tokens=True)
    return ids


def load_tree_model(model_id, model_revision, pair_id, pair_revision):
    pair = resolve_pair(pair_id, pair_revision)
    model, tokenizer = load_model(model_id, str(pair), revision=model_revision)
    scorer = load_scorer(pair, model.get_input_embeddings().weight)
    return model, tokenizer, scorer


@torch.inference_mode()
def capture_tree_runs(model, tokenizer, scorer, prompt, limit, *, warmup=False):
    stop_ids = eos_token_ids(model, tokenizer)
    mask_id = tokenizer.convert_tokens_to_ids("<|fim_pad|>")
    if tokenizer.convert_ids_to_tokens(mask_id) != "<|fim_pad|>":
        raise ValueError("Expected a Qwen tokenizer with <|fim_pad|>.")
    prefix = encode_prompt(model, tokenizer, prompt)
    if warmup:
        warm = encode_prompt(model, tokenizer, "Hello!")
        _ar(model, warm, stop_ids, 8)
        _tree_decode(model, scorer, warm, mask_id, stop_ids, 8)
    ar, ar_time, ar_stop = _ar(model, prefix, stop_ids, limit)
    spec, spec_time, spec_stop, trees = _tree_decode(model, scorer, prefix, mask_id, stop_ids, limit)
    ar_ids = _decode_events(tokenizer, ar)
    spec_ids = _decode_events(tokenizer, spec)
    reason = "eos" if ar_stop is not None else "length"
    return dict(prompt=prompt, ar=ar, blocks=spec, ar_end=ar_time, spec_end=spec_time,
                matches=(ar_ids == spec_ids and ar_stop == spec_stop),
                stop_reason=reason, eos_token_id=ar_stop, eos_token_ids=sorted(stop_ids),
                ar_terminal_id=ar_stop, verifier_terminal_id=spec_stop, dtype="bfloat16", trees=trees,
                adapter_sha256=ADAPTER_SHA256, head_sha256=HEAD_SHA256)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", default=ADAPTER_ID,
                        help="Official checkpoint directory or Hub ID, verified by file hash. "
                             "Use solospec.decode --adapter for a trainer-saved LoRA.")
    parser.add_argument("--revision", help="Hub revision for --pair.")
    parser.add_argument("--model", default=BASE_ID, help="BF16 base snapshot directory or Hugging Face repo ID.")
    parser.add_argument("--model-revision", help="Hub revision for the BF16 base.")
    parser.add_argument("--prompt", default=PROMPT)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--gif", type=Path, help="Also write the two-column terminal GIF (requires Pillow).")
    parser.add_argument("--font", help="Optional monospace TrueType font for the GIF.")
    args = parser.parse_args()
    if args.max_new_tokens <= 0:
        parser.error("--max-new-tokens must be positive")
    if args.gif is not None and args.trace.resolve() == args.gif.resolve():
        parser.error("--trace and --gif need separate output paths")
    if args.gif is not None:
        from .terminal_gif import render, terminal_font
        font = terminal_font(args.font)
    model, tokenizer, scorer = load_tree_model(args.model, args.model_revision, args.pair, args.revision)
    run = capture_tree_runs(model, tokenizer, scorer, args.prompt, args.max_new_tokens, warmup=True)
    if not run["matches"]:
        ar_ids, spec_ids = ([token for event in run[lane] for token in event["ids"]] for lane in ("ar", "blocks"))
        common = next((i for i, (a, b) in enumerate(zip(ar_ids, spec_ids)) if a != b), min(len(ar_ids), len(spec_ids)))
        raise RuntimeError(f"Greedy comparison diverged after {common} common tokens "
                           f'(AR terminal ID {run["ar_terminal_id"]}, SoloSpec terminal ID {run["verifier_terminal_id"]}).')
    args.trace.parent.mkdir(parents=True, exist_ok=True)
    save_replay(run, args.trace)
    if args.gif is not None:
        args.gif.parent.mkdir(parents=True, exist_ok=True)
        render(run, args.gif, font)
    print(run["ar"][-1]["text"] if run["ar"] else "")
    print(f'{len(run["ar"])} identical greedy tokens ({run["stop_reason"]}), {len(run["trees"])} verified trees. '
          f'AR {run["ar_end"]:.2f} s, SoloSpec {run["spec_end"]:.2f} s.')


if __name__ == "__main__":
    main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Run two-pass Nemotron 3.5 Lightning inference on one GPU."""
import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from solospec.rollout import encode_prompt, eos_token_ids

from base import BASE_ID, BASE_REVISION, load_base, load_tokenizer
from drafter import DraftAdapter, WIDTH, verify_pair, PAIR_HASHES
from head import TreeHead

PAIR_ID = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-SoloSpec"
PAIR_REVISION = "f9c7def3ab037179d21803b6bc9315cfd827008f"


@torch.no_grad()
def prefill(base, prefix):
    response = base(input_ids=prefix, use_cache=False, logits_to_keep=1, output_hidden_states=True)
    if len(response.hidden_states) != len(base.model.layers) + 1:
        raise RuntimeError("The base did not return one verifier prefix state per layer.")
    return response.hidden_states, response.logits[0, -1]


def token_row(prefix, tokens):
    return torch.cat((prefix, prefix.new_tensor([tokens])), dim=1)


@torch.no_grad()
def next_logits(base, prefix):
    return base(input_ids=prefix, use_cache=False, logits_to_keep=1).logits[0, -1]


def topk_carry(logits, mask_id, k):
    v, ids = logits.float().topk(k)
    v = v.masked_fill(ids == mask_id, -torch.inf)
    if not torch.isfinite(v).any():
        return v.new_tensor([1]), ids.new_tensor([mask_id])
    return v.softmax(-1), ids


@torch.inference_mode()
def autoregressive(base, prefix, stops, limit):
    tokens = []
    for _ in range(limit):
        token = int(next_logits(base, prefix).argmax())
        tokens.append(token)
        if token in stops:
            break
        prefix = token_row(prefix, [token])
    return tokens


@torch.inference_mode()
def generate(base, adapter, head, prefix, stops, limit):
    result, receipt, carry = [], [], []
    pending = None
    while len(result) < limit:
        states, last = prefill(base, prefix)
        if pending is None:
            pending = int(last.argmax())
        if pending in stops or len(result) + 1 == limit:
            result.append(pending)
            break
        logits, hidden = adapter(base, states, pending, carry)
        if head is None:
            nodes = [pending, *logits.argmax(-1).tolist()]
            parents = list(range(-1, WIDTH - 1))
        else:
            nodes, parents = head.tree(hidden, logits, pending)
        # Verify each distinct root-to-node prefix through the ordinary, LoRA-free causal model.
        paths, target = [], []
        for node, (token, parent) in enumerate(zip(nodes, parents)):
            path = [] if node == 0 else paths[parent]
            paths.append([*path, token])
            target.append(next_logits(base, token_row(prefix, paths[-1])))
        current = 0
        while True:
            result.append(nodes[current])
            if nodes[current] in stops or len(result) >= limit:
                break
            pending = int(target[current].argmax())
            matched = next((i for i, p in enumerate(parents) if p == current and nodes[i] == pending), None)
            if matched is None:
                break
            current = matched
        receipt.append({"tokens": nodes, "parents": parents, "committed": paths[current],
                        "tree_source": "learned" if head is not None else "chain"})
        if result[-1] in stops or len(result) >= limit:
            break
        prefix = token_row(prefix, paths[current])
        carry = []
        children = {p: i for i, p in reversed(list(enumerate(parents)))}
        while current in children:
            current = children[current]
            carry.append(topk_carry(target[current], adapter.mask_id, adapter.settings["carry_top_k"]))
    return result, receipt


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode", required=True)
    generate_cmd = sub.add_parser("generate", help="Greedy inference with the released learned tree or a trained LoRA.")
    generate_cmd.add_argument("--model", default=BASE_ID, help="Public NVFP4 target or its local snapshot.")
    generate_cmd.add_argument("--pair", type=Path, help="Local copy of the public adapter, configuration and head.")
    generate_cmd.add_argument("--max-new-tokens", type=int, default=32)
    generate_cmd.add_argument("--prompt", required=True)
    generate_cmd.add_argument("--trained-adapter", type=Path, help="Load a locally trained adapter for chain verification.")
    generate_cmd.add_argument("--check", action="store_true", help="Compare every output ID, including EOS, with AR.")
    args = cli.parse_args()
    if args.max_new_tokens < 1:
        cli.error("--max-new-tokens must be positive.")

    if args.trained_adapter is not None:
        pair = args.trained_adapter
        for name in ("adapter_config.json", "adapter_model.safetensors", "solospec_config.json"):
            if not (pair / name).is_file():
                cli.error(f"Missing local adapter file: {pair / name}")
        config = json.loads((pair / "adapter_config.json").read_text())
        if config.get("base_model_name_or_path") != BASE_ID or config.get("revision") != BASE_REVISION:
            cli.error("The local adapter names a different target.")
    else:
        pair = args.pair or Path(snapshot_download(PAIR_ID, revision=PAIR_REVISION, allow_patterns=list(PAIR_HASHES)))
        verify_pair(pair)

    torch.manual_seed(1234)
    tokenizer = load_tokenizer(args.model)
    base = load_base(args.model).eval().requires_grad_(False)
    adapter = DraftAdapter.from_dir(base, pair)
    head = None if args.trained_adapter else TreeHead(pair, base.get_input_embeddings())
    prefix = encode_prompt(base, tokenizer, args.prompt)
    stops = eos_token_ids(base, tokenizer)
    tokens, rounds = generate(base, adapter, head, prefix, stops, args.max_new_tokens)
    output = {"text": tokenizer.decode(tokens, skip_special_tokens=True), "token_ids": tokens,
              "terminal_id": tokens[-1] if tokens[-1] in stops else None, "rounds": rounds}
    if args.check:
        ar = autoregressive(base, prefix, stops, args.max_new_tokens)
        if ar != tokens:
            raise RuntimeError(f"Greedy IDs differ: SoloSpec {tokens}, AR {ar}")
        output["greedy_ar_match"] = True
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()

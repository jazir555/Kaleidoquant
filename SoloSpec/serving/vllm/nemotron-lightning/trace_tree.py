# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Trace the learned SoloSpec acceptance callback for one-at-a-time vLLM requests."""

import argparse
from contextlib import ExitStack
from functools import wraps
import json
import os
from pathlib import Path
from unittest.mock import patch


class TraceTreeWorker:
    """Opt-in vLLM worker extension for the pinned Lightning reader."""

    def init_worker_extension(self):
        import torch
        from vllm.models.nemotron_h.nvidia.tree_head import TreeHeadNetwork
        from vllm.v1.worker.gpu.spec_decode.solospec.tree import SoloSpecTreeSpeculator
        from vllm.v1.worker.gpu.spec_decode.tree_utils.acceptor import TreeAcceptor

        path = Path(os.environ["SOLOSPEC_TREE_TRACE"])
        with path.open("a", encoding="utf-8"):
            pass
        score_calls = torch.zeros((), dtype=torch.int64, device="cuda")
        forward = TreeHeadNetwork.forward
        propose = SoloSpecTreeSpeculator.propose
        verify = TreeAcceptor.__call__

        def record(event, batch, **fields):
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"event": event, "requests": list(batch.req_ids), **fields}) + "\n")

        @wraps(forward)
        def counted_forward(network, *args, **kwargs):
            result = forward(network, *args, **kwargs)
            # CUDA graph replay must advance the counter on each scored block.
            score_calls.add_(1)
            return result

        @wraps(propose)
        def traced_propose(speculator, input_batch, *args, **kwargs):
            if torch.cuda.is_current_stream_capturing():
                return propose(speculator, input_batch, *args, **kwargs)
            before = score_calls.item()
            result = propose(speculator, input_batch, *args, **kwargs)
            forwards = score_calls.item() - before
            parents = []
            if forwards and len(input_batch.req_ids) == 1 and speculator.tree is not None:
                parents = speculator.tree.parent[0].tolist()
            record("score", input_batch, forwards=forwards, proposed_parents=parents)
            return result

        @wraps(verify)
        def traced(acceptor, logits, input_batch, draft_logits=None):
            if not input_batch.num_draft_tokens or torch.cuda.is_current_stream_capturing():
                return verify(acceptor, logits, input_batch, draft_logits)
            tree = acceptor.tree
            callback = tree.on_accept
            learned = False

            def observe_accept(*args):
                nonlocal learned
                callback(*args)
                learned = True

            attached = getattr(callback, "__func__", None) is SoloSpecTreeSpeculator._on_accept
            if attached:
                tree.on_accept = observe_accept
            try:
                result = verify(acceptor, logits, input_batch, draft_logits)
            finally:
                if attached:
                    tree.on_accept = callback
            active_nodes = None
            parents = []
            if not input_batch.has_prefill and len(input_batch.req_ids) == 1:
                offsets = input_batch.cu_num_logits
                active_nodes = int((offsets[1] - offsets[0]).item())
                if learned:
                    parents = tree.parent[0, :active_nodes].tolist()
            record("verify", input_batch, prefill=bool(input_batch.has_prefill), learned=learned,
                   active_nodes=active_nodes, parents=parents)
            return result

        with ExitStack() as hooks:
            hooks.enter_context(patch.object(TreeHeadNetwork, "forward", counted_forward))
            hooks.enter_context(patch.object(SoloSpecTreeSpeculator, "propose", traced_propose))
            hooks.enter_context(patch.object(TreeAcceptor, "__call__", traced))
            self._solospec_tree_trace = hooks.pop_all()

    def destroy_worker_extension(self):
        self._solospec_tree_trace.close()


def valid_tree(parents):
    return bool(parents) and parents[0] == -1 and all(
        0 <= parent < child for child, parent in enumerate(parents[1:], start=1)
    )


def summarize(trace, request_id):
    forwards = prefill = decode = learned = proven = branched = 0
    pending = []
    worker_ids = set()
    first_branch = None
    with trace.open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            names = event["requests"]
            matches = {name for name in names if name == request_id or name.startswith(request_id + "-")}
            if not matches or len(names) != 1:
                # Another request can overwrite the worker's shared tree buffer.
                pending.clear()
                if not matches:
                    continue
            worker_ids.update(matches)
            if event["event"] == "score":
                forwards += event["forwards"]
                pending.append(event)
                continue
            if event["event"] != "verify":
                raise ValueError(f"Unexpected trace event {event['event']!r}.")
            score = pending[0] if len(pending) == 1 else {}
            pending.clear()
            if event["prefill"]:
                prefill += 1
                continue
            decode += 1
            learned += int(event["learned"])
            parents = event["parents"]
            active = event.get("active_nodes")
            proposed = score.get("proposed_parents", [])
            # The pinned worker replaces an invalid proposal with a chain.
            # Check the original full proposal, then compare only verified rows.
            if (len(names) == 1 and score.get("requests") == names and score.get("forwards") == 1
                    and event["learned"] and active == len(parents) and valid_tree(proposed)
                    and valid_tree(parents) and parents == proposed[:active]):
                proven += 1
                if len(set(parents[1:])) < len(parents) - 1:
                    branched += 1
                    if first_branch is None:
                        first_branch = parents
    if not decode:
        raise ValueError(f"No speculative decode steps recorded for {request_id} in {trace}.")
    return {
        "request_id": request_id,
        "worker_request_ids": sorted(worker_ids),
        "head_forwards": forwards,
        "prefill_calls_with_drafts": prefill,
        "decode_calls": decode,
        "learned_calls": learned,
        "proven_learned_calls": proven,
        "branched_calls": branched,
        "first_branched_parents": first_branch,
    }


def require_learned(summary, require_branch=False):
    if len(summary["worker_request_ids"]) != 1:
        raise ValueError("Run one completion at a time to trace a single worker request.")
    if summary["proven_learned_calls"] != summary["decode_calls"]:
        raise ValueError(
            "Each decode needs one preceding learned forward, its unchanged active parents, "
            "and the learned acceptance callback. Re-record older traces with this extension."
        )
    if require_branch and not summary["branched_calls"]:
        raise ValueError("No verified learned tree contained two children with the same parent.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True, help="Worker JSONL trace.")
    parser.add_argument("--response", type=Path, required=True, help="Saved /v1/completions JSON response.")
    parser.add_argument("--require-all-learned", action="store_true", help="Check the learned route on every traced decode.")
    parser.add_argument("--require-branch", action="store_true", help="Also require a branch among the verified nodes.")
    args = parser.parse_args()
    response = json.loads(args.response.read_text())
    summary = summarize(args.trace, response["id"])
    print(json.dumps(summary, indent=2))
    if args.require_all_learned or args.require_branch:
        try:
            require_learned(summary, args.require_branch)
        except ValueError as error:
            raise SystemExit(str(error))

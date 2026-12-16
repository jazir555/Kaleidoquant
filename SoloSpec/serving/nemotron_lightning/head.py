# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""PyTorch implementation of the released Lightning scorer. See THIRD-PARTY.txt for the upstream reference."""
import heapq
import itertools
import math
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn import functional as F


def rms(x):
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)


def token_ranks(tokens, candidates):
    matches = tokens[..., None] == candidates[:, None, :]
    rank = torch.where(matches.any(-1), matches.int().argmax(-1), candidates.shape[1])
    return F.one_hot(rank, candidates.shape[1] + 1).float()


class TreeHead:
    def __init__(self, directory, embeddings):
        device = embeddings.weight.device
        self.weights = load_file(str(Path(directory) / "tree_head/model.safetensors"), device=str(device))
        self.embeddings = embeddings
        # The released head has zero coefficients for the Markov input at both insertion points.
        if any(self.weights[key].count_nonzero().item() for key in ("mk_in.weight", "alpha")):
            raise ValueError("This reference supports the released Lightning head with zero Markov coefficients.")

    @torch.no_grad()
    def scores(self, hidden, ids, lp, root):
        """Log probability of each candidate conditioned on each possible parent, including the root."""
        w = self.weights
        d, k = ids.shape
        device = ids.device
        slots = k + 1
        parent = ids.new_full((d, slots), root)
        parent[1:, :k] = ids[:-1]
        # Project just the tokens needed in this block. The production engine caches the full vocabulary.
        def project(x, name):
            return F.linear(rms(x).bfloat16(), w[name].bfloat16()).float()

        emb = self.embeddings(ids)
        child = project(emb, "Wv.weight")
        rank = child.size(-1)
        unary = project(emb, "w.weight").squeeze(-1)
        u = F.layer_norm(project(self.embeddings(parent), "Wu.weight"), (rank,))
        h = F.layer_norm(project(hidden, "Wh.weight"), (rank,))
        absent = (-torch.expm1(lp.logsumexp(-1).clamp_max(0))).clamp_min(1e-6).log()
        previous = F.pad(lp[:-1], (0, 0, 1, 0))
        context = torch.cat((lp, previous, absent[:, None], torch.eye(d, device=device)), -1)
        features = torch.cat((context[:, None].expand(-1, slots, -1),
                              torch.eye(slots, device=device).expand(d, -1, -1),
                              F.pad(previous, (0, 1))[..., None], token_ranks(parent, ids),
                              F.linear(h, w["Wm.weight"])[:, None].expand(-1, slots, -1)), -1)
        mlp = F.linear(F.silu(F.linear(features, w["mlp.0.weight"], w["mlp.0.bias"])),
                       w["mlp.2.weight"], w["mlp.2.bias"])
        logits = (w["log_a"][:, None] + mlp[..., -1]).exp()[..., None] * lp[:, None] + mlp[..., :k] + w["T"]
        neighbor_ranks = torch.cat((token_ranks(ids, F.pad(ids[1:], (0, 0, 0, 1), value=-1)),
                                    token_ranks(ids, F.pad(ids[:-1], (0, 0, 1, 0), value=-1))), -1)
        logits = logits + (unary + neighbor_ranks @ w["q.weight"][0])[:, None]
        logits = logits + w["eq"][:, None, None] * (parent[..., None] == ids[:, None])
        query = u * (w["g"] + F.linear(h, w["M.weight"]))[:, None] + (w["gh"] * h)[:, None]
        logits = logits + torch.einsum("dsr,dkr->dsk", query, child) / math.sqrt(rank)
        none = absent[:, None] + w["bn"][:, None] + mlp[..., k]
        return torch.cat((logits, none[..., None]), -1).log_softmax(-1)[..., :k]

    @torch.no_grad()
    def tree(self, hidden, logits, pending):
        """Grow seven draft nodes by cumulative learned log probability."""
        k = 20
        values = logits.float().masked_fill(~logits.isfinite(), -torch.inf)
        ids = values.argsort(dim=-1, descending=True, stable=True)[:, :k]
        top = values.gather(-1, ids)
        if not top.isfinite().all():
            raise ValueError("The Lightning scorer needs 20 finite candidate logits per draft row.")
        lp = (top.double() - values.double().logsumexp(-1, keepdim=True)).float()
        scores = self.scores(hidden, ids, lp, pending).tolist()
        candidates = ids.tolist()
        # Equal-scoring edges are accepted in the order their parents offered them.
        order = itertools.count()
        edges = [(-score, next(order), 0, j, 0) for j, score in enumerate(scores[0][k])]
        heapq.heapify(edges)
        tokens, parents = [pending], [-1]
        for _ in range(len(candidates)):
            cost, _, depth, slot, parent = heapq.heappop(edges)
            idx = len(tokens)
            tokens.append(candidates[depth][slot])
            parents.append(parent)
            if depth + 1 < len(candidates):
                for j, score in enumerate(scores[depth + 1][slot]):
                    heapq.heappush(edges, (cost - score, next(order), depth + 1, j, idx))
        return tokens, parents

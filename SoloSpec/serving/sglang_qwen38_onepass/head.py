# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Reference LiteTree scorer for packed one-pass Qwen decoding."""

import math

import torch
from torch.nn import functional as F


DEPTH = 31
K = 20
MASK_ID = 248063


def rms_bf16(x):
    inverse_rms = (x.float().square().mean(-1, keepdim=True) + 1e-6).rsqrt()
    return (x.bfloat16() * inverse_rms.bfloat16()).float()


def ranks(tokens, rows):
    equal = tokens[..., None] == rows[:, None, :]
    return torch.where(equal.any(-1), equal.int().argmax(-1), K)


class OnePassScorer:
    def __init__(self, weights, embedding):
        self.weights = weights
        self.embedding = embedding

    @torch.inference_mode()
    def scores(self, ids, lp, none_lp, hidden, live, root):
        """Score aligned draft rows. Each result is indexed by depth, parent slot, child rank."""
        if ids.shape != (DEPTH, K) or lp.shape != ids.shape or hidden.shape != (DEPTH, 5120):
            raise ValueError("Expected 31 draft positions, 20 candidates and 5120 hidden features.")
        if none_lp.shape != (DEPTH,) or live.shape != (DEPTH,):
            raise ValueError("Expected one residual log probability and validity flag per draft row.")
        mode = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision("highest")
            return self._scores(ids.long(), lp.float(), none_lp.float(), hidden, live, root)
        finally:
            torch.set_float32_matmul_precision(mode)

    def _scores(self, ids, lp, none_lp, hidden, live, root):
        w = self.weights
        device = ids.device
        slots = K + 1
        depth = torch.arange(DEPTH, device=device)
        parent_slots = torch.arange(slots, device=device)
        seed_row = torch.full_like(ids[:1], MASK_ID)
        seed_row[0, 0] = root
        previous_ids = torch.cat((seed_row, ids[:-1]))
        previous_lp = F.pad(lp[:-1], (0, 0, 1, 0))
        parents = torch.cat((previous_ids, root.reshape(1, 1).expand(DEPTH, 1)), dim=1)
        parents[0] = root
        parent_logp = F.pad(previous_lp, (0, 1))
        parent_in_row = F.one_hot(ranks(parents, ids), slots).float()
        soft_missing = (1.0 - lp[:, :8].exp().sum(-1)).clamp_min(1e-7).log()
        row_features = torch.cat((lp, previous_lp, soft_missing[:, None], F.one_hot(depth, DEPTH)), dim=1)

        h = rms_bf16(hidden) * ((depth < 16) & live)[:, None]
        projected_h = F.layer_norm(F.linear(h, w["Wh.weight"]), (256,), w["ln_h.weight"], w["ln_h.bias"])
        compressed_h = F.linear(h, w["Wm.weight"])
        features = torch.cat((
            row_features[:, None].expand(-1, slots, -1),
            F.one_hot(parent_slots, slots).expand(DEPTH, -1, -1),
            parent_logp[:, :, None], parent_in_row, compressed_h[:, None].expand(-1, slots, -1),
        ), dim=-1)
        mlp = F.linear(F.silu(F.linear(features, w["mlp1.weight"], w["mlp1.bias"])), w["mlp2.weight"], w["mlp2.bias"])
        e = rms_bf16(self.embedding[ids])
        child = F.linear(e, w["Wv.weight"])
        u = F.layer_norm(F.linear(rms_bf16(self.embedding[parents]), w["Wu.weight"]),
                         (256,), w["ln_u.weight"], w["ln_u.bias"])
        query = u * (w["g"] + F.linear(projected_h, w["M"]))[:, None] + (w["gh"] * projected_h)[:, None]
        similarity = torch.einsum("dsr,dkr->dsk", query, child) / math.sqrt(256)
        next_ids = F.pad(ids[1:], (0, 0, 0, 1), value=-1)
        neighbors = torch.cat((F.one_hot(ranks(ids, previous_ids), slots),
                               F.one_hot(ranks(ids, next_ids), slots)), dim=-1).float()
        unary = F.linear(e, w["w_tok.weight"]).squeeze(-1) + F.linear(neighbors, w["cross.weight"]).squeeze(-1)
        temperature = (w["log_a"][:, None] + mlp[..., -1]).exp()
        logits = lp[:, None] * temperature[..., None] + mlp[..., :K] + w["T"]
        logits = logits + unary[:, None] + w["eq"][:, None, None] * (parents[..., None] == ids[:, None]) + similarity
        residual = none_lp[:, None] + w["bn"][:, None] + mlp[..., K]
        result = torch.cat((logits, residual[..., None]), -1).log_softmax(-1)[..., :K]
        valid_slots = ((depth[:, None] == 0) == (parent_slots[None, :] == K))
        return torch.where(valid_slots[..., None], result, -1e9).contiguous()

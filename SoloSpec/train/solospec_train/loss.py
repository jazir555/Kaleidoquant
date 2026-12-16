# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""The SoloSpec training loss: expected acceptance length (EL) plus a position-decayed cross-entropy.

Both terms use the reachable draft decisions up to and including the first rejection or EOS, within the
remaining generation budget. Position zero is the already-pending token. If it is EOS, or there is room
only for the pending token, the block contributes zero draft loss.

    loss = el_weight * L_EL + ce_weight * L_CE                                (paper Eq. loss; 2.7 and 0.3)

L_EL (paper Eq. el). For one block with active positions k = 1..n, draft distribution q_k and verifier
distribution p_k (both at temperature 1):

    a_k  = sum_v min(q_k(v), p_k(v)) = 1 - TV(q_k, p_k)      probability that position k is accepted
    E[L] = sum_j prod_{k <= j} a_k                           expected number of accepted tokens
    L_EL = mean over blocks of (1 - E[L] / n)

L_CE is the cross-entropy of the draft against the verifier's greedy token. Position j of the block is weighted
by exp(-ce_position_decay * j), so early positions, whose acceptance gates everything after them, count more.
The weighted mean is pooled over all active positions of all blocks.

All inputs are aligned on block positions: index j of every tensor refers to the token at block position j.
"""
import torch
import torch.nn.functional as F


def el_loss(draft_logits, verify_logits, active):
    """L_EL.

    draft_logits, verify_logits: [B, L, V]; active: [B, L] bool, one contiguous run per block.
    """
    rows = active.nonzero(as_tuple=True)
    log_q = F.log_softmax(draft_logits[rows].float(), dim=-1)
    log_p = F.log_softmax(verify_logits[rows].float().detach(), dim=-1)
    accept = torch.logsumexp(torch.minimum(log_q, log_p), dim=-1).exp().clamp(0.0, 1.0)   # a_k

    # Inactive positions are neutral (a = 1) in the running product and are not summed.
    a = torch.ones(active.shape, dtype=accept.dtype, device=accept.device).index_put(rows, accept)
    expected_len = (torch.cumprod(a, dim=1) * active).sum(1)
    n = active.sum(1)
    has_rows = n > 0
    # A block with no reachable draft position contributes neither loss nor gradient.
    return (1.0 - expected_len[has_rows] / n[has_rows]).sum() / has_rows.sum().clamp_min(1)


def ce_loss(draft_logits, targets, active, position_decay):
    """L_CE: draft cross-entropy on the verifier's greedy tokens, weight exp(-decay * j), pooled weighted mean.

    draft_logits: [B, L, V]; targets: [B, L] token ids; active: [B, L] bool.
    """
    rows = active.nonzero(as_tuple=True)
    weights = torch.exp(-position_decay * rows[1].float())
    ce = F.cross_entropy(draft_logits[rows].float(), targets[rows], reduction='none')
    return (ce * weights).sum() / weights.sum().clamp_min(1e-9)

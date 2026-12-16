# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Fused LiteTree scoring and best-first tree construction for Qwen3.8-27B."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _head_scores_kernel(ids, lp, root, none0a, W1_rowT, b1, MHM, hp, g, gh, W1_slotT, w_plp, W1_pinT, W2T, b2, q_nxt, q_prv, log_a, Tlat, Tw,
                        eqw, Tu, Tv, bn, out, D, inv_sqrt_r, NONE_FLOOR: tl.constexpr, MH: tl.constexpr,
                        K: tl.constexpr, NS: tl.constexpr, HID: tl.constexpr, R_: tl.constexpr, NO: tl.constexpr,
                        BS: tl.constexpr, BC: tl.constexpr, BH: tl.constexpr, D_HEAD: tl.constexpr, PREC: tl.constexpr = "ieee"):
    j = tl.program_id(0)
    s = tl.program_id(1) * BS + tl.arange(0, BS)
    c = tl.arange(0, BC)
    smask = s < NS
    cmask = c < K
    none0 = tl.load(none0a + j)
    # A_j = b1 + W1_row^T [lp_j, lp_{j-1}, none0_j, onehot_j, hm_j]; x has 2K + 1 dense inputs then m_h hm inputs
    i0 = tl.arange(0, 64)
    xa = tl.where(i0 < K, tl.load(lp + j * K + i0, mask=i0 < K, other=0.0),
                  tl.where(i0 < 2 * K, tl.load(lp + (j - 1) * K + (i0 - K), mask=(i0 >= K) & (i0 < 2 * K) & (j >= 1), other=0.0),
                           tl.where(i0 == 2 * K, none0, 0.0)))
    ia = tl.where(i0 <= 2 * K, i0, 0)
    im = tl.arange(0, MH)
    xh = tl.load(MHM + j * (R_ + MH) + R_ + im)
    ids_j = tl.load(ids + j * K + c, mask=cmask, other=-1)
    lp_j = tl.load(lp + j * K + c, mask=cmask, other=0.0)
    rt = tl.load(root)
    has_par = (j >= 1) & (s < K)
    ptok = tl.where(has_par, tl.load(ids + (j - 1) * K + s, mask=has_par, other=0), rt)
    plp = tl.where(has_par, tl.load(lp + (j - 1) * K + s, mask=has_par, other=0.0), 0.0)
    eqm = (ptok[:, None] == ids_j[None, :]) & cmask[None, :]                       # [BS, BC]
    pin = tl.min(tl.where(eqm, c[None, :], K), axis=1)                           # [BS]
    # q(cf): rank of ids_j[c] in the next / previous row (absent -> K)
    nmask = cmask & (j + 1 < D)
    ids_n = tl.load(ids + (j + 1) * K + c, mask=nmask, other=-1)
    ids_p = tl.load(ids + (j - 1) * K + c, mask=cmask & (j >= 1), other=-1)
    cc = tl.arange(0, BC)
    en = (ids_j[:, None] == ids_n[None, :]) & nmask[None, :]
    ep = (ids_j[:, None] == ids_p[None, :]) & (cmask & (j >= 1))[None, :]
    rn = tl.min(tl.where(en, cc[None, :], K), axis=1)
    rp = tl.min(tl.where(ep, cc[None, :], K), axis=1)
    qcf = tl.load(q_nxt + rn, mask=cmask, other=0.0) + tl.load(q_prv + rp, mask=cmask, other=0.0)
    # MLP: pre(j, s) = A_j + W1_slot[:, s] + plp * w_plp + W1_pin[:, pin]; o = SiLU(pre) W2^T + b2
    oo = tl.arange(0, BC)
    acc_o = tl.zeros((BS, BC), dtype=tl.float32)
    for h0 in range(0, HID, BH):
        hh = h0 + tl.arange(0, BH)
        a = tl.load(b1 + hh) + tl.load(W1_rowT + (2 * K + 1 + j) * HID + hh)
        wa = tl.load(W1_rowT + ia[:, None] * HID + hh[None, :], mask=(i0 <= 2 * K)[:, None], other=0.0)
        a += tl.sum(xa[:, None] * wa, axis=0)
        wh = tl.load(W1_rowT + (2 * K + 1 + D_HEAD + im[:, None]) * HID + hh[None, :])
        a += tl.sum(xh[:, None] * wh, axis=0)
        ws = tl.load(W1_slotT + s[:, None] * HID + hh[None, :], mask=smask[:, None], other=0.0)
        wp = tl.load(W1_pinT + pin[:, None] * HID + hh[None, :], mask=smask[:, None], other=0.0)
        wl = tl.load(w_plp + hh)
        pre = a[None, :] + ws + plp[:, None] * wl[None, :] + wp
        act = pre * tl.sigmoid(pre)
        w2 = tl.load(W2T + hh[:, None] * NO + oo[None, :], mask=(oo < NO)[None, :], other=0.0)
        acc_o += tl.dot(act, w2, input_precision=PREC)
    acc_o += tl.load(b2 + oo, mask=oo < NO, other=0.0)[None, :]
    t = tl.sum(tl.where(oo[None, :] == K + 1, acc_o, 0.0), axis=1)
    onone = tl.sum(tl.where(oo[None, :] == K, acc_o, 0.0), axis=1)
    # bilinear: Q(s) = Tu[ptok] * (g + Mh)_j + (gh * hp)_j ; qv = Q Tv[ids_j]^T
    acc_q = tl.zeros((BS, BC), dtype=tl.float32)
    for r0 in range(0, R_, BH):
        rr = r0 + tl.arange(0, BH)
        u = tl.load(Tu + ptok[:, None].to(tl.int64) * R_ + rr[None, :], mask=smask[:, None], other=0.0)
        gm = tl.load(g + j * R_ + rr) + tl.load(MHM + j * (R_ + MH) + rr)
        ghv = tl.load(gh + j * R_ + rr) * tl.load(hp + j * R_ + rr)
        q = u * gm[None, :] + ghv[None, :]
        v = tl.load(Tv + ids_j[:, None].to(tl.int64) * R_ + rr[None, :], mask=cmask[:, None], other=0.0)
        acc_q += tl.dot(q, tl.trans(v), input_precision=PREC)
    temp = tl.exp(tl.load(log_a + j) + t)
    tw = tl.load(Tw + ids_j.to(tl.int64), mask=cmask, other=0.0)
    tl_js = tl.load(Tlat + (j * NS + s[:, None]) * K + c[None, :], mask=smask[:, None] & cmask[None, :], other=0.0)
    z = temp[:, None] * lp_j[None, :] + acc_o + tl_js + (tw + qcf)[None, :]
    z += tl.load(eqw + j) * eqm.to(tl.float32)
    z += acc_q * inv_sqrt_r
    zn = none0 + tl.load(bn + j) + onone
    z = tl.where(cmask[None, :], z, -float("inf"))
    m = tl.maximum(tl.max(z, axis=1), zn)
    lse = m + tl.log(tl.sum(tl.exp(z - m[:, None]), axis=1) + tl.exp(zn - m))
    S = z - lse[:, None]
    tl.store(out + (j * NS + s[:, None]) * K + c[None, :], S, mask=smask[:, None] & cmask[None, :])


@triton.jit
def _sq_kernel(x, out, H, BLOCK: tl.constexpr):
    j = tl.program_id(0)
    o = tl.arange(0, BLOCK)
    v = tl.load(x + j * H + o, mask=o < H, other=0.0).to(tl.float32)
    tl.store(out + j * H + o, v * v, mask=o < H)


@triton.jit
def _tail_lse_kernel(x, ms, out, H, lp, none0, K: tl.constexpr, NONE_FLOOR: tl.constexpr, BLOCK: tl.constexpr):
    j = tl.program_id(0)
    o = tl.arange(0, BLOCK)
    v = tl.load(x + j * H + o, mask=o < H, other=0.0).to(tl.float32)
    r = libdevice.rsqrt(tl.load(ms + j) + 1e-5)
    tl.store(out + j * H + o, (v * r).to(tl.bfloat16), mask=o < H)
    # torch.logsumexp(lp[j]) bitwise (max, inf -> 0, exp, 32-lane tl.sum, log, + max) -> served none0 formula
    c = tl.arange(0, 32)
    lv = tl.load(lp + j * K + c, mask=c < K, other=-float("inf"))
    m = tl.max(lv, axis=0)
    m = tl.where(tl.abs(m) == float("inf"), 0.0, m)
    e = tl.where(c < K, libdevice.exp(lv - m), 0.0)
    mass = tl.minimum(libdevice.log(tl.sum(e, axis=0)) + m, 0.0)
    tl.store(none0 + j, tl.log(tl.maximum(-libdevice.expm1(mass), NONE_FLOOR)))


@triton.jit
def _ln_mw_kernel(hraw, hp, MW, MHM, D, R_: tl.constexpr, NCOL: tl.constexpr, BD: tl.constexpr, BN: tl.constexpr,
                  BK: tl.constexpr, PREC: tl.constexpr):
    pid = tl.program_id(0)
    rows = tl.arange(0, BD)
    rm = rows < D
    s1 = tl.zeros((BD,), dtype=tl.float32)
    for k0 in range(0, R_, BK):
        kb = k0 + tl.arange(0, BK)
        s1 += tl.sum(tl.load(hraw + rows[:, None] * R_ + kb[None, :], mask=rm[:, None], other=0.0).to(tl.float32), axis=1)
    mu = s1 / R_
    s2 = tl.zeros((BD,), dtype=tl.float32)
    for k0 in range(0, R_, BK):
        kb = k0 + tl.arange(0, BK)
        xc = tl.load(hraw + rows[:, None] * R_ + kb[None, :], mask=rm[:, None], other=0.0).to(tl.float32) - mu[:, None]
        s2 += tl.sum(xc * xc, axis=1)
    rs = libdevice.rsqrt(s2 / R_ + 1e-5)
    cols = pid * BN + tl.arange(0, BN)
    acc = tl.zeros((BD, BN), dtype=tl.float32)
    for k0 in range(0, R_, BK):
        kb = k0 + tl.arange(0, BK)
        xb = tl.load(hraw + rows[:, None] * R_ + kb[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
        hb = (xb - mu[:, None]) * rs[:, None]
        w = tl.load(MW + kb[:, None] * NCOL + cols[None, :], mask=(cols < NCOL)[None, :], other=0.0)
        acc += tl.dot(hb, w, input_precision=PREC)
        if pid == 0:
            tl.store(hp + rows[:, None] * R_ + kb[None, :], hb, mask=rm[:, None])
    tl.store(MHM + rows[:, None] * NCOL + cols[None, :], acc, mask=rm[:, None] & (cols < NCOL)[None, :])


@triton.jit
def _lattice_sort_kernel(lattice, srank, sscore, K: tl.constexpr, NSLOT: tl.constexpr, BS: tl.constexpr,
                         BC: tl.constexpr, TOP1_LOG_BONUS: tl.constexpr, EDGE_LOG_BONUS: tl.constexpr):
    j = tl.program_id(0)
    s = tl.arange(0, BS)
    c = tl.arange(0, BC)
    m = (s[:, None] < NSLOT) & (c[None, :] < K)
    x = tl.load(lattice + (j * NSLOT + s[:, None]) * K + c[None, :], mask=m, other=-float("inf"))
    x += EDGE_LOG_BONUS
    x += tl.where(c[None, :] == 0, TOP1_LOG_BONUS, 0.0)
    x = tl.where(m, x, -float("inf"))
    i = x.to(tl.int32, bitcast=True)
    o = tl.where(i >= 0, i, i ^ 0x7FFFFFFF).to(tl.int64)
    key = o * 64 + (63 - c[None, :]).to(tl.int64)
    key = tl.sort(key, dim=1, descending=True)
    rk = (63 - (key & 63)).to(tl.int32)
    o2 = (key >> 6).to(tl.int32)
    xs = tl.where(o2 >= 0, o2, o2 ^ 0x7FFFFFFF).to(tl.float32, bitcast=True)
    tl.store(srank + (j * NSLOT + s[:, None]) * K + c[None, :], rk, mask=m)
    tl.store(sscore + (j * NSLOT + s[:, None]) * K + c[None, :], xs, mask=m)


@triton.jit(do_not_specialize=["ROWS"])
def _lattice_tree_lazy_kernel(srank, sscore, token_rows, seed, out_tokens, out_parents, out_depths, ROWS,
                              K: tl.constexpr, NSLOT: tl.constexpr, BUDGET: tl.constexpr, FB: tl.constexpr):
    e = tl.arange(0, FB)
    tl.store(out_tokens, seed)
    tl.store(out_parents, -1)
    tl.store(out_depths, 0)
    r0 = tl.load(srank + (NSLOT - 1) * K)
    s0 = tl.load(sscore + (NSLOT - 1) * K).to(tl.float64)
    root = e == 0
    sc = tl.where(root, s0, -float("inf"))              # entry score (fp64 cumulative of its current child)
    cum = tl.zeros((FB,), dtype=tl.float64)              # entry's parent cumulative (root 0.0: 0.0 + x == x)
    row = tl.zeros((FB,), dtype=tl.int32)                # lattice row of the entry's children
    slot = tl.where(root, NSLOT - 1, 0)
    ptr = tl.zeros((FB,), dtype=tl.int32)
    rk = tl.where(root, r0, 0)
    for node in tl.range(1, BUDGET, num_stages=1):
        mx = tl.max(sc, axis=0)
        off = tl.where(sc == mx, e * K + rk, FB * K + K)
        best = tl.min(off, axis=0)
        w = best // K
        sel = e == w
        rank = best % K
        r_w = tl.sum(tl.where(sel, row, 0), axis=0)
        s_w = tl.sum(tl.where(sel, slot, 0), axis=0)
        p_w = tl.sum(tl.where(sel, ptr, 0), axis=0)
        c_w = tl.sum(tl.where(sel, cum, 0.0), axis=0)
        depth = r_w + 1
        token = tl.load(token_rows + r_w * K + rank)
        tl.store(out_tokens + node, token)
        tl.store(out_parents + node, w)
        tl.store(out_depths + node, depth)
        nxt = p_w + 1
        has_n = nxt < K
        base = (r_w * NSLOT + s_w) * K
        nr = tl.load(srank + base + nxt, mask=has_n, other=0)
        ns = tl.load(sscore + base + nxt, mask=has_n, other=0.0)
        has_c = depth < ROWS
        cbase = (depth * NSLOT + rank) * K
        cr = tl.load(srank + cbase, mask=has_c, other=0)
        cs = tl.load(sscore + cbase, mask=has_c, other=0.0)
        sc = tl.where(sel, tl.where(has_n, c_w + ns.to(tl.float64), -float("inf")), sc)
        rk = tl.where(sel, nr, rk)
        ptr = tl.where(sel, nxt, ptr)
        newe = e == node
        sc = tl.where(newe, tl.where(has_c, mx + cs.to(tl.float64), -float("inf")), sc)
        cum = tl.where(newe, mx, cum)
        row = tl.where(newe, depth, row)
        slot = tl.where(newe, rank, slot)
        ptr = tl.where(newe, 0, ptr)
        rk = tl.where(newe, cr, rk)


def build_tree(scores, ids, seed):
    """Return ordered tokens, parents and depths for the 32-node verification tree."""
    rows, k = ids.shape
    slots = k + 1
    budget = 32
    if (rows, k) != (31, 20) or scores.shape != (rows, slots, k):
        raise ValueError("Expected a 31-row, top-20 score lattice.")
    if scores.device.type != "cuda" or scores.device != ids.device:
        raise ValueError("Tree scores and token IDs must share a CUDA device.")
    if scores.dtype != torch.float32 or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected FP32 scores and integer token IDs.")
    if not isinstance(seed, int):
        raise TypeError("Pass the root token ID as a Python int.")
    scores = scores.contiguous()
    ids = ids.contiguous()
    ranks = torch.empty_like(scores, dtype=torch.int32)
    ordered = torch.empty_like(scores)
    _lattice_sort_kernel[(rows,)](
        scores, ranks, ordered, K=k, NSLOT=slots, BS=32, BC=32,
        TOP1_LOG_BONUS=0.0, EDGE_LOG_BONUS=0.0, num_warps=4,
    )
    tokens = torch.empty(budget, device=ids.device, dtype=torch.int64)
    parents = torch.empty(budget, device=ids.device, dtype=torch.int32)
    depths = torch.empty_like(tokens)
    _lattice_tree_lazy_kernel[(1,)](
        ranks, ordered, ids, seed, tokens, parents, depths,
        ROWS=rows, K=k, NSLOT=slots, BUDGET=budget, FB=32, num_warps=1,
    )
    return tokens, parents, depths

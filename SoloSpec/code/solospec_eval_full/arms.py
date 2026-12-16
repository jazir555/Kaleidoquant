# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""PyTorch reference loops for two-pass SoloSpec and autoregressive decoding.

run_two_pass_verifier_carry  SoloSpec: per block, one draft pass (LoRA on, bidirectional within the block) proposes
                             `width` tokens, one verify pass (LoRA off, causal) accepts the longest correct prefix,
                             and the verifier's top-k distributions of the unverified positions carry over as the soft
                             inputs of the next draft block.
run_arm_ar                   The matched autoregressive baseline: one token per forward of the same model.
"""

from __future__ import annotations
import json
import os
import time
from contextlib import contextmanager
import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache
from torch.nn.attention.bias import causal_lower_right
from transformers.integrations.sdpa_attention import (
    sdpa_attention_forward as transformers_sdpa_attention_forward,
)
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


def solospec_sdpa_attention_forward(
    module,
    query,
    key,
    value,
    attention_mask,
    dropout=0.0,
    scaling=None,
    is_causal=None,
    solospec_draft_bidirectional=False,
    solospec_verify_lower_right_causal=False,
    **kwargs,
):
    """SDPA with mask-free fast paths for the Qwen3.x hybrids (kernel_env flags).

    TWO_PASS_DRAFT_NATIVE_BIDI: in the draft pass every block position sees the whole prefix and the whole block, so
    the full-attention layers drop the all-visible mask and run mask-free, non-causal GQA SDPA.
    TWO_PASS_VERIFY_FLASH_LOWER_RIGHT: the verify pass uses a lower-right causal mask instead of the model-built one.
    Every other call goes to the stock transformers SDPA.
    """
    if not solospec_draft_bidirectional and not solospec_verify_lower_right_causal:
        return transformers_sdpa_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            dropout=dropout,
            scaling=scaling,
            is_causal=is_causal,
            **kwargs,
        )

    sdpa_kwargs = {}
    if getattr(module, "num_key_value_groups", 1) != 1:
        sdpa_kwargs["enable_gqa"] = True
    fast_mask = (
        causal_lower_right(query.shape[2], key.shape[2])
        if solospec_verify_lower_right_causal
        else None
    )
    output = F.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=fast_mask,
        dropout_p=dropout,
        scale=scaling,
        is_causal=False,
        **sdpa_kwargs,
    )
    return output.transpose(1, 2).contiguous(), None

# Stock SDPA ignores the draft and verify attention-mask arguments passed by these loops.
ALL_ATTENTION_FUNCTIONS.register("sdpa", solospec_sdpa_attention_forward)


# Sampled decoding applies top-k before top-p. Set both environment variables before importing this module.
_TOP_P = float(os.environ.get("SAMPLING_TOP_P", "1.0") or 1.0)
_TOP_K = int(os.environ.get("SAMPLING_TOP_K", "0") or 0)

# True while the router uses LoRA for drafting.
DRAFT_LANE = {"draft": False}


class LaneRouter:
    """Switches every PEFT LoRA module between two lanes: "base" (LoRA off: prefill, verify, AR) and "draft" (LoRA on).
    """

    def __init__(self, model):
        self.model = model
        self.mode = "base"
        self._patched = []

    def install(self):
        for module in self.model.modules():
            if not (
                hasattr(module, "base_layer")
                and hasattr(module, "lora_A")
                and "default" in module.lora_A
            ):
                continue
            original = module.forward

            def routed(x, *args, _m=module, _orig=original, **kwargs):
                if self.mode == "base":
                    old = _m._disable_adapters
                    _m._disable_adapters = True
                    try:
                        return _orig(x, *args, **kwargs)
                    finally:
                        _m._disable_adapters = old
                if self.mode == "draft":
                    return _orig(x, *args, **kwargs)
                raise RuntimeError(f"unknown lane routing mode {self.mode}")

            module.forward = routed
            self._patched.append((module, original))
        if not self._patched:
            raise RuntimeError("lane router found no PEFT LoRA modules")
        return len(self._patched)

    @contextmanager
    def use(self, mode):
        old_mode, old_draft = self.mode, DRAFT_LANE["draft"]
        self.mode = mode
        DRAFT_LANE["draft"] = mode == "draft"
        try:
            yield
        finally:
            self.mode = old_mode
            DRAFT_LANE["draft"] = old_draft

def load_prompt(path, category="coding", offset=0):
    rows = []
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            if category in ("all", "*") or row.get("category") == category:
                rows.append(row)
    row = rows[offset]
    if isinstance(row.get("messages"), list):
        # Full conversation prefix (system / multi-turn), rendered in encode_prompt.
        return ("__MESSAGES__" + json.dumps(row["messages"]),
                row.get("id") or row.get("question_id") or f"{category}:{offset}")
    raw = (
        row.get("prompt")
        or row.get("text")
        or row.get("input")
        or row.get("turn")
    )
    if not isinstance(raw, str):
        raise ValueError(f"cannot find prompt text in keys {sorted(row)}")

    left, right = "<|turn>user\n", "<|turn|>"
    if left in raw:
        raw = raw.split(left, 1)[1].split(right, 1)[0]
    return raw, row.get("id") or row.get("question_id") or f"{category}:{offset}"

def make_cache(config):
    if os.environ.get("TWO_PASS_PLAIN_CACHE", "0") == "1":
        # Gemma-4: a config-built cache evicts sliding layers past the window, so per-layer seq lengths diverge and
        # the crop math breaks. A plain DynamicCache keeps every layer; HF still builds the per-layer causal /
        # sliding masks from cache_position.
        return DynamicCache()
    try:
        return DynamicCache(config=config)
    except TypeError:
        return DynamicCache()

_GEMMA_MASK_MIN = torch.finfo(torch.bfloat16).min

def gemma_swa_draft_mask(base, mask, prefix, width):
    """Per-layer draft mask for mixed full/sliding attention (Gemma-4).

    Query positions prefix..prefix+width-1, key positions 0..prefix+width-1; sliding layers additionally block keys
    with |q - k| > sliding_window. Returns the mask unchanged unless TWO_PASS_GEMMA_SWA=1 and the config is mixed.
    """
    if os.environ.get("TWO_PASS_GEMMA_SWA", "0") != "1":
        return mask
    cfg = base.config.get_text_config() if hasattr(base.config, "get_text_config") else base.config
    layer_types = set(getattr(cfg, "layer_types", ()) or ())
    if "full_attention" not in layer_types or "sliding_attention" not in layer_types:
        return mask
    window = int(getattr(cfg, "sliding_window", 0) or 0)
    assert window > 0, "mixed full/sliding config without sliding_window"
    q = torch.arange(prefix, prefix + width, device=mask.device).view(1, width, 1)
    k = torch.arange(prefix + width, device=mask.device).view(1, 1, prefix + width)
    in_window = (q - k).abs() <= window
    sliding = mask.masked_fill(~in_window.unsqueeze(1), _GEMMA_MASK_MIN)
    return {"full_attention": mask, "sliding_attention": sliding}

def commit_verifier_lane(cache, prefix, committed, selected_gdn):
    """Keep the verify pass's KV rows of the committed tokens; set GDN layers to the state after the last of them."""
    end = int(prefix) + int(committed)
    for layer_idx, layer in enumerate(cache.layers):
        keys = getattr(layer, "keys", None)
        values = getattr(layer, "values", None)
        if keys is not None and values is not None:
            layer.keys = keys[:1, :, :end, :].contiguous()
            layer.values = values[:1, :, :end, :].contiguous()
            if getattr(layer, "cumulative_length", None) is not None:
                layer.cumulative_length = end
        if layer_idx in selected_gdn:
            conv, recurrent = selected_gdn[layer_idx]
            layer.conv_states = conv[:1].detach().clone()
            layer.recurrent_states = recurrent[:1].detach().clone()

def snapshot_recurrent_cache(cache):
    snapshot = {}
    for layer_idx, layer in enumerate(cache.layers):
        conv = getattr(layer, "conv_states", None)
        recurrent = getattr(layer, "recurrent_states", None)
        if conv is not None or recurrent is not None:
            snapshot[layer_idx] = (
                conv.detach().clone() if torch.is_tensor(conv) else None,
                recurrent.detach().clone()
                if torch.is_tensor(recurrent) else None,
            )
    return snapshot

def rollback_draft_cache(cache, prefix, recurrent_snapshot):
    """Undo the draft pass: crop its KV rows and restore the recurrent states it advanced."""
    prefix = int(prefix)
    for layer_idx, layer in enumerate(cache.layers):
        keys = getattr(layer, "keys", None)
        values = getattr(layer, "values", None)
        if keys is not None and values is not None:
            layer.keys = keys[:1, :, :prefix, :]
            layer.values = values[:1, :, :prefix, :]
            if getattr(layer, "cumulative_length", None) is not None:
                layer.cumulative_length = prefix
        if layer_idx in recurrent_snapshot:
            conv, recurrent = recurrent_snapshot[layer_idx]
            if conv is not None:
                layer.conv_states = conv
            if recurrent is not None:
                layer.recurrent_states = recurrent

def draft_mask(prefix, width, device):
    """The draft pass's additive mask: every block position sees the whole prefix and the whole block (all zeros)."""
    return torch.zeros((1, 1, width, prefix + width), dtype=torch.bfloat16, device=device)

@torch.inference_mode()
def rebuild_prefix(base, tokens, *, router, return_last_logits=False):
    """Prefill `tokens` (LoRA off) into a fresh cache; returns the cache and the greedy next token."""
    cache = make_cache(base.config)
    # TWO_PASS_PREFILL_CHUNK=N prefills long prefixes in N-token chunks through the cache: same math, bounded
    # attention workspace (a [Q, K] float mask forces the non-flash SDPA kernel).
    _chunk = int(os.environ.get("TWO_PASS_PREFILL_CHUNK", "0") or 0)
    with router.use("base"):
        if _chunk > 0 and tokens.shape[1] > _chunk:
            for _s in range(0, tokens.shape[1], _chunk):
                out = base(input_ids=tokens[:, _s:_s + _chunk], past_key_values=cache,
                           use_cache=True)
        else:
            out = base(input_ids=tokens, past_key_values=cache, use_cache=True)
    last_logits = out.logits[:, -1]
    if return_last_logits:
        return cache, last_logits.argmax(-1), last_logits
    return cache, last_logits.argmax(-1)

@torch.inference_mode()
def sparse_unanchored_carry(logits, mask_id, out_k):
    """Top-k ids and renormalized probabilities of every row (the mask token excluded)."""
    logits = logits.float().clone()
    logits[:, mask_id] = -1e4
    values, ids = torch.topk(logits, k=min(out_k, logits.shape[-1]), dim=-1)
    return ids, torch.softmax(values, dim=-1)

def _truncate_target(probs):
    if _TOP_K <= 0 and _TOP_P >= 1.0:
        return probs
    p = probs.clone()
    if _TOP_K > 0 and _TOP_K < p.shape[-1]:
        kth = torch.topk(p, _TOP_K).values[..., -1]
        p = torch.where(p < kth, torch.zeros_like(p), p)
    if _TOP_P < 1.0:
        order = torch.argsort(p, descending=True)
        sorted_p = p[order]
        cum = torch.cumsum(sorted_p, dim=-1)

        cut = int(torch.searchsorted(cum, torch.tensor(_TOP_P, device=cum.device)))
        cut = max(cut, 0)
        drop = order[cut + 1:]
        p[drop] = 0.0
    total = p.sum()
    return p / total if total > 0 else probs

def _full_q(logits_row, temperature):
    return _truncate_target(
        torch.softmax(logits_row.float() / float(temperature), dim=-1))

def speculative_accept_full(
    proposal, verifier_logits, q_logits, temperature, generator,
):
    """Lossless rejection sampling at T > 0: draft token x ~ q is accepted with probability min(1, p(x) / q(x));
    the first rejection is replaced by a sample of the residual max(p - q, 0). Returns (accepted, bonus token)."""
    n = proposal.shape[0] - 1
    accepted = 0
    for j in range(n):
        p = _truncate_target(
            torch.softmax(verifier_logits[j].float() / temperature, dim=-1))
        q = _full_q(q_logits[j + 1], temperature)
        x = int(proposal[j + 1])
        px, qx = float(p[x]), float(q[x])
        if qx <= 0.0 or torch.rand((), generator=generator, device="cpu").item()\
                < min(1.0, px / qx):
            accepted += 1
            continue
        residual = (p - q.to(p.device)).clamp_min(0)
        total = residual.sum()
        residual = residual / total if total > 0 else p
        bonus = int(torch.multinomial(
            residual.cpu(), 1, generator=generator).item())
        return accepted, bonus
    p = _truncate_target(
        torch.softmax(verifier_logits[n].float() / temperature, dim=-1))
    return accepted, int(torch.multinomial(
        p.cpu(), 1, generator=generator).item())

def carry_embeddings(base, ids, probs):
    """Expected input embedding sum_k p_k E[id_k] of every block row (one-hot rows give the plain embedding)."""
    return (
        base.get_input_embeddings()(ids.unsqueeze(0))
        * probs.unsqueeze(0).unsqueeze(-1).to(base.dtype)
    ).sum(-2)

def shift_drafter_carry(old_ids, old_probs, *, bonus, committed, mask_id):
    """Next block's draft inputs: row 0 = the bonus token, rows 1.. = the old block's rows after the committed ones,
    the rest one-hot mask tokens."""
    next_ids = torch.full_like(old_ids, mask_id)
    next_probs = torch.zeros_like(old_probs)
    next_probs[:, 0] = 1.0
    next_ids[0, 0] = int(bonus)

    available_ids = old_ids[committed + 1 :]
    available_probs = old_probs[committed + 1 :]
    take = min(old_ids.shape[0] - 1, available_ids.shape[0])
    if take:
        next_ids[1 : 1 + take] = available_ids[:take]
        next_probs[1 : 1 + take] = available_probs[:take]
    return next_ids, next_probs

@torch.inference_mode()
def run_two_pass_verifier_carry(
    base, tok, prefix_ids, width, max_new, mask_id, eos_id, out_k, router,
    *, temperature=0.0, seed=1234, suppress_target_mask=True,
):
    """SoloSpec two-pass decoding with the verifier carry (see the module docstring)."""
    _draft_native_bidi = (
        os.environ.get("TWO_PASS_DRAFT_NATIVE_BIDI", "0") == "1"
    )
    _verify_flash_lower_right = (
        os.environ.get("TWO_PASS_VERIFY_FLASH_LOWER_RIGHT", "0") == "1"
    )
    direct_state = os.environ.get("TWO_PASS_ATTN_DIRECT", "0") == "1"
    sampling = bool(temperature and temperature > 0.0)
    generator = (
        torch.Generator(device="cpu").manual_seed(int(seed))
        if sampling else None
    )
    committed_prefix = prefix_ids.clone()
    stop_ids = {eos_id} if isinstance(eos_id, int) else set(eos_id)
    terminal_id = None

    if sampling:
        cache, _, initial_logits = rebuild_prefix(
            base, committed_prefix, router=router,
            return_last_logits=True,
        )
        initial_p = _full_q(initial_logits[0], temperature)
        pending = int(torch.multinomial(
            initial_p.cpu(), 1, generator=generator
        ).item())
    else:
        cache, initial_next = rebuild_prefix(
            base, committed_prefix, router=router
        )
        pending = int(initial_next[0])
    carry_ids = torch.full(
        (width, out_k), mask_id,
        dtype=torch.long, device=prefix_ids.device)
    carry_probs = torch.zeros(
        width, out_k,
        dtype=torch.float32, device=prefix_ids.device)
    carry_probs[:, 0] = 1.0
    carry_ids[0, 0] = pending
    accepts, generated = [], []
    while len(generated) < max_new:
        prefix = int(committed_prefix.shape[1])
        if direct_state:
            draft_cache = cache
        else:
            draft_cache, rebuilt = rebuild_prefix(
                base, committed_prefix, router=router)
            rebuilt_pending = int(rebuilt[0])
            if not sampling and rebuilt_pending != pending:
                pending = rebuilt_pending
        carry_ids[0].fill_(mask_id)
        carry_probs[0].zero_()
        carry_ids[0, 0] = pending
        carry_probs[0, 0] = 1.0
        positions = torch.arange(
            prefix, prefix + width,
            device=prefix_ids.device).view(1, -1)

        # Draft pass: LoRA on, the whole block at once.
        recurrent_snapshot = (
            snapshot_recurrent_cache(cache) if direct_state else None
        )
        with router.use("draft"):
            draft_logits = base(
                inputs_embeds=carry_embeddings(base, carry_ids, carry_probs),
                past_key_values=draft_cache,
                attention_mask=gemma_swa_draft_mask(
                    base, draft_mask(prefix, width, prefix_ids.device), prefix, width),
                position_ids=positions,
                use_cache=direct_state,
                solospec_draft_bidirectional=_draft_native_bidi,
            ).logits[0]
        if direct_state:
            rollback_draft_cache(cache, prefix, recurrent_snapshot)
        draft_logits[:, mask_id] = -1e4

        # Proposal: the pending token, then the draft's greedy (T = 0) or sampled (T > 0) token per row.
        if sampling:
            sampled = [int(pending)]
            for row in range(1, width):
                q_row = _full_q(draft_logits[row], float(temperature))
                sampled.append(int(torch.multinomial(
                    q_row.cpu(), 1, generator=generator).item()))
            proposal = torch.tensor(
                sampled, dtype=torch.long, device=draft_logits.device
            )
        else:
            proposal = draft_logits[:width].argmax(-1)
            proposal[0] = pending

        # Verify pass: LoRA off, causal over the proposal.
        if direct_state:
            verify_cache = cache
        else:
            verify_cache, _ = rebuild_prefix(
                base, committed_prefix, router=router)
        with router.use("base"):
            target_logits = base(
                input_ids=proposal.unsqueeze(0),
                past_key_values=verify_cache,
                attention_mask=None,
                position_ids=positions,
                use_cache=direct_state,
                solospec_verify_lower_right_causal=_verify_flash_lower_right,
            ).logits[0]
        if suppress_target_mask:
            target_logits[:, mask_id] = -1e4
        verifier = target_logits.argmax(-1)

        # Acceptance: the longest correct prefix plus the verifier's bonus token.
        if sampling:
            accepted_tail, bonus = speculative_accept_full(
                proposal, target_logits[:width], draft_logits[:width],
                float(temperature), generator,
            )
        else:
            matches = proposal[1:] == verifier[:width - 1]
            accepted_tail = int(
                matches.to(torch.int64).cumprod(0).sum().item()
            )
            bonus = int(verifier[accepted_tail])
        committed = 1 + accepted_tail
        exact_tokens = proposal[:committed].tolist()
        kept = exact_tokens[:max_new - len(generated)]
        stop_at = next((i for i, token in enumerate(kept) if token in stop_ids), None)
        if stop_at is not None:
            terminal_id = kept[stop_at]
            kept = kept[:stop_at]
        generated.extend(kept)
        accepts.append(len(kept))
        if terminal_id is not None or len(kept) < len(exact_tokens) or len(generated) >= max_new:
            break
        if exact_tokens:
            committed_prefix = torch.cat((
                committed_prefix,
                torch.tensor([exact_tokens], dtype=torch.long, device=prefix_ids.device),
            ), dim=1)
        if direct_state:
            commit_verifier_lane(cache, prefix, committed, {})

        # Carry: the verifier's top-k at each unverified position becomes that position's next draft input.
        raw_ids, raw_probs = sparse_unanchored_carry(
            target_logits, mask_id, out_k)
        src_ids = torch.full_like(raw_ids, mask_id)
        src_probs = torch.zeros_like(raw_probs)
        src_probs[:, 0] = 1.0
        src_ids[1:] = raw_ids[:-1]
        src_probs[1:] = raw_probs[:-1]
        carry_ids, carry_probs = shift_drafter_carry(
            src_ids, src_probs, bonus=bonus,
            committed=committed, mask_id=mask_id)
        pending = bonus

    return {
        'layout': "two_pass_verifier_carry",
        'temperature': float(temperature),
        'sample_seed': int(seed),
        'width': width,
        'generated_tokens': len(generated),
        'terminal_id': terminal_id,
        'accepted_tokens': sum(accepts),
        'blocks': len(accepts),
        'acceptance_length': sum(accepts) / max(len(accepts), 1),
        # tokens committed per block (pending + accepted)
        'accepts': [int(a) for a in accepts],
        'generated_ids': generated,
        'generated_text': tok.decode(generated, skip_special_tokens=False),
    }

@torch.inference_mode()
def run_arm_ar(
    base, tok, prefix_ids, max_new, eos_id, router, *, temperature=0.0,
    seed=1234,
):
    """Decode one token per forward pass with the adapter disabled.

    At positive temperature, `_full_q` applies the same top-k and top-p filters as the two-pass verifier.
    """
    sampling = bool(temperature and temperature > 0.0)
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    stop_ids = {eos_id} if isinstance(eos_id, int) else set(eos_id)
    if sampling:
        cache, nxt, initial_logits = rebuild_prefix(
            base, prefix_ids, router=router,
            return_last_logits=True,
        )
        cur = int(torch.multinomial(
            _full_q(initial_logits[0], temperature).cpu(), 1, generator=generator).item())
    else:
        cache, nxt = rebuild_prefix(base, prefix_ids, router=router)
        cur = int(nxt[0])
    device = prefix_ids.device
    pos = int(prefix_ids.shape[1])
    generated, step_times = [], []
    while len(generated) < max_new:
        generated.append(cur)
        if cur in stop_ids:
            break
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with router.use("base"):
            out = base(
                input_ids=torch.tensor([[cur]], dtype=torch.long, device=device),
                past_key_values=cache,
                position_ids=torch.tensor([[pos]], dtype=torch.long, device=device),
                use_cache=True,
            )
        torch.cuda.synchronize()
        step_times.append(time.perf_counter() - t0)
        if sampling:
            cur = int(torch.multinomial(
                _full_q(out.logits[0, -1], temperature).cpu(), 1, generator=generator).item())
        else:
            cur = int(out.logits[0, -1].argmax())
        pos += 1
    ms = 1000.0 * sum(step_times) / max(len(step_times), 1)
    return {
        "layout": "autoregressive",
        "width": 1,
        "generated_tokens": len(generated),
        "accepted_tokens": len(generated),
        "blocks": len(generated),
        "acceptance_length": 1.0,
        "ar_ms_per_token": ms,
        "temperature": float(temperature),
        "sample_seed": int(seed),
        "generated_ids": generated,
        "generated_text": tok.decode(generated, skip_special_tokens=False),
    }

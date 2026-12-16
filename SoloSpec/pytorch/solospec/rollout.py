# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""A single-slot two-pass rollout for chain decoding."""

from dataclasses import dataclass

import torch


def eos_token_ids(model, tokenizer):
    """Use the generation policy of the active base, including all configured EOS IDs."""
    ids = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if ids is None:
        ids = tokenizer.eos_token_id
    if isinstance(ids, int):
        return frozenset([ids])
    return frozenset(ids or ())


def split_at_eos(ids, stop_ids):
    """Return the visible prefix and the first terminal ID inside this token budget."""
    for index, token in enumerate(ids):
        if token in stop_ids:
            return ids[:index], token
    return ids, None


def encode_prompt(model, tokenizer, prompt):
    text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    tokens = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
    return tokens.to(model.get_input_embeddings().weight.device)


@dataclass
class Block:
    draft: torch.Tensor
    verifier: torch.Tensor
    proposal: torch.Tensor
    accepted: int
    bonus: int
    emitted: list[int]


def blocks(model, tokenizer, prefix, width, max_new_tokens, *, on_eos=None,
           mask_token='<|fim_pad|>', draft_mask=None, prefix_cache=None):
    """Yield one proposal, its verifier logits, and the verified output token IDs per round.

    Each new prefix is built from
    committed token IDs. Recomputing its base state keeps speculative Gated DeltaNet
    recurrence and KV entries separate from the next round's verified prefix.

    Families can supply their mask token, a function that builds per-layer draft masks,
    and a factory for a fresh prefix cache. The default uses the Qwen mask and cache.
    """
    mask_id = tokenizer.convert_tokens_to_ids(mask_token)
    if tokenizer.convert_ids_to_tokens(mask_id) != mask_token:
        raise ValueError(f'the tokenizer must provide {mask_token}')
    stop_ids = eos_token_ids(model, tokenizer)
    device = prefix.device
    topk = 8
    ids = torch.full((1, width, topk), mask_id, device=device)
    weights = torch.zeros_like(ids, dtype=torch.float32)
    weights[:, :, 0] = 1
    pending = None
    generated = 0

    while generated < max_new_tokens:
        with torch.no_grad(), model.disable_adapter():
            cache_args = {'past_key_values': prefix_cache()} if prefix_cache else {}
            prefill = model(input_ids=prefix, use_cache=True, logits_to_keep=1, **cache_args)
            if pending is None:
                pending = int(prefill.logits[0, -1].argmax())
            if pending in stop_ids:
                if on_eos is not None:
                    on_eos(pending)
                return
            ids[:, 0, 0] = pending
            embed = model.get_input_embeddings()
            inputs = (embed(ids) * weights.unsqueeze(-1).to(embed.weight.dtype)).sum(-2)

        # An all-visible additive mask lets every draft query attend to the entire block.
        mask = inputs.new_zeros((1, 1, width, prefix.size(1) + width))
        if draft_mask is not None:
            mask = draft_mask(model, mask, prefix.size(1), width)
        draft = model(inputs_embeds=inputs, past_key_values=prefill.past_key_values,
                      attention_mask=mask, use_cache=True).logits
        draft[..., mask_id] = -1e4
        proposal = draft.detach().argmax(-1)
        proposal[:, 0] = pending

        with torch.no_grad(), model.disable_adapter():
            verifier = model(input_ids=torch.cat([prefix, proposal], dim=1),
                             logits_to_keep=width, use_cache=False).logits
        # Verifier row j predicts the next position j+1. Row zero of the proposal
        # was already produced by the base model (either prefill or the last bonus).
        greedy = verifier.argmax(-1)
        accepted = int((proposal[:, 1:] == greedy[:, :-1]).int().cumprod(1).sum())
        pending = int(greedy[0, accepted])
        count = 1 + accepted
        remaining = max_new_tokens - generated
        emitted, terminal = split_at_eos(proposal[0, :min(count, remaining)].tolist(), stop_ids)
        if terminal is None and count < remaining and pending in stop_ids:
            terminal = pending
        if terminal is not None and on_eos is not None:
            on_eos(terminal)
        yield Block(draft, verifier, proposal, accepted, pending, emitted)
        generated += len(emitted)
        if terminal is not None or generated >= max_new_tokens:
            return
        prefix = torch.cat([prefix, proposal[:, :count]], dim=1)

        # Shift the unverified tail's predictions into the next block, using masks
        # wherever the previous verifier has no prediction at that position.
        ids.fill_(mask_id)
        weights.zero_()
        weights[:, :, 0] = 1
        carry_length = width - count - 1
        if carry_length > 0:
            logits = verifier[:, count:width - 1].float().clone()
            logits[..., mask_id] = -float("inf")
            values, indices = logits.topk(topk, dim=-1)
            ids[:, 1:1 + carry_length] = indices
            weights[:, 1:1 + carry_length] = torch.softmax(values, dim=-1)

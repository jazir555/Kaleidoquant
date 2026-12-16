# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""The model-family interface: everything model-specific that the trainer touches.

The trainer (train.py) never reaches into the model. It asks the family, and the defaults below serve a dense
decoder with plain causal attention and a KV cache (Qwen3). A family that differs overrides only those hooks:

    hook                    feature it serves                                       default here
    lora_target_modules     which linear layers carry the draft LoRA                (set by each family)
    mask_token              the token the draft pass puts on not-yet-known positions (set by each family)
    stop_token              the token that ends a reply                             the tokenizer's eos token
    render_prompt           chat template and the thinking switch                   enable_thinking template kwarg
    draft_attention_mask    the draft's block-bidirectional mask; sliding-window    one mask for every layer
                            layers (Gemma SWA) need their own mask
    make_cache              per-slot state that survives between blocks              SlotCache (KV rows only)
    draft_state             undo whatever the draft pass wrote into that state      drop the draft's KV rows
                            (recurrent state of GDN / Mamba layers must be restored)
    verify_state            capture what commit needs from the verify pass          nothing
                            (GDN / Mamba: the recurrent state after every block row)
    commit                  keep the state of the accepted tokens only              keep their KV rows
    draft_routing           MoE expert routing used by the draft pass               the model's own routing
                            (block-shared experts)
"""
import contextlib

import torch
from transformers import DynamicCache


class SlotCache:
    """KV cache of every slot's committed tokens: one batch row per slot.

    The storage is right-aligned: each slot's newest committed token is in the last column, so the next block is
    appended at the same columns for all slots. `valid[s, t]` marks the columns that hold committed tokens of slot s;
    left padding and rejected block rows are invalid, hidden by the attention masks and removed by `compact`.
    """

    def __init__(self, n_slots, device):
        self.kv = DynamicCache()
        self.valid = torch.zeros(n_slots, 0, dtype=torch.bool, device=device)

    @property
    def length(self):
        return self.valid.shape[1]

    def positions(self, block_len):
        """Rotary positions of the next block: each slot's committed length + 0 .. block_len-1."""
        return self.valid.sum(1, keepdim=True) + torch.arange(block_len, device=self.valid.device)

    def insert(self, slot, prompt_kv, row, length):
        """Put one prefilled prompt (row `row` of `prompt_kv`, `length` tokens) into `slot`, right-aligned."""
        if length > self.length:
            self._left_pad(length - self.length, prompt_kv)
        start = self.length - length
        for layer, src in zip(self.kv.layers, prompt_kv.layers):
            layer.keys[slot, :, start:] = src.keys[row, :, :length]
            layer.values[slot, :, start:] = src.values[row, :, :length]
        self.valid[slot] = False
        self.valid[slot, start:] = True

    def _left_pad(self, pad, like):
        """Grow the storage on the left by `pad` empty columns; the first call creates the layers like `like`'s."""
        n_slots = self.valid.shape[0]
        if not self.kv.layers:
            for i, src in enumerate(like.layers):
                empty = src.keys.new_zeros(n_slots, src.keys.shape[1], 0, src.keys.shape[3])
                self.kv.update(empty, empty.clone(), i)
        for layer in self.kv.layers:
            zeros = layer.keys.new_zeros(n_slots, layer.keys.shape[1], pad, layer.keys.shape[3])
            layer.keys = torch.cat([zeros, layer.keys], dim=2)
            layer.values = torch.cat([zeros, layer.values], dim=2)
        self.valid = torch.cat([self.valid.new_zeros(n_slots, pad), self.valid], dim=1)

    def keep_block_rows(self, n_keep):
        """The verify pass appended one block per slot; the first n_keep[s] rows of slot s are now committed."""
        block_len = self.kv.get_seq_length() - self.length
        rows = torch.arange(block_len, device=self.valid.device)
        self.valid = torch.cat([self.valid, rows < n_keep.unsqueeze(1)], dim=1)

    def compact(self):
        """Drop rejected rows and surplus padding: gather each slot's valid columns, right-aligned."""
        n_valid = self.valid.sum(1)
        new_len = int(n_valid.max())
        # A stable sort puts each slot's invalid columns first and its valid ones last, both in their original order.
        source = torch.argsort(self.valid.int(), dim=1, stable=True)[:, -new_len:]
        for layer in self.kv.layers:
            index = source[:, None, :, None].expand(-1, layer.keys.shape[1], -1, layer.keys.shape[3])
            layer.keys = layer.keys.gather(2, index)
            layer.values = layer.values.gather(2, index)
        self.valid = torch.arange(new_len, device=self.valid.device) >= (new_len - n_valid).unsqueeze(1)


class ModelFamily:
    """Defaults for a dense decoder with plain causal attention; subclasses set the first two names below."""

    lora_target_modules: list    # leaf module names that get the LoRA, or one regex over full module names (PEFT)
    mask_token: str              # token string used for unknown draft positions
    stop_token: str = None       # token string that ends a reply; None: the tokenizer's eos token

    def __init__(self, tokenizer, model_config):
        self.mask_id = tokenizer.convert_tokens_to_ids(self.mask_token)
        self.eos_id = tokenizer.convert_tokens_to_ids(self.stop_token) if self.stop_token else tokenizer.eos_token_id

    def render_prompt(self, tokenizer, messages, thinking):
        """Prompt token ids for a conversation, ending where the model's reply starts. `thinking` turns the
        reasoning trace on or off (families whose switch is not the `enable_thinking` template kwarg override this)."""
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=thinking)
        return tokenizer.encode(text, add_special_tokens=False)

    def draft_attention_mask(self, cache, block_len):
        """Additive [slots, 1, block, prefix + block] mask of the draft pass: every block position sees the slot's
        committed prefix and the whole block (bidirectional). Families with sliding-window layers (Gemma SWA) return
        one mask per layer type instead."""
        visible = torch.cat([cache.valid, cache.valid.new_ones(cache.valid.shape[0], block_len)], dim=1)
        dtype = cache.kv.layers[0].keys.dtype
        mask = torch.zeros(visible.shape, dtype=dtype, device=visible.device)
        mask.masked_fill_(~visible, float('-inf'))
        return mask[:, None, None, :].expand(-1, 1, block_len, -1)

    def make_cache(self, n_slots, device):
        """The per-slot state carried between blocks. Recurrent families extend SlotCache with their states."""
        return SlotCache(n_slots, device)

    @contextlib.contextmanager
    def draft_state(self, cache):
        """Around the draft pass: the draft must leave the cache as it found it. Attention layers append their
        block rows, which are cropped away; recurrent layers (GDN, Mamba) would snapshot and restore their state."""
        length = cache.length
        yield
        cache.kv.crop(length)

    def verify_state(self, cache):
        """Around the verify pass: capture what `commit` needs. Attention rows are kept in the cache as they are;
        recurrent families capture the state after every block row here."""
        return contextlib.nullcontext()

    def commit(self, cache, n_keep):
        """After acceptance: keep the state of the first n_keep[s] verified rows of each slot, drop the rest."""
        cache.keep_block_rows(n_keep)
        cache.compact()

    def draft_routing(self, model):
        """MoE routing for the draft pass (block-shared experts route a whole block through the same experts).
        Dense models and native routing need nothing."""
        return contextlib.nullcontext()

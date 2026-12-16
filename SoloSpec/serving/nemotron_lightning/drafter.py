# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Eager eight-row Lightning drafter over a frozen, causal verifier prefix."""
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

PAIR_HASHES = {
    "adapter_config.json": "95add979173f61b5517c2dcdd32f5787cc48efbf97daa3551892531214d550c8",
    "adapter_model.safetensors": "9790ef6b8ccc42b70e22ef8f7564dc792d60cba3aa5123636eecfca91353f891",
    "tree_head/model.safetensors": "d1725e29e3c245a0f58fe89258920977f3fe2176bed3f71bc6d07a9bc0010afd",
    "solospec_config.json": "170fb03e745aadddc46a6779d034a288874d38927b8702bcfbc8f47867fde69c",
}
PROJECTIONS = {"attention": ("q_proj", "k_proj", "v_proj", "o_proj"), "mamba": ("in_proj", "out_proj")}
WIDTH = 8


def verify_pair(directory, names=PAIR_HASHES):
    directory = Path(directory)
    for name in names:
        if not (directory / name).is_file():
            raise FileNotFoundError(f"Missing Lightning release file: {directory / name}")
    for name in names:
        with (directory / name).open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != PAIR_HASHES[name]:
                raise ValueError(f"{name} differs from the released Lightning pair.")


class LoRA(nn.Module):
    def __init__(self, linear, rank, scale):
        super().__init__()
        self.a = nn.Parameter(torch.empty(rank, linear.in_features, device=linear.weight.device))
        self.b = nn.Parameter(torch.zeros(linear.out_features, rank, device=linear.weight.device))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.scale = scale

    def add_to_draft(self, module, inputs, result):
        suffix = inputs[0][..., -WIDTH:, :]
        delta = F.linear(F.linear(suffix.float(), self.a), self.b) * self.scale
        return torch.cat((result[..., :-WIDTH, :], result[..., -WIDTH:, :] + delta.to(result.dtype)), dim=-2)


def shared_moe(mixer, hidden, cfg):
    logits = mixer.gate(hidden).float()
    bias = mixer.gate.e_score_correction_bias.float()
    probs = logits.sigmoid()
    row_weights = logits.new_tensor(cfg["moe_shared_row_weights"])
    score = (probs * (row_weights / row_weights.sum())[:, None]).sum(0) + bias
    reserved = cfg["moe_shared_reserved"]
    bonus = torch.zeros_like(score)
    for priority in reversed(range(len(reserved))):
        row, count = reserved[priority]
        own = (probs[row] + bias).argsort(descending=True, stable=True)[:count]
        bonus[own] = 100.0 * (len(reserved) - priority)
    selected = (score + bonus).argsort(descending=True, stable=True)[:cfg["moe_top_k"]]
    ids = selected.expand(hidden.size(1), -1)
    weights = (F.logsigmoid(logits.gather(1, ids)) * cfg["moe_shared_weight_power"]).softmax(-1)
    routed = mixer.experts(mixer.fc1_latent_proj(hidden[0]), ids, weights * mixer.routed_scaling_factor)
    return mixer.fc2_latent_proj(routed).unsqueeze(0) + mixer.shared_experts(hidden)


class DraftAdapter(nn.Module):
    def __init__(self, base, settings, peft_config, weights=None):
        super().__init__()
        self.settings = settings
        self.peft_config = dict(peft_config)
        self.skipped = {int(name.split(".")[-1]) for name in settings["skip_layers"]}
        self.projections = nn.ModuleDict()
        self.by_layer = {}
        self.mask_id = settings["mask_token_id"]
        rank = peft_config["r"]
        if len(base.model.layers) != 52 or len(self.skipped) != 12 or settings["moe_routing"] != "shared":
            raise ValueError("Expected the two-pass Lightning draft configuration.")
        loaded = load_file(str(weights)) if weights else None
        if loaded is not None:
            seen = set()
        for i, layer in enumerate(base.model.layers):
            for name in PROJECTIONS.get(layer.block_type, ()):
                key = f"{i}_{name}"
                part = LoRA(getattr(layer.mixer, name), rank, peft_config["lora_alpha"] / rank)
                prefix = f"base_model.model.model.layers.{i}.mixer.{name}"
                if loaded is not None:
                    with torch.no_grad():
                        for tensor, label in ((part.a, "A"), (part.b, "B")):
                            full = f"{prefix}.lora_{label}.weight"
                            tensor.copy_(loaded[full])
                            seen.add(full)
                part.requires_grad_(i not in self.skipped)
                self.projections[key] = part
                self.by_layer.setdefault(i, []).append((name, key, prefix))
        if loaded is not None and seen != set(loaded):
            raise ValueError("The PEFT file has unexpected projection tensors.")

    @classmethod
    def from_dir(cls, base, directory):
        folder = Path(directory)
        return cls(base, json.loads((folder / "solospec_config.json").read_text()),
                   json.loads((folder / "adapter_config.json").read_text()), folder / "adapter_model.safetensors")

    def save(self, directory):
        directory.mkdir()
        weights = {}
        for entries in self.by_layer.values():
            for name, key, prefix in entries:
                part = self.projections[key]
                weights[f"{prefix}.lora_A.weight"] = part.a.detach().cpu().contiguous()
                weights[f"{prefix}.lora_B.weight"] = part.b.detach().cpu().contiguous()
        save_file(weights, str(directory / "adapter_model.safetensors"), metadata={"format": "pt"})
        (directory / "adapter_config.json").write_text(json.dumps(self.peft_config, indent=2) + "\n")
        config = {k: v for k, v in self.settings.items() if not k.startswith("litetree_")}
        config["block_size"] = WIDTH
        (directory / "solospec_config.json").write_text(json.dumps(config, indent=2) + "\n")

    def forward(self, base, prefix_states, pending, carry):
        embedding = base.get_input_embeddings()
        device = embedding.weight.device
        inputs = embedding.weight[self.mask_id].expand(WIDTH, -1).clone()
        inputs[0] = embedding.weight[pending]
        for row, distribution in enumerate(carry, start=1):
            values, ids = distribution
            inputs[row] = (embedding(ids) * values[:, None].to(inputs.dtype)).sum(0)
        draft = inputs.unsqueeze(0)
        prefix_len = prefix_states[0].shape[1]
        total = prefix_len + WIDTH
        positions = torch.arange(total, device=device).unsqueeze(0)
        mask = torch.full((total, total), torch.finfo(draft.dtype).min, device=device, dtype=draft.dtype).triu(1)
        mask[-WIDTH:] = 0
        for i, layer in enumerate(base.model.layers):
            if i in self.skipped:
                continue
            if layer.block_type == "moe":
                draft = draft + shared_moe(layer.mixer, layer.norm(draft), self.settings)
                continue
            full = torch.cat((prefix_states[i], draft), dim=1)
            with ExitStack() as hooks:
                for name, key, _ in self.by_layer.get(i, []):
                    projection = getattr(layer.mixer, name)
                    hooks.enter_context(projection.register_forward_hook(self.projections[key].add_to_draft))
                if layer.block_type == "mamba":
                    mixed = layer.mixer.torch_forward(layer.norm(full))
                    draft = draft + mixed[:, -WIDTH:]
                else:
                    draft = layer(full, attention_mask=mask[None, None], position_ids=positions)[:, -WIDTH:]
        hidden = base.model.norm_f(draft)[0, 1:]
        logits = base.lm_head(hidden).float()
        logits = logits.index_fill(-1, torch.tensor([self.mask_id], device=device), torch.finfo(logits.dtype).min)
        return logits, hidden

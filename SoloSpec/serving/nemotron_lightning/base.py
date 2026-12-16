# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Load the public Lightning target as a frozen, BF16 Transformers Nemotron-H.

The reference expands the weight formats in the public ModelOpt checkpoint.
An indexed BF16 snapshot with the original or Transformers tensor names is
also supported. Activation and KV-cache computations use the model dtype.
"""
from contextlib import ExitStack
import json
from pathlib import Path
import re

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoTokenizer, GenerationConfig, NemotronHConfig, NemotronHForCausalLM


BASE_ID = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4"
BASE_REVISION = "cc84af2fe71647d87f4486c064f320e1e7535243"
# E2M1 encodes the sign in bit 3, including for zero.
_E2M1 = (0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.)
_FUSED_EXPERT = re.compile(r"^(.*\.mixer\.experts)\.(up_proj|down_proj)$")


def model_directory(model=BASE_ID, *, revision=BASE_REVISION):
    path = Path(model).expanduser()
    if path.is_dir():
        return path.resolve()
    return Path(snapshot_download(
        repo_id=str(model), revision=revision,
        allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.model", "*.txt"],
    ))


def load_tokenizer(model=BASE_ID, *, revision=BASE_REVISION):
    """Use the frozen target's chat template, vocabulary and stop tokens."""
    path = Path(model).expanduser()
    if path.is_dir():
        return AutoTokenizer.from_pretrained(path)
    return AutoTokenizer.from_pretrained(str(model), revision=revision)


class _Checkpoint:
    """Keep one memory map per shard and take tensors from the public index."""

    def __init__(self, directory, stack):
        self.directory = directory
        self.index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
        self.stack = stack
        self.shards = {}
        self.read = set()

    def tensor(self, name):
        shard = self.index[name]
        if shard not in self.shards:
            self.shards[shard] = self.stack.enter_context(safe_open(self.directory / shard, framework="pt"))
        self.read.add(name)
        return self.shards[shard].get_tensor(name)


def _fill_weight(destination, checkpoint, source_name, levels):
    source = checkpoint.tensor(source_name)
    stem = source_name.removesuffix(".weight")
    if stem + ".weight_scale_2" in checkpoint.index:
        scale = checkpoint.tensor(stem + ".weight_scale")
        global_scale = checkpoint.tensor(stem + ".weight_scale_2").to(destination.device, torch.float32)
        if (source.dtype != torch.uint8 or source.ndim != 2 or global_scale.numel() != 1
                or tuple(destination.shape) != (source.shape[0], source.shape[1] * 2)
                or tuple(scale.shape) != (source.shape[0], destination.shape[1] // 16)):
            raise ValueError(f"Unsupported NVFP4 tensor layout for {source_name}")
        # Each byte stores the even input column in its low nibble. Bound the
        # floating-point and lookup temporaries for the large vocabulary matrix.
        for start in range(0, source.shape[0], 2048):
            rows = slice(start, start + 2048)
            packed = source[rows].to(destination.device)
            indices = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(packed.shape[0], -1, 16)
            factor = scale[rows].to(destination.device, torch.float32) * global_scale
            expanded = levels[indices.long()] * factor.unsqueeze(-1)
            destination[rows].copy_(expanded.flatten(1).to(torch.bfloat16))
    elif stem + ".weight_scale" in checkpoint.index:
        scale = checkpoint.tensor(stem + ".weight_scale")
        if scale.numel() != 1 or source.dtype != torch.float8_e4m3fn or source.shape != destination.shape:
            raise ValueError(f"Unsupported FP8 tensor layout for {source_name}")
        value = source.to(destination.device, torch.float32) * scale.to(destination.device, torch.float32)
        destination.copy_(value.to(torch.bfloat16))
    else:
        if source.shape != destination.shape or not source.is_floating_point():
            raise ValueError(f"{source_name}: expected floating-point tensor of shape {tuple(destination.shape)}")
        destination.copy_(source)


@torch.no_grad()
def load_base(model=BASE_ID, *, revision=BASE_REVISION, device="cuda", dtype=torch.bfloat16):
    """Load one frozen base for both draft and verify, from a Hub ID or local directory.

    The public NVFP4 checkpoint stores one pair of matrices per routed expert.
    Transformers 5.8.1 stores all experts of a layer in two stacked parameters.
    Each source matrix is expanded directly into its destination slice.
    """
    if dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("Use torch.bfloat16 or torch.float32 for the Lightning reference.")
    directory = model_directory(model, revision=revision)
    raw_config = json.loads((directory / "config.json").read_text())
    if raw_config.get("model_type") != "nemotron_h" or raw_config.get("hidden_size") != 2688:
        raise ValueError("Expected the Nemotron 3.5 Lightning 30B-A3B model configuration.")
    raw_config.pop("quantization_config", None)
    config = NemotronHConfig.from_dict(raw_config)
    config._attn_implementation = "sdpa"
    config._experts_implementation = "eager"
    # Use Transformers' PyTorch Mamba implementation for an offline reference.
    config.use_mamba_kernels = False
    with torch.device("meta"):
        net = NemotronHForCausalLM(config).to(dtype=dtype)
    net.to_empty(device=device)
    # The checkpoint keeps both router probabilities and score correction in FP32.
    for block in net.model.layers:
        if block.block_type == "moe":
            block.mixer.gate.float()
    levels = torch.tensor(_E2M1, dtype=torch.float32, device=device)
    with ExitStack() as stack:
        checkpoint = _Checkpoint(directory, stack)
        source_prefix = "backbone." if "backbone.embeddings.weight" in checkpoint.index else "model."
        for name, tensor in net.state_dict(keep_vars=True).items():
            source_name = source_prefix + name.removeprefix("model.") if name.startswith("model.") else name
            if source_name in checkpoint.index:
                _fill_weight(tensor, checkpoint, source_name, levels)
                continue
            expert = _FUSED_EXPERT.fullmatch(source_name)
            if expert is None:
                raise ValueError(f"Missing target tensor {source_name} in {directory}")
            for number, matrix in enumerate(tensor.unbind()):
                key = f"{expert[1]}.{number}.{expert[2]}.weight"
                if key not in checkpoint.index:
                    raise ValueError(f"Missing expert tensor {key} in {directory}")
                _fill_weight(matrix, checkpoint, key, levels)
        extra = [
            name for name in checkpoint.index.keys() - checkpoint.read
            if not name.startswith("mtp.") and not name.endswith((".input_scale", ".k_scale", ".v_scale"))
        ]
        if extra:
            raise ValueError(f"Unexpected target tensor names: {sorted(extra)[:5]}")
    if (directory / "generation_config.json").exists():
        net.generation_config = GenerationConfig.from_pretrained(directory)
    return net.eval().requires_grad_(False)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Resolve a single local PEFT adapter from a directory or an immutable Hub snapshot."""

from pathlib import Path

import torch
from huggingface_hub import constants, snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import ADAPTER_ID, LITETREE_REVISION, model_revision


def resolve_adapter(source, revision=None):
    path = Path(source).expanduser()
    if path.is_dir():
        return path
    if path.is_absolute() or str(source).startswith(("./", "../", "~")):
        raise FileNotFoundError(f"Adapter directory does not exist: {path}")
    # Older PEFT releases pass retired arguments to the Hub client when loading an ID directly.
    if revision is None and str(source) == ADAPTER_ID:
        revision = LITETREE_REVISION
    return Path(snapshot_download(str(source), revision=revision, local_files_only=constants.HF_HUB_OFFLINE,
                                  allow_patterns=["adapter_config.json", "adapter_model*"]))


def load_model(model_id, adapter_id, dtype=torch.bfloat16, *, revision=None, adapter_revision=None):
    revision = model_revision(model_id, revision)
    adapter_path = resolve_adapter(adapter_id, adapter_revision)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    base = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, torch_dtype=dtype,
                                                attn_implementation="sdpa", device_map="cuda")
    model = PeftModel.from_pretrained(base, str(adapter_path)).eval()
    # Only cast LoRA. Transformers keeps selected base parameters and rotary buffers in FP32.
    for module in model.modules():
        if hasattr(module, "lora_A") and hasattr(module, "lora_B"):
            module.lora_A.to(dtype=dtype)
            module.lora_B.to(dtype=dtype)
    return model, tokenizer

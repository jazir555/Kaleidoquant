# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Supported model families, keyed by the `model_type` of the Hugging Face config."""
from .qwen3 import Qwen3

FAMILIES = {'qwen3': Qwen3}


def family_for(model_config, tokenizer):
    model_type = model_config.model_type
    if model_type not in FAMILIES:
        raise ValueError(f'Expected a dense Qwen3 base model, got model_type={model_type!r}')
    return FAMILIES[model_type](tokenizer, model_config)

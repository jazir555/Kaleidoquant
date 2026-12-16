# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Qwen3 dense models (Qwen3-0.6B ... Qwen3-32B): plain causal attention, so every ModelFamily default applies."""
from .base import ModelFamily


class Qwen3(ModelFamily):
    lora_target_modules = ['q_proj', 'k_proj', 'v_proj', 'o_proj']
    mask_token = '<|fim_pad|>'   # an existing, otherwise unused special token

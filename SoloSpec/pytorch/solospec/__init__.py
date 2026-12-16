# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

from pathlib import Path


BASE_ID = "Qwen/Qwen3.8-27B"
BASE_REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
ADAPTER_ID = "nvidia/Qwen3.8-27B-SoloSpec"
LITETREE_REVISION = "2e1c77c5e46b2553cb15bafde6ea8a33852eb879"


def model_revision(model, revision=None):
    """Pin the reference BF16 base when loading it from the Hub."""
    if revision is None and model == BASE_ID and not Path(model).is_dir():
        return BASE_REVISION
    return revision

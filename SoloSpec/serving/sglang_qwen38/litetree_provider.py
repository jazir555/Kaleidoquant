# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""SGLang's CUDA-graph provider for the Qwen3.8-27B SoloSpec LiteTree head."""

import json
import os
import sys
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pytorch"))
from solospec.litetree_head import load_scorer


@torch.inference_mode()
def make_provider(model_runner, k, nslot, rows, device):
    if (k, nslot, rows) != (20, 21, 31):
        raise ValueError(f"LiteTree expects (20 candidates, 21 slots, 31 rows), got {(k, nslot, rows)}.")
    model = Path(model_runner.server_args.model_path)
    index = json.loads((model / "model.safetensors.index.json").read_text())
    key = "model.language_model.embed_tokens.weight"
    shard = model / index["weight_map"][key]
    with safe_open(str(shard), framework="pt", device="cpu") as weights:
        scorer = load_scorer(Path(os.environ["LORA"]), weights.get_tensor(key), device)
    scorer.k = k
    scorer.needs_hidden = True

    # Initialize the head's kernels and cuBLAS handles before SGLang captures the graph.
    ids = torch.arange(k, device=device).expand(rows, k).contiguous()
    log_p = torch.full((rows, k), -4.0, dtype=torch.float32, device=device)
    root = torch.zeros(1, dtype=torch.long, device=device)
    hidden = torch.zeros((rows, 5120), dtype=torch.bfloat16, device=device)
    for _ in range(3):
        scorer.scores(ids, log_p, root, hidden)
    torch.cuda.synchronize(device)
    return scorer

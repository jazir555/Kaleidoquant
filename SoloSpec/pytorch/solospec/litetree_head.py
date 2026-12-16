# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Load the matched two-pass Qwen3.8-27B adapter and learned LiteTree scorer."""

import hashlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
import triton
from huggingface_hub import constants, snapshot_download
from safetensors.torch import load_file

from . import ADAPTER_ID, LITETREE_REVISION
from .litetree_kernels import _head_scores_kernel, _ln_mw_kernel, _sq_kernel, _tail_lse_kernel


ADAPTER_SHA256 = "a8c07111557f60dbfb6fa4e1bece2b190c51642e7afb17a08d4fa15d354b4036"
HEAD_SHA256 = "7d72bf77a43307689bc143a4146c797711ee59ba44f6830c8f2e330d83b8a43f"
EMBEDDING_SHA256 = "a158f24c6ad72736067768b4255e70a384e2e931f601b12f853e98ce83ec6bbe"
PAIR_FILES = ("adapter_config.json", "adapter_model.safetensors", "litetree/config.json", "litetree/head.safetensors")
HEAD_CONFIG = dict(d_embed=5120, depth=31, K=20, r=512, d_h=5120, hid=512, m_h=32, drop=0.5, drop_h=0.1)


def file_sha256(path):
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_pair(source, revision=None):
    """Resolve a local weight directory or Hub snapshot and verify the matched artifacts."""
    path = Path(source).expanduser()
    if path.is_dir():
        if revision is not None:
            raise ValueError("Use --revision with a Hugging Face repository ID.")
    elif path.is_absolute() or str(source).startswith(("./", "../", "~")):
        raise FileNotFoundError(f"Pair directory does not exist: {path}")
    else:
        if revision is None and str(source) == ADAPTER_ID:
            revision = LITETREE_REVISION
        path = Path(snapshot_download(str(source), revision=revision, local_files_only=constants.HF_HUB_OFFLINE,
                                      allow_patterns=list(PAIR_FILES)))
    for name in PAIR_FILES:
        if not (path / name).is_file():
            raise FileNotFoundError(f"The matched adapter snapshot is missing {name}.")
    for name, expected in (("adapter_model.safetensors", ADAPTER_SHA256), ("litetree/head.safetensors", HEAD_SHA256),
                           ("adapter_config.json", "614342c0c09ffa0d1c029a15606735abc4a1e4472df92ec05c638af7c3242b9c")):
        if file_sha256(path / name) != expected:
            raise ValueError(f"{name} does not match the Qwen3.8-27B LiteTree checkpoint.")
    cfg = json.loads((path / "adapter_config.json").read_text())
    if cfg.get("r") != 128 or cfg.get("peft_type") != "LORA" or cfg.get("lora_alpha") != 256:
        raise ValueError("Expected the paired rank-128 LoRA configuration.")
    if json.loads((path / "litetree/config.json").read_text()) != HEAD_CONFIG:
        raise ValueError("Unexpected LiteTree head configuration.")
    return path


def _check_embedding(embedding):
    if tuple(embedding.shape) != (248320, 5120) or embedding.dtype != torch.bfloat16:
        raise ValueError("The LiteTree head expects the BF16 Qwen3.8-27B input embedding.")
    digest = hashlib.sha256()
    for chunk in embedding.detach().split(8192):
        raw = chunk.contiguous().view(torch.uint8).cpu().numpy()
        digest.update(memoryview(raw).cast("B"))
    if digest.hexdigest() != EMBEDDING_SHA256:
        raise ValueError("The input embedding does not match this learned LiteTree head.")


def _project_vocab(embedding, state, device):
    tables = [torch.empty((embedding.shape[0], n), device=device, dtype=torch.float32) for n in (1, 512, 512)]
    for start in range(0, embedding.shape[0], 16384):
        stop = min(start + 16384, embedding.shape[0])
        rows = embedding[start:stop].to(device=device, dtype=torch.float32)
        rows = rows * torch.rsqrt(rows.pow(2).mean(-1, keepdim=True) + 1e-5)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            unary = F.linear(rows, state["w.weight"]).float()
            child = F.linear(rows, state["Wv.weight"]).float()
            parent = F.linear(rows, state["Wu.weight"]).float()
        tables[0][start:stop] = unary
        tables[1][start:stop] = child
        tables[2][start:stop] = F.layer_norm(parent, (512,))
    return tables[0][:, 0].contiguous(), tables[1], tables[2]


class LiteTreeScorer:
    """Score top-20 children for each position and predecessor slot on a CUDA device."""

    @torch.no_grad()
    def __init__(self, state, embedding, device):
        state = {key: value.to(device=device, dtype=torch.float32) for key, value in state.items()}
        self.unary, self.child, self.parent = _project_vocab(embedding, state, device)
        # Input order of the trained first layer: row context, parent slot, parent
        # log-probability, parent rank in the current row, hidden-state features.
        context, slot, log_p, rank, hidden = state["mlp.0.weight"].split((72, 21, 1, 21, 32), dim=1)
        self.row_weight = torch.cat((context, hidden), dim=1).T.contiguous()
        self.slot_weight = slot.T.contiguous()
        self.parent_log_p = log_p.flatten().contiguous()
        self.parent_rank = rank.T.contiguous()
        self.second_weight = state["mlp.2.weight"].T.contiguous()
        self.hidden_weight = state["Wh.weight"].to(torch.bfloat16).contiguous()
        self.mix = torch.cat((state["M.weight"], state["Wm.weight"]), dim=0).T.contiguous()
        self.next_rank, self.previous_rank = state["q.weight"][0].split(21)
        self.state = state
        # This scorer is single-stream. Buffers and returned scores are reused on the next call.
        self.square = torch.empty((31, 5120), device=device, dtype=torch.float32)
        self.norm = torch.empty_like(self.square, dtype=torch.bfloat16)
        self.none = torch.empty(31, device=device, dtype=torch.float32)
        self.projected = torch.empty((31, 512), device=device, dtype=torch.float32)
        self.mixed = torch.empty((31, 544), device=device, dtype=torch.float32)
        self.result = torch.empty((31, 21, 20), device=device, dtype=torch.float32)

    @torch.no_grad()
    def scores(self, ids, lp, root, hidden):
        if ids.shape != (31, 20) or lp.shape != ids.shape or hidden.shape != (31, 5120) or root.numel() != 1:
            raise ValueError("Expected 31 draft rows, 20 candidates, one root and a 5120-wide hidden state.")
        if any(x.device != self.result.device for x in (ids, lp, root, hidden)):
            raise ValueError("Scorer and draft inputs must share a CUDA device.")
        ids = ids.long().contiguous()
        lp = lp.float().contiguous()
        hidden = hidden.contiguous()
        _sq_kernel[(31,)](hidden, self.square, 5120, BLOCK=8192, num_warps=8)
        mean_square = self.square.mean(-1)
        _tail_lse_kernel[(31,)](
            hidden, mean_square, self.norm, 5120, lp, self.none, K=20, NONE_FLOOR=1e-6, BLOCK=8192, num_warps=8,
        )
        raw = F.linear(self.norm, self.hidden_weight)
        _ln_mw_kernel[(triton.cdiv(544, 16),)](
            raw, self.projected, self.mix, self.mixed, 31, R_=512, NCOL=544, BD=32, BN=16, BK=64,
            PREC="tf32x3", num_warps=4,
        )
        w = self.state
        _head_scores_kernel[(31, 2)](
            ids, lp, root.reshape(1).long(), self.none, self.row_weight, w["mlp.0.bias"], self.mixed,
            self.projected, w["g"], w["gh"], self.slot_weight, self.parent_log_p, self.parent_rank,
            self.second_weight, w["mlp.2.bias"], self.next_rank, self.previous_rank,
            w["log_a"], w["T"], self.unary, w["eq"], self.parent, self.child, w["bn"], self.result,
            31, 1.0 / math.sqrt(512), NONE_FLOOR=1e-6, MH=32, K=20, NS=21, HID=512, R_=512,
            NO=22, BS=16, BC=32, BH=64, D_HEAD=31, PREC="tf32x3", num_warps=4,
        )
        return self.result


def load_scorer(pair, embedding, device=None):
    """Bind a verified snapshot to the frozen target embedding and prepare the fused kernels."""
    device = torch.device(device) if device is not None else embedding.device
    if device.type != "cuda":
        raise ValueError("The fused Qwen3.8-27B LiteTree example requires a CUDA device.")
    _check_embedding(embedding)
    state = load_file(str(Path(pair) / "litetree/head.safetensors"), device="cpu")
    return LiteTreeScorer(state, embedding, device)

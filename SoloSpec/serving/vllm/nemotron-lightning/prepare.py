# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Prepare the released layer-pruned Lightning SoloSpec adapter for vLLM."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

ADAPTER_SHA256 = "9790ef6b8ccc42b70e22ef8f7564dc792d60cba3aa5123636eecfca91353f891"
PEFT_CONFIG_SHA256 = "95add979173f61b5517c2dcdd32f5787cc48efbf97daa3551892531214d550c8"
HEAD_SHA256 = "d1725e29e3c245a0f58fe89258920977f3fe2176bed3f71bc6d07a9bc0010afd"
SOLOSPEC_CONFIG_SHA256 = "170fb03e745aadddc46a6779d034a288874d38927b8702bcfbc8f47867fde69c"


def copy_verified(source: Path, destination: Path, expected: str) -> None:
    if not source.is_file():
        raise FileNotFoundError(f"Missing {source}. Download the pinned Lightning adapter revision.")
    shutil.copyfile(source, destination)
    with destination.open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"{source.name} has SHA-256 {actual}. Expected {expected}.")


def prepare(adapter: Path, output: Path, chain: bool = False) -> None:
    if output.exists():
        raise FileExistsError(f"Choose a new output directory. {output} already exists.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "adapter"
        staged.mkdir()
        copy_verified(adapter / "adapter_config.json", staged / "adapter_config.json", PEFT_CONFIG_SHA256)
        copy_verified(adapter / "adapter_model.safetensors", staged / "adapter_model.safetensors", ADAPTER_SHA256)
        config = staged / "solospec_config.json"
        copy_verified(adapter / config.name, config, SOLOSPEC_CONFIG_SHA256)
        if chain:
            settings = {k: v for k, v in json.loads(config.read_text()).items() if not k.startswith("litetree_")}
            config.write_text(json.dumps(settings, indent=2) + "\n")
        else:
            head = Path("tree_head") / "model.safetensors"
            (staged / head.parent).mkdir()
            copy_verified(adapter / head, staged / head, HEAD_SHA256)
        os.rename(staged, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True, help="Directory downloaded from Hugging Face.")
    parser.add_argument("--output", type=Path, required=True, help="New, self-contained vLLM adapter directory.")
    parser.add_argument("--chain", action="store_true", help="Use the linear drafter without the learned tree head.")
    args = parser.parse_args()
    prepare(args.adapter, args.output, args.chain)

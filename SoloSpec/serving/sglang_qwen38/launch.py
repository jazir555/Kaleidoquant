# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Serve Qwen3.8-27B SoloSpec on one GB200."""

import argparse
import hashlib
import os
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCHEDULER_SHA256 = "d3e3e8b1028e23e8ce71fe0d7b2caef60eafd30060ed0fd5f4c60f556e036042"
TARGET = "nvidia/Qwen3.8-27B-NVFP4"
TARGET_REVISION = "482ca0f3832238542f8f5295dde86b5f22711d80"
TARGET_SHA256 = {
    "config.json": "71fa01bb64de20971045cd82a82c0ebb25a54e1b0a3f09ef23cf5479e9c54df8",
    "model.safetensors.index.json": "7aa103a2582b7d26631988de33dea19e8a308ee9c239e8e14feb374af30905e2",
    "generation_config.json": "8a3a817a9d330f6f9e62f048fe62a48594946c4a5c4cb314a8011316d5094986",
    "chat_template.jinja": "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041",
    "tokenizer.json": "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
    "tokenizer_config.json": "e5d078b00e6c1223b32444db8c1001dc71d86ceef8ee706b5bf084c3a43a1f9c",
    "merges.txt": "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d",
    "vocab.json": "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003",
    "model-00001-of-00003.safetensors": "7d0fd155118901373eb0fd13ed3aae68f95be747bc205be72ebc41739c25ee80",
    "model-00002-of-00003.safetensors": "98a7e9486baa860c792c9463a770cb9d017696bdd17606300a5b9334149f4c27",
    "model-00003-of-00003.safetensors": "0506ad35dc21469708e7813bd76c592cef08bd0317b4a1fe899745ebe2435271",
}


def main():
    sys.path.insert(0, str(HERE.parents[1]))
    from serving.sglang_qwen38.request_runtime import verify_request_runtime

    sys.path.insert(0, str(HERE.parents[1] / "pytorch"))
    from solospec import ADAPTER_ID

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", default=ADAPTER_ID, help=f"Local checkpoint folder or Hub repo ID (default: {ADAPTER_ID}).")
    parser.add_argument("--revision", help="Hugging Face revision for --pair.")
    parser.add_argument("--model-dir", type=Path, help=f"Use a local snapshot of {TARGET} at {TARGET_REVISION}.")
    parser.add_argument("--runtime", type=Path, default=HERE / "runtime", help="Directory built by setup.sh.")
    parser.add_argument("--output", type=Path, required=True, help="Directory for the server configuration and round log.")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--port", type=int, default=30000)
    args = parser.parse_args()
    if args.gpu < 0 or not 1 <= args.port <= 65525:
        parser.error("Use a nonnegative GPU index and a port between 1 and 65525.")

    runtime = args.runtime.expanduser().resolve()
    sglang = runtime / "sglang"
    flashinfer = runtime / "flashinfer_0615"
    setup = shlex.join(["bash", str(HERE / "setup.sh"), str(runtime)])
    if not (sglang / "python/sglang/srt/dllm/tree_lattice.py").is_file() or not (flashinfer / "flashinfer").is_dir():
        parser.error(f"Incomplete Qwen3.8-27B runtime at {runtime}. Run {setup} before starting this server.")
    scheduler = sglang / "python/sglang/srt/dllm/mixin/scheduler.py"
    if not scheduler.is_file() or hashlib.sha256(scheduler.read_bytes()).hexdigest() != SCHEDULER_SHA256:
        parser.error(f"Expected the corrected block-stop scheduler at {scheduler}. Run {setup} and relaunch.")
    verify_request_runtime(sglang / "python/sglang/srt", "qwen-two-pass", setup)

    from huggingface_hub import constants, snapshot_download
    from solospec.litetree_head import file_sha256, resolve_pair

    pair = resolve_pair(args.pair, args.revision).resolve()
    model = args.model_dir or Path(
        snapshot_download(TARGET, revision=TARGET_REVISION, local_files_only=constants.HF_HUB_OFFLINE)
    )
    model = model.expanduser().resolve()
    for name, expected in TARGET_SHA256.items():
        if not (model / name).is_file() or file_sha256(model / name) != expected:
            parser.error(f"{name} does not match {TARGET}@{TARGET_REVISION} in {model}.")

    output = args.output.expanduser().resolve()
    launcher = HERE / "_launch_server.sh"
    env = {
        **os.environ, "SGLANG": str(sglang), "FLASHINFER_DIR": str(flashinfer),
        "MODEL": str(model), "LORA": str(pair), "GPU": str(args.gpu), "PORT": str(args.port),
        "PYTHON": sys.executable, "OUT_DIR": str(output), "CONFIG": str(output / "solospec_config.yaml"),
        "STATS_FILE": str(output / "stats.jsonl"),
        "SGLANG_DLLM_TREE_LATTICE": f"file:{HERE / 'litetree_provider.py'}",
        "SGLANG_DLLM_TREE_LATTICE_K": "20", "SGLANG_DLLM_TREE_LATTICE_BUILDER": "lazy",
        "SGLANG_DLLM_STASH_HEAD_INPUT": "1", "SGLANG_DLLM_HEDGE": "1", "SGLANG_DLLM_HEDGE_W": "0.5",
        "SGLANG_DLLM_HEDGE_SAMPLER_ONLY": "0", "SGLANG_DLLM_NATIVE_DEVICE_MASK": "1",
        "SGLANG_DLLM_TREE_DRAFT_BRIDGE_CAPTURE": "1", "SGLANG_DLLM_TREE_T1_TARGET_SAMPLE_BRIDGE": "1",
        "SGLANG_DLLM_TREE_T1_TARGET_SAMPLE_DEVICE_PIPELINE": "1", "SGLANG_DLLM_TREE_DEVICE_BUILD": "1",
        "SGLANG_DLLM_TREE_DEVICE_BEST_FIRST": "1", "SGLANG_DLLM_TREE": "1",
        "SGLANG_DLLM_DRAFT_NVFP4_LMHEAD": "0", "SGLANG_DLLM_DRAFT_NVFP4_MODELOPT_FP8": "1",
        "BLOCK_SIZE": "32", "TREE_DRAFT_BL": "32", "TREE_BRANCH_K": "8", "OUT_K": "8",
        "CARRY_SOURCE": "verify", "CARRY_TEMPERATURE": "1.0",
    }
    os.execve("/bin/bash", ["bash", str(launcher)], env)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))

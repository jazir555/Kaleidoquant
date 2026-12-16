# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Serve one-pass Qwen3.8-27B SoloSpec with local weights on one GB200."""

import argparse
import hashlib
import json
import os
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from serving.sglang_qwen38.launch import TARGET, TARGET_REVISION, TARGET_SHA256
from serving.sglang_qwen38.request_runtime import verify_request_runtime


PAIR_FILES = {
    "adapter_config.json": "76e88668a2737fdf0f177db4e0ea89c604520877a5e61d59fb47df13bdc8ae95",
    "adapter_model.safetensors": "e5dae222e361f380cd86f2d2daa5503652e2a3fe312017b5749352c268615808",
    "head.safetensors": "5e268afdacd3527f3634ac97f4f7dff45c94cb427e74477fe23b780e21fe7748",
    "head_config.json": "f9cdd277dfce88659ef5e7bb7668d34530b32ebffadfff5da57204f278f66d86",
}
RUNTIME_FILES = {
    "dllm/mixin/scheduler.py": "59d2f1b18852ad0bf4f5769cfdf2b08719192f0192bd1d9db07a96bd2371b68a",
    "layers/attention/linear/gdn_backend.py": "e2b6281c1db2e75cf9c162bf6bdd86117e9fa07a45a6e365dc607f790a5cd0e1",
    "dllm/algorithm/linear_spec.py": "7850190915891ea2db3732ad2a69c365837de512374144ca1c0c5db90ea8dd3d",
    "model_executor/forward_batch_info.py": "847cf194ec316e6b6baa9e8cdf6cfb4fbe479a9ec219ff63e30c323ba8877a07",
    "layers/logits_processor.py": "72b1aafa87bbc7dcf8027d8c10b9ad4aa910af37708b9b7a67df2e63330051ab",
    "models/qwen3_5_dllm.py": "456b59d0061bdd954a264017dd1ce27d8ebdb507c5e25ea933acdc411231c06e",
}


def verify(directory, hashes, source):
    for name, expected in hashes.items():
        path = directory / name
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"{path} does not match {source}.")


def resolve_pair(source):
    pair = Path(source).expanduser()
    if not pair.is_dir():
        raise FileNotFoundError(f"Local adapter and head directory does not exist: {pair}")
    if (pair / "one-pass").is_dir():
        pair = pair / "one-pass"
    verify(pair, PAIR_FILES, "the expected local adapter and head")
    return pair.resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=Path, required=True, help="Local directory containing the matching adapter and LiteTree head.")
    parser.add_argument("--model-dir", type=Path, help=f"Local snapshot of {TARGET}@{TARGET_REVISION}.")
    parser.add_argument("--runtime", type=Path, default=HERE / "runtime", help="Directory built by setup.sh --qwen-onepass.")
    parser.add_argument("--output", type=Path, required=True, help="Write the server configuration and per-request trace here.")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--port", type=int, default=30000)
    args = parser.parse_args()
    if args.gpu < 0 or not 1 <= args.port <= 65535:
        parser.error("Use a nonnegative GPU index and a port between 1 and 65535.")

    runtime = args.runtime.expanduser().resolve()
    python = runtime / "sglang/python"
    flashinfer = runtime / "flashinfer_0615"
    shared = HERE.parent / "sglang_qwen38"
    setup = shlex.join(["bash", str(shared / "setup.sh"), "--qwen-onepass", str(runtime)])
    if not (flashinfer / "flashinfer").is_dir():
        parser.error(f"FlashInfer is missing from {runtime}. Run {setup}.")
    verify(python / "sglang/srt", RUNTIME_FILES, f"the one-pass SGLang build from {setup}")
    verify_request_runtime(python / "sglang/srt", "qwen-one-pass", setup)
    pair = resolve_pair(args.pair)

    from huggingface_hub import constants, snapshot_download

    model = args.model_dir or Path(snapshot_download(TARGET, revision=TARGET_REVISION, local_files_only=constants.HF_HUB_OFFLINE))
    model = model.expanduser().resolve()
    verify(model, TARGET_SHA256, f"{TARGET}@{TARGET_REVISION}")
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = output / "onepass_config.json"
    config.write_text(json.dumps({
        "qwen_onepass_litetree": True, "block_size": 64, "mask_id": 248063, "causal_context": True,
        "lora_path": str(pair), "lora_mode": "draft_only", "stats_file": str(output / "stats.jsonl"),
        "out_k": 8, "rolling_canvas_width": 32, "rolling_duplicate_lora_pending": True,
        "rolling_isolated_gdn": True, "rolling_split_attention": False, "rolling_carry_policy": "draft_soft",
        "rolling_tree_enabled": True, "rolling_tree_draft_length": 32, "rolling_tree_branch_k": 20,
        "rolling_tree_preserve_spine": False, "rolling_tree_exact_lse": True,
        "rolling_one_pass_startup": True, "rolling_cuda_graph": False, "official_ngram": False,
    }, indent=2) + "\n")

    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (HERE, shared / "runtime_overrides", flashinfer, python))),
               CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               SGLANG_ENABLE_JIT_DEEPGEMM="0", SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK="1",
               CPATH=os.pathsep.join(filter(None, ("/usr/include/python3.12", os.environ.get("CPATH")))),
               SGLANG_DLLM_QWEN_REFERENCE_PREFILL_CONV="1", SGLANG_DLLM_QWEN_REFERENCE_RMSNORM="1",
               SGLANG_DLLM_QWEN_REFERENCE_GATING="1", SGLANG_DLLM_QWEN_REFERENCE_GATED_RMSNORM="1",
               SGLANG_Q36_DLLM_EXTEND_ON_DECODE_BACKEND="1", SGLANG_DLLM_ROLLING_CANVAS="1", SGLANG_DLLM_TREE="0", SGLANG_DLLM_CARRY="0",
               SGLANG_DLLM_ROLLING_FACTORS_ONLY="1", SGLANG_DLLM_LORA_DISABLE_MMAP="1",
               SGLANG_DLLM_ROLLING_LORA_TARGETS="all", SGLANG_DLLM_TREE_DEVICE_BUILD="1",
               SGLANG_DLLM_TREE_DEVICE_BEST_FIRST="1", SGLANG_DLLM_ROLLING_PHYSICAL_TREE_GDN="0",
               SGLANG_DLLM_ROLLING_BATCHED_GDN="1", SGLANG_DLLM_GDN_CONTIGUOUS_DUPLICATE_INDICES="1",
               SGLANG_DLLM_GDN_DEDUP_PREFIX="1", SGLANG_DLLM_TREE_ACCEPT_GATHER_KV="0",
               SGLANG_DLLM_DENSE_LINEAR_CONV_WINDOW="1", SGLANG_DLLM_FRONT_COMMIT_IDS="1",
               SGLANG_DLLM_STASH_HEAD_INPUT="1", SGLANG_DLLM_DETERMINISTIC_SAMPLING="1", SOLOSPEC_QWEN_ONEPASS="1")
    command = [sys.executable, "-u", "-m", "sglang.launch_server", "--model-path", str(model),
               "--json-model-override-args", json.dumps({"architectures": ["Qwen3_5DllmForCausalLM"]}),
               "--tp-size", "1", "--trust-remote-code", "--random-seed", "1234",
               "--mem-fraction-static", "0.78", "--attention-backend", "triton",
               "--prefill-attention-backend", "triton", "--decode-attention-backend", "triton",
               "--fp4-gemm-backend", "flashinfer_cutedsl", "--linear-attn-decode-backend", "flashinfer",
               "--linear-attn-prefill-backend", "triton", "--mamba-ssm-dtype", "bfloat16",
               "--max-running-requests", "1", "--chunked-prefill-size", "8192", "--sampling-backend", "flashinfer",
               "--disable-flashinfer-autotune", "--disable-cuda-graph", "--max-mamba-cache-size", "1", "--disable-radix-cache", "--page-size", "1",
               "--disable-overlap-schedule", "--weight-loader-disable-mmap", "--dllm-algorithm", "LinearSpec",
               "--dllm-algorithm-config", str(config), "--no-dllm-fdfo", "--host", "127.0.0.1", "--port", str(args.port)]
    os.execve(sys.executable, command, env)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(str(error))

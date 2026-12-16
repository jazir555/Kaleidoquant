# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Check the pinned SGLang request and sampling code used by the public launchers."""
import hashlib


def verify_request_runtime(srt_dir, profile, setup):
    tokenizer_manager = {
        "qwen-two-pass": "c33441a04c9537c18b06d4d0fbd4931739ee763fa12d81d36cee5d60cb427c17",
        "qwen-one-pass": "eb96ae91f7cb868d29a2a614babf47de84bcc1f95dd07344ad0b35fa92bd6ccc",
        "gemma": "167b8bc329bb2e7925e67c31f32b0f7fb61b3191dee32790d16a1457b7310e9c",
    }
    files = {
        "entrypoints/http_server.py": "505accbf9f2c07ea2c6da78b3fd1d4b6a386dda1a659cd2d8208b5fce5234d24",
        "entrypoints/openai/serving_tokenize.py": "a2420e414adb55061e9663be099c56840c4fdf81bfaa048f27762bbd30a29a4d",
        "managers/tokenizer_manager.py": tokenizer_manager[profile],
    }
    if profile == "qwen-two-pass":
        files.update({
            "dllm/config.py": "d3b7cd1cab3f67dd8c89e9ca03b68ce4ebc167ce3cf74d30b8c88165a2aef7db",
            "managers/tp_worker.py": "9d524a6298a10176d15f7adca2e4eacc42efe22afad074766cc231a7cbcafdd0",
            "entrypoints/anthropic/serving.py": "1371e2109c23428080ebd1bb4d17fca1a082bce6210bbd543747baa7f3ca8caf",
            "entrypoints/ollama/serving.py": "a8aedb1502a7c7971c881c6ac4ddd831ebc0ff16520931af2237eb53722ac40b",
            "entrypoints/openai/serving_responses.py": "9deb0e91fc22dd9089e963826587ee4e843ab117a4c0de0863a1b250f8264554",
            "dllm/algorithm/linear_spec.py": "e8cb392fa8fc86ea0fcaaea1de957c79abf8ab709ba306da62af8da20f07e8f3",
            "layers/hedge_accept.py": "a235635f7f9a73aa5c7ffd4bc9437f2f76816998ef5d4279887a4ec365e29e7c",
        })
    for name, expected in files.items():
        path = srt_dir / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Incorrect SGLang runtime file at {path}. Run {setup} and relaunch.")

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Model identifiers and checks shared by the DiffusionGemma examples."""
import hashlib
import json

ADAPTER_SHA256 = "70b7b67d56767abd8dbed73bf9f1116c6e8f1f06df988135c96fa7a7cb5fe125"
ADAPTER_CONFIG_SHA256 = "04118e7929f084e185e912ce33f8bf3760c6a3e42645c15dc7b42c89bb1743ca"
STOCK_CONFIG_SHA256 = "ed0c1eb3633de771906e9ba004a44cc5635bcc06ee2062077c3d2e88a50707d3"
BF16_CONFIG_SHA256 = "13b11d2fe87302cc2332c64eb9eb4ac305d9b8a123ffe9c5cb5b1920fc70c506"
NVFP4_CONFIG_SHA256 = "b4f650bd55f6c6ccd55656e27a7967c72ac28f1f3e315edaa29d6f5eebd05fde"
BF16_INDEX_SHA256 = "6e33e8465d55fe6c7bc0a5453c7a4b341e6467d032c6ded82aaf439f61dac69a"
NVFP4_INDEX_SHA256 = "3a1f1d8b64daad31b33c63ac48edd1cb43f0c3b3edf7cddf625f74fff37ae4c0"
ATTENTION_LORA = r'^model\.language_model\.layers\.[0-9]+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$'
NVFP4_SHARDS = {
    "model-00001-of-00002.safetensors": "24f1257810848d296cc42fd2f6186c8dd6c2a562482c4c1bc8463a087a2c6554",
    "model-00002-of-00002.safetensors": "5015731988fbfc21042032ed9ea4c9af335bfe70bcd7529d09b8f2438d5fdd0e",
}


def file_digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_file(path, expected):
    actual = file_digest(path)
    if actual != expected:
        raise ValueError(f"Unexpected SHA-256 for {path.name}: {actual}")


def verify_adapter(directory):
    verify_file(directory / "adapter_config.json", ADAPTER_CONFIG_SHA256)
    config = json.loads((directory / "adapter_config.json").read_text())
    if (config.get("r"), config.get("lora_alpha")) != (512, 1024):
        raise ValueError("Use the adapter configuration from the DiffusionGemma SoloSpec model card.")
    verify_file(directory / "adapter_model.safetensors", ADAPTER_SHA256)


def verify_trained_adapter(directory, model, stock):
    receipt = json.loads((directory / 'training.json').read_text())
    for name in ('adapter_model.safetensors', 'adapter_config.json'):
        verify_file(directory / name, receipt[name])
    verify_file(model / 'config.json', receipt['diffusion_config_sha256'])
    verify_file(stock / 'config.json', receipt['causal_config_sha256'])
    config = json.loads((directory / 'adapter_config.json').read_text())
    if (config['peft_type'], config['target_modules'], config['r']) != ('LORA', ATTENTION_LORA, receipt['rank']):
        raise ValueError('Expected the DiffusionGemma trainer’s text-attention LoRA configuration')


def causal_text_config(diffusion, stock, *, config_digest, index_digest):
    verify_file(diffusion / "config.json", config_digest)
    verify_file(diffusion / "model.safetensors.index.json", index_digest)
    verify_file(stock / "config.json", STOCK_CONFIG_SHA256)
    native = json.loads((diffusion / "config.json").read_text())
    causal = json.loads((stock / "config.json").read_text())
    if native["model_type"] != "diffusion_gemma" or causal["model_type"] != "gemma4":
        raise ValueError("Expected the DiffusionGemma 26B weights and Gemma 4 26B configuration.")
    text = causal["text_config"]
    for key in ("num_hidden_layers", "hidden_size", "num_experts", "layer_types", "vocab_size"):
        if native["text_config"][key] != text[key]:
            raise ValueError(f"Incompatible decoder configuration at {key}")
    if (text["num_hidden_layers"], text["hidden_size"], text["num_experts"]) != (30, 2816, 128):
        raise ValueError("Expected the 26B-A4B decoder.")
    return text

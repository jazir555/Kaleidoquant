#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Run the Qwen3-8B two-pass PyTorch reference on a single prompt."""
import argparse
import json
import os

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from .arms import LaneRouter, run_arm_ar, run_two_pass_verifier_carry


def _lora_to_bf16(model):
    """Adapters are stored in fp32 and PEFT keeps that dtype; run the LoRA lane in BF16 like the base."""
    converted = 0
    for module in model.modules():
        for collection_name in ("lora_A", "lora_B"):
            collection = getattr(module, collection_name, None)
            if collection is None:
                continue
            for adapter_module in collection.values():
                adapter_module.to(dtype=torch.bfloat16)
                converted += 1
    assert converted > 0, "adapter attached to 0 modules"
    print("[adapter] converted %d LoRA A/B modules to BF16" % converted, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-8B", help="Matching base model ID or local snapshot")
    parser.add_argument("--adapter", required=True, help="Qwen3-8B PEFT adapter directory")
    parser.add_argument("--prompt", required=True, help="User message to decode")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--block-len", type=int, default=32, help="Block width used in training")
    parser.add_argument("--carry-topk", type=int, default=8, help="Verifier carry size used in training")
    parser.add_argument("--compare-ar", action="store_true", help="Also decode with the frozen base and compare token IDs")
    args = parser.parse_args()
    if args.max_new_tokens < 1 or args.block_len < 2 or args.carry_topk < 1:
        parser.error("Use positive token limits and a block width of at least two")

    # Settings of the dense Qwen3 reference. Rebuild the prefix cache at each block.
    os.environ.update(TWO_PASS_PLAIN_CACHE="1", TWO_PASS_ATTN_DIRECT="0",
                      TWO_PASS_DRAFT_NATIVE_BIDI="0", TWO_PASS_VERIFY_FLASH_LOWER_RIGHT="0")
    tok = AutoTokenizer.from_pretrained(args.model)
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    if base.config.model_type != "qwen3":
        parser.error("This reference uses a dense Qwen3 base and its matching adapter")
    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()
    _lora_to_bf16(model)
    base = model.base_model.model
    router = LaneRouter(base)
    router.install()
    mask_id = tok.convert_tokens_to_ids("<|fim_pad|>")
    assert tok.convert_ids_to_tokens(mask_id) == "<|fim_pad|>", "Mask token lookup failed"
    rendered = tok.apply_chat_template([{"role": "user", "content": args.prompt}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False)
    prefix = tok(rendered, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
    result = run_two_pass_verifier_carry(base, tok, prefix, args.block_len, args.max_new_tokens,
                                         mask_id, tok.eos_token_id, args.carry_topk, router)
    output = {"solospec": result}
    if args.compare_ar:
        ar = run_arm_ar(base, tok, prefix, args.max_new_tokens, tok.eos_token_id, router)
        # AR includes the terminal EOS in generated_ids. The two-pass decoder stops before it.
        ids = ar["generated_ids"]
        content_ids = ids[:-1] if ids and ids[-1] == tok.eos_token_id else ids
        output.update(autoregressive=ar, matching_content_token_ids=result["generated_ids"] == content_ids)
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

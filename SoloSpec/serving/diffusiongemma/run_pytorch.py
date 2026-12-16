# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Generate text with the DiffusionGemma BF16 decoder and the two-pass SoloSpec adapter."""
import argparse
import json
import os
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoConfig, AutoTokenizer, Gemma4ForConditionalGeneration

from model import BF16_CONFIG_SHA256, BF16_INDEX_SHA256, causal_text_config, verify_adapter, verify_trained_adapter


def load_decoder(weights, stock):
    causal_text_config(weights, stock, config_digest=BF16_CONFIG_SHA256, index_digest=BF16_INDEX_SHA256)
    conversion = {
        "model.decoder.layers.": "model.language_model.layers.",
        "model.decoder.embed_tokens.": "model.language_model.embed_tokens.",
        "model.decoder.norm.": "model.language_model.norm.",
        "model.encoder.vision_tower.": "model.vision_tower.",
        "model.encoder.embed_vision.": "model.embed_vision.",
    }
    base, info = Gemma4ForConditionalGeneration.from_pretrained(
        weights, config=AutoConfig.from_pretrained(stock), key_mapping=conversion,
        dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa",
        experts_implementation="eager", output_loading_info=True,
    )
    # The native model also includes separate encoder layer scalars and a self-conditioning MLP.
    unexpected = [key for key in info['unexpected_keys'] if not key.startswith(
        ('model.encoder.language_model.', 'model.decoder.self_conditioning.'))]
    if info['missing_keys'] or info['mismatched_keys'] or unexpected or info.get('error_msgs'):
        raise RuntimeError(f"Causal decoder weights did not load completely: {info}")
    return base


@torch.inference_mode()
def check_draft_effect(base, router, prefix, mask_id):
    """Compare the same first draft block with the loaded LoRA enabled and disabled."""
    from solospec_eval_full.arms import draft_mask, gemma_swa_draft_mask, rebuild_prefix

    width = 32
    length = prefix.size(1)
    cache, pending = rebuild_prefix(base, prefix, router=router)
    ids = prefix.new_full((1, width), mask_id)
    ids[:, 0] = pending
    attention = gemma_swa_draft_mask(base, draft_mask(length, width, prefix.device), length, width)
    positions = torch.arange(length, length + width, device=prefix.device).unsqueeze(0)
    kwargs = dict(input_ids=ids, past_key_values=cache, attention_mask=attention, position_ids=positions,
                  use_cache=True)
    with router.use('base'):
        frozen = base(**kwargs).logits[:, 1:].float()
    cache.crop(length)
    with router.use('draft'):
        adapted = base(**kwargs).logits[:, 1:].float()
    delta = (adapted - frozen).abs().amax()
    if not torch.isfinite(delta) or delta == 0:
        raise ValueError('The loaded adapter produced no finite change in the draft logits')
    return delta.item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True, help='Google BF16 DiffusionGemma snapshot')
    parser.add_argument('--stock', type=Path, required=True, help='Gemma 4 26B configuration and tokenizer')
    adapter = parser.add_mutually_exclusive_group(required=True)
    adapter.add_argument('--adapter', type=Path, help='Released DiffusionGemma adapter, checked against its published digest')
    adapter.add_argument('--trained-adapter', type=Path, help='Local adapter directory with its original training.json receipt')
    parser.add_argument('--prompt', required=True)
    parser.add_argument('--max-new-tokens', type=int, default=64)
    parser.add_argument('--temperature', type=float, default=0)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--check', action='store_true', help='Compare greedy tokens to AR, or repeat a sampled request')
    args = parser.parse_args()
    if args.max_new_tokens < 1 or args.temperature < 0:
        parser.error('Use a positive token limit and a nonnegative temperature')
    os.environ.update(TWO_PASS_PLAIN_CACHE='1', TWO_PASS_ATTN_DIRECT='1', TWO_PASS_GEMMA_SWA='1',
                      TWO_PASS_DRAFT_NATIVE_BIDI='0', TWO_PASS_VERIFY_FLASH_LOWER_RIGHT='0',
                      SAMPLING_TOP_K='20', SAMPLING_TOP_P='0.95')
    from solospec_eval_full.arms import LaneRouter, run_arm_ar, run_two_pass_verifier_carry

    if args.trained_adapter:
        verify_trained_adapter(args.trained_adapter, args.model, args.stock)
    else:
        verify_adapter(args.adapter)
    base = load_decoder(args.model, args.stock)
    model = PeftModel.from_pretrained(base, args.trained_adapter or args.adapter).eval()
    for module in model.modules():
        if hasattr(module, 'lora_A') and hasattr(module, 'lora_B'):
            module.lora_A.to(dtype=torch.bfloat16)
            module.lora_B.to(dtype=torch.bfloat16)
    base = model.base_model.model
    router = LaneRouter(base)
    modules = router.install()
    if modules != 115:
        raise RuntimeError(f'Expected 115 draft-only LoRA projections, found {modules}')
    tok = AutoTokenizer.from_pretrained(args.stock)
    mask, turn_end = tok.convert_tokens_to_ids(['<mask>', '<turn|>'])
    stop_ids = {tok.eos_token_id, turn_end}
    if (mask, turn_end) != (4, 106) or stop_ids != {1, 106}:
        raise RuntimeError('Unexpected mask or chat turn end token')
    rendered = tok.apply_chat_template([{'role': 'user', 'content': args.prompt}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
    prefix = tok(rendered, return_tensors='pt', add_special_tokens=False).input_ids.to('cuda')
    sampling = {'temperature': args.temperature, 'seed': args.seed}

    def decode():
        return run_two_pass_verifier_carry(
            base, tok, prefix, 32, args.max_new_tokens, mask, stop_ids, 8, router,
            suppress_target_mask=False, **sampling,
        )

    result = decode()
    result.update(draft_lora_modules=modules, top_k=20 if args.temperature else 0,
                  top_p=0.95 if args.temperature else 1.0)
    if args.check:
        result['draft_logit_max_abs_change'] = check_draft_effect(base, router, prefix, mask)
        if args.temperature == 0:
            other = run_arm_ar(base, tok, prefix, args.max_new_tokens, stop_ids, router)['generated_ids']
            terminal = other.pop() if other and other[-1] in stop_ids else None
            if terminal != result['terminal_id']:
                raise RuntimeError('Greedy decoding stopped at different token IDs')
            field = 'greedy_matches_ar'
        else:
            repeated = decode()
            if repeated['terminal_id'] != result['terminal_id']:
                raise RuntimeError('Repeated sampling stopped at different token IDs')
            other = repeated['generated_ids']
            field = 'seeded_repeat_matches'
        result[field] = other == result['generated_ids']
        if not result[field]:
            raise RuntimeError(f'{field} failed. AR or repeated tokens {other}, SoloSpec {result["generated_ids"]}')
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()

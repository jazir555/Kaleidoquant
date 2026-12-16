# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Serve the causal NVFP4 DiffusionGemma decoder on the SoloSpec SGLang runtime."""
import argparse
import json
import os
import sys
from pathlib import Path

from model import NVFP4_CONFIG_SHA256, NVFP4_INDEX_SHA256, NVFP4_SHARDS, causal_text_config, verify_adapter, verify_file


def prepare_view(source, stock, output):
    config = causal_text_config(source, stock, config_digest=NVFP4_CONFIG_SHA256,
                                index_digest=NVFP4_INDEX_SHA256).copy()
    quant = json.loads((source / 'config.json').read_text())['quantization_config']
    if quant['quant_method'] != 'modelopt' or quant['quant_algo'] != 'NVFP4':
        raise ValueError('Expected the NVIDIA ModelOpt NVFP4 checkpoint')
    # The patched SGLang model uses separate global and sliding-window head dimensions.
    config.update(architectures=['Gemma4DllmForCausalLM'], quantization_config=quant,
                  eos_token_id=json.loads((stock / 'config.json').read_text())['eos_token_id'],
                  swa_head_dim=config['head_dim'], swa_v_head_dim=config['head_dim'],
                  swa_num_key_value_heads=config['num_key_value_heads'],
                  head_dim=config['global_head_dim'], v_head_dim=config['global_head_dim'],
                  num_key_value_heads=config['num_global_key_value_heads'])
    for name, expected in NVFP4_SHARDS.items():
        verify_file(source / name, expected)
    output.mkdir(parents=True, exist_ok=True)
    config_file = output / 'config.json'
    if config_file.exists() and json.loads(config_file.read_text()) != config:
        raise ValueError(f'Use a separate output directory for this model: {output}')
    config_file.write_text(json.dumps(config, indent=2) + '\n')
    target_files = (*NVFP4_SHARDS, 'model.safetensors.index.json', 'hf_quant_config.json')
    tokenizer_files = ('tokenizer.json', 'tokenizer_config.json', 'chat_template.jinja', 'generation_config.json')
    for name in (*target_files, *tokenizer_files):
        origin = source if name in target_files else stock
        dest = output / name
        if not dest.exists():
            dest.symlink_to((origin / name).resolve(strict=True))
        elif not dest.samefile(origin / name):
            raise ValueError(f'Existing model view points to a different {name}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True, help='NVIDIA NVFP4 DiffusionGemma snapshot')
    parser.add_argument('--stock', type=Path, required=True, help='Gemma 4 26B configuration and tokenizer')
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--runtime', type=Path, required=True, help='Directory prepared by setup.sh --diffusiongemma')
    parser.add_argument('--output', type=Path, required=True, help='New directory for the model view and block trace')
    parser.add_argument('--port', type=int, default=30000)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--autoregressive', action='store_true', help='Launch a control server with the frozen causal target')
    mode.add_argument('--tree', action='store_true', help='Verify a 32-node, top-8 candidate tree')
    args = parser.parse_args()
    runtime = args.runtime.resolve(strict=True)
    public_serving = Path(__file__).resolve().parents[1] / 'sglang_qwen38'
    sys.path.insert(0, str(public_serving))
    from request_runtime import verify_request_runtime

    verify_request_runtime(runtime / 'sglang/python/sglang/srt', 'gemma', 'setup.sh --diffusiongemma')
    runtime_files = {
        'srt/managers/tp_worker.py': '9b238254d9037e53a50246bfd8f54d8281292d02983d75f45b3176cab0b012ae',
        'srt/dllm/mixin/scheduler.py': 'd3e3e8b1028e23e8ce71fe0d7b2caef60eafd30060ed0fd5f4c60f556e036042',
        'srt/dllm/algorithm/linear_spec.py': '839b63ad58b82cce4443cfc71c556ee6d246e4a8bb0d9d804f64d22dc8107d26',
        'srt/models/gemma_dllm.py': '5a6d24d5fcc20f4dbf2ae6c6b9cbb9e8739b48a52eccd12e6b3fb228f7dd8a75',
        'srt/layers/attention/triton_backend.py': '08be6f422561d28f3cce1d6e07f585ea4ecfcd11c3c986818a598edb08eac1d5',
        'kernels/ops/attention/extend_attention.py': 'b9eb50c7d072cac92bd0738e3c129c8211ea7aab98097de4893e0595879591e5',
    }
    for name, digest in runtime_files.items():
        verify_file(runtime / 'sglang/python/sglang' / name, digest)
    # Build the documented chain/tree profile even when invoked from another SGLang launcher.
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(('SGLANG_DLLM_', 'SGLANG_TRITON_EXTEND_'))}
    # The first FlashInfer build compiles the GB200 MoE kernels during warmup.
    env.setdefault('SGLANG_WARMUP_TIMEOUT', '1800')
    env['PYTHONPATH'] = os.pathsep.join(str(p.resolve(strict=True)) for p in (
        public_serving / 'runtime_overrides', runtime / 'flashinfer_0615', runtime / 'sglang' / 'python'))
    env.update(SGLANG_ENABLE_JIT_DEEPGEMM='0', SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK='1',
               SGLANG_DLLM_CARRY='1', SGLANG_DLLM_TREE='0', SGLANG_DLLM_EAGER_BAKE='1',
               SGLANG_DLLM_LINEAR_T1_FULL_Q_REJECTION='1', SGLANG_DLLM_LINEAR_T1_Q_MODE='full',
               SGLANG_DLLM_DETERMINISTIC_SAMPLING='1')
    if args.autoregressive:
        # The causal control uses the same position-indexed sampler as the speculative routes.
        env["SGLANG_DLLM_GEMMA_AR_REQUEST_SEEDS"] = "1"
    if args.tree:
        env.update(SGLANG_DLLM_TREE='1', SGLANG_DLLM_TREE_T1_TARGET_SAMPLE_BRIDGE='1',
                   SGLANG_DLLM_TREE_T1_FUSED_TARGET_SAMPLE='1', SGLANG_DLLM_TREE_T1_FULL_Q_REJECTION='0',
                   SGLANG_DLLM_LEGACY_NONSPINE_TREE='1')
    output = args.output.resolve()
    model = output / 'causal-model'
    prepare_view(args.model, args.stock, model)
    context_length = 4096
    block_size = 32
    kv_tokens = context_length if args.autoregressive else context_length + block_size
    argv = [sys.executable, '-u', '-m', 'sglang.launch_server', '--model-path', str(model),
            '--tp-size', '1', '--host', '127.0.0.1', '--port', str(args.port),
            '--random-seed', '1234', '--mem-fraction-static', '0.70', '--max-running-requests', '1',
            '--watchdog-timeout', '1800',
            '--context-length', str(context_length), '--max-total-tokens', str(kv_tokens), '--attention-backend', 'triton',
            '--kv-cache-dtype', 'bfloat16', '--moe-runner-backend', 'flashinfer_cutlass',
            '--sampling-backend', 'pytorch',
            '--disable-flashinfer-autotune', '--disable-radix-cache', '--page-size', '1', '--disable-overlap-schedule',
            '--cuda-graph-backend-decode', 'disabled', '--cuda-graph-backend-prefill', 'disabled']
    if not args.autoregressive:
        verify_adapter(args.adapter)
        # GemmaSelfSpec would load this optional file from an unrelated run automatically.
        if (args.adapter / 'mask_delta.pt').exists():
            raise ValueError('Use the released DiffusionGemma adapter directory without a separate mask delta')
        config = {'block_size': block_size, 'mask_id': 4, 'causal_context': True,
                  'lora_path': str(args.adapter.resolve()), 'lora_mode': 'draft_only',
                  'stats_file': str(output / 'stats.jsonl'), 'out_k': 8,
                  'carry_source': 'verify', 'carry_temperature': 1.0, 'official_ngram': False}
        if args.tree:
            config.update(tree_draft_bl=block_size, tree_branch_k=8, out_k=10)
        config_path = output / 'algorithm.json'
        config_path.write_text(json.dumps(config, indent=2) + '\n')
        argv += ['--dllm-algorithm', 'GemmaSelfSpec', '--dllm-algorithm-config', str(config_path), '--no-dllm-fdfo']
    os.execve(sys.executable, argv, env)


if __name__ == '__main__':
    main()

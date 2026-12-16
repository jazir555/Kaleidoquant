# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Run in the patched GB200 environment to test the actual KV index builder and attention kernels."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.kernels.ops.attention.decode_attention import decode_attention_fwd
from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
from sglang.srt.layers.attention.triton_backend import TritonAttnBackend, update_sliding_window_buffer
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.models import gemma_dllm
from sglang.srt.models.gemma4_causal import get_attention_sliding_window_size


def ints(*values):
    return torch.tensor(values, device='cuda', dtype=torch.int32)


def gpu_rows(count):
    return torch.zeros((count, 1, 256), device='cuda', dtype=torch.bfloat16)


class SlidingWindowTest(unittest.TestCase):
    def test_visible_keys(self):
        prefix, width = 1088, 32
        config = SimpleNamespace(sliding_window=1024)
        causal_radius = get_attention_sliding_window_size(config)
        layer = SimpleNamespace(sliding_window_size=causal_radius, attn_type=AttentionType.ENCODER_ONLY,
                                is_cross_attention=False, logit_capping_method='tanh', logit_cap=0,
                                qk_head_dim=256, v_head_dim=256, tp_q_head_num=1, k_scale=None,
                                v_scale=None, scaling=1., layer_id=0, xai_temperature_len=-1)

        # Run the actual Gemma wrapper initialization on one attention layer without loading weights.
        def init_body(model, **kwargs):
            torch.nn.Module.__init__(model)
            model.model = SimpleNamespace(layers=[SimpleNamespace(self_attn=SimpleNamespace(attn=layer))])

        with patch.object(gemma_dllm.Gemma4ForCausalLM, '__init__', init_body), patch.object(gemma_dllm, 'LogitsProcessor'):
            model = gemma_dllm.Gemma4DllmForCausalLM(config)
        retained = model.get_attention_sliding_window_size()
        token_slots = torch.arange(prefix + width, device='cuda', dtype=torch.int32).view(1, -1)

        def window_indices(length):
            return update_sliding_window_buffer(ints(0, 0), token_slots, retained, ints(length), ints(0), 1, device='cuda')

        keys, values = gpu_rows(prefix + width), gpu_rows(prefix + width)
        q, k, v = gpu_rows(width), gpu_rows(width), gpu_rows(width)
        # Each marker occupies its own value channel. Zero Q/K gives every visible marker positive weight.
        for channel, distance in enumerate((1022, 1023, 1024, 1025)):
            values[prefix - distance, 0, channel] = 1024
        v[-1, 0, 4] = 1024
        pool = SimpleNamespace(get_key_buffer=lambda _: keys, get_value_buffer=lambda _: values)
        ptr, slots, _, offset = window_indices(prefix)
        metadata = SimpleNamespace(kv_indptr=ints(0, prefix), kv_indices=token_slots[0, :prefix].long(),
                                   window_kv_indptr=ptr, window_kv_indices=slots, window_kv_offsets=offset,
                                   qo_indptr=ints(0, width), max_extend_len=width, custom_mask=None, mask_indptr=None)
        backend = SimpleNamespace(dllm_reuse_contiguous_kv=False, is_dllm_model=True,
                                  dllm_config=SimpleNamespace(causal_context=True), dcp_size=1,
                                  enable_deterministic=False, use_verify_splitkv=False, chain_verify_as_causal=False,
                                  dllm_strided_extend_kv=False, token_to_kv_pool=pool, forward_metadata=metadata,
                                  extend_attention_fwd=extend_attention_fwd, page_size=1,
                                  allow_bidirectional_attention_in_extend=False)

        def markers(output, row):
            return ''.join('1' if n > 0 else '0' for n in output[row].flatten()[:5].tolist())

        expected = {'draft': ('11101', '00001'), 'verify': ('11000', '00001'),
                    'prefill': ('11000', '00001'), 'tree': ('11000', '10001'),
                    'full-draft': ('11111', '11111'), 'full-verify': ('11110', '11111')}
        for phase, (first, last) in expected.items():
            with self.subTest(phase=phase):
                layer.sliding_window_size = -1 if phase.startswith('full') else causal_radius
                tree = phase == 'tree'
                batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND if phase == 'prefill' else ForwardMode.DLLM_EXTEND,
                                        dllm_causal_kv_update=phase in ('verify', 'full-verify'), dllm_tree_verify=tree)
                metadata.custom_mask = metadata.mask_indptr = None
                if tree:
                    # The last packed row is a child of the root, at logical depth one.
                    tail = torch.eye(width, device='cuda', dtype=torch.bool)
                    tail[:, 0] = True
                    visible_prefix = torch.ones((width, prefix), device='cuda', dtype=torch.bool)
                    metadata.custom_mask = torch.cat((visible_prefix, tail), dim=1).flatten()
                    metadata.mask_indptr = ints(0, (prefix + width) * width)
                output = TritonAttnBackend.forward_extend(backend, q, k, v, layer, batch, save_kv_cache=False)
                self.assertEqual((markers(output, 0), markers(output, -1)), (first, last))

        # Decode receives the current token in its KV indices, whereas extend gets it in k/v.
        ptr, slots, _, _ = window_indices(prefix + 1)
        out = gpu_rows(1)
        decode_attention_fwd(gpu_rows(1), keys, values, out, ptr, slots,
                             torch.empty((1, 1, 1, 256), device='cuda', dtype=torch.float32),
                             torch.empty((1, 1, 1), device='cuda', dtype=torch.float32), ints(1), 1, 1., 1., 1.)
        self.assertEqual(markers(out, 0), '11000')


if __name__ == '__main__':
    unittest.main()

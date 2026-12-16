# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Check request-local randomness for host-tree verification and the causal AR control."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from sglang.srt.dllm.algorithm.linear_spec import _sample_verify_rows
from sglang.srt.managers.io_struct import TokenizedGenerateReqInput
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.sampling.sampling_params import SamplingParams


class TreeSamplingTest(unittest.TestCase):
    def test_only_opted_in_causal_ar_assigns_choice_seeds(self):
        manager = SimpleNamespace(server_args=SimpleNamespace(dllm_algorithm=None))
        setting = "SGLANG_DLLM_GEMMA_AR_REQUEST_SEEDS"
        for enabled, algorithm, top_k, seed, index, expected in (
            (False, None, 20, None, 1, None),
            (True, "other", 20, None, 1, None),
            (True, None, 1, None, 1, None),
            (True, None, 20, 7, 0, 7),
            (True, None, 20, 7, 1, 8),
            (True, None, 20, (1 << 63) - 1, 1, -(1 << 63)),
            (True, None, 20, None, 0, 31),
        ):
            with self.subTest(enabled=enabled, algorithm=algorithm, seed=seed, index=index):
                manager.server_args.dllm_algorithm = algorithm
                original = SamplingParams(top_k=top_k, sampling_seed=seed)
                request = Mock(spec=TokenizedGenerateReqInput)
                request.sampling_params = original
                with patch.dict(os.environ, {setting: "1" if enabled else "0"}), patch(
                    "sglang.srt.managers.tokenizer_manager.secrets.randbits", return_value=31
                ):
                    TokenizerManager._assign_dllm_sampling_seed(manager, request, index)
                self.assertEqual(request.sampling_params.sampling_seed, expected)
                self.assertEqual(original.sampling_seed, seed)

    def test_rng_is_owned_by_the_request(self):
        for vocab, top_k, top_p in [(512, 20, 0.95), (64, 0, 1.0), (512, 0, 0.4), (512, 0, 0.95)]:
            with self.subTest(vocab=vocab, top_k=top_k, top_p=top_p):
                # With uniform logits the 256-token slice covers top_p=0.4 and falls back for 0.95.
                logits = torch.zeros((32, vocab), device='cuda')
                def sample(seed):
                    rng = torch.Generator(device='cuda').manual_seed(seed)
                    return _sample_verify_rows(logits, 1.0, top_p, top_k, generator=rng)

                first = sample(1234)
                torch.rand(8192, device='cuda')
                self.assertEqual(first, sample(1234))
                self.assertNotEqual(first, sample(4321))


if __name__ == '__main__':
    unittest.main()

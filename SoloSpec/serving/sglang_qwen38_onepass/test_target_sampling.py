# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Compare the one-pass sampling law with the ordinary sampler in the pinned GPU runtime."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from qwen_onepass_runtime import sample_target_rows


@unittest.skipUnless(torch.cuda.is_available(), "requires the pinned Qwen CUDA runtime")
class TargetSamplingTest(unittest.TestCase):
    def compare(self, logits, k, p, temperature=1.0, min_p=0.0):
        from sglang.srt.layers.sampler import Sampler
        from sglang.srt.sampling.sampling_params import TOP_K_ALL

        rows = logits.shape[0]
        device = logits.device
        info = SimpleNamespace(
            temperatures=torch.full((rows, 1), temperature, device=device),
            top_ks=torch.full((rows,), TOP_K_ALL if k == -1 else k, device=device, dtype=torch.int32),
            top_ps=torch.full((rows,), p, device=device),
            min_ps=torch.full((rows,), min_p, device=device),
            need_top_k_sampling=k != -1, need_top_p_sampling=p != 1.0,
            need_min_p_sampling=min_p > 0, sampling_seed=None,
        )
        generator = torch.Generator(device=device).manual_seed(1731)
        probs = (logits.float() / info.temperatures).softmax(-1)
        simple = k == -1 and p == 1.0 and min_p == 0.0
        # The ordinary server uses the default CUDA generator. Start both
        # implementations at the same state and require every ID to agree.
        with torch.random.fork_rng(devices=[device]), patch(
            "sglang.srt.layers.sampler.get_server_args", return_value=SimpleNamespace(sampling_backend="flashinfer")
        ):
            torch.cuda.set_rng_state(generator.get_state(), device)
            ordinary = Sampler._sample_from_probs(None, probs, info, None, simple)
        actual = sample_target_rows(logits, info, generator)
        torch.testing.assert_close(actual, ordinary.long(), rtol=0, atol=0)
        return actual

    def test_joint_filters_use_full_softmax_mass_and_renormalize_survivors(self):
        weights = [0.574] + [0.026 / 19] * 19 + [0.001] * 400
        logits = torch.tensor(weights, device="cuda").log().expand(16384, -1)
        ids = self.compare(logits, 20, 0.95)
        self.assertEqual(set(ids.tolist()), set(range(20)))
        self.assertAlmostEqual((ids == 0).float().mean().item(), 0.574 / 0.600, delta=0.008)

    def test_top_k_ties_and_single_filter_modes(self):
        logits = torch.tensor([4., 2., 2., 2., 1., 1.], device="cuda").log().expand(2048, -1)
        for k, p, support in [(2, 1.0, range(4)), (-1, 0.6, range(4)), (-1, 1.0, range(6))]:
            with self.subTest(k=k, p=p):
                ids = self.compare(logits, k, p)
                self.assertEqual(set(ids.tolist()), set(support))
        self.compare(logits, 3, 0.85, temperature=0.7, min_p=0.1)

    def test_exact_nucleus_boundary(self):
        logits = torch.tensor([0.5, 0.25, 0.125, 0.125], device="cuda").log().expand(1024, -1)
        self.assertEqual(logits[0].softmax(-1)[0].item(), 0.5)
        self.assertEqual(set(self.compare(logits, -1, 0.5).tolist()), {0})

    def test_every_candidate_row_and_terminal_bonus(self):
        from sglang.srt.dllm.algorithm.linear_spec import _rolling_tree_accept_cpu

        # The root chooses child 1 or 2. Each arm has its own continuation
        # and a distinguishable bonus on the terminal row.
        tokens, parents = [7, 1, 2, 3, 4], [-1, 0, 0, 1, 2]
        logits = torch.full((5, 8), -100.0, device="cuda")
        logits[0, 1:3] = 0
        logits[[1, 2, 3, 4], [3, 4, 5, 6]] = 0
        sampled = self.compare(logits.repeat(64, 1), 2, 0.95).reshape(-1, 5)
        walks = set()
        for sampled_tree in sampled.tolist():
            path, bonus = _rolling_tree_accept_cpu(tokens, parents, sampled_tree)
            walks.add((tuple(path), bonus))
        self.assertEqual(walks, {((0, 1, 3), 5), ((0, 2, 4), 6)})

    def test_sampled_mask_is_a_bonus_at_the_last_real_node(self):
        from head import MASK_ID
        from sglang.srt.layers.tree_accept import allocate_tree_accept, tree_accept_out

        device = torch.device("cuda:0")
        tokens = torch.full((32,), MASK_ID, dtype=torch.long, device=device)
        tokens[0] = 72
        parents = torch.zeros(32, dtype=torch.int32, device=device)
        parents[0] = -1
        logits = torch.full((32, MASK_ID + 1), -100.0, device=device)
        logits[:, MASK_ID] = 0
        for live in (1, 2):
            with self.subTest(live=live):
                if live == 2:
                    tokens[1] = 83
                    parents[2:] = 1
                    logits[0, MASK_ID], logits[0, 83] = -100, 0
                preds = self.compare(logits, 2, 0.95)
                committed, permutation, carry, meta = allocate_tree_accept(32, device)
                tree_accept_out(preds, tokens, parents, committed, permutation, carry, meta, live, -1)
                self.assertEqual(meta[:2].tolist(), [live, MASK_ID])
                self.assertEqual(permutation[:live].tolist(), list(range(live)))


if __name__ == "__main__":
    unittest.main()

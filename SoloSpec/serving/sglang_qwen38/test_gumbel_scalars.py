# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Compare scalar launch arguments with tensor-loaded Gumbel keys on CUDA."""

import importlib.util
import unittest


@unittest.skipUnless(
    importlib.util.find_spec("sglang") and importlib.util.find_spec("triton"),
    "requires the patched two-pass Qwen SGLang runtime",
)
class GumbelScalarTest(unittest.TestCase):
    cases = ((1, 7), (42, 1), (1, 1), (42, 7), (0, 0), ((1 << 40) + 1, 1))

    @classmethod
    def setUpClass(cls):
        import torch

        if not torch.cuda.is_available():
            raise unittest.SkipTest("requires CUDA")
        from sglang.srt.layers import hedge_accept, hedge_noise

        cls.torch = torch
        cls.accept = hedge_accept
        cls.noise = hedge_noise
        cls.candidates = torch.tensor([11, 23, 37, 41], device="cuda")

    def reference_rank(self, seed, position):
        # For equal positive weights, the largest Gumbel draw determines the rank.
        noise, _ = self.noise.gumbel_flat(
            self.torch.full_like(self.candidates, seed),
            self.torch.full_like(self.candidates, position),
            self.candidates,
        )
        return noise.argmax().item()

    def test_tree_verifier(self):
        torch = self.torch
        tokens = torch.tensor([0, *self.candidates.tolist()], device="cuda")
        nodes = tokens.numel()
        parents = torch.tensor([-1, 0, 0, 0, 0], device="cuda")
        depths = torch.tensor([0, 1, 1, 1, 1], device="cuda")
        ids = self.candidates.repeat(nodes, 1)
        weights = torch.full_like(ids, 0.25, dtype=torch.float32)
        result = torch.empty(nodes + 3, dtype=torch.int64, device="cuda")
        committed = torch.empty_like(tokens)
        permutation = torch.empty_like(tokens)
        meta = torch.empty(nodes + 4, dtype=torch.int64, device="cuda")
        for seed, root_pos in self.cases:
            with self.subTest(seed=seed, root_pos=root_pos):
                self.accept.gumbel_sample_match_tree_accept_state_out(
                    tokens, parents, depths, ids, weights, seed, root_pos,
                    result, committed, permutation, meta,
                )
                child = 1 + self.reference_rank(seed, root_pos + 1)
                bonus = self.candidates[self.reference_rank(seed, root_pos + 2)].item()
                self.assertEqual(result[:4].tolist(), [2, bonus, 0, child])

    def test_row_sampler(self):
        rows = 3
        ids = self.candidates.repeat(rows, 1)
        weights = self.torch.full_like(ids, 0.25, dtype=self.torch.float32)
        for seed, pos in self.cases:
            with self.subTest(seed=seed, pos=pos):
                ranks = self.accept.sample_only(ids, weights, seed, pos)
                expected = [self.reference_rank(seed + row, pos) for row in range(rows)]
                self.assertEqual(ranks.tolist(), expected)


if __name__ == "__main__":
    unittest.main()

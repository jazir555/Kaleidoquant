# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""CPU checks for the one-pass scorer and tree builder. Run with unittest discovery."""

import unittest
from unittest.mock import Mock, patch

import torch
from torch.nn import functional as F

from head import DEPTH, K, MASK_ID, OnePassScorer
import qwen_onepass_runtime as runtime
from qwen_onepass_runtime import PackedTree, best_first


class OnePassScorerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        hidden = 5120
        rank = 256
        mlp_size = 512
        hidden_features = 32
        slots = K + 1
        features = 2 * K + 1 + DEPTH + slots + 1 + slots + hidden_features
        cls.weights = {
            "T": torch.zeros(DEPTH, slots, K),
            "log_a": torch.zeros(DEPTH),
            "bn": torch.zeros(DEPTH),
            "eq": torch.zeros(DEPTH),
            "g": torch.zeros(DEPTH, rank),
            "gh": torch.zeros(DEPTH, rank),
            "M": torch.zeros(rank, rank),
            "Wu.weight": torch.zeros(rank, hidden),
            "Wv.weight": torch.zeros(rank, hidden),
            "Wh.weight": torch.zeros(rank, hidden),
            "Wm.weight": torch.zeros(hidden_features, hidden),
            "w_tok.weight": torch.zeros(1, hidden),
            "ln_u.weight": torch.ones(rank),
            "ln_u.bias": torch.zeros(rank),
            "ln_h.weight": torch.ones(rank),
            "ln_h.bias": torch.zeros(rank),
            "mlp1.weight": torch.zeros(mlp_size, features),
            "mlp1.bias": torch.zeros(mlp_size),
            "mlp2.weight": torch.zeros(K + 2, mlp_size),
            "mlp2.bias": torch.zeros(K + 2),
            "cross.weight": torch.zeros(1, 2 * slots),
        }
        # Leave appreciable mass outside both the soft carry and the candidate set.
        probabilities = torch.linspace(0.06, 0.01, K)
        cls.logp = probabilities.log().expand(DEPTH, -1)
        cls.none = torch.log1p(-probabilities.sum()).expand(DEPTH)
        cls.inputs = (
            torch.arange(K).expand(DEPTH, -1), cls.logp, cls.none,
            torch.zeros(DEPTH, hidden, dtype=torch.bfloat16), torch.ones(DEPTH, dtype=torch.bool),
            torch.tensor(K),
        )
        cls.embedding = torch.zeros(K + 1, hidden, dtype=torch.bfloat16)

    def test_zero_head_recovers_draft_probabilities(self):
        scores = OnePassScorer(self.weights, self.embedding).scores(*self.inputs)
        torch.testing.assert_close(scores[0, K], self.logp[0])
        torch.testing.assert_close(scores[1:, :K], self.logp[1:, None].expand(-1, K, -1))
        self.assertTrue((scores[0, :K] == -1e9).all())
        self.assertTrue((scores[1:, K] == -1e9).all())

    def test_soft_carry_and_head_use_different_residual_masses(self):
        weights = self.weights.copy()
        weights["mlp1.weight"] = weights["mlp1.weight"].clone()
        weights["mlp2.weight"] = weights["mlp2.weight"].clone()
        # Isolate the soft-carry mass feature in the first hidden unit.
        weights["mlp1.weight"][0, 2 * K] = 1.0
        weights["mlp2.weight"][0, 0] = 2.0
        root_logits = torch.cat((self.logp[0], self.none[:1])).clone()
        outside_eight = torch.log1p(-self.logp[0, :8].exp().sum())
        root_logits[0] += 2 * F.silu(outside_eight)
        expected = root_logits.log_softmax(0)[:K]
        scores = OnePassScorer(weights, self.embedding).scores(*self.inputs)
        torch.testing.assert_close(scores[0, K], expected)


class OnePassTreeTest(unittest.TestCase):
    def setUp(self):
        self.scores = torch.full((DEPTH, K + 1, K), -1.0)
        self.candidates = torch.arange(DEPTH * K).reshape(DEPTH, K) + 100

    def test_frontier_ties_follow_parent_then_candidate_order(self):
        tokens, parents, depths, valid = best_first(self.scores, self.candidates, DEPTH, 17)
        grandchildren = DEPTH - K
        self.assertEqual(valid, 32)
        self.assertEqual(tokens, [17, *self.candidates[0].tolist(), *self.candidates[1, :grandchildren].tolist()])
        self.assertEqual(parents, [-1] + [0] * K + [1] * grandchildren)
        self.assertEqual(depths, [0] + [1] * K + [2] * grandchildren)

    def test_exhausted_tail_has_only_available_candidates(self):
        for live_rows, count in ((0, 1), (1, K + 1)):
            with self.subTest(live_rows=live_rows):
                tokens, parents, depths, valid = best_first(self.scores, self.candidates, live_rows, 17)
                self.assertEqual(valid, count)
                self.assertEqual(tokens[:valid], [17] + (self.candidates[0].tolist() if live_rows else []))
                self.assertEqual(tokens[valid:], [MASK_ID] * (32 - count))
                # Masked nodes retain their physical ancestry in the packed attention mask.
                self.assertEqual(parents, [-1] + [0] * K + [1] * (DEPTH - K))
                self.assertEqual(depths, [0] + [1] * K + [2] * (DEPTH - K))

    def test_packed_builder_realigns_logits_and_hidden_after_commit(self):
        # Use a small vocabulary whose last token is MASK and make it the
        # largest logit, so accidentally including it changes every candidate set.
        gen = torch.Generator().manual_seed(137)
        logits = torch.randn(DEPTH, 97, generator=gen)
        logits[:, -1] = 100
        hidden = torch.arange(DEPTH).reshape(-1, 1).expand(-1, 5120).bfloat16()
        builder = PackedTree.__new__(PackedTree)
        builder.scorer = Mock()
        builder.scorer.scores.return_value = self.scores
        for committed in (0, 7, 30, 31, 32):
            with self.subTest(committed=committed), patch.object(runtime, "MASK_ID", 96):
                builder.build(logits.clone(), hidden, committed, 17)
                ids, logp, none, aligned, live, root = builder.scorer.scores.call_args.args
                count = max(0, DEPTH - committed)
                expected = logits[committed:, :-1].double().softmax(-1).topk(K)
                self.assertEqual(root.item(), 17)
                torch.testing.assert_close(live, torch.arange(DEPTH) < count)
                torch.testing.assert_close(ids[:count], expected.indices)
                torch.testing.assert_close(logp[:count], expected.values.log().float())
                torch.testing.assert_close(none[:count], torch.log1p(-expected.values.sum(-1)).float())
                torch.testing.assert_close(aligned[:count], hidden[committed:])
                self.assertTrue((ids[count:] == 96).all())
                self.assertTrue((aligned[count:] == 0).all())


if __name__ == "__main__":
    unittest.main()

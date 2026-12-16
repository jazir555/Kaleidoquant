# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""CPU regression for the tie rule in Lightning's shared draft router."""
from types import SimpleNamespace
import unittest

import torch

from drafter import shared_moe


class SharedRoutingTest(unittest.TestCase):
    def test_reserved_and_unreserved_ties_choose_the_smallest_expert_ids(self):
        logits = torch.zeros(8, 16)
        logits[0, 10:14] = 3
        logits[1, 6:10] = 3
        logits[2, 14:16] = 0.3
        logits[3, 14:16] = 0.3
        # Reservations pick 6, 7, 10, 11 and 14. The last two rows reserve the
        # same ID, so the remaining slot goes to the lowest tied expert, 8.
        def gate(hidden):
            return logits

        gate.e_score_correction_bias = torch.zeros(16)

        def experts(hidden, ids, weights):
            expected = torch.tensor([6, 7, 8, 10, 11, 14])
            torch.testing.assert_close(ids.sort(-1).values, expected.expand(8, -1))
            torch.testing.assert_close(weights.sum(-1), torch.ones(8))
            return hidden

        mixer = SimpleNamespace(gate=gate, experts=experts, fc1_latent_proj=torch.nn.Identity(),
                                fc2_latent_proj=torch.nn.Identity(), shared_experts=torch.zeros_like,
                                routed_scaling_factor=1)
        config = {"moe_shared_row_weights": [0, 10, 8, 7, 6, 5, 4, 3], "moe_top_k": 6,
                  "moe_shared_reserved": [[1, 2], [0, 2], [2, 1], [3, 1]], "moe_shared_weight_power": 0.8}
        shared_moe(mixer, torch.zeros(1, 8, 2), config)


if __name__ == "__main__":
    unittest.main()

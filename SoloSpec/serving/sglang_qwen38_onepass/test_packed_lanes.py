# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Regression checks for the cold and steady packed Qwen attention and GDN geometry."""

import unittest
from types import SimpleNamespace

import torch

from qwen_onepass_runtime import check_packed_lanes, check_recurrent_slots, set_draft_attention


class PackedLanesTest(unittest.TestCase):
    def test_attention_preserves_ancestry_and_restores_the_last_draft_prefix(self):
        for prefix in (0, 17):
            with self.subTest(prefix=prefix):
                mask = torch.zeros((64, prefix + 64), dtype=torch.uint8)
                # Root 0 has two children. Child 2 must never see sibling 1.
                mask[0, prefix] = 1
                mask[1, prefix:prefix + 2] = 1
                mask[2, [prefix, prefix + 2]] = 1
                verifier = mask[:32, prefix:].clone()
                set_draft_attention(mask.flatten())
                self.assertTrue(torch.equal(mask[:32, prefix:], verifier))
                self.assertTrue(mask[:, :prefix].all())
                for row in (33, 63):
                    self.assertTrue(mask[row, prefix:prefix + 32].all())
                    self.assertFalse(mask[row, prefix + 32])
                    self.assertTrue(mask[row, prefix + 33:].all())
                self.assertEqual(mask[32, prefix:].nonzero().flatten().tolist(), [32])

    def test_pending_anchor_and_recurrent_prefix_on_cold_and_carried_blocks(self):
        tokens = torch.arange(64)
        tokens[32] = tokens[0]
        positions = torch.arange(32).repeat(2).expand(3, -1)
        metadata = SimpleNamespace(mamba_cache_indices=torch.tensor([3, 3]), query_start_loc=torch.tensor([0, 32, 64]))
        for carry in (False, True):
            self.assertEqual(check_packed_lanes(tokens, positions, 32, 31, 1, 33, metadata, carry)["has_soft_carry"], carry)
        metadata.mamba_cache_indices[1] = 2
        with self.assertRaises(RuntimeError):
            check_packed_lanes(tokens, positions, 32, 31, 1, 33, metadata, False)

    def test_virtual_scans_have_independent_prefix_and_checkpoint_slots(self):
        state = torch.ones(2, 4)
        indices = torch.arange(2)
        details = check_recurrent_slots(state, state, indices, indices, indices, state, state)
        self.assertEqual(details["checkpoint_slots"], [0, 1])
        for bad in (indices[:1], torch.tensor([0, 0])):
            with self.assertRaises(RuntimeError):
                check_recurrent_slots(state, state, indices, indices, bad, state, state)
        state[1].zero_()
        with self.assertRaises(RuntimeError):
            check_recurrent_slots(state, state, indices, indices, indices, state, state)


if __name__ == "__main__":
    unittest.main()

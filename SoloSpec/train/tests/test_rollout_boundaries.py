# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""CPU regression tests for token limits and EOS in the Qwen3 on-policy trainer."""
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from solospec_train import train


EOS = 9
WIDTH = 4


class RolloutBoundaryTests(unittest.TestCase):
    def block(self, proposals, predictions, generated, cap):
        """Run training_step with scripted verifier logits. Keep the real acceptance, losses, carry and commit counts."""
        proposals = torch.tensor(proposals)
        predictions = torch.tensor(predictions)
        slots = SimpleNamespace(input_ids=proposals[:, :1, None], generated=generated.copy(), cache=None)
        cfg = SimpleNamespace(block_len=WIDTH, carry_topk=2, max_new_tokens=cap,
                              ce_position_decay=0.043, el_weight=2.7, ce_weight=0.3)
        cache_rows = []
        family = SimpleNamespace(mask_id=13, commit=lambda _, counts: cache_rows.extend(counts.tolist()))
        draft = torch.zeros(len(proposals), WIDTH, 16).scatter_(2, proposals[:, :, None], 0.5).requires_grad_()
        verifier = torch.zeros_like(draft).scatter_(2, predictions[:, :, None], 2.0)
        with patch.object(train, 'draft_pass', return_value=draft), patch.object(train, 'verify_pass', return_value=verifier):
            metrics = train.training_step(None, family, slots, cfg, EOS, 1.0)

        self.assertEqual(metrics['accept_len'], sum(cache_rows))
        self.assertEqual(metrics['tokens'], sum(cache_rows))
        self.assertEqual(metrics['blocks'], len(proposals))
        self.assertEqual(slots.generated, [old + kept for old, kept in zip(generated, cache_rows)])
        self.assertTrue(all(n <= cap for n in slots.generated))
        self.assertTrue(math.isfinite(metrics['el']) and math.isfinite(metrics['ce']))
        self.assertTrue(torch.isfinite(draft.grad).all())
        supervised = [row.nonzero().flatten().tolist() for row in draft.grad.abs().sum(-1)]
        return slots, cache_rows, supervised, metrics

    def test_eos_and_cap(self):
        # proposal, greedy tokens after each proposal position, generated, cap, kept, supervised, finished
        cases = [
            ('one token left', [2, 3, 4, 5], [3, 4, 5, 12], 2, 3, 1, [], True),
            ('partial block', [2, 3, 4, 5], [3, 4, 5, 12], 1, 3, 2, [1], True),
            ('no budget left', [2, 3, 4, 5], [3, 4, 5, 12], 3, 3, 0, [], True),
            ('pending EOS', [EOS, 3, 4, 5], [3, 4, 5, 12], 0, 16, 0, [], True),
            ('accepted EOS', [2, EOS, 4, 5], [EOS, 4, 5, 12], 0, 16, 1, [1], True),
            ('EOS at last allowed position', [2, 3, EOS, 5], [3, EOS, 5, 12], 0, 3, 2, [1, 2], True),
            ('EOS outside cap', [2, 3, EOS, 5], [3, EOS, 5, 12], 0, 2, 2, [1], True),
            ('correction is EOS', [2, 3, 4, 5], [3, EOS, 5, 12], 0, 16, 2, [1, 2], True),
            ('rejected draft EOS', [2, EOS, 4, 5], [6, 4, 5, 12], 0, 16, 1, [1], False),
            ('EOS after earlier rejection', [2, 3, EOS, 5], [6, EOS, 5, 12], 0, 16, 1, [1], False),
            ('fully accepted', [2, 3, 4, 5], [3, 4, 5, 12], 0, 16, 4, [1, 2, 3], False),
            ('bonus EOS after full block', [2, 3, 4, 5], [3, 4, 5, EOS], 0, 16, 4, [1, 2, 3], True),
        ]
        for label, proposal, prediction, generated, cap, kept, active, finished in cases:
            with self.subTest(label=label):
                slots, rows, supervised, metrics = self.block([proposal], [prediction], [generated], cap)
                self.assertEqual(rows, [kept])
                self.assertEqual(supervised, [active])
                self.assertEqual(slots.finished, [finished])
                if not active:
                    self.assertEqual((metrics['el'], metrics['ce']), (0.0, 0.0))

    def test_mixed_slots_do_not_dilute_the_live_slots_loss(self):
        live = [2, 3, 4, 5]
        target = [3, 7, 5, 12]
        single = self.block([live], [target], [0], 8)[3]
        slots, kept, active, mixed = self.block([[EOS, 3, 4, 5], live], [[3, 4, 5, 12], target], [0, 0], 8)
        self.assertEqual(kept, [0, 2])
        self.assertEqual(active, [[], [1, 2]])
        self.assertEqual(slots.finished, [True, False])
        for key in ['el', 'ce']:
            self.assertAlmostEqual(mixed[key], single[key])

    def test_correction_is_pending_next_block_until_the_cap(self):
        first, rows, _, _ = self.block([[2, 3, 4, 5]], [[3, 7, 5, 12]], [0], 4)
        self.assertEqual(rows, [2])
        self.assertEqual(first.finished, [False])
        self.assertEqual(first.input_ids[0, 0, 0].item(), 7)
        self.assertEqual(first.input_ids[0, 1, 0].item(), 5)  # carried from verifier row 2
        pending = first.input_ids[0, 0, 0].item()
        second, rows, active, _ = self.block([[pending, 10, 11, 12]], [[10, 11, 12, EOS]], first.generated, 4)
        self.assertEqual(rows, [2])
        self.assertEqual(active, [[1]])
        self.assertEqual(second.generated, [4])
        self.assertEqual(second.finished, [True])


if __name__ == '__main__':
    unittest.main()

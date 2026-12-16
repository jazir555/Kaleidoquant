# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Run with PYTHONPATH=pytorch:code in the DiffusionGemma PyTorch environment."""
import os
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch

from run_pytorch import check_draft_effect
from solospec_eval_full.arms import draft_mask, gemma_swa_draft_mask


class GemmaRegressionTest(unittest.TestCase):
    @patch.dict(os.environ, {'TWO_PASS_GEMMA_SWA': '1'})
    def test_mixed_draft_window(self):
        model = SimpleNamespace(config=SimpleNamespace(layer_types=['full_attention', 'sliding_attention'],
                                                       sliding_window=1024))
        prefix, width = 1088, 32
        mask = gemma_swa_draft_mask(model, draft_mask(prefix, width, 'cpu'), prefix, width)
        for row in (0, width - 1):
            positions = [prefix + row - distance for distance in (1023, 1024, 1025)]
            self.assertEqual((mask['sliding_attention'][0, 0, row, positions] == 0).tolist(), [True, True, False])
            self.assertTrue((mask['full_attention'][0, 0, row] == 0).all())
        self.assertEqual(mask['sliding_attention'][0, 0, 0, -1], 0)

    def test_inert_reloaded_draft(self):
        class Router:
            lane = 'base'

            @contextmanager
            def use(self, lane):
                self.lane = lane
                try:
                    yield
                finally:
                    self.lane = 'base'

        router = Router()

        class Decoder:
            config = SimpleNamespace(layer_types=[])
            change = 0

            def __call__(self, input_ids, **kwargs):
                logits = torch.zeros((*input_ids.shape, 8))
                if router.lane == 'draft':
                    logits[..., 5] = self.change
                return SimpleNamespace(logits=logits)

        prefix, model = torch.tensor([[3, 5]]), Decoder()
        cache = SimpleNamespace(crop=lambda length: None)
        with patch('solospec_eval_full.arms.rebuild_prefix', return_value=(cache, torch.tensor([2]))):
            with self.assertRaisesRegex(ValueError, 'draft logits'):
                check_draft_effect(model, router, prefix, 4)
            model.change = 2
            self.assertEqual(check_draft_effect(model, router, prefix, 4), 2)


if __name__ == '__main__':
    unittest.main()

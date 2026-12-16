# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

import importlib.util
import unittest
from types import SimpleNamespace


@unittest.skipUnless(importlib.util.find_spec("sglang"), "requires the patched Qwen one-pass runtime")
class IgnoreEosTest(unittest.TestCase):
    def test_stop_policy_is_per_request(self):
        from sglang.srt.dllm.algorithm.linear_spec import LinearSpec

        algorithm = object.__new__(LinearSpec)
        algorithm._eos_token_id = None
        config = SimpleNamespace(hf_generation_config=SimpleNamespace(eos_token_id=[248046, 248044]))
        runner = SimpleNamespace(model_config=config)
        for ignore, expected in ((True, None), (False, 248044), (True, None), (False, 248044)):
            with self.subTest(ignore_eos=ignore, expected=expected):
                self.assertEqual(algorithm._get_eos_id(runner, SimpleNamespace(dllm_ignore_eos=ignore)), expected)

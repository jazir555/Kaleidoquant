# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Check sampled replay inputs, cumulative SGLang streams and seed handling."""

import io
import json
from pathlib import Path
import unittest

from check_litetree import read_generation
from fibonacci_demo import SERVER_SETTINGS, check_server, pair_recordings


class FibonacciDemoTest(unittest.TestCase):
    def test_stream_uses_id_deltas_and_keeps_the_terminal_id_once(self):
        def message(ids, finish, text="code"):
            event = {"output_ids": ids, "text": text, "meta_info": {
                "id": "demo", "completion_tokens": len(ids), "finish_reason": finish}}
            return b"data: " + json.dumps(event).encode() + b"\n\n"

        wire = message([10, 11], None) + message([10, 11, 99], None)
        wire += message([10, 11, 99], {"type": "stop", "matched": 99}, "code\n") + b"data: [DONE]\n\n"
        emitted = []
        final, sizes = read_generation(io.BytesIO(wire), "demo", 8, on_update=lambda event, ids: emitted.append(ids))
        self.assertEqual(emitted, [[10, 11], [99], []])
        self.assertEqual(sizes, [2, 1])
        self.assertEqual(final["meta_info"]["finish_reason"]["matched"], 99)

    def test_error_event_keeps_the_server_message(self):
        wire = b'data: {"error":{"message":"request rejected"}}\n\n'
        with self.assertRaisesRegex(ValueError, "request rejected"):
            read_generation(io.BytesIO(wire), "demo", 8)

    def test_seeded_ar_requires_the_deterministic_sampler(self):
        model = Path("target").resolve()
        server = dict(model_path=str(model), tp_size=1, max_running_requests=1, disable_radix_cache=True,
                      enable_deterministic_inference=True, sampling_backend="pytorch")
        check_server(server, "ar", model)
        for change in ({"enable_deterministic_inference": False}, {"sampling_backend": "flashinfer"},
                       {"dllm_algorithm": "LinearSpec"}, {"incremental_streaming_output": True}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check_server({**server, **change}, "ar", model)

    def test_sampled_answers_can_differ_but_inputs_and_round_counts_must_match(self):
        common = dict(target="model", target_revision="revision", input_ids=[1], prompt="prompt", thinking=False,
                      sampling={"temperature": 1.0}, hardware="GPU", finish_reason="stop", elapsed_seconds=1.0,
                      server=dict.fromkeys(SERVER_SETTINGS, 1))
        ar = dict(common, mode="ar", completion_tokens=1, events=[{"time": 0.2, "ids": [2], "text": "a"}])
        spec = dict(common, mode="solospec", completion_tokens=2, verified_rounds=1, rounds=[{"forward_passes": 2, "tokens": 2}],
                    events=[{"time": 0.4, "ids": [3, 4], "text": "bc"}])
        run = pair_recordings(ar, spec)
        self.assertEqual(run["ar"][0]["text"], "a")
        self.assertEqual(run["blocks"][0]["text"], "bc")
        for change in ({"input_ids": [9]}, {"sampling": {"temperature": 0}}, {"verified_rounds": 2},
                       {"completion_tokens": 3}, {"elapsed_seconds": 0.1}, {"rounds": [{"forward_passes": 1, "tokens": 2}]},
                       {"server": {**common["server"], "kv_cache_dtype": "different"}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                pair_recordings(ar, {**spec, **change})


if __name__ == "__main__":
    unittest.main()

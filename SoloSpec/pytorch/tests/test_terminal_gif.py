# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path


@unittest.skipUnless(find_spec("PIL"), "GIF rendering requires Pillow")
class GreedyReplayTest(unittest.TestCase):
    def test_greedy_replay_requires_confirmed_identical_ids(self):
        from solospec.terminal_gif import render

        run = {"ar": [{"ids": [1, 2]}], "blocks": [{"ids": [1, 3]}], "matches": True}
        with self.assertRaisesRegex(ValueError, "identical token IDs"):
            render(run, None, None)
        with self.assertRaisesRegex(ValueError, "identical token IDs"):
            render(dict(run, blocks=run["ar"], matches=False), None, None)

    def test_status_counts_prefill_and_terminal_steps_from_the_trace(self):
        from solospec.terminal_gif import lane_status

        events = [{"time": 0.1, "ids": [3]}, {"time": 0.5, "ids": [5]}]
        run = {"ar": events, "blocks": events, "ar_end": 1.0, "spec_end": 2.0, "ar_terminal_id": 6}
        self.assertEqual(lane_status(run, "ar", events, 0.5), "2 tokens in 2 steps, 0.5 s, 4.0 tok/s")
        self.assertEqual(lane_status(run, "ar", events, 2.0), "2 tokens in 3 steps, 1.0 s, 2.0 tok/s")
        self.assertEqual(lane_status(run, "blocks", events, 2.0), "2 tokens in 2 blocks (1.0 per block), 2.0 s, 1.0 tok/s")
        tree = [dict(events[0], prefill=True), events[1], {"time": 1.5, "ids": []}]
        run["blocks"] = tree
        self.assertEqual(lane_status(run, "blocks", tree, 2.0), "2 tokens in 2 blocks (0.5 per block), 2.0 s, 1.0 tok/s")

    def test_older_trace_uses_last_arrivals_and_handles_an_empty_lane(self):
        from solospec.terminal_gif import lane_status

        event = {"time": 0.5, "ids": [3]}
        run = {"ar": [event], "blocks": [event], "ar_terminal_id": 6}
        self.assertEqual(lane_status(run, "ar", [event], 1.0), "1 token in 1 visible step, 0.5 s, 2.0 tok/s")
        self.assertEqual(lane_status(run, "blocks", [event], 1.0), "1 token in 1 block (1.0 per block), 0.5 s, 2.0 tok/s")
        run["ar_end"] = 1.0
        del run["ar_terminal_id"]
        self.assertEqual(lane_status(run, "ar", [event], 1.0), "1 token in 1 visible step, 1.0 s, 1.0 tok/s")
        run["blocks"] = []
        self.assertEqual(lane_status(run, "blocks", [], 1.0), "0 tokens in 0 blocks, timing unavailable")

    def test_empty_trace_renders_with_and_without_measured_stop_times(self):
        from PIL import Image, ImageFont
        from solospec.terminal_gif import lane_status, render

        run = {"prompt": "test", "ar": [], "blocks": [], "matches": True, "ar_terminal_id": 6, "verifier_terminal_id": 6}
        with tempfile.TemporaryDirectory() as work:
            for ends in ({}, {"ar_end": 0.2, "spec_end": 0.4}):
                trace = dict(run, **ends)
                path = Path(work) / "empty.gif"
                render(trace, path, ImageFont.load_default())
                with Image.open(path) as gif:
                    self.assertEqual(gif.size, (1344, 648))
                    self.assertEqual(gif.n_frames, 3 if ends else 1)
                expected = ("0 tokens in 1 step, 0.2 s, 0.0 tok/s" if ends else
                            "0 tokens in 0 visible steps, timing unavailable")
                self.assertEqual(lane_status(trace, "ar", [], 1.0), expected)


@unittest.skipUnless(find_spec("PIL"), "GIF rendering requires Pillow")
class SampledServerReplayTest(unittest.TestCase):
    def setUp(self):
        self.run = {
            "engine": "sglang", "prompt": "test", "hardware": "test GPU", "target": "nvidia/Qwen3.8-27B-NVFP4",
            "sampling": {"temperature": 1.0, "sampling_seed": 1234, "top_k": 20, "top_p": 1.0, "max_new_tokens": 8},
            "ar": [{"time": 0.041, "ids": [10], "text": "a"}, {"time": 0.053, "ids": [11], "text": "ab"},
                   {"time": 0.095, "ids": [99], "text": "ab"}],
            "blocks": [{"time": 0.021, "ids": [20, 21], "text": "x"}, {"time": 0.051, "ids": [], "text": "xy"},
                       {"time": 0.108, "ids": [22, 99], "text": "xyz"}],
            "ar_end": 0.157, "spec_end": 0.179, "verified_rounds": 2,
            "ar_finish_reason": "stop", "spec_finish_reason": "stop",
        }

    def test_counts_use_returned_ids_and_colors_follow_verified_blocks(self):
        from solospec.terminal_gif import lane_status, replay_labels, styled_lines

        run = self.run
        self.assertEqual(lane_status(run, "ar", run["ar"], 1), "3 tokens, 0.16 s, 19.1 tok/s")
        self.assertEqual(lane_status(run, "blocks", run["blocks"], 1), "4 tokens in 2 blocks (2.0/block), 0.18 s, 22.3 tok/s")
        self.assertEqual(styled_lines(run["blocks"], colored=True, streamed=True), [[("x", 1), ("y", 1), ("z", 2)]])
        self.assertIn("Qwen3.8-27B-NVFP4", replay_labels(run)[2][0])
        mixed = dict(run, ar_finish_reason={"type": "stop", "matched": "END"}, spec_finish_reason="length")
        self.assertIn("AR met a stop condition. SoloSpec reached the cap.", replay_labels(mixed)[2][1])
        self.assertIn("verified LiteTree block", replay_labels(run)[1])
        self.assertIn("streamed block", replay_labels(dict(run, verified_rounds=None))[1])
        with self.assertRaisesRegex(ValueError, "verified round count"):
            replay_labels(dict(run, verified_rounds=3))

    def test_sampled_viewport_fits_the_function_and_a_wrapped_footer(self):
        from solospec.terminal_gif import HEIGHT, MARGIN, row_layout, static_cells, styled_lines

        lines = ["```python", "def fibonacci(n):", *[f"    # line {i}" for i in range(16)], "    return n", "```"]
        output = [{"ids": [2], "text": "\n".join(lines)}]
        for colored in (False, True):
            drawn = styled_lines(output, colored=colored, streamed=True)
            self.assertEqual(["".join(ch for ch, _ in row) for row in drawn], lines)
        run = dict(self.run, hardware="Example graphics processor with a longer name")
        _, row_height = row_layout(True)
        last_row = max(row for _, row, _, _ in static_cells(run))
        self.assertLessEqual(MARGIN + (last_row + 1) * row_height, HEIGHT)

    def test_divergent_outputs_replay_at_the_recorded_arrivals(self):
        from PIL import Image, ImageFont, ImageSequence
        from solospec.terminal_gif import BACKGROUND, CELL, MARGIN, render, row_layout

        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "sampled.gif"
            render(self.run, path, ImageFont.load_default())
            with Image.open(path) as gif:
                durations = [frame.info["duration"] for frame in ImageSequence.Iterator(gif)]
                self.assertEqual(durations, [40, 20, 40, 20, 40, 20, 3000])
                self.assertEqual(gif.size, (1344, 648))
                # The SoloSpec block arrived before AR sent its first token.
                gif.seek(1)
                rgb = gif.convert("RGB")
                _, row_height = row_layout(True)
                y = MARGIN + 4 * row_height
                ar_row = (MARGIN, y, MARGIN + 2 * CELL, y + row_height)
                self.assertEqual(rgb.crop(ar_row).getcolors(), [(2 * CELL * row_height, BACKGROUND)])
                self.assertNotEqual(rgb.getpixel((MARGIN + 61 * CELL, y)), BACKGROUND)
                gif.seek(2)
                self.assertGreater(len(gif.convert("RGB").crop(ar_row).getcolors()), 1)
        with self.assertRaisesRegex(ValueError, "inside the measured request"):
            render(dict(self.run, ar_end=0.01), None, None)


if __name__ == "__main__":
    unittest.main()

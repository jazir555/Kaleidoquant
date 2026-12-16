# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

from io import BytesIO
import unittest
from xml.etree import ElementTree as ET

from solospec.terminal_svg import render_svg


class NativeReplayTest(unittest.TestCase):
    def test_standalone_svg_uses_measured_arrivals_and_has_a_readable_static_end(self):
        ar_text = "<script>x & y</script>"
        run = {
            "engine": "sglang", "prompt": "sample <token> & more", "hardware": "GPU",
            "sampling": {"temperature": 1.0, "top_k": 20, "top_p": 1.0, "sampling_seed": 1234, "max_new_tokens": 8},
            "ar": [{"time": 0.1234567, "ids": [20], "text": ar_text}], "ar_end": 0.6,
            "blocks": [{"time": 0.017, "ids": [30, 31], "text": "if n < 2:"}], "spec_end": 0.4, "verified_rounds": 1,
        }
        output = BytesIO()
        render_svg(run, output)
        root = ET.fromstring(output.getvalue())
        ns = {"s": "http://www.w3.org/2000/svg"}
        self.assertEqual(root.get("viewBox"), "0 0 1344 648")
        self.assertTrue(all(node.tag.split("}")[-1] in {
            "svg", "title", "desc", "style", "g", "text", "rect", "animate",
        } for node in root.iter()))
        self.assertFalse(any(key.endswith("href") for node in root.iter() for key in node.attrib))
        self.assertIn("prefers-reduced-motion: reduce", root.find("s:style", ns).text)
        static = root.find("s:g[@class='still']", ns)
        final = [node.text for node in static.findall("s:text", ns)]
        self.assertIn(ar_text, final)
        self.assertIn("if n < 2:", final)
        self.assertIn("1 token, 0.60 s, 1.7 tok/s", final)
        self.assertIn("2 tokens in 1 block (2.0/block), 0.40 s, 5.0 tok/s", final)
        for group in root.findall("s:g[@class='motion']/s:g", ns):
            timing = group.find("s:animate", ns)
            self.assertEqual(timing.get("dur"), "3.6s")
            if any(node.text == ar_text for node in group.findall("s:text", ns)):
                self.assertEqual(timing.get("values"), "hidden;visible;visible")
                self.assertAlmostEqual(float(timing.get("keyTimes").split(";")[1]) * 3.6, 0.1234567)
                break
        else:
            self.fail("The streamed AR output never appears in the animation.")


if __name__ == "__main__":
    unittest.main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Exercise the request/route join and interior stop coverage without starting a server."""
import json
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from check_litetree import check_rounds
from check_litetree_stops import interior_stops


class RouteCheckTest(unittest.TestCase):
    def check(self, records, blocks=(3, 1), *, require_interior_stop=False):
        with TemporaryDirectory() as work:
            stats = Path(work, "stats.jsonl")
            stats.write_text("".join(json.dumps(row) + "\n" for row in records))
            return check_rounds(stats, 0, "request-A", {"meta_info": {"spec_verify_ct": 2}}, blocks,
                                require_interior_stop=require_interior_stop)

    def setUp(self):
        source = "file:/reader/litetree_provider.py"
        self.first = {"request_id": "request-A", "tree_lattice": source, "tokens": 3}
        self.last = {"request_id": "request-A", "tree_lattice": source, "tokens": 2}

    def test_complete_request_with_clipped_final_block(self):
        other = dict(self.first, request_id="request-B")
        self.assertEqual(self.check([self.first, other, self.last]), 2)

    def test_missing_route_record(self):
        with self.assertRaisesRegex(ValueError, "found 1 route records"):
            self.check([self.first])

    def test_fallback_in_a_count_matched_trace(self):
        with self.assertRaisesRegex(ValueError, "did not supply block 2"):
            self.check([self.first, dict(self.last, tree_lattice="stock_eager")])

    def test_stop_must_be_inside_the_actual_verified_block(self):
        records = [self.first, dict(self.last, tokens=3)]
        self.assertEqual(self.check(records, (3, 2), require_interior_stop=True), 2)
        for last in (1, 3):
            with self.subTest(last=last), self.assertRaisesRegex(ValueError, "verified successor"):
                self.check(records, (3, last), require_interior_stop=True)

    def test_default_fixture_requires_three_distinct_eligible_blocks(self):
        ids = [10, 11, 12, 20, 11, 22, 30, 31, 32, 40, 41, 42]
        self.assertEqual(interior_stops(ids, [3, 3, 3, 3], minimum=3), [2, 8, 11])
        with self.assertRaisesRegex(ValueError, "Found 2 eligible blocks, need 3"):
            interior_stops(ids[:9], [3, 3, 3], minimum=3)
        self.assertEqual(interior_stops(ids[:9], [3, 3, 3]), [2, 8])


class RuntimeGuardTest(unittest.TestCase):
    def test_incompatible_scheduler_prints_an_upgrade_command_before_loading_weights(self):
        launcher = Path(__file__).resolve().with_name("launch.py")
        with TemporaryDirectory() as work:
            runtime = Path(work).resolve() / "old runtime"
            dllm = runtime / "sglang/python/sglang/srt/dllm"
            (dllm / "mixin").mkdir(parents=True)
            (dllm / "tree_lattice.py").touch()
            (dllm / "mixin/scheduler.py").write_text("older scheduler")
            (runtime / "flashinfer_0615/flashinfer").mkdir(parents=True)
            result = subprocess.run([sys.executable, "-S", str(launcher), "--runtime", str(runtime), "--output", str(runtime / "run")],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn("corrected block-stop scheduler", result.stderr)
            self.assertIn(shlex.join(["bash", str(launcher.with_name("setup.sh")), str(runtime)]),
                          result.stderr)


if __name__ == "__main__":
    unittest.main()

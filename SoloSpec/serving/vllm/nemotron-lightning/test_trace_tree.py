# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Test request attribution and which nodes the Lightning verifier consumed."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from trace_tree import require_learned, summarize

REQUEST = "cmpl-example"
WORKER_ID = REQUEST + "-0-a"
TREE = [-1, 0, 1, 1]


def score(parents=TREE, worker_id=WORKER_ID):
    return {"event": "score", "requests": [worker_id], "forwards": 1, "proposed_parents": parents}


def verify(parents=TREE, learned=True, worker_id=WORKER_ID):
    return {"event": "verify", "requests": [worker_id], "prefill": False,
            "learned": learned, "active_nodes": len(parents), "parents": parents}


def report(*events):
    with TemporaryDirectory() as directory:
        path = Path(directory) / "trace.jsonl"
        path.write_text("".join(json.dumps(event) + "\n" for event in events))
        return summarize(path, REQUEST)


class TraceTreeTest(unittest.TestCase):
    def test_pairs_scores_and_verifies_for_one_completion(self):
        summary = report(score(worker_id="other"), verify(worker_id="other"), score(), verify(),
                         score(), verify(TREE[:2]))
        require_learned(summary, require_branch=True)
        self.assertEqual(summary["head_forwards"], 2)
        self.assertEqual(summary["proven_learned_calls"], 2)
        self.assertEqual(summary["branched_calls"], 1)
        self.assertEqual(summary["first_branched_parents"], TREE)

    def test_short_step_excludes_inactive_children(self):
        summary = report(score(), verify(TREE[:3]))
        require_learned(summary)
        with self.assertRaisesRegex(ValueError, "No verified"):
            require_learned(summary, require_branch=True)

    def test_missing_shifted_and_interleaved_scores_fail(self):
        for events in ((score(), verify(), verify()), (score(), score(), verify(), verify()),
                       (score(), score(worker_id="other"), verify()), (verify(), score())):
            with self.subTest(events=events), self.assertRaises(ValueError):
                require_learned(report(*events))

    def test_fallback_changed_tree_or_invalid_parent_fails(self):
        for proposal, verification in ((score(), verify(learned=False)), (score(), verify([-1, 0, 0, 2])),
                                       (score([-1, 3, 0, 1]), verify([-1, 0, 1, 2])),
                                       (score(), {**verify(), "active_nodes": 3})):
            with self.subTest(verification=verification), self.assertRaises(ValueError):
                require_learned(report(proposal, verification))

    def test_legacy_trace_is_readable_but_cannot_prove_routing(self):
        summary = report({"event": "score", "requests": [WORKER_ID], "forwards": 1},
                         {k: v for k, v in verify().items() if k != "active_nodes"})
        self.assertEqual(summary["learned_calls"], 1)
        with self.assertRaisesRegex(ValueError, "Re-record"):
            require_learned(summary)

    def test_rejects_second_choice_and_multi_request_batch(self):
        second = REQUEST + "-1-b"
        with self.assertRaisesRegex(ValueError, "single worker"):
            require_learned(report(score(), verify(), score(worker_id=second), verify(worker_id=second)))
        with self.assertRaises(ValueError):
            require_learned(report(score(), {**verify(), "requests": [WORKER_ID, "other"]}))


if __name__ == "__main__":
    unittest.main()

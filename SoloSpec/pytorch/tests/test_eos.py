# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""CPU regression fixtures for the PyTorch decoder, training and recording entry points."""

import contextlib
import io
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from solospec import ADAPTER_ID, BASE_ID, decode, litetree_replay, rollout


class Tokenizer:
    eos_token_id = 5
    mask_id = 71

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"]

    def __call__(self, text, **kwargs):
        return SimpleNamespace(input_ids=torch.tensor([[0]]))

    def decode(self, ids, **kwargs):
        return str(ids)

    def convert_tokens_to_ids(self, token):
        return self.mask_id

    def convert_ids_to_tokens(self, token):
        return "<|fim_pad|>"


class ScriptedModel(torch.nn.Module):
    """Small deterministic target and draft distributions, with an alternate EOS of 6."""

    def __init__(self, continuation, draft, verifier_stop=None):
        super().__init__()
        self.generation_config = SimpleNamespace(eos_token_id=[5, 6])
        self.embedding = torch.nn.Embedding(72, 2)
        self.output = torch.nn.Identity()
        self.bias = torch.nn.Parameter(torch.zeros(72))
        self.next_token = torch.full((72,), 9)
        for previous, token in zip([0, *continuation], continuation):
            self.next_token[previous] = token
        self.draft = draft
        self.verifier_stop = verifier_stop

    def disable_adapter(self):
        return contextlib.nullcontext()

    def get_input_embeddings(self):
        return self.embedding

    def get_output_embeddings(self):
        return self.output

    def forward(self, input_ids=None, inputs_embeds=None, logits_to_keep=None, **kwargs):
        if inputs_embeds is not None:
            width = inputs_embeds.shape[1]
            chosen = torch.tensor([[0, *self.draft, *([9] * width)]])[:, :width]
        else:
            chosen = self.next_token[input_ids]
            if self.verifier_stop is not None and not kwargs["use_cache"]:
                chosen = torch.where(chosen == 6, self.verifier_stop, chosen)
            if logits_to_keep:
                chosen = chosen[:, -logits_to_keep:]
        logits = 100.0 * torch.nn.functional.one_hot(chosen, num_classes=72) + self.bias
        return SimpleNamespace(logits=self.output(logits), past_key_values=None)

    def tree(self, root):
        tokens = [int(root), *self.draft]
        return tokens, list(range(-1, len(tokens) - 1)), list(range(len(tokens)))


class StopTokensTest(unittest.TestCase):
    def tree_record(self, model, limit):
        def propose(model, scorer, prefix, cache, root, mask_id):
            return model.tree(root)

        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(sys, "argv", ["solospec.litetree_replay", "--trace", "trace.html",
                                                           "--max-new-tokens", str(limit)]))
            stack.enter_context(patch.object(litetree_replay, "resolve_pair", return_value=Path(".")))
            stack.enter_context(patch.object(litetree_replay, "load_model", return_value=(model, Tokenizer())))
            stack.enter_context(patch.object(litetree_replay, "load_scorer", return_value=None))
            stack.enter_context(patch.object(litetree_replay, "_clock", side_effect=lambda device: time.perf_counter()))
            stack.enter_context(patch.object(litetree_replay, "_draft_tree", side_effect=propose))
            save = stack.enter_context(patch.object(litetree_replay, "save_replay"))
            with contextlib.redirect_stdout(io.StringIO()):
                litetree_replay.main()
            return save.call_args.args[0]

    def test_prefill_accepted_bonus_and_cap(self):
        # The discarded part of the draft can contain another stop ID.
        cases = [
            ("first", [6, 9], [3, 4], 8, [], 6),
            ("accepted", [2, 3, 6, 5], [3, 6, 5], 8, [2, 3], 6),
            ("bonus", [2, 6, 9], [4, 7], 8, [2], 6),
            ("primary", [2, 5, 6], [4, 7], 8, [2], 5),
            ("cap before accepted stop", [2, 3, 6], [3, 6], 2, [2, 3], None),
            ("cap before bonus stop", [2, 6], [4, 7], 1, [2], None),
        ]
        with patch("torch.cuda.synchronize"):
            for name, continuation, draft, limit, expected, terminal in cases:
                with self.subTest(name=name):
                    model = ScriptedModel(continuation, draft)
                    tree = self.tree_record(model, limit)
                    self.assertEqual(tree["eos_token_ids"], [5, 6])
                    self.assertEqual(tree["eos_token_id"], terminal)
                    self.assertEqual(tree["stop_reason"], "length" if terminal is None else "eos")
                    chain = decode.capture_runs(model, Tokenizer(), "test", limit)
                    for run in (tree, chain):
                        self.assertTrue(run["matches"])
                        self.assertEqual(run["ar_terminal_id"], terminal)
                        self.assertEqual(run["verifier_terminal_id"], terminal)
                        for lane in ("ar", "blocks"):
                            self.assertEqual([i for event in run[lane] for i in event["ids"]], expected)

    def test_chain_records_both_end_times_when_prefill_produces_eos(self):
        model = ScriptedModel([6, 9], [3, 4])
        with patch("torch.cuda.synchronize"), patch.object(decode.time, "perf_counter", side_effect=[10, 12, 20, 23]):
            run = decode.capture_runs(model, Tokenizer(), "test", 8)
        self.assertEqual((run["ar"], run["blocks"]), ([], []))
        self.assertEqual((run["ar_end"], run["spec_end"]), (2, 3))
        self.assertEqual((run["ar_terminal_id"], run["verifier_terminal_id"]), (6, 6))

    def test_equal_visible_text_different_terminal_ids(self):
        model = ScriptedModel([2, 6], [4], verifier_stop=5)
        with patch("torch.cuda.synchronize"):
            chain = decode.capture_runs(model, Tokenizer(), "test", 8)
            self.assertFalse(chain["matches"])
            self.assertEqual((chain["ar_terminal_id"], chain["verifier_terminal_id"]), (6, 5))
            with self.assertRaisesRegex(RuntimeError, "terminal ID 6, SoloSpec terminal ID 5"):
                self.tree_record(model, 8)

    def test_interactive_decoder_loads_the_released_scorer_once(self):
        run = {"blocks": [], "matches": True}
        with tempfile.TemporaryDirectory() as local_pair:
            (Path(local_pair) / "litetree").mkdir()
            for options, source in (([], ADAPTER_ID), (["--adapter", ADAPTER_ID], ADAPTER_ID),
                                    (["--adapter", local_pair], local_pair)):
                with self.subTest(options=options), contextlib.ExitStack() as stack:
                    stack.enter_context(patch.object(sys, "argv", ["solospec.decode", "--check", *options]))
                    stack.enter_context(patch("builtins.input", side_effect=["first", "second", ""]))
                    loaded = stack.enter_context(patch.object(litetree_replay, "load_tree_model", return_value=(1, 2, 3)))
                    capture = stack.enter_context(patch.object(litetree_replay, "capture_tree_runs", return_value=run))
                    with contextlib.redirect_stdout(io.StringIO()):
                        decode.main()
                    loaded.assert_called_once_with(BASE_ID, None, source, None)
                    self.assertEqual([call.args for call in capture.call_args_list],
                                     [(1, 2, 3, "first", 64), (1, 2, 3, "second", 64)])

    def test_decoder_loads_a_custom_lora_for_chain_verification(self):
        run = {"blocks": [], "matches": True}
        with tempfile.TemporaryDirectory() as local:
            (Path(local) / "adapter_config.json").touch()
            (Path(local) / "adapter_model.safetensors").touch()
            for source in (local, "example/custom-lora"):
                argv = ["solospec.decode", "--model", "example/base", "--model-revision", "base-rev",
                        "--adapter", source, "--adapter-revision", "adapter-rev", "--prompt", "test",
                        "--max-new-tokens", "7", "--check"]
                with self.subTest(source=source), contextlib.ExitStack() as stack:
                    stack.enter_context(patch.object(sys, "argv", argv))
                    load = stack.enter_context(patch.object(decode, "load_model", return_value=("model", "tokenizer")))
                    capture = stack.enter_context(patch.object(decode, "capture_runs", return_value=run))
                    stack.enter_context(patch.object(litetree_replay, "load_tree_model", side_effect=AssertionError))
                    with contextlib.redirect_stdout(io.StringIO()):
                        decode.main()
                    load.assert_called_once_with("example/base", source, revision="base-rev",
                                                 adapter_revision="adapter-rev")
                    capture.assert_called_once_with("model", "tokenizer", "test", 7)

    def test_pair_and_adapter_are_mutually_exclusive(self):
        argv = ["solospec.decode", "--pair", ADAPTER_ID, "--adapter", "custom-lora"]
        with patch.object(sys, "argv", argv), patch.object(decode, "load_model") as load:
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                decode.main()
        self.assertEqual(error.exception.code, 2)
        load.assert_not_called()

    def test_default_decoder_requires_the_matched_head(self):
        with tempfile.TemporaryDirectory() as work:
            (Path(work) / "litetree").mkdir()
            for name in ("adapter_config.json", "adapter_model.safetensors", "litetree/config.json"):
                (Path(work) / name).touch()
            for flag in ("--pair", "--adapter"):
                with self.subTest(flag=flag), patch.object(sys, "argv", ["solospec.decode", flag, work, "--prompt", "test"]):
                    with self.assertRaisesRegex(FileNotFoundError, "litetree/head.safetensors"):
                        decode.main()

    def test_model_policy_and_tokenizer_fallback(self):
        self.assertEqual(rollout.eos_token_ids(SimpleNamespace(), Tokenizer()), {5})
        model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=6))
        self.assertEqual(rollout.eos_token_ids(model, Tokenizer()), {6})


if __name__ == "__main__":
    unittest.main()

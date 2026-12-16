# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Check request admission with the pinned two-pass SGLang runtime on PYTHONPATH."""

import asyncio
import importlib.util
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch


@unittest.skipUnless(importlib.util.find_spec("sglang"), "requires the pinned two-pass SGLang runtime")
class TwoPassControlsTest(unittest.TestCase):
    def setUp(self):
        from sglang.srt.managers.io_struct import GenerateReqInput
        from sglang.srt.managers.tokenizer_manager import TokenizerManager
        from sglang.srt.sampling.sampling_params import SamplingParams

        self.request = GenerateReqInput
        self.vocab_size = 248320
        self.config = SimpleNamespace(architectures=["Qwen3_5ForConditionalGeneration"])
        self.manager = object.__new__(TokenizerManager)
        self.manager.server_args = SimpleNamespace(dllm_algorithm="LinearSpec")
        self.manager.model_config = SimpleNamespace(vocab_size=self.vocab_size, hf_config=self.config)
        self.manager.preferred_sampling_params = None
        self.manager.sampling_params_class = SamplingParams
        self.validate = self.manager.validate_solospec_sampling
        self.generate = self.manager.generate_request
        bridge = patch.dict("os.environ", {"SGLANG_DLLM_TREE_T1_TARGET_SAMPLE_BRIDGE": "1"})
        bridge.start()
        self.addCleanup(bridge.stop)

    def test_supported_sampling_and_greedy_normalization(self):
        for fields in (
            None, {}, {"top_k": None, "min_p": None}, {"top_k": -1}, {"top_k": 1},
            {"top_k": 64, "top_p": 0.95, "min_p": 0},
            {"top_k": self.vocab_size}, {"top_k": self.vocab_size + 1}, {"top_k": 2**30},
            {"top_k": 65, "temperature": 0}, {"top_k": 65, "temperature": 0.5e-6},
        ):
            with self.subTest(fields=fields):
                self.validate(self.request(text="hello", sampling_params=fields))

    def test_rejected_bounds_and_unsupported_filter(self):
        for fields, control in (
            ({"top_k": 65}, "top_k"), ({"top_k": self.vocab_size - 1}, "top_k"),
            ({"top_k": 65, "temperature": 1e-6}, "top_k"), ({"top_k": 2**31}, "top_k"),
            ({"min_p": 0.001}, "min_p"), ({"min_p": 1}, "min_p"), ({"min_p": 0.5, "temperature": 0}, "min_p"),
        ):
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, control):
                self.validate(self.request(text="hello", sampling_params=fields))

    def test_every_batch_entry_uses_its_effective_defaults(self):
        self.manager.preferred_sampling_params = {"top_k": 65, "min_p": 0.5}
        allowed = {"top_k": None, "min_p": 0}
        self.validate(self.request(text=["a", "b"], sampling_params=[allowed, allowed]))
        for entry, control in (({"min_p": None}, "top_k"), ({"temperature": 0}, "min_p")):
            with self.subTest(entry=entry), self.assertRaisesRegex(ValueError, control):
                self.validate(self.request(text=["a", "b"], sampling_params=[allowed, entry]))

    def test_seed_type_range_and_defaults(self):
        for algorithm in ("LinearSpec", "GemmaSelfSpec", None):
            self.manager.server_args.dllm_algorithm = algorithm
            self.manager.preferred_sampling_params = None
            for seed in (None, -(2**63), -1, 0, 1, 2**63 - 1):
                with self.subTest(seed=seed):
                    self.validate(self.request(text="a", sampling_params={"sampling_seed": seed}))
            for seed in (-(2**63) - 1, 2**63, True, 1.0, 1.5, "1", [], {}):
                with self.subTest(seed=seed), self.assertRaisesRegex(ValueError, "sampling_seed.*64-bit"):
                    self.validate(self.request(text=["a", "b"], sampling_params=[{}, {"sampling_seed": seed}]))
            self.manager.preferred_sampling_params = {"sampling_seed": 2**63}
            self.validate(self.request(text="a", sampling_params={"sampling_seed": None}))
            with self.assertRaisesRegex(ValueError, "sampling_seed"):
                self.validate(self.request(text="a", sampling_params={}))

    def test_anthropic_modes_return_the_same_invalid_request_envelope(self):
        from sglang.srt.entrypoints.anthropic.serving import AnthropicServing

        adapted = self.request(text="a", sampling_params={"temperature": 1, "top_k": 65})
        upstream = Mock(tokenizer_manager=self.manager)
        upstream._validate_request.return_value = None
        upstream._convert_to_internal_request.return_value = (adapted, None)
        serving = object.__new__(AnthropicServing)
        serving.openai_serving_chat = upstream
        for handler in (serving._handle_non_streaming, serving._handle_streaming):
            with self.subTest(handler=handler.__name__):
                reply = asyncio.run(handler(None, None, None))
                self.assertEqual(reply.status_code, 400)
                body = json.loads(reply.body)
                self.assertEqual(body["type"], "error")
                self.assertEqual(body["error"]["type"], "invalid_request_error")
                self.assertIn("top_k=65", body["error"]["message"])
        upstream._handle_non_streaming_request.assert_not_called()
        self.manager.server_args.dllm_algorithm = None
        self.assertIsNone(serving._qwen_sampling_error(adapted))

    def test_ollama_forwards_only_the_active_profiles_controls(self):
        from sglang.srt.entrypoints.ollama.serving import OllamaServing

        handler = OllamaServing(self.manager)
        options = {"seed": 1, "top_k": 64, "min_p": 0, "num_predict": 8}
        adapted = handler._prepare_generate_request(SimpleNamespace(options=options, stream=True), text="a")
        self.assertEqual(adapted.sampling_params, {"sampling_seed": 1, "top_k": 64, "min_p": 0, "max_new_tokens": 8})
        self.manager.server_args.dllm_algorithm = None
        self.assertEqual(handler._convert_options_to_sampling_params(options), {"seed": 1, "top_k": 64, "max_new_tokens": 8})

    def test_ollama_streams_terminal_text_and_passes_chat_token_ids(self):
        from sglang.srt.entrypoints.ollama.protocol import OllamaChatRequest, OllamaGenerateRequest
        from sglang.srt.entrypoints.ollama.serving import OllamaServing

        self.manager.served_model_name = "qwen"
        self.manager.tokenizer = Mock()
        self.manager.tokenizer.apply_chat_template.side_effect = (
            lambda messages, **options: [10, 20] if options.get("return_dict") is False else {"input_ids": [10, 20]}
        )

        async def generate(req, raw_request):
            if req.text is None:
                self.assertEqual(req.input_ids, [10, 20])
            self.assertEqual(req.sampling_params["sampling_seed"], 1)
            yield {"text": "pre", "meta_info": {"finish_reason": None}}
            yield {"text": "prefix", "meta_info": {"finish_reason": {"type": "length"}}}

        self.manager.generate_request = generate
        handler = OllamaServing(self.manager)
        options = {"model": "qwen", "stream": True, "options": {"seed": 1, "top_k": 64}}

        async def collect(call, request):
            response = await call(request, None)
            chunks = [json.loads(line) async for line in response.body_iterator]
            return [(c["response"] if "response" in c else c["message"]["content"], c["done"]) for c in chunks]

        for call, request in (
            (handler.handle_generate, OllamaGenerateRequest(prompt="a", **options)),
            (handler.handle_chat, OllamaChatRequest(messages=[{"role": "user", "content": "a"}], **options)),
        ):
            with self.subTest(route=call.__name__):
                self.assertEqual(asyncio.run(collect(call, request)), [("pre", False), ("fix", False), ("", True)])

    def test_batch_rejected_before_normalization_or_dispatch(self):
        self.manager.auto_create_handle_loop = Mock()
        self.manager.validate_solospec_sampling = self.validate
        obj = self.request(text=["a", "b"], sampling_params=[{"top_k": 20}, {"top_k": 65}])
        with patch.object(obj, "normalize_batch_and_arguments") as normalize:
            with self.assertRaisesRegex(ValueError, "top_k"):
                asyncio.run(self.generate(obj).__anext__())
            normalize.assert_not_called()

    def test_other_algorithms_models_and_sampling_paths(self):
        obj = self.request(text="hello", sampling_params={"top_k": 65, "min_p": 0.5})
        for algorithm in (None, "GemmaSelfSpec"):
            self.manager.server_args.dllm_algorithm = algorithm
            self.validate(obj)
        self.manager.server_args.dllm_algorithm = "LinearSpec"
        with patch.dict("os.environ", {"SGLANG_DLLM_TREE_T1_TARGET_SAMPLE_BRIDGE": "0"}):
            self.validate(obj)
        self.config.architectures = ["NemotronHForCausalLM"]
        self.validate(obj)


if __name__ == "__main__":
    unittest.main()

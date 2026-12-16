# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Check that common input errors are reported before the CUDA target is loaded."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import run_pytorch


class ReaderInputsTest(unittest.TestCase):
    def test_invalid_inputs_precede_target_load(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            cases = [
                (["generate", "--prompt", "hello", "--max-new-tokens", "0"], SystemExit),
                (["generate", "--prompt", "hello", "--trained-adapter", str(folder)], SystemExit),
            ]
            for args, error in cases:
                with self.subTest(args=args), patch.object(sys, "argv", ["reader", *args]), \
                        patch.object(run_pytorch, "snapshot_download") as fetch, \
                        patch.object(run_pytorch, "load_tokenizer") as tokenizer, \
                        patch.object(run_pytorch, "load_base") as load, \
                        contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(error):
                        run_pytorch.main()
                    fetch.assert_not_called()
                    tokenizer.assert_not_called()
                    load.assert_not_called()

    def test_missing_released_head_precedes_target_load(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            for name in ("solospec_config.json", "adapter_config.json", "adapter_model.safetensors"):
                (folder / name).touch()
            args = ["reader", "generate", "--pair", str(folder), "--prompt", "hello"]
            with patch.object(sys, "argv", args), \
                    patch.object(run_pytorch, "load_tokenizer") as tokenizer, \
                    patch.object(run_pytorch, "load_base") as load:
                with self.assertRaisesRegex(FileNotFoundError, "tree_head/model.safetensors"):
                    run_pytorch.main()
                tokenizer.assert_not_called()
                load.assert_not_called()


if __name__ == "__main__":
    unittest.main()

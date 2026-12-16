# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Compatibility hooks for the Linux arm64 SGLang image on GB200.

The patched FlashInfer 0.6.15 package builds its own sm_100a kernels. Hide the
image's prebuilt FlashInfer packages to avoid loading incompatible binaries.
SGLANG_FLASHINFER_LOAD_EXISTING_JIT=1 enables reuse of a compiled JIT library.

SGLang imports optional QoQ and DeepSeek MLA kernels during startup. Register
stubs for names absent from sglang-kernel 0.4.6.post1. Qwen does not use these
kernels and calling a stub raises an error.
"""
import importlib.util
import os
import sys


def _load_existing_flashinfer_jit() -> None:
    if os.environ.get("SGLANG_FLASHINFER_LOAD_EXISTING_JIT", "0") != "1":
        return
    try:
        from flashinfer.jit.core import JitSpec
    except Exception:
        return
    if getattr(JitSpec, "_sglang_load_existing_installed", False):
        return
    original = JitSpec.build_and_load

    def build_and_load_existing(self):
        if self.jit_library_path.is_file():
            return self.load(self.jit_library_path)
        return original(self)

    JitSpec.build_and_load = build_and_load_existing
    JitSpec._sglang_load_existing_installed = True
    sys.stderr.write("sitecustomize (gb200): loading existing FlashInfer JIT libraries without a Ninja freshness rebuild\n")


_HIDDEN = {"flashinfer_jit_cache", "flashinfer_cubin"}
_orig_find_spec = importlib.util.find_spec


def _find_spec(name, package=None):
    if name in _HIDDEN:
        return None
    return _orig_find_spec(name, package)


importlib.util.find_spec = _find_spec
_load_existing_flashinfer_jit()

_SGL_KERNEL_STUBS = ("qserve_w4a8_per_chn_gemm", "qserve_w4a8_per_group_gemm", "bmm_fp8", "flash_mla_decode",
                     "flash_mla_get_workspace_size")


class _SglKernelStubFinder:
    """After sgl_kernel is imported, add raising stubs for the names in _SGL_KERNEL_STUBS that it lacks."""

    def find_spec(self, name, path=None, target=None):
        if name != "sgl_kernel":
            return None
        sys.meta_path.remove(self)
        try:
            spec = _orig_find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
            return spec
        orig_exec = spec.loader.exec_module

        def exec_module(module):
            orig_exec(module)
            for n in _SGL_KERNEL_STUBS:
                if not hasattr(module, n):
                    def _missing(*args, _n=n, **kwargs):
                        raise RuntimeError(f"sgl_kernel.{_n} is not in the GB200 image's sglang-kernel build (GB200 stub)")
                    setattr(module, n, _missing)

        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, _SglKernelStubFinder())

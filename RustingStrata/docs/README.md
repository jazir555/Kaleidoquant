# Docs

Install, quick start and the headline numbers are in the [README](../README.md).

## Guides

- [USAGE.md](USAGE.md): every command and flag, the chat page, the server API, prompt caching, several GPUs.
- [MODELS.md](MODELS.md): supported models and GGUF types, and the notes for each model.
- [HOSTING.md](HOSTING.md): running a server for other people (keys, TLS, systemd, usage log).
- [CALIBRATION.md](CALIBRATION.md): `rustingstrata calibrate` and the file it writes.
- [VISION.md](VISION.md): image input.
- [LORA.md](LORA.md): LoRA and abliteration adapters.
- [SUPPORTED_GPUS.md](SUPPORTED_GPUS.md): every GPU tried so far.
- [AMD.md](AMD.md): known AMD issues and what to send in a report.
- [HIP.md](HIP.md): the HIP (ROCm) backend for AMD cards.
- [DEEPSEEK_L40S.md](DEEPSEEK_L40S.md): settings for DeepSeek-V4.1 on 2x L40S, not yet measured on that machine.
- [KLSB.md](KLSB.md): the Kaleidoscope KLSB lossless Q4 sidecar (v2/v4), Wave 2c q12h CPU hot-loop parity, exact compact-pool size measurements, completed CUDA/HIP/Vulkan GPU v4 support and limitations, knobs, `klsb_tool` and parity checking.
- [KLSB_FORMAT.md](KLSB_FORMAT.md): KLSB v2/v4 sidecar format, reconstruction math, exact dot order and design history.
- [IMPLEMENTATION.md](IMPLEMENTATION.md): master feature/status tracker for KLSB/Q4 performance (Wave 2a/2b CPU/GPU, Wave 2c KLSB v4 and Wave 2c-GPU-v4), Wave 3a-gpu PLE offload, Wave 3b GPU/CPU TreeGraft tree runtime, Engram/PLE and SoloSpec (runtime integration in progress), with verification and benchmark plan.
- [SPECULATION.md](SPECULATION.md): TreeGraft shared tree-speculation core and CPU/GPU tree-runtime status (CUDA `attn_tree`, exact fallbacks, CLI/serve/bench flags), API, invariants and remaining adapters.
- [ENGRAM.md](ENGRAM.md): Engram/PLE status, tokenizer compression, shared exact helpers, diagnostics, GPU offload/pin/prewarm/prefetch knobs and experimental Engram-Nine MPHF tier.
- [SOLOSPEC.md](SOLOSPEC.md): SoloSpec survey, native Rust core and tree/layout hook status, runtime draft-lane/carry/GPU-scorer integration plan.

## Benchmark history

- [BENCHMARKS.md](BENCHMARKS.md): every model against llama.cpp, other engines where measured, and KLSB/PLE runtime defaults, test status and tuning probes (real-model post-change benchmarks pending final integration).

Raw results of single runs:

- [baseline.md](baseline.md): llama.cpp baseline and `--n-cpu-moe` sweep on the RTX 3060.
- [m2-results.md](m2-results.md): GPU forward and parity.
- [m4-results.md](m4-results.md): chunked prefill.
- [m6-results.md](m6-results.md): v1.0 gate run against llama.cpp.
- [V100-results.md](V100-results.md): V100 parity and benchmarks, written by `tools/bench_v100.sh`.
- [datacenter-nvidia-results.md](datacenter-nvidia-results.md): A100, A30, L40S and H100 test runs and benchmarks.
- [qwen4-long-context-results.md](qwen4-long-context-results.md): community run, Qwen4-35B-A3B tool calls and code from
  64K to 512K context on an RTX 4070 Ti 12 GB.

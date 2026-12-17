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
- [KLSB.md](KLSB.md): the Kaleidoscope KLSB lossless Q4 sidecar (v2/v4), final real-model GPU/CPU exact, lossy, long-prompt and TreeGraft n-gram measurements (RTX 4070 SUPER, Qwen4-35B-A3B Q4_0 + engram.v2.klsb), Wave 2c q12h CPU hot-loop parity, compact-pool size measurements, completed CUDA/HIP/Vulkan GPU v4 support, final integration fixes, test status and limitations, knobs, `klsb_tool` and parity checking.
- [KLSB_FORMAT.md](KLSB_FORMAT.md): KLSB v2/v4 sidecar format, reconstruction math, exact dot order and design history.
- [IMPLEMENTATION.md](IMPLEMENTATION.md): master final status tracker for KLSB/Q4 performance (Wave 2a/2b/2c, v4 and Wave 2c-GPU-v4), PLE host integration and GPU offload/direct pinned-UVA gather, TreeGraft CPU/GPU tree runtime and fused tree scan, Engram/PLE and SoloSpec, with final measurements, observed tests, smoke fixes, explicit remaining gaps and verification plan.
- [SPECULATION.md](SPECULATION.md): TreeGraft shared tree-speculation core and CPU/GPU tree-runtime status (CUDA `attn_tree`, fused conv/DeltaNet scan, exact fallbacks, CLI/serve/bench flags), real-model ngram measurement, API, invariants and remaining adapters/gaps (live CLI rejects tree+draft-head, dynamic tree verification topology, Qwen4Exp draft lane, packed lane not implemented).
- [ENGRAM.md](ENGRAM.md): Engram/PLE status, tokenizer compression, shared exact helpers, diagnostics, host PLE row cache, CUDA offload/pin/prewarm/prefetch and direct pinned/UVA PLE gather, experimental Engram-Nine MPHF tier, and remaining unmeasured PLE-offload benchmarks.
- [SOLOSPEC.md](SOLOSPEC.md): SoloSpec survey, native Rust core, two-pass GPU-native draft runtime + fused compact top-K/log-softmax + graph-captured draft subgraph + device LiteTree scorer, verifier carry, functional middle-drafter adapters, final tests and explicit gaps (Qwen4Exp-family draft lane not wired, one-pass packed lane/sparse draft attention designed not implemented, real-model SoloSpec/PLE-offload/tree-v4 benchmarks not measured).

## Benchmark history

- [BENCHMARKS.md](BENCHMARKS.md): every model against llama.cpp, other engines where measured, and KLSB runtime defaults, final real-model measurements (GPU exact 3.38 tok/s `--no-spec`, default auto ngram 2.90, lossy Q4 34.05, CPU exact n16 1.07, long-prompt 1.75 prompt tok/s, TreeGraft ngram gen 3.57; RTX 4070 SUPER, Qwen4-35B-A3B Q4_0 + engram.v2.klsb, native release, greedy), test status and tuning probes. Real-model SoloSpec/PLE-offload/tree-v4 benchmarks were not measured.

Raw results of single runs:

- [baseline.md](baseline.md): llama.cpp baseline and `--n-cpu-moe` sweep on the RTX 3060.
- [m2-results.md](m2-results.md): GPU forward and parity.
- [m4-results.md](m4-results.md): chunked prefill.
- [m6-results.md](m6-results.md): v1.0 gate run against llama.cpp.
- [V100-results.md](V100-results.md): V100 parity and benchmarks, written by `tools/bench_v100.sh`.
- [datacenter-nvidia-results.md](datacenter-nvidia-results.md): A100, A30, L40S and H100 test runs and benchmarks.
- [qwen4-long-context-results.md](qwen4-long-context-results.md): community run, Qwen4-35B-A3B tool calls and code from
  64K to 512K context on an RTX 4070 Ti 12 GB.

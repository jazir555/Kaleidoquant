# SoloSpec

[![Paper](https://img.shields.io/badge/Paper-PDF-red)](https://nvlabs.github.io/SoloSpec/downloads/SoloSpec.pdf)
[![Website](https://img.shields.io/badge/Project-Website-blue)](https://nvlabs.github.io/SoloSpec/)

SoloSpec lets a language model draft and verify with the same weights. A LoRA adapter proposes several tokens in parallel, and the frozen target verifies which tokens to keep. Two-pass SoloSpec runs drafting and verification in sequence. One-pass SoloSpec verifies the current proposal while drafting the next in the same forward pass.

[![How SoloSpec works. A draft adapter proposes four tokens in parallel, then the base model verifies the block.](docs/assets/how-solospec-works.gif)](https://nvlabs.github.io/SoloSpec/#demo)

## News

- **Dec 12, 2026** · Released [checkpoints](https://huggingface.co/collections/nvidia/solospec) for Qwen3.8, DiffusionGemma and Nemotron 3.5 Lightning.

## Model Zoo

Checkmarks show [evaluated configurations](https://nvlabs.github.io/SoloSpec/#zoo), with LoRA parameter counts in parentheses.

| Model | Two-pass | One-pass | Checkpoints | Inference |
| --- | :---: | :---: | --- | --- |
| Qwen3.8-27B | ✓ (92M) | ✓ (402M) | [Hugging Face](https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec) | [PyTorch](docs/PYTORCH.md) · [SGLang](serving/sglang_qwen38/README.md) |
| DiffusionGemma 26B-A4B | ✓ (368M) | — | [Hugging Face](https://huggingface.co/nvidia/diffusiongemma-26B-A4B-it-NVFP4-SoloSpec) | [PyTorch](serving/diffusiongemma/README.md#pytorch) · [SGLang](serving/diffusiongemma/README.md#sglang) |
| Nemotron 3.5 Lightning 30B-A3B | ✓ (293M) | — | [Hugging Face](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-SoloSpec) | [PyTorch](serving/nemotron_lightning/README.md) · [vLLM](serving/vllm/nemotron-lightning/README.md) |
| Qwen3.6-35B-A3B | ✓ (260M) | — | Coming soon | — |
| Qwen3.5-9B | ✓ (33.6M) | — | Coming soon | — |
| Qwen3-8B | ✓ (123M) | — | Coming soon | — |
| Gemma-4-31B | ✓ (360M) | ✓ (360M) | Coming soon | — |
| Gemma-4-26B-A4B | ✓ (92M) | — | Coming soon | — |
| Nemotron 3.5 Super VL 120B-A12B | ✓ (818M) | — | Coming soon | — |
| Inkling-2-Mini | ✓ (171M) | — | Coming soon | — |

[Qwen3.8-27B one-pass SGLang code](serving/sglang_qwen38_onepass/README.md) is available. The checkpoint is coming soon.

## Start here

| What you want to run | Start here |
| --- | --- |
| Serve a model | [Serving integrations by engine and model](serving/README.md) |
| Train a draft adapter | [Qwen3-8B online training in PyTorch](train/README.md) · [NVIDIA Model Optimizer setup and recipes](docs/TRAINING.md#nvidia-model-optimizer) for larger models |
| Run inference in PyTorch | [PyTorch examples by model](serving/README.md#pytorch) |
| Replay the Qwen3.8-27B Fibonacci demo | [PyTorch](#pytorch-quick-start-for-qwen38-27b) · [SGLang](#sglang-demo-for-qwen38-27b) |
| Extend an engine with a coding agent | [Best practices](docs/BEST_PRACTICES.md) · [SGLang tuning](docs/SGLANG.md) · [vLLM tuning](docs/VLLM.md) |
| Follow NVIDIA Model Optimizer integration | [SoloSpec pull requests](https://github.com/NVIDIA/Model-Optimizer/pulls?q=is%3Apr+author%3Ah-guo18+head%3Ahaoguo%2Fsolospec) |

## PyTorch quick start for Qwen3.8-27B

**This PyTorch demo is for visualization.** In the paper, we measured Qwen3.8-27B decode throughput with an SGLang-based inference engine. [Run SoloSpec with SGLang](serving/sglang_qwen38/README.md).

The Fibonacci demo compares greedy autoregressive decoding with two-pass SoloSpec on the same BF16 base. The adapter proposes candidate tokens, and the LiteTree head selects branches for the base model to verify. Install the [PyTorch dependencies](docs/PYTORCH.md#install), then run from the repository root.

```bash
export PYTHONPATH="$PWD/pytorch"
python -m solospec.litetree_replay --trace fibonacci.html
```

![Qwen3.8-27B generates the same Fibonacci function in both columns. AR emits one token at a time on the left. Each colored block on the right is one SoloSpec verification step.](docs/assets/qwen38-fibonacci.gif)

[Reproduce the demo](docs/PYTORCH.md#reproduce-the-fibonacci-demo).

## SGLang demo for Qwen3.8-27B

Both lanes run the same NVFP4 target at temperature 1 and batch size 1. Ordinary SGLang autoregressive decoding (left) uses its deterministic PyTorch sampler. SoloSpec (right) uses random numbers differently, so the same seed can produce different answers. The displayed rates include prefill and streaming for this Fibonacci prompt. The paper reports decode throughput across benchmark workloads.

![SGLang generates two answers to the Fibonacci prompt. Tokens appear as they arrive, and each color on the right marks a verified block.](docs/assets/qwen38-sglang-fibonacci/demo.svg)

[Reproduce the SGLang demo](serving/sglang_qwen38/README.md#reproduce-the-fibonacci-demo) · [Recorded token streams](docs/assets/qwen38-sglang-fibonacci/)

NVIDIA-original source is licensed under MIT. Upstream terms and attributions for the patch files are in [THIRD-PARTY.txt](THIRD-PARTY.txt). Each adapter’s Hugging Face model card lists its weight terms.

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

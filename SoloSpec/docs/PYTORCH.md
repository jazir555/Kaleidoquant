# Decode a prompt with Qwen3.8-27B

Generate text with Qwen3.8-27B on one CUDA GPU and compare two-pass SoloSpec with greedy autoregressive decoding on the same BF16 base.

## Install

The BF16 model snapshot contains 55.6 GB of weights. An 80 GB or larger BF16-capable NVIDIA GPU is a practical starting point for a short prompt. On Linux GB300, use Python 3.12 and a CUDA 13-compatible driver. The first command installs PyTorch 2.9.0 with CUDA 13.0 and Triton 3.5.0. For another CUDA environment, select the PyTorch and Triton builds for your platform. Run the remaining commands from the repository root.

```bash
python -m pip install 'torch==2.9.0' --index-url https://download.pytorch.org/whl/cu130
python -m pip install 'transformers==5.8.1' 'peft==0.14.0' 'accelerate==1.15.0' 'safetensors==0.8.0' 'huggingface-hub==1.33.0'
export PYTHONPATH="$PWD/pytorch"
```

On GB300, select the CUDA 13 assembler bundled with the arm64 PyTorch wheel.

```bash
export TRITON_PTXAS_PATH="$(python -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent / "bin" / "ptxas")')"
```

## Decode a prompt

From the repository root, run a prompt and write a standalone HTML replay.

```bash
python -m solospec.decode \
  --prompt "List the integers from one through twelve in ascending order, separated by commas." \
  --max-new-tokens 48 --trace decode.html --check
```

Open `decode.html` and press **Play**. Each highlight shows the text added by an autoregressive step or a verification round. The replay clock includes prefill and any first-run kernel compilation. The trace includes the tree nodes, the accepted path and both terminal token IDs. The `--check` flag exits with an error if any visible token or terminal ID differs. On one GB300, this prompt produced the same 37 visible tokens and EOS in two SoloSpec verification rounds.

For an interactive session, run `python -m solospec.decode --check` and enter one prompt at a time. The model and head stay loaded between prompts. An empty prompt exits.

Both commands pin the BF16 base and the released checkpoint. The loader checks the LoRA weights, learned head and frozen base embedding at startup. Use `--pair` for a local copy or a Hub repository with the same weights, and `--revision` to choose a Hub commit. `--adapter` also accepts a local checkpoint directory containing `litetree/`. A complete copy includes `adapter_config.json`, `adapter_model.safetensors`, `litetree/config.json` and `litetree/head.safetensors`. Use `--model` and `--model-revision` for the base. [BF16 base revision](https://huggingface.co/Qwen/Qwen3.8-27B/tree/1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0) · [SoloSpec checkpoint files](https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec/tree/main)

## Reproduce the Fibonacci demo

The prompt is “Write a Python function that returns the n-th Fibonacci number using memoization, with a short docstring.” Both decoders use greedy decoding with the BF16 base. LiteTree scores candidates from the paired adapter and builds a 32-node tree. The base verifies all root-to-leaf paths in one batch. The recorder checks every output token ID, including the first EOS selected from the base model’s configured stop IDs. When a run reaches its token limit, the trace records a null terminal ID.

```bash
python -m pip install 'pillow==13.0.0'
python -m solospec.litetree_replay --trace fibonacci.html --gif fibonacci.gif
```

The recorder warms both decoding paths and writes the HTML after checking the token IDs. Omit `--gif` to skip Pillow and font rendering. If needed, pass a monospace TrueType font with `--font`.

**These timings are for the PyTorch visualization.** On one GB300, both decoders produced the same 101 output tokens and the same EOS. Greedy AR took 8.98 s and SoloSpec took 7.83 s across 8 tree-verification calls. The block average excludes the first token, which comes from prefill. The replay starts each draft with the verifier’s next token and masks the other 31 positions. It recomputes each verified prefix. The SGLang implementation reuses state and carries verifier predictions into the next draft. [SGLang serving guide](../serving/sglang_qwen38/README.md).

![Greedy Qwen3.8-27B Fibonacci generation. Each color on the right shows one verified block.](assets/qwen38-fibonacci.gif)

## Decode with a custom LoRA

Pass a compatible Qwen3.8-27B LoRA directory to check its output with chain verification and prediction carryover.

```bash
python -m solospec.decode --adapter /path/to/qwen38-adapter \
  --prompt "Tell me the next number after seven." --max-new-tokens 12 --check
```

A custom adapter on the Hub can also be selected with `--adapter` and `--adapter-revision`. For an adapter trained with NVIDIA Model Optimizer, its evaluator loads the base and draft settings from the training recipe. [Model Optimizer setup and evaluation](TRAINING.md#nvidia-model-optimizer) · [Serve Qwen3.8-27B with SGLang](../serving/sglang_qwen38/README.md)

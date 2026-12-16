# Nemotron 3.5 Lightning in PyTorch

## Install

Use Python 3.12 and a BF16-capable CUDA GPU. The reference expands the NVFP4 target weights to BF16, which peaked at 64.2 GB while loading on GB200. Run these commands from the repository root.

```bash
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install transformers==5.8.1 safetensors huggingface_hub
export PYTHONPATH="$PWD/pytorch"
```

## Run the released pair

```bash
python serving/nemotron_lightning/run_pytorch.py generate \
  --prompt 'What is the capital of France? Answer in one word.' --max-new-tokens 24 --check
```

The command downloads the target, adapter and matching LiteTree head. The PyTorch reference recomputes the prefix and branches so you can inspect the proposed tokens, their parent nodes and the accepted path. `--check` compares every generated ID with greedy autoregressive decoding, including the stop token when reached. For an offline run, pass the downloaded target as `--model` and the adapter directory as `--pair`. For serving throughput, use the vLLM integration. [Model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-SoloSpec) · [vLLM guide](../vllm/nemotron-lightning/README.md)

To verify a local Lightning adapter along a single chain, pass `--trained-adapter /path/to/adapter`. The directory must contain `adapter_model.safetensors`, `adapter_config.json` for the pinned base model and revision, and `solospec_config.json` with the adapter’s eight-position drafter settings.

For adapters trained with NVIDIA Model Optimizer, use its evaluator with the same recipe and base model. [Model Optimizer setup and evaluation](../../docs/TRAINING.md#nvidia-model-optimizer)

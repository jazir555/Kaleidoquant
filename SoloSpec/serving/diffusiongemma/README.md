# DiffusionGemma 26B-A4B two-pass SoloSpec

SoloSpec uses DiffusionGemma’s decoder to draft a block of tokens in parallel and verify them in a second pass with causal attention.

## PyTorch

Both integrations load the DiffusionGemma decoder weights with Google’s Gemma 4 configuration and tokenizer for autoregressive generation. Native DiffusionGemma uses iterative denoising.

Run from the SoloSpec repository root. On an NVIDIA GB300, use Python 3.12, CUDA 13, PyTorch 2.9.0, Transformers 5.8.1 and PEFT 0.14.0. The BF16 download is about 52 GB. Install the PyTorch dependencies, then add Pillow for the multimodal model class. [PyTorch installation instructions](../../docs/PYTORCH.md#install)

```bash
python -m pip install 'pillow==13.0.0'
hf download google/diffusiongemma-26B-A4B-it \
  --revision cd40195554d3cfcb56f34b9adfb66efc790ed5b6 \
  --local-dir weights/diffusiongemma-bf16
hf download google/gemma-4-26B-A4B-it config.json tokenizer.json tokenizer_config.json chat_template.jinja \
  --revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 --local-dir weights/gemma4-config
hf download nvidia/diffusiongemma-26B-A4B-it-NVFP4-SoloSpec adapter_model.safetensors adapter_config.json \
  --revision 9d1e816531eeee4d280f39502976efd86e678574 --local-dir weights/diffusiongemma-adapter

# Verify the downloaded BF16 shard bytes once.
(cd weights/diffusiongemma-bf16 && sha256sum -c ../../serving/diffusiongemma/bf16-shards.sha256)

PYTHONPATH="$PWD/code" python serving/diffusiongemma/run_pytorch.py \
  --model weights/diffusiongemma-bf16 --stock weights/gemma4-config --adapter weights/diffusiongemma-adapter \
  --prompt 'Write a Python function that computes the n-th Fibonacci number and explain its time complexity.' \
  --max-new-tokens 96 --check
```

With greedy decoding, `--check` compares every generated token and the stop token with ordinary autoregressive decoding (AR). With `--temperature 1 --seed 1234 --check`, it compares two sampled requests at the same seed. In both modes it checks that the adapter changes the draft logits. The JSON includes the text, token IDs and number of tokens committed per verifier call.

For a local text-attention LoRA, use `--trained-adapter /path/to/adapter` in place of the `--adapter` argument above. The directory must contain `adapter_model.safetensors`, `adapter_config.json`, and a `training.json` with the rank and SHA-256 hashes for both adapter files and both model configurations.

For adapters trained with NVIDIA Model Optimizer, use its evaluator with the same recipe and base model. [Model Optimizer setup and evaluation](../../docs/TRAINING.md#nvidia-model-optimizer)

<a name="sglang-on-gb200"></a>

## SGLang

SGLang serves the NVFP4 target with BF16 attention and KV cache on one GB200, one request at a time. It verifies a linear chain by default. With `--tree`, it builds a 32-node verification tree directly from the draft logits. The checkpoint contains the draft adapter alone.

Open the [tested GB200 container](../sglang_qwen38/README.md#environment) and run these commands from the repository root inside it. The first launch compiles the FlashInfer MoE kernels. The launcher sets the algorithm options for the selected route and clears inherited `SGLANG_DLLM_*` and `SGLANG_TRITON_EXTEND_*` overrides.

```bash
hf download nvidia/diffusiongemma-26B-A4B-it-NVFP4 \
  --revision ec4ff3df205028f4e81c954c2227f9312b3ec2ea \
  --local-dir weights/diffusiongemma-nvfp4
hf download google/gemma-4-26B-A4B-it config.json generation_config.json tokenizer.json tokenizer_config.json chat_template.jinja \
  --revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 --local-dir weights/gemma4-config
hf download nvidia/diffusiongemma-26B-A4B-it-NVFP4-SoloSpec adapter_model.safetensors adapter_config.json \
  --revision 9d1e816531eeee4d280f39502976efd86e678574 --local-dir weights/diffusiongemma-adapter
bash serving/sglang_qwen38/setup.sh --diffusiongemma "$PWD/runtime-gemma"

python3 serving/diffusiongemma/launch_sglang.py \
  --model weights/diffusiongemma-nvfp4 --stock weights/gemma4-config --adapter weights/diffusiongemma-adapter \
  --runtime "$PWD/runtime-gemma" --output "$PWD/run-gemma"
```

From a second shell in the same container, check a greedy request and repeat a sampled request at temperature 1, top-k 20, top-p 0.95 and seed 1234. The checker reads the generated token IDs and validates the two-forward-pass trace on the idle server.

```bash
python3 serving/diffusiongemma/check_sglang.py \
  --tokenizer weights/gemma4-config --stats "$PWD/run-gemma/stats.jsonl"
python3 serving/diffusiongemma/check_sglang.py \
  --tokenizer weights/gemma4-config --stats "$PWD/run-gemma/stats.jsonl" --temperature 1
```

To use the verification tree, launch with `--tree --output "$PWD/run-gemma-tree"`, then use `--tree --stats "$PWD/run-gemma-tree/stats.jsonl"` on the checker. To compare greedy IDs with ordinary autoregressive generation, start a second launcher on another GPU using `CUDA_VISIBLE_DEVICES=1`, `--autoregressive --port 30001` and a separate `--output` directory. Add `--ar-url http://127.0.0.1:30001 --check-stops` to the default greedy check. This compares output IDs and finish reasons for requested stops before, at and after an eight-token cap. The container must have access to both GPUs for this comparison.

The short prompt below checks how the server handles a turn-end token inside an accepted block.

```bash
python3 serving/diffusiongemma/check_sglang.py \
  --tokenizer weights/gemma4-config --stats "$PWD/run-gemma/stats.jsonl" \
  --prompt 'What is 2 + 2? Answer only with the digit.'
```

The chain and tree return HTTP 400 for active token bias, minimum length, repetition penalties or constrained output grammars. For sampled requests, the checker compares two runs on the same server. The chain and tree use different sampling algorithms and can return different text at the same seed. The request checker also verifies the tokenizer’s BOS ID and context limit. For the default launch, pass `--expected-bos-token-id 2 --expected-context-length 4096`. [Request parameters and defaults](../README.md#request-controls) · [Request-control checks](../sglang_qwen38/check_request_controls.py)

### Long-prompt greedy comparison

On the 1,088-token prompt below, both NVFP4 SoloSpec modes first differed from ordinary AR at the ninth greedy token on GB200. The comparison exits with a nonzero status and prints both token sequences. The AR server also changed its greedy output when previously generated tokens were supplied as part of the prompt, even with SGLang’s deterministic inference enabled. [Upstream deterministic inference guide](https://github.com/sgl-project/sglang/blob/fec613184480bd6fc5bfc9967bfb24a6125f684c/docs_new/docs/advanced_features/deterministic_inference.mdx)

```bash
prompt=$(python3 -c 'print("Read these color labels." + " blue" * 1060 + " Explain in one sentence how a histogram represents them.")')
python3 serving/diffusiongemma/check_sglang.py \
  --url http://127.0.0.1:30000 --ar-url http://127.0.0.1:30001 \
  --tokenizer weights/gemma4-config --stats "$PWD/run-gemma/stats.jsonl" \
  --prompt "$prompt" --max-new-tokens 32
```

In sliding-attention layers, each draft position can attend 1,024 positions back and see the entire draft block. Causal prefill, AR and verification see at most 1,024 keys including the current token. For a tree, the boundary depends on each node’s depth. The GPU tests check these window boundaries and the use of each request’s random generator during tree sampling.

```bash
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1
export PYTHONPATH="$PWD/serving/sglang_qwen38/runtime_overrides:$PWD/runtime-gemma/flashinfer_0615:$PWD/runtime-gemma/sglang/python"
python3 serving/diffusiongemma/test_sglang_window.py -v
python3 serving/diffusiongemma/test_tree_sampling.py -v
```

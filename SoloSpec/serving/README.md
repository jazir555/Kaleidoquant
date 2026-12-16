# Serving integrations

Use these guides to run SoloSpec in PyTorch, SGLang or vLLM.

## PyTorch

| Model | Configuration | Run it |
| --- | --- | --- |
| DiffusionGemma 26B-A4B | BF16 causal decoder | [Install and check greedy and sampled generation](diffusiongemma/README.md#pytorch) · [Model card](https://huggingface.co/nvidia/diffusiongemma-26B-A4B-it-NVFP4-SoloSpec) |
| Nemotron 3.5 Lightning 30B-A3B | NVFP4 target expanded to BF16 | [Decode a prompt and check greedy token IDs](nemotron_lightning/README.md#run-the-released-pair) |
| Qwen3.8-27B | Two-pass, BF16 target | [Decode a prompt](../docs/PYTORCH.md#decode-a-prompt) · [Fibonacci demo](../docs/PYTORCH.md#reproduce-the-fibonacci-demo) |

## SGLang

| Model | Configuration | Run it |
| --- | --- | --- |
| DiffusionGemma 26B-A4B | NVFP4 target, chain or tree verification | [Launch and compare with autoregressive decoding](diffusiongemma/README.md#sglang) · [Model card](https://huggingface.co/nvidia/diffusiongemma-26B-A4B-it-NVFP4-SoloSpec) |
| Qwen3.8-27B | Two-pass, NVFP4 target | [Launch the server](sglang_qwen38/README.md#serve-qwen38-27b) · [Two-pass model card](https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec) |
| Qwen3.8-27B | One-pass, NVFP4 target | [Code only](sglang_qwen38_onepass/README.md) · checkpoint coming soon |

### Request controls

On the native generation, OpenAI completions and chat completions endpoints, Qwen and DiffusionGemma reject the settings below with HTTP 400 before generation or streaming starts. Use ordinary autoregressive decoding for requests that need them.

| Setting | Rejected values |
| --- | --- |
| `logit_bias` | Nonempty token-bias map |
| `min_new_tokens` (`min_tokens` on the OpenAI API) | Positive minimum length |
| `presence_penalty`, `frequency_penalty` | Values other than 0 |
| `repetition_penalty` | Values other than 1 |
| `regex`, `ebnf`, `json_schema`, `structural_tag` | A supplied grammar, including an OpenAI `response_format` or tool choice that produces one |

Stop tokens, an empty bias map, neutral penalties and plain-text responses work with speculative decoding. [Live request checker](sglang_qwen38/check_request_controls.py)

For sampled requests with `n > 1`, choice zero uses the supplied seed. Each later choice increments the seed by one, wrapping from the largest signed 64-bit integer to the smallest.

For Qwen two-pass sampling, use `min_p=0` and `top_k` from 1 to 64, or `top_k=-1` for the full vocabulary.

## vLLM

| Model | Configuration | Run it |
| --- | --- | --- |
| Nemotron 3.5 Lightning 30B-A3B | NVFP4 target | [Install, launch and check a request](vllm/nemotron-lightning/README.md) · [Model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-SoloSpec) |

For a new model, capture a reference block before tuning its kernels. [Best practices](../docs/BEST_PRACTICES.md) · [SGLang tuning](../docs/SGLANG.md) · [vLLM tuning](../docs/VLLM.md)

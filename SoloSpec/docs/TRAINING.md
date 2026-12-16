# Training

The standalone Qwen3-8B PyTorch trainer generates continuations online, updates the draft adapter and saves it for inference. [Qwen3-8B walkthrough](../train/README.md)

## NVIDIA Model Optimizer

For longer runs on larger models, NVIDIA Model Optimizer provides distributed recipes for Qwen3.8-27B, DiffusionGemma, Nemotron Lightning and other models. In a separate Linux training environment with Python 3.11–3.14 and CUDA-enabled PyTorch 2.10 or later, install the public PR revision that contains the recipes, corpus generator and evaluator. [Upstream pull request](https://github.com/NVIDIA/Model-Optimizer/pull/3712)

```bash
git init -q Model-Optimizer
cd Model-Optimizer
git fetch --depth 1 https://github.com/NVIDIA/Model-Optimizer.git 9e1a96255b6184cb7a2184660968004cef275ba1
git checkout --detach FETCH_HEAD
python -m pip install -e '.[hf]' -r examples/speculative_decoding/requirements-solospec.txt
```

Prepare the base specified by your model’s recipe. In an environment with vLLM installed, generate its greedy continuations and save the corpus for training. During fitting, the frozen verifier still scores the adapter’s drafts. [Prepare the base and corpus](https://github.com/NVIDIA/Model-Optimizer/blob/9e1a96255b6184cb7a2184660968004cef275ba1/examples/speculative_decoding/doc/solospec.md#preparing-the-base-and-the-corpus) · [Training recipes](https://github.com/NVIDIA/Model-Optimizer/blob/9e1a96255b6184cb7a2184660968004cef275ba1/examples/speculative_decoding/doc/solospec.md#recipes)

To check a new adapter, run Model Optimizer’s `solospec_tools/measure_acceptance.py` with the same base and recipe used for training. It decodes prompts and reports accepted tokens per verification step. [Evaluate a trained adapter](https://github.com/NVIDIA/Model-Optimizer/blob/9e1a96255b6184cb7a2184660968004cef275ba1/examples/speculative_decoding/doc/solospec.md#measuring-acceptance-length)

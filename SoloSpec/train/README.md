# Qwen3-8B

This standalone PyTorch trainer learns a SoloSpec LoRA adapter on-policy. During training, the adapter drafts a block from your prompt and the frozen Qwen3-8B verifies it. The accepted tokens become the prefix for the next block. The example below saves the adapter and checks its output against greedy decoding. [Qwen3-8B base model](https://huggingface.co/Qwen/Qwen3-8B)

For longer online Qwen3-8B runs, use the [configurations below](#train-a-larger-adapter). For larger models, NVIDIA Model Optimizer’s public SoloSpec PR provides distributed recipes. Generate greedy continuations with the recipe’s prepared base model, then train the adapter offline on that saved corpus. [Check out Model Optimizer and evaluate an adapter](../docs/TRAINING.md#nvidia-model-optimizer) · [Model Optimizer recipes](https://github.com/NVIDIA/Model-Optimizer/blob/9e1a96255b6184cb7a2184660968004cef275ba1/examples/speculative_decoding/doc/solospec.md#recipes)

## Install

Run the commands below from the repository root on a Linux machine with a BF16-capable NVIDIA GPU. Install a CUDA-compatible PyTorch build first. The reference environment used PyTorch 2.9.0 and CUDA 13.0. The first run downloads the roughly 16 GB base weights. To use a local snapshot, pass `model=/path/to/Qwen3-8B` to training and `--model /path/to/Qwen3-8B` to inference.

```bash
python -m pip install 'transformers==5.8.1' 'peft==0.14.0' 'datasets==5.0.1' pyyaml
```

## Train an adapter on two prompts

Create a small JSONL file with one conversation per line. The trainer uses the chat template to format each prompt and generates the continuation on the fly. You can supply your own prompts in the same format.

```bash
cat > prompts.jsonl <<'JSONL'
{"messages":[{"role":"user","content":"Name two colors of the rainbow."}]}
{"messages":[{"role":"user","content":"Explain why snow melts in sunlight."}]}
JSONL

PYTHONPATH=train python -m solospec_train.train train/configs/qwen3_8b_smoke.yaml
```

This example runs two optimizer steps at rank 4. It writes a PEFT adapter to `runs/qwen3_8b_smoke/step_2/` and a loss, gradient norm and acceptance length log to `runs/qwen3_8b_smoke/metrics.jsonl`. It exercises training and reload in a short run. Measured acceptance after two updates depends on the prompt.

At each step, SoloSpec drafts a 32-token block with LoRA enabled and bidirectional attention inside the block. The frozen base verifies the proposal with causal attention. The trainer updates the adapter on the accepted prefix and first disagreement using expected-length and cross-entropy losses. The verifier’s correction and its predictions for later positions seed the next block. [Trainer](solospec_train/train.py) · [Loss functions](solospec_train/loss.py)

## Decode and validate

Use a held-out prompt to test the saved adapter. The following command runs the two-pass decoder and greedy autoregressive decoding on the same frozen weights.

```bash
PYTHONPATH=code python -m solospec_eval_full.evaluator \
  --adapter runs/qwen3_8b_smoke/step_2 \
  --prompt "What is 2 plus 3? Answer with just the number." \
  --max-new-tokens 16 --compare-ar
```

Read `solospec.generated_text` for the answer, `solospec.accepts` for tokens committed in each verifier call, and `matching_content_token_ids` for the comparison. The report includes both token-ID lists. It excludes a terminal EOS from the comparison because the autoregressive report includes that marker and the two-pass report ends immediately before it. The switch reports a mismatch when the generated content differs. Omit `--compare-ar` to run just the SoloSpec decoder, or change `--prompt` to try another question.

The reference uses greedy BF16 inference. The two-pass verifier suppresses the draft mask token, while the plain autoregressive baseline uses its ordinary vocabulary. Block scoring and single-token scoring can also resolve near-tied BF16 logits differently. Use the comparison on prompts that matter to your application. [Decoding loops](../code/solospec_eval_full/arms.py)

## Train a larger adapter

The Qwen3-8B quick-start recipe samples four prompt subsets from Nemotron Post-Training Dataset v2 and runs 300 updates on one GPU. The first run downloads several GB of data. Obtain access to the dataset and authenticate with Hugging Face before using that recipe. The two-prompt example above uses only your local JSONL file. [Dataset](https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v2)

```bash
PYTHONPATH=train python -m solospec_train.train train/configs/qwen3_8b_quickstart.yaml
```

To decode its output, pass `--adapter runs/qwen3_8b_quickstart/step_300` to the same inference command. The full 30,000-step recipe also samples local Cascade-2 prompt pools. Set the paths under `data` in the full configuration before running it. Both longer recipes keep 16 live prompts per GPU by default. Choose a slot count and context length that fit your GPU, and set `blocks_per_step` to a positive multiple of the slot count times the number of GPUs. The one-GPU smoke configuration uses one slot. [Quick-start configuration](configs/qwen3_8b_quickstart.yaml) · [Full training configuration](configs/qwen3_8b.yaml)

```bash
PYTHONPATH=train torchrun --nproc_per_node 2 -m solospec_train.train train/configs/qwen3_8b.yaml
```

To continue a run, pass `resume=<latest-step-directory>` with the same `output_dir`. The newest complete checkpoint retains the optimizer in `trainer_state.pt`. To start a fresh optimizer from an older adapter, use `init_adapter=<step-directory>` and a new output directory. If an older trainer left an incomplete checkpoint, use the recovery path printed by the trainer with a fresh `output_dir`.

## License

The NVIDIA training and inference source is distributed under MIT. The base model and any separately downloaded training data carry their own terms. [Source license](../LICENSE) · [Third-party notices](../THIRD-PARTY.txt)

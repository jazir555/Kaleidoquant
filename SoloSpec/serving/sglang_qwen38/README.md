# Qwen3.8-27B SoloSpec on SGLang

Serve Qwen3.8-27B with SoloSpec and the NVFP4 target on one GB200. [Model card](https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec)

## Environment

On a Linux arm64 GB200 host with Docker and the NVIDIA Container Toolkit, start the pinned SGLang image from the repository root. [Upstream Dockerfile](https://github.com/sgl-project/sglang/blob/d59c1ddf70ee17fcc41c053ed38bd60bc6cc28cc/docker/Dockerfile) · [Image build](https://github.com/sgl-project/sglang/actions/runs/31445490400)

```bash
IMAGE=lmsysorg/sglang@sha256:ee63304703432429d55cf2e4579b70c5a334ed4cc49194fb5290c077fcbbd4a0
docker pull --platform linux/arm64 "$IMAGE"
docker run --rm -it --name solospec-qwen38 --platform linux/arm64 --gpus device=0 \
  --shm-size=16g --mount "type=bind,source=$PWD,target=/work" --workdir /work "$IMAGE" bash
```

## Serve Qwen3.8-27B

From the repository root inside the container, run

```bash
cd serving/sglang_qwen38
bash setup.sh "$PWD/runtime"
python3 launch.py --runtime "$PWD/runtime" --output "$PWD/run"
```

The launcher downloads and verifies `nvidia/Qwen3.8-27B-SoloSpec` at `2e1c77c5e46b2553cb15bafde6ea8a33852eb879` and `nvidia/Qwen3.8-27B-NVFP4` at `482ca0f3832238542f8f5295dde86b5f22711d80`. The first launch compiles the kernels. To use local weights, pass the adapter and LiteTree head directory to `--pair` and the target directory to `--model-dir`. With a Hub ID, `--revision` selects the checkpoint revision. [Checkpoint files](https://huggingface.co/nvidia/Qwen3.8-27B-SoloSpec/tree/main) · [NVFP4 target](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4/tree/482ca0f3832238542f8f5295dde86b5f22711d80)

Rerun the same setup command to upgrade an existing Qwen runtime. The launcher checks the installed request handler, sampler and scheduler and prints the upgrade command if a file differs.

Once the server is ready, run `docker exec -it solospec-qwen38 bash` from a second host terminal. In that shell, send a greedy request and a seeded sampling request.

```bash
cd /work/serving/sglang_qwen38
python3 check_litetree.py --stats "$PWD/run/stats.jsonl"
python3 check_litetree.py --stats "$PWD/run/stats.jsonl" --temperature 1 --seed 1234
```

Run these checks against an idle server. Each one prints the generated text and compares the token counts in the streamed output blocks with the learned-head trace for that request. Coalesced stream events or missing route records make the check fail. The trace identifies the configured provider and counts emitted tokens per block. To check the parents delivered to verification after changing the worker, capture those indices at both scoring and verification. Run `python3 test_check_litetree.py` to exercise the checker’s missing-round and fallback cases.

To check stop handling, run `python3 check_litetree_stops.py --stats "$PWD/run/stats.jsonl"` in the same shell. The checker places a stop token inside a verified block and tries output limits just before, at and after the token. A stop before the limit must return `stop` with the requested ID. Reaching the limit returns `length`. Use `--prompt` to test another prompt.

Omit the seed for a fresh sample. To repeat a run on the same server, pass a signed 64-bit integer as native `sampling_seed`, OpenAI completion or chat `seed`, or Ollama `options.seed`. Results can vary across server launches.

Use `min_p=0` and `top_k` from 1 to 64, or `top_k=-1` for the full vocabulary. The server returns HTTP 400 before generation for nonzero `min_p` or `64 < top_k < vocab_size`. At verification, this two-pass runtime renormalizes the top-k probabilities before applying top-p. Ordinary SGLang applies both filters jointly. Run `python3 check_request_controls.py --qwen-two-pass` to test these limits. [Other request controls](../README.md#request-controls)

## Reproduce the Fibonacci demo

Run these commands from the repository root inside the serving container with one GPU. Choose a new output directory for each recording. [Container setup](#environment)

```bash
recipe="$PWD/serving/sglang_qwen38"
bash "$recipe/setup.sh" "$recipe/runtime"
model=$(python3 -c 'from huggingface_hub import snapshot_download; print(snapshot_download("nvidia/Qwen3.8-27B-NVFP4", revision="482ca0f3832238542f8f5295dde86b5f22711d80"))')
python3 -m pip install 'pillow==13.0.0'
bash "$recipe/run_fibonacci_demo.sh" "$recipe/runtime" "$model" "$PWD/runs/sglang-fibonacci"
```

The script starts ordinary SGLang AR, warms it with a different prompt, records the Fibonacci request, and then does the same for SoloSpec on the same GPU. It writes both token streams, `fibonacci.svg` and `fibonacci.gif` to the output directory. The recorder checks the target, adapter and learned head by hash and matches each colored block to a two-pass verification record.

Both runs use the same prompt token IDs, NVFP4 target, batch size 1, temperature 1, top-k 20, top-p 1, seed 1234 and a 256-token cap, with thinking off. Both use batch-one decode CUDA graphs and disable the radix cache. The AR baseline uses SGLang’s deterministic PyTorch sampler with overlap scheduling enabled. AR and SoloSpec draw random numbers differently. Kernel rounding can also affect close token scores.

In the recorded run on one GB300, AR returned 87 tokens in 1.230 s (70.7 tokens/s). SoloSpec returned 118 tokens in 0.404 s (292.1 tokens/s) across 12 verified blocks. SGLang clipped the last block from 20 verified tokens to 18 at EOS (ID 248046). Both rates count the tokens the client received and include prefill and streaming. [Recorded token streams](../../docs/assets/qwen38-sglang-fibonacci/)

To replay the published recording on a CPU, install Pillow as above and render the saved streams from the repository root.

```bash
data=docs/assets/qwen38-sglang-fibonacci
python3 serving/sglang_qwen38/fibonacci_demo.py render \
  --ar "$data/ar.json" --solospec "$data/solospec.json" --gif fibonacci.gif --svg fibonacci.svg
```

## Runtime details

The adapter drafts a block of tokens. The LiteTree head scores candidates using the draft hidden states and frozen target embeddings. The NVFP4 target verifies the selected branches with the adapter disabled. The PyTorch demo uses the same adapter and head with a BF16 target. [Scoring provider](litetree_provider.py) · [PyTorch Fibonacci demo](../../docs/PYTORCH.md#reproduce-the-fibonacci-demo)

The installer applies the SoloSpec, learned scoring and block-stop patches to the pinned SGLang source. It also patches three Python files in FlashInfer 0.6.15. The container import hooks select the patched FlashInfer package and provide stubs for optional kernels missing from SGLang Kernel 0.4.6.post1. [Upstream SGLang revision](https://github.com/sgl-project/sglang/commit/fec613184480bd6fc5bfc9967bfb24a6125f684c) · [Patches](patches/) · [Block-stop patch](../diffusiongemma/sglang-block-stop.patch) · [Container import hooks](runtime_overrides/sitecustomize.py)

## Credits

The SGLang and FlashInfer changes were written by Pavlo Molchanov (NVIDIA). SGLang and FlashInfer
are Apache-2.0 licensed. The patches are distributed under those projects' license terms.

Upstream copyrights and third-party license exceptions remain applicable. See
[THIRD-PARTY.txt](../../THIRD-PARTY.txt), [LICENSES/](../../LICENSES/), and the
[patch attribution inventory](../../LICENSES/patch-attribution.json).

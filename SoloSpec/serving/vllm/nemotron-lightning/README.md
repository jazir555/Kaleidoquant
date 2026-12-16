# Serve Nemotron 3.5 Lightning with vLLM

vLLM uses SoloSpec to draft and verify a tree of candidate tokens with Nemotron 3.5 Lightning. [Model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-SoloSpec) · [NVFP4 base](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4/tree/cc84af2fe71647d87f4486c064f320e1e7535243)

## Download and prepare

This setup serves one request at a time on a Linux arm64 GB200 host. Install Docker with NVIDIA GPU access, Git, Python 3 and the Hugging Face CLI (`hf`). The installer combines the pinned image’s vLLM wheel with the LiteTree and shared expert-routing changes for the Nemotron worker. [Source pins and package digests](runtime.py) · [LiteTree](https://github.com/vllm-project/vllm/pull/71391) · [Shared routing](https://github.com/vllm-project/vllm/pull/71888) · [Nemotron worker](https://github.com/vllm-project/vllm/pull/71887)

From the SoloSpec repository root, set `SOLOSPEC_DATA` to a writable absolute directory. Allow about 30 GB for the models, prepared adapter and sources, plus space for the container and runtime caches.

```bash
DATA="${SOLOSPEC_DATA:?Set SOLOSPEC_DATA to an absolute directory for this run}"
RECIPE="$PWD/serving/vllm/nemotron-lightning"
mkdir -p "$DATA"
hf download nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 \
  --revision cc84af2fe71647d87f4486c064f320e1e7535243 --local-dir "$DATA/base"
hf download nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-SoloSpec \
  adapter_config.json adapter_model.safetensors solospec_config.json tree_head/model.safetensors \
  --revision f9c7def3ab037179d21803b6bc9315cfd827008f --local-dir "$DATA/hub"
python3 "$RECIPE/runtime.py" compose --cache "$DATA/source-cache" --output "$DATA/source"
IMAGE=vllm/vllm-openai@sha256:c8f186a295a1b32d7b7a7fd0ce5848961e9a3bcab4b1e47a2f840a66450920d6
docker run --rm -it --gpus device=0 --ipc=host --network host \
  -v "$DATA:/data" -v "$RECIPE:/recipe:ro" --entrypoint /bin/bash "$IMAGE"
```

Inside the container, prepare the runtime and adapter once. `runtime.py` checks the contents of each extracted `vllm/` tree, the combined source digest and the installed wheel version. `prepare.py` checks both model files and both configuration files against the pinned release. Reuse the output directories when restarting the server.

```bash
python3 /recipe/runtime.py install --source /data/source --output /data/runtime
python3 /recipe/prepare.py --adapter /data/hub --output /data/adapter
export PYTHONPATH="/data/runtime${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_USE_V2_MODEL_RUNNER=1
vllm serve /data/base --served-model-name lightning \
  --host 127.0.0.1 --port 8000 --max-num-seqs 1 --max-model-len 4096 \
  --no-enable-prefix-caching --kv-cache-dtype fp8 --mamba-backend flashinfer \
  --speculative-config '{"method":"solospec","num_speculative_tokens":7,"speculator_options":{"adapter_path":"/data/adapter"}}'
```

Look for `Building the LiteTree head tables` in the startup log to confirm the learned scorer initialized. For linear drafting with the same adapter, run `python3 /recipe/prepare.py --adapter /data/hub --output /data/chain --chain` and point `adapter_path` to `/data/chain`. For ordinary autoregressive generation, omit `--speculative-config`.

## Make a request

From a second terminal on the host, wait for `/health` to return HTTP 200. The first request uses greedy decoding. The second samples at temperature 1 with top-p 0.95, top-k 20 and seed 1246.

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"lightning","prompt":"The first eight positive Fibonacci numbers, separated by commas, are","max_tokens":28,"temperature":0,"top_p":1,"seed":1246,"return_token_ids":true}'
curl -fsS http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"lightning","prompt":"The first eight positive Fibonacci numbers, separated by commas, are","max_tokens":28,"temperature":1,"top_p":0.95,"top_k":20,"seed":1246,"return_token_ids":true}'
curl -fsS http://127.0.0.1:8000/metrics | grep -E '^vllm:spec_decode_num_(drafts|draft_tokens|accepted_tokens)_total'
```

Read the counters before and after each request to measure draft rounds, proposed tokens and accepted draft tokens. Use greedy decoding to compare token IDs. Sampled text can vary across runs or decoding modes at the same seed. [Supported sampling settings](https://github.com/vllm-project/vllm/blob/40bf9672f46dc485bb08519dd16d1e6876934500/docs/features/speculative_decoding/litetree.md#limitations)

## Trace a learned tree for one request

For a diagnostic run, restart the tree server inside the container with the worker extension enabled. Keep the same prepared adapter and runtime. The extension counts calls to the learned scoring network on the GPU, including CUDA graph replay. It records the proposed parents and the active verifier rows for the same worker request. The trace synchronizes the GPU, so use the ordinary server command above for timing.

```bash
export PYTHONPATH="/data/runtime:/recipe${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_USE_V2_MODEL_RUNNER=1
export SOLOSPEC_TREE_TRACE=/data/lightning-tree.jsonl
vllm serve /data/base --served-model-name lightning \
  --host 127.0.0.1 --port 8000 --max-num-seqs 1 --max-model-len 4096 \
  --no-enable-prefix-caching --kv-cache-dtype fp8 --mamba-backend flashinfer \
  --worker-extension-cls trace_tree.TraceTreeWorker \
  --speculative-config '{"method":"solospec","num_speculative_tokens":7,"speculator_options":{"adapter_path":"/data/adapter"}}'
```

In a second terminal on the host, send the 48-token train-station prompt. The report uses the returned completion ID. For every recorded speculative decode, `--require-all-learned` checks that a single scoring forward produced a valid parent tree, the verifier used its active rows unchanged, and the learned acceptance callback ran. Prefill steps with placeholder drafts are counted separately. `--require-branch` also checks that at least one verified tree had two children with the same parent. Node 0 is the root and has parent `-1`.

```bash
DATA="${SOLOSPEC_DATA:?Set SOLOSPEC_DATA to the same absolute directory}"
curl -fsS http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"lightning","prompt":"Invent an unexpected opening line for a novel set at a train station.","max_tokens":48,"temperature":1,"top_p":0.95,"top_k":20,"seed":1246,"return_token_ids":true}' \
  -o "$DATA/lightning-completion.json"
python3 serving/vllm/nemotron-lightning/trace_tree.py --trace "$DATA/lightning-tree.jsonl" \
  --response "$DATA/lightning-completion.json" --require-branch
```

## Worker tuning

The Lightning recipe composes pinned revisions from the upstream vLLM pull requests. The learned-tree PR is a draft and its worker can fall back to a chain. Use the request trace above to confirm the verifier received a branched tree. In the draft worker, check that every row uses the same six selected experts per retained MoE layer and that verification uses the target’s ordinary routing. After a forced rejection, compare KV, convolution and recurrent state with a fresh prefill. [Base worker](https://github.com/vllm-project/vllm/pull/71887) · [Optimized MoE path](https://github.com/vllm-project/vllm/pull/71888) · [Learned-tree implementation](https://github.com/vllm-project/vllm/pull/71391)

The upstream fast-path benchmark on GB200 reported 1,247.8 tokens/s per user at an accepted length of 7.88 for the stock worker and 1,432.3 at 7.46 for the optimized worker. Those runs used 300 GSM8K requests at concurrency one. [Upstream benchmark configuration](https://github.com/vllm-project/vllm/pull/71888)

From the fast-path PR checkout with its GPU test dependencies installed, run the worker tests and check the skip summary for the backend you intend to serve. [Pinned tests](https://github.com/vllm-project/vllm/tree/f49c23c6d0d1f20a8776bbb2f7e09f2a7fecb5d8/tests/models/nemotron_h)

```bash
python -m pytest -q -rs tests/models/nemotron_h/test_solospec_draft.py \
  tests/models/nemotron_h/test_solospec_mamba.py \
  tests/models/nemotron_h/test_solospec_moe.py
```

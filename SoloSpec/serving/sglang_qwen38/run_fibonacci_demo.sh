#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Record both lanes on GPU 0 inside the Qwen SGLang serving container.
set -euo pipefail
if [[ $# -ne 3 ]]; then
  echo "Usage: bash run_fibonacci_demo.sh RUNTIME NVFP4_MODEL OUTPUT_DIRECTORY" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
runtime=$(cd "$1" && pwd)
model=$(cd "$2" && pwd)
mkdir -p "$(dirname "$3")"
mkdir "$3" || { echo "Choose a new output directory for each recording." >&2; exit 1; }
out=$(cd "$3" && pwd)
port=${PORT:-30000}
url=http://127.0.0.1:$port
export CUDA_VISIBLE_DEVICES=0 SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1 SGLANG_ENABLE_JIT_DEEPGEMM=0

server_pid=
stop_server() {
  if [[ -n $server_pid ]]; then
    kill -TERM -- "-$server_pid" 2>/dev/null || true
    for _ in {1..15}; do
      kill -0 -- "-$server_pid" 2>/dev/null || break
      sleep 1
    done
    kill -KILL -- "-$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
    server_pid=
  fi
}
trap stop_server EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

record_lane() {
  local lane=$1
  shift
  local log="$out/$lane-server.log"
  # Refuse to record a different service already listening at the requested port.
  python3 -c 'import socket, sys; s=socket.socket(); s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1); s.bind(("127.0.0.1",int(sys.argv[1])))' "$port"
  setsid "$@" > "$log" 2>&1 &
  server_pid=$!
  local deadline=$((SECONDS + 1800))
  # SGLang exposes its HTTP endpoints while startup kernels are still warming.
  until grep -Fq 'The server is fired up and ready to roll!' "$log" &&
        curl -fsS --max-time 10 "$url/health" >/dev/null 2>&1; do
    if ! kill -0 "$server_pid" 2>/dev/null || (( SECONDS >= deadline )); then
      tail -n 30 "$log" >&2
      return 1
    fi
    sleep 2
  done
  local stats=()
  if [[ $lane == solospec ]]; then stats=(--stats "$out/server/stats.jsonl"); fi
  python3 "$here/fibonacci_demo.py" record "$lane" --url "$url" --tokenizer "$model" \
    "${stats[@]}" --output "$out/$lane.json"
  stop_server
}

record_lane ar env PYTHONPATH="$here/runtime_overrides:$runtime/flashinfer_0615:$runtime/sglang/python" \
  python3 -m sglang.launch_server --model-path "$model" --host 127.0.0.1 --port "$port" \
  --encoder-bootstrap-port "$((port+100))" --language-only --trust-remote-code --tp-size 1 \
  --random-seed 1234 --mem-fraction-static 0.78 --attention-backend flashinfer \
  --prefill-attention-backend flashinfer --decode-attention-backend triton \
  --fp4-gemm-backend flashinfer_cutedsl --fp8-gemm-backend auto \
  --linear-attn-decode-backend flashinfer --linear-attn-prefill-backend triton --mamba-ssm-dtype bfloat16 \
  --max-running-requests 1 --cuda-graph-bs-decode 1 --cuda-graph-backend-decode full \
  --cuda-graph-backend-prefill disabled --chunked-prefill-size 8192 --max-mamba-cache-size 1 \
  --disable-radix-cache --page-size 1 --enable-deterministic-inference --sampling-backend pytorch \
  --weight-loader-disable-mmap
record_lane solospec python3 "$here/launch.py" --gpu 0 --port "$port" \
  --runtime "$runtime" --model-dir "$model" --output "$out/server"
python3 "$here/fibonacci_demo.py" render --ar "$out/ar.json" --solospec "$out/solospec.json" \
  --gif "$out/fibonacci.gif" --svg "$out/fibonacci.svg"

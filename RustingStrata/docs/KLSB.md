# Kaleidoscope KLSB sidecar (lossless Q4)

A Q4_0 GGUF can be paired with a KLSB v2 sidecar to get bit-exact BF16 weights and
llama.cpp-exact dot products without changing the primary model file. The Q4_0
file stays the loaded model; the sidecar is mmap'd read-only.

```
rustingstrata generate --model Qwen4-35B-A3B-Q4_0.gguf \
  --klsb Qwen4-35B-A3B-engram.v2.klsb --prompt "The capital of France is" -n 64
```

`KALEIDOSCOPE_KLSB=<path>` does the same as `--klsb`. The sidecar is validated
against the GGUF at load (names, dims, Q4_0 type, bounds).

## Semantics

- Every Q4_0 tensor whose bytes match a sidecar entry is reconstructed as its
  exact BF16 values: per 256-element record `bmp[32] | lo[256] | pool[u16*]`,
  per 32-element Q4_0 group anchor `bf16_ceil((q-8-0.5)*d)`, lex delta, escape
  bitmap/pool. See `KLSB_FORMAT.md` in the Kaleidoscope quant project.
- Tensor sub-views (row splits such as `attn_qkv_gate` or
  `hc_*_down_inject`, and expert slices) resolve their `elem_base` via
  `Klsb::match_slice`.
- Dot products use the reference order: activations are rounded to BF16 (RNE,
  quiet NaN) before the dot; 32 lane accumulators are summed sequentially over
  ascending 32-element groups with separate round-to-nearest multiply and add
  (no FMA contraction); the final tree is
  `c(k) = (acc[k]+acc[16+k]) + (acc[8+k]+acc[24+k])`,
  `g0..g3 = c[0..4]+c[4..8]`, result `(g0+g2)+(g1+g3)`; tensor `scale` is applied
  once at the end.
- Tensors without a sidecar entry keep the existing kernels (mixed layers work).

## Paths

- CPU (`src/klsb.rs`, `src/model.rs`, `src/cpu_moe.rs`): exact dot for dense
  matvec/matmul and prefill, exact rows for `token_embd` and
  `per_layer_token_embd` (embedding/PLE), exact MoE paths for all CPU expert
  wrappers (`experts`, `expert_rows*`, `DecodeExpertScratch`,
  `MultiExpertScratch`). This overrides the Q8_K/FMA `--fast-cpu` kernels when
  a sidecar entry is present.
- CUDA (`src/cuda/kernels.cu`, `src/cuda/mod.rs`, `src/expert_cache.rs`,
  `src/gpu_model.rs`, `src/gpu_model/prefill.rs`): `klsb_matvec` (dense
  GEMV/GEMM and `act` 0/1/2), `klsb_moe_gemv` (expert decode, slot-addressed
  with per-slot sidecar index and record sections in the expert pools),
  `klsb_dequant`. Dense sidecar buffers are uploaded per tensor (mapped host
  fallback if VRAM/margin refuses them). Sidecar-backed dense SwiGLU writes
  f32 activations instead of quantized ones. KLSB expert prefill is routed to
  the CPU exact path. Mapped experts / host-share are disabled when KLSB is
  active on CUDA.
- Non-CUDA backends (Vulkan/HIP) have no exact path and warn once when a KLSB
  sidecar is attached; the ordinary Q4_0 kernels run.

## Tests

```
cargo test --lib klsb                 # format, decode, exact dot, CPU/GPU exact kernels
cargo test --lib cpu_moe::tests       # CPU MoE wrappers incl. KLSB mixed path
cargo test --lib expert_cache
cargo test --lib gpu_model::prefill::tests
```

Avoid unfiltered `cargo test --lib`: pre-existing CUDA/NVRTC/GPU tests are slow
(a full NVRTC source compile test can take minutes).

## Costs / limits

- Expert sidecar pool per slot adds the record slice (~2.3x record bytes) plus
  8 B per 256 elements of index, so fewer experts fit in VRAM.
- Expert matrices need a positive multiple of 256 elements.
- Exact CPU path is scalar (correctness-first), and KLSB expert prefill runs on
  CPU; GPU exact prefill uses the warp kernel re-reading weights per 8-token
  chunk.
- Alternate forward engines that upload `GpuTensor` outside `GpuModel`
  (DeepSeek/Inkling/Vision helpers) do not attach dense sidecars.

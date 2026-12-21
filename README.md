# Kaleidoscope Quant

Lossless Q4 quantization for large MoE models: a `Q4_0` GGUF base file plus a
`.klsb` sidecar that stores exactly the information Q4 rounding discarded, so
the original BF16 weights are recovered **bit-for-bit** — and run at inference
time with no materialized BF16 copy. The fast path (Q4 base alone, any stock
GGUF engine) is ordinary lossy Q4; the exact path reconstructs BF16 weights
inside the kernels and produces BF16-identical tokens.

The reference model is **Qwen4-35B-A3B** (40 layers, 256 experts/layer, top-8
routing, 2048 hidden, 248320 vocab). Development happens on a single 12 GB
VRAM Windows machine.

## How it works

Quantization runs a three-stage "bounce" per weight block:

1. **BF16 → Q4_0 base** (the fast file): standard per-32-weight-block scales +
   4-bit codes (~4.5 bpw).
2. **Q4 → Q8** (sidecar): the exact Q8_0 block the original BF16 would have
   quantized to, given the Q4 block (~8.5 bpw total).
3. **Q8 → BF16** (sidecar): the exact BF16 bit patterns given the Q8 block.
   Each promotion to 12.875 bpw is a fixed-stride `O(1)` block gather +
   bit-shift/OR in registers — no scratch buffer, no CPU decode.

The `.klsb` format stores the same reconstruction with direct addressing and
integer-only arithmetic (lex-window offsets + a sparse escape pool) instead
of an entropy-coded bitstream: given the Q4 block, a decoder derives the
window on the fly and adds the stored offset.

Canonical run-time semantics (32-lane accumulator tree, BF16-rounded
activations, mirrored deterministic `exp_rn` silu, routed-order combine, no
FMA anywhere) make generated tokens a function of the prompt alone — not of
expert pool fit, prefill backend, speculation lane, or thread count. The full
contract, test inventory, and hash anchors are in
[`RustingStrata/docs/EXACTNESS.md`](RustingStrata/docs/EXACTNESS.md).

Deeper reading:

- [`HOW_IT_WORKS.md`](HOW_IT_WORKS.md) — end-to-end explanation of the three
  usage paths (fast Q4, exact Q12H file, exact in-engine reconstruction).
- [`KLSB_FORMAT.md`](KLSB_FORMAT.md) — the `.klsb` sidecar format (v1/v2/v4/v5).
- [`ENGRAM_DESIGN.md`](ENGRAM_DESIGN.md) — engram-store design, empirical
  results, and the relationship to the upstream `q12h` format.
- [`todolist.md`](todolist.md) — development log (Passes 1–14): measured
  bottlenecks, speculative-decoding experiments, and dispositions.

## Repository layout

| path | contents |
|---|---|
| `RustingStrata/` | Pure-Rust inference engine (CUDA / Vulkan / HIP, no ggml, no C++ build step) with KLSB-exact execution, CPU/GPU expert splitting, and speculative decoding. See its own [`README.md`](RustingStrata/README.md). |
| `streaming_kaleidoscope.py` | Offline converter/verifier: `quantize`, `validate`, `validate-q12h`, `restore`, `tier3`, `resegment`, `klsb`, `klsb-verify`, `klsb-bench`, `klsb-restore`. |
| `kaleidoscope_quant.py`, `engram_store.py`, `repack_sidecar.py`, `resegment_sidecar.py`, `warm_cache.py`, `virtual_emit.py`, bench scripts | Sidecar tooling, cache warming, and benchmarks. |
| `kl_sb_*.cu/.c`, `kaleido_accel.c` | Early CUDA/C prototypes of the bounce reconstruction kernels. |
| `q12h/`, `Kaleidoquant q12h/` | Upstream Q12H exact format (12.875 bpw in-register BF16 reconstruction) and the Kaleidoscope working copy with llama.cpp `GGML_TYPE_Q12H` patches. |
| `llama.cpp/` | Stock llama.cpp checkout — runs the Q4 base alone at native Q4 speed (7.3 t/s warm CPU decode on the dev box, vs 4.4 t/s for UD-Q4_K_M). |
| `LoopMax/`, `SoloSpec/`, `SpecDecoding Projects/` | Speculative-decoding research: looped-transformer drafter, solo-spec serving, and 10 surveyed upstream projects with feasibility reports in `SpecDecoding Projects/_reports/`. |
| `Qwen4-35B-A3B-*.gguf/.klsb` | Model artifacts (gitignored, tens of GB): `Q4_0` base, `engram.v4.klsb` sidecar (+ derived `.packedtier`), BF16 proof artifact. |

## Quickstart

Build the exact engine (from source; Visual Studio C++ Build Tools required
on Windows for the CUDA/HIP bindings):

```powershell
cd RustingStrata
cargo build --release   # binary: target/release/rustingstrata
```

Exact greedy generation (tokens independent of fit — see EXACTNESS.md):

```powershell
$env:STRATA_FREEZE_ADAPT='1'
.\target\release\rustingstrata.exe generate `
  --model ..\Qwen4-35B-A3B-Q4_0.gguf `
  --klsb ..\Qwen4-35B-A3B-engram.v4.klsb `
  --prompt "The capital of France is" -n 64 --temp 0 --gpu `
  --klsb-cache-mb 0 --threads 12 --ctx 2048 --vram-margin 1024 `
  --tok-ids out.json
```

Create or verify a sidecar from a BF16 GGUF:

```powershell
python streaming_kaleidoscope.py klsb --help
python streaming_kaleidoscope.py klsb-verify ...
```

## Status

- **Exactness**: canonical since Pass 14. Greedy output hash is identical
  across pool fits, prefill splits, thread counts, and draft lanes
  (`D0277056` at n=64 for the reference prompt; full matrix in
  [`RustingStrata/docs/EXACTNESS.md`](RustingStrata/docs/EXACTNESS.md)).
  CUDA/HIP only — the Vulkan backend remains lossy-class.
- **Speed** (dev box, ctx 2048, -n 64): plain exact ≈ 3.2 tok/s; n-gram
  speculation ≈ 5.1–5.6 tok/s on repetitive text (no-op on fresh text).
  Per-token cost is dominated by CPU host-RAM expert streaming (~2 GB/token).
- **Speculation**: proposal-only verification is exact by construction;
  external-draft re-anchoring, n-gram preseeding, and block drafting are
  implemented; trained drafters (DLite/DSpine-class) were probed and did not
  clear the measured break-even bar on this hardware. Details in
  [`todolist.md`](todolist.md).

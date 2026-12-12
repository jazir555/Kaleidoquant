# How a Kaleidoscope Q4 Lossless Quant Works

## The one-sentence version

"Lossless Q4" is a property of the **pair** (Q4_0 GGUF + KAL7 sidecar),
not of the Q4 file alone: the sidecar stores exactly the information
Q4 rounding discarded, so the original BF16 weights can be recovered
bit-for-bit — and, via the tier-3 Q12H file, *run* bit-for-bit at
inference time with no upfront decompression.

## The bounce: Q4 → Q8 → BF16

Quantization (offline, streaming, one tensor at a time) runs three
stages per weight block:

1. **BF16 → Q4_0 base** (the fast file). Standard lossy rounding:
   per-32-weight block, one FP16 scale + 4-bit codes.
2. **Q4 → Q8** (sidecar, KQ48 blobs). The exact Q8_0 block the
   original BF16 would have quantized to, given the Q4 block:
   Q8 scales coded as ±1/run-length deltas from a predictor, in-range
   weights as mixed-radix-packed offsets, outliers as raw escapes.
3. **Q8 → BF16** (sidecar, KAL4 blobs). The exact BF16 bit patterns
   given the Q8 block: lex-order offsets within the Q8 rounding
   interval (mixed-radix packed), a Shift-7 exponent window
   (3-bit codes, code 7 = escape to a pooled raw exponent), sign +
   mantissa bytes, raw escapes for Inf/NaN/out-of-interval values.

Each stage stores precisely what the previous stage discarded, so
Q4 + sidecar ≡ BF16, information-theoretically. Integrity is
enforced per blob (CRC-32), per segment (CRC-32), and whole-file
(SHA-256 trailer + a binding digest tying the sidecar to its exact
Q4 base file).

## Three ways to use the quant

### 1. Fast path — Q4 base alone (lossy, Q4 speeds)

```
llama-cli -m model-Q4_0.gguf        # stock llama.cpp, sidecar never opened
```

Native Q4_0 kernels. On this machine (Qwen4-35B-A3B, CPU): **7.3 t/s
generation** warm — faster than Unsloth UD-Q4_K_M (4.4 t/s), because
Q4_0 blocks are simpler and smaller (18 B/32 weights vs K-quant
superblocks). Output is ordinary lossy Q4 quality; the sidecar's
information does not enter.

### 2. Exact path — tier-3 Q12H file (token-identical to BF16)

Offline emit (`streaming_kaleidoscope.py tier3`) decodes the bounce
back to exact BF16 bits and re-encodes them losslessly as **Q12H**
blocks (412 bytes/256 weights = 12.875 bpw: exponent LUT or
shift-offset mode, sign+mantissa bytes, ≤4 exception slots). The
resulting GGUF mmaps directly in the patched llama.cpp, where every
matvec does the bounce in-kernel:

1. Activations are rounded to **BF16** (traits declare
   `vec_dot_type = BF16`) — the same conversion the stock BF16 path
   performs. (The original q12h kernel used F32 activations and
   diverged at token ~28; this was the main fix.)
2. Each Q12H block dequantizes to its **exact BF16 bit patterns**
   (AVX2-vectorized unpack; ≤4 exception patches).
3. Accumulation runs through the **stock `ggml_vec_dot_bf16`** —
   same values, same lane accumulators, same reduction order as a
   BF16 tensor.

Same weights + same numerics ⇒ same tokens. Verified: greedy
64-token completions hash-identical to stock BF16
(`7ee39a51…030ef3`) at both ubatch 1 and 128. Speed: **1.0–1.2 t/s
generation** (BF16 itself: 1.2–1.4 t/s). No sidecar reads, no
startup decompression, no 111 GB materialization.

### 3. Restore — materialize the BF16 file (offline)

```
python streaming_kaleidoscope.py restore model-Q4_0.gguf model.kal7 -o restored-BF16.gguf
```

Parallel segmented decode (20 workers, batched tiles, per-segment
CRC checks). Measured 915 s on this machine including a since-fixed
385 s setup phase (~540 s projected optimized), vs 5,648 s for the
original sequential restore. Output is **byte-identical** to the
source BF16 GGUF (same SHA-256 over all 111,092,612,832 bytes) and
produces identical greedy tokens in stock llama.cpp.

## Cold-cache behavior (post-reboot)

A 97 GB mmap on a 32 GB machine used to stall prompt processing for
55+ minutes on demand page faults. Two in-runtime mitigations in the
patched build eliminate the manual warming step:

- a background thread streams the model file sequentially
  (`PrefetchVirtualMemory` in order) starting at mmap creation;
- per-slice `PrefetchVirtualMemory` in `mul_mat`/`mul_mat_id` issues
  read-ahead for each thread's weight rows / selected MoE experts
  just before compute.

Measured on a fresh cold file copy with no external warming:
load + prompt + 64 tokens in **~91 s**, token-exact. (`warm_cache.py`
remains as an optional manual override.)

## Performance summary (Qwen4-35B-A3B, this machine, CPU)

| Path | Files | Size | Generation | Tokens vs BF16 |
|---|---|---|---|---|
| Fast Q4 | `Q4_0.gguf` | 31.3 GB | 7.3 t/s | divergent (lossy) |
| Unsloth UD-Q4_K_M (reference) | 2 GGUF splits | 35.2 GB | 4.4 t/s | divergent (lossy) |
| Exact bounce (tier-3) | `Q12H.gguf` | 97.4 GB | 1.0–1.2 t/s | **identical** |
| Restore (offline) | `Q4_0.gguf` + engram sidecar | 80.3 GB | ~9–15 min one-off | identical (file hash) |

## Caveats and limits

- **Exact ≠ Q4 speed, fundamentally.** CPU decode is bandwidth-bound:
  exact BF16 math must stream ≥ ~11.6 bits/weight in this scheme
  (Q12H: 12.875) vs Q4_0's 4.5. The achievable exact target is
  BF16-class speed, which the Q12H path essentially reaches
  (1.0–1.2 vs 1.2–1.4 t/s).
- **Q11B (11.625 bpw) is infeasible for this model**: measured
  33% of `ffn_gate_exps` rows overflow its escape pool. Q12H is the
  exact tier-3 format.
- **Patched-binary repack crash**: the MSYS2 patched build segfaults
  in the Q4_0 repack GEMV; use `--no-repack` (6.3 t/s) with the
  patched binary, or the stock binary for Q4_0 (7.3 t/s). The
  patched binary is only required for Q12H.
- **Tiled prompt kernels** (ubatch 128 on BF16) accumulate
  differently from the vec path and can diverge near token ~55 even
  BF16-vs-BF16 across builds; use ubatch 1 for guaranteed
  cross-build digit-for-digit token equality.
- **GPU/Vulkan**: not yet built (no SDK here; 97 GB also exceeds
  12 GB VRAM for full offload). CPU is the measured exact path.
- The engram sidecar (`engram_store.py`) additionally supports lazy
  per-tile materialization (0.12 s cold per 1M-elem tile at
  arbitrary offsets) for future runtime backends that want exact
  tiles on demand without the tier-3 file. See `ENGRAM_DESIGN.md`.
- An in-runtime engram mode for the Q4 file itself
  (`KALEIDOSCOPE_ENGRAM=<sidecar>` on the patched binary) is
  implemented but not yet viable: first-token tile materialization
  takes tens of minutes (thousands of sidecar tile decodes). The
  tier-3 Q12H file above is the proven exact-inference path today.

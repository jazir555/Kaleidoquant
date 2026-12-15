

## Speculation multiplier (measured 2026-12-15)

The ngram draft source is enabled by **--spec-default** (spec type
NGRAM_MOD); --spec-ngram-cache-* / -lcd alone leave 	ypes={NONE}
and draft nothing. On repetitive text (same prompt, -ngl 14, experts
exact on GPU): no-spec 0.9 t/s gen -> **1.8 t/s** with
--spec-default --spec-ngram-mod-n-min 8 --spec-ngram-mod-n-max 24
--spec-ngram-mod-n-match 8. That ~2x is the accepted-draft multiplier:
drafts are verified in one batched exact pass, halving effective weight
reads. Over-aggressive drafting (n_min 4) regressed to 0.7 t/s from
rejected-draft overhead; tune per workload.


## Reference-order kernel (enabled, bit-exact at matmul level)

Replicates ggml_vec_dot_q4_0_klsb's exact order (32 lane accumulators
sequential over ascending groups, __fmul_rn/__fadd_rn to forbid FMA, fixed
binomial tree; one warp per (row,pair)). The earlier illegal memory access
was NOT the kernel: launch_ref overwrote shared static device pointer arrays
with default-stream cudaMemcpy while the non-blocking stream still ran the
previous launch. Fixed by passing per-pair descriptors by value in kernel
params (KlsbPairsArg, chunked at 512 pairs per launch; sm_70+ 32 KB param
limit) - no shared staging buffers. Rewired dense and expert dispatch.

Verification: standalone kl_sb_ref.cu compares the kernel bit-exactly
against a scalar CPU-order reference on blk.27.hc_ffn_up (ne0=256) and
blk.27.attn_v (ne0=2048): PASS. End-to-end -ngl 14 (cache 2 GB, token_embd/
per_layer CPU): zero fallbacks, correct text, 1.5 prompt / 1.6 gen t/s.
Full-model token-identity vs the CPU oracle klsb_vec6.md: **IDENTICAL**
(276/276 chars, 64 greedy tokens, -ngl 14, 1.5 prompt / 1.5 gen t/s, zero
fallbacks). The last mismatch was NOT another op's reduction order: the CPU
kernel's vec_dot_type is BF16, so ggml-cpu rounds activations to BF16
(ggml_compute_fp32_to_bf16, RNE) before the dot; CUDA src1 is F32, and the
GPU kernel was reading it unrounded. Added klsb_round_f32_to_bf16 (identical
RNE + quiet-NaN semantics) in klsb_dot_lane for x_f32. After that the GPU
output matches the CPU oracle char-for-char.
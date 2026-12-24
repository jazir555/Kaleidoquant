# Bit and Token Exactness

Status: **canonical since Pass 14 (2026-12-21)**; amended Pass 57 (2026-12-23, §2.6 canonical
BF16 fidelity), Pass 58 (2026-12-23: non-vacuous forced-chunked gate, hard-error canonical
edges, serve-batching bypass + multi-slot parity, Vulkan refusal, coverage/binding scope),
Pass 62 (2026-12-23: chunked prefill bit-matched for covered archs — §3.3; canonical-BF16
and batched entry points keep their step fallbacks; CPU whole-model forward bit-matches the
GPU step tree on fixtures; NVRTC `--fmad=false` + decode `exp_rn` unification — declared
semantics change, anchors recaptured per H_REF_MANIFEST), and Pass 63 (2026-12-23: delta
`softplus`/`exp_rn`-decay/`norm_gate`/lane-order recurrence mirrored + sweep-pinned —
declared semantics change, anchors recaptured per H_REF_MANIFEST; §7 reconciled to h16
single-definition; fail-closed binding cache default; exactness-invalidators gate;
spec×multi-slot combined cell; permanent bounded-memory mode with `pread` tier serving,
staging budgets/pacing, and the WS governor as sole quota owner — pacing only, never
numerics).
This document is the contract. Any change that
would alter a generated token for any supported configuration must either preserve every guarantee
below or explicitly amend this document in the same change, with the hash matrix (§7) re-run.

---

## 1. The guarantee

For KLSB-exact models (`Q4_0` GGUF + `engram.v4.klsb` sidecar) executed by the GPU model on the
**CUDA** backend (and, by shared kernel source, **HIP** — see §9), the generated token sequence is
**bitwise independent** of:

- expert pool fit (`fitted` resident count — any value, including 0),
- prefill backend split (CPU fraction 0, 0.5, 1, adaptive),
- prefill chunking and serve batching (sidecar mode: chunked prefill runs the step kernels
  per row for covered archs and bit-matches, §3.3; canonical-BF16 prefill and the batched
  serve entry points keep step-path fallbacks by construction; equivalence pinned for
  `short` {1, 8, 32} × chunk {1, 4, 256} on logits **and** KV bytes, plus multi-slot parity),
- weight provenance under canonical BF16 mode (§2.6): native BF16 GGUF ≡ Q4_0+sidecar, bit for bit,
- draft/verify lane (plain, n-gram spec, external-draft chain, tree/MTP verify),
- OS thread count (1 vs 12 verified),
- stream scheduling (`beside` overlap on/off, CUDA graphs on/off),
- allocator version (pool slot distribution changes do not move tokens).

Equivalently: one prompt + one sampling configuration ⇒ one token sequence, on every run, at every
fit. Fit-dependent output hashes — the norm before Pass 14 — are a bug by definition now.

Sampling itself (temperature, top-k, …) is outside this document; greedy (`--temp 0`) is the
reference configuration used for the anchors in §7.

## 2. Canonical semantics (the reference definition)

"Exact" is defined by the following fixed semantics. Every execution path (CPU bypass, packed
tier, GPU decode, grouped prefill, verify) must reproduce them bit-for-bit. Where a choice existed
(libm `expf` vs a custom exp, FMA vs separate mul/add, summation grouping), the choice below **is**
the definition — later code must match it, not the other way around.

### 2.1 Weights: exact BF16 reconstruction

Every weight used anywhere is the exact BF16 value reconstructed from Q4_0 + sidecar:

- Anchor per element: `bf16_ceil_bits(((qn − 8) − 0.5) · d)` where `qn` is the Q4_0 nibble and
  `d` the f16 group scale widened to f32. `bf16_ceil_bits` rounds the magnitude up to the next
  BF16 grid point for positive values, truncates for negative (identical formula in
  `klsb.rs::bf16_ceil_bits` and `kernels.cu::klsb_bf16_ceil_bits`).
- Non-escape elements: `bits = anchor + sign-extended(delta)` with
  `mask = anchor ≫ 15 ? −1 : 0`, `bits = anchor + ((delta ^ mask) − mask)`.
- Escape elements: pool word from the v4 record — non-compact: u16 at `288 + 2·rank` (bitmap mode);
  compact: `(sign ≪ 15) | ((base_hi7 + width-bit delta) ≪ 8) | low`, sign bits and hi deltas packed
  LSB-first (see `decode_compact_pool` in `klsb.rs` and `klsb_v4_pool_word` in `kernels.cu` —
  verified identical layouts).
- Rank of an escape is its order among escapes in the 256-element block (bitmap mode: 32 bitmap
  bytes; q0 mode: qn==8 nibbles plus the sparse exception table).

Implementations that must agree: CPU scalar walk (`walk_v4_block_bits`), CPU AVX2 fused dot
(`exact_dot_row_sidecar_v4_avx2`), packed tier, GPU `klsb_w_lane_ext`/`klsb_v4_prepare`/
`klsb_v4_group_lane` (all kernels), HIP (same `kernels.cu` source).

### 2.2 Activations into expert dots: BF16 rounding

Every expert dot consumes activations rounded to BF16 (round-to-nearest-even,
`bf16_round_f32_bits` on CPU; `klsb_round_f32_to_bf16` in kernels — same algorithm, including the
NaN canonicalization). Post-SwiGLU activations are likewise rounded before the down dot on every
path (CPU: `bf16_round_into`; GPU kernels round internally per element).

### 2.3 Dot reduction: the 32-lane tree, no FMA

All expert dots accumulate identically:

1. 32 partial accumulators; accumulator `p` sums, in ascending group order, the products at
   columns `p, p+32, p+64, …` (per-lane sequential accumulation).
2. Final pairing (`klsb.rs::exact_tree`, mirrored by `kernels.cu::klsb_reduce_tree`):
   `c[k] = (acc[k] + acc[16+k]) + (acc[8+k] + acc[24+k])` for `k < 8`, then
   `(c[0] + c[4])`-style folds ending in `(g0 + g2) + (g1 + g3)`.
3. Every multiply and add is a separately rounded IEEE operation. **No FMA contraction anywhere**
   in dot, silu, or combine paths: Rust uses plain ops (never `mul_add`), CUDA/HIP use
   `__fmul_rn`/`__fadd_rn`/`__dmul_rn`/`__dsub_rn` intrinsics explicitly. A torch-style
   `y += w * x` in CUDA source would be a contract violation even if it looks identical.

Scale application: `exact_dot · scale` as a separate rounded multiply after the tree.

### 2.4 Silu/sigmoid: mirrored deterministic exp

`ops::silu(x) = x / (1 + exp_rn(−x))`, `ops::sigmoid(x) = 1 / (1 + exp_rn(−x))`, where `exp_rn`
(identical algorithm in `ops.rs` and `kernels.cu`) is:

- `x > 88 → +inf`; `x < −87 → 0` (outside these, `silu` is exactly `x` resp. `0` in f32 anyway);
- `kf = round_ties_even(x · log2e)` in f32 (Rust `round_ties_even`, CUDA `rintf`);
- residual `r = (f32)((f64)x − (f64)kf · ln2)` (IEEE f64 ops, identical on both sides);
- degree-8 Horner polynomial in f32 with rn ops: coefficients `1/8!, …, 1/2!, 1, 1`;
- result scaled by bit-constructed `2^kf`.

Accuracy vs libm `expf` is ~2 ulp typical (≤31 ulp worst measured at |x|≈33 tails, relative
≈1e-6) — irrelevant to the contract: **CPU and GPU silu are bit-identical by construction**, which
is what exactness requires. (Pre-fix, CUDA `expf` vs libm `expf` disagreed on 12.2% of inputs —
the original token-21 divergence. The sweep test in §6 guards this permanently.)

### 2.5 Combine: one routed-order summation

Every MoE output, on every path, is formed as:

```
y = 0
for j in 0..k:  y = rn(y + rn(w[j] · out[j]))        // routed order, every pick
if shared:      y = rn(y + rn(sigmoid(sg) · sh))    // shared term last
x = rn(x + y)
```

- Decode/verify (`moe_combine`, kernels.cu): residents and host-share picks read `out[j]` from the
  `ye` buffer; CPU picks (slot `−1`) read their per-expert **output row from the mailbox** in routed
  order. There is no device-local partial sum.
- Prefill (`moe_combine_seq`): same order over the expert-sorted `ye` via the inverse permutation.
- CPU reference (`cpu_moe.rs`): `combined` accumulates `w * oo` sequentially in routed order with
  plain (non-contracted) ops — the same sequence.

Miss weights: `moe_route` zeroes the *device* `wh` entries of CPU picks
(`wh[o] = s >= 0 || lane == host ? w : 0`). The combine therefore reads miss weights from the
**mailbox weights array** (word `32 + k·gridDim.y + tk·k + j` — request-packed, *not*
capacity-strided). Reading device `wh` for a miss silently drops its contribution.

### 2.6 Canonical BF16 mode: fidelity to the pinned BF16 reference

Opt-in via `STRATA_CANONICAL_BF16=1`. Semantics: a native BF16 GGUF runs through **the identical
canonical numerics** as the Q4_0+sidecar form — same §2.2 activation rounding, same §2.3 32-lane
tree, same §2.4 `exp_rn` silu, same §2.5 combine — differing only in weight provenance (§2.1:
native BF16 bits widened exactly, `bf16_bits_to_f32`). This defines the pinned BF16 reference
("RS-BF16-canonical") against which KLSB fidelity is claimed: **zero KLD vs RS-BF16-canonical is
proven** (§6/§7), because reconstructed weights are bit-equal to the BF16 originals and every
operation thereafter is the same op sequence.

- CPU reference: `klsb::exact_dot_row_bf16_canonical{,_bits}` + `bf16_canonical_matvec`
  (`weights::Tensor::matvec_canonical_bf16`), wired through `Model::mv_cached`/`mm` (dense) and
  `cpu_moe::expert_outputs_bf16_canonical` (routed experts, incl. both scratch dispatches).
- GPU (CUDA/HIP): native BF16 dense tensors are marked `klsb_decoded` at upload — their bytes
  are exactly the decoded layout the tree kernels read — so dense GEMV/GEMM take the canonical
  `klsb_bf16*` kernels; routed BF16 experts take `klsb_bf16_moe_gemv`/`moe_down_combine_klsb_mode`
  BF16 form (per-lane tree + in-kernel activation rounding); CPU-missed experts take the
  canonical CPU path; host-share is disabled in this mode (its GEMV is not tree-ordered).
- Fail-closed edges (hard errors, Pass 58): BF16 matrix tensors with `cols % 32 != 0` are
  rejected at model load (depthwise `*_conv1d.weight` tensors — cols = kernel width, never
  dotted — are excluded by name; on Qwen4-35B-A3B the only such BF16 tensor is
  `blk.1.ple_conv1d.weight`, byte-identical native BF16 in both provenances); any LoRA loaded
  alongside BF16 matrices is rejected at load and panics in the expert dispatch; GPU expert
  dispatch additionally `ensure!`s expert widths. There is no silent fallback to other
  numerics under the canonical claim. `scale` handling is unchanged: a separate rounded
  multiply after the tree, as in §2.3. (CPU expert dots may use the AVX2 widening fast path —
  proven bit-equal to the scalar definition on finite rows; the scalar fn remains the definition.)
- Precedence: a sidecar slice always wins (`klsb_slice` checked first); canonical BF16 applies
  only to tensors with no sidecar entry.
- Scope: this is fidelity between RS's own two provenances through one numerics. It is **not**
  a claim of bitwise equality with llama.cpp's BF16 build — that build is a different member of
  the BF16 family (its `expf` differs from §2.4 `exp_rn` by ≤31 ulp in the tails, and its GEMM
  reduction orders differ), so token sequences can differ at near-ties. The pinned reference is
  RS-BF16-canonical, named here so the zero-KLD claim has a definite target.

## 3. Architecture by path

### 3.1 Decode (nt=1) and verify (nt>1)

- Router (`moe_route`): computes ids/weights/slots on GPU, writes device buffers (`ids`, `wts`,
  `slots`, `wh`) and the mailbox copy (ids at word 32, weights at `32+kt`, slots at `32+2kt`,
  `kt = k·T` for this request), then the activation rows at `h`, fence, request flag.
- Slot encoding: `≥ 0` pool-resident (GPU), `−1` CPU worker, `−2` host-share (GPU reads host
  memory in place, writes `ye`).
- Gate/up/down GEMVs: `klsb_moe_gemv` (decode) / grouped (verify/prefill) — §2.1–2.3.
- CPU worker: computes each kept miss with `cpu_moe::expert_rows` and writes **per-miss output
  rows** into the mailbox rows region (routed order; zero rows for tail-dropped picks), then the
  sealed partial (Vulkan compat), fence, DONE flag (word 16).
- `moe_combine`: spins on DONE (only if any slot is `−1`), fences, then §2.5.

### 3.2 Mailbox layout (`cpu_worker::Mailbox`, word units)

| region | offset | contents |
|---|---|---|
| flags | 0,1,2,8,16 | REQ, NTOK, SKIP, VERDICT, DONE |
| ids | 32 | `ntok·k` expert ids (request-packed `kt = k·nt`) |
| weights | `32 + ntok·k` | router weights (same packing) |
| slots | `32 + 2·ntok·k` | slot per pick |
| `h` | `(32 + 3·ntok·k).align16` | normed activations, `ntok·n` |
| `y` (rows) | `h + ntok·n` | miss output rows, `ntok·k·n`, token-major |
| `p` (partials) | `y + ntok·k·n` | per-token miss sums, `ntok·n` (**Vulkan only**) |

`ntok` is the mailbox *capacity* (TMAX or tree-row capacity); ids/weights/slots arrays are packed
by request size inside capacity-sized regions. The kernel's weights offset uses the request size
(`gridDim.y`), its rows offset uses per-token stride `k·n` — do not confuse the two.

### 3.3 Prefill

- Chunked grouped GEMM (`klsb_gemm_grouped_mode`): staged experts (traffic through the staging
  buffer) and pool-resident experts (tiles address pool slots directly) run the same kernel with
  the same tile format `[q4, rec, idx, m0 | cnt<<32]`; gate act=0, up act=1 (fused silu),
  down act=0 over the `ge` rows.
- CPU-assigned missed experts run `expert_rows` on the host (rayon scope beside the GPU steps);
  their rows land in the same `ye` slots the GPU groups write.
- `moe_combine_seq` (§2.5) finishes the layer. Short/HC prompts take `step_all` (verify batches of
  ≤ TMAX through the decode machinery) — same kernels, same guarantee.
- Prefill split (`STRATA_KLSB_PREFILL_CPU_FRAC`, adaptive balancer) only chooses *who* computes an
  expert; §2 makes the choice invisible.
- **Chunking/batching (Pass 54–62)**: the raw chunked kernels (`attn_prefill_m_at` online
  softmax, `gemm_dense` t-row accumulation, fused residual adds, batched GEMM shapes) do not
  bit-match the step tree and remain for non-exact modes. In sidecar mode on covered archs
  (`GpuModel::exact_chunk_covered`: attention mixers, no hyper-connections/mHC/QSA), the
  chunked body instead runs the step kernels per row — per-row GEMV QKV/o-proj/dense-FFN/
  shared-expert/router, per-row decode attention (`attn_decode_q`), `swiglu`, and separate
  residual adds — which bit-matches step prefill: pinned by
  `chunked_prefill_decode_matches_step_prefill` (`short` {1, 8, 32} × chunk {1, 4, 256},
  logits **and** KV bytes), by the forced gate
  `chunked_prefill_forced_matches_step_prefill` (with `STRATA_FORCE_CHUNKED_PREFILL=1`, now a
  default-suite regression test), and by the production prose n=64 anchor under the default
  path (Pass 62). Uncovered archs keep the step bypass (`exact_sequential`); canonical-BF16
  prefill also stays on the step path (its decoded-BF16 expert slots are not
  `klsb_source()`, so chunked routing would need separate canonical plumbing — §2.6 stands
  on the step kernels). The batched serve entry points (`prefill_slots`, `step_batch`,
  `step_rows`) keep sequential per-slot step loops in all exact modes
  (`exact_batched_sequential`) — step-exact by construction, parity pinned by
  `multi_slot_batch_matches_sequential_logits`.

### 3.4 Speculation

Drafts (n-gram, MTP, external draft, tree) are **proposal-only**: `verify_greedy`'s argmax chain
is the sole arbiter of accepted tokens. Draft numerics (including draft-side pool fits) cannot
change accepted tokens. Verify forwards run the same canonical kernels (§3.1 with `nt > 1`), which
is why spec lanes appear in the §7 matrix with identical hashes.

## 4. Disabled paths (and why)

- **Decoded BF16 expert slots** (`STRATA_KLSB_EXPERT_BF16`): removed. Slot contents were exact
  BF16 reconstructions, but the tensor-core GEMV reduction order differs from §2.3, so outputs
  depended on fit. Raw compressed slots are unconditional (`decoded_requested = false` in
  `ExpertCache::new_in`). The *dense* decoded path (`klsb_decode_dense` for dense tensors) is a
  different, tree-ordered kernel and remains (proven bitwise in the backend test). (Canonical
  BF16 mode §2.6 marks *native* BF16 tensors decoded — bytes unchanged, tree kernels; that is
  not this removed path, which decoded sidecar tensors into slots served by tensor-core GEMV.)
- **Fused BF16 down+combine** (`klsb_bf16_down_combine` dispatch): removed from
  `moe_down_combine_klsb_mode`; its internal accumulation differed from §2.5 by ulps (caught by the
  equivalence test). A canonical raw-KLSB fused kernel (`klsb_moe_down_combine`, routed-order rn
  accumulation, mailbox-spin identical to `moe_combine`) exists as an **opt-in** (`STRATA_FUSED_DOWN_COMBINE=1`,
  default off — measured slower on the worker-bound decode path, not a correctness gate) and is pinned
  bit-identical to the two-launch pair by `klsb_moe_down_combine_matches_two_launch_reference`. The
  two-launch path remains the default.
- **Partial-sum hybrid combine**: removed (§2.5). The worker's partials region remains only as a
  Vulkan compatibility surface.

## 5. Allocator note

Pool sizing (`pool_slot_counts`) distributes leftover slots by largest fractional remainder, so a
pinned budget is no longer stranded by per-pool flooring (e.g. chain target 200 → 226 slots at the
same 1200 MB). Fit changes are output-invisible by §1 — the allocator is free to change under the
contract, and the matrix in §7 includes a before/after allocator pair proving it.

## 6. Test inventory (what proves what)

Unit/integration tests (all in `--lib` unless noted). Run single-threaded for GPU suites
(`-- --test-threads=1`); parallel runs of tiny-CUDA tests flake on device contention (pre-existing).

| test | proves |
|---|---|
| `cuda::tests::klsb_exact_kernels_match_cpu_reference` | `klsb_matvec` (nt=3, subview), `klsb_dequant`, `klsb_moe_gemv`, `klsb_gemv_rows`, `klsb_gemm_grouped` act0/act1/act2 — all bitwise vs CPU `exact_dot_row`, incl. cols=2048 sections |
| `cuda::tests::swiglu_matches_cpu_silu_sweep` | GPU `swiglu` ≡ CPU `ops::silu` bitwise over 262,144 gate values in [−30, 30] (was 31,950 mismatches pre-fix) |
| `cuda::tests::ssm_gates_softplus_matches_cpu_sweep` | GPU `ssm_gates` (sigmoid + softplus gate) ≡ CPU `ops::sigmoid`/`ops::softplus` bitwise over 262,144 values incl. the >20 identity branch (Pass 63 `log1p_rn(exp_rn)` mirror) |
| `cuda::tests::norm_gate_matches_cpu_reference` | GPU `norm_gate` ≡ CPU `ops::norm_gate_norm` + silu composition bitwise for head widths {64, 128, 256, 384} incl. `dv > 128` (128-thread order, Pass 63) |
| `cuda::tests::deltanet_matches_cpu_gpu_order_reference` | GPU `deltanet_seq` ≡ CPU `delta_head_update` mirror bitwise (outputs + final recurrent state, softplus gate + `exp_rn` decay + lane-order recurrence, 2 tokens, Pass 63) |
| `cuda::tests::moe_combine_mailbox_rows_match_canonical` | `moe_combine` with mailbox rows + concurrent spin protocol ≡ canonical CPU sum, incl. slot `−2` handling |
| `cuda::tests::klsb_moe_down_combine_matches_two_launch_reference` | fused `klsb_moe_down_combine` (env on) ≡ two-launch pair ≡ CPU routed-order reference, with resident + mailbox-miss + host-share picks and shared term |
| `klsb::ent::tests::ent_roundtrip_edges_and_random`, `ent_ratio_on_weight_like_data` | PKT2 entropy codec (sign plane + magnitude-triple Huffman + escape pool) round-trips every u16 bit-exactly; ~12.3 bits/elem synthetic, 11.16 bits/elem on real tier data |
| `cuda::tests::klsb_exact_dense_and_moe_through_gpu_backend` | backend dispatch (`gemm_dense`, `gemvq2`, `gemv_rows_n`, decoded-dense equivalence) vs CPU |
| `cuda::tests::klsb_verify_reuse_down_combine_host_and_swiglu2_match_exact_reference` | down+combine two-launch ≡ manual reference composition; host-share kernel; swiglu2 ≡ swiglu |
| `klsb::tests::real_v4_fused_dot_matches_scalar` *(ignored)* | production CPU AVX2 v4 fused dot ≡ scalar walk on the real sidecar (435 dots, cols 2048+512) |
| `cuda::tests::real_v4_gpu_matvec_matches_cpu` *(ignored)* | GPU matvec_side over real V4 flags ≡ CPU (76 dots) |
| `cuda::tests::real_v4_gpu_grouped_matches_cpu` *(ignored)* | GPU grouped (staged tiles) ≡ CPU, gate 2048 + down 512 (196 dots) |
| `cuda::tests::real_v4_gpu_grouped_pool_matches_cpu` *(ignored)* | grouped from real pool slots ≡ CPU; pool slot contents byte-identical to staged uploads (all 3 mats) |
| `klsb::tests::avx2_fast_paths_match_scalar_for_all_shapes` | CPU AVX2 reconstruct/dot/round ≡ scalar (v2 fixtures, cols to 2048) |
| `klsb::tests::v4_compact_pool_roundtrip_and_gpu_host_helpers` | v4 compact pool encode/decode round-trip + upload helpers (cols=256) |
| `klsb::experts::tests::packed_dot_preserves_reference_order` | packed-tier dot ≡ scalar reference order |
| `gpu_model::prefill::tests::klsb_moe_gpu_prefill_uses_exact_grouped_path` | end-to-end synthetic prefill takes the exact grouped path; fully-resident vs zero-slot logits bit-identical |
| `klsb::tests::bf16_canonical_dot_matches_exact_dot_row_bits` | canonical BF16 source adapter (bits + bytes + matvec) ≡ scalar reference bit-for-bit, incl. BF16 edge bits; AVX2 agreement on finite rows |
| `model::tests::bf16_canonical_matches_klsb_logits_every_position` | CPU whole-model: BF16-canonical vs Q4+KLSB fixture pair — identical greedy tokens, logits at **every** position, and KV state bits (§2.6) |
| `gpu_model::prefill::tests::bf16_canonical_gpu_matches_klsb_logits_and_kv` | GPU whole-model: same fixture pair through `GpuModel` — identical logits every position, tokens, and KV bytes (§2.6) |
| `klsb::tests::real_bf16_canonical_matches_klsb_weights_and_dots` *(ignored)* | real files: KLSB-reconstructed bits ≡ native BF16 bits (2,566,656 sampled elems, all entries) + canonical BF16 dots ≡ KLSB dots (228 sampled) |
| `gpu_model::prefill::tests::chunked_prefill_decode_matches_step_prefill` | `short` {1, 8, 32} × chunk {1, 4, 256} × single-chunk (prompts 4/12/40): logits **and KV bytes** bit-identical to step prefill (converted chunked body, §3.3) |
| `gpu_model::prefill::tests::chunked_prefill_forced_matches_step_prefill` | forced gate: with `STRATA_FORCE_CHUNKED_PREFILL=1` every exact sequential fallback is off and the chunked body runs for real; must stay green (Pass 62) |
| `gpu_model::prefill::tests::multi_slot_batch_matches_sequential_logits` | two slots batched (`prefill_slots` + `step_batch`) ≡ sequential runs, logits bitwise (exact sequential fallbacks) |
| `gpu_model::prefill::tests::spec_rounds_interleaved_slots_match_sequential` | spec × multi-slot combined cell: greedy spec rounds (`verify` + `rollback`) interleaved across switched slots ≡ sequential rounds, round logits + kept tokens bitwise (Pass 63) |
| `gpu_model::prefill::tests::real_bf16_canonical_gpu_matches_klsb_logits` *(ignored)* | production files end-to-end: BF16-canonical vs KLSB, 65 logit positions + tokens + KV bitwise; dispatch counters assert exact-only expert launches (RAM-gated ≥16 GiB, single attempt). Recaptured under Pass 63 semantics (65 positions bitwise, 320 exact launches) |
| `klsb::tests::avx512_matches_avx2_when_available` | AVX-512 plain/flags/pairs/sidecar/dispatch ≡ scalar for cols 32–512 (loud skip when the CPU lacks AVX-512; `KLSB_REQUIRE_AVX512=1` hard-fails) |
| `klsb::tests::binding_manifest_roundtrip_and_tamper` | SHA-256 binding manifest + `(size, mtime)` verification cache: roundtrip, same-size tamper fails closed, restore re-verifies (Pass 62/63) |
| `model::tests::cpu_projection_modes` | `project_streams` ≡ `mv` dispatch for F32/F16/Q8_0 × cols {30..768} bitwise (Pass 63 triage: was 1 ulp via `t.matmul` order) |
| `model::delta_avx2::tests::state_and_output_match_after_repeated_updates` | AVX2 tiled DeltaNet update ≡ scalar GPU-order mirror bitwise over 12 repeated updates (state + outputs) |
| `expert_cache::tests::pool_slot_counts_distribute_leftover_by_remainder` | allocator top-up arithmetic |
| `cpu_moe` scratch tests (27) | fused scratch ≡ `experts`/`experts_multi` bitwise |

Real-file tests are `#[ignore]`d; enable with `-- --ignored` and optionally
`RS_REAL_GGUF`/`RS_REAL_KLSB` (defaults: `../Qwen4-35B-A3B-Q4_0.gguf`,
`../Qwen4-35B-A3B-engram.v4.klsb` relative to the crate root; they skip cleanly when absent).

## 7. Verification matrix and anchors

Prompt: `"The capital of France is"`, `--temp 0 --ctx 2048 --klsb-cache-mb 0`,
`STRATA_FREEZE_ADAPT=1`. Hash definition and the multi-prompt anchor set are
authoritative in `H_REF_MANIFEST.md`: `h16 = SHA-256(continuation token ids as
u32 little-endian)[:16 hex]`. (The legacy 8-hex file-hash anchors formerly
listed here — `D0277056`/`EE327518`/`186694B9` — proved unreproducible and are
retired; Pass 63 reconciled this table to h16 under current semantics. The
fitted×FRAC sweep cells below are explicitly PENDING, not live stale values.)

| length | configurations (all must match) | h16 |
|---|---|---|
| 64 | derived fit, default config (prefix of the n=512 capture) | `631402945ab7a9d5` |
| 128 | derived fit, default config (prefix) | `2db4a99f7759164a` |
| 256 | derived fit, default config (prefix) | `d012a47eef56c799` |
| 512 | derived fit, default config (effective n=367, EOS) | `b1b6981fe813c359` |
| 64/128/256 | fitted {0 (EXPERT_MB=0, TIER=0, FRAC=1), 200 (1200), 720 (3840), 920 (derived)} × FRAC {0, 0.5, 1} × threads {1, 12} sweep; ngram-spec fitted 720; chain cells | PENDING recapture under Pass 63 semantics (fit-independence itself is proven by the fixture cells; the real-file sweep cells are not yet re-run) |
| fixture | `short` {1, 8, 32} × chunk {1, 4, 256} × single-chunk vs step: logits + KV bytes identical (test above) | — |
| fixture | multi-slot batched serve ≡ sequential: logits bitwise (test above) | — |
| fixture | fidelity (§2.6): BF16-canonical ≡ KLSB logits every position + tokens + KV, CPU and GPU (tests above) | — |
| fixture | CPU whole-model (`Model::step`) vs GPU step: logits **and** tokens bitwise on both (non-delta) fixtures (test above); delta gate/decay/recurrence/norm ops sweep-mirrored (tests above), no whole-delta fixture yet (§9) | — |
| fixture | spec × multi-slot combined cell: interleaved `verify`+`rollback` rounds across switched slots ≡ sequential (test above, Pass 63); tree-spec × `--parallel` refused at startup | — |
| real files | fidelity (§2.6): weight bits + sampled dots bitwise on production files (ignored tests above) | — |
| real files | fidelity end-to-end (§2.6): BF16-canonical vs KLSB, 65 positions bitwise (ignored test above; recaptured Pass 63, 320 exact launches) | — |

Multi-prompt breadth (late near-tie flips a single prompt cannot catch) is locked in
`H_REF_MANIFEST.md` under Pass 63 semantics: prose n=64 `637b06dbe620cfbf`, n=128
`0c675eb5b2d306e2`, n=512 `88ff3d9af62d59e2`; code n=512 `04f0e25df694511d`
(effective n=27, EOS); math n=64 `27f2855e8afdb297` (unchanged by Pass 63),
n=512 `fe324f40bea1a4cd` (effective n=258, EOS). The legacy code n=64 anchor is not
reproducible under either newline interpretation of its manifest prompt (config ruled out by
cross-config identical hashes) and is superseded there by pinned-bytes anchors.
BOUNCE_RUNTIME_DESIGN §3.3's "256+ tokens across multiple prompts for every phase"
bar is tracked by that manifest, not by this table.

Reproduce one cell:
`STRATA_EXPERT_MB=1200 STRATA_FREEZE_ADAPT=1 rustingstrata generate --model … --klsb … --prompt "The capital of France is" -n 64 --temp 0 --gpu --klsb-cache-mb 0 --threads 12 --ctx 2048 --vram-margin 1024 --no-spec --tok-ids out.json`
then compute h16 over the `continuation` ids in `out.json` (u32-LE SHA-256, first
16 hex — see `H_REF_MANIFEST.md`). (VRAM margin may need lowering under desktop
pressure; the hash must not move. On RAM-tight boxes bounded mode engages
automatically and changes pacing only, never numerics.)

## 8. Change discipline

Before merging any change touching `kernels.cu`, `cpu_worker.rs`, `cpu_moe.rs`, `ops.rs`,
`expert_cache.rs`, `backend.rs` combine/down-combine signatures, or the mailbox layout:

1. Run the §6 suites (single-threaded for GPU tests).
2. Re-run the §7 matrix (at minimum: fitted {0, 1200 MB, derived} × {plain, one spec lane}).
3. Never introduce FMA contraction (search your diff for `+= a * b` in kernel or CPU reference
   code — use `__fmul_rn`/`__fadd_rn` in kernels, plain separate ops in Rust).
4. Never reintroduce device-partial sums or weight reads from device `wh` for CPU picks.
5. If a hash anchor moves, the change is a semantics change: update this document's anchors and
   say so explicitly — do not silently re-baseline.

## 9. Scope limits and residuals

- **Vulkan**: combine/GEMM shaders keep FMA + partial-sum semantics and were never bitwise.
  Sidecar attach (dense and experts, every version) is **refused by default** on Vulkan
  (Pass 58); `STRATA_ALLOW_LOSSY_KLSB_VULKAN=1` restores the old functional-but-lossy
  behavior explicitly. Vulkan output is **not** covered by this guarantee. Toolchain is
  NOT the blocker (Pass 62 spike): the pinned glslc (shaderc v2026.4) is present and
  regenerates committed SPIR-V byte-identically (`tools/gen_spirv.sh`, sample-verified
  on `add.spv`), and an RTX 4070 SUPER Vulkan device is available. Remaining work is
  shader-by-shader: rewrite the step-path shaders (gemv/gemm trees, `moe_combine*`,
  `attn_decode`/`attn_merge`, router, norms, rope) to the exact separate-op orders with
  an `exp_rn` GLSL port, compile without contraction (verify no `OpFMA` in the emitted
  SPIR-V), then fixture-parity + anchor gates — a multi-day project, tracked in todolist.
- **AVX-512 CPU kernels**: implemented and shape-swept (`avx512_matches_avx2_when_available`,
  loud skip on this i7-12700KF which has no AVX-512; `KLSB_REQUIRE_AVX512=1` hard-fails
  elsewhere). Bitwise validation needs AVX-512 hardware (or an emulator, none present).
- **Sidecar binding & coverage**: load-time validation is metadata-level
  (entry↔tensor name/dims/bounds) and hot-path reconstruction does not recompute CRCs: a
  corrupt record yields wrong weights silently. The SHA-256 gate is **fail-closed by
  default** since Pass 63: when `<klsb>.sha256.json` exists (written by
  `klsb_tool hash-manifest`, which also seeds the cache), every engine start verifies
  sidecar (and GGUF) against it, amortized by a `(size, mtime)`-keyed cache
  (`<klsb>.sha256.json.ok`) so repeat runs are free and only the first run (or any
  file change) pays the full sequential hash pass. `STRATA_KLSB_REQUIRE_HASH=1`
  forces the check (hard error if the manifest is missing); `=0` opts out loudly.
  `STRATA_KLSB_DEEP_VERIFY=1` reconstructs every entry and checks its CRC-32
  (`Klsb::verify_all_crc`; opt-in — it reconstructs every entry). v4/v6 headers still
  carry no embedded content hash (v5 does — not on the production artifact); the
  manifest is the binding of record for the shipped pair. Coverage is reported loudly
  at load (`Model::load` warns listing uncovered Q4_0 matrices; production pair is
  557/557) — uncovered tensors run lossy kernels and are outside §1.
- **Sampling (temp > 0)**: draw uniforms are keyed by (seed, per-sampler draw counter)
  (`ops::uniform` / `Sampler::next_u`, Pass 62) — one draw per sampled token on non-spec
  paths, counters slot-local under serve interleaving. With identical logits the sampled
  sequence is therefore identical across step, chunked, batched, and multi-slot execution,
  and across spec rounds *within* a speculation mode (round draws are logits-determined).
  Across speculation modes (spec on vs off) at temp > 0 sequences are distributionally
  identical but **not** sample-identical: rejection sampling consumes uniforms differently
  from sequential inverse-CDF by construction. Greedy (temp = 0) remains sample-identical
  across all modes (§1).
- **HIP**: shares `kernels.cu`, so the canonical kernels apply by construction; no ROCm
  device or toolchain (`hipcc`/`rocminfo` absent, Pass 62 check) is available here to
  validate at runtime. Note `--fmad=false` is currently an NVRTC-side flag; the HIP
  compile path needs the equivalent contraction disable when validated.
- **Pure-CPU whole-model path** (`Model::step`/`verify_tokens` — the CpuRunner): bit-matches
  the GPU decode-step tree on both fixtures since Pass 62 (`cpu_whole_model_tokens_match_gpu_on_fixtures`
  asserts logits bitwise): activation quantization (per-32 group scales), plain-GEMV tree
  orders, online-softmax split order, RoPE, norms (GPU block-tree order), f16 KV rounding,
  and unified `exp_rn` (§2.4) all mirror the kernels, which now compile `--fmad=false` so
  no implicit contraction exists anywhere. DeltaNet ops are sweep-mirrored since
  Pass 63: `softplus` is the `log1p_rn(exp_rn)` composition on both sides, decay is
  `exp_rn`, the recurrence uses the GPU lane order on both CPU paths (scalar +
  AVX2-tiled, equivalence-tested), and `norm_gate` uses the 128-thread order for
  every `dv` (sweep-tested incl. `dv > 128`); a whole-delta-model CPU≡GPU fixture
  does not exist yet, so the CPU cell in §7 is claimed bitwise on the non-delta
  fixtures only. Remaining residuals: `--llama-numerics` mode (per-256 Q8K +
  LLAMA_Q8 attention — CPU stays per-32), BF16 split-K (`STRATA_SK`), quantized KV
  modes (q8/q4/turbo — CPU matches default f16 only), vision projector norms.
  The production CPU anchor is RAM-blocked on ≤32 GiB boxes (see bounded mode below) —
  capture on a ≥64 GiB machine.
- **Exactness invalidators (fail-closed gate, Pass 63)**: `--llama-numerics`,
  `STRATA_SK` split-K, quantized KV (`--kv q8/q4/turbo*`), and `--tail-skip` take a
  run outside §1; at engine start the runner prints a prominent
  `*** EXACTNESS §1 DOES NOT APPLY` banner listing every active invalidator
  (`exactness_invalidators`), so no such run carries a silent exactness claim.
- **Bounded memory mode (permanent, flag-free; Pass 63, tuned Pass 64, retuned Pass 65)**: when
  the mapped footprint (GGUF + sidecar + tier) exceeds twice the available RAM,
  bounded mode engages automatically every run — no operator flags: token
  threads capped (12 deep-bound / 16 bound, by footprint ratio), tier rows
  served by mmap slices by default (zero-copy faults bounded by the governor
  trim below; a bounded profile-pinned exact BF16 cache (avail/32, ≤384 MiB)
  serves the hottest CPU misses from RAM; `STRATA_TIER_PREAD=1` opts into paced whole-matrix `pread`
  serving via a shared byte-capped CLOCK cache (avail/6, ≤2.5 GiB, charged to
  the anon budget) with singleflight staging (one `pread` per cold matrix;
  contended waiters wait a bounded 500 µs then serve their own rows from the
  mmap slice) and async warming threads); placements (fill, adapt, settle,
  prefill/step staging) rate-paced by one persistent token bucket at
  512 MiB/s of actual copied bytes charged at the `place()` choke point
  (128 MiB burst, prefetch batch skipped at load), tier loader `pread`s (opt-in
  path) by a second bucket at 1.5 GiB/s, adapt staged-byte budget 192 MiB/adapt
  with round-robin pool service, settle total-exempt but rate-paced, direct
  side-stream staging (Pass 63 pinned-ring forcing removed — pacing bounds
  the fault rate, the ring did not), speculative prefill hints and early staging
  disabled, pin arena disabled, default prefill chunk floored at 1024, and a
  working-set governor as sole quota owner (true-WS measurement, privileges
  enabled in-token with trim-variant fallback — variant 1 proven working even
  in the sandbox job 2026-12-24; live floored target = resident anon arenas +
  matrix cache + baked/cache budgets + 5 GiB, 1 s tick, trim at +25%;
  `STRATA_WS_CAP_MB` folds into its target), and a RAM watchdog that exits the
  process (code 3) if available RAM falls below 2048 MiB
  (`STRATA_RAM_FLOOR_MB` overrides; 3,072 measured false-tripping legit
  settle bursts against ±2 GiB of other-app fluctuation) — a hard automated
  kill before pagefile spill, proven in anger 2026-12-24 (fired at
  2,700–3,042 MiB available in tuning experiments, page writes still 0). Anonymous arena
  admission is capped at avail/3 + 8 GiB headroom (tier) / pin budget, leaving
  the majority of RAM open for the OS. Verified by perf counters on the
  production pair (2026-12-24, shipped config): zero page writes across
  load+decode at every poll, modified list flat, governor trims logged and
  effective, watchdog silent at the shipped governor room; decode
  3.15–3.45 tok/s prose (parity class vs the historical 3.7–4.2 tok/s
  unbounded mmap-fault mode — whose saturation/spill episodes are now
  prevented by the governor+watchdog bound instead of operator luck).
  Residual: with a ~120 GiB universe on 32 GiB, cold expert reads still stream
  from disk at a bounded steady rate (physics, not thrash). `STRATA_WS_CAP_MB`
  remains as an operator tightening knob on top of the governor target. The
  mode decision is latched per load (keyed by mapped footprint) so all sites
  agree; the governor's `extra` is published live per load (baked + parked +
  exact-cache capacity + PLE budget + evict reservation) and its trims are
  logged. Pass 65 audit fixes: CLOCK eviction, singleflight + bounded-waiter
  fallback, thread-local stage cache, warm-queue dedup, true tier file-length
  footprint, settle exemption (placement was budget-starved to pool 0), adapt
  cadence floor removal with pool rotation, tier serves on profile mismatch
  (placement is perf-only; entry bytes exact), profile save merges
  elementwise-max behind a 262,144-pick gate (short runs cannot churn the
  corpus profile), governor privilege-enable + trim-variant fallback (err 203
  fix, in-sandbox proven), dead 498 MiB prefill slab skipped on
  exact-sequential models (+113 fitted slots), settle actually runs on the
  step-prefill path with prompt-normalized blending (it was dead code there:
  15:85 dilution + step-path bypass; measured hit 52.6% → 60.6% n=64,
  63.9% aggregate / 4.09 tok/s at n=512). Note on hit-rate history: the
  oft-cited 85–90% figures are spec-draft acceptance (todolist Pass 7) and an
  inherited 83% comment from a different model with an 8k-token prompt; the
  only ≥75% expert-hit log on this box is the 4,500-slot GGUF-only Q4 run
  (96.1%). The genuine Pass 63 regression (adapt capped to 24 swaps into
  pool 0, hit pinned at 40.6%) is reversed; 52.6%→60.6%+ is the measured
  recovery on the production config.
- **`--tail-skip`**: explicitly lossy opt-in (dropped CPU picks contribute zero rows by design).
  With it enabled, §1 does not apply. Default off.
- **Draft models**: proposal-only (§3.4); their internal numerics are unconstrained.
- **`exp_rn` accuracy**: semantics are *defined* by `exp_rn` (§2.4); it differs from libm `expf`
  by ≤31 ulp in the far tails. This is a deliberate, documented semantics choice, not drift.
- **Fidelity scope (§2.6)**: the zero-KLD claim is against the pinned RS-BF16-canonical
  reference (same numerics, BF16 provenance), proven by the §6 fidelity tests including the
  real-file end-to-end capture (recaptured Pass 63 under current semantics). There is no
  single "the BF16 output": llama.cpp's BF16 build (libm `expf`, its own GEMM orders) is a
  different family member, and bitwise equality with it is neither claimed nor achievable
  without bit-matching its libm/GEMM stack. Within RS, BF16-canonical ≡ KLSB exactly.

## Appendix: key symbols

| concern | CPU | GPU (kernels.cu) |
|---|---|---|
| dot tree | `klsb::exact_tree`, `exact_dot_row{,_scalar,_avx2}` | `klsb_reduce_tree`, `klsb_dot_blocks{,_ext}` |
| canonical BF16 (§2.6) | `klsb::exact_dot_row_bf16_canonical{,_bits,_fast}`, `bf16_canonical_matvec`; `cpu_moe::expert_outputs_bf16_canonical` | `klsb_bf16{,_pair,_moe_gemv,_moe_gemv_multi}` (decoded marking at upload) |
| exact sequential gates (§3.3) | — | `GpuModel::exact_sequential` / `exact_batched_sequential` / `exact_chunk_covered` (`STRATA_FORCE_CHUNKED_PREFILL=1` disables the fallbacks) |
| v4 reconstruction | `walk_v4_block_bits`, `decode_compact_pool`, `exact_dot_row_sidecar_v4_avx2` | `klsb_w_lane_ext`, `klsb_v4_prepare`, `klsb_v4_pool_word`, `klsb_v4_group_lane` |
| silu/sigmoid | `ops::exp_rn`, `ops::silu`, `ops::sigmoid` | `exp_rn`, `silu`, `sigmoid` |
| combine | `cpu_moe` routed accumulation; worker partials (Vulkan) | `moe_combine`, `moe_combine_seq` |
| mailbox | `cpu_worker::Mailbox` (`IDS=32`, `DONE=16`) | `moe_route` mailbox writes; `moe_combine` spin |
| slots | `decoded_requested = false` (`ExpertCache::new_in`) | — |

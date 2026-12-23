# Bit and Token Exactness

Status: **canonical since Pass 14 (2026-12-21)**; amended Pass 57 (2026-12-23, §2.6 canonical
BF16 fidelity) and Pass 58 (2026-12-23: non-vacuous forced-chunked gate, hard-error canonical
edges, serve-batching bypass + multi-slot parity, Vulkan refusal, coverage/binding scope).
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
- prefill chunking and serve batching (exact modes bypass to the step path until chunked/
  batched kernels bit-match, §3.3; equivalence pinned for `short` {1, 8, 32} × chunk {1, 4, 256}
  on logits **and** KV bytes, plus multi-slot batch parity),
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
- **Chunking/batching bypass (Pass 54–58)**: exact modes (`GpuModel::exact_sequential`) take
  the step path unconditionally — `prefill_with`, `prefill_slots`, `step_batch`, and
  `step_rows` alike — because chunked/batched kernels (`attn_prefill_m_at` online softmax,
  `gemm_dense` accumulation, fused residual adds, batched GEMM shapes) reimplement stages with
  different fusion/accumulation than the step tree and do not yet bit-match it (multi-slot
  batched prefill was found diverging at step 0, Pass 58). `short`/`chunk` equivalence on
  logits **and** KV bytes is pinned by `chunked_prefill_decode_matches_step_prefill`, and
  multi-slot parity by `multi_slot_batch_matches_sequential_logits`. The bypass is only
  removable when the **ignored** gate `chunked_prefill_forced_matches_step_prefill` passes
  with `STRATA_FORCE_CHUNKED_PREFILL=1` (it fails today — that failure is the gate working).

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
| `gpu_model::prefill::tests::chunked_prefill_decode_matches_step_prefill` | `short` {1, 8, 32} × chunk {1, 4, 256} × single-chunk (prompts 4/12/40): logits **and KV bytes** bit-identical to step prefill under the §3.3 bypass |
| `gpu_model::prefill::tests::chunked_prefill_forced_matches_step_prefill` *(ignored, expected FAIL)* | non-vacuous gate: with `STRATA_FORCE_CHUNKED_PREFILL=1` the bypass is off and chunked kernels run for real; must pass before the bypass is removed |
| `gpu_model::prefill::tests::multi_slot_batch_matches_sequential_logits` | two slots batched (`prefill_slots` + `step_batch`) ≡ sequential runs, logits bitwise (exact sequential fallbacks) |
| `gpu_model::prefill::tests::real_bf16_canonical_gpu_matches_klsb_logits` *(ignored)* | production files end-to-end: BF16-canonical vs KLSB, 65 logit positions + tokens + KV bitwise; dispatch counters assert exact-only expert launches (RAM-gated ≥16 GiB, single attempt) |
| `klsb::tests::avx512_matches_avx2_when_available` | AVX-512 plain/flags/pairs/sidecar/dispatch ≡ scalar for cols 32–512 (loud skip when the CPU lacks AVX-512; `KLSB_REQUIRE_AVX512=1` hard-fails) |
| `expert_cache::tests::pool_slot_counts_distribute_leftover_by_remainder` | allocator top-up arithmetic |
| `cpu_moe` scratch tests (27) | fused scratch ≡ `experts`/`experts_multi` bitwise |

Real-file tests are `#[ignore]`d; enable with `-- --ignored` and optionally
`RS_REAL_GGUF`/`RS_REAL_KLSB` (defaults: `../Qwen4-35B-A3B-Q4_0.gguf`,
`../Qwen4-35B-A3B-engram.v4.klsb` relative to the crate root; they skip cleanly when absent).

## 7. Verification matrix and anchors

Prompt: `"The capital of France is"`, `--temp 0 --ctx 2048 --klsb-cache-mb 0`,
`STRATA_FREEZE_ADAPT=1`. Hash = SHA-256 (first 8 hex) of the `--tok-ids` file.

| length | configurations (all must match) | hash |
|---|---|---|
| 64 | fitted {0 (EXPERT_MB=0, TIER=0, FRAC=1), 200 (1200), 720 (3840), 920 (derived)} × FRAC {0, 0.5, 1} × threads {1, 12} | `D0277056` |
| 256 | fitted {0, 200, 920} | `EE327518` |
| 128 | ngram-spec fitted 720; chain 300+200; chain 303+226 (post-allocator); plain fitted 920 `STRATA_NO_BESIDE=1` | `186694B9` |
| fixture | `short` {1, 8, 32} × chunk {1, 4, 256} × single-chunk vs step: logits + KV bytes identical (test above) | — |
| fixture | multi-slot batched serve ≡ sequential: logits bitwise (test above) | — |
| fixture | fidelity (§2.6): BF16-canonical ≡ KLSB logits every position + tokens + KV, CPU and GPU (tests above) | — |
| real files | fidelity (§2.6): weight bits + sampled dots bitwise on production files (ignored tests above) | — |
| real files | fidelity end-to-end (§2.6): BF16-canonical vs KLSB, 65 positions bitwise (ignored test above, Pass 58 capture) | — |

Multi-prompt breadth (late near-tie flips a single prompt cannot catch) is locked in
`H_REF_MANIFEST.md`: prose/code/math at n=64/128 with h16 anchors and all four n=512 captures
(Pass 58–59; prose/math EOS-terminated at 219/251). The legacy code n=64 anchor is not
reproducible under either newline interpretation of its manifest prompt (config ruled out by
cross-config identical hashes) and is superseded there by pinned-bytes anchors.
BOUNCE_RUNTIME_DESIGN §3.3's "256+ tokens across multiple prompts for every phase"
bar is tracked by that manifest, not by this table.

Reproduce one cell:
`STRATA_EXPERT_MB=1200 STRATA_FREEZE_ADAPT=1 rustingstrata generate --model … --klsb … --prompt "The capital of France is" -n 64 --temp 0 --gpu --klsb-cache-mb 0 --threads 12 --ctx 2048 --vram-margin 1024 --no-spec --tok-ids out.json`
then hash `out.json`. (VRAM margin may need lowering under desktop pressure; the hash must not move.)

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

- **Vulkan**: combine shaders (`moe_combine.comp`, `moe_down_combine.comp`,
  `moe_combine_seq.comp`) are unchanged — FMA + partial-sum semantics, and the backend's lossy
  GEMM paths were never bitwise. Sidecar attach (dense and experts, every version) is
  **refused by default** on Vulkan (Pass 58); `STRATA_ALLOW_LOSSY_KLSB_VULKAN=1` restores the
  old functional-but-lossy behavior explicitly. Vulkan output is **not** covered by this
  guarantee. (SPIR-V cannot be regenerated on the dev box: no glslc/Vulkan SDK;
  `spirv_is_fresh` is unaffected since shaders are untouched.)
- **Sidecar binding & coverage**: load-time validation is metadata-level (entry↔tensor
  name/dims/bounds, plus CRCs under `klsb-verify`/deep validation). v4/v6 headers carry no
  content binding to the Q4 file (v5 does — not on the production artifact), and hot-path
  reconstruction does not recompute CRCs: a corrupt record yields wrong weights silently.
  Verify artifacts offline before serving. Coverage is reported loudly at load (`Model::load`
  warns listing uncovered Q4_0 matrices; production pair is 557/557) — uncovered tensors run
  lossy kernels and are outside §1.
- **Sampling (temp > 0)**: out of scope. The guarantee is greedy-token exactness; at temp > 0
  identical logits are necessary but not sufficient — RNG consumption order must also match,
  and speculation lanes change forward-pass counts. No distributional claim is made.
- **HIP**: shares `kernels.cu`, so the canonical kernels apply by construction; no ROCm device is
  available here to validate at runtime.
- **Pure-CPU whole-model path** (`cpu_model`/model.rs CPU-only inference): shares `cpu_moe`
  expert math and `ops::silu`, but its dense/attention CPU kernels are outside the §7 matrix.
- **`--tail-skip`**: explicitly lossy opt-in (dropped CPU picks contribute zero rows by design).
  With it enabled, §1 does not apply. Default off.
- **Draft models**: proposal-only (§3.4); their internal numerics are unconstrained.
- **`exp_rn` accuracy**: semantics are *defined* by `exp_rn` (§2.4); it differs from libm `expf`
  by ≤31 ulp in the far tails. This is a deliberate, documented semantics choice, not drift.
- **Fidelity scope (§2.6)**: the zero-KLD claim is against the pinned RS-BF16-canonical
  reference (same numerics, BF16 provenance), proven by the §6 fidelity tests including the
  real-file end-to-end capture (Pass 58). There is no
  single "the BF16 output": llama.cpp's BF16 build (libm `expf`, its own GEMM orders) is a
  different family member, and bitwise equality with it is neither claimed nor achievable
  without bit-matching its libm/GEMM stack. Within RS, BF16-canonical ≡ KLSB exactly.

## Appendix: key symbols

| concern | CPU | GPU (kernels.cu) |
|---|---|---|
| dot tree | `klsb::exact_tree`, `exact_dot_row{,_scalar,_avx2}` | `klsb_reduce_tree`, `klsb_dot_blocks{,_ext}` |
| canonical BF16 (§2.6) | `klsb::exact_dot_row_bf16_canonical{,_bits,_fast}`, `bf16_canonical_matvec`; `cpu_moe::expert_outputs_bf16_canonical` | `klsb_bf16{,_pair,_moe_gemv,_moe_gemv_multi}` (decoded marking at upload) |
| exact sequential gate (§3.3) | — | `GpuModel::exact_sequential` (`STRATA_FORCE_CHUNKED_PREFILL=1` disables) |
| v4 reconstruction | `walk_v4_block_bits`, `decode_compact_pool`, `exact_dot_row_sidecar_v4_avx2` | `klsb_w_lane_ext`, `klsb_v4_prepare`, `klsb_v4_pool_word`, `klsb_v4_group_lane` |
| silu/sigmoid | `ops::exp_rn`, `ops::silu`, `ops::sigmoid` | `exp_rn`, `silu`, `sigmoid` |
| combine | `cpu_moe` routed accumulation; worker partials (Vulkan) | `moe_combine`, `moe_combine_seq` |
| mailbox | `cpu_worker::Mailbox` (`IDS=32`, `DONE=16`) | `moe_route` mailbox writes; `moe_combine` spin |
| slots | `decoded_requested = false` (`ExpertCache::new_in`) | — |

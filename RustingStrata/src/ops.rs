//! Scalar f32 reference math.

/// Warp xor-shuffle tree sum (kernels.cu `warp_sum`, offsets 16, 8, 4, 2, 1; snapshot per step,
/// as the simultaneous shuffles). Every lane ends with the total; lane 0's copy is returned.
fn warp_xor_sum(v: &mut [f32; 32]) -> f32 {
    for o in [16usize, 8, 4, 2, 1] {
        let mut nv = *v;
        for lane in 0..32 { nv[lane] = v[lane] + v[lane ^ o]; }
        *v = nv;
    }
    v[0]
}

/// Sum of squares in the exact accumulation order of the CUDA `rms_norm` kernel
/// (256-thread block: strided per-thread partials `i, i+256, i+512, i+768, +=1024…`,
/// warp xor-shuffle tree per warp, then the 8-warp shared tree; kernels.cu `block_sum`).
/// Pass 62: CPU whole-model forward bit-matching the GPU step tree, stage by stage.
fn sumsq_gpu_order(x: &[f32]) -> f32 {
    let n = x.len();
    let mut shared = [0f32; 32];
    for (wt, sh) in shared.iter_mut().take(8).enumerate() {
        let mut v = [0f32; 32];
        for lane in 0..32 {
            let mut i = wt * 32 + lane;
            let mut s = 0f32;
            while i + 768 < n {
                let (a, b, c, d) = (x[i], x[i + 256], x[i + 512], x[i + 768]);
                s += a * a;
                s += b * b;
                s += c * c;
                s += d * d;
                i += 1024;
            }
            while i < n {
                s += x[i] * x[i];
                i += 256;
            }
            v[lane] = s;
        }
        *sh = warp_xor_sum(&mut v);
    }
    warp_xor_sum(&mut shared)
}

pub fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let ms = sumsq_gpu_order(x) / x.len() as f32;
    let s = 1.0 / (ms + eps).sqrt();
    for ((o, v), w) in out.iter_mut().zip(x).zip(w) { *o = v * s * w; }
}

/// RMS norm in the CUDA `norm_gate` kernel's accumulation order (Pass 63): 128-thread block,
/// strided per-thread partials, warp xor-tree per warp, then `block_sum` over the 4 warp
/// partials — the same tree as `sumsq_l2_gpu_order`, which `rms_norm`'s 256-thread order
/// does NOT reproduce for `dv > 128` (and differs even at 128 in general). The delta CPU
/// path applies the gate (`silu`/`sigmoid(z)`) separately after this, matching the
/// kernel's `(v * sc) * w * gate(z)` left-to-right order.
pub fn norm_gate_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let ms = sumsq_l2_gpu_order(x) / x.len() as f32;
    let s = 1.0 / (ms + eps).sqrt();
    for ((o, v), w) in out.iter_mut().zip(x).zip(w) { *o = v * s * w; }
}

/// Sum of squares in the exact accumulation order of the CUDA `l2_norm` kernel
/// (kernels.cu:3312-3318, launched with a 128-thread block in cuda/mod.rs `l2_norm` and
/// hip/mod.rs `l2_norm`): thread `t` accumulates `x[t], x[t+128], x[t+256], …` sequentially,
/// warp xor-tree per warp, then `block_sum` over the 4 warp partials. For a 128-wide row this
/// is also the inline norm in `conv_silu` (kernels.cu:4666, one value per thread), which the
/// decode tree launches only when the head is 128 wide (otherwise the standalone kernel runs).
fn sumsq_l2_gpu_order(x: &[f32]) -> f32 {
    let n = x.len();
    let mut shared = [0f32; 32];
    for (wt, sh) in shared.iter_mut().take(4).enumerate() {
        let mut v = [0f32; 32];
        for lane in 0..32 {
            let mut i = wt * 32 + lane;
            let mut s = 0f32;
            while i < n {
                s += x[i] * x[i];
                i += 128;
            }
            v[lane] = s;
        }
        *sh = warp_xor_sum(&mut v);
    }
    warp_xor_sum(&mut shared)
}

/// Round-trip through f16 (round-to-nearest-even), matching the GPU KV cache's
/// `__float2half` store in its default f16 mode (Pass 62 CPU-cell work).
pub fn f16_round(x: f32) -> f32 {
    half::f16::from_f32(x).to_f32()
}

pub fn l2_norm(x: &mut [f32], eps: f32) {
    let s = 1.0 / sumsq_l2_gpu_order(x).sqrt().max(eps);
    for v in x { *v *= s; }
}

/// Deterministic expf mirrored bit-for-bit by the CUDA `exp_rn` helper in kernels.cu: the integer part
/// k = round_ties_even(x * log2e) is selected in f32 (identical product + rounding on both sides), the
/// residual is formed in f64 (IEEE round-to-nearest on both sides) and rounded once to f32, then a
/// degree-8 Horner polynomial in f32 with every op rounded separately (no FMA on either side: plain Rust
/// ops here, __fmul_rn/__fadd_rn in CUDA), scaled by the bit-constructed 2^k. Accuracy ~2 ulp vs true exp.
/// Used by silu/sigmoid so CPU-bypass and GPU expert activations agree bit-for-bit (the previous libm-vs-
/// CUDA expf pair diverged on ~12% of inputs; see the swiglu sweep test in cuda/mod.rs).
pub fn exp_rn(x: f32) -> f32 {
    if x > 88.0 { return f32::INFINITY; }
    if x < -87.0 { return 0.0; }
    let kf = (x * 1.4426950408889634f32).round_ties_even();
    let r = (x as f64 - kf as f64 * 0.6931471805599453) as f32;
    let mut p = 2.4801587e-5f32;
    p = p * r + 0.0001984127f32;
    p = p * r + 0.0013888889f32;
    p = p * r + 0.008333334f32;
    p = p * r + 0.041666668f32;
    p = p * r + 0.16666667f32;
    p = p * r + 0.5f32;
    p = p * r + 1.0f32;
    p = p * r + 1.0f32;
    p * f32::from_bits(((kf as i32 + 127) as u32) << 23)
}

pub fn silu(x: f32) -> f32 { x / (1.0 + exp_rn(-x)) }
pub fn sigmoid(x: f32) -> f32 { 1.0 / (1.0 + exp_rn(-x)) }

/// `ln(1 + y)` mirrored bit-for-bit by the CUDA `log1p_rn` helper in kernels.cu (Pass 63):
/// `z = 1 + y` (rounded once; `z == 1` returns `y`, the correctly rounded tiny-y result),
/// exponent extracted by bit surgery, mantissa in [1, 2), `log(m) = 2 * atanh-series(s)` with
/// `s = (m-1)/(m+1)` summed ascending `s + s^3/3 + ... + s^17/17`, every op rounded separately
/// (plain Rust here, `__f*_rn` in CUDA; `ln2` constructed from identical bits on both sides).
/// Domain here is `y >= 0` (via `exp_rn` in `softplus`); `y <= -1` gives NaN like libm.
pub fn log1p_rn(y: f32) -> f32 {
    let z = 1.0f32 + y;
    if z == 1.0 {
        return y;
    }
    let bits = z.to_bits();
    let e = ((bits >> 23) & 0xff) as i32 - 127;
    let m = f32::from_bits((bits & 0x007f_ffff) | (127 << 23));
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    let mut sum = s;
    let mut p = s;
    p = p * s2;
    sum += p / 3.0;
    p = p * s2;
    sum += p / 5.0;
    p = p * s2;
    sum += p / 7.0;
    p = p * s2;
    sum += p / 9.0;
    p = p * s2;
    sum += p / 11.0;
    p = p * s2;
    sum += p / 13.0;
    p = p * s2;
    sum += p / 15.0;
    p = p * s2;
    sum += p / 17.0;
    let ln2 = f32::from_bits(0x3f31_7218);
    e as f32 * ln2 + 2.0 * sum
}

/// DeltaNet gate `softplus`: `x` itself past 20, else `log1p_rn(exp_rn(x))` — the exact
/// mirrored composition of the CUDA `softplus` helper (Pass 63; was libm `exp().ln_1p()`,
/// an uncovered CPU/GPU divergence on the delta-hybrid production architecture).
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { log1p_rn(exp_rn(x)) }
}

/// SoloSpec draft-lane LoRA delta `y += scale * B(A x)` in the shared reference order.
///
/// Precision/order contract (mirrored bit-for-bit by the CUDA `solospec_lora_a`/`solospec_lora_b` kernels):
/// inputs/weights are rounded to BF16 (round-to-nearest-even) before each multiply; the hidden dot
/// `h[r] = sum_i bf16(x[i]) * bf16(A[r,i])` accumulates in FP32 in ascending `i`; the output dot
/// `d[o] = sum_r h[r] * bf16(B[o,r])` accumulates in FP32 in ascending `r`; the delta is rounded to BF16 once
/// (`bf16(scale * d[o])`) and added to the FP32 residual `y[o]`. Shapes: `a` is `rank x in_dim`, `b` is
/// `out_dim x rank`, `x` is `in_dim`, `y` is `out_dim`.
pub fn lora_delta_apply(
    a: &[f32],
    b: &[f32],
    x: &[f32],
    rank: usize,
    in_dim: usize,
    out_dim: usize,
    scale: f32,
    y: &mut [f32],
) -> anyhow::Result<()> {
    anyhow::ensure!(rank > 0 && in_dim > 0 && out_dim > 0, "lora delta: rank/in_dim/out_dim must be positive");
    anyhow::ensure!(a.len() == rank * in_dim, "lora delta: A has {} values, expected {}x{}", a.len(), rank, in_dim);
    anyhow::ensure!(b.len() == out_dim * rank, "lora delta: B has {} values, expected {}x{}", b.len(), out_dim, rank);
    anyhow::ensure!(x.len() == in_dim, "lora delta: x has {} values, expected {in_dim}", x.len());
    anyhow::ensure!(y.len() == out_dim, "lora delta: y has {} values, expected {out_dim}", y.len());
    anyhow::ensure!(scale.is_finite(), "lora delta: scale must be finite");
    if scale == 0.0 { return Ok(()); }
    let round = |v: f32| half::bf16::from_f32(v).to_f32();
    let mut h = vec![0f32; rank];
    for r in 0..rank {
        let row = &a[r * in_dim..(r + 1) * in_dim];
        let mut s = 0.0f32;
        for i in 0..in_dim {
            s += round(x[i]) * round(row[i]);
        }
        h[r] = s;
    }
    for o in 0..out_dim {
        let row = &b[o * rank..(o + 1) * rank];
        let mut s = 0.0f32;
        for r in 0..rank {
            s += h[r] * round(row[r]);
        }
        y[o] += round(scale * s);
    }
    Ok(())
}

pub fn softmax(x: &mut [f32]) {
    let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut s = 0.0;
    for v in x.iter_mut() { *v = (*v - m).exp(); s += *v; }
    for v in x { *v /= s; }
}

/// Softmax in the GPU `topk_warp` order (kernels.cu:7678-7688, the router path): max, then
/// `exp_rn(v-m)` accumulated per lane over stride-32 rounds (lane l holds indices l, l+32, …;
/// absent lanes hold 0), warp xor-tree sum, per-element divide. Pass 62 CPU-cell work.
pub fn softmax_warp_order(x: &mut [f32]) {
    let m = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut lane_sums = [0f32; 32];
    for (i, v) in x.iter_mut().enumerate() {
        *v = exp_rn(*v - m);
        lane_sums[i % 32] += *v;
    }
    let s = warp_xor_sum(&mut lane_sums);
    for v in x { *v /= s; }
}

/// Softmax over `x` plus one extra learnable logit (`sink`, the attention sink): the sink takes probability
/// mass that the visible keys then do not get. `None` is a plain softmax.
///
/// Sequential two-pass form (global max, ascending exp sum, per-element divide). This does NOT
/// bit-match the GPU decode attention: `attn_decode_t` (kernels.cu:7260-7339) is an online softmax
/// over 32-position chunks within 16/32 position splits (chunk maxes, running-sum rescaling, warp
/// sums; `expf`, not `exp_rn`), and `attn_merge` (kernels.cu:7553-7584) merges splits and divides
/// once — probabilities are never materialized, so `attn_mix`'s separate probability-weighted V sum
/// cannot match it through this helper alone. Bit-matching needs the online/split restructure in
/// `model.rs` (plus an `expf` mirror); see the Pass 62 ops report.
pub fn softmax_sink(x: &mut [f32], sink: Option<f32>) {
    let Some(sink) = sink else { return softmax(x) };
    let m = x.iter().cloned().fold(sink, f32::max);
    let mut s = (sink - m).exp();
    for v in x.iter_mut() { *v = (*v - m).exp(); s += *v; }
    for v in x { *v /= s; }
}

/// NEOX-style rotary embedding on the first `n_rot` dims: pairs (i, i + n_rot/2).
pub fn rope_neox(x: &mut [f32], n_rot: usize, pos: usize, base: f32) {
    let half = n_rot / 2;
    for i in 0..half {
        let theta = pos as f64 * (base as f64).powf(-2.0 * i as f64 / n_rot as f64);
        let (s, c) = (theta.sin() as f32, theta.cos() as f32);
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}

/// Reduction in the exact accumulation order of the CUDA `vit_norm` kernel (kernels.cu:4215-4225,
/// launched with a 256-thread block): thread `t` accumulates `term(t), term(t+256), …` sequentially,
/// warp xor-tree per warp, then `block_sum` over the 8 warp partials.
fn sum256_gpu_order(n: usize, term: impl Fn(usize) -> f32) -> f32 {
    let mut shared = [0f32; 32];
    for (wt, sh) in shared.iter_mut().take(8).enumerate() {
        let mut v = [0f32; 32];
        for lane in 0..32 {
            let mut i = wt * 32 + lane;
            let mut s = 0f32;
            while i < n {
                s += term(i);
                i += 256;
            }
            v[lane] = s;
        }
        *sh = warp_xor_sum(&mut v);
    }
    warp_xor_sum(&mut shared)
}

/// LayerNorm over one row (`ggml_norm`, not RMS): mean/variance over all features, then `w`/`b`.
/// Both reductions use the `vit_norm` block order above (its only GPU counterpart; the vision
/// projector is the only caller, so this is off the text step path).
pub fn layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mean = sum256_gpu_order(n, |i| x[i]) / n as f32;
    let var = sum256_gpu_order(n, |i| { let d = x[i] - mean; d * d }) / n as f32;
    let inv = 1.0 / (var + eps).sqrt();
    for (((o, &v), &wv), &bv) in out.iter_mut().zip(x).zip(w).zip(b) { *o = (v - mean) * inv * wv + bv; }
}

/// Quick GELU used by llama.cpp's `ggml_gelu_quick`: `x * sigmoid(1.702 * x)`.
pub fn gelu_quick(x: f32) -> f32 { x * sigmoid(1.702 * x) }

/// Exact GELU used by llama.cpp's `ggml_gelu` (tanh approximation).
pub fn gelu(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_56;
    const A: f32 = 0.044_715;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * x * (1.0 + A * x * x)).tanh())
}

/// Vision-encoder M-RoPE: `d_head/2` pairs, first `d_head/4` pairs use `y`, next `d_head/4` use `x`.
/// The theta exponent resets at each section, matching `ggml_mrope_cache_init(..., indep_sects=true)`.
pub fn rope_vision(x: &mut [f32], y: i32, x_pos: i32, base: f32) {
    let d = x.len();
    let half = d / 2;
    let section = half / 2;
    let theta_scale = base.powf(-2.0 / half as f32);
    for i in 0..half {
        let (pos, local) = if i < section { (y, i) } else { (x_pos, i - section) };
        let theta = pos as f32 * theta_scale.powi(local as i32);
        let (s, c) = (theta.sin(), theta.cos());
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}

/// Text-model M-RoPE: pairs `(i, i + n_rot/2)`, the section only selects the position; the theta exponent is
/// global `i`, matching `ggml_rope_multi` for `GGML_ROPE_TYPE_MROPE`.
pub fn rope_mrope(x: &mut [f32], n_rot: usize, pos: [i32; 4], sections: [usize; 4], base: f32) {
    let half = n_rot / 2;
    let theta_scale = base.powf(-2.0 / n_rot as f32);
    let mut ends = [0usize; 4];
    let mut acc = 0;
    for i in 0..4 { acc += sections[i]; ends[i] = acc; }
    for i in 0..half {
        let sec = if i < ends[0] { 0 } else if i < ends[1] { 1 } else if i < ends[2] { 2 } else { 3 };
        let theta = pos[sec] as f32 * theta_scale.powi(i as i32);
        let (s, c) = (theta.sin(), theta.cos());
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}

/// Indices of the `k` largest values, descending; ties go to the lower index.
pub fn top_k(p: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..p.len()).collect();
    idx.sort_by(|&a, &b| p[b].total_cmp(&p[a]).then(a.cmp(&b)));
    idx.truncate(k);
    idx
}

/// Index of the largest value; the first one on ties (same order as `top_k`).
pub fn argmax(x: &[f32]) -> usize {
    (1..x.len()).fold(0, |b, i| if x[i].total_cmp(&x[b]).is_gt() { i } else { b })
}

const NON_FINITE: &str = "the forward pass produced NaN or infinite logits";

/// Token choice after the logits: greedy when `temp` is 0, else softmax(logits / temp) cut to the `top_k` most likely
/// tokens (0 = no cut), then to the smallest set whose probability reaches `top_p`, then to the tokens whose
/// probability before the temperature is at least `min_p` times the best one's (llama.cpp's order and min-p).
#[derive(Clone, Debug)]
pub struct Sampler {
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    /// 0 is off.
    pub min_p: f32,
    /// RNG seed word; must not be 0. Uniforms are keyed by (`rng`, `draws`) — never by
    /// execution path, scheduling, or speculation depth (Pass 62, EXACTNESS §9).
    pub rng: u64,
    /// Uniforms consumed so far by this sampler (one per sampled token on non-spec paths;
    /// per slot/request, so serve interleaving cannot move a slot's sequence).
    pub draws: u64,
    /// OpenAI `presence_penalty`: subtracted once from the logit of every token among the last `last_n` returned ones.
    pub presence: f32,
    /// OpenAI `frequency_penalty`: subtracted from a token's logit once per time it is among the last `last_n` returned.
    pub frequency: f32,
    /// llama.cpp `repeat_penalty`: the logit of a token among the last `last_n` returned ones is divided by it when
    /// positive, multiplied when not. 1 is off.
    pub repeat: f32,
    /// llama.cpp `penalty_last_n`, the window of `repeat`, `presence` and `frequency` (as llama.cpp): 0 turns them
    /// off, a negative value takes the whole reply. Counted over the whole reply, a frequency penalty of 0.2 took
    /// 10 logits from a comma used 50 times: a long reply lost its common tokens and broke apart (#175).
    pub last_n: i32,
    /// DRY ("don't repeat yourself") multiplier; 0 is off. A token that would extend a sequence of `n >=
    /// dry_allowed` tokens that already appeared in the reply loses `dry_mult * dry_base^(n - dry_allowed)` of logit.
    pub dry_mult: f32,
    pub dry_base: f32,
    pub dry_allowed: usize,
    /// Tokens a DRY match does not cross (their text has a newline, colon, quote or asterisk); empty for none.
    pub dry_breakers: std::sync::Arc<Vec<bool>>,
    /// The ids of `<tool_call>` and `</tool_call>`: no penalty applies between them (and those tokens are not
    /// counted), so tool arguments may copy paths and names the reply already wrote.
    pub tool_tags: Option<(usize, usize)>,
    /// The returned tokens in order (outside tool calls), for DRY.
    pub hist: Vec<usize>,
    pub in_tool: bool,
    /// The request's `logit_bias` and grammar, applied after the penalties.
    pub limit: Option<crate::grammar::Constraint>,
    /// Temperature while inside `<think>` and after `</think>`; `None` keeps `temp` for that phase.
    #[doc(hidden)]
    pub think_temp: Option<f32>,
    #[doc(hidden)]
    pub answer_temp: Option<f32>,
}

/// DRY looks back this many reply tokens, and matches at most this long.
const DRY_WINDOW: usize = 4096;
const DRY_MAX_MATCH: usize = 64;

impl Sampler {
    pub fn greedy() -> Self {
        Sampler { temp: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, rng: 1, draws: 0, presence: 0.0, frequency: 0.0, repeat: 1.0, last_n: 64,
            dry_mult: 0.0, dry_base: 1.75, dry_allowed: 2, dry_breakers: Default::default(), tool_tags: None,
            hist: Vec::new(), in_tool: false, limit: None, think_temp: None, answer_temp: None }
    }

    /// The temperature for the current phase: the phase's own value, else `base` (the request's or the server's).
    pub fn phase_temp(&self, in_think: bool, base: f32) -> f32 {
        if in_think { self.think_temp.unwrap_or(base) } else { self.answer_temp.unwrap_or(base) }
    }

    /// Applies repeat, presence, frequency, DRY, and `limit` penalties in place (zero logit-vector clone).
    pub fn apply_penalties_mut(&self, logits: &mut [f32]) {
        if !self.in_tool {
            let dry = self.dry_penalties();
            let n = usize::try_from(self.last_n).unwrap_or(usize::MAX);
            let rep = self.repeat != 1.0;
            let pf = self.presence != 0.0 || self.frequency != 0.0;
            if rep || pf {
                let mut last = self.hist[self.hist.len().saturating_sub(n)..].to_vec();
                last.sort_unstable();
                for c in last.chunk_by(|a, b| a == b) {
                    let Some(x) = logits.get_mut(c[0]) else { continue };
                    if rep { *x = if *x > 0.0 { *x / self.repeat } else { *x * self.repeat }; }
                    if pf { *x -= self.presence + self.frequency * c.len() as f32; }
                }
            }
            for (t, p) in dry {
                if let Some(x) = logits.get_mut(t) { *x -= p; }
            }
        }
        if let Some(c) = &self.limit { c.apply(logits, self.temp <= 0.0); }
    }

    /// In-place `pick` (zero logit-vector clone; identical math to `pick`).
    pub fn pick_mut(&mut self, logits: &mut [f32]) -> anyhow::Result<usize> {
        let i = if self.temp <= 0.0 {
            self.apply_penalties_mut(logits);
            let i = argmax(logits);
            anyhow::ensure!(logits[i].is_finite(), NON_FINITE);
            i
        } else if let Some(c) = self.limit.take() {
            self.apply_penalties_mut(logits);
            c.add_bias(logits);
            let mut i = self.draw(&self.cands(logits));
            if !matches!(i, Ok(t) if c.allows(t as u32)) {
                c.mask(logits);
                i = self.draw(&self.cands(logits));
            }
            self.limit = Some(c);
            i?
        } else {
            self.apply_penalties_mut(logits);
            let c = self.cands(logits);
            self.draw(&c)?
        };
        self.note(i);
        Ok(i)
    }

    /// True when GPU top-`k_gpu` logits are mathematically guaranteed to be bit-exact (modulo dynamic DRY count check).
    pub fn can_use_topk(&self, k_gpu: usize) -> bool {
        self.temp > 0.0
            && self.limit.is_none()
            && self.top_k > 0
            && self.top_k <= k_gpu
            && self.repeat == 1.0
            && self.presence == 0.0
            && self.frequency == 0.0
    }

    /// Exact `cands` computed from GPU-extracted top-`k_gpu` `(token_id, logit)` pairs.
    /// Returns `None` if DRY penalized more tokens *inside* `topk` than the `k_gpu - top_k` headroom or a logit is
    /// non-finite (caller falls back to full logits).
    fn cands_from_topk(&self, topk: &[(u32, f32)]) -> Option<Vec<(usize, f32)>> {
        if !self.can_use_topk(topk.len()) { return None; }
        if !topk.iter().all(|&(_, l)| l.is_finite()) { return None; }
        let dry = if self.in_tool { Vec::new() } else { self.dry_penalties() };
        if dry.iter().any(|&(_, p)| !p.is_finite() || p < 0.0) { return None; }
        let mut hits = 0usize;
        let mut adj: Vec<(usize, f32)> = topk.iter().map(|&(id, mut l)| {
            let iu = id as usize;
            for &(dt, dp) in &dry {
                if dt == iu { l -= dp; hits += 1; break; }
            }
            (iu, l)
        }).collect();
        // DRY penalties on tokens outside `topk` only lower logits already below `topk.last()`; only `hits` tokens
        // inside `topk` are lowered, leaving `topk.len() - hits` unlowered tokens that strictly beat every outside token.
        if self.top_k + hits > topk.len() { return None; }
        let m = adj.iter().fold(f32::NEG_INFINITY, |a, &(_, x)| a.max(x));
        let lo = m - 21.0 * self.temp;
        let mut c: Vec<(usize, f32)> = adj.drain(..).filter(|x| x.1 >= lo)
            .map(|(i, l)| (i, (l - m) / self.temp)).filter(|x| x.1 > -20.0).map(|(i, x)| (i, x.exp())).collect();
        c.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        if self.top_k > 0 { c.truncate(self.top_k); }
        let total: f32 = c.iter().map(|x| x.1).sum();
        let (mut acc, mut n) = (0.0, c.len());
        for (j, x) in c.iter().enumerate() {
            acc += x.1;
            if acc >= self.top_p * total { n = j + 1; break; }
        }
        c.truncate(n);
        if self.min_p > 0.0 {
            let w = self.min_p.powf(1.0 / self.temp);
            c.retain(|x| x.1 >= w);
        }
        Some(c)
    }

    /// Exact `pick` from GPU top-k pairs (`Ok(None)` = caller should fall back to full logits).
    pub fn pick_topk(&mut self, topk: &[(u32, f32)]) -> anyhow::Result<Option<usize>> {
        let Some(c) = self.cands_from_topk(topk) else { return Ok(None); };
        let i = self.draw(&c)?;
        self.note(i);
        Ok(Some(i))
    }

    /// Exact speculative `accept` from GPU top-k pairs (`Ok(None)` = caller should fall back to full logits;
    /// `Ok(Some(None))` = draft accepted; `Ok(Some(Some(x)))` = rejected, draw `x`).
    pub fn accept_topk(&mut self, topk: &[(u32, f32)], d: usize) -> anyhow::Result<Option<Option<usize>>> {
        let Some(c) = self.cands_from_topk(topk) else { return Ok(None); };
        anyhow::ensure!(!c.is_empty(), NON_FINITE);
        let q = c.iter().find(|x| x.0 == d).map_or(0.0, |x| x.1);
        if self.rand() * c.iter().map(|x| x.1).sum::<f32>() < q { self.note(d); return Ok(Some(None)); }
        let x = self.draw(&c.into_iter().filter(|x| x.0 != d).collect::<Vec<_>>())?;
        self.note(x);
        Ok(Some(Some(x)))
    }

    /// In-place speculative sampling `accept` (zero logit-vector clone; identical math to `accept`).
    pub fn accept_mut(&mut self, logits: &mut [f32], d: usize) -> anyhow::Result<Option<usize>> {
        self.apply_penalties_mut(logits);
        let c = self.cands(logits);
        anyhow::ensure!(!c.is_empty(), NON_FINITE);
        let q = c.iter().find(|x| x.0 == d).map_or(0.0, |x| x.1);
        if self.rand() * c.iter().map(|x| x.1).sum::<f32>() < q { self.note(d); return Ok(None); }
        let x = self.draw(&c.into_iter().filter(|x| x.0 != d).collect::<Vec<_>>())?;
        self.note(x);
        Ok(Some(x))
    }

    /// The logits with the repeat, presence, frequency and DRY penalties applied, or None when there is nothing to change.
    /// Without them a quantized model that samples greedily (or nearly) falls into loops it never leaves.
    fn penalized(&self, logits: &[f32]) -> Option<Vec<f32>> {
        if self.in_tool { return None; }
        let dry = self.dry_penalties();
        let n = usize::try_from(self.last_n).unwrap_or(usize::MAX);
        let rep = self.repeat != 1.0;
        let pf = self.presence != 0.0 || self.frequency != 0.0;
        let mut last = if rep || pf { self.hist[self.hist.len().saturating_sub(n)..].to_vec() } else { vec![] };
        if dry.is_empty() && last.is_empty() { return None; }
        let mut l = logits.to_vec();
        last.sort_unstable();
        for c in last.chunk_by(|a, b| a == b) {
            let Some(x) = l.get_mut(c[0]) else { continue };
            if rep { *x = if *x > 0.0 { *x / self.repeat } else { *x * self.repeat }; }
            if pf { *x -= self.presence + self.frequency * c.len() as f32; }
        }
        for (t, p) in dry {
            if let Some(x) = l.get_mut(t) { *x -= p; }
        }
        Some(l)
    }

    /// `penalized`, then the bias and grammar of `limit`.
    fn adjusted(&self, logits: &[f32]) -> Option<Vec<f32>> {
        let mut l = self.penalized(logits);
        if let Some(c) = &self.limit { c.apply(l.get_or_insert_with(|| logits.to_vec()), self.temp <= 0.0); }
        l
    }

    /// DRY penalties for the next token: for every earlier place where the reply's last tokens already appeared,
    /// the token that followed them there, with the longest such match (as llama.cpp's DRY sampler).
    pub fn dry_penalties(&self) -> Vec<(usize, f32)> {
        let h = &self.hist[self.hist.len().saturating_sub(DRY_WINDOW)..];
        let n = h.len();
        if self.dry_mult <= 0.0 || n < 2 { return vec![]; }
        let brk = |t: usize| self.dry_breakers.get(t).copied().unwrap_or(false);
        let last = h[n - 1];
        if brk(last) { return vec![]; }
        let min_len = self.dry_allowed.max(1);
        let mut best: std::collections::HashMap<usize, usize> = Default::default();
        for i in 0..n - 1 {
            if h[i] != last { continue; }
            let mut len = 1;
            while len < DRY_MAX_MATCH && len <= i && !brk(h[i - len]) && h[i - len] == h[n - 1 - len] { len += 1; }
            if len >= min_len {
                let e = best.entry(h[i + 1]).or_insert(0);
                *e = (*e).max(len);
            }
        }
        best.into_iter()
            .map(|(t, len)| (t, self.dry_mult * self.dry_base.powi((len - min_len) as i32))).collect()
    }

    /// Records a token the reply now has (done by `pick` and `accept` for the tokens they return).
    pub fn note(&mut self, t: usize) {
        if let Some(c) = &mut self.limit { c.accept(t as u32); }
        if let Some((open, close)) = self.tool_tags {
            if t == open { self.in_tool = true; return; }
            if t == close { self.in_tool = false; return; }
        }
        if self.in_tool { return; }
        self.hist.push(t);
    }

    pub fn pick(&mut self, logits: &[f32]) -> anyhow::Result<usize> {
        let i = if self.temp <= 0.0 {
            let pen = self.adjusted(logits);
            let logits = pen.as_deref().unwrap_or(logits);
            let i = argmax(logits);
            anyhow::ensure!(logits[i].is_finite(), NON_FINITE);
            i
        } else if let Some(c) = self.limit.take() {
            // As llama.cpp: draw without the grammar, and mask the whole vocabulary and draw again only when the
            // grammar refuses that token. The mask walks every token, so doing it each step costs ~100 ms (#162).
            let mut l = self.penalized(logits).unwrap_or_else(|| logits.to_vec());
            c.add_bias(&mut l);
            let mut i = self.draw(&self.cands(&l));
            if !matches!(i, Ok(t) if c.allows(t as u32)) {
                c.mask(&mut l);
                i = self.draw(&self.cands(&l));
            }
            self.limit = Some(c);
            i?
        } else {
            let pen = self.penalized(logits);
            let c = self.cands(pen.as_deref().unwrap_or(logits));
            self.draw(&c)?
        };
        self.note(i);
        Ok(i)
    }

    /// Speculative sampling with a fixed draft `d`: keeps `d` (None) with its probability under this sampler, else
    /// returns a token drawn from the others, renormalized. The result has the distribution of `pick`. `temp` > 0.
    pub fn accept(&mut self, logits: &[f32], d: usize) -> anyhow::Result<Option<usize>> {
        let pen = self.adjusted(logits);
        let c = self.cands(pen.as_deref().unwrap_or(logits));
        anyhow::ensure!(!c.is_empty(), NON_FINITE);
        let q = c.iter().find(|x| x.0 == d).map_or(0.0, |x| x.1);
        if self.rand() * c.iter().map(|x| x.1).sum::<f32>() < q { self.note(d); return Ok(None); }
        let x = self.draw(&c.into_iter().filter(|x| x.0 != d).collect::<Vec<_>>())?;
        self.note(x);
        Ok(Some(x))
    }

    /// Normalized candidate probabilities `(token_id, prob)` under this sampler (`temp > 0`), sorted descending.
    pub fn draft_dist(&mut self, logits: &[f32]) -> anyhow::Result<(u32, Vec<(usize, f32)>)> {
        let c = self.cands(logits);
        let total: f32 = c.iter().map(|x| x.1).sum();
        anyhow::ensure!(!c.is_empty() && total > 0.0, NON_FINITE);
        let probs: Vec<(usize, f32)> = c.into_iter().map(|(id, w)| (id, w / total)).collect();
        let tok = self.draw(&probs)? as u32;
        Ok((tok, probs))
    }

    /// Leviathan lossless speculative rejection sampling using draft distribution `q` and target `logits` (`temp > 0`).
    /// Keeps `d` (`None`) with probability `min(1, p(d)/q(d))`, otherwise samples from normalized `max(0, p - q)`.
    pub fn accept_dist(&mut self, logits: &[f32], d: usize, q: &[(usize, f32)]) -> anyhow::Result<Option<usize>> {
        let pen = self.adjusted(logits);
        let c = self.cands(pen.as_deref().unwrap_or(logits));
        let total: f32 = c.iter().map(|x| x.1).sum();
        anyhow::ensure!(!c.is_empty() && total > 0.0, NON_FINITE);
        let qd = q.iter().find(|x| x.0 == d).map_or(0.0, |x| x.1);
        if qd <= 0.0 { let x = self.draw(&c)?; self.note(x); return Ok(Some(x)); }
        let pd = c.iter().find(|x| x.0 == d).map_or(0.0, |x| x.1) / total;
        if self.rand() * qd < pd { self.note(d); return Ok(None); }
        let res: Vec<(usize, f32)> = c.iter().filter_map(|&(id, w)| {
            let p = w / total;
            let qv = q.iter().find(|x| x.0 == id).map_or(0.0, |x| x.1);
            let r = p - qv;
            (r > 0.0).then_some((id, r))
        }).collect();
        let x = if res.is_empty() { self.draw(&c)? } else { self.draw(&res)? };
        self.note(x);
        Ok(Some(x))
    }

    /// The tokens `pick` draws from, with their weights (exp of the scaled logit, not normalized), most likely first.
    fn cands(&self, logits: &[f32]) -> Vec<(usize, f32)> {
        // The max in 16 lanes, which vectorizes (a scan with `total_cmp` does not): 0.3 ms per token less on a
        // 248K vocabulary, with the logits that are below e^-21 of the best skipped before the divide.
        let ch = logits.chunks_exact(16);
        let tail = ch.remainder().iter().fold(f32::NEG_INFINITY, |a, &x| a.max(x));
        let m = ch.fold([f32::NEG_INFINITY; 16], |mut a, c| { for j in 0..16 { a[j] = a[j].max(c[j]) } a })
            .into_iter().fold(tail, f32::max);
        let lo = m - 21.0 * self.temp;
        // Tokens below e^-20 of the best one are dropped first so only a few are sorted, not the whole vocabulary.
        let mut c: Vec<(usize, f32)> = logits.iter().enumerate().filter(|x| *x.1 >= lo)
            .map(|(i, &l)| (i, (l - m) / self.temp)).filter(|x| x.1 > -20.0).map(|(i, x)| (i, x.exp())).collect();
        c.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        if self.top_k > 0 { c.truncate(self.top_k); }
        let total: f32 = c.iter().map(|x| x.1).sum();
        let (mut acc, mut n) = (0.0, c.len());
        for (j, x) in c.iter().enumerate() {
            acc += x.1;
            if acc >= self.top_p * total { n = j + 1; break; }
        }
        c.truncate(n);
        // llama.cpp cuts at logit >= max + ln(min_p), before the temperature; a weight here is that difference
        // divided by `temp`, exponentiated. The best token (weight 1) always stays.
        if self.min_p > 0.0 {
            let w = self.min_p.powf(1.0 / self.temp);
            c.retain(|x| x.1 >= w);
        }
        c
    }

    /// Effective target distribution for tree verification under this sampler's temperature and
    /// top-k/top-p/min-p truncation: normalized `(token, probability)` pairs. Greedy samplers
    /// (`temp == 0`) return the one-hot argmax distribution. Request-level penalties and
    /// constraints must be validated with [`tree_sampling_eligible`] before calling this.
    pub fn tree_target_distribution(&self, logits: &[f32]) -> anyhow::Result<Vec<(u32, f32)>> {
        anyhow::ensure!(!logits.is_empty(), NON_FINITE);
        if self.temp <= 0.0 {
            let i = logits.iter().position(|v| v.is_finite()).ok_or_else(|| anyhow::anyhow!(NON_FINITE))?;
            let mut best = (i, logits[i]);
            for (j, &v) in logits.iter().enumerate().skip(i + 1) {
                if v.is_finite() && (v > best.1 || (v == best.1 && j < best.0)) { best = (j, v); }
            }
            return Ok(vec![(best.0 as u32, 1.0)]);
        }
        anyhow::ensure!(self.temp.is_finite(), NON_FINITE);
        let c = self.cands(logits);
        anyhow::ensure!(!c.is_empty(), NON_FINITE);
        let total: f32 = c.iter().map(|x| x.1).sum();
        anyhow::ensure!(total.is_finite() && total > 0.0, NON_FINITE);
        Ok(c.into_iter().map(|(i, w)| (i as u32, w / total)).collect())
    }

    /// A token drawn from `c` in proportion to the weights.
    fn draw(&mut self, c: &[(usize, f32)]) -> anyhow::Result<usize> {
        // Empty only when no logit is finite (`cands` drops NaN and infinity).
        anyhow::ensure!(!c.is_empty(), NON_FINITE);
        let mut r = self.rand() * c.iter().map(|x| x.1).sum::<f32>();
        for &(i, p) in c {
            r -= p;
            if r < 0.0 { return Ok(i); }
        }
        Ok(c[c.len() - 1].0)
    }

    /// Uniform in [0, 1).
    fn rand(&mut self) -> f32 {
        self.next_u() as f32
    }

    /// Next position-keyed uniform in [0, 1): a pure function of (`rng`, `draws`), so the
    /// sampled sequence depends only on the seed and the logits — identical across step,
    /// chunked, batched, and multi-slot execution of the same request (Pass 62, §9).
    pub fn next_u(&mut self) -> f64 {
        uniform(self.rng, &mut self.draws)
    }
}

/// SplitMix64-finalized uniform keyed by (`seed`, `*draws`); advances the counter.
/// Free-function form so callers that also hold `&mut Sampler` (tree verification) can
/// key closures by copies of (seed, draws) without double-borrowing the sampler.
pub fn uniform(seed: u64, draws: &mut u64) -> f64 {
    let mut z = seed ^ draws.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    *draws = draws.wrapping_add(1);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 40) as f64) / ((1u64 << 24) as f64)
}

/// Outcome of one tree-verification step at a node: either a draft child matched the target
/// (continue verifying below that child), or a token was emitted from the target/residual
/// distribution (verification stops, and this token is the next committed token).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TreeAcceptStep {
    Accept { token: u32 },
    Emit { token: u32 },
}

/// Normalize a token distribution: merge duplicate tokens by summing their mass, drop non-finite or
/// non-positive entries, divide by the total, and return entries sorted by token id (deterministic).
pub fn dist_normalize(dist: &[(u32, f32)]) -> Vec<(u32, f32)> {
    use std::collections::BTreeMap;
    let mut merged: BTreeMap<u32, f64> = BTreeMap::new();
    for &(token, prob) in dist {
        if prob.is_finite() && prob > 0.0 {
            *merged.entry(token).or_insert(0.0) += prob as f64;
        }
    }
    let total: f64 = merged.values().sum();
    if !total.is_finite() || total <= 0.0 { return Vec::new(); }
    merged.into_iter().filter_map(|(token, w)| {
        let p = (w / total) as f32;
        (p > 0.0 && p.is_finite()).then_some((token, p))
    }).collect()
}

/// The most likely token of a distribution. Ties go to the lower token id; non-finite or
/// non-positive entries are ignored. Matches [`argmax`] over a dense vocabulary.
pub fn dist_argmax(dist: &[(u32, f32)]) -> Option<u32> {
    let mut best: Option<(u32, f32)> = None;
    for &(token, prob) in dist {
        if !prob.is_finite() || prob <= 0.0 { continue; }
        best = match best {
            None => Some((token, prob)),
            Some((bt, bp)) => match prob.total_cmp(&bp) {
                std::cmp::Ordering::Greater => Some((token, prob)),
                std::cmp::Ordering::Equal if token < bt => Some((token, prob)),
                _ => Some((bt, bp)),
            },
        };
    }
    best.map(|(t, _)| t)
}

/// Normalized Leviathan residual `max(p - q, 0)`, where `p` is the target distribution and `q` the
/// proposal distribution (missing tokens have q = 0). Empty when p == q (rejection impossible).
/// Entries are sorted by token id.
pub fn residual_dist(target: &[(u32, f32)], proposal: &[(u32, f32)]) -> Vec<(u32, f32)> {
    use std::collections::BTreeMap;
    let p = dist_normalize(target);
    let q = dist_normalize(proposal);
    let mut union: BTreeMap<u32, (f64, f64)> = BTreeMap::new();
    for (t, w) in p { union.entry(t).or_insert((0.0, 0.0)).0 = w as f64; }
    for (t, w) in q { union.entry(t).or_insert((0.0, 0.0)).1 = w as f64; }
    let mut raw: Vec<(u32, f64)> = Vec::new();
    let mut total = 0.0f64;
    for (t, (pv, qv)) in union {
        let r = pv - qv;
        if r > 0.0 { raw.push((t, r)); total += r; }
    }
    if total <= 0.0 || !total.is_finite() { return Vec::new(); }
    raw.into_iter().filter_map(|(t, r)| {
        let w = (r / total) as f32;
        (w > 0.0 && w.is_finite()).then_some((t, w))
    }).collect()
}

/// Draw a token from `dist` using `uniform` in [0, 1). The distribution is normalized and walked in
/// ascending token-id order, making the result deterministic for a given uniform and input.
pub fn sample_dist(dist: &[(u32, f32)], uniform: f64) -> Option<u32> {
    let norm = dist_normalize(dist);
    if norm.is_empty() { return None; }
    let u = if uniform.is_finite() { uniform.clamp(0.0, 1.0 - f64::EPSILON) } else { 0.0 };
    let mut r = u;
    for (i, &(token, p)) in norm.iter().enumerate() {
        if i + 1 == norm.len() { return Some(token); }
        r -= p as f64;
        if r < 0.0 { return Some(token); }
    }
    norm.last().map(|e| e.0)
}

/// Greedy tree step at one node: take the target argmax. If a draft child has that token,
/// accept it (verification continues below that child); otherwise emit the target token.
pub fn tree_greedy_step(target: &[(u32, f32)], children: &[(u32, f32)]) -> Option<TreeAcceptStep> {
    let token = dist_argmax(target)?;
    let matched = children.iter().any(|&(t, q)| t == token && q.is_finite() && q > 0.0);
    Some(if matched { TreeAcceptStep::Accept { token } } else { TreeAcceptStep::Emit { token } })
}

/// One sampled tree step preserving the target distribution.
///
/// `children` are `(token, proposal weight)` for the draft tree children of this node. Weights are
/// normalized over the available children to form a conditional proposal `q'` over the tree
/// branches (any positive finite weights work, so mixed drafters and truncated top-m proposals are
/// supported). A child is drawn from `q'`, then accepted with `min(1, p(child) / q'(child))`;
/// on rejection a token is drawn from the normalized residual `max(p - q', 0)` with `q' = 0`
/// outside the children. This preserves the exact target marginal at this prefix; conditional
/// continuation below an accepted child uses that child's own target distribution, so sibling
/// branches never contaminate each other's conditionals.
///
/// The three uniforms are consumed in this order: child choice, acceptance test, residual draw
/// (the residual draw is only consumed on rejection). If there are no usable children the step
/// emits a token sampled from the target.
pub fn tree_sampled_step<F: FnMut() -> f64>(
    target: &[(u32, f32)],
    children: &[(u32, f32)],
    rng: &mut F,
) -> Option<TreeAcceptStep> {
    use std::collections::BTreeMap;
    let p_norm = dist_normalize(target);
    if p_norm.is_empty() { return None; }
    let p_map: BTreeMap<u32, f32> = p_norm.iter().copied().collect();

    let mut q_raw: BTreeMap<u32, f64> = BTreeMap::new();
    for &(token, prob) in children {
        if prob.is_finite() && prob > 0.0 {
            *q_raw.entry(token).or_insert(0.0) += prob as f64;
        }
    }
    if q_raw.is_empty() {
        return sample_dist(&p_norm, rng()).map(|token| TreeAcceptStep::Emit { token });
    }
    let q_total: f64 = q_raw.values().sum();
    if !q_total.is_finite() || q_total <= 0.0 {
        return sample_dist(&p_norm, rng()).map(|token| TreeAcceptStep::Emit { token });
    }
    let q_norm: Vec<(u32, f32)> = q_raw.into_iter().filter_map(|(t, w)| {
        let p = (w / q_total) as f32;
        (p > 0.0 && p.is_finite()).then_some((t, p))
    }).collect();
    let chosen = sample_dist(&q_norm, rng())?;
    let q_child = q_norm.iter().find(|(t, _)| *t == chosen).map(|(_, p)| *p).unwrap_or(0.0);
    let p_child = p_map.get(&chosen).copied().unwrap_or(0.0);
    let accept = if q_child <= 0.0 { 0.0 } else { (p_child / q_child).min(1.0) };
    let u_accept = rng();
    if u_accept < accept as f64 {
        return Some(TreeAcceptStep::Accept { token: chosen });
    }
    let residual = residual_dist(&p_norm, &q_norm);
    let pick = if residual.is_empty() {
        sample_dist(&p_norm, rng())
    } else {
        sample_dist(&residual, rng())
    };
    pick.map(|token| TreeAcceptStep::Emit { token })
}

/// One node step of the target-sampling-match tree law.
///
/// At the current prefix we draw a token directly from the (normalized) target distribution and
/// compare it against the tokens of the available draft-tree children. If a child carries that
/// token we accept it and verification descends below that child; otherwise the sampled target
/// token is emitted as the bonus token and verification stops. A node without usable children
/// therefore samples a bonus token directly from its target distribution.
///
/// This differs from [`tree_sampled_step`]'s Leviathan child-q law: `tree_sampled_step` samples a
/// child from the normalized proposal `q'` over tree branches and accepts with `min(1, p/q')`,
/// drawing from the residual `max(p - q', 0)` on rejection. The target-sampling-match law never
/// uses draft weights to draw the token or a residual; it is a direct target sample matched
/// against child tokens. Both preserve the exact target marginal at every prefix (conditioned on
/// the accepted prefix), and siblings remain isolated because only the chosen child's target is
/// used below it.
///
/// `rng` is a uniform sample source in `[0, 1)`; exactly one uniform is consumed per call via
/// [`sample_dist`]. The target distribution should already be the effective, truncated target
/// distribution (top-k/top-p/min-p applied by the sampler); see [`tree_sampling_eligible`].
pub fn tree_sampled_target_step<F: FnMut() -> f64>(
    target: &[(u32, f32)],
    children: &[(u32, f32)],
    rng: &mut F,
) -> Option<TreeAcceptStep> {
    let p_norm = dist_normalize(target);
    if p_norm.is_empty() { return None; }
    let token = sample_dist(&p_norm, rng())?;
    let matched = children.iter().any(|&(t, q)| t == token && q.is_finite() && q > 0.0);
    Some(if matched { TreeAcceptStep::Accept { token } } else { TreeAcceptStep::Emit { token } })
}

/// Structured reason why tree verification cannot use the target-sampling-match law (or the
/// greedy one-hot special case) with a particular sampler/request configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TreeSamplingIneligibilityReason {
    InvalidTemperature,
    PresencePenalty,
    FrequencyPenalty,
    RepetitionPenalty,
    Dry,
    LogitBias,
    Grammar,
    MinNewTokens,
    TopPOutOfRange,
    MinPOutOfRange,
}

impl TreeSamplingIneligibilityReason {
    pub fn code(self) -> &'static str {
        match self {
            TreeSamplingIneligibilityReason::InvalidTemperature => "temperature",
            TreeSamplingIneligibilityReason::PresencePenalty => "presence_penalty",
            TreeSamplingIneligibilityReason::FrequencyPenalty => "frequency_penalty",
            TreeSamplingIneligibilityReason::RepetitionPenalty => "repetition_penalty",
            TreeSamplingIneligibilityReason::Dry => "dry",
            TreeSamplingIneligibilityReason::LogitBias => "logit_bias",
            TreeSamplingIneligibilityReason::Grammar => "grammar",
            TreeSamplingIneligibilityReason::MinNewTokens => "min_new_tokens",
            TreeSamplingIneligibilityReason::TopPOutOfRange => "top_p",
            TreeSamplingIneligibilityReason::MinPOutOfRange => "min_p",
        }
    }
}

/// Structured eligibility failure returned by [`tree_sampling_eligible`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TreeSamplingIneligibility {
    pub field: &'static str,
    pub reason: TreeSamplingIneligibilityReason,
    pub message: String,
}

impl TreeSamplingIneligibility {
    pub fn code(&self) -> &'static str { self.reason.code() }
}

impl std::fmt::Display for TreeSamplingIneligibility {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for TreeSamplingIneligibility {}

fn tree_ineligible(
    field: &'static str,
    reason: TreeSamplingIneligibilityReason,
    detail: impl AsRef<str>,
) -> TreeSamplingIneligibility {
    TreeSamplingIneligibility {
        field,
        reason,
        message: format!("tree verification does not support {field}: {}", detail.as_ref()),
    }
}

/// Sampler parameters/constraints relevant to tree-verification eligibility.
///
/// `logit_bias` and `grammar` summarize the request-level [`crate::grammar::Constraint`];
/// `min_new_tokens` is the request-level minimum-length control (not stored on [`Sampler`]).
#[derive(Clone, Debug, PartialEq)]
pub struct TreeSamplingParams {
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub presence: f32,
    pub frequency: f32,
    pub repeat: f32,
    pub dry_mult: f32,
    pub logit_bias: bool,
    pub grammar: bool,
    pub min_new_tokens: u32,
    pub vocab_size: Option<usize>,
}

impl TreeSamplingParams {
    /// Parameters for a greedy sampler (temperature 0, neutral penalties, no request limits).
    pub fn greedy() -> Self { Self::neutral(0.0) }

    /// Neutral penalties/constraints at the given temperature.
    pub fn neutral(temp: f32) -> Self {
        TreeSamplingParams {
            temp,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            presence: 0.0,
            frequency: 0.0,
            repeat: 1.0,
            dry_mult: 0.0,
            logit_bias: false,
            grammar: false,
            min_new_tokens: 0,
            vocab_size: None,
        }
    }

    /// Extract the tree-relevant controls from a live [`Sampler`]. The sampler's `limit` merges
    /// grammar and logit bias, so it is represented by `logit_bias`/`grammar` rejection.
    pub fn from_sampler(sampler: &Sampler) -> Self {
        let has_limit = sampler.limit.is_some();
        TreeSamplingParams {
            temp: sampler.temp,
            top_k: sampler.top_k,
            top_p: sampler.top_p,
            min_p: sampler.min_p,
            presence: sampler.presence,
            frequency: sampler.frequency,
            repeat: sampler.repeat,
            dry_mult: sampler.dry_mult,
            logit_bias: has_limit,
            grammar: has_limit,
            min_new_tokens: 0,
            vocab_size: None,
        }
    }
}

impl From<&Sampler> for TreeSamplingParams {
    fn from(sampler: &Sampler) -> Self { TreeSamplingParams::from_sampler(sampler) }
}

impl From<Sampler> for TreeSamplingParams {
    fn from(sampler: Sampler) -> Self { TreeSamplingParams::from_sampler(&sampler) }
}

impl From<&mut Sampler> for TreeSamplingParams {
    fn from(sampler: &mut Sampler) -> Self { TreeSamplingParams::from_sampler(sampler) }
}

impl From<&TreeSamplingParams> for TreeSamplingParams {
    fn from(params: &TreeSamplingParams) -> Self { params.clone() }
}

/// Validate tree-verification eligibility for sampler parameters/constraints.
///
/// Initially supported configurations:
/// - greedy (`temp == 0`) with neutral penalties/constraints;
/// - neutral `temp > 0` with valid top-k/top-p/min-p truncation parameters (`top_p in (0, 1]`,
///   `min_p in [0, 1]`, any `top_k` where 0 disables top-k). Truncation is a per-prefix function
///   of the target logits, so the effective target distribution remains exact for the
///   target-sampling-match law.
///
/// Rejected configurations return a structured [`TreeSamplingIneligibility`] naming the field:
/// non-neutral presence/frequency/repetition penalties, active DRY, grammar/logit-bias
/// constraints, positive `min_new_tokens`, invalid temperature, and out-of-range top-p/min-p.
pub fn tree_sampling_eligible<I: Into<TreeSamplingParams>>(
    input: I,
) -> Result<(), TreeSamplingIneligibility> {
    let p = input.into();
    if p.logit_bias {
        return Err(tree_ineligible(
            "logit_bias",
            TreeSamplingIneligibilityReason::LogitBias,
            "logit_bias constraints are not supported",
        ));
    }
    if p.grammar {
        return Err(tree_ineligible(
            "grammar",
            TreeSamplingIneligibilityReason::Grammar,
            "grammar constraints are not supported",
        ));
    }
    if p.min_new_tokens > 0 {
        return Err(tree_ineligible(
            "min_new_tokens",
            TreeSamplingIneligibilityReason::MinNewTokens,
            format!("positive minimum length {}", p.min_new_tokens),
        ));
    }
    if !p.presence.is_finite() || p.presence != 0.0 {
        return Err(tree_ineligible(
            "presence_penalty",
            TreeSamplingIneligibilityReason::PresencePenalty,
            format!("presence_penalty must be 0, got {}", p.presence),
        ));
    }
    if !p.frequency.is_finite() || p.frequency != 0.0 {
        return Err(tree_ineligible(
            "frequency_penalty",
            TreeSamplingIneligibilityReason::FrequencyPenalty,
            format!("frequency_penalty must be 0, got {}", p.frequency),
        ));
    }
    if !p.repeat.is_finite() || p.repeat != 1.0 {
        return Err(tree_ineligible(
            "repetition_penalty",
            TreeSamplingIneligibilityReason::RepetitionPenalty,
            format!("repetition_penalty must be 1, got {}", p.repeat),
        ));
    }
    if !p.dry_mult.is_finite() || p.dry_mult != 0.0 {
        return Err(tree_ineligible(
            "dry_multiplier",
            TreeSamplingIneligibilityReason::Dry,
            format!("DRY requires dry_multiplier 0, got {}", p.dry_mult),
        ));
    }
    if !p.temp.is_finite() || p.temp < 0.0 {
        return Err(tree_ineligible(
            "temperature",
            TreeSamplingIneligibilityReason::InvalidTemperature,
            format!("temperature must be a finite nonnegative number, got {}", p.temp),
        ));
    }
    if p.temp > 0.0 {
        if !p.top_p.is_finite() || p.top_p <= 0.0 || p.top_p > 1.0 {
            return Err(tree_ineligible(
                "top_p",
                TreeSamplingIneligibilityReason::TopPOutOfRange,
                format!("top_p must be in (0, 1], got {}", p.top_p),
            ));
        }
        if !p.min_p.is_finite() || p.min_p < 0.0 || p.min_p > 1.0 {
            return Err(tree_ineligible(
                "min_p",
                TreeSamplingIneligibilityReason::MinPOutOfRange,
                format!("min_p must be in [0, 1], got {}", p.min_p),
            ));
        }
    }
    Ok(())
}

/// Boolean convenience wrapper around [`tree_sampling_eligible`].
pub fn is_tree_sampling_eligible<I: Into<TreeSamplingParams>>(input: I) -> bool {
    tree_sampling_eligible(input).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn min_p_drops_the_unlikely_tokens() {
        let l = [4.0f32.ln(), 2.0f32.ln(), 1.0f32.ln(), 0.5f32.ln()]; // probabilities relative to the best: 1, 1/2, 1/4, 1/8
        let kept = |temp: f32, min_p: f32| Sampler { temp, min_p, ..Sampler::greedy() }.cands(&l).iter().map(|x| x.0).collect::<Vec<_>>();
        assert_eq!(kept(1.0, 0.0), [0, 1, 2, 3]);
        assert_eq!(kept(1.0, 0.3), [0, 1]);
        assert_eq!(kept(1.0, 0.2), [0, 1, 2]);
        // As llama.cpp: the cut is on the probabilities before the temperature.
        assert_eq!(kept(2.0, 0.3), [0, 1]);
        assert_eq!(kept(0.5, 0.2), [0, 1, 2]);
        assert_eq!(kept(1.0, 1.0), [0]);
        // After top_k.
        assert_eq!(Sampler { temp: 1.0, top_k: 1, min_p: 0.01, ..Sampler::greedy() }.cands(&l).len(), 1);
        let mut s = Sampler { temp: 1.0, min_p: 0.3, rng: 7, ..Sampler::greedy() };
        assert!((0..200).all(|_| s.pick(&l).unwrap() < 2));
    }

    #[test]
    fn plain_mul_add_contracts_in_rust_release() {
        // DIAGNOSTIC (Pass 62): does `acc + w * x` compile to FMA (bits == mul_add)?
        let mut seed = 0x1234_5678u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as f32 / 16777216.0) * 2.0 - 1.0
        };
        let (mut same, mut diff) = (0u32, 0u32);
        for _ in 0..10000 {
            let (w, x, acc) = (rnd(), rnd(), rnd());
            if (acc + w * x).to_bits() == w.mul_add(x, acc).to_bits() { same += 1 } else { diff += 1 }
        }
        assert!(diff > 0, "plain acc+w*x never differs from mul_add: rustc IS contracting (same={same})");
        assert!(same > 0);
    }

    #[test]
    fn sampled_sequence_is_seed_and_position_keyed_only() {
        // Pass 62 (EXACTNESS §9): temp>0 sequences depend only on (seed, logits), never on
        // scheduling/interleaving. Two slots interleaved draw-by-draw must match the
        // slot-alone sequences; a per-request reseed (rng set + draws reset) reproduces.
        let l = [4.0f32.ln(), 2.0f32.ln(), 1.0f32.ln(), 0.5f32.ln(), 0.25f32.ln()];
        let solo = |seed: u64| {
            let mut s = Sampler { temp: 0.9, rng: seed, ..Sampler::greedy() };
            (0..64).map(|_| s.pick(&l).unwrap()).collect::<Vec<_>>()
        };
        let (a, b) = (solo(42), solo(7));
        assert_ne!(a, b);
        let (mut sa, mut sb) = (
            Sampler { temp: 0.9, rng: 42, ..Sampler::greedy() },
            Sampler { temp: 0.9, rng: 7, ..Sampler::greedy() },
        );
        let mut ia = Vec::new();
        let mut ib = Vec::new();
        for _ in 0..64 {
            ib.push(sb.pick(&l).unwrap());
            ia.push(sa.pick(&l).unwrap());
        }
        assert_eq!(ia, a, "interleaving slot B between slot A draws must not move A's sequence");
        assert_eq!(ib, b);
        // Method and free-function keying agree (tree-verify closures use copies).
        let (mut s1, mut d) = (Sampler { rng: 42, ..Sampler::greedy() }, 0u64);
        for i in 0..16 {
            assert_eq!(s1.next_u(), uniform(42, &mut d), "draw {i}");
        }
        assert_eq!(s1.draws, 16);
        // Reseed resets the stream.
        s1.rng = 42;
        s1.draws = 0;
        assert_eq!(s1.next_u(), uniform(42, &mut 0u64));
    }

    #[test]
    fn phase_temperature_follows_the_think_state() {
        let mut s = Sampler::greedy();
        s.temp = 0.2;
        assert_eq!(s.phase_temp(true, 0.2), 0.2);
        assert_eq!(s.phase_temp(false, 0.2), 0.2);
        s.think_temp = Some(0.9);
        s.answer_temp = Some(0.6);
        assert_eq!(s.phase_temp(true, 0.2), 0.9);
        assert_eq!(s.phase_temp(false, 0.2), 0.6);
        s.think_temp = None;
        assert_eq!(s.phase_temp(true, 0.2), 0.2);
    }

    #[test]
    fn mrope_matches_neox_for_text_positions() {
        let (n_rot, base, sections) = (64, 1e7f32, [11, 11, 10, 0]);
        for pos in [0usize, 1, 7, 123] {
            let a: Vec<f32> = (0..n_rot).map(|i| (i as f32 * 0.13).sin()).collect();
            let (mut neox, mut mrope) = (a.clone(), a);
            rope_neox(&mut neox, n_rot, pos, base);
            rope_mrope(&mut mrope, n_rot, [pos as i32; 4], sections, base);
            for (x, y) in neox.iter().zip(&mrope) {
                assert!((x - y).abs() < 1e-5, "pos {pos}: {x} vs {y}");
            }
        }
    }

    #[test]
    fn topk_sampling_matches_full_vocab() {
        let n = 4096usize;
        let k_gpu = 32usize;
        let mut logits = vec![0f32; n];
        let mut s = 0x1234_5678_9abc_def0u64;
        for v in &mut logits {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            *v = ((s >> 40) as f32 / (1u64 << 24) as f32) * 16.0 - 8.0;
        }
        // Inject deliberate ties near the top.
        logits[50] = 11.5; logits[12] = 11.5; logits[900] = 11.5;
        let mut ranked: Vec<(u32, f32)> = logits.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let topk = &ranked[..k_gpu];

        // History with 3 DRY hits on top tokens (20 + 3 <= 32, well inside headroom).
        let hist = vec![100, 101, 102, 50, 200, 100, 101, 102, 12, 201, 100, 101, 102, 900, 202, 100, 101, 102];
        for (temp, top_k, top_p, min_p) in [(0.6, 20, 0.95, 0.0), (0.8, 20, 0.9, 0.05), (1.0, 28, 1.0, 0.01)] {
            let make = || Sampler {
                temp, top_k, top_p, min_p, rng: 42, dry_mult: 0.8, dry_base: 1.75, dry_allowed: 3,
                hist: hist.clone(), ..Sampler::greedy()
            };
            let mut s_full = make();
            let mut s_mut = make();
            let mut s_topk = make();
            let mut l_mut = logits.clone();
            assert_eq!(s_topk.pick_topk(topk).unwrap(), Some(s_full.pick(&logits).unwrap()));
            assert_eq!(s_mut.pick_mut(&mut l_mut).unwrap(), s_topk.hist.last().copied().unwrap());

            // Also verify speculative `accept_topk` == `accept` == `accept_mut` on both hit and miss drafts.
            for draft in [12usize, 50, 999] {
                let mut a_full = make();
                let mut a_mut = make();
                let mut a_topk = make();
                let mut lm = logits.clone();
                let want = a_full.accept(&logits, draft).unwrap();
                assert_eq!(a_topk.accept_topk(topk, draft).unwrap(), Some(want));
                assert_eq!(a_mut.accept_mut(&mut lm, draft).unwrap(), want);
            }
        }

        // DRY penalties on tokens outside `topk` must NOT trigger fallback even when total `dry.len() > k_gpu - top_k`.
        let topk_ids: std::collections::HashSet<usize> = topk.iter().map(|&(id, _)| id as usize).collect();
        let outside: Vec<usize> = (0..n).filter(|id| !topk_ids.contains(id)).take(18).collect();
        let mut hist_many = Vec::new();
        for &tok in &outside {
            hist_many.extend_from_slice(&[3000, 3001, 3002, tok, 3009]);
        }
        hist_many.extend_from_slice(&[3000, 3001, 3002, 50, 3009, 3000, 3001, 3002, 12, 3009, 3000, 3001, 3002]);
        let mut s_many_full = Sampler {
            temp: 0.6, top_k: 20, top_p: 0.95, rng: 42, dry_mult: 0.8, dry_base: 1.75, dry_allowed: 3,
            hist: hist_many.clone(), ..Sampler::greedy()
        };
        let mut s_many_topk = Sampler {
            temp: 0.6, top_k: 20, top_p: 0.95, rng: 42, dry_mult: 0.8, dry_base: 1.75, dry_allowed: 3,
            hist: hist_many, ..Sampler::greedy()
        };
        assert_eq!(s_many_topk.dry_penalties().len(), 20); // > 12 total, but only 2 inside top-32!
        assert_eq!(s_many_topk.pick_topk(topk).unwrap(), Some(s_many_full.pick(&logits).unwrap()));

        // Exceeding headroom (`top_k + hits_in_topk > k_gpu`) must return `Ok(None)` for clean CPU fallback.
        let mut s_tight = Sampler {
            temp: 0.6, top_k: 31, top_p: 0.95, rng: 42, dry_mult: 0.8, dry_base: 1.75, dry_allowed: 3,
            hist, ..Sampler::greedy()
        };
        assert_eq!(s_tight.pick_topk(topk).unwrap(), None);

        // Non-finite entry must also fall back to full logits (`Ok(None)`).
        let mut bad_topk = topk.to_vec();
        bad_topk[0].1 = f32::NAN;
        let mut s_clean = Sampler { temp: 0.6, top_k: 20, top_p: 0.95, rng: 42, ..Sampler::greedy() };
        assert_eq!(s_clean.pick_topk(&bad_topk).unwrap(), None);
    }

    #[test]
    fn tree_ops_residual_and_sampled_step_preserve_distribution() {
        // dist_normalize merges duplicates, drops invalid entries, sorts by token.
        let d = [(2u32, 0.25f32), (1, 0.5), (2, 0.25), (3, f32::NAN), (4, 0.0)];
        let n = dist_normalize(&d);
        assert_eq!(n.len(), 2);
        assert_eq!(n[0].0, 1);
        assert_eq!(n[1].0, 2);
        assert!((n[1].1 - 0.5).abs() < 1e-6);
        // Residual: p={1:.5,2:.5}, q={1:.25,2:.75} -> positive {1:.25} normalized {1:1}.
        let p = [(1u32, 0.5f32), (2, 0.5)];
        let q = [(1u32, 0.25f32), (2, 0.75)];
        let r = residual_dist(&p, &q);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].0, 1);
        assert!((r[0].1 - 1.0).abs() < 1e-6);
        // Greedy match vs mismatch.
        let children = [(1u32, 0.4f32), (2, 0.6)];
        assert_eq!(tree_greedy_step(&p, &children), Some(TreeAcceptStep::Accept { token: 1 }));
        let p2 = [(2u32, 0.4f32), (3, 0.6)];
        assert_eq!(tree_greedy_step(&p2, &children), Some(TreeAcceptStep::Emit { token: 3 }));
        // Sampled step with a single child normalizes q to 1: acceptance prob = p(child).
        // Use a scripted RNG: child choice u=0 (select child 1), accept u=0.3 -> 0.3 < p(1)=0.2FALSE
        // Actually p(child1)=0.2, so u=0.3 rejects and residual draw u=0.2 picks token 2.
        let p3 = [(1u32, 0.2f32), (2, 0.4f32), (3, 0.4)];
        let child = [(1u32, 0.1f32)];
        let mut draws = [0.0f64, 0.3, 0.2].into_iter();
        let step = tree_sampled_step(&p3, &child, &mut || draws.next().unwrap());
        assert_eq!(step, Some(TreeAcceptStep::Emit { token: 2 }));
        // u=0.1 < 0.2 accepts child 1.
        let mut draws = [0.0f64, 0.1].into_iter();
        let step = tree_sampled_step(&p3, &child, &mut || draws.next().unwrap());
        assert_eq!(step, Some(TreeAcceptStep::Accept { token: 1 }));
        // No children: samples target directly; u=0.9 picks token 3.
        let step = tree_sampled_step(&p3, &[], &mut || 0.9);
        assert_eq!(step, Some(TreeAcceptStep::Emit { token: 3 }));
        // Monte Carlo exactness for q={1:.25,2:.75}, p={1:.5,2:.5}.
        let mut count1 = 0usize;
        let trials = 20000usize;
        let mut rng = crate::spec_tree::TreeRng::new(42);
        for _ in 0..trials {
            let ch = [(1u32, 0.25f32), (2, 0.75f32)];
            let st = tree_sampled_step(&p, &ch, &mut || rng.uniform()).unwrap();
            if matches!(st, TreeAcceptStep::Accept { token: 1 } | TreeAcceptStep::Emit { token: 1 }) {
                count1 += 1;
            }
            // Emit{2} also counts as token 2 output.
        }
        let p1 = count1 as f64 / trials as f64;
        assert!((p1 - 0.5).abs() < 0.025, "p1={p1}");
    }

    #[test]
    fn tree_ops_sampled_target_step_matches_or_emits_bonus() {
        // Root match: one-hot target 1 with child 1 and 2 accepts child 1.
        let target_match = [(1u32, 1.0f32)];
        let children = [(1u32, 0.5f32), (2, 0.5)];
        let mut calls = 0usize;
        let mut rng = || { calls += 1; 0.9 };
        let step = tree_sampled_target_step(&target_match, &children, &mut rng);
        assert_eq!(step, Some(TreeAcceptStep::Accept { token: 1 }));
        assert_eq!(calls, 1);

        // Root mismatch: target 3 is not among the children -> emit 3 as bonus.
        let target_mismatch = [(3u32, 1.0f32)];
        let step = tree_sampled_target_step(&target_mismatch, &children, &mut || 0.0);
        assert_eq!(step, Some(TreeAcceptStep::Emit { token: 3 }));

        // Middle-node mismatch: target {1:.25, 2:.75}, only child 1; u=0.5 samples 2 -> emit.
        let target_mid = [(1u32, 1.0f32), (2, 3.0)];
        let child1 = [(1u32, 0.7f32)];
        let step = tree_sampled_target_step(&target_mid, &child1, &mut || 0.5);
        assert_eq!(step, Some(TreeAcceptStep::Emit { token: 2 }));
        // u=0.1 samples token 1 -> accept.
        let step = tree_sampled_target_step(&target_mid, &child1, &mut || 0.1);
        assert_eq!(step, Some(TreeAcceptStep::Accept { token: 1 }));

        // Leaf (no children): sample the target directly and emit as bonus.
        let target_leaf = [(1u32, 0.5f32), (2, 0.5)];
        let step = tree_sampled_target_step(&target_leaf, &[], &mut || 0.6);
        assert_eq!(step, Some(TreeAcceptStep::Emit { token: 2 }));
        // Zero-probability child entries do not count as matches.
        let zero_child = [(2u32, 0.0f32)];
        let step = tree_sampled_target_step(&target_leaf, &zero_child, &mut || 0.6);
        assert_eq!(step, Some(TreeAcceptStep::Emit { token: 2 }));
        // Empty/invalid target yields None.
        assert_eq!(tree_sampled_target_step(&[], &children, &mut || 0.0), None);

        // Exact single-node probabilities over a 20-cell midpoint uniform grid.
        let grid = 20usize;
        let count = |target: &[(u32, f32)], children: &[(u32, f32)], want: u32, accept: bool| {
            let mut n = 0usize;
            for k in 0..grid {
                let u = (k as f64 + 0.5) / grid as f64;
                let step = tree_sampled_target_step(target, children, &mut || u).unwrap();
                let matches = match (step, accept) {
                    (TreeAcceptStep::Accept { token }, true) => token == want,
                    (TreeAcceptStep::Emit { token }, false) => token == want,
                    _ => false,
                };
                if matches { n += 1; }
            }
            n as f64 / grid as f64
        };
        let root_target = [(1u32, 0.4f32), (2, 0.3), (3, 0.3)];
        let root_children = [(1u32, 0.6f32), (2, 0.4)];
        assert!((count(&root_target, &root_children, 1, true) - 0.4).abs() < 1e-12);
        assert!((count(&root_target, &root_children, 2, true) - 0.3).abs() < 1e-12);
        assert!((count(&root_target, &root_children, 3, false) - 0.3).abs() < 1e-12);
        // Sibling isolation: under accepted 1, only node 1's children are candidates.
        let node1_target = [(11u32, 0.5f32), (12, 0.25), (13, 0.25)];
        let node1_children = [(11u32, 0.5f32), (12, 0.5)];
        assert!((count(&node1_target, &node1_children, 11, true) - 0.5).abs() < 1e-12);
        assert!((count(&node1_target, &node1_children, 12, true) - 0.25).abs() < 1e-12);
        assert!((count(&node1_target, &node1_children, 13, false) - 0.25).abs() < 1e-12);
        // Under accepted 2, its own target/children are used independently.
        let node2_target = [(21u32, 0.6f32), (22, 0.4)];
        let node2_children = [(21u32, 0.8f32), (22, 0.2)];
        assert!((count(&node2_target, &node2_children, 21, true) - 0.6).abs() < 1e-12);
        assert!((count(&node2_target, &node2_children, 22, true) - 0.4).abs() < 1e-12);
    }

    #[test]
    fn tree_ops_sampling_eligibility_allows_neutral_and_rejects_unsupported_controls() {
        let greedy = Sampler::greedy();
        assert_eq!(tree_sampling_eligible(&greedy), Ok(()));
        assert!(is_tree_sampling_eligible(&greedy));
        let neutral = Sampler { temp: 0.8, top_k: 40, top_p: 0.9, min_p: 0.05, ..Sampler::greedy() };
        assert_eq!(tree_sampling_eligible(&neutral), Ok(()));
        assert!(is_tree_sampling_eligible(TreeSamplingParams::neutral(1.0)));
        assert!(is_tree_sampling_eligible(TreeSamplingParams::greedy()));
        let params = TreeSamplingParams { temp: 0.7, top_k: 64, top_p: 0.95, min_p: 0.1, ..TreeSamplingParams::neutral(0.7) };
        assert_eq!(tree_sampling_eligible(&params), Ok(()));

        // Temperature validation.
        for bad_temp in [-0.1f32, f32::NAN, f32::INFINITY] {
            let bad = Sampler { temp: bad_temp, ..Sampler::greedy() };
            let err = tree_sampling_eligible(&bad).unwrap_err();
            assert_eq!(err.reason, TreeSamplingIneligibilityReason::InvalidTemperature);
            assert_eq!(err.field, "temperature");
        }

        // Non-neutral penalties/DRY are rejected with structured fields.
        let cases = [
            (Sampler { presence: 0.1, ..Sampler::greedy() }, "presence_penalty", TreeSamplingIneligibilityReason::PresencePenalty),
            (Sampler { frequency: -0.1, ..Sampler::greedy() }, "frequency_penalty", TreeSamplingIneligibilityReason::FrequencyPenalty),
            (Sampler { repeat: 1.1, ..Sampler::greedy() }, "repetition_penalty", TreeSamplingIneligibilityReason::RepetitionPenalty),
            (Sampler { dry_mult: 0.5, ..Sampler::greedy() }, "dry_multiplier", TreeSamplingIneligibilityReason::Dry),
            (Sampler { temp: 0.7, top_p: 0.0, ..Sampler::greedy() }, "top_p", TreeSamplingIneligibilityReason::TopPOutOfRange),
            (Sampler { temp: 0.7, top_p: 1.5, ..Sampler::greedy() }, "top_p", TreeSamplingIneligibilityReason::TopPOutOfRange),
            (Sampler { temp: 0.7, min_p: -0.1, ..Sampler::greedy() }, "min_p", TreeSamplingIneligibilityReason::MinPOutOfRange),
            (Sampler { temp: 0.7, min_p: 1.2, ..Sampler::greedy() }, "min_p", TreeSamplingIneligibilityReason::MinPOutOfRange),
        ];
        for (sampler, field, reason) in cases {
            let err = tree_sampling_eligible(&sampler).unwrap_err();
            assert_eq!(err.field, field);
            assert_eq!(err.reason, reason);
            assert_eq!(err.code(), reason.code());
            assert!(!err.to_string().is_empty());
            assert!(!is_tree_sampling_eligible(&sampler));
        }

        // Request-level constraints in TreeSamplingParams.
        let mut p = TreeSamplingParams::neutral(0.7);
        p.logit_bias = true;
        let err = tree_sampling_eligible(&p).unwrap_err();
        assert_eq!(err.reason, TreeSamplingIneligibilityReason::LogitBias);
        assert_eq!(err.field, "logit_bias");
        let mut p = TreeSamplingParams::neutral(0.7);
        p.grammar = true;
        let err = tree_sampling_eligible(p).unwrap_err();
        assert_eq!(err.reason, TreeSamplingIneligibilityReason::Grammar);
        assert_eq!(err.field, "grammar");
        let mut p = TreeSamplingParams::neutral(0.7);
        p.min_new_tokens = 1;
        let err = tree_sampling_eligible(&p).unwrap_err();
        assert_eq!(err.reason, TreeSamplingIneligibilityReason::MinNewTokens);
        assert_eq!(err.field, "min_new_tokens");
        // Error is a std::error::Error with Display.
        let e: &dyn std::error::Error = &err;
        assert!(e.to_string().contains("min_new_tokens"));
    }
}

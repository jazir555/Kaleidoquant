//! Shared Engram / PLE (per-layer embedding) foundations for the CPU reference engines.
//!
//! The hash arithmetic here is factor-for-factor identical to vLLM's Engram implementation and to the existing
//! Qwen4Exp (`model.rs`) and DeepSeek/Hy4 (`deepseek`, `hy4`) reference paths:
//!
//! * suffix token ids are folded with `wrapping_mul` in order and combined with XOR,
//! * an n-gram order `n` starts at 2 and uses multipliers `0..n`,
//! * each hash head takes `hash % prime + offset` in its own disjoint bucket range.
//!
//! Mask semantics are deliberately policy-driven per checkpoint. DeepSeek fills and blocks on an unmapped token,
//! Hy4 skips the current position and fills only the missing history slot, and Qwen4Exp replaces start/EOS history
//! with its EOS id. Keeping those policies explicit avoids silently unifying checkpoint-specific behavior.

use super::EngramConfig;
use anyhow::{Context, ensure};
use std::collections::{BTreeMap, HashMap};

/// Token class used by the mask policies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngramTokenClass {
    Normal,
    Eos,
    Pad,
    Image,
    NonNgram,
}

/// One raw token offered to the mask helper. `compressed` is the checkpoint token-map value (or the raw token id
/// for a tokenizer-compressed checkpoint such as Qwen4Exp); `None` means the token has no compressed id.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngramTokenInput {
    pub compressed: Option<u64>,
    pub class: EngramTokenClass,
}

impl EngramTokenInput {
    pub const fn mapped(value: u64) -> Self { Self { compressed: Some(value), class: EngramTokenClass::Normal } }
    pub const fn unmapped() -> Self { Self { compressed: None, class: EngramTokenClass::Normal } }
    pub const fn mapped_class(value: u64, class: EngramTokenClass) -> Self { Self { compressed: Some(value), class } }
    pub const fn unmapped_class(class: EngramTokenClass) -> Self { Self { compressed: None, class } }
}

/// What a mask policy does with one suffix position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SuffixRule {
    /// Keep the input's compressed value (or the policy pad if it unexpectedly has none).
    Keep,
    /// Replace this position only with `value`.
    Fill(u64),
    /// Replace this position with `value` and replace all older positions with it too.
    FillAndBlock(u64),
    /// Emit no n-gram signal for the current position at all.
    SkipPosition,
}

/// Per-checkpoint suffix masking policy. The fields called `*_history` apply to lookbacks `s >= 1`; `None` history
/// entries mean "before the sequence start".
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngramMaskPolicy {
    pub pad: u64,
    pub start_history: SuffixRule,
    pub eos_current: SuffixRule,
    pub eos_history: SuffixRule,
    pub pad_current: SuffixRule,
    pub pad_history: SuffixRule,
    pub unmapped_current: SuffixRule,
    pub unmapped_history: SuffixRule,
    pub image_current: SuffixRule,
    pub image_history: SuffixRule,
    pub non_ngram_current: SuffixRule,
    pub non_ngram_history: SuffixRule,
}

impl EngramMaskPolicy {
    /// Qwen4Exp (`model.rs::ple_rows`): a start (`prev < 0`) or EOS in the history cuts the suffix and fills this and
    /// every older slot with the EOS id. The current token is hashed even when it is EOS. Image tokens currently hash
    /// like ordinary ids in the Qwen4Exp reference (`model.rs` ponytail); that default is preserved.
    pub fn qwen4exp(eos: u64) -> Self {
        Self {
            pad: eos,
            start_history: SuffixRule::FillAndBlock(eos),
            eos_current: SuffixRule::Keep,
            eos_history: SuffixRule::FillAndBlock(eos),
            pad_current: SuffixRule::Keep,
            pad_history: SuffixRule::FillAndBlock(eos),
            unmapped_current: SuffixRule::Keep,
            unmapped_history: SuffixRule::Keep,
            image_current: SuffixRule::Keep,
            image_history: SuffixRule::Keep,
            non_ngram_current: SuffixRule::Keep,
            non_ngram_history: SuffixRule::Keep,
        }
    }

    /// DeepSeek-V4.1 (`deepseek/forward.rs::engram_rows`): the pad id fills the current suffix and blocks every older
    /// slot whenever the current token or any lookback token has no mapped compressed id. EOS is an ordinary mapped
    /// token. Image spans and non-ngram tokens are dead ids, i.e. filled and blocked like unmapped tokens.
    pub fn deepseek(pad: u64) -> Self {
        Self {
            pad,
            start_history: SuffixRule::FillAndBlock(pad),
            eos_current: SuffixRule::Keep,
            eos_history: SuffixRule::Keep,
            pad_current: SuffixRule::FillAndBlock(pad),
            pad_history: SuffixRule::FillAndBlock(pad),
            unmapped_current: SuffixRule::FillAndBlock(pad),
            unmapped_history: SuffixRule::FillAndBlock(pad),
            image_current: SuffixRule::FillAndBlock(pad),
            image_history: SuffixRule::FillAndBlock(pad),
            non_ngram_current: SuffixRule::FillAndBlock(pad),
            non_ngram_history: SuffixRule::FillAndBlock(pad),
        }
    }

    /// Hy4 (`hy4/forward.rs::engram`): a current token without a compressed id gets no Engram signal at all; an
    /// unmapped lookback token is replaced by pad individually without blocking older tokens. EOS is an ordinary
    /// mapped token. Image/non-ngram current positions skip; history slots fill with pad independently.
    pub fn hy4(pad: u64) -> Self {
        Self {
            pad,
            start_history: SuffixRule::Fill(pad),
            eos_current: SuffixRule::Keep,
            eos_history: SuffixRule::Keep,
            pad_current: SuffixRule::SkipPosition,
            pad_history: SuffixRule::Fill(pad),
            unmapped_current: SuffixRule::SkipPosition,
            unmapped_history: SuffixRule::Fill(pad),
            image_current: SuffixRule::SkipPosition,
            image_history: SuffixRule::Fill(pad),
            non_ngram_current: SuffixRule::SkipPosition,
            non_ngram_history: SuffixRule::Fill(pad),
        }
    }
}

/// Result of masking a suffix: `values[0]` is the current token and `values[s]` its `s`-token lookback.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaskedSuffix {
    pub values: Vec<u64>,
    pub emitted: bool,
}

fn current_rule(policy: &EngramMaskPolicy, input: EngramTokenInput) -> SuffixRule {
    match input.class {
        EngramTokenClass::Normal if input.compressed.is_none() => policy.unmapped_current,
        EngramTokenClass::Normal => SuffixRule::Keep,
        EngramTokenClass::Eos => policy.eos_current,
        EngramTokenClass::Pad => policy.pad_current,
        EngramTokenClass::Image => policy.image_current,
        EngramTokenClass::NonNgram => policy.non_ngram_current,
    }
}

fn history_rule(policy: &EngramMaskPolicy, input: EngramTokenInput) -> SuffixRule {
    match input.class {
        EngramTokenClass::Normal if input.compressed.is_none() => policy.unmapped_history,
        EngramTokenClass::Normal => SuffixRule::Keep,
        EngramTokenClass::Eos => policy.eos_history,
        EngramTokenClass::Pad => policy.pad_history,
        EngramTokenClass::Image => policy.image_history,
        EngramTokenClass::NonNgram => policy.non_ngram_history,
    }
}

/// Mask a suffix of `ngram_size` tokens (current plus up to `ngram_size - 1` lookbacks) for one checkpoint policy.
pub fn mask_suffix(policy: &EngramMaskPolicy, current: EngramTokenInput, history: &[Option<EngramTokenInput>], ngram_size: usize) -> MaskedSuffix {
    if ngram_size == 0 {
        return MaskedSuffix { values: Vec::new(), emitted: false };
    }
    let mut values = vec![policy.pad; ngram_size];
    let mut blocked = false;
    let mut block_fill = policy.pad;

    match current_rule(policy, current) {
        SuffixRule::SkipPosition => return MaskedSuffix { values: Vec::new(), emitted: false },
        SuffixRule::Keep => values[0] = current.compressed.unwrap_or(policy.pad),
        SuffixRule::Fill(v) => values[0] = v,
        SuffixRule::FillAndBlock(v) => {
            values[0] = v;
            blocked = true;
            block_fill = v;
        }
    }

    for s in 1..ngram_size {
        if blocked {
            values[s] = block_fill;
            continue;
        }
        match history.get(s - 1).copied().flatten() {
            None => match policy.start_history {
                SuffixRule::Keep => values[s] = policy.pad,
                SuffixRule::Fill(v) => values[s] = v,
                SuffixRule::FillAndBlock(v) => {
                    values[s] = v;
                    blocked = true;
                    block_fill = v;
                }
                SuffixRule::SkipPosition => values[s] = policy.pad,
            },
            Some(input) => match history_rule(policy, input) {
                SuffixRule::Keep => values[s] = input.compressed.unwrap_or(policy.pad),
                SuffixRule::Fill(v) => values[s] = v,
                SuffixRule::FillAndBlock(v) => {
                    values[s] = v;
                    blocked = true;
                    block_fill = v;
                }
                SuffixRule::SkipPosition => {
                    values[s] = policy.pad;
                    blocked = true;
                    block_fill = policy.pad;
                }
            },
        }
    }
    MaskedSuffix { values, emitted: true }
}

/// The exact Engram multiplicative-XOR fold over a suffix prefix: `tokens[0]*mult[0] ^ tokens[1]*mult[1] ^ ...`.
#[inline]
pub fn xor_mul_hash(suffix: &[u64], multipliers: &[u64]) -> u64 {
    assert!(!suffix.is_empty() && suffix.len() <= multipliers.len(), "Engram hash prefix exceeds layer multipliers");
    let mut h = suffix[0].wrapping_mul(multipliers[0]);
    for j in 1..suffix.len() {
        h ^= suffix[j].wrapping_mul(multipliers[j]);
    }
    h
}

/// One hash head's row: `hash % prime + offset` (the metadata layout defines each head's prime bucket range).
#[inline]
pub fn head_row(hash: u64, prime: u64, offset: u64) -> u64 {
    debug_assert!(prime > 0, "Engram head prime must be positive");
    hash % prime + offset
}

/// Deterministic identity for a masked suffix, used only by the optional collision diagnostics.
pub fn suffix_key_digest(values: &[u64]) -> u64 {
    let mut h = 0xcbf29ce484222325u64 ^ (values.len() as u64).wrapping_mul(0x9e3779b97f4a7c15);
    for &v in values {
        h ^= v;
        h = h.wrapping_mul(0x100000001b3);
    }
    h ^ (h >> 32)
}

/// Compute the row ids for all `(ngram order, head)` columns from already-masked suffix values.
///
/// `values.len()` is the maximum n-gram size; orders are `2..=values.len()`. The rolling XOR fold is updated in
/// order, which is bit-identical to recomputing the fold from scratch for each order.
pub fn hashed_rows_from_values(values: &[u64], multipliers: &[u64], offsets: &[u64], primes: &[u64], heads_per_ngram: usize) -> anyhow::Result<Vec<u64>> {
    ensure!(values.len() >= 2, "Engram needs at least 2 suffix tokens, got {}", values.len());
    ensure!(multipliers.len() == values.len(), "Engram layer has {} multipliers for ngram size {}", multipliers.len(), values.len());
    ensure!(heads_per_ngram > 0, "Engram heads_per_ngram must be positive");
    let n_cols = (values.len() - 1).checked_mul(heads_per_ngram).context("Engram column count overflow")?;
    ensure!(offsets.len() == n_cols && primes.len() == n_cols, "Engram head arrays have {} / {} entries for {n_cols} columns", offsets.len(), primes.len());
    let mut rows = Vec::with_capacity(n_cols);
    let mut rolling = values[0].wrapping_mul(multipliers[0]);
    for order in 1..values.len() {
        rolling ^= values[order].wrapping_mul(multipliers[order]);
        for h in 0..heads_per_ngram {
            let col = (order - 1) * heads_per_ngram + h;
            ensure!(primes[col] > 0, "Engram head {col} has zero prime bucket count");
            rows.push(head_row(rolling, primes[col], offsets[col]));
        }
    }
    Ok(rows)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaskedEngramRows {
    pub masked: MaskedSuffix,
    pub rows: Vec<u64>,
}

/// Mask the suffix according to `policy` and hash all n-gram orders into head row ids.
pub fn mask_and_hash_rows(
    policy: &EngramMaskPolicy,
    current: EngramTokenInput,
    history: &[Option<EngramTokenInput>],
    ngram_size: usize,
    multipliers: &[u64],
    offsets: &[u64],
    primes: &[u64],
    heads_per_ngram: usize,
) -> anyhow::Result<MaskedEngramRows> {
    ensure!(multipliers.len() == ngram_size, "Engram ngram_size {ngram_size} does not match {} multipliers", multipliers.len());
    let masked = mask_suffix(policy, current, history, ngram_size);
    if !masked.emitted {
        return Ok(MaskedEngramRows { masked, rows: Vec::new() });
    }
    let rows = hashed_rows_from_values(&masked.values, multipliers, offsets, primes, heads_per_ngram)?;
    Ok(MaskedEngramRows { masked, rows })
}

/// Qwen4Exp-compatible convenience wrapper around the shared mask/hash helper. `prev` holds the previous tokens
/// newest first (-1 before the start); it is advanced in place exactly like `Model::ple_rows`.
pub fn qwen4exp_rows(
    prev: &mut [i64],
    token: u32,
    eos: u64,
    multipliers: &[u64],
    offsets: &[u64],
    primes: &[u64],
    heads_per_ngram: usize,
) -> anyhow::Result<Vec<u64>> {
    let ngram_size = multipliers.len();
    ensure!(ngram_size >= 2, "Qwen4Exp Engram needs at least a 2-gram");
    let raw = token as u64;
    let class = if raw == eos { EngramTokenClass::Eos } else { EngramTokenClass::Normal };
    let current = EngramTokenInput::mapped_class(raw, class);
    let mut history = Vec::with_capacity(ngram_size - 1);
    for s in 1..ngram_size {
        let t = prev.get(s - 1).copied().unwrap_or(-1);
        if t < 0 {
            history.push(None);
        } else {
            let v = t as u64;
            let class = if v == eos { EngramTokenClass::Eos } else { EngramTokenClass::Normal };
            history.push(Some(EngramTokenInput::mapped_class(v, class)));
        }
    }
    if !prev.is_empty() {
        for i in (1..prev.len()).rev() { prev[i] = prev[i - 1]; }
        prev[0] = token as i64;
    }
    let policy = EngramMaskPolicy::qwen4exp(eos);
    let masked = mask_suffix(&policy, current, &history, ngram_size);
    if !masked.emitted { return Ok(Vec::new()); }
    hashed_rows_from_values(&masked.values, multipliers, offsets, primes, heads_per_ngram)
}

/// Deterministic Miller-Rabin primality test for all u64 values.
pub fn is_prime_u64(n: u64) -> bool {
    if n < 2 { return false; }
    for p in [2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37] {
        if n % p == 0 { return n == p; }
    }
    let (mut d, mut r) = (n - 1, 0u32);
    while d & 1 == 0 { d >>= 1; r += 1; }
    let mul = |a: u64, b: u64| ((a as u128 * b as u128) % n as u128) as u64;
    let pow = |mut a: u64, mut e: u64| {
        let mut x = 1u64;
        while e > 0 {
            if e & 1 == 1 { x = mul(x, a); }
            a = mul(a, a);
            e >>= 1;
        }
        x
    };
    for a in [2u64, 325, 9375, 28178, 450775, 9780504, 1795265022] {
        if a % n == 0 { continue; }
        let mut x = pow(a % n, d);
        if x == 1 || x == n - 1 { continue; }
        let mut witness = true;
        for _ in 1..r {
            x = mul(x, x);
            if x == n - 1 { witness = false; break; }
        }
        if witness { return false; }
    }
    true
}

/// Validate the head bucket ranges: lengths, positive primes, checked offsets, disjoint ranges inside each Engram
/// layer, and (when given) that every `offset + prime` fits the table row count.
pub fn validate_head_layout(offsets: &[u64], primes: &[u64], n_layers: usize, n_cols: usize, table_rows: Option<u64>) -> anyhow::Result<()> {
    ensure!(n_cols > 0, "Engram has no hash columns");
    let want = n_layers.checked_mul(n_cols).context("Engram head array length overflow")?;
    ensure!(offsets.len() == want && primes.len() == want, "Engram head metadata has {} offsets and {} primes for {n_layers}x{n_cols} heads", offsets.len(), primes.len());
    for layer in 0..n_layers {
        let mut ranges = Vec::with_capacity(n_cols);
        for c in 0..n_cols {
            let i = layer * n_cols + c;
            let (offset, prime) = (offsets[i], primes[i]);
            ensure!(prime > 1, "Engram head {layer}:{c} bucket count {prime} must be prime > 1");
            ensure!(is_prime_u64(prime), "Engram head {layer}:{c} bucket count {prime} is not prime");
            let end = offset.checked_add(prime).with_context(|| format!("Engram head {layer}:{c} range overflow"))?;
            if let Some(rows) = table_rows {
                ensure!(end <= rows, "Engram head {layer}:{c} range {offset}..{end} exceeds table rows {rows}");
            }
            ranges.push((offset, end, c));
        }
        ranges.sort_unstable();
        for pair in ranges.windows(2) {
            let ((s0, e0, c0), (s1, _, c1)) = (pair[0], pair[1]);
            ensure!(e0 <= s1, "Engram head ranges overlap in layer slot {layer}: col {c0} {s0}..{e0} vs col {c1} {s1}..");
        }
    }
    Ok(())
}

impl EngramConfig {
    pub fn n_cols(&self) -> usize { self.ngram.saturating_sub(1).saturating_mul(self.heads_per_ngram) }
    pub fn pad_value(&self) -> Option<u64> {
        let v = *self.token_map.get(self.pad_id)?;
        (v >= 0).then_some(v as u64)
    }
    pub fn layer_multipliers(&self, e: usize) -> &[u64] {
        let n = self.ngram;
        &self.multipliers[e * n..(e + 1) * n]
    }
    pub fn layer_offsets(&self, e: usize) -> &[u64] {
        let n = self.n_cols();
        &self.offsets[e * n..(e + 1) * n]
    }
    pub fn layer_primes(&self, e: usize) -> &[u64] {
        let n = self.n_cols();
        &self.primes[e * n..(e + 1) * n]
    }

    /// Structural and hash-layout validation from GGUF metadata alone.
    pub fn validate_metadata(&self, n_layer: usize) -> anyhow::Result<()> {
        ensure!(!self.layers.is_empty(), "Engram has no layer ids");
        ensure!(self.layers.iter().all(|&l| l < n_layer), "Engram layer id out of range for {n_layer} layers: {:?}", self.layers);
        ensure!(self.layers.windows(2).all(|w| w[0] < w[1]), "Engram layer ids must be strictly ascending: {:?}", self.layers);
        ensure!(self.ngram >= 2, "Engram ngram_size {} must be at least 2", self.ngram);
        ensure!(self.heads_per_ngram > 0, "Engram heads_per_ngram must be positive");
        ensure!(self.head_dim > 0, "Engram head_dim must be positive");
        let n_cols = self.n_cols();
        let layers = self.layers.len();
        ensure!(self.multipliers.len() == layers * self.ngram,
            "Engram layer_multipliers has {} entries, expected {} layers x {} ngram", self.multipliers.len(), layers, self.ngram);
        ensure!(self.offsets.len() == layers * n_cols && self.primes.len() == self.offsets.len(),
            "Engram head metadata has {} offsets / {} primes, expected {} layers x {n_cols} columns",
            self.offsets.len(), self.primes.len(), layers);
        ensure!(!self.token_map.is_empty(), "Engram token_map is empty");
        ensure!(self.pad_id < self.token_map.len() && self.token_map[self.pad_id] >= 0,
            "Engram pad token {} is not a mapped compressed id", self.pad_id);
        validate_head_layout(&self.offsets, &self.primes, layers, n_cols, None)
    }

    /// Validate layout plus table shape: the table itself must have `head_dim` columns and enough rows for every
    /// head's `offset + prime`.
    pub fn validate_table(&self, table_rows: usize, table_cols: usize) -> anyhow::Result<()> {
        ensure!(table_cols == self.head_dim, "Engram table has {table_cols} columns, expected head_dim {}", self.head_dim);
        validate_head_layout(&self.offsets, &self.primes, self.layers.len(), self.n_cols(), Some(table_rows as u64))
    }

    pub fn max_row_end(&self) -> Option<u64> {
        self.offsets.iter().zip(&self.primes).filter_map(|(&o, &p)| o.checked_add(p)).max()
    }

    /// The per-checkpoint mask policies use the checkpoint's stored pad compressed id.
    pub fn mask_policy_deepseek(&self) -> Option<EngramMaskPolicy> { Some(EngramMaskPolicy::deepseek(self.pad_value()?)) }
    pub fn mask_policy_hy4(&self) -> Option<EngramMaskPolicy> { Some(EngramMaskPolicy::hy4(self.pad_value()?)) }
}

// ---------------------------------------------------------------------------------------------------------------
// Route-stratified diagnostics (Engram-Nine observation structures; observation-only and off by default).

/// Two-tier route mask for one retrieved position/layer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RouteMask(u8);

impl RouteMask {
    pub const NONE: Self = Self(0);
    pub const HOT: Self = Self(1);
    pub const COLD: Self = Self(2);
    pub const MIXED: Self = Self(3);

    pub const fn from_flags(hot: bool, cold: bool) -> Self { Self((hot as u8) | ((cold as u8) << 1)) }
    pub const fn bits(self) -> u8 { self.0 }
    pub const fn is_empty(self) -> bool { self.0 == 0 }
    pub const fn is_hot(self) -> bool { self.0 & 1 != 0 }
    pub const fn is_cold(self) -> bool { self.0 & 2 != 0 }
    pub const fn union(self, other: Self) -> Self { Self(self.0 | other.0) }
    pub const fn stratum(self) -> RouteStratum {
        match self.0 {
            1 => RouteStratum::Hot,
            2 => RouteStratum::Cold,
            3 => RouteStratum::Mixed,
            _ => RouteStratum::Unrouted,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteStratum {
    Hot,
    Cold,
    Mixed,
    Unrouted,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RunningStats {
    pub sum: f64,
    pub count: u64,
}

impl RunningStats {
    pub fn add(&mut self, value: f64) { self.sum += value; self.count += 1; }
    pub fn mean(&self) -> Option<f64> { (self.count > 0).then(|| self.sum / self.count as f64) }
    pub fn merge(&mut self, other: &Self) { self.sum += other.sum; self.count += other.count; }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct RouteStratifiedLoss {
    pub hot: RunningStats,
    pub cold: RunningStats,
    pub mixed: RunningStats,
    pub none: RunningStats,
}

impl RouteStratifiedLoss {
    pub fn record(&mut self, mask: RouteMask, nll: f32) {
        let stats = match mask.stratum() {
            RouteStratum::Hot => &mut self.hot,
            RouteStratum::Cold => &mut self.cold,
            RouteStratum::Mixed => &mut self.mixed,
            RouteStratum::Unrouted => &mut self.none,
        };
        stats.add(nll as f64);
    }
    pub fn stats(&self, stratum: RouteStratum) -> &RunningStats {
        match stratum {
            RouteStratum::Hot => &self.hot,
            RouteStratum::Cold => &self.cold,
            RouteStratum::Mixed => &self.mixed,
            RouteStratum::Unrouted => &self.none,
        }
    }
    pub fn hot_mean(&self) -> Option<f64> { self.hot.mean() }
    pub fn cold_mean(&self) -> Option<f64> { self.cold.mean() }
    /// Paper `hot_cold_delta = val_loss_cold - val_loss_hot` (positive means hot is better).
    pub fn hot_cold_delta(&self) -> Option<f64> { Some(self.cold.mean()? - self.hot.mean()?) }
    pub fn merge(&mut self, other: &Self) {
        self.hot.merge(&other.hot);
        self.cold.merge(&other.cold);
        self.mixed.merge(&other.mixed);
        self.none.merge(&other.none);
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct AlphaRouteStats {
    pub hot: RunningStats,
    pub cold: RunningStats,
    pub mixed: RunningStats,
    pub none: RunningStats,
}

impl AlphaRouteStats {
    pub fn record(&mut self, mask: RouteMask, alpha: f32) {
        let stats = match mask.stratum() {
            RouteStratum::Hot => &mut self.hot,
            RouteStratum::Cold => &mut self.cold,
            RouteStratum::Mixed => &mut self.mixed,
            RouteStratum::Unrouted => &mut self.none,
        };
        stats.add(alpha as f64);
    }
    pub fn hot_mean(&self) -> Option<f64> { self.hot.mean() }
    pub fn cold_mean(&self) -> Option<f64> { self.cold.mean() }
    /// Paper gate-preference diagnostic `alpha_hot - alpha_cold`.
    pub fn hot_minus_cold(&self) -> Option<f64> { Some(self.hot.mean()? - self.cold.mean()?) }
    pub fn merge(&mut self, other: &Self) {
        self.hot.merge(&other.hot);
        self.cold.merge(&other.cold);
        self.mixed.merge(&other.mixed);
        self.none.merge(&other.none);
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct AlphaBucket {
    pub lower: f32,
    pub upper: f32,
    pub count: u64,
    pub loss_sum: f64,
    pub loss_count: u64,
    pub hot_count: u64,
    pub cold_count: u64,
}

impl AlphaBucket {
    pub fn mean_loss(&self) -> Option<f64> { (self.loss_count > 0).then(|| self.loss_sum / self.loss_count as f64) }
    pub fn hot_fraction(&self) -> Option<f64> { (self.count > 0).then(|| self.hot_count as f64 / self.count as f64) }
}

/// Equal-width alpha buckets over `[0, 1]` (default five, matching the paper's 0.2-wide bucket table).
#[derive(Clone, Debug, PartialEq)]
pub struct AlphaHistogram {
    buckets: Vec<AlphaBucket>,
}

impl AlphaHistogram {
    pub fn new(bucket_count: usize) -> Self {
        let n = bucket_count.max(1);
        let width = 1.0f32 / n as f32;
        let buckets = (0..n).map(|i| AlphaBucket {
            lower: i as f32 * width,
            upper: (i + 1) as f32 * width,
            count: 0,
            loss_sum: 0.0,
            loss_count: 0,
            hot_count: 0,
            cold_count: 0,
        }).collect();
        Self { buckets }
    }
    pub fn bucket_count(&self) -> usize { self.buckets.len() }
    pub fn buckets(&self) -> &[AlphaBucket] { &self.buckets }
    pub fn bucket_index(&self, alpha: f32) -> usize {
        if alpha.is_nan() { return 0; }
        let x = alpha.clamp(0.0, 1.0);
        ((x * self.buckets.len() as f32) as usize).min(self.buckets.len() - 1)
    }
    pub fn record(&mut self, alpha: f32, mask: RouteMask, nll: Option<f32>) {
        let idx = self.bucket_index(alpha);
        let b = &mut self.buckets[idx];
        b.count += 1;
        if mask.is_hot() { b.hot_count += 1; }
        if mask.is_cold() { b.cold_count += 1; }
        if let Some(v) = nll {
            b.loss_sum += v as f64;
            b.loss_count += 1;
        }
    }
    pub fn merge(&mut self, other: &Self) {
        if self.buckets.len() != other.buckets.len() {
            *self = other.clone();
            return;
        }
        for (a, b) in self.buckets.iter_mut().zip(&other.buckets) {
            a.count += b.count;
            a.loss_sum += b.loss_sum;
            a.loss_count += b.loss_count;
            a.hot_count += b.hot_count;
            a.cold_count += b.cold_count;
        }
    }
}

impl Default for AlphaHistogram {
    fn default() -> Self { Self::new(5) }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RouteMaskCounts {
    pub hot: u64,
    pub cold: u64,
    pub mixed: u64,
    pub none: u64,
}

impl RouteMaskCounts {
    pub fn record(&mut self, mask: RouteMask) {
        match mask.stratum() {
            RouteStratum::Hot => self.hot += 1,
            RouteStratum::Cold => self.cold += 1,
            RouteStratum::Mixed => self.mixed += 1,
            RouteStratum::Unrouted => self.none += 1,
        }
    }
    pub fn total(&self) -> u64 { self.hot + self.cold + self.mixed + self.none }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LookupCounters {
    pub hash_lookups: u64,
    pub hash_collisions: u64,
    pub mphf_queries: u64,
    pub mphf_hits: u64,
    pub fingerprint_rejects: u64,
    pub cold_fallbacks: u64,
    pub invalid_artifacts: u64,
}

impl LookupCounters {
    pub fn merge(&mut self, other: &Self) {
        self.hash_lookups += other.hash_lookups;
        self.hash_collisions += other.hash_collisions;
        self.mphf_queries += other.mphf_queries;
        self.mphf_hits += other.mphf_hits;
        self.fingerprint_rejects += other.fingerprint_rejects;
        self.cold_fallbacks += other.cold_fallbacks;
        self.invalid_artifacts += other.invalid_artifacts;
    }
}

/// Tracks which n-gram key was observed at a `(scope, column, row)` slot to count real hash collisions while
/// diagnosing the default multi-head table. Bounded so observation cannot grow without limit.
#[derive(Clone, Debug, PartialEq)]
pub struct EngramCollisionTracker {
    seen: HashMap<(u64, usize, u64), u64>,
    max_entries: usize,
}

impl Default for EngramCollisionTracker {
    fn default() -> Self { Self { seen: HashMap::new(), max_entries: 1 << 20 } }
}

impl EngramCollisionTracker {
    pub fn new(max_entries: usize) -> Self { Self { seen: HashMap::new(), max_entries } }
    pub fn len(&self) -> usize { self.seen.len() }
    pub fn is_empty(&self) -> bool { self.seen.is_empty() }
    /// Returns true when a different key already occupies this row in this column/scope.
    pub fn record(&mut self, scope: u64, column: usize, row: u64, key: u64) -> bool {
        match self.seen.get(&(scope, column, row)) {
            Some(&prev) => prev != key,
            None => {
                if self.seen.len() < self.max_entries {
                    self.seen.insert((scope, column, row), key);
                }
                false
            }
        }
    }
}

/// Route metadata emitted by an engine lookup when diagnostics are enabled.
#[derive(Clone, Debug, PartialEq)]
pub struct EngramRouteMeta {
    pub layer_id: usize,
    pub layer_slot: usize,
    pub position: usize,
    pub mask: RouteMask,
    pub alpha: Option<f32>,
    pub row_count: usize,
    pub emitted: bool,
}

impl EngramRouteMeta {
    pub fn cold(layer_id: usize, layer_slot: usize, position: usize, row_count: usize) -> Self {
        Self { layer_id, layer_slot, position, mask: RouteMask::COLD, alpha: None, row_count, emitted: true }
    }
    pub fn skipped(layer_id: usize, layer_slot: usize, position: usize) -> Self {
        Self { layer_id, layer_slot, position, mask: RouteMask::NONE, alpha: None, row_count: 0, emitted: false }
    }
    pub fn with_alpha(mut self, alpha: f32) -> Self { self.alpha = Some(alpha); self }
    pub fn with_mask(mut self, mask: RouteMask) -> Self { self.mask = mask; self }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct LayerEngramDiagnostics {
    pub nll: RouteStratifiedLoss,
    pub alpha: AlphaRouteStats,
    pub alpha_hist: AlphaHistogram,
    pub lookups: LookupCounters,
    pub route_masks: RouteMaskCounts,
}

/// Route-stratified diagnostic accumulators. Observation-only and disabled by default; creating one never changes
/// model outputs.
#[derive(Clone, Debug, PartialEq)]
pub struct EngramDiagnostics {
    pub nll: RouteStratifiedLoss,
    pub alpha: AlphaRouteStats,
    pub alpha_hist: AlphaHistogram,
    pub lookups: LookupCounters,
    pub route_masks: RouteMaskCounts,
    pub layers: BTreeMap<usize, LayerEngramDiagnostics>,
    pub last_route: Option<EngramRouteMeta>,
    collision_tracker: EngramCollisionTracker,
}

impl Default for EngramDiagnostics {
    fn default() -> Self {
        Self {
            nll: RouteStratifiedLoss::default(),
            alpha: AlphaRouteStats::default(),
            alpha_hist: AlphaHistogram::default(),
            lookups: LookupCounters::default(),
            route_masks: RouteMaskCounts::default(),
            layers: BTreeMap::new(),
            last_route: None,
            collision_tracker: EngramCollisionTracker::default(),
        }
    }
}

/// Pure env gate for the opt-in `STRATA_ENGRAM_DIAG` observation switch.
pub fn diagnostics_enabled_from_value(value: Option<&str>) -> bool {
    matches!(value, Some(v) if matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
}

/// Diagnostics are off unless `STRATA_ENGRAM_DIAG=1` is set.
pub fn engram_diagnostics_from_env() -> Option<EngramDiagnostics> {
    let value = std::env::var("STRATA_ENGRAM_DIAG").ok();
    diagnostics_enabled_from_value(value.as_deref()).then(EngramDiagnostics::new)
}

impl EngramDiagnostics {
    pub fn new() -> Self { Self::default() }
    pub fn layer(&self, layer_id: usize) -> Option<&LayerEngramDiagnostics> { self.layers.get(&layer_id) }
    pub fn layer_mut(&mut self, layer_id: usize) -> &mut LayerEngramDiagnostics {
        self.layers.entry(layer_id).or_default()
    }

    pub fn record_route(&mut self, meta: EngramRouteMeta) {
        self.route_masks.record(meta.mask);
        self.layer_mut(meta.layer_id).route_masks.record(meta.mask);
        if let Some(alpha) = meta.alpha {
            self.record_alpha(Some(meta.layer_id), meta.mask, alpha, None);
        }
        self.last_route = Some(meta);
    }

    pub fn record_nll(&mut self, layer_id: Option<usize>, mask: RouteMask, nll: f32) {
        self.nll.record(mask, nll);
        if let Some(id) = layer_id { self.layer_mut(id).nll.record(mask, nll); }
    }

    pub fn record_alpha(&mut self, layer_id: Option<usize>, mask: RouteMask, alpha: f32, nll: Option<f32>) {
        self.alpha.record(mask, alpha);
        self.alpha_hist.record(alpha, mask, nll);
        if let Some(id) = layer_id {
            let l = self.layer_mut(id);
            l.alpha.record(mask, alpha);
            l.alpha_hist.record(alpha, mask, nll);
        }
    }

    /// Observe one multi-head hash lookup (all row ids of a position/layer). Counts lookups and real hash collisions
    /// (distinct keys landing on the same row of the same column).
    pub fn record_hash_rows(&mut self, layer_id: usize, key: u64, rows: &[u64]) {
        let n = rows.len() as u64;
        self.lookups.hash_lookups += n;
        self.layer_mut(layer_id).lookups.hash_lookups += n;
        let mut collisions = 0u64;
        for (col, &row) in rows.iter().enumerate() {
            if self.collision_tracker.record(layer_id as u64, col, row, key) { collisions += 1; }
        }
        if collisions > 0 {
            self.lookups.hash_collisions += collisions;
            self.layer_mut(layer_id).lookups.hash_collisions += collisions;
        }
    }

    pub fn record_mphf_query(&mut self, layer_id: Option<usize>) {
        self.lookups.mphf_queries += 1;
        if let Some(id) = layer_id { self.layer_mut(id).lookups.mphf_queries += 1; }
    }
    pub fn record_mphf_hit(&mut self, layer_id: Option<usize>) {
        self.lookups.mphf_hits += 1;
        if let Some(id) = layer_id { self.layer_mut(id).lookups.mphf_hits += 1; }
    }
    pub fn record_fingerprint_reject(&mut self, layer_id: Option<usize>) {
        self.lookups.fingerprint_rejects += 1;
        if let Some(id) = layer_id { self.layer_mut(id).lookups.fingerprint_rejects += 1; }
    }
    pub fn record_cold_fallback(&mut self, layer_id: Option<usize>) {
        self.lookups.cold_fallbacks += 1;
        if let Some(id) = layer_id { self.layer_mut(id).lookups.cold_fallbacks += 1; }
    }
    pub fn record_invalid_artifact(&mut self, layer_id: Option<usize>) {
        self.lookups.invalid_artifacts += 1;
        if let Some(id) = layer_id { self.layer_mut(id).lookups.invalid_artifacts += 1; }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn deepseek_fixture_config(token_map: Vec<i32>) -> EngramConfig {
        EngramConfig {
            layers: vec![0],
            ngram: 3,
            heads_per_ngram: 2,
            head_dim: 8,
            multipliers: vec![3, 5, 7],
            offsets: vec![0, 7, 18, 31],
            primes: vec![7, 11, 13, 17],
            pad_id: 0,
            token_map,
        }
    }

    fn input_map(token_map: &[i32], token: u32) -> EngramTokenInput {
        match token_map.get(token as usize).copied().and_then(|c| (c >= 0).then_some(c as u64)) {
            Some(v) => EngramTokenInput::mapped_class(v, EngramTokenClass::Normal),
            None => EngramTokenInput::unmapped(),
        }
    }

    fn deepseek_fetch(en: &EngramConfig, seq: &[u32], pos: usize) -> MaskedEngramRows {
        let policy = EngramMaskPolicy::deepseek(en.pad_value().unwrap());
        let current = input_map(&en.token_map, seq[pos]);
        let mut history = Vec::new();
        for s in 1..en.ngram {
            history.push(if pos < s { None } else { Some(input_map(&en.token_map, seq[pos - s])) });
        }
        mask_and_hash_rows(&policy, current, &history, en.ngram, en.layer_multipliers(0), en.layer_offsets(0), en.layer_primes(0), en.heads_per_ngram).unwrap()
    }

    fn hy4_fetch(en: &EngramConfig, seq: &[u32], pos: usize) -> MaskedEngramRows {
        let policy = EngramMaskPolicy::hy4(en.pad_value().unwrap());
        let current = input_map(&en.token_map, seq[pos]);
        let mut history = Vec::new();
        for s in 1..en.ngram {
            history.push(if pos < s { None } else { Some(input_map(&en.token_map, seq[pos - s])) });
        }
        mask_and_hash_rows(&policy, current, &history, en.ngram, en.layer_multipliers(0), en.layer_offsets(0), en.layer_primes(0), en.heads_per_ngram).unwrap()
    }

    /// Mirrors the Qwen4Exp synthetic PLE fixture in `model.rs` (multipliers [3,5,7], offsets [0,8],
    /// vocab [8,8], one head per n-gram, EOS 0). Expected rows were computed independently from the exact
    /// documented arithmetic.
    #[test]
    fn qwen4exp_rows_are_bit_exact() {
        let mut prev = [-1i64, -1];
        let mult = [3u64, 5, 7];
        let offsets = [0u64, 8];
        let primes = [8u64, 8];
        let mut flat = Vec::new();
        for token in [11u32, 22, 33, 44] {
            let mut p = prev;
            let rows = qwen4exp_rows(&mut p, token, 0, &mult, &offsets, &primes, 1).unwrap();
            assert_eq!(p, [(token as i64), prev[0]]);
            prev = p;
            flat.extend(rows);
        }
        assert_eq!(flat, vec![1, 9, 5, 13, 5, 8, 1, 11]);
        // The full masked suffix sequence for the same fixture, driven without mutation.
        let expected_suffixes = vec![
            (11u32, [-1i64, -1], vec![11u64, 0, 0]),
            (22, [11, -1], vec![22, 11, 0]),
            (33, [22, 11], vec![33, 22, 11]),
            (44, [33, 22], vec![44, 33, 22]),
        ];
        for (token, [newest, oldest], want) in expected_suffixes {
            let history = [
                (newest >= 0).then(|| EngramTokenInput::mapped(newest as u64)),
                (oldest >= 0).then(|| EngramTokenInput::mapped(oldest as u64)),
            ];
            let got = mask_suffix(&EngramMaskPolicy::qwen4exp(0), EngramTokenInput::mapped(token as u64), &history, 3);
            assert_eq!(got.values, want);
        }
    }

    /// Mirrors the DeepSeek synthetic fixture metadata: token_map[t] = t % 40, pad id 0, 3-gram with 2 heads.
    #[test]
    fn deepseek_fixture_rows_are_bit_exact() {
        let en = deepseek_fixture_config((0..64).map(|t| t % 40).collect());
        let seq = [3u32, 17, 42, 5, 7, 19];
        let masked_want: Vec<Vec<u64>> = vec![
            vec![3, 0, 0], vec![17, 3, 0], vec![2, 17, 3],
            vec![5, 2, 17], vec![7, 5, 2], vec![19, 7, 5],
        ];
        let rows_want: Vec<Vec<u64>> = vec![
            vec![2, 16, 27, 40], vec![4, 12, 26, 40], vec![6, 13, 23, 33],
            vec![5, 12, 28, 43], vec![5, 8, 20, 33], vec![5, 11, 23, 37],
        ];
        for pos in 0..seq.len() {
            let got = deepseek_fetch(&en, &seq, pos);
            assert!(got.masked.emitted);
            assert_eq!(got.masked.values, masked_want[pos], "masked suffix at position {pos}");
            assert_eq!(got.rows, rows_want[pos], "hash rows at position {pos}");
        }
    }

    /// Hy4 on the same kind of fixture: current unmapped skips the whole signal, unmapped lookback becomes pad
    /// without blocking older tokens.
    #[test]
    fn hy4_fixture_rows_and_mask_are_bit_exact() {
        let mut token_map: Vec<i32> = (0..64).map(|t| t % 40).collect();
        token_map[7] = -1;
        let en = deepseek_fixture_config(token_map);
        let seq = [3u32, 7, 9, 4];
        let got1 = hy4_fetch(&en, &seq, 0);
        assert_eq!(got1.masked.values, vec![3, 0, 0]);
        assert_eq!(got1.rows, vec![2, 16, 27, 40]);

        let skipped = hy4_fetch(&en, &seq, 1);
        assert!(!skipped.masked.emitted);
        assert!(skipped.rows.is_empty());

        let got2 = hy4_fetch(&en, &seq, 2);
        assert_eq!(got2.masked.values, vec![9, 0, 3]);
        assert_eq!(got2.rows, vec![6, 12, 19, 45]);

        let got3 = hy4_fetch(&en, &seq, 3);
        assert_eq!(got3.masked.values, vec![4, 9, 0]);
        assert_eq!(got3.rows, vec![5, 7, 25, 47]);
    }

    #[test]
    fn deepseek_mask_blocks_unmapped_and_image_classes() {
        let mut token_map: Vec<i32> = (0..64).map(|t| t % 40).collect();
        token_map[7] = -1;
        let en = deepseek_fixture_config(token_map);
        let seq = [3u32, 7, 9, 4];
        let pos1 = deepseek_fetch(&en, &seq, 1);
        assert_eq!(pos1.masked.values, vec![0, 0, 0]);
        assert_eq!(pos1.rows, vec![0, 7, 18, 31]);
        let pos2 = deepseek_fetch(&en, &seq, 2);
        assert_eq!(pos2.masked.values, vec![9, 0, 0]);
        assert_eq!(pos2.rows, vec![6, 12, 19, 41]);

        // Image and non-ngram current positions are dead ids for DeepSeek: filled and blocked to pad.
        let policy = EngramMaskPolicy::deepseek(5);
        let history = [Some(EngramTokenInput::mapped(9))];
        let image = mask_suffix(&policy, EngramTokenInput::mapped_class(3, EngramTokenClass::Image), &history, 3);
        assert!(image.emitted);
        assert_eq!(image.values, vec![5, 5, 5]);
        let non_ngram = mask_suffix(&policy, EngramTokenInput::mapped_class(3, EngramTokenClass::NonNgram), &history, 3);
        assert_eq!(non_ngram.values, vec![5, 5, 5]);
        let pad_class = mask_suffix(&policy, EngramTokenInput::mapped_class(3, EngramTokenClass::Pad), &history, 3);
        assert_eq!(pad_class.values, vec![5, 5, 5]);
        let image_history = mask_suffix(&policy, EngramTokenInput::mapped(7), &[
            Some(EngramTokenInput::mapped_class(3, EngramTokenClass::Image)),
            Some(EngramTokenInput::mapped(1)),
        ], 3);
        assert_eq!(image_history.values, vec![7, 5, 5]);
    }

    #[test]
    fn mask_policies_preserve_checkpoint_differences() {
        let history = [Some(EngramTokenInput::mapped(10)), Some(EngramTokenInput::mapped(11))];
        // Qwen4Exp hashes EOS as current token and fills start/EOS history with EOS, cutting older slots.
        let qwen = mask_suffix(&EngramMaskPolicy::qwen4exp(2), EngramTokenInput::mapped_class(4, EngramTokenClass::Eos), &history, 3);
        assert_eq!(qwen.values, vec![4, 10, 11]);
        let qwen_cut = mask_suffix(&EngramMaskPolicy::qwen4exp(2), EngramTokenInput::mapped(4),
            &[Some(EngramTokenInput::mapped_class(2, EngramTokenClass::Eos)), Some(EngramTokenInput::mapped(11))], 3);
        assert_eq!(qwen_cut.values, vec![4, 2, 2]);
        let qwen_start = mask_suffix(&EngramMaskPolicy::qwen4exp(2), EngramTokenInput::mapped(4), &[Some(EngramTokenInput::mapped(10)), None], 3);
        assert_eq!(qwen_start.values, vec![4, 10, 2]);

        // Hy4 skips current image/non-ngram, fills image history with pad without blocking older slots.
        let hy4 = EngramMaskPolicy::hy4(5);
        let skip = mask_suffix(&hy4, EngramTokenInput::mapped_class(3, EngramTokenClass::Image), &history, 3);
        assert!(!skip.emitted);
        let non_ngram = mask_suffix(&hy4, EngramTokenInput::mapped_class(3, EngramTokenClass::NonNgram), &history, 3);
        assert!(!non_ngram.emitted);
        let pad_class = mask_suffix(&hy4, EngramTokenInput::mapped_class(3, EngramTokenClass::Pad), &history, 3);
        assert!(!pad_class.emitted);
        let hist = mask_suffix(&hy4, EngramTokenInput::mapped(7), &[
            Some(EngramTokenInput::mapped_class(3, EngramTokenClass::Image)),
            Some(EngramTokenInput::mapped(1)),
        ], 3);
        assert_eq!(hist.values, vec![7, 5, 1]);

        // Qwen4Exp reference currently hashes image tokens as ordinary ids (preserved default).
        let qwen_img = mask_suffix(&EngramMaskPolicy::qwen4exp(2), EngramTokenInput::mapped_class(8, EngramTokenClass::Image), &[], 3);
        assert_eq!(qwen_img.values, vec![8, 2, 2]);
    }

    #[test]
    fn validation_checks_primes_disjoint_ranges_and_table_bounds() {
        assert!(is_prime_u64(2) && is_prime_u64(7) && is_prime_u64(1_000_000_007));
        assert!(!is_prime_u64(0) && !is_prime_u64(1) && !is_prime_u64(8) && !is_prime_u64(341_550_071 * 3));
        // Prime-product Carmichael-ish check (561 = 3*11*17).
        assert!(!is_prime_u64(561));

        assert!(validate_head_layout(&[0, 7, 18, 31], &[7, 11, 13, 17], 1, 4, Some(48)).is_ok());
        assert!(validate_head_layout(&[0, 7, 18, 31], &[7, 11, 13, 17], 1, 4, Some(47)).is_err());
        assert!(validate_head_layout(&[0, 8], &[8, 8], 1, 2, None).is_err(), "composite bucket count rejected");
        assert!(validate_head_layout(&[0, 4], &[5, 5], 1, 2, None).is_err(), "overlapping ranges rejected");
        assert!(validate_head_layout(&[0, 6], &[5, 7], 1, 2, None).is_ok(), "adjacent ranges are disjoint");
        assert!(validate_head_layout(&[0, 10, 20], &[7, 11], 1, 2, None).is_err(), "length mismatch rejected");

        let mut en = deepseek_fixture_config((0..64).map(|t| t % 40).collect());
        en.validate_metadata(2).unwrap();
        en.validate_table(48, 8).unwrap();
        assert!(en.validate_table(47, 8).is_err());
        assert!(en.validate_table(48, 7).is_err());
        en.pad_id = 1;
        en.token_map[1] = -1;
        assert!(en.validate_metadata(2).is_err(), "unmapped pad rejected");
        let mut bad = deepseek_fixture_config(vec![0, 1]);
        bad.layers = vec![2];
        assert!(bad.validate_metadata(2).is_err(), "layer outside block_count rejected");
        bad.layers = vec![1, 0];
        assert!(bad.validate_metadata(2).is_err(), "non-ascending layers rejected");
    }

    #[test]
    fn default_hash_collisions_are_preserved() {
        // Both distinct 3-gram suffixes land in the same first head bucket for prime 7. The default path keeps
        // this collision behavior; no MPHF is silently enabled.
        let a = hashed_rows_from_values(&[1, 0, 0], &[3, 5, 7], &[0, 7, 18, 31], &[7, 11, 13, 17], 2).unwrap();
        let b = hashed_rows_from_values(&[8, 0, 0], &[3, 5, 7], &[0, 7, 18, 31], &[7, 11, 13, 17], 2).unwrap();
        assert_eq!(a[0], b[0]);
        assert_ne!(a, b);
    }

    #[test]
    fn diagnostics_route_stratified_accumulators() {
        let mut d = EngramDiagnostics::new();
        d.record_nll(Some(0), RouteMask::HOT, 1.0);
        d.record_nll(Some(0), RouteMask::HOT, 2.0);
        d.record_nll(Some(0), RouteMask::COLD, 4.0);
        d.record_nll(Some(1), RouteMask::MIXED, 3.0);
        d.record_nll(None, RouteMask::NONE, 5.0);
        assert_eq!(d.nll.hot.count, 2);
        assert_eq!(d.nll.hot_mean(), Some(1.5));
        assert_eq!(d.nll.cold_mean(), Some(4.0));
        assert_eq!(d.nll.hot_cold_delta(), Some(2.5));
        assert_eq!(d.nll.mixed.count, 1);
        assert_eq!(d.nll.none.count, 1);
        assert_eq!(d.layer(0).unwrap().nll.cold_mean(), Some(4.0));
        assert_eq!(d.layer(1).unwrap().nll.mixed.mean(), Some(3.0));

        d.record_route(EngramRouteMeta::cold(0, 0, 7, 4).with_alpha(0.1));
        d.record_route(EngramRouteMeta::cold(0, 0, 8, 4).with_mask(RouteMask::HOT).with_alpha(0.9));
        d.record_route(EngramRouteMeta::skipped(0, 0, 9));
        assert_eq!(d.route_masks.cold, 1);
        assert_eq!(d.route_masks.hot, 1);
        assert_eq!(d.route_masks.none, 1);
        assert_eq!(d.layer(0).unwrap().route_masks.total(), 3);
        assert!((d.alpha.cold_mean().unwrap() - 0.1).abs() < 1e-6);
        assert!((d.alpha.hot_mean().unwrap() - 0.9).abs() < 1e-6);
        assert!((d.alpha.hot_minus_cold().unwrap() - 0.8).abs() < 1e-6);
        assert_eq!(d.alpha_hist.bucket_count(), 5);
        assert_eq!(d.alpha_hist.buckets()[0].count, 1);
        assert_eq!(d.alpha_hist.buckets()[0].cold_count, 1);
        assert_eq!(d.alpha_hist.buckets()[4].count, 1);
        assert_eq!(d.alpha_hist.buckets()[4].hot_count, 1);
        assert_eq!(d.alpha_hist.bucket_index(1.0), 4);
        assert_eq!(d.alpha_hist.bucket_index(-3.0), 0);
        assert_eq!(d.alpha_hist.bucket_index(42.0), 4);

        d.record_alpha(Some(0), RouteMask::COLD, 0.3, Some(2.0));
        let b = &d.alpha_hist.buckets()[1];
        assert_eq!((b.count, b.loss_count, b.lower, b.upper), (1, 1, 0.2, 0.4));
        assert_eq!(b.mean_loss(), Some(2.0));

        // Lookup/collision counters: repeated same key is not a collision; a different key on one row is.
        d.record_hash_rows(0, 111, &[10, 20, 30, 40]);
        d.record_hash_rows(0, 111, &[10, 20, 30, 40]);
        assert_eq!(d.lookups.hash_lookups, 8);
        assert_eq!(d.lookups.hash_collisions, 0);
        d.record_hash_rows(0, 222, &[10, 21, 30, 41]);
        assert_eq!(d.lookups.hash_collisions, 2);
        assert_eq!(d.layer(0).unwrap().lookups.hash_collisions, 2);
        d.record_mphf_query(Some(0));
        d.record_mphf_hit(Some(0));
        d.record_fingerprint_reject(Some(0));
        d.record_cold_fallback(Some(0));
        d.record_invalid_artifact(Some(0));
        assert_eq!((d.lookups.mphf_queries, d.lookups.mphf_hits, d.lookups.fingerprint_rejects, d.lookups.cold_fallbacks, d.lookups.invalid_artifacts), (1, 1, 1, 1, 1));
        assert_eq!(d.layer(0).unwrap().lookups, d.lookups);

        let masks = RouteMask::from_flags(true, true);
        assert_eq!(masks.stratum(), RouteStratum::Mixed);
        assert!(masks.is_hot() && masks.is_cold());
        assert_eq!(RouteMask::NONE.stratum(), RouteStratum::Unrouted);
        assert_eq!(RouteMask::HOT.union(RouteMask::COLD).bits(), 3);

        assert!(!diagnostics_enabled_from_value(None));
        assert!(!diagnostics_enabled_from_value(Some("0")));
        assert!(diagnostics_enabled_from_value(Some("1")));
        assert!(diagnostics_enabled_from_value(Some("true")));
    }
}
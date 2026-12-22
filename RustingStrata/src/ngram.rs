//! Context-lookup speculative decoding (port of `llama.cpp` `ngram-simple`, `ngram-map-k`, `ngram-map-k4v`,
//! `ngram-mod`, and `ngram-cache` with static/dynamic lookup caches).
//!
//! All drafting runs on the CPU in microseconds with zero VRAM overhead, producing draft token sequences that
//! `GpuModel::ngram_spec_step` verifies in a single batched forward pass on the GPU.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use crate::spec_tree::{
    Candidate, DraftContext, DraftSource, DraftSourceKind, DraftTree, GraftConfig, NodeId, SourceId,
};

/// Default stable id for candidates produced by [`NgramDrafter`] / [`NgramDraftSource`].
pub const NGRAM_DEFAULT_SOURCE_ID: SourceId = 1;
/// Default candidate cap used by direct [`NgramDrafter`] candidate queries (effectively unlimited;
/// TreeGraft's `GraftConfig::top_m` is applied by the tree/adapter).
pub const NGRAM_DEFAULT_MAX_CANDIDATES: usize = usize::MAX;

/// Stable metadata describing how a candidate distribution was produced.
#[derive(Clone, Debug, PartialEq)]
pub struct NgramCandidateMeta {
    pub source: SourceId,
    pub kind: DraftSourceKind,
    pub spec_type: Option<SpecType>,
    /// N-gram / suffix order used for this query (0 when no match).
    pub order: usize,
    /// Matched context length (order for simple/map/mod/cache, chosen suffix order for suffix).
    pub matched_n: usize,
    /// Confidence heuristic from the active n-gram/cache lookup (or the top normalized probability).
    pub confidence: f32,
    pub candidate_count: usize,
    pub max_candidates: usize,
}

impl NgramCandidateMeta {
    pub fn source_name(&self) -> &'static str {
        self.spec_type.map_or("none", SpecType::as_str)
    }
}

/// A scored candidate set plus metadata. Candidate probabilities are normalized over the returned
/// (possibly top-m truncated) tokens and ordered deterministically by probability descending then
/// token id ascending.
#[derive(Clone, Debug, PartialEq)]
pub struct NgramCandidateSet {
    pub candidates: Vec<Candidate>,
    pub meta: NgramCandidateMeta,
}

/// Internal raw candidate result; `Some` means the source matched (even if final token filtering
/// left an empty candidate list, mirroring linear draft truncation stopping type fallback).
#[derive(Clone, Debug)]
struct RawCandidates {
    pairs: Vec<(u32, f32)>,
    order: usize,
    matched_n: usize,
    confidence: f32,
}

fn finalize_candidate_weights(
    mut weights: BTreeMap<u32, f64>,
    order: usize,
    matched_n: usize,
    confidence_hint: Option<f32>,
    n_vocab: usize,
    max_candidates: usize,
    required_top: Option<u32>,
) -> RawCandidates {
    if let Some(top) = required_top
        && weights.contains_key(&top)
    {
        let max_other = weights
            .iter()
            .filter(|(t, _)| **t != top)
            .map(|(_, w)| *w)
            .fold(0.0f64, f64::max);
        if let Some(w) = weights.get_mut(&top)
            && *w <= max_other
        {
            *w = max_other * 1.5 + f64::EPSILON;
        }
    }
    let mut entries: Vec<(u32, f64)> = weights
        .into_iter()
        .filter(|(_, w)| w.is_finite() && *w > 0.0)
        .collect();
    entries.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    if let Some(top) = required_top
        && let Some(pos) = entries.iter().position(|(t, _)| *t == top)
        && pos > 0
    {
        let e = entries.remove(pos);
        entries.insert(0, e);
    }
    if let Some(&(top_token, _)) = entries.first()
        && n_vocab > 0
        && (top_token as usize) >= n_vocab
    {
        return RawCandidates { pairs: Vec::new(), order, matched_n, confidence: 0.0 };
    }
    let filtered: Vec<(u32, f64)> = entries
        .into_iter()
        .filter(|(t, _)| n_vocab == 0 || (*t as usize) < n_vocab)
        .collect();
    let sum: f64 = filtered.iter().map(|x| x.1).sum();
    let mut pairs: Vec<(u32, f32)> = if sum > 0.0 && sum.is_finite() {
        filtered
            .into_iter()
            .filter_map(|(t, w)| {
                let p = (w / sum) as f32;
                (p > 0.0 && p.is_finite()).then_some((t, p))
            })
            .collect()
    } else {
        Vec::new()
    };
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    if max_candidates < pairs.len() {
        pairs.truncate(max_candidates);
    }
    if !pairs.is_empty() {
        let s: f32 = pairs.iter().map(|x| x.1).sum();
        if s.is_finite() && s > 0.0 {
            for p in &mut pairs {
                p.1 /= s;
            }
        }
    }
    let confidence = confidence_hint
        .filter(|c| c.is_finite())
        .unwrap_or_else(|| pairs.first().map(|x| x.1).unwrap_or(0.0));
    RawCandidates { pairs, order, matched_n, confidence }
}

/// Build a next-token candidate list from a repeated-suffix n-gram match (`ngram_simple_draft_eos`
/// semantics). Weights decay by recency of matching occurrences so the linear drafter's most-recent
/// match always remains the top candidate while alternative continuations are exposed deterministically.
fn simple_context_candidates(
    context: &[u32],
    size_n: usize,
    size_m: usize,
    draft_max: usize,
    eos: &[u32],
    n_vocab: usize,
    max_candidates: usize,
) -> Option<RawCandidates> {
    if context.len() < 2 || draft_max == 0 {
        return None;
    }
    let tokens = &context[..context.len() - 1];
    let sampled = *context.last()?;
    let draft = ngram_simple_draft_eos(tokens, sampled, size_n, size_m, draft_max, eos);
    if draft.is_empty() {
        return None;
    }
    let top_token = draft[0];
    let n = size_n.max(1);
    let m = size_m.max(1);
    let cur_len = tokens.len();
    if cur_len <= n + 1 {
        return Some(finalize_candidate_weights(
            BTreeMap::new(),
            n,
            n,
            None,
            n_vocab,
            max_candidates,
            Some(top_token),
        ));
    }
    let pat_prefix = &tokens[cur_len + 1 - n..cur_len];
    let first_tok = if n == 1 { sampled } else { pat_prefix[0] };
    let start_j = cur_len - n - 1;

    let mut match_pos = 0usize;
    let mut fallback_pos = 0usize;
    for j in (1..=start_j).rev() {
        if tokens[j + n - 1] == sampled
            && tokens[j] == first_tok
            && tokens[j..j + n - 1] == *pat_prefix
        {
            let avail = cur_len.saturating_sub(j + n);
            let take = m.min(avail).min(draft_max);
            if !eos.is_empty() && tokens[j + n..j + n + take].iter().any(|t| eos.contains(t)) {
                if fallback_pos == 0 {
                    fallback_pos = j;
                }
                continue;
            }
            match_pos = j;
            break;
        }
    }
    let selected_clean = match_pos != 0;
    if match_pos == 0 {
        match_pos = fallback_pos;
    }
    if match_pos == 0 {
        return Some(finalize_candidate_weights(
            BTreeMap::new(),
            n,
            n,
            None,
            n_vocab,
            max_candidates,
            Some(top_token),
        ));
    }
    let selected_is_clean = selected_clean;
    let mut weights: BTreeMap<u32, f64> = BTreeMap::new();
    let mut rank = 0u32;
    for j in (1..=start_j).rev() {
        if !(tokens[j + n - 1] == sampled
            && tokens[j] == first_tok
            && tokens[j..j + n - 1] == *pat_prefix)
        {
            continue;
        }
        let avail = cur_len.saturating_sub(j + n);
        if avail == 0 {
            continue;
        }
        let take = m.min(avail).min(draft_max);
        let eos_cross = !eos.is_empty() && tokens[j + n..j + n + take].iter().any(|t| eos.contains(t));
        if eos_cross == selected_is_clean {
            continue;
        }
        let next = tokens[j + n];
        let w = 0.5f64.powi(rank.min(1074) as i32);
        *weights.entry(next).or_insert(0.0) += w;
        rank = rank.saturating_add(1);
    }
    if weights.is_empty() {
        weights.insert(top_token, 1.0);
    }
    Some(finalize_candidate_weights(
        weights,
        n,
        n,
        None,
        n_vocab,
        max_candidates,
        Some(top_token),
    ))
}

pub const LLAMA_TOKEN_NULL: i32 = -1;
pub const LLAMA_NGRAM_MIN: usize = 1;
pub const LLAMA_NGRAM_MAX: usize = 4;
pub const LLAMA_NGRAM_STATIC: usize = 2;

const LCG_FACTOR: u32 = 2654435761;
const COMMON_NGRAM_MAX_VALUES: usize = 4;
const COMMON_NGRAM_HASH_MAP_SIZE: usize = 262_144;
const COMMON_NGRAM_MAX_VALUE_COUNT: u16 = 16_380;

const DRAFT_MIN_SAMPLE_SIZE_LAX: [i32; LLAMA_NGRAM_MAX] = [2, 2, 1, 1];
const DRAFT_MIN_PERCENT_LAX: [i32; LLAMA_NGRAM_MAX] = [66, 50, 50, 50];
const DRAFT_MIN_SAMPLE_SIZE_STRICT: [i32; LLAMA_NGRAM_MAX] = [4, 3, 2, 2];
const DRAFT_MIN_PERCENT_STRICT: [i32; LLAMA_NGRAM_MAX] = [75, 66, 66, 66];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecType {
    None,
    Suffix,
    NgramSimple,
    NgramMapK,
    NgramMapK4v,
    NgramMod,
    NgramCache,
}

impl SpecType {
    pub fn parse_list(s: &str) -> anyhow::Result<Vec<SpecType>> {
        let mut out = Vec::new();
        for part in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let ty = match part {
                "none" => return Ok(vec![]),
                "suffix" => SpecType::Suffix,
                "ngram-simple" => SpecType::NgramSimple,
                "ngram-map-k" => SpecType::NgramMapK,
                "ngram-map-k4v" => SpecType::NgramMapK4v,
                "ngram-mod" => SpecType::NgramMod,
                "ngram-cache" => SpecType::NgramCache,
                other => anyhow::bail!(
                    "unknown --spec-type {other:?} (expected: none, suffix, ngram-simple, ngram-map-k, ngram-map-k4v, ngram-mod, ngram-cache)"
                ),
            };
            if !out.contains(&ty) {
                out.push(ty);
            }
        }
        Ok(out)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            SpecType::None => "none",
            SpecType::Suffix => "suffix",
            SpecType::NgramSimple => "ngram-simple",
            SpecType::NgramMapK => "ngram-map-k",
            SpecType::NgramMapK4v => "ngram-map-k4v",
            SpecType::NgramMod => "ngram-mod",
            SpecType::NgramCache => "ngram-cache",
        }
    }
}

#[derive(Debug, Clone)]
pub struct NgramConfig {
    pub types: Vec<SpecType>,
    pub draft_max: usize,
    pub size_n: usize,
    pub size_m: usize,
    pub min_hits: u16,
    pub mod_n_match: usize,
    pub mod_n_min: usize,
    pub mod_n_max: usize,
    pub cache_n_draft: usize,
    pub cache_p_min: f32,
    pub cache_ngram_min: usize,
    pub lookup_cache_static: Option<PathBuf>,
    pub lookup_cache_dynamic: Option<PathBuf>,
    /// Files/directories whose text is tokenized and folded into the static lookup cache at startup
    /// (auto-preseeding; see `ngram_cache_seed_files`). Empty = off.
    pub seed_paths: Vec<PathBuf>,
    /// Token budget for preseeding (0 = unlimited). Bounds static-cache growth from corpora.
    pub seed_max_tokens: usize,
    /// Drop preseeded entries whose total count is below this (0/1 = keep all). Hapax ngrams
    /// dominate table size under Zipf but almost never draft (thresholds need samples >= 2).
    pub seed_min_count: i32,
    /// Cap preseeded lookup entries kept, by total count (0 = unlimited).
    pub seed_max_entries: usize,
    /// Target model vocabulary size (0 = unchecked). Tokens >= `n_vocab` are filtered from caches and drafts.
    pub n_vocab: usize,
}

impl Default for NgramConfig {
    fn default() -> Self {
        Self {
            types: Vec::new(),
            draft_max: 16,
            size_n: 12,
            size_m: 48,
            min_hits: 1,
            mod_n_match: 24,
            mod_n_min: 48,
            mod_n_max: 64,
            cache_n_draft: 16,
            cache_p_min: 0.5,
            cache_ngram_min: LLAMA_NGRAM_MIN,
            lookup_cache_static: None,
            lookup_cache_dynamic: None,
            seed_paths: Vec::new(),
            seed_max_tokens: 4_000_000,
            seed_min_count: 2,
            seed_max_entries: 1_000_000,
            n_vocab: 0,
        }
    }
}

impl NgramConfig {
    pub fn is_enabled(&self) -> bool {
        !self.types.is_empty() && self.draft_max > 0
    }
}

// ---------------------------------------------------------------------------
// 1. N-gram Simple (`common_ngram_simple_draft` in `llama.cpp`)
// ---------------------------------------------------------------------------

pub fn ngram_simple_draft(tokens: &[u32], sampled: u32, size_n: usize, size_m: usize, draft_max: usize) -> Vec<u32> {
    ngram_simple_draft_eos(tokens, sampled, size_n, size_m, draft_max, &[])
}

pub fn ngram_simple_draft_eos(
    tokens: &[u32],
    sampled: u32,
    size_n: usize,
    size_m: usize,
    draft_max: usize,
    eos: &[u32],
) -> Vec<u32> {
    let cur_len = tokens.len();
    let n = size_n.max(1);
    let m = size_m.max(1);
    if cur_len <= n + 1 || draft_max == 0 {
        return Vec::new();
    }
    let pat_prefix = &tokens[cur_len + 1 - n..cur_len];
    let first_tok = if n == 1 { sampled } else { pat_prefix[0] };

    // Search backwards from `cur_len - n - 1` down to `1` (matching llama.cpp's `j > 0` loop).
    // If a candidate window crosses an EOS/turn token (such as `<|im_end|>` at the end of a user turn),
    // remember it as a fallback and keep searching for an earlier clean match.
    let Some(start_j) = cur_len.checked_sub(n + 1) else {
        return Vec::new();
    };
    let mut match_pos = 0usize;
    let mut fallback_pos = 0usize;
    for j in (1..=start_j).rev() {
        if tokens[j + n - 1] == sampled && tokens[j] == first_tok && tokens[j..j + n - 1] == *pat_prefix {
            let avail = cur_len.saturating_sub(j + n);
            let take = m.min(avail).min(draft_max);
            if !eos.is_empty() && tokens[j + n..j + n + take].iter().any(|t| eos.contains(t)) {
                if fallback_pos == 0 {
                    fallback_pos = j;
                }
                continue;
            }
            match_pos = j;
            break;
        }
    }
    if match_pos == 0 {
        match_pos = fallback_pos;
    }
    if match_pos == 0 {
        return Vec::new();
    }
    let avail = cur_len.saturating_sub(match_pos + n);
    let copy_max = m.min(avail);
    if copy_max < n.min(draft_max) {
        return Vec::new();
    }
    let take = copy_max.min(draft_max);
    tokens[match_pos + n..match_pos + n + take].to_vec()
}

/// Multi-order rolling suffix matcher (n = 16 -> 4, plus unanimous-repeat n = 3) returning `(draft, matched_n)`.
pub fn suffix_draft_with_order(tokens: &[u32], sampled: u32, max_draft: usize, eos: &[u32]) -> (Vec<u32>, usize) {
    let cur_len = tokens.len();
    if max_draft == 0 || cur_len < 6 { return (Vec::new(), 0); }
    for n in [16usize, 12, 8, 6, 4] {
        if cur_len <= n + 1 { continue; }
        let d = ngram_simple_draft_eos(tokens, sampled, n, 48, max_draft, eos);
        if d.len() >= n.min(4).min(max_draft) {
            return (d, n);
        }
    }
    if cur_len > 10 && max_draft >= 4 {
        let p = &tokens[cur_len - 2..cur_len];
        let mut hits = [0usize; 2];
        let mut nh = 0usize;
        for j in (1..=cur_len - 7).rev() {
            if tokens[j] == p[0] && tokens[j + 1] == p[1] && tokens[j + 2] == sampled {
                hits[nh] = j + 3;
                nh += 1;
                if nh == 2 { break; }
            }
        }
        if nh == 2 && hits[0] + 4 <= cur_len && hits[1] + 4 <= cur_len {
            let avail = (cur_len - hits[0]).min(cur_len - hits[1]).min(max_draft);
            let same = (0..avail).take_while(|&i| tokens[hits[0] + i] == tokens[hits[1] + i]).count();
            if same >= 4 {
                return (tokens[hits[0]..hits[0] + same].to_vec(), 3);
            }
        }
    }
    (Vec::new(), 0)
}

// ---------------------------------------------------------------------------
// 2. N-gram Map (`common_ngram_map` in `llama.cpp`: `ngram-map-k` & `ngram-map-k4v`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default)]
struct NgramMapValue {
    value_idx: usize,
    value_num: u16,
    n_accepted: i16,
}

#[derive(Debug, Clone)]
struct NgramMapKey {
    key_idx: usize,
    stat_idx: usize,
    key_num: u16,
    values: [NgramMapValue; COMMON_NGRAM_MAX_VALUES],
}

#[derive(Debug, Clone)]
pub struct NgramMap {
    size_key: usize,
    size_value: usize,
    key_only: bool,
    min_hits: u16,
    keys: Vec<NgramMapKey>,
    size_last_begin: usize,
    last_draft_created: bool,
    last_draft_key_idx: usize,
    last_draft_value_idx: usize,
    idx_last_check: usize,
    key_map: Vec<u32>,
    key_map_last_idx: usize,
}

fn ngram_map_hash(tokens: &[u32]) -> u32 {
    let mut hash = 0u32;
    for &t in tokens {
        hash = hash.wrapping_mul(LCG_FACTOR).wrapping_add(t);
    }
    hash
}

impl NgramMap {
    pub fn new(size_key: usize, size_value: usize, key_only: bool, min_hits: u16) -> Self {
        Self {
            size_key: size_key.max(1),
            size_value: size_value.max(1),
            key_only,
            min_hits: min_hits.max(1),
            keys: Vec::new(),
            size_last_begin: 0,
            last_draft_created: false,
            last_draft_key_idx: 0,
            last_draft_value_idx: 0,
            idx_last_check: 0,
            key_map: vec![0; COMMON_NGRAM_HASH_MAP_SIZE],
            key_map_last_idx: 0,
        }
    }

    pub fn begin(&mut self, tokens: &[u32]) {
        let size_begin = tokens.len();
        let mut idx_begin_cleanup = self.size_last_begin;
        if idx_begin_cleanup > size_begin {
            idx_begin_cleanup = size_begin.saturating_sub(self.size_key + self.size_value);
        }
        if !self.key_map.is_empty() && size_begin < self.idx_last_check {
            for entry in &mut self.key_map {
                if *entry != 0 && (*entry as usize) >= idx_begin_cleanup {
                    *entry = 0;
                }
            }
            self.key_map_last_idx = idx_begin_cleanup.saturating_sub(1);
        }
        if size_begin < self.idx_last_check && !self.keys.is_empty() {
            let key_only = self.key_only;
            self.keys.retain_mut(|key| {
                if key.key_idx >= idx_begin_cleanup {
                    return false;
                }
                if key_only {
                    return true;
                }
                for j in (0..COMMON_NGRAM_MAX_VALUES).rev() {
                    if key.values[j].value_idx != 0 && key.values[j].value_idx >= idx_begin_cleanup {
                        for k in j..COMMON_NGRAM_MAX_VALUES - 1 {
                            key.values[k] = key.values[k + 1];
                        }
                        key.values[COMMON_NGRAM_MAX_VALUES - 1] = NgramMapValue::default();
                    }
                }
                key.values[0].value_idx != 0
            });
        }
        self.idx_last_check = size_begin;
        self.size_last_begin = size_begin;
    }

    pub fn draft(&mut self, inp: &[u32], sampled: u32, draft_max: usize) -> Vec<u32> {
        self.last_draft_created = false;
        self.last_draft_key_idx = 0;
        self.last_draft_value_idx = 0;

        let cur_len = inp.len();
        let n = self.size_key;
        let m = self.size_value;
        if cur_len < 2 * n + m || draft_max == 0 {
            return Vec::new();
        }
        if self.idx_last_check > cur_len || self.size_last_begin > cur_len {
            self.begin(inp);
        }
        self.idx_last_check = cur_len;

        let mut key_tokens = Vec::with_capacity(n);
        key_tokens.extend_from_slice(&inp[cur_len + 1 - n..cur_len]);
        key_tokens.push(sampled);

        let mut match_pos = 0usize;
        if !self.key_map.is_empty() {
            let idx_hash = (ngram_map_hash(&key_tokens) as usize) % self.key_map.len();
            let idx_key = self.key_map[idx_hash] as usize;
            if idx_key != 0 && idx_key + n + m + 1 < cur_len && inp[idx_key..idx_key + n] == key_tokens[..] {
                match_pos = idx_key;
            }
        }
        if match_pos == 0 && self.size_last_begin > n + m + 1 {
            let hi = self.size_last_begin - n - m - 1;
            for j in (self.key_map_last_idx + 1..=hi).rev() {
                if inp[j..j + n] == key_tokens[..] {
                    match_pos = j;
                    break;
                }
            }
        }
        if match_pos == 0 && cur_len > n + m + 1 {
            let hi = cur_len - n - m - 1;
            let lo = self.size_last_begin.max(self.key_map_last_idx);
            if hi > lo {
                for j in (lo + 1..=hi).rev() {
                    if inp[j..j + n] == key_tokens[..] {
                        match_pos = j;
                        break;
                    }
                }
            }
        }

        if !self.key_map.is_empty() {
            if self.size_last_begin > n + m + 1 {
                let hi = self.size_last_begin - n - m - 1;
                for j in (self.key_map_last_idx + 1..=hi).rev() {
                    let idx_hash = (ngram_map_hash(&inp[j..j + n]) as usize) % self.key_map.len();
                    if self.key_map[idx_hash] == 0 {
                        self.key_map[idx_hash] = j as u32;
                    }
                }
            }
            if cur_len > n + m + 1 {
                let hi = cur_len - n - m - 1;
                let lo = self.size_last_begin.max(self.key_map_last_idx);
                if hi > lo {
                    for j in (lo + 1..=hi).rev() {
                        let idx_hash = (ngram_map_hash(&inp[j..j + n]) as usize) % self.key_map.len();
                        if self.key_map[idx_hash] == 0 {
                            self.key_map[idx_hash] = j as u32;
                        }
                    }
                }
                self.key_map_last_idx = self.key_map_last_idx.max(hi);
            }
        }

        if match_pos == 0 {
            return Vec::new();
        }

        let mut key_offset = self.keys.len();
        for (i, k) in self.keys.iter().enumerate() {
            if k.key_idx + n <= inp.len() && inp[k.key_idx..k.key_idx + n] == key_tokens[..] {
                key_offset = i;
                break;
            }
        }
        if key_offset == self.keys.len() {
            let mut values = [NgramMapValue::default(); COMMON_NGRAM_MAX_VALUES];
            for v in &mut values {
                v.n_accepted = m as i16;
            }
            self.keys.push(NgramMapKey {
                key_idx: match_pos,
                stat_idx: 0,
                key_num: 0,
                values,
            });
        }

        let curr_key = &mut self.keys[key_offset];
        curr_key.key_num = (curr_key.key_num + 1).min(COMMON_NGRAM_MAX_VALUE_COUNT);

        if self.key_only {
            let n_draft = m
                .min(curr_key.values[0].n_accepted.max(0) as usize)
                .min(draft_max)
                .min(cur_len.saturating_sub(match_pos + n));
            self.last_draft_created = n_draft > 0;
            self.last_draft_key_idx = key_offset;
            self.last_draft_value_idx = 0;
            return inp[match_pos + n..match_pos + n + n_draft].to_vec();
        }

        if curr_key.key_num < self.min_hits {
            return Vec::new();
        }

        for i in curr_key.stat_idx..=match_pos {
            if i + n + m > cur_len || inp[i..i + n] != key_tokens[..] {
                continue;
            }
            let idx_begin_value_key = i + n;
            let mut idx_value = None;
            for v in 0..COMMON_NGRAM_MAX_VALUES {
                let idx_v = curr_key.values[v].value_idx;
                if idx_v == 0 {
                    curr_key.values[v].value_idx = idx_begin_value_key;
                    curr_key.values[v].value_num = 0;
                    curr_key.values[v].n_accepted = m as i16;
                    idx_value = Some(v);
                    break;
                }
                if idx_v + m <= cur_len && inp[idx_begin_value_key..idx_begin_value_key + m] == inp[idx_v..idx_v + m] {
                    idx_value = Some(v);
                    break;
                }
            }
            if let Some(v) = idx_value {
                curr_key.values[v].value_num = (curr_key.values[v].value_num + 1).min(COMMON_NGRAM_MAX_VALUE_COUNT);
            }
        }
        curr_key.stat_idx = match_pos;

        let mut max_occur = 0u16;
        let mut slot_max = 0usize;
        for v in 0..COMMON_NGRAM_MAX_VALUES {
            if curr_key.values[v].value_num > max_occur {
                max_occur = curr_key.values[v].value_num;
                slot_max = v;
            }
        }
        let sum_occur: u32 = (0..COMMON_NGRAM_MAX_VALUES)
            .filter(|&v| v != slot_max)
            .map(|v| curr_key.values[v].value_num as u32)
            .sum();
        if sum_occur > 0 && (max_occur as u32) < 2 * sum_occur {
            return Vec::new();
        }

        let n_draft = m
            .min(curr_key.values[slot_max].n_accepted.max(0) as usize)
            .min(draft_max)
            .min(cur_len.saturating_sub(match_pos + n));
        self.last_draft_created = n_draft > 0;
        self.last_draft_key_idx = key_offset;
        self.last_draft_value_idx = slot_max;
        inp[match_pos + n..match_pos + n + n_draft].to_vec()
    }

    pub fn accept(&mut self, n_accepted: usize) {
        if !self.last_draft_created {
            return;
        }
        if let Some(key) = self.keys.get_mut(self.last_draft_key_idx) {
            if let Some(val) = key.values.get_mut(self.last_draft_value_idx) {
                val.n_accepted = n_accepted as i16;
            }
        }
    }

    /// Immutable next-token candidate query mirroring [`NgramMap::draft`] matching without mutating
    /// the keys/key-map/history state. Candidate weights use recency-decayed occurrence counts so
    /// the token the linear drafter would propose first stays the deterministic top candidate.
    fn candidate_distribution(
        &self,
        context: &[u32],
        draft_max: usize,
        n_vocab: usize,
        max_candidates: usize,
    ) -> Option<RawCandidates> {
        let l = context.len();
        if l < 2 || draft_max == 0 {
            return None;
        }
        let inp = &context[..l - 1];
        let cur_len = inp.len();
        let n = self.size_key;
        let m = self.size_value;
        if cur_len < 2 * n + m || n == 0 || n > l {
            return None;
        }
        let key_tokens = &context[l - n..l];
        let key = key_tokens.to_vec();

        let reset_needed = self.idx_last_check > cur_len || self.size_last_begin > cur_len;
        let (size_last_begin, key_map_last_idx, use_key_map) = if reset_needed {
            (cur_len, 0usize, false)
        } else {
            (self.size_last_begin, self.key_map_last_idx, !self.key_map.is_empty())
        };

        let mut match_pos = 0usize;
        if use_key_map {
            let idx_hash = (ngram_map_hash(&key) as usize) % self.key_map.len();
            let idx_key = self.key_map[idx_hash] as usize;
            if idx_key != 0 && idx_key + n + m + 1 < cur_len && inp[idx_key..idx_key + n] == key[..] {
                match_pos = idx_key;
            }
        }
        if match_pos == 0 && size_last_begin > n + m + 1 {
            let hi = size_last_begin - n - m - 1;
            if hi >= 1 {
                for j in (key_map_last_idx + 1..=hi).rev() {
                    if j + n <= inp.len() && inp[j..j + n] == key[..] {
                        match_pos = j;
                        break;
                    }
                }
            }
        }
        if match_pos == 0 && cur_len > n + m + 1 {
            let hi = cur_len - n - m - 1;
            let lo = size_last_begin.max(key_map_last_idx);
            if hi > lo {
                for j in (lo + 1..=hi).rev() {
                    if inp[j..j + n] == key[..] {
                        match_pos = j;
                        break;
                    }
                }
            }
        }
        if match_pos == 0 || match_pos + n >= cur_len {
            return None;
        }
        let existing_key = self.keys.iter().find(|k| {
            k.key_idx + n <= inp.len() && inp[k.key_idx..k.key_idx + n] == key[..]
        });
        let top_token = inp[match_pos + n];
        let avail = cur_len - (match_pos + n);

        if self.key_only {
            let n_accepted = existing_key
                .map(|k| k.values[0].n_accepted.max(0) as usize)
                .unwrap_or(m);
            let n_draft = m.min(n_accepted).min(draft_max).min(avail);
            if n_draft == 0 {
                return None;
            }
        } else {
            let occurrence_count = (0..=match_pos)
                .filter(|&i| {
                    i + n + m <= cur_len && inp[i..i + n] == key[..]
                })
                .count();
            let effective_hits = existing_key
                .map(|k| k.key_num.saturating_add(1))
                .unwrap_or(1)
                .max(occurrence_count.min(u16::MAX as usize) as u16);
            if effective_hits < self.min_hits {
                return None;
            }
            let mut groups: Vec<(Vec<u32>, u32)> = Vec::new();
            for i in 0..=match_pos {
                if i + n + m > cur_len || inp[i..i + n] != key[..] {
                    continue;
                }
                let cont = &inp[i + n..i + n + m];
                if let Some((_, count)) = groups.iter_mut().find(|(c, _)| c.as_slice() == cont) {
                    *count = count.saturating_add(1);
                } else {
                    groups.push((cont.to_vec(), 1));
                }
            }
            let mut slot_max = 0usize;
            let mut max_occur = 0u32;
            for (i, (_, count)) in groups.iter().enumerate() {
                if *count > max_occur {
                    max_occur = *count;
                    slot_max = i;
                }
            }
            let sum_occur: u32 = groups
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != slot_max)
                .map(|(_, (_, c))| *c)
                .sum();
            if sum_occur > 0 && max_occur < 2 * sum_occur {
                return None;
            }
            let n_accepted = if let Some(k) = existing_key {
                let dominant_seq = groups.get(slot_max).map(|(c, _)| c.as_slice());
                let matching_slot = dominant_seq.and_then(|seq| {
                    k.values.iter().find(|v| {
                        v.value_idx != 0
                            && v.value_idx + m <= inp.len()
                            && &inp[v.value_idx..v.value_idx + m] == seq
                    })
                });
                if let Some(v) = matching_slot {
                    v.n_accepted.max(0) as usize
                } else {
                    let best = k
                        .values
                        .iter()
                        .max_by_key(|v| v.value_num)
                        .map(|v| v.n_accepted.max(0) as usize)
                        .unwrap_or(m);
                    best
                }
            } else {
                m
            };
            let n_draft = m.min(n_accepted).min(draft_max).min(avail);
            if n_draft == 0 {
                return None;
            }
        }

        let mut weights: BTreeMap<u32, f64> = BTreeMap::new();
        let mut rank = 0u32;
        for j in (1..=match_pos).rev() {
            if j + n >= cur_len || inp[j..j + n] != key[..] {
                continue;
            }
            let w = 0.5f64.powi(rank.min(1074) as i32);
            *weights.entry(inp[j + n]).or_insert(0.0) += w;
            rank = rank.saturating_add(1);
        }
        weights.entry(top_token).or_insert(1.0);
        Some(finalize_candidate_weights(
            weights,
            n,
            n,
            None,
            n_vocab,
            max_candidates,
            Some(top_token),
        ))
    }
}

// ---------------------------------------------------------------------------
// 3. N-gram Mod (`common_ngram_mod` in `llama.cpp`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct NgramMod {
    n: usize,
    n_min: usize,
    n_max: usize,
    entries: Vec<i32>,
    used: usize,
    i_last: usize,
    n_draft_last: usize,
    n_low: usize,
}

impl NgramMod {
    pub const EMPTY: i32 = -1;
    pub const DEFAULT_SIZE: usize = 4 * 1024 * 1024;

    pub fn new(n: usize, n_min: usize, n_max: usize) -> Self {
        Self {
            n: n.max(1),
            n_min,
            n_max,
            entries: vec![Self::EMPTY; Self::DEFAULT_SIZE],
            used: 0,
            i_last: 0,
            n_draft_last: 0,
            n_low: 0,
        }
    }

    fn idx(&self, tokens: &[u32]) -> usize {
        let mut res = 0u64;
        for &t in &tokens[..self.n] {
            res = res.wrapping_mul(6364136223846793005u64).wrapping_add(t as u64);
        }
        (res as usize) % self.entries.len()
    }

    fn add(&mut self, window: &[u32]) {
        let i = self.idx(window);
        if self.entries[i] == Self::EMPTY {
            self.used += 1;
        }
        self.entries[i] = window[self.n] as i32;
    }

    fn get(&self, window: &[u32]) -> i32 {
        self.entries[self.idx(window)]
    }

    pub fn reset_table(&mut self) {
        self.entries.fill(Self::EMPTY);
        self.used = 0;
    }

    pub fn begin(&mut self, prompt: &[u32]) {
        self.i_last = 0;
        self.n_draft_last = 0;
        let n = self.n;
        if prompt.len() <= n {
            return;
        }
        for i in 0..prompt.len() - n {
            self.add(&prompt[i..=i + n]);
        }
        self.i_last = prompt.len() - n;
        if (self.used as f64) / (self.entries.len() as f64) > 0.25 {
            self.reset_table();
        }
    }

    pub fn draft(&mut self, prompt: &[u32], sampled: u32, draft_max: usize) -> Vec<u32> {
        self.n_draft_last = 0;
        let cur_len = prompt.len();
        let n = self.n;
        let max_len = self.n_max.min(draft_max);
        if cur_len < n || max_len == 0 {
            return Vec::new();
        }
        if self.i_last + 32 < cur_len && cur_len > n {
            for i in self.i_last..cur_len - n {
                self.add(&prompt[i..=i + n]);
            }
            self.i_last = cur_len - n;
        }
        let mut buf = Vec::with_capacity(n + max_len);
        buf.extend_from_slice(&prompt[cur_len + 1 - n..cur_len]);
        buf.push(sampled);
        for i in 0..max_len {
            let tok = self.get(&buf[i..i + n]);
            if tok == Self::EMPTY {
                if i < self.n_min.min(max_len) {
                    return Vec::new();
                }
                break;
            }
            buf.push(tok as u32);
        }
        let out = buf[n..].to_vec();
        self.n_draft_last = out.len();
        out
    }

    pub fn accept(&mut self, n_accepted: usize) {
        if self.n_draft_last > 0 {
            let f_acc = (n_accepted as f64) / (self.n_draft_last as f64);
            if f_acc < 0.25 {
                self.n_low += 1;
                if self.n_low >= 5 {
                    self.reset_table();
                    self.n_low = 0;
                    self.i_last = 0;
                }
            } else {
                self.n_low = 0;
            }
        }
    }

    /// Immutable mirror of [`NgramMod::draft`] that never inserts into the table. Any recent-history
    /// updates the mutable draft would perform are kept in a small local overlay.
    pub fn probe_draft(&self, prompt: &[u32], sampled: u32, draft_max: usize) -> Vec<u32> {
        let cur_len = prompt.len();
        let n = self.n;
        let max_len = self.n_max.min(draft_max);
        if cur_len < n || max_len == 0 {
            return Vec::new();
        }
        let mut overlay: HashMap<usize, i32> = HashMap::new();
        if self.i_last + 32 < cur_len && cur_len > n {
            for i in self.i_last..cur_len - n {
                overlay.insert(self.idx(&prompt[i..=i + n]), prompt[i + n] as i32);
            }
        }
        let lookup = |window: &[u32]| -> i32 {
            let idx = self.idx(window);
            overlay
                .get(&idx)
                .copied()
                .unwrap_or_else(|| self.entries.get(idx).copied().unwrap_or(Self::EMPTY))
        };
        let mut buf = Vec::with_capacity(n + max_len);
        buf.extend_from_slice(&prompt[cur_len + 1 - n..cur_len]);
        buf.push(sampled);
        for i in 0..max_len {
            let tok = lookup(&buf[i..i + n]);
            if tok == Self::EMPTY {
                if i < self.n_min.min(max_len) {
                    return Vec::new();
                }
                break;
            }
            buf.push(tok as u32);
        }
        buf[n..].to_vec()
    }
}

// ---------------------------------------------------------------------------
// 4. N-gram Cache (`common_ngram_cache` in `llama.cpp`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NgramKey(pub [i32; LLAMA_NGRAM_MAX]);

impl Default for NgramKey {
    fn default() -> Self {
        Self([LLAMA_TOKEN_NULL; LLAMA_NGRAM_MAX])
    }
}

impl NgramKey {
    pub fn from_slice(tokens: &[u32]) -> Self {
        let mut k = [LLAMA_TOKEN_NULL; LLAMA_NGRAM_MAX];
        for (i, &t) in tokens.iter().take(LLAMA_NGRAM_MAX).enumerate() {
            k[i] = t as i32;
        }
        Self(k)
    }
}

impl std::hash::Hash for NgramKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        let mut h = (self.0[0] as u64).wrapping_mul(11400714819323198485u64);
        for i in 1..LLAMA_NGRAM_MAX {
            h ^= (self.0[i] as u64).wrapping_mul(11400714819323198485u64);
        }
        state.write_u64(h);
    }
}

pub type NgramCachePart = HashMap<u32, i32>;
pub type NgramCacheMap = HashMap<NgramKey, NgramCachePart>;

pub fn ngram_cache_update(cache: &mut NgramCacheMap, ngram_min: usize, ngram_max: usize, inp: &[u32], nnew: usize) {
    let inp_size = inp.len();
    if inp_size < 2 || nnew == 0 {
        return;
    }
    let nmin = ngram_min.clamp(1, LLAMA_NGRAM_MAX);
    let nmax = ngram_max.clamp(nmin, LLAMA_NGRAM_MAX);
    for ngram_size in nmin..=nmax {
        let i_start = inp_size.saturating_sub(nnew).max(ngram_size);
        for i in i_start..inp_size {
            let ngram = NgramKey::from_slice(&inp[i - ngram_size..i]);
            let token = inp[i];
            let part = cache.entry(ngram).or_default();
            *part.entry(token).or_insert(0) += 1;
        }
    }
}

fn get_seq_token(inp: &[u32], draft: &[u32], i: usize) -> u32 {
    if i < inp.len() {
        inp[i]
    } else {
        draft[1 + i - inp.len()]
    }
}

fn try_draft_static(nc_static: &NgramCacheMap, ngram_static: NgramKey) -> Option<(u32, f32)> {
    let part = nc_static.get(&ngram_static)?;
    let mut max_count = 0i32;
    let mut sum_count = 0i32;
    let mut max_token = None;
    for (&tok, &cnt) in part {
        if cnt > max_count {
            max_count = cnt;
            max_token = Some(tok);
        }
        sum_count += cnt;
    }
    if sum_count < DRAFT_MIN_SAMPLE_SIZE_LAX[LLAMA_NGRAM_STATIC - 1] {
        return None;
    }
    if 100 * max_count < DRAFT_MIN_PERCENT_LAX[LLAMA_NGRAM_STATIC - 1] * sum_count {
        return None;
    }
    max_token.map(|tok| (tok, max_count as f32 / sum_count as f32))
}

fn try_draft_primary(
    nc_primary: &NgramCacheMap,
    ngrams_primary: &[NgramKey],
    part_static: Option<&NgramCachePart>,
    min_sample_size: &[i32; LLAMA_NGRAM_MAX],
    min_percent: &[i32; LLAMA_NGRAM_MAX],
) -> Option<(u32, f32)> {
    for &ngram in ngrams_primary.iter().rev() {
        let Some(part_primary) = nc_primary.get(&ngram) else {
            continue;
        };
        let idx = ngram
            .0
            .iter()
            .take_while(|&&t| t != LLAMA_TOKEN_NULL)
            .count()
            .saturating_sub(1)
            .min(LLAMA_NGRAM_MAX - 1);
        let mut max_count_primary = 0i64;
        let mut max_count_static = 0i64;
        let mut sum_count_primary = 0i32;
        let mut max_token = None;

        for (&token, &count_primary) in part_primary {
            let count_static = part_static
                .and_then(|ps| ps.get(&token))
                .map_or(1i64, |&c| 100 * (c as i64));
            let cp = count_primary as i64;
            if cp * count_static > max_count_primary * max_count_static {
                max_token = Some(token);
                max_count_primary = cp;
                max_count_static = count_static;
            }
            sum_count_primary += count_primary;
        }
        if sum_count_primary < min_sample_size[idx] {
            continue;
        }
        if 100 * (max_count_primary as i32) < min_percent[idx] * sum_count_primary {
            continue;
        }
        if let Some(tok) = max_token {
            return Some((tok, max_count_primary as f32 / sum_count_primary as f32));
        }
    }
    None
}

pub fn ngram_cache_draft(
    inp: &[u32],
    sampled: u32,
    n_draft: usize,
    ngram_min: usize,
    ngram_max: usize,
    nc_context: &NgramCacheMap,
    nc_dynamic: &NgramCacheMap,
    nc_static: &NgramCacheMap,
) -> Vec<u32> {
    ngram_cache_draft_p_min(
        inp,
        sampled,
        n_draft,
        ngram_min,
        ngram_max,
        nc_context,
        nc_dynamic,
        nc_static,
        0.0,
    )
}

/// Static-lane candidate over the preseeded corpus cache, longest key first (4-, 3-, then
/// 2-grams): returns (token, confidence share, total count) for the first key whose dominant
/// token holds >= 50% of >= 2 samples. Preseeded static entries carry corpus-scale counts, so
/// longer keys that collide at generation time are high-precision (the stock bigram-only static
/// lane under-uses preseeded corpora on held-out text).
fn try_draft_static_multi(
    cache: &NgramCacheMap,
    full_inp: &[u32],
    draft: &[u32],
    total_len: usize,
) -> Option<(u32, f32, i32)> {
    for size in [4usize, 3, 2] {
        if total_len < size {
            continue;
        }
        let start = total_len - size;
        let mut k = NgramKey::default();
        for j in 0..size {
            k.0[j] = get_seq_token(full_inp, draft, start + j) as i32;
        }
        let Some(part) = cache.get(&k) else { continue };
        let (mut mx, mut sum, mut bt) = (0i32, 0i32, None::<u32>);
        for (&t, &c) in part {
            if c > 0 {
                sum += c;
                if c > mx || (c == mx && bt.is_none_or(|b| t < b)) {
                    mx = c;
                    bt = Some(t);
                }
            }
        }
        if sum >= 2 && 100 * mx >= 50 * sum {
            return bt.map(|t| (t, mx as f32 / sum as f32, sum));
        }
    }
    None
}

pub fn ngram_cache_draft_p_min(
    inp: &[u32],
    sampled: u32,
    n_draft: usize,
    ngram_min: usize,
    ngram_max: usize,
    nc_context: &NgramCacheMap,
    nc_dynamic: &NgramCacheMap,
    nc_static: &NgramCacheMap,
    p_min: f32,
) -> Vec<u32> {
    if inp.len() + 1 < LLAMA_NGRAM_STATIC || n_draft == 0 {
        return Vec::new();
    }
    let mut full_inp = Vec::with_capacity(inp.len() + 1);
    full_inp.extend_from_slice(inp);
    full_inp.push(sampled);
    let inp_size = full_inp.len();

    let mut draft = vec![sampled];
    let nmin = ngram_min.clamp(1, LLAMA_NGRAM_MAX);
    let nmax = ngram_max.clamp(nmin, LLAMA_NGRAM_MAX);

    while draft.len() - 1 < n_draft {
        let total_len = inp_size + draft.len() - 1;
        let ngram_static = if total_len >= LLAMA_NGRAM_STATIC {
            let ngram_start_static = total_len - LLAMA_NGRAM_STATIC;
            let mut k = NgramKey::default();
            for j in 0..LLAMA_NGRAM_STATIC {
                k.0[j] = get_seq_token(&full_inp, &draft, ngram_start_static + j) as i32;
            }
            Some(k)
        } else {
            None
        };
        let part_static = ngram_static.as_ref().and_then(|k| nc_static.get(k));

        let mut ngrams_cd = Vec::with_capacity(nmax - nmin + 1);
        for ngram_size_cd in nmin..=nmax {
            if total_len < ngram_size_cd {
                break;
            }
            let start_cd = total_len - ngram_size_cd;
            let mut key = NgramKey::default();
            for j in 0..ngram_size_cd {
                key.0[j] = get_seq_token(&full_inp, &draft, start_cd + j) as i32;
            }
            ngrams_cd.push(key);
        }

        let static_cand = try_draft_static_multi(nc_static, &full_inp, &draft, total_len);
        // High-confidence static (corpus) candidates preempt low-count context candidates;
        // otherwise context/dynamic primaries keep priority, static is the fallback.
        let drafted = static_cand
            .filter(|&(_, conf, sum)| conf >= 0.85 && sum >= 8)
            .map(|(t, c, _)| (t, c))
            .or_else(|| {
                try_draft_primary(
                    nc_context,
                    &ngrams_cd,
                    part_static,
                    &DRAFT_MIN_SAMPLE_SIZE_LAX,
                    &DRAFT_MIN_PERCENT_LAX,
                )
            })
            .or_else(|| {
                try_draft_primary(
                    nc_dynamic,
                    &ngrams_cd,
                    part_static,
                    &DRAFT_MIN_SAMPLE_SIZE_STRICT,
                    &DRAFT_MIN_PERCENT_STRICT,
                )
            })
            .or_else(|| static_cand.map(|(t, c, _)| (t, c)));

        let Some((tok, conf)) = drafted else {
            break;
        };
        if p_min > 0.0 && conf < p_min {
            break;
        }
        draft.push(tok);
    }
    draft.into_iter().skip(1).collect()
}

enum CachePrimaryResult {
    NotFound,
    Rejected,
    Found(RawCandidates),
}

fn cache_primary_candidates(
    cache: &NgramCacheMap,
    ngrams_primary: &[NgramKey],
    part_static: Option<&NgramCachePart>,
    min_sample_size: &[i32; LLAMA_NGRAM_MAX],
    min_percent: &[i32; LLAMA_NGRAM_MAX],
    p_min: f32,
    n_vocab: usize,
    max_candidates: usize,
) -> CachePrimaryResult {
    for ngram in ngrams_primary.iter().rev() {
        let Some(part_primary) = cache.get(ngram) else {
            continue;
        };
        let ngram_len = ngram
            .0
            .iter()
            .take_while(|&&t| t != LLAMA_TOKEN_NULL)
            .count();
        let idx = ngram_len.saturating_sub(1).min(LLAMA_NGRAM_MAX - 1);
        let mut best_token: Option<u32> = None;
        let mut max_count_primary = 0i64;
        let mut max_count_static = 0i64;
        let mut best_weight = 0i64;
        let mut sum_count_primary = 0i32;
        for (&token, &count_primary) in part_primary {
            let count_static = part_static
                .and_then(|ps| ps.get(&token))
                .map_or(1i64, |&c| 100 * (c as i64));
            let cp = count_primary as i64;
            let weight = cp.saturating_mul(count_static);
            let better = weight > best_weight
                || (weight == best_weight
                    && best_token.is_none_or(|bt| token < bt));
            if better && cp > 0 {
                best_token = Some(token);
                max_count_primary = cp;
                max_count_static = count_static;
                best_weight = weight;
            }
            sum_count_primary += count_primary;
        }
        if sum_count_primary < min_sample_size[idx] {
            continue;
        }
        if 100 * (max_count_primary as i32) < min_percent[idx] * sum_count_primary {
            continue;
        }
        let Some(token_selected) = best_token else {
            continue;
        };
        let _ = max_count_static;
        let conf = max_count_primary as f32 / sum_count_primary as f32;
        if p_min > 0.0 && conf < p_min {
            return CachePrimaryResult::Rejected;
        }
        let mut weights: BTreeMap<u32, f64> = BTreeMap::new();
        for (&token, &count_primary) in part_primary {
            if count_primary <= 0 {
                continue;
            }
            let count_static = part_static
                .and_then(|ps| ps.get(&token))
                .map_or(1i64, |&c| 100 * (c as i64));
            let w = (count_primary as f64) * (count_static as f64);
            if w > 0.0 && w.is_finite() {
                *weights.entry(token).or_insert(0.0) += w;
            }
        }
        let raw = finalize_candidate_weights(
            weights,
            ngram_len,
            ngram_len,
            Some(conf),
            n_vocab,
            max_candidates,
            Some(token_selected),
        );
        return CachePrimaryResult::Found(raw);
    }
    CachePrimaryResult::NotFound
}

fn cache_static_candidates(
    part: &NgramCachePart,
    p_min: f32,
    n_vocab: usize,
    max_candidates: usize,
) -> Option<RawCandidates> {
    let mut max_count = 0i32;
    let mut sum_count = 0i32;
    let mut max_token: Option<u32> = None;
    for (&tok, &cnt) in part {
        if cnt <= 0 {
            continue;
        }
        let better = cnt > max_count
            || (cnt == max_count && max_token.is_none_or(|bt| tok < bt));
        if better {
            max_count = cnt;
            max_token = Some(tok);
        }
        sum_count += cnt;
    }
    if sum_count < DRAFT_MIN_SAMPLE_SIZE_LAX[LLAMA_NGRAM_STATIC - 1] {
        return None;
    }
    if 100 * max_count < DRAFT_MIN_PERCENT_LAX[LLAMA_NGRAM_STATIC - 1] * sum_count {
        return None;
    }
    let tok = max_token?;
    let conf = max_count as f32 / sum_count as f32;
    if p_min > 0.0 && conf < p_min {
        return None;
    }
    let mut weights: BTreeMap<u32, f64> = BTreeMap::new();
    for (&token, &cnt) in part {
        if cnt > 0 {
            *weights.entry(token).or_insert(0.0) += cnt as f64;
        }
    }
    Some(finalize_candidate_weights(
        weights,
        LLAMA_NGRAM_STATIC,
        LLAMA_NGRAM_STATIC,
        Some(conf),
        n_vocab,
        max_candidates,
        Some(tok),
    ))
}

pub fn ngram_cache_merge(target: &mut NgramCacheMap, add: &NgramCacheMap) {
    for (&ngram, part) in add {
        let dst = target.entry(ngram).or_default();
        for (&tok, &cnt) in part {
            *dst.entry(tok).or_insert(0) += cnt;
        }
    }
}

/// Save `cache` in `llama.cpp`'s `common_ngram_cache_save` binary format.
pub fn ngram_cache_save(cache: &NgramCacheMap, path: &Path) -> anyhow::Result<()> {
    if let Some(parent) = path.parent() && !parent.as_os_str().is_empty() {
        std::fs::create_dir_all(parent)?;
    }
    let mut out = BufWriter::new(File::create(path)?);
    for (ngram, part) in cache {
        if part.is_empty() {
            continue;
        }
        for &t in &ngram.0 {
            out.write_all(&t.to_le_bytes())?;
        }
        let ntokens = part.len() as i32;
        out.write_all(&ntokens.to_le_bytes())?;
        for (&tok, &cnt) in part {
            out.write_all(&(tok as i32).to_le_bytes())?;
            out.write_all(&cnt.to_le_bytes())?;
        }
    }
    out.flush()?;
    Ok(())
}

/// Load a lookup cache in `llama.cpp`'s binary format (`common_ngram_cache_load`).
pub fn ngram_cache_load_binary(bytes: &[u8]) -> anyhow::Result<NgramCacheMap> {
    let mut r = std::io::Cursor::new(bytes);
    let mut cache = NgramCacheMap::new();
    let mut buf4 = [0u8; 4];
    while (r.position() as usize) < bytes.len() {
        let mut key = [LLAMA_TOKEN_NULL; LLAMA_NGRAM_MAX];
        for k in &mut key {
            r.read_exact(&mut buf4)?;
            *k = i32::from_le_bytes(buf4);
        }
        r.read_exact(&mut buf4)?;
        let ntokens = i32::from_le_bytes(buf4);
        anyhow::ensure!(ntokens > 0 && ntokens <= 1_000_000, "invalid ntokens {ntokens} in binary ngram cache");
        let mut part = NgramCachePart::with_capacity(ntokens as usize);
        for _ in 0..ntokens {
            r.read_exact(&mut buf4)?;
            let tok = i32::from_le_bytes(buf4);
            r.read_exact(&mut buf4)?;
            let cnt = i32::from_le_bytes(buf4);
            anyhow::ensure!(tok >= 0 && cnt > 0, "invalid token/count ({tok}, {cnt}) in binary ngram cache");
            part.insert(tok as u32, cnt);
        }
        cache.insert(NgramKey(key), part);
    }
    Ok(cache)
}

/// Load a lookup cache from `path`: tries `llama.cpp` binary format first, or if the file is valid UTF-8 text and a
/// tokenizer is supplied, tokenizes the text corpus and extracts 1..=4 n-grams into the cache.
pub fn ngram_cache_load(path: &Path, tok: Option<&crate::tokenizer::Tokenizer>) -> anyhow::Result<NgramCacheMap> {
    let bytes = std::fs::read(path)?;
    if bytes.is_empty() {
        return Ok(NgramCacheMap::new());
    }
    if let Ok(cache) = ngram_cache_load_binary(&bytes) && !cache.is_empty() {
        return Ok(cache);
    }
    if let (Ok(text), Some(tok)) = (std::str::from_utf8(&bytes), tok) {
        let ids = tok.encode(text)?;
        let mut cache = NgramCacheMap::new();
        ngram_cache_update(&mut cache, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX, &ids, ids.len());
        return Ok(cache);
    }
    ngram_cache_load_binary(&bytes)
}

/// Drop cache entries whose key or candidate tokens exceed `n_vocab` (e.g. a cache saved by a larger-vocab model).
pub fn ngram_cache_filter_vocab(cache: &mut NgramCacheMap, n_vocab: usize) -> usize {
    if n_vocab == 0 {
        return 0;
    }
    let mut pruned = 0usize;
    cache.retain(|key, part| {
        let key_ok = key.0.iter().all(|&t| t == LLAMA_TOKEN_NULL || (t >= 0 && (t as usize) < n_vocab));
        if !key_ok {
            pruned += part.len().max(1);
            return false;
        }
        let before = part.len();
        part.retain(|&tok, _| (tok as usize) < n_vocab);
        pruned += before - part.len();
        !part.is_empty()
    });
    pruned
}

// ---------------------------------------------------------------------------
// Unified Drafter (`NgramDrafter`) owned by `GpuModel`
// ---------------------------------------------------------------------------

/// Fold one token stream into a lookup cache (auto-preseeding): indexes every position with the
/// same ngram bounds the decode-time updates use, in windows with a small overlap so chunk
/// boundaries keep their context. Returns tokens consumed (budget-capped when `max_tokens > 0`).
pub fn ngram_cache_seed_tokens(cache: &mut NgramCacheMap, toks: &[u32], max_tokens: usize) -> usize {
    let budget = if max_tokens == 0 { toks.len() } else { max_tokens.min(toks.len()) };
    let toks = &toks[..budget];
    const WINDOW: usize = 8192;
    const OVERLAP: usize = 256;
    let mut prev_tail: Vec<u32> = Vec::new();
    let mut done = 0usize;
    while done < toks.len() {
        let end = (done + WINDOW).min(toks.len());
        let mut inp = prev_tail.clone();
        inp.extend_from_slice(&toks[done..end]);
        let nnew = end - done;
        ngram_cache_update(cache, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX, &inp, nnew);
        let tail_start = inp.len().saturating_sub(OVERLAP);
        prev_tail = inp[tail_start..].to_vec();
        done = end;
    }
    budget
}

const SEED_TEXT_EXTS: &[&str] = &[
    "rs", "py", "md", "txt", "toml", "json", "c", "h", "cpp", "cc", "hpp", "js", "ts", "go", "java",
    "sh", "yaml", "yml", "csv", "log",
];

fn seed_walk(path: &Path, out: &mut Vec<PathBuf>) {
    if path.is_file() {
        out.push(path.to_path_buf());
        return;
    }
    if path.is_dir() {
        let mut entries: Vec<PathBuf> = match std::fs::read_dir(path) {
            Ok(rd) => rd.flatten().map(|e| e.path()).collect(),
            Err(_) => return,
        };
        entries.sort();
        for p in entries {
            seed_walk(&p, out);
        }
    }
}

/// Auto-preseed a lookup cache from text files/directories: tokenizes UTF-8 text files (allowlisted
/// extensions, <= 8 MiB each) in sorted order and folds them in via `ngram_cache_seed_tokens` until
/// `max_tokens` (0 = unlimited) is exhausted. Returns (files seeded, tokens consumed). Unreadable or
/// non-UTF-8 files are skipped. Drafting is proposal-only, so a bad seed can only waste verifies.
pub fn ngram_cache_seed_files(
    cache: &mut NgramCacheMap,
    tok: &crate::tokenizer::Tokenizer,
    paths: &[PathBuf],
    max_tokens: usize,
) -> (usize, usize) {
    let mut files: Vec<PathBuf> = Vec::new();
    for p in paths {
        seed_walk(p, &mut files);
    }
    let mut n_files = 0usize;
    let mut n_toks = 0usize;
    for f in files {
        if max_tokens > 0 && n_toks >= max_tokens {
            break;
        }
        let ext_ok = f
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| SEED_TEXT_EXTS.iter().any(|x| x.eq_ignore_ascii_case(e)))
            .unwrap_or(false);
        if !ext_ok {
            continue;
        }
        let Ok(meta) = std::fs::metadata(&f) else { continue };
        if meta.len() > 8 * 1024 * 1024 {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&f) else { continue };
        let Ok(ids) = tok.encode(&text) else { continue };
        if ids.len() < 2 {
            continue;
        }
        let budget = if max_tokens == 0 { 0 } else { max_tokens - n_toks };
        let used = ngram_cache_seed_tokens(cache, &ids, budget);
        if used > 0 {
            n_files += 1;
            n_toks += used;
        }
    }
    (n_files, n_toks)
}

/// Drop entries whose total count is below `min_count`. Returns entries removed.
pub fn ngram_cache_prune_min_count(cache: &mut NgramCacheMap, min_count: i32) -> usize {
    if min_count <= 1 {
        return 0;
    }
    let before = cache.len();
    cache.retain(|_, part| part.values().sum::<i32>() >= min_count);
    before - cache.len()
}

/// Cap table size at `max_entries`, keeping highest total counts (deterministic tie-break on
/// key bytes). Returns entries removed. 0 = unlimited.
pub fn ngram_cache_cap_entries(cache: &mut NgramCacheMap, max_entries: usize) -> usize {
    if max_entries == 0 || cache.len() <= max_entries {
        return 0;
    }
    let mut scored: Vec<(i64, [i32; LLAMA_NGRAM_MAX], NgramKey)> = cache
        .iter()
        .map(|(k, part)| (part.values().map(|&c| c as i64).sum::<i64>(), k.0, k.clone()))
        .collect();
    scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let keep: std::collections::HashSet<NgramKey> =
        scored[..max_entries].iter().map(|s| s.2.clone()).collect();
    let before = cache.len();
    cache.retain(|k, _| keep.contains(k));
    before - cache.len()
}

pub struct NgramDrafter {
    pub cfg: NgramConfig,
    pub history: Vec<u32>,
    source_id: SourceId,
    source_kind: DraftSourceKind,
    eos: Vec<u32>,
    map_k: Option<NgramMap>,
    map_k4v: Option<NgramMap>,
    mod_state: Option<NgramMod>,
    cache_size: usize,
    nc_context: NgramCacheMap,
    nc_dynamic: NgramCacheMap,
    nc_static: NgramCacheMap,
    last_used: Option<SpecType>,
    last_draft_len: usize,
    last_matched_n: usize,
    short_cooldown: usize,
    cache_cap_cur: usize,
    cache_last_drafted: usize,
}

impl NgramDrafter {
    pub fn new(cfg: NgramConfig, tok: Option<&crate::tokenizer::Tokenizer>) -> anyhow::Result<Self> {
        let eos = tok.map(|t| t.eos_ids()).unwrap_or_default();
        let mut nc_static = match &cfg.lookup_cache_static {
            Some(p) => ngram_cache_load(p, tok)?,
            None => NgramCacheMap::new(),
        };
        let mut nc_dynamic = match &cfg.lookup_cache_dynamic {
            Some(p) if p.exists() => ngram_cache_load(p, tok).unwrap_or_default(),
            _ => NgramCacheMap::new(),
        };
        let mut preseeded: Option<(usize, usize)> = None;
        if !cfg.seed_paths.is_empty() {
            match tok {
                Some(tok) => {
                    preseeded = Some(ngram_cache_seed_files(
                        &mut nc_static,
                        tok,
                        &cfg.seed_paths,
                        cfg.seed_max_tokens,
                    ));
                }
                None => crate::say!("warning: --spec-cache-seed ignored (no tokenizer available)"),
            }
        }
        let pruned = ngram_cache_filter_vocab(&mut nc_static, cfg.n_vocab)
            + ngram_cache_filter_vocab(&mut nc_dynamic, cfg.n_vocab);
        if let Some((n_files, n_toks)) = preseeded {
            // Streaming ingest retained only the lookup table; compact it before use: drop
            // hapax entries and cap size by count so a large corpus cannot blow up RAM or
            // drown cache locality. (Preseed tokens never enter model context/KV.)
            let p1 = ngram_cache_prune_min_count(&mut nc_static, cfg.seed_min_count);
            let p2 = ngram_cache_cap_entries(&mut nc_static, cfg.seed_max_entries);
            if n_toks > 0 {
                crate::say!(
                    "ngram-cache: preseeded static lookup from {n_files} file(s), {n_toks} tokens ({} entries after pruning {p1}+{p2})",
                    nc_static.len()
                );
            }
        }
        if pruned > 0 {
            crate::say!(
                "note: pruned {pruned} out-of-vocabulary entries (n_vocab={}) from ngram lookup cache",
                cfg.n_vocab
            );
        }
        let map_k = cfg
            .types
            .contains(&SpecType::NgramMapK)
            .then(|| NgramMap::new(cfg.size_n, cfg.size_m, true, cfg.min_hits));
        let map_k4v = cfg
            .types
            .contains(&SpecType::NgramMapK4v)
            .then(|| NgramMap::new(cfg.size_n, cfg.size_m, false, cfg.min_hits));
        let mod_state = cfg
            .types
            .contains(&SpecType::NgramMod)
            .then(|| NgramMod::new(cfg.mod_n_match, cfg.mod_n_min, cfg.mod_n_max));

        Ok(Self {
            cfg,
            history: Vec::new(),
            source_id: NGRAM_DEFAULT_SOURCE_ID,
            source_kind: DraftSourceKind::Small,
            eos,
            map_k,
            map_k4v,
            mod_state,
            cache_size: 0,
            nc_context: NgramCacheMap::new(),
            nc_dynamic,
            nc_static,
            last_used: None,
            last_draft_len: 0,
            last_matched_n: 0,
            short_cooldown: 0,
            cache_cap_cur: 0,
            cache_last_drafted: 0,
        })
    }

    pub fn source_id(&self) -> SourceId {
        self.source_id
    }

    pub fn source_kind(&self) -> DraftSourceKind {
        self.source_kind
    }

    pub fn set_source(&mut self, id: SourceId, kind: DraftSourceKind) {
        self.source_id = id;
        self.source_kind = kind;
    }

    pub fn with_source(mut self, id: SourceId, kind: DraftSourceKind) -> Self {
        self.set_source(id, kind);
        self
    }

    fn candidate_simple(&self, context: &[u32], max_candidates: usize) -> Option<RawCandidates> {
        let cap = self.cfg.draft_max;
        if context.is_empty() || cap == 0 {
            return None;
        }
        let n_vocab = self.cfg.n_vocab;
        if let Some(raw) = simple_context_candidates(
            context,
            self.cfg.size_n,
            self.cfg.size_m,
            cap,
            &self.eos,
            n_vocab,
            max_candidates,
        ) {
            return Some(raw);
        }
        if self.short_cooldown == 0 {
            if self.cfg.size_n > 6
                && let Some(raw) = simple_context_candidates(
                    context,
                    6,
                    self.cfg.size_m,
                    cap,
                    &self.eos,
                    n_vocab,
                    max_candidates,
                )
            {
                return Some(RawCandidates { order: 6, matched_n: 6, ..raw });
            }
            if self.cfg.size_n > 4
                && let Some(raw) = simple_context_candidates(
                    context,
                    4,
                    self.cfg.size_m,
                    cap.min(8),
                    &self.eos,
                    n_vocab,
                    max_candidates,
                )
            {
                return Some(RawCandidates { order: 4, matched_n: 4, ..raw });
            }
        }
        None
    }

    fn candidate_suffix(&self, context: &[u32], max_candidates: usize) -> Option<RawCandidates> {
        if self.short_cooldown != 0 {
            return None;
        }
        let cap = self.cfg.draft_max;
        if context.len() < 2 || cap == 0 {
            return None;
        }
        let tokens = &context[..context.len() - 1];
        let sampled = *context.last()?;
        let (draft, matched_n) = suffix_draft_with_order(tokens, sampled, cap, &self.eos);
        if draft.is_empty() || matched_n == 0 {
            return None;
        }
        let n_vocab = self.cfg.n_vocab;
        let top_token = draft[0];
        if n_vocab > 0 && (top_token as usize) >= n_vocab {
            return Some(RawCandidates {
                pairs: Vec::new(),
                order: matched_n,
                matched_n,
                confidence: 0.0,
            });
        }
        if matched_n == 3 {
            let mut weights = BTreeMap::new();
            weights.insert(top_token, 1.0f64);
            return Some(finalize_candidate_weights(
                weights,
                3,
                3,
                None,
                n_vocab,
                max_candidates,
                Some(top_token),
            ));
        }
        if let Some(raw) = simple_context_candidates(
            context,
            matched_n,
            48,
            cap,
            &self.eos,
            n_vocab,
            max_candidates,
        ) {
            return Some(RawCandidates { order: matched_n, matched_n, ..raw });
        }
        let mut weights = BTreeMap::new();
        weights.insert(top_token, 1.0f64);
        Some(finalize_candidate_weights(
            weights,
            matched_n,
            matched_n,
            None,
            n_vocab,
            max_candidates,
            Some(top_token),
        ))
    }

    fn candidate_mod(
        &self,
        mod_state: &NgramMod,
        context: &[u32],
        max_candidates: usize,
    ) -> Option<RawCandidates> {
        if context.len() < 2 || self.cfg.draft_max == 0 {
            return None;
        }
        let tokens = &context[..context.len() - 1];
        let sampled = *context.last()?;
        let mod_cap = self.cfg.draft_max.min(self.cfg.mod_n_max);
        if mod_cap == 0 {
            return None;
        }
        let draft = mod_state.probe_draft(tokens, sampled, mod_cap);
        if draft.is_empty() {
            return None;
        }
        let top_token = draft[0];
        let order = self.cfg.mod_n_match.max(1);
        let n_vocab = self.cfg.n_vocab;
        if n_vocab > 0 && (top_token as usize) >= n_vocab {
            return Some(RawCandidates {
                pairs: Vec::new(),
                order,
                matched_n: order,
                confidence: 0.0,
            });
        }
        let mut weights = BTreeMap::new();
        weights.insert(top_token, 1.0f64);
        Some(finalize_candidate_weights(
            weights,
            order,
            order,
            None,
            n_vocab,
            max_candidates,
            Some(top_token),
        ))
    }

    fn candidate_cache(&self, context: &[u32], max_candidates: usize) -> Option<RawCandidates> {
        let l = context.len();
        if l < 2 || self.cfg.draft_max == 0 {
            return None;
        }
        let cache_max = self.cfg.cache_n_draft.max(1);
        let effective_cap_cur = if self.cache_cap_cur == 0 {
            4.min(cache_max)
        } else {
            self.cache_cap_cur
        };
        let cache_cap = self.cfg.draft_max.min(cache_max).min(effective_cap_cur);
        if cache_cap == 0 {
            return None;
        }
        if let Some(raw) = simple_context_candidates(
            context,
            6,
            self.cfg.size_m,
            cache_cap,
            &self.eos,
            self.cfg.n_vocab,
            max_candidates,
        ) {
            return Some(RawCandidates { order: 6, matched_n: 6, ..raw });
        }

        let mut local_context = self.nc_context.clone();
        if self.cache_size < l {
            let nnew = l - self.cache_size;
            ngram_cache_update(
                &mut local_context,
                LLAMA_NGRAM_MIN,
                LLAMA_NGRAM_MAX,
                context,
                nnew,
            );
        }
        let total_len = l;
        let ngram_static = (total_len >= LLAMA_NGRAM_STATIC).then(|| {
            let start = total_len - LLAMA_NGRAM_STATIC;
            let mut k = NgramKey::default();
            for j in 0..LLAMA_NGRAM_STATIC {
                k.0[j] = context[start + j] as i32;
            }
            k
        });
        let part_static = ngram_static
            .as_ref()
            .and_then(|k| self.nc_static.get(k));
        let nmin = self.cfg.cache_ngram_min.clamp(1, LLAMA_NGRAM_MAX);
        let nmax = LLAMA_NGRAM_MAX;
        let mut ngrams_cd = Vec::with_capacity(nmax.saturating_sub(nmin) + 1);
        for ngram_size_cd in nmin..=nmax {
            if total_len < ngram_size_cd {
                break;
            }
            let start_cd = total_len - ngram_size_cd;
            let mut key = NgramKey::default();
            for j in 0..ngram_size_cd {
                key.0[j] = context[start_cd + j] as i32;
            }
            ngrams_cd.push(key);
        }
        let p_min = self.cfg.cache_p_min;
        let n_vocab = self.cfg.n_vocab;
        match cache_primary_candidates(
            &local_context,
            &ngrams_cd,
            part_static,
            &DRAFT_MIN_SAMPLE_SIZE_LAX,
            &DRAFT_MIN_PERCENT_LAX,
            p_min,
            n_vocab,
            max_candidates,
        ) {
            CachePrimaryResult::Found(raw) => return Some(raw),
            CachePrimaryResult::Rejected => return None,
            CachePrimaryResult::NotFound => {}
        }
        match cache_primary_candidates(
            &self.nc_dynamic,
            &ngrams_cd,
            part_static,
            &DRAFT_MIN_SAMPLE_SIZE_STRICT,
            &DRAFT_MIN_PERCENT_STRICT,
            p_min,
            n_vocab,
            max_candidates,
        ) {
            CachePrimaryResult::Found(raw) => return Some(raw),
            CachePrimaryResult::Rejected => return None,
            CachePrimaryResult::NotFound => {}
        }
        if let Some(k) = ngram_static
            && let Some(part) = self.nc_static.get(&k)
            && let Some(raw) = cache_static_candidates(part, p_min, n_vocab, max_candidates)
        {
            return Some(raw);
        }
        None
    }

    fn raw_candidates_for_context(
        &self,
        context: &[u32],
        max_candidates: usize,
    ) -> Option<(RawCandidates, SpecType)> {
        for &ty in &self.cfg.types {
            let raw = match ty {
                SpecType::None => None,
                SpecType::Suffix => self.candidate_suffix(context, max_candidates),
                SpecType::NgramSimple => self.candidate_simple(context, max_candidates),
                SpecType::NgramMapK => self
                    .map_k
                    .as_ref()
                    .and_then(|m| {
                        m.candidate_distribution(
                            context,
                            self.cfg.draft_max,
                            self.cfg.n_vocab,
                            max_candidates,
                        )
                    }),
                SpecType::NgramMapK4v => self
                    .map_k4v
                    .as_ref()
                    .and_then(|m| {
                        m.candidate_distribution(
                            context,
                            self.cfg.draft_max,
                            self.cfg.n_vocab,
                            max_candidates,
                        )
                    }),
                SpecType::NgramMod => self
                    .mod_state
                    .as_ref()
                    .and_then(|m| self.candidate_mod(m, context, max_candidates)),
                SpecType::NgramCache => self.candidate_cache(context, max_candidates),
            };
            if let Some(raw) = raw {
                return Some((raw, ty));
            }
        }
        None
    }

    /// Scored next-token candidates for a full context (including the current anchor token as its
    /// final element). Immutable: never mutates `history`, ngram maps, mod table, or caches.
    pub fn candidate_set_for_context(
        &self,
        context: &[u32],
        max_candidates: usize,
    ) -> NgramCandidateSet {
        let fallback_meta = NgramCandidateMeta {
            source: self.source_id,
            kind: self.source_kind,
            spec_type: None,
            order: 0,
            matched_n: 0,
            confidence: 0.0,
            candidate_count: 0,
            max_candidates,
        };
        if context.is_empty() || !self.cfg.is_enabled() || max_candidates == 0 {
            return NgramCandidateSet { candidates: Vec::new(), meta: fallback_meta };
        }
        match self.raw_candidates_for_context(context, max_candidates) {
            None => NgramCandidateSet { candidates: Vec::new(), meta: fallback_meta },
            Some((raw, spec_type)) => {
                let candidates: Vec<Candidate> = raw
                    .pairs
                    .into_iter()
                    .map(|(token, prob)| Candidate { token, prob, source: self.source_id })
                    .collect();
                let meta = NgramCandidateMeta {
                    source: self.source_id,
                    kind: self.source_kind,
                    spec_type: Some(spec_type),
                    order: raw.order,
                    matched_n: raw.matched_n,
                    confidence: raw.confidence,
                    candidate_count: candidates.len(),
                    max_candidates,
                };
                NgramCandidateSet { candidates, meta }
            }
        }
    }

    /// Candidate set for tree/token path `prefix` appended to the drafter's immutable current
    /// history (prompt + accepted context). `candidate_set_for_context(&history + prefix)`.
    pub fn candidate_set(&self, prefix: &[u32], max_candidates: usize) -> NgramCandidateSet {
        let mut context = Vec::with_capacity(self.history.len() + prefix.len());
        context.extend_from_slice(&self.history);
        context.extend_from_slice(prefix);
        self.candidate_set_for_context(&context, max_candidates)
    }

    /// Candidate set for an explicit base context plus a tree path, without touching `self.history`.
    pub fn candidate_set_with_base(
        &self,
        base: &[u32],
        path: &[u32],
        max_candidates: usize,
    ) -> NgramCandidateSet {
        let mut context = Vec::with_capacity(base.len() + path.len());
        context.extend_from_slice(base);
        context.extend_from_slice(path);
        self.candidate_set_for_context(&context, max_candidates)
    }

    /// Convenience wrapper returning only the scored candidate list for an explicit full context.
    pub fn candidates_for_context(&self, context: &[u32], max_candidates: usize) -> Vec<Candidate> {
        self.candidate_set_for_context(context, max_candidates).candidates
    }

    /// Convenience wrapper returning only the scored candidate list for `history + prefix`.
    pub fn candidates(&self, prefix: &[u32], max_candidates: usize) -> Vec<Candidate> {
        self.candidate_set(prefix, max_candidates).candidates
    }

    fn flush_dynamic_context(&mut self) {
        if self.cfg.lookup_cache_dynamic.is_some() {
            if self.cache_size < self.history.len() {
                let nnew = self.history.len() - self.cache_size;
                ngram_cache_update(&mut self.nc_context, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX, &self.history, nnew);
                self.cache_size = self.history.len();
            }
            if !self.nc_context.is_empty() {
                ngram_cache_merge(&mut self.nc_dynamic, &self.nc_context);
            }
        }
    }

    pub fn reset(&mut self) {
        self.flush_dynamic_context();
        self.history.clear();
        self.nc_context.clear();
        self.cache_size = 0;
        self.last_used = None;
        self.last_draft_len = 0;
        self.last_matched_n = 0;
        self.short_cooldown = 0;
        self.cache_cap_cur = 0;
        self.cache_last_drafted = 0;
        if let Some(m) = &mut self.map_k {
            m.begin(&[]);
        }
        if let Some(m) = &mut self.map_k4v {
            m.begin(&[]);
        }
    }

    /// Initialize or replace history with `prompt` (called by `prefill` and `prefill_cached`).
    pub fn begin(&mut self, prompt: &[u32]) {
        if !prompt.starts_with(&self.history) {
            self.flush_dynamic_context();
            self.nc_context.clear();
            self.cache_size = 0;
        }
        self.history.clear();
        self.history.extend_from_slice(prompt);
        self.last_used = None;
        self.last_draft_len = 0;
        self.last_matched_n = 0;
        self.short_cooldown = 0;
        self.cache_cap_cur = 0;
        self.cache_last_drafted = 0;
        if let Some(m) = &mut self.map_k {
            m.begin(&self.history);
        }
        if let Some(m) = &mut self.map_k4v {
            m.begin(&self.history);
        }
        if let Some(m) = &mut self.mod_state {
            m.begin(&self.history);
        }
    }

    /// Like `draft`, also returning the matched prefix order (`0` for non-suffix drafters).
    pub fn draft_with_order(&mut self, sampled: u32, max_draft: usize) -> (Vec<u32>, usize) {
        let d = self.draft(sampled, max_draft);
        let n = if d.is_empty() { 0 } else { self.last_matched_n };
        (d, n)
    }

    /// Propose up to `max_draft` tokens following `sampled` (which is not yet in `self.history`).
    pub fn draft(&mut self, sampled: u32, max_draft: usize) -> Vec<u32> {
        let cap = max_draft.min(self.cfg.draft_max);
        self.last_used = None;
        self.last_draft_len = 0;
        self.last_matched_n = 0;
        self.cache_last_drafted = 0;
        if max_draft == 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        for &ty in &self.cfg.types {
            let (res, mn) = match ty {
                SpecType::None => (Vec::new(), 0),
                SpecType::Suffix => {
                    if self.short_cooldown == 0 { suffix_draft_with_order(&self.history, sampled, cap, &self.eos) } else { (Vec::new(), 0) }
                }
                SpecType::NgramSimple => {
                    let mut r = ngram_simple_draft_eos(&self.history, sampled, self.cfg.size_n, self.cfg.size_m, cap, &self.eos);
                    let mut mn = if r.is_empty() { 0 } else { self.cfg.size_n };
                    if r.is_empty() && self.short_cooldown == 0 {
                        if self.cfg.size_n > 6 {
                            r = ngram_simple_draft_eos(&self.history, sampled, 6, self.cfg.size_m, cap, &self.eos);
                            if !r.is_empty() { mn = 6; }
                        }
                        if r.is_empty() && self.cfg.size_n > 4 {
                            r = ngram_simple_draft_eos(&self.history, sampled, 4, self.cfg.size_m, cap.min(8), &self.eos);
                            if !r.is_empty() { mn = 4; }
                        }
                    }
                    (r, mn)
                }
                SpecType::NgramMapK => (self.map_k.as_mut().map_or_else(Vec::new, |m| m.draft(&self.history, sampled, cap)), 0),
                SpecType::NgramMapK4v => (self.map_k4v.as_mut().map_or_else(Vec::new, |m| m.draft(&self.history, sampled, cap)), 0),
                SpecType::NgramMod => {
                    let mod_cap = max_draft.min(self.cfg.mod_n_max);
                    (self.mod_state.as_mut().map_or_else(Vec::new, |m| m.draft(&self.history, sampled, mod_cap)), 0)
                }
                SpecType::NgramCache => {
                    let cache_max = self.cfg.cache_n_draft.max(1);
                    if self.cache_cap_cur == 0 { self.cache_cap_cur = 4.min(cache_max); }
                    let cache_cap = max_draft.min(cache_max).min(self.cache_cap_cur);
                    let mut inp = self.history.clone();
                    inp.push(sampled);
                    if self.cache_size < inp.len() {
                        let nnew = inp.len() - self.cache_size;
                        ngram_cache_update(&mut self.nc_context, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX, &inp, nnew);
                        self.cache_size = inp.len();
                    }
                    let exact = ngram_simple_draft_eos(&self.history, sampled, 6, self.cfg.size_m, cache_cap, &self.eos);
                    if !exact.is_empty() {
                        (exact, 6)
                    } else {
                        let eff_cap = if self.nc_static.is_empty() && self.nc_dynamic.is_empty() {
                            cache_cap.min(6)
                        } else {
                            cache_cap
                        };
                        (ngram_cache_draft_p_min(
                            &self.history,
                            sampled,
                            eff_cap,
                            self.cfg.cache_ngram_min,
                            LLAMA_NGRAM_MAX,
                            &self.nc_context,
                            &self.nc_dynamic,
                            &self.nc_static,
                            self.cfg.cache_p_min,
                        ), 0)
                    }
                }
            };
            if !res.is_empty() {
                self.last_used = Some(ty);
                self.last_matched_n = mn;
                out = res;
                break;
            }
        }
        if out.is_empty()
            && !self.cfg.types.contains(&SpecType::NgramCache)
            && (!self.nc_static.is_empty() || !self.nc_dynamic.is_empty())
        {
            let res = ngram_cache_draft_p_min(
                &self.history,
                sampled,
                cap,
                3,
                LLAMA_NGRAM_MAX,
                &NgramCacheMap::new(),
                &self.nc_dynamic,
                &self.nc_static,
                self.cfg.cache_p_min,
            );
            if !res.is_empty() {
                self.last_used = Some(SpecType::NgramCache);
                out = res;
            }
        }
        if let Some(pos) = out.iter().position(|t| self.eos.contains(t)) {
            out.truncate(pos + 1);
        }
        if self.cfg.n_vocab > 0 {
            if let Some(pos) = out.iter().position(|&t| (t as usize) >= self.cfg.n_vocab) {
                out.truncate(pos);
            }
        }
        self.last_draft_len = out.len();
        if self.last_used == Some(SpecType::NgramCache) {
            self.cache_last_drafted = out.len();
        }
        out
    }

    /// Record the tokens accepted in this step (`[sampled, accepted_drafts..]`) and notify the active drafter.
    pub fn accept(&mut self, accepted_tokens: &[u32]) {
        let n_accepted_drafts = accepted_tokens.len().saturating_sub(1);
        if self.short_cooldown > 0 {
            self.short_cooldown -= 1;
        }
        if self.last_draft_len > 0 && n_accepted_drafts == 0 && self.last_used != Some(SpecType::NgramCache) {
            self.short_cooldown = 8;
        }
        match self.last_used {
            Some(SpecType::NgramMapK) => {
                if let Some(m) = &mut self.map_k {
                    m.accept(n_accepted_drafts);
                }
            }
            Some(SpecType::NgramMapK4v) => {
                if let Some(m) = &mut self.map_k4v {
                    m.accept(n_accepted_drafts);
                }
            }
            Some(SpecType::NgramMod) => {
                if let Some(m) = &mut self.mod_state {
                    m.accept(n_accepted_drafts);
                }
            }
            Some(SpecType::NgramCache) => {
                let cap_max = self.cfg.cache_n_draft.max(1);
                let mut cap = if self.cache_cap_cur == 0 { 4.min(cap_max) } else { self.cache_cap_cur };
                let drafted = self.cache_last_drafted.max(1);
                if n_accepted_drafts * 2 >= drafted {
                    cap = (cap + 2).min(cap_max);
                } else if n_accepted_drafts == 0 {
                    cap = (cap / 2).max(2);
                }
                self.cache_cap_cur = cap;
            }
            _ => {}
        }
        self.history.extend_from_slice(accepted_tokens);
    }

    /// Persist the dynamic lookup cache to disk if configured.
    pub fn save_dynamic(&mut self) -> anyhow::Result<()> {
        self.flush_dynamic_context();
        let Some(path) = &self.cfg.lookup_cache_dynamic else {
            return Ok(());
        };
        if !self.nc_dynamic.is_empty() {
            ngram_cache_save(&self.nc_dynamic, path)?;
        }
        Ok(())
    }
}

impl Drop for NgramDrafter {
    fn drop(&mut self) {
        let _ = self.save_dynamic();
    }
}

/// [`DraftSource`] adapter over an immutable [`NgramDrafter`] snapshot for TreeGraft.
///
/// Prefix mapping: `DraftContext::prefix` is the root-to-parent tree path (excluding the tokenless
/// root). The adapter forms the effective full context as `base + anchor + prefix` (default base =
/// `drafter.history`, then appends `prefix`) and returns candidate tokens for the **next** token
/// after that prefix. The caller attaches each returned `Candidate.token` as a child of
/// `ctx.parent`; tokens are already scored/ordered deterministically and are capped by
/// `max_candidates` (set from `GraftConfig::top_m` via [`Self::for_config`] when desired).
///
/// Small-drafter "newly generated only": call [`Self::set_newly_generated`],
/// [`Self::update_from_tree`], or [`Self::update_from_tree_visited`] to restrict expansion to
/// newly generated/unvisited tree nodes. When enabled, candidates for any other parent (including
/// nodes revisited by a middle drafter, i.e. `visited_by` containing another source) are empty.
pub struct NgramDraftSource<'a> {
    drafter: &'a NgramDrafter,
    id: SourceId,
    kind: DraftSourceKind,
    base_context: Option<&'a [u32]>,
    anchor: Option<u32>,
    max_candidates: usize,
    newly_generated_only: bool,
    allowed_parents: Option<BTreeSet<NodeId>>,
    excluded_parents: BTreeSet<NodeId>,
    last_result: Option<NgramCandidateSet>,
}

impl<'a> NgramDraftSource<'a> {
    pub fn new(drafter: &'a NgramDrafter) -> Self {
        Self {
            drafter,
            id: drafter.source_id(),
            kind: DraftSourceKind::Small,
            base_context: None,
            anchor: None,
            max_candidates: NGRAM_DEFAULT_MAX_CANDIDATES,
            newly_generated_only: false,
            allowed_parents: None,
            excluded_parents: BTreeSet::new(),
            last_result: None,
        }
    }

    pub fn from_drafter(drafter: &'a NgramDrafter) -> Self {
        Self::new(drafter)
    }

    pub fn for_config(drafter: &'a NgramDrafter, config: &GraftConfig) -> Self {
        Self::new(drafter).with_max_candidates(config.top_m)
    }

    pub fn from_tree(
        drafter: &'a NgramDrafter,
        tree: &DraftTree,
        newly_generated: &[NodeId],
    ) -> Self {
        let mut src = Self::new(drafter);
        src.update_from_tree(tree, newly_generated);
        src
    }

    pub fn from_tree_visited(drafter: &'a NgramDrafter, tree: &DraftTree) -> Self {
        let mut src = Self::new(drafter);
        src.update_from_tree_visited(tree);
        src
    }

    pub fn with_id(mut self, id: SourceId) -> Self {
        self.id = id;
        self
    }

    pub fn with_kind(mut self, kind: DraftSourceKind) -> Self {
        self.kind = kind;
        self
    }

    pub fn with_id_kind(mut self, id: SourceId, kind: DraftSourceKind) -> Self {
        self.id = id;
        self.kind = kind;
        self
    }

    /// Override the base context used before appending the tree path (default: drafter history).
    pub fn with_context(mut self, base: &'a [u32]) -> Self {
        self.base_context = Some(base);
        self
    }

    pub fn with_base_context(self, base: &'a [u32]) -> Self {
        self.with_context(base)
    }

    /// Append an explicit current/sampled anchor token after the base context (for callers whose
    /// drafter history does not yet include the token being expanded).
    pub fn with_anchor(mut self, anchor: u32) -> Self {
        self.anchor = Some(anchor);
        self
    }

    pub fn with_max_candidates(mut self, max_candidates: usize) -> Self {
        self.max_candidates = max_candidates;
        self
    }

    pub fn with_top_m(self, top_m: usize) -> Self {
        self.with_max_candidates(top_m)
    }

    pub fn with_newly_generated_only(mut self, only: bool) -> Self {
        self.newly_generated_only = only;
        self
    }

    pub fn set_context(&mut self, base: Option<&'a [u32]>) {
        self.base_context = base;
    }

    pub fn set_anchor(&mut self, anchor: Option<u32>) {
        self.anchor = anchor;
    }

    pub fn set_max_candidates(&mut self, max_candidates: usize) {
        self.max_candidates = max_candidates;
    }

    pub fn set_top_m(&mut self, top_m: usize) {
        self.max_candidates = top_m;
    }

    pub fn set_newly_generated_only(&mut self, only: bool) {
        self.newly_generated_only = only;
    }

    pub fn set_newly_generated(&mut self, nodes: &[NodeId]) {
        self.newly_generated_only = true;
        self.allowed_parents = Some(nodes.iter().copied().collect());
    }

    pub fn update_newly_generated(&mut self, nodes: &[NodeId]) {
        self.set_newly_generated(nodes);
    }

    pub fn set_allowed_parents(&mut self, nodes: &[NodeId]) {
        self.set_newly_generated(nodes);
    }

    pub fn clear_newly_generated(&mut self) {
        self.newly_generated_only = false;
        self.allowed_parents = None;
        self.excluded_parents.clear();
    }

    pub fn clear_allowed_parents(&mut self) {
        self.allowed_parents = None;
        self.excluded_parents.clear();
    }

    /// Update the allowed-parent filter from a tree and the newly generated node list. Nodes that
    /// are invalid, already expanded by this source, or visited by another source (middle-drafter
    /// revisited positions) are excluded even if present in `newly_generated`.
    pub fn update_from_tree(&mut self, tree: &DraftTree, newly_generated: &[NodeId]) -> usize {
        let mut allowed = BTreeSet::new();
        for &id in newly_generated {
            if (id as usize) >= tree.len() {
                continue;
            }
            if tree.is_expanded_by(id, self.id) {
                continue;
            }
            let revisited_by_other = tree
                .get(id)
                .is_some_and(|n| n.visited_by.iter().any(|&s| s != self.id));
            if revisited_by_other {
                continue;
            }
            allowed.insert(id);
        }
        self.newly_generated_only = true;
        let len = allowed.len();
        self.allowed_parents = Some(allowed);
        len
    }

    /// Update the allowed-parent filter directly from tree visitation state: allow every node that
    /// this source has not expanded and that has not been visited by another source. Middle
    /// graft/standard expansions mark revisited positions with the middle source id and are thus
    /// excluded, while newly attached unvisited children remain allowed.
    pub fn update_from_tree_visited(&mut self, tree: &DraftTree) -> usize {
        let mut allowed = BTreeSet::new();
        for id in 0..tree.len() as NodeId {
            if tree.is_expanded_by(id, self.id) {
                continue;
            }
            let revisited_by_other = tree
                .get(id)
                .is_some_and(|n| n.visited_by.iter().any(|&s| s != self.id));
            if revisited_by_other {
                continue;
            }
            allowed.insert(id);
        }
        self.newly_generated_only = true;
        let len = allowed.len();
        self.allowed_parents = Some(allowed);
        len
    }

    pub fn exclude_parent(&mut self, node: NodeId) {
        self.excluded_parents.insert(node);
    }

    pub fn include_parent(&mut self, node: NodeId) {
        self.excluded_parents.remove(&node);
    }

    pub fn id(&self) -> SourceId {
        self.id
    }

    pub fn kind(&self) -> DraftSourceKind {
        self.kind
    }

    pub fn max_candidates(&self) -> usize {
        self.max_candidates
    }

    pub fn is_newly_generated_only(&self) -> bool {
        self.newly_generated_only
    }

    pub fn allowed_parents(&self) -> Option<&BTreeSet<NodeId>> {
        self.allowed_parents.as_ref()
    }

    pub fn is_allowed_parent(&self, parent: NodeId) -> bool {
        if self.excluded_parents.contains(&parent) {
            return false;
        }
        if self.newly_generated_only
            && let Some(allowed) = &self.allowed_parents
        {
            return allowed.contains(&parent);
        }
        true
    }

    pub fn last_candidate_set(&self) -> Option<&NgramCandidateSet> {
        self.last_result.as_ref()
    }

    pub fn last_meta(&self) -> Option<&NgramCandidateMeta> {
        self.last_result.as_ref().map(|s| &s.meta)
    }

    pub fn last_order(&self) -> usize {
        self.last_result.as_ref().map_or(0, |s| s.meta.order)
    }

    pub fn last_matched_n(&self) -> usize {
        self.last_result.as_ref().map_or(0, |s| s.meta.matched_n)
    }

    fn effective_context(&self, path: &[u32]) -> Vec<u32> {
        let base = self.base_context.unwrap_or(&self.drafter.history);
        let mut context = Vec::with_capacity(base.len() + path.len() + usize::from(self.anchor.is_some()));
        context.extend_from_slice(base);
        if let Some(anchor) = self.anchor {
            context.push(anchor);
        }
        context.extend_from_slice(path);
        context
    }
}

impl<'a> From<&'a NgramDrafter> for NgramDraftSource<'a> {
    fn from(drafter: &'a NgramDrafter) -> Self {
        Self::new(drafter)
    }
}

impl DraftSource for NgramDraftSource<'_> {
    fn id(&self) -> SourceId {
        self.id
    }

    fn kind(&self) -> DraftSourceKind {
        self.kind
    }

    fn candidates(&mut self, ctx: &DraftContext<'_>) -> Vec<Candidate> {
        if !self.is_allowed_parent(ctx.parent) {
            self.last_result = None;
            return Vec::new();
        }
        let context = self.effective_context(ctx.prefix);
        let mut set = self
            .drafter
            .candidate_set_for_context(&context, self.max_candidates);
        set.meta.source = self.id;
        set.meta.kind = self.kind;
        set.meta.max_candidates = self.max_candidates;
        for cand in &mut set.candidates {
            cand.source = self.id;
        }
        let out = set.candidates.clone();
        self.last_result = Some(set);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ngram_simple_finds_exact_match_and_respects_draft_max() {
        // Build a 100-token sequence with a repeated 30-token block.
        let mut tokens: Vec<u32> = (1..=80).collect();
        // Repeat tokens 20..32 (12 tokens) at the end: 20..31 in history, 31 as `sampled`.
        tokens.extend(20..31);
        let draft = ngram_simple_draft(&tokens, 31, 12, 48, 16);
        assert_eq!(draft, (32..48).collect::<Vec<u32>>());
    }

    #[test]
    fn ngram_map_k_and_k4v_draft_and_adapt_acceptance() {
        let mut tokens: Vec<u32> = (1..=100).collect();
        tokens.extend(10..21);
        let mut map = NgramMap::new(12, 16, true, 1);
        map.begin(&tokens);
        let d1 = map.draft(&tokens, 21, 16);
        assert_eq!(d1, (22..38).collect::<Vec<u32>>());
        map.accept(5);
        let d2 = map.draft(&tokens, 21, 16);
        assert_eq!(d2.len(), 5);
    }

    #[test]
    fn ngram_mod_hashes_and_drafts_long_sequences() {
        let mut mod_drafter = NgramMod::new(8, 2, 16);
        let prompt: Vec<u32> = (100..200).collect();
        mod_drafter.begin(&prompt);
        let mut ctx = prompt.clone();
        ctx.extend_from_slice(&prompt[10..17]);
        let draft = mod_drafter.draft(&ctx, prompt[17], 12);
        assert_eq!(draft, prompt[18..30].to_vec());
    }

    #[test]
    fn ngram_cache_seed_tokens_indexes_and_caps() {
        let mut cache = NgramCacheMap::new();
        let seq = [10u32, 20, 30, 10, 20, 30, 10, 20, 40];
        assert_eq!(ngram_cache_seed_tokens(&mut cache, &seq, 0), seq.len());
        let key = NgramKey::from_slice(&[10, 20, 30]);
        assert_eq!(cache.get(&key).and_then(|p| p.get(&10)), Some(&2));
        assert_eq!(cache.get(&NgramKey::from_slice(&[30, 10, 20])).and_then(|p| p.get(&40)), Some(&1));
        let mut capped = NgramCacheMap::new();
        assert_eq!(ngram_cache_seed_tokens(&mut capped, &seq, 3), 3);
        assert!(capped.get(&key).is_none());
    }

    #[test]
    #[ignore]
    fn ngram_cache_preseed_teacher_forced_eval() {
        // Teacher-forced draft-acceptance eval: walk held-out eval tokens through an
        // NgramCache drafter (seeded vs unseeded static lookup) and measure acceptance.
        // Env: RS_REAL_GGUF overrides the tokenizer GGUF (default: workspace model).
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let gguf_path = std::env::var_os("RS_REAL_GGUF").map(std::path::PathBuf::from)
            .unwrap_or_else(|| root.join("../Qwen4-35B-A3B-Q4_0.gguf"));
        let g = crate::gguf::Gguf::open(&gguf_path).unwrap();
        let tok = crate::tokenizer::Tokenizer::from_gguf(&g).unwrap();
        let eval_path = root.join("src/ngram.rs");
        let eval_text = std::fs::read_to_string(&eval_path).unwrap();
        let eval = tok.encode(&eval_text).unwrap();
        let run = |seed_paths: &[std::path::PathBuf]| -> (usize, usize, usize, usize) {
            let cfg = NgramConfig {
                types: vec![SpecType::NgramCache],
                draft_max: 16,
                cache_n_draft: 16,
                cache_p_min: 0.5,
                seed_paths: seed_paths.to_vec(),
                seed_max_tokens: 4_000_000,
                ..Default::default()
            };
            let mut d = NgramDrafter::new(cfg, Some(&tok)).unwrap();
            let warm = 512.min(eval.len().saturating_sub(2));
            d.begin(&eval[..warm]);
            let mut pos = warm; // sampled = eval[pos], history = eval[..pos]
            let (mut verifies, mut proposed, mut accepted) = (0usize, 0usize, 0usize);
            while pos + 1 < eval.len() {
                let sampled = eval[pos];
                let draft = d.draft(sampled, 16);
                let mut k = 0usize;
                while k < draft.len() && pos + 1 + k < eval.len() && draft[k] == eval[pos + 1 + k] {
                    k += 1;
                }
                verifies += 1;
                proposed += draft.len();
                accepted += k;
                let mut committed = Vec::with_capacity(1 + k);
                committed.push(sampled);
                committed.extend_from_slice(&draft[..k]);
                d.accept(&committed);
                pos += 1 + k;
            }
            (verifies, proposed, accepted, pos)
        };
        let other = vec![root.join("src/klsb/ent.rs"), root.join("src/klsb/packed.rs")];
        for (label, seeds) in [
            ("unseeded", Vec::new()),
            ("seed_other", other),
            ("seed_self_upper", vec![eval_path.clone()]),
        ] {
            let (v, p, a, toks) = run(&seeds);
            println!(
                "preseed_eval {label}: verifies={v} tokens={toks} tokens/verify={:.3} accepted={a}/{p} ({:.1}%)",
                toks as f64 / v.max(1) as f64,
                100.0 * a as f64 / p.max(1) as f64
            );
        }
    }

    #[test]
    fn ngram_cache_prune_and_cap() {
        let mut c = NgramCacheMap::new();
        ngram_cache_update(&mut c, 1, 4, &[10, 20, 30, 10, 20, 30, 10, 20, 40], 9);
        let before = c.len();
        let removed = ngram_cache_prune_min_count(&mut c, 2);
        assert!(removed > 0 && c.len() < before);
        assert!(c.values().all(|p| p.values().sum::<i32>() >= 2));
        assert_eq!(ngram_cache_prune_min_count(&mut c, 1), 0);
        let removed2 = ngram_cache_cap_entries(&mut c, 2);
        assert_eq!(c.len(), 2);
        assert!(removed2 > 0);
        assert_eq!(ngram_cache_cap_entries(&mut c, 0), 0);
    }

    #[test]
    fn ngram_cache_roundtrip_and_draft() {
        let mut cache = NgramCacheMap::new();
        let seq = vec![10u32, 20, 30, 40, 50, 10, 20, 30, 40, 50, 10, 20, 30, 40, 50];
        ngram_cache_update(&mut cache, 1, 4, &seq, seq.len());
        let tmp = std::env::temp_dir().join("strata_test_ngram_cache.bin");
        ngram_cache_save(&cache, &tmp).unwrap();
        let loaded = ngram_cache_load(&tmp, None).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(cache.len(), loaded.len());
        let draft = ngram_cache_draft(&[10, 20], 30, 4, 1, 4, &loaded, &NgramCacheMap::new(), &NgramCacheMap::new());
        assert_eq!(draft, vec![40, 50, 10, 20]);
    }

    #[test]
    fn test_ngram_cache_draft_short_history() {
        let empty = NgramCacheMap::new();
        let draft = ngram_cache_draft(&[], 42, 4, 1, 4, &empty, &empty, &empty);
        assert!(draft.is_empty());
        let mut c = NgramCacheMap::new();
        ngram_cache_update(&mut c, 1, 4, &[], 1);
        ngram_cache_update(&mut c, 1, 4, &[42], 1);
        assert!(c.is_empty());
    }

    #[test]
    fn test_ngram_cache_vocab_filter() {
        let mut cache = NgramCacheMap::new();
        // Token ID 231622 comes from a 248320-vocab model; target is 151936-vocab Qwen3-30B-A3B.
        let cross_seq = vec![10u32, 20, 231_622, 10, 20, 231_622, 10, 20, 231_622];
        ngram_cache_update(&mut cache, 1, 4, &cross_seq, cross_seq.len());
        let valid_seq = vec![10u32, 20, 30, 10, 20, 30, 10, 20, 30];
        ngram_cache_update(&mut cache, 1, 4, &valid_seq, valid_seq.len());
        let tmp = std::env::temp_dir().join("strata_test_ngram_vocab_filter.bin");
        ngram_cache_save(&cache, &tmp).unwrap();
        let cfg = NgramConfig {
            types: vec![SpecType::NgramCache],
            n_vocab: 151_936,
            lookup_cache_static: Some(tmp.clone()),
            ..Default::default()
        };
        let mut drafter = NgramDrafter::new(cfg, None).unwrap();
        let _ = std::fs::remove_file(&tmp);
        drafter.begin(&[10]);
        let drafted = drafter.draft(20, 8);
        assert!(drafted.iter().all(|&t| (t as usize) < 151_936));
        assert_eq!(drafted.first().copied(), Some(30));
    }

    #[test]
    fn test_ngram_cache_try_draft_primary_indexes_by_ngram_len() {
        let mut cache = NgramCacheMap::new();
        // Single occurrence of [10, 20, 30] -> 40. With nmin=2, a 3-token context key must consult
        // DRAFT_MIN_SAMPLE_SIZE_LAX[2] (= 1), not index [1] (= 2).
        let seq = vec![10u32, 20, 30, 40];
        ngram_cache_update(&mut cache, 2, 4, &seq, seq.len());
        let draft = ngram_cache_draft(&[10, 20], 30, 2, 2, 4, &cache, &NgramCacheMap::new(), &NgramCacheMap::new());
        assert_eq!(draft, vec![40]);
    }

    fn insert_cache_part(cache: &mut NgramCacheMap, key: &[u32], part: &[(u32, i32)]) {
        cache.insert(NgramKey::from_slice(key), part.iter().copied().collect());
    }

    #[test]
    fn ngram_cache_confidence_truncates_low_confidence_branch() {
        let mut context = NgramCacheMap::new();
        insert_cache_part(&mut context, &[2, 3, 4, 5], &[(6, 3), (7, 1)]);
        insert_cache_part(&mut context, &[3, 4, 5, 6], &[(8, 2), (9, 1), (10, 1)]);
        insert_cache_part(&mut context, &[4, 5, 6, 8], &[(10, 10)]);
        let empty = NgramCacheMap::new();
        let p_min = 0.6;
        let truncated = ngram_cache_draft_p_min(&[1, 2, 3, 4], 5, 8, 1, 4, &context, &empty, &empty, p_min);
        assert_eq!(truncated, vec![6], "conf 0.75 passes, conf 0.5 stops before token 8");
        let continued = ngram_cache_draft_p_min(&[1, 2, 3, 4], 5, 8, 1, 4, &context, &empty, &empty, 0.5);
        assert_eq!(continued, vec![6, 8, 10], "conf 0.5 is not below p_min 0.5");
        let unlimited = ngram_cache_draft_p_min(&[1, 2, 3, 4], 5, 8, 1, 4, &context, &empty, &empty, 0.0);
        assert_eq!(unlimited, vec![6, 8, 10]);
    }

    #[test]
    fn ngram_cache_context_unigram_matches_when_ngram_min_is_one() {
        let mut context = NgramCacheMap::new();
        insert_cache_part(&mut context, &[20], &[(30, 3), (31, 1)]);
        let empty = NgramCacheMap::new();
        let draft = ngram_cache_draft_p_min(&[10], 20, 4, 1, 4, &context, &empty, &empty, 0.5);
        assert_eq!(draft, vec![30]);
        let draft_min2 = ngram_cache_draft_p_min(&[10], 20, 4, 2, 4, &context, &empty, &empty, 0.0);
        assert!(draft_min2.is_empty());
    }

    #[test]
    fn ngram_mod_uses_independent_n_max_not_draft_max() {
        let prompt: Vec<u32> = (100..200).collect();
        let cfg = NgramConfig {
            types: vec![SpecType::NgramMod],
            draft_max: 4,
            mod_n_match: 8,
            mod_n_min: 2,
            mod_n_max: 12,
            ..Default::default()
        };
        let mut drafter = NgramDrafter::new(cfg, None).unwrap();
        drafter.begin(&prompt);
        let mut ctx = prompt.clone();
        ctx.extend_from_slice(&prompt[10..17]);
        drafter.history = ctx;
        let draft = drafter.draft(prompt[17], 12);
        assert_eq!(draft, prompt[18..30].to_vec());
    }

    #[test]
    fn ngram_cache_aimd_grows_caps_and_halves_on_zero_accept() {
        let mut context = NgramCacheMap::new();
        for t in 4u32..40 {
            let key = [t - 3, t - 2, t - 1, t];
            insert_cache_part(&mut context, &key, &[(t + 1, 1)]);
        }
        let cfg = NgramConfig {
            types: vec![SpecType::NgramCache],
            draft_max: 16,
            cache_n_draft: 16,
            cache_p_min: 0.0,
            cache_ngram_min: 1,
            ..Default::default()
        };
        let mut drafter = NgramDrafter::new(cfg, None).unwrap();
        drafter.nc_context = context;
        drafter.cache_size = 4;
        drafter.begin(&[1, 2, 3]);
        let first = drafter.draft(4, 16);
        assert_eq!(first, vec![5, 6, 7, 8]);
        assert_eq!(drafter.cache_cap_cur, 4);
        assert_eq!(drafter.cache_last_drafted, 4);
        assert_eq!(drafter.last_used, Some(SpecType::NgramCache));
        drafter.accept(&[4, 5, 6, 7, 8]);
        assert_eq!(drafter.cache_cap_cur, 6);
        assert_eq!(drafter.short_cooldown, 0, "ngram-cache uses AIMD, not the cooldown");
        let second = drafter.draft(9, 16);
        assert_eq!(second, vec![10, 11, 12, 13, 14, 15]);
        assert_eq!(drafter.cache_last_drafted, 6);
        drafter.accept(&[9]);
        assert_eq!(drafter.cache_cap_cur, 3, "zero accepts halve the chain cap");
        assert_eq!(drafter.short_cooldown, 0, "zero accepts on ngram-cache do not set cooldown");
        drafter.cache_last_drafted = 4;
        drafter.accept(&[9]);
        assert_eq!(drafter.cache_cap_cur, 2, "halving floors at 2");
        drafter.cache_last_drafted = 4;
        drafter.accept(&[9]);
        assert_eq!(drafter.cache_cap_cur, 2);
    }

    fn repeated_tail_corpus() -> Vec<u32> {
        let mut history: Vec<u32> = (100..=159).collect();
        history.extend_from_slice(&[10, 11, 12, 13, 50, 51, 52, 53, 10, 11, 12]);
        history
    }

    fn assert_normalized(cands: &[Candidate]) {
        let sum: f32 = cands.iter().map(|c| c.prob).sum();
        assert!(!cands.is_empty());
        assert!((sum - 1.0).abs() < 1e-4, "probabilities not normalized: {sum}");
        for pair in cands.windows(2) {
            assert!(
                pair[0].prob > pair[1].prob
                    || ((pair[0].prob - pair[1].prob).abs() < 1e-9 && pair[0].token < pair[1].token),
                "candidates not deterministically ordered: {cands:?}"
            );
        }
    }

    #[test]
    fn ngram_simple_candidates_match_linear_and_are_immutable() {
        let history = repeated_tail_corpus();
        let cfg = NgramConfig {
            types: vec![SpecType::NgramSimple],
            draft_max: 8,
            size_n: 4,
            size_m: 8,
            ..Default::default()
        };
        let mut drafter = NgramDrafter::new(cfg, None).unwrap();
        drafter.begin(&history);
        let before_history = drafter.history.clone();
        let before_used = drafter.last_used;

        let set = drafter.candidate_set(&[13], 4);
        assert_eq!(drafter.history, before_history, "candidate query mutated history");
        assert_eq!(drafter.last_used, before_used, "candidate query mutated state");
        assert_eq!(set.meta.source, NGRAM_DEFAULT_SOURCE_ID);
        assert_eq!(set.meta.kind, DraftSourceKind::Small);
        assert_eq!(set.meta.spec_type, Some(SpecType::NgramSimple));
        assert_eq!(set.meta.order, 4);
        assert_eq!(set.meta.matched_n, 4);
        assert_eq!(set.candidates[0].token, 50);
        assert_normalized(&set.candidates);

        let repeat = drafter.candidates(&[13], 4);
        assert_eq!(repeat, set.candidates, "candidate query must be deterministic");
        let linear = drafter.draft(13, 8);
        assert_eq!(linear.first().copied(), Some(50));
        assert_eq!(Some(set.candidates[0].token), linear.first().copied());
        assert_eq!(drafter.last_used, Some(SpecType::NgramSimple));
    }

    #[test]
    fn ngram_suffix_candidates_match_linear_order() {
        let history = repeated_tail_corpus();
        let cfg = NgramConfig {
            types: vec![SpecType::Suffix],
            draft_max: 8,
            size_n: 4,
            size_m: 8,
            ..Default::default()
        };
        let mut drafter = NgramDrafter::new(cfg, None).unwrap();
        drafter.begin(&history);
        let set = drafter.candidate_set(&[13], 4);
        assert_eq!(set.meta.spec_type, Some(SpecType::Suffix));
        assert_eq!(set.meta.order, 4);
        assert_eq!(set.meta.matched_n, 4);
        assert_eq!(set.candidates[0].token, 50);
        assert_normalized(&set.candidates);
        let (linear, order) = drafter.draft_with_order(13, 8);
        assert_eq!(order, 4);
        assert_eq!(linear.first().copied(), Some(set.candidates[0].token));
    }

    #[test]
    fn ngram_map_candidates_match_linear_and_do_not_mutate() {
        let history = repeated_tail_corpus();
        for ty in [SpecType::NgramMapK, SpecType::NgramMapK4v] {
            let cfg = NgramConfig {
                types: vec![ty],
                draft_max: 8,
                size_n: 4,
                size_m: 4,
                min_hits: 1,
                ..Default::default()
            };
            let mut drafter = NgramDrafter::new(cfg, None).unwrap();
            drafter.begin(&history);
            let before_keys = drafter.map_k.as_ref().map_or(0, |m| m.keys.len());
            let before_k4v_keys = drafter.map_k4v.as_ref().map_or(0, |m| m.keys.len());
            let before_last = drafter.last_used;

            let first = drafter.candidate_set(&[13], 4);
            let second = drafter.candidates(&[13], 4);
            assert_eq!(first.candidates, second);
            assert_eq!(first.meta.spec_type, Some(ty));
            assert_eq!(first.meta.order, 4);
            assert_eq!(first.meta.matched_n, 4);
            assert_eq!(first.candidates[0].token, 50);
            assert_normalized(&first.candidates);
            assert_eq!(drafter.map_k.as_ref().map_or(0, |m| m.keys.len()), before_keys);
            assert_eq!(drafter.map_k4v.as_ref().map_or(0, |m| m.keys.len()), before_k4v_keys);
            assert_eq!(drafter.map_k.as_ref().map_or(0, |m| m.key_map_last_idx), 0);
            assert_eq!(drafter.map_k4v.as_ref().map_or(0, |m| m.key_map_last_idx), 0);
            assert_eq!(drafter.last_used, before_last);

            let linear = drafter.draft(13, 8);
            assert_eq!(linear.first().copied(), Some(50));
            assert_eq!(linear.first().copied(), Some(first.candidates[0].token));
            assert_eq!(drafter.last_used, Some(ty));
        }
    }

    #[test]
    fn ngram_mod_candidates_match_linear_and_respect_match_order() {
        let prompt: Vec<u32> = (100..200).collect();
        let cfg = NgramConfig {
            types: vec![SpecType::NgramMod],
            draft_max: 8,
            mod_n_match: 4,
            mod_n_min: 2,
            mod_n_max: 8,
            ..Default::default()
        };
        let mut drafter = NgramDrafter::new(cfg, None).unwrap();
        drafter.begin(&prompt);
        let before_history = drafter.history.clone();
        let path = &prompt[10..14];
        let set = drafter.candidate_set(path, 4);
        assert_eq!(drafter.history, before_history, "mod candidate query mutated history");
        assert_eq!(set.meta.spec_type, Some(SpecType::NgramMod));
        assert_eq!(set.meta.order, 4);
        assert_eq!(set.meta.matched_n, 4);
        assert_eq!(set.candidates.len(), 1);
        assert_eq!(set.candidates[0].token, prompt[14]);
        assert_normalized(&set.candidates);

        drafter.history.extend_from_slice(&path[..3]);
        let linear = drafter.draft(prompt[13], 8);
        assert_eq!(linear.first().copied(), Some(prompt[14]));
        assert_eq!(linear.first().copied(), Some(set.candidates[0].token));
    }

    fn cache_drafter_for_test(p_min: f32, draft_max: usize) -> NgramDrafter {
        let cfg = NgramConfig {
            types: vec![SpecType::NgramCache],
            draft_max,
            size_m: 8,
            cache_n_draft: 8,
            cache_p_min: p_min,
            cache_ngram_min: 1,
            ..Default::default()
        };
        let drafter = NgramDrafter::new(cfg, None).unwrap();
        let mut drafter = drafter;
        let mut static_cache = NgramCacheMap::new();
        insert_cache_part(&mut static_cache, &[3, 4], &[(5, 3), (6, 1)]);
        drafter.nc_static = static_cache;
        drafter
    }

    #[test]
    fn ngram_cache_candidates_match_linear_scores_and_respect_p_min() {
        let mut drafter = cache_drafter_for_test(0.5, 8);
        drafter.history = vec![1, 2, 3];
        drafter.cache_size = 0;
        let before_history = drafter.history.clone();
        let before_cache_size = drafter.cache_size;
        let before_context_len = drafter.nc_context.len();
        let before_static_len = drafter.nc_static.len();
        let before_cap = drafter.cache_cap_cur;
        let before_last = drafter.last_used;

        let set = drafter.candidate_set(&[4], 4);
        assert_eq!(set.meta.spec_type, Some(SpecType::NgramCache));
        assert_eq!(set.meta.order, 2);
        assert_eq!(set.meta.matched_n, 2);
        assert!((set.meta.confidence - 0.75).abs() < 1e-6);
        assert_eq!(set.candidates.len(), 2);
        assert_eq!(set.candidates[0].token, 5);
        assert!((set.candidates[0].prob - 0.75).abs() < 1e-6);
        assert_eq!(set.candidates[1].token, 6);
        assert!((set.candidates[1].prob - 0.25).abs() < 1e-6);
        assert_normalized(&set.candidates);
        assert_eq!(drafter.history, before_history);
        assert_eq!(drafter.cache_size, before_cache_size);
        assert_eq!(drafter.nc_context.len(), before_context_len);
        assert_eq!(drafter.nc_static.len(), before_static_len);
        assert_eq!(drafter.cache_cap_cur, before_cap);
        assert_eq!(drafter.last_used, before_last);

        let top_one = drafter.candidates(&[4], 1);
        assert_eq!(top_one.len(), 1);
        assert_eq!(top_one[0].token, 5);
        assert!((top_one[0].prob - 1.0).abs() < 1e-6);

        let linear = drafter.draft(4, 8);
        assert_eq!(linear.first().copied(), Some(5));
        assert_eq!(linear.first().copied(), Some(set.candidates[0].token));
        assert_eq!(drafter.last_used, Some(SpecType::NgramCache));

        // p_min still gates the cache lookup: confidence 0.75 < 0.8 rejects the candidate.
        let mut strict = cache_drafter_for_test(0.8, 8);
        strict.history = vec![1, 2, 3];
        strict.cache_size = 0;
        assert!(strict.candidates(&[4], 4).is_empty());
        assert!(strict.draft(4, 8).is_empty());

        // Adaptive cache cap zero starts at min(4, cache_n_draft), still producing candidates.
        let mut adapt = cache_drafter_for_test(0.5, 8);
        adapt.history = vec![1, 2, 3];
        adapt.cache_size = 0;
        adapt.cache_cap_cur = 0;
        assert_eq!(adapt.candidates(&[4], 4)[0].token, 5);
        assert_eq!(adapt.cache_cap_cur, 0, "immutable query must not update AIMD cap");
    }

    #[test]
    fn ngram_candidate_vocab_filter_and_adapter_metadata_top_m() {
        let history = repeated_tail_corpus();
        let cfg = NgramConfig {
            types: vec![SpecType::NgramSimple],
            draft_max: 8,
            size_n: 4,
            size_m: 8,
            n_vocab: 50,
            ..Default::default()
        };
        let mut drafter = NgramDrafter::new(cfg, None).unwrap();
        drafter.begin(&history);
        assert!(drafter.candidates(&[13], 4).is_empty(), "OOV top token must be rejected");

        // Adapter caps a multi-candidate cache distribution to top-m and uses its own source id/kind.
        let fast = cache_drafter_for_test(0.5, 8);
        let ctx = [1u32, 2, 3, 4];
        let mut src = NgramDraftSource::new(&fast)
            .with_context(&ctx)
            .with_id_kind(7, DraftSourceKind::Small)
            .with_top_m(1);
        let cands = src.candidates(&DraftContext {
            prefix: &[],
            parent: 0,
            depth: 0,
            step: 0,
        });
        assert_eq!(cands.len(), 1);
        assert_eq!(cands[0].token, 5);
        assert_eq!(cands[0].source, 7);
        let meta = src.last_meta().unwrap();
        assert_eq!(meta.source, 7);
        assert_eq!(meta.kind, DraftSourceKind::Small);
        assert_eq!(meta.spec_type, Some(SpecType::NgramCache));
        assert_eq!(meta.max_candidates, 1);
        assert_eq!(src.last_order(), 2);
        assert_eq!(src.last_matched_n(), 2);
    }
}

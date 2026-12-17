//! CPU/CLI helpers for TreeGraft and SoloSpec tree speculation.
//!
//! Backend-independent: builds a root-inclusive verification layout from the n-gram draft source,
//! resolves/validates the CLI tree options, carries tree statistics and applies EOS/token-cap
//! truncation to verified tree paths. The exact CPU forward/commit oracle lives in `crate::model`.

use crate::ngram::{NgramDrafter, NgramDraftSource};
use crate::ops::{self, Sampler, TreeSamplingIneligibility, TreeSamplingParams};
use crate::spec_tree::{
    self, Candidate, DraftContext, DraftSource, DraftSourceKind, GraftConfig, SourceId, TreeError,
    TreeGraftSession, TreeSignals, TreeVerificationLayout,
};
use anyhow::{bail, Context};
use std::path::Path;

/// Default root-inclusive verification rows (`root + 31`).
pub const DEFAULT_TREE_WIDTH: usize = 32;
/// Default SoloSpec LiteTree K.
pub const DEFAULT_TREE_K: usize = 20;
/// Default SoloSpec verifier carry top-k rows.
pub const DEFAULT_CARRY_TOPK: usize = 8;
/// Default TreeGraft Top-W positions expanded per step.
pub const DEFAULT_TREE_TOP_W: usize = 8;
/// Default TreeGraft Top-M children attached per expanded position.
pub const DEFAULT_TREE_TOP_M: usize = 4;
/// Default maximum tree depth when no tighter verification budget is given.
pub const DEFAULT_TREE_MAX_DEPTH: u32 = 16;
/// CPU tree oracle capacity: root-inclusive verification rows.
pub const CPU_TREE_MAX_ROWS: usize = 64;

/// Raw tree flags before validation/resolution.
#[derive(Clone, Debug)]
pub struct TreeOptionInput {
    pub width: usize,
    pub k: usize,
    pub branch_k: Option<usize>,
    pub carry_topk: usize,
    pub mask_token: Option<u32>,
    pub klsb_exact: bool,
    pub top_w: usize,
    pub top_m: usize,
    pub verify_budget: Option<usize>,
}

/// Validated CPU tree configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TreeRuntimeConfig {
    /// Requested root-inclusive rows, clamped to [`CPU_TREE_MAX_ROWS`].
    pub width: usize,
    /// SoloSpec LiteTree K (validated, carried for adapter/head and future tree builders).
    pub k: usize,
    /// Maximum children attached/queried per expanded position.
    pub branch_k: usize,
    /// SoloSpec verifier carry top-k rows (validated, carried for carry integration).
    pub carry_topk: usize,
    /// Optional mask-token override validated against the model vocabulary.
    pub mask_token: Option<u32>,
    /// Whether tree verification must use the exact KLSB path.
    pub klsb_exact: bool,
    /// TreeGraft Top-W.
    pub top_w: usize,
    /// TreeGraft Top-M.
    pub top_m: usize,
    /// TreeGraft draft-row budget (excluding the root row).
    pub verify_budget: usize,
    /// Maximum nodes in the draft tree (root included).
    pub max_nodes: usize,
    /// Maximum tree depth.
    pub max_depth: u32,
}

impl TreeRuntimeConfig {
    /// Clamp the root-inclusive row request to the runtime capacity and the per-step draft room.
    pub fn effective_rows(&self, capacity_rows: usize, max_draft: usize) -> usize {
        let cap = capacity_rows.clamp(1, CPU_TREE_MAX_ROWS);
        let rows = spec_tree::clamp_verification_rows(self.width.max(1), cap);
        rows.min(max_draft.saturating_add(1)).max(1)
    }

    /// Build the TreeGraft configuration for a tree with `rows` root-inclusive verification rows.
    pub fn graft_config(&self, rows: usize, max_draft: usize) -> GraftConfig {
        let draft_rows = rows.saturating_sub(1);
        let verify_budget = self.verify_budget.min(draft_rows);
        let max_depth = self
            .max_depth
            .min(max_draft.min(u32::MAX as usize) as u32)
            .max(1);
        GraftConfig {
            top_w: self.top_w.max(1),
            top_m: self.top_m.max(1),
            max_nodes: rows.max(2),
            verify_budget,
            max_depth,
        }
    }
}

/// Validate and resolve the tree flags. `klsb_attached` is whether a KLSB sidecar is attached
/// to the target model; an attached sidecar implies exact KLSB verification.
pub fn resolve_tree_runtime_config(
    input: &TreeOptionInput,
    vocab_size: usize,
    klsb_attached: bool,
) -> anyhow::Result<TreeRuntimeConfig> {
    if input.width == 0 {
        bail!("--spec-tree-width must be at least 1 (root-inclusive verification rows)");
    }
    if input.k == 0 {
        bail!("--spec-tree-k must be at least 1");
    }
    if input.carry_topk == 0 {
        bail!("--spec-carry-topk must be at least 1");
    }
    if input.top_w == 0 {
        bail!("--spec-tree-top-w must be at least 1");
    }
    if input.top_m == 0 {
        bail!("--spec-tree-top-m must be at least 1");
    }
    if input.verify_budget == Some(0) {
        bail!("--spec-tree-verify-budget must be at least 1");
    }
    if input.klsb_exact && !klsb_attached {
        bail!(
            "--spec-klsb-exact requires an attached KLSB sidecar (--klsb or KALEIDOSCOPE_KLSB); no KLSB sidecar is attached"
        );
    }
    if let Some(mask) = input.mask_token
        && vocab_size > 0
        && (mask as usize) >= vocab_size
    {
        bail!(
            "--spec-mask-token {mask} is outside the model vocabulary (vocab size {vocab_size})"
        );
    }
    let width = input.width.min(CPU_TREE_MAX_ROWS);
    let branch_k = input.branch_k.unwrap_or(input.top_m);
    if branch_k == 0 {
        bail!("--spec-tree-branch-k must be at least 1");
    }
    let draft_rows = width.saturating_sub(1);
    let verify_budget = input
        .verify_budget
        .unwrap_or(draft_rows)
        .min(draft_rows);
    let max_depth = DEFAULT_TREE_MAX_DEPTH
        .min(verify_budget as u32)
        .max(1);
    Ok(TreeRuntimeConfig {
        width,
        k: input.k,
        branch_k,
        carry_topk: input.carry_topk,
        mask_token: input.mask_token,
        klsb_exact: input.klsb_exact || klsb_attached,
        top_w: input.top_w,
        top_m: input.top_m,
        verify_budget,
        max_nodes: width.max(2),
        max_depth,
    })
}

/// Draft proposal built from an n-gram `DraftSource`.
#[derive(Clone, Debug)]
pub struct CpuTreeProposal {
    pub layout: TreeVerificationLayout,
    pub signals: TreeSignals,
    pub proposed_nodes: usize,
}

/// Build a fresh TreeGraft draft tree rooted at `root_token` from the n-gram draft source and
/// convert it into a root-inclusive verification layout.
///
/// Returns `Ok(None)` when no draft nodes fit the configured rows/depth (the caller falls back
/// to the ordinary linear step/chain path).
pub fn build_ngram_tree_layout(
    ng: &NgramDrafter,
    root_token: u32,
    config: &TreeRuntimeConfig,
    capacity_rows: usize,
    max_draft: usize,
) -> Result<Option<CpuTreeProposal>, TreeError> {
    let mut source = NgramDraftSource::new(ng)
        .with_anchor(root_token)
        .with_max_candidates(config.branch_k.max(1));
    build_ngram_tree_layout_from_source(&mut source, None, root_token, config, capacity_rows, max_draft)
}

/// Wrapper around a [`DraftSource`] that drops EOS candidate tokens before tree attachment.
struct EosFilteredSource<'a, S> {
    inner: S,
    eos: &'a [u32],
}

impl<S: DraftSource> DraftSource for EosFilteredSource<'_, S> {
    fn id(&self) -> SourceId {
        self.inner.id()
    }

    fn kind(&self) -> DraftSourceKind {
        self.inner.kind()
    }

    fn candidates(&mut self, ctx: &DraftContext<'_>) -> Vec<Candidate> {
        let mut cands = self.inner.candidates(ctx);
        if !self.eos.is_empty() {
            cands.retain(|c| !self.eos.contains(&c.token));
        }
        cands
    }
}

/// Like [`build_ngram_tree_layout`], but excludes EOS tokens from the draft tree. GPU tree verification
/// commits a path before callers can truncate it, so EOS must only be able to arrive as the uncommitted
/// bonus token (never as an accepted draft token that would over-commit KV/state).
pub fn build_ngram_tree_layout_filtered(
    ng: &NgramDrafter,
    root_token: u32,
    config: &TreeRuntimeConfig,
    capacity_rows: usize,
    max_draft: usize,
    eos: &[u32],
) -> Result<Option<CpuTreeProposal>, TreeError> {
    let inner = NgramDraftSource::new(ng)
        .with_anchor(root_token)
        .with_max_candidates(config.branch_k.max(1));
    let mut source = EosFilteredSource { inner, eos };
    build_ngram_tree_layout_from_source(&mut source, None, root_token, config, capacity_rows, max_draft)
}

/// Like [`build_ngram_tree_layout_filtered`], then grafts live middle-drafter candidates registered per tree-node
/// prefix (MTP/DFlash/DSpark [`crate::solospec::SoloSpecMiddleAdapter`] tables) into the shared TreeGraft tree before
/// flattening the verification layout. Existing small-drafter branches are preserved; grafted children carry the
/// `Middle` source kind and newly attached nodes are revisited by later graft steps when their prefixes have entries.
pub fn build_ngram_tree_layout_with_middle(
    ng: &NgramDrafter,
    root_token: u32,
    config: &TreeRuntimeConfig,
    capacity_rows: usize,
    max_draft: usize,
    eos: &[u32],
    middle: &mut crate::solospec::SoloSpecMiddleAdapter,
) -> Result<Option<CpuTreeProposal>, TreeError> {
    let inner = NgramDraftSource::new(ng)
        .with_anchor(root_token)
        .with_max_candidates(config.branch_k.max(1));
    let mut source = EosFilteredSource { inner, eos };
    build_ngram_tree_layout_from_source(&mut source, Some(middle), root_token, config, capacity_rows, max_draft)
}

fn build_ngram_tree_layout_from_source<S: DraftSource>(
    source: &mut S,
    middle: Option<&mut crate::solospec::SoloSpecMiddleAdapter>,
    root_token: u32,
    config: &TreeRuntimeConfig,
    capacity_rows: usize,
    max_draft: usize,
) -> Result<Option<CpuTreeProposal>, TreeError> {
    let rows = config.effective_rows(capacity_rows, max_draft);
    if rows <= 1 || max_draft == 0 {
        return Ok(None);
    }
    let cfg = config.graft_config(rows, max_draft);
    if cfg.verify_budget == 0 {
        return Ok(None);
    }
    let mut session = TreeGraftSession::new(cfg.clone());
    let max_steps = cfg.max_depth.saturating_add(2) as usize;
    for _ in 0..max_steps {
        let out = session.step_small(source);
        if out.added.is_empty() {
            break;
        }
    }
    if let Some(mid) = middle {
        for _ in 0..cfg.max_depth.saturating_add(1).max(1) {
            if mid.is_empty() || session.tree.len() >= cfg.max_nodes {
                break;
            }
            let out = session.step_graft(mid);
            if out.added.is_empty() {
                break;
            }
        }
    }
    if session.tree.len() <= 1 {
        return Ok(None);
    }
    let signals = TreeSignals::from_tree(&session.tree);
    let layout = TreeVerificationLayout::from_tree(&session.tree, root_token, rows)?;
    if layout.len() <= 1 {
        return Ok(None);
    }
    Ok(Some(CpuTreeProposal {
        proposed_nodes: layout.len() - 1,
        layout,
        signals,
    }))
}

/// Outcome of emitting/committing a verified tree path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TreeStepEmission {
    /// Tokens committed/emitted along the accepted path, including the root token at index 0.
    pub path: Vec<u32>,
    /// Number of accepted draft tokens kept (`path.len() - 1`).
    pub accepted_drafts: usize,
    /// Bonus target token returned once when the path did not stop on EOS.
    pub bonus: Option<u32>,
    /// True when an accepted draft token was EOS and the path was cut there.
    pub stopped_on_eos: bool,
}

/// Truncate a verified tree path at the first EOS token and at the request's draft room.
///
/// `root_token` is the token already selected before this tree round; `accepted_drafts` are the
/// verified draft tokens along the path. The returned path is what the runtime commits to the
/// model state and feeds to the n-gram history. The bonus token is returned at most once.
pub fn tree_step_emission(
    root_token: u32,
    accepted_drafts: &[u32],
    bonus: u32,
    eos: &[u32],
    max_draft: usize,
) -> TreeStepEmission {
    let mut path = Vec::with_capacity(max_draft.min(accepted_drafts.len()) + 1);
    path.push(root_token);
    let mut stopped = false;
    for &tok in accepted_drafts.iter().take(max_draft) {
        path.push(tok);
        if eos.contains(&tok) {
            stopped = true;
            break;
        }
    }
    let accepted_drafts = path.len() - 1;
    TreeStepEmission {
        path,
        accepted_drafts,
        bonus: (!stopped).then_some(bonus),
        stopped_on_eos: stopped,
    }
}

/// Cumulative tree speculation counters (bench JSON and status reporting).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TreeStats {
    pub tree_rounds: u64,
    pub tree_nodes_proposed: u64,
    pub accepted_nodes: u64,
    pub bonus_tokens: u64,
    pub klsb_exact_verify: bool,
    pub scheduler_calls: u64,
    pub scheduler_skips: u64,
    /// SoloSpec draft-lane blocks run (CPU reference draft forward + LiteTree scoring).
    pub solo_draft_calls: u64,
    /// Masked draft rows that used a soft verifier-carry embedding.
    pub solo_carry_hits: u64,
    /// Cumulative CPU LiteTree scorer time in microseconds (JSON reports milliseconds).
    pub solo_scorer_us: u64,
}

impl TreeStats {
    pub fn record_round(&mut self, proposed_nodes: usize, accepted_nodes: usize, bonus: bool) {
        self.tree_rounds = self.tree_rounds.saturating_add(1);
        self.tree_nodes_proposed = self.tree_nodes_proposed.saturating_add(proposed_nodes as u64);
        self.accepted_nodes = self.accepted_nodes.saturating_add(accepted_nodes as u64);
        self.bonus_tokens = self.bonus_tokens.saturating_add(u64::from(bonus));
    }

    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "tree_rounds": self.tree_rounds,
            "tree_nodes_proposed": self.tree_nodes_proposed,
            "accepted_nodes": self.accepted_nodes,
            "bonus_tokens": self.bonus_tokens,
            "klsb_exact_verify": self.klsb_exact_verify,
            "scheduler_calls": self.scheduler_calls,
            "scheduler_skips": self.scheduler_skips,
            "solo_draft_calls": self.solo_draft_calls,
            "solo_carry_hits": self.solo_carry_hits,
            "solo_scorer_us": self.solo_scorer_us,
            "solo_scorer_ms": self.solo_scorer_us as f64 / 1000.0,
        })
    }
}

/// Check tree-verification sampler eligibility for a live sampler plus request min-new-tokens.
pub fn check_tree_request_eligible(
    sampler: &Sampler,
    min_new_tokens: u32,
) -> Result<(), TreeSamplingIneligibility> {
    let mut params = TreeSamplingParams::from_sampler(sampler);
    params.min_new_tokens = min_new_tokens;
    ops::tree_sampling_eligible(&params)
}

/// Check eligibility with explicit request-side constraint flags (serve knows whether a grammar
/// or logit_bias was supplied even though the sampler stores both as one `limit`).
pub fn check_tree_request_eligible_with(
    sampler: &Sampler,
    min_new_tokens: u32,
    logit_bias: Option<bool>,
    grammar: Option<bool>,
) -> Result<(), TreeSamplingIneligibility> {
    let mut params = TreeSamplingParams::from_sampler(sampler);
    if let Some(b) = logit_bias {
        params.logit_bias = b;
    }
    if let Some(g) = grammar {
        params.grammar = g;
    }
    params.min_new_tokens = min_new_tokens;
    ops::tree_sampling_eligible(&params)
}

/// Extract positive `min_new_tokens`/`min_tokens` from a raw request body.
pub fn request_min_new_tokens(body: &[u8]) -> u32 {
    let Ok(v) = serde_json::from_slice::<serde_json::Value>(body) else {
        return 0;
    };
    ["min_new_tokens", "min_tokens"]
        .iter()
        .find_map(|k| v.get(*k).and_then(|x| x.as_u64()))
        .map_or(0, |n| n.min(u32::MAX as u64) as u32)
}

/// Load OnlineScheduler weights from a JSON file, or the built-in heuristic when no path is given.
pub fn load_tree_scheduler(path: Option<&Path>) -> anyhow::Result<spec_tree::OnlineScheduler> {
    let Some(path) = path else {
        return Ok(spec_tree::OnlineScheduler::heuristic());
    };
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("--spec-tree-scheduler-weights {}: reading", path.display()))?;
    spec_tree::OnlineScheduler::from_json(&text)
        .map_err(|e| anyhow::anyhow!("--spec-tree-scheduler-weights {}: {e}", path.display()))
}

/// Validate SoloSpec draft-lane artifact paths early. `--spec-adapter` and `--spec-head` are a pair:
/// setting only one fails closed. The full model-bound validation (LoRA shapes/architecture targets, exact
/// BF16 embedding/LiteTree head hash, KLSB exact guard) runs in `model::SoloSpecRuntime::load`.
pub fn validate_solospec_draft_lane(
    adapter: Option<&Path>,
    head: Option<&Path>,
) -> anyhow::Result<()> {
    if adapter.is_none() && head.is_none() {
        return Ok(());
    }
    anyhow::ensure!(adapter.is_some() && head.is_some(),
        "--spec-adapter and --spec-head must be given together for the SoloSpec draft lane");
    if let Some(path) = adapter {
        anyhow::ensure!(path.exists(), "--spec-adapter path does not exist: {}", path.display());
        let dir = if path.is_dir() { path.to_path_buf() } else { path.parent().unwrap_or_else(|| Path::new(".")).to_path_buf() };
        crate::solospec::load_peft_adapter_dir(&dir, None)
            .map_err(|e| anyhow::anyhow!("--spec-adapter {}: {e}", path.display()))?;
    }
    if let Some(path) = head {
        anyhow::ensure!(path.exists(), "--spec-head path does not exist: {}", path.display());
        let candidates: Vec<std::path::PathBuf> = if path.is_dir() {
            vec![path.to_path_buf(), path.join("litetree")]
        } else {
            let parent = path.parent().unwrap_or_else(|| Path::new("."));
            vec![parent.to_path_buf(), parent.join("litetree")]
        };
        let mut last_err = None;
        let mut loaded = false;
        for dir in candidates {
            if !dir.is_dir() { continue; }
            match crate::solospec::load_litetree_head_dir(&dir, None) {
                Ok(_) => { loaded = true; break; }
                Err(e) => last_err = Some(e),
            }
        }
        anyhow::ensure!(loaded, "--spec-head {}: {}", path.display(),
            last_err.map(|e| e.to_string()).unwrap_or_else(|| "config.json/head.safetensors not found".to_string()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input() -> TreeOptionInput {
        TreeOptionInput {
            width: DEFAULT_TREE_WIDTH,
            k: DEFAULT_TREE_K,
            branch_k: None,
            carry_topk: DEFAULT_CARRY_TOPK,
            mask_token: None,
            klsb_exact: false,
            top_w: DEFAULT_TREE_TOP_W,
            top_m: DEFAULT_TREE_TOP_M,
            verify_budget: None,
        }
    }

    #[test]
    fn resolves_defaults_and_clamps_width_to_cpu_capacity() {
        let c = resolve_tree_runtime_config(&input(), 100, false).unwrap();
        assert_eq!((c.width, c.k, c.carry_topk, c.top_w, c.top_m, c.branch_k), (32, 20, 8, 8, 4, 4));
        assert_eq!(c.verify_budget, 31);
        assert_eq!(c.max_nodes, 32);
        assert_eq!(c.max_depth, 16);
        let mut wide = input();
        wide.width = 256;
        let c = resolve_tree_runtime_config(&wide, 100, false).unwrap();
        assert_eq!(c.width, CPU_TREE_MAX_ROWS);
        let mut short = input();
        short.width = 8;
        short.verify_budget = Some(5);
        short.branch_k = Some(2);
        let c = resolve_tree_runtime_config(&short, 100, false).unwrap();
        assert_eq!((c.width, c.branch_k, c.verify_budget, c.max_depth), (8, 2, 5, 5));
    }

    #[test]
    fn rejects_zero_controls_mask_out_of_vocab_and_klsb_without_sidecar() {
        let mut bad = input();
        bad.width = 0;
        assert!(resolve_tree_runtime_config(&bad, 100, false).unwrap_err().to_string().contains("--spec-tree-width"));
        let mut bad = input();
        bad.k = 0;
        assert!(resolve_tree_runtime_config(&bad, 100, false).unwrap_err().to_string().contains("--spec-tree-k"));
        let mut bad = input();
        bad.carry_topk = 0;
        assert!(resolve_tree_runtime_config(&bad, 100, false).is_err());
        let mut bad = input();
        bad.top_w = 0;
        assert!(resolve_tree_runtime_config(&bad, 100, false).is_err());
        let mut bad = input();
        bad.top_m = 0;
        assert!(resolve_tree_runtime_config(&bad, 100, false).is_err());
        let mut bad = input();
        bad.verify_budget = Some(0);
        assert!(resolve_tree_runtime_config(&bad, 100, false).unwrap_err().to_string().contains("--spec-tree-verify-budget"));
        let mut mask = input();
        mask.mask_token = Some(100);
        let e = resolve_tree_runtime_config(&mask, 100, false).unwrap_err().to_string();
        assert!(e.contains("--spec-mask-token") && e.contains("vocabulary"), "{e}");
        mask.mask_token = Some(99);
        assert_eq!(resolve_tree_runtime_config(&mask, 100, false).unwrap().mask_token, Some(99));

        let mut exact = input();
        exact.klsb_exact = true;
        let e = resolve_tree_runtime_config(&exact, 100, false).unwrap_err().to_string();
        assert!(e.contains("--spec-klsb-exact") && e.contains("KLSB sidecar"), "{e}");
        assert!(resolve_tree_runtime_config(&exact, 100, true).unwrap().klsb_exact);
        let auto = resolve_tree_runtime_config(&input(), 100, true).unwrap();
        assert!(auto.klsb_exact, "an attached KLSB sidecar implies exact verification");
    }

    #[test]
    fn filtered_layout_excludes_eos_draft_tokens() {
        use crate::ngram::{NgramConfig, SpecType};
        let cfg = NgramConfig {
            types: vec![SpecType::NgramSimple],
            draft_max: 4,
            size_n: 1,
            size_m: 48,
            min_hits: 1,
            n_vocab: 8,
            ..Default::default()
        };
        let mut ng = NgramDrafter::new(cfg, None).unwrap();
        ng.history = vec![0, 4, 2, 4, 1, 4, 3];
        let runtime = resolve_tree_runtime_config(&input(), 8, false).unwrap();
        let all = build_ngram_tree_layout(&ng, 4, &runtime, 8, 4).unwrap().expect("layout");
        assert!(all.layout.tokens[1..].contains(&2), "unfiltered layout should propose token 2");
        let filtered = build_ngram_tree_layout_filtered(&ng, 4, &runtime, 8, 4, &[2]).unwrap().expect("layout");
        assert_eq!(filtered.layout.root_token, 4);
        assert!(filtered.layout.tokens[1..].iter().all(|&t| t != 2), "EOS token must not be a draft row");
        assert!(filtered.layout.len() >= 2);
    }

    #[test]
    fn emission_truncates_at_eos_and_cap_and_returns_bonus_once() {
        let e = tree_step_emission(1, &[2, 3, 4], 9, &[3], 8);
        assert_eq!(e.path, vec![1, 2, 3]);
        assert_eq!(e.accepted_drafts, 2);
        assert_eq!(e.bonus, None);
        assert!(e.stopped_on_eos);

        let e = tree_step_emission(1, &[2, 3, 4], 9, &[], 2);
        assert_eq!(e.path, vec![1, 2, 3]);
        assert_eq!(e.accepted_drafts, 2);
        assert_eq!(e.bonus, Some(9));
        assert!(!e.stopped_on_eos);

        let e = tree_step_emission(1, &[], 9, &[9], 4);
        assert_eq!(e.path, vec![1]);
        assert_eq!(e.bonus, Some(9), "bonus EOS is returned once; the decode loop stops on it");
        assert!(!e.stopped_on_eos);

        let mut st = TreeStats::default();
        st.record_round(5, 2, true);
        st.record_round(3, 0, false);
        assert_eq!((st.tree_rounds, st.tree_nodes_proposed, st.accepted_nodes, st.bonus_tokens), (2, 8, 2, 1));
        assert_eq!(st.to_json()["accepted_nodes"], 2);
    }

    #[test]
    fn request_eligibility_reports_fields_and_request_min_tokens() {
        let mut smp = Sampler::greedy();
        assert!(check_tree_request_eligible(&smp, 0).is_ok());
        let e = check_tree_request_eligible(&smp, 4).unwrap_err();
        assert_eq!(e.field, "min_new_tokens");
        smp.presence = 0.5;
        let e = check_tree_request_eligible(&smp, 0).unwrap_err();
        assert_eq!(e.field, "presence_penalty");
        smp = Sampler::greedy();
        let e = check_tree_request_eligible_with(&smp, 0, Some(false), Some(true)).unwrap_err();
        assert_eq!(e.field, "grammar");
        smp.temp = 1.0;
        smp.top_p = 0.0;
        assert_eq!(check_tree_request_eligible(&smp, 0).unwrap_err().field, "top_p");
        assert_eq!(
            request_min_new_tokens(br#"{"min_new_tokens":7}"#),
            7
        );
        assert_eq!(request_min_new_tokens(br#"{"min_tokens":3}"#), 3);
        assert_eq!(request_min_new_tokens(br#"{}"#), 0);
    }

    #[test]
    fn scheduler_weights_load_and_bad_paths_fail_clearly() {
        assert!(load_tree_scheduler(None).unwrap().weights().is_none());
        let missing = std::env::temp_dir().join(format!("strata-missing-sched-{}.json", std::process::id()));
        let e = load_tree_scheduler(Some(&missing)).unwrap_err().to_string();
        assert!(e.contains("--spec-tree-scheduler-weights"), "{e}");
        let p = std::env::temp_dir().join(format!("strata-bad-sched-{}.json", std::process::id()));
        std::fs::write(&p, "{").unwrap();
        assert!(load_tree_scheduler(Some(&p)).is_err());
        let _ = std::fs::remove_file(&p);
    }
}

//! Backend-independent core of TreeGraft-style shared multi-drafter tree speculative decoding
//! (arXiv:2608.26112).
//!
//! The module builds and maintains a draft tree from one or more [`DraftSource`]s, selects a
//! budgeted verification plan for a target model, verifies the tree losslessly (greedy or sampled
//! with Leviathan residual acceptance), and schedules when to invoke an optional middle drafter.
//!
//! **Offline value-system training is N/A in this inference-only repository.** [`OnlineScheduler`]
//! combines a deterministic built-in heuristic with optional externally trained linear/MLP margin
//! weights loaded from a small versioned JSON file (via the existing `serde`/`serde_json`
//! dependencies). No training loop or optimizer lives here.

use crate::ops::{self, TreeAcceptStep};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Node identifier inside a [`DraftTree`]. The root is always node id 0.
pub type NodeId = u32;

/// Identifier for a draft source. Root nodes use 0; real drafters should use values >= 1.
pub type SourceId = u32;

/// Root node id for every [`DraftTree`].
pub const ROOT: NodeId = 0;

/// Broad kind of a draft source. Used for diagnostics, logging and deterministic tie-breaks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DraftSourceKind {
    Root,
    Small,
    Middle,
    Strong,
    Other,
}

/// A candidate next token returned by a draft source.
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    pub token: u32,
    pub prob: f32,
    pub source: SourceId,
}

/// Context passed to a [`DraftSource`] for one prefix of the tree.
#[derive(Clone, Debug)]
pub struct DraftContext<'a> {
    /// Tokens from the root to the parent node, excluding the (tokenless) root. Length == depth.
    pub prefix: &'a [u32],
    /// The parent node in the draft tree being expanded.
    pub parent: NodeId,
    /// Number of tokens in `prefix`.
    pub depth: u32,
    /// Monotonic grafting step used by callers for logging/caching.
    pub step: u64,
}

/// A draft source: small drafter, middle/strong drafter, MTP head, etc.
///
/// `candidates` returns a (possibly top-k/truncated) next-token distribution for the prefix. It is
/// deliberately backend-independent; implementations may hold CPU or GPU caches.
pub trait DraftSource {
    fn id(&self) -> SourceId;
    fn kind(&self) -> DraftSourceKind { DraftSourceKind::Other }
    fn candidates(&mut self, ctx: &DraftContext<'_>) -> Vec<Candidate>;
}

/// Metadata attached to a node. Uses a `BTreeMap` so iteration/serialization is deterministic.
pub type NodeMetadata = BTreeMap<String, String>;

/// One node of a draft tree. Root 0 has `parent == None`, `depth == 0`, `path_score == 1`,
/// `edge_prob == 1` and token 0 (unused as text).
#[derive(Clone, Debug, PartialEq)]
pub struct DraftNode {
    pub token: u32,
    pub parent: Option<NodeId>,
    /// Token depth from the root (root = 0, first drafted token = 1).
    pub depth: u32,
    /// Proposal probability of this edge conditioned on the parent prefix.
    pub edge_prob: f32,
    /// Cumulative log proposal score along the path from the root.
    pub path_logprob: f64,
    /// Cumulative proposal score `exp(path_logprob)` along the path from the root.
    pub path_score: f64,
    pub source: SourceId,
    pub source_kind: DraftSourceKind,
    pub children: Vec<NodeId>,
    /// Sources that have already used this node as a grafting/expansion position.
    pub visited_by: Vec<SourceId>,
    /// Sources that have already expanded this node.
    pub expanded_by: Vec<SourceId>,
    pub metadata: NodeMetadata,
}

impl DraftNode {
    pub fn root() -> Self {
        DraftNode {
            token: 0,
            parent: None,
            depth: 0,
            edge_prob: 1.0,
            path_logprob: 0.0,
            path_score: 1.0,
            source: 0,
            source_kind: DraftSourceKind::Root,
            children: Vec::new(),
            visited_by: Vec::new(),
            expanded_by: Vec::new(),
            metadata: BTreeMap::new(),
        }
    }
}

/// Structural errors from tree construction, validation, grafting and verification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TreeError {
    InvalidRoot,
    RootHasParent,
    InvalidNode(NodeId),
    MissingParent { node: NodeId },
    MalformedParent { node: NodeId, parent: u32 },
    Cycle(NodeId),
    DepthMismatch { node: NodeId, expected: u32, got: u32 },
    DuplicateToken { parent: NodeId, token: u32 },
    ChildLinkMismatch { parent: NodeId, child: NodeId },
    InvalidProbability { token: u32 },
    NodeIdOverflow,
    InvalidPathFields { node: NodeId },
    TargetMissing(NodeId),
    EmptyDistribution(NodeId),
    InvalidPlan(String),
    Scheduler(String),
}

impl fmt::Display for TreeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TreeError::InvalidRoot => write!(f, "draft tree has no root node"),
            TreeError::RootHasParent => write!(f, "root node must not have a parent"),
            TreeError::InvalidNode(n) => write!(f, "invalid node id {n}"),
            TreeError::MissingParent { node } => write!(f, "node {node} is missing a parent"),
            TreeError::MalformedParent { node, parent } => {
                write!(f, "node {node} has malformed parent {parent}")
            }
            TreeError::Cycle(n) => write!(f, "cycle detected through node {n}"),
            TreeError::DepthMismatch { node, expected, got } => {
                write!(f, "node {node} depth mismatch: expected {expected}, got {got}")
            }
            TreeError::DuplicateToken { parent, token } => {
                write!(f, "parent {parent} already has a child with token {token}")
            }
            TreeError::ChildLinkMismatch { parent, child } => {
                write!(f, "child link mismatch between parent {parent} and child {child}")
            }
            TreeError::InvalidProbability { token } => {
                write!(f, "invalid draft probability for token {token}")
            }
            TreeError::NodeIdOverflow => write!(f, "node id overflow"),
            TreeError::InvalidPathFields { node } => write!(f, "invalid path score fields on node {node}"),
            TreeError::TargetMissing(n) => write!(f, "missing target distribution at node {n}"),
            TreeError::EmptyDistribution(n) => write!(f, "empty or invalid target distribution at node {n}"),
            TreeError::InvalidPlan(msg) => write!(f, "invalid verification plan: {msg}"),
            TreeError::Scheduler(msg) => write!(f, "scheduler error: {msg}"),
        }
    }
}

impl std::error::Error for TreeError {}

/// A shared draft tree. Node ids are dense indices into `nodes` and deterministic iteration is
/// simply `0..len`; no hash maps are used for ordering.
#[derive(Clone, Debug, PartialEq)]
pub struct DraftTree {
    nodes: Vec<DraftNode>,
}

impl Default for DraftTree {
    fn default() -> Self { Self::new() }
}

impl DraftTree {
    pub fn new() -> Self {
        DraftTree { nodes: vec![DraftNode::root()] }
    }

    pub fn nodes(&self) -> &[DraftNode] { &self.nodes }
    pub fn len(&self) -> usize { self.nodes.len() }
    pub fn is_empty(&self) -> bool { self.nodes.is_empty() }
    pub fn root(&self) -> NodeId { ROOT }

    pub fn get(&self, node: NodeId) -> Option<&DraftNode> {
        self.nodes.get(node as usize)
    }

    pub fn node(&self, node: NodeId) -> Result<&DraftNode, TreeError> {
        self.nodes.get(node as usize).ok_or(TreeError::InvalidNode(node))
    }

    pub fn children(&self, node: NodeId) -> Result<&[NodeId], TreeError> {
        Ok(&self.node(node)?.children)
    }

    pub fn parent(&self, node: NodeId) -> Result<Option<NodeId>, TreeError> {
        Ok(self.node(node)?.parent)
    }

    /// True when `parent` already has a child with `token` (sibling tokens are unique).
    pub fn has_child_token(&self, parent: NodeId, token: u32) -> bool {
        self.get(parent).is_some_and(|n| {
            n.children.iter().any(|&c| self.get(c).is_some_and(|cn| cn.token == token))
        })
    }

    /// Find the child of `parent` carrying `token`, deterministic (children are kept in insertion
    /// order, which is ascending node id for trees built additively).
    pub fn child_by_token(&self, parent: NodeId, token: u32) -> Option<NodeId> {
        let p = self.get(parent)?;
        p.children.iter().copied().find(|&c| self.get(c).is_some_and(|cn| cn.token == token))
    }

    /// Attach a new child non-destructively (existing nodes/children are never removed or rewritten).
    pub fn add_child(
        &mut self,
        parent: NodeId,
        token: u32,
        edge_prob: f32,
        source: SourceId,
        kind: DraftSourceKind,
        step: u64,
    ) -> Result<NodeId, TreeError> {
        if !edge_prob.is_finite() || edge_prob <= 0.0 {
            return Err(TreeError::InvalidProbability { token });
        }
        let (parent_depth, parent_log) = {
            let p = self.node(parent)?;
            (p.depth, p.path_logprob)
        };
        if parent_depth == u32::MAX { return Err(TreeError::NodeIdOverflow); }
        if self.has_child_token(parent, token) {
            return Err(TreeError::DuplicateToken { parent, token });
        }
        if self.nodes.len() > u32::MAX as usize { return Err(TreeError::NodeIdOverflow); }
        let id = self.nodes.len() as NodeId;
        let depth = parent_depth + 1;
        let path_logprob = if parent_log.is_finite() {
            parent_log + (edge_prob as f64).ln()
        } else {
            f64::NEG_INFINITY
        };
        if !path_logprob.is_finite() && path_logprob != f64::NEG_INFINITY {
            return Err(TreeError::InvalidPathFields { node: id });
        }
        let path_score = if path_logprob == f64::NEG_INFINITY {
            0.0
        } else {
            let s = path_logprob.exp();
            if !s.is_finite() || s < 0.0 { return Err(TreeError::InvalidPathFields { node: id }); }
            s
        };
        let mut metadata = NodeMetadata::new();
        metadata.insert("created_step".to_string(), step.to_string());
        self.nodes.push(DraftNode {
            token,
            parent: Some(parent),
            depth,
            edge_prob,
            path_logprob,
            path_score,
            source,
            source_kind: kind,
            children: Vec::new(),
            visited_by: Vec::new(),
            expanded_by: Vec::new(),
            metadata,
        });
        self.nodes[parent as usize].children.push(id);
        Ok(id)
    }

    /// Chain from the root (inclusive) to `node` (inclusive); root-only path for root.
    pub fn ancestor_chain(&self, node: NodeId) -> Result<Vec<NodeId>, TreeError> {
        let len = self.nodes.len();
        if node as usize >= len { return Err(TreeError::InvalidNode(node)); }
        let mut chain = Vec::new();
        let mut cur = node;
        let mut steps = 0usize;
        loop {
            if cur as usize >= len { return Err(TreeError::InvalidNode(cur)); }
            chain.push(cur);
            if cur == ROOT { break; }
            steps += 1;
            if steps > len { return Err(TreeError::Cycle(node)); }
            match self.nodes[cur as usize].parent {
                Some(p) => cur = p,
                None => return Err(TreeError::MissingParent { node: cur }),
            }
        }
        chain.reverse();
        Ok(chain)
    }

    /// Nodes from the first draft token to `node`, excluding the root. Root returns empty.
    pub fn path_nodes(&self, node: NodeId) -> Result<Vec<NodeId>, TreeError> {
        let mut chain = self.ancestor_chain(node)?;
        if !chain.is_empty() && chain[0] == ROOT { chain.remove(0); }
        Ok(chain)
    }

    /// Tokens on the path from the root to `node`, excluding the tokenless root.
    pub fn path_tokens(&self, node: NodeId) -> Result<Vec<u32>, TreeError> {
        self.path_nodes(node)?.into_iter().map(|id| Ok(self.nodes[id as usize].token)).collect()
    }

    pub fn is_visited_by(&self, node: NodeId, source: SourceId) -> bool {
        self.get(node).is_some_and(|n| n.visited_by.binary_search(&source).is_ok())
    }

    pub fn mark_visited(&mut self, node: NodeId, source: SourceId) {
        if let Some(n) = self.nodes.get_mut(node as usize) {
            if let Err(pos) = n.visited_by.binary_search(&source) {
                n.visited_by.insert(pos, source);
            }
        }
    }

    pub fn is_expanded_by(&self, node: NodeId, source: SourceId) -> bool {
        self.get(node).is_some_and(|n| n.expanded_by.binary_search(&source).is_ok())
    }

    pub fn mark_expanded(&mut self, node: NodeId, source: SourceId) {
        if let Some(n) = self.nodes.get_mut(node as usize) {
            if let Err(pos) = n.expanded_by.binary_search(&source) {
                n.expanded_by.insert(pos, source);
            }
        }
    }

    /// Validate all structural invariants: root shape, parent bounds, acyclicity, depth agreement,
    /// sibling link consistency, sibling token uniqueness and finite path/probability fields.
    pub fn validate(&self) -> Result<(), TreeError> {
        if self.nodes.is_empty() { return Err(TreeError::InvalidRoot); }
        let root = &self.nodes[0];
        if root.parent.is_some() { return Err(TreeError::RootHasParent); }
        if root.depth != 0 { return Err(TreeError::DepthMismatch { node: ROOT, expected: 0, got: root.depth }); }
        if !root.path_score.is_finite() || root.path_score < 0.0 || !root.edge_prob.is_finite() || root.edge_prob <= 0.0 {
            return Err(TreeError::InvalidPathFields { node: ROOT });
        }
        let len = self.nodes.len();
        for (i, n) in self.nodes.iter().enumerate() {
            let id = i as NodeId;
            if i > 0 {
                let Some(p) = n.parent else { return Err(TreeError::MissingParent { node: id }); };
                if p as usize >= len { return Err(TreeError::MalformedParent { node: id, parent: p }); }
                if p == id { return Err(TreeError::Cycle(id)); }
                if !n.edge_prob.is_finite() || n.edge_prob <= 0.0 {
                    return Err(TreeError::InvalidProbability { token: n.token });
                }
                if n.path_score.is_finite() == false || n.path_score < 0.0 || n.path_logprob.is_nan() || n.path_logprob == f64::INFINITY {
                    return Err(TreeError::InvalidPathFields { node: id });
                }
                if !self.nodes[p as usize].children.contains(&id) {
                    return Err(TreeError::ChildLinkMismatch { parent: p, child: id });
                }
            }
            // Parent-chain cycle check and depth check.
            let expected_depth = self.path_nodes(id)?.len() as u32;
            if n.depth != expected_depth {
                return Err(TreeError::DepthMismatch { node: id, expected: expected_depth, got: n.depth });
            }
            let mut seen_children = BTreeSet::new();
            let mut seen_tokens = BTreeSet::new();
            for &c in &n.children {
                if c as usize >= len { return Err(TreeError::InvalidNode(c)); }
                if !seen_children.insert(c) { return Err(TreeError::ChildLinkMismatch { parent: id, child: c }); }
                if self.nodes[c as usize].parent != Some(id) {
                    return Err(TreeError::ChildLinkMismatch { parent: id, child: c });
                }
                if !seen_tokens.insert(self.nodes[c as usize].token) {
                    return Err(TreeError::DuplicateToken { parent: id, token: self.nodes[c as usize].token });
                }
            }
        }
        Ok(())
    }

    /// Build a tree from externally supplied node rows (e.g. a deserialized or reconstructed tree),
    /// validating parent indices and cycles and deterministically rebuilding the `children` lists.
    pub fn from_raw_nodes(mut nodes: Vec<DraftNode>) -> Result<Self, TreeError> {
        if nodes.is_empty() { return Err(TreeError::InvalidRoot); }
        if nodes[0].parent.is_some() { return Err(TreeError::RootHasParent); }
        if nodes[0].depth != 0 {
            return Err(TreeError::DepthMismatch { node: ROOT, expected: 0, got: nodes[0].depth });
        }
        let len = nodes.len();
        for i in 1..len {
            if let Some(p) = nodes[i].parent {
                if p as usize >= len { return Err(TreeError::MalformedParent { node: i as NodeId, parent: p }); }
                if p == i as NodeId { return Err(TreeError::Cycle(i as NodeId)); }
            } else {
                return Err(TreeError::MissingParent { node: i as NodeId });
            }
        }
        // Cycle check by walking parents (bounded by len).
        for i in 0..len {
            let mut cur = i;
            let mut steps = 0usize;
            while cur != 0 {
                let Some(p) = nodes[cur].parent else { return Err(TreeError::MissingParent { node: cur as NodeId }); };
                if p as usize >= len { return Err(TreeError::MalformedParent { node: cur as NodeId, parent: p }); }
                cur = p as usize;
                steps += 1;
                if steps > len { return Err(TreeError::Cycle(i as NodeId)); }
            }
        }
        // Compute depths safely via memoized parent chains, then compare.
        let mut memo: Vec<Option<u32>> = vec![None; len];
        memo[0] = Some(0);
        for i in 1..len {
            if memo[i].is_some() { continue; }
            let mut chain = Vec::new();
            let mut cur = i;
            while memo[cur].is_none() {
                chain.push(cur);
                let p = nodes[cur].parent.ok_or(TreeError::MissingParent { node: cur as NodeId })?;
                cur = p as usize;
            }
            let mut d = memo[cur].unwrap();
            for node in chain.into_iter().rev() {
                d += 1;
                memo[node] = Some(d);
            }
        }
        for i in 0..len {
            let expected = memo[i].unwrap();
            if nodes[i].depth != expected {
                return Err(TreeError::DepthMismatch { node: i as NodeId, expected, got: nodes[i].depth });
            }
        }
        for n in &mut nodes { n.children.clear(); }
        for i in 1..len {
            let p = nodes[i].parent.unwrap() as usize;
            let token = nodes[i].token;
            if nodes[p].children.iter().any(|&c| nodes[c as usize].token == token) {
                return Err(TreeError::DuplicateToken { parent: p as NodeId, token });
            }
            nodes[p].children.push(i as NodeId);
        }
        for (i, n) in nodes.iter().enumerate() {
            if i > 0 && (!n.edge_prob.is_finite() || n.edge_prob <= 0.0) {
                return Err(TreeError::InvalidProbability { token: n.token });
            }
            if !n.path_score.is_finite() || n.path_score < 0.0 || n.path_logprob.is_nan() || n.path_logprob == f64::INFINITY {
                return Err(TreeError::InvalidPathFields { node: i as NodeId });
            }
        }
        let tree = DraftTree { nodes };
        tree.validate()?;
        Ok(tree)
    }
}

/// Configuration for tree expansion, grafting and verification planning.
#[derive(Clone, Debug, PartialEq)]
pub struct GraftConfig {
    /// Maximum number of positions expanded per step (Top-W).
    pub top_w: usize,
    /// Maximum children attached per expanded position (Top-M).
    pub top_m: usize,
    /// Maximum total nodes in the tree including the root.
    pub max_nodes: usize,
    /// Maximum number of non-root draft nodes included in the verification plan.
    pub verify_budget: usize,
    /// Maximum token depth relative to the root (root is 0).
    pub max_depth: u32,
}

impl Default for GraftConfig {
    fn default() -> Self {
        GraftConfig { top_w: 8, top_m: 4, max_nodes: 64, verify_budget: 64, max_depth: 16 }
    }
}

impl GraftConfig {
    pub fn new(top_w: usize, top_m: usize, max_nodes: usize, verify_budget: usize, max_depth: u32) -> Self {
        Self { top_w, top_m, max_nodes, verify_budget, max_depth }
    }
}

/// Outcome of a small/standard expansion step.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExpansionOutcome {
    /// Parent nodes selected as expansion positions this step (deterministic order).
    pub expanded: Vec<NodeId>,
    /// Newly attached node ids in attachment order.
    pub added: Vec<NodeId>,
    /// Number of candidate parent nodes considered before Top-W selection.
    pub considered: usize,
    pub skipped_depth: usize,
    pub skipped_cap: usize,
    pub skipped_duplicate: usize,
    pub skipped_invalid: usize,
}

/// Outcome of a TreeGraft middle-drafter grafting step.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GraftOutcome {
    /// Grafting positions selected this step (Top-W by recomputed path score).
    pub selected: Vec<NodeId>,
    /// Recomputed cumulative scores of the selected positions (same order as `selected`).
    pub selected_scores: Vec<f64>,
    /// Recomputed scores of every candidate position in the pool, ranked deterministically.
    pub recomputed_scores: Vec<(NodeId, f64)>,
    /// Newly attached node ids in attachment order.
    pub added: Vec<NodeId>,
    pub candidate_pool_size: usize,
    pub skipped_depth: usize,
    pub skipped_cap: usize,
    pub skipped_duplicate: usize,
    pub skipped_invalid: usize,
}

fn sanitize_candidates(default_source: SourceId, raw: Vec<Candidate>) -> Vec<Candidate> {
    let mut by_token: BTreeMap<u32, Candidate> = BTreeMap::new();
    for mut c in raw {
        if !c.prob.is_finite() || c.prob <= 0.0 { continue; }
        if c.source == 0 { c.source = default_source; }
        match by_token.get(&c.token) {
            None => { by_token.insert(c.token, c); }
            Some(prev) => {
                let better = c.prob.total_cmp(&prev.prob) == std::cmp::Ordering::Greater
                    || (c.prob.total_cmp(&prev.prob) == std::cmp::Ordering::Equal && c.source < prev.source);
                if better { by_token.insert(c.token, c); }
            }
        }
    }
    let mut out: Vec<Candidate> = by_token.into_values().collect();
    out.sort_by(|a, b| {
        b.prob.total_cmp(&a.prob)
            .then(a.token.cmp(&b.token))
            .then(a.source.cmp(&b.source))
    });
    out
}

fn node_candidates<S: DraftSource>(
    source: &mut S,
    tree: &DraftTree,
    parent: NodeId,
    step: u64,
) -> Result<Vec<Candidate>, TreeError> {
    let tokens = tree.path_tokens(parent)?;
    let depth = tree.node(parent)?.depth;
    let raw = source.candidates(&DraftContext { prefix: &tokens, parent, depth, step });
    Ok(sanitize_candidates(source.id(), raw))
}

fn select_parents(
    tree: &DraftTree,
    source: SourceId,
    config: &GraftConfig,
    allowed: Option<&BTreeSet<NodeId>>,
) -> (Vec<NodeId>, usize, usize) {
    let mut candidates: Vec<(NodeId, f64, u32, SourceId)> = Vec::new();
    let mut skipped_depth = 0usize;
    for id in 0..tree.len() as NodeId {
        let Some(n) = tree.get(id) else { continue };
        if allowed.is_some_and(|set| !set.contains(&id)) { continue; }
        if n.depth >= config.max_depth { skipped_depth += 1; continue; }
        if tree.is_expanded_by(id, source) { continue; }
        candidates.push((id, n.path_score, n.token, n.source));
    }
    let considered = candidates.len();
    candidates.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then(a.2.cmp(&b.2))
            .then(a.3.cmp(&b.3))
            .then(a.0.cmp(&b.0))
    });
    candidates.truncate(config.top_w);
    (candidates.into_iter().map(|x| x.0).collect(), considered, skipped_depth)
}

fn expand_selected_parents<S: DraftSource>(
    tree: &mut DraftTree,
    source: &mut S,
    config: &GraftConfig,
    step: u64,
    parents: Vec<NodeId>,
    outcome: &mut ExpansionOutcome,
) {
    let sid = source.id();
    let kind = source.kind();
    for parent in parents {
        let Some(parent_depth) = tree.get(parent).map(|n| n.depth) else {
            outcome.skipped_invalid += 1;
            continue;
        };
        tree.mark_expanded(parent, sid);
        tree.mark_visited(parent, sid);
        outcome.expanded.push(parent);
        if parent_depth >= config.max_depth {
            outcome.skipped_depth += 1;
            continue;
        }
        let cands = match node_candidates(source, tree, parent, step) {
            Ok(c) => c,
            Err(_) => { outcome.skipped_invalid += 1; continue; }
        };
        let mut attached = 0usize;
        for cand in cands {
            if attached >= config.top_m { break; }
            if tree.has_child_token(parent, cand.token) {
                outcome.skipped_duplicate += 1;
                continue;
            }
            if tree.len() >= config.max_nodes {
                outcome.skipped_cap += 1;
                break;
            }
            match tree.add_child(parent, cand.token, cand.prob, cand.source, kind, step) {
                Ok(id) => {
                    outcome.added.push(id);
                    attached += 1;
                }
                Err(_) => outcome.skipped_invalid += 1,
            }
        }
    }
}

/// Standard expansion: select the Top-W nodes (by cumulative path score, deterministic tie-break)
/// that this source has not already expanded and attach their Top-M children.
pub fn expand_standard<S: DraftSource>(
    tree: &mut DraftTree,
    source: &mut S,
    config: &GraftConfig,
    step: u64,
) -> ExpansionOutcome {
    let (parents, considered, skipped_depth) = select_parents(tree, source.id(), config, None);
    let mut outcome = ExpansionOutcome { considered, skipped_depth, ..Default::default() };
    expand_selected_parents(tree, source, config, step, parents, &mut outcome);
    outcome
}

/// Small-drafter expansion: expand only nodes from `newly_generated` (typically the nodes created
/// in the previous decoding step), Top-W by cumulative path score, attaching Top-M children each.
pub fn expand_small<S: DraftSource>(
    tree: &mut DraftTree,
    source: &mut S,
    config: &GraftConfig,
    step: u64,
    newly_generated: &[NodeId],
) -> ExpansionOutcome {
    let mut allowed = BTreeSet::new();
    for &id in newly_generated {
        if (id as usize) < tree.len() { allowed.insert(id); }
    }
    let (parents, considered, skipped_depth) = select_parents(tree, source.id(), config, Some(&allowed));
    let mut outcome = ExpansionOutcome { considered, skipped_depth, ..Default::default() };
    expand_selected_parents(tree, source, config, step, parents, &mut outcome);
    outcome
}

fn cached_distribution<S: DraftSource>(
    tree: &DraftTree,
    source: &mut S,
    parent: NodeId,
    step: u64,
    cache: &mut BTreeMap<NodeId, Vec<Candidate>>,
) -> Result<Vec<Candidate>, TreeError> {
    if let Some(c) = cache.get(&parent) { return Ok(c.clone()); }
    let cands = node_candidates(source, tree, parent, step)?;
    cache.insert(parent, cands.clone());
    Ok(cands)
}

fn recomputed_path_score<S: DraftSource>(
    tree: &DraftTree,
    source: &mut S,
    node: NodeId,
    step: u64,
    dist_cache: &mut BTreeMap<NodeId, Vec<Candidate>>,
    score_cache: &mut BTreeMap<NodeId, (f64, f64)>,
) -> Result<(f64, f64), TreeError> {
    if node == ROOT { return Ok((0.0, 1.0)); }
    if let Some(&s) = score_cache.get(&node) { return Ok(s); }
    let chain = tree.path_nodes(node)?;
    let mut parent = ROOT;
    let mut log = 0.0f64;
    score_cache.insert(ROOT, (0.0, 1.0));
    for n in chain {
        if let Some(&(cached_log, cached_score)) = score_cache.get(&n) {
            log = cached_log;
            parent = n;
            let _ = cached_score;
            if n == node { return Ok((cached_log, cached_score)); }
            continue;
        }
        let dist = cached_distribution(tree, source, parent, step, dist_cache)?;
        let token = tree.node(n)?.token;
        let prob = dist.iter().find(|c| c.token == token).map(|c| c.prob as f64).unwrap_or(0.0);
        let new_log = if prob > 0.0 && log.is_finite() { log + prob.ln() } else { f64::NEG_INFINITY };
        let new_score = if new_log == f64::NEG_INFINITY { 0.0 } else { new_log.exp() };
        let entry = (new_log, new_score);
        score_cache.insert(n, entry);
        log = new_log;
        parent = n;
        if n == node { return Ok(entry); }
    }
    Ok((log, if log == f64::NEG_INFINITY { 0.0 } else { log.exp() }))
}

/// TreeGraft middle-drafter grafting.
///
/// Candidate pool = every node in the current tree not yet visited by this source (and below
/// `max_depth`). Edge probabilities and cumulative path scores are recomputed from this source's
/// own distribution along each root path; the Top-W positions by recomputed cumulative score are
/// selected and their Top-M children are attached **non-destructively**: existing branches (e.g.
/// from the small drafter) are retained and duplicate sibling tokens are skipped. Selected
/// positions are marked visited by this source; newly attached children remain unvisited so a
/// later graft step may extend them.
pub fn graft<S: DraftSource>(
    tree: &mut DraftTree,
    source: &mut S,
    config: &GraftConfig,
    step: u64,
) -> GraftOutcome {
    let sid = source.id();
    let kind = source.kind();
    let mut outcome = GraftOutcome::default();
    let mut dist_cache: BTreeMap<NodeId, Vec<Candidate>> = BTreeMap::new();
    let mut score_cache: BTreeMap<NodeId, (f64, f64)> = BTreeMap::new();
    score_cache.insert(ROOT, (0.0, 1.0));

    let len = tree.len();
    let mut pool: Vec<(NodeId, f64, u32, SourceId)> = Vec::new();
    for id in 0..len as NodeId {
        let Some(n) = tree.get(id) else { continue };
        if tree.is_visited_by(id, sid) { continue; }
        if n.depth >= config.max_depth { outcome.skipped_depth += 1; continue; }
        let (token, node_source) = (n.token, n.source);
        let score = if id == ROOT {
            1.0
        } else {
            match recomputed_path_score(tree, source, id, step, &mut dist_cache, &mut score_cache) {
                Ok((_, score)) => score,
                Err(_) => { outcome.skipped_invalid += 1; continue; }
            }
        };
        pool.push((id, score, token, node_source));
    }
    outcome.candidate_pool_size = pool.len();
    pool.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then(a.2.cmp(&b.2))
            .then(a.3.cmp(&b.3))
            .then(a.0.cmp(&b.0))
    });
    outcome.recomputed_scores = pool.iter().map(|x| (x.0, x.1)).collect();
    let selected: Vec<(NodeId, f64)> = pool.into_iter().take(config.top_w).map(|x| (x.0, x.1)).collect();

    for (parent, score) in selected {
        tree.mark_visited(parent, sid);
        tree.mark_expanded(parent, sid);
        outcome.selected.push(parent);
        outcome.selected_scores.push(score);
        let Some(parent_depth) = tree.get(parent).map(|n| n.depth) else {
            outcome.skipped_invalid += 1;
            continue;
        };
        if parent_depth >= config.max_depth { outcome.skipped_depth += 1; continue; }
        let cands = match cached_distribution(tree, source, parent, step, &mut dist_cache) {
            Ok(c) => c,
            Err(_) => { outcome.skipped_invalid += 1; continue; }
        };
        let mut attached = 0usize;
        for cand in cands {
            if attached >= config.top_m { break; }
            if tree.has_child_token(parent, cand.token) {
                outcome.skipped_duplicate += 1;
                continue;
            }
            if tree.len() >= config.max_nodes {
                outcome.skipped_cap += 1;
                break;
            }
            match tree.add_child(parent, cand.token, cand.prob, cand.source, kind, step) {
                Ok(id) => {
                    outcome.added.push(id);
                    attached += 1;
                }
                Err(_) => outcome.skipped_invalid += 1,
            }
        }
    }
    outcome
}

/// Convenience stateful driver for a small drafter + optional middle drafter workflow.
/// `last_generated` starts as `[ROOT]` so the first small step expands the root, and is replaced
/// by the nodes added in the most recent step (small or graft).
#[derive(Clone, Debug)]
pub struct TreeGraftSession {
    pub tree: DraftTree,
    pub config: GraftConfig,
    pub step: u64,
    pub last_generated: Vec<NodeId>,
}

impl TreeGraftSession {
    pub fn new(config: GraftConfig) -> Self {
        TreeGraftSession { tree: DraftTree::new(), config, step: 0, last_generated: vec![ROOT] }
    }

    pub fn step_small<S: DraftSource>(&mut self, source: &mut S) -> ExpansionOutcome {
        let out = expand_small(&mut self.tree, source, &self.config, self.step, &self.last_generated);
        self.step = self.step.wrapping_add(1);
        self.last_generated = out.added.clone();
        out
    }

    pub fn step_graft<S: DraftSource>(&mut self, source: &mut S) -> GraftOutcome {
        let out = graft(&mut self.tree, source, &self.config, self.step);
        self.step = self.step.wrapping_add(1);
        self.last_generated = out.added.clone();
        out
    }

    pub fn verification_plan(&self) -> VerificationPlan {
        build_verification_plan(&self.tree, self.config.verify_budget)
    }
}

/// One row of a flattened verification layout. `parent` is an index into the plan's node list
/// (`None` when the parent is the root), and `position` is the KV/sequence offset relative to the
/// root prefix (equal to `depth`; first drafted token is position 1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VerificationRow {
    pub node: NodeId,
    pub token: u32,
    pub parent: Option<usize>,
    pub depth: u32,
    pub position: usize,
    pub path_score: f64,
    pub edge_prob: f32,
}

/// Budgeted tree-verification plan. Arrays are parallel and topologically ordered (parent rows
/// appear before child rows). `nodes.len() <= budget` always; the root is represented only through
/// `parent_indices == None`, because verification rows correspond to drafted (non-root) tokens.
#[derive(Clone, Debug, PartialEq)]
pub struct VerificationPlan {
    pub nodes: Vec<NodeId>,
    pub parent_indices: Vec<Option<usize>>,
    pub depths: Vec<u32>,
    pub positions: Vec<usize>,
    pub path_scores: Vec<f64>,
    pub tokens: Vec<u32>,
    pub edge_probs: Vec<f32>,
    pub max_depth: u32,
    pub budget: usize,
    pub tree_nodes: usize,
    pub dropped_nodes: usize,
}

impl VerificationPlan {
    pub fn len(&self) -> usize { self.nodes.len() }
    pub fn is_empty(&self) -> bool { self.nodes.is_empty() }

    pub fn index_of(&self, node: NodeId) -> Option<usize> {
        self.nodes.iter().position(|&n| n == node)
    }

    pub fn row(&self, index: usize) -> Option<VerificationRow> {
        if index >= self.nodes.len() { return None; }
        Some(VerificationRow {
            node: self.nodes[index],
            token: self.tokens[index],
            parent: self.parent_indices[index],
            depth: self.depths[index],
            position: self.positions[index],
            path_score: self.path_scores[index],
            edge_prob: self.edge_probs[index],
        })
    }

    pub fn rows(&self) -> Vec<VerificationRow> {
        (0..self.len()).filter_map(|i| self.row(i)).collect()
    }

    pub fn validate(&self, tree: &DraftTree) -> Result<(), TreeError> {
        let n = self.nodes.len();
        if self.parent_indices.len() != n || self.depths.len() != n || self.positions.len() != n
            || self.path_scores.len() != n || self.tokens.len() != n || self.edge_probs.len() != n
        {
            return Err(TreeError::InvalidPlan("parallel arrays have different lengths".into()));
        }
        if n > self.budget {
            return Err(TreeError::InvalidPlan(format!("{} rows exceed budget {}", n, self.budget)));
        }
        let mut seen = BTreeSet::new();
        for i in 0..n {
            let node = self.nodes[i];
            if node == ROOT { return Err(TreeError::InvalidPlan("root must not be a verification row".into())); }
            if !seen.insert(node) { return Err(TreeError::InvalidPlan(format!("duplicate node {node}"))); }
            let dn = tree.node(node)?;
            if dn.token != self.tokens[i] { return Err(TreeError::InvalidPlan(format!("token mismatch at row {i}"))); }
            if dn.depth != self.depths[i] { return Err(TreeError::InvalidPlan(format!("depth mismatch at row {i}"))); }
            if self.positions[i] != self.depths[i] as usize {
                return Err(TreeError::InvalidPlan(format!("position mismatch at row {i}")));
            }
            if (dn.path_score - self.path_scores[i]).abs() > 1e-12 {
                return Err(TreeError::InvalidPlan(format!("path score mismatch at row {i}")));
            }
            match self.parent_indices[i] {
                None => {
                    if dn.parent != Some(ROOT) {
                        return Err(TreeError::InvalidPlan(format!("row {i} parent should be the root")));
                    }
                }
                Some(p) => {
                    if p >= i { return Err(TreeError::InvalidPlan(format!("parent row {p} not before row {i}"))); }
                    if dn.parent != Some(self.nodes[p]) {
                        return Err(TreeError::InvalidPlan(format!("parent mismatch at row {i}")));
                    }
                }
            }
        }
        if self.max_depth != self.depths.iter().copied().max().unwrap_or(0) {
            return Err(TreeError::InvalidPlan("max_depth does not match rows".into()));
        }
        Ok(())
    }
}

/// Build the budgeted verification plan, returning an error on malformed trees.
///
/// Non-root nodes are ranked by cumulative path score descending with deterministic tie-break
/// `(score, token, source, node id)`. Each node is greedily accepted together with any missing
/// ancestor chain while the total row count fits `budget`; nodes whose chain does not fit are
/// skipped and smaller later chains may still fit. Final rows are ordered by `(depth, node id)`.
pub fn try_build_verification_plan(tree: &DraftTree, budget: usize) -> Result<VerificationPlan, TreeError> {
    let len = tree.len();
    if len == 0 { return Err(TreeError::InvalidRoot); }
    let mut ranked: Vec<(NodeId, f64, u32, SourceId)> = Vec::new();
    for id in 1..len as NodeId {
        let n = tree.node(id)?;
        let _ = tree.ancestor_chain(id)?;
        ranked.push((id, n.path_score, n.token, n.source));
    }
    ranked.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then(a.2.cmp(&b.2))
            .then(a.3.cmp(&b.3))
            .then(a.0.cmp(&b.0))
    });
    let mut selected = vec![false; len];
    let mut count = 0usize;
    for (id, _, _, _) in ranked {
        if selected[id as usize] { continue; }
        let chain = tree.path_nodes(id)?;
        let missing: Vec<NodeId> = chain.into_iter().filter(|&n| !selected[n as usize]).collect();
        if missing.is_empty() { continue; }
        if count + missing.len() > budget { continue; }
        for n in missing {
            if !selected[n as usize] {
                selected[n as usize] = true;
                count += 1;
            }
        }
    }
    let mut selected_nodes: Vec<NodeId> = (1..len as NodeId).filter(|&id| selected[id as usize]).collect();
    selected_nodes.sort_by(|&a, &b| {
        let da = tree.node(a).map(|n| n.depth).unwrap_or(u32::MAX);
        let db = tree.node(b).map(|n| n.depth).unwrap_or(u32::MAX);
        da.cmp(&db).then(a.cmp(&b))
    });
    let index_of: BTreeMap<NodeId, usize> = selected_nodes.iter().enumerate().map(|(i, &n)| (n, i)).collect();
    let mut parent_indices = Vec::with_capacity(selected_nodes.len());
    let mut depths = Vec::with_capacity(selected_nodes.len());
    let mut positions = Vec::with_capacity(selected_nodes.len());
    let mut path_scores = Vec::with_capacity(selected_nodes.len());
    let mut tokens = Vec::with_capacity(selected_nodes.len());
    let mut edge_probs = Vec::with_capacity(selected_nodes.len());
    let mut max_depth = 0u32;
    for &id in &selected_nodes {
        let n = tree.node(id)?;
        let parent_index = match n.parent {
            Some(p) if p == ROOT => None,
            Some(p) => Some(*index_of.get(&p).ok_or_else(|| TreeError::MalformedParent { node: id, parent: p })?),
            None => return Err(TreeError::MissingParent { node: id }),
        };
        parent_indices.push(parent_index);
        depths.push(n.depth);
        positions.push(n.depth as usize);
        path_scores.push(n.path_score);
        tokens.push(n.token);
        edge_probs.push(n.edge_prob);
        max_depth = max_depth.max(n.depth);
    }
    let plan = VerificationPlan {
        nodes: selected_nodes,
        parent_indices,
        depths,
        positions,
        path_scores,
        tokens,
        edge_probs,
        max_depth,
        budget,
        tree_nodes: len,
        dropped_nodes: len.saturating_sub(1 + count),
    };
    plan.validate(tree)?;
    Ok(plan)
}

/// Infallible convenience wrapper around [`try_build_verification_plan`]; returns an empty plan if
/// the tree is malformed (callers that need the error should use the `try_` variant).
pub fn build_verification_plan(tree: &DraftTree, budget: usize) -> VerificationPlan {
    try_build_verification_plan(tree, budget).unwrap_or_else(|_| VerificationPlan {
        nodes: Vec::new(),
        parent_indices: Vec::new(),
        depths: Vec::new(),
        positions: Vec::new(),
        path_scores: Vec::new(),
        tokens: Vec::new(),
        edge_probs: Vec::new(),
        max_depth: 0,
        budget,
        tree_nodes: tree.len(),
        dropped_nodes: tree.len(),
    })
}

// ---------------------------------------------------------------------------------------------
// Root-aware verification layout (SoloSpec / TreeGraft runtime integration)
// ---------------------------------------------------------------------------------------------

/// Row index of the root token row in every [`TreeVerificationLayout`].
pub const TREE_LAYOUT_ROOT_ROW: usize = 0;

/// Clamp a requested total verification-row count (root row included) to runtime capacity.
/// Runtime capacity comes from the caller's KV/verification workspace, not a fixed constant.
pub fn clamp_verification_rows(requested_rows: usize, runtime_capacity_rows: usize) -> usize {
    requested_rows.min(runtime_capacity_rows)
}

/// Draft-row budget (excluding the mandatory root row) for a plan given a requested total row
/// count and runtime capacity.
pub fn clamp_verification_draft_budget(requested_rows: usize, runtime_capacity_rows: usize) -> usize {
    clamp_verification_rows(requested_rows, runtime_capacity_rows).saturating_sub(1)
}

/// Root-inclusive flattened verification layout suitable for CPU/GPU tree runtimes.
///
/// Row 0 is the root token row (`root_token`, `parents[0] == -1`, `depths[0] == 0`,
/// `positions[0] == 0`, `node_ids[0] == ROOT`). Rows `1..len` are the draft rows from a
/// [`VerificationPlan`], topologically ordered so every parent row precedes its children. `parents`
/// stores the parent row index (or `-1` for the root); `positions` are relative to the prefix with
/// the root at 0 and drafted tokens at their depth (first drafted token = 1). `ancestors[row]` is
/// the strict ancestor chain from the root row to the parent row, and `ancestor_masks[row]` is the
/// same relation as a little-endian bitset over layout row indices. `is_live[row]` flags rows the
/// runtime should verify (all true for layouts converted from a plan).
#[derive(Clone, Debug, PartialEq)]
pub struct TreeVerificationLayout {
    pub root_token: u32,
    pub tokens: Vec<u32>,
    pub parents: Vec<i32>,
    pub depths: Vec<u32>,
    pub positions: Vec<usize>,
    pub node_ids: Vec<NodeId>,
    pub is_live: Vec<bool>,
    pub parent_row: Vec<Option<usize>>,
    pub ancestors: Vec<Vec<usize>>,
    pub ancestor_masks: Vec<Vec<u64>>,
    pub max_verify_rows: usize,
    pub max_depth: u32,
    pub dropped_nodes: usize,
}

impl TreeVerificationLayout {
    /// Convert a budgeted [`VerificationPlan`] into a root-inclusive layout.
    ///
    /// The plan is not mutated: a root row is prepended at index 0. The conversion rejects
    /// plans whose rows plus the root exceed `max_verify_rows`, plans with malformed parent
    /// indices, cycles/non-topological parent references, depth/position mismatches, invalid
    /// ancestor chains, duplicate node ids, or duplicate sibling tokens (siblings are unique per
    /// parent row, matching [`DraftTree`]). Every error is a clear [`TreeError::InvalidPlan`] or
    /// [`TreeError::DuplicateToken`].
    pub fn from_plan(
        root_token: u32,
        plan: &VerificationPlan,
        max_verify_rows: usize,
    ) -> Result<Self, TreeError> {
        let n = plan.nodes.len();
        if plan.parent_indices.len() != n
            || plan.depths.len() != n
            || plan.positions.len() != n
            || plan.path_scores.len() != n
            || plan.tokens.len() != n
            || plan.edge_probs.len() != n
        {
            return Err(TreeError::InvalidPlan(
                "verification plan parallel arrays have different lengths".into(),
            ));
        }
        if max_verify_rows == 0 {
            return Err(TreeError::InvalidPlan(
                "verification layout needs at least one row for the root token (runtime capacity is 0)".into(),
            ));
        }
        let total = n.checked_add(1).ok_or_else(|| {
            TreeError::InvalidPlan("verification layout row count overflow".into())
        })?;
        if total > max_verify_rows {
            return Err(TreeError::InvalidPlan(format!(
                "verification layout requires {total} rows including the root row ({n} draft rows), \
                 but runtime capacity allows {max_verify_rows} rows ({} draft rows)",
                max_verify_rows.saturating_sub(1)
            )));
        }

        let mut tokens: Vec<u32> = Vec::with_capacity(total);
        let mut parents: Vec<i32> = Vec::with_capacity(total);
        let mut depths: Vec<u32> = Vec::with_capacity(total);
        let mut positions: Vec<usize> = Vec::with_capacity(total);
        let mut node_ids: Vec<NodeId> = Vec::with_capacity(total);
        let mut parent_row = Vec::with_capacity(total);
        let mut ancestors: Vec<Vec<usize>> = Vec::with_capacity(total);
        let mut seen_node_ids = BTreeSet::new();
        let mut seen_siblings: BTreeSet<(usize, u32)> = BTreeSet::new();

        tokens.push(root_token);
        parents.push(-1);
        depths.push(0);
        positions.push(0);
        node_ids.push(ROOT);
        parent_row.push(None);
        ancestors.push(Vec::new());
        seen_node_ids.insert(ROOT);

        for j in 0..n {
            let node = plan.nodes[j];
            if node == ROOT {
                return Err(TreeError::InvalidPlan(format!(
                    "plan row {j} uses reserved root node id {ROOT}"
                )));
            }
            if !seen_node_ids.insert(node) {
                return Err(TreeError::InvalidPlan(format!(
                    "duplicate node id {node} at plan row {j}"
                )));
            }
            let pr = match plan.parent_indices[j] {
                None => 0usize,
                Some(p) => {
                    if p >= n {
                        return Err(TreeError::InvalidPlan(format!(
                            "plan row {j} has out-of-range parent row index {p} (plan rows = {n})"
                        )));
                    }
                    if p == j {
                        return Err(TreeError::InvalidPlan(format!(
                            "cycle: plan row {j} is its own parent"
                        )));
                    }
                    if p > j {
                        return Err(TreeError::InvalidPlan(format!(
                            "plan row {j} parent index {p} does not precede it \
                             (cycle or non-topological row order)"
                        )));
                    }
                    p + 1
                }
            };
            let expected_depth = depths[pr].checked_add(1).ok_or_else(|| {
                TreeError::InvalidPlan(format!("depth overflow at plan row {j}"))
            })?;
            let depth = plan.depths[j];
            if depth != expected_depth {
                return Err(TreeError::InvalidPlan(format!(
                    "depth mismatch at plan row {j}: expected parent depth + 1 = {expected_depth}, got {depth}"
                )));
            }
            if plan.positions[j] != depth as usize {
                return Err(TreeError::InvalidPlan(format!(
                    "position mismatch at plan row {j}: expected relative prefix position {} (depth), got {}",
                    depth, plan.positions[j]
                )));
            }
            let token = plan.tokens[j];
            if !seen_siblings.insert((pr, token)) {
                return Err(TreeError::DuplicateToken {
                    parent: node_ids[pr],
                    token,
                });
            }
            let mut chain = ancestors[pr].clone();
            chain.push(pr);
            if chain.len() != depth as usize {
                return Err(TreeError::InvalidPlan(format!(
                    "ancestor chain length {} does not match depth {depth} at plan row {j}",
                    chain.len()
                )));
            }
            tokens.push(token);
            parents.push(pr as i32);
            depths.push(depth);
            positions.push(plan.positions[j]);
            node_ids.push(node);
            parent_row.push(Some(pr));
            ancestors.push(chain);
        }

        let words = total.div_ceil(64);
        let mut ancestor_masks = vec![vec![0u64; words]; total];
        for (row, chain) in ancestors.iter().enumerate() {
            for &anc in chain {
                ancestor_masks[row][anc / 64] |= 1u64 << (anc % 64);
            }
        }
        let max_depth = depths.iter().copied().max().unwrap_or(0);
        let layout = TreeVerificationLayout {
            root_token,
            tokens,
            parents,
            depths,
            positions,
            node_ids,
            is_live: vec![true; total],
            parent_row,
            ancestors,
            ancestor_masks,
            max_verify_rows,
            max_depth,
            dropped_nodes: plan.dropped_nodes,
        };
        layout.validate()?;
        Ok(layout)
    }

    /// Build a verification plan honoring `max_verify_rows` total rows including the root row,
    /// then prepend the root row. The effective draft budget is `max_verify_rows - 1`.
    pub fn from_tree(
        tree: &DraftTree,
        root_token: u32,
        max_verify_rows: usize,
    ) -> Result<Self, TreeError> {
        if max_verify_rows == 0 {
            return Err(TreeError::InvalidPlan(
                "verification layout needs at least one row for the root token (runtime capacity is 0)".into(),
            ));
        }
        let plan = try_build_verification_plan(tree, max_verify_rows - 1)?;
        Self::from_plan(root_token, &plan, max_verify_rows)
    }

    /// Build a layout from a tree with the requested row count clamped to the runtime capacity.
    pub fn from_tree_with_capacity(
        tree: &DraftTree,
        root_token: u32,
        requested_rows: usize,
        runtime_capacity_rows: usize,
    ) -> Result<Self, TreeError> {
        let rows = clamp_verification_rows(requested_rows, runtime_capacity_rows);
        Self::from_tree(tree, root_token, rows)
    }

    /// Draft-row budget (excluding the root row) after clamping to runtime capacity.
    pub fn draft_budget_for_capacity(requested_rows: usize, runtime_capacity_rows: usize) -> usize {
        clamp_verification_draft_budget(requested_rows, runtime_capacity_rows)
    }

    pub fn len(&self) -> usize { self.tokens.len() }
    pub fn row_count(&self) -> usize { self.tokens.len() }
    pub fn is_empty(&self) -> bool { self.tokens.is_empty() }
    pub fn capacity_rows(&self) -> usize { self.max_verify_rows }
    pub fn root_row(&self) -> usize { TREE_LAYOUT_ROOT_ROW }

    pub fn parent_of(&self, row: usize) -> Option<usize> {
        self.parent_row.get(row).copied().flatten()
    }

    pub fn is_live_row(&self, row: usize) -> bool {
        self.is_live.get(row).copied().unwrap_or(false)
    }

    pub fn live_rows(&self) -> Vec<usize> {
        (0..self.len()).filter(|&r| self.is_live_row(r)).collect()
    }

    pub fn live_count(&self) -> usize {
        self.is_live.iter().filter(|&&live| live).count()
    }

    /// Live child rows of `row`, in layout (ascending row / deterministic) order.
    pub fn children_of(&self, row: usize) -> Vec<usize> {
        if row >= self.len() { return Vec::new(); }
        (1..self.len())
            .filter(|&r| self.is_live_row(r) && self.parent_row.get(r).copied().flatten() == Some(row))
            .collect()
    }

    /// First live child row of `row` carrying `token` (duplicate siblings are forbidden in valid
    /// layouts, so this is unique).
    pub fn child_row_by_token(&self, row: usize, token: u32) -> Option<usize> {
        if row >= self.len() { return None; }
        (1..self.len()).find(|&r| {
            self.is_live_row(r)
                && self.parent_row.get(r).copied().flatten() == Some(row)
                && self.tokens[r] == token
        })
    }

    /// True when `ancestor` is a strict ancestor row of `row` (root row 0 is an ancestor of every
    /// non-root row). Uses the stored bitset.
    pub fn is_ancestor(&self, ancestor: usize, row: usize) -> bool {
        if ancestor >= self.len() || row >= self.len() { return false; }
        let word = ancestor / 64;
        self.ancestor_masks
            .get(row)
            .and_then(|m| m.get(word))
            .is_some_and(|w| (w >> (ancestor % 64)) & 1 != 0)
    }

    /// Strict ancestor row chain from the root row to the parent row (empty for the root).
    pub fn ancestor_chain(&self, row: usize) -> Option<&[usize]> {
        self.ancestors.get(row).map(Vec::as_slice)
    }

    /// Bitset of strict ancestor row indices for `row`.
    pub fn ancestor_mask(&self, row: usize) -> Option<&[u64]> {
        self.ancestor_masks.get(row).map(Vec::as_slice)
    }

    /// Walk parent links from `row` up to the root: `[row, parent, ..., 0]`.
    pub fn walk_to_root(&self, row: usize) -> Option<Vec<usize>> {
        if row >= self.len() { return None; }
        let mut out = Vec::new();
        let mut cur = row;
        let mut steps = 0usize;
        loop {
            out.push(cur);
            match self.parent_of(cur) {
                Some(p) => cur = p,
                None => break,
            }
            steps += 1;
            if steps > self.len() { return None; }
        }
        Some(out)
    }

    /// Root-to-row inclusive row chain (`[0, ..., row]`).
    pub fn path_rows(&self, row: usize) -> Option<Vec<usize>> {
        if row >= self.len() { return None; }
        let mut chain = self.ancestors.get(row)?.clone();
        chain.push(row);
        Some(chain)
    }

    /// Tokens along the root-to-row path, including the root token at index 0.
    pub fn path_tokens(&self, row: usize) -> Option<Vec<u32>> {
        self.path_rows(row).map(|rows| rows.into_iter().map(|r| self.tokens[r]).collect())
    }

    /// Drafted tokens along the path (root token row excluded).
    pub fn draft_path_tokens(&self, row: usize) -> Option<Vec<u32>> {
        self.path_rows(row).map(|rows| {
            rows.into_iter().filter(|&r| r != TREE_LAYOUT_ROOT_ROW).map(|r| self.tokens[r]).collect()
        })
    }

    /// Draft node ids along the root-to-row path, including the root `ROOT` sentinel at index 0.
    pub fn path_node_ids(&self, row: usize) -> Option<Vec<NodeId>> {
        self.path_rows(row).map(|rows| rows.into_iter().map(|r| self.node_ids[r]).collect())
    }

    /// Drafted node ids along the path (root row excluded).
    pub fn draft_path_node_ids(&self, row: usize) -> Option<Vec<NodeId>> {
        self.path_rows(row).map(|rows| {
            rows.into_iter().filter(|&r| r != TREE_LAYOUT_ROOT_ROW).map(|r| self.node_ids[r]).collect()
        })
    }

    /// Validate all structural invariants of the layout, mirroring the checks in [`from_plan`].
    pub fn validate(&self) -> Result<(), TreeError> {
        if self.tokens.is_empty() {
            return Err(TreeError::InvalidPlan("layout has no root row".into()));
        }
        let n = self.tokens.len();
        if self.parents.len() != n
            || self.depths.len() != n
            || self.positions.len() != n
            || self.node_ids.len() != n
            || self.is_live.len() != n
            || self.parent_row.len() != n
            || self.ancestors.len() != n
            || self.ancestor_masks.len() != n
        {
            return Err(TreeError::InvalidPlan("layout parallel arrays have different lengths".into()));
        }
        if n > self.max_verify_rows {
            return Err(TreeError::InvalidPlan(format!(
                "layout has {n} rows, exceeding runtime capacity {}",
                self.max_verify_rows
            )));
        }
        if self.parents[0] != -1 {
            return Err(TreeError::InvalidPlan("layout root parent must be -1".into()));
        }
        if self.depths[0] != 0 {
            return Err(TreeError::InvalidPlan("layout root depth must be 0".into()));
        }
        if self.positions[0] != 0 {
            return Err(TreeError::InvalidPlan("layout root position must be 0".into()));
        }
        if self.node_ids[0] != ROOT {
            return Err(TreeError::InvalidPlan("layout root node id must be ROOT".into()));
        }
        if self.parent_row[0].is_some() {
            return Err(TreeError::InvalidPlan("layout root parent_row must be None".into()));
        }
        if !self.ancestors[0].is_empty() {
            return Err(TreeError::InvalidPlan("layout root must have no ancestors".into()));
        }
        if !self.is_live[0] {
            return Err(TreeError::InvalidPlan("layout root row must be live".into()));
        }
        let words = n.div_ceil(64);
        let mut seen_nodes = BTreeSet::new();
        seen_nodes.insert(ROOT);
        let mut seen_siblings: BTreeSet<(usize, u32)> = BTreeSet::new();
        for row in 1..n {
            let p_i32 = self.parents[row];
            if p_i32 < 0 {
                return Err(TreeError::InvalidPlan(format!("layout row {row} has malformed parent {p_i32}")));
            }
            let p = p_i32 as usize;
            if p >= n {
                return Err(TreeError::InvalidPlan(format!(
                    "layout row {row} parent row {p} is out of range (rows = {n})"
                )));
            }
            if p >= row {
                return Err(TreeError::InvalidPlan(format!(
                    "cycle: layout row {row} parent row {p} does not precede it"
                )));
            }
            if self.parent_row[row] != Some(p) {
                return Err(TreeError::InvalidPlan(format!(
                    "layout row {row} parent_row {:?} does not match parent row {p}",
                    self.parent_row[row]
                )));
            }
            let expected_depth = self.depths[p].checked_add(1).ok_or_else(|| {
                TreeError::InvalidPlan(format!("depth overflow at layout row {row}"))
            })?;
            if self.depths[row] != expected_depth {
                return Err(TreeError::InvalidPlan(format!(
                    "depth mismatch at layout row {row}: expected parent depth + 1 = {expected_depth}, got {}",
                    self.depths[row]
                )));
            }
            if self.positions[row] != self.depths[row] as usize {
                return Err(TreeError::InvalidPlan(format!(
                    "position mismatch at layout row {row}: expected depth {}, got {}",
                    self.depths[row], self.positions[row]
                )));
            }
            let node = self.node_ids[row];
            if node == ROOT {
                return Err(TreeError::InvalidPlan(format!("layout row {row} uses reserved root node id")));
            }
            if !seen_nodes.insert(node) {
                return Err(TreeError::InvalidPlan(format!("duplicate node id {node} at layout row {row}")));
            }
            let token = self.tokens[row];
            if !seen_siblings.insert((p, token)) {
                return Err(TreeError::DuplicateToken { parent: self.node_ids[p], token });
            }
            let mut expected_chain = self.ancestors[p].clone();
            expected_chain.push(p);
            if self.ancestors[row] != expected_chain {
                return Err(TreeError::InvalidPlan(format!(
                    "invalid ancestor chain at layout row {row}"
                )));
            }
            if expected_chain.len() != self.depths[row] as usize {
                return Err(TreeError::InvalidPlan(format!(
                    "ancestor chain length {} does not match depth {} at layout row {row}",
                    expected_chain.len(), self.depths[row]
                )));
            }
        }
        for row in 0..n {
            let mask = &self.ancestor_masks[row];
            if mask.len() != words {
                return Err(TreeError::InvalidPlan(format!(
                    "ancestor mask at layout row {row} has {} words, expected {words}",
                    mask.len()
                )));
            }
            let mut expected = vec![0u64; words];
            for &anc in &self.ancestors[row] {
                if anc >= n || anc >= row {
                    return Err(TreeError::InvalidPlan(format!(
                        "invalid ancestor row {anc} at layout row {row}"
                    )));
                }
                expected[anc / 64] |= 1u64 << (anc % 64);
            }
            if *mask != expected {
                return Err(TreeError::InvalidPlan(format!(
                    "ancestor mask mismatch at layout row {row}"
                )));
            }
        }
        if self.max_depth != self.depths.iter().copied().max().unwrap_or(0) {
            return Err(TreeError::InvalidPlan("layout max_depth does not match rows".into()));
        }
        Ok(())
    }
}

/// Result of running the target-sampling-match law over a [`TreeVerificationLayout`].
#[derive(Clone, Debug, PartialEq)]
pub struct TargetSampledVerification {
    /// Accepted draft tokens along the committed path (excluding the final bonus token).
    pub accepted_tokens: Vec<u32>,
    /// Draft node ids along the accepted path (root excluded), matching `accepted_tokens`.
    pub committed_path: Vec<NodeId>,
    /// Layout rows along the accepted path (root row excluded), matching `accepted_tokens`.
    pub committed_rows: Vec<usize>,
    /// Final accepted node id, or ROOT when nothing was accepted.
    pub committed_node: NodeId,
    /// Bonus token emitted at the stopping row: the sampled target token on a child mismatch,
    /// or the target sample at a leaf.
    pub next_token: u32,
    /// Probability of `next_token` under the normalized target distribution at `stopped_row`.
    pub next_token_prob: f32,
    pub stopped_row: usize,
    pub stopped_node: NodeId,
    /// True when the stopping row had no live children (target sample bonus at a leaf).
    pub stopped_at_leaf: bool,
}

fn layout_row_target<'a>(
    layout: &TreeVerificationLayout,
    row: usize,
    row_targets: &'a [Vec<(u32, f32)>],
) -> Result<&'a [(u32, f32)], TreeError> {
    match row_targets.get(row) {
        Some(t) if !t.is_empty() => Ok(t),
        Some(_) => Err(TreeError::EmptyDistribution(layout.node_ids[row])),
        None => Err(TreeError::TargetMissing(layout.node_ids[row])),
    }
}

/// Greedy verification over a root-inclusive layout. `row_targets[row]` is the target
/// distribution conditioned on the prefix ending at that layout row (root row 0 included).
pub fn verify_layout_greedy(
    layout: &TreeVerificationLayout,
    row_targets: &[Vec<(u32, f32)>],
) -> Result<GreedyVerification, TreeError> {
    layout.validate()?;
    let mut row = TREE_LAYOUT_ROOT_ROW;
    let mut accepted_tokens = Vec::new();
    let mut committed_path = Vec::new();
    let mut visited = BTreeSet::new();
    for _ in 0..=layout.len() {
        if !visited.insert(row) { return Err(TreeError::Cycle(layout.node_ids[row])); }
        let target = layout_row_target(layout, row, row_targets)?;
        let child_rows = layout.children_of(row);
        let children: Vec<(u32, f32)> = child_rows.iter().map(|&r| (layout.tokens[r], 1.0)).collect();
        let step = ops::tree_greedy_step(target, &children)
            .ok_or(TreeError::EmptyDistribution(layout.node_ids[row]))?;
        match step {
            TreeAcceptStep::Accept { token } => {
                let child_row = layout.child_row_by_token(row, token).ok_or(
                    TreeError::ChildLinkMismatch { parent: layout.node_ids[row], child: layout.node_ids[row] },
                )?;
                accepted_tokens.push(token);
                committed_path.push(layout.node_ids[child_row]);
                row = child_row;
            }
            TreeAcceptStep::Emit { token } => {
                return Ok(GreedyVerification {
                    accepted_tokens,
                    committed_path,
                    committed_node: layout.node_ids[row],
                    next_token: token,
                    stopped_node: layout.node_ids[row],
                });
            }
        }
    }
    Err(TreeError::Cycle(layout.node_ids[row]))
}

/// Target-sampling-match verification over a root-inclusive layout.
///
/// At each live row the target sample is drawn from `row_targets[row]` (the effective target
/// distribution conditioned on the prefix ending at that row); a matching live child is accepted
/// and verification repeats at the child row, otherwise the target sample is emitted as bonus and
/// verification stops. One uniform is consumed from `rng` per visited row. This is the
/// target-sampling-match law from [`ops::tree_sampled_target_step`], not Leviathan child-q
/// rejection sampling.
pub fn verify_layout_sampled_target<F: FnMut() -> f64>(
    layout: &TreeVerificationLayout,
    row_targets: &[Vec<(u32, f32)>],
    rng: &mut F,
) -> Result<TargetSampledVerification, TreeError> {
    layout.validate()?;
    let mut row = TREE_LAYOUT_ROOT_ROW;
    let mut accepted_tokens = Vec::new();
    let mut committed_path = Vec::new();
    let mut committed_rows = Vec::new();
    let mut visited = BTreeSet::new();
    for _ in 0..=layout.len() {
        if !visited.insert(row) { return Err(TreeError::Cycle(layout.node_ids[row])); }
        let target = layout_row_target(layout, row, row_targets)?;
        let child_rows = layout.children_of(row);
        let children: Vec<(u32, f32)> = child_rows.iter().map(|&r| (layout.tokens[r], 1.0)).collect();
        let step = ops::tree_sampled_target_step(target, &children, rng)
            .ok_or(TreeError::EmptyDistribution(layout.node_ids[row]))?;
        match step {
            TreeAcceptStep::Accept { token } => {
                let child_row = layout.child_row_by_token(row, token).ok_or(
                    TreeError::ChildLinkMismatch { parent: layout.node_ids[row], child: layout.node_ids[row] },
                )?;
                accepted_tokens.push(token);
                committed_path.push(layout.node_ids[child_row]);
                committed_rows.push(child_row);
                row = child_row;
            }
            TreeAcceptStep::Emit { token } => {
                let norm = ops::dist_normalize(target);
                let next_token_prob = norm
                    .iter()
                    .find(|(t, _)| *t == token)
                    .map(|(_, p)| *p)
                    .unwrap_or(0.0);
                return Ok(TargetSampledVerification {
                    accepted_tokens,
                    committed_path,
                    committed_rows,
                    committed_node: layout.node_ids[row],
                    next_token: token,
                    next_token_prob,
                    stopped_row: row,
                    stopped_node: layout.node_ids[row],
                    stopped_at_leaf: child_rows.is_empty(),
                });
            }
        }
    }
    Err(TreeError::Cycle(layout.node_ids[row]))
}

/// Convenience wrapper around [`verify_layout_sampled_target`] with a seeded [`TreeRng`].
pub fn verify_layout_sampled_target_seeded(
    layout: &TreeVerificationLayout,
    row_targets: &[Vec<(u32, f32)>],
    seed: u64,
) -> Result<TargetSampledVerification, TreeError> {
    let mut rng = TreeRng::new(seed);
    let mut draw = || rng.uniform();
    verify_layout_sampled_target(layout, row_targets, &mut draw)
}

/// Result of greedy tree verification.
#[derive(Clone, Debug, PartialEq)]
pub struct GreedyVerification {
    /// Draft tokens accepted along the committed path (excluding the bonus/next token).
    pub accepted_tokens: Vec<u32>,
    /// Committed draft nodes along the accepted path (root excluded), matching `accepted_tokens`.
    pub committed_path: Vec<NodeId>,
    /// Final node of `committed_path`, or the root when nothing was accepted.
    pub committed_node: NodeId,
    /// Target argmax token emitted at the stopping node.
    pub next_token: u32,
    /// The node whose target distribution produced `next_token`.
    pub stopped_node: NodeId,
}

/// Result of sampled tree verification.
#[derive(Clone, Debug, PartialEq)]
pub struct SampledVerification {
    pub accepted_tokens: Vec<u32>,
    pub committed_path: Vec<NodeId>,
    pub committed_node: NodeId,
    /// The bonus / next token emitted at the stopping node (from residual or leaf target).
    pub next_token: u32,
    /// Probability of `next_token` under the target distribution at `stopped_node`.
    pub next_token_prob: f32,
    /// Node where a proposal was rejected and the residual distribution was sampled; `None` when
    /// verification stopped because the current node had no usable children.
    pub rejected_at: Option<NodeId>,
    pub stopped_node: NodeId,
}

fn target_at<'a>(
    node: NodeId,
    root_target: &'a [(u32, f32)],
    node_targets: &'a [Vec<(u32, f32)>],
) -> Result<&'a [(u32, f32)], TreeError> {
    if node == ROOT {
        if root_target.is_empty() { return Err(TreeError::EmptyDistribution(ROOT)); }
        return Ok(root_target);
    }
    match node_targets.get(node as usize) {
        Some(t) if !t.is_empty() => Ok(t),
        _ => Err(TreeError::TargetMissing(node)),
    }
}

fn child_pairs(tree: &DraftTree, parent: NodeId) -> Result<Vec<(u32, f32)>, TreeError> {
    let children = tree.children(parent)?.to_vec();
    let mut out = Vec::with_capacity(children.len());
    for cid in children {
        let n = tree.node(cid)?;
        out.push((n.token, n.edge_prob));
    }
    Ok(out)
}

/// Greedy tree-aware verification: at each node take the target argmax; accept the matching draft
/// child if present and continue below it, otherwise emit the target argmax and stop. On a linear
/// chain this is exactly linear greedy speculative decoding; on a tree it selects the unique child
/// matching the target argmax (siblings never affect each other).
pub fn verify_greedy(
    tree: &DraftTree,
    root_target: &[(u32, f32)],
    node_targets: &[Vec<(u32, f32)>],
) -> Result<GreedyVerification, TreeError> {
    tree.validate()?;
    let mut current = ROOT;
    let mut visited = BTreeSet::new();
    let mut accepted_tokens = Vec::new();
    let mut committed_path = Vec::new();
    let max_steps = tree.len() + 1;
    for _ in 0..max_steps {
        if !visited.insert(current) { return Err(TreeError::Cycle(current)); }
        let target = target_at(current, root_target, node_targets)?;
        let children = child_pairs(tree, current)?;
        let step = ops::tree_greedy_step(target, &children)
            .ok_or(TreeError::EmptyDistribution(current))?;
        match step {
            TreeAcceptStep::Accept { token } => {
                let Some(child) = tree.child_by_token(current, token) else {
                    return Err(TreeError::ChildLinkMismatch { parent: current, child: current });
                };
                accepted_tokens.push(token);
                committed_path.push(child);
                current = child;
            }
            TreeAcceptStep::Emit { token } => {
                return Ok(GreedyVerification {
                    accepted_tokens,
                    committed_path,
                    committed_node: current,
                    next_token: token,
                    stopped_node: current,
                });
            }
        }
    }
    Err(TreeError::Cycle(current))
}

/// Sampled tree-aware verification preserving the exact target distribution over paths and tokens.
///
/// `rng` is a callback returning uniforms in `[0, 1)`; see [`TreeRng`] / [`verify_sampled_seeded`]
/// for a deterministic seeded implementation. At each node the available child edge weights are
/// normalized into a conditional proposal over the tree branches, a child is sampled and accepted
/// with `min(1, p/q)`, or on rejection the residual `max(p - q, 0)` is sampled and the path stops.
/// Target distributions at nodes are conditional on the root-to-node prefix (shared-prefix
/// conditionals), so branches remain independent given their common prefix.
pub fn verify_sampled<F: FnMut() -> f64>(
    tree: &DraftTree,
    root_target: &[(u32, f32)],
    node_targets: &[Vec<(u32, f32)>],
    rng: &mut F,
) -> Result<SampledVerification, TreeError> {
    tree.validate()?;
    let mut current = ROOT;
    let mut visited = BTreeSet::new();
    let mut accepted_tokens = Vec::new();
    let mut committed_path = Vec::new();
    let max_steps = tree.len() + 1;
    for _ in 0..max_steps {
        if !visited.insert(current) { return Err(TreeError::Cycle(current)); }
        let target = target_at(current, root_target, node_targets)?;
        let children = child_pairs(tree, current)?;
        let has_children = children.iter().any(|&(_, p)| p.is_finite() && p > 0.0);
        let step = ops::tree_sampled_step(target, &children, rng)
            .ok_or(TreeError::EmptyDistribution(current))?;
        match step {
            TreeAcceptStep::Accept { token } => {
                let Some(child) = tree.child_by_token(current, token) else {
                    return Err(TreeError::ChildLinkMismatch { parent: current, child: current });
                };
                accepted_tokens.push(token);
                committed_path.push(child);
                current = child;
            }
            TreeAcceptStep::Emit { token } => {
                let norm = ops::dist_normalize(target);
                let next_token_prob = norm.iter().find(|(t, _)| *t == token).map(|(_, p)| *p).unwrap_or(0.0);
                let rejected_at = if has_children { Some(current) } else { None };
                return Ok(SampledVerification {
                    accepted_tokens,
                    committed_path,
                    committed_node: current,
                    next_token: token,
                    next_token_prob,
                    rejected_at,
                    stopped_node: current,
                });
            }
        }
    }
    Err(TreeError::Cycle(current))
}

/// Deterministic SplitMix64-based RNG for [`verify_sampled`] / tests.
#[derive(Clone, Debug)]
pub struct TreeRng {
    state: u64,
}

impl TreeRng {
    pub fn new(seed: u64) -> Self {
        TreeRng { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    pub fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Convenience wrapper around [`verify_sampled`] using a seeded [`TreeRng`].
pub fn verify_sampled_seeded(
    tree: &DraftTree,
    root_target: &[(u32, f32)],
    node_targets: &[Vec<(u32, f32)>],
    seed: u64,
) -> Result<SampledVerification, TreeError> {
    let mut rng = TreeRng::new(seed);
    let mut draw = || rng.uniform();
    verify_sampled(tree, root_target, node_targets, &mut draw)
}

// ---------------------------------------------------------------------------------------------
// Online scheduler
// ---------------------------------------------------------------------------------------------

/// Signals computed from the current draft tree, used as scheduler features.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TreeSignals {
    pub tree_size: usize,
    pub max_depth: u32,
    pub frontier_size: usize,
    pub frontier_entropy: f32,
    pub best_path_score: f32,
    pub second_path_score: f32,
    pub path_score_gap: f32,
}

impl TreeSignals {
    /// Extract deterministic tree signals: leaves (frontier) excluding the root, Shannon entropy
    /// (nats) of normalized leaf path scores, and the gap between the best and second-best leaf.
    pub fn from_tree(tree: &DraftTree) -> Self {
        let tree_size = tree.len();
        if tree_size == 0 { return TreeSignals::default(); }
        let mut max_depth = 0u32;
        let mut leaves: Vec<f32> = Vec::new();
        for id in 1..tree_size as NodeId {
            let Some(n) = tree.get(id) else { continue };
            max_depth = max_depth.max(n.depth);
            if n.children.is_empty() { leaves.push(n.path_score as f32); }
        }
        let frontier_size = leaves.len();
        let mut scores = leaves.clone();
        scores.sort_by(|a, b| b.total_cmp(a));
        let best_path_score = scores.first().copied().unwrap_or(0.0).max(0.0);
        let second_path_score = scores.get(1).copied().unwrap_or(0.0).max(0.0);
        let path_score_gap = (best_path_score - second_path_score).max(0.0);
        let total: f64 = leaves.iter().map(|&s| s.max(0.0) as f64).sum();
        let frontier_entropy = if total > 0.0 {
            let mut h = 0.0f64;
            for &s in &leaves {
                let p = s.max(0.0) as f64 / total;
                if p > 0.0 { h -= p * p.ln(); }
            }
            h as f32
        } else {
            0.0
        };
        TreeSignals {
            tree_size,
            max_depth,
            frontier_size,
            frontier_entropy,
            best_path_score,
            second_path_score,
            path_score_gap,
        }
    }
}

/// Runtime context supplied to the online scheduler each step.
#[derive(Clone, Debug)]
pub struct RuntimeContext {
    pub step: u64,
    /// Verification row budget available this step.
    pub budget: usize,
    /// Small drafter throughput (tokens/s), used as a feature/stat.
    pub draft_speed_tps: f32,
    /// Draft cost estimate in microseconds per token.
    pub draft_cost_us: f32,
    /// Estimated cost ratio of middle drafter vs small drafter (>= 1 means middle is more expensive).
    pub middle_cost_ratio: f32,
    /// Whether a middle drafter is configured/available.
    pub middle_available: bool,
}

impl Default for RuntimeContext {
    fn default() -> Self {
        RuntimeContext {
            step: 0,
            budget: 64,
            draft_speed_tps: 100.0,
            draft_cost_us: 100.0,
            middle_cost_ratio: 1.5,
            middle_available: true,
        }
    }
}

impl RuntimeContext {
    pub fn new(step: u64, budget: usize) -> Self {
        RuntimeContext { step, budget, ..Default::default() }
    }
}

/// Online scheduler history/state. All history vectors are bounded by `max_history` and ordered
/// oldest-first, giving deterministic feature extraction.
#[derive(Clone, Debug, PartialEq)]
pub struct SchedulerState {
    pub call_history: Vec<bool>,
    pub accept_history: Vec<f32>,
    pub max_history: usize,
    pub calls: u64,
    pub skips: u64,
    pub last_margin: f32,
    pub last_decision: Option<bool>,
}

impl Default for SchedulerState {
    fn default() -> Self {
        SchedulerState {
            call_history: Vec::new(),
            accept_history: Vec::new(),
            max_history: 32,
            calls: 0,
            skips: 0,
            last_margin: 0.0,
            last_decision: None,
        }
    }
}

/// Feature names in the exact order of [`extract_scheduler_features`].
pub const SCHEDULER_FEATURE_NAMES: [&str; 14] = [
    "step_frac",
    "budget_fill",
    "draft_speed",
    "draft_cost",
    "middle_cost",
    "call_rate",
    "last_called",
    "accept_rate",
    "tree_size",
    "tree_depth",
    "frontier_size",
    "frontier_entropy",
    "path_score_gap",
    "best_path_score",
];

pub const SCHEDULER_FEATURE_COUNT: usize = SCHEDULER_FEATURE_NAMES.len();

fn saturating_feature(x: f32, scale: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 { return 0.0; }
    (x / (x + scale)).clamp(0.0, 1.0)
}

/// Extract the deterministic feature vector for the scheduler. All features are finite and
/// normalized to roughly [0, 1].
pub fn extract_scheduler_features(
    ctx: &RuntimeContext,
    signals: &TreeSignals,
    state: &SchedulerState,
) -> Vec<f32> {
    let step = ctx.step as f32;
    let step_frac = if step >= 0.0 && step.is_finite() { step / (step + 32.0) } else { 0.0 };
    let budget = ctx.budget.max(1) as f32;
    let budget_fill = ((signals.tree_size as f32) / budget).clamp(0.0, 4.0) / 4.0;
    let draft_speed = saturating_feature(ctx.draft_speed_tps, 100.0);
    let draft_cost = saturating_feature(ctx.draft_cost_us, 1000.0);
    let middle_cost = saturating_feature(ctx.middle_cost_ratio.max(0.0), 1.0);
    let call_rate = if state.call_history.is_empty() {
        0.0
    } else {
        state.call_history.iter().filter(|&&c| c).count() as f32 / state.call_history.len() as f32
    };
    let last_called = match state.last_decision {
        Some(true) => 1.0,
        _ => 0.0,
    };
    let accept_rate = if state.accept_history.is_empty() {
        0.5
    } else {
        (state.accept_history.iter().sum::<f32>() / state.accept_history.len() as f32).clamp(0.0, 1.0)
    };
    let tree_size = saturating_feature(signals.tree_size as f32, 64.0);
    let tree_depth = saturating_feature(signals.max_depth as f32, 8.0);
    let frontier_size = saturating_feature(signals.frontier_size as f32, 16.0);
    let entropy = if signals.frontier_entropy.is_finite() { signals.frontier_entropy.max(0.0) } else { 0.0 };
    let frontier_entropy = entropy / (entropy + 1.0);
    let gap = if signals.path_score_gap.is_finite() { signals.path_score_gap.max(0.0) } else { 0.0 };
    let path_score_gap = gap / (gap + 1.0);
    let best_path_score = if signals.best_path_score.is_finite() {
        signals.best_path_score.clamp(0.0, 1.0)
    } else {
        0.0
    };
    vec![
        step_frac.clamp(0.0, 1.0),
        budget_fill.clamp(0.0, 1.0),
        draft_speed,
        draft_cost,
        middle_cost,
        call_rate.clamp(0.0, 1.0),
        last_called,
        accept_rate,
        tree_size,
        tree_depth,
        frontier_size,
        frontier_entropy,
        path_score_gap,
        best_path_score,
    ]
}

/// Deterministic fallback heuristic margin (> 0 means call the middle drafter).
fn heuristic_margin(
    ctx: &RuntimeContext,
    signals: &TreeSignals,
    state: &SchedulerState,
    features: &[f32],
) -> f32 {
    if !ctx.middle_available || ctx.budget == 0 {
        return -1.0;
    }
    let accept = if state.accept_history.is_empty() {
        0.5
    } else {
        (state.accept_history.iter().sum::<f32>() / state.accept_history.len() as f32).clamp(0.0, 1.0)
    };
    let call_rate = features.get(5).copied().unwrap_or(0.0);
    let budget_fill = features.get(1).copied().unwrap_or(0.0);
    let entropy_norm = features.get(11).copied().unwrap_or(0.0);
    let gap_norm = features.get(12).copied().unwrap_or(0.0);
    let cost_extra = (ctx.middle_cost_ratio.max(1.0) - 1.5).max(0.0).min(8.0);

    let mut margin = 0.0f32;
    margin += (0.55 - accept) * 2.0;
    margin += (0.5 - call_rate) * 0.4;
    margin += entropy_norm * 0.2;
    margin -= budget_fill * 1.0;
    margin -= cost_extra * 0.1;
    margin -= gap_norm * 0.15;
    if signals.tree_size == 0 { margin -= 1.0; }
    margin
}

/// Version of the JSON scheduler weights format.
pub const SCHEDULER_WEIGHTS_VERSION: u32 = 1;

fn default_weights_version() -> u32 { SCHEDULER_WEIGHTS_VERSION }

/// Externally trained margin predictor: either a linear model over [`SCHEDULER_FEATURE_NAMES`]
/// or a one-hidden-layer tanh MLP. Serialized as versioned JSON.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SchedulerWeights {
    #[serde(default = "default_weights_version")]
    pub version: u32,
    #[serde(default)]
    pub feature_names: Vec<String>,
    #[serde(default)]
    pub linear: Option<Vec<f32>>,
    /// Output bias for both linear and MLP forms.
    #[serde(default)]
    pub bias: f32,
    /// MLP hidden rows (each row has one weight per feature).
    #[serde(default)]
    pub hidden_weights: Vec<Vec<f32>>,
    #[serde(default)]
    pub hidden_bias: Vec<f32>,
    /// MLP output weights (one per hidden unit).
    #[serde(default)]
    pub output_weights: Vec<f32>,
}

impl SchedulerWeights {
    pub fn linear(weights: Vec<f32>, bias: f32) -> Self {
        SchedulerWeights {
            version: SCHEDULER_WEIGHTS_VERSION,
            feature_names: Vec::new(),
            linear: Some(weights),
            bias,
            hidden_weights: Vec::new(),
            hidden_bias: Vec::new(),
            output_weights: Vec::new(),
        }
    }

    pub fn mlp(
        hidden_weights: Vec<Vec<f32>>,
        hidden_bias: Vec<f32>,
        output_weights: Vec<f32>,
        bias: f32,
    ) -> Self {
        SchedulerWeights {
            version: SCHEDULER_WEIGHTS_VERSION,
            feature_names: Vec::new(),
            linear: None,
            bias,
            hidden_weights,
            hidden_bias,
            output_weights,
        }
    }

    pub fn validate(&self, n_features: usize) -> Result<(), SchedulerError> {
        if self.version != SCHEDULER_WEIGHTS_VERSION {
            return Err(SchedulerError::UnsupportedVersion(self.version));
        }
        if !self.feature_names.is_empty() {
            if self.feature_names.len() != n_features {
                return Err(SchedulerError::FeatureNamesMismatch);
            }
            for (got, want) in self.feature_names.iter().zip(SCHEDULER_FEATURE_NAMES.iter()) {
                if got != want { return Err(SchedulerError::FeatureNamesMismatch); }
            }
        }
        let has_linear = self.linear.is_some();
        let has_mlp = !self.hidden_weights.is_empty();
        if has_linear == has_mlp {
            return Err(SchedulerError::InvalidWeights(
                "exactly one of linear weights or MLP hidden weights must be set".into(),
            ));
        }
        if !self.bias.is_finite() {
            return Err(SchedulerError::InvalidWeights("non-finite bias".into()));
        }
        if let Some(lin) = &self.linear {
            if lin.len() != n_features {
                return Err(SchedulerError::FeatureCount { expected: n_features, got: lin.len() });
            }
            if lin.iter().any(|w| !w.is_finite()) {
                return Err(SchedulerError::InvalidWeights("non-finite linear weight".into()));
            }
        }
        if has_mlp {
            if self.hidden_bias.len() != self.hidden_weights.len() {
                return Err(SchedulerError::InvalidWeights(
                    "hidden_bias length must match hidden_weights rows".into(),
                ));
            }
            if self.output_weights.len() != self.hidden_weights.len() {
                return Err(SchedulerError::InvalidWeights(
                    "output_weights length must match hidden_weights rows".into(),
                ));
            }
            for (i, row) in self.hidden_weights.iter().enumerate() {
                if row.len() != n_features {
                    return Err(SchedulerError::FeatureCount { expected: n_features, got: row.len() });
                }
                if row.iter().any(|w| !w.is_finite()) || !self.hidden_bias[i].is_finite() || !self.output_weights[i].is_finite() {
                    return Err(SchedulerError::InvalidWeights(format!("non-finite MLP weight in row {i}")));
                }
            }
        }
        Ok(())
    }

    fn predict_unchecked(&self, features: &[f32]) -> f32 {
        if let Some(lin) = &self.linear {
            let mut out = self.bias;
            for (w, x) in lin.iter().zip(features.iter()) { out += *w * *x; }
            return out;
        }
        let mut out = self.bias;
        for (j, row) in self.hidden_weights.iter().enumerate() {
            let mut z = self.hidden_bias[j];
            for (w, x) in row.iter().zip(features.iter()) { z += *w * *x; }
            out += self.output_weights[j] * z.tanh();
        }
        out
    }

    pub fn predict(&self, features: &[f32]) -> Result<f32, SchedulerError> {
        self.validate(SCHEDULER_FEATURE_COUNT)?;
        if features.len() != SCHEDULER_FEATURE_COUNT {
            return Err(SchedulerError::FeatureCount { expected: SCHEDULER_FEATURE_COUNT, got: features.len() });
        }
        Ok(self.predict_unchecked(features))
    }

    pub fn from_json(json: &str) -> Result<Self, SchedulerError> {
        let w: SchedulerWeights = serde_json::from_str(json).map_err(|e| SchedulerError::Json(e.to_string()))?;
        w.validate(SCHEDULER_FEATURE_COUNT)?;
        Ok(w)
    }

    pub fn to_json(&self) -> Result<String, SchedulerError> {
        self.validate(SCHEDULER_FEATURE_COUNT)?;
        serde_json::to_string(self).map_err(|e| SchedulerError::Json(e.to_string()))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SchedulerError {
    UnsupportedVersion(u32),
    InvalidWeights(String),
    FeatureCount { expected: usize, got: usize },
    FeatureNamesMismatch,
    Json(String),
}

impl fmt::Display for SchedulerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SchedulerError::UnsupportedVersion(v) => write!(f, "unsupported scheduler weights version {v}"),
            SchedulerError::InvalidWeights(m) => write!(f, "invalid scheduler weights: {m}"),
            SchedulerError::FeatureCount { expected, got } => {
                write!(f, "scheduler feature count mismatch: expected {expected}, got {got}")
            }
            SchedulerError::FeatureNamesMismatch => write!(f, "scheduler feature names do not match"),
            SchedulerError::Json(m) => write!(f, "scheduler weights JSON error: {m}"),
        }
    }
}

impl std::error::Error for SchedulerError {}

/// Scheduler decision with the features/margin used, for logging and tests.
#[derive(Clone, Debug, PartialEq)]
pub struct SchedulerDecision {
    pub call_middle: bool,
    pub margin: f32,
    pub features: Vec<f32>,
    pub used_weights: bool,
    pub reason: String,
}

/// Log record emitted for every decision.
#[derive(Clone, Debug, PartialEq)]
pub struct SchedulerLogEntry {
    pub step: u64,
    pub call_middle: bool,
    pub margin: f32,
    pub used_weights: bool,
    pub features: Vec<f32>,
    pub calls: u64,
    pub skips: u64,
    pub reason: String,
}

impl SchedulerLogEntry {
    pub fn named_features(&self) -> Vec<(&'static str, f32)> {
        SCHEDULER_FEATURE_NAMES.iter().enumerate()
            .map(|(i, &name)| (name, self.features.get(i).copied().unwrap_or(0.0)))
            .collect()
    }
}

/// Online call/skip scheduler for the middle drafter.
pub struct OnlineScheduler {
    weights: Option<SchedulerWeights>,
    state: SchedulerState,
    log: Vec<SchedulerLogEntry>,
    log_cap: usize,
    hook: Option<Box<dyn FnMut(&SchedulerLogEntry)>>,
}

impl fmt::Debug for OnlineScheduler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OnlineScheduler")
            .field("weights", &self.weights.is_some())
            .field("state", &self.state)
            .field("log_len", &self.log.len())
            .field("log_cap", &self.log_cap)
            .finish()
    }
}

impl OnlineScheduler {
    /// Heuristic-only scheduler (no externally trained weights).
    pub fn heuristic() -> Self {
        OnlineScheduler { weights: None, state: SchedulerState::default(), log: Vec::new(), log_cap: 256, hook: None }
    }

    pub fn with_weights(weights: SchedulerWeights) -> Result<Self, SchedulerError> {
        weights.validate(SCHEDULER_FEATURE_COUNT)?;
        Ok(OnlineScheduler {
            weights: Some(weights),
            state: SchedulerState::default(),
            log: Vec::new(),
            log_cap: 256,
            hook: None,
        })
    }

    pub fn from_json(json: &str) -> Result<Self, SchedulerError> {
        Self::with_weights(SchedulerWeights::from_json(json)?)
    }

    pub fn weights(&self) -> Option<&SchedulerWeights> { self.weights.as_ref() }
    pub fn state(&self) -> &SchedulerState { &self.state }
    pub fn state_mut(&mut self) -> &mut SchedulerState { &mut self.state }
    pub fn log(&self) -> &[SchedulerLogEntry] { &self.log }
    pub fn set_log_cap(&mut self, cap: usize) { self.log_cap = cap; }

    pub fn set_log_hook<F>(&mut self, hook: F)
    where
        F: FnMut(&SchedulerLogEntry) + 'static,
    {
        self.hook = Some(Box::new(hook));
    }

    pub fn extract_features(&self, ctx: &RuntimeContext, signals: &TreeSignals) -> Vec<f32> {
        extract_scheduler_features(ctx, signals, &self.state)
    }

    /// Predict the margin (> 0 favors calling the middle drafter) without mutating history.
    pub fn predict_margin(&self, ctx: &RuntimeContext, signals: &TreeSignals) -> f32 {
        let features = extract_scheduler_features(ctx, signals, &self.state);
        match &self.weights {
            Some(w) => w.predict_unchecked(&features),
            None => heuristic_margin(ctx, signals, &self.state, &features),
        }
    }

    /// Decide whether to call the middle drafter, update call/skip history and emit a log record.
    /// Decision rule: `margin > 0`, additionally gated on `ctx.middle_available` and `budget > 0`.
    pub fn decide(&mut self, ctx: &RuntimeContext, signals: &TreeSignals) -> SchedulerDecision {
        let features = extract_scheduler_features(ctx, signals, &self.state);
        let (margin, used_weights) = match &self.weights {
            Some(w) => (w.predict_unchecked(&features), true),
            None => (heuristic_margin(ctx, signals, &self.state, &features), false),
        };
        let call_middle = margin > 0.0 && ctx.middle_available && ctx.budget > 0;
        let reason = if margin <= 0.0 {
            "margin<=0".to_string()
        } else if !ctx.middle_available {
            "middle_unavailable".to_string()
        } else if ctx.budget == 0 {
            "no_budget".to_string()
        } else if used_weights {
            "weights".to_string()
        } else {
            "heuristic".to_string()
        };
        self.state.last_margin = margin;
        self.state.last_decision = Some(call_middle);
        if self.state.max_history > 0 {
            self.state.call_history.push(call_middle);
            if self.state.call_history.len() > self.state.max_history {
                let excess = self.state.call_history.len() - self.state.max_history;
                self.state.call_history.drain(..excess);
            }
        }
        if call_middle { self.state.calls += 1; } else { self.state.skips += 1; }
        let entry = SchedulerLogEntry {
            step: ctx.step,
            call_middle,
            margin,
            used_weights,
            features: features.clone(),
            calls: self.state.calls,
            skips: self.state.skips,
            reason: reason.clone(),
        };
        if self.log_cap > 0 {
            self.log.push(entry.clone());
            if self.log.len() > self.log_cap {
                let excess = self.log.len() - self.log_cap;
                self.log.drain(..excess);
            }
        }
        if let Some(hook) = self.hook.as_mut() { hook(&entry); }
        SchedulerDecision { call_middle, margin, features, used_weights, reason }
    }

    /// Record the observed acceptance outcome of a verification step; returns the acceptance rate
    /// `accepted_tokens / verified_tokens` (0 when `verified_tokens == 0`).
    pub fn record_outcome(&mut self, accepted_tokens: usize, verified_tokens: usize) -> f32 {
        let rate = if verified_tokens == 0 {
            0.0
        } else {
            (accepted_tokens as f32 / verified_tokens as f32).clamp(0.0, 1.0)
        };
        if self.state.max_history > 0 {
            self.state.accept_history.push(rate);
            if self.state.accept_history.len() > self.state.max_history {
                let excess = self.state.accept_history.len() - self.state.max_history;
                self.state.accept_history.drain(..excess);
            }
        }
        rate
    }

    pub fn clear_history(&mut self) {
        self.state.call_history.clear();
        self.state.accept_history.clear();
        self.state.last_decision = None;
        self.state.last_margin = 0.0;
        self.state.calls = 0;
        self.state.skips = 0;
        self.log.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn token_dist(pairs: &[(u32, f32)]) -> Vec<(u32, f32)> {
        let total: f32 = pairs.iter().map(|x| x.1).sum();
        pairs.iter().map(|&(t, p)| (t, p / total)).collect()
    }

    #[test]
    fn tree_add_child_and_paths() {
        let mut t = DraftTree::new();
        let a = t.add_child(ROOT, 10, 0.5, 1, DraftSourceKind::Small, 0).unwrap();
        let b = t.add_child(a, 20, 0.4, 1, DraftSourceKind::Small, 1).unwrap();
        let c = t.add_child(ROOT, 30, 0.25, 1, DraftSourceKind::Small, 0).unwrap();
        assert_eq!(a, 1);
        assert_eq!(c, 3);
        assert_eq!(t.path_tokens(b).unwrap(), vec![10, 20]);
        assert_eq!(t.path_nodes(b).unwrap(), vec![a, b]);
        assert!((t.node(b).unwrap().path_score - 0.2).abs() < 1e-6);
        assert!((t.node(c).unwrap().path_score - 0.25).abs() < 1e-6);
        assert!(matches!(
            t.add_child(ROOT, 10, 0.1, 2, DraftSourceKind::Small, 0),
            Err(TreeError::DuplicateToken { .. })
        ));
        assert!(matches!(
            t.add_child(ROOT, 40, f32::NAN, 1, DraftSourceKind::Small, 0),
            Err(TreeError::InvalidProbability { .. })
        ));
        t.validate().unwrap();
    }

    #[test]
    fn standard_expansion_uses_top_w_and_top_m_with_deterministic_ties() {
        struct Fixed(Vec<Candidate>);
        impl DraftSource for Fixed {
            fn id(&self) -> SourceId { 1 }
            fn kind(&self) -> DraftSourceKind { DraftSourceKind::Small }
            fn candidates(&mut self, _ctx: &DraftContext<'_>) -> Vec<Candidate> {
                self.0.clone()
            }
        }
        let mut t = DraftTree::new();
        let c1 = t.add_child(ROOT, 5, 0.5, 9, DraftSourceKind::Small, 0).unwrap();
        let c2 = t.add_child(ROOT, 3, 0.5, 8, DraftSourceKind::Small, 0).unwrap(); // tie: token 3 wins
        let mut src = Fixed(vec![
            Candidate { token: 7, prob: 0.4, source: 1 },
            Candidate { token: 2, prob: 0.4, source: 1 },
            Candidate { token: 9, prob: 0.1, source: 1 },
        ]);
        let cfg = GraftConfig::new(1, 2, 32, 32, 8);
        // Mark both root children as already unexpanded, but root is also unexpanded.
        // top_w = 1 selects root (score 1.0), ties between c1/c2 not reached. Do a second test with root expanded.
        let out1 = expand_standard(&mut t, &mut src, &cfg, 0);
        assert_eq!(out1.expanded, vec![ROOT]);
        assert_eq!(out1.added.len(), 2);
        assert_eq!(t.node(out1.added[0]).unwrap().token, 2);
        assert_eq!(t.node(out1.added[1]).unwrap().token, 7);
        // Next top_w=1 among unexpanded: c1/c2 have equal score; token 3 (c2) wins tie.
        let out2 = expand_standard(&mut t, &mut src, &cfg, 1);
        assert_eq!(out2.expanded, vec![c2]);
        assert_eq!(out2.added.len(), 2);
        let _ = c1;
        t.validate().unwrap();
    }

    #[test]
    fn small_expands_only_newly_generated_nodes() {
        struct Counting { id: SourceId, prompts: Vec<Vec<u32>> }
        impl DraftSource for Counting {
            fn id(&self) -> SourceId { self.id }
            fn kind(&self) -> DraftSourceKind { DraftSourceKind::Small }
            fn candidates(&mut self, ctx: &DraftContext<'_>) -> Vec<Candidate> {
                self.prompts.push(ctx.prefix.to_vec());
                let base = ctx.prefix.last().copied().unwrap_or(0);
                vec![
                    Candidate { token: base + 1, prob: 0.6, source: self.id },
                    Candidate { token: base + 2, prob: 0.4, source: self.id },
                ]
            }
        }
        let cfg = GraftConfig::new(4, 2, 64, 64, 8);
        let mut t = DraftTree::new();
        let mut src = Counting { id: 1, prompts: Vec::new() };
        let out0 = expand_small(&mut t, &mut src, &cfg, 0, &[ROOT]);
        assert_eq!(out0.added.len(), 2);
        // Feed only one of the two new nodes: the other must not be expanded.
        let keep = vec![out0.added[0]];
        let out1 = expand_small(&mut t, &mut src, &cfg, 1, &keep);
        assert_eq!(out1.expanded, keep);
        assert_eq!(out1.added.len(), 2);
        // Re-feeding an already expanded node does nothing.
        let out2 = expand_small(&mut t, &mut src, &cfg, 2, &keep);
        assert!(out2.added.is_empty());
        assert!(out2.expanded.is_empty());
        // Old root child not in newly_generated was never expanded.
        let other = out0.added[1];
        assert!(t.node(other).unwrap().children.is_empty());
        t.validate().unwrap();
    }

    #[test]
    fn graft_recomputes_scores_non_destructively_and_tracks_visited() {
        struct Dist { id: SourceId, kind: DraftSourceKind, table: BTreeMap<u32, Vec<Candidate>> }
        impl DraftSource for Dist {
            fn id(&self) -> SourceId { self.id }
            fn kind(&self) -> DraftSourceKind { self.kind }
            fn candidates(&mut self, ctx: &DraftContext<'_>) -> Vec<Candidate> {
                let key = ctx.prefix.last().copied().unwrap_or(0);
                self.table.get(&key).cloned().unwrap_or_default()
            }
        }
        let cfg = GraftConfig::new(8, 2, 64, 64, 8);
        let mut t = DraftTree::new();
        // Existing small branches: root -> 10 (0.9), root -> 20 (0.1)
        let n10 = t.add_child(ROOT, 10, 0.9, 1, DraftSourceKind::Small, 0).unwrap();
        let n20 = t.add_child(ROOT, 20, 0.1, 1, DraftSourceKind::Small, 0).unwrap();
        let small_child = t.add_child(n10, 11, 0.5, 1, DraftSourceKind::Small, 0).unwrap();
        let mut table = BTreeMap::new();
        // Middle drafter thinks root->20 is much more likely than root->10, and gives new children.
        table.insert(0u32, vec![
            Candidate { token: 20, prob: 0.7, source: 2 },
            Candidate { token: 10, prob: 0.2, source: 2 },
            Candidate { token: 30, prob: 0.1, source: 2 },
        ]);
        table.insert(10u32, vec![Candidate { token: 11, prob: 0.6, source: 2 }, Candidate { token: 12, prob: 0.4, source: 2 }]);
        table.insert(11u32, vec![Candidate { token: 99, prob: 1.0, source: 2 }]);
        table.insert(20u32, vec![Candidate { token: 21, prob: 0.8, source: 2 }, Candidate { token: 22, prob: 0.2, source: 2 }]);
        let mut mid = Dist { id: 2, kind: DraftSourceKind::Middle, table };
        let out = graft(&mut t, &mut mid, &cfg, 0);
        // Recompute: root score 1, node20 score 0.7, node10 score 0.2, node11 score 0.2*0.6=0.12.
        // Selected top_w 8: root, node20, node10, node11.
        assert_eq!(out.selected, vec![ROOT, n20, n10, small_child]);
        assert!((out.selected_scores[1] - 0.7).abs() < 1e-6);
        assert!((out.selected_scores[2] - 0.2).abs() < 1e-6);
        // Existing branches are still present.
        assert_eq!(&t.node(ROOT).unwrap().children[..2], &[n10, n20]);
        assert_eq!(t.node(n10).unwrap().children[0], small_child);
        // root gets token 30 graft; n10 already has child 11 so gets new child 12; n20 gets 21,22.
        let root_tokens: Vec<u32> = t.node(ROOT).unwrap().children.iter().map(|&c| t.node(c).unwrap().token).collect();
        assert_eq!(root_tokens, vec![10, 20, 30]);
        assert!(t.node(n10).unwrap().children.iter().any(|&c| t.node(c).unwrap().token == 11));
        assert!(t.node(n10).unwrap().children.iter().any(|&c| t.node(c).unwrap().token == 12));
        assert_eq!(t.node(n20).unwrap().children.len(), 2);
        // selected positions visited by middle id=2; new children not visited yet.
        for id in [ROOT, n20, n10, small_child] {
            assert!(t.is_visited_by(id, 2));
        }
        for &id in &out.added {
            assert!(!t.is_visited_by(id, 2));
        }
        // Second graft: only newly grafted children (plus any unselected? none) remain in pool.
        let out2 = graft(&mut t, &mut mid, &cfg, 1);
        assert!(out2.candidate_pool_size > 0);
        assert!(out2.selected.iter().all(|id| !out.selected.contains(id)));
        t.validate().unwrap();
    }

    #[test]
    fn graft_skips_visited_nodes_and_respects_max_nodes() {
        struct One { id: SourceId }
        impl DraftSource for One {
            fn id(&self) -> SourceId { self.id }
            fn candidates(&mut self, _ctx: &DraftContext<'_>) -> Vec<Candidate> {
                (100..110).map(|t| Candidate { token: t, prob: 0.1, source: self.id }).collect()
            }
        }
        let mut t = DraftTree::new();
        let n = t.add_child(ROOT, 5, 1.0, 1, DraftSourceKind::Small, 0).unwrap();
        let cfg = GraftConfig::new(4, 4, 5, 32, 8);
        let mut src = One { id: 2 };
        let out = graft(&mut t, &mut src, &cfg, 0);
        assert_eq!(t.len(), 5); // root + 1 existing + 3 new, max_nodes=5
        assert_eq!(out.added.len(), 3);
        assert!(t.len() <= cfg.max_nodes);
        assert!(t.is_visited_by(ROOT, 2));
        assert!(!t.is_visited_by(n, 2) || out.selected.contains(&n));
        t.validate().unwrap();
    }

    #[test]
    fn verification_plan_keeps_ancestors_and_honors_budget() {
        let mut t = DraftTree::new();
        // Deep high-score chain and a shallow lower-score branch.
        let a = t.add_child(ROOT, 1, 0.9, 1, DraftSourceKind::Small, 0).unwrap();
        let b = t.add_child(a, 2, 0.9, 1, DraftSourceKind::Small, 0).unwrap();
        let c = t.add_child(b, 3, 0.9, 1, DraftSourceKind::Small, 0).unwrap();
        let d = t.add_child(ROOT, 4, 0.5, 1, DraftSourceKind::Small, 0).unwrap();
        // Scores: c=0.729, b=0.81, a=0.9, d=0.5. Ranked: a(0.9), b(0.81), c(0.729), d(0.5).
        // Budget 3: a, b, c fit exactly (d skipped). Ancestor chain preserved.
        let plan = try_build_verification_plan(&t, 3).unwrap();
        assert_eq!(plan.len(), 3);
        assert_eq!(plan.nodes, vec![a, b, c]);
        assert_eq!(plan.parent_indices, vec![None, Some(0), Some(1)]);
        assert_eq!(plan.depths, vec![1, 2, 3]);
        assert_eq!(plan.positions, vec![1, 2, 3]);
        assert_eq!(plan.max_depth, 3);
        assert_eq!(plan.dropped_nodes, 1);
        plan.validate(&t).unwrap();
        // Budget 2: ranked a fits; b chain [a,b] needs 2 -> fits; c must skip (3 rows), d chain [d] fits -> [a,b,d]? count=2 already so d skipped. Result a,b.
        let plan2 = try_build_verification_plan(&t, 2).unwrap();
        assert_eq!(plan2.nodes, vec![a, b]);
        assert_eq!(plan2.len(), 2);
        // Budget 1: only a.
        let plan1 = try_build_verification_plan(&t, 1).unwrap();
        assert_eq!(plan1.nodes, vec![a]);
        // Budget 0: empty.
        let plan0 = try_build_verification_plan(&t, 0).unwrap();
        assert!(plan0.is_empty());
        // Large budget keeps all nodes topologically ordered.
        let all = try_build_verification_plan(&t, 99).unwrap();
        assert_eq!(all.len(), 4);
        assert_eq!(all.nodes, vec![a, d, b, c]);
        assert_eq!(all.parent_indices, vec![None, None, Some(0), Some(2)]);
        all.validate(&t).unwrap();
    }

    #[test]
    fn pruning_budget_skips_long_chain_and_fits_smaller_one() {
        let mut t = DraftTree::new();
        let a = t.add_child(ROOT, 1, 0.99, 1, DraftSourceKind::Small, 0).unwrap();
        let b = t.add_child(a, 2, 0.99, 1, DraftSourceKind::Small, 0).unwrap();
        // b score ~0.9801; root child? Chain a->b needs 2 rows. Add shallow d score 0.5 and e 0.4.
        let d = t.add_child(ROOT, 4, 0.5, 1, DraftSourceKind::Small, 0).unwrap();
        let e = t.add_child(ROOT, 5, 0.4, 1, DraftSourceKind::Small, 0).unwrap();
        // Budget 2: ranked b (needs [a,b], fits 2), then a selected, d/e don't fit. => [a,b]
        let p = try_build_verification_plan(&t, 2).unwrap();
        assert_eq!(p.nodes, vec![a, b]);
        // Force long chain skip: make a shallow node higher score than deep? Deep chain inherently lower than its root child.
        // Instead budget 2 with three root children: only top 2 by score.
        let mut t2 = DraftTree::new();
        let x = t2.add_child(ROOT, 1, 0.6, 1, DraftSourceKind::Small, 0).unwrap();
        let y = t2.add_child(x, 2, 0.9, 1, DraftSourceKind::Small, 0).unwrap(); // 0.54
        // y needs [x,y] =2; a root child z has 0.58 (between) and w 0.50.
        let z = t2.add_child(ROOT, 3, 0.58, 1, DraftSourceKind::Small, 0).unwrap();
        let w = t2.add_child(ROOT, 4, 0.50, 1, DraftSourceKind::Small, 0).unwrap();
        // Ranked x(.6), z(.58), y(.54), w(.5). Budget 2: x(1), z(2), y needs 2 missing but total 3>2 skip, w skip => [x,z]
        let p2 = try_build_verification_plan(&t2, 2).unwrap();
        assert_eq!(p2.nodes, vec![x, z]);
        let _ = (b, d, e, y, w);
    }

    #[test]
    fn plan_handles_cycles_and_malformed_parents() {
        let mut t = DraftTree::new();
        let a = t.add_child(ROOT, 1, 0.5, 1, DraftSourceKind::Small, 0).unwrap();
        // Malformed raw: parent index out of range.
        let mut raw = vec![DraftNode::root(), DraftNode {
            token: 1, parent: Some(99), depth: 1, edge_prob: 0.5, path_logprob: -0.69, path_score: 0.5,
            source: 1, source_kind: DraftSourceKind::Small, children: vec![], visited_by: vec![], expanded_by: vec![], metadata: NodeMetadata::new(),
        }];
        assert!(matches!(DraftTree::from_raw_nodes(raw.clone()), Err(TreeError::MalformedParent { .. })));
        // Missing parent.
        raw[1].parent = None;
        assert!(matches!(DraftTree::from_raw_nodes(raw.clone()), Err(TreeError::MissingParent { .. })));
        // Self cycle.
        raw[1].parent = Some(1);
        assert!(matches!(DraftTree::from_raw_nodes(raw.clone()), Err(TreeError::Cycle(_))));
        // 2-cycle: root? nonroot 1 <-> 2.
        let raw2 = vec![
            DraftNode::root(),
            DraftNode { token: 1, parent: Some(2), depth: 1, edge_prob: 0.5, path_logprob: -0.69, path_score: 0.5, source: 1, source_kind: DraftSourceKind::Small, children: vec![], visited_by: vec![], expanded_by: vec![], metadata: NodeMetadata::new() },
            DraftNode { token: 2, parent: Some(1), depth: 2, edge_prob: 0.5, path_logprob: -1.38, path_score: 0.25, source: 1, source_kind: DraftSourceKind::Small, children: vec![], visited_by: vec![], expanded_by: vec![], metadata: NodeMetadata::new() },
        ];
        assert!(matches!(DraftTree::from_raw_nodes(raw2), Err(TreeError::Cycle(_))));
        // Depth mismatch.
        let raw3 = vec![
            DraftNode::root(),
            DraftNode { token: 1, parent: Some(0), depth: 5, edge_prob: 0.5, path_logprob: -0.69, path_score: 0.5, source: 1, source_kind: DraftSourceKind::Small, children: vec![], visited_by: vec![], expanded_by: vec![], metadata: NodeMetadata::new() },
        ];
        assert!(matches!(DraftTree::from_raw_nodes(raw3), Err(TreeError::DepthMismatch { .. })));
        // Valid raw tree gets children rebuilt.
        let raw4 = vec![
            DraftNode::root(),
            DraftNode { token: 1, parent: Some(0), depth: 1, edge_prob: 0.5, path_logprob: 0.5f64.ln(), path_score: 0.5, source: 1, source_kind: DraftSourceKind::Small, children: vec![], visited_by: vec![], expanded_by: vec![], metadata: NodeMetadata::new() },
        ];
        let rebuilt = DraftTree::from_raw_nodes(raw4.clone()).unwrap();
        assert_eq!(rebuilt.node(ROOT).unwrap().children, vec![1]);
        // Corrupt internal tree in-place via raw node clone then validate? nodes private; test plan on valid tree.
        let _ = (t, a, raw4);
    }

    #[test]
    fn greedy_verification_matches_linear_chain() {
        // Chain root -> 5 -> 7 -> 9, target argmax follows 5,7 then diverges to 8 at node7.
        let mut t = DraftTree::new();
        let n1 = t.add_child(ROOT, 5, 0.8, 1, DraftSourceKind::Small, 0).unwrap();
        let n2 = t.add_child(n1, 7, 0.7, 1, DraftSourceKind::Small, 0).unwrap();
        let _n3 = t.add_child(n2, 9, 0.6, 1, DraftSourceKind::Small, 0).unwrap();
        let root_target = token_dist(&[(5, 0.7), (6, 0.3)]);
        let mut targets = vec![Vec::new(); t.len()];
        targets[n1 as usize] = token_dist(&[(7, 0.8), (8, 0.2)]);
        targets[n2 as usize] = token_dist(&[(8, 0.6), (9, 0.4)]);
        let res = verify_greedy(&t, &root_target, &targets).unwrap();
        assert_eq!(res.accepted_tokens, vec![5, 7]);
        assert_eq!(res.committed_path, vec![n1, n2]);
        assert_eq!(res.committed_node, n2);
        assert_eq!(res.next_token, 8);
        assert_eq!(res.stopped_node, n2);
        // Linear greedy over the same synthetic sequence.
        let seq = [(root_target, 5usize), (targets[n1 as usize].clone(), 7), (targets[n2 as usize].clone(), 8)];
        let mut linear_tokens = Vec::new();
        for (dist, draft) in seq {
            let best = ops::dist_argmax(&dist).unwrap();
            if best == draft as u32 { linear_tokens.push(draft as u32); } else { linear_tokens.push(best); break; }
        }
        assert_eq!(linear_tokens, vec![5, 7, 8]);
    }

    #[test]
    fn greedy_tree_handles_ties_and_missing_children() {
        let mut t = DraftTree::new();
        let a = t.add_child(ROOT, 4, 0.5, 1, DraftSourceKind::Small, 0).unwrap();
        let b = t.add_child(ROOT, 2, 0.5, 1, DraftSourceKind::Small, 0).unwrap();
        // Equal target probs for tokens 2 and 4: lower token 2 wins, matched child b.
        let root_target = token_dist(&[(4, 0.5), (2, 0.5)]);
        let mut targets = vec![Vec::new(); t.len()];
        targets[b as usize] = token_dist(&[(1, 0.6), (3, 0.4)]);
        let res = verify_greedy(&t, &root_target, &targets).unwrap();
        assert_eq!(res.accepted_tokens, vec![2]);
        assert_eq!(res.committed_path, vec![b]);
        assert_eq!(res.next_token, 1);
        assert_eq!(res.stopped_node, b);
        assert_eq!(res.committed_node, b);
        // Sibling a's target is never needed.
        assert!(targets[a as usize].is_empty());
        // Missing target for accepted child should error, not panic.
        let mut targets_bad = vec![Vec::new(); t.len()];
        assert!(matches!(verify_greedy(&t, &root_target, &targets_bad), Err(TreeError::TargetMissing(_))));
        targets_bad[b as usize] = token_dist(&[(1, 1.0)]);
        // Empty root target errors.
        assert!(matches!(verify_greedy(&t, &[], &targets_bad), Err(TreeError::EmptyDistribution(ROOT))));
    }

    #[test]
    fn sampled_verification_preserves_branching_target_distribution() {
        // Root has two draft children 10 (q=0.6) and 20 (q=0.4).
        // Target at root: p(10)=0.3, p(20)=0.2, p(30)=0.5.
        // Child targets: under 10 -> {11:1}; under 20 -> {21:1}.
        // Emitted first token distribution must be p; conditional continuation must follow child target.
        let mut t = DraftTree::new();
        let n10 = t.add_child(ROOT, 10, 0.6, 1, DraftSourceKind::Small, 0).unwrap();
        let n20 = t.add_child(ROOT, 20, 0.4, 1, DraftSourceKind::Small, 0).unwrap();
        let n11 = t.add_child(n10, 11, 1.0, 1, DraftSourceKind::Small, 0).unwrap();
        let n21 = t.add_child(n20, 21, 1.0, 1, DraftSourceKind::Small, 0).unwrap();
        let root_target = token_dist(&[(10, 0.3), (20, 0.2), (30, 0.5)]);
        let mut targets = vec![Vec::new(); t.len()];
        targets[n10 as usize] = token_dist(&[(11, 1.0)]);
        targets[n20 as usize] = token_dist(&[(21, 1.0)]);
        targets[n11 as usize] = token_dist(&[(99, 1.0)]);
        targets[n21 as usize] = token_dist(&[(98, 1.0)]);
        // First emitted token = first accepted token if any, else next_token.
        // Monte Carlo over many seeds.
        let trials = 20_000usize;
        let mut counts = [0usize; 3]; // 10, 20, other
        let mut cont10 = 0usize;
        let mut cont20 = 0usize;
        let mut total10 = 0usize;
        let mut total20 = 0usize;
        for seed in 0..trials as u64 {
            let res = verify_sampled_seeded(&t, &root_target, &targets, seed).unwrap();
            let first = if let Some(&tok0) = res.accepted_tokens.first() {
                tok0
            } else {
                res.next_token
            };
            if first == 10 {
                counts[0] += 1;
                if res.accepted_tokens.len() >= 2 {
                    assert_eq!(res.accepted_tokens[1], 11);
                    cont10 += 1;
                    total10 += 1;
                }
            } else if first == 20 {
                counts[1] += 1;
                if res.accepted_tokens.len() >= 2 {
                    assert_eq!(res.accepted_tokens[1], 21);
                    cont20 += 1;
                    total20 += 1;
                }
            } else {
                counts[2] += 1;
            }
        }
        let p10 = counts[0] as f64 / trials as f64;
        let p20 = counts[1] as f64 / trials as f64;
        let p30 = counts[2] as f64 / trials as f64;
        assert!((p10 - 0.3).abs() < 0.025, "p10={p10}");
        assert!((p20 - 0.2).abs() < 0.025, "p20={p20}");
        assert!((p30 - 0.5).abs() < 0.025, "p30={p30}");
        // When 10/20 was accepted as a draft child, continuation used that node's conditional target.
        assert!(total10 > 0 && total20 > 0);
        assert_eq!(cont10, total10);
        assert_eq!(cont20, total20);
    }

    #[test]
    fn sampled_verification_multistep_path_distribution_exact() {
        // Chain root -(50, q=0.8)-> n1 -(51, q=0.5)-> n2, with target residual at root and n1.
        // Target root: {50:0.6, 60:0.4}. At n1: {51:0.3, 52:0.7}. At n2: {53:1}.
        // Exact output sequence probabilities for first tokens/path:
        // First token 60 only via residual at root: p=0.4 (stop).
        // First token 50 accepted with prob min(1, 0.6/1)=0.6 (q normalized single child =1); or residual? residual at root max(p-q,0): p(50)-1<0, p(60)=0.4 -> residual is {60:1}. So 50 accepted with prob 0.6, else 60.
        let mut t = DraftTree::new();
        let n1 = t.add_child(ROOT, 50, 0.8, 1, DraftSourceKind::Small, 0).unwrap();
        let n2 = t.add_child(n1, 51, 0.5, 1, DraftSourceKind::Small, 0).unwrap();
        let n3 = t.add_child(n2, 53, 1.0, 1, DraftSourceKind::Small, 0).unwrap();
        let root_target = token_dist(&[(50, 0.6), (60, 0.4)]);
        let mut targets = vec![Vec::new(); t.len()];
        targets[n1 as usize] = token_dist(&[(51, 0.3), (52, 0.7)]);
        targets[n2 as usize] = token_dist(&[(53, 1.0)]);
        targets[n3 as usize] = token_dist(&[(54, 1.0)]);
        let trials = 20_000usize;
        let mut c50 = 0usize;
        let mut c60 = 0usize;
        let mut c50_51 = 0usize;
        let mut c50_52 = 0usize;
        for seed in 0..trials as u64 {
            let res = verify_sampled_seeded(&t, &root_target, &targets, seed).unwrap();
            match res.accepted_tokens.as_slice() {
                [] => {
                    assert_eq!(res.next_token, 60);
                    c60 += 1;
                }
                [50] => {
                    // Accepted 50, stopped at n1: next token is 51 (accepted? wait if 51 accepted then [50,51])
                    c50 += 1;
                    if res.next_token == 52 { c50_52 += 1; }
                }
                [50, 51] => {
                    c50 += 1;
                    c50_51 += 1;
                }
                [50, 51, 53] => {
                    c50 += 1;
                    c50_51 += 1;
                    assert_eq!(res.next_token, 54);
                }
                other => panic!("unexpected accepted path {other:?}"),
            }
        }
        // With single child q'=1 at root: accept 50 with prob p(50)=0.6.
        assert!((c50 as f64 / trials as f64 - 0.6).abs() < 0.025, "p(50)={}", c50 as f64 / trials as f64);
        assert!((c60 as f64 / trials as f64 - 0.4).abs() < 0.025);
        // Conditional on 50 accepted, at n1: accept 51 with prob 0.3, else emit 52 with prob 0.7.
        assert!((c50_51 as f64 / c50.max(1) as f64 - 0.3).abs() < 0.03);
        assert!((c50_52 as f64 / c50.max(1) as f64 - 0.7).abs() < 0.03);
    }

    #[test]
    fn sampled_verification_no_children_samples_target() {
        let t = DraftTree::new();
        let root_target = token_dist(&[(1, 0.2), (2, 0.3), (3, 0.5)]);
        let targets: Vec<Vec<(u32, f32)>> = vec![];
        let res = verify_sampled_seeded(&t, &root_target, &targets, 123).unwrap();
        assert!(res.accepted_tokens.is_empty());
        assert!(res.committed_path.is_empty());
        assert_eq!(res.committed_node, ROOT);
        assert!(matches!(res.next_token, 1 | 2 | 3));
        assert!(res.rejected_at.is_none());
        assert!(res.next_token_prob > 0.0);
    }

    #[test]
    fn rng_is_deterministic_and_in_unit_interval() {
        let mut a = TreeRng::new(7);
        let mut b = TreeRng::new(7);
        for _ in 0..100 {
            let x = a.uniform();
            let y = b.uniform();
            assert_eq!(x, y);
            assert!((0.0..1.0).contains(&x));
        }
    }

    #[test]
    fn scheduler_features_and_heuristic_behaviour() {
        let mut tree = DraftTree::new();
        let a = tree.add_child(ROOT, 1, 0.5, 1, DraftSourceKind::Small, 0).unwrap();
        let _b = tree.add_child(ROOT, 2, 0.5, 1, DraftSourceKind::Small, 0).unwrap();
        let _c = tree.add_child(a, 3, 1.0, 1, DraftSourceKind::Small, 0).unwrap();
        let signals = TreeSignals::from_tree(&tree);
        assert_eq!(signals.tree_size, 4);
        assert_eq!(signals.max_depth, 2);
        assert_eq!(signals.frontier_size, 2);
        assert!(signals.frontier_entropy > 0.0);
        assert!((signals.path_score_gap - 0.0).abs() < 1e-9);

        let ctx = RuntimeContext { step: 5, budget: 16, draft_speed_tps: 50.0, draft_cost_us: 200.0, middle_cost_ratio: 1.2, middle_available: true };
        let state = SchedulerState::default();
        let f = extract_scheduler_features(&ctx, &signals, &state);
        assert_eq!(f.len(), SCHEDULER_FEATURE_NAMES.len());
        assert!(f.iter().all(|x| x.is_finite()));
        assert!((f[0] - 5.0 / 37.0).abs() < 1e-6);
        assert!((f[7] - 0.5).abs() < 1e-6); // neutral prior acceptance

        // Low acceptance + cheap middle + room -> heuristic calls.
        let mut s = OnlineScheduler::heuristic();
        s.record_outcome(0, 8);
        s.record_outcome(1, 8);
        let d_call = s.decide(&ctx, &signals);
        assert!(d_call.call_middle, "margin={}", d_call.margin);
        assert!(!d_call.used_weights);
        assert_eq!(s.state().calls, 1);
        // High acceptance + expensive middle + tight budget -> heuristic skips.
        let mut s2 = OnlineScheduler::heuristic();
        for _ in 0..4 { s2.record_outcome(8, 8); }
        let tight = RuntimeContext { budget: 4, middle_cost_ratio: 9.0, ..ctx.clone() };
        let d_skip = s2.decide(&tight, &signals);
        assert!(!d_skip.call_middle, "margin={}", d_skip.margin);
        assert_eq!(s2.state().skips, 1);
        // Unavailable middle is always skipped even if margin positive.
        let mut s3 = OnlineScheduler::heuristic();
        s3.record_outcome(0, 8);
        let unavailable = RuntimeContext { middle_available: false, ..ctx.clone() };
        assert!(!s3.decide(&unavailable, &signals).call_middle);
        assert_eq!(s3.log().len(), 1);
        assert_eq!(s3.log()[0].reason, "margin<=0");
    }

    #[test]
    fn scheduler_weights_linear_mlp_json_and_logging() {
        let signals = TreeSignals::default();
        let ctx = RuntimeContext::new(1, 32);
        let mut lin = vec![0.0f32; SCHEDULER_FEATURE_COUNT];
        lin[7] = -2.0; // accept_rate
        let w = SchedulerWeights::linear(lin.clone(), 1.5);
        let features = extract_scheduler_features(&ctx, &signals, &SchedulerState::default());
        // default accept_rate=0.5 -> margin = 1.5 - 1.0 = 0.5 >0
        assert!((w.predict(&features).unwrap() - 0.5).abs() < 1e-6);
        let mut sched = OnlineScheduler::with_weights(w.clone()).unwrap();
        let logged = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let logged2 = logged.clone();
        sched.set_log_hook(move |e| logged2.borrow_mut().push(e.clone()));
        let dec = sched.decide(&ctx, &signals);
        assert!(dec.call_middle);
        assert!(dec.used_weights);
        assert_eq!(dec.reason, "weights");
        assert!((dec.margin - 0.5).abs() < 1e-6);
        assert_eq!(logged.borrow().len(), 1);
        assert!(sched.log()[0].named_features().iter().any(|(n, _)| *n == "accept_rate"));

        // Bias flip makes it skip.
        let w_skip = SchedulerWeights::linear(lin, -10.0);
        let mut sched_skip = OnlineScheduler::with_weights(w_skip).unwrap();
        assert!(!sched_skip.decide(&ctx, &signals).call_middle);

        // MLP: one hidden unit with all zero weights, hidden_bias=0, output=-1, bias=2 -> margin=2 >0.
        let hidden = vec![vec![0.0f32; SCHEDULER_FEATURE_COUNT]];
        let mlp = SchedulerWeights::mlp(hidden, vec![0.0], vec![-1.0], 2.0);
        assert!((mlp.predict(&features).unwrap() - 2.0).abs() < 1e-6);
        let mut sched_mlp = OnlineScheduler::with_weights(mlp).unwrap();
        assert!(sched_mlp.decide(&ctx, &signals).call_middle);

        // JSON roundtrip.
        let json = w.to_json().unwrap();
        let parsed = SchedulerWeights::from_json(&json).unwrap();
        assert_eq!(parsed, w);
        let sched_json = OnlineScheduler::from_json(&json).unwrap();
        assert_eq!(sched_json.weights(), Some(&w));

        // Invalid version, feature count, feature names, both linear+MLP, missing weights.
        let mut bad = w.clone();
        bad.version = 99;
        let bad_json = serde_json::to_string(&bad).unwrap();
        assert_eq!(SchedulerWeights::from_json(&bad_json), Err(SchedulerError::UnsupportedVersion(99)));
        let mut bad = w.clone();
        bad.linear = Some(vec![0.0; 3]);
        assert!(matches!(bad.validate(SCHEDULER_FEATURE_COUNT), Err(SchedulerError::FeatureCount { .. })));
        let mut bad = w.clone();
        bad.feature_names = vec!["x".to_string(); SCHEDULER_FEATURE_COUNT];
        let bad_json = serde_json::to_string(&bad).unwrap();
        assert_eq!(SchedulerWeights::from_json(&bad_json), Err(SchedulerError::FeatureNamesMismatch));
        let bad = SchedulerWeights { linear: Some(vec![0.0; SCHEDULER_FEATURE_COUNT]), hidden_weights: vec![vec![0.0; SCHEDULER_FEATURE_COUNT]], hidden_bias: vec![0.0], output_weights: vec![0.0], ..SchedulerWeights::linear(vec![0.0; SCHEDULER_FEATURE_COUNT], 0.0) };
        assert!(matches!(bad.validate(SCHEDULER_FEATURE_COUNT), Err(SchedulerError::InvalidWeights(_))));
        let empty = SchedulerWeights { linear: None, hidden_weights: vec![], ..SchedulerWeights::linear(vec![0.0; SCHEDULER_FEATURE_COUNT], 0.0) };
        assert!(matches!(empty.validate(SCHEDULER_FEATURE_COUNT), Err(SchedulerError::InvalidWeights(_))));
    }

    #[test]
    fn scheduler_history_is_bounded_and_deterministic() {
        let mut s = OnlineScheduler::heuristic();
        s.state_mut().max_history = 3;
        for i in 0..10 {
            s.record_outcome(i % 2, 4);
        }
        assert_eq!(s.state().accept_history.len(), 3);
        let ctx = RuntimeContext::new(0, 8);
        let signals = TreeSignals::default();
        let a = s.extract_features(&ctx, &signals);
        let b = s.extract_features(&ctx, &signals);
        assert_eq!(a, b);
        for _ in 0..5 { s.decide(&ctx, &signals); }
        assert_eq!(s.state().call_history.len(), 3);
        assert_eq!(s.log().len(), 5);
        s.set_log_cap(2);
        for _ in 0..5 { s.decide(&ctx, &signals); }
        assert_eq!(s.log().len(), 2);
        s.clear_history();
        assert!(s.state().call_history.is_empty());
    }

    fn ngram_tree_corpus() -> Vec<u32> {
        let mut history: Vec<u32> = (100..=159).collect();
        history.extend_from_slice(&[10, 11, 12, 13, 50, 51, 52, 53, 10, 11, 12]);
        history
    }

    fn ngram_tree_drafter() -> crate::ngram::NgramDrafter {
        let cfg = crate::ngram::NgramConfig {
            types: vec![crate::ngram::SpecType::NgramSimple],
            draft_max: 8,
            size_n: 4,
            size_m: 8,
            ..Default::default()
        };
        let mut drafter = crate::ngram::NgramDrafter::new(cfg, None).unwrap();
        drafter.begin(&ngram_tree_corpus());
        drafter
    }

    #[test]
    fn ngram_adapter_expands_standard_and_small_only_tree() {
        use crate::ngram::{NgramDraftSource, SpecType};
        let drafter = ngram_tree_drafter();
        let cfg = GraftConfig::new(4, 2, 64, 64, 8);

        // Standard expansion with only the ngram small-drafter adapter.
        let mut tree = DraftTree::new();
        let mut src = NgramDraftSource::from_drafter(&drafter)
            .with_anchor(13)
            .with_top_m(2);
        let out1 = expand_standard(&mut tree, &mut src, &cfg, 0);
        assert_eq!(out1.expanded, vec![ROOT]);
        assert_eq!(out1.added.len(), 1);
        let n50 = out1.added[0];
        assert_eq!(tree.node(n50).unwrap().token, 50);
        assert_eq!(tree.node(n50).unwrap().source, src.id());
        assert_eq!(
            src.last_meta().unwrap().spec_type,
            Some(SpecType::NgramSimple)
        );
        assert_eq!(src.last_order(), 4);
        assert_eq!(src.last_matched_n(), 4);

        let out2 = expand_standard(&mut tree, &mut src, &cfg, 1);
        assert!(out2.expanded.contains(&n50));
        assert_eq!(out2.added.len(), 1);
        let n51 = out2.added[0];
        assert_eq!(tree.path_tokens(n51).unwrap(), vec![50, 51]);
        tree.validate().unwrap();

        // TreeGraftSession small-only expansion follows the corpus continuation.
        let mut session = TreeGraftSession::new(cfg.clone());
        let mut small = NgramDraftSource::from_drafter(&drafter)
            .with_anchor(13)
            .with_top_m(2);
        let s1 = session.step_small(&mut small);
        assert_eq!(s1.expanded, vec![ROOT]);
        assert_eq!(s1.added.len(), 1);
        assert_eq!(session.tree.node(s1.added[0]).unwrap().token, 50);
        let s2 = session.step_small(&mut small);
        assert_eq!(s2.expanded, s1.added);
        assert_eq!(s2.added.len(), 1);
        assert_eq!(
            session.tree.path_tokens(s2.added[0]).unwrap(),
            vec![50, 51]
        );
        session.tree.validate().unwrap();
    }

    #[test]
    fn ngram_adapter_grafts_with_mock_middle_and_filters_revisited_nodes() {
        use crate::ngram::NgramDraftSource;
        struct MockMiddle {
            id: SourceId,
        }
        impl DraftSource for MockMiddle {
            fn id(&self) -> SourceId {
                self.id
            }
            fn kind(&self) -> DraftSourceKind {
                DraftSourceKind::Middle
            }
            fn candidates(&mut self, _ctx: &DraftContext<'_>) -> Vec<Candidate> {
                vec![
                    Candidate { token: 60, prob: 0.8, source: self.id },
                    Candidate { token: 61, prob: 0.2, source: self.id },
                ]
            }
        }

        let drafter = ngram_tree_drafter();
        let cfg = GraftConfig::new(4, 1, 64, 64, 8);
        let mut session = TreeGraftSession::new(cfg.clone());
        let mut src = NgramDraftSource::from_drafter(&drafter)
            .with_anchor(13)
            .with_top_m(1);
        let s1 = session.step_small(&mut src);
        assert_eq!(s1.added.len(), 1);
        let n50 = s1.added[0];
        assert_eq!(session.tree.node(n50).unwrap().token, 50);

        let mut middle = MockMiddle { id: 2 };
        let graft_out = session.step_graft(&mut middle);
        assert!(graft_out.added.len() >= 2);
        // Small branch is retained alongside grafted children.
        assert_eq!(session.tree.node(n50).unwrap().token, 50);
        assert_eq!(session.tree.get(ROOT).unwrap().children.len(), 2);
        assert!(session.tree.is_visited_by(ROOT, 2));
        assert!(session.tree.is_visited_by(n50, 2));

        let new_id = graft_out.added[0];
        // Explicit tree/new-node update excludes middle-revisited positions.
        let mut filtered = NgramDraftSource::new(&drafter).with_anchor(13);
        let allowed = filtered.update_from_tree(&session.tree, &[ROOT, n50, new_id]);
        assert_eq!(allowed, 1);
        assert!(filtered.is_allowed_parent(new_id));
        assert!(!filtered.is_allowed_parent(n50));
        assert!(!filtered.is_allowed_parent(ROOT));

        // Visited-based update also allows newly grafted children only.
        let allowed_visited = src.update_from_tree_visited(&session.tree);
        assert!(allowed_visited >= graft_out.added.len());
        assert!(!src.is_allowed_parent(ROOT));
        assert!(!src.is_allowed_parent(n50));
        assert!(src.is_allowed_parent(new_id));

        // Unfiltered adapter would expand the middle-revisited node; filtered adapter refuses it.
        let mut unfiltered = NgramDraftSource::new(&drafter).with_anchor(13);
        let ctx50 = DraftContext { prefix: &[50], parent: n50, depth: 1, step: 1 };
        assert_eq!(
            unfiltered.candidates(&ctx50).first().map(|c| c.token),
            Some(51)
        );
        assert!(src.candidates(&ctx50).is_empty());

        // Next small step expands only newly generated graft children, never revisited nodes.
        let out = session.step_small(&mut src);
        assert!(!out.expanded.is_empty());
        assert!(out.expanded.iter().all(|id| graft_out.added.contains(id)));
        assert!(!out.expanded.contains(&ROOT));
        assert!(!out.expanded.contains(&n50));
        session.tree.validate().unwrap();
    }

    fn assert_plan_err_contains(err: &TreeError, needle: &str) {
        match err {
            TreeError::InvalidPlan(msg) => assert!(msg.contains(needle), "msg={msg}"),
            other => panic!("unexpected error {other:?}"),
        }
    }

    fn bare_verification_plan(
        nodes: Vec<NodeId>,
        parent_indices: Vec<Option<usize>>,
        depths: Vec<u32>,
        tokens: Vec<u32>,
    ) -> VerificationPlan {
        let len = nodes.len();
        VerificationPlan {
            nodes,
            parent_indices,
            positions: depths.iter().map(|&d| d as usize).collect(),
            max_depth: depths.iter().copied().max().unwrap_or(0),
            budget: len,
            tree_nodes: len + 1,
            dropped_nodes: 0,
            path_scores: vec![1.0; len],
            tokens,
            edge_probs: vec![1.0; len],
            depths,
        }
    }

    fn row_targets_for_layout(
        layout: &TreeVerificationLayout,
        root_target: &[(u32, f32)],
        node_targets: &[Vec<(u32, f32)>],
    ) -> Vec<Vec<(u32, f32)>> {
        (0..layout.len())
            .map(|row| {
                let node = layout.node_ids[row];
                if node == ROOT {
                    root_target.to_vec()
                } else {
                    node_targets[node as usize].clone()
                }
            })
            .collect()
    }

    #[test]
    fn layout_root_children_siblings_ancestors_and_paths() {
        let mut tree = DraftTree::new();
        let n10 = tree.add_child(ROOT, 10, 0.6, 1, DraftSourceKind::Small, 0).unwrap();
        let n20 = tree.add_child(n10, 20, 0.5, 1, DraftSourceKind::Small, 0).unwrap();
        let n21 = tree.add_child(n10, 21, 0.4, 1, DraftSourceKind::Small, 0).unwrap();
        let n30 = tree.add_child(n20, 30, 0.7, 1, DraftSourceKind::Small, 0).unwrap();
        let n40 = tree.add_child(ROOT, 40, 0.2, 1, DraftSourceKind::Small, 0).unwrap();
        let plan = try_build_verification_plan(&tree, 99).unwrap();
        // Plan rows ordered by (depth, node id): n10, n40, n20, n21, n30.
        assert_eq!(plan.nodes, vec![n10, n40, n20, n21, n30]);
        let layout = TreeVerificationLayout::from_plan(77, &plan, 10).unwrap();
        assert_eq!(layout.len(), 6);
        assert_eq!(layout.row_count(), 6);
        assert!(!layout.is_empty());
        assert_eq!(layout.root_token, 77);
        assert_eq!(layout.root_row(), 0);
        assert_eq!(layout.capacity_rows(), 10);

        // Root row 0.
        assert_eq!(layout.tokens[0], 77);
        assert_eq!(layout.parents[0], -1);
        assert_eq!(layout.depths[0], 0);
        assert_eq!(layout.positions[0], 0);
        assert_eq!(layout.node_ids[0], ROOT);
        assert_eq!(layout.parent_row[0], None);
        assert_eq!(layout.parent_of(0), None);
        assert!(layout.is_live[0]);
        assert!(layout.ancestors[0].is_empty());
        assert!(layout.ancestor_chain(0).unwrap().is_empty());

        assert_eq!(layout.tokens, vec![77, 10, 40, 20, 21, 30]);
        assert_eq!(layout.parents, vec![-1, 0, 0, 1, 1, 3]);
        assert_eq!(layout.depths, vec![0, 1, 1, 2, 2, 3]);
        assert_eq!(layout.positions, vec![0, 1, 1, 2, 2, 3]);
        assert_eq!(layout.node_ids, vec![ROOT, n10, n40, n20, n21, n30]);
        assert_eq!(
            layout.parent_row,
            vec![None, Some(0), Some(0), Some(1), Some(1), Some(3)]
        );
        assert_eq!(layout.max_depth, 3);
        assert_eq!(layout.live_count(), 6);
        assert_eq!(layout.live_rows(), vec![0, 1, 2, 3, 4, 5]);
        assert!(layout.is_live_row(5));
        assert!(!layout.is_live_row(6));
        layout.validate().unwrap();

        // Sibling/children queries.
        assert_eq!(layout.children_of(0), vec![1, 2]);
        assert_eq!(layout.children_of(1), vec![3, 4]);
        assert_eq!(layout.children_of(5), Vec::<usize>::new());
        assert_eq!(layout.child_row_by_token(1, 21), Some(4));
        assert_eq!(layout.child_row_by_token(1, 99), None);
        assert_eq!(layout.child_row_by_token(0, 40), Some(2));

        // Ancestor chains and bitsets.
        assert_eq!(layout.ancestor_chain(5).unwrap(), &[0, 1, 3]);
        assert_eq!(layout.ancestors[3], vec![0, 1]);
        assert_eq!(layout.ancestors[5], vec![0, 1, 3]);
        let mask5 = layout.ancestor_mask(5).unwrap();
        assert_eq!(mask5[0], (1u64 << 0) | (1u64 << 1) | (1u64 << 3));
        assert!(layout.is_ancestor(0, 1));
        assert!(layout.is_ancestor(0, 5));
        assert!(layout.is_ancestor(1, 3));
        assert!(layout.is_ancestor(1, 5));
        assert!(layout.is_ancestor(3, 5));
        assert!(!layout.is_ancestor(0, 0));
        assert!(!layout.is_ancestor(2, 3));
        assert!(!layout.is_ancestor(3, 3));
        assert!(!layout.is_ancestor(4, 5));
        assert!(!layout.is_ancestor(99, 5));
        assert!(!layout.is_ancestor(1, 99));

        // Path extraction.
        assert_eq!(layout.path_rows(5).unwrap(), vec![0, 1, 3, 5]);
        assert_eq!(layout.path_tokens(5).unwrap(), vec![77, 10, 20, 30]);
        assert_eq!(layout.draft_path_tokens(5).unwrap(), vec![10, 20, 30]);
        assert_eq!(layout.path_node_ids(5).unwrap(), vec![ROOT, n10, n20, n30]);
        assert_eq!(layout.draft_path_node_ids(5).unwrap(), vec![n10, n20, n30]);
        assert_eq!(layout.walk_to_root(5).unwrap(), vec![5, 3, 1, 0]);
        assert_eq!(layout.path_rows(0).unwrap(), vec![0]);
        assert_eq!(layout.path_tokens(0).unwrap(), vec![77]);
        assert!(layout.draft_path_tokens(0).unwrap().is_empty());
        assert_eq!(layout.walk_to_root(0).unwrap(), vec![0]);
        assert!(layout.path_rows(6).is_none());
        assert!(layout.walk_to_root(99).is_none());

        // Manual corruption is caught by validate().
        let mut bad_mask = layout.clone();
        bad_mask.ancestor_masks[5][0] ^= 1u64 << 4;
        assert!(matches!(bad_mask.validate(), Err(TreeError::InvalidPlan(_))));
        let mut bad_parent = layout.clone();
        bad_parent.parents[3] = 3;
        bad_parent.parent_row[3] = Some(3);
        assert!(matches!(bad_parent.validate(), Err(TreeError::InvalidPlan(_))));
        let mut bad_depth = layout.clone();
        bad_depth.depths[3] = 5;
        assert!(matches!(bad_depth.validate(), Err(TreeError::InvalidPlan(_))));
        let mut bad_sibling = layout.clone();
        bad_sibling.tokens[4] = 20; // row 4 and row 3 are siblings under row 1
        assert!(matches!(bad_sibling.validate(), Err(TreeError::DuplicateToken { .. })));
        let mut inactive = layout.clone();
        inactive.is_live[2] = false;
        assert_eq!(inactive.live_count(), 5);
        assert_eq!(inactive.children_of(0), vec![1]);
        assert_eq!(inactive.child_row_by_token(0, 40), None);
    }

    #[test]
    fn layout_budget_overflow_rejected_and_capacity_helpers_clamp() {
        let mut tree = DraftTree::new();
        let a = tree.add_child(ROOT, 1, 0.9, 1, DraftSourceKind::Small, 0).unwrap();
        let b = tree.add_child(a, 2, 0.9, 1, DraftSourceKind::Small, 0).unwrap();
        let _c = tree.add_child(b, 3, 0.9, 1, DraftSourceKind::Small, 0).unwrap();
        let _d = tree.add_child(ROOT, 4, 0.5, 1, DraftSourceKind::Small, 0).unwrap();
        let plan = try_build_verification_plan(&tree, 99).unwrap();
        assert_eq!(plan.len(), 4);
        // Exact capacity fits: 4 draft rows + 1 root row.
        let exact = TreeVerificationLayout::from_plan(9, &plan, 5).unwrap();
        assert_eq!(exact.len(), 5);
        exact.validate().unwrap();
        // One row short: clear error, no silent truncation.
        let err = TreeVerificationLayout::from_plan(9, &plan, 4).unwrap_err();
        match err {
            TreeError::InvalidPlan(msg) => {
                assert!(msg.contains("requires 5 rows"), "msg={msg}");
                assert!(msg.contains("capacity allows 4 rows"), "msg={msg}");
                assert!(msg.contains("3 draft rows"), "msg={msg}");
            }
            other => panic!("unexpected error {other:?}"),
        }
        assert!(matches!(
            TreeVerificationLayout::from_plan(9, &plan, 0),
            Err(TreeError::InvalidPlan(_))
        ));
        // Root-only layout from an empty plan.
        let empty_plan = try_build_verification_plan(&tree, 0).unwrap();
        let root_only = TreeVerificationLayout::from_plan(9, &empty_plan, 1).unwrap();
        assert_eq!(root_only.len(), 1);
        assert_eq!(root_only.tokens, vec![9]);
        assert_eq!(root_only.node_ids, vec![ROOT]);
        root_only.validate().unwrap();

        // Runtime-capacity clamping helpers (not a fixed 64-row budget).
        assert_eq!(clamp_verification_rows(100, 12), 12);
        assert_eq!(clamp_verification_rows(8, 12), 8);
        assert_eq!(clamp_verification_draft_budget(100, 12), 11);
        assert_eq!(clamp_verification_draft_budget(0, 12), 0);
        assert_eq!(TreeVerificationLayout::draft_budget_for_capacity(100, 12), 11);
        assert_eq!(TreeVerificationLayout::draft_budget_for_capacity(100, 0), 0);

        // from_tree respects total row capacity including root.
        let layout_cap = TreeVerificationLayout::from_tree(&tree, 9, 3).unwrap();
        assert!(layout_cap.len() <= 3);
        assert!(layout_cap.len() >= 1);
        assert_eq!(layout_cap.tokens[0], 9);
        layout_cap.validate().unwrap();
        // from_tree_with_capacity clamps requested rows to runtime capacity.
        let clamped = TreeVerificationLayout::from_tree_with_capacity(&tree, 9, 99, 2).unwrap();
        assert!(clamped.len() <= 2);
        clamped.validate().unwrap();
        assert!(matches!(
            TreeVerificationLayout::from_tree(&tree, 9, 0),
            Err(TreeError::InvalidPlan(_))
        ));
    }

    #[test]
    fn layout_rejects_malformed_parents_cycles_depth_and_duplicates() {
        // Out-of-range parent index.
        let plan = bare_verification_plan(
            vec![1],
            vec![Some(5)],
            vec![1],
            vec![10],
        );
        let err = TreeVerificationLayout::from_plan(0, &plan, 8).unwrap_err();
        assert_plan_err_contains(&err, "out-of-range parent");

        // Self-parent cycle.
        let plan = bare_verification_plan(
            vec![1],
            vec![Some(0)],
            vec![1],
            vec![10],
        );
        let err = TreeVerificationLayout::from_plan(0, &plan, 8).unwrap_err();
        assert_plan_err_contains(&err, "cycle");

        // Non-topological parent reference (two-row cycle).
        let plan = bare_verification_plan(
            vec![1, 2],
            vec![Some(1), Some(0)],
            vec![1, 1],
            vec![10, 11],
        );
        let err = TreeVerificationLayout::from_plan(0, &plan, 8).unwrap_err();
        assert_plan_err_contains(&err, "precede");

        // Root-child depth must be 1; deeper row depth must equal parent depth + 1.
        let plan = bare_verification_plan(
            vec![1],
            vec![None],
            vec![2],
            vec![10],
        );
        let err = TreeVerificationLayout::from_plan(0, &plan, 8).unwrap_err();
        assert_plan_err_contains(&err, "depth mismatch");

        let plan = bare_verification_plan(
            vec![1, 2],
            vec![None, Some(0)],
            vec![1, 3],
            vec![10, 11],
        );
        let err = TreeVerificationLayout::from_plan(0, &plan, 8).unwrap_err();
        assert_plan_err_contains(&err, "depth mismatch");

        // Position must equal depth relative to the prefix.
        let mut plan = bare_verification_plan(
            vec![1, 2],
            vec![None, Some(0)],
            vec![1, 2],
            vec![10, 11],
        );
        plan.positions[1] = 5;
        let err = TreeVerificationLayout::from_plan(0, &plan, 8).unwrap_err();
        assert_plan_err_contains(&err, "position mismatch");

        // Duplicate sibling token at the root and under a deeper parent.
        let plan = bare_verification_plan(
            vec![1, 2],
            vec![None, None],
            vec![1, 1],
            vec![10, 10],
        );
        assert!(matches!(
            TreeVerificationLayout::from_plan(0, &plan, 8),
            Err(TreeError::DuplicateToken { parent: ROOT, token: 10 })
        ));
        let plan = bare_verification_plan(
            vec![1, 2, 3],
            vec![None, Some(0), Some(0)],
            vec![1, 2, 2],
            vec![10, 10, 10],
        );
        assert!(matches!(
            TreeVerificationLayout::from_plan(0, &plan, 8),
            Err(TreeError::DuplicateToken { parent: 1, token: 10 })
        ));
        // Same token under different parents is allowed.
        let plan = bare_verification_plan(
            vec![1, 2],
            vec![None, None],
            vec![1, 1],
            vec![10, 20],
        );
        let ok = TreeVerificationLayout::from_plan(0, &plan, 8).unwrap();
        assert_eq!(ok.tokens, vec![0, 10, 20]);

        // Reserved root node id, duplicate node id, and parallel-array mismatch.
        let plan = bare_verification_plan(vec![ROOT], vec![None], vec![1], vec![10]);
        assert!(matches!(
            TreeVerificationLayout::from_plan(0, &plan, 8),
            Err(TreeError::InvalidPlan(_))
        ));
        let plan = bare_verification_plan(
            vec![1, 1],
            vec![None, None],
            vec![1, 1],
            vec![10, 11],
        );
        assert!(matches!(
            TreeVerificationLayout::from_plan(0, &plan, 8),
            Err(TreeError::InvalidPlan(_))
        ));
        let mut plan = bare_verification_plan(
            vec![1],
            vec![None],
            vec![1],
            vec![10],
        );
        plan.tokens.clear();
        let err = TreeVerificationLayout::from_plan(0, &plan, 8).unwrap_err();
        assert_plan_err_contains(&err, "different lengths");
    }

    #[test]
    fn layout_greedy_and_greedy_target_law_match_sequential_argmax() {
        let mut tree = DraftTree::new();
        let n5 = tree.add_child(ROOT, 5, 0.55, 1, DraftSourceKind::Small, 0).unwrap();
        let n6 = tree.add_child(ROOT, 6, 0.40, 1, DraftSourceKind::Small, 0).unwrap();
        let n7 = tree.add_child(n5, 7, 0.2, 1, DraftSourceKind::Small, 0).unwrap();
        let n8 = tree.add_child(n5, 8, 0.6, 1, DraftSourceKind::Small, 0).unwrap();
        let n9 = tree.add_child(n6, 9, 0.8, 1, DraftSourceKind::Small, 0).unwrap();
        let root_target = token_dist(&[(5, 0.55), (6, 0.40), (7, 0.05)]);
        let mut node_targets = vec![Vec::new(); tree.len()];
        node_targets[n5 as usize] = token_dist(&[(7, 0.2), (8, 0.6), (5, 0.2)]);
        node_targets[n6 as usize] = token_dist(&[(9, 0.8), (10, 0.2)]);
        node_targets[n7 as usize] = token_dist(&[(11, 0.7), (12, 0.3)]);
        node_targets[n8 as usize] = token_dist(&[(21, 0.9), (22, 0.1)]);
        node_targets[n9 as usize] = token_dist(&[(13, 1.0)]);
        let layout = TreeVerificationLayout::from_tree(&tree, 77, 64).unwrap();
        let row_targets = row_targets_for_layout(&layout, &root_target, &node_targets);

        let got = verify_layout_greedy(&layout, &row_targets).unwrap();
        assert_eq!(got.accepted_tokens, vec![5, 8]);
        assert_eq!(got.committed_path, vec![n5, n8]);
        assert_eq!(got.committed_node, n8);
        assert_eq!(got.next_token, 21);
        assert_eq!(got.stopped_node, n8);

        // Independent sequential argmax walk over the same layout rows.
        let mut row = 0usize;
        let mut seq_rows = Vec::new();
        let mut seq_tokens = Vec::new();
        loop {
            let token = ops::dist_argmax(&row_targets[row]).unwrap();
            let child_rows = layout.children_of(row);
            if let Some(&child) = child_rows.iter().find(|&&r| layout.tokens[r] == token) {
                seq_tokens.push(token);
                seq_rows.push(child);
                row = child;
            } else {
                assert_eq!(seq_tokens, got.accepted_tokens);
                assert_eq!(seq_tokens, vec![5, 8]);
                let expected_rows: Vec<usize> = got
                    .committed_path
                    .iter()
                    .map(|&n| layout.node_ids.iter().position(|&x| x == n).unwrap())
                    .collect();
                assert_eq!(seq_rows, expected_rows);
                assert_eq!(layout.node_ids[row], n8);
                assert_eq!(row, layout.node_ids.iter().position(|&x| x == n8).unwrap());
                assert_eq!(token, got.next_token);
                break;
            }
        }

        // Greedy effective target distributions are one-hot argmax distributions; the target
        // sampling-match law must follow the exact same path for every uniform draw.
        let greedy_rows: Vec<Vec<(u32, f32)>> = row_targets
            .iter()
            .map(|target| vec![(ops::dist_argmax(target).unwrap(), 1.247)])
            .collect();
        for seed in 0..8u64 {
            let res = verify_layout_sampled_target_seeded(&layout, &greedy_rows, seed).unwrap();
            assert_eq!(res.accepted_tokens, got.accepted_tokens);
            assert_eq!(res.committed_path, got.committed_path);
            assert_eq!(res.committed_node, got.committed_node);
            assert_eq!(res.committed_rows, vec![
                layout.node_ids.iter().position(|&n| n == n5).unwrap(),
                layout.node_ids.iter().position(|&n| n == n8).unwrap(),
            ]);
            assert_eq!(res.next_token, got.next_token);
            assert_eq!(res.stopped_node, got.stopped_node);
            assert_eq!(res.stopped_row, layout.node_ids.iter().position(|&n| n == n8).unwrap());
            assert!(res.stopped_at_leaf);
            assert!((res.next_token_prob - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn target_law_layout_forced_mismatch_leaf_bonus_and_full_chain() {
        let mut tree = DraftTree::new();
        let n5 = tree.add_child(ROOT, 5, 0.55, 1, DraftSourceKind::Small, 0).unwrap();
        let n6 = tree.add_child(ROOT, 9, 0.40, 20, DraftSourceKind::Small, 0).unwrap();
        let n8 = tree.add_child(n5, 8, 0.6, 1, DraftSourceKind::Small, 0).unwrap();
        let _ = n6;
        let layout = TreeVerificationLayout::from_tree(&tree, 0, 32).unwrap();
        let row_of = |node: NodeId| layout.node_ids.iter().position(|&n| n == node).unwrap();
        let row_n5 = row_of(n5);
        let row_n8 = row_of(n8);
        let mut rows = vec![vec![(5u32, 1.0f32)]; layout.len()];

        // Root mismatch: target sample 99 matches no child; emitted as bonus at row 0.
        rows[0] = vec![(99, 1.0)];
        rows[row_n5] = vec![(8, 1.0)];
        rows[row_n8] = vec![(21, 1.0)];
        let res = verify_layout_sampled_target_seeded(&layout, &rows, 1).unwrap();
        assert!(res.accepted_tokens.is_empty());
        assert!(res.committed_path.is_empty());
        assert_eq!(res.committed_node, ROOT);
        assert_eq!(res.next_token, 99);
        assert_eq!(res.stopped_row, 0);
        assert_eq!(res.stopped_node, ROOT);
        assert!(!res.stopped_at_leaf);
        assert!((res.next_token_prob - 1.0).abs() < 1e-6);

        // Middle mismatch: accept root child 5, then target sample 99 at node 5 -> bonus.
        rows[0] = vec![(5, 1.0)];
        rows[row_n5] = vec![(99, 1.0)];
        let res = verify_layout_sampled_target_seeded(&layout, &rows, 2).unwrap();
        assert_eq!(res.accepted_tokens, vec![5]);
        assert_eq!(res.committed_path, vec![n5]);
        assert_eq!(res.committed_rows, vec![row_n5]);
        assert_eq!(res.committed_node, n5);
        assert_eq!(res.next_token, 99);
        assert_eq!(res.stopped_row, row_n5);
        assert_eq!(res.stopped_node, n5);
        assert!(!res.stopped_at_leaf);

        // Full path to leaf: accept 5 then 8, then emit leaf bonus 21 from leaf target.
        rows[row_n5] = vec![(8, 1.0)];
        let res = verify_layout_sampled_target_seeded(&layout, &rows, 3).unwrap();
        assert_eq!(res.accepted_tokens, vec![5, 8]);
        assert_eq!(res.committed_path, vec![n5, n8]);
        assert_eq!(res.committed_rows, vec![row_n5, row_n8]);
        assert_eq!(res.committed_node, n8);
        assert_eq!(res.next_token, 21);
        assert_eq!(res.stopped_row, row_n8);
        assert_eq!(res.stopped_node, n8);
        assert!(res.stopped_at_leaf);
        assert!(res.next_token_prob > 0.0);

        // Longer chain: full acceptance of every draft token then leaf bonus.
        let mut chain = DraftTree::new();
        let c1 = chain.add_child(ROOT, 50, 0.9, 1, DraftSourceKind::Small, 0).unwrap();
        let c2 = chain.add_child(c1, 51, 0.8, 1, DraftSourceKind::Small, 0).unwrap();
        let c3 = chain.add_child(c2, 52, 0.7, 1, DraftSourceKind::Small, 0).unwrap();
        let chain_layout = TreeVerificationLayout::from_tree(&chain, 0, 16).unwrap();
        let mut chain_node_targets: Vec<Vec<(u32, f32)>> = vec![Vec::new(); chain.len()];
        chain_node_targets[c1 as usize] = vec![(51, 1.0)];
        chain_node_targets[c2 as usize] = vec![(52, 1.0)];
        chain_node_targets[c3 as usize] = vec![(99, 1.0)];
        let chain_rows =
            row_targets_for_layout(&chain_layout, &[(50, 1.0)], &chain_node_targets);
        let res = verify_layout_sampled_target_seeded(&chain_layout, &chain_rows, 7).unwrap();
        assert_eq!(res.accepted_tokens, vec![50, 51, 52]);
        assert_eq!(res.committed_path, vec![c1, c2, c3]);
        assert_eq!(res.committed_rows.len(), 3);
        assert_eq!(res.committed_node, c3);
        assert_eq!(res.next_token, 99);
        assert_eq!(res.stopped_node, c3);
        assert!(res.stopped_at_leaf);

        // Missing/empty row targets surface structured errors.
        let mut bad_rows = rows.clone();
        bad_rows[row_n5].clear();
        assert!(matches!(
            verify_layout_sampled_target_seeded(&layout, &bad_rows, 1),
            Err(TreeError::EmptyDistribution(_))
        ));
        assert!(matches!(
            verify_layout_greedy(&layout, &rows[..1]),
            Err(TreeError::TargetMissing(_))
        ));
    }

    #[test]
    fn target_law_exact_multibranch_distribution_with_sibling_isolation() {
        let mut tree = DraftTree::new();
        // Draft edge weights differ wildly from target probabilities; the target-sampling-match
        // law must not depend on them beyond child presence.
        let n10 = tree.add_child(ROOT, 10, 0.01, 1, DraftSourceKind::Small, 0).unwrap();
        let n20 = tree.add_child(ROOT, 20, 0.99, 1, DraftSourceKind::Small, 0).unwrap();
        let n11 = tree.add_child(n10, 11, 0.2, 1, DraftSourceKind::Small, 0).unwrap();
        let n12 = tree.add_child(n10, 12, 0.8, 1, DraftSourceKind::Small, 0).unwrap();
        let n21 = tree.add_child(n20, 21, 0.7, 1, DraftSourceKind::Small, 0).unwrap();
        let n22 = tree.add_child(n20, 22, 0.3, 1, DraftSourceKind::Small, 0).unwrap();
        let root_target = token_dist(&[(10, 0.4), (20, 0.3), (30, 0.3)]);
        let mut node_targets = vec![Vec::new(); tree.len()];
        // Under accepted 10: children are 11,12; token 13 is absent (forced mismatch bonus).
        node_targets[n10 as usize] = token_dist(&[(11, 0.5), (12, 0.25), (13, 0.25)]);
        // Under accepted 20: both next tokens match children.
        node_targets[n20 as usize] = token_dist(&[(21, 0.6), (22, 0.4)]);
        // Leaf targets emit a deterministic bonus token.
        node_targets[n11 as usize] = token_dist(&[(14, 1.0)]);
        node_targets[n12 as usize] = token_dist(&[(15, 1.0)]);
        node_targets[n21 as usize] = token_dist(&[(23, 1.0)]);
        node_targets[n22 as usize] = token_dist(&[(24, 1.0)]);
        let layout = TreeVerificationLayout::from_tree(&tree, 0, 64).unwrap();
        let rows = row_targets_for_layout(&layout, &root_target, &node_targets);

        // Exhaustive deterministic enumeration over a 20-cell midpoint uniform grid. All target
        // probability boundaries (0.3,0.4,0.5,0.6,0.7,0.75) are multiples of 1/20, so every cell
        // midpoint falls strictly inside one sampling interval and the counts are exact.
        let cells = 20usize;
        let mut counts: BTreeMap<Vec<u32>, usize> = BTreeMap::new();
        for k0 in 0..cells {
            for k1 in 0..cells {
                for k2 in 0..cells {
                    let draws = [
                        (k0 as f64 + 0.5) / cells as f64,
                        (k1 as f64 + 0.5) / cells as f64,
                        (k2 as f64 + 0.5) / cells as f64,
                    ];
                    let mut idx = 0usize;
                    let mut rng = || {
                        let v = draws[idx];
                        idx += 1;
                        v
                    };
                    let res = verify_layout_sampled_target(&layout, &rows, &mut rng).unwrap();
                    let mut sequence = res.accepted_tokens.clone();
                    sequence.push(res.next_token);
                    *counts.entry(sequence).or_insert(0) += 1;
                }
            }
        }
        let total = (cells * cells * cells) as f64;
        let expected: BTreeMap<Vec<u32>, f64> = [
            (vec![30], 0.3),
            (vec![10, 13], 0.1),
            (vec![10, 11, 14], 0.2),
            (vec![10, 12, 15], 0.1),
            (vec![20, 21, 23], 0.18),
            (vec![20, 22, 24], 0.12),
        ]
        .into_iter()
        .collect();
        assert_eq!(counts.len(), expected.len(), "counts={counts:?}");
        for (seq, want) in &expected {
            let got = *counts.get(seq).unwrap_or_else(|| panic!("missing sequence {seq:?}")) as f64 / total;
            assert!((got - want).abs() < 1e-12, "seq {seq:?}: got {got}, want {want}");
        }
        // Marginal first-token distribution equals root target.
        let mut p_first10 = 0usize;
        let mut p_first20 = 0usize;
        let mut p_first30 = 0usize;
        for (seq, n) in &counts {
            match seq.first().copied() {
                Some(10) => p_first10 += *n,
                Some(20) => p_first20 += *n,
                Some(30) => p_first30 += *n,
                other => panic!("unexpected first token {other:?}"),
            }
        }
        assert!((p_first10 as f64 / total - 0.4).abs() < 1e-12);
        assert!((p_first20 as f64 / total - 0.3).abs() < 1e-12);
        assert!((p_first30 as f64 / total - 0.3).abs() < 1e-12);

        // Sibling isolation: branch 10 only uses its own children {11,12}; branch 20 only
        // {21,22}; shared root prefix does not mix conditionals.
        for seq in counts.keys() {
            match seq[0] {
                10 => {
                    assert!(seq.len() >= 2);
                    assert!(matches!(seq[1], 11 | 12 | 13), "seq={seq:?}");
                    assert!(!seq.iter().any(|t| [21, 22, 23, 24].contains(t)), "seq={seq:?}");
                }
                20 => {
                    assert!(seq.len() >= 2);
                    assert!(matches!(seq[1], 21 | 22), "seq={seq:?}");
                    assert!(!seq.iter().any(|t| [11, 12, 13, 14, 15].contains(t)), "seq={seq:?}");
                }
                30 => assert_eq!(seq.len(), 1),
                _ => unreachable!(),
            }
        }
        // Conditional on first token 10, continuation matches node 10's target exactly:
        // 11 -> .5 (then leaf 14), 12 -> .25 (leaf 15), 13 -> .25 mismatch bonus.
        let n10_total = p_first10 as f64;
        let cond = |seq: &[u32]| *counts.get(seq).unwrap_or(&0) as f64 / n10_total;
        assert!((cond(&[10, 11, 14]) - 0.5).abs() < 1e-12);
        assert!((cond(&[10, 12, 15]) - 0.25).abs() < 1e-12);
        assert!((cond(&[10, 13]) - 0.25).abs() < 1e-12);
        // Conditional on first token 20, continuation matches node 20's target exactly.
        let n20_total = p_first20 as f64;
        let cond20 = |seq: &[u32]| *counts.get(seq).unwrap_or(&0) as f64 / n20_total;
        assert!((cond20(&[20, 21, 23]) - 0.6).abs() < 1e-12);
        assert!((cond20(&[20, 22, 24]) - 0.4).abs() < 1e-12);
        let _ = (n11, n12, n21, n22);
    }
}

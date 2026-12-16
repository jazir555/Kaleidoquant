# TreeGraft / shared tree speculation

Status of the TreeGraft workstream (arXiv:2608.26112) as of 2026-12-16. Documentation-only snapshot; test counts
below are recorded from the implementation work and were not re-run during this docs pass. Master tracker:
[IMPLEMENTATION.md](IMPLEMENTATION.md).

## Status

| Item | Status | Location / note |
|---|---|---|
| Draft tree and node model | Implemented | `src/spec_tree.rs` (`DraftTree`, `DraftNode`, `NodeId`, `ROOT`, `DraftSourceKind`) |
| Cumulative scores, Top-W/top-M expansion, deterministic ties | Implemented | `src/spec_tree.rs:633` (`expand_standard`), `select_parents` / `expand_selected_parents` |
| Small-drafter newly-generated-only expansion | Implemented | `expand_small` (`src/spec_tree.rs:647`) |
| Middle-drafter revisiting/rescoring and non-destructive grafting | Implemented | `graft` (`src/spec_tree.rs:713-803`), recomputed path scores from the middle source's own distribution |
| Ancestor-preserving budgeted pruning / `VerificationPlan` | Implemented | `try_build_verification_plan`, `build_verification_plan`, `VerificationPlan::validate` |
| Greedy and sampled path acceptance | Implemented | `verify_greedy`, `verify_sampled`, `verify_sampled_seeded`, `TreeRng`, helpers in `src/ops.rs:501-643` |
| `OnlineScheduler` (14 features, heuristic + JSON linear/MLP) | Implemented | `SCHEDULER_FEATURE_NAMES` (14), `extract_scheduler_features`, `SchedulerWeights` version 1 JSON, `OnlineScheduler` |
| N-gram `DraftSource` adapter (simple/suffix/map/mod/cache) | Implemented | `NgramCandidateSet`/`NgramCandidateMeta` (`src/ngram.rs:24-50`), immutable candidate queries (`1940-2020`), `NgramDraftSource` (`2261-2558`); recorded tests: ngram 37, spec_tree 19, tree_ops 1 |
| Root-aware verification layout / target-sampling-match / sampling eligibility | In progress | `TreeVerificationLayout` (`src/spec_tree.rs:1037+`), `tree_sampled_target_step`, `TreeSamplingParams`, `tree_sampling_eligible` (`src/ops.rs:646-910`); tests added in working tree, not yet runtime-wired |
| Other `DraftSource` adapters (MTP / DFlash / DSpark) | Queued | Existing runtime MTP/DFlash paths use linear speculative loops |
| GPU/CPU runtime integration: tree-attention backend, CUDA kernel, CPU oracle | Queued | No tree-attention kernel/oracle in tree; layout/target-law helpers are preparation only |
| Path commit/rollback incl. PLE/DeltaNet/QSA | Queued | Existing linear verify rollback exists separately; tree path rollback not wired |
| CLI / serve / calibrate flags | Queued | No TreeGraft CLI flags yet; existing flags control linear speculation |
| End-to-end distribution tests and benchmarks | Queued | Core distribution tests exist; end-to-end model-level tests/benchmarks pending |
| Offline value-system training | N/A | Inference-only repository; weights are loaded from external versioned JSON, no optimizer/training loop |
| DP / multi-GPU scheduler | N/A | Single-GPU scope |

## Core API and invariants

- **Tree construction** (`src/spec_tree.rs`): root node 0 has `parent = None`, depth 0, score 1; children are unique
  per parent token and sorted/deterministic metadata uses `BTreeMap`. `DraftTree::validate` rejects missing parents,
  cycles, duplicate sibling tokens, depth mismatches, invalid probabilities and child-link mismatches.
- **Expansion**:
  - `expand_standard` selects the Top-W unexpanded nodes by cumulative path score with a deterministic tie-break and
    attaches their Top-M children.
  - `expand_small` restricts parents to the `newly_generated` set, matching the small-drafter incremental rule.
- **Grafting** (`graft`): the middle source visits nodes not yet visited by that source, recomputes edge
  probabilities/cumulative scores from its own conditional distributions along each root path, selects Top-W
  positions, and attaches Top-M new children **non-destructively** (existing branches retained; duplicate sibling
  tokens skipped; newly attached children remain unvisited). `TreeGraftSession` is a convenience driver for
  small/graft/verification-plan steps.
- **Verification plan**: non-root nodes ranked by cumulative path score; each node is accepted only with its full
  missing ancestor chain while the plan stays within `budget`. Rows are topologically ordered
  (`parent_indices` point to earlier rows) and carry `node`, `token`, `depth`, `position`, `path_score`, `edge_prob`.
  `validate` checks parallel-array lengths, budget, root exclusion, uniqueness, token/depth/position match, order and
  exact parent links. `dropped_nodes` counts nodes not selected.
- **Acceptance** (`src/ops.rs:501-643`):
  - `tree_greedy_step`: takes target argmax; if it matches a child, accept that child and continue; otherwise emit the
    target token. Sibling branches do not affect each other; on a linear chain this equals greedy linear speculative
    decoding.
  - `tree_sampled_step`: normalizes child edge weights into a conditional proposal, samples a child, accepts with
    `min(1, p/q)`, otherwise samples from the residual `max(p - q, 0)`. The three RNG draws are consumed in order:
    child choice, acceptance test, residual draw. With no usable children it samples the target directly. This
    preserves the exact target distribution over paths/tokens under shared-prefix conditional target distributions.
- **`OnlineScheduler`** (`src/spec_tree.rs:1230-1810`): 14 normalized features
  (`step_frac`, `budget_fill`, `draft_speed`, `draft_cost`, `middle_cost`, `call_rate`, `last_called`, `accept_rate`,
  `tree_size`, `tree_depth`, `frontier_size`, `frontier_entropy`, `path_score_gap`, `best_path_score`), bounded
  call/accept history, deterministic heuristic margin (`> 0` favors calling the middle drafter, additionally gated on
  `middle_available` and `budget > 0`), and externally trained weights as versioned JSON (`version = 1`) either linear
  or one-hidden-layer tanh MLP with exact feature-name validation, finite-weight checks and structured errors.
  Decisions/log entries record margin, features, reason, calls/skips and `used_weights`; an optional log hook is
  available.
- **N/A**: offline value-system training, DP and multi-GPU scheduling.

## Tests present

Recorded test results from the implementation work: **ngram 37**, **spec_tree 19**, **tree_ops 1** (all passing per
that work; not re-run in this docs pass). The current working tree contains additional in-progress
layout/target-sampling/eligibility tests (25 `#[test]` definitions in `src/spec_tree.rs` and 7 in `src/ops.rs`).

- `src/ngram.rs`: 17 module tests including candidate API/adapter behavior, plus n-gram suite tests matched by the
  recorded filtered run.
- `src/spec_tree.rs`: tree validation/paths, standard and small expansion, grafting, verification-plan pruning,
  ngram adapter expansion/grafting/filtering, greedy/sampled distribution preservation, scheduler features/heuristic,
  linear/MLP JSON/logging and history bounds, plus in-progress layout/target-law tests.
- `src/ops.rs`: tree step tests including `tree_ops_residual_and_sampled_step_preserve_distribution`,
  `tree_ops_sampled_target_step_matches_or_emits_bonus`, and
  `tree_ops_sampling_eligibility_allows_neutral_and_rejects_unsupported_controls`.

Commands:

```
cargo test --lib ngram
cargo test --lib spec_tree
cargo test --lib ops::tests::tree_ops
```

## ngram DraftSource adapter (completed)

`NgramDraftSource` (`src/ngram.rs:2261-2558`) adapts an `NgramDrafter` to the `DraftSource` trait:

- **Immutable candidate APIs for all n-gram modes**: `NgramDrafter::candidate_set_for_context`,
  `candidate_set`, `candidate_set_with_base`, `candidates_for_context`, and `candidates` query simple, suffix, map
  (`ngram-map-k`/`ngram-map-k4v`), mod (`ngram-mod`) and cache (`ngram-cache`) sources without mutating `history`,
  n-gram maps, mod tables or lookup caches. Context is `base + anchor + prefix` (default base is `drafter.history`;
  optional `with_context`/`with_anchor`), returning deterministically ordered, normalized next-token candidates
  capped by `max_candidates`/`top_m`.
- **Diagnostics metadata**: `NgramCandidateSet`/`NgramCandidateMeta` expose source id/kind, spec type, order,
  matched length, confidence, candidate count and cap via `last_candidate_set`/`last_meta`.
- **Newly-generated-only filtering**: `set_newly_generated`, `set_newly_generated_only`, `update_from_tree`,
  `update_from_tree_visited`, `allowed_parents`, `is_allowed_parent`, `exclude_parent`/`include_parent`. Nodes
  already expanded by this source or visited by another source (middle-drafter revisited positions) are excluded
  even if listed; freshly attached unvisited children remain allowed.
- **Convenience constructors**: `From<&NgramDrafter>`, `from_drafter`, `for_config(&drafter, &GraftConfig)`,
  `from_tree`/`from_tree_visited`; candidate probabilities are normalized and sorted by probability descending then
  token id ascending.
- Recorded adapter verification: ngram 37 + spec_tree 19 + tree_ops 1 tests pass.

## In progress: layout, target-sampling-match and eligibility

- **Root-aware verification layout** (`TreeVerificationLayout`, `clamp_verification_rows`,
  `clamp_verification_draft_budget`): root-inclusive flattened rows for CPU/GPU runtimes with parent row indices,
  relative positions, strict ancestor chains/masks, live-row flags, duplicate-sibling rejection and plan conversion.
- **Target-sampling-match law**: `tree_sampled_target_step` draws a token directly from the normalized target and
  matches it against child tokens (accept child or emit target sample as bonus), preserving exact target marginals
  with sibling isolation; exposed alongside the existing draft-proposal residual-sampling law.
- **Sampling eligibility**: `TreeSamplingParams`, `TreeSamplingIneligibilityReason`/`TreeSamplingIneligibility`,
  `tree_sampling_eligible`/`is_tree_sampling_eligible` validate sampler/request constraints (temperature, top-k/top-p/
  min-p, penalties, logit bias, grammar/DRY, min-new-tokens, supported request controls) before tree verification.
- Still pending: wiring these helpers into the runtime verification driver, GPU/CPU tree-attention integration,
  path commit/rollback and CLI/serve flags.

## Relationship to existing runtime speculation

Existing `--spec-type`/`--spec-default`/`--no-spec` and MTP/DFlash paths use linear draft/verify loops. Exact KLSB
mode enables automatic `ngram-mod` speculation by default (see [KLSB.md](KLSB.md) and [USAGE.md](USAGE.md)); that is
not TreeGraft. TreeGraft's tree driver still needs adapters, backend tree attention, commit/rollback and CLI wiring
before it can replace or complement those paths.

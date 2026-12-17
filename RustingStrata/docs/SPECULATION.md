# TreeGraft / shared tree speculation

Status of the TreeGraft workstream (arXiv:2608.26112) as of 2026-12-16. Documentation-only snapshot; test counts
below are reported from the implementation work and were not re-run during this docs sync. Master tracker:
[IMPLEMENTATION.md](IMPLEMENTATION.md). This sync updates [SPECULATION.md](SPECULATION.md),
[IMPLEMENTATION.md](IMPLEMENTATION.md) and [SOLOSPEC.md](SOLOSPEC.md); `USAGE.md`/`ENGRAM.md`/`KLSB_FORMAT.md` are
being edited by other agents.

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
| N-gram `DraftSource` adapter (simple/suffix/map/mod/cache) | Implemented | `NgramCandidateSet`/`NgramCandidateMeta` (`src/ngram.rs:24-50`), immutable candidate queries (`1940-2020`), `NgramDraftSource` (`2261-2558`); reported tests: ngram suite, spec_tree 25, ops 12 |
| Root-aware verification layout / target-sampling-match / sampling eligibility | Implemented (runtime-wired) | `TreeVerificationLayout` (`src/spec_tree.rs`), `tree_sampled_target_step`, `TreeSamplingParams`, `tree_sampling_eligible` (`src/ops.rs`), greedy/sampled layout verification helpers, `SoloSpecTree` layout/DraftSource hooks; wired into CPU/GPU tree runtime and serve rejection |
| Other `DraftSource` adapters (MTP / DFlash / DSpark) | Queued / stubs | Existing runtime MTP/DFlash paths use linear speculative loops; `SoloSpecAdapterStub` provides fail-closed stubs in `src/solospec.rs` |
| GPU tree verification runtime (Wave 3b) | Implemented | CUDA `attn_tree_64/128/256/512` ancestor-masked kernels (`src/cuda/kernels.cu`), `STRATA_TREE_ROWS` default 33 (chain `verify_rows`/`TMAX` 17), `GpuModel::verify_tree_greedy`/`verify_tree_sampled_target`, `TreeVerifyOutput` contract; native attention path + exact per-path fallback for mHC/Hadamard/PLE/QSA/LoRA/host-KV; KLSB exact guard; `SoloSpecTree` layout/`DraftSource` hooks; HIP/Vulkan explicit reject; reported tests: `tree_runtime` 6, GPU unit 5, `spec_tree` 25, `ops` 12, `solospec` 3 |
| Path commit/rollback incl. PLE/DeltaNet/QSA | Implemented for tree runtime | Committed path includes root; `accepted_tokens` + uncommitted `next_token` bonus; state/KV/Delta/conv/pos committed to accepted path, no sibling rollback; Delta/conv DFS branch-state exact FP32 kernels + path-replay commit (fused tree scan future); pure-attention KV gather commit; unsupported mHC/Hadamard/PLE/QSA/LoRA/host-KV use exact per-path fallback |
| CPU tree oracle / runtime | Implemented | `src/model.rs` (`tree_layout_logits`, `tree_verify_greedy`, `tree_verify_sampled_target`, `tree_commit_layout_rows`, `tree_verify_self_test`); `src/cpu_tree.rs` (`TreeRuntimeConfig`, layout/EOS-filtered layout, `TreeStats`, eligibility, SoloSpec draft-lane validation, scheduler loader); reported `cpu_tree` 6, `model` 58 |
| CLI / serve / bench flags and stats | Implemented | `src/main.rs`: `--spec-tree`/`--no-spec-tree`/`--spec-adapter`/`--spec-head`/`--spec-tree-width`/`--spec-tree-k`/`--spec-tree-branch-k`/`--spec-carry-topk`/`--spec-mask-token`/`--spec-klsb-exact`/`--spec-tree-top-w`/`--spec-tree-top-m`/`--spec-tree-verify-budget`/`--spec-tree-scheduler-weights`; `CpuRunner`/`GpuRunner::tree_spec_step`, tree precedence, capacity/budget clamp, duplicate-root prevention, deterministic sampler seed, GPU reply trimming disabled in tree mode, structured serve `400` rejection, bench JSON `tree` fields; reported bin tree 9 / bin spec 26 |
| End-to-end distribution tests and benchmarks | Partial / Queued | Core distribution tests plus CPU/GPU synthetic tree parity tests (`tests/tree_runtime.rs`); real-model tree benchmarks and solo-spec draft-lane/carry integration pending |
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

Reported test results from the implementation work (not re-run in this docs sync): **tree_runtime 6**, **GPU tree
unit 5**, **cpu_tree 6**, **spec_tree 25**, **ops 12**, **solospec 3**, plus **bin tree 9**, **bin spec 26** and
**model 58** for the CLI/model tree paths. Re-run the filtered suites before promoting them to verified results.

- `tests/tree_runtime.rs`: tree attention vs independent causal path attention bitwise, tree conv/DeltaNet
  branching vs sequential path, KLSB exact MoE multi-position verify reference, tree layout/backend capacity,
  SoloSpec-to-shared layout/DraftSource conversion, CPU worker mailbox capacity for tree rows; CUDA tests skip
  cleanly without a device.
- `src/gpu_model.rs`: tree-greedy vs sequential greedy + KV commit, capacity boundaries + sampled target, KLSB
  exact guard rejection, DeltaNet tree greedy, MoE rows above TMAX.
- `src/cpu_tree.rs`: config resolution/validation, EOS-filtered layout, emission/truncation and eligibility.
- `src/model.rs`: CPU tree oracle, greedy commit and self-test.
- `src/spec_tree.rs`: tree validation/paths, expansion, grafting, verification-plan pruning, ngram adapter, greedy/
  sampled laws, layout/target-sampling/eligibility and layout verification, scheduler features/heuristic/JSON.
- `src/ops.rs` / `tests/ops.rs`: tree step laws including `tree_ops_residual_and_sampled_step_preserve_distribution`,
  `tree_ops_sampled_target_step_matches_or_emits_bonus`, and
  `tree_ops_sampling_eligibility_allows_neutral_and_rejects_unsupported_controls`.

Commands:

```
cargo test --test tree_runtime
cargo test --lib spec_tree
cargo test --lib ops
cargo test --lib cpu_tree
cargo test --lib gpu_model::tests::tree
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
- Reported adapter verification (not re-run in this docs sync): ngram 37 + spec_tree 19 + tree_ops 1 tests pass.

## Layout, target-sampling-match and eligibility (implemented and runtime-wired)

- **Root-aware verification layout** (`TreeVerificationLayout`, `clamp_verification_rows`,
  `clamp_verification_draft_budget`): root-inclusive flattened rows for CPU/GPU runtimes with parent row indices,
  relative positions, strict ancestor chains/masks, live-row flags, duplicate-sibling rejection and plan conversion.
  Layout-based greedy/sampled verification helpers and result types are in `src/spec_tree.rs`; `SoloSpecTree`
  exposes `to_layout`/`solospec_tree_to_layout` and `SoloSpecTreeDraftSource` (`src/solospec.rs`).
- **Target-sampling-match law**: `tree_sampled_target_step` draws a token directly from the normalized target and
  matches it against child tokens (accept child or emit target sample as bonus), preserving exact target marginals
  with sibling isolation; exposed alongside the existing draft-proposal residual-sampling law.
- **Sampling eligibility**: `TreeSamplingParams`, `TreeSamplingIneligibilityReason`/`TreeSamplingIneligibility`,
  `tree_sampling_eligible`/`is_tree_sampling_eligible` validate sampler/request constraints (temperature, top-k/top-p/
  min-p, penalties, logit bias, grammar/DRY, min-new-tokens, supported request controls) before tree verification.
  The CPU/GPU tree step and serve path reject ineligible requests up front (structured `400` JSON in serve).
- **GPU tree runtime (Wave 3b)**: `GpuModel::verify_tree_greedy` / `verify_tree_sampled_target` return
  `TreeVerifyOutput`; the native CUDA `attn_tree` ancestor-masked path is used where supported (single-part model,
  no windows/host-KV/mHC/Hadamard/PLE/QSA/LoRA/gated attention), with exact per-path fallback otherwise. Delta/conv
  rows use exact FP32 branch-state stacks in DFS order; commit replays the accepted path for Delta/conv, gathers KV
  rows for pure attention, and advances `pos`. Committed tokens include the root; `next_token` is the uncommitted
  bonus; rejected sibling branches are never rolled back individually. `STRATA_TREE_ROWS` defaults to 33 (clamped
  2..=64) and is decoupled from chain `TMAX` 17. KLSB exact guard rejects lossy verifier rows; HIP/Vulkan explicitly
  reject tree verification.
- **CPU/CLI runtime**: `src/cpu_tree.rs` builds EOS-filtered n-gram draft layouts and validates config/stats/
  eligibility/scheduler weights; `model.rs` provides the exact CPU tree oracle/commit/self-test; `main.rs` wires
  `--spec-tree` and related flags into `CpuRunner`/`GpuRunner::tree_spec_step`, bench JSON tree fields and serve
  rejection, with tree mode taking precedence over linear speculation.
- **Remaining**: MTP/DFlash/DSpark adapters; SoloSpec draft-lane LoRA/GPU scorer/head-driven k/carry and
  `VerifierCarry` integration; fused CUDA tree scan; one-pass packed lane/sparse draft attention; real-model
  benchmarks.

## Relationship to existing runtime speculation

Existing `--spec-type`/`--spec-default`/`--no-spec` and MTP/DFlash paths use linear draft/verify loops. Exact KLSB
mode enables automatic `ngram-mod` speculation by default (see [KLSB.md](KLSB.md) and [USAGE.md](USAGE.md)); that is
not TreeGraft. `--spec-tree` selects the TreeGraft runtime path (auto enabling the `ngram-mod` draft source when no
other source is configured) and takes precedence over linear n-gram speculation. Exact KLSB's CPU Wave 2a and GPU
Wave 2b optimizations (multi-position verify reuse, paired kernels, fusions) improve the existing linear verify
path; the KLSB exact tree guard keeps tree verification bit-exact when a sidecar is attached.

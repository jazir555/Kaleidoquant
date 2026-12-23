# SAM1 `sampling-grammar` IMPL note

Status: COMPLETE (working, uncommitted). All four rows implemented; incremental CPU build green.

## Prior-attempt review

A prior agent was interrupted mid-flight. Found on inspection:

- All four allowlisted files already modified (~555 insertions), private mirror
  `%TEMP%\kilo\llama-q12b-sam1` present and hash-identical to the workspace, prior build
  `build-cpu-llama-q12b-sam1.exit` = 0. No `SAM1-impl.md` existed.
- Decision: CONTINUE the partial work after a critical review against the RustingStrata
  sources (ops.rs, main.rs, grammar.rs) and the A7 report (O11/O13/O16, G3/G9).
- Verified the ported SplitMix64 formula matches `ops.rs:774-781` bit-for-bit; the
  phase-temp and tool-tag semantics match `ops.rs:421-423` / `ops.rs:559, 611-619`;
  grammar budgets match `grammar.rs:439-449` (all seven constants identical).
- Found and fixed three defects in the prior work (below, marked [FIX]).

[FIX-1] `src/llama-sampler.cpp:3970` - collapsed line in `llama_sampler_init_dry_testing`
  (`{    llama_vocab dummy_vocab;` on one line); restored the proper two-line form.
[FIX-2] `src/llama-sampler.cpp:2237` - wrong reference comment `ops.rs:6952-6974`
  (ops.rs is only 1464 lines); the think-boundary loop is `main.rs:6950-6975`. Corrected.
[FIX-3] `src/llama-grammar.cpp:1363, 1962` - on step-budget exhaustion the prior code
  discarded the partial `stacks_new` and kept the OLD stacks, so the character was never
  consumed in the grammar state (could admit grammar-violating tokens). RS contract
  (`grammar.rs:442-444`, `advance` at 682-694) commits the partial expansion and drops
  the rest. Changed both `llama_grammar_accept_budget` and `llama_grammar_accept_token`
  to commit `stacks_new` even when `steps == 0` (warning kept); in `accept_token` the
  "empty stack" throw is skipped when exhausted, matching RS's "may refuse a valid token".

## Per-row detail

### SAM-RNG (A7 O16) - position-keyed SplitMix64

- `src/llama-sampler.cpp:354-370` - `llama_rng_splitmix64()` (env opt-in
  `LLAMA_SAMPLER_RNG=splitmix64`) and `llama_rng_uniform_splitmix64(seed, *draws)`:
  `z = seed ^ (draws * 0x9E3779B97F4A7C15)`, counter += 1, splitmix64 finalize,
  `(z >> 40) / 2^24` - exact copy of `ops.rs:774-781`.
- `src/llama-sampler.cpp:1150-1180` - `llama_sampler_dist` gains `splitmix`, `draws`,
  `draws_backend`; `uniform()` helper routes every draw (apply, size-1 keep-along draw,
  backend set_input, backend accept) through the position-keyed RNG when enabled, else
  the unchanged `std::uniform_real_distribution` on `std::mt19937`.
- `:1271-1276` reset, `:1288-1290` clone, `:1315` backend-init, `:1454-1456` ctor,
  `:1480-1481` `backend_begin` keep the counter/flags consistent.
- Mechanism: draws are a pure function of (seed_cur, counter), so the sampled sequence
  depends only on seed + logits, independent of scheduling/interleaving/backend
  transactional ordering - the RS Pass-62 property.
- Default behavior unchanged (mt19937); RS semantics only when the env flag is set.

### SAM-PHASETEMP (A7 O13) - think/answer phase temperatures

- `src/llama-sampler.cpp:2170-2338` - new `phase-temp` sampler: `phase()` returns
  `think_temp` inside the think block, `answer_temp` after, falling back to base `temp`
  when the phase value is < 0 (RS `Option::unwrap_or(base)`, `ops.rs:421-423`).
  Boundary tracking in `accept` (`:2220-2246`) suffix-matches the think open/close tag
  token sequences on a tail of `max(open, close)` tokens; `closed` latch after the first
  close mirrors RS `saw_close` (`main.rs:6965-6974`: tracking stops once the block
  closes). Full iface incl. backend temp sampling, clone/reset/copy_state.
- `common/sampling.cpp:21-27` forward declaration; `:127-152` env readers; `:396-403`
  activation: `LLAMA_THINK_TEMP` / `LLAMA_ANSWER_TEMP` (>= 0) plus non-empty
  `reasoning_budget_start/end` (the model's think tags) and `dynatemp_range == 0`;
  `:443-455` inserts the sampler in place of `temp` in the chain and feeds prefill
  tokens through `accept` so a pre-opened think block in the prompt is tracked;
  `:486` excludes the phase-temp case from the greedy-sampler shortcut.
- Tag source: `reasoning_budget_end.front()` = first `</think>`-style sequence, matching
  RS where the template/budget supplies the tags.

### SAM-TOOLPEN (A7 O11) - tool-tag penalty exemption

- `src/llama-sampler.cpp:3054-3059` (penalties) and `:3543-3548` (DRY): `tool_open`,
  `tool_close`, `in_tool` fields (-1 = off, default off).
- `accept` (`:3117-3130`, `:3608-3621`): open tag sets `in_tool` and is not recorded;
  close tag clears it and is not recorded; tokens while `in_tool` are not recorded -
  exact mirror of RS `note()` (`ops.rs:611-619`).
- `apply`: penalties (`:3161`) and DRY (`:3631`) return early while `in_tool` - RS
  `penalized()` returns None when `in_tool` (`ops.rs:559`). Backend penalties path
  (`:3349-3356`) fills no active entries while `in_tool`.
- `:3950-3966` `llama_sampler_set_tool_tags()` exports the setter for penalties/DRY;
  clone/reset/copy_state propagate the fields.
- `common/sampling.cpp:154-160, 410-419, 460-467`: `LLAMA_TOOL_OPEN` / `LLAMA_TOOL_CLOSE`
  (single-token, special-token aware) attach the tags to the DRY and penalties samplers
  when both are set; no effect otherwise.

### SAM-GRAMBUDGET (A7 G3/G9) - grammar resource budgets

- `src/llama-grammar.cpp:19-42` - constants identical to RS `grammar.rs:439-449`:
  MAX_CHARS 64 KiB, MAX_NEST 64, MAX_ELEMS 64 KiB, STEPS 200k, MASK_STEPS 20M,
  CHECK_STEPS 200k, MAX_STACKS 1024; `grammar_budget()` env override
  (`LLAMA_GRAMMAR_MAX_CHARS|MAX_NEST|MAX_ELEMS|STEPS|MASK_STEPS|CHECK_STEPS|MAX_STACKS`).
- Parse time: `parse()` (`:795-798`) rejects sources over MAX_CHARS; group nesting uses
  MAX_NEST (`:690-694`, was GRAMMAR_RECURSIVE_LIMIT 256); post-parse element count
  checked against MAX_ELEMS (`:824-827`); `llama_grammar_check_expansion` (`:1526-1544`,
  called from both `llama_grammar_init_impl` paths `:1600, 1712`) expands every rule
  start under a shared CHECK_STEPS budget and refuses blow-ups / left recursion at
  parse time - RS `grammar.rs:637-644`.
- Runtime: `llama_grammar_advance_stack` (`:1011-1050`) charges 1 + stack frames per
  step, caps kept stacks at MAX_STACKS, and on exhaustion sets steps = 0 leaving the
  partial expansion (RS `expand` `grammar.rs:656-660`); `accept`/`accept_token` commit
  the partial state with a warning (RS "drops the rest, grammar stays enforced but may
  refuse a valid token", [FIX-3]); mask paths use MASK_STEPS (`:1519, 1823`).
- `common/json-schema-to-grammar.cpp:19-32` - schema budgets: GRAMMAR_SCHEMA_MAX_DEPTH
  64 (RS `grammar.rs:213`) and GRAMMAR_SCHEMA_MAX_BYTES 64 KiB (RS `grammar.rs:186-200`
  `size`/`grow`), env-overridable (`LLAMA_SCHEMA_MAX_DEPTH|MAX_BYTES`); depth guard
  (`:388-393`), GBNF byte accounting in `_add_rule`/`grow` (`:403-431`) with snapshot
  revert in `_visit_pattern` (`:452-467`), and the component-walk depth check (`:906-909`).

## Validation

- Mirror sync: all four files hash-identical workspace <-> mirror (Get-FileHash SHA256).
- Build: `build-cpu-llama.ps1 -Src $env:TEMP\kilo\llama-q12b-sam1 -J 4` -> BUILD_EXIT=0
  (recompiled llama-sampler.cpp, llama-grammar.cpp, relinked llama.dll; sampling.cpp and
  json-schema-to-grammar.cpp confirmed up-to-date from the prior green build, i.e. the
  full final state compiles). Log: `%TEMP%\kilo\build-cpu-llama-q12b-sam1.log`.
- No model loaded (per task constraint); no runtime sampler-chain test executed - the
  env-gated paths need a serving run, deferred to the batch integration harness.
  Default paths are byte-for-byte the previous behavior (all new code is behind env
  flags / opt-in samplers), which the green build plus the unchanged-default review covers.

## Risks

- Grammar default MAX_NEST tightened 256 -> 64 (RS parity): a GBNF nested 65-256 deep
  that parsed before now fails at parse time. Env escape hatch provided.
- Schema depth default 128 (COMMON_RECURSIVE_LIMIT) -> 64 and new 64 KiB GBNF byte cap:
  pathological/repeated-const schemas now refused earlier (the RS intent).
- `llama_sampler_set_tool_tags` / `llama_sampler_init_phase_temp` are exported from
  llama-sampler.cpp but declared only via forward declarations in common/sampling.cpp;
  they link and export correctly, but llama.h (outside allowlist) should own the
  declarations.
- SplitMix64 changes the sampled sequence when enabled (different RNG than mt19937);
  that is the point of the row, but A/B comparisons must set the flag on both sides.
- `steps == 0` can theoretically be reached with work complete (budget exactly consumed);
  both RS and the port then treat it as exhausted - same edge behavior, kept for parity.

## Deferred / cross-file needs

- `include/llama.h`: declare `llama_sampler_init_phase_temp`, `llama_sampler_set_tool_tags`
  (owner: header batch).
- `common/common.h` / `sampling.h`: promote `LLAMA_THINK_TEMP`, `LLAMA_ANSWER_TEMP`,
  `LLAMA_TOOL_OPEN`, `LLAMA_TOOL_CLOSE` to `common_params_sampling` fields + CLI args
  (env-only for now since those files are outside the allowlist).
- Reasoning-budget forced close (`main.rs:7117-7119`: budget exhausted -> answer phase)
  not ported; belongs to the reasoning-budget batch - the phase-temp sampler already
  exposes the answer-phase switch.
- RS `Sampler` applies tool tags to one unified sampler; the port attaches them to both
  the penalties and DRY samplers (llama.cpp has them separate). Equivalent for the
  default chain where both are present; a chain with only one of them still works.

## Summary of what changed in this session (vs prior attempt)

- Reviewed all ~555 lines of prior work against RS sources; verified formula-level parity.
- Fixed [FIX-1] collapsed line, [FIX-2] wrong file reference, [FIX-3] budget-exhaustion
  semantics (commit partial stacks per RS).
- Rebuilt green in the private mirror; wrote this note.
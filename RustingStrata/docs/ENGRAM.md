# Engram / PLE status (vLLM Engram + Engram-Nine)

Status of the Engram/PLE workstream referencing vLLM Engram/PLE (arXiv:2601.16531v2) and Engram-Nine as of
2026-12-17 (Wave 3e adds the direct pinned/UVA PLE row gather kernel and wires `copy_pinned_to_slot`).
Master tracker: [IMPLEMENTATION.md](IMPLEMENTATION.md).

## Completed Wave 3a host integration

- **Tokenizer Engram compression** (`src/tokenizer.rs`): vLLM normalizer pipeline (NFKC, NFD, strip accents,
  lowercase, whitespace collapse, lone-space sentinel), `EngramTokenMap`, compressed-vocab-size validation and a
  shared metadata key reader (`checkpoint_engram_compressed_vocab_size`) covering unprefixed, `{arch}.`,
  `{arch}.ple.`, `{arch}.engram.`, `engram.` and `tokenizer.ggml.*` key forms.
- **Shared exact hash/mask helpers** (`src/deepseek/engram.rs`): collision-preserving XOR/multiply hash, head-row
  offsets, per-checkpoint mask policies, prime/disjoint/table-bounds validation and observation-only diagnostics.
  Qwen4Exp PLE now uses these helpers through `mask_and_hash_rows` with the `qwen4exp(eos_hash)` policy.
- **Qwen4Exp PLE tokenizer compression** (`src/model.rs`): when GGUF metadata declares an Engram compressed vocab
  size, `Model::load` builds `EngramTokenMap` through `Tokenizer::from_gguf` / `build_engram_token_map` and validates
  the declared size; raw token ids are mapped to compressed ids for PLE hashing while raw ids still drive EOS class
  and `prev` history semantics. A stored `engram.token_map` / `{arch}.engram.token_map` / `ple.token_map` remains
  authoritative and skips tokenizer-map construction. Without either metadata key, hashing keeps the historical
  raw-id behavior. Building/validating the map never changes ordinary tokenization.
- **Strict layout validation gate** (`src/model.rs`): shared `validate_head_layout` (prime bucket counts, disjoint
  per-head ranges, table bounds) runs when metadata declares a vLLM Engram layout (`engram.token_map`,
  `ple.token_map`, `ple.layers`, `engram.pad_token_id`), when `general.file_type` marks a real converted GGUF, or
  when `STRATA_ENGRAM_STRICT_LAYOUT=1` is set. Minimal synthetic Qwen4Exp fixtures (only `qwen4exp.ple.head_*` with
  `general.architecture`) keep the historical non-prime `[8, 8]` fixture accepted; tests for compression and stored
  maps use valid prime/disjoint layouts. The gate is documented in code at `engram_strict_layout_declared`.
- **Image/non-ngram policy audit**: the Qwen4Exp policy keeps `image_current`/`image_history` and
  `non_ngram_current`/`non_ngram_history` as ordinary Keep ids, preserving the historical `model.rs` text-only
  behavior (image placeholder ids are not remapped). A unit test asserts that policy explicitly.
- **Bounded exact host PLE row cache** (`src/model.rs`, `model::ple_cache`): LRU cache keyed by
  `(table address, row index)` storing exact post-dequantized/pre-scaled f32 bits (KLSB rows are exact
  BF16-widened reconstructions; F32/quantized rows are exact `Tensor::row_of` outputs). Default budget is a
  conservative 64 MiB, configurable with `--ple-cache-mb MB` / `STRATA_PLE_CACHE_MB` (`0` disables and keeps the
  legacy synchronous path). Stats expose hits/misses/inserts/evictions/bypasses/prefetch counters, resident bytes and
  entry count via `Model::ple_cache_stats`. Cold rows use KLSB `reconstruct_row_f32` (parallel for large batches) or
  the new `DirectRows::read_rows_with_scratch` batch API (`read_many`/`preadv` on Unix, positioned reads on Windows)
  with per-row map fallback on error; no `weights.rs` change is needed for Qwen4 PLE.
- **Deterministic prefetch hooks** (`src/model.rs`): known prompt/verify chunks call `prefetch_ple_rows` before batch
  reads when `--ple-prefetch` / `STRATA_PLE_PREFETCH` is enabled (default on; `false`/`0` disables). Public hint APIs
  `prefetch_ple_rows(rows)`, `prefetch_ple_tokens(prev, candidate_ids)` and `prefetch_ple_sequence(prev, tokens)`
  load missing rows into the bounded cache without mutating `prev`/state or diagnostics hash counts. Prefetch is
  hint-only: tests assert bit-identical PLE embeddings, logits and state with prefetch on/off; when the batch would
  exceed the cache capacity the hint skips rather than thrash.
- **Optional Qwen4 PLE diagnostics** (`src/model.rs`, `src/main.rs`): `STRATA_ENGRAM_DIAG=1`,
  `STRATA_ENGRAM_ROUTE_STRATA=1`, `STRATA_ENGRAM_ALPHA_BUCKETS=N` and CLI `--engram-diagnostics`,
  `--engram-route-strata`, `--engram-alpha-buckets N` enable observation-only shared `EngramDiagnostics` wiring.
  PLE hashing records hash lookups/collision counters per masked suffix; row reads record hot/cold/mixed route masks
  from cache hits vs cold reads; `ple_mix_taps` records per-layer gate/alpha stats and the alpha histogram without
  changing the gate arithmetic; perplexity scores NLL by route stratum and prints the route-stratified summary.
  Diagnostics are off by default with no extra sync or output/logit changes; tests compare on/off bits.
- **Engram-Nine MPHF opt-in guard** (`src/model.rs`, `src/main.rs`): `--engram-mphf PATH` /
  `STRATA_ENGRAM_MPHF_PATH=FILE` validates an artifact with `EngramTwoTier::from_bytes` (header magic/version,
  checksum, internal metadata) and reports the header through `Model::engram_mphf_status` /
  `EngramMphfStatus::summary`. Any read/parse/checksum/metadata failure disables the tier fail-safely and keeps cold
  collision-preserving rows; the default colliding multi-head hash is unchanged. Qwen4Exp PLE lookup stays on the
  cold multi-head hash because an MPHF key maps to one `RowId` whereas Qwen4 PLE needs all `(order, head)` rows;
  the MPHF hot-tier row semantics remain scoped to DeepSeek/Hy4 (`STRATA_ENGRAM_MPHF`).

## Existing DeepSeek/Hy4/Wave 3c core (preserved)

- **Wave 3a**: tokenizer compression tests, shared exact hash/mask/policy helpers, prime/disjoint validation,
  DeepSeek host-only PLE table fix (`Mat::load_host` + `validate_table`), Hy4 host table validation, and
  observation-only diagnostics wiring in DeepSeek/Hy4 forward.
- **Wave 3c**: experimental opt-in MPHF hot tier with fingerprint membership and cold fallback
  (`src/deepseek/engram_mphf.rs`); `STRATA_ENGRAM_MPHF=1` remains off by default. Study findings recorded in the
  module header: no consistent validation-loss improvement and roughly 11-12% throughput cost, so the default
  colliding multi-head hash is retained.

## Status table

| Item | Status | Location / note |
|---|---|---|
| Tokenizer Engram compression pipeline + `EngramTokenMap` + compressed vocab validation | Implemented (Wave 3a) | `src/tokenizer.rs`; shared key reader `checkpoint_engram_compressed_vocab_size` |
| Shared exact hash/mask/policy helpers, prime/disjoint validation, head/table bounds | Implemented (Wave 3a) | `src/deepseek/engram.rs`; wired into DeepSeek/Hy4 and now Qwen4Exp PLE |
| Qwen4Exp PLE shared-helper + tokenizer compression + strict gate | Implemented | `src/model.rs` (`PleTokenIds`, `ple_rows_inner`, `engram_strict_layout_declared`, load validation) |
| DeepSeek host-only PLE table fix + table bounds validation | Implemented (Wave 3a) | `src/deepseek/forward.rs` `Mat::load_host`/`validate_table`; Hy4 `host_mat` |
| Host PLE exact row cache + stats/bytes | Implemented | `model::ple_cache::RowCache`, `Model::ple_read_inner`, `Model::ple_cache_stats`; default 64 MiB, `--ple-cache-mb` / `STRATA_PLE_CACHE_MB` |
| DirectRows batch `preadv`/`read_many` cold PLE reads | Implemented (host side) | `Model::ple_load_rows_direct_batch` uses `DirectRows::read_rows_with_scratch`; map fallback preserved |
| Deterministic PLE prefetch hooks (chunks + candidate token ids) | Implemented (host side) | `Model::prefetch_ple_rows/tokens/sequence`, auto chunk hint in `ple_batch`; `--ple-prefetch` / `STRATA_PLE_PREFETCH=0` |
| Route-stratified diagnostics (observation-only, off by default) | Implemented | Shared `EngramDiagnostics` wired to Qwen4 PLE hashing, cache routes, alpha/gates and perplexity summary; DeepSeek/Hy4 wiring preserved |
| Optional feature-gated MPHF hot tier + fingerprint membership + cold fallback | Implemented, experimental/off by default | DeepSeek/Hy4 `src/deepseek/engram_mphf.rs`; Qwen4 PLE `--engram-mphf` guard validates/fails safe but does not replace multi-head rows |
| Deterministic host index precompute | Queued | PLE rows are still computed per token/step (hash-only; GPU-side index precompute not wired) |
| `preadv` / disk offload for host tables | Partially implemented | DirectRows `read_rows`/`preadv` used for PLE cold reads; general chunked disk-offload index/prewarm remains queued |
| Pinned / UVA hot tiles | Implemented (CUDA) | `model::ple_pin` bounded mapped pinned slab (`Backend::ple_offload`/`PleOffload`, `--ple-pin-mb`/`STRATA_PLE_PIN_MB` default 0), exact f32 bits, LRU eviction with device-read fence; host fallback unchanged |
| Direct pinned/UVA PLE row gather kernel | Implemented (CUDA) | `PleOffload::gather_pinned_to_slot` (`src/backend.rs`), CUDA `ple_gather_rows` (`src/cuda/kernels.cu:5172`), `Model::ple_batch_gather` (`src/model.rs:2976`), `GpuModel::upload_decode_ple_gather` (`src/gpu_model.rs:3206`); exact row-bit gather by byte offsets on the side stream, fixed per-slot offset scratch, `copy_pinned_to_slot` wired for pinned decode staging |
| Side-stream prefetch | Queued | Prefetch hooks are deterministic synchronous cache warming; GPU side-stream overlap remains queued |
| Graph-safe fixed/double buffers | Implemented (CUDA) | Two fixed decode/verify PLE input slots keyed by graph parity plus two fixed prefill chunk slots allocated at load; side-stream copies with per-slot events, no allocations/syncs inside graph capture (`src/gpu_model.rs`, `prefill.rs`, `src/cuda/mod.rs`) |
| Prewarm of hot table rows | Implemented (hint-only) | `--ple-prewarm PATH`/`STRATA_PLE_PREWARM=FILE` parses `row_id [count]` lines, validates/truncates to cache capacity and prefetches into host/pinned caches; `STRATA_PRELOAD_PLE` still warms a separate PLE shard page cache |
| Speculative multi-path PLE prefetch | Implemented (hint-only) | `Model::prefetch_ple_tokens/sequence` and GPU `prefetch_ple_candidates/sequence_candidates/tree` wired into prompt chunks, linear MTP/DFlash/external/N-gram/hybrid paths and TreeGraft; never mutates PLE state/outputs |
| KLSB row decode cache for PLE/Engram tables | Implemented for PLE host reads | `ple_cache`/pinned slab store exact reconstructed rows; DeepSeek/Hy4 host tables use their existing paths |
| GPU offload prefetch for PLE/Engram | Implemented (pinned tier + side-stream staging/gather) | Pinned/UVA hot-row cache (budget default 0), decode/verify/prefill fixed side-stream slots, and direct `gather_pinned_to_slot` kernel path; prefill chunks still use host value staging on the side stream |
| DP/TP sharding, whole-table pinning, training-time experiments | N/A | Single-GPU inference-only scope |

## Implementation notes and exactness invariants

### Qwen4Exp PLE hashing/masking (`src/model.rs`, `src/deepseek/engram.rs`)

- `Model::ple_rows` delegates to `ple_rows_inner`: current and history raw token ids are classified (`Eos` when equal
  to the raw EOS id) and mapped to hash values by `PleTokenIds` (`Raw`, `Tokenizer(EngramTokenMap)`, or
  `Stored(Vec<i64>)`). `mask_and_hash_rows` with `EngramMaskPolicy::qwen4exp(eos_hash)` produces the masked suffix
  and all `(ngram order, head)` rows in the historical order. `prev` advances identically (`[token, old_prev0]`).
- The Qwen4Exp policy fills sequence-start and EOS history with the EOS hash value (compressed EOS when compression is
  active) and blocks older history; current EOS is hashed as EOS; current unmapped uses the policy pad; image and
  non-ngram classes remain Keep. Raw fixtures are bit-identical to `deepseek::engram::qwen4exp_rows`; tests cover
  raw, tokenizer-compressed, and stored-map cases.
- Compression metadata keys are read by `tokenizer::checkpoint_engram_compressed_vocab_size` (unprefixed, `{arch}.`,
  `{arch}.ple.`, `{arch}.engram.`, `engram.`, `ple.`, and `tokenizer.ggml.*` compressed-vocab forms). A size mismatch
  is a hard error because every hash multiplier derives from that size; tables are never silently rehashed.
- Stored token map keys checked: `{arch}.engram.token_map`, `{arch}.ple.engram.token_map`, `{arch}.ple.token_map`,
  `engram.token_map`, `tokenizer.ggml.engram.token_map`. Negative stored values are unmapped and hash as the policy
  pad/EOS. When a stored map is present it wins over tokenizer compression metadata.

### Host PLE row cache and prefetch (`src/model.rs`)

- Cache entries key `(table data address, row id)` and hold exact `Vec<f32>` payloads; LRU ordering uses a stamp map,
  and eviction trims by payload bytes. Disabling the cache (`budget == 0`) takes the legacy path.
- Cold reads: KLSB uses `KlsbSlice::reconstruct_row_f32` (scale applied in the same order; parallel for large batches),
  non-KLSB uses `DirectRows::read_rows_with_scratch` for the whole unique miss batch, dequantizing with
  `Tensor::row_of`; if the batch call fails, per-row `DirectRows::read` / mapped `Tensor::row` fallback runs with the
  original log message. Duplicate rows within a batch are read once and copied to each position.
- `Model::ple_cache_stats` reports `budget_bytes`, `resident_bytes`, `entries`, `hits`, `misses`, `evictions`,
  `inserts`, `bypassed`, and prefetch counters (`prefetch_calls`, `prefetch_rows`, `prefetch_hits`,
  `prefetch_inserted`, `prefetch_evictions`).
- Prefetch never advances `prev`, never records diagnostics hash lookups and never changes arithmetic; tests check
  exact bit parity of `ple_embed`, `step`/`prefill` logits and PLE history with prefetch/cache on/off.
- `--ple` sharding and `STRATA_PRELOAD_PLE` behavior in `gguf.rs` are unchanged: `--ple` still supplies the table
  shard and `STRATA_PRELOAD_PLE` still only warms that shard file into evictable page cache.

### Diagnostics and MPHF guard (`src/model.rs`, `src/main.rs`)

- Env/CLI gates: `STRATA_ENGRAM_DIAG=1` or `--engram-diagnostics`; `STRATA_ENGRAM_ROUTE_STRATA=1` or
  `--engram-route-strata`; `STRATA_ENGRAM_ALPHA_BUCKETS=1..64` or `--engram-alpha-buckets N` (default 5).
- Diagnostics record route masks from PLE cache reads (all-hit = HOT, all-miss = COLD, mixed = MIXED), hash
  lookup/collision rows using `suffix_key_digest`, per-PLE-layer gate/alpha stats from `ple_mix_taps`, and in the
  perplexity path NLL by the most recent lookup route. `Model::engram_ple_diagnostics_report` formats the summary;
  `perplexity` prints it only when diagnostics are enabled. Enabling/disabling diagnostics does not alter logits,
  tokens, PLE history or cache contents.
- `--engram-mphf PATH` / `STRATA_ENGRAM_MPHF_PATH` (`Model::configure_engram_mphf`) validates with
  `EngramTwoTier::from_bytes`, records header summary, and falls back fail-safely on any error. Valid artifacts are
  reported but marked `applied: false` because Qwen4Exp PLE multi-head rows are incompatible with one-key-to-one-row
  MPHF lookup; the default collision-preserving hash is never changed. `STRATA_ENGRAM_MPHF=1` remains the
  DeepSeek/Hy4 opt-in.
- Perplexity/eval summary hook: `main.rs` calls `Model::record_engram_ple_nll` per scored token and prints
  `Model::engram_ple_diagnostics_report()` after the PPL line when diagnostics are on. CPU and GPU main-engine paths
  both hold the `Model`, so the hook covers both without touching GPU code.

## Tests and commands

Commands:

```
cargo test --lib model::tests -- --test-threads=1
cargo test --lib tokenizer
cargo test --lib deepseek
cargo test --lib hy4
cargo test --test engram_deepseek
cargo check --lib --bin rustingstrata
```

Final merged-tree verification observed: `cargo test --lib klsb` **55 pass / 3 ignored**, `cpu_moe` **19 pass / 2
ignored**, `expert_cache` **15**, `spec_tree` **25**, `solospec` **9**, `--test backend` **20 pass / 1 ignored**
(CUDA + Vulkan incl. `spirv_is_fresh`), `tree_runtime` **6**, `solospec_runtime` **11**, `tests/solospec` **21**,
bin `tree` **9**, bin `spec` **28 pass / 1 ignored**, `weights` **17**, and `cargo check --lib --bin rustingstrata`
clean. Earlier host-integration pass recorded `model::tests` 49 passed / 2 ignored (other filtered tokenizer/deepseek/
hy4/engram_deepseek/CLI parse tests also passed); a full model test run may be added separately, and the
pre-existing full bin suite has an unrelated environment-specific
`answers_become_the_arguments_of_the_command` failure because `C:\no\such` exists on this machine. Qwen4 PLE tests
in `src/model.rs`:

- `qwen4exp_ple_rows_match_shared_helper_and_strict_gate`: raw fixture parity with `qwen4exp_rows`, strict composite
  rejection with a real-checkpoint marker, and image/non-ngram Keep policy.
- `qwen4exp_tokenizer_compression_and_stored_map_match_shared_helper`: compressed tokenizer size validation and rows
  equal to shared masked-hash oracle; stored token map authoritative even with conflicting declared size.
- `qwen4exp_ple_row_cache_hits_misses_eviction_and_exact_parity`: hit/miss/insert/eviction/resident bytes stats,
  budget shrink eviction, exact bits vs uncached for `ple_read`/`ple_embed`/step logits and PLE state.
- `qwen4exp_ple_prefetch_is_a_hint_only`: prefetch stats/hit behavior, non-mutation, bit-identical embeddings/logits/
  state for manual candidate/row hints and automatic prompt-chunk prefetch.
- `qwen4exp_engram_diagnostics_are_observation_only`: diagnostics off/on bit parity, route/hash/alpha/histogram/NLL
  counters and report contents, configured alpha bucket count.
- `qwen4exp_engram_mphf_guard_fails_safe_without_changing_rows`: invalid/valid/corrupt artifact guard, fail-safe
  status fields and unchanged logits.
- `src/main.rs`: `qwen4_ple_and_engram_flags_parse` covers `--ple-cache-mb`, `--ple-prefetch`, `--engram-diagnostics`,
  `--engram-route-strata`, `--engram-alpha-buckets` range validation and `--engram-mphf`.
- Existing Wave 3a/3c tests remain: tokenizer compression/normalization, `deepseek::engram` fixture/mask/validation/
  diagnostics, `engram_mphf` artifact tests, `tests/engram_deepseek.rs`.

## Benchmark notes and environment knobs

- `STRATA_PLE_CACHE_MB` (default 64): host exact PLE row cache budget; `--ple-cache-mb` wins; `0` disables. Cold
  misses on a mapped table are served by the same page cache; warm rows remove repeated quantize/dequantize/KLSB
  reconstruction and page-fault work per token. Expected decode speedup is largest on storage-bound PLE tables and
  multi-PLE/multi-token verify chunks where the 16 rows/token repeat across tokens. Final real-model KLSB
  measurements are recorded in [KLSB.md](KLSB.md) / [BENCHMARKS.md](BENCHMARKS.md) (GPU exact KLSB 3.38 tok/s,
  default auto ngram 2.90, lossy 34.05, CPU exact n16 1.07, long prompt 1.75 prompt tok/s, TreeGraft ngram gen
  3.57), but a real-model PLE-offload/pinned or PLE-capacity benchmark was not measured.
- `STRATA_PLE_PREFETCH` (default on): deterministic hint-only prefetch for known chunks/candidate tokens; disable with
  `--ple-prefetch false` or `STRATA_PLE_PREFETCH=0`. Host prefetch is synchronous cache warming; side-stream/GPU overlap
  remains queued.
- `STRATA_ENGRAM_DIAG`, `STRATA_ENGRAM_ROUTE_STRATA`, `STRATA_ENGRAM_ALPHA_BUCKETS`, `--engram-diagnostics`,
  `--engram-route-strata`, `--engram-alpha-buckets`: off by default, observation-only; must not be left on for
  throughput measurements.
- `STRATA_ENGRAM_STRICT_LAYOUT=1`: forces strict head-layout validation for minimal synthetic fixtures.
- `STRATA_ENGRAM_MPHF_PATH`, `--engram-mphf`: validate/check a hot-tier artifact fail-safely; not applied to Qwen4
  PLE multi-head rows. `STRATA_ENGRAM_MPHF=1`: experimental DeepSeek/Hy4 opt-in, off by default (~11-12% expected
  throughput cost per the cited study; default colliding multi-head hash retained).
- `STRATA_PRELOAD_PLE` and `--ple`: unchanged separate-shard page-cache preload and sharding behavior.
- Existing host-table protection: DeepSeek uses `Mat::load_host` + `validate_table` and `random_access`; Hy4 uses
  `host_mat`; Qwen4 PLE applies `random_access` to the table and now caches rows on the host.

## Completed Wave 3a-gpu GPU/offload path

- **Pinned/UVA hot-row PLE cache** (`src/model.rs` `model::ple_pin`, `src/backend.rs` `PinnedHost`/`PleOffload`,
  `src/cuda/mod.rs`): `Backend::ple_offload` returns CUDA's page-locked mapped host slab hook (`alloc_pinned` backed by
  `cuMemHostAlloc` DEVICEMAP|PORTABLE and `cuMemHostGetDevicePointer`); HIP/Vulkan return `None` and fall back to the
  ordinary host row cache/pageable reads. The slab is bounded by `--ple-pin-mb MB` / `STRATA_PLE_PIN_MB` (default 0:
  off; `--ple-pin-mb 0` keeps it off; budget is rows * exact row bytes, never the whole 20-36 GB table). It stores
  exact f32 row bits copied from the same KLSB/DirectRows/F32 loaders as `ple_cache`, is fed by
  `prefetch_ple_rows`/`prefetch_ple_tokens`/`prefetch_ple_sequence`, serves hits in front of the host cache, migrates
  existing resident host rows on configuration, evicts LRU tiles (fencing device reads before rewriting a tile), and
  is released/unregistered on resize/drop. `Model::ple_pin_stats`, `ple_pin_available`, `ple_pin_summary` expose stats;
  `STRATA_PLE_STATS=1` prints the summary after GPU PLE setup. Any allocation/pinning failure or budget exhaustion
  degrades cleanly to the ordinary host cache/pageable path with identical bits.
- **GPU side-stream staging + fixed/double buffers** (`src/gpu_model.rs`, `src/gpu_model/prefill.rs`,
  `src/cuda/mod.rs`): decode/verify uses two fixed device PLE input slots (`"emb"` alias + alternate) keyed by a parity
  bit in the graph keys, and prefill chunks use two fixed device slots allocated at load. CUDA's `PleOffload` queues
  host-to-device copies on a dedicated side stream with per-slot events: side copies wait for the previous main-stream
  read of a slot, and the main queue waits before consuming the new slot. Prefill starts the copy before the layer loop
  and waits only immediately before the first PLE block, so the copy overlaps preceding layers; decode waits before
  graph capture/replay. No allocations, syncs, or host-pointer churn occur inside graph capture. `STRATA_PLE_GPU_OFFLOAD=0`
  restores the legacy synchronous upload path; HIP/Vulkan and CPU paths keep their existing upload semantics.
- **Speculative/TreeGraft candidate prefetch + chunk index precompute** (`src/gpu_model.rs`, `src/main.rs`,
  `src/model.rs`): `Model::precompute_ple_rows` computes deterministic row indices for a token list without mutating
  `prev`/diagnostics; prompt chunks hash token ids before forward and warm the row cache. Linear MTP/DFlash/external/
  N-gram/hybrid draft paths and TreeGraft verification call the hint APIs for candidate token lists and paths
  (`GpuModel::prefetch_ple_candidates`/`prefetch_ple_sequence_candidates`/`prefetch_ple_tree`, `Model::prefetch_ple_tokens`/
  `prefetch_ple_sequence`); hints never alter PLE state, ring order, diagnostics hash counts or outputs.
- **Profile-driven hot-row prewarm** (`src/model.rs`, `src/main.rs`): `--ple-prewarm PATH` / `STRATA_PLE_PREWARM=FILE`
  reads a documented plain-text profile (each non-comment line `row_id [count]`, whitespace or comma separated; blank
  lines and `#` comments ignored), orders rows by descending count then id, validates row ids against the PLE table,
  truncates to host/pin cache capacity and prefetches into the bounded caches at startup. It is a hint only; invalid
  profile files on explicit CLI/env paths warn and leave outputs unchanged. `STRATA_PRELOAD_PLE` still warms the shard
  page cache separately.
- **KLSB exact decoded PLE row cache**: KLSB v2/v4 PLE sidecar rows are decoded once into exact BF16-widened f32 bits
  through `reconstruct_row_f32` and stored by the exact host `ple_cache` and/or pinned tiles; repeated hot-row reads
  serve cached exact bits without re-decoding records. A v2/v4 fixture test checks cached/pinned rows and token-level
  PLE embeddings are bit-identical to direct KLSB reconstruction.
- **Direct pinned/UVA row gather kernel** (`src/backend.rs`, `src/model.rs`, `src/cuda/kernels.cu`,
  `src/gpu_model.rs`): `PleOffload::gather_pinned_to_slot(src_dev_addr, offsets, row_bytes, dst, dst_off, slot)`
  copies exact 32-bit row bits from the mapped pinned slab into the fixed device PLE slot on the side stream using
  `ple_gather_rows` (one gather for all requested rows, fixed per-slot device/pinned offset staging, graph-safe
  event ordering). `Model::ple_batch_gather` returns the byte-offset plan only when all rows are resident (warming
  missing rows through the existing exact loader when capacity allows), and `GpuModel::upload_decode_ple_gather`
  queues it before the forward graph; if the backend cannot gather or capture is active it falls back to the exact
  host path. `PleOffload::copy_pinned_to_slot` is wired through a pinned decode staging buffer for host-computed
  values, avoiding pageable htod on the side stream. Existing parity/graph-replay test now enables the pinned slab
  (64 MiB) and asserts exact bits vs legacy uploads plus direct gather bytes and a warm plan.
- **Scope / remaining limitations**: the gather plan currently covers decode/verify fixed slots (up to 8192 rows per
  call; larger prefill chunks still use host value staging on the side stream), and pinned budget defaults to 0 to
  preserve prior memory behavior. Real Qwen4-35B PLE-offload/pinned benchmark numbers were not measured (final
  real-model KLSB/GPU and TreeGraft measurements in [KLSB.md](KLSB.md) do not isolate PLE-offload). HIP/Vulkan have
  no-op offload hooks (legacy path). `STRATA_PLE_PIN_MB`/`--ple-pin-mb` bounds only host slabs; VRAM overhead is two
  fixed decode slots and two chunk-sized prefill slots for PLE models on CUDA.

## Remaining follow-ups

1. Bounded in-flight staging ring for large prefill chunks if profiling shows the side-stream pageable copy staging
   cost dominates over preceding-layer overlap; optionally extend direct gather to prefill chunks.
2. Real-model measurements of pinned hit rate, direct-gather benefit, PLE-offload and candidate-prefetch beneficial
   scope on Qwen4-35B-A3B (not measured; final real-model KLSB/GPU TreeGraft measurements do not isolate PLE).

# A7 parity audit - attention / KV / decoding partition

- Program: RustingStrata -> llama.cpp optimization parity.
- Workspace: `C:\Users\mmeadow\Documents\Kaleidoscope quant`, baseline `6545e81`.
- Auditor: A7 (deep dive). Sibling A2b surveys the engine broadly; this report is independent of it.
- Reference (read-only): `RustingStrata/`. Target: `llama.cpp/`.
- Date: 2026-12-23.
- Scope (exhaustive): `host_attn.rs`, `kv_turbo.rs`, `spec_tree.rs`, `solospec.rs`, `ngram.rs`, `sampling.rs`, `grammar.rs`, `ops.rs`, `model.rs`, `model/delta_avx2.rs` (attention/KV/decoding features only for `model.rs`).
- All Rust entries are relative to `RustingStrata/src/`; all llama.cpp entries are relative to `llama.cpp/` unless written out.

Status vocabulary (llama.cpp equivalent column):

- `EXISTS(file:line)` - a direct counterpart exists (implementation may differ).
- `PARTIAL(file:line)` - related mechanism exists, but the specific optimization/feature is absent.
- `MISSING` - nothing comparable in llama.cpp.

Recommendation vocabulary: `PORT`, `EQUIVALENT-EXISTS`, `SKIP(reason)`.

Impact tags: TTFT (prefill/latency), DEC (decode throughput), MEM (memory), DET (correctness/determinism), ACC (draft acceptance).

---

## 1. host_attn.rs - CPU decode attention over host-RAM KV

Design: with `STRATA_KV_HOST`, KV for chosen layers lives in host RAM. The GPU copies Q and metadata into mapped pinned memory, a CUDA host callback runs `host_attn::run` on the CPU (CPU reads RAM much faster than the GPU can over PCIe), and the per-chunk split results are merged back on the GPU. Entry points: `host_attn.rs:1-10`, `host_attn.rs:322-334`, `host_attn.rs:424-426`, `host_attn.rs:439-461`; CUDA launch `cuda/mod.rs:2277-2311`; graph integration `gpu_model.rs:2078`, `gpu_model/prefill.rs:1420`.

| ID | Feature | Mechanism | Entry | Impact | llama.cpp equivalent | Rec |
|----|---------|-----------|-------|--------|----------------------|-----|
| H1 | Host-RAM KV with CPU attention | KV tensors in pinned host RAM; attention executed on CPU via host callback, results merged into the GPU graph | `host_attn.rs:1-10,322-334,424-426`; `cuda/mod.rs:2277-2311`; `gpu_model.rs:2078` | MEM, DEC | `EXISTS` - `-nkvo/--no-kv-offload` (`common/arg.cpp:2411-2412`) moves KV to host RAM and the FA op then runs on ggml-cpu (`ggml/src/ggml-cpu/ops.cpp:9623`) | EQUIVALENT-EXISTS |
| H2 | Per-layer host KV selection | `STRATA_KV_HOST=N` puts layers N+ from host, `all` every layer | `host_attn.rs:428-435` | MEM | `MISSING` - `-nkvo` is all-or-nothing per context | PORT (low; granularity) |
| H3 | KV row formats f16 / Q8 / Q4 | mode 0: 2*hd B f16; mode 1: hd i8 + hd/16 B scales; mode 2: hd/2 nibbles + hd/16 B scales | `host_attn.rs:14-16,22-41` | MEM, DEC | `EXISTS` - KV cache types `-ctk/-ctv` (`common/arg.cpp:2433-2458`); FA accepts quantized K/V (`ggml/src/ggml-cpu/ops.cpp:9095`) | EQUIVALENT-EXISTS |
| H4 | Q4 intra-block permutation | even values (low nibbles) stored before odd, so unpacking is contiguous; queries/outputs use the same permutation | `host_attn.rs:18-20,44-46,379-385,413-417` | DEC | `PARTIAL` - ggml q4_0 has its own fixed layout (`ggml/src/ggml-cpu/quants.c`) | SKIP (layout detail, no behavioral value) |
| H5 | 16-accumulator f32 dot | 64 independent lane accumulators to hide FMA latency | `host_attn.rs:49-54` | DEC | `EXISTS` - ggml vec_dot uses unrolled accumulators (`ggml/src/ggml-cpu/quants.c`) | EQUIVALENT-EXISTS |
| H6 | Branch-free polynomial exp | degree-6 Horner exp for x<=0, exponent built by bit surgery, ~1e-7 rel error, vectorizes | `host_attn.rs:56-65` | DEC | `PARTIAL` - llama.cpp uses `expf` (and vectorized exp helpers) in softmax kernels | SKIP (accuracy contract differs; not a portable win) |
| H7 | AVX2+FMA+F16C Q8 fast path | opt-in `STRATA_HA_Q8_FAST=1`; hd=256; 8-lane FMA, tiled V accumulation, -88 cutoff; may differ in last bits | `host_attn.rs:67-83,486-505,565-...` | DEC | `EXISTS` - q8_0 AVX2 dot (`ggml/src/ggml-cpu/arch/x86/quants.c:1437`) | EQUIVALENT-EXISTS |
| H8 | AVX-512 Q4 kernel with VNNI | int8 K-dot via `vpdpbusd` (64 products/instr), queries quantized per 32-block like q8_0 activations, -8 offset folded with query sums | `host_attn.rs:128-266` | DEC | `EXISTS` - AVX512/VNNI quantized dots and repacking (`ggml/src/ggml-cpu/arch/x86/repack.cpp:124-166`) | EQUIVALENT-EXISTS |
| H9 | GQA-group / token-count monomorphization | compile-time G in {1,2,4,6,8} and T in {1..4} dispatch | `host_attn.rs:92-97,104-108` | DEC | `EXISTS` - CPU FA handles arbitrary GQA and batches (`ggml/src/ggml-cpu/ops.cpp:9011`) | EQUIVALENT-EXISTS |
| H10 | K/V register tiling | 8-position K tiles (8 YMM accumulators), 16-position V tiles with register-resident output accumulators, skip exact-zero weights | `host_attn.rs:539-558,560-564` | DEC | `EXISTS` - tiled CPU FA (`ggml/src/ggml-cpu/ops.cpp:9244-9550`) | EQUIVALENT-EXISTS |
| H11 | Multi-token KV row sharing | each cache row read once and reused for all `nt` verify tokens | `host_attn.rs:85-89` | DEC | `MISSING` - FA runs per token/ubatch | PORT (medium) |
| H12 | Zero-weight V read skipping | softmax weights below -88 cutoff become exact 0 and their V rows are not read | `host_attn.rs:507-532` | DEC | `MISSING` - no zero-weight elision in CPU FA | PORT (medium) |
| H13 | Chunk parallelism over positions | 1024-position chunks over a dedicated rayon pool using all logical cores (SMT), `STRATA_HA_THREADS` | `host_attn.rs:12,336-345,386-398` | DEC | `EXISTS` - ggml thread pool over FA rows | EQUIVALENT-EXISTS |
| H14 | Head tiling heuristic | `q8_head_width` balances workers by head count without splitting a KV group | `host_attn.rs:347-373` | DEC | `MISSING` | PORT (low; tuning) |
| H15 | Split-merge across chunks | per-chunk (max,sum,acc) merged with one trailing normalize | `host_attn.rs:399-421` | DET, DEC | `EXISTS` - FA partial reduction (`ggml/src/ggml-cpu/ops.cpp:9553`) | EQUIVALENT-EXISTS |
| H16 | Profiling counters | `STRATA_HA_PROF` ms/call and tokens/call | `host_attn.rs:320-334` | - | `PARTIAL` - ggml perf hooks | SKIP (diagnostic) |
| H17 | Mailbox spin/nap worker | CPU thread spins on a mapped mailbox, naps after 2 ms idle | `host_attn.rs:437-461` | DEC | `MISSING` - artifact of the host-callback design | SKIP (design-specific) |

Section totals: 17 items - PORT 4, EQUIVALENT-EXISTS 9, SKIP 4; equivalents MISSING 5 (H2,H11,H12,H14,H17).

---

## 2. kv_turbo.rs - TurboQuant KV core

Design: WHT-128 rotation, Lloyd-Max scalar quantizers and the QJL 1-bit residual (arXiv 2504.19874; constants from `llama-cpp-turboquant`, seeds 42/1042). Store K/V rotated; rotate Q on the fly; attention runs in the rotated domain and only the output is inverse-rotated (`kv_turbo.rs:1-7`).

| ID | Feature | Mechanism | Entry | Impact | llama.cpp equivalent | Rec |
|----|---------|-----------|-------|--------|----------------------|-----|
| Q1 | WHT-128 rotation | normalized Walsh-Hadamard with signed diagonals `D(s2)*H*D(s1)` (seed 42), self-inverse | `kv_turbo.rs:8-28,49,52-81` | DET, DEC | `EXISTS` - Hadamard KV rotation `llama-kv-cache.cpp:21-27,350-367` and Q/K/V rotation around attention `llama-graph.cpp:3527-3534,3809-3818` | EQUIVALENT-EXISTS |
| Q2 | Lloyd-Max scalar quantizer | optimal centroids/midpoints for N(0,1/128) at 2/3/4 bits | `kv_turbo.rs:30-45,83-96` | MEM, DET | `MISSING` - ggml KV types use uniform block quantization with scales (`llama-kv-cache.cpp:305-344`) | PORT (high) |
| Q3 | Turbo4 packing | 128 coords -> 64 B 4-bit centroid indices + reconstruction-corrected norm | `kv_turbo.rs:98-120` | MEM | `MISSING` | PORT (high) |
| Q4 | Turbo3 packing | 32 B 2-bit magnitudes + 16 B sign bits + norm = 50 B per 128 values | `kv_turbo.rs:122-149` | MEM | `MISSING` | PORT (high) |
| Q5 | QJL 1-bit residual | Gaussian projection signs, unbiased inner-product reconstruction with sqrt(pi/2) correction; deterministic internal RNG | `kv_turbo.rs:47,149-196` | MEM, DET | `MISSING` | PORT (high) |
| Q6 | Rotated-domain attention | attention entirely in the rotated domain; only the output is inverse-rotated | `kv_turbo.rs:1-7` | DEC | `EXISTS` - same structure `llama-graph.cpp:3527-3577` | EQUIVALENT-EXISTS |

Section totals: 6 items - PORT 4, EQUIVALENT-EXISTS 2; equivalents MISSING 4 (Q2-Q5).

---

## 3. ngram.rs - n-gram / suffix drafting

Design: port of llama.cpp `ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, `ngram-mod`, `ngram-cache`, plus a multi-order suffix matcher and a candidate-set API for tree drafting. CPU-only drafting, verified in one batched GPU forward (`ngram.rs:1-5`).

| ID | Feature | Mechanism | Entry | Impact | llama.cpp equivalent | Rec |
|----|---------|-----------|-------|--------|----------------------|-----|
| N1 | ngram-simple drafter | repeated-suffix match with size_n/size_m, draft up to m tokens | `ngram.rs:141-248` (uses `ngram_simple_draft_eos`), `ngram.rs:380-432` | DEC | `EXISTS` - `common_ngram_simple_draft` (`common/ngram-map.cpp:49`), used by `common/speculative.cpp:2458-2500` | EQUIVALENT-EXISTS |
| N2 | ngram-map-k / k4v | hashed key map with up to 4 value slots, min_hits, incremental refresh/cleanup | `ngram.rs:528-771` | DEC | `EXISTS` - `common/ngram-map.cpp` (`common/ngram-map.h:72`) | EQUIVALENT-EXISTS |
| N3 | ngram-mod | 4M-entry hash table, lazy insertion every 32 tokens, reset after low-accept streak | `ngram.rs:977-1077` | DEC | `EXISTS` - `common/ngram-mod.cpp`, impl `common/speculative.cpp:2557-2730` | EQUIVALENT-EXISTS |
| N4 | ngram-cache 3-level | context / dynamic / static caches, LAX then STRICT thresholds, static validation | `ngram.rs:1116-1446` | DEC | `EXISTS` - `common/ngram-cache.cpp:55-137` | EQUIVALENT-EXISTS |
| N5 | Cache binary save/load | llama.cpp `common_ngram_cache_save` format (token LE, count pairs) | `ngram.rs:1497-1575` | DET | `EXISTS` - `common/ngram-cache.h:91-96` | EQUIVALENT-EXISTS |
| N6 | Multi-order suffix drafter | rolling suffix n=16..4 plus unanimous-repeat n=3, returns matched order | `ngram.rs:434-...` (used at `ngram.rs:1889-1920`) | DEC | `PARTIAL` - suffix drafting exists only as an example (`examples/lookup/lookup.cpp`) | EQUIVALENT-EXISTS |
| N7 | EOS-aware simple draft | stop/fallback when a match crosses an EOS token | `ngram.rs:141-248,380-432` | ACC | `MISSING` - `common_ngram_simple_draft` takes no EOS set | PORT (low) |
| N8 | Recency-decayed candidate weights | alternative continuations weighted 0.5^rank so the newest match stays top | `ngram.rs:213-247,63-136` | ACC | `MISSING` - llama.cpp returns only the first match | PORT (medium; tree needs distributions) |
| N9 | p_min confidence truncation | stop drafting when top-token confidence < p_min (cache and static lanes) | `ngram.rs:1448-1495`; tests `ngram.rs:2959-2972` | DEC, ACC | `MISSING` - "the n-gram drafters ignore p_min" (`common/speculative.cpp:3466`) | PORT (medium) |
| N10 | Vocabulary filtering | drop cache keys/candidates with token >= n_vocab | `ngram.rs:1577-1595` | DET | `MISSING` | PORT (low) |
| N11 | Corpus preseed | tokenize text files (extension allowlist, <=8 MiB) and fold n-grams in windows of 8192 with 256 overlap | `ngram.rs:1604-1691` | TTFT (offline), ACC | `MISSING` - llama.cpp only loads a prebuilt binary cache | PORT (medium) |
| N12 | Prune / cap entries | drop low-count entries, keep highest total counts with deterministic tie-break | `ngram.rs:1693-1718` | MEM | `MISSING` | PORT (low) |
| N13 | AIMD draft cap | grow cap on acceptance, halve on zero-accept | `ngram.rs:1738-1739,1999-2002` (tests `ngram.rs:3006-...`) | ACC | `MISSING` - fixed `n_draft` | PORT (medium) |
| N14 | Short cooldown | temporary draft suppression after a bad verify | `ngram.rs:1737,1858,1890` | ACC | `MISSING` | PORT (low) |
| N15 | Immutable candidate API + tree adapter | candidate sets without mutating history; newly-generated-only filtering; top_m; metadata (order, matched_n, confidence) | `ngram.rs:2141-2499,2584-2646` | ACC | `MISSING` - llama.cpp drafters mutate state and return a token list only | PORT (high; required by tree drafting) |
| N16 | Dynamic cache persistence | merge context into dynamic cache and save at teardown | `ngram.rs:1497-1504` | DET | `EXISTS` - `common_ngram_cache_merge`/`save` (`common/ngram-cache.h:91-101`) | EQUIVALENT-EXISTS |

Section totals: 16 items - PORT 9, EQUIVALENT-EXISTS 7; equivalents MISSING 9 (N7-N15).

---

## 4. spec_tree.rs - TreeGraft shared multi-drafter tree speculation

Design: backend-independent core of TreeGraft-style shared multi-drafter tree speculative decoding (arXiv:2608.26112): tree construction from several draft sources, budgeted verification-plan selection, lossless tree verification (greedy or sampled), and an online scheduler for a middle drafter (`spec_tree.rs:1-11`).

| ID | Feature | Mechanism | Entry | Impact | llama.cpp equivalent | Rec |
|----|---------|-----------|-------|--------|----------------------|-----|
| S1 | DraftTree | nodes with token/parent/depth/edge_prob/path_logprob/path_score/source metadata, visited_by/expanded_by, structural validation | `spec_tree.rs:74-112,173-460` | DET, ACC | `MISSING` - llama.cpp speculative decoding is linear (`common/speculative.cpp`), no draft tree | PORT (P0) |
| S2 | GraftConfig | Top-W, Top-M, max_nodes, verify_budget, max_depth; defaults 8/4/64/64/16 | `spec_tree.rs:462-487` | ACC | `MISSING` | PORT (P0) |
| S3 | expand_standard | expand the Top-W highest path-score positions, attach Top-M children each | `spec_tree.rs:633-646` | ACC | `MISSING` | PORT (P0) |
| S4 | expand_small | small drafter expands only newly generated nodes | `spec_tree.rs:647-663` | ACC | `MISSING` | PORT (P0) |
| S5 | graft | middle/strong drafter re-scores the candidate pool, recomputes path scores, grafts Top-W | `spec_tree.rs:722-810` | ACC | `MISSING` | PORT (P1) |
| S6 | Candidate sanitization | finite positive probs, dedupe by token keeping best (prob, source), deterministic order | `spec_tree.rs:522-543` | DET | `MISSING` | PORT (P0) |
| S7 | Budgeted verification plan | rank by path score, greedily accept node + missing ancestor chain while it fits budget, final order (depth, node id) | `spec_tree.rs:852-934,936-1034` | ACC, DEC | `MISSING` | PORT (P0) |
| S8 | Root-aware verification layout | root row + parallel arrays, ancestor chains and 64-bit ancestor masks, capacity clamping | `spec_tree.rs:1040-1053,1091-1241,1245-1540` | DET | `MISSING` | PORT (P0) |
| S9 | Greedy tree verification | at each row take target argmax; accept matching child and descend, else emit and stop | `spec_tree.rs:1561-1600` | DET | `MISSING` | PORT (P0) |
| S10 | Target-sampling-match verification | draw target at each row; accept matching child, else emit as bonus; seeded SplitMix64 TreeRng | `spec_tree.rs:1602-1671,1830-1854` | DET | `MISSING` | PORT (P0) |
| S11 | Leviathan tree verification | per-node child-q rejection sampling with residual distribution on the tree | `spec_tree.rs:1719-1833` | DET | `MISSING` - llama.cpp has linear rejection sampling only (`tests/test-speculative-rejection-sampling.cpp`) | PORT (P0) |
| S12 | OnlineScheduler | feature extraction, heuristic margin, optional linear/MLP margin weights from versioned JSON, decision log with cap and hook | `spec_tree.rs:1940-2448` (weights `2103-2256`, decisions `2371-2438`) | ACC, DEC | `MISSING` | PORT (P2) |

Section totals: 12 items - PORT 12; equivalents MISSING 12.

---

## 5. solospec.rs - SoloSpec LiteTree scorer / head / carry

Design: native port of the SoloSpec LiteTree scorer/head and verifier carry helpers (MIT, NVIDIA). BF16/f32 boundary documented at `solospec.rs:8-17`. Includes a best-first proposal tree builder and the request-eligibility gate.

| ID | Feature | Mechanism | Entry | Impact | llama.cpp equivalent | Rec |
|----|---------|-----------|-------|--------|----------------------|-----|
| SS1 | LiteTree head config | Qwen3.8 defaults d_embed 5120, depth 31, K 20, r 512, d_h 5120, hid 512, m_h 32, drop 0.5/0.1; derived feature dims | `solospec.rs:27-32,1333-1474` | DET | `MISSING` | PORT (P1) |
| SS2 | Head loading + SHA-256 pinning | safetensors parse, pinned adapter/head/embedding hashes | `solospec.rs:106-117,1496-1680` | DET | `MISSING` - llama.cpp verifies model tensors differently (`llama-model-loader.cpp`) | PORT (P1) |
| SS3 | PEFT adapter mapping / DraftLora | module-name -> GGUF tensor mapping, LoRA A/B factors per layer/module | `solospec.rs:851-924,1047-1164,1185-1330` | DET, ACC | `PARTIAL` - llama.cpp LoRA adapters (`llama-adapter.cpp`) but no SoloSpec draft lane | PORT (P1) |
| SS4 | BF16 arithmetic boundary | projections rounded to BF16, f32 LayerNorm, f32 scoring | `solospec.rs:8-17,1747-1783` | DET | `MISSING` | PORT (P1) |
| SS5 | Projection tables | unary/child/parent tables, vocab projection | `solospec.rs:1784-1941` | DEC | `MISSING` | PORT (P1) |
| SS6 | LiteTree scorer | feature construction, MLP SiLU, bilinear similarity, log-sum-exp over slots | `solospec.rs:1942-2366` | ACC | `MISSING` | PORT (P1) |
| SS7 | GPU LiteTree scorer | device upload and batched scoring through the backend | `solospec.rs:2367-2486` | DEC | `MISSING` | PORT (P2) |
| SS8 | Best-first tree build | top-k ids/probs + scores -> tree with depth/k/budget; Qwen3.8 defaults | `solospec.rs:2629-2683,3316-3449` | ACC | `MISSING` | PORT (P1) |
| SS9 | CarryRow / VerifierCarry | top-k carry rows renormalized, alignment mask, soft embedding | `solospec.rs:3451-3800` | ACC, DET | `MISSING` | PORT (P1) |
| SS10 | Tree integration | SoloSpec tree -> DraftTree -> VerificationPlan/Layout; replay DraftSource; adapter kinds | `solospec.rs:2684-2933` | ACC | `MISSING` | PORT (P1) |
| SS11 | Request eligibility gate | top_k in 1..=64 / -1 / vocab, min_p must be 0, neutral penalties, no grammar/JSON/regex/EBNF/structural tags, constrained tool choice rejected | `solospec.rs:4030-4178` | DET | `MISSING` | PORT (P1) |
| SS12 | Draft lane in the model | draft block forward with LoRA-only lane, masked embeddings, carry update, verifier bits unchanged | `model.rs:4519-4865` | ACC | `PARTIAL` - llama.cpp EAGLE3/DFlash/DSpark lanes (`common/common.h:179-184`) | PORT (P1) |

Section totals: 12 items - PORT 12; equivalents MISSING 12 (SS12 partial).

---

## 6. sampling.rs - GGUF sampling defaults

| ID | Feature | Mechanism | Entry | Impact | llama.cpp equivalent | Rec |
|----|---------|-----------|-------|--------|----------------------|-----|
| P1 | GGUF sampling defaults + precedence | `general.sampling.*`; request > flag > GGUF > built-in; defaults temp 0, top_k 0, top_p 1, min_p 0, repeat 1, last_n 64 | `sampling.rs:1-5,12-37,86-117` | DET | `EXISTS` - keys `llama-arch.cpp:204-215`, `llama-model.cpp:4066-4077`; sampler sequence `common/sampling.cpp:219-348` | EQUIVALENT-EXISTS |
| P2 | Range validation of metadata | out-of-range or wrong-typed values ignored | `sampling.rs:86-103` | DET | `EXISTS` - sampler parameter validation `common/sampling.cpp:194-203` | EQUIVALENT-EXISTS |
| P3 | describe() + greedy warning | one-line summary of effective defaults; warning when nothing set a temperature | `sampling.rs:107-130` | - | `EXISTS` - sampling info printout `common/sampling.cpp:179-186` | EQUIVALENT-EXISTS |

Section totals: 3 items - EQUIVALENT-EXISTS 3.

---

## 7. grammar.rs - constrained decoding

| ID | Feature | Mechanism | Entry | Impact | llama.cpp equivalent | Rec |
|----|---------|-----------|-------|--------|----------------------|-----|
| G1 | logit_bias parsing | OpenAI object or llama.cpp array; numeric key = id, else text (tokenized); bias in [-100,100], -100/false = ban | `grammar.rs:8-33` | DET | `EXISTS` - `llama_sampler_init_logit_bias` (`src/llama-sampler.cpp:4039`) | EQUIVALENT-EXISTS |
| G2 | GBNF parser | llama.cpp-compatible syntax: alternates, sequences, char classes, rule refs, `{m,n}` expanded the way llama.cpp does | `grammar.rs:613-645,454-611` | DET | `EXISTS` - `llama-grammar.cpp` parser (`llama_grammar_parser::parse`) | EQUIVALENT-EXISTS |
| G3 | Grammar size/expansion budgets | MAX_CHARS 64 KiB, MAX_NEST 64, MAX_ELEMS 64 KiB, CHECK_STEPS 200k, MAX_STACKS 1024; up-front expansion check refuses left recursion/blow-up; runtime STEPS 200k, MASK_STEPS 20M | `grammar.rs:439-449,615-645,648-679` | DET (safety) | `MISSING` - llama.cpp has only a parse-time recursion limit (`GRAMMAR_RECURSIVE_LIMIT`, `llama-grammar.cpp:664`) and no runtime stack cap | PORT (medium; defensive) |
| G4 | Stack matcher with UTF-8 partials | pushdown stacks, partial UTF-8 byte buffering, stack dedup, per-token byte tables (`tok.grammar_bytes()`) | `grammar.rs:682-...`; `Constraint` `756-840` | DET | `EXISTS` - `llama_grammar_advance_stack` (`llama-grammar.cpp:972`), partial char `866`, token match `916`, candidate rejection `1388` | EQUIVALENT-EXISTS |
| G5 | Lazy grammar mask | sample without grammar first; apply the full mask only when the drawn token is refused | `grammar.rs:805-840`; `ops.rs:628-639` | DEC | `EXISTS` - same optimization `common/sampling.cpp:767` | EQUIVALENT-EXISTS |
| G6 | JSON schema -> GBNF | type (one or list), properties/required in schema order, additionalProperties, items/prefixItems, enum/const, anyOf/oneOf, single allOf, local $refs with RFC 6901 percent-decoding | `grammar.rs:160-177,186-437` | DET | `EXISTS` - `common/json-schema-to-grammar.cpp`; tests `tests/test-json-schema-to-grammar.cpp` | EQUIVALENT-EXISTS |
| G7 | Strict schema edge cases | closed empty objects, typed maps, required outside properties, reject unsatisfiable required+closed, `items:false`, empty `type:[]`, tuple minItems/maxItems | `grammar.rs:289-437`; tests `grammar.rs:970-1071` | DET | `EXISTS` - converter handles these (`common/json-schema-to-grammar.cpp:731-982`); verify each edge case against `tests/test-json-schema-to-grammar.cpp` | EQUIVALENT-EXISTS |
| G8 | JSON object mode | bundled `json.gbnf` equivalent | `grammar.rs:36-62` | DET | `EXISTS` - `grammars/json.gbnf` | EQUIVALENT-EXISTS |
| G9 | Schema depth/size budget | depth <= 64, grammar byte budget, repeated-const/$ref chain protection | `grammar.rs:186-200,212-220` | DET (safety) | `MISSING` | PORT (low; fold into G3) |
| G10 | Grammar-aware sampling integration | constraint attached to Sampler, follows accepted tokens, tool/think handling | `grammar.rs:752-840`; `ops.rs:611-647` | DET | `EXISTS` - grammar sampler in the chain (`src/llama-sampler.cpp:2809`) | EQUIVALENT-EXISTS |

Section totals: 10 items - PORT 2, EQUIVALENT-EXISTS 8; equivalents MISSING 2 (G3,G9).

---

## 8. ops.rs - scalar f32 reference math, sampler and tree laws

| ID | Feature | Mechanism | Entry | Impact | llama.cpp equivalent | Rec |
|----|---------|-----------|-------|--------|----------------------|-----|
| O1 | GPU-order RMS norm | 256-thread strided partials, warp xor trees, 8-warp tree | `ops.rs:5-49` | DET | `PARTIAL` - ggml RMS norm exists but different reduction order (`ggml/src/ggml-cpu/ops.cpp`) | SKIP (bit-exact CPU/GPU parity is Strata-specific) |
| O2 | GPU-order norm_gate | 128-thread order, gate applied separately | `ops.rs:51-61` | DET | `PARTIAL` - `ggml_rms_norm` + mul on ggml-cpu | SKIP (parity contract) |
| O3 | GPU-order l2_norm | 128-thread accumulation order | `ops.rs:63-97` | DET | `PARTIAL` - `ggml_l2_norm` | SKIP (parity contract) |
| O4 | f16 rounding of KV | round-to-nearest-even through f16 before storing | `ops.rs:88-92` | DET | `EXISTS` - f16 KV storage (`src/llama-kv-cache.cpp`) | EQUIVALENT-EXISTS |
| O5 | Deterministic exp/log1p/softplus | bit-mirrored with CUDA `exp_rn`/`log1p_rn`; softplus = log1p(exp) with x>20 passthrough | `ops.rs:99-169` | DET | `PARTIAL` - standard `expf`/`log1pf` | SKIP (parity contract) |
| O6 | silu / sigmoid | via the deterministic exp | `ops.rs:123-124` | DET | `EXISTS` - ggml silu/sigmoid (`ggml/src/ggml-cpu`) | EQUIVALENT-EXISTS |
| O7 | softmax variants | plain, GPU warp order, sink-aware | `ops.rs:217-254` | DET | `EXISTS` - `ggml_soft_max` and sinks (`ggml/src/ggml-cpu/ops.cpp:6064`) | EQUIVALENT-EXISTS |
| O8 | RoPE variants | NEOX pairs, vision M-RoPE with independent section exponents, text M-RoPE with global exponent | `ops.rs:256-266,312-343` | DET | `EXISTS` - `ggml_rope_ext`, `ggml_rope_multi` (`ggml/src/ggml.c:4419`) | EQUIVALENT-EXISTS |
| O9 | top_k / argmax | full sort with deterministic tie-break (lower index) | `ops.rs:345-356` | DEC | `EXISTS` - bucketed partial sort (`src/llama-sampler.cpp:136-216`) | EQUIVALENT-EXISTS |
| O10 | Penalties | repeat/presence/frequency over last_n history | `ops.rs:556-577` | DET | `EXISTS` - `llama_sampler_init_penalties` (`src/llama-sampler.cpp:3176`) | EQUIVALENT-EXISTS |
| O11 | Tool-tag penalty exemption | tokens inside tool-call spans excluded from history/penalties | `ops.rs:559,611-619` | DET | `MISSING` | PORT (low) |
| O12 | DRY | longest prior match per last token, window 4096, max match 64, sequence breakers, base^excess penalty | `ops.rs:588-608,409-411` | DET | `EXISTS` - `llama_sampler_init_dry` (`src/llama-sampler.cpp:3620`) | EQUIVALENT-EXISTS |
| O13 | Phase temperatures | separate temperature inside `think` and after `think` | `ops.rs:402-406,421-423` | DET | `MISSING` | PORT (low) |
| O14 | Truncation stack | top_k -> top_p -> min_p (min_p cut before temperature, as llama.cpp), e^-21 prefilter, 16-lane max | `ops.rs:694-722` | DEC | `EXISTS` - top_p `1726`, min_p `1889`, bucket sort `136` | EQUIVALENT-EXISTS |
| O15 | GPU top-k exact bridging | can_use_topk conditions, exact cands from GPU (id, logit) pairs with DRY headroom check, pick/accept | `ops.rs:474-542` | DEC | `EXISTS` - backend top_k sampler (`src/llama-sampler.cpp:1470-1506`) | EQUIVALENT-EXISTS |
| O16 | Position-keyed RNG | SplitMix64-finalized uniform keyed by (seed, draw counter); sequences independent of scheduling/interleaving | `ops.rs:759-781` | DET | `MISSING` - `std::mt19937` seeded once per sampler (`src/llama-sampler.cpp:1129,1414`) | PORT (medium) |
| O17 | Draft/accept distributions | normalized draft distribution; Leviathan accept with residual `max(p-q,0)` | `ops.rs:662-692` | DET | `EXISTS` - speculative accept in `common/speculative.cpp:3654`, test `tests/test-speculative-rejection-sampling.cpp` | EQUIVALENT-EXISTS |
| O18 | Tree target distribution | effective target under temperature and truncation; one-hot argmax for greedy | `ops.rs:724-744` | DET | `MISSING` | PORT (P0 with tree) |
| O19 | Distribution helpers | normalize, argmax, residual, deterministic sample by ascending token id | `ops.rs:794-870` | DET | `MISSING` (internal helpers only in `common/speculative.cpp`) | PORT (P0 with tree) |
| O20 | Tree verification laws | greedy step, target-sampling-match step, structured ineligibility reasons | `ops.rs:868-1201` | DET | `MISSING` | PORT (P0) |
| O21 | LoRA delta BF16 contract | BF16-rounded operands, f32 ascending accumulation, BF16-rounded delta added to f32 residual | `ops.rs:171-215` | DET | `PARTIAL` - llama.cpp LoRA math (`src/llama-adapter.cpp`) uses its own order | SKIP (Strata bit-exactness contract) |

Section totals: 21 items - PORT 6, EQUIVALENT-EXISTS 10, SKIP 5; equivalents MISSING 6 (O11,O13,O16,O18,O19,O20), PARTIAL 5 (O1,O2,O3,O5,O21).

---

## 9. model.rs - attention / KV / decoding subset

| ID | Feature | Mechanism | Entry | Impact | llama.cpp equivalent | Rec |
|----|---------|-----------|-------|--------|----------------------|-----|
| M1 | Append-only KV + rollback | per-layer K/V (f16-rounded on append) and raw QSA keys; pos/rope_pos; recurrent+PLE snapshot/restore and attention truncation | `model.rs:1025-1120,1672-1693` | DET, MEM | `EXISTS` - KV cells and `seq_rm` (`src/llama-kv-cache.cpp:437-493`), recurrent rollback (`src/llama-context.cpp:187-193`) | EQUIVALENT-EXISTS |
| M2 | Chunked verify + replay rollback | multi-token forward in `STRATA_CPU_PREFILL_CHUNK` (default 32) chunks, then restore snapshot, trim, and replay kept tokens | `model.rs:1625-1649,1656-1685,1884-1941` | DEC, DET | `PARTIAL` - llama.cpp verifies a linear draft batch and removes rejects via `seq_rm` (`src/llama-context.cpp:2422`) | PORT (with tree) |
| M3 | Tree layout logits | per live row restore prefix, replay root-to-row path, bit-identical to sequential | `model.rs:1701-1734` | DET | `MISSING` | PORT (P0) |
| M4 | Tree verify + commit + self-test | greedy and sampled-target verify, commit accepted path rows, exactness report vs sequential replay | `model.rs:1736-1882` | DET | `MISSING` | PORT (P0) |
| M5 | GPU-order decode attention mirror | exact split/chunk/merge order of CUDA `attn_decode_t`+`attn_merge`: splits 16/32 by `att_gqa_min`, 32-wide online softmax chunks, warp xor trees, `exp_rn` | `model.rs:1256-1347` | DET | `PARTIAL` - CPU FA exists (`ggml/src/ggml-cpu/ops.cpp:9011-9780`) but follows its own order | SKIP (bit-exact mirror is Strata-specific) |
| M6 | Attention mix | QSA-or-dense cells, q/k RMS norm, per-layer RoPE toggle, f16 KV append, q_gate, MiniCPM5 attention gate | `model.rs:4142-4155,4163-4219` | DEC | `EXISTS` - `build_attn` (`src/llama-graph.cpp:3408-3955`); q gate `src/models/qwen3next.cpp:244-262` | EQUIVALENT-EXISTS |
| M7 | Sliding-window cells | window `n_swa` per SWA layer | `model.rs:4157-4161` | MEM, DEC | `EXISTS` - SWA cache (`src/llama-kv-cache-iswa.cpp`; `hparams.is_swa`) | EQUIVALENT-EXISTS |
| M8 | QSA sparse attention | pool 4 keys per block (mean, RMS-norm, RoPE to block start), relu(q.k) summed over heads / sqrt(d), top-k blocks, incomplete tail kept, dense below threshold | `model.rs:1023,4087-4140,1432-1452` | DEC, TTFT | `EXISTS` - `src/models/qwen4exp.cpp:56-83,730-800`; indexer cache `src/llama-kv-cache-dsa.cpp`, `src/llama-memory-hybrid-idx.cpp` | EQUIVALENT-EXISTS |
| M9 | RoPE variants | 1-D NEOX or M-RoPE `[t,y,x,z]` sections, partial `n_rot` | `model.rs:4079-4085` | DET | `EXISTS` - `ggml_rope_multi` (`ggml/src/ggml.c:4419`) | EQUIVALENT-EXISTS |
| M10 | MTP nextn draft | nextn block stored as layer n_layer with its own KV cache and pos | `model.rs:1246-1251,3808-3822` | ACC | `EXISTS` - MTP spec type (`common/common.h:180`), nextn in `src/models/qwen35moe.cpp` | EQUIVALENT-EXISTS |
| M11 | DeltaNet mixer | conv state + recurrent state, per-head GPU-order update, AVX2 dispatch | `model.rs:3894-4077` | DEC | `EXISTS` - `GGML_OP_GATED_DELTA_NET` (`ggml/src/ggml.c:6559`), CPU `ggml/src/ggml-cpu/ops.cpp:11334-11588` | EQUIVALENT-EXISTS |
| M12 | Attention sinks | per-head sink logit participates in softmax merge | `model.rs:4168,4201,4207` | DET | `EXISTS` - `ggml_flash_attn_ext_set_sinks` (`src/llama-graph.cpp:3263`), `ggml_soft_max_add_sinks` (`3343`) | EQUIVALENT-EXISTS |
| M13 | KV quantization modes | opt-in quantized KV modes are outside the CPU=GPU scope; default f16 | `model.rs:4186-4189` | MEM | `EXISTS` - `-ctk/-ctv` (`common/arg.cpp:2433-2458`) | EQUIVALENT-EXISTS |
| M14 | Dense Hadamard rotation | rotated dense weights and attention outputs | `model.rs:3797-3806,4145,4154` | DET | `EXISTS` - dense Hadamard rotation (`src/llama-graph.cpp:1854`) | EQUIVALENT-EXISTS |
| M15 | Batched prefill | chunked batched prefill, exact for every supported model, `done(n)` progress | `model.rs:1629-1656` | TTFT | `EXISTS` - batched decode/prefill (`src/llama-context.cpp`) | EQUIVALENT-EXISTS |

Section totals: 15 items - PORT 3, EQUIVALENT-EXISTS 11, SKIP 1; equivalents MISSING 2 (M3,M4), PARTIAL 2 (M2,M5).

---

## 10. model/delta_avx2.rs - AVX2 DeltaNet state update

| ID | Feature | Mechanism | Entry | Impact | llama.cpp equivalent | Rec |
|----|---------|-----------|-------|--------|----------------------|-----|
| D1 | 8-row AVX2 DeltaNet kernel | 8 value rows at once, 8x8 transpose, GPU lane order (8 lane groups over columns 4*(s+8i)+c, xor-tree offsets 4/2/1), separate mul/add (no FMA contraction) | `model/delta_avx2.rs:1-99` | DEC | `PARTIAL` - generic CPU GDN (`ggml/src/ggml-cpu/ops.cpp:11334-11588`), RVV specialization (`ggml/src/ggml-cpu/spacemit/rvv_kernels.cpp:3195-3371`), no x86 AVX2 specialization | PORT (medium) |
| D2 | Bit-exact equivalence test | compares against scalar GPU-order mirror per step | `model/delta_avx2.rs:101-132` | DET | `MISSING` | SKIP (test-only) |

Section totals: 2 items - PORT 1, SKIP 1; equivalents MISSING 1 (D2), PARTIAL 1 (D1).

---

## Aggregate counts

| Rec | Count |
|-----|-------|
| PORT | 53 |
| EQUIVALENT-EXISTS | 50 |
| SKIP | 11 |
| **Total items** | **114** |

Equivalents column: `MISSING` 52, `PARTIAL` 13, `EXISTS` 49.

Per file: host_attn 17 (PORT 4), kv_turbo 6 (PORT 4), ngram 16 (PORT 9), spec_tree 12 (PORT 12), solospec 12 (PORT 12), sampling 3 (PORT 0), grammar 10 (PORT 2), ops 21 (PORT 6), model 15 (PORT 3), delta_avx2 2 (PORT 1).

---

## Prioritized port list

### P0 - architecture-level gap, largest expected gain

1. **Tree speculation core** - `spec_tree.rs` S1-S11 plus integration in `model.rs` M2-M4 and the tree laws in `ops.rs` O18-O20. llama.cpp has no draft tree at all; only linear spec exists. Port order: DraftTree + GraftConfig (S1,S2,S6) -> expansion (S3,S4) -> verification plan/layout (S7,S8) -> greedy and sampled-target verification (S9,S10) -> Leviathan tree verify (S11) -> model-side layout logits/commit (M3,M4) -> sampling helpers (O18,O19,O20).
2. **TurboQuant KV** - `kv_turbo.rs` Q2-Q5 as a new ggml KV type (Lloyd-Max 2/3/4-bit codebooks, Turbo4/Turbo3 packing, QJL residual). The WHT rotation and rotated-domain attention already exist (`llama-kv-cache.cpp:21-27,350-367`; `llama-graph.cpp:3527-3577`), so the work is the quantizer + a vec-dot/trait implementation.
3. **N-gram candidate API for tree drafting** - `ngram.rs` N15 (immutable candidate sets, newly-generated-only filter, top_m) is a prerequisite for feeding n-gram drafters into the P0 tree.

### P1 - high value, moderate effort

4. **SoloSpec LiteTree stack** - `solospec.rs` SS1-SS6, SS8-SS12 (head config, BF16 boundary, tables, scorer, best-first tree, carry, tree integration, eligibility gate); SS7 GPU scorer after CPU parity.
5. **Leviathan/target-match acceptance for trees** - already in P0 item 1; keep the exactness self-test (`model.rs:1816-1882`) as the gate.
6. **N-gram drafter quality controls** - `ngram.rs` N9 (p_min), N13 (AIMD cap), N8 (recency weights), N11 (corpus preseed).
7. **OnlineScheduler** - `spec_tree.rs` S12 (heuristic plus optional linear/MLP margin weights from versioned JSON).
8. **Multi-token host attention** - `host_attn.rs` H11 (share KV rows across verify tokens) and H12 (zero-weight V skip).
9. **Position-keyed RNG** - `ops.rs` O16 (SplitMix64 on (seed, draw)) for scheduling-independent reproducibility.
10. **AVX2 DeltaNet specialization** - `model/delta_avx2.rs` D1 as an x86 ggml-cpu kernel for `GGML_OP_GATED_DELTA_NET`.
11. **Grammar resource budgets** - `grammar.rs` G3, G9 (parse and runtime caps; protects against pathological request grammars).

### P2 - useful, smaller or conditional

12. Per-layer host KV split (H2).
13. Phase temperatures (O13) and tool-tag penalty exemption (O11).
14. N-gram EOS-aware simple draft (N7), vocabulary filter (N10), prune/cap (N12), cooldown (N14).
15. Head tiling heuristic for host attention (H14).

### P3 / SKIP

- Bit-exact CPU=GPU mirrors: `ops.rs` O1,O2,O3,O5; `model.rs` M5 (they exist only to serve Strata's parity contract).
- Polynomial exp (H6), Q4 permutation layout (H4), mailbox worker (H17), profiling (H16).
- LoRA BF16 contract (O21) and the delta equivalence test (D2).

---

## Summary

- 114 items audited across 10 files (host_attn 17, kv_turbo 6, ngram 16, spec_tree 12, solospec 12, sampling 3, grammar 10, ops 21, model 15, delta_avx2 2).
- Recommendations: 53 PORT, 50 EQUIVALENT-EXISTS, 11 SKIP.
- llama.cpp equivalents: 49 EXISTS, 13 PARTIAL, 52 MISSING.
- Biggest gaps: draft-tree speculation (12 items, no tree anywhere in llama.cpp), SoloSpec LiteTree (12), n-gram candidate/tuning extensions (9), TurboQuant KV quantizer (4).
- Already covered by llama.cpp: n-gram drafters, sampling stack, grammar engine, KV cache cell management, SWA, QSA indexer, MTP/EAGLE3/DFlash/DSpark draft types, GDN op, Hadamard KV rotation.
- Top priorities: tree speculation core, TurboQuant KV type, n-gram candidate API, SoloSpec stack, tree-aware acceptance + exactness self-test.

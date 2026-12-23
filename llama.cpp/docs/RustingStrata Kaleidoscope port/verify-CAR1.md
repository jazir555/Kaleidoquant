# CAR1 verification - fresh eyes

Verifier: independent of the implementer. Date: 2026-12-23.
Sources: `q12h/patches/0001-*`, `0004-*` (both plain UTF-8 on disk, read directly), `0013-*` (UTF-16LE, converted to UTF-8), workspace `llama.cpp/`, git history.
Workspace diff verified: `llama.cpp/ggml/src/ggml-backend-meta.cpp`, +57/-0 (uncommitted).

---

## 1. Q12-PROFILE - PASS

Diffed the ported code against the 0001 meta-backend hunks (`0001` lines 31-102) and the 0004 delta (`0004` lines 15-80), hunk by hunk.

| Patch hunk | Workspace | Verdict |
|---|---|---|
| 0001 `@@ -10,6 +10,7 @@` `#include <cstdlib>` | `ggml-backend-meta.cpp:13` | applied |
| 0001 `@@ -2467,6 +2468,18 @@` profile state + `sync_all` | `:2689-2707` | applied, then amended by 0004 |
| 0001 `@@ -2477,6 +2490,12 @@` pre-all-reduce sync | `:2718-2723` | applied (`if (profile == 1)`) |
| 0001 `@@ -2495,6 +2514,27 @@` post-all-reduce accounting | `:2743-2750` | applied (`if (profile == 1)`) |
| 0001 final report block | `:2753-2763` | applied (`if (profile == 1)`) |
| 0004 delta (+21/-4) | `:2692-2699`, `:2719`, `:2743`, `:2753`, `:2764-2773` | applied in full |

Evidence of exact correspondence:
- Line count: 0001 inserts 40 lines into the meta file; 0004 adds 21 and removes 4 (net +17); 40 + 17 = 57 = the workspace diff (`git diff --stat`: `57 ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++`).
- `:2695` `static const int profile = getenv("GGML_META_PROFILE") != nullptr ? atoi(getenv("GGML_META_PROFILE")) : 0;` - identical to 0004 line 27.
- `:2697` two counter sets; `:2699-2701` `profile == 2` gap accumulation; `:2702-2706` `sync_all` lambda - identical to 0004 lines 29-36.
- `:2758-2762` and `:2768-2772` fprintf format strings and argument expressions are character-for-character the same as 0001 lines 95-99 and 0004 lines 72-76, including the `%`-guarded divisions and the counters reset.

Semantics check:
- Env gating: `GGML_META_PROFILE` read once through `getenv`+`atoi` into a function-local static; unset -> 0.
- profile=1: `sync_all()` before and after every all-reduce (`:2719-2723`, `:2743-2750`), plus an end-of-graph sync (`:2754`); the extra synchronizations are exactly what the 0001 comment documents.
- profile=2: `:2764-2773` uses only already-taken timestamps (`prof_t_graph`, `prof_t_prev_end = ggml_time_us()`); it calls no `sync_all` and no backend synchronize - no added synchronization. The gap term `prof_t_graph - prof_t_prev_end` measures wall time between successive graph-compute calls, matching 0004's CPU-bound/backend-bound description.
- Unset (=0): `prof_t_graph` is 0 (`:2698`) and every `profile == 1` / `else if (profile == 2)` branch is false; the only residual cost is the one-time `getenv`/`atoi` and 8 zeroed statics. No-op confirmed.

No dropped hunk, no invented behavior. The non-meta hunks of 0001 (Vulkan `vk_sync_ticket`, `ggml_vk_synchronize_submit/wait`, two-device all-reduce) are outside Q12-PROFILE; I confirm there is no profile-related code in them (`rg -n "PROFILE|prof_"` over the Vulkan hunks of 0001/0004 returns nothing).

## 2. Q12-RPCDCT - PASS (implementer's BLOCKED claim CONFIRMED)

The 0013 RPC hunk is `ggml-backend.cpp` hunks `@@ -1917,7 +1917,9 @@`, `@@ -1938,7 +1940,7 @@`, `@@ -1949,7 +1951,7 @@`, `@@ -1958,7 +1960,7 @@` (0013 lines 43-84). It is not a self-contained addition: it edits an existing `if (dct_overlap && !is_cpu_split && ...)` block, turns the CPU-type test into `next_is_cpu`/`next_is_rpc`, adds `next_split->backend_id != split_backend_id`, and only rewords three comments.

Independent checks (whole `llama.cpp/` tree, HEAD 6adb8ea):
- `rg -n "gv_head|gv_tail|max_prod|is_cpu_split" llama.cpp/` -> no hits.
- `rg -n "dct_overlap" llama.cpp/` -> only `vendor/miniaudio/miniaudio.h:62930,94872` (`mdct_overlap`, an MP3 codec field, unrelated).
- `rg -n "next_is_rpc" llama.cpp/` -> only the docs report `docs/RustingStrata Kaleidoscope port/A1-carson.md:46`, which itself records `next_is_rpc` as absent; no code.
- `git log -S dct_overlap --all -- llama.cpp/ggml/src/ggml-backend.cpp` -> empty. The only `-S dct_overlap` commit anywhere is `953cbbc` (the upstream/miniaudio tree import), which added `mdct_overlap` in miniaudio, not the scheduler variable.
- `git log -S next_is_rpc --all -- llama.cpp/ggml/src llama.cpp/src` -> empty (the `ac14d07` hit is docs-only, `llamaportreports`).
- Current `llama.cpp/ggml/src/ggml-backend.cpp`: no `rpc`/`overlap`/`dct_overlap` string at all; `ggml_backend_sched_compute_splits` starts at `:2299` and contains no early-launch/overlap path.

Conclusion: the hunk's host feature (DCT overlap with `gv_head`/`gv_tail`/`max_prod`) does not exist in this fork and never did in `ggml-backend.cpp`, so the hunk cannot be applied without first porting that Carson-only optimization. The implementer's "BLOCKED, no code change" disposition is correct; nothing was silently dropped.

## 3. Build - PASS

- Mirror `%TEMP%\kilo\llama-q12b-car1` exists; copied the workspace file over `...\llama-q12b-car1\ggml\src\ggml-backend-meta.cpp`.
- SHA256 src = dst = `B89F68389291D6CAAC2CCEF4F07F091C0246E30D53E9BF6684EF374CE3FCCC88`.
- First run of `build-cpu-llama.ps1 -Src ... -J 8`: `BUILD_EXIT=0`, but ninja only ran `[1/7] Provisioning UI assets` because the mirror already held this exact content - no compilation, so that run alone is not evidence.
- Forced a real compile by updating the file's mtime, then reran the same command. Log `%TEMP%\kilo\build-cpu-llama-q12b-car1.log`:
  - `[1/14] Building CXX object ggml\src\CMakeFiles\ggml-base.dir\ggml-backend-meta.cpp.obj`
  - `[3/11] Linking CXX shared library bin\ggml-base.dll`
  - `BUILD_EXIT=0 ELAPSED_SEC=4`; `build-cpu-llama-q12b-car1.exit` = `0`; no `FAILED`, `error C`, or `error LNK` lines.

Note: the working tree also shows unrelated uncommitted changes (`RustingStrata/`, `ggml-cpu/quants.c`, `llama-sampler.cpp`, `PARITY_LEDGER.md`, `todolist.md`, untracked `RS_FEATURE_MATRIX.md`). I cannot attribute those to CAR1 from the tree alone, so the note's "only this file was modified" is a statement about CAR1's own diff, not the whole checkout. The CAR1-attributable diff is confined to `ggml-backend-meta.cpp` (+57).

---

## Summary

Q12-PROFILE: PASS - the meta-backend code is an exact union of 0001 (40 lines) and 0004 (+21/-4); all 57 workspace insertions map to the patches, strings/args identical; env gating, profile=1 sync-bracketed timing, profile=2 sync-free CPU-share, and unset no-op all hold.

Q12-RPCDCT: PASS - independently confirmed BLOCKED. `dct_overlap`, `gv_head`, `gv_tail`, `max_prod`, `is_cpu_split` are absent from the whole tree and from `ggml-backend.cpp` history; `next_is_rpc` appears only in a docs report. The 0013 hunk is an edit to an absent optimization, not a portable delta.

Build: PASS - current file copied to the mirror (hash match) and, after forcing recompilation, `ggml-backend-meta.cpp.obj` compiled and `ggml-base.dll` linked with exit 0.

Overall: PASS. Nothing must be fixed. Q12-RPCDCT remains intentionally unported until the DCT-overlap scheduler optimization is ported; if it ever is, apply the 0013 delta then (treat `RPC` next-split like CPU, require `next_split->backend_id != split_backend_id`).

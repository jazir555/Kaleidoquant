# CAR1 `carson-tooling` - implementation note

Implementer: CAR1. Date: 2026-12-23.
Workspace: `C:\Users\mmeadow\Documents\Kaleidoscope quant` (baseline `6545e81`).
Rows: Q12-PROFILE, Q12-RPCDCT (section 1.3), batch CAR1 (section 4).

---

## Q12-PROFILE - APPLIED

`GGML_META_PROFILE` substrate: profile=1 graph/all-reduce timers (0001) + profile=2 CPU-share breakdown (0004).

### Files touched
- `llama.cpp/ggml/src/ggml-backend-meta.cpp`
  - `:13` - `#include <cstdlib>` (from 0001, needed for `getenv`/`atoi`).
  - `:2689-2707` - profile state: `static const int profile` parsed with `atoi` (0004 form, so `=1`/`=2`/off),
    the two counter sets (`prof_graphs/reduces/reduce_us/reduce_bytes/graph_us` and
    `prof_submit_us/gap_us/t_prev_end`), `prof_t_graph`, the profile==2 gap accumulation, and the
    `sync_all` lambda over `backend_ctx->backend_configs[j].backend`.
  - `:2718-2723` - profile==1 pre-all-reduce `sync_all()` + `prof_t_reduce` stamp.
  - `:2743-2750` - profile==1 post-all-reduce `sync_all()`, reduce time/count/bytes accounting.
  - `:2753-2779` - profile==1 end-of-graph sync + per-64-graph stderr report (all-reduces/graph, us each,
    KB, us/graph, all-reduce share); `else if (profile == 2)` CPU-submit vs gap report with no added
    synchronization (0004).

### Patch hunks
- `0001-*`: meta-backend hunk APPLIED in full (include + profile state + timers + report). The remaining
  0001 hunks (Vulkan two-device all-reduce, `vk_sync_ticket`, `ggml_vk_synchronize_submit/wait`) are not
  part of Q12-PROFILE and belong to the Vulkan rows; they are already superseded in this tree by
  `ggml-vulkan-comm.cpp` per A1. No Vulkan-only profile hunk exists in 0001/0004, so nothing is deferred.
- `0004-*`: APPLIED in full (the only hunk), rebased onto the current `ggml_backend_meta_graph_compute`
  loop (patch context `@@ -2467` now at `:2688`; loop body and `comm_allreduce`/`allreduce_fallback`
  structure are unchanged, so the hunk merged cleanly).

### Validation
- CPU build in private mirror `%TEMP%\kilo\llama-q12b-car1` via `build-cpu-llama.ps1 -J 4`:
  final ninja run `[12/12] Linking CXX executable bin\llama-cli.exe`, 0 `FAILED`, exit 0
  (log `%TEMP%\kilo\build-cpu-llama-q12b-car1.log`). `ggml-backend-meta.cpp.obj` compiled clean
  (first pass, `[9/192]`). Two transient failures in the first pass were in unrelated files
  (`src/unicode-data.cpp`, `common/parsers/olala.cpp`) and disappeared on retry (parallel-agent load);
  nothing in the final log.
- Default-off no-op: `profile == 0` makes every `if (profile == 1)` / `else if (profile == 2)` branch
  false and `prof_t_graph` 0; the only cost is one `getenv`/`atoi` at first call and 8 zeroed statics.
  No synchronization or timing is added unless the env var is set.
- Runtime profile output sample: NOT produced. The profile code lives in the meta backend, which only
  exists for multi-device tensor-split configurations (`ggml_backend_meta_device`, created from
  `--split-mode tensor` over >=1 non-CPU devices, or an explicit device list). This box is CPU-only
  with one backend and has no small runnable model, so exercising `GGML_META_PROFILE=1/2` would need an
  RPC/GPU peer plus a model - not cheap here. Code path is statically reviewed against both patches.

### Risks
- `GGML_META_PROFILE=1` intentionally changes performance (extra syncs); documented in the comment as
  attribution-only, matching the patch.
- Static counters assume single-threaded graph compute per meta backend (same as the patch).
- Profile output under RPC/Vulkan tensor split is unverified at runtime on this machine.

---

## Q12-RPCDCT - BLOCKED (host feature absent), no code change

RPC DCT-overlap hunk (`next_is_rpc`) from `0013-*`.

### Files touched
- None.

### Patch hunks
- SKIPPED. `0013-*` only changes a pre-existing scheduler optimization:
  `if (dct_overlap && !is_cpu_split && split->graph.n_nodes > 4 && ...)` -> adds
  `next_is_cpu/next_is_rpc` and a `next_split->backend_id != split_backend_id` guard, plus three
  comment edits. The host code (`dct_overlap`, `is_cpu_split`, `gv_head`/`gv_tail`, `max_prod`) does
  not exist anywhere in this fork:
  - `rg -ni "dct_overlap|gv_head|gv_tail|is_cpu_split"` over `llama.cpp/ggml/src` and `llama.cpp/src`:
    no hits (only unrelated `overlap` matches in KV-cache/grammar/Metal fusion code);
  - `git log -S dct_overlap --all -- llama.cpp/ggml/src/ggml-backend.cpp`: no commit ever added it;
  - `git show 6545e81:llama.cpp/ggml/src/ggml-backend.cpp`: no `dct_overlap`/`gv_tail`.
  The current `ggml_backend_sched_compute_splits` (`ggml-backend.cpp:2299-2391`) has no
  next-split-early-launch overlap path to extend, and there is no `RPC` string in the file. The hunk
  cannot be cherry-picked without first porting the whole Carson-only DCT overlap optimization,
  which is not contained in any patch (it only appears as context).

### Validation
- Static: current scheduler read in full; no overlap/prefetch-next-split logic present.
- Build: no code change, so no new build needed (the Q12-PROFILE build above is green).

### Risks
- Q12-RPCDCT remains unported. If the DCT overlap scheduler optimization is ported later, apply the
  0013 delta then: treat `strncmp(ggml_backend_name(next_backend), "RPC", 3) == 0` like a CPU next
  split and require `next_split->backend_id != split_backend_id`. That path needs a 2-device RPC run
  to validate.

---

## Scope
Only `llama.cpp/ggml/src/ggml-backend-meta.cpp` was modified (uncommitted). `RustingStrata/`,
`PARITY_LEDGER.md`, `RS_FEATURE_MATRIX.md`, Vulkan sources and quants files were not touched.

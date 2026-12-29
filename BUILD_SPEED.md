# Build Speed — llama.cpp iteration loop (measured 2026-12-22)

Machine: i7-12700KF (12C/20T), 32 GB DDR4, VS2022 BuildTools (MSVC 19.44), CUDA 13.2,
Ninja + Release. Sources: `C:\Users\mmeadow\AppData\Local\Temp\kilo\llama-q12b` (mirror
of the workspace — re-verify mirror-vs-workspace before trusting a build; it drifted once).
Scripts: `Temp\kilo\build-cpu-llama.ps1`, `Temp\kilo\build-cuda-llama.ps1`
(both incremental by default; `-Fresh` opt-in; `-J n` parallelism override; logs +
`.exit`/`.seconds` files in `Temp\kilo\`).

## Measured results

| Scenario | Before | After |
|---|---|---|
| CPU: single-file edit (quants.c) | 1.1 s | 1.1 s |
| CPU: header-touch rebuild (163 jobs) | 109.3 s | **5.3 s** (sccache warm, 20.6x) |
| CPU: full fresh build | ~162 s | ~90-170 s (one-time) |
| CUDA: full fresh build (316 jobs, -j10) | ~25 min (est. under RAM pressure) | **932 s / 15.5 min** (measured, RAM free) |
| CUDA: GPU kernel header edit (klsb-cuda.cuh -> ggml-cuda.cu recompile + ggml-cuda.dll relink) | n/a | **8.5 s** |
| CUDA: llama-cli target state after edit | — | clean (0 pending jobs) |

## Root causes fixed

1. **The build script deleted the build dir every run** (old build-cpu-llama.ps1 line 17)
   -> every "rebuild" was a full rebuild. This was the "massive build times" culprit.
   Now incremental by default; `-Fresh` only when needed.
2. (Prior session) Wrong generator: cmake defaulted to the VS multi-config generator
   (Debug + tools/server + web-UI crawl). Fixed: `-G Ninja`, Release, `LLAMA_BUILD_UI=OFF`,
   `LLAMA_BUILD_SERVER=ON` (required — the `llama-cli` target is gated behind it in this fork).
3. **No object cache** -> sccache 0.22.0 (winget) wired as `CMAKE_C/CXX_COMPILER_LAUNCHER`
   in both builds. CPU header-touch rebuild 109.3 s -> 5.3 s. During the CUDA build,
   128 of 150 cl compilations hit the CPU-build-warmed cache (22 misses = CUDA-specific flags).
4. Parallelism: CPU `-j 20` (all threads; cl jobs ~0.3-0.8 GB), CUDA `-j 10`
   (nvcc ~1.5-2.5 GB/job; RAM-safe on 32 GB).
5. Mirror lost `common\common.cpp` (restored 2026-12-22 from the workspace).

## sccache + nvcc: BANNED (verified 2026-12-22)

Test: `mmq-instance-iq1_s.cu` compiled native, via sccache, and native again (all exit 0).
Result: **native-vs-native object hashes also differ** -> nvcc `.obj` files contain
non-deterministic bytes (timestamps/metadata), so hash comparison cannot verify cache
correctness either way. Using sccache for nvcc would require functional (token-level)
verification; the benefit (caching only non-content-change nvcc recompiles) does not
justify the risk in a bit-exact/token-exact project. **nvcc stays native; cl.exe stays
cached** (binaries verified working after cache-heavy rebuilds: `llama-cli --version` OK
for both build dirs). If full nvcc rebuilds ever become the iteration bottleneck,
revisit with a fixed-prompt token-parity check (native vs sccache build).

## The sub-1-minute contract (iteration rules)

- **Kernel/source edits** (quants.c, ops.cpp, engram_klsb_msvc.c / engram.c, ggml-cpu.c,
  ggml-quants.c, klsb-cuda.cuh, ggml-cuda.cu, template-instances): **CPU ~1-6 s,
  GPU ~8.5 s.** This is the normal loop.
- **ggml.h / ggml-common.h content edits**: force full dependent recompiles — CPU ~110 s
  (-j20 hardware floor), CUDA ~15 min. These are **milestone edits: batch them**, never
  sprinkle them across an iteration series.
- **mtime noise, cmake reconfigures, fresh dirs**: absorbed by sccache (~5-15 s CPU).
- Never build all-targets for iteration: `--target llama-cli` only (the CUDA dir still
  has ~160 pending jobs for tests/tools/server/llama.exe that the CLI target skips).

## sccache operations

- 0.22.0 via winget; cache at `%LOCALAPPDATA%\Mozilla\sccache`; scripts set
  `SCCACHE_CACHE_SIZE=20G`.
- `sccache --show-stats` / `--zero-stats` / `--stop-server`.
- ccache 4.14.4 also installed but unused (sccache covers cl + would-cover-nvcc;
  one tool, one cache).

## RustingStrata (cargo) — measured 2026-12-28

Crate: 92 files / 7.7 MB lib (53 modules) + 740 KB `main.rs` bin, opt-level 3 /
256 CGUs, rustc 1.95.0 (rustup override), rust-lld, sccache 0.22.0 wrapper. Any
content edit fully recompiles BOTH lib and bin (the bin `--crate-type bin` unit is
non-cacheable in sccache — measured: 2 rustc invocations, ~250 s each, 510 s wall).

### Measured (`cargo build --release`, no target-lock contention)

| Scenario | Before | After |
|---|---|---|
| True content edit | 510 s | **99 s (5.1x)** |
| Touch / mtime noise (content identical) | 34 s | ~35-50 s (session replay + relink) |
| No-op (nothing changed) | ~7 s | ~7-10 s |
| First build with incremental (session write) | n/a | 296 s |
| Dev touch, warm target (`cargo build`) | n/a | 20 s |

### Changes (landed in commit 70451f1 "sortremoved")

1. `[profile.release] incremental = true` — the 5x lever: only dirty codegen units
   recompile per edit instead of the whole 8.4 MB lib + bin. Trade-offs accepted
   deliberately: first-party release units bypass sccache (true edits missed it
   anyway; reverts replay from the session), and a wiped `target/` pays the full
   compile once more. Session cost: ~1.0 GB in `target/release/incremental`,
   one-time per content version; per-edit rewrites are dirty CGUs only.
2. `CARGO_BUILD_JOBS` 2 -> 8 (`.cargo/config.toml`) — jobs=2 (wave-11 pagefile
   guard, written while debug info was still on) serialized ~20 opt-level-3 dep
   crates on Cargo.lock / toolchain / cache-eviction rebuilds. The DEBUG=0 lines
   remain the real pagefile guard; revert jobs to 2 if the pagefile peaks high again.
3. sccache max cache 10 GiB -> 20 GiB — `setx SCCACHE_CACHE_SIZE 20G` (user env) +
   `sccache --stop-server` (next build restarts the server). Cargo `[env]` does NOT
   reach the sccache server process (verified 2026-12-28: server stayed at 10 GiB
   through cargo-spawned builds). opt-level-3 dep artifacts filled 5 GiB within
   days; eviction = dep recompile.

### Notes

- Codegen semantics unchanged: same flags, same 256-CGU split; incremental only
  changes WHAT recompiles, not how. Smoke-checked `rustingstrata --version` after
  the switch; run the parity suite once before trusting the first release binary
  built this way for a measured/perf run.
- `cargo test --lib` (test profile) untouched — the Pass 45 design (non-incremental,
  sccache-cached) stands; release and test now intentionally differ.
- Concurrent cargo invocations serialize on the target lock; a locked no-op can
  appear as 80+ s. All timings above were measured without contention.
- `cargo check` remains the fastest type-check-only loop; `cargo build --release`
  after an edit is now the fast path for runnable binaries.

## Disk separation — inference reads vs build/editor writes (2026-12-29)

Live catch (editor idle, engine not running): C: write mean 1.29 MB/s (max 2.10),
Process IO Write `code` avg 16.8 MB/s (max 30.4, cached — flushes as <1s spikes),
total process writes avg 28.5 MB/s; avail 17,434 MB, pagefile 9.1%. Both
inference files live on the C: SPCC NVMe (~3.0 GiB/s): `Qwen4-35B-A3B-engram.v4.klsb`
(55 GiB) and `Qwen4-35B-A3B-Q4_0.gguf` (29 GiB). E: SATA ~0.43 GiB/s, D: HDD ~0.07 GiB/s.

Rules:

- **Inference stays on C:** — fastest read path; never move `.klsb`/`.gguf`/`.packedtier*`
  to E:/D: for run speed.
- **Builds off C: (recommended):** `setx CARGO_TARGET_DIR "E:\cargo-target\rustingstrata"`
  (user env; new shell; see `RustingStrata/.cargo/config.toml`). No `build.target-dir`
  is hard-set in the repo config. Fallback: unset it -> `RustingStrata\target`.
  Verify in the build shell before building: `$env:CARGO_TARGET_DIR`.
- **%TEMP% scratch off C: during runs:** engine temp/spill files (e.g. matrix-cache
  scratch under `%TEMP%`) must not flush to C: while generating. In the launching
  shell only: `$env:TEMP='E:\temp'; $env:TMP='E:\temp'` (create `E:\temp` first),
  or close/delete scratch before a measured run. Do not change system TEMP globally
  for this alone. (Workspace-local equivalents `.cache/`, `__pycache__/`, `Temp/`,
  `tmp/` are watcher/search-excluded in `.vscode/settings.json`.)
- **VS Code watcher state:** `.vscode/settings.json` excludes `target/`, `*.klsb`,
  `*.gguf`, `*.packedtier*`, `.git/`, and temp/cache dirs from watcher+search and
  turns off CSS/JS validation churn (`files.maxEditorFileSize` 5 MB also stops
  accidental editor loads of the multi-GiB models). Code's own
  `%APPDATA%\Code\User\workspaceStorage` DB still lives on C: and cannot be moved
  by workspace settings — during measured runs, close the editor or leave the
  workspace unopened.
- **Serialize build vs generate:** never run `cargo build`, sccache-heavy dep
  rebuilds, or editor indexing concurrently with generation/measurement. Finish
  the build, let writes settle, then run. Concurrent flushes invalidate tok/s and
  read-latency numbers. (Jobs/debug protocol unchanged: `CARGO_BUILD_JOBS=8`,
  `CARGO_PROFILE_RELEASE_DEBUG=0`, `CARGO_PROFILE_TEST_DEBUG=0` in `.cargo/config.toml`.)

### Manual Defender / Search exclusions (user-applied only — not executed here)

Run PowerShell as Administrator. Scope exclusions narrowly to the model files
and the active build output; re-check after moving `CARGO_TARGET_DIR`:

```powershell
Get-MpPreference | Select-Object ExclusionPath, ExclusionProcess   # current state (read-only)
Add-MpPreference -ExclusionPath "C:\Users\mmeadow\Documents\Kaleidoscope quant\Qwen4-35B-A3B-engram.v4.klsb"
Add-MpPreference -ExclusionPath "C:\Users\mmeadow\Documents\Kaleidoscope quant\Qwen4-35B-A3B-Q4_0.gguf"
Add-MpPreference -ExclusionPath "E:\cargo-target\rustingstrata"
# If CARGO_TARGET_DIR is unset (fallback target on C:), add instead/alternatively:
Add-MpPreference -ExclusionPath "C:\Users\mmeadow\Documents\Kaleidoscope quant\RustingStrata\target"
```

Defender paths do not support `*.packedtier*` wildcards — exclude the folder or
each sidecar file explicitly. Windows Search: Settings -> Privacy & security ->
Searching Windows -> "Add an excluded folder" -> add `RustingStrata\target`
(and `E:\cargo-target\rustingstrata` if used), or uncheck this workspace under
Indexing Options -> Modify. There is no supported one-line PowerShell verb for
Search exclusions; do not edit the indexer registry by hand.
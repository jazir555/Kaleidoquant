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
   remain the real pagefile guard. (Later reverted 8 -> 2 on 2026-12-29 to pace
   verification writes on worn E:; see Config deltas below.)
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
  read-latency numbers. (Jobs/debug protocol: `CARGO_BUILD_JOBS=2`,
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

## RustingStrata verification writes — placement + pacing (2026-12-29)

Trigger: a Wave-1 `cargo check --lib` to `E:\cargo-target` was aborted by the
user for write storms. E: is a worn SATA drive (~65% health); C: is a healthy
NVMe (~3.0 GiB/s). Engine runs must stay <1 MiB/s sustained (both disks;
watchdog burst 300 ms >1, sustained >1 over 2 s). Builds cannot meet that by
nature — a warm check averaged above it even paced — so the goal is MINIMIZE +
PACE + PLACE verification writes on C:, with the watchdog running standalone
observing. Release stays on E: (rare, distribution artifact; its incremental
session is ~1.0 GB one-time + dirty-CGU rewrites per edit, measured above).

### Measured — ONE serialized warm check (2026-12-29)

`cargo +1.95.0 check --lib`, `CARGO_TARGET_DIR=E:\cargo-target\rustingstrata`,
`CARGO_BUILD_JOBS=2`, PDH `PhysicalDisk\Disk Write Bytes/sec` sampled every
200 ms (instances `2 c:`, `1 e:`), 5 s idle baseline subtracted for context.
No other cargo ran this turn; cargo/rustc process count verified 0 before
and after. Only the lib rechecked (deps fresh); exit 0.

| Window | C: total | C: mean / peak | E: total | E: mean / peak |
|---|---|---|---|---|
| Idle baseline (5.1 s) | 1.16 MB | 0.23 / 1.95 MiB/s | 0 MB | 0 / 0 |
| Build (23.7 s sampled; cargo reported 21.55 s) | 22.7 MB | 0.96 / 48.3 MiB/s | 30.4 MB | 1.29 / 14.7 MiB/s |
| Post-exit tail (2.0 s) | 0.27 MB | 0.13 / 1.0 MiB/s | 6.23 MB | 3.07 / 30.5 MiB/s |
| Net C: above baseline | ~17 MB | — | — | — |

Retained on E: target grew 5685.5 -> 5768.5 MB (**+83.1 MB**) — a fresh
incremental session (`work-products.bin`, `dep-graph.bin`, `query-cache.bin`,
`metadata.rmeta`) + `librusting_strata-*.rmeta` + `.d` dep-info + fingerprints.
PDH device-write integral (36.6 MB E: in-window+tail) undercounts retained
bytes because the write-back cache flushes after the window; the 83.1 MB
file delta is the floor for E: wear per warm check. Peak rustc WS 1503 MiB
(jobs=2; prior full-rebuild peak 3.38 GiB). sccache saw 1 request, 0 executed
(incremental lib unit is non-cacheable, as documented above); dep hits avoid
recompile writes entirely when deps are warm.

Prior data (unchanged, for scale): touch rebuild cumulative writes to E:
167-233 MB (mean 17-18 MB/s, peak 64 MB/s); test-profile incremental session
dir ~2.9 GiB (Pass 45); dev `debug\incremental` dir observed 1194.7 MB,
`debug\deps` 1092.7 MB.

### Placement decision — quantified

| Run | E: target (before) | C: target (now) |
|---|---|---|
| Warm `check --lib` (measured) | >=83 MB retained, 1.29 MiB/s mean, 14.7 peak (+30.5 tail peak) | **0 MB**; C: ~= rmeta+fingerprint + check incremental session, order tens of MB |
| Touch dev build (prior) | 167-233 MB cumulative | 0 MB on E:; same MB lands on healthy C: |
| Test build/run | test session ~2.9 GiB churn on E: | 0 MB on E:; churn on C: (test wall gains kept: CGU32 + incremental) |
| Cold/first build per target dir | GBs on E: | One-time GBs on C: (361 GB free), then warm |
| Release build | ~1.0 GB session one-time + dirty-CGU rewrites | **Stays E:** per protocol below |

Migrating check/test/dev writes E: -> C: removes ~83 MB (warm check) to
167-233 MB (touch build) of worn-drive wear per iteration, at zero wall cost
(C: NVMe is ~7x faster than E: SATA). Builds stay serialized vs inference
runs, so C: write bursts never overlap `.klsb`/`.gguf` reads.

### Config deltas (2026-12-29)

- `RustingStrata/Cargo.toml`: no `[profile.check]` — `check` is a RESERVED
  profile name and `--profile check` rejects with `error: profile name 'check'
  is reserved`. Check uses plain `cargo +1.95.0 check --lib` (dev profile,
  incremental session churn lands on C:). `[profile.test]` (opt2, CGU32,
  strip, incremental) and `[profile.release]` unchanged.
- `RustingStrata/.cargo/config.toml`: `CARGO_BUILD_JOBS` default 8 -> 2
  (paces peak MiB/s; cold dep rebuilds slower, one-time); `SCCACHE_DIR`
  pinned to `C:\Users\mmeadow\AppData\Local\Mozilla\sccache\cache`
  (force=false; cache already there, 6.2 GB of 20 GiB — now intentional).
  `rustc-wrapper = "sccache"` (0.22.0, winget) was already set; `*_DEBUG=0`
  unchanged. No `build.target-dir` hard-set (breaks other machines/CI).

### Protocol (every cargo command: build, test, check)

```powershell
# 0. Serialize: confirm nothing is building, and start ONE cargo command at a time.
Get-Process cargo, rustc, lld-link -ErrorAction SilentlyContinue   # must print nothing

# 1. ALL commands go through the single paced entry point (canonical E: target,
#    0.75 MiB/s Job Object cap, SCCACHE_DIR/SCCACHE_CACHE_SIZE, sccache --stop-server,
#    -BackgroundCode, C: physical-write storm guard):
& "$env:TEMP\kilo\cargo-paced-build.ps1" -BackgroundCode                          # build --release --bins
& "$env:TEMP\kilo\cargo-paced-build.ps1" -Test -Args '<filter>' -BackgroundCode   # cargo +1.95.0 test --lib <filter>
& "$env:TEMP\kilo\cargo-paced-build.ps1" -Check -BackgroundCode                   # cargo +1.95.0 check --lib
#    -Args also accepts full cargo args after '+1.95.0', e.g. -Args 'test','--lib','--no-run'
```

Rules: never invoke `cargo` directly (`cargo test --lib` with a per-shell
`CARGO_TARGET_DIR=C:\cargo-target\rustingstrata-dev` bypassed the Job Object cap
and produced the ETW-diagnosed C: storms); always `+1.95.0` (alternating
stable/nightly flips every fingerprint = full rebuild + GBs of writes); never
two cargo processes (target-lock contention masquerades as slowness and doubles
write bursts); never build concurrently with generation/measurement. The wrapper
rejects any C: target dir even with `-AllowAltDir`, pins `CARGO_TARGET_DIR` to
`E:\cargo-target\rustingstrata`, forces `CARGO_INCREMENTAL=0`, and reports C:
physical writes with `C_GUARD=... VERDICT=PASS/WARN/STORM` (fatal only on
sustained storm: mean ≥1 MiB/s AND 2s ≥10 MiB/s over ≥30 100ms samples;
a single external Code/browser lazy-writer flush yields WARN, non-fatal).
Defender: keep the exclusion on the E: release path only.

Caveats: (1) PDH totals are device-write integrals over sampled windows;
retained-file deltas are the wear floor — both are reported, neither is
extrapolated to cold builds. (2) Get-MpPreference needs admin; exclusion
state unverified from this shell.

## Release write-storm fix (measured 2026-12-30)

Root cause of the multi-hundred-MB instantaneous write bursts: `[profile.release]
incremental = true` with 256 CGUs rewrote a ~551 MB incremental session directory
every build on top of ~219 MB of artifacts and PDBs (770 MB total per build.rs
mtime touch), and duplicate target dirs multiplied full-rebuild writes (~725 MB
per new dir).

Exact changes:
- `RustingStrata/Cargo.toml:75` `[profile.release] incremental = false` (was `true`).
- `RustingStrata/Cargo.toml:77-78` `[profile.release.package.rusting_strata]`
  `codegen-units = 16` (scoped to first-party crate so dependency sccache hashes stay valid;
  rlib 95.34 -> 87.76 MB, exe 46.28 -> 44.94 MB).
- `RustingStrata/.cargo/config.toml:16` `[target.x86_64-pc-windows-msvc]`
  `rustflags = ["-C", "link-arg=/DEBUG:NONE"]` (suppresses rustingstrata.pdb 10.10 MB
  and klsb_tool.pdb 2.43 MB; `-Csplit-debuginfo=off` is unstable on MSVC).
  One-time migration: 143 dep crates recompiled / 725 MB written once to warm
  sccache under the new rustflags; subsequent builds are warm.
- `%TEMP%\kilo\cargo-paced-build.ps1`: build wrapper pinning ONE canonical release
  target (`E:\cargo-target\rustingstrata`), `CARGO_BUILD_JOBS=1`, stopping the
  sccache server so its replacement is spawned under a Windows Job Object with
  `SetIoRateControlInformationJobObject(MaxBandwidth = CapMiBs * 1MB,
  ControlFlags = 1)` (kernel `storqosflt` throttling, default 0.75 MiB/s < the
  watchdog's 1 MiB/s write-storm threshold), optional `-BackgroundCode` (calls
  `set-io-priority.ps1 1`, does NOT kill VS Code), optional `-TouchBuildRs`.
  Covers nested child processes (rustc, lld). Rejects non-canonical target dirs
  unless `-AllowAltDir`.

Measured with PDH at 100 ms + retained-file delta, `cargo +1.95.0 build --release
--bins`, forced by `build.rs` mtime touch, `CARGO_BUILD_JOBS=1`, warm sccache:

| Config (E: canonical target) | Wall | Files written | PDH E: mean / max / 300ms / 2s (MiB/s) |
|---|---|---|---|
| Before (inc=true, CGU256, PDB on) | 8.17 s | 770.01 MB (551.4 MB inc churn) | 20.89 / 56.78 / 43.45 / 20.89 |
| After config only (inc=false, CGU16, /DEBUG:NONE) | 38.30 s | 201.88 MB | 4.07 / 46.43 / 16.14 / 3.74 |
| After config + paced 0.75 MiB/s + `-BackgroundCode` | 105.75 s | 201.88 MB | 1.63 / 18.42 / 6.72 / 3.51 |

C: warm incremental baseline (duplicate `C:\cargo-target\rustingstrata-release`):
9.34 s, 770.08 MB, PDH C: mean 23.91 / max 67.66 / 300ms 48.59 / 2s 23.91 MiB/s
(the user-reported ~150 MB/s instantaneous NVMe burst is absorbed partly by
page cache and shows as multi-tens-of-MiB/s in 100-200 ms physical-disk PDH).
Same config with `incremental=false` / CGU256 on C: warm: 135.62 s, 238.14 MB,
PDH C: mean 2.84 / max 31.00 / 300ms 19.59 / 2s 6.67 MiB/s. A paced build on
a cold/migrated C: dir wrote 725.22 MB in 483.96 s with PDH C: max 82.94 MiB/s
from buffered writeback — evidence that fresh target dirs are the worst burst.

Honest limits:
- `incremental=false` costs ~4.7x wall on this touch and ~5.1x on a true content
  edit (~99 s -> ~510 s measured earlier), but removes 551 MB of session churn
  and 74% of total bytes written.
- The Job Object cap enforces ≤0.75 MiB/s on the build tree's own synchronous
  writes (steady 0.740-0.749 MiB/s tail; verified 12 MB in 12.29 s vs 1.56 s
  uncapped), including child processes. It cannot cap buffered writes flushed
  later by the kernel lazy writer outside the job, nor the pre-existing VS Code
  writer; that is why residual 300ms peaks of 6.7 MiB/s remain on E:. Background
  IO priority on Code cut C: co-writes from 74.4 MB / 8.18 MiB/s mean to 3.3 MB /
  0.352 MiB/s mean. A true hardware ≤1 MiB/s physical-disk cap for an entire
  cargo build is not achievable in user mode alone without a filter driver.
- `NtSetInformationProcess(ProcessIoPriority=1)` (background class) alone did NOT
  cap throughput (E: 300ms 16.37 vs 16.14 MiB/s unpaced, wall 63.74 vs 38.30 s).

Canonical build protocol (ONE target dir, single entry point):
- ONE canonical target for all commands (build, test, check):
  `E:\cargo-target\rustingstrata` (user `CARGO_TARGET_DIR` already set to it;
  the wrapper pins it too). All `C:\cargo-target\*` dirs are retired — do NOT use
  `C:\cargo-target\rustingstrata-dev`, `C:\cargo-target\rustingstrata-release`,
  `C:\cargo-target\rustingstrata-inc`, or `<crate>\target`.
- EVERY cargo command goes through the paced wrapper, serialized with
  generation/watchdog:
  `& "$env:TEMP\kilo\cargo-paced-build.ps1" -BackgroundCode [-TouchBuildRs]`
  for release, `-Test -Args '<filter>'` for tests, `-Check` for check
  (optional `-CapMiBs 2` for faster iteration when no engine/watchdog is running
  and E: write bursts are tolerable). The wrapper samples C: write storms after
  the build and throws on sustained storm.

## Build-time regression fix (measured 2026-12-30)

Key hypothesis tested and DISPROVEN: `[profile.release] incremental = true` with
`codegen-units = 16` does NOT cut the ~551 MB incremental session churn. The
session's `dep-graph.bin` (~172 MB) + `query-cache.bin` (~130 MB) = ~302 MB are
CGU-independent; only `.o` + `.pre-lto.bc` shrink slightly (142 -> 128 MB).
Measured at CGU16: cold session 327.56 s / 732.68 MB written (530.52 MB inc churn,
E: mean 1.88 / max 48.96 / 300ms 18.68 MiB/s); warm touch 23.97 s / 649.52 MB
(515.34 MB inc churn, E: mean 10.91 / max 60.33 / 300ms 32.87 / 2s 11.39 MiB/s).
Incremental also makes sccache bypass first-party units, so a true content edit
does not get the sccache hit that `incremental = false` gets on an mtime touch.
Cargo's own `-C incremental=<target>/release/incremental` overrides config
`rustflags` and `.cargo/config.toml [env] RUSTFLAGS`, so relocating the session
off E: cannot be done from committed config (only from process-env `RUSTFLAGS`).

Final changes (keeping the write-storm reduction intact):
- `RustingStrata/Cargo.toml:62` `[profile.release] codegen-units = 256` and
  `:66` `incremental = false` (removed `[profile.release.package.rusting_strata]`
  CGU16 override; one-time sccache migration 235.90 s / 206.19 MB).
- `RustingStrata/.cargo/config.toml:16` `-C link-arg=/DEBUG:NONE` kept.
- `%TEMP%\kilo\cargo-paced-build.ps1:2` default `$CapMiBs = 0.75` (restored
  2026-12-30 as the single-entry-point default; pass `-CapMiBs 2` only for
  faster iteration when no engine/watchdog is running).

Measured (PDH 100 ms + retained-file delta, `cargo +1.95.0 build --release
--bins`, `build.rs` mtime touch, `CARGO_BUILD_JOBS=1`, warm sccache, E: canonical):

| Config | Wall | E: files | E: mean / max / 300ms / 2s (MiB/s) | C: mean / max / 300ms / 2s (MiB/s) |
|---|---|---|---|---|
| Regression (inc=false, CGU16, /DEBUG:NONE, unpaced) | 32.71-38.30 s | 201.88 MB | 4.07-4.12 / 46.43-47.80 / 16.14-17.31 / 3.74-4.74 | 1.25 / 18.71 / 7.40 / 1.60 |
| Regression + paced 0.75 MiB/s (CGU16) | 105.75 s | 201.88 MB | 1.63 / 18.42 / 6.72 / 3.51 | 0.352 mean |
| Fix: inc=false, CGU256, unpaced | 29.44 s | 206.19 MB | 4.95 / 48.31 / 18.09 / 5.29 | 1.17 / 18.49 / 6.18 / 1.34 |
| Fix + paced 0.75 MiB/s (same config reference) | 94.37 s | 206.19 MB | 1.861 / 17.487 / 6.453 / 3.543 | 0.170 / 1.532 / 0.813 / 0.295 |
| Fix + paced 2 MiB/s (optional faster cap) | 43.03 s | 206.19 MB | 3.653 / 26.666 / 10.722 / 4.068 | 0.361 / 2.765 / 1.691 / 0.445 |

Honest tradeoff: paced wall drops 105.75 -> 43.03 s (2.46x; 94.37 -> 43.03 s
on identical CGU256 config, 2.19x) and unpaced touch 38.30 -> 29.44 s (23%),
while E: bytes stay 206.19 MB (73.2% below the 770.01 MB baseline), PDBs 0 MB,
and E: mean 3.653 MiB/s stays 5.7x below the 20.89 MiB/s baseline. The original
8.17 s was incremental session replay of 551 MB of writes; with ~206 MB written
that replay is impossible without reintroducing the write storm. E: 2s peak
4.068 MiB/s and 300ms peak 10.722 MiB/s are far below the watchdog's
disk-saturation trip, and its 1 MiB/s `system-disk-write-storm` trip is
engine-gated (`src/memory.rs:1963,1987`), so external cargo writes do not trip
it (test `watchdog_external_only_writes_do_not_trip`, `src/memory.rs:4242`);
still serialize builds with generation/watchdog per protocol. A true content
edit (sccache miss) costs ~236 s / 206 MB unpaced, ~132 s / 202 MB paced at
2 MiB/s.

## C: write-storm root cause and fix (measured 2026-12-30)

Diagnosis of the profile's ~6-8 MiB/s continuous / ~150 MB/s burst C: writes
(PDH 100 ms + per-process IO counters + `\Memory\Modified Page List Bytes` +
sccache/target dir deltas):

- `pm_c_paced075_bg.csv` (`-AllowAltDir -TargetDir C:\cargo-target\rustingstrata-release`,
  CapMiBs=0.75, 483.8 s): C: mean 2.252 / max 82.94 / 300ms 35.38 / 2s 10.41
  MiB/s, ~1.09 GB C: physical writes. That run created/wrote the non-canonical
  7.65 GB `C:\cargo-target\rustingstrata-release` (12/29 23:10-23:59), plus
  `C:\cargo-target\rustingstrata-inc` (2.34 GB, 12/30 00:36) from a second
  inline target override. Both are retired; no helper script references them.
- sccache cache was at 6.75 / 20 GiB — no eviction churn. `sccache --show-stats`
  in paced builds shows ~29 MB single cache writes (one first-party rlib entry),
  not mass cache rewrites.
- `cargo-paced-build.ps1` already calls `sccache --stop-server` before each
  build; the replacement server is spawned by `rustc-wrapper` inside the
  unnamed Job Object (no breakaway allowed) and `IsProcessInJob` confirms
  `inJob=True` (e.g. sccache pid 18412 / 21676). So the Job Object cap DOES
  cover rustc, lld AND sccache. The gap was NOT job membership: buffered writes
  to C: (target artifacts + ~29 MB sccache cache entries) accumulated in the
  system modified page list (spiked to 143.9 MiB) and were flushed by the
  kernel lazy writer outside the job at 18 MiB/s periodic bursts and a 144.96
  MiB/s single flush. External Code PIDs 5340/7428 emit ~30 MB/s of
  process-global IO (mostly non-disk IPC) but only ~0.09-0.22 MiB/s physical
  C: writes at rest; Defender/SearchIndexer absent from top IO writers.

Fix (all build-related writers pinned to E:, zero C: buffered writes):
- `RustingStrata/.cargo/config.toml`: `SCCACHE_DIR` moved from
  `C:\Users\mmeadow\AppData\Local\Mozilla\sccache\cache` to
  `E:\cargo-target\sccache-cache` (one-time robocopy of the 6.78 GiB cache;
  C: cache left untouched). Cargo release target stays canonical
  `E:\cargo-target\rustingstrata`; dev/test `C:\cargo-target\rustingstrata-dev`.
- `%TEMP%\kilo\cargo-paced-build.ps1`: default `$CapMiBs` 2 -> 0.75;
  explicitly exports `SCCACHE_DIR=E:\cargo-target\sccache-cache` and
  `SCCACHE_CACHE_SIZE=8G` before `sccache --stop-server` so the job-spawned
  server inherits both; hard-rejects retired `C:\cargo-target\rustingstrata-release`
  and `C:\cargo-target\rustingstrata-inc` even with `-AllowAltDir`.

Verified (PDH `PhysicalDisk(2 c:)` at 100 ms via PerformanceCounter,
`-BackgroundCode` = low IO priority on Code/firefox, no kill):

| Run | Wall | C: mean / max / 300ms / 2s (MiB/s) | C: sccache delta | E: sccache delta |
|---|---|---|---|---|
| Exact `-BackgroundCode` (warm) | 2.88 s | 0.159 / 7.762 / 2.599 / 0.495 | 0 MB | 0 MB |
| `-BackgroundCode -TouchBuildRs` | 104.85 s | 0.180 / 12.99 / 4.677 / 1.503 | 0 MB | 28.5 MB (1 entry) |
| 15 s at rest | — | 0.093 / 2.274 / 0.892 / 0.213 | 0 MB | 0 MB |

Build-related C: writes are 0 MB (all 206.19 MB of touched artifacts + the
28.5 MB sccache entry land on E:; sccache server `inJob=True`, 8 GiB cap).
Residual C: 2s peak 1.503 MiB/s at 23.6-24.5 s is kernel lazy-writer flushing
of external Code/browser dirty pages (Code 3.02 GB / firefox 73 MB process IO
over the window), not build output; `-BackgroundCode` already lowers their IO
priority without killing VS Code. No 150 MB/s burst and no 6-8 MiB/s
continuous writer remain.
## Single-entry-point cargo guardrail (measured 2026-12-30)

ETW verification (`%TEMP%\kilo\fileio.csv` + on-disk inventory) confirmed the
unpaced `cargo test --lib profile_v6_substeps` bypass: `CARGO_TARGET_DIR=C:\cargo-target\rustingstrata-dev`
with `CARGO_BUILD_JOBS=1` overrode the paced wrapper, and the `[profile.test]`
incremental session rewrote `query-cache.bin` (142.7 + 141.7 MB) and ~10 MB
`.pre-lto.bc` files under `debug\incremental\rusting_strata-*\s-*-working\`
(671.6 MB of churn files, 3.05 GB dev target total). Physical C: 8.81 MB/s
avg / 48 MB/s peak during compile, 0.71 MB/s after exit; VS Code's 10-14 MB/s
WriteTransferCount is Mojo named-pipe IPC, not disk.

Choice: **(a) all targets on E: canonical with cap + `incremental=false` in all
profiles**, not (b) C: dev target through the wrapper. (b) was rejected because
even paced on C:, buffered writes flushed by the kernel lazy writer outside the
Job Object produced 82.94 MiB/s max / 35.38 MiB/s 300ms / 10.41 MiB/s 2s on C:
(`pm_c_paced075_bg.csv`), and it depends on 100% wrapper discipline — the exact
discipline that already failed. (a) gives zero build-related C: writes for
paced AND unpaced cargo commands (user env `CARGO_TARGET_DIR` is E:; the wrapper
rejects any C: target dir even with `-AllowAltDir`); `incremental=false` cuts
770 -> 238 MB writes and 23.9 -> 2.84 MiB/s mean on E: as well, accepting ~238 MB
per test touch of extra wear on the 65%-health E: drive to eliminate C: system-disk
storms. Release speed is unchanged (`/DEBUG:NONE`, CGU256, `incremental=false`,
`CARGO_BUILD_JOBS=2`, `*_DEBUG=0`, 0.75 MiB/s cap by default).

Changes:
- `%TEMP%\kilo\cargo-paced-build.ps1`: SINGLE entry point for build/test/check;
  `-Test` / `-Check` / `-Args` (alias of `-CargoArgs`, accepts filter or full
  cargo args), `+1.95.0` enforced, C: target dirs hard-rejected, canonical
  `E:\cargo-target\rustingstrata`, `$Jobs=2`, `$CapMiBs=0.75`,
  `CARGO_INCREMENTAL=0`, `*_INCREMENTAL=false`, `*_DEBUG=0`,
  `SCCACHE_DIR=E:\cargo-target\sccache-cache`, `SCCACHE_CACHE_SIZE=8G`,
  `sccache --stop-server`, `-BackgroundCode`, Job Object cap. Post-build
  `C_GUARD` samples `\PhysicalDisk(2 c:)\Disk Write Bytes/sec` at 100 ms
  (+1.5 s tail) via PowerShell `PerformanceCounter`, reporting mean / max /
  300ms / 2s and `VERDICT=PASS/WARN/STORM` (assert <1 MiB/s mean, no >10 MiB/s
  bursts; WARN non-fatal for single external Code/browser flushes, STORM fatal
  only when mean ≥1 AND 2s ≥10 over ≥30 samples).
- `RustingStrata/Cargo.toml`: `[profile.dev]` and `[profile.test]`
  `incremental = false` (all profiles non-incremental; release unchanged).
- `RustingStrata/.cargo/config.toml` and `BUILD_SPEED.md`: retired the C: dev
  target protocol; single-entry-point wrapper for all cargo commands.

Verified (PDH 100 ms on `\PhysicalDisk(2 c:)`, `-Test -Args 'profile_v6_substeps'
-BackgroundCode`, warm E: test binary, serialized):

| Run | Test wall | C: mean / max / 300ms / 2s (MiB/s) | Wrapper `C_GUARD` | C: cargo writes |
|---|---|---|---|---|
| Warm `profile_v6_substeps` | 1.42 s | 0.678 / 1.118 / 0.766 / <1 | mean 0.638 / max 9.172 / 300ms 3.057 / 2s 0.670 PASS | 0 MB |
| `klsb::tests::sha256_matches_known_vectors` (1 passed) | 0.45 s | — | mean 0.098 / max 0.726 / 300ms 0.326 / 2s 0.098 PASS | 0 MB |
| Cold first-party test recompile (11m 44s, 0.75 cap) | 704 s | 0.461 mean (gen-agent engine runs concurrent) | WARN on external bursts | 0 MB; 0 `query-cache.bin` / `.pre-lto.bc` on C: or E: |

Retired C: target dirs listed for USER DECISION (no automatic deletion):
`C:\cargo-target\rustingstrata-release` 7.47 GB,
`C:\cargo-target\rustingstrata-inc` 2.29 GB,
`C:\cargo-target\rustingstrata-dev` 3.05 GB (~12.81 GB reclaimable on C:).

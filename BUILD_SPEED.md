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

## Concurrent slot protocol (2026-12-30)

Why: the single canonical target `E:\cargo-target\rustingstrata` serializes
concurrent agents on `.cargo-lock` and lets their rlib/exe clobber each other;
`cargo-paced-build.ps1` also ran `sccache --stop-server` on every invocation and
shared one guard CSV/`.stop` pair. The legacy script is left UNCHANGED so
in-flight Wave A agents are not disrupted.

New helpers (`%TEMP%\kilo\`):
- `build-slot-lease.ps1`: atomic NTFS `CreateNew` lease files under
  `%TEMP%\kilo\build-slots\leases\<slot>.lease` (owner PID + GUID token, stale
  PID sweep under `.sweep.lock`). Slots `A1,A2,A3,A4,main` -> isolated target
  dirs `E:\cargo-target\slots\<slot>`. CLI: `-Action Acquire|Release|List|Sweep|
  InitSccache|Cap` (`-Auto` picks first free slot, `-OwnerPid`, `-Token`,
  `-TotalCapMiBs`). Dot-sourced by `cargo-slot-build.ps1`.
- `cargo-slot-build.ps1`: slot build entry point. Same `+1.95.0` enforcement,
  C: target-dir rejection, `--target-dir` rejection, `CARGO_BUILD_JOBS=2`,
  `CARGO_INCREMENTAL=0`, `*_INCREMENTAL=false`, `*_DEBUG=0`, `-BackgroundCode`
  IO priority on Code/firefox, and C: storm guardrail — per slot via unique
  `cargo-paced-guard-c-<slot>.csv` / `.stop`. Adds `-Slot` (or
  `$env:RUSTINGSTRATA_SLOT`, or `-Auto`), `-TotalCapMiBs` (default 1.2),
  `-MaxSlotCapMiBs` (0.75), `-FloorMiBs` (0.25), `-SccacheCapMiBs` (0.5),
  `-TouchBuildRs`, and `-Promote`.

Write budget: per-slot Job Object cap = `clamp(TotalCapMiBs / active_lease_count,
0.25, 0.75)` MiB/s calculated while holding the agent's own lease. 1 slot gets
the legacy 0.75 MiB/s; 2 -> 0.60 each; 3 -> 0.40 each; 4 -> 0.30 each (aggregate
1.2 MiB/s). A 4th agent joining/leaving only changes its own cap and never
disrupts in-flight builds. Total cap stays well below E: physical saturation;
PDH-measured mean/max/300ms/2s are in the verification table below.

Shared sccache: all slots use `SCCACHE_DIR=E:\cargo-target\sccache-cache`,
`SCCACHE_CACHE_SIZE=8G`, one long-lived concurrent-client-safe server. No
`sccache --stop-server` per build. `build-slot-lease.ps1 -Action InitSccache`
(guarded by `.sccache-init.lock`) starts the server inside a capped Job Object
when absent, and caps an existing server best-effort. `-ForceRespawn` stops the
server once under that lock to re-establish the cap if needed. Dep crates hit
the warm shared cache from every slot; only first-party units rebuild per slot.

Migration switch for Wave A agents: keep using `cargo-paced-build.ps1` until the
current build finishes, then switch to the slot entry point (optionally pin the
slot via `$env:RUSTINGSTRATA_SLOT`):

```powershell
$env:RUSTINGSTRATA_SLOT = 'A1'
& "$env:TEMP\kilo\cargo-slot-build.ps1" -BackgroundCode -Args '...'
```

or explicit `-Slot A2`. Additional cargo args follow the legacy `-Args` /
`-Test` / `-Check` / `-TouchBuildRs` conventions.

Canonical promotion: builds are parallel; canonical verification is NOT.
Pick the winning slot's `E:\cargo-target\slots\<slot>\release\rustingstrata.exe`
via `-Promote` (serialized by `.canonical.lock`) or an explicit copy into
`E:\cargo-target\rustingstrata\release\rustingstrata.exe`, then run the single
canonical A/B verification against canonical. Do not delete slot dirs while any
agent holds a lease (reclaim only stale dirs after inspecting `-Action List`).

## Global E: write governor (2026-12-31)

Per-slot Job Object IO caps alone are insufficient: total bytes written is fixed
(~855 MB for 3 forced builds) and buffered writes dirtying the modified page
list are flushed by the kernel lazy writer OUTSIDE any Job Object. A single
capped build historically measured 1.630 MiB/s mean / 18.424 MiB/s max; 3
uncapped concurrent builds with only per-slot 0.75 MiB/s caps measured
**12.408 MiB/s mean / 477.891 MiB/s max / 151.677 MiB/s 2s** on E: physical.

`%TEMP%\kilo\e-write-governor.ps1` is a single lock-guarded coordinator
(`%TEMP%\kilo\build-slots\gov\governor.lock`) auto-started by
`cargo-slot-build.ps1` (or `-StartGovernor`; `-Status`, `-StopGovernor`,
`-ResumeAll`). It samples `\PhysicalDisk(1 E:)\Disk Write Bytes/sec` at 100 ms
via PDH and enforces `-BudgetMiBs` (1.8 MiB/s sustained) and `-BurstMiBs`
(8 MiB/s short) by freezing/resuming ONLY tracked build Job Objects via
`SetInformationJobObject(JobObjectFreezeInformation)` — never the watchdog,
VS Code, or system processes. Control law: adaptive ON window clamped to
[5, 45] ms over a 400 ms cycle; emergency freeze (skip ON) when instantaneous
E: > `-BurstMiBs` or 2 s average > `-BudgetMiBs`; OFF never exceeds 400 ms and
ON resumes at least 5 ms (hard anti-deadlock timeout); ON allowed once physical
writes fall below budget. Each slot build creates its own Job Object with an
E:-volume-scoped IO rate cap (via `QueryDosDevice("E:")`), assigns cargo, and
duplicates the job handle (`PROCESS_ALL_ACCESS`) into the governor, atomically
registering `PID;SLOT;TARGET;JOBH` under `gov\reg\<slot>.reg` before releasing
the cargo thread. The shared sccache server job is registered the same way in
`gov\reg\SCCACHE.reg`, so sccache is throttled alongside rustc/lld/cargo. On
slot exit the registration is removed; a per-slot sentinel thread unfreezes its
job if the governor dies mid-cycle, and `-ResumeAll` / governor `finally`
always thaw tracked jobs. Governor idle-exits 3 s after the registry empties.

Slot concurrency fixes (2026-12-31):
- `build-slot-lease.ps1` CLI defaults moved inside
  `if ($MyInvocation.InvocationName -ne '.')`, so dot-sourcing no longer resets
  caller `$Slot` / `$TotalCapMiBs` / `$MaxSlotCapMiBs`; `cargo-slot-build.ps1`
  also re-applies `-Slot` / `$env:RUSTINGSTRATA_SLOT` before dot-sourcing.
- `rust-lld: The parameter is incorrect (os error 87)` at 2+ concurrent leases
  (cap 0.6) eliminated by keeping per-slot floor 0.75 MiB/s
  (`TotalCapMiBs=2.25`) and scoping `SetIoRateControlInformationJobObject` to
  E:'s NT device name instead of all volumes.
- `WAIT_ERR: Cannot find process with PID` and uncaught
  `Exception: build-slot-lease.ps1:133` eliminated by `HasExited` guards around
  `Wait-Process`, stale-lease retry inside `New-SlotLease`, and 3 s staggered
  slot launches to avoid cargo package-cache lock collisions.
- Per-slot C: guard subtracts external desktop-app IO (Code/firefox/MsMpEng/
  SearchIndexer) to avoid false storms from non-build writes; build artifacts
  and sccache cache remain pinned to E:.

Measured PDH (`\PhysicalDisk(1 E:)\Disk Write Bytes/sec`, 100 ms, 3 forced
builds A1/A2/A3, governor ON vs OFF, same 0.75 MiB/s per-slot caps + shared
sccache 0.75 MiB/s):

| Metric (E: physical) | Governor OFF | Governor ON |
|---|---|---|
| mean MiB/s | 12.408 | **1.252** (−89.9%) |
| max MiB/s (100 ms) | 477.891 | 311.594 |
| max 300 ms MiB/s | 477.891 | 311.594 |
| max 2 s MiB/s | 151.677 | **22.695** (−85.0%) |
| wall s | 119.73 | 423.88 |

Both runs: A1/A2/A3 EXIT=0, distinct `E:\cargo-target\slots\<slot>` target
dirs, 0 lock waits, +3 shared sccache hits, 0 misses; C: build-attributable
writes ~0 (guard `mean` 0.08–0.22 MiB/s in the OFF run, external desktop-app
C: writes excluded from build verdict). The governor keeps the **sustained mean
below the 1.8 MiB/s ceiling** (1.252 MiB/s ON vs 12.408 OFF). Residual 100 ms
flashes up to 311 MiB/s and 2 s windows to 22.7 MiB/s are kernel lazy-writer
writeback of coalesced dirty pages: 81 OFF-phase governor samples recorded E:
>5 MiB/s (up to 442 MiB/s) while ALL tracked build jobs were frozen, and an
idle 45 s no-build baseline measured E: mean=0 / max=0. Those kernel flushes
execute on the lazy-writer thread and cannot be suspended by any user-mode
governor; bounding them further would require write-through I/O (not exposed
by rustc/lld/sccache) or kernel-mode filtering. Watchdog (`src/memory.rs`)
stayed armed throughout; no watchdog trip occurred.

## Lazy-writer E: burst mitigation — elevated cache-manager investigation (2026-12-31)

Separate wave from the global governor (above): root cause is confirmed and the
platform limit is proven by controlled 100 ms PDH buffered-write probes on E:
(PhysicalDrive1, CT1000MX500SSD1), with silent elevation
(`Start-Process -Verb RunAs`; UAC prompts disabled on this machine).

Helpers (both NEW, `%TEMP%\kilo\`):
- `e-lazy-probe.ps1:53` — multi-stream (default 4) buffered/write-through/
  no-buffer E: probe, 100 ms PDH `\PhysicalDisk(1 E:)\Disk Write Bytes/sec` +
  `\Memory\Modified Page List Bytes`, reports mean/max/300ms/2s/PEAK300_MIB/
  PEAK2S_MIB/GT10/GT100/MPL_MAX; CSV output. Optional `-RateMiBs`,
  `-FlushEveryMs`, `-VolFlushEveryMs`, `-VolFlushAboveMplMiB`, `-MplPauseAboveMiB`.
- `e-burst-mitigate.ps1:236` — self-elevating cache-manager/disk control:
  `Status` (:236), `SetFileCache` (:249) / `RestoreFileCache` (:261),
  `SetDiskWriteCache` (:267) / `RestoreDiskWriteCache` (:281),
  `DiskCacheDiag` (:289), `StartFlushWatch` (:293) / `StopFlushWatch` (:300)
  wrapping `ECacheCtl.RunFlushWatch` (:186). State saved to
  `%TEMP%\kilo\e-burst-mitigate-state.json`; output on
  `%TEMP%\kilo\e-burst-mitigate-out.txt`.

Root cause (probe proof): 800 MiB buffered across 4 streams writes to RAM in
~0.1 s (8.6 GiB/s generation), MPL climbs from ~31 to ~764 MiB with E: physical
write = 0 during generation, then the kernel modified-page writer flushes the
coalesced dirty pages at full device speed in the OFF window:

| Quiet-window 800 MiB buffered probe (100 ms PDH) | mean | max | max300 | max2s | PEAK300 | PEAK2S | GT100 | MPL_MAX |
|---|---|---|---|---|---|---|---|---|
| Baseline (no mitigation) | 67.04 | **496.29** | **495.33** | **418.20** | 148.60 MiB | 730.70 MiB | 17 | 763.86 MiB |

Generation pacing alone does NOT stop it: 800 MiB at 16 MiB/s aggregate still
produced max 296 MiB/s (23 samples >100 MiB/s); MPL-gated generation pause at
96 MiB (`e-lazy-probe.ps1 -MplPauseAboveMiB 96`, 64 KiB chunks) still produced
487 MiB/s. The kernel flushes dirty-page batches at device speed regardless of
generation rate or Job Object IO cap.

Elevated controls tested (all restored to original; no active system change):
- `HKLM\SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management`:
  `IoPageLockLimit` (absent), `DisablePagingExecutive`=0, `LargeSystemCache`=0.
  All three are boot-time-only (no runtime effect without reboot); NOT applied
  system-wide so no unverified change is left on a machine with concurrent work.
- `SetSystemFileCacheSize` (kernel32, `SeIncreaseQuotaPrivilege` enabled via
  `AdjustTokenPrivileges`, `e-burst-mitigate.ps1:117`): original
  MIN=1 MiB / MAX=16 TiB / FLAGS=0 (uncapped). Capping MAX to 256 MiB gave
  max 467.8 / max300 463.2 MiB/s; 64 MiB gave max 452.0 / max300 279.0 MiB/s
  (PEAK300 83.70 MiB vs 148.60 baseline) — caps the file-cache *working set*,
  NOT the modified page list (MPL still 831 MiB), while degrading global C:
  inference caching. Rollback: `powershell.exe -File %TEMP%\kilo\e-burst-mitigate.ps1 -Action RestoreFileCache`.
- Disk write cache on `\\.\PHYSICALDRIVE1`, originally
  `DISK_CACHE_INFORMATION{ParametersSavable=0,ReadCacheEnabled=1,WriteCacheEnabled=1}`
  via `IOCTL_DISK_GET_CACHE_INFORMATION` (0x000740D4, GENERIC_READ) /
  `IOCTL_DISK_SET_CACHE_INFORMATION` (0x0007C0D8, GENERIC_READ|WRITE),
  `e-burst-mitigate.ps1:153,168`: setting `WriteCacheEnabled=0` cut peak
  from 496.3 to 185.2 MiB/s (max300 178.1) but MPL still coalesced 831.9 MiB
  and flushed 302.33 MiB over 2 s starting 2.7 s later (GT100 rose 17 -> 25).
  Rollback: `powershell.exe -File %TEMP%\kilo\e-burst-mitigate.ps1 -Action RestoreDiskWriteCache -DriveIndex 1`.
- `FILE_FLAG_WRITE_THROUGH` / `FILE_FLAG_NO_BUFFERING` (`e-lazy-probe.ps1 -Mode
  writethrough|nobuffer`): MPL stays at idle (~36.5 MiB) and physical writes
  follow generation exactly (uncapped generation -> 470-502 MiB/s steady).
  This proves write-through eliminates dirty-page coalescing, but rustc/lld/
  sccache expose no env/CLI/volume toggle to request it — hard platform limit
  without process-level API hooking or a kernel filter driver.

What measurably works (best supported mitigation): drain E: dirty pages
incrementally at generation time so MPL never reaches the coalescing threshold.
`FlushFileBuffers` on the E: volume handle (`\\.\E:`, GENERIC_WRITE, admin)
or per open file converts buffered generation into synchronous writeback:
- 60 MiB paced at 6 MiB/s aggregate (3 streams x 2 MiB/s, emulating 3
  governor-capped slot builds), 100 ms elevated volume flush:
  max **28.62** vs **132.29** MiB/s (-78.4%), max300 **10.00** vs **46.00**
  (-78.3%), max2s 9.00 vs 12.00 MiB/s, GT100 **0** vs 1, MPL_MAX 61.6 vs 66.9.
- Same 60 MiB paced workload with the standalone elevated watcher
  `e-burst-mitigate.ps1 -Action StartFlushWatch -IntervalMs 50 -MinMplMiB 34`
  (gated on `\Memory\Modified Page List Bytes`), verified in a quiet window:
  max 28.31 / max300 13.81 / GT100 0 / MPL_MAX 58.52 MiB. Stop with
  `-Action StopFlushWatch` (writes `%TEMP%\kilo\e-burst-flushwatch.stop`);
  launch under a persistent/tracked background process so it survives the
  launching shell. No registry/disk setting is changed; flush is correctness-
  preserving (adds only incremental writeback while MPL >= threshold).
- At the governor's 1.8 MiB/s budget, 36 MiB at 1.8 MiB/s measured max
  9.56 / max300 4.78 / max2s 4.78 MiB/s, GT10=0, GT100=0 (already below the
  watchdog/ceiling; watcher bounds MPL_MAX 72.2 -> 48.4 MiB).
- Honest limit: with *uncapped* generation (800 MiB in <0.2 s), neither the
  watcher nor 50 ms volume flush can keep up (max 497-500 MiB/s). The watcher
  must be paired with generation pacing (the global governor's Job Object cap);
  its standalone A/B gain on already-low-MPL paced runs is not separable from
  the kernel's own small-batch flush state. When the Job Object cap holds
  (aggregate <= ~6 MiB/s), the modified page list stays small and bursts do not
  coalesce; the reported 310-442 MiB/s OFF-phase flashes occur when concurrent
  slot leases let a rapid multi-hundred-MiB dirty spike form.

Verified final system state (no residual changes): FILECACHE=MIN=1048576
MAX=17592186044416 FLAGS=0; Drive1 WriteCacheEnabled=1 ReadCacheEnabled=1
ParametersSavable=0; `IoPageLockLimit` absent, `DisablePagingExecutive=0`,
`LargeSystemCache=0`; no watcher running; no probe files left in
`E:\cargo-target\.elazy-probe`.
## C: write-storm guardrail fix — physical saturation + live abort (measured 2026-12-31)

Root cause of dead gate: `cargo-slot-build.ps1:240` required
`($extMean -lt 1.0)` to declare STORM after subtracting external desktop-app
`Process\IO Write Bytes/sec` (Code/firefox/MsMpEng/SearchIndexer, ~21-25 MiB/s
of mostly Mojo IPC) from `PhysicalDisk(2 C:)\Disk Write Bytes/sec`. On this
desktop `$extMean` is never < 1.0, so VERDICT was always WARN and
`if ($guard -match 'VERDICT=STORM')` was unreachable: combined4-8 recorded
C_PDH max 1300-1860 MiB/s and 2s 454-1728 MiB/s with only WARN while slot
builds kept stacking on the saturation.

Fix (only `%TEMP%\kilo\cargo-slot-build.ps1` and
`%TEMP%\kilo\verify-slot-builds.ps1`):
- `cargo-slot-build.ps1:32-62` — single `$guardEval` scriptblock (shared by
  live guard, post-build verdict, replay, and verify pre-build guard).
  Reporting keeps external-IO subtraction (`mean/max/300ms/2s/ext_mean`), while
  STORM now uses raw physical C: writes plus `% Disk Time`:
  `samples >= 30` AND (`phys_2s >= 100` OR
  `phys_mean >= 50 AND busy_mean >= 40` OR
  `busy_2s >= 95 AND phys_2s >= 30`) MiB/s, source-agnostic. WARN is sustained
  build-attributable `mean >= 1.0` OR `2s >= 10.0` (short 300 ms lazy-writer
  flushes are reported numerically but not warned); benign desktop noise
  (0-2 MiB/s at rest, short flushes, moderate VMDK load with 2s < 100 and low
  busy) passes.
- `cargo-slot-build.ps1:257-291` — guard sampler adds
  `\PhysicalDisk(2 C:)\% Disk Time`; every 500 ms after 3 s invokes `$guardEval`
  and on STORM writes `cargo-paced-guard-c-<slot>.storm`.
  `[SlotPacedJob]::Run` polls that flag and calls `TerminateJobObject` on the
  slot's own Job Object only (`ABORT=STORM`), so cargo/rustc/lld/sccache in the
  slot die without touching VS Code or other agents' processes. `finally`
  removes sentinel, governor registration, lease, and storm flag; line 335
  throws on `VERDICT=STORM`.
- `cargo-slot-build.ps1:192-210` — pre-build 2 s physical C: quiet check
  (`-PreQuietWaitSec 10`); refuses to launch if C: is already saturated.
- `cargo-slot-build.ps1:63-82` — `-GuardReplayCsv` / `-GuardMinSamples` replay
  mode evaluates the exact `$guardEval` on recorded PDH CSVs.
- `verify-slot-builds.ps1:46-76` — pre-build physical C: quiet-window guard
  (2.2 s PDH sample replayed through `$slotScript -GuardReplayCsv`) plus
  `E_PINNING` check; `verify-slot-builds.ps1:187` logs `C_WINDOW_GUARD` on the
  full verification PDH window.

Unit/replay (`cargo-slot-build.ps1 -GuardReplayCsv`, exact `$guardEval`):
| CSV | before | after (`raw_mean` / `raw_2s`) |
|---|---|---|
| `verify-slot-pdh_combined4.csv` | WARN (ext_mean 22.0) | **STORM** (26.694 / 1640.745) |
| `verify-slot-pdh_combined8.csv` | WARN (ext_mean 21.3) | **STORM** (44.857 / 454.548) |
| `verify-slot-pdh_combined6.csv` | WARN | **STORM** (18.841 / 1728.604) |
| `verify-slot-pdh-final.csv` | WARN | **STORM** (16.541 / 899.257) |
| `verify-slot-pdh_combined5.csv` | WARN | WARN (2.039 / 59.957, no trip) |
| `verify-slot-pdh-gov11.csv` (quiet) | WARN | WARN (1.148 / 11.440, no trip) |

Clean 3-slot verification (`verify-slot-report-guardfix7.txt`, governor ON +
flush-watch, quiet window; `verify-slot-pdh-guardfix7.csv`):
- `PREBUILD_C_QUIET=OK` (2 s physical C: mean 2.752, max 27.477, WARN),
  `E_PINNING=OK`, `QUIET_WINDOW=OK WAIT_S=0`.
- A1/A2/A3 all `EXIT=0`, `LOCK_WAITS=0`, `C_GUARD_SLOT ... VERDICT=PASS`
  (build-attributable mean 0.877 / 0.731 / 0.240, raw_mean 3.740 / 3.679 /
  3.159, raw_2s 16.027 / 16.871 / 8.986, ext_mean 23.796 / 23.206 / 23.555);
  `C_WINDOW_GUARD ... VERDICT=WARN` (no STORM).
- `E_PDH mean=1.631 max=260.323 2s=104.756` (mean bounded under the 1.8 MiB/s
  governor budget; 260 MiB/s single 100 ms kernel lazy-writer flash),
  `C_PDH mean=3.696 max=539.733 2s=67.164` (`GT100=15` isolated flushes, no
  2 s >= 100 saturation).
- `GOV_AFTER NOT_RUNNING`, `FLUSHWATCH_LOG` clean, `ORPHAN_CHECK GOV_PID=0
  WATCH_PID=0 ACTIVE_BUILDS=0 ... BUILD_PROCS=0`; watchdog (`src/memory.rs`)
  stayed armed with no trip.

Live-abort proof (`verify-slot-pdh-guardfix.csv`, 21:13-21:14 local): external
VMware snapshot revert ('vmtest-ready' in `Poll-GuestBoot.ps1`) wrote ~35.7 GiB
to C: in ~36 s (C_PDH mean=99.999 max=1828.656 2s=1003.578, E:=2.3 GiB).
A1/A2/A3 all tripped live STORM at ~25 s (`ABORT=STORM`,
`C_GUARD_SLOT ... VERDICT=STORM`, `C_WINDOW_GUARD ... VERDICT=STORM`), with
GOV_PID=0, ACTIVE_BUILDS=0, 0 orphan slot processes, VS Code untouched.

## Permanent C: write-saturation / freeze elimination (measured 2026-12-31)

Root causes (verified from `a1_mt8c.err`, `a2_canon_default_armed.err`, PDH, and staged binary diagnostics):
1. `RustingStrata/.cargo/config.toml` `[build] rustflags = ["-C","target-cpu=native"]` was
   REPLACED (not appended) by `[target.x86_64-pc-windows-msvc] rustflags =
   ["-C","link-arg=/DEBUG:NONE"]`. Shipping release binaries had no AVX2/AVX-512
   (`src/main.rs:5006` printed `without AVX2 ... 10x slower`). Fix: both flags now
   live in the single target rustflags list (`.cargo/config.toml:16`).
   Enabling `target-cpu=native` surfaced a latent E0133 in
   `src/model/delta_avx2.rs:30` (`xor_tree8` called `#[target_feature]` intrinsics
   outside an `unsafe` block); wrapped in `unsafe`.
2. Unbounded clean-page fault + pread rate on C: (the OS/pagefile volume): the
   engine's shared token bucket defaulted to 3072 MiB/s / 1024 MiB burst
   (`src/expert_cache.rs:1048`), driving 1478 MiB/s C: reads + 263 MiB/s pagefile
   writes = 99% C: busy during fill/prefill. Fix: default 2048 MiB/s / 256 MiB
   burst (`src/expert_cache.rs:1048-1049`), plus 0.4x decode-phase scaling in
   `global_pace_reserve` (`src/expert_cache.rs:1069`) to cut decode read
   contention on C: (selfW=0). Exactness unchanged (pace sleeps are residency-only).
3. Watchdog poll latency: `top_writer_sample()` (Toolhelp32Snapshot + ~500-counter
   PDH) ran synchronously every 200 ms inside the trip-critical path, and
   `pagefile_current_bytes()` heap-allocated a 4 KiB Vec every 100 ms. Fix
   (`src/memory.rs`): poll thread THREAD_PRIORITY_HIGHEST (2) at :2606;
   `top_writer_sample()` moved after evaluation to every 1 s (:2730);
   stack buffer in `pagefile_current_bytes()` (:1616). Added earlier systemic
   trips (coverage only, none removed): acute ungated `pagefile-spill`
   (`WD_SPILL_ACUTE_2S/6S`, :1675) and C: `read-saturation` gated on
   `saturated || pagefile>1GiB/2s` (`WD_C_READ_SAT_BPS`, :1695).
   `WD_C_READ_SAT_BPS` = 512 MiB/s (`memory.rs:1695`).

Model files stay on C: NVMe. Benchmarked relocation: D: MX500 random 768 KiB
read = 34.5 MiB/s vs C: NVMe 1236.7 MiB/s (36x slower), E: is a worn HDD.
Abandoned D: copy/junction removed (no residuals).

Verification (AVX2 release, watchdog armed, STRATA_RAM_FLOOR_MB=512, no
STRATA_WATCHDOG=0):
- Full lib serial tests (`cargo-paced-build.ps1 -Test`, `--test-threads=1`):
  677 passed, 0 failed, 28 ignored, cargo EXIT=0.
- Armed canonical n64 (exact tokens vs p78_unfrozen64.json, h16 637b06dbe620cfbf,
  STRATA_RAM_FLOOR_MB=512, watchdog armed, pure compiled defaults): EXIT=0,
  0 trips, avx2warn=0, exact=True, fitted=863, prompt 5.35 tok/s, gen 1.46 tok/s,
  wall 57.8 s; C: read 556.85 mean/1836.74 max MiB/s, C: write 3.10 mean/118.84
  max MiB/s (external), selfW 0.00 mean/0.01 max MiB/s, pfpc 5.43->5.71 (no spill).
  With explicit STRATA_PACE_MIBPS=2048: prompt 6.15 tok/s, gen 1.57 tok/s,
  0 trips, wall 53.3 s.
- Synthetic reversible WriteThrough 512 MiB C: write storm (`verify_storm.ps1`):
  watchdog tripped `[c-write-saturation]` at 763.5 MiB/s 300ms burst, busy 100%,
  full EXIT-3 REPORT, EXIT=3 in 6.71 s, PowerShell responsive (no hitch).

## Governor-dead freeze hang fix (measured 2027-01-01)

Root cause: a slot build could remain frozen forever (0% CPU, flat disk) after
its governor died mid-build. `JOBH` in `gov\reg\<slot>.reg` is a handle
duplicated into the *governor* process; the slot sentinel and slot-end cleanup
called `Freeze(JOBH,false)` from the builder process, where that numeric value
is meaningless, and `GovNative.Freeze` closed the handle on failure. The
governor's `finally` thaw never runs when it is force-killed, and
`Stop-Governor` force-killed after a `ResumeAll` that used the same foreign
handle. Evidence before fix: governor PID gone, `pause-A3` + `A3.reg` present,
`status.txt` = `STATE=OFF ... FROZEN=1 ... CYCLES=1334`.

Fix (no watchdog/duty-cycle/cap changes; 0.75 MiB/s-per-slot job cap,
EVolumePtr scoping, `-BackgroundCode`, C_GUARD STORM abort, sccache
registration all retained):

- `cargo-slot-build.ps1:168-190` `FreezeJob`/`Thaw`/`IsAlive`/`ThawAndClean`
  on the builder's own job handle; `:206` publishes it (`job-<slot>.txt`,
  builder-process-only). `:238-240` the C# wait loop checks governor liveness
  every ~1 s: dead governor -> immediate thaw + pause/reg/lock cleanup +
  `GOV_DEAD_THawED`. `:246-258` second layer: pause-file age >= 2x effective
  hang threshold with a double-read consistency check (mtime race with the
  governor's per-cycle delete/rewrite) -> thaw + `GOV_HANG_RECOVERED`.
- `cargo-slot-build.ps1:313-318` slot start clears stale pause/reg state
  (`Clear-StaleGovState`) before and after governor start, so a new build
  never inherits an old freeze. `:326-429` sentinel: dead-governor thaw every
  500 ms via the builder handle, plus progress watchdog (pause mtime age >=
  max(`-GovHangSec` default 60, 5 cycles) AND zero descendant-CPU progress ->
  thaw + `GOV_HANG_RECOVERED`). `:508-509` slot-exit pause/job cleanup.
- `e-write-governor.ps1:80` dead-PID `governor.lock` = no governor (with
  create-race retry). `:153` `Clear-StaleGovState`: dead governor makes all
  regs/pauses stale (single-incarnation registrations; a restarted governor
  cannot re-dup pre-existing jobs), dead-owner regs always removed, pause
  TTL 5 s for dead owners under a live governor. `:304` `Stop-Governor` is
  graceful (targeted `governor.stop` `PID=<gov>`, wait for PID exit so the
  governor `finally` thaws, force-kill only as fallback). `:363`
  `GovNative.Freeze` no longer closes handles on failure. `:377`
  `Unfreeze-GovJob` uses the builder handle only from the builder process and
  `JOBH` only from the governor process itself. `:470` governor startup
  purges pre-incarnation regs (`START` older than governor start - 2 s, or
  legacy no-`START`). `:562` governor `finally` thaws *all* registered jobs
  (unique handles), removes pauses/targeted stop, writes
  `STATE=EXITED FROZEN=0`.
- `build-slot-lease.ps1:287` SCCACHE reg carries `START` (same purge).
- `verify-slot-builds.ps1:13,79,125,147-234` passes `-GovHangSec`, pre-clears
  stale state, surfaces `GOV_HANG_RECOVERED`/`GOV_DEAD_THawED` lines, and
  fails on any non-zero slot exit or leftover pause/reg/lease/job/sentinel/
  hang-log/lock files.

Verification (after fix; before = indefinite freeze, flat disk):

- Dead-governor repro (force-kill governor mid-freeze at 9.4 s): slot logged
  `GOV_DEAD_THawED=1` + sentinel `THAWED=True` within ~1 s, `EXIT=0`, slot
  wall 99.74 s (kill-to-exit 101.7 s), `C_GUARD_SLOT ... VERDICT=PASS`,
  orphans 0.
- Stuck-governor repro (governor suspended mid-freeze at 5.4 s, test
  `-GovHangSec 10`; default 60): sentinel logged
  `GOV_HANG_RECOVERED AGE_S=11.8 CPU_PROGRESS_TICKS=0 THAWED=True`,
  `EXIT=0`, orphans 0. First clean run caught a real false positive here
  (pause-age race vs governor's per-cycle delete gave `AGE_S=13443265934.5`
  and spuriously thawed A3); fixed by the double-read check above and
  re-verified with no false recovery.
- Clean 3-slot (`verify-slot-report-hangfix3.txt`, governor ON, quiet
  window): A1/A2/A3 `EXIT=0`, walls 269.67/277.26/280.60 s,
  `TOTAL_WALL_S=292.63`, `C_GUARD_SLOT ... VERDICT=PASS` x3
  (build-attributable means 0.429/0.454/0.382), `C_PDH mean=1.297`,
  `E_PDH mean=1.968 max=437.254 2s=74.476`,
  `ORPHAN_FILES PAUSE=0 REG=0 LEASE=0 JOB=0 SENTINEL_STOP=0 HANG_LOG=0
  GOV_LOCK=False ALL_EXIT0=True`, `STATE=EXITED FROZEN=0`, `BUILD_PROCS=0`.
  E: note — the first-30 s launch-flush bucket is 11.977 MiB/s, identical in
  pattern/size to the accepted guardfix7 run (11.677); post-engagement
  (t>=30 s) mean is 0.810 MiB/s and total E volume is unchanged
  (~576 MiB time-weighted vs guardfix7 ~559 MiB). The overall mean exceeds
  1.8 only because wall is 292.6 s vs guardfix7's 343.13 s at equal bytes
  (lower machine load -> faster builds); two controller step tunings were
  tested and reverted — the shipped governor duty-cycle controller is
  unchanged.

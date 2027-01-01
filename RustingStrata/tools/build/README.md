# Build / IO-safety scripts

Permanent copies of the build infrastructure scripts (previously only in
`%TEMP%\kilo\`). Script-to-script references use `$PSScriptRoot`, so these
run standalone from this directory. Ephemeral coordination/runtime state
(leases, locks, `.reg` files, guard CSVs, logs, pause files) stays in
`%TEMP%\kilo\build-slots\` and `%TEMP%\kilo\*.csv` by design — it is
shared runtime state, not source.

## Scripts

| Script | Purpose |
|---|---|
| `e-write-governor.ps1` | Global E: write governor: 100ms PDH `PhysicalDisk(1 E:)` sampling, adaptive duty-cycle + emergency freeze of registered build/sccache Job Objects. Dead-governor auto-thaw; sentinel-safe. |
| `cargo-slot-build.ps1` | Per-slot paced cargo build (`-Slot A1/A2/A3/main`, isolated `E:\cargo-target\slots\<slot>`), C_GUARD STORM abort, dead-governor self-thaw + hang recovery. |
| `build-slot-lease.ps1` | Slot lease registry + shared sccache spawning. |
| `cargo-paced-build.ps1` | Canonical single-target paced build (`E:\cargo-target\rustingstrata`). |
| `cargo-paced-build-local.ps1` | Local variant of the paced build. |
| `e-burst-mitigate.ps1` | Elevated `FlushFileBuffers(\\.\E:)` watcher + cache controls (`StartFlushWatch`/`StopFlushWatch`/`WatchStatus`). |
| `e-lazy-probe.ps1` | Kernel lazy-writer / modified-page-list probe used for the E: burst root-cause evidence. |
| `verify-slot-builds.ps1` | 3-slot concurrent-build verification harness (quiet window + C guard + PDH + orphan checks). |
| `set-io-priority.ps1` | Low IO priority for VS Code / Firefox (`-BackgroundCode`). |

## Canonical invocations

```powershell
& "C:\Users\mmeadow\Documents\Kaleidoscope quant\RustingStrata\tools\build\cargo-slot-build.ps1" -Slot A1 -BackgroundCode
& "C:\Users\mmeadow\Documents\Kaleidoscope quant\RustingStrata\tools\build\cargo-paced-build.ps1" -BackgroundCode
& "C:\Users\mmeadow\Documents\Kaleidoscope quant\RustingStrata\tools\build\verify-slot-builds.ps1"
& "C:\Users\mmeadow\Documents\Kaleidoscope quant\RustingStrata\tools\build\e-write-governor.ps1" -Status
```

Runtime state (unchanged, still in `%TEMP%\kilo\`): `build-slots\gov\`
(status/pause/regs/locks/hang logs), `cargo-paced-guard-c-*.csv`,
`verify-slot-pdh*.csv`, `e-write-governor.{csv,log,err,trace}`,
`e-burst-flushwatch.{stop,pid,log}`, `e-burst-mitigate-{out,state}`,
`sccache-cache` pinned to `E:\cargo-target\sccache-cache`.

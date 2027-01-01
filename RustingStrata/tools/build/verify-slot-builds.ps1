param(
  [string[]]$Slots = @('A1','A2','A3'),
  [double]$TotalCapMiBs = 2.25,
  [int]$WaitQuietSec = 900,
  [switch]$NoGovernor,
  [string]$ReportSuffix = '',
  [double]$GovBudgetMiBs = 1.8,
  [double]$GovBurstMiBs = 8.0,
  [int]$GovSampleMs = 50,
  [int]$GovCycleMs = 100,
  [int]$GovMinOnMs = 3,
  [int]$GovMaxOnMs = 12,
  [int]$GovHangSec = 60,
  [int]$WatchIntervalMs = 35,
  [int]$WatchIdleMs = 80,
  [double]$WatchMinMplMiB = 0,
  [switch]$KeepGovernor
)
$ErrorActionPreference = 'Stop'
$repo = 'C:\Users\mmeadow\Documents\Kaleidoscope quant\RustingStrata'
$kilo = Join-Path $env:TEMP 'kilo'
$slotScript = Join-Path $PSScriptRoot 'cargo-slot-build.ps1'
$leaseScript = Join-Path $PSScriptRoot 'build-slot-lease.ps1'
$govScript = Join-Path $PSScriptRoot 'e-write-governor.ps1'
$csv = Join-Path $kilo "verify-slot-pdh$ReportSuffix.csv"
$report = Join-Path $kilo "verify-slot-report$ReportSuffix.txt"
$lines = New-Object System.Collections.Generic.List[string]
function Say([string]$s) { $lines.Add($s); $s }

$govMode = if ($NoGovernor) { 'OFF' } else { 'ON' }
if ($NoGovernor) {
  & $govScript -StopGovernor | Out-Null
} else {
  & $govScript -Status | ForEach-Object { Say "GOV_BEFORE $_" }
}

$swWait = [Diagnostics.Stopwatch]::StartNew()
while ($swWait.Elapsed.TotalSeconds -lt $WaitQuietSec) {
  $busy = @(Get-Process cargo,rustc,lld-link -ErrorAction SilentlyContinue)
  if ($busy.Count -eq 0) { break }
  Start-Sleep -Seconds 4
}
$busy = @(Get-Process cargo,rustc,lld-link -ErrorAction SilentlyContinue)
if ($busy.Count -gt 0) { throw "In-flight builds still present after ${WaitQuietSec}s: $($busy.Id -join ',')" }
Say "QUIET_WINDOW=OK WAIT_S=$([math]::Round($swWait.Elapsed.TotalSeconds,1))"

$preCsv = Join-Path $kilo 'verify-slot-prequiet.csv'
$swCQuiet = [Diagnostics.Stopwatch]::StartNew()
$preCQuiet = $false
$preCVerdict = ''
while ($swCQuiet.Elapsed.TotalSeconds -lt $WaitQuietSec) {
  $null = [System.IO.File]::WriteAllText($preCsv, '')
  $qpv = [System.Diagnostics.PerformanceCounter]::new('PhysicalDisk','Disk Write Bytes/sec','2 c:')
  $qbv = [System.Diagnostics.PerformanceCounter]::new('PhysicalDisk','% Disk Time','2 c:')
  $null = $qpv.NextValue(); $null = $qbv.NextValue()
  for ($i = 0; $i -lt 22; $i++) {
    Start-Sleep -Milliseconds 100
    $v = $qpv.NextValue() / 1MB; $b = $qbv.NextValue()
    if ($v -lt 0 -or $v -gt 100000) { $v = 0 }
    if ($b -lt 0 -or $b -gt 100) { $b = 0 }
    [System.IO.File]::AppendAllText($preCsv, "$([math]::Round($v,5)),0,$([math]::Round($b,2))`n")
  }
  $qpv.Dispose(); $qbv.Dispose()
  $preCVerdict = @(& $slotScript -GuardReplayCsv $preCsv -GuardMinSamples 20 | Where-Object { $_ -match '^GUARD_REPLAY_CSV=' }) | Select-Object -First 1
  if ($preCVerdict -and $preCVerdict -notmatch 'VERDICT=STORM') {
    $preCQuiet = $true
    Say "PREBUILD_C_QUIET=OK WAIT_S=$([math]::Round($swCQuiet.Elapsed.TotalSeconds,1)) $preCVerdict"
    break
  }
  Say "PREBUILD_C_QUIET=SATURATED $preCVerdict"
  Start-Sleep -Seconds 4
}
if (-not $preCQuiet) { throw "Physical C: saturation detected before launch; refusing to stack builds. $preCVerdict" }
$slotSrc = [System.IO.File]::ReadAllText($slotScript)
$pinOk = $slotSrc.Contains("C: paths rejected by the C: write-storm guardrail") -and $slotSrc.Contains("SCCACHE_DIR = 'E:\cargo-target\sccache-cache'") -and (@($Slots | Where-Object { $_ -notmatch '^[A-Za-z0-9_-]+$' }).Count -eq 0)
if (-not $pinOk) { throw 'E: pinning check failed' }
Say "E_PINNING=OK SCCACHE_DIR=E:\cargo-target\sccache-cache TARGETS=E:\cargo-target\slots\<slot> C_PATHS_REJECTED=1"
$preStale = & $govScript -ClearStale
Say "PREBUILD_STALE_CLEAR $preStale"

function Get-SccacheStat([string]$key) {
  $out = @(& sccache --show-stats)
  $row = $out | Where-Object { $_ -match "^$key\s+(\d+)" } | Select-Object -First 1
  if ($row -match '(\d+)\s*$') { return [int]$Matches[1] }
  return -1
}
$hits0 = Get-SccacheStat 'Cache hits'
$miss0 = Get-SccacheStat 'Cache misses'
Say "SCCACHE_BEFORE hits=$hits0 misses=$miss0"

foreach ($s in $Slots) {
  $td = Join-Path 'E:\cargo-target\slots' $s
  if (-not (Test-Path -LiteralPath $td)) { New-Item -ItemType Directory -Path $td -Force | Out-Null }
  foreach ($f in @('cargo.lock','.cargo-lock')) { $p = Join-Path $td $f; if (Test-Path -LiteralPath $p) { Say "PRE_EXISTING_LOCK $s/$f" } }
}
(Get-Item -LiteralPath (Join-Path $repo 'build.rs')).LastWriteTime = Get-Date
Say "TOUCH_BUILDS_RS=$(Get-Date -Format o)"

$stopFlag = Join-Path $kilo 'verify-slot-pdh.stop'
foreach ($p in @($csv,$stopFlag)) { if (Test-Path -LiteralPath $p) { Remove-Item -LiteralPath $p -Force } }
[System.IO.File]::WriteAllText($csv, "t,E_MIBS,C_MIBS`n")
$sampler = Start-ThreadJob -ScriptBlock {
  param($f,$s)
  $e = [System.Diagnostics.PerformanceCounter]::new('PhysicalDisk','Disk Write Bytes/sec','1 E:')
  $c = [System.Diagnostics.PerformanceCounter]::new('PhysicalDisk','Disk Write Bytes/sec','2 C:')
  $null = $e.NextValue(); $null = $c.NextValue()
  $sw = [Diagnostics.Stopwatch]::StartNew()
  while (-not (Test-Path -LiteralPath $s)) {
    $v1 = $e.NextValue() / 1MB; $v2 = $c.NextValue() / 1MB
    if ($v1 -lt 0 -or $v1 -gt 100000) { $v1 = 0 }
    if ($v2 -lt 0 -or $v2 -gt 100000) { $v2 = 0 }
    [System.IO.File]::AppendAllText($f, "$([math]::Round($sw.Elapsed.TotalSeconds,3)),$([math]::Round($v1,5)),$([math]::Round($v2,5))`n")
    Start-Sleep -Milliseconds 100
  }
  $e.Dispose(); $c.Dispose()
} -ArgumentList @($csv,$stopFlag) -Name 'pdh-slot-sampler'

$swBuild = [Diagnostics.Stopwatch]::StartNew()
$procs = @()
foreach ($s in $Slots) {
  $log = Join-Path $kilo "verify-slot-$s$ReportSuffix.log"
  $err = Join-Path $kilo "verify-slot-$s$ReportSuffix.err"
  foreach ($p in @($log,$err)) { if (Test-Path -LiteralPath $p) { Remove-Item -LiteralPath $p -Force } }
  $argLine = '-NoProfile -ExecutionPolicy Bypass -File "' + $slotScript + '" -Slot ' + $s + ' -TotalCapMiBs ' + $TotalCapMiBs
  if ($NoGovernor) { $argLine += ' -NoGovernor' } else { $argLine += ' -GovBudgetMiBs ' + $GovBudgetMiBs + ' -GovBurstMiBs ' + $GovBurstMiBs + ' -GovSampleMs ' + $GovSampleMs + ' -GovCycleMs ' + $GovCycleMs + ' -GovMinOnMs ' + $GovMinOnMs + ' -GovMaxOnMs ' + $GovMaxOnMs + ' -GovHangSec ' + $GovHangSec + ' -WatchIntervalMs ' + $WatchIntervalMs + ' -WatchIdleMs ' + $WatchIdleMs + ' -WatchMinMplMiB ' + $WatchMinMplMiB }
  $argLine += ' -BackgroundCode'
  $procs += [pscustomobject]@{ Slot=$s; Proc=(Start-Process -FilePath 'pwsh.exe' -ArgumentList $argLine -RedirectStandardOutput $log -RedirectStandardError $err -WindowStyle Hidden -PassThru); Log=$log; Err=$err }
  Start-Sleep -Milliseconds 3000
}
Say "LAUNCHED=$($Slots -join ',') GOV=$govMode BUDGET_MIBS=$GovBudgetMiBs BURST_MIBS=$GovBurstMiBs SAMPLE_MS=$GovSampleMs CYCLE_MS=$GovCycleMs MAX_ON_MS=$GovMaxOnMs WATCH_INTERVAL_MS=$WatchIntervalMs WATCH_IDLE_MS=$WatchIdleMs AT=$([math]::Round($swBuild.Elapsed.TotalSeconds,2))s"

$joinResult = 'NOT_TESTED'
Start-Sleep -Seconds 3
$dummy = Start-Process -FilePath 'pwsh.exe' -ArgumentList '-NoProfile','-Command','Start-Sleep -Seconds 120' -WindowStyle Hidden -PassThru
Start-Sleep -Milliseconds 500
try {
  $a4 = & $leaseScript -Action Acquire -Slot A4 -OwnerPid $dummy.Id -TotalCapMiBs $TotalCapMiBs
  $during = & $leaseScript -Action List -TotalCapMiBs $TotalCapMiBs
  $rel = & $leaseScript -Action Release -Slot A4 -OwnerPid $dummy.Id
  $after = & $leaseScript -Action List -TotalCapMiBs $TotalCapMiBs
  $joinResult = "JOIN=$a4 | DURING=$during | RELEASE=$rel | AFTER=$after"
  Say $joinResult
} finally {
  Stop-Process -Id $dummy.Id -Force -ErrorAction SilentlyContinue
}

$allSlotsExit0 = $true
foreach ($p in $procs) {
  if (-not $p.Proc.HasExited) {
    try { Wait-Process -Id $p.Proc.Id -Timeout 2400 -ErrorAction Stop } catch { Say "WAIT_ERR $($p.Slot): $_" }
  }
  $ec = 'RUNNING'
  try { $p.Proc.Refresh(); if ($p.Proc.HasExited) { $ec = $p.Proc.ExitCode } } catch { $ec = "UNKNOWN:$($_.Exception.Message)" }
  if ("$ec" -ne '0') { $allSlotsExit0 = $false }
  $out = if (Test-Path -LiteralPath $p.Log) { @(Get-Content -LiteralPath $p.Log) } else { @() }
  $errout = if (Test-Path -LiteralPath $p.Err) { @(Get-Content -LiteralPath $p.Err) } else { @() }
  $main = $out | Where-Object { $_ -match '^SLOT=' } | Select-Object -First 1
  $guard = $out | Where-Object { $_ -match '^C_GUARD_SLOT=' } | Select-Object -First 1
  $scc = $out | Where-Object { $_ -match '^SCCACHE=' } | Select-Object -First 1
  $hangLines = @($out | Where-Object { $_ -match 'GOV_HANG_RECOVERED|GOV_DEAD_THawED|STALE_GOV_CLEAR' -and $_ -notmatch '^SLOT=' })
  $lockWait = @($out + $errout | Where-Object { $_ -match 'Blocking waiting for file lock' }).Count
  Say "SLOT_RESULT $($p.Slot) EXIT=$ec LOCK_WAITS=$lockWait"
  Say "  $main"
  Say "  $guard"
  Say "  $scc"
  foreach ($hangLine in $hangLines) { Say "  $hangLine" }
  if ($errout.Count -gt 0) { Say "  STDERR_LINES=$($errout.Count) FIRST=$($errout[0])" }
}
$totalWall = [math]::Round($swBuild.Elapsed.TotalSeconds, 2)
Say "TOTAL_WALL_S=$totalWall"
[System.IO.File]::WriteAllText($stopFlag, '')
Wait-Job $sampler -Timeout 5 | Out-Null
if ($sampler.State -eq 'Running') { Stop-Job $sampler }
Remove-Job $sampler

$rows = @(Import-Csv -LiteralPath $csv)
$skip = [math]::Min(2, [math]::Max(0, $rows.Count - 1))
$e = @($rows | Select-Object -Skip $skip | ForEach-Object { [double]$_.E_MIBS })
$c = @($rows | Select-Object -Skip $skip | ForEach-Object { [double]$_.C_MIBS })
function Stats([double[]]$a) {
  if ($a.Count -eq 0) { return 'samples=0' }
  $mean = ($a | Measure-Object -Average).Average
  $max = ($a | Measure-Object -Maximum).Maximum
  $max300 = $max; $max2s = $mean
  for ($i = 2; $i -lt $a.Count; $i++) { $v = ($a[$i]+$a[$i-1]+$a[$i-2])/3.0; if ($v -gt $max300) { $max300 = $v } }
  for ($i = 19; $i -lt $a.Count; $i++) { $s = 0.0; for ($j = $i-19; $j -le $i; $j++) { $s += $a[$j] }; $v = $s/20.0; if ($v -gt $max2s) { $max2s = $v } }
  $gt10 = @($a | Where-Object { $_ -gt 10 }).Count
  $gt100 = @($a | Where-Object { $_ -gt 100 }).Count
  return 'mean={0:F3} max={1:F3} 300ms={2:F3} 2s={3:F3} GT10={4} GT100={5} samples={6}' -f $mean,$max,$max300,$max2s,$gt10,$gt100,$a.Count
}
Say "E_PDH $(Stats $e)"
Say "C_PDH $(Stats $c)"
$winGuard = @(& $slotScript -GuardReplayCsv $csv | Where-Object { $_ -match '^GUARD_REPLAY_CSV=' }) | Select-Object -First 1
Say "C_WINDOW_GUARD $winGuard"
$govCsv = Join-Path $kilo 'e-write-governor.csv'
if (-not $NoGovernor -and (Test-Path -LiteralPath $govCsv)) {
  $grow = @(Import-Csv -LiteralPath $govCsv | Where-Object { [double]$_.t -ge 0 })
  $frows = @($grow | Where-Object { $_.phase -eq 'OFF' })
  $gMaxE = if ($grow.Count -gt 0) { ($grow | Measure-Object -Property e_mibs -Maximum).Maximum } else { 0 }
  $gMeanE = if ($grow.Count -gt 0) { ($grow | Measure-Object -Property e_mibs -Average).Average } else { 0 }
  $meanOnFrac = if ($grow.Count -gt 0) { ($grow | Measure-Object -Property on_frac -Average).Average } else { 0 }
  Say "GOV_SAMPLES=$($grow.Count) OFF_SAMPLES=$($frows.Count) MAX_E_MIBS=$([math]::Round($gMaxE,3)) MEAN_E_MIBS=$([math]::Round($gMeanE,3)) MEAN_ON_FRAC=$([math]::Round($meanOnFrac,3)) STATUS=$(& $govScript -Status)"
}
$hits1 = Get-SccacheStat 'Cache hits'
$miss1 = Get-SccacheStat 'Cache misses'
Say "SCCACHE_AFTER hits=$hits1 misses=$miss1 delta_hits=$($hits1-$hits0) delta_misses=$($miss1-$miss0)"
$canon = Get-Item -LiteralPath 'E:\cargo-target\rustingstrata\release\rustingstrata.exe'
Say "CANONICAL_EXE_SIZE=$($canon.Length) MTIME=$($canon.LastWriteTime)"
foreach ($s in $Slots) {
  $exe = Get-Item -LiteralPath (Join-Path 'E:\cargo-target\slots' "$s\release\rustingstrata.exe") -ErrorAction SilentlyContinue
  if ($exe) { Say "SLOT_EXE $s SIZE=$($exe.Length) MTIME=$($exe.LastWriteTime) SHA=$((Get-FileHash -LiteralPath $exe.FullName -Algorithm SHA256).Hash.Substring(0,16))" }
  else { Say "SLOT_EXE $s MISSING" }
}
if (-not $NoGovernor -and -not $KeepGovernor) { & $govScript -StopGovernor | ForEach-Object { Say "GOV_AFTER $_" } }
$watchLog = Join-Path $kilo 'e-burst-flushwatch.log'
if (-not $NoGovernor -and (Test-Path -LiteralPath $watchLog)) { try { Say "FLUSHWATCH_LOG $([System.IO.File]::ReadAllText($watchLog).Trim())" } catch { Say "FLUSHWATCH_LOG=LOCKED" } }
Start-Sleep -Milliseconds 500
$orphanGov = & $govScript -Status
$orphanWatch = & (Join-Path $PSScriptRoot 'e-burst-mitigate.ps1') -Action WatchStatus
$orphanProcs = @(Get-Process cargo,rustc,lld-link -ErrorAction SilentlyContinue)
Say "ORPHAN_CHECK $orphanGov | $orphanWatch | BUILD_PROCS=$($orphanProcs.Count)"
$govDirPath = Join-Path $kilo 'build-slots\gov'
$orphanPause = @((Get-ChildItem -LiteralPath $govDirPath -Filter 'pause-*' -File -ErrorAction SilentlyContinue))
$orphanReg = @((Get-ChildItem -LiteralPath (Join-Path $govDirPath 'reg') -Filter '*.reg' -File -ErrorAction SilentlyContinue))
$orphanLease = @((Get-ChildItem -LiteralPath (Join-Path $kilo 'build-slots\leases') -Filter '*.lease' -File -ErrorAction SilentlyContinue))
$orphanJob = @((Get-ChildItem -LiteralPath $govDirPath -Filter 'job-*.txt' -File -ErrorAction SilentlyContinue))
$orphanSentinel = @((Get-ChildItem -LiteralPath $govDirPath -Filter 'sentinel-*.stop' -File -ErrorAction SilentlyContinue))
$orphanHangLog = @((Get-ChildItem -LiteralPath $govDirPath -Filter 'hang-*.log' -File -ErrorAction SilentlyContinue))
$orphanLock = Test-Path -LiteralPath (Join-Path $govDirPath 'governor.lock')
$orphanNames = @(@($orphanPause.Name) + @($orphanReg.Name) + @($orphanLease.Name) + @($orphanJob.Name) + @($orphanSentinel.Name) + @($orphanHangLog.Name)) -join ','
Say "ORPHAN_FILES PAUSE=$($orphanPause.Count) REG=$($orphanReg.Count) LEASE=$($orphanLease.Count) JOB=$($orphanJob.Count) SENTINEL_STOP=$($orphanSentinel.Count) HANG_LOG=$($orphanHangLog.Count) GOV_LOCK=$([bool]$orphanLock) NAMES=$orphanNames ALL_EXIT0=$allSlotsExit0"
[System.IO.File]::WriteAllLines($report, $lines)
$lines | ForEach-Object { $_ }
if (-not $allSlotsExit0) { throw "Verify failed: not all slots EXIT=0 (ALL_EXIT0=$allSlotsExit0)" }
if (-not $KeepGovernor -and ($orphanPause.Count -gt 0 -or $orphanReg.Count -gt 0 -or $orphanLease.Count -gt 0 -or $orphanJob.Count -gt 0 -or $orphanSentinel.Count -gt 0 -or $orphanHangLog.Count -gt 0 -or $orphanLock)) {
  throw "Verify failed: orphan state files remain ($orphanNames LOCK=$orphanLock)"
}

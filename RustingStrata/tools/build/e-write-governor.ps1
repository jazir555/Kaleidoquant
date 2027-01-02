param(
  [switch]$StartGovernor,
  [switch]$StopGovernor,
  [switch]$Status,
  [switch]$ResumeAll,
  [switch]$ClearStale,
  [switch]$Trace,
  [double]$BudgetMiBs = 1.8,
  [double]$BurstMiBs = 8.0,
  [int]$SampleMs = 50,
  [int]$CycleMs = 100,
  [int]$MinOnMs = 3,
  [int]$MaxOnMs = 80,
  [double]$InitialOnFraction = 0.10,
  [int]$IdleExitMs = 3000,
  [int]$WatchIntervalMs = 35,
  [int]$WatchIdleMs = 80,
  [double]$WatchMinMplMiB = 0
)
$script:GovRoot = Join-Path $env:TEMP 'kilo\build-slots\gov'
$script:GovRegDir = Join-Path $script:GovRoot 'reg'
$script:GovLock = Join-Path $script:GovRoot 'governor.lock'
$script:GovCsv = Join-Path $env:TEMP 'kilo\e-write-governor.csv'
$script:GovStatus = Join-Path $script:GovRoot 'status.txt'
$script:GovStop = Join-Path $script:GovRoot 'governor.stop'
$script:GovOut = Join-Path $env:TEMP 'kilo\e-write-governor.log'
$script:GovErr = Join-Path $env:TEMP 'kilo\e-write-governor.err'
$script:WatchLock = Join-Path $script:GovRoot 'flushwatch.lock'
$script:WatchStop = Join-Path $env:TEMP 'kilo\e-burst-flushwatch.stop'
$script:WatchPidFile = Join-Path $env:TEMP 'kilo\e-burst-flushwatch.pid'
$script:WatchLog = Join-Path $env:TEMP 'kilo\e-burst-flushwatch.log'
$script:MitigateScript = Join-Path $PSScriptRoot 'e-burst-mitigate.ps1'

function Ensure-GovInfra {
  foreach ($p in @($script:GovRoot, $script:GovRegDir)) {
    if (-not (Test-Path -LiteralPath $p)) { New-Item -ItemType Directory -Path $p -Force | Out-Null }
  }
}

function Test-GovPidAlive([int]$id) {
  if ($id -le 0) { return $false }
  return [bool](Get-Process -Id $id -ErrorAction SilentlyContinue)
}

function Take-GovLock([string]$name, [int]$waitMs = 4000) {
  Ensure-GovInfra
  $path = Join-Path $script:GovRoot $name
  $sw = [Diagnostics.Stopwatch]::StartNew()
  while ($sw.ElapsedMilliseconds -lt $waitMs) {
    try {
      $fs = [System.IO.File]::Open($path, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
      $bytes = [Text.Encoding]::UTF8.GetBytes("PID=$PID")
      $fs.Write($bytes, 0, $bytes.Length)
      $fs.Close()
      return $path
    } catch [System.IO.IOException] {
      if (Test-Path -LiteralPath $path) {
        try {
          $raw = [System.IO.File]::ReadAllText($path)
          $holder = 0
          if ($raw -match 'PID=(\d+)' -and [int]::TryParse($Matches[1], [ref]$holder)) {
            if (Test-GovPidAlive $holder) { Start-Sleep -Milliseconds 50; continue }
          }
          Remove-Item -LiteralPath $path -Force -ErrorAction SilentlyContinue
          continue
        } catch { Start-Sleep -Milliseconds 50; continue }
      }
      Start-Sleep -Milliseconds 50
    }
  }
  throw "Could not acquire governor lock '$name'"
}

function Release-GovLock([string]$path) {
  if ($path -and (Test-Path -LiteralPath $path)) {
    Remove-Item -LiteralPath $path -Force -ErrorAction SilentlyContinue
  }
}

function Get-GovernorPid {
  if (-not (Test-Path -LiteralPath $script:GovLock)) { return 0 }
  for ($attempt = 0; $attempt -lt 6; $attempt++) {
    try {
      $raw = [System.IO.File]::ReadAllText($script:GovLock)
      $holder = 0
      if ($raw -match 'PID=(\d+)' -and [int]::TryParse($Matches[1], [ref]$holder)) {
        if (Test-GovPidAlive $holder) { return $holder }
        Remove-Item -LiteralPath $script:GovLock -Force -ErrorAction SilentlyContinue
        return 0
      }
    } catch {}
    Start-Sleep -Milliseconds 50
  }
  try {
    $item = Get-Item -LiteralPath $script:GovLock -ErrorAction SilentlyContinue
    if ($item -and ((Get-Date) - $item.LastWriteTime).TotalSeconds -gt 2) {
      Remove-Item -LiteralPath $script:GovLock -Force -ErrorAction SilentlyContinue
    }
  } catch {}
  return 0
}

function Register-GovBuild([string]$Slot, [int]$RootPid, [string]$TargetDir) {
  Ensure-GovInfra
  $lock = Take-GovLock '.gov-reg.lock'
  try {
    $tmp = Join-Path $script:GovRegDir "$Slot.reg.tmp"
    $dst = Join-Path $script:GovRegDir "$Slot.reg"
    $payload = "PID=$RootPid;SLOT=$Slot;START=$([DateTimeOffset]::UtcNow.ToUnixTimeSeconds());TARGET=$TargetDir"
    [System.IO.File]::WriteAllText($tmp, $payload)
    [System.IO.File]::Move($tmp, $dst, $true)
  } finally { Release-GovLock $lock }
}

function Unregister-GovBuild([string]$Slot, [int]$RootPid) {
  Ensure-GovInfra
  $lock = Take-GovLock '.gov-reg.lock'
  try {
    $dst = Join-Path $script:GovRegDir "$Slot.reg"
    if (-not (Test-Path -LiteralPath $dst)) { return $false }
    $raw = [System.IO.File]::ReadAllText($dst)
    $owner = 0
    if ($raw -match 'PID=(\d+)' -and [int]::TryParse($Matches[1], [ref]$owner) -and $owner -ne $RootPid) {
      return $false
    }
    Remove-Item -LiteralPath $dst -Force -ErrorAction SilentlyContinue
    return $true
  } finally { Release-GovLock $lock }
}

function Get-GovRegistrations {
  Ensure-GovInfra
  $list = @()
  foreach ($f in (Get-ChildItem -LiteralPath $script:GovRegDir -Filter '*.reg' -File -ErrorAction SilentlyContinue)) {
    try {
      $parts = @{}
      foreach ($seg in ([System.IO.File]::ReadAllText($f.FullName) -split ';')) {
        if ($seg -match '^([A-Za-z]+)=(.*)$') { $parts[$Matches[1]] = $Matches[2] }
      }
      $p = 0
      $jh = 0L
      $st = 0L
      if ($parts.ContainsKey('PID') -and [int]::TryParse($parts['PID'], [ref]$p)) {
        if ($parts.ContainsKey('JOBH')) { [long]::TryParse($parts['JOBH'], [ref]$jh) | Out-Null }
        if ($parts.ContainsKey('START')) { [long]::TryParse($parts['START'], [ref]$st) | Out-Null }
        $list += [pscustomobject]@{ Slot = $parts['SLOT']; Pid = $p; JobHandle = $jh; Alive = (Test-GovPidAlive $p); TargetDir = $parts['TARGET']; Start = $st }
      }
    } catch {}
  }
  return $list
}

function Clear-StaleGovState([string]$ForSlot = '', [int]$PauseTtlMs = 5000) {
  Ensure-GovInfra
  $govNow = Get-GovernorPid
  $clearedReg = 0
  $clearedPause = 0
  $regPids = @{}
  $shouldRemoveReg = {
    param([bool]$hasPid, [int]$pidVal, [string]$slotName)
    if (-not $hasPid) { return $true }
    if (-not (Test-GovPidAlive $pidVal)) { return $true }
    if ($govNow -eq 0) { return $true }
    if ($ForSlot -and $slotName -eq $ForSlot) { return $true }
    return $false
  }
  foreach ($f in (Get-ChildItem -LiteralPath $script:GovRegDir -Filter '*.reg' -File -ErrorAction SilentlyContinue)) {
    $slotName = [System.IO.Path]::GetFileNameWithoutExtension($f.Name)
    $pidVal = 0
    $hasPid = $false
    try {
      $raw = [System.IO.File]::ReadAllText($f.FullName)
      if ($raw -match 'PID=(\d+)' -and [int]::TryParse($Matches[1], [ref]$pidVal)) { $hasPid = $true }
    } catch {}
    $regPids[$slotName] = $pidVal
    if (& $shouldRemoveReg $hasPid $pidVal $slotName) {
      $pid2 = 0
      $has2 = $false
      try {
        $raw2 = [System.IO.File]::ReadAllText($f.FullName)
        if ($raw2 -match 'PID=(\d+)' -and [int]::TryParse($Matches[1], [ref]$pid2)) { $has2 = $true }
      } catch {}
      if ((& $shouldRemoveReg $has2 $pid2 $slotName) -or (-not $has2 -and -not $hasPid)) {
        Remove-Item -LiteralPath $f.FullName -Force -ErrorAction SilentlyContinue
        $clearedReg++
      }
    }
  }
  $now = Get-Date
  foreach ($f in (Get-ChildItem -LiteralPath $script:GovRoot -Filter 'pause-*' -File -ErrorAction SilentlyContinue)) {
    $slotName = $f.Name.Substring(6)
    $ownerPid = 0
    if ($regPids.ContainsKey($slotName)) { $ownerPid = [int]$regPids[$slotName] }
    $ageMs = ($now - $f.LastWriteTime).TotalMilliseconds
    $removePause = $false
    if ($govNow -eq 0) { $removePause = $true }
    elseif (-not $regPids.ContainsKey($slotName)) { $removePause = $true }
    elseif (-not (Test-GovPidAlive $ownerPid)) {
      if ($ForSlot -and $slotName -eq $ForSlot) { $removePause = $true }
      elseif ($ageMs -gt $PauseTtlMs) { $removePause = $true }
    } elseif ($ForSlot -and $slotName -eq $ForSlot) { $removePause = $true }
    if ($removePause) {
      Remove-Item -LiteralPath $f.FullName -Force -ErrorAction SilentlyContinue
      $clearedPause++
    }
  }
  return "STALE_CLEARED_REG=$clearedReg STALE_CLEARED_PAUSE=$clearedPause GOV_PID=$govNow FOR_SLOT=$ForSlot"
}

function Test-GovStopRequested {
  if (-not (Test-Path -LiteralPath $script:GovStop)) { return $false }
  try {
    $raw = [System.IO.File]::ReadAllText($script:GovStop)
    $target = 0
    if ($raw -match 'PID=(\d+)' -and [int]::TryParse($Matches[1], [ref]$target)) {
      return ($target -eq $PID)
    }
  } catch {}
  return $false
}

function Get-WatcherPid {
  if (-not (Test-Path -LiteralPath $script:WatchPidFile)) { return 0 }
  try {
    $holder = 0
    if ([int]::TryParse(([System.IO.File]::ReadAllText($script:WatchPidFile)).Trim(), [ref]$holder)) {
      if (Test-GovPidAlive $holder) { return $holder }
    }
  } catch {}
  Remove-Item -LiteralPath $script:WatchPidFile -Force -ErrorAction SilentlyContinue
  return 0
}

function Start-FlushWatcherIfNeeded([int]$GovPid, [int]$IntervalMs = 35, [double]$MinMplMiB = 0, [int]$IdleMs = 80) {
  $lock = Take-GovLock 'flushwatch.lock' 8000
  try {
    $existing = Get-WatcherPid
    if ($existing -gt 0) { return $existing }
    if (Test-Path -LiteralPath $script:WatchStop) { Remove-Item -LiteralPath $script:WatchStop -Force -ErrorAction SilentlyContinue }
    if (Test-Path -LiteralPath $script:WatchLog) { Remove-Item -LiteralPath $script:WatchLog -Force -ErrorAction SilentlyContinue }
    $argList = @(
      '-NoProfile','-NonInteractive','-ExecutionPolicy','Bypass',
      '-File',('"' + $script:MitigateScript + '"'),
      '-Action','StartFlushWatch','-IntervalMs',"$IntervalMs",
      '-MinMplMiB',"$MinMplMiB",'-WatchGovPid',"$GovPid",
      '-WatchIdleMs',"$IdleMs"
    )
    $proc = Start-Process -FilePath 'powershell.exe' -Verb RunAs -ArgumentList $argList -WindowStyle Hidden -PassThru
    [System.IO.File]::WriteAllText($script:WatchPidFile, "$($proc.Id)")
    Start-Sleep -Milliseconds 600
    if ($proc.HasExited) {
      $detail = if (Test-Path -LiteralPath $script:WatchLog) { [System.IO.File]::ReadAllText($script:WatchLog).Trim() } else { '' }
      Remove-Item -LiteralPath $script:WatchPidFile -Force -ErrorAction SilentlyContinue
      throw "Elevated flush watcher failed to start (PID=$($proc.Id) EXIT=$($proc.ExitCode)) $detail"
    }
    return $proc.Id
  } finally { Release-GovLock $lock }
}

function Stop-FlushWatcher {
  $lock = Take-GovLock 'flushwatch.lock' 8000
  try {
    $oldPid = Get-WatcherPid
    [System.IO.File]::WriteAllText($script:WatchStop, 'stop')
    $sw = [Diagnostics.Stopwatch]::StartNew()
    while ($oldPid -gt 0 -and (Test-GovPidAlive $oldPid) -and $sw.ElapsedMilliseconds -lt 6000) {
      Start-Sleep -Milliseconds 100
    }
    $clean = $true
    if ($oldPid -gt 0 -and (Test-GovPidAlive $oldPid)) {
      $clean = $false
      Stop-Process -Id $oldPid -Force -ErrorAction SilentlyContinue
    }
    Remove-Item -LiteralPath $script:WatchStop,$script:WatchPidFile -Force -ErrorAction SilentlyContinue
    return "WATCH_STOPPED_PID=$oldPid CLEAN=$clean"
  } finally { Release-GovLock $lock }
}

function Start-GovernorIfNeeded([double]$Budget = 1.8, [double]$Burst = 8.0, [int]$WaitMs = 5000, [int]$IntervalMs = 35, [double]$MinMplMiB = 0, [int]$SampleMs = 50, [int]$CycleMs = 100, [int]$MinOnMs = 3, [int]$MaxOnMs = 12, [int]$IdleMs = 80) {
  $existing = Get-GovernorPid
  if ($existing -gt 0) {
    Start-FlushWatcherIfNeeded $existing $IntervalMs $MinMplMiB $IdleMs | Out-Null
    return $existing
  }
  $staleBeforeStart = Clear-StaleGovState ''
  $self = Join-Path $PSScriptRoot 'e-write-governor.ps1'
  foreach ($p in @($script:GovOut, $script:GovErr)) {
    if (Test-Path -LiteralPath $p) { Remove-Item -LiteralPath $p -Force -ErrorAction SilentlyContinue }
  }
  $argLine = '-NoProfile -ExecutionPolicy Bypass -File "' + $self + '" -StartGovernor -BudgetMiBs ' + $Budget + ' -BurstMiBs ' + $Burst + ' -SampleMs ' + $SampleMs + ' -CycleMs ' + $CycleMs + ' -MinOnMs ' + $MinOnMs + ' -MaxOnMs ' + $MaxOnMs + ' -WatchIntervalMs ' + $IntervalMs + ' -WatchMinMplMiB ' + $MinMplMiB + ' -WatchIdleMs ' + $IdleMs
  Start-Process -FilePath 'pwsh.exe' -ArgumentList $argLine -RedirectStandardOutput $script:GovOut -RedirectStandardError $script:GovErr -WindowStyle Hidden | Out-Null
  $sw = [Diagnostics.Stopwatch]::StartNew()
  while ($sw.ElapsedMilliseconds -lt $WaitMs) {
    $p = Get-GovernorPid
    if ($p -gt 0) {
      Start-FlushWatcherIfNeeded $p $IntervalMs $MinMplMiB $IdleMs | Out-Null
      return $p
    }
    Start-Sleep -Milliseconds 100
  }
  throw "Global E: write governor failed to start (see $script:GovErr)"
}

function Stop-Governor {
  Ensure-GovInfra
  $p = Get-GovernorPid
  if ($p -le 0) {
    if (Test-Path -LiteralPath $script:GovStop) { Remove-Item -LiteralPath $script:GovStop -Force -ErrorAction SilentlyContinue }
    $staleDead = Clear-StaleGovState ''
    $wDead = Stop-FlushWatcher
    return "NOT_RUNNING $staleDead $wDead"
  }
  [System.IO.File]::WriteAllText($script:GovStop, "PID=$p")
  $swStop = [Diagnostics.Stopwatch]::StartNew()
  while ((Test-GovPidAlive $p) -and $swStop.ElapsedMilliseconds -lt 6000) {
    Start-Sleep -Milliseconds 100
  }
  $graceful = -not (Test-GovPidAlive $p)
  if (-not $graceful) {
    Stop-Process -Id $p -Force -ErrorAction SilentlyContinue
    Start-Sleep -Milliseconds 1000
  }
  if ((Get-GovernorPid) -eq 0) { Release-GovLock $script:GovLock }
  if (Test-Path -LiteralPath $script:GovStop) {
    try {
      $stopRaw = [System.IO.File]::ReadAllText($script:GovStop)
      $stopPid = 0
      if ($stopRaw -match 'PID=(\d+)' -and [int]::TryParse($Matches[1], [ref]$stopPid) -and $stopPid -eq $p) {
        Remove-Item -LiteralPath $script:GovStop -Force -ErrorAction SilentlyContinue
      }
    } catch {}
  }
  $stale = Clear-StaleGovState ''
  $w = Stop-FlushWatcher
  return "STOPPED_PID=$p GRACEFUL=$graceful $stale $w"
}

function Get-GovStatus {
  $pidVal = Get-GovernorPid
  $watchPid = Get-WatcherPid
  $reg = @(Get-GovRegistrations)
  $line = if (Test-Path -LiteralPath $script:GovStatus) { [System.IO.File]::ReadAllText($script:GovStatus).Trim() } else { 'NO_STATUS' }
  "GOV_PID=$pidVal WATCH_PID=$watchPid ACTIVE_BUILDS=$(@($reg | Where-Object { $_.Alive }).Count) $line"
}

$govType = @'
using System;
using System.Runtime.InteropServices;

public static class GovNative {
    [StructLayout(LayoutKind.Sequential)]
    public struct FREEZE_INFO {
        public uint Flags;
        [MarshalAs(UnmanagedType.U1)] public byte Freeze;
        [MarshalAs(UnmanagedType.U1)] public byte Swap;
        public byte R1;
        public byte R2;
        public uint HighEdgeFilter;
        public uint LowEdgeFilter;
    }
    [DllImport("kernel32.dll", SetLastError = true)] static extern bool SetInformationJobObject(IntPtr h, int cls, ref FREEZE_INFO info, uint size);
    [DllImport("kernel32.dll", SetLastError = true)] static extern bool CloseHandle(IntPtr h);
    public static bool Freeze(long handle, bool freeze) {
        if (handle <= 0) return false;
        var fi = new FREEZE_INFO();
        fi.Flags = 1;
        fi.Freeze = (byte)(freeze ? 1 : 0);
        return SetInformationJobObject(new IntPtr(handle), 18, ref fi, 16);
    }
    public static void Close(long handle) {
        if (handle > 0) CloseHandle(new IntPtr(handle));
    }
}
'@
if (-not ('GovNative' -as [type])) { Add-Type -TypeDefinition $govType }

function Unfreeze-GovJob([string]$Slot) {
  $thawed = $false
  $regPath = Join-Path $script:GovRegDir "$Slot.reg"
  $regPid = 0
  $regJobH = 0L
  if (Test-Path -LiteralPath $regPath) {
    try {
      $raw = [System.IO.File]::ReadAllText($regPath)
      $pidTmp = 0
      $jhTmp = 0L
      if ($raw -match 'PID=(\d+)' -and [int]::TryParse($Matches[1], [ref]$pidTmp)) { $regPid = $pidTmp }
      if ($raw -match 'JOBH=(\d+)' -and [long]::TryParse($Matches[1], [ref]$jhTmp)) { $regJobH = $jhTmp }
    } catch {}
  }
  if ($regPid -gt 0 -and $regPid -eq $PID) {
    $jobFile = Join-Path $script:GovRoot "job-$Slot.txt"
    if (Test-Path -LiteralPath $jobFile) {
      try {
        $ownH = 0L
        if ([long]::TryParse(([System.IO.File]::ReadAllText($jobFile)).Trim(), [ref]$ownH) -and $ownH -gt 0) {
          $thawed = [bool][GovNative]::Freeze($ownH, $false)
        }
      } catch {}
    }
    if (-not $thawed) {
      try {
        $jobType = 'SlotPacedJob' -as [type]
        if ($jobType) {
          $activeField = $jobType.GetField('ActiveSlot')
          $thawMethod = $jobType.GetMethod('Thaw')
          if ($activeField -and $thawMethod -and [string]$activeField.GetValue($null) -eq $Slot) {
            $thawed = [bool]$thawMethod.Invoke($null, @())
          }
        }
      } catch {}
    }
  } elseif ($regJobH -gt 0 -and (Get-GovernorPid) -eq $PID) {
    try { $thawed = [bool][GovNative]::Freeze($regJobH, $false) } catch {}
  }
  $pausePath = Join-Path $script:GovRoot "pause-$Slot"
  if (Test-Path -LiteralPath $pausePath) { Remove-Item -LiteralPath $pausePath -Force -ErrorAction SilentlyContinue }
  return $thawed
}

function New-EDiskCounter {
  $instances = @(([System.Diagnostics.PerformanceCounterCategory]::new('PhysicalDisk')).GetInstanceNames())
  foreach ($name in @('1 E:', '1 e:')) {
    if ($instances -contains $name) {
      $pc = [System.Diagnostics.PerformanceCounter]::new('PhysicalDisk', 'Disk Write Bytes/sec', $name)
      $null = $pc.NextValue()
      return $pc
    }
  }
  $match = $instances | Where-Object { $_ -match '^.*\bE:$' } | Select-Object -First 1
  if (-not $match) { throw "PhysicalDisk E: instance not found in: $($instances -join ', ')" }
  $pc = [System.Diagnostics.PerformanceCounter]::new('PhysicalDisk', 'Disk Write Bytes/sec', $match)
  $null = $pc.NextValue()
  return $pc
}

function Write-GovTrace([string]$msg) {
  if ($script:GovTraceOn) { [System.IO.File]::AppendAllText((Join-Path $env:TEMP 'kilo\e-write-governor.trace'), "$([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()) $msg`n") }
}

function Run-GovernorLoop {
  $script:GovTraceOn = [bool]$Trace
  $samples = New-Object 'System.Collections.Generic.List[object]'
  Ensure-GovInfra
  $existing = Get-GovernorPid
  if ($existing -gt 0) { "ALREADY_RUNNING PID=$existing"; return }
  $lock = Take-GovLock 'governor.lock' 1000
  $pc = $null
  $frozenJobs = New-Object 'System.Collections.Generic.HashSet[long]'
  $onFraction = $InitialOnFraction
  $lastStatus = 0L
  $emptySince = 0L
  $cycleCount = 0
  $consecEmergency = 0
  $sw = [Diagnostics.Stopwatch]::StartNew()
  function Sample-E([long]$ms) {
    $e = 0.0
    try { $e = $pc.NextValue() / 1MB } catch {}
    if ($e -lt 0 -or $e -gt 100000) { $e = 0.0 }
    $samples.Add([pscustomobject]@{ T = $ms; V = $e })
    while ($samples.Count -gt 0 -and ($ms - $samples[0].T) -gt 3000) { $samples.RemoveAt(0) }
    $w300 = @($samples | Where-Object { $ms - $_.T -le 300 })
    $avg300 = if ($w300.Count -gt 0) { ($w300 | Measure-Object -Property V -Average).Average } else { $e }
    $avg2s = if ($samples.Count -gt 0) { ($samples | Measure-Object -Property V -Average).Average } else { $e }
    return [pscustomobject]@{ E = $e; Avg300 = $avg300; Avg2s = $avg2s }
  }
  try {
    if (Test-Path -LiteralPath $script:GovStop) { Remove-Item -LiteralPath $script:GovStop -Force -ErrorAction SilentlyContinue }
    $govStartedUnix = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
    $startupPurged = 0
    foreach ($r in @(Get-GovRegistrations)) {
      if ($r.Start -le 0 -or $r.Start -lt ($govStartedUnix - 2)) {
        $staleRegPath = Join-Path $script:GovRegDir "$($r.Slot).reg"
        if (Test-Path -LiteralPath $staleRegPath) { Remove-Item -LiteralPath $staleRegPath -Force -ErrorAction SilentlyContinue }
        $stalePausePath = Join-Path $script:GovRoot "pause-$($r.Slot)"
        if (Test-Path -LiteralPath $stalePausePath) { Remove-Item -LiteralPath $stalePausePath -Force -ErrorAction SilentlyContinue }
        $startupPurged++
      }
    }
    $pc = New-EDiskCounter
    $watchPid = Start-FlushWatcherIfNeeded $PID $WatchIntervalMs $WatchMinMplMiB $WatchIdleMs
    [System.IO.File]::WriteAllText($script:GovCsv, "t,e_mibs,avg300,avg2s,phase,on_ms,on_frac,jobs,frozen`n")
    "GOV_START PID=$PID WATCH_PID=$watchPid STALE_PURGED=$startupPurged FLUSH_INTERVAL_MS=$WatchIntervalMs FLUSH_MIN_MPL_MIB=$WatchMinMplMiB BUDGET_MIBS=$BudgetMiBs BURST_MIBS=$BurstMiBs SAMPLE_MS=$SampleMs CYCLE_MS=$CycleMs INITIAL_ON_FRAC=$InitialOnFraction"
    while ($true) {
      if (Test-GovStopRequested) { "GOV_STOP_REQUESTED PID=$PID CYCLES=$cycleCount"; break }
      $ms = $sw.ElapsedMilliseconds
      $s = Sample-E $ms
      $regs = @(Get-GovRegistrations | Where-Object { $_.Alive })
      $jobs = @($regs | Where-Object { $_.JobHandle -gt 0 } | ForEach-Object { [long]$_.JobHandle })
      foreach ($h in @($frozenJobs)) {
        if ($jobs -notcontains $h) { [void]$frozenJobs.Remove($h); [GovNative]::Close($h) }
      }
      if ($jobs.Count -eq 0) {
        if ($emptySince -le 0) { $emptySince = $ms }
        foreach ($h in @($frozenJobs)) { [GovNative]::Close($h) }
        $frozenJobs.Clear()
        if ($emptySince -ge $IdleExitMs) { "GOV_IDLE_EXIT MS=$ms CYCLES=$cycleCount"; break }
        $rem = $SampleMs - ($sw.ElapsedMilliseconds - $ms)
        if ($rem -gt 0) { Start-Sleep -Milliseconds $rem }
        continue
      }
      $emptySince = 0L
      $step = [math]::Max(0.0005, 0.04 * $CycleMs / 400.0)
      $emergency = ($s.E -gt $BurstMiBs) -or ($s.Avg2s -gt $BudgetMiBs)
      if ($emergency) {
        $consecEmergency++
        $onFraction = [math]::Max(0.015, $onFraction - $step)
      } else {
        $consecEmergency = 0
        if ($s.Avg2s -lt ($BudgetMiBs * 0.8)) { $onFraction = [math]::Min(1.0, $onFraction + ($step * 0.5)) }
      }
      if ($s.E -gt $BurstMiBs) { $onFraction = [math]::Max(0.015, $onFraction - $step) }
      $onMs = if ($emergency -and $consecEmergency -lt 3) { 0 } else { [math]::Max($MinOnMs, [math]::Min($MaxOnMs, [int][math]::Round($CycleMs * $onFraction))) }
      $cycleStart = $sw.ElapsedMilliseconds
      Write-GovTrace "CYCLE $cycleCount ON=$onMs FRAC=$([math]::Round($onFraction,4)) JOBS=$($jobs.Count)"
      foreach ($h in @($frozenJobs)) { [GovNative]::Freeze($h, $false) | Out-Null }
      $frozenJobs.Clear()
      foreach ($f in (Get-ChildItem -LiteralPath $script:GovRoot -Filter 'pause-*' -File -ErrorAction SilentlyContinue)) {
        Remove-Item -LiteralPath $f.FullName -Force -ErrorAction SilentlyContinue
      }
      [System.IO.File]::AppendAllText($script:GovCsv, "$([math]::Round($cycleStart / 1000.0,3)),$([math]::Round($s.E,5)),$([math]::Round($s.Avg300,5)),$([math]::Round($s.Avg2s,5)),ON,$onMs,$([math]::Round($onFraction,4)),$($jobs.Count),0`n")
      if ($onMs -gt 0) {
        $onEnd = $cycleStart + $onMs
        $nextOnSample = $sw.ElapsedMilliseconds + $SampleMs
        while ($sw.ElapsedMilliseconds -lt $onEnd) {
          $sl = [math]::Min($SampleMs, $onEnd - $sw.ElapsedMilliseconds)
          if ($sl -gt 0) { Start-Sleep -Milliseconds $sl }
          if ($sw.ElapsedMilliseconds -ge $nextOnSample) { $null = Sample-E $sw.ElapsedMilliseconds; $nextOnSample = $sw.ElapsedMilliseconds + $SampleMs }
        }
        $regs2 = @(Get-GovRegistrations | Where-Object { $_.Alive })
        $jobs2 = @($regs2 | Where-Object { $_.JobHandle -gt 0 } | ForEach-Object { [long]$_.JobHandle })
        foreach ($h in $jobs2) {
          if ([GovNative]::Freeze($h, $true)) { [void]$frozenJobs.Add($h) }
        }
        foreach ($r in $regs2) {
          [System.IO.File]::WriteAllText((Join-Path $script:GovRoot "pause-$($r.Slot)"), "PID=$PID")
        }
      } else {
        foreach ($h in $jobs) {
          if ([GovNative]::Freeze($h, $true)) { [void]$frozenJobs.Add($h) }
        }
        foreach ($r in $regs) {
          [System.IO.File]::WriteAllText((Join-Path $script:GovRoot "pause-$($r.Slot)"), "PID=$PID")
        }
      }
      $offEnd = $cycleStart + $CycleMs
      $s2 = $s
      while ($sw.ElapsedMilliseconds -lt $offEnd) {
        $t = $sw.ElapsedMilliseconds
        $s2 = Sample-E $t
        [System.IO.File]::AppendAllText($script:GovCsv, "$([math]::Round($t / 1000.0,3)),$([math]::Round($s2.E,5)),$([math]::Round($s2.Avg300,5)),$([math]::Round($s2.Avg2s,5)),OFF,$onMs,$([math]::Round($onFraction,4)),$($jobs.Count),$($frozenJobs.Count)`n")
        $rem = [math]::Min($SampleMs, $offEnd - $sw.ElapsedMilliseconds)
        if ($rem -gt 0) { Start-Sleep -Milliseconds $rem }
      }
      $cycleCount++
      $now = $sw.ElapsedMilliseconds
      if ($now - $lastStatus -ge 1000) {
        $lastStatus = $now
        $statusLine = "STATE=OFF E=$([math]::Round($s2.E,3)) AVG300=$([math]::Round($s2.Avg300,3)) AVG2S=$([math]::Round($s2.Avg2s,3)) ON_FRAC=$([math]::Round($onFraction,4)) ON_MS=$onMs JOBS=$($jobs.Count) FROZEN=$($frozenJobs.Count) CYCLES=$cycleCount BUDGET=$BudgetMiBs BURST=$BurstMiBs"
        [System.IO.File]::WriteAllText($script:GovStatus, $statusLine)
      }
    }
  } finally {
    $thawHandles = New-Object 'System.Collections.Generic.HashSet[long]'
    foreach ($h in @($frozenJobs)) {
      try { [GovNative]::Freeze($h, $false) | Out-Null } catch {}
      [void]$thawHandles.Add([long]$h)
    }
    try {
      foreach ($r in @(Get-GovRegistrations)) {
        if ($r.JobHandle -gt 0 -and -not $thawHandles.Contains([long]$r.JobHandle)) {
          try { [GovNative]::Freeze($r.JobHandle, $false) | Out-Null } catch {}
          [void]$thawHandles.Add([long]$r.JobHandle)
        }
      }
    } catch {}
    foreach ($h in @($thawHandles)) { try { [GovNative]::Close($h) } catch {} }
    $frozenJobs.Clear()
    foreach ($f in (Get-ChildItem -LiteralPath $script:GovRoot -Filter 'pause-*' -File -ErrorAction SilentlyContinue)) {
      Remove-Item -LiteralPath $f.FullName -Force -ErrorAction SilentlyContinue
    }
    try {
      if (Test-Path -LiteralPath $script:GovStop) {
        $exitStopRaw = [System.IO.File]::ReadAllText($script:GovStop)
        $exitStopPid = 0
        if ($exitStopRaw -match 'PID=(\d+)' -and [int]::TryParse($Matches[1], [ref]$exitStopPid) -and $exitStopPid -eq $PID) {
          Remove-Item -LiteralPath $script:GovStop -Force -ErrorAction SilentlyContinue
        }
      }
    } catch {}
    try { [System.IO.File]::WriteAllText($script:GovStatus, "STATE=EXITED FROZEN=0 CYCLES=$cycleCount") } catch {}
    if ($pc) { $pc.Dispose() }
    try { Stop-FlushWatcher | Out-Null } catch {}
    Release-GovLock $script:GovLock
  }
}

if ($MyInvocation.InvocationName -ne '.') {
  if ($ResumeAll) {
    $n = @(Get-GovRegistrations | Where-Object { $_.Alive }).Count
    if ((Get-GovernorPid) -gt 0) {
      $resumeStop = Stop-Governor
      "RESUMED_TREES=$n GOV_STOPPED=1 $resumeStop"
    } else {
      $resumeStale = Clear-StaleGovState ''
      "RESUMED_TREES=$n GOV_DEAD=1 $resumeStale"
    }
  } elseif ($ClearStale) {
    Clear-StaleGovState ''
  } elseif ($StopGovernor) {
    Stop-Governor
  } elseif ($Status) {
    Get-GovStatus
  } elseif ($StartGovernor) {
    Run-GovernorLoop
  } else {
    Get-GovStatus
  }
}

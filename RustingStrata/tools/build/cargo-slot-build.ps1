param(
  [string]$Slot = '',
  [switch]$Auto,
  [double]$TotalCapMiBs = 2.25,
  [double]$MaxSlotCapMiBs = 0.75,
  [double]$FloorMiBs = 0.75,
  [double]$SccacheCapMiBs = 0.75,
  [int]$Jobs = 4,
  [switch]$TouchBuildRs,
  [switch]$BackgroundCode,
  [switch]$Test,
  [switch]$Check,
  [switch]$Promote,
  [switch]$LegacyIoCap,
  [switch]$NoGovernor,
  [double]$GovBudgetMiBs = 1.8,
  [double]$GovBurstMiBs = 8.0,
  [int]$GovSampleMs = 50,
  [int]$GovCycleMs = 100,
  [int]$GovMinOnMs = 3,
  [int]$GovMaxOnMs = 80,
  [int]$GovHangSec = 60,
  [int]$WatchIntervalMs = 35,
  [int]$WatchIdleMs = 80,
  [double]$WatchMinMplMiB = 0,
  [int]$PreQuietWaitSec = 10,
  [string]$GuardReplayCsv = '',
  [int]$GuardMinSamples = 30,
  [Alias('Args')]
  [string[]]$CargoArgs = @()
)
$ErrorActionPreference = 'Stop'
$guardEval = {
  param([double[]]$Raw, [double[]]$Ext, [double[]]$Busy, [int]$MinSamples = 30)
  $n = $Raw.Count
  $extMean = if ($Ext.Count -gt 0) { ($Ext | Measure-Object -Average).Average } else { 0.0 }
  $a = @()
  for ($i = 0; $i -lt $n; $i++) {
    $e = if ($i -lt $Ext.Count) { $Ext[$i] } else { 0.0 }
    $a += [math]::Max(0.0, $Raw[$i] - $e)
  }
  if ($n -eq 0) { return @{ Line = 'UNAVAILABLE samples=0 VERDICT=PASS'; Storm = $false; Verdict = 'PASS' } }
  $mean = ($a | Measure-Object -Average).Average
  $max = ($a | Measure-Object -Maximum).Maximum
  $max300 = $max; $max2s = $mean
  for ($i = 2; $i -lt $n; $i++) { $v = ($a[$i] + $a[$i-1] + $a[$i-2]) / 3.0; if ($v -gt $max300) { $max300 = $v } }
  for ($i = 19; $i -lt $n; $i++) { $s = 0.0; for ($j = $i-19; $j -le $i; $j++) { $s += $a[$j] }; $v = $s / 20.0; if ($v -gt $max2s) { $max2s = $v } }
  $physMean = ($Raw | Measure-Object -Average).Average
  $physMax2s = $physMean
  for ($i = 19; $i -lt $n; $i++) { $s = 0.0; for ($j = $i-19; $j -le $i; $j++) { $s += $Raw[$j] }; $v = $s / 20.0; if ($v -gt $physMax2s) { $physMax2s = $v } }
  $busyMean = -1.0; $busyMax2s = -1.0
  if ($Busy.Count -ge $n) {
    $busyMean = ($Busy | Measure-Object -Average).Average
    $busyMax2s = $Busy[0]
    for ($i = 19; $i -lt $n; $i++) { $s = 0.0; for ($j = $i-19; $j -le $i; $j++) { $s += $Busy[$j] }; $v = $s / 20.0; if ($v -gt $busyMax2s) { $busyMax2s = $v } }
  }
  $enough = ($n -ge $MinSamples)
  $storm = $enough -and (($physMax2s -ge 100.0) -or (($physMean -ge 50.0) -and ($busyMean -ge 40.0)) -or (($busyMax2s -ge 95.0) -and ($physMax2s -ge 30.0)))
  $warn = ($mean -ge 1.0) -or ($max2s -ge 10.0)
  $verdict = if ($storm) { 'STORM' } elseif ($warn) { 'WARN' } else { 'PASS' }
  $line = 'mean={0:F3} max={1:F3} 300ms={2:F3} 2s={3:F3} raw_mean={4:F3} raw_2s={5:F3} ext_mean={6:F3} busy_mean={7:F1} busy_2s={8:F1} samples={9} VERDICT={10}' -f $mean,$max,$max300,$max2s,$physMean,$physMax2s,$extMean,$busyMean,$busyMax2s,$n,$verdict
  return @{ Line = $line; Storm = $storm; Verdict = $verdict }
}
if ($GuardReplayCsv) {
  if (-not (Test-Path -LiteralPath $GuardReplayCsv)) { throw "Missing replay CSV: $GuardReplayCsv" }
  $rraw = @(); $rext = @(); $rbusy = @()
  $hdr = Get-Content -LiteralPath $GuardReplayCsv -TotalCount 1
  if ($hdr -match 'C_MIBS') {
    foreach ($row in (Import-Csv -LiteralPath $GuardReplayCsv | Select-Object -Skip 2)) { $rraw += [double]$row.C_MIBS }
  } else {
    foreach ($line in (Get-Content -LiteralPath $GuardReplayCsv | Select-Object -Skip 2)) {
      if ($line -match '^LIVE_STORM=') { continue }
      $parts = $line -split ','
      if ($parts.Count -ge 1) {
        $rraw += [double]$parts[0]
        if ($parts.Count -ge 2) { $rext += [double]$parts[1] }
        if ($parts.Count -ge 3) { $rbusy += [double]$parts[2] }
      }
    }
  }
  $g = & $guardEval -Raw ([double[]]$rraw) -Ext ([double[]]$rext) -Busy ([double[]]$rbusy) -MinSamples $GuardMinSamples
  "GUARD_REPLAY_CSV=$GuardReplayCsv $($g.Line)"
  return
}
$repo = 'C:\Users\mmeadow\Documents\Kaleidoscope quant\RustingStrata'
$canonical = 'E:\cargo-target\rustingstrata'
$leaseScript = Join-Path $PSScriptRoot 'build-slot-lease.ps1'
$govScript = Join-Path $PSScriptRoot 'e-write-governor.ps1'
. $leaseScript
. $govScript
if (-not $Slot) { $Slot = if ($env:RUSTINGSTRATA_SLOT) { $env:RUSTINGSTRATA_SLOT } else { '' } }
if ($TotalCapMiBs -le 0 -or $TotalCapMiBs -gt 8) { throw 'TotalCapMiBs must be in (0, 8]' }
if ($MaxSlotCapMiBs -le 0 -or $MaxSlotCapMiBs -gt 8) { throw 'MaxSlotCapMiBs must be in (0, 8]' }
if ($FloorMiBs -le 0 -or $FloorMiBs -gt $MaxSlotCapMiBs) { throw 'FloorMiBs must be in (0, MaxSlotCapMiBs]' }
if ($GovHangSec -lt 5 -or $GovHangSec -gt 600) { throw 'GovHangSec must be in [5, 600]' }
$cmdList = @($CargoArgs)
if ($cmdList.Count -eq 0) { $cmdList = @($args) }
$cmdList = @($cmdList | ForEach-Object { $_.ToString() })
$toolchain = '+1.95.0'
$sub = if ($Test) { 'test' } elseif ($Check) { 'check' } else { 'build' }
if ($cmdList.Count -gt 0 -and $cmdList[0] -eq 'cargo') { $cmdList = @($cmdList | Select-Object -Skip 1) }
if ($cmdList.Count -gt 0 -and $cmdList[0] -like '+*') { $toolchain = $cmdList[0]; $cmdList = @($cmdList | Select-Object -Skip 1) }
if ($toolchain -ne '+1.95.0') { throw "Toolchain '$toolchain' rejected; always use +1.95.0" }
if ($cmdList.Count -gt 0 -and $cmdList[0] -in @('build','test','check')) { $sub = $cmdList[0]; $cmdList = @($cmdList | Select-Object -Skip 1) }
$testSel = @('--lib','--bin','--bins','--test','--tests','--bench','--benches','--example','--examples','--all-targets')
if ($sub -eq 'test' -and -not ($cmdList | Where-Object { $_ -in $testSel })) { $cmdList = @('--lib') + $cmdList }
if ($sub -eq 'check' -and -not ($cmdList | Where-Object { $_ -in $testSel })) { $cmdList = @('--lib') + $cmdList }
if ($sub -eq 'build' -and $cmdList.Count -eq 0) { $cmdList = @('--release','--bins') }
$cargoCmd = @($toolchain, $sub) + $cmdList
if ($TargetDirCheck = ($cmdList | Where-Object { $_ -match '^[Cc]:\\' })) { throw "C: paths rejected by the C: write-storm guardrail: $TargetDirCheck" }
if ($cmdList -contains '--target-dir') { throw '--target-dir is forbidden; slot target dirs are managed by build-slot-lease.ps1' }
if (-not $Slot) { $Slot = if ($env:RUSTINGSTRATA_SLOT) { $env:RUSTINGSTRATA_SLOT } else { '' } }
$autoLease = ($Auto -or -not $Slot)
$code = @'
using System;
using System.Text;
using System.Runtime.InteropServices;
public static class SlotPacedJob {
    [StructLayout(LayoutKind.Sequential, CharSet=CharSet.Unicode)]
    public struct INFO {
        public long MaxIops;
        public long MaxBandwidth;
        public long ReservationIops;
        public IntPtr VolumeName;
        public uint BaseIoSize;
        public uint ControlFlags;
    }
    [StructLayout(LayoutKind.Sequential)]
    public struct STARTUPINFO { public uint cb; public IntPtr lpReserved; public IntPtr lpDesktop; public IntPtr lpTitle; public uint dwX; public uint dwY; public uint dwXSize; public uint dwYSize; public uint dwXCountChars; public uint dwYCountChars; public uint dwFillAttribute; public uint dwFlags; public short wShowWindow; public short cbReserved2; public IntPtr lpReserved2; public IntPtr hStdInput; public IntPtr hStdOutput; public IntPtr hStdError; }
    [StructLayout(LayoutKind.Sequential)]
    public struct PROCESS_INFORMATION { public IntPtr hProcess; public IntPtr hThread; public uint dwProcessId; public uint dwThreadId; }
    [StructLayout(LayoutKind.Sequential)]
    public struct FREEZE_INFO { public uint Flags; public byte Freeze; public byte Swap; public byte R1; public byte R2; public uint HighEdgeFilter; public uint LowEdgeFilter; }
    public static long JobHandle;
    public static int RootPid;
    public static string ActiveSlot = "";
    [DllImport("kernel32.dll", SetLastError=true)] static extern IntPtr CreateJobObject(IntPtr a, string b);
    [DllImport("kernel32.dll", SetLastError=true)] static extern bool AssignProcessToJobObject(IntPtr h, IntPtr p);
    [DllImport("kernel32.dll", SetLastError=true)] static extern bool SetIoRateControlInformationJobObject(IntPtr h, ref INFO i);
    [DllImport("kernel32.dll", SetLastError=true)] static extern bool SetInformationJobObject(IntPtr h, int cls, ref FREEZE_INFO i, uint len);
    [DllImport("kernel32.dll", SetLastError=true, CharSet=CharSet.Unicode)] static extern bool CreateProcess(string app, string cmd, IntPtr pa, IntPtr ta, bool inh, uint flags, IntPtr env, string dir, ref STARTUPINFO si, out PROCESS_INFORMATION pi);
    [DllImport("kernel32.dll", SetLastError=true)] static extern uint ResumeThread(IntPtr h);
    [DllImport("kernel32.dll", SetLastError=true)] static extern uint WaitForSingleObject(IntPtr h, uint ms);
    [DllImport("kernel32.dll", SetLastError=true)] static extern bool TerminateJobObject(IntPtr h, uint code);
    [DllImport("kernel32.dll", SetLastError=true)] static extern bool GetExitCodeProcess(IntPtr h, out uint code);
    [DllImport("kernel32.dll", SetLastError=true)] static extern bool CloseHandle(IntPtr h);
    [DllImport("kernel32.dll", SetLastError=true, CharSet=CharSet.Unicode)] static extern uint QueryDosDevice(string dev, StringBuilder buf, uint max);
    [DllImport("kernel32.dll", SetLastError=true)] static extern IntPtr GetCurrentProcess();
    [DllImport("kernel32.dll", SetLastError=true)] static extern IntPtr OpenProcess(uint access, bool inherit, uint pid);
    [DllImport("kernel32.dll", SetLastError=true)] static extern bool DuplicateHandle(IntPtr srcProc, IntPtr srcHandle, IntPtr dstProc, out IntPtr dstHandle, uint access, bool inherit, uint options);
    static IntPtr EVolumePtr() {
        StringBuilder sb = new StringBuilder(512);
        return QueryDosDevice("E:", sb, 512) > 0 ? Marshal.StringToHGlobalUni(sb.ToString()) : IntPtr.Zero;
    }
    static long DupTo(int targetPid, IntPtr h) {
        IntPtr tp = OpenProcess(0x0040, false, (uint)targetPid);
        if (tp == IntPtr.Zero) return 0;
        IntPtr dh;
        bool ok = DuplicateHandle(GetCurrentProcess(), h, tp, out dh, 0x1FFFFF, false, 0);
        CloseHandle(tp);
        return ok ? dh.ToInt64() : 0;
    }
    static void WriteReg(string path, string payload) {
        string tmp = path + ".tmp";
        System.IO.File.WriteAllText(tmp, payload);
        System.IO.File.Move(tmp, path, true);
    }
    static bool FreezeJob(IntPtr h, bool freeze) {
        if (h == IntPtr.Zero) return false;
        FREEZE_INFO fi = new FREEZE_INFO(); fi.Flags = 1; fi.Freeze = (byte)(freeze ? 1 : 0);
        return SetInformationJobObject(h, 18, ref fi, 16);
    }
    public static bool Thaw() {
        if (JobHandle <= 0) return false;
        return FreezeJob(new IntPtr(JobHandle), false);
    }
    static bool IsAlive(int pid) {
        if (pid <= 0) return false;
        IntPtr p = OpenProcess(0x1000, false, (uint)pid);
        if (p == IntPtr.Zero) return false;
        uint code = 0;
        bool ok = GetExitCodeProcess(p, out code);
        CloseHandle(p);
        return ok && code == 259;
    }
    static void AppendHangLog(string govRoot, string slot, string line) {
        if (String.IsNullOrEmpty(govRoot)) return;
        try { System.IO.File.AppendAllText(System.IO.Path.Combine(govRoot, "hang-" + slot + ".log"), line + "\n"); } catch {}
    }
    static void ThawAndClean(IntPtr h, string govRoot, string slot, string regPath, int deadGovPid) {
        try { FreezeJob(h, false); } catch {}
        if (String.IsNullOrEmpty(govRoot)) return;
        try { string pf = System.IO.Path.Combine(govRoot, "pause-" + slot); if (System.IO.File.Exists(pf)) System.IO.File.Delete(pf); } catch {}
        try { if (!String.IsNullOrEmpty(regPath) && System.IO.File.Exists(regPath)) System.IO.File.Delete(regPath); } catch {}
        try {
            string lf = System.IO.Path.Combine(govRoot, "governor.lock");
            if (System.IO.File.Exists(lf)) {
                string raw = System.IO.File.ReadAllText(lf);
                if (raw.Trim() == "PID=" + deadGovPid) System.IO.File.Delete(lf);
            }
        } catch {}
    }
    public static string Run(string app, string cmd, string workdir, long bps, int govPid, string regPath, int rootPid, string slot, string targetDir, string stormFlag, int hangSec) {
        IntPtr h = CreateJobObject(IntPtr.Zero, null);
        if (h == IntPtr.Zero) return "JOB_CREATE_ERR=" + Marshal.GetLastWin32Error();
        JobHandle = h.ToInt64();
        ActiveSlot = slot;
        RootPid = rootPid;
        string govRoot = (!String.IsNullOrEmpty(regPath) && System.IO.Path.GetDirectoryName(System.IO.Path.GetDirectoryName(regPath)) != null) ? System.IO.Path.GetDirectoryName(System.IO.Path.GetDirectoryName(regPath)) : "";
        string jobFile = String.IsNullOrEmpty(govRoot) ? "" : System.IO.Path.Combine(govRoot, "job-" + slot + ".txt");
        if (bps > 0) {
            INFO i = new INFO { MaxIops=0, MaxBandwidth=bps, ReservationIops=0, VolumeName=EVolumePtr(), BaseIoSize=0, ControlFlags=1 };
            if (!SetIoRateControlInformationJobObject(h, ref i)) return "SET_BW_ERR=" + Marshal.GetLastWin32Error();
        }
        STARTUPINFO si = new STARTUPINFO(); si.cb = (uint)Marshal.SizeOf(typeof(STARTUPINFO));
        PROCESS_INFORMATION pi;
        if (!CreateProcess(app, cmd, IntPtr.Zero, IntPtr.Zero, false, 0x00000004, IntPtr.Zero, workdir, ref si, out pi))
            return "CREATE_ERR=" + Marshal.GetLastWin32Error();
        bool a = AssignProcessToJobObject(h, pi.hProcess);
        if (!String.IsNullOrEmpty(jobFile)) { try { WriteReg(jobFile, h.ToInt64().ToString()); } catch {} }
        if (govPid > 0) {
            long dup = DupTo(govPid, h);
            WriteReg(regPath, "PID=" + rootPid + ";SLOT=" + slot + ";TARGET=" + targetDir + ";JOBH=" + dup + ";START=" + DateTimeOffset.UtcNow.ToUnixTimeSeconds());
        }
        ResumeThread(pi.hThread);
        bool aborted = false;
        bool govDeadThawed = false;
        bool hangRecovered = false;
        int loopIter = 0;
        int capturedGovPid = govPid;
        while (WaitForSingleObject(pi.hProcess, 200) == 0x00000102) {
            loopIter++;
            if (!String.IsNullOrEmpty(stormFlag) && System.IO.File.Exists(stormFlag)) {
                aborted = true;
                TerminateJobObject(h, 1);
                break;
            }
            if ((loopIter % 5) == 0 && capturedGovPid > 0 && !IsAlive(capturedGovPid)) {
                ThawAndClean(h, govRoot, slot, regPath, capturedGovPid);
                AppendHangLog(govRoot, slot, "GOV_DEAD_THawED SLOT=" + slot + " GOV_PID=" + capturedGovPid + " T=" + DateTimeOffset.UtcNow.ToUnixTimeSeconds());
                govDeadThawed = true;
                capturedGovPid = 0;
            } else if ((loopIter % 5) == 0 && hangSec > 0 && !String.IsNullOrEmpty(govRoot) && !hangRecovered) {
                try {
                    string pf = System.IO.Path.Combine(govRoot, "pause-" + slot);
                    if (System.IO.File.Exists(pf)) {
                        DateTime lw1 = System.IO.File.GetLastWriteTimeUtc(pf);
                        if (lw1.Year >= 2000) {
                            double ageSec = (DateTime.UtcNow - lw1).TotalSeconds;
                            if (ageSec >= (hangSec * 2) && System.IO.File.Exists(pf)) {
                                DateTime lw2 = System.IO.File.GetLastWriteTimeUtc(pf);
                                if (lw2 == lw1) {
                                    ThawAndClean(h, govRoot, slot, regPath, -1);
                                    AppendHangLog(govRoot, slot, "GOV_HANG_RECOVERED SLOT=" + slot + " AGE_S=" + ageSec.ToString("F1") + " SOURCE=CSHARP_PAUSE_AGE T=" + DateTimeOffset.UtcNow.ToUnixTimeSeconds());
                                    hangRecovered = true;
                                }
                            }
                        }
                    }
                } catch {}
            }
        }
        uint rc = 0; GetExitCodeProcess(pi.hProcess, out rc);
        JobHandle = 0;
        ActiveSlot = "";
        RootPid = 0;
        try { if (!String.IsNullOrEmpty(jobFile) && System.IO.File.Exists(jobFile)) System.IO.File.Delete(jobFile); } catch {}
        CloseHandle(pi.hThread); CloseHandle(pi.hProcess); CloseHandle(h);
        return "ASSIGN=" + a + " EXIT=" + rc + (aborted ? " ABORT=STORM" : "") + (govDeadThawed ? " GOV_DEAD_THawED=1" : "") + (hangRecovered ? " GOV_HANG_RECOVERED=1" : "");
    }
}
'@
if (-not ('SlotPacedJob' -as [type])) { Add-Type -TypeDefinition $code }
$swQuiet = [Diagnostics.Stopwatch]::StartNew()
$preQuiet = $false
while (-not $preQuiet -and $swQuiet.Elapsed.TotalSeconds -lt $PreQuietWaitSec) {
  $cInstQ = @(([System.Diagnostics.PerformanceCounterCategory]::new('PhysicalDisk')).GetInstanceNames()) | Where-Object { $_ -match '(?i)\bc:$' } | Select-Object -First 1
  $qp = [System.Diagnostics.PerformanceCounter]::new('PhysicalDisk','Disk Write Bytes/sec',$cInstQ)
  $qb = [System.Diagnostics.PerformanceCounter]::new('PhysicalDisk','% Disk Time',$cInstQ)
  $null = $qp.NextValue(); $null = $qb.NextValue()
  $qr = @(); $qbusy = @()
  for ($i = 0; $i -lt 20; $i++) {
    Start-Sleep -Milliseconds 100
    $v = $qp.NextValue() / 1MB; $b = $qb.NextValue()
    if ($v -lt 0 -or $v -gt 100000) { $v = 0 }
    if ($b -lt 0 -or $b -gt 100) { $b = 0 }
    $qr += [double]$v; $qbusy += [double]$b
  }
  $qp.Dispose(); $qb.Dispose()
  $qres = & $guardEval -Raw ([double[]]$qr) -Ext ([double[]]@()) -Busy ([double[]]$qbusy) -MinSamples 20
  if (-not $qres.Storm) {
    $preQuiet = $true
    "PREBUILD_C_QUIET=OK $($qres.Line) WAIT_S=$([math]::Round($swQuiet.Elapsed.TotalSeconds,1))"
  } else {
    "PREBUILD_C_QUIET=SATURATED $($qres.Line)"
  }
}
if (-not $preQuiet) { throw "C: saturated before build on slot $Slot; refusing to launch" }
$lease = if ($autoLease) { New-AnySlotLease $PID $TotalCapMiBs $MaxSlotCapMiBs $FloorMiBs } else { New-SlotLease $Slot $PID $TotalCapMiBs $MaxSlotCapMiBs $FloorMiBs }
$Slot = $lease.Slot
$CapMiBs = Get-SlotCap $TotalCapMiBs $MaxSlotCapMiBs $FloorMiBs $lease.ActiveCount
$TargetDir = $lease.TargetDir
$useGov = -not $NoGovernor
$govPid = 0
$sentinelJob = $null
$sentinelStop = ''
$regPath = ''
$govRootDir = Join-Path $env:TEMP 'kilo\build-slots\gov'
$hangLogPath = Join-Path $govRootDir "hang-$Slot.log"
$jobHandlePath = Join-Path $govRootDir "job-$Slot.txt"
foreach ($staleSlotFile in @($hangLogPath, $jobHandlePath)) {
  if (Test-Path -LiteralPath $staleSlotFile) { Remove-Item -LiteralPath $staleSlotFile -Force -ErrorAction SilentlyContinue }
}
$staleClearBefore = Clear-StaleGovState $Slot
"STALE_GOV_CLEAR_BEFORE $staleClearBefore SLOT=$Slot"
$govHangSecEff = [int][math]::Max($GovHangSec, [math]::Ceiling($GovCycleMs / 1000.0 * 5))
if ($useGov) {
  $govPid = Start-GovernorIfNeeded $GovBudgetMiBs $GovBurstMiBs 5000 $WatchIntervalMs $WatchMinMplMiB $GovSampleMs $GovCycleMs $GovMinOnMs $GovMaxOnMs $WatchIdleMs
  $staleClearAfter = Clear-StaleGovState $Slot
  "STALE_GOV_CLEAR_AFTER $staleClearAfter SLOT=$Slot GOV_PID=$govPid"
  $regPath = Join-Path $env:TEMP "kilo\build-slots\gov\reg\$Slot.reg"
  $sentinelStop = Join-Path $env:TEMP "kilo\build-slots\gov\sentinel-$Slot.stop"
  if (Test-Path -LiteralPath $sentinelStop) { Remove-Item -LiteralPath $sentinelStop -Force }
  $sentinelJob = Start-ThreadJob -ScriptBlock {
    param($slotName, $s, $rootPid, $hangSec, $hangLog, $govScriptPath)
    . $govScriptPath
    function Get-DescCpu([int]$root) {
      $allProcs = @(Get-CimInstance Win32_Process -ErrorAction SilentlyContinue)
      $children = @{}
      foreach ($procEntry in $allProcs) {
        $par = 0
        try { $par = [int]$procEntry.ParentProcessId } catch {}
        if (-not $children.ContainsKey($par)) { $children[$par] = @() }
        $children[$par] += $procEntry
      }
      $sum = 0L
      $queue = New-Object 'System.Collections.Generic.Queue[int]'
      $seen = New-Object 'System.Collections.Generic.HashSet[int]'
      if ($children.ContainsKey($root)) {
        foreach ($childProc in @($children[$root])) {
          $childPid = 0
          try { $childPid = [int]$childProc.ProcessId } catch {}
          if ($childPid -gt 0 -and $seen.Add($childPid)) {
            $queue.Enqueue($childPid)
            try { $sum += [long]$childProc.KernelModeTime + [long]$childProc.UserModeTime } catch {}
          }
        }
      }
      while ($queue.Count -gt 0) {
        $curPid = $queue.Dequeue()
        if ($children.ContainsKey($curPid)) {
          foreach ($childProc in @($children[$curPid])) {
            $childPid = 0
            try { $childPid = [int]$childProc.ProcessId } catch {}
            if ($childPid -gt 0 -and $seen.Add($childPid)) {
              $queue.Enqueue($childPid)
              try { $sum += [long]$childProc.KernelModeTime + [long]$childProc.UserModeTime } catch {}
            }
          }
        }
      }
      return $sum
    }
    $govRootLocal = Join-Path $env:TEMP 'kilo\build-slots\gov'
    $pausePathLocal = Join-Path $govRootLocal "pause-$slotName"
    $regPathLocal = Join-Path $govRootLocal "reg\$slotName.reg"
    $deadLogged = $false
    $iter = 0
    $prevCpu = $null
    $cpuProgress = 0L
    while (-not (Test-Path -LiteralPath $s)) {
      $iter++
      try {
        $govNowLocal = Get-GovernorPid
        if ($govNowLocal -eq 0) {
          $hadPauseLocal = Test-Path -LiteralPath $pausePathLocal
          $thawedLocal = Unfreeze-GovJob $slotName
          if (Test-Path -LiteralPath $pausePathLocal) { Remove-Item -LiteralPath $pausePathLocal -Force -ErrorAction SilentlyContinue }
          if (Test-Path -LiteralPath $regPathLocal) {
            try {
              $regRawLocal = [System.IO.File]::ReadAllText($regPathLocal)
              if ($regRawLocal -match 'PID=(\d+)' -and [int]$Matches[1] -eq $rootPid) {
                Remove-Item -LiteralPath $regPathLocal -Force -ErrorAction SilentlyContinue
              }
            } catch {}
          }
          if ($hadPauseLocal -and -not $deadLogged) {
            try { [System.IO.File]::AppendAllText($hangLog, "GOV_DEAD_THawED SLOT=$slotName THAWED=$thawedLocal T=$([DateTimeOffset]::UtcNow.ToUnixTimeSeconds())`n") } catch {}
            $deadLogged = $true
          }
          $prevCpu = $null
          $cpuProgress = 0L
        } elseif (Test-Path -LiteralPath $pausePathLocal) {
          if (($iter % 4) -eq 0) {
            $cpuNowLocal = Get-DescCpu $rootPid
            if ($null -ne $cpuNowLocal -and $null -ne $prevCpu) {
              $cpuDeltaLocal = [long]$cpuNowLocal - [long]$prevCpu
              if ($cpuDeltaLocal -gt 0) { $cpuProgress += $cpuDeltaLocal }
            }
            if ($null -ne $cpuNowLocal) { $prevCpu = $cpuNowLocal }
            $pauseItemLocal = Get-Item -LiteralPath $pausePathLocal -ErrorAction SilentlyContinue
            if ($pauseItemLocal) {
              $pauseAgeSecLocal = ((Get-Date) - $pauseItemLocal.LastWriteTime).TotalSeconds
              if ($pauseAgeSecLocal -ge $hangSec -and $cpuProgress -le 100000) {
                $hangThawedLocal = Unfreeze-GovJob $slotName
                try { [System.IO.File]::AppendAllText($hangLog, "GOV_HANG_RECOVERED SLOT=$slotName AGE_S=$([math]::Round($pauseAgeSecLocal,1)) CPU_PROGRESS_TICKS=$cpuProgress THAWED=$hangThawedLocal T=$([DateTimeOffset]::UtcNow.ToUnixTimeSeconds())`n") } catch {}
                if (Test-Path -LiteralPath $pausePathLocal) { Remove-Item -LiteralPath $pausePathLocal -Force -ErrorAction SilentlyContinue }
                if (Test-Path -LiteralPath $regPathLocal) {
                  try {
                    $hangRegRawLocal = [System.IO.File]::ReadAllText($regPathLocal)
                    if ($hangRegRawLocal -match 'PID=(\d+)' -and [int]$Matches[1] -eq $rootPid) {
                      Remove-Item -LiteralPath $regPathLocal -Force -ErrorAction SilentlyContinue
                    }
                  } catch {}
                }
                $cpuProgress = 0L
                $prevCpu = $null
              } elseif ($cpuProgress -gt 100000) {
                $cpuProgress = 0L
              }
            }
          }
        } else {
          $prevCpu = $null
          $cpuProgress = 0L
        }
      } catch {}
      Start-Sleep -Milliseconds 500
    }
  } -ArgumentList @($Slot, $sentinelStop, $PID, $govHangSecEff, $hangLogPath, $govScript) -Name "gov-sentinel-$Slot"
}
$env:CARGO_TARGET_DIR = $TargetDir
$env:CARGO_BUILD_JOBS = "$Jobs"
$env:CARGO_INCREMENTAL = '0'
$env:CARGO_PROFILE_DEV_INCREMENTAL = 'false'
$env:CARGO_PROFILE_TEST_INCREMENTAL = 'false'
$env:CARGO_PROFILE_RELEASE_DEBUG = '0'
$env:CARGO_PROFILE_TEST_DEBUG = '0'
$env:CARGO_PROFILE_DEV_DEBUG = '0'
$env:SCCACHE_DIR = 'E:\cargo-target\sccache-cache'
$env:SCCACHE_CACHE_SIZE = '8G'
$cmdLine = 'cargo ' + (($cargoCmd | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -join ' ')
$sampleCsv = Join-Path $env:TEMP "kilo\cargo-paced-guard-c-$Slot.csv"
$stopFlag = Join-Path $env:TEMP "kilo\cargo-paced-guard-c-$Slot.stop"
$stormFlag = Join-Path $env:TEMP "kilo\cargo-paced-guard-c-$Slot.storm"
foreach ($p in @($sampleCsv,$stopFlag,$stormFlag)) { if (Test-Path -LiteralPath $p) { Remove-Item -LiteralPath $p -Force } }
$guardJob = Start-ThreadJob -ScriptBlock {
  param($f,$s,$sf,$eval)
  $pc = $null; $pb = $null; $extCounters = @()
  $raw = @(); $extSeries = @(); $busySeries = @()
  try {
    $cInstG = @(([System.Diagnostics.PerformanceCounterCategory]::new('PhysicalDisk')).GetInstanceNames()) | Where-Object { $_ -match '(?i)\bc:$' } | Select-Object -First 1
    $pc = [System.Diagnostics.PerformanceCounter]::new('PhysicalDisk','Disk Write Bytes/sec',$cInstG); $null = $pc.NextValue()
    $pb = [System.Diagnostics.PerformanceCounter]::new('PhysicalDisk','% Disk Time',$cInstG); $null = $pb.NextValue()
    $cat = [System.Diagnostics.PerformanceCounterCategory]::new('Process')
    foreach ($n in ($cat.GetInstanceNames() | Where-Object { $_ -like 'Code#*' -or $_ -like 'firefox#*' -or $_ -like 'MsMpEng*' -or $_ -like 'SearchIndexer*' })) {
      try { $cc = [System.Diagnostics.PerformanceCounter]::new('Process','IO Write Bytes/sec',$n); $null = $cc.NextValue(); $extCounters += $cc } catch {}
    }
  } catch { $pc = $null }
  while (-not (Test-Path -LiteralPath $s)) {
    try { $v = if ($pc) { $pc.NextValue() / 1MB } else { 0 } } catch { $v = 0 }
    try { $b = if ($pb) { $pb.NextValue() } else { 0 } } catch { $b = 0 }
    $ext = 0.0
    foreach ($cc in $extCounters) { try { $ext += $cc.NextValue() / 1MB } catch {} }
    if ($v -lt 0 -or $v -gt 100000) { $v = 0 }
    if ($b -lt 0 -or $b -gt 100) { $b = 0 }
    if ($ext -lt 0 -or $ext -gt 100000) { $ext = 0 }
    [System.IO.File]::AppendAllText($f, "$([math]::Round($v,5)),$([math]::Round($ext,5)),$([math]::Round($b,2))`n")
    $raw += [double]$v; $extSeries += [double]$ext; $busySeries += [double]$b
    if (($raw.Count -ge 30) -and (($raw.Count % 5) -eq 0) -and -not (Test-Path -LiteralPath $sf)) {
      $g = & $eval -Raw ([double[]]$raw) -Ext ([double[]]$extSeries) -Busy ([double[]]$busySeries) -MinSamples 30
      if ($g.Storm) {
        [System.IO.File]::WriteAllText($sf, $g.Line)
        [System.IO.File]::AppendAllText($f, "LIVE_STORM=1,$($g.Line)`n")
      }
    }
    Start-Sleep -Milliseconds 100
  }
  if ($pc) { $pc.Dispose() }
  if ($pb) { $pb.Dispose() }
  foreach ($cc in $extCounters) { $cc.Dispose() }
} -ArgumentList @($sampleCsv,$stopFlag,$stormFlag,$guardEval) -Name "c-write-guard-$Slot"
$sw = [Diagnostics.Stopwatch]::StartNew()
$res = ''
try {
  $sccacheInfo = if ($useGov) { Initialize-SharedSccache $SccacheCapMiBs -GovPid $govPid } else { Initialize-SharedSccache $SccacheCapMiBs }
  if ($BackgroundCode) { & (Join-Path $PSScriptRoot 'set-io-priority.ps1') '1' | Out-Null }
  if ($TouchBuildRs) { (Get-Item -LiteralPath (Join-Path $repo 'build.rs')).LastWriteTime = Get-Date }
  $bps = if ($LegacyIoCap) { 0L } else { [long]([math]::Round($CapMiBs * 1MB)) }
  $res = [SlotPacedJob]::Run('C:\Users\mmeadow\.cargo\bin\cargo.exe', $cmdLine, $repo, $bps, $govPid, $regPath, $PID, $Slot, $TargetDir, $stormFlag, $govHangSecEff)
  $wall = [math]::Round($sw.Elapsed.TotalSeconds, 2)
  "SLOT=$Slot LEASE_ACTIVE=$($lease.ActiveCount) PACED_CAP_MIBS=$CapMiBs GOV_BPS=$bps GOV_PID=$govPid TOTAL_CAP_MIBS=$TotalCapMiBs TARGET=$TargetDir JOBS=$Jobs CMD=$cmdLine $res WALL_S=$wall"
  "SCCACHE=$sccacheInfo"
  Start-Sleep -Milliseconds 1500
} finally {
  [System.IO.File]::WriteAllText($stopFlag, '')
  Wait-Job $guardJob -Timeout 5 | Out-Null
  if ($guardJob.State -eq 'Running') { Stop-Job $guardJob }
  Remove-Job $guardJob
  if ($useGov) {
    [System.IO.File]::WriteAllText($sentinelStop, '')
    Wait-Job $sentinelJob -Timeout 5 | Out-Null
    if ($sentinelJob.State -eq 'Running') { Stop-Job $sentinelJob }
    Remove-Job $sentinelJob
    Remove-Item -LiteralPath $sentinelStop -Force -ErrorAction SilentlyContinue
    if ((Get-GovernorPid) -eq 0) { Unfreeze-GovJob $Slot | Out-Null }
    Unregister-GovBuild $Slot $PID | Out-Null
    $ownPauseFinally = Join-Path $govRootDir "pause-$Slot"
    if (Test-Path -LiteralPath $ownPauseFinally) { Remove-Item -LiteralPath $ownPauseFinally -Force -ErrorAction SilentlyContinue }
    if (Test-Path -LiteralPath $jobHandlePath) { Remove-Item -LiteralPath $jobHandlePath -Force -ErrorAction SilentlyContinue }
    if ((Get-GovernorPid) -eq 0) { $staleFinally = Clear-StaleGovState $Slot; "STALE_GOV_CLEAR_FINALLY $staleFinally SLOT=$Slot" }
  }
  Remove-SlotLease $Slot $lease.Token $PID | Out-Null
  if (Test-Path -LiteralPath $stormFlag) { Remove-Item -LiteralPath $stormFlag -Force -ErrorAction SilentlyContinue }
}
if (Test-Path -LiteralPath $hangLogPath) {
  foreach ($hangLine in @(Get-Content -LiteralPath $hangLogPath -ErrorAction SilentlyContinue)) {
    if ($hangLine) { $hangLine }
  }
  Remove-Item -LiteralPath $hangLogPath -Force -ErrorAction SilentlyContinue
}
$raw = @(); $extSeries = @(); $busySeries = @()
if (Test-Path -LiteralPath $sampleCsv) {
  foreach ($line in (Get-Content -LiteralPath $sampleCsv | Select-Object -Skip 2)) {
    if ($line -match '^LIVE_STORM=') { continue }
    $parts = $line -split ','
    if ($parts.Count -ge 2) {
      $raw += [double]$parts[0]; $extSeries += [double]$parts[1]
      $busySeries += if ($parts.Count -ge 3) { [double]$parts[2] } else { 0.0 }
    }
  }
}
$guardRes = & $guardEval -Raw ([double[]]$raw) -Ext ([double[]]$extSeries) -Busy ([double[]]$busySeries) -MinSamples 30
$guard = $guardRes.Line
"C_GUARD_SLOT=$Slot $guard"
if ($guard -match 'VERDICT=STORM') { throw "C: write storm guard tripped on slot $Slot : $guard" }
if ($res -notmatch 'EXIT=0') { throw "Slot $Slot cargo build failed: $res" }
if ($Promote) {
  if ($sub -ne 'build' -or -not ($cargoCmd -contains '--release')) { throw '-Promote requires a release build' }
  $promoteLock = Take-InfraLock '.canonical.lock' 60000
  try {
    $src = Join-Path $TargetDir 'release\rustingstrata.exe'
    $dst = Join-Path $canonical 'release\rustingstrata.exe'
    if (-not (Test-Path -LiteralPath $src)) { throw "Missing slot exe: $src" }
    if (-not (Test-Path -LiteralPath (Split-Path $dst))) { New-Item -ItemType Directory -Path (Split-Path $dst) -Force | Out-Null }
    Copy-Item -LiteralPath $src -Destination $dst -Force
    "PROMOTED=$Slot SOURCE=$src DEST=$dst"
  } finally { Release-InfraLock $promoteLock }
}

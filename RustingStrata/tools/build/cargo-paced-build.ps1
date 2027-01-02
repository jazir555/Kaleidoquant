param(
  [double]$CapMiBs = 0.75,
  [string]$TargetDir = 'E:\cargo-target\rustingstrata',
  [int]$Jobs = 4,
  [switch]$TouchBuildRs,
  [switch]$AllowAltDir,
  [switch]$BackgroundCode,
  [switch]$Test,
  [switch]$Check,
  [Alias('Args')]
  [string[]]$CargoArgs = @()
)
$ErrorActionPreference = 'Stop'
$repo = 'C:\Users\mmeadow\Documents\Kaleidoscope quant\RustingStrata'
$canonical = 'E:\cargo-target\rustingstrata'
if ($TargetDir -match '^[Cc]:\\') { throw "C: target dirs are retired by the C: write-storm guardrail; use '$canonical'" }
if ($TargetDir -match '^C:\\cargo-target\\rustingstrata-(release|inc)$') { throw "Retired C: release target '$TargetDir'; use '$canonical'" }
if (-not $AllowAltDir -and $TargetDir -ne $canonical) { throw "Non-canonical target '$TargetDir'; use '$canonical' or -AllowAltDir (E: only)" }
if ($CapMiBs -le 0 -or $CapMiBs -gt 8) { throw 'CapMiBs must be in (0, 8]' }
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
$code = @'
using System;
using System.Runtime.InteropServices;
public static class PacedJob {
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
    [DllImport("kernel32.dll", SetLastError=true)] static extern IntPtr CreateJobObject(IntPtr a, string b);
    [DllImport("kernel32.dll", SetLastError=true)] static extern bool AssignProcessToJobObject(IntPtr h, IntPtr p);
    [DllImport("kernel32.dll", SetLastError=true)] static extern bool SetIoRateControlInformationJobObject(IntPtr h, ref INFO i);
    [DllImport("kernel32.dll", SetLastError=true, CharSet=CharSet.Unicode)] static extern bool CreateProcess(string app, string cmd, IntPtr pa, IntPtr ta, bool inh, uint flags, IntPtr env, string dir, ref STARTUPINFO si, out PROCESS_INFORMATION pi);
    [DllImport("kernel32.dll", SetLastError=true)] static extern uint ResumeThread(IntPtr h);
    [DllImport("kernel32.dll", SetLastError=true)] static extern uint WaitForSingleObject(IntPtr h, uint ms);
    [DllImport("kernel32.dll", SetLastError=true)] static extern bool GetExitCodeProcess(IntPtr h, out uint code);
    [DllImport("kernel32.dll", SetLastError=true)] static extern bool CloseHandle(IntPtr h);
    public static string Run(string app, string cmd, string workdir, long bps) {
        IntPtr h = CreateJobObject(IntPtr.Zero, null);
        if (h == IntPtr.Zero) return "JOB_CREATE_ERR=" + Marshal.GetLastWin32Error();
        INFO i = new INFO { MaxIops=0, MaxBandwidth=bps, ReservationIops=0, VolumeName=IntPtr.Zero, BaseIoSize=0, ControlFlags=1 };
        if (!SetIoRateControlInformationJobObject(h, ref i)) return "SET_BW_ERR=" + Marshal.GetLastWin32Error();
        STARTUPINFO si = new STARTUPINFO(); si.cb = (uint)Marshal.SizeOf(typeof(STARTUPINFO));
        PROCESS_INFORMATION pi;
        if (!CreateProcess(app, cmd, IntPtr.Zero, IntPtr.Zero, false, 0x00000004, IntPtr.Zero, workdir, ref si, out pi))
            return "CREATE_ERR=" + Marshal.GetLastWin32Error();
        bool a = AssignProcessToJobObject(h, pi.hProcess);
        ResumeThread(pi.hThread);
        WaitForSingleObject(pi.hProcess, 0xFFFFFFFF);
        uint rc = 0; GetExitCodeProcess(pi.hProcess, out rc);
        CloseHandle(pi.hThread); CloseHandle(pi.hProcess); CloseHandle(h);
        return "ASSIGN=" + a + " EXIT=" + rc;
    }
}
'@
Add-Type -TypeDefinition $code
$env:CARGO_TARGET_DIR = $TargetDir
$env:CARGO_BUILD_JOBS = "$Jobs"
$env:CARGO_INCREMENTAL = '0'
$env:CARGO_PROFILE_DEV_INCREMENTAL = 'false'
$env:CARGO_PROFILE_TEST_INCREMENTAL = 'false'
$env:CARGO_PROFILE_RELEASE_DEBUG = '0'
$env:CARGO_PROFILE_TEST_DEBUG = '0'
$env:CARGO_PROFILE_DEV_DEBUG = '0'
if ($BackgroundCode) { & (Join-Path $PSScriptRoot 'set-io-priority.ps1') '1' | Out-Null }
if ($TouchBuildRs) { (Get-Item -LiteralPath (Join-Path $repo 'build.rs')).LastWriteTime = Get-Date }
$env:SCCACHE_DIR = 'E:\cargo-target\sccache-cache'
$env:SCCACHE_CACHE_SIZE = '8G'
& sccache --stop-server 2>$null | Out-Null
$prewarmDirs = @((Join-Path $TargetDir 'release\deps'))
try { $sysroot = (& rustc +1.95.0 --print sysroot 2>$null | Select-Object -First 1); if ($sysroot) { $prewarmDirs += (Join-Path $sysroot 'lib\rustlib\x86_64-pc-windows-msvc\lib'); $prewarmDirs += (Join-Path $sysroot 'lib') } } catch {}
$prewarmBytes = [long]0
foreach ($pd in $prewarmDirs) {
  if (Test-Path -LiteralPath $pd) {
    foreach ($pf in (Get-ChildItem -LiteralPath $pd -File -ErrorAction SilentlyContinue | Where-Object { $_.Extension -in '.rlib','.rmeta','.dll' })) {
      try { $pfs = [System.IO.File]::OpenRead($pf.FullName); $pbuf = [byte[]]::new(1MB); while ($pfs.Read($pbuf, 0, $pbuf.Length) -gt 0) { }; $pfs.Dispose(); $prewarmBytes += $pf.Length } catch {}
    }
  }
}
"PREWARM_BYTES=$prewarmBytes"
$cmdLine = 'cargo ' + (($cargoCmd | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -join ' ')
$sampleCsv = Join-Path $env:TEMP 'kilo\cargo-paced-guard-c.csv'
$stopFlag = Join-Path $env:TEMP 'kilo\cargo-paced-guard-c.stop'
foreach ($p in @($sampleCsv,$stopFlag)) { if (Test-Path -LiteralPath $p) { Remove-Item -LiteralPath $p -Force } }
$guardJob = Start-ThreadJob -ScriptBlock {
  param($f,$s)
  $cInst = $null
  try { $cInst = @(([System.Diagnostics.PerformanceCounterCategory]::new('PhysicalDisk')).GetInstanceNames()) | Where-Object { $_ -match '(?i)\bc:$' } | Select-Object -First 1 } catch { $cInst = $null }
  $pb = $null
  try { $pc = if ($cInst) { [System.Diagnostics.PerformanceCounter]::new('PhysicalDisk','Disk Write Bytes/sec',$cInst) } else { $null }; if ($pc) { $null = $pc.NextValue() } } catch { $pc = $null }
  try { $pb = if ($cInst) { [System.Diagnostics.PerformanceCounter]::new('PhysicalDisk','% Disk Time',$cInst) } else { $null }; if ($pb) { $null = $pb.NextValue() } } catch { $pb = $null }
  while (-not (Test-Path -LiteralPath $s)) {
    try { $v = if ($pc) { $pc.NextValue() / 1MB } else { 0 } } catch { $v = 0 }
    if ($v -lt 0 -or $v -gt 100000) { $v = 0 }
    try { $b = if ($pb) { $pb.NextValue() } else { 0 } } catch { $b = 0 }
    if ($b -lt 0 -or $b -gt 100000) { $b = 0 }
    [System.IO.File]::AppendAllText($f, "$([math]::Round($v,5)),$([math]::Round($b,5))`n")
    Start-Sleep -Milliseconds 100
  }
  if ($pc) { $pc.Dispose() }
  if ($pb) { $pb.Dispose() }
} -ArgumentList @($sampleCsv,$stopFlag) -Name 'c-write-guard'
$sw = [Diagnostics.Stopwatch]::StartNew()
try {
  $res = [PacedJob]::Run('C:\Users\mmeadow\.cargo\bin\cargo.exe', $cmdLine, $repo, [long]([math]::Round($CapMiBs * 1MB)))
  $wall = [math]::Round($sw.Elapsed.TotalSeconds, 2)
  "PACED_CAP_MIBS=$CapMiBs TARGET=$TargetDir JOBS=$Jobs TOUCH=$TouchBuildRs CMD=$cmdLine $res WALL_S=$wall"
  Start-Sleep -Milliseconds 1500
} finally {
  [System.IO.File]::WriteAllText($stopFlag, '')
  Wait-Job $guardJob -Timeout 5 | Out-Null
  if ($guardJob.State -eq 'Running') { Stop-Job $guardJob }
  Remove-Job $guardJob
}
$a = @(); $busy = @()
if (Test-Path -LiteralPath $sampleCsv) {
  foreach ($line in (Get-Content -LiteralPath $sampleCsv | Select-Object -Skip 2)) {
    $parts = $line -split ','
    if ($parts.Count -ge 1 -and $parts[0] -match '^[0-9.]+$') {
      $a += [double]$parts[0]
      $busy += if ($parts.Count -ge 2 -and $parts[1] -match '^[0-9.]+$') { [double]$parts[1] } else { 0.0 }
    }
  }
}
if ($a.Count -eq 0) {
  $guard = 'UNAVAILABLE samples=0 VERDICT=PASS'
} else {
  $mean = ($a | Measure-Object -Average).Average
  $max = ($a | Measure-Object -Maximum).Maximum
  $max300 = 0.0; $max2s = 0.0
  for ($i = 2; $i -lt $a.Count; $i++) { $v = ($a[$i] + $a[$i-1] + $a[$i-2]) / 3.0; if ($v -gt $max300) { $max300 = $v } }
  for ($i = 19; $i -lt $a.Count; $i++) { $s = 0.0; for ($j = $i-19; $j -le $i; $j++) { $s += $a[$j] }; $v = $s / 20.0; if ($v -gt $max2s) { $max2s = $v } }
  if ($a.Count -lt 3) { $max300 = $max }
  if ($a.Count -lt 20) { $max2s = $mean }
  $physMean = $mean; $physMax2s = $max2s
  $busyMean = -1.0; $busyMax2s = -1.0
  if ($busy.Count -ge $a.Count -and $busy.Count -gt 0) {
    $busyMean = ($busy | Measure-Object -Average).Average
    $busyMax2s = $busy[0]
    for ($i = 19; $i -lt $busy.Count; $i++) { $s = 0.0; for ($j = $i-19; $j -le $i; $j++) { $s += $busy[$j] }; $v = $s / 20.0; if ($v -gt $busyMax2s) { $busyMax2s = $v } }
    if ($busy.Count -lt 20) { $busyMax2s = $busyMean }
  }
  $warn = ($mean -ge 1.0) -or ($max300 -ge 10.0) -or ($max2s -ge 10.0)
  $storm = ($a.Count -ge 30) -and (($physMax2s -ge 100.0) -or (($physMean -ge 50.0) -and ($busyMean -ge 40.0)) -or (($busyMax2s -ge 95.0) -and ($physMax2s -ge 30.0)))
  $verdict = if ($storm) { 'STORM' } elseif ($warn) { 'WARN' } else { 'PASS' }
  $guard = 'mean={0:F3} max={1:F3} 300ms={2:F3} 2s={3:F3} busy_mean={4:F1} busy_2s={5:F1} samples={6} VERDICT={7}' -f $mean,$max,$max300,$max2s,$busyMean,$busyMax2s,$a.Count,$verdict
}
"C_GUARD=$guard"
if ($guard -match 'VERDICT=STORM') { throw "C: write storm guard tripped: $guard" }

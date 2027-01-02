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
$guardCode = @'
using System;
using System.Diagnostics;
using System.Globalization;
using System.Threading;
public static class CIoGuard {
    static readonly double[] Samples = new double[200000];
    static int Count = 0;
    static readonly object Sync = new object();
    static ManualResetEvent StopEv;
    static Thread Worker;
    static PerformanceCounter Counter;
    public static void Start() {
        lock (Sync) { Count = 0; }
        StopEv = new ManualResetEvent(false);
        try { Counter = new PerformanceCounter("PhysicalDisk", "Disk Write Bytes/sec", "2 c:"); Counter.NextValue(); }
        catch { Counter = null; }
        Worker = new Thread(() => {
            while (true) {
                if (StopEv.WaitOne(100)) break;
                try {
                    if (Counter != null) {
                        double v = Counter.NextValue() / 1048576.0;
                        if (v < 0 || v > 100000) v = 0;
                        lock (Sync) { if (Count < Samples.Length) Samples[Count++] = v; }
                    }
                } catch {}
            }
        });
        Worker.IsBackground = true;
        Worker.Start();
    }
    public static string Stop() {
        StopEv.Set();
        Worker.Join(2000);
        double[] a;
        lock (Sync) { a = new double[Count]; Array.Copy(Samples, a, Count); }
        if (Counter != null) { try { Counter.Dispose(); } catch {} Counter = null; }
        StopEv.Dispose();
        if (a.Length == 0) return "UNAVAILABLE samples=0 STORM=FALSE";
        double mean = 0, max = 0, max300 = 0, max2s = 0;
        for (int i = 0; i < a.Length; i++) {
            mean += a[i];
            if (a[i] > max) max = a[i];
            if (i >= 2) { double s = (a[i] + a[i-1] + a[i-2]) / 3.0; if (s > max300) max300 = s; }
            if (i >= 19) { double s = 0; for (int j = i-19; j <= i; j++) s += a[j]; s /= 20.0; if (s > max2s) max2s = s; }
        }
        mean /= a.Length;
        if (a.Length < 3) max300 = max;
        if (a.Length < 20) max2s = mean;
        bool storm = mean >= 1.0 || max300 >= 10.0 || max2s >= 10.0;
        return string.Format(CultureInfo.InvariantCulture,
            "mean={0:F3} max={1:F3} 300ms={2:F3} 2s={3:F3} samples={4} STORM={5}",
            mean, max, max300, max2s, a.Length, storm ? "TRUE" : "FALSE");
    }
}
'@
Add-Type -TypeDefinition $guardCode
$env:CARGO_TARGET_DIR = $TargetDir
$env:CARGO_BUILD_JOBS = "$Jobs"
$env:CARGO_INCREMENTAL = '0'
$env:CARGO_PROFILE_DEV_INCREMENTAL = '0'
$env:CARGO_PROFILE_TEST_INCREMENTAL = '0'
$env:CARGO_PROFILE_RELEASE_DEBUG = '0'
$env:CARGO_PROFILE_TEST_DEBUG = '0'
$env:CARGO_PROFILE_DEV_DEBUG = '0'
if ($BackgroundCode) { & (Join-Path $PSScriptRoot 'set-io-priority.ps1') '1' | Out-Null }
if ($TouchBuildRs) { (Get-Item -LiteralPath (Join-Path $repo 'build.rs')).LastWriteTime = Get-Date }
$env:SCCACHE_DIR = 'E:\cargo-target\sccache-cache'
$env:SCCACHE_CACHE_SIZE = '8G'
& sccache --stop-server 2>$null | Out-Null
$cmdLine = 'cargo ' + (($cargoCmd | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -join ' ')
[CIoGuard]::Start()
$sw = [Diagnostics.Stopwatch]::StartNew()
$res = [PacedJob]::Run('C:\Users\mmeadow\.cargo\bin\cargo.exe', $cmdLine, $repo, [long]([math]::Round($CapMiBs * 1MB)))
$wall = [math]::Round($sw.Elapsed.TotalSeconds, 2)
"PACED_CAP_MIBS=$CapMiBs TARGET=$TargetDir JOBS=$Jobs TOUCH=$TouchBuildRs CMD=$cmdLine $res WALL_S=$wall"
Start-Sleep -Milliseconds 1500
$guard = [CIoGuard]::Stop()
"C_GUARD=$guard"
if ($guard -match 'STORM=TRUE') { throw "C: write storm guard tripped: $guard" }


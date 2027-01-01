param(
  [ValidateSet('Status','SetFileCache','RestoreFileCache','SetDiskWriteCache','RestoreDiskWriteCache','DiskCacheDiag','StartFlushWatch','StopFlushWatch','WatchStatus','FlushWatchLoop','SelfTest')]
  [string]$Action = 'Status',
  [int]$MinMiB = 0,
  [int]$MaxMiB = 0,
  [int]$DriveIndex = 1,
  [int]$IntervalMs = 100,
  [double]$MinMplMiB = 45,
  [int]$MaxRunMs = 0,
  [int]$WatchGovPid = 0,
  [int]$WatchIdleMs = 80,
  [int]$WatchDriveIndex = 1,
  [switch]$Enable,
  [string]$StateFile = ''
)
$ErrorActionPreference = 'Stop'

$myIdentity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = [Security.Principal.WindowsPrincipal]::new($myIdentity)
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
  $scriptPath = $MyInvocation.MyCommand.Path
  $argsList = @('-NoProfile','-NonInteractive','-ExecutionPolicy','Bypass','-File',('"' + $scriptPath + '"'),'-Action',$Action)
  foreach ($kv in @(@('-MinMiB',$MinMiB),@('-MaxMiB',$MaxMiB),@('-DriveIndex',$DriveIndex),@('-IntervalMs',$IntervalMs),@('-MinMplMiB',$MinMplMiB),@('-MaxRunMs',$MaxRunMs),@('-WatchGovPid',$WatchGovPid),@('-WatchIdleMs',$WatchIdleMs),@('-WatchDriveIndex',$WatchDriveIndex))) {
    if ($kv[1] -ne 0 -and $null -ne $kv[1]) { $argsList += @($kv[0], [string]$kv[1]) }
  }
  if ($Enable) { $argsList += '-Enable' }
  if ($StateFile) { $argsList += @('-StateFile',('"' + $StateFile + '"')) }
  $script:OutFile = Join-Path $env:TEMP 'kilo\e-burst-mitigate-out.txt'
  Remove-Item -LiteralPath $script:OutFile -Force -ErrorAction SilentlyContinue
  $p = Start-Process -FilePath 'powershell.exe' -Verb RunAs -ArgumentList $argsList -PassThru -Wait
  if (Test-Path -LiteralPath $script:OutFile) { Get-Content -LiteralPath $script:OutFile }
  exit $p.ExitCode
}

if (-not $script:OutFile) { $script:OutFile = Join-Path $env:TEMP 'kilo\e-burst-mitigate-out.txt' }
if (-not $StateFile) { $StateFile = Join-Path $env:TEMP 'kilo\e-burst-mitigate-state.json' }
trap { $script:Trapped = $true; ($_ | Out-String) | Set-Content -LiteralPath $script:OutFile -Encoding UTF8; continue }
$script:K = 'HKLM:\SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management'
$script:RegKeys = @('IoPageLockLimit','DisablePagingExecutive','LargeSystemCache')

$src = @'
using System;
using System.IO;
using System.Diagnostics;
using System.Threading;
using System.Runtime.InteropServices;

public static class ECacheCtl {
    [StructLayout(LayoutKind.Sequential)]
    struct LUID { public uint LowPart; public int HighPart; }
    [StructLayout(LayoutKind.Sequential)]
    struct LUID_AND_ATTRIBUTES { public LUID Luid; public uint Attributes; }
    [StructLayout(LayoutKind.Sequential)]
    struct TOKEN_PRIVILEGES { public uint PrivilegeCount; public LUID_AND_ATTRIBUTES Privileges; }
    [DllImport("advapi32.dll", SetLastError=true, CharSet=CharSet.Unicode)]
    static extern bool LookupPrivilegeValue(string lpSystemName, string lpName, out LUID lpLuid);
    [DllImport("advapi32.dll", SetLastError=true)]
    static extern bool OpenProcessToken(IntPtr ProcessHandle, uint DesiredAccess, out IntPtr TokenHandle);
    [DllImport("advapi32.dll", SetLastError=true)]
    static extern bool AdjustTokenPrivileges(IntPtr TokenHandle, bool DisableAllPrivileges,
        ref TOKEN_PRIVILEGES NewState, uint BufferLength, IntPtr PreviousState, IntPtr ReturnLength);
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern bool CloseHandle(IntPtr hObject);

    public static string EnablePrivilege(string name) {
        IntPtr tok;
        if (!OpenProcessToken(new IntPtr(-1), 0x00000028u, out tok))
            return "ERR_OPEN_TOKEN=" + Marshal.GetLastWin32Error();
        try {
            LUID luid;
            if (!LookupPrivilegeValue(null, name, out luid))
                return "ERR_LOOKUP=" + Marshal.GetLastWin32Error();
            var tp = new TOKEN_PRIVILEGES { PrivilegeCount = 1 };
            tp.Privileges.Luid = luid;
            tp.Privileges.Attributes = 0x00000002u;
            if (!AdjustTokenPrivileges(tok, false, ref tp, 0, IntPtr.Zero, IntPtr.Zero))
                return "ERR_ADJUST=" + Marshal.GetLastWin32Error();
            int err = Marshal.GetLastWin32Error();
            return err == 0 ? "OK" : "ERR_LAST=" + err;
        } finally { CloseHandle(tok); }
    }
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern bool GetSystemFileCacheSize(out UIntPtr lpMinimumFileCacheSize,
        out UIntPtr lpMaximumFileCacheSize, out uint lpFlags);
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern bool SetSystemFileCacheSize(UIntPtr MinimumFileCacheSize,
        UIntPtr MaximumFileCacheSize, uint Flags);

    [StructLayout(LayoutKind.Sequential)]
    public struct DISK_CACHE_INFORMATION {
        public byte ParametersSavable;
        public byte ReadCacheEnabled;
        public byte WriteCacheEnabled;
        public uint ReadRetentionPriority;
        public uint WriteRetentionPriority;
        public ushort DisablePrefetchTransferLength;
        public byte PrefetchScalar;
        public ushort Minimum;
        public ushort Maximum;
        public ushort MaximumBlocks;
    }
    [DllImport("kernel32.dll", SetLastError=true, CharSet=CharSet.Unicode)]
    static extern IntPtr CreateFileW(string lpFileName, uint dwDesiredAccess, uint dwShareMode,
        IntPtr lpSecurityAttributes, uint dwCreationDisposition, uint dwFlagsAndAttributes, IntPtr hTemplateFile);
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern bool FlushFileBuffers(IntPtr hFile);
    [StructLayout(LayoutKind.Sequential)]
    struct DISK_PERFORMANCE {
        public ulong BytesRead;
        public ulong BytesWritten;
        public long ReadTime;
        public long WriteTime;
        public long IdleTime;
        public uint ReadCount;
        public uint WriteCount;
        public uint QueueDepth;
    }
    const uint IOCTL_DISK_PERFORMANCE = 0x00070020u;
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern bool DeviceIoControl(IntPtr hDevice, uint dwIoControlCode, IntPtr lpInBuffer,
        uint nInBufferSize, IntPtr lpOutBuffer, uint nOutBufferSize, out uint lpBytesReturned, IntPtr lpOverlapped);

    const uint IOCTL_DISK_GET_CACHE_INFORMATION = 0x000740D4;
    const uint IOCTL_DISK_SET_CACHE_INFORMATION = 0x0007C0D8;

    public static string GetFileCache() {
        UIntPtr mn, mx; uint fl;
        if (!GetSystemFileCacheSize(out mn, out mx, out fl))
            return "ERR=" + Marshal.GetLastWin32Error();
        return "MIN=" + mn.ToUInt64() + " MAX=" + mx.ToUInt64() + " FLAGS=" + fl;
    }
    public static string SetFileCache(ulong mn, ulong mx) {
        string priv = EnablePrivilege("SeIncreaseQuotaPrivilege");
        if (priv != "OK") return "PRIV_" + priv;
        UIntPtr a = new UIntPtr(mn), b = new UIntPtr(mx);
        if (!SetSystemFileCacheSize(a, b, 0))
            return "ERR=" + Marshal.GetLastWin32Error();
        return "OK " + GetFileCache();
    }
    public static string DiskCacheRaw(int index) {
        IntPtr h = CreateFileW("\\\\.\\PHYSICALDRIVE" + index, 0x80000000u, 3u, IntPtr.Zero, 3u, 0, IntPtr.Zero);
        if (h == IntPtr.Zero || h == new IntPtr(-1)) return "ERR_OPEN=" + Marshal.GetLastWin32Error();
        try {
            IntPtr p = Marshal.AllocHGlobal(128);
            for (int i = 0; i < 128; i++) Marshal.WriteByte(p, i, 0);
            uint ret;
            bool ok = DeviceIoControl(h, IOCTL_DISK_GET_CACHE_INFORMATION, IntPtr.Zero, 0, p, 128, out ret, IntPtr.Zero);
            byte[] b = new byte[48];
            for (int i = 0; i < 48; i++) b[i] = Marshal.ReadByte(p, i);
            Marshal.FreeHGlobal(p);
            return "OK=" + ok + " ERR=" + Marshal.GetLastWin32Error() + " RET=" + ret + " HEX=" + BitConverter.ToString(b);
        } finally { CloseHandle(h); }
    }
    public static string DiskCacheDiag(int index) {
        string[] res = new string[4];
        uint[] accs = new uint[] { 0u, 0x80000000u, 0x40000000u, 0xC0000000u };
        for (int i = 0; i < 4; i++) {
            IntPtr h = CreateFileW("\\\\.\\PHYSICALDRIVE" + index, accs[i], 3u, IntPtr.Zero, 3u, 0, IntPtr.Zero);
            if (h == IntPtr.Zero || h == new IntPtr(-1)) { res[i] = "ACC=" + accs[i].ToString("X8") + " OPEN_ERR=" + Marshal.GetLastWin32Error(); continue; }
            IntPtr p = Marshal.AllocHGlobal(128); uint ret;
            bool ok = DeviceIoControl(h, IOCTL_DISK_GET_CACHE_INFORMATION, IntPtr.Zero, 0, p, 128, out ret, IntPtr.Zero);
            int err = Marshal.GetLastWin32Error();
            Marshal.FreeHGlobal(p); CloseHandle(h);
            res[i] = "ACC=" + accs[i].ToString("X8") + " OK=" + ok + " ERR=" + err + " RET=" + ret;
        }
        return string.Join(" | ", res);
    }
    public static string GetDiskWriteCache(int index) {
        IntPtr h = CreateFileW("\\\\.\\PHYSICALDRIVE" + index, 0x80000000u, 3u, IntPtr.Zero, 3u, 0, IntPtr.Zero);
        if (h == IntPtr.Zero || h == new IntPtr(-1)) return "ERR_OPEN=" + Marshal.GetLastWin32Error();
        try {
            IntPtr p = Marshal.AllocHGlobal(64);
            try {
                uint ret;
                if (!DeviceIoControl(h, IOCTL_DISK_GET_CACHE_INFORMATION, IntPtr.Zero, 0, p, 64, out ret, IntPtr.Zero))
                    return "ERR_IOCTL=" + Marshal.GetLastWin32Error();
                var d = (DISK_CACHE_INFORMATION)Marshal.PtrToStructure(p, typeof(DISK_CACHE_INFORMATION));
                return "WriteCacheEnabled=" + d.WriteCacheEnabled + " ReadCacheEnabled=" + d.ReadCacheEnabled
                    + " ParametersSavable=" + d.ParametersSavable;
            } finally { Marshal.FreeHGlobal(p); }
        } finally { CloseHandle(h); }
    }
    public static string SetDiskWriteCache(int index, int enable) {
        IntPtr h = CreateFileW("\\\\.\\PHYSICALDRIVE" + index, 0xC0000000u, 3u, IntPtr.Zero, 3u, 0, IntPtr.Zero);
        if (h == IntPtr.Zero || h == new IntPtr(-1)) return "ERR_OPEN=" + Marshal.GetLastWin32Error();
        try {
            IntPtr p = Marshal.AllocHGlobal(64);
            try {
                uint ret;
                if (!DeviceIoControl(h, IOCTL_DISK_GET_CACHE_INFORMATION, IntPtr.Zero, 0, p, 64, out ret, IntPtr.Zero))
                    return "ERR_GET=" + Marshal.GetLastWin32Error();
                var d = (DISK_CACHE_INFORMATION)Marshal.PtrToStructure(p, typeof(DISK_CACHE_INFORMATION));
                d.WriteCacheEnabled = (byte)enable;
                Marshal.StructureToPtr(d, p, false);
                if (!DeviceIoControl(h, IOCTL_DISK_SET_CACHE_INFORMATION, p, 64, IntPtr.Zero, 0, out ret, IntPtr.Zero))
                    return "ERR_SET=" + Marshal.GetLastWin32Error();
                return "OK " + GetDiskWriteCache(index);
            } finally { Marshal.FreeHGlobal(p); }
        } finally { CloseHandle(h); }
    }
    static ulong ReadWritten(IntPtr pd) {
        if (pd == IntPtr.Zero || pd == new IntPtr(-1)) return 0;
        IntPtr buf = Marshal.AllocHGlobal(128);
        try {
            uint ret;
            if (!DeviceIoControl(pd, IOCTL_DISK_PERFORMANCE, IntPtr.Zero, 0, buf, 128, out ret, IntPtr.Zero)) return 0;
            return (ulong)Marshal.ReadInt64(buf, 8);
        } finally { Marshal.FreeHGlobal(buf); }
    }
    public static string RunFlushWatch(string volume, string stopFile, int intervalMs, double minMplMiB, int maxRunMs, int watchGovPid, int driveIndex, int idleMs) {
        IntPtr h = CreateFileW(volume, 0x40000000u, 3u, IntPtr.Zero, 3u, 0, IntPtr.Zero);
        if (h == IntPtr.Zero || h == new IntPtr(-1)) return "ERR_OPEN=" + Marshal.GetLastWin32Error();
        IntPtr pd = CreateFileW("\\\\.\\PhysicalDrive" + driveIndex, 0x80000000u, 3u, IntPtr.Zero, 3u, 0, IntPtr.Zero);
        try {
            long flushes = 0, fails = 0, idles = 0;
            double maxFlushMib = 0, totalMib = 0;
            var sw = Stopwatch.StartNew();
            while (maxRunMs <= 0 || sw.ElapsedMilliseconds < maxRunMs) {
                if (stopFile != "" && File.Exists(stopFile)) break;
                if (watchGovPid > 0) {
                    try {
                        using (Process gp = Process.GetProcessById(watchGovPid)) {
                            if (gp.HasExited) break;
                        }
                    } catch { break; }
                }
                ulong before = ReadWritten(pd);
                bool ok = FlushFileBuffers(h);
                ulong after = ReadWritten(pd);
                double wrote = (after >= before) ? (after - before) / (1024.0 * 1024.0) : 0;
                if (ok) flushes++; else fails++;
                if (wrote > maxFlushMib) maxFlushMib = wrote;
                totalMib += wrote;
                if (wrote > 0.05) { Thread.Sleep(intervalMs); }
                else { idles++; Thread.Sleep(idleMs); }
            }
            return "MS=" + sw.ElapsedMilliseconds + " FLUSHES=" + flushes + " FAILS=" + fails
                + " CLEAN_IDLES=" + idles + " MAX_FLUSH_MIB=" + maxFlushMib.ToString("F2")
                + " TOTAL_MIB=" + totalMib.ToString("F1");
        } finally {
            if (pd != IntPtr.Zero && pd != new IntPtr(-1)) CloseHandle(pd);
            CloseHandle(h);
        }
    }
}
'@
if (-not ('ECacheCtl' -as [type])) {
  if ($PSVersionTable.PSVersion.Major -ge 6) {
    $refs = @([AppDomain]::CurrentDomain.GetAssemblies() | Where-Object { -not $_.IsDynamic -and $_.Location } | ForEach-Object { $_.Location } | Select-Object -Unique)
    Add-Type -TypeDefinition $src -ReferencedAssemblies $refs
  } else {
    Add-Type -TypeDefinition $src -ReferencedAssemblies @('System.dll')
  }
}

function Read-State {
  if (Test-Path -LiteralPath $StateFile) {
    return (Get-Content -LiteralPath $StateFile -Raw | ConvertFrom-Json)
  }
  return [pscustomobject]@{ FileCache = $null; DiskWriteCache = @{}; Reg = @{} }
}
function Write-State($obj) {
  $obj | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $StateFile -Encoding UTF8
}

$out = & {
switch ($Action) {
  'Status' {
    "ELEVATED=True"
    "FILECACHE=$([ECacheCtl]::GetFileCache())"
    "DISK_WRITE_CACHE_DRIVE$DriveIndex=$([ECacheCtl]::GetDiskWriteCache($DriveIndex))"
    $props = Get-ItemProperty -LiteralPath $script:K
    foreach ($name in $script:RegKeys) {
      $v = if ($props.PSObject.Properties.Name -contains $name) { $props.$name } else { '<absent>' }
      "REG_$name=$v"
    }
    $mpl = New-Object System.Diagnostics.PerformanceCounter('Memory','Modified Page List Bytes')
    "MPL_MIB=$([math]::Round($mpl.NextValue()/1MB,2))"
    $mpl.Dispose()
  }
  'SetFileCache' {
    $st = Read-State
    if (-not $st.FileCache) {
      $cur = [ECacheCtl]::GetFileCache()
      if ($cur -match 'MIN=(\d+) MAX=(\d+) FLAGS=(\d+)') {
        $st.FileCache = [pscustomobject]@{ Min = [uint64]$Matches[1]; Max = [uint64]$Matches[2]; Flags = [int]$Matches[3] }
        Write-State $st
        "SAVED_ORIGINAL=$cur"
      } else { throw "Could not read current file cache: $cur" }
    }
    "RESULT=$([ECacheCtl]::SetFileCache([uint64]$MinMiB * 1MB, [uint64]$MaxMiB * 1MB))"
  }
  'RestoreFileCache' {
    $st = Read-State
    if (-not $st.FileCache) { throw "No saved file cache state in $StateFile" }
    "RESULT=$([ECacheCtl]::SetFileCache([uint64]$st.FileCache.Min, [uint64]$st.FileCache.Max))"
    $st.FileCache = $null; Write-State $st
  }
  'SetDiskWriteCache' {
    $st = Read-State
    $key = "Drive$DriveIndex"
    if (-not $st.DiskWriteCache.PSObject.Properties.Name -contains $key) {
      $cur = [ECacheCtl]::GetDiskWriteCache($DriveIndex)
      if ($cur -match 'WriteCacheEnabled=(\d+)') {
        $st.DiskWriteCache | Add-Member -NotePropertyName $key -NotePropertyValue ([int]$Matches[1]) -Force
        Write-State $st
        "SAVED_ORIGINAL=$cur"
      } else { throw "Could not read disk cache: $cur" }
    }
    $v = if ($Enable) { 1 } else { 0 }
    "RESULT=$([ECacheCtl]::SetDiskWriteCache($DriveIndex, $v))"
  }
  'RestoreDiskWriteCache' {
    $st = Read-State
    $key = "Drive$DriveIndex"
    if (-not ($st.DiskWriteCache.PSObject.Properties.Name -contains $key)) { throw "No saved disk cache state for $key" }
    "RESULT=$([ECacheCtl]::SetDiskWriteCache($DriveIndex, [int]$st.DiskWriteCache.$key))"
    $st.DiskWriteCache.PSObject.Properties.Remove($key)
    Write-State $st
  }
  'DiskCacheDiag' {
    "RAW_DRIVE$DriveIndex=$([ECacheCtl]::DiskCacheRaw($DriveIndex))"
    "DIAG_DRIVE$DriveIndex=$([ECacheCtl]::DiskCacheDiag($DriveIndex))"
  }
  'StartFlushWatch' {
    $script:WatchStop = Join-Path $env:TEMP 'kilo\e-burst-flushwatch.stop'
    Remove-Item -LiteralPath $script:WatchStop -Force -ErrorAction SilentlyContinue
    $res = [ECacheCtl]::RunFlushWatch('\\.\E:', $script:WatchStop, $IntervalMs, $MinMplMiB, $MaxRunMs, $WatchGovPid, $WatchDriveIndex, $WatchIdleMs)
    Set-Content -LiteralPath (Join-Path $env:TEMP 'kilo\e-burst-flushwatch.log') -Value $res -Encoding UTF8
    "FLUSHWATCH_RESULT=$res"
  }
  'StopFlushWatch' {
    $script:WatchStop = Join-Path $env:TEMP 'kilo\e-burst-flushwatch.stop'
    $script:WatchPid = Join-Path $env:TEMP 'kilo\e-burst-flushwatch.pid'
    Set-Content -LiteralPath $script:WatchStop -Value 'stop' -Encoding ASCII
    $oldPid = 0
    if (Test-Path -LiteralPath $script:WatchPid) {
      [int]::TryParse((Get-Content -LiteralPath $script:WatchPid -Raw).Trim(), [ref]$oldPid)
    }
    $alive = $oldPid -gt 0 -and [bool](Get-Process -Id $oldPid -ErrorAction SilentlyContinue)
    if ($alive) {
      try { Wait-Process -Id $oldPid -Timeout 5 -ErrorAction Stop } catch { Stop-Process -Id $oldPid -Force -ErrorAction SilentlyContinue }
    }
    Remove-Item -LiteralPath $script:WatchStop,$script:WatchPid -Force -ErrorAction SilentlyContinue
    "WATCH_STOPPED_PID=$oldPid ALIVE_BEFORE=$alive"
  }
  'WatchStatus' {
    $script:WatchPid = Join-Path $env:TEMP 'kilo\e-burst-flushwatch.pid'
    $oldPid = 0
    if (Test-Path -LiteralPath $script:WatchPid) {
      [int]::TryParse((Get-Content -LiteralPath $script:WatchPid -Raw).Trim(), [ref]$oldPid)
    }
    $alive = $oldPid -gt 0 -and [bool](Get-Process -Id $oldPid -ErrorAction SilentlyContinue)
    "WATCH_PID=$oldPid ALIVE=$alive"
  }
  'FlushWatchLoop' {
    $script:WatchStop = Join-Path $env:TEMP 'kilo\e-burst-flushwatch.stop'
    $res = [ECacheCtl]::RunFlushWatch('\\.\E:', $script:WatchStop, $IntervalMs, $MinMplMiB, $MaxRunMs, $WatchGovPid, $WatchDriveIndex, $WatchIdleMs)
    Set-Content -LiteralPath (Join-Path $env:TEMP 'kilo\e-burst-flushwatch.log') -Value $res -Encoding UTF8
    "FLUSHWATCH_RESULT=$res"
  }
  'SelfTest' {
    "SELFTEST_FILECACHE=$([ECacheCtl]::GetFileCache())"
    "SELFTEST_DISK=$([ECacheCtl]::GetDiskWriteCache($DriveIndex))"
  }
}
}
if (-not $script:Trapped) { $out | Set-Content -LiteralPath $script:OutFile -Encoding UTF8 }
$out

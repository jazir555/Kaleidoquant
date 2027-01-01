$script:SlotRoot = Join-Path $env:TEMP 'kilo\build-slots'
$script:LeaseDir = Join-Path $script:SlotRoot 'leases'
$script:SlotTargetRoot = 'E:\cargo-target\slots'
$script:SlotOrder = @('A1','A2','A3','A4','main')
$script:CanonicalTarget = 'E:\cargo-target\rustingstrata'
$script:SccacheDir = 'E:\cargo-target\sccache-cache'

function Ensure-SlotInfra {
  foreach ($p in @($script:SlotRoot, $script:LeaseDir, $script:SlotTargetRoot)) {
    if (-not (Test-Path -LiteralPath $p)) { New-Item -ItemType Directory -Path $p -Force | Out-Null }
  }
}

function Get-LeasePath([string]$name) { return Join-Path $script:LeaseDir "$name.lease" }

function Test-PidAlive([int]$id) {
  return [bool](Get-Process -Id $id -ErrorAction SilentlyContinue)
}

function Read-Lease([string]$path) {
  $text = [System.IO.File]::ReadAllText($path)
  $parts = @{}
  foreach ($seg in ($text -split ';')) {
    if ($seg -match '^([A-Za-z]+)=(.*)$') { $parts[$Matches[1]] = $Matches[2] }
  }
  $pidVal = 0
  $alive = $false
  if ($parts.ContainsKey('PID') -and [int]::TryParse($parts['PID'], [ref]$pidVal)) {
    $alive = Test-PidAlive $pidVal
  }
  return [pscustomobject]@{
    Slot = $parts['SLOT']
    Pid = $pidVal
    Token = $parts['TOKEN']
    Start = $parts['START']
    Alive = $alive
    Path = $path
    TargetDir = if ($parts['SLOT']) { Join-Path $script:SlotTargetRoot $parts['SLOT'] } else { '' }
  }
}

function Take-InfraLock([string]$name, [int]$waitMs = 4000) {
  $path = Join-Path $script:SlotRoot $name
  $sw = [Diagnostics.Stopwatch]::StartNew()
  while ($sw.ElapsedMilliseconds -lt $waitMs) {
    try {
      $fs = [System.IO.File]::Open($path, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
      $bytes = [Text.Encoding]::UTF8.GetBytes("PID=$PID;T=$([DateTimeOffset]::UtcNow.ToUnixTimeSeconds())")
      $fs.Write($bytes, 0, $bytes.Length)
      $fs.Close()
      return $path
    } catch [System.IO.IOException] {
      if (Test-Path -LiteralPath $path) {
        try {
          $raw = [System.IO.File]::ReadAllText($path)
          $holderPid = 0
          if ($raw -match 'PID=(\d+)' -and [int]::TryParse($Matches[1], [ref]$holderPid)) {
            if (Test-PidAlive $holderPid) { Start-Sleep -Milliseconds 60; continue }
          }
          Remove-Item -LiteralPath $path -Force -ErrorAction SilentlyContinue
          continue
        } catch { Start-Sleep -Milliseconds 60; continue }
      }
      Start-Sleep -Milliseconds 60
    }
  }
  throw "Could not acquire infra lock '$name'"
}

function Release-InfraLock([string]$path) {
  if (Test-Path -LiteralPath $path) { Remove-Item -LiteralPath $path -Force -ErrorAction SilentlyContinue }
}

function Invoke-LeaseSweep {
  Ensure-SlotInfra
  $lock = Take-InfraLock '.sweep.lock'
  try {
    foreach ($f in (Get-ChildItem -LiteralPath $script:LeaseDir -Filter '*.lease' -File -ErrorAction SilentlyContinue)) {
      try {
        $l = Read-Lease $f.FullName
        if (-not $l.Alive) { Remove-Item -LiteralPath $f.FullName -Force -ErrorAction SilentlyContinue }
      } catch { Remove-Item -LiteralPath $f.FullName -Force -ErrorAction SilentlyContinue }
    }
  } finally { Release-InfraLock $lock }
}

function Get-AllLeases {
  Ensure-SlotInfra
  $list = @()
  foreach ($f in (Get-ChildItem -LiteralPath $script:LeaseDir -Filter '*.lease' -File -ErrorAction SilentlyContinue)) {
    try { $list += (Read-Lease $f.FullName) } catch {}
  }
  return $list
}

function Get-ActiveLeases {
  Invoke-LeaseSweep
  return @(Get-AllLeases | Where-Object { $_.Alive })
}

function Get-SlotCap([double]$total, [double]$max, [double]$floor, [int]$count) {
  if ($count -lt 1) { $count = 1 }
  return [math]::Round([math]::Max($floor, [math]::Min($max, $total / $count)), 4)
}

function New-SlotLease([string]$name, [int]$owner, [double]$TotalCapMiBs = 2.25, [double]$MaxSlotCapMiBs = 0.75, [double]$FloorMiBs = 0.75) {
  if ($name -notmatch '^[A-Za-z0-9_-]{1,24}$') { throw "Invalid slot name '$name'" }
  Ensure-SlotInfra
  Invoke-LeaseSweep
  $path = Get-LeasePath $name
  $token = [guid]::NewGuid().ToString('N')
  $payload = "PID=$owner;TOKEN=$token;START=$([DateTimeOffset]::UtcNow.ToUnixTimeSeconds());SLOT=$name"
  try {
    $fs = [System.IO.File]::Open($path, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
    $bytes = [Text.Encoding]::UTF8.GetBytes($payload)
    $fs.Write($bytes, 0, $bytes.Length)
    $fs.Close()
  } catch [System.IO.IOException] {
    $existing = $null
    try { $existing = Read-Lease $path } catch {}
    if ($existing -and -not $existing.Alive) {
      Remove-Item -LiteralPath $path -Force -ErrorAction SilentlyContinue
      $fs = [System.IO.File]::Open($path, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
      $bytes = [Text.Encoding]::UTF8.GetBytes($payload)
      $fs.Write($bytes, 0, $bytes.Length)
      $fs.Close()
    } else {
      throw "Slot '$name' is already leased: $((Read-Lease $path | Out-String).Trim())"
    }
  }
  $target = Join-Path $script:SlotTargetRoot $name
  if (-not (Test-Path -LiteralPath $target)) { New-Item -ItemType Directory -Path $target -Force | Out-Null }
  $active = Get-ActiveLeases
  $count = [math]::Max(1, $active.Count)
  return [pscustomobject]@{
    Slot = $name
    Token = $token
    Pid = $owner
    TargetDir = $target
    ActiveCount = $count
    CapMiBs = Get-SlotCap $TotalCapMiBs $MaxSlotCapMiBs $FloorMiBs $count
    Leases = $active
  }
}

function New-AnySlotLease([int]$owner, [double]$TotalCapMiBs = 2.25, [double]$MaxSlotCapMiBs = 0.75, [double]$FloorMiBs = 0.75) {
  Invoke-LeaseSweep
  $last = $null
  foreach ($name in $script:SlotOrder) {
    try { return (New-SlotLease $name $owner $TotalCapMiBs $MaxSlotCapMiBs $FloorMiBs) }
    catch { $last = $_ }
  }
  throw "No free slots in $($script:SlotOrder -join ','): $last"
}

function Remove-SlotLease([string]$name, [string]$tok, [int]$owner) {
  $path = Get-LeasePath $name
  if (-not (Test-Path -LiteralPath $path)) { return $false }
  $l = Read-Lease $path
  if ($tok -and $l.Token -ne $tok) { throw "Cannot release slot '$name': token mismatch" }
  if ($l.Pid -ne $owner -and -not $tok) { throw "Cannot release slot '$name': PID $owner does not own lease (owner $($l.Pid))" }
  Remove-Item -LiteralPath $path -Force
  return $true
}

$capJobCode = @'
using System;
using System.Text;
using System.Runtime.InteropServices;
public static class SccacheCapJob {
    [StructLayout(LayoutKind.Sequential, CharSet=CharSet.Unicode)]
    public struct INFO {
        public long MaxIops;
        public long MaxBandwidth;
        public long ReservationIops;
        public IntPtr VolumeName;
        public uint BaseIoSize;
        public uint ControlFlags;
    }
    [DllImport("kernel32.dll", SetLastError=true)] static extern IntPtr CreateJobObject(IntPtr a, string b);
    [DllImport("kernel32.dll", SetLastError=true)] static extern bool SetIoRateControlInformationJobObject(IntPtr h, ref INFO i);
    [DllImport("kernel32.dll", SetLastError=true)] static extern bool AssignProcessToJobObject(IntPtr h, IntPtr p);
    [DllImport("kernel32.dll", SetLastError=true)] static extern IntPtr OpenProcess(uint access, bool inherit, uint pid);
    [DllImport("kernel32.dll", SetLastError=true)] static extern IntPtr GetCurrentProcess();
    [DllImport("kernel32.dll", SetLastError=true)] static extern bool DuplicateHandle(IntPtr srcProc, IntPtr srcHandle, IntPtr dstProc, out IntPtr dstHandle, uint access, bool inherit, uint options);
    [DllImport("kernel32.dll", SetLastError=true)] static extern bool CloseHandle(IntPtr h);
    [StructLayout(LayoutKind.Sequential)]
    public struct STARTUPINFO { public uint cb; public IntPtr lpReserved; public IntPtr lpDesktop; public IntPtr lpTitle; public uint dwX; public uint dwY; public uint dwXSize; public uint dwYSize; public uint dwXCountChars; public uint dwYCountChars; public uint dwFillAttribute; public uint dwFlags; public short wShowWindow; public short cbReserved2; public IntPtr lpReserved2; public IntPtr hStdInput; public IntPtr hStdOutput; public IntPtr hStdError; }
    [StructLayout(LayoutKind.Sequential)]
    public struct PROCESS_INFORMATION { public IntPtr hProcess; public IntPtr hThread; public uint dwProcessId; public uint dwThreadId; }
    [DllImport("kernel32.dll", SetLastError=true, CharSet=CharSet.Unicode)] static extern bool CreateProcess(string app, string cmd, IntPtr pa, IntPtr ta, bool inh, uint flags, IntPtr env, string dir, ref STARTUPINFO si, out PROCESS_INFORMATION pi);
    [DllImport("kernel32.dll", SetLastError=true)] static extern uint ResumeThread(IntPtr h);
    [DllImport("kernel32.dll", SetLastError=true, CharSet=CharSet.Unicode)] static extern uint QueryDosDevice(string dev, StringBuilder buf, uint max);
    static IntPtr EVolumePtr() {
        StringBuilder sb = new StringBuilder(512);
        return QueryDosDevice("E:", sb, 512) > 0 ? Marshal.StringToHGlobalUni(sb.ToString()) : IntPtr.Zero;
    }
    public static string Cap(uint pid, long bps) {
        IntPtr p = OpenProcess(0x0101, false, pid);
        if (p == IntPtr.Zero) return "OPEN_ERR=" + Marshal.GetLastWin32Error();
        IntPtr h = CreateJobObject(IntPtr.Zero, null);
        if (h == IntPtr.Zero) { CloseHandle(p); return "JOB_ERR=" + Marshal.GetLastWin32Error(); }
        INFO i = new INFO { MaxIops=0, MaxBandwidth=bps, ReservationIops=0, VolumeName=EVolumePtr(), BaseIoSize=0, ControlFlags=1 };
        if (!SetIoRateControlInformationJobObject(h, ref i)) { int e = Marshal.GetLastWin32Error(); CloseHandle(h); CloseHandle(p); return "SET_BW_ERR=" + e; }
        bool a = AssignProcessToJobObject(h, p);
        int err = a ? 0 : Marshal.GetLastWin32Error();
        CloseHandle(h);
        CloseHandle(p);
        return a ? "ASSIGNED" : "ASSIGN_ERR=" + err;
    }
    public static string SpawnCapped(string app, string cmd, long bps, int govPid) {
        IntPtr h = CreateJobObject(IntPtr.Zero, null);
        if (h == IntPtr.Zero) return "JOB_ERR=" + Marshal.GetLastWin32Error();
        if (bps > 0) {
            INFO i = new INFO { MaxIops=0, MaxBandwidth=bps, ReservationIops=0, VolumeName=EVolumePtr(), BaseIoSize=0, ControlFlags=1 };
            if (!SetIoRateControlInformationJobObject(h, ref i)) { int e = Marshal.GetLastWin32Error(); CloseHandle(h); return "SET_BW_ERR=" + e; }
        }
        STARTUPINFO si = new STARTUPINFO(); si.cb = (uint)Marshal.SizeOf(typeof(STARTUPINFO));
        PROCESS_INFORMATION pi;
        if (!CreateProcess(app, cmd, IntPtr.Zero, IntPtr.Zero, false, 0x00000004, IntPtr.Zero, null, ref si, out pi))
            return "CREATE_ERR=" + Marshal.GetLastWin32Error();
        bool a = AssignProcessToJobObject(h, pi.hProcess);
        ResumeThread(pi.hThread);
        uint pid = pi.dwProcessId;
        long dup = 0;
        if (govPid > 0) {
            IntPtr tp = OpenProcess(0x0040, false, (uint)govPid);
            if (tp != IntPtr.Zero) {
                IntPtr dh;
                if (DuplicateHandle(GetCurrentProcess(), h, tp, out dh, 0x1FFFFF, false, 0)) dup = dh.ToInt64();
                CloseHandle(tp);
            }
        }
        CloseHandle(pi.hThread); CloseHandle(pi.hProcess); CloseHandle(h);
        return "PID=" + pid + " ASSIGNED=" + a + " DUP=" + dup;
    }
}
'@
if (-not ('SccacheCapJob' -as [type])) { Add-Type -TypeDefinition $capJobCode }

function Get-SccacheServerProcs {
  $out = @()
  foreach ($p in (Get-CimInstance Win32_Process -Filter "Name='sccache.exe'" -ErrorAction SilentlyContinue)) {
    if ($p.CommandLine -match 'sccache\.exe"\s*$') { $out += [pscustomobject]@{ Id = [int]$p.ProcessId; CommandLine = $p.CommandLine } }
  }
  return $out
}

function Apply-SccacheCap([double]$cap) {
  if ($cap -le 0) { return 'NO_CAP' }
  $env:SCCACHE_DIR = $script:SccacheDir
  $env:SCCACHE_CACHE_SIZE = '8G'
  $bps = [long]([math]::Round($cap * 1MB))
  $marker = Join-Path $script:SlotRoot 'sccache-cap.txt'
  $procs = @(Get-SccacheServerProcs)
  $signature = "$($procs.Id -join ',')|$cap"
  $existing = if (Test-Path -LiteralPath $marker) { [System.IO.File]::ReadAllText($marker).Trim() } else { '' }
  if ($existing -eq $signature -and $procs.Count -gt 0) { return "CACHED_SIGNATURE=$signature" }
  $out = @()
  foreach ($proc in $procs) { $out += "pid=$($proc.Id):$([SccacheCapJob]::Cap([uint32]$proc.Id, $bps))" }
  if ($out.Count -eq 0) { $out += 'NO_SCCACHE_SERVER' }
  [System.IO.File]::WriteAllText($marker, $signature)
  return ($out -join ' ')
}

function Initialize-SharedSccache([double]$cap, [switch]$ForceRespawn, [switch]$NoCap, [int]$GovPid = 0) {
  Ensure-SlotInfra
  $lock = Take-InfraLock '.sccache-init.lock'
  try {
    $env:SCCACHE_DIR = $script:SccacheDir
    $env:SCCACHE_CACHE_SIZE = '8G'
    $bps = if ($NoCap -or $cap -le 0) { 0L } else { [long]([math]::Round($cap * 1MB)) }
    $procs = @(Get-SccacheServerProcs)
    if ($ForceRespawn -and $procs.Count -gt 0 -and @(Get-ActiveLeases).Count -eq 0) {
      & sccache --stop-server 2>$null | Out-Null
      Start-Sleep -Milliseconds 500
      $procs = @(Get-SccacheServerProcs)
    }
    if ($procs.Count -eq 0) {
      $exe = (Get-Command sccache -ErrorAction Stop).Source
      $spawn = [SccacheCapJob]::SpawnCapped($exe, '"' + $exe + '" --start-server', $bps, $GovPid)
      if ($GovPid -gt 0) {
        $spawnPid = [regex]::Match($spawn, 'PID=(\d+)').Groups[1].Value
        $dupH = [regex]::Match($spawn, 'DUP=(\d+)').Groups[1].Value
        if ($spawnPid -and $dupH -ne '0') {
          $reg = Join-Path $env:TEMP 'kilo\build-slots\gov\reg\SCCACHE.reg'
          [System.IO.File]::WriteAllText($reg, "PID=$spawnPid;SLOT=SCCACHE;JOBH=$dupH;START=$([DateTimeOffset]::UtcNow.ToUnixTimeSeconds())")
        }
      }
      Start-Sleep -Milliseconds 700
      $res = "SPAWN=$spawn;CAP_BPS=$bps"
    } else {
      $res = "PREEXISTING_SHARED_SERVER pid=$($procs.Id -join ',') (left uncapped to avoid cross-job interference)"
    }
    return "SCCACHE_SHARED=$res DIR=$script:SccacheDir"
  } finally { Release-InfraLock $lock }
}

function Set-SharedSccacheCap([double]$cap) {
  Initialize-SharedSccache $cap
}

if ($MyInvocation.InvocationName -ne '.') {
  $action = 'List'; $slot = ''; $auto = $false; $ownerPid = $PID; $token = ''
  $totalCap = 2.25; $maxCap = 0.75; $floor = 0.75; $sccacheCap = 0.75; $forceRespawn = $false
  for ($i = 0; $i -lt $args.Count; $i++) {
    $k = $args[$i]
    if ($k -eq '-Action' -and $i + 1 -lt $args.Count) { $action = $args[++$i] }
    elseif ($k -eq '-Slot' -and $i + 1 -lt $args.Count) { $slot = $args[++$i] }
    elseif ($k -eq '-OwnerPid' -and $i + 1 -lt $args.Count) { $ownerPid = [int]$args[++$i] }
    elseif ($k -eq '-Token' -and $i + 1 -lt $args.Count) { $token = $args[++$i] }
    elseif ($k -eq '-TotalCapMiBs' -and $i + 1 -lt $args.Count) { $totalCap = [double]$args[++$i] }
    elseif ($k -eq '-MaxSlotCapMiBs' -and $i + 1 -lt $args.Count) { $maxCap = [double]$args[++$i] }
    elseif ($k -eq '-FloorMiBs' -and $i + 1 -lt $args.Count) { $floor = [double]$args[++$i] }
    elseif ($k -eq '-SccacheCapMiBs' -and $i + 1 -lt $args.Count) { $sccacheCap = [double]$args[++$i] }
    elseif ($k -eq '-Auto') { $auto = $true }
    elseif ($k -eq '-ForceRespawn') { $forceRespawn = $true }
  }
  switch ($action) {
    'List' {
      Invoke-LeaseSweep
      $leases = Get-AllLeases
      $active = @($leases | Where-Object { $_.Alive })
      $count = [math]::Max(1, $active.Count)
      "ACTIVE_LEASES=$($active.Count) CAP_PER_SLOT_MIBS=$(Get-SlotCap $totalCap $maxCap $floor $count) TOTAL_CAP_MIBS=$totalCap"
      foreach ($l in $leases) { "SLOT=$($l.Slot) PID=$($l.Pid) ALIVE=$($l.Alive) TARGET=$($l.TargetDir) TOKEN=$($l.Token)" }
    }
    'Sweep' {
      Invoke-LeaseSweep
      "SWEPT active=$((Get-ActiveLeases).Count)"
    }
    'Acquire' {
      $lease = if ($slot) { New-SlotLease $slot $ownerPid $totalCap $maxCap $floor } else { New-AnySlotLease $ownerPid $totalCap $maxCap $floor }
      "LEASE_ACQUIRED=$($lease.Slot) TOKEN=$($lease.Token) PID=$($lease.Pid) TARGET=$($lease.TargetDir) ACTIVE=$($lease.ActiveCount) CAP_MIBS=$($lease.CapMiBs)"
    }
    'Release' {
      if (-not $slot) { throw '-Slot is required for Release' }
      $ok = Remove-SlotLease $slot $token $ownerPid
      "LEASE_RELEASED=$slot OK=$ok ACTIVE=$((Get-ActiveLeases).Count)"
    }
    'InitSccache' {
      Initialize-SharedSccache $sccacheCap -ForceRespawn:$forceRespawn
    }
    'Cap' {
      Initialize-SharedSccache $sccacheCap
    }
  }
}

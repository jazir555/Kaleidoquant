$ErrorActionPreference = 'SilentlyContinue'
$code = @'
using System;
using System.Runtime.InteropServices;
public static class NtIoPrio {
    [DllImport("kernel32.dll")] static extern IntPtr OpenProcess(uint access, bool inherit, uint pid);
    [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr h);
    [DllImport("ntdll.dll")] static extern int NtSetInformationProcess(IntPtr h, int cls, IntPtr info, int size);
    [DllImport("ntdll.dll")] static extern int NtQueryInformationProcess(IntPtr h, int cls, IntPtr info, int size, IntPtr ret);
    public static string Set(uint pid, int prio) {
        IntPtr h = OpenProcess(0x0200, false, pid);
        if (h == IntPtr.Zero) return "open-failed";
        IntPtr buf = Marshal.AllocHGlobal(4);
        int before = -1;
        int q = NtQueryInformationProcess(h, 33, buf, 4, IntPtr.Zero);
        if (q == 0) before = Marshal.ReadInt32(buf);
        Marshal.WriteInt32(buf, prio);
        int rc = NtSetInformationProcess(h, 33, buf, 4);
        int after = -1;
        if (NtQueryInformationProcess(h, 33, buf, 4, IntPtr.Zero) == 0) after = Marshal.ReadInt32(buf);
        Marshal.FreeHGlobal(buf);
        CloseHandle(h);
        return "rc=0x" + rc.ToString("X") + " " + before + "->" + after;
    }
}
'@
Add-Type -TypeDefinition $code
$prio = if ($args.Count -gt 0) { [int]$args[0] } else { 1 }
foreach ($n in @('firefox', 'Code')) {
    $p = Get-Process $n -ErrorAction SilentlyContinue
    foreach ($proc in $p) { "$n pid=$($proc.Id): $([NtIoPrio]::Set([uint32]$proc.Id, $prio))" }
}
if ($args.Count -gt 1 -and $args[1] -eq '-IncludeBuild') {
    foreach ($n in @('cargo', 'rustc', 'sccache')) {
        $p = Get-Process $n -ErrorAction SilentlyContinue
        foreach ($proc in $p) { "$n pid=$($proc.Id): $([NtIoPrio]::Set([uint32]$proc.Id, $prio))" }
    }
}

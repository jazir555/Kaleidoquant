param(
  [ValidateSet('buffered','writethrough','nobuffer')][string]$Mode = 'buffered',
  [double]$TotalMiB = 800,
  [int]$Streams = 4,
  [int]$ChunkKiB = 1024,
  [double]$RateMiBs = 0,
  [int]$SampleMs = 100,
  [int]$TailMs = 10000,
  [int]$IoHint = -1,
  [switch]$BackgroundIoPriority,
  [int]$FlushEveryMs = 0,
  [int]$MplPauseAboveMiB = 0,
  [int]$MplResumeBelowMiB = 0,
  [int]$VolFlushEveryMs = 0,
  [int]$VolFlushAboveMplMiB = 0,
  [string]$OutDir = 'E:\cargo-target\.elazy-probe',
  [string]$Csv = ''
)
$ErrorActionPreference = 'Stop'

$src = @'
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;

public static class ELazyProbe {
    public struct Sample { public long T; public double E; public double Mpl; }
    [StructLayout(LayoutKind.Sequential)]
    public struct FILE_IO_PRIORITY_HINT_INFO { public int PriorityHint; }
    [DllImport("kernel32.dll", SetLastError=true, CharSet=CharSet.Unicode)]
    static extern IntPtr CreateFileW(string lpFileName, uint dwDesiredAccess, uint dwShareMode,
        IntPtr lpSecurityAttributes, uint dwCreationDisposition, uint dwFlagsAndAttributes, IntPtr hTemplateFile);
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern bool WriteFile(IntPtr hFile, byte[] lpBuffer, uint nNumberOfBytesToWrite,
        out uint lpNumberOfBytesWritten, IntPtr lpOverlapped);
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern bool FlushFileBuffers(IntPtr hFile);
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern bool CloseHandle(IntPtr hFile);
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern bool SetFileInformationByHandle(IntPtr hFile, int FileInformationClass,
        ref FILE_IO_PRIORITY_HINT_INFO lpFileInformation, uint dwBufferSize);
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern bool SetThreadInformation(IntPtr hThread, int ThreadInformationClass,
        IntPtr lpThreadInformation, uint dwThreadInformationSize);

    static volatile bool stopSampler;
    static double lastMpl;

    public static string Run(string outDir, int mode, double totalMiB, int streams, int chunkKiB,
        double rateMiBs, int sampleMs, int tailMs, int ioHint, bool bgIo, int flushEveryMs,
        int mplPauseAbove, int mplResumeBelow, int volFlushEveryMs, int volFlushAboveMpl, string csvPath) {
        PerformanceCounter pcE = null, pcMpl = null;
        string[] paths = new string[0];
        IntPtr hVol = IntPtr.Zero;
        try {
            string inst = null;
            foreach (var n in (new PerformanceCounterCategory("PhysicalDisk")).GetInstanceNames())
                if (n.EndsWith("E:")) { inst = n; break; }
            if (inst == null) throw new Exception("PhysicalDisk E: instance not found");
            pcE = new PerformanceCounter("PhysicalDisk", "Disk Write Bytes/sec", inst);
            pcMpl = new PerformanceCounter("Memory", "Modified Page List Bytes");
            pcE.NextValue();
            pcMpl.NextValue();

            int volErr = 0, volFlushCount = 0, volFlushFail = 0;
            if (volFlushEveryMs > 0 || volFlushAboveMpl > 0) {
                hVol = CreateFileW("\\\\.\\E:", 0x40000000u, 3u, IntPtr.Zero, 3u, 0, IntPtr.Zero);
                if (hVol == IntPtr.Zero || hVol == new IntPtr(-1)) {
                    volErr = Marshal.GetLastWin32Error();
                    hVol = IntPtr.Zero;
                }
            }

            var samples = new List<Sample>();
            var sw = Stopwatch.StartNew();
            long lastSample = -sampleMs, lastVolFlush = 0;
            stopSampler = false;
            var sampler = new Thread(() => {
                while (!stopSampler) {
                    long t = sw.ElapsedMilliseconds;
                    if (t - lastSample >= sampleMs) {
                        double e = 0, mpl = 0;
                        try { e = pcE.NextValue() / (1024.0 * 1024.0); } catch {}
                        try { mpl = pcMpl.NextValue() / (1024.0 * 1024.0); } catch {}
                        if (e < 0 || e > 100000) e = 0;
                        if (mpl < 0 || mpl > 1000000) mpl = 0;
                        lastMpl = mpl;
                        lock (samples) samples.Add(new Sample { T = t, E = e, Mpl = mpl });
                        lastSample = t;
                    }
                    if (hVol != IntPtr.Zero && (volFlushAboveMpl > 0 ? lastMpl >= volFlushAboveMpl : (volFlushEveryMs > 0 && t - lastVolFlush >= volFlushEveryMs))) {
                        if (FlushFileBuffers(hVol)) volFlushCount++;
                        else volFlushFail++;
                        lastVolFlush = t;
                    }
                    Thread.Sleep(5);
                }
            });
            sampler.IsBackground = true;
            sampler.Start();

            if (bgIo) {
                IntPtr p = Marshal.AllocHGlobal(4);
                Marshal.WriteInt32(p, 0);
                SetThreadInformation(new IntPtr(-1), 2, p, 4);
                Marshal.FreeHGlobal(p);
            }

            uint flags = 0;
            if ((mode & 1) != 0) flags |= 0x80000000u;
            if ((mode & 2) != 0) flags |= 0x20000000u;
            byte[] buf = new byte[chunkKiB * 1024];
            for (int i = 0; i < buf.Length; i += 4096) buf[i] = (byte)(i & 0xFF);

            long totalBytes = (long)(totalMiB * 1024.0 * 1024.0);
            long perStream = totalBytes / streams;
            int hintErr = 0;
            long [] doneBytes = new long[streams];
            paths = new string[streams];
            var genSw = Stopwatch.StartNew();
            var threads = new Thread[streams];
            for (int s = 0; s < streams; s++) {
                int idx = s;
                threads[s] = new Thread(() => {
                    string path = Path.Combine(outDir, "probe-" + idx + "-" + Guid.NewGuid().ToString("N") + ".bin");
                    paths[idx] = path;
                    IntPtr h = CreateFileW(path, 0x40000000u, 1u, IntPtr.Zero, 2u, flags, IntPtr.Zero);
                    if (h == IntPtr.Zero || h == new IntPtr(-1)) {
                        throw new Exception("CreateFileW failed err=" + Marshal.GetLastWin32Error());
                    }
                    try {
                        if (ioHint >= 0) {
                            var info = new FILE_IO_PRIORITY_HINT_INFO { PriorityHint = ioHint };
                            if (!SetFileInformationByHandle(h, 12, ref info, 8))
                                hintErr = Marshal.GetLastWin32Error();
                        }
                        long written = 0, lastFlush = 0;
                        var localSw = Stopwatch.StartNew();
                        while (written < perStream) {
                            if (mplPauseAbove > 0 && lastMpl >= mplPauseAbove) {
                                Thread.Sleep(20);
                                continue;
                            }
                            int n = (int)Math.Min(buf.Length, perStream - written);
                            uint done = 0;
                            if (!WriteFile(h, buf, (uint)n, out done, IntPtr.Zero))
                                throw new Exception("WriteFile failed err=" + Marshal.GetLastWin32Error());
                            written += done;
                            doneBytes[idx] = written;
                            if (rateMiBs > 0) {
                                double targetMs = (written / (1024.0 * 1024.0)) / rateMiBs * 1000.0;
                                double delay = targetMs - localSw.ElapsedMilliseconds;
                                if (delay > 1) Thread.Sleep((int)delay);
                            }
                            if (flushEveryMs > 0 && localSw.ElapsedMilliseconds - lastFlush >= flushEveryMs) {
                                FlushFileBuffers(h);
                                lastFlush = localSw.ElapsedMilliseconds;
                            }
                        }
                        if (flushEveryMs > 0) FlushFileBuffers(h);
                    } finally {
                        CloseHandle(h);
                    }
                });
                threads[s].IsBackground = true;
                threads[s].Start();
            }
            foreach (var t in threads) t.Join();
            long genMs = genSw.ElapsedMilliseconds;
            Thread.Sleep(tailMs);
            stopSampler = true;
            sampler.Join(2000);
            long endMs = sw.ElapsedMilliseconds;

            Sample[] arr;
            lock (samples) arr = samples.ToArray();
            var lines = new List<string>();
            lines.Add("t_ms,e_mibs,mpl_mibs");
            double sum = 0, maxE = 0, maxMpl = 0, sumMpl = 0;
            int gt10 = 0, gt100 = 0;
            foreach (var s in arr) {
                sum += s.E; sumMpl += s.Mpl;
                if (s.E > maxE) maxE = s.E;
                if (s.Mpl > maxMpl) maxMpl = s.Mpl;
                if (s.E > 10) gt10++;
                if (s.E > 100) gt100++;
                lines.Add(s.T + "," + s.E.ToString("F5") + "," + s.Mpl.ToString("F3"));
            }
            double max300 = 0, max2s = 0, sum300 = 0, sum2s = 0;
            for (int i = 0; i < arr.Length; i++) {
                double s300 = 0, s2s = 0; int c300 = 0, c2s = 0;
                for (int j = i; j >= 0 && arr[i].T - arr[j].T <= 300; j--) { s300 += arr[j].E; c300++; }
                for (int j = i; j >= 0 && arr[i].T - arr[j].T <= 2000; j--) { s2s += arr[j].E; c2s++; }
                if (c300 > 0) { max300 = Math.Max(max300, s300 / c300); sum300 = Math.Max(sum300, s300 * sampleMs / 1000.0); }
                if (c2s > 0) { max2s = Math.Max(max2s, s2s / c2s); sum2s = Math.Max(sum2s, s2s * sampleMs / 1000.0); }
            }
            if (csvPath != "") File.WriteAllLines(csvPath, lines.ToArray());
            double mean = arr.Length > 0 ? sum / arr.Length : 0;
            double meanMpl = arr.Length > 0 ? sumMpl / arr.Length : 0;
            long actual = 0; foreach (var b in doneBytes) actual += b;
            return "GEN_MIB=" + (actual / (1024.0 * 1024.0)).ToString("F2")
                + " GEN_MS=" + genMs
                + " GEN_RATE_MIBS=" + (genMs > 0 ? (actual / (1024.0 * 1024.0)) / (genMs / 1000.0) : 0).ToString("F2")
                + " TOTAL_MS=" + endMs
                + " SAMPLES=" + arr.Length
                + " MEAN=" + mean.ToString("F3")
                + " MAX=" + maxE.ToString("F3")
                + " MAX300=" + max300.ToString("F3")
                + " MAX2S=" + max2s.ToString("F3")
                + " PEAK300_MIB=" + sum300.ToString("F2")
                + " PEAK2S_MIB=" + sum2s.ToString("F2")
                + " GT10=" + gt10 + " GT100=" + gt100
                + " MPL_MEAN=" + meanMpl.ToString("F2")
                + " MPL_MAX=" + maxMpl.ToString("F2")
                + " HINT_ERR=" + hintErr
                + " THREAD_BG=" + bgIo
                + " VOL_ERR=" + volErr
                + " VOL_FLUSHES=" + volFlushCount
                + " VOL_FLUSH_FAIL=" + volFlushFail;
        } finally {
            if (hVol != IntPtr.Zero) CloseHandle(hVol);
            foreach (var p in paths) if (p != null) { try { File.Delete(p); } catch {} }
            if (pcE != null) pcE.Dispose();
            if (pcMpl != null) pcMpl.Dispose();
        }
    }
}
'@
if (-not ('ELazyProbe' -as [type])) {
  if ($PSVersionTable.PSVersion.Major -ge 6) {
    Add-Type -AssemblyName System.Diagnostics.PerformanceCounter
    $refs = @([AppDomain]::CurrentDomain.GetAssemblies() | Where-Object { -not $_.IsDynamic -and $_.Location } | ForEach-Object { $_.Location } | Select-Object -Unique)
    Add-Type -TypeDefinition $src -ReferencedAssemblies $refs
  } else {
    Add-Type -TypeDefinition $src -ReferencedAssemblies @('System.dll')
  }
}

if (-not (Test-Path -LiteralPath $OutDir)) { New-Item -ItemType Directory -Path $OutDir -Force | Out-Null }
$modeBit = switch ($Mode) { 'buffered' { 0 } 'writethrough' { 1 } 'nobuffer' { 2 } }
if ($Mode -eq 'nobuffer') { $ChunkKiB = [math]::Max($ChunkKiB, 4); if (($ChunkKiB % 4) -ne 0) { $ChunkKiB = [int]([math]::Round($ChunkKiB / 4.0) * 4) } }
$res = [ELazyProbe]::Run($OutDir, $modeBit, $TotalMiB, $Streams, $ChunkKiB, $RateMiBs, $SampleMs, $TailMs, $IoHint, [bool]$BackgroundIoPriority, $FlushEveryMs, $MplPauseAboveMiB, $MplResumeBelowMiB, $VolFlushEveryMs, $VolFlushAboveMplMiB, $Csv)
"MODE=$Mode TOTAL_MIB=$TotalMiB STREAMS=$Streams CHUNK_KIB=$ChunkKiB RATE_MIBS=$RateMiBs TAIL_MS=$TailMs HINT=$IoHint FLUSH_EVERY_MS=$FlushEveryMs MPL_PAUSE=$MplPauseAboveMiB VOL_FLUSH_EVERY_MS=$VolFlushEveryMs VOL_FLUSH_ABOVE_MPL_MIB=$VolFlushAboveMplMiB"
$res

<#
.SYNOPSIS
  TTFT/latency profiler for the llama.cpp exact path (Q4_0 base + .klsb sidecar).

.DESCRIPTION
  Mirrors run_llama.ps1 (orphan sweep, parent-death watchdog, timeout job) but runs the
  KLSB exact mode via KALEIDOSCOPE_KLSB instead of materializing a BF16 cache. Captures
  wall time, prompt-eval (TTFT proxy) and decode throughput from llama-cli output,
  activation/fallback warnings, and appends one row per run to ttft_results.csv.

  See TTFT_ANALYSIS.md for the bottleneck map this harness measures against.

.PARAMETER Exe
  llama-cli.exe to run. Default: the CPU-only iteration build. For GPU runs pass the CUDA
  build (it is currently stale - rebuild first, see PORT_STATUS.md).

.PARAMETER Env
  Extra environment overrides for the run, e.g. @{KLSB_SEG_CACHE_MB='8192'}.

.PARAMETER TraceFile
  When set, KLSB_TRACE=<file> is exported: records (tensor,expert) touch runs for
  routing-oracle / prefetch-list analysis.

.EXAMPLE
  .\ttft_profile.ps1 -N 64
  .\ttft_profile.ps1 -Env @{KLSB_SEG_CACHE_MB='16384'} -TraceFile trace_cold.bin
  .\ttft_profile.ps1 -Exe 'C:\...\llama-q12b\build\bin\llama-cli.exe' -ExtraArgs @('-ngl','14')
#>
param(
    [string]$Model = "C:\Users\mmeadow\Documents\Kaleidoscope quant\Qwen4-35B-A3B-Q4_0.gguf",
    [string]$Klsb  = "C:\Users\mmeadow\Documents\Kaleidoscope quant\Qwen4-35B-A3B-engram.v2.klsb",
    [string]$Prompt = "The capital of France is",
    [int]$N = 16,
    [int]$Threads = 12,
    [string]$Exe = "C:\Users\mmeadow\AppData\Local\Temp\kilo\llama-q12b\build-cpu\bin\llama-cli.exe",
    [hashtable]$Env = @{},
    [string]$TraceFile = "",
    [int]$TimeoutSec = 3600,
    [string]$ResultsCsv = "C:\Users\mmeadow\Documents\Kaleidoscope quant\ttft_results.csv",
    [string[]]$ExtraArgs = @()
)

$ErrorActionPreference = "Stop"
$root = "C:\Users\mmeadow\Documents\Kaleidoscope quant"

# --- 0. pre-flight ---
if (-not (Test-Path -LiteralPath $Exe))  { throw "llama-cli not found: $Exe (build it first: Temp\kilo\build-cpu-llama.ps1)" }
if (-not (Test-Path -LiteralPath $Model)) { throw "model not found: $Model" }
if (-not (Test-Path -LiteralPath $Klsb))  { throw "sidecar not found: $Klsb" }

$fs = [IO.File]::OpenRead($Klsb)
$hdr = New-Object byte[] 20
$null = $fs.Read($hdr, 0, 20)
$fs.Close()
$magic = [Text.Encoding]::ASCII.GetString($hdr, 0, 4)
$klsbVer = [BitConverter]::ToUInt32($hdr, 4)
$klsbNent = [BitConverter]::ToUInt32($hdr, 8)
if ($magic -ne "KLSB") { throw "$Klsb is not a KLSB sidecar (magic '$magic')" }
if ($klsbVer -ne 2) {
    throw (("sidecar version {0} is not supported by the llama.cpp runtime (needs ver 2; engram.c:551 / klsb-cuda.cuh:154). " +
           "On-disk: engram.klsb=ver1 (rejected), engram.v2.klsb=ver2 (OK), engram.v4.klsb=ver4 (rejected, current producer default). " +
           "Use -Klsb ...\Qwen4-35B-A3B-engram.v2.klsb or implement v4 support (PORT_STATUS.md item 7). See TTFT_ANALYSIS.md section 2.") -f $klsbVer)
}
Write-Host "[ttft] sidecar OK: ver=$klsbVer nent=$klsbNent ($([IO.Path]::GetFileName($Klsb)))"

# KAL7 mode would conflict (init_klsb refuses when another mode owns the runtime)
if ($env:KALEIDOSCOPE_ENGRAM) { Write-Warning "KALEIDOSCOPE_ENGRAM is set; unsetting (KLSB mode owns the runtime)"; $env:KALEIDOSCOPE_ENGRAM = $null }

# --- 1. orphan sweep: same model path already running -> kill it ---
$modelLeaf = [IO.Path]::GetFileName($Model)
Get-CimInstance Win32_Process -Filter "Name='llama-cli.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -like "*$modelLeaf*" } |
    ForEach-Object {
        Write-Host "[ttft] killing stale llama-cli pid=$($_.ProcessId)"
        Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
    }

# --- 2. run bounded, capture everything ---
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$logDir = Join-Path $env:TEMP "kilo"
if (-not (Test-Path $logDir)) { $null = New-Item -ItemType Directory -Path $logDir -Force }
$log = Join-Path $logDir "ttft_run_$stamp.log"
$codeFile = [IO.Path]::GetTempFileName()
$ramFreeGb = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 1)

$cliArgs = @("-m", $Model, "-p", $Prompt, "-n", $N, "--temp", "0", "-t", $Threads, "--no-warmup", "-st")
$cliArgs += $ExtraArgs
$envStr = ($Env.GetEnumerator() | ForEach-Object { "$($_.Key)=$($_.Value)" }) -join ";"

Write-Host "[ttft] exe=$Exe"
Write-Host "[ttft] args: $($cliArgs -join ' ')"
Write-Host "[ttft] env overrides: $(if ($envStr) { $envStr } else { '(none)' })"
Write-Host "[ttft] RAM free at start: $ramFreeGb GB (cold/warm context)"
Write-Host "[ttft] timeout budget: ${TimeoutSec}s; log: $log"

$t0 = Get-Date
$job = Start-Job -ScriptBlock {
    param($e, $a, $lf, $cf, $envHash, $trace, $klsb)
    $env:KALEIDOSCOPE_KLSB = $klsb
    $env:KALEIDOSCOPE_PARENT_WATCH = "1"
    foreach ($k in $envHash.Keys) { Set-Item -Path "env:$k" -Value $envHash[$k] }
    if ($trace) { $env:KLSB_TRACE = $trace }
    & $e @a *>&1 | ForEach-Object { $_.ToString() } | Out-File -FilePath $lf -Encoding utf8
    Set-Content -LiteralPath $cf -Value $LASTEXITCODE
} -ArgumentList $Exe, $cliArgs, $log, $codeFile, $Env, $TraceFile, $Klsb

$done = Wait-Job -Job $job -Timeout $TimeoutSec
$wall = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
if (-not $done) {
    Write-Host "[ttft] TIMEOUT after ${TimeoutSec}s -- killing job (child exits via parent watchdog)"
    Stop-Job -Job $job
    Remove-Job -Job $job -Force
    Remove-Item -LiteralPath $codeFile -ErrorAction SilentlyContinue
    exit 124
}
Receive-Job -Job $job | Out-Null
Remove-Job -Job $job -Force
$rc = if (Test-Path -LiteralPath $codeFile) { [int](Get-Content -LiteralPath $codeFile) } else { -1 }
Remove-Item -LiteralPath $codeFile -ErrorAction SilentlyContinue

# --- 3. parse the log ---
$content = if (Test-Path -LiteralPath $log) { Get-Content -LiteralPath $log -Raw } else { "" }

$promptM = [regex]::Match($content, 'prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)[^\r\n]*?([\d.]+)\s*tokens per second')
$genM    = [regex]::Match($content, '(?m)^\s*eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)[^\r\n]*?([\d.]+)\s*tokens per second')
$totalM  = [regex]::Match($content, 'total time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)')

# MSVC builds log "[engram] klsb(msvc) active"; GCC builds log "[engram] klsb active". Match both.
$activation = if ($content -match '\[engram\] klsb' -or $content -match '\[klsb-cuda\] registry') { "ok" } else { "NOT-SEEN" }
$warnings = @()
foreach ($pat in @('unsupported version', 'need v2', '\[klsb\] FATAL', 'slab_budget', 'mmid_entry', 'no sidecar')) {
    $hits = [regex]::Matches($content, $pat)
    if ($hits.Count -gt 0) { $warnings += "$pat x$($hits.Count)" }
}

$row = [pscustomobject]@{
    run_ts       = (Get-Date -Format "yyyy-MM-dd HH:mm:ss")
    exe          = [IO.Path]::GetFileName([IO.Path]::GetDirectoryName($Exe)) + "\" + [IO.Path]::GetFileName($Exe)
    model        = $modelLeaf
    klsb         = [IO.Path]::GetFileName($Klsb)
    klsb_ver     = $klsbVer
    env          = $envStr
    threads      = $Threads
    n_requested  = $N
    wall_s       = $wall
    prompt_ms    = if ($promptM.Success) { [double]$promptM.Groups[1].Value } else { $null }
    prompt_toks  = if ($promptM.Success) { [int]$promptM.Groups[2].Value } else { $null }
    prompt_tps   = if ($promptM.Success) { [double]$promptM.Groups[3].Value } else { $null }
    gen_ms       = if ($genM.Success) { [double]$genM.Groups[1].Value } else { $null }
    gen_toks     = if ($genM.Success) { [int]$genM.Groups[2].Value } else { $null }
    gen_tps      = if ($genM.Success) { [double]$genM.Groups[3].Value } else { $null }
    total_ms     = if ($totalM.Success) { [double]$totalM.Groups[1].Value } else { $null }
    ram_free_gb  = $ramFreeGb
    activation   = $activation
    warnings     = ($warnings -join "; ")
    trace        = $TraceFile
    exit_code    = $rc
    log          = $log
}

if (-not (Test-Path -LiteralPath $ResultsCsv)) {
    $row | Export-Csv -Path $ResultsCsv -NoTypeInformation
} else {
    $row | Export-Csv -Path $ResultsCsv -NoTypeInformation -Append
}

# --- 4. summary ---
Write-Host ""
Write-Host "================ TTFT run summary ================"
Write-Host ("activation      : {0}" -f $row.activation)
if ($warnings) { Write-Host ("warnings        : {0}" -f $row.warnings) }
if ($promptM.Success) {
    Write-Host ("prompt (TTFT)   : {0:N0} ms / {1} tok = {2:N2} tok/s" -f $row.prompt_ms, $row.prompt_toks, $row.prompt_tps)
} else { Write-Host "prompt (TTFT)   : not parsed (check log)" }
if ($genM.Success) {
    Write-Host ("decode          : {0:N0} ms / {1} tok = {2:N2} tok/s" -f $row.gen_ms, $row.gen_toks, $row.gen_tps)
}
Write-Host ("wall / total    : {0:N1} s / {1:N0} ms" -f $wall, $(if ($totalM.Success) { $row.total_ms } else { -1 }))
Write-Host ("exit code       : {0}" -f $rc)
Write-Host ("results csv     : {0}" -f $ResultsCsv)
Write-Host ("full log        : {0}" -f $log)
Write-Host "=================================================="
exit $rc
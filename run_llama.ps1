<#
.SYNOPSIS
  Orphan-proof launcher for the patched llama-cli (Kaleidoscope).

.DESCRIPTION
  1. Orphan sweep: kills any pre-existing llama-cli.exe instance started
     with the same model path (leftovers from killed wrapper shells).
  2. First-run materialization (unless KALEIDOSCOPE_NO_MATERIALIZE=1):
     if KALEIDOSCOPE_ENGRAM points at a sidecar whose BF16 cache file is
     missing, runs the proven parallel restore once; later runs use the
     cache file directly (tier-3-class streaming speed, exact tokens).
  3. Sets KALEIDOSCOPE_PARENT_WATCH=1 so the child exits the moment this
     launcher dies (patched llama-cli watchdog) -- orphans cannot occur.
#>
param(
    [Parameter(Mandatory = $true)][string]$Model,
    [string]$Prompt = "The capital of France is",
    [int]$N = 16,
    [string]$Ub = "",
    [int]$Threads = 12,
    [string[]]$ExtraArgs = @()
)

$ErrorActionPreference = "Stop"
$root = "C:\Users\mmeadow\Documents\Kaleidoscope quant"
$exe = "C:\Users\mmeadow\AppData\Local\Temp\kilo\llama-q12b\build\bin\llama-cli.exe"
$py = "C:\Users\mmeadow\AppData\Local\Programs\Python\Python311\python.exe"
$env:PATH = "C:\msys64\usr\bin;$env:PATH"

# --- 1. orphan sweep: same model path already running -> kill it ---
$modelLeaf = Split-Path -Leaf $Model
Get-CimInstance Win32_Process -Filter "Name='llama-cli.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -like "*$modelLeaf*" } |
    ForEach-Object {
        Write-Host "[run_llama] killing stale llama-cli pid=$($_.ProcessId)"
        Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
    }

# --- 2. first-run materialization ---
$useModel = $Model
if ($env:KALEIDOSCOPE_ENGRAM -and $env:KALEIDOSCOPE_NO_MATERIALIZE -ne "1") {
    $kal = $env:KALEIDOSCOPE_ENGRAM
    $cache = Join-Path (Split-Path $kal -Parent) ((Split-Path $kal -Leaf) -replace '\.kal7$', '.bf16.gguf')
    if (-not (Test-Path -LiteralPath $cache)) {
        Write-Host "[run_llama] materializing $cache (one-time restore, ~15 min)..."
        & $py -u "$root\streaming_kaleidoscope.py" restore $Model $kal -o $cache
        if ($LASTEXITCODE -ne 0) { throw "restore failed exit=$LASTEXITCODE" }
    }
    Write-Host "[run_llama] using materialized cache: $cache"
    $useModel = $cache
    $env:KALEIDOSCOPE_ENGRAM = $null
}

# --- 3. parent-death watchdog + launch (this script stays the parent) ---
$env:KALEIDOSCOPE_PARENT_WATCH = "1"
$cliArgs = @("-m", $useModel, "-p", $Prompt, "-n", $N, "--temp", "0", "-t", $Threads, "--no-warmup", "-st")
if ($Ub) { $cliArgs += @("-ub", $Ub) }
$cliArgs += $ExtraArgs
& $exe @cliArgs
exit $LASTEXITCODE

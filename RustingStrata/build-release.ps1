param(
  [switch]$OnC,
  [switch]$SeedFromE,
  [switch]$PacedCopyToE,
  [double]$PaceMiBs = 0.5,
  [int]$Jobs = 1,
  [int]$ChunkKiB = 256,
  [switch]$DryRun
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $MyInvocation.MyCommand.Path
$envTarget = 'E:\cargo-target\rustingstrata'
$cTarget = 'C:\cargo-target\rustingstrata-release'
if ($env:STRATA_RELEASE_ON_C -eq '1') { $OnC = $true }
if ($PacedCopyToE -and -not $OnC) { throw '-PacedCopyToE requires -OnC' }
$target = if ($OnC) { $cTarget } else { $envTarget }
$env:CARGO_TARGET_DIR = $target
$env:CARGO_BUILD_JOBS = "$Jobs"
$env:CARGO_PROFILE_RELEASE_DEBUG = '0'
$env:CARGO_PROFILE_TEST_DEBUG = '0'
if (-not $OnC) {
  Write-Host "RELEASE_TARGET=$target (E: writes will exceed 1 MiB/s; use -OnC to eliminate them)"
}
if ($OnC -and $SeedFromE -and -not (Test-Path -LiteralPath (Join-Path $cTarget 'release'))) {
  if ($DryRun) {
    Write-Host "WOULD_SEED $envTarget -> $cTarget"
  } else {
    New-Item -ItemType Directory -Path (Split-Path -Parent $cTarget) -Force | Out-Null
    $sw = [Diagnostics.Stopwatch]::StartNew()
    Copy-Item -LiteralPath $envTarget -Destination $cTarget -Recurse -Force
    Write-Host "SEEDED $envTarget -> $cTarget in $([math]::Round($sw.Elapsed.TotalSeconds,1))s"
  }
}
if ($DryRun) {
  Write-Host "WOULD_BUILD cargo +1.95.0 build --release --bins CARGO_TARGET_DIR=$target CARGO_BUILD_JOBS=$Jobs"
  exit 0
}
$sw = [Diagnostics.Stopwatch]::StartNew()
if ($OnC) { New-Item -ItemType Directory -Path $target -Force | Out-Null }
& cargo '+1.95.0' 'build' '--release' '--bins'
$rc = $LASTEXITCODE
Write-Host "BUILD_EXIT=$rc WALL=$([math]::Round($sw.Elapsed.TotalSeconds,1))s TARGET=$target"
if ($rc -ne 0) { exit $rc }
if ($PacedCopyToE) {
  $srcRel = Join-Path $cTarget 'release'
  $dstRel = Join-Path $envTarget 'release'
  New-Item -ItemType Directory -Path $dstRel -Force | Out-Null
  $paceBytes = $PaceMiBs * 1MB
  $chunkBytes = [int]($ChunkKiB * 1KB)
  $total = 0L
  $pSw = [Diagnostics.Stopwatch]::StartNew()
  $files = @(Get-ChildItem -LiteralPath $srcRel -File | Where-Object { $_.Name -match '^(librusting_strata\.rlib|rustingstrata\.(exe|pdb|d)|librusting_strata\.d)$' })
  foreach ($f in $files) {
    $tmp = Join-Path $dstRel ($f.Name + '.paced')
    $fsIn = [System.IO.File]::OpenRead($f.FullName)
    $fsOut = New-Object System.IO.FileStream($tmp, [System.IO.FileMode]::Create, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None, 1)
    try {
      $buf = New-Object byte[] $chunkBytes
      while (($n = $fsIn.Read($buf, 0, $chunkBytes)) -gt 0) {
        $fsOut.Write($buf, 0, $n)
        $fsOut.Flush($true)
        $total += $n
        $due = $total / $paceBytes
        $remain = $due - $pSw.Elapsed.TotalSeconds
        if ($remain -gt 0) { Start-Sleep -Seconds $remain }
      }
    } finally {
      $fsOut.Dispose()
      $fsIn.Dispose()
    }
    Move-Item -LiteralPath $tmp -Destination (Join-Path $dstRel $f.Name) -Force
    Write-Host "PACED $($f.Name) $($f.Length) bytes"
  }
  $el = [math]::Max($pSw.Elapsed.TotalSeconds, 0.001)
  Write-Host "PACED_COPY_MB=$([math]::Round($total/1MB,1)) WALL=$([math]::Round($el,1))s EFFECTIVE_MIBS=$([math]::Round($total/1MB/$el,3))"
}

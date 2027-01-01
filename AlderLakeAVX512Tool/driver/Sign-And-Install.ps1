<#
.SYNOPSIS
  EXPERIMENTAL: test-sign AldAvx512Drv.sys, trust the cert, enable test
  signing and start the driver service. Run ELEVATED.

.WARNING -- READ FIRST
  * Test-signed drivers only load with Secure Boot OFF and Memory
    Integrity (HVCI) OFF. This script does NOT change those; you must
    do it yourself in BIOS setup / Windows Security settings, knowing
    it permanently weakens boot-time protection while enabled.
  * The primary no-flash path (patched mcupdate dll) needs none of
    this. Only use this driver for the MSR 0xAF-clear / runtime-load
    experiments described in msr_client.py.
  * Undo: .\Sign-And-Install.ps1 -Uninstall  (stops service, removes
    cert, testsigning off; still reboot + re-enable Secure Boot/HVCI
    yourself afterwards).
#>
param([switch]$Uninstall)

$ErrorActionPreference = 'Stop'
$svc = 'AldAvx512'
$sys = Join-Path $PSScriptRoot 'AldAvx512Drv.sys'
$signtool = 'C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\signtool.exe'
if (-not (Test-Path $signtool)) {
    # Fallback for guests/machines without the WDK: bundled signtool.exe
    # (vmtest\tools\ next to this script's parent folder, or beside it).
    foreach ($cand in @("$PSScriptRoot\..\tools\signtool.exe", "$PSScriptRoot\signtool.exe")) {
        if (Test-Path $cand) { $signtool = $cand; break }
    }
}
$subj = 'CN=AlderLakeAVX512Tool Test'

function Assert-Admin {
    $id = [Security.Principal.WindowsIdentity]::GetCurrent()
    $p = New-Object Security.Principal.WindowsPrincipal($id)
    if (-not $p.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
        throw 'Run this elevated (Run as administrator).'
    }
}

Assert-Admin

if ($Uninstall) {
    sc.exe stop $svc 2>$null | Out-Null
    sc.exe delete $svc 2>$null | Out-Null
    Get-ChildItem Cert:\LocalMachine\TrustedPeople |
        Where-Object { $_.Subject -eq $subj } |
        ForEach-Object { Remove-Item "Cert:\LocalMachine\TrustedPeople\$($_.Thumbprint)" }
    bcdedit.exe /set testsigning off | Out-Null
    Write-Host 'Uninstalled. Reboot, then re-enable Secure Boot + Memory Integrity yourself.'
    return
}

if (-not (Test-Path $sys)) { throw "build first: $sys missing (run build_driver.bat)" }
if (-not (Test-Path $signtool)) { throw "signtool not found at $signtool (install the WDK)" }

$cert = Get-ChildItem Cert:\LocalMachine\My |
    Where-Object { $_.Subject -eq $subj } | Select-Object -First 1
if (-not $cert) {
    $cert = New-SelfSignedCertificate -Type CodeSigningCert -Subject $subj `
        -CertStoreLocation Cert:\LocalMachine\My -HashAlgorithm SHA256 `
        -KeySpec Signature -KeyUsage DigitalSignature -NotAfter (Get-Date).AddYears(3)
    Write-Host "created test cert $($cert.Thumbprint)"
}
Export-Certificate -Cert $cert -FilePath "$PSScriptRoot\AldAvx512Test.cer" | Out-Null
Import-Certificate -FilePath "$PSScriptRoot\AldAvx512Test.cer" `
    -CertStoreLocation Cert:\LocalMachine\TrustedPeople | Out-Null

& $signtool sign /fd SHA256 /sm /s MY /sha1 $cert.Thumbprint $sys
if ($LASTEXITCODE -ne 0) { throw 'signtool failed' }
& $signtool verify /v /kp $sys

$ts = bcdedit.exe /set testsigning on 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Warning "testsigning was NOT set: $ts"
    Write-Warning 'With Secure Boot ON this BCD value is protected by Secure Boot policy.'
    Write-Warning 'Correct order: run PrepareBoot.ps1 (elevated), reboot, disable Secure'
    Write-Warning 'Boot in BIOS setup, reboot into Windows, THEN re-run this script.'
}
sc.exe stop $svc 2>$null | Out-Null
sc.exe delete $svc 2>$null | Out-Null
sc.exe create $svc type= kernel start= demand binPath= "`"$sys`""
if ($LASTEXITCODE -ne 0) { throw "sc.exe create $svc failed (exit $LASTEXITCODE)" }
Write-Host "Verified service configuration (sc.exe qc $svc):"
sc.exe qc $svc
if ($LASTEXITCODE -ne 0) { throw "sc.exe qc $svc failed (exit $LASTEXITCODE)" }
Write-Host 'Service created (demand start). Reboot with Secure Boot OFF and Memory'
Write-Host 'Integrity OFF, then:  sc start AldAvx512   and   py msr_client.py survey'

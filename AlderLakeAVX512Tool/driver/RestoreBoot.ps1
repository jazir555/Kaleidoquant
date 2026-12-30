<#
.SYNOPSIS
  Undo PrepareBoot.ps1 + test signing, back to stock boot security.
  Run ELEVATED. Order matters -- do this only AFTER Secure Boot has
  been re-enabled in BIOS setup if you disabled it there:
    1. BIOS setup: Secure Boot = Enabled (back in firmware first)
    2. Run this script elevated
    3. Reboot
  Note: while Secure Boot is ON, Windows protects the testsigning
  BCD value, so "testsigning off" may report protected-by-policy --
  that simply means it was never on (or is already off). The
  hypervisorlaunchtype/vsmlaunchtype Auto restores are the load-
  bearing changes here.
#>
$ErrorActionPreference = 'Stop'
$id = [Security.Principal.WindowsIdentity]::GetCurrent()
if (-not (New-Object Security.Principal.WindowsPrincipal($id)).IsInRole(
        [Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Run elevated (Run as administrator).'
}
bcdedit.exe /set testsigning off
bcdedit.exe /set hypervisorlaunchtype auto
bcdedit.exe /set vsmlaunchtype auto
Write-Host 'Restored. Reboot once more to bring the hypervisor/VSM launch back.'
bcdedit.exe /enum | Select-String 'hypervisorlaunchtype|vsmlaunchtype|testsigning'

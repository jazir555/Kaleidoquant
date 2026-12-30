<#
.SYNOPSIS
  Prepare this machine to boot with Secure Boot DISABLED (needed once,
  to load the test-signed AldAvx512 driver). Run ELEVATED.

  Why: this machine (Windows 11 26300, VBS enabled, BCD vsmlaunchtype
  Auto) does not boot when Secure Boot is turned off in firmware --
  the VBS/secure-kernel launch chain is tied to Secure Boot. Turning
  the hypervisor/VSM launch off in BCD removes that dependency.
  BitLocker is OFF on this machine (verified: C: FullyDecrypted), so
  no PCR recovery prompt is involved.

  This changes ONLY the next-boot launch types (reversible with
  RestoreBoot.ps1). It does not touch Secure Boot itself -- do that
  in BIOS setup after running this script, then reboot.
#>
$ErrorActionPreference = 'Stop'
$id = [Security.Principal.WindowsIdentity]::GetCurrent()
if (-not (New-Object Security.Principal.WindowsPrincipal($id)).IsInRole(
        [Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Run elevated (Run as administrator).'
}
bcdedit.exe /set hypervisorlaunchtype off
bcdedit.exe /set vsmlaunchtype off
Write-Host ''
Write-Host 'hypervisorlaunchtype/vsmlaunchtype are now Off for next boot.'
Write-Host 'Next: reboot once (Secure Boot still ON) and confirm Windows boots.'
Write-Host 'Then: BIOS setup -> Settings > Security > Secure Boot = Disabled'
Write-Host '      (also Boot > Fast Boot = Disabled, Boot Mode = UEFI), reboot.'
Write-Host 'Windows should now boot with Secure Boot off. Then run'
Write-Host 'Sign-And-Install.ps1 elevated (testsigning can now be set), reboot,'
Write-Host 'sc start AldAvx512, and run the probe.'
Write-Host 'Undo everything afterwards with RestoreBoot.ps1 + re-enable Secure Boot.'
bcdedit.exe /enum | Select-String 'hypervisorlaunchtype|vsmlaunchtype|testsigning'

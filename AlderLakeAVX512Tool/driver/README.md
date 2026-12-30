# AldAvx512Drv — experimental MSR/microcode driver (NOT the primary path)

The primary, no-flash path is the patched `mcupdate_GenuineIntel.dll`
(see `../README.md`). This driver exists only for the fallback scenario
where the trial microcode loads early but the FSP's MSR 0xAF E-core gate
still blocks execution, and for lab experiments (surveying per-CPU
microcode revision / MSR 0xAF, testing whether the CPU accepts a
runtime microcode load).

## What it does

| IOCTL (via `msr_client.py`) | Effect |
|---|---|
| `survey` | MSR 0x8B>>32 (loaded µcode rev) and MSR 0xAF per logical CPU, via IPI rendezvous |
| `clear-af` | MSR 0xAF &= ~3 on all CPUs (old values reported). Bits 0/1 are the AVX2/AVX-512 disable bits per the Win-Raid guide; other bits preserved |
| `load-ucode FILE` | Validate blob (sig 90672, hdr v1, dword checksum 0), then WRMSR 0x79 on all CPUs. **Refuses a lower/equal revision unless `--allow-downgrade` is passed** — mirroring the loader policy; the hardware is the second gate |
| `read-msr 0xAF` | Single-CPU MSR read |
| `probe-zmm [--cpu N]` | **Definitive datapath probe** on one pinned CPU: forces XCR0 bits 5–7 + clears MSR 0xAF bits 0–1, executes one `vpaddd zmm` inside SEH at HIGH_LEVEL, verifies the result, restores both registers exactly. `ok=1` = 512-bit datapath physically executes (mask-only disable); illegal-instruction = fused off (or you pinned an E-core — retest on a P-core) |

## Build (already built here; rebuild anytime)

```
build_driver.bat        # VS2022 BuildTools + WDK 10.0.26100.0, direct cl/link
```

Verified build on the development machine (2022 BuildTools, CL 14.44,
WDK 26100): `AldAvx512Drv.sys` produced, test-signing pipeline verified
with signtool (signature embeds; trust requires the elevated import).

## Install — security downgrades required, by design explicit

```
Sign-And-Install.ps1        # ELEVATED: creates/loads test cert, signs .sys,
                            # trusts cert, bcdedit testsigning on, creates service
```

Then **you** must, acknowledging the risk: disable Secure Boot in BIOS
setup and Memory Integrity (HVCI) in Windows Security, reboot, then
`sc start AldAvx512`. With Secure Boot/HVCI on, Windows refuses the
test-signed driver (expected: error 577/1275). Nothing in this tool
changes those settings for you.

**Order on this machine (measured):**
1. `PrepareBoot.ps1` (elevated) — sets
   `hypervisorlaunchtype/vsmlaunchtype off`. Without this, this
   machine does not boot at all with Secure Boot off (VBS launch is
   tied to Secure Boot; BitLocker is off/not involved). Reboot once
   with Secure Boot still on and confirm normal boot.
2. BIOS setup: Secure Boot = Disabled (Fast Boot off, Boot Mode UEFI).
   Reboot — Windows now boots with Secure Boot off.
3. `Sign-And-Install.ps1` (elevated) — `bcdedit /set testsigning on`
   only succeeds now (with Secure Boot on it fails with
   *"protected by Secure Boot policy"*, verified). Reboot.
4. `sc start AldAvx512`, then `py msr_client.py probe-zmm --cpu 0`.
5. Cleanup: BIOS Secure Boot = Enabled → `RestoreBoot.ps1` (elevated)
   → reboot. (`Sign-And-Install.ps1 -Uninstall` removes cert/service.)

Undo: `Sign-And-Install.ps1 -Uninstall`, reboot, re-enable Secure
Boot + Memory Integrity.

## Hard limits (why this is not the product path)

- A driver loads **after** kernel feature enumeration. If the boot
  microcode was ≥0x18, the kernel sized XSAVE without ZMM/opmask state
  and set XCR0 without bits 5–7. Clearing MSR 0xAF or loading a new
  microcode afterwards cannot retroactively fix that safely.
- AVX-512 code landing on an E-core faults (#UD). Runtime experiments
  must pin workloads to P-core logical processors.
- Runtime load of a *lower* revision is expected to be refused by CPU
  versioning (that's the point of the FF-in-mcupdate design); the
  `--allow-downgrade` flag exists to test that boundary, not as a
  supported feature.

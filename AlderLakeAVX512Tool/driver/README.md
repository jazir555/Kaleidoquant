# AldAvx512Drv — experimental MSR/microcode driver (NOT the primary path)

The primary, no-flash path is the patched `mcupdate_GenuineIntel.dll`
(see `../README.md`). This driver exists only for the fallback scenario
where the trial microcode loads early but the FSP's MSR 0xAF E-core gate
still blocks execution, and for lab experiments (surveying per-CPU
microcode revision / MSR 0xAF, testing whether the CPU accepts a
runtime microcode load).

**Provenance:** base = reviewer `geminifixedfiles` trio + security
deltas (`WRITE_MSR` removal, SDDL secure device); installer/test/tool
files remain the subagent versions.

## What it does

| IOCTL (via `msr_client.py`) | Effect |
|---|---|
| `survey` | MSR 0x8B>>32 (loaded µcode rev) and MSR 0xAF per logical CPU, via IPI rendezvous |
| `clear-af` | MSR 0xAF &= ~3 on all CPUs (old values reported). Bits 0/1 are the AVX2/AVX-512 disable bits per the Win-Raid guide; other bits preserved |
| `load-ucode FILE` | Validate blob (sig 90672, hdr v1, dword checksum 0), then WRMSR 0x79 on all CPUs. **Refuses a lower/equal revision unless `--allow-downgrade` is passed** — mirroring the loader policy; the hardware is the second gate |
| `read-msr 0xAF` | Single-CPU MSR read |
| `probe-zmm [--cpu N \| --all]` | **Staged datapath probe** on a driver-pinned CPU (client sends `PROBE_REQ {Cpu, Reserved}`; the driver pins with `KeSetSystemGroupAffinityThread` inside the driver, so no client-side thread pinning is involved): reads XCR0/MSR 0xAF, clears MSR 0xAF bits 0–1, enables XCR0 bits 5–7, then tries `kmov` and both ZMM halves under SEH, verifying each; XCR0/MSR 0xAF are restored exactly afterwards. `--all` probes every logical CPU reported by `survey`. Returns the 104-byte `PROBE_RES` below (`PassedMask` stage bits plus per-stage exception fields), and the client prints exactly one `VERDICT:` line per CPU — see "Staged probe" |

## Wire contract (padding strides are part of it)

The C structs carry natural alignment padding. The client must match the
**strides**, not packed sizes — a packed `<IQ` (12-byte) read silently
misaligns every entry after the first:

| Buffer | Layout | Client buffer |
|---|---|---|
| `CPU_VAL` (survey/`clear-af`) | 8-byte header (`count`, msr) + 64 entries × **16 bytes**: `UINT32 Cpu` + `UINT32 Exc` + `UINT64 Value` | `8 + 64*16 = 1032`, unpack `<IIQ` at `8 + i*16` |
| `LOAD_RES_CPU` (`load-ucode`) | 8-byte header + 64 entries × **24 bytes**: `UINT32 Cpu` + `UINT32 Exc` + `UINT64 Before` + `UINT64 After` | `8 + 64*24 = 1544`, unpack `<IIQQ` at `8 + i*24` |
| `MSR_RES` (`read-msr`) | **16 bytes**: `UINT64 Value` + `UINT32 Exc` + `UINT32 Reserved` | 16, unpack `<QII` |
| `PROBE_RES` (`probe-zmm`) | **104 bytes**: 10×`UINT32` + 2×`UINT64` + 10×`UINT32` + `UINT64` little-endian (`<IIIIIIIIIIQQIIIIIIIIQII`) | 104 |

**Fault reporting:** `CPU_VAL` carries a real `Exc` field alongside
`Value`, and `MSR_RES` likewise carries `Exc` beside `Value` (with
`Reserved` padding it out to 16 bytes). If the driver could not read an
MSR / XCR0 stage on a CPU, `Exc` holds the NTSTATUS exception code
(e.g. `0xC0000096` `#GP`); `Value` is then not a real MSR value and
must never be treated as one. The client checks `Exc` first and prints
the fault (in `survey`, `clear-af`, and `read-msr`) instead of
shifting/masking `Value`.

### `PROBE_RES` (104 bytes, `<IIIIIIIIIIQQIIIIIIIIQII`, in order)

Offsets in bytes; every field is `UINT32` unless marked `UINT64`.

| Offset | Field | Meaning |
|---|---|---|
| +0 | `Cpu` | logical CPU actually probed (driver-pinned) |
| +4 | `PassedMask` | stage bits: bit0=`READ_PRE` (1<<0), bit1=`WRMSR_AF` (1<<1), bit2=`XSETBV_E0` (1<<2), bit3=`KMOV` (1<<3), bit4=`ZMM_LO` (1<<4), bit5=`ZMM_HI` (1<<5), bit6=`DATA_MATCH` (1<<6), bit7=`RESTORE` (1<<7), bit8=`ZMM_HI_VL` (1<<8) |
| +8 | `FirstFailStage` | 0=none, 1=`read_pre`, 2=`wrmsr_af`, 3=`xsetbv_e0`, 4=`kmov`, 5=`zmm_lo`, 6=`zmm_hi`, 7=`restore`, 8=`zmm_hi_vl` |
| +12 | `ExceptionCode` | NTSTATUS of `FirstFailStage` (client field `exc`; 0 if none) |
| +16 | `Cpuid7EbxBefore` | CPUID.7.0:EBX before clearing MSR 0xAF (AVX-512F is bit16) |
| +20 | `Cpuid7EbxAfter` | CPUID.7.0:EBX after clearing MSR 0xAF |
| +24 | `CpuidDEaxBefore` | CPUID.0Dh.0:EAX before (XCR0-valid bits are [7:5]) |
| +28 | `CpuidDEaxAfter` | CPUID.0Dh.0:EAX after |
| +32 | `Cpuid1Ecx` | CPUID.1.0:ECX (bit27=OSXSAVE, bit28=AVX) |
| +36 | `XsetbvMaskAccepted` | per-bit results: which of 0x20/0x40/0x80 `XSETBV` accepted individually, returned as a mask of those bits |
| +40 | `Xcr0Before` (`UINT64`) | XCR0 before the probe touched it |
| +48 | `AfBefore` (`UINT64`) | MSR 0xAF before the probe touched it |
| +56 | `XsetbvExc` | exception from `xsetbv(xcr0old \| 0xE0)` |
| +60 | `KmovExc` | exception from the kmov probe |
| +64 | `ZmmLoExc` | exception from the zmm_lo probe |
| +68 | `ZmmHiExc` | exception from the zmm_hi probe |
| +72 | `WrmsrAfExc` | exception from `wrmsr(0xAF, afold & ~3)` |
| +76 | `KmovResult` | kmov readback value (expected low 16 bits `0xA5A5`) |
| +80 | `MatchLo` | 1 if zmm0/1 output == 2×in |
| +84 | `MatchHi` | 1 if zmm16/17 output == 2×in |
| +88 | `RestoreExc` (`UINT64`) | low32 = xsetbv restore exception, high32 = wrmsr-0xAF restore exception |
| +96 | `ZmmHiVlExc` | exception from the zmm_hi_vl (AVX512VL ymm16/17) probe |
| +100 | `MatchHiVl` | 1 if ymm16/17 output == 2×in (low 8 lanes) |

`DATA_MATCH` (bit6) is set only when both `MatchLo` and `MatchHi` are
1 — execution bits and match bits are reported separately, so
"executed" and "correct" are distinguishable in one dump.

## Staged probe: stages, exception codes, verdicts

Stages run in order on the driver-pinned CPU (affinity is set inside
the driver via `PROBE_REQ.Cpu` → `KeSetSystemGroupAffinityThread`);
`FirstFailStage` names the first failure, `PassedMask` has a bit per
completed stage, and each stage also reports its own `*Exc` field
(`WrmsrAfExc`/`XsetbvExc`/`KmovExc`/`ZmmLoExc`/`ZmmHiExc`/`ZmmHiVlExc`), so no
failure is collapsed into a single code:

1. `read_pre` — read MSR 0xAF and XCR0 (`XGETBV`; requires OSXSAVE),
   having sampled CPUID.1.0:ECX / CPUID.7.0:EBX / CPUID.0Dh.0:EAX.
2. `wrmsr_af` — clear MSR 0xAF bits 0–1, then re-sample
   CPUID.7.0:EBX / CPUID.0Dh.0:EAX.
3. `xsetbv_e0` — probe `XSETBV` with each of 0x20/0x40/0x80
   individually (recorded per-bit in `XsetbvMaskAccepted`), then set
   XCR0 bits 5–7 together via `xsetbv(xcr0old | 0xE0)`
   (opmask/ZMM_hi256/ZMM_hi16).
4. `kmov` — one mask-register instruction, readback checked
   (`KmovResult`, expected low 16 bits `0xA5A5`).
5. `zmm_lo` — low half of a `vpaddd zmm` on zmm0/1 (result verified
   in `MatchLo`).
6. `zmm_hi` — high half of a `vpaddd zmm` on zmm16/17 (result
   verified in `MatchHi`, computed before stage 6b reuses the output
   buffer). `DATA_MATCH` is set when both match.
6b. `zmm_hi_vl` — EVEX 256-bit `vpaddd` on ymm16/17 (AVX512VL, upper
   bank; result verified in `MatchHiVl`). XCR0[7:5] are coupled — all
   three bits are forced together at stage 3 — so this stage separates
   "512-bit datapath fused" (VL executes, `zmm_hi` #UDs) from "all EVEX
   decode gated" (VL #UDs too).
7. `restore` — restore XCR0 and MSR 0xAF exactly; `RestoreExc`
   packs both restore exceptions (low32 xsetbv, high32 wrmsr-0xAF).

Exception codes seen at a failing stage:

| Code | Meaning |
|---|---|
| `0xC0000096` | `#GP` — privileged instruction (`STATUS_PRIVILEGED_INSTRUCTION`) |
| `0xC000001D` | `#UD` — illegal instruction (`STATUS_ILLEGAL_INSTRUCTION`) |
| `0xC00000BB` | `STATUS_NOT_SUPPORTED` (e.g. OSXSAVE absent at `read_pre`/`xsetbv_e0`) |

Verdict reading (`msr_client.py` `print_probe()` prints exactly one
`VERDICT:` line per CPU, chosen in this order from `PassedMask` /
`FirstFailStage` / `ExceptionCode`):

- **`ZMM_LO` + `ZMM_HI` + `DATA_MATCH` all set** →
  `VERDICT: 512-bit datapath executes despite CPUID masking`
- **`FirstFailStage` 3** →
  `VERDICT: XCR0 enablement blocked at XSETBV (<exc>) - datapath not judged by this probe`
  (`<exc>` is the formatted exception, e.g. `#GP` or `NOT_SUPPORTED` when
  OSXSAVE is absent.) Nothing about the EVEX datapath follows from this.
- **`FirstFailStage` 5/6 with `ExceptionCode` `0xC000001D`** →
  if `MatchHiVl` is set: `VERDICT: 512-bit EVEX gated/fused but 256-bit AVX512VL (ymm16/17) executes - fuse kills 512-bit datapath only`;
  otherwise `VERDICT: EVEX illegal instruction (#UD) - ZMM datapath gated/fused`
- **`FirstFailStage` 4 with `ExceptionCode` `0xC000001D`** →
  `VERDICT: opmask illegal instruction (#UD) - opmask path gated`
- **`FirstFailStage` 8 with `ExceptionCode` `0xC000001D`** →
  `VERDICT: AVX512VL illegal instruction (#UD) on upper bank - EVEX decode gated beyond 512-bit width`
- **`FirstFailStage` 1** →
  `VERDICT: pre-stage fault reading MSR 0xAF/XCR0 (<exc>)`
- **`FirstFailStage` 2** →
  `VERDICT: MSR 0xAF write fault (<exc>)`
- **Otherwise** →
  `VERDICT: see stage table above (match bits separate executed-vs-correct)`
  e.g. executed-but-wrong (exception 0 but `MatchLo`/`MatchHi`/
  `KmovResult` verification failed) or a restore-only failure —
  read the stage/`*Exc`/match fields above rather than guessing.

## Security posture

- **No arbitrary MSR write.** `IOCTL_ALD_WRITE_MSR` returns
  `STATUS_NOT_SUPPORTED`: arbitrary MSR write has been **removed** —
  there is no IOCTL that writes a caller-chosen MSR (the `CTL_CODE`
  define is kept so the other IOCTL numbers are unchanged). The
  remaining IOCTLs perform only their fixed, named operations.
- **Secured device.** The device object is created with an
  admin/SYSTEM-only SDDL (`D:P(A;;GA;;;BA)(A;;GA;;;SY)`) via
  `IoCreateDeviceSecure`, so only administrators (and SYSTEM) can open
  it at all — being able to reach the service is not enough, and the
  client still must run elevated. `IoCreateDeviceSecure` is
  runtime-resolved (`MmGetSystemRoutineAddress`) and the driver
  **fails closed** if it is absent (`DriverEntry` returns an error
  and creates no device): WDK 26100's `ntoskrnl.lib` does not carry
  `IoCreateDeviceSecure` — it is provided via `wdmsec.lib` as
  `WdmlibIoCreateDeviceSecure`, which `build_driver.bat`'s fixed
  `/NODEFAULTLIB` link line cannot pull in — but `ntoskrnl.exe`
  exports it at runtime.
- **Uninstall promptly after testing.** Test-signing + Secure Boot/HVCI
  off is a standing hole, not a lab bench state. As soon as an experiment
  is done: `Sign-And-Install.ps1 -Uninstall`, reboot, and re-enable
  Secure Boot + Memory Integrity (see Install below). Do not leave this
  test-signed driver installed/loaded on a machine in normal use.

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

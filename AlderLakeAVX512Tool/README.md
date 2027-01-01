# Alder Lake AVX-512 Tool — purely in Windows, no BIOS flash

Restores AVX-512F on Alder Lake (CPUID `90672`) **without flashing
anything**, by using the one load point Windows itself trusts early
enough: the OS loader's microcode payload,
`C:\Windows\System32\mcupdate_GenuineIntel.dll`, which bootmgfw/winload
applies to the BSP (and passes to APs) **before** the kernel enumerates
CPUID/XCR0. Early load is what makes the result sound — correct XSAVE
sizing, correct instruction-state enablement.

**Scope framing:** the `mcupdate` path is the known *unfused-chip* enable
recipe, **not** a fuse-bypass research harness. Signed `0xFF` microcode
honours fuse state — it enables the datapath only where silicon permits —
and a patched System32 dll additionally carries signature, BitLocker, and
anti-cheat costs, so it is the wrong instrument for asking fuse questions.
Fuse research belongs to the experimental driver's staged probe (see
`driver/README.md`), and is ideally iterated on Linux/UEFI, where the same
experiments can be repeated without Windows boot-chain side effects.

`RunTool.bat` opens the GUI. CLI:

```
py avx512_tool.py doctor [--batch X149K123] [--json]
py avx512_tool.py batch <CODE>
py avx512_tool.py mcupdate-scan
py avx512_tool.py mcupdate-prep [--apply]     # dry-run unless --apply
py avx512_tool.py mcupdate-restore
avx512_test.exe                               # exit 2 absent / 0 executing
```

## Why the loader accepts this (and rejects the obvious alternatives)

Microcode loaders (the CPU's own versioning included) load only a
**newer** revision — Intel's OS-load guidance is newer-only, and
Microsoft documents the processor "has versioning to make sure it is
utilizing the latest microcode updates regardless of where it may be
coming from". Consequences:

- Loading rev `0x15` over the loaded `0x3E` at runtime → refused. Dead end.
- Loading **MSI's signed AVX-512 Trial microcode, revision `0xFF`**
  (2021-11-11, from official BIOS 7D46v11) → `0xFF > 0x3E`, passes the
  gate, and it is still the AVX-512-capable build. ← this tool's path
- The stock `mcupdate` dll on this machine contains **no 90672 entry**
  (127 legacy entries; `mcupdate-scan`/`doctor` verify), so nothing
  else competes at early boot.

### The mcupdate .drt container (reverse-engineered, re-validated per build)

`.drt` section = 28-byte `SCMC` header (used-size + entry count) +
127×32-byte index records `{sig, rev, 0, entry_len, 0, data_off, 0, type=2}`
+ data entries `{36-byte header, microcode blob}`. `mcupdate-prep`
replaces the tail entries (Atom updates this CPU never uses) with one
90672 rev-0xFF entry: **identical file size and PE layout**, every other
entry byte-identical (verified by re-parse + per-entry hashes + a
diff-region audit in tests).

## Flow (`plan` prints this with your batch verdict)

0. **Batch gate** — `batch <CODE>`. ≥2022-W02 ≈ fused off in silicon
   (see "Fused-off batches" below; batch is a prior — logo/probe decide).
1. **Prepare (dry-run):** `mcupdate-prep` → patched dll copy + report +
   apply/restore scripts under `mcupdate_work\`. Nothing modified yet.
2. **Apply:** `mcupdate-prep --apply` → UAC prompt; elevated script
   backs up the stock dll to `….avx512tool.bak` (+ hash log) *first*,
   installs the patched dll, hash-verifies.
3. **Reboot → verify** with `doctor` + `avx512_test.exe`:
   - loaded µcode **0xFF** + test exit 0 → done;
   - still **0x3E** → boot-chain signature policy rejected the modified
     dll. Safe by design (falls back to BIOS µcode); `mcupdate-restore`
     undoes it; the legacy BIOS commands below are the remaining route;
   - **0xFF but test still absent** → FSP's MSR 0xAF E-core gate. Options:
     disable E-cores in BIOS *setup* (a setting change, not a flash),
     or the experimental driver in `driver/`.
4. **Rollback:** `mcupdate-restore` + reboot. Windows Update may also
   replace the dll with a stock one — then AVX-512 turns off and steps
   1–2 simply repeat (`doctor` shows dll state).

## Evidence on this device (12700KF, MS-7D46, BIOS 1.R0)

Loaded µcode `0x3E` (registry), AVX512F masked in CPUID, XCR0=0x7.
Official BIOS table (measured by scanning MSI's signed releases):
v10=`0x18`, **v11=`0xFF`+`0x1A`**, v12/v13=`0x1F`, v17=`0x22` … v1R=`0x3E`
— only v11 carries the trial blob used here. `.drt` parse verified:
127 entries, SHA-256 of stock dll
`c7500509…b58d1`, patched build confined to table slots 124–126 + tail
data region (279,463 differing bytes, 0 outside expected regions).

## Fused-off batches: is there a way around a blown fuse?

No — and that is Intel's own description, not our inference. Intel
stated in March 2022 (Tom's Hardware; Intel support article 000089918):
*"AVX-512 will be fused off on Alder Lake mobile products and most
desktop products. Although AVX-512 was not fuse-disabled on certain
early Alder Lake desktop products, Intel plans to fuse off AVX-512 on
Alder Lake products going forward"* — i.e. later production chips
(typically batch ≥2022-W02, `V202`/`X202…`) have an internal fuse blown
to physically disable the unit. A blown e-fuse cannot be un-blown by a
loader, driver, or microcode; every bypass found so far (old µcode,
E-core disable, MSR 0xAF, trial µcode) only ever helped *unfused*
early chips. No case of AVX-512 executing on a fused chip is known.

Two refinements over the folklore, built into this tool:

- **Batch is a prior, not a verdict.** Counterexamples exist both ways
  (working batch-201 12700; fused batch-152-generation 12400F reports).
  Visual discriminator: capable chips carry Intel's **round** IHS logo;
  fused chips carry the **square** logo.
- **Definitive per-chip test:** after the FF load, `doctor` reports
  rev `0xFF` but AVX-512 still absent ⇒ fuse or MSR 0xAF gate.
  `driver\msr_client.py survey` shows MSR 0xAF per CPU; `probe-zmm`
  (P-core pinned) runs the staged in-kernel probe under SEH
  (`wrmsrAF`/`xsetbv`/`kmov`/`zmmLow`/`zmmHigh`): bits 2–4 all set ⇒
  datapath executes despite masking; stage 3–5 illegal-instruction
  with `xsetbv` ok ⇒ EVEX datapath gated/fused; stage 2 failure ⇒
  XCR0 enablement blocked and the datapath is not judged. See
  `driver/README.md` for the full staged-probe contract and limits.

If your chip is fused, the remaining real options are hardware ones:
swap/buy a circle-logo (pre-202) Alder Lake chip, or stay on AVX2.

## Legacy BIOS path (kept, clearly secondary)

`download-bios 11` + M-Flash, and `patch` (in-place 0x15 slot swap;
FlashBack/FPT/SPI only — M-Flash on this board has no FlashBack button
and will reject patched images). Commands unchanged; GUI keeps them in
a labelled legacy frame.

## Experimental driver (`driver/`)

Test-signed WDM driver + client for per-CPU MSR survey, MSR 0xAF clear,
and gated runtime load attempts. Requires Secure Boot/HVCI **off** —
see `driver/README.md`. Built and sign-verified here; loading it is
never done automatically.

## Files

- `avx512_tool.py` — stdlib-only CLI + Tk GUI
- `avx512_test.c/.exe` — CPUID/XCR0-gated ZMM execution test
- `microcode/` — pinned donors: 0xFF trial (primary), 0x15 (legacy BIOS)
- `driver/` — experimental driver source, built `.sys`, client, scripts
- `RunTool.bat` — GUI launcher

References: Microsoft, *Demystifying Microcode Updates* (OS-loader
payload + processor versioning); Intel, *Loading Microcode from the OS*
(newer-only, early-load timing); Overclock.net thread 1796070 (0x15
donor); Win-Raid AVX-512 guide (MSR 0xAF semantics); MSI 7D46 releases
(measured table above).

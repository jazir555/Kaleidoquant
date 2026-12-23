# H_ref manifest — locked multi-prompt output anchors (Pass 16)

Canonical greedy-output references for regression-checking exactness across
binary changes. Lock the hashes below: any change to a continuation token
stream for these prompts/commands is an exactness break until explained.

**Semantics change (Pass 62, declared per EXACTNESS §8.5):** GPU decode arithmetic was
unified to the documented contract — NVRTC now compiles with `--fmad=false` (no implicit
FP contraction anywhere; CPU mirrors are separate rounded ops) and decode attention/router
exponentials use `exp_rn` (§2.4) instead of CUDA `expf`. Bitwise outputs changed at
near-ties; anchors below were recaptured under the new semantics. Superseded Pass-61
values: prose n64 `867984f189a4617c`, prose n128 `e63ed8f8133d3fe3`, prose n512
`0a740e150c03bd95`, code n512 `b6371522342050f2`, math n64 `27f2855e8afdb297`, math n512
`47c6a7cc113907d5`, capital n512 `cc3f6528add75427`. Recapture status: prose n64 done
(2026-12-23, template config); prose n128/n512, code n512, math n64/n512, capital n512
PENDING calm-window recapture (three attempts aborted for disk thrash on the 32 GiB dev
box; use the bounded envelope: small-tier RAM arena via
`STRATA_PACKED_TIER=<klsb>.packedtier.small` + `STRATA_WS_CAP_MB`, one run at a time).

Note (Pass 61): the file at the `engram.v4.klsb` path now contains **v6-format**
records (swapped by rename after full verify + parity gates; v4 original kept as
`engram.v4.klsb.v4bak`). Decoders dispatch on the header version, so all paths and
anchors below are unchanged. The packed tier beside it is likewise v6-built
(`.packedtier.v4allbak` / `.packedtier.1620bak` are the v4-era tiers).

## Hash definition

`h16 = SHA-256(continuation token ids as u32 little-endian)[:16 hex]`.
(23 Dec 2026 note: the legacy 8-hex anchors `D0277056` / `EE327518` /
`186694B9` could not be reproduced from stored token JSONs by common
formulas — sha256/md5/crc32/FNV over u32-LE or joined-decimal forms — so
this manifest defines the formula explicitly. Legacy anchors remain valid
as equality checks via token-JSON comparison during their passes.)

## Command template (all entries)

```
rustingstrata generate --gpu --model <Qwen4-35B-A3B-Q4_0.gguf> --klsb <Qwen4-35B-A3B-engram.v4.klsb>
  --ctx 2048 --vram-margin 1024 --threads 12 --temp 0 --seed 1 --no-spec -n 64
  --prompt <PROMPT> --tok-ids <out.json>
```
Env: `STRATA_FREEZE_ADAPT=1 STRATA_DMA_STAGE=1`, PKT1 packed tier auto-on.
Fitted at capture: 946 slots in every entry (slot hash `450a0ae4126cd2b8`;
output must be fit-independent per EXACTNESS.md, so fitted may vary when
rechecking). Binary: Pass-16 build (lazy snap), 2026-12-21.

## Entries (n=64 unless noted)

| name  | prompt | h16 (n=64) | tok/s at capture |
|-------|--------|-----------|------------------|
| prose | `The history of the Roman empire spans many centuries. Trade networks connected distant provinces, and Roman law influenced later European institutions in lasting ways. ` | `57e20cedd3ef9b7d` (Pass 62 semantics; was `867984f189a4617c`) | 3.71–3.78 (n=64 runs) |
| code  | `def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    return quicksort([x for x in arr if x < pivot]) + [pivot] + quicksort([x for x in arr if x > pivot])\n` (SUPERSEDED Pass 59: neither literal-backslash-n nor real-newline bytes reproduce `b7949ef3021a48c0`; config ruled out — identical hash at margin {384, 1024} × ctx {1024, 2048}. Pinned replacement: real-newline bytes, 66 prompt tokens, n=512 h16 `b6371522342050f2` below.) | `b7949ef3021a48c0` (unreproduced) | 1.00 |
| math  | `The derivative of x^3 + 2x is` | PENDING recapture (was `27f2855e8afdb297`) | 1.44 |

Additional locked lengths:

- prose n=128: PENDING recapture (was `e63ed8f8133d3fe3`; same prompt; prefix property
  holds: the n=64 reference is the first 64 tokens of the n=128 continuation).
- Repetitive control (ngram-mod, `--spec-type ngram-mod`, prompt
  `The cat sat on the mat. ` ×4, n=128): tokens verified identical across
  pre-fix binary, lazy-snap binary, `STRATA_SNAP_MAX` ∈ {1,3,7}, and
  Gate-1 burst caps B ∈ {2,4,8,16} (lz runs `p16_prefix_cat.json` …
  `p16_snap7.json`, 2026-12-21). Hash16 of that continuation was not
  recorded at capture; token equality across those runs is the lock.
  Capital-list control (`The capital of France is`, n=128, plain):
  identical between Pass-15 DMA run and Pass-16 profile run.

## n=512 multi-prompt lock (all four captured Pass 58–59)

Rationale (EXACTNESS.md §7): late near-tie flips need long continuations across several prompts;
n=64/128 anchors alone under-sample them. Capture once in a calm window (same template above with
`-n 512`, `--ctx 4096`), then lock `h16` per prompt here; rechecks compare h16 and, on mismatch,
diff token streams before touching anchors.

| name | prompt | h16 (n=512) | captured |
|---|---|---|---|
| prose | (same long prose prompt as above) | PENDING recapture (was `0a740e150c03bd95`, effective n=219 EOS) | Pass 58 config superseded by Pass 62 semantics |
| code | quicksort prompt with **real newline** bytes (66 tokens; see superseded note above) | PENDING recapture (was `b6371522342050f2`, n=512) | Pass 59 |
| math | `The derivative of x^3 + 2x is` | PENDING recapture (was `47c6a7cc113907d5`, effective n=251 EOS) | Pass 59 |
| capital | `The capital of France is` | PENDING recapture (was `cc3f6528add75427`, n=512) | Pass 59 |

Each capture must also record fitted + tok/s. BF16-fidelity at n=512 is covered transitively by
EXACTNESS.md §2.6/§6 (real-file weight/dot bitwise tests + fixture logits); the manifest locks
token-stream stability of the production configuration itself.

## Recheck procedure

Run the template per prompt, compute h16 over the continuation ids, compare.
On mismatch, diff token streams before touching EXACTNESS.md anchors.

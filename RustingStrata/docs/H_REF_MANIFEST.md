# H_ref manifest — locked multi-prompt output anchors (Pass 16)

Canonical greedy-output references for regression-checking exactness across
binary changes. Lock the hashes below: any change to a continuation token
stream for these prompts/commands is an exactness break until explained.

**Semantics changes (declared per EXACTNESS §8.5):** Pass 62 unified GPU decode
arithmetic to the documented contract — NVRTC `--fmad=false` (no implicit FP
contraction anywhere; CPU mirrors are separate rounded ops) and decode
attention/router exponentials use `exp_rn` (§2.4). Pass 63 additionally mirrors the
DeltaNet ops: `softplus` is the `log1p_rn(exp_rn)` composition on both sides, decay
is `exp_rn`, the recurrence uses GPU lane order on both CPU paths, and `norm_gate`
uses the 128-thread order at every `dv` (all sweep-pinned). Bitwise outputs changed
at near-ties under both changes. **All anchors below were recaptured 2026-12-23
under Pass 63 semantics** in the default configuration (template below; bounded
memory mode engages automatically on this 32 GiB box and changes pacing only,
never numerics — determinism verified: prose n=64 reproduced identically across
thread caps 12→4→2 and chunk 256→1024). Superseded Pass-62 values: prose n64
`57e20cedd3ef9b7d`; superseded Pass-61 values: prose n64 `867984f189a4617c`, prose
n128 `e63ed8f8133d3fe3`, prose n512 `0a740e150c03bd95`, code n512
`b6371522342050f2`, math n512 `47c6a7cc113907d5`, capital n512 `cc3f6528add75427`.
(Math n=64 `27f2855e8afdb297` is unchanged since Pass 61 — verified as the prefix
of the Pass 63 math capture.)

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
On RAM-tight boxes bounded memory mode engages automatically (thread cap,
tier `pread` serving, paced fill, chunk floor 1024 for the default chunk):
pacing only, never numerics — the same template reproduces these hashes with
or without it. Fitted slots vary with desktop VRAM pressure (1001–1049 at the
Pass 63 captures); output must be fit-independent per EXACTNESS.md, so fitted
may vary when rechecking. Binary: Pass 63 build, 2026-12-23.

## Entries (n=64 unless noted)

| name  | prompt | h16 (n=64) | tok/s at capture |
|-------|--------|-----------|------------------|
| prose | `The history of the Roman empire spans many centuries. Trade networks connected distant provinces, and Roman law influenced later European institutions in lasting ways. ` | `637b06dbe620cfbf` (Pass 63 semantics; was `57e20cedd3ef9b7d` Pass 62, `867984f189a4617c` Pass 61) | bounded-paced (see template note) |
| code  | `def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    return quicksort([x for x in arr if x < pivot]) + [pivot] + quicksort([x for x in arr if x > pivot])\n` (SUPERSEDED Pass 59: neither literal-backslash-n nor real-newline bytes reproduce `b7949ef3021a48c0`; config ruled out — identical hash at margin {384, 1024} × ctx {1024, 2048}. Pinned replacement: real-newline bytes, 66 prompt tokens, n=512 h16 `b6371522342050f2` below.) | `b7949ef3021a48c0` (unreproduced) | 1.00 |
| math  | `The derivative of x^3 + 2x is` | `27f2855e8afdb297` (unchanged since Pass 61; re-verified as prefix of the Pass 63 n=512 capture) | bounded-paced |

Additional locked lengths:

- prose n=128: `0c675eb5b2d306e2` (Pass 63; prefix of the n=512 capture, whose first
  64 tokens reproduce the n=64 anchor above).
- Repetitive control (ngram-mod, `--spec-type ngram-mod`, prompt
  `The cat sat on the mat. ` ×4, n=128): tokens verified identical across
  pre-fix binary, lazy-snap binary, `STRATA_SNAP_MAX` ∈ {1,3,7}, and
  Gate-1 burst caps B ∈ {2,4,8,16} (lz runs `p16_prefix_cat.json` …
  `p16_snap7.json`, 2026-12-21). Hash16 of that continuation was not
  recorded at capture; token equality across those runs is the lock.
  Capital-list control (`The capital of France is`, n=128, plain):
  identical between Pass-15 DMA run and Pass-16 profile run.

## n=512 multi-prompt lock (recaptured Pass 63, 2026-12-23)

Rationale (EXACTNESS.md §7): late near-tie flips need long continuations across several prompts;
n=64/128 anchors alone under-sample them. Capture once in a calm window (same template above with
`-n 512`, `--ctx 4096`), then lock `h16` per prompt here; rechecks compare h16 and, on mismatch,
diff token streams before touching anchors.

| name | prompt | h16 (n=512) | captured |
|---|---|---|---|
| prose | (same long prose prompt as above) | `88ff3d9af62d59e2` (full n=512) | Pass 63 bounded default template |
| code | quicksort prompt with **real newline** bytes (66 tokens; see superseded note above) | `04f0e25df694511d` (effective n=27, EOS under Pass 63 semantics) | Pass 63 bounded default template |
| math | `The derivative of x^3 + 2x is` | `fe324f40bea1a4cd` (effective n=258, EOS) | Pass 63 bounded default template |
| capital | `The capital of France is` | `b1b6981fe813c359` (effective n=367, EOS; prefixes n=64 `631402945ab7a9d5`, n=128 `2db4a99f7759164a`, n=256 `d012a47eef56c799`) | Pass 63 bounded default template |

Each capture must also record fitted + tok/s. BF16-fidelity at n=512 is covered transitively by
EXACTNESS.md §2.6/§6 (real-file weight/dot bitwise tests + fixture logits); the manifest locks
token-stream stability of the production configuration itself.

## Recheck procedure

Run the template per prompt, compute h16 over the continuation ids, compare.
On mismatch, diff token streams before touching EXACTNESS.md anchors.

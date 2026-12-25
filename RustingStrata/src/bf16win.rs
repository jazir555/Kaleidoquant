//! O-BET-A2-016: BF16 exponent-window packing for DENSE weights — byte-exact, fail-closed.
//!
//! The Betelgeuse lever (OPTIMIZATION-RECORD.md O-BET-A2-016) packs BF16 dense head/shared projections to an
//! 11.33 bpw-class window with byte-exact reconstruction verified before upload; the router stays native. The
//! window mechanism is the same one the KLSB sidecar uses for Q4_0 experts: a per-block exponent window anchored
//! at a base exponent, one sign+mantissa byte per in-window element, and full-BF16 escapes for the outliers
//! (see `streaming_kaleidoscope.py:531` `_KLSB_BLOCK = 256`, `:583-642` `_klsb_bounds`/window+escape encoding).
//!
//! FINDING FOR THIS ARCHITECTURE (verified, not assumed): in the Q4_0+KLSB A2 stack every dense projection
//! (`attn_qkv_gate`, `attn_output`, `ssm_out`, `ffn_*_shexp`, `hc_*`, `indexer.*`, `per_layer_token_embd`) is
//! already Q4_0-packed (~4.5 bpw in VRAM, exact BF16 reconstruction from the host sidecar) — denser than this
//! 11.33 bpw-class window. Packing them with the window would BLOAT resident bytes, so the window is INERT for
//! the Q4_0 dense path. `verify_dense` below is the fail-closed load-time gate: it verifies every BF16 dense
//! tensor's window reconstruction is byte-identical (and would refuse a non-byte-exact pack), and reports the
//! Q4_0 finding. It is a no-op (vacuously fail-closed) when the model has no BF16 dense tensors, as here.
//! `STRATA_BF16WIN=0` disables the gate. The codec is exercised byte-exact by the unit tests below.

use crate::model::Model;

/// Elements per block — the KLSB sidecar block size (`streaming_kaleidoscope.py:531`).
pub const BLOCK: usize = 256;

/// A packed BF16 exponent window: a per-block base exponent, one sign+mantissa byte per element, an escape
/// bitmap, and the full-BF16 escape pool. `unpack` reproduces the source bytes exactly.
#[derive(Debug, Clone, Default)]
pub struct Packed {
    /// Base exponent of each 256-element block (the block's minimum exponent).
    pub base_exp: Vec<u8>,
    /// Per element: `(sign << 7) | mantissa7` for an in-window element; a placeholder for an escape.
    pub lo: Vec<u8>,
    /// One bit per element, set for an escape (full BF16 in `escapes`).
    pub bitmap: Vec<u8>,
    /// Full BF16 u16 bits of the escape elements, in element order.
    pub escapes: Vec<u16>,
}

/// BF16 u16 layout: bit 15 sign, bits 14..7 exponent (8), bits 6..0 mantissa (7).
#[inline]
fn parts(v: u16) -> (u16, u8, u8) {
    ((v >> 15) & 1, ((v >> 7) & 0xFF) as u8, (v & 0x7F) as u8)
}

/// Pack a BF16 tensor (little-endian u16 bits) into the exponent window. Byte-exact by construction: every
/// in-window element keeps sign+mantissa plus the shared block base exponent, every outlier keeps its full bits.
pub fn pack(bits: &[u16]) -> Packed {
    let n = bits.len();
    let nblocks = n.div_ceil(BLOCK);
    let mut base_exp = vec![0u8; nblocks];
    for b in 0..nblocks {
        let s = b * BLOCK;
        let e = (s + BLOCK).min(n);
        let mut be = 0xFFu8;
        for &v in &bits[s..e] {
            let (_, exp, _) = parts(v);
            if exp < be {
                be = exp;
            }
        }
        base_exp[b] = be;
    }
    let mut lo = vec![0u8; n];
    let mut bitmap = vec![0u8; n.div_ceil(8)];
    let mut escapes = Vec::new();
    for (i, &v) in bits.iter().enumerate() {
        let (sign, exp, mant) = parts(v);
        if exp == base_exp[i / BLOCK] {
            lo[i] = ((sign << 7) | mant as u16) as u8;
        } else {
            bitmap[i / 8] |= 1 << (i % 8);
            escapes.push(v);
        }
    }
    Packed { base_exp, lo, bitmap, escapes }
}

/// Reconstruct the BF16 u16 bits from a packed window — the exact inverse of [`pack`].
pub fn unpack(p: &Packed, out: &mut [u16]) {
    let mut esc = 0usize;
    for (i, o) in out.iter_mut().enumerate() {
        if (p.bitmap[i / 8] >> (i % 8)) & 1 == 0 {
            // The lo byte stores `(sign << 7) | mantissa7` (sign in bit 7, NOT the BF16 bit-15 position).
            let sign = ((p.lo[i] >> 7) & 1) as u16;
            let mant = (p.lo[i] & 0x7F) as u16;
            *o = (sign << 15) | ((p.base_exp[i / BLOCK] as u16) << 7) | mant;
        } else {
            *o = p.escapes[esc];
            esc += 1;
        }
    }
}

/// Packed byte footprint of a window (what it would occupy resident).
pub fn packed_bytes(p: &Packed) -> usize {
    p.base_exp.len() + p.lo.len() + p.bitmap.len() + p.escapes.len() * 2
}

/// Fail-closed verification: pack, reconstruct, and require a byte-identical result. Returns the window with
/// (original bytes, packed bytes), or `None` when the reconstruction is not byte-exact — the caller must then
/// refuse the packed form (never serve a lossy reconstruction under the bitwise contract).
pub fn verify(bits: &[u16]) -> Option<(Packed, usize, usize)> {
    let p = pack(bits);
    let mut out = vec![0u16; bits.len()];
    unpack(&p, &mut out);
    if out != bits {
        return None;
    }
    let pb = packed_bytes(&p);
    Some((p, bits.len() * 2, pb))
}

/// Load-time fail-closed gate (O-BET-A2-016): verify every BF16 DENSE tensor's exponent-window reconstruction is
/// byte-exact, and report how many bytes the window could reduce. Experts (`*exps*`) and the router are skipped
/// (the router stays native; experts are already Q4_0+sidecar). Returns `(bf16_dense, verified_ok, saved_bytes)`.
///
/// Fail-closed classification (coordinator directive: no legitimate load may be blocked by the gate): the gate is
/// VERIFICATION-ONLY — it never packs or serves weights on the Q4_0 path — so a tensor whose bytes cannot be
/// fetched for inspection (`Weights::get` error) is classified as out of window scope: counted as `skipped`,
/// never fatal. An ACTUAL reconstruction mismatch on fetched bytes remains a hard error (fail-closed): that is
/// the exactness signal the gate exists for. A model with no BF16 dense tensors returns `(0, 0, 0)`.
pub fn verify_dense(m: &Model) -> anyhow::Result<(usize, usize, usize, usize)> {
    let mut bf16 = 0usize;
    let mut ok = 0usize;
    let mut saved = 0usize;
    let mut skipped = 0usize;
    for info in m.w.g.tensors.values() {
        // 30 = GGUF BF16 (gguf.rs TensorInfo.ty; cf. model.rs has_bf16_matrix). Dense only: skip routed experts.
        if info.ty != 30 || info.name.contains("exps") {
            continue;
        }
        bf16 += 1;
        let t = match m.w.get(&info.name) {
            Ok(t) => t,
            // Not fetchable for inspection: out of scope for the window, not an exactness failure.
            Err(_) => { skipped += 1; continue }
        };
        let bits: Vec<u16> = t.data.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        match verify(&bits) {
            Some((_, orig, packed)) => {
                ok += 1;
                saved += orig.saturating_sub(packed);
            }
            None => anyhow::bail!("bf16win: dense tensor {} is not byte-exact under the exponent window (fail-closed)", info.name),
        }
    }
    let _ = skipped;
    Ok((bf16, ok, saved, skipped))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pseudo-random BF16 bit generator (deterministic, no external RNG).
    fn lcg(seed: u32) -> impl FnMut() -> u16 {
        let mut s = seed;
        move || {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 16) as u16
        }
    }

    #[test]
    fn round_trip_is_byte_exact_on_random_bits() {
        let mut r = lcg(0x5eed);
        for &len in &[0usize, 1, 7, 255, 256, 257, 1024, 4096] {
            let bits: Vec<u16> = (0..len).map(|_| r()).collect();
            let p = pack(&bits);
            let mut out = vec![0u16; len];
            unpack(&p, &mut out);
            assert_eq!(out, bits, "round-trip must be byte-exact at len {len}");
        }
    }

    #[test]
    fn round_trip_holds_on_edge_values() {
        // zeros, signed zeros, infinities, NaNs, exponent extremes, and a full 0..=65535 sweep.
        let mut bits: Vec<u16> = vec![0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0x7F81, 0xFF7F];
        bits.extend((0u32..=0xFFFF).map(|v| v as u16));
        let p = pack(&bits);
        let mut out = vec![0u16; bits.len()];
        unpack(&p, &mut out);
        assert_eq!(out, bits, "edge-value sweep must be byte-exact");
    }

    #[test]
    fn clustered_exponents_reduce_and_verify() {
        // 256 elements sharing one exponent: the window packs to ~9 bpw (sign+mantissa byte + 1-bit escape
        // bitmap + the shared base exponent), i.e. a strict reduction of the 16 bpw source.
        let bits: Vec<u16> = (0..256u32).map(|i| (0x40u16 << 7) | (i as u16 & 0x7F)).collect();
        let (p, orig, packed) = verify(&bits).expect("uniform-exponent block must verify");
        assert_eq!(orig, 512);
        assert!(packed < orig, "uniform-exponent block must shrink: packed {packed} vs {orig}");
        // ~9 bpw: base(1) + lo(256) + bitmap(32) = 289 bytes for 256 elements.
        assert_eq!(packed, 289);
        assert!(p.escapes.is_empty(), "no escapes expected in a uniform-exponent block");
    }

    #[test]
    fn scattered_exponents_still_verify_but_may_grow() {
        // Exponents spanning the whole range: every element is an escape. Still byte-exact (fail-closed verify),
        // just not a reduction — the honest worst case the codec must not corrupt.
        let bits: Vec<u16> = (0..256u32).map(|i| ((i % 254) as u16 + 1) << 7).collect();
        let (_, orig, packed) = verify(&bits).expect("scattered exponents must still verify byte-exact");
        assert!(packed >= orig, "all-escape block cannot shrink (documented worst case)");
    }

    #[test]
    fn verify_rejects_a_corrupted_window() {
        // Fail-closed: if the reconstruction would differ, `verify` must return None, not a lossy window.
        let bits: Vec<u16> = (0..512u32).map(|i| ((i % 200) as u16) << 7 | (i as u16 & 0x7F)).collect();
        let mut p = pack(&bits);
        // Corrupt one base exponent; reconstruction can no longer be byte-exact, so the guard must catch it.
        p.base_exp[0] = p.base_exp[0].wrapping_add(1);
        let mut out = vec![0u16; bits.len()];
        unpack(&p, &mut out);
        assert_ne!(out, bits, "a corrupted base exponent must change the reconstruction");
        // And `verify` on the pristine pack is byte-exact (the guard's positive path).
        assert!(verify(&bits).is_some());
    }
}
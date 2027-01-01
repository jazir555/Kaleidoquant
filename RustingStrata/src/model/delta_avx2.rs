//! Eight independent value rows of the 128-wide recurrent state.
//! Reductions follow the CUDA `deltanet_seq` lane order (Pass 63): per row, 8 lane-group
//! partials over columns `4*(s + 8*i) + c` ascending, xor-tree offsets 4/2/1 — the same
//! order as the scalar `delta_head_update` mirror, whose equivalence is tested below.
use std::arch::x86_64::*;

#[inline(always)]
fn transpose(v: [__m256; 8]) -> [__m256; 8] {
    // The module is compiled only when AVX2 is a target feature.
    unsafe {
        let pairs: [__m256; 8] = std::array::from_fn(|i| {
            let (a, b) = (v[i & 6], v[(i & 6) + 1]);
            if i % 2 == 0 { _mm256_unpacklo_ps(a, b) } else { _mm256_unpackhi_ps(a, b) }
        });
        let quads: [__m256; 8] = std::array::from_fn(|i| {
            let j = (i & 4) + (i % 4) / 2;
            if i % 2 == 0 { _mm256_shuffle_ps::<0x44>(pairs[j], pairs[j + 2]) }
            else { _mm256_shuffle_ps::<0xee>(pairs[j], pairs[j + 2]) }
        });
        std::array::from_fn(|i| {
            let j = i % 4;
            if i < 4 { _mm256_permute2f128_ps::<0x20>(quads[j], quads[j + 4]) }
            else { _mm256_permute2f128_ps::<0x31>(quads[j], quads[j + 4]) }
        })
    }
}

/// Xor-tree over 8 lane partials (offsets 4, 2, 1; snapshot per step, like the warp shuffles).
#[inline(always)]
unsafe fn xor_tree8(mut v: [__m256; 8]) -> __m256 {
    unsafe {
        for off in [4usize, 2, 1] {
            let snap = v;
            for s in 0..8 {
                v[s] = _mm256_add_ps(snap[s], snap[s ^ off]);
            }
        }
        v[0]
    }
}

/// One DeltaNet head (dk = dv = 128) in `deltanet_seq` order: decay, per-row GPU-order
/// `sk` dot, `d = beta * (v - sk)`, elementwise state update, GPU-order `q` dot times
/// scale. Separate products and sums throughout (no FMA contraction in intrinsics).
pub(super) fn update(
    state: &mut [f32], v: &[f32], k: &[f32], q: &[f32],
    decay: f32, beta: f32, scale: f32, out: &mut [f32; 128],
) {
    const D: usize = 128;
    assert_eq!((state.len(), v.len(), k.len(), q.len()), (D * D, D, D, D));
    // Each tile contains eight complete rows. i and r advance in steps of
    // eight and both D and the number of value rows are multiples of eight.
    // State, v and out need no alignment beyond that of f32.
    unsafe {
        let mut cols = [_mm256_setzero_ps(); D];
        for r in (0..D).step_by(8) {
            let tile = state.as_mut_ptr().add(D * r);
            for i in (0..D).step_by(8) {
                let a = transpose(std::array::from_fn(|j| {
                    _mm256_mul_ps(_mm256_loadu_ps(tile.add(j * D + i)), _mm256_set1_ps(decay))
                }));
                for j in 0..8 {
                    cols[i + j] = a[j];
                }
            }
            // GPU-order sk: lane group s sums columns 4*(s + 8*i) + c, i then c ascending.
            let mut pk = [_mm256_setzero_ps(); 8];
            for s in 0..8 {
                for i in 0..4 {
                    for c in 0..4 {
                        let col = 4 * (s + 8 * i) + c;
                        pk[s] = _mm256_add_ps(pk[s], _mm256_mul_ps(cols[col], _mm256_set1_ps(k[col])));
                    }
                }
            }
            let sk = xor_tree8(pk);
            let diff = _mm256_sub_ps(_mm256_loadu_ps(v.as_ptr().add(r)), sk);
            let d = _mm256_mul_ps(_mm256_set1_ps(beta), diff);
            for col in 0..D {
                cols[col] = _mm256_add_ps(cols[col], _mm256_mul_ps(d, _mm256_set1_ps(k[col])));
            }
            let mut pq = [_mm256_setzero_ps(); 8];
            for s in 0..8 {
                for i in 0..4 {
                    for c in 0..4 {
                        let col = 4 * (s + 8 * i) + c;
                        pq[s] = _mm256_add_ps(pq[s], _mm256_mul_ps(cols[col], _mm256_set1_ps(q[col])));
                    }
                }
            }
            let y = _mm256_mul_ps(xor_tree8(pq), _mm256_set1_ps(scale));
            for i in (0..D).step_by(8) {
                let rows = transpose(std::array::from_fn(|j| cols[i + j]));
                for j in 0..8 {
                    _mm256_storeu_ps(tile.add(j * D + i), rows[j]);
                }
            }
            _mm256_storeu_ps(out.as_mut_ptr().add(r), y);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_and_output_match_after_repeated_updates() {
        let mut s = 617u32;
        let mut next = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s as i32 as f32) * 1e-10
        };
        let mut state: Vec<f32> = (0..128 * 128).map(|_| next()).collect();
        let mut reference = state.clone();
        for t in 0..12usize {
            let mut input = || -> [f32; 128] { std::array::from_fn(|_| next()) };
            let (q, k, v) = (input(), input(), input());
            let decay = [0.0, 1.0, 0.997, 0.75][t % 4];
            let beta = [0.33, 0.0, 0.93][t % 3];
            let scale = 1.0 / 128f32.sqrt();
            let mut out = [0f32; 128];
            update(&mut state, &v, &k, &q, decay, beta, scale, &mut out);
            // Scalar GPU-order reference (the order `deltanet_seq` accumulates in).
            let mut want = [0f32; 128];
            crate::model::delta_head_update(&mut reference, &v, &k, &q, decay, beta, scale, 128, 128, &mut want);
            for (j, (&a, &b)) in out.iter().zip(&want).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "step {t} row {j}");
            }
            for (i, (&x, &y)) in state.iter().zip(&reference).enumerate() {
                assert_eq!(x.to_bits(), y.to_bits(), "step {t} state element {i}");
            }
        }
    }
}

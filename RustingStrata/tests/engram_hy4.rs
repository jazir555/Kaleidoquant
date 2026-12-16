//! Gated by STRATA_HY4_MODEL (path to shard 1 of Hy4-flash). Skips when unset.
//! Verifies the shared Engram mask/hash refactor keeps Hy4 outputs bit-identical with diagnostics on or off.
use rusting_strata::{gguf::Gguf, hy4::forward::Hy4Model, tokenizer::Tokenizer};

#[test]
fn engram_diagnostics_do_not_change_hy4_outputs() {
    let Ok(p) = std::env::var("STRATA_HY4_MODEL") else { eprintln!("STRATA_HY4_MODEL unset, skipping"); return };
    let g = Gguf::open(std::path::Path::new(&p)).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode("The capital of France is").unwrap();
    let mut plain = Hy4Model::new(&g).unwrap();
    assert!(plain.engram_diag.is_none(), "diagnostics are off by default");
    let want: Vec<Vec<f32>> = ids.iter().map(|&t| plain.step(t)).collect();
    let mut observed = Hy4Model::new(&g).unwrap();
    observed.set_engram_diagnostics(true);
    let got: Vec<Vec<f32>> = ids.iter().map(|&t| observed.step(t)).collect();
    for (a, b) in want.iter().zip(&got) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) { assert_eq!(x.to_bits(), y.to_bits(), "Engram diagnostics changed Hy4 logits"); }
    }
    if observed.cfg.engram.is_some() {
        let d = observed.engram_diag.as_ref().unwrap();
        assert_eq!(d.route_masks.hot, 0);
        assert!(d.route_masks.cold > 0);
        assert!(d.lookups.hash_lookups > 0);
    }
}

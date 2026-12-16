//! Shared Engram regression tests for the DeepSeek CPU reference engine: diagnostics are observation-only and the
//! large `per_layer_token_embd` table stays host-only.
use rusting_strata::deepseek::{DsConfig, forward::DsModel};
use rusting_strata::gguf::Gguf;
use std::io::Write;

fn write_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}
fn kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
    write_str(buf, k);
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&v.to_le_bytes());
}
fn kv_f32(buf: &mut Vec<u8>, k: &str, v: f32) {
    write_str(buf, k);
    buf.extend_from_slice(&6u32.to_le_bytes());
    buf.extend_from_slice(&v.to_le_bytes());
}
fn kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
    write_str(buf, k);
    buf.extend_from_slice(&8u32.to_le_bytes());
    write_str(buf, v);
}
fn kv_u32_arr(buf: &mut Vec<u8>, k: &str, vs: &[u32]) {
    write_str(buf, k);
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&(vs.len() as u64).to_le_bytes());
    for &v in vs { buf.extend_from_slice(&v.to_le_bytes()); }
}
fn kv_f32_arr(buf: &mut Vec<u8>, k: &str, vs: &[f32]) {
    write_str(buf, k);
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&6u32.to_le_bytes());
    buf.extend_from_slice(&(vs.len() as u64).to_le_bytes());
    for &v in vs { buf.extend_from_slice(&v.to_le_bytes()); }
}

const N_EMBD: usize = 256;
const N_FF: usize = 256;
const N_VOCAB: usize = 64;

fn metadata() -> (Vec<u8>, u64) {
    let mut kv = Vec::new();
    let mut n = 0u64;
    macro_rules! add { ($f:ident, $k:expr, $v:expr) => { $f(&mut kv, &format!("deepseek41.{}", $k), $v); n += 1; }; }
    kv_str(&mut kv, "general.architecture", "deepseek41");
    n += 1;
    add!(kv_u32, "block_count", 2);
    add!(kv_u32, "context_length", 256);
    add!(kv_u32_arr, "attention.compress_ratios", &[0, 2]);
    add!(kv_u32_arr, "attention.kv_source_layers", &[1]);
    add!(kv_u32_arr, "attention.indexer.source_layers", &[1]);
    add!(kv_u32, "embedding_length", N_EMBD as u32);
    add!(kv_u32, "attention.head_count", 4);
    add!(kv_u32, "attention.key_length", 32);
    add!(kv_u32, "rope.dimension_count", 16);
    add!(kv_u32, "attention.q_lora_rank", 32);
    add!(kv_u32, "attention.output_group_count", 2);
    add!(kv_u32, "attention.output_lora_rank", 16);
    add!(kv_f32, "attention.layer_norm_rms_epsilon", 1e-6);
    add!(kv_u32, "attention.sliding_window", 4);
    add!(kv_u32, "hyper_connection.count", 4);
    add!(kv_f32, "hyper_connection.epsilon", 1e-6);
    add!(kv_u32, "hyper_connection.sinkhorn_iterations", 20);
    add!(kv_u32, "expert_count", 8);
    add!(kv_u32, "expert_used_count", 2);
    add!(kv_u32, "expert_feed_forward_length", N_FF as u32);
    add!(kv_u32, "expert_shared_count", 1);
    add!(kv_u32, "expert_gating_func", 3);
    add!(kv_u32, "expert_weights_norm", 1);
    add!(kv_f32, "expert_weights_scale", 1.5);
    add!(kv_f32_arr, "swiglu_clamp_exp", &[10.0, 0.0]);
    add!(kv_f32_arr, "swiglu_clamp_shexp", &[10.0, 0.0]);
    add!(kv_f32, "rope.freq_base", 10000.0);
    add!(kv_f32, "attention.compress_rope_freq_base", 160000.0);
    add!(kv_f32, "rope.scaling.factor", 4.0);
    add!(kv_u32, "rope.scaling.original_context_length", 64);
    add!(kv_f32, "rope.scaling.yarn_beta_fast", 32.0);
    add!(kv_f32, "rope.scaling.yarn_beta_slow", 1.0);
    add!(kv_u32, "attention.indexer.head_count", 2);
    add!(kv_u32, "attention.indexer.key_length", 16);
    add!(kv_u32, "attention.indexer.top_k", 8);
    // Engram on layer 0: 3-grams, 2 heads per n-gram, 4 hashed columns of 8 floats.
    add!(kv_u32_arr, "ple.layers", &[0]);
    add!(kv_u32, "ple.ngram_size", 3);
    add!(kv_u32, "ple.heads_per_ngram", 2);
    add!(kv_u32_arr, "ple.layer_multipliers", &[3, 5, 7]);
    add!(kv_u32_arr, "ple.head_offsets", &[0, 7, 18, 31]);
    add!(kv_u32_arr, "ple.head_vocab_sizes", &[7, 11, 13, 17]);
    add!(kv_u32_arr, "engram.token_map", &(0..N_VOCAB as u32).map(|t| t % 40).collect::<Vec<_>>());
    add!(kv_u32, "engram.pad_token_id", 0);
    add!(kv_u32, "embedding_length_per_layer_input", 8);
    (kv, n)
}

fn write(path: &std::path::Path, tensors: &[(String, Vec<u64>)]) {
    let (kv, n_kv) = metadata();
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&n_kv.to_le_bytes());
    hdr.extend_from_slice(&kv);
    let mut data = Vec::new();
    let mut seed = 7u32;
    for (name, dims) in tensors {
        let len: usize = dims.iter().map(|&d| d as usize).product();
        let (scale, bias) = if name.ends_with("norm.weight") { (0.05, 1.0) } else if name.contains("hc_") { (0.1, 0.0) } else { (0.08, 0.0) };
        let vals: Vec<f32> = (0..len).map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            bias + scale * (((seed >> 8) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0)
        }).collect();
        let pad = (32 - data.len() % 32) % 32;
        data.resize(data.len() + pad, 0);
        let off = data.len() as u64;
        write_str(&mut hdr, name);
        hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims { hdr.extend_from_slice(&d.to_le_bytes()); }
        hdr.extend_from_slice(&0u32.to_le_bytes());
        hdr.extend_from_slice(&off.to_le_bytes());
        for v in vals { data.extend_from_slice(&v.to_le_bytes()); }
    }
    let pad = (32 - hdr.len() % 32) % 32;
    hdr.resize(hdr.len() + pad, 0);
    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(&hdr).unwrap();
    f.write_all(&data).unwrap();
}

fn build(path: &std::path::Path) {
    write(path, &[("token_embd.weight".into(), vec![N_EMBD as u64, N_VOCAB as u64]), ("per_layer_token_embd.weight".into(), vec![8, 48])]);
    let cfg = DsConfig::from_gguf(&Gguf::open(path).unwrap()).unwrap();
    write(path, &cfg.expected_tensors());
    let g = Gguf::open(path).unwrap();
    DsConfig::from_gguf(&g).unwrap().validate(&g).unwrap();
}

#[test]
fn diagnostics_are_observation_only_and_engram_table_stays_host_only() {
    let path = std::env::temp_dir().join(format!("strata_engram_ds_{}.gguf", std::process::id()));
    build(&path);
    let g = Gguf::open(&path).unwrap();
    let prompt = [3u32, 17, 42, 5, 9, 60, 1, 33];

    let mut plain = DsModel::new(&g).unwrap();
    assert!(plain.engram_table_is_host_only(), "per_layer_token_embd must never be uploaded to VRAM");
    assert!(plain.engram_diag.is_none(), "diagnostics must be off by default");
    let want: Vec<Vec<f32>> = prompt.iter().map(|&t| plain.step(t)).collect();

    let mut observed = DsModel::new(&g).unwrap();
    observed.set_engram_diagnostics(true);
    assert!(observed.engram_diag.is_some());
    let got: Vec<Vec<f32>> = prompt.iter().map(|&t| observed.step(t)).collect();
    for (a, b) in want.iter().zip(&got) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) { assert_eq!(x.to_bits(), y.to_bits(), "diagnostics changed forward logits"); }
    }
    let diag = observed.engram_diag.as_ref().unwrap();
    assert_eq!(diag.route_masks.cold, prompt.len() as u64);
    assert_eq!(diag.route_masks.hot, 0);
    assert_eq!(diag.layers.get(&0).unwrap().route_masks.cold, prompt.len() as u64);
    assert_eq!(diag.lookups.hash_lookups, (prompt.len() * 4) as u64, "4 hashed columns per position");
    assert_eq!(diag.alpha.cold.count, prompt.len() as u64);
    let _ = std::fs::remove_file(&path);
}

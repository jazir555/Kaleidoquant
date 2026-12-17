//! Wave 3d SoloSpec runtime integration tests: non-baked draft-lane LoRA, CPU/CUDA delta parity,
//! LiteTree head/embedding validation, best-first tree layout build, verifier carry and tiny CUDA parity.

use rusting_strata::backend::Backend;
use rusting_strata::cpu_tree::{resolve_tree_runtime_config, TreeOptionInput, TreeRuntimeConfig, TreeStats};
use rusting_strata::gguf::Gguf;
use rusting_strata::model::{Model, SoloSpecCarryState, SoloSpecRuntime, State};
use rusting_strata::ops;
use rusting_strata::solospec::{
    self, LiteTreeHeadConfig, PeftAdapter,
};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for v in values { out.extend_from_slice(&v.to_le_bytes()); }
    out
}

fn bf16_round(v: f32) -> f32 { half::bf16::from_f32(v).to_f32() }

fn safetensors_bytes(entries: &[(&str, &str, Vec<usize>, Vec<u8>)], metadata: &[(&str, &str)]) -> Vec<u8> {
    let mut header = Map::new();
    if !metadata.is_empty() {
        let mut meta = Map::new();
        for (k, v) in metadata { meta.insert((*k).into(), Value::String((*v).into())); }
        header.insert("__metadata__".into(), Value::Object(meta));
    }
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in entries {
        let begin = data.len();
        data.extend_from_slice(bytes);
        let end = data.len();
        let mut rec = Map::new();
        rec.insert("dtype".into(), Value::String((*dtype).into()));
        rec.insert("shape".into(), Value::Array(shape.iter().map(|&d| Value::from(d as u64)).collect()));
        rec.insert("data_offsets".into(), Value::Array(vec![Value::from(begin as u64), Value::from(end as u64)]));
        header.insert((*name).into(), Value::Object(rec));
    }
    let header_json = serde_json::to_vec(&Value::Object(header)).unwrap();
    let mut out = Vec::with_capacity(8 + header_json.len() + data.len());
    out.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_json);
    out.extend_from_slice(&data);
    out
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "strata_solo_int_{}_{}_{}",
        std::process::id(), tag,
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Tiny dense qwen3 (1 layer, n_embd 64, head 1, vocab 8). `bf16_embed` stores token_embd.weight as BF16 (30);
/// otherwise all tensors including token_embd are F32.
fn write_qwen3(path: &Path, bf16_embed: bool) {
    let mut kvs = Vec::new();
    let w_s = |b: &mut Vec<u8>, s: &str| { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); };
    let w_kv = |b: &mut Vec<u8>, k: &str, t: u32, p: &[u8]| { w_s(b, k); b.extend(t.to_le_bytes()); b.extend(p); };
    let s = |b: &mut Vec<u8>, k: &str, v: &str| { let mut p = Vec::new(); w_s(&mut p, v); w_kv(b, k, 8, &p); };
    s(&mut kvs, "general.architecture", "qwen3");
    s(&mut kvs, "tokenizer.ggml.model", "gpt2");
    s(&mut kvs, "tokenizer.ggml.pre", "qwen2");
    w_s(&mut kvs, "tokenizer.ggml.tokens");
    kvs.extend(9u32.to_le_bytes());
    kvs.extend(8u32.to_le_bytes());
    kvs.extend(8u64.to_le_bytes());
    for t in ["a", "b", "c", "d", "e", "f", "g", "h"] { w_s(&mut kvs, t); }
    w_s(&mut kvs, "tokenizer.ggml.merges");
    kvs.extend(9u32.to_le_bytes());
    kvs.extend(8u32.to_le_bytes());
    kvs.extend(0u64.to_le_bytes());
    w_s(&mut kvs, "tokenizer.ggml.token_type");
    kvs.extend(9u32.to_le_bytes());
    kvs.extend(4u32.to_le_bytes());
    kvs.extend(8u64.to_le_bytes());
    for _ in 0..8 { kvs.extend(1u32.to_le_bytes()); }
    w_kv(&mut kvs, "tokenizer.ggml.eos_token_id", 4, &6u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.block_count", 4, &1u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.embedding_length", 4, &64u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.feed_forward_length", 4, &64u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.attention.head_count", 4, &1u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.attention.head_count_kv", 4, &1u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.attention.key_length", 4, &64u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.attention.layer_norm_rms_epsilon", 6, &1e-6f32.to_le_bytes());

    let mut hdr = Vec::new();
    let mut body = Vec::new();
    let mut seed = 1u32;
    let mut add_t = |name: &str, dims: &[u64], scale: f32, ty: u32| {
        w_s(&mut hdr, name);
        hdr.extend((dims.len() as u32).to_le_bytes());
        for &d in dims { hdr.extend(d.to_le_bytes()); }
        hdr.extend(ty.to_le_bytes());
        hdr.extend((body.len() as u64).to_le_bytes());
        let n: usize = dims.iter().product::<u64>() as usize;
        for i in 0..n {
            let v = if scale == 0.0 { 1.0f32 } else { (((seed.wrapping_mul(29).wrapping_add(i as u32 * 13 + 3)) % 89) as f32 - 44.0) * scale };
            if ty == 30 { body.extend_from_slice(&half::bf16::from_f32(v).to_bits().to_le_bytes()); }
            else { body.extend_from_slice(&v.to_le_bytes()); }
        }
        seed = seed.wrapping_add(1);
        while body.len() % 32 != 0 { body.push(0); }
    };
    add_t("token_embd.weight", &[64, 8], 0.02, if bf16_embed { 30 } else { 0 });
    add_t("output_norm.weight", &[64], 0.0, 0);
    add_t("output.weight", &[64, 8], 0.02, 0);
    add_t("blk.0.attn_norm.weight", &[64], 0.0, 0);
    add_t("blk.0.ffn_norm.weight", &[64], 0.0, 0);
    add_t("blk.0.attn_q_norm.weight", &[64], 0.0, 0);
    add_t("blk.0.attn_k_norm.weight", &[64], 0.0, 0);
    add_t("blk.0.attn_q.weight", &[64, 64], 0.01, 0);
    add_t("blk.0.attn_k.weight", &[64, 64], 0.01, 0);
    add_t("blk.0.attn_v.weight", &[64, 64], 0.01, 0);
    add_t("blk.0.attn_output.weight", &[64, 64], 0.01, 0);
    add_t("blk.0.ffn_gate.weight", &[64, 64], 0.01, 0);
    add_t("blk.0.ffn_up.weight", &[64, 64], 0.01, 0);
    add_t("blk.0.ffn_down.weight", &[64, 64], 0.01, 0);
    let mut gg = Vec::new();
    gg.extend(b"GGUF");
    gg.extend(3u32.to_le_bytes());
    gg.extend(14u64.to_le_bytes());
    gg.extend(14u64.to_le_bytes());
    gg.extend(kvs);
    gg.extend(hdr);
    while gg.len() % 32 != 0 { gg.push(0); }
    gg.extend(body);
    std::fs::write(path, &gg).unwrap();
}

fn tiny_head_config() -> LiteTreeHeadConfig {
    LiteTreeHeadConfig {
        d_embed: 64, depth: 2, k: 2, r: 2, d_h: 64, hid: 8, m_h: 2,
        drop: 0.5, drop_h: 0.1, extra: BTreeMap::new(),
    }
}

/// Write a head directory (config.json + head.safetensors), optionally pinning the embedding SHA-256.
fn write_head(dir: &Path, cfg: &LiteTreeHeadConfig, embedding_sha256: Option<&str>) -> PathBuf {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), serde_json::to_vec(&json!({
        "d_embed": cfg.d_embed, "depth": cfg.depth, "k": cfg.k, "r": cfg.r, "d_h": cfg.d_h,
        "hid": cfg.hid, "m_h": cfg.m_h, "drop": cfg.drop, "drop_h": cfg.drop_h,
    })).unwrap()).unwrap();
    let slots = cfg.k + 1;
    let feature = cfg.mlp1_out_dim().unwrap();
    let defs: Vec<(&str, Vec<usize>)> = vec![
        ("w.weight", vec![1, cfg.d_embed]),
        ("Wv.weight", vec![cfg.r, cfg.d_embed]),
        ("Wu.weight", vec![cfg.r, cfg.d_embed]),
        ("Wh.weight", vec![cfg.r, cfg.d_h]),
        ("M.weight", vec![cfg.r, cfg.r]),
        ("Wm.weight", vec![cfg.m_h, cfg.r]),
        ("g", vec![cfg.depth, cfg.r]),
        ("gh", vec![cfg.depth, cfg.r]),
        ("mlp.0.weight", vec![cfg.hid, feature]),
        ("mlp.0.bias", vec![cfg.hid]),
        ("mlp.2.weight", vec![cfg.k + 2, cfg.hid]),
        ("mlp.2.bias", vec![cfg.k + 2]),
        ("q.weight", vec![1, 2 * slots]),
        ("log_a", vec![cfg.depth]),
        ("T", vec![cfg.depth, slots, cfg.k]),
        ("eq", vec![cfg.depth]),
        ("bn", vec![cfg.depth]),
    ];
    let mut entries_data = Vec::new();
    for (i, (name, shape)) in defs.iter().enumerate() {
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n).map(|j| {
            if name.ends_with("bias") || *name == "g" || *name == "gh" || *name == "eq" || *name == "bn" || *name == "log_a" {
                // Keep gates/features nonzero but bounded so the scorer remains finite and deterministic.
                (((j + i * 7) % 9) as f32 - 4.0) * 0.05
            } else {
                (((j * 11 + i * 5 + 3) % 17) as f32 - 8.0) * 0.02
            }
        }).collect();
        entries_data.push((name.to_string(), shape.clone(), f32_bytes(&data)));
    }
    let entries_ref: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = entries_data.iter()
        .map(|(n, s, d)| (n.as_str(), "F32", s.clone(), d.clone())).collect();
    let meta: Vec<(&str, &str)> = embedding_sha256.map(|s| ("embedding_sha256", s)).into_iter().collect();
    std::fs::write(dir.join("head.safetensors"), safetensors_bytes(&entries_ref, &meta)).unwrap();
    dir.to_path_buf()
}

/// Write a PEFT adapter directory. `a_shape`/`b_shape` are adapter tensor shapes (rank must match config r=2).
fn write_adapter(dir: &Path, target_module: &str, a_shape: Vec<usize>, b_shape: Vec<usize>, value: f32) -> PathBuf {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("adapter_config.json"), serde_json::to_vec(&json!({
        "peft_type": "LORA", "r": 2, "lora_alpha": 4.0, "target_modules": [target_module],
    })).unwrap()).unwrap();
    let na: usize = a_shape.iter().product();
    let nb: usize = b_shape.iter().product();
    let a: Vec<f32> = (0..na).map(|i| (((i * 13 + 5) % 19) as f32 - 9.0) * value).collect();
    let b: Vec<f32> = (0..nb).map(|i| (((i * 7 + 2) % 17) as f32 - 8.0) * value).collect();
    let entries = vec![
        (
            format!("base_model.model.model.layers.0.self_attn.{target_module}.lora_A.weight"),
            "F32".to_string(), a_shape, f32_bytes(&a),
        ),
        (
            format!("base_model.model.model.layers.0.self_attn.{target_module}.lora_B.weight"),
            "F32".to_string(), b_shape, f32_bytes(&b),
        ),
    ];
    let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = entries.iter()
        .map(|(n, d, s, b)| (n.as_str(), d.as_str(), s.clone(), b.clone())).collect();
    std::fs::write(dir.join("adapter_model.safetensors"), safetensors_bytes(&refs, &[])).unwrap();
    dir.to_path_buf()
}

fn tree_cfg(width: usize, k: usize, carry_topk: usize, mask_token: u32) -> TreeRuntimeConfig {
    let input = TreeOptionInput {
        width, k, branch_k: Some(k), carry_topk, mask_token: Some(mask_token),
        klsb_exact: false, top_w: 2, top_m: 2, verify_budget: Some(4),
    };
    resolve_tree_runtime_config(&input, 8, false).unwrap()
}

fn valid_fixture(tag: &str, bf16_embed: bool) -> (PathBuf, Model<'static>, PeftAdapter, TreeRuntimeConfig, String) {
    let dir = temp_dir(tag);
    let model_path = dir.join("model.gguf");
    write_qwen3(&model_path, bf16_embed);
    let cfg = tree_cfg(8, 2, 2, 7);
    // Leak the GGUF so the Model lifetime can be returned from this test helper (test process only).
    let g = Box::leak(Box::new(Gguf::open(&model_path).unwrap()));
    let m = Model::load(g).unwrap();
    let emb = m.solospec_embedding().ok();
    let sha = emb.as_ref().map(|e| e.sha256_hex.clone());
    let adapter_dir = write_adapter(&dir.join("adapter"), "q_proj", vec![2, 64], vec![64, 2], 0.05);
    let head_sha = if bf16_embed { sha.clone() } else { None };
    write_head(&dir.join("head"), &tiny_head_config(), head_sha.as_deref());
    let adapter = solospec::load_peft_adapter_dir(&adapter_dir, None).unwrap();
    (dir, m, adapter, cfg, sha.unwrap_or_default())
}

#[test]
fn lora_delta_reference_contract_and_cuda_parity() {
    let (rank, in_dim, out_dim, rows) = (3usize, 7usize, 5usize, 4usize);
    let a: Vec<f32> = (0..rank * in_dim).map(|i| ((i * 17 + 3) % 23) as f32 * 0.03 - 0.3).collect();
    let b: Vec<f32> = (0..out_dim * rank).map(|i| ((i * 11 + 7) % 19) as f32 * 0.04 - 0.35).collect();
    let x: Vec<f32> = (0..rows * in_dim).map(|i| ((i * 5 + 1) % 13) as f32 * 0.11 - 0.7).collect();
    let mut y: Vec<f32> = (0..rows * out_dim).map(|i| ((i * 3 + 2) % 7) as f32 * 0.2 - 0.4).collect();
    let orig = y.clone();
    let scale = 0.75f32;
    let mut y_cpu = y.clone();
    for r in 0..rows {
        ops::lora_delta_apply(&a, &b, &x[r * in_dim..(r + 1) * in_dim], rank, in_dim, out_dim, scale,
            &mut y_cpu[r * out_dim..(r + 1) * out_dim]).unwrap();
    }
    // Scalar reference: BF16 operands, sequential FP32 accumulators, BF16 delta added to FP32 y.
    for r in 0..rows {
        let xr = &x[r * in_dim..(r + 1) * in_dim];
        let mut h = vec![0f32; rank];
        for rr in 0..rank {
            let mut s = 0f32;
            for i in 0..in_dim { s += bf16_round(xr[i]) * bf16_round(a[rr * in_dim + i]); }
            h[rr] = s;
        }
        for o in 0..out_dim {
            let mut s = 0f32;
            for rr in 0..rank { s += h[rr] * bf16_round(b[o * rank + rr]); }
            let want = orig[r * out_dim + o] + bf16_round(scale * s);
            assert_eq!(y_cpu[r * out_dim + o].to_bits(), want.to_bits(), "CPU reference order row {r} out {o}");
        }
    }
    // Zero scale must leave y untouched; malformed shapes fail closed.
    y.copy_from_slice(&orig);
    ops::lora_delta_apply(&a, &b, &x[..in_dim], rank, in_dim, out_dim, 0.0, &mut y[..out_dim]).unwrap();
    assert_eq!(y[..out_dim], orig[..out_dim]);
    assert!(ops::lora_delta_apply(&a[..3], &b, &x[..in_dim], rank, in_dim, out_dim, 1.0, &mut y[..out_dim]).is_err());

    // CUDA kernel parity (bit-identical to the shared CPU reference order) when CUDA is available.
    let Ok(gpu) = rusting_strata::cuda::Gpu::new(0) else { return; };
    let gpu: Box<dyn Backend> = Box::new(gpu);
    assert!(gpu.supports_lora_delta());
    let a_buf = gpu.alloc(a.len() * 4).unwrap();
    let b_buf = gpu.alloc(b.len() * 4).unwrap();
    let x_buf = gpu.alloc(x.len() * 4).unwrap();
    let y_buf = gpu.alloc(orig.len() * 4).unwrap();
    gpu.htod(unsafe { std::slice::from_raw_parts(a.as_ptr() as *const u8, a.len() * 4) }, &a_buf, 0).unwrap();
    gpu.htod(unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u8, b.len() * 4) }, &b_buf, 0).unwrap();
    gpu.htod(unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4) }, &x_buf, 0).unwrap();
    gpu.htod(unsafe { std::slice::from_raw_parts(orig.as_ptr() as *const u8, orig.len() * 4) }, &y_buf, 0).unwrap();
    gpu.lora_delta(a_buf.addr(), b_buf.addr(), x_buf.addr(), in_dim, y_buf.addr(), out_dim, rows, in_dim, out_dim, rank, scale).unwrap();
    gpu.sync().unwrap();
    let mut y_gpu = vec![0f32; orig.len()];
    gpu.dtoh(&y_buf, 0, unsafe { std::slice::from_raw_parts_mut(y_gpu.as_mut_ptr() as *mut u8, y_gpu.len() * 4) }).unwrap();
    for (i, (g, c)) in y_gpu.iter().zip(&y_cpu).enumerate() {
        assert_eq!(g.to_bits(), c.to_bits(), "CUDA Lora delta differs from CPU reference at {i}");
    }
}

#[test]
fn solo_runtime_loads_valid_pair_and_fails_closed() {
    let (dir, m, adapter, cfg, sha) = valid_fixture("valid", true);
    assert_eq!(m.solospec_embedding().unwrap().sha256_hex, sha);
    let adapter_dir = dir.join("adapter");
    let head_dir = dir.join("head");
    let rt = SoloSpecRuntime::load(&m, Some(&adapter_dir), Some(&head_dir), &cfg).unwrap();
    assert_eq!((rt.depth, rt.k, rt.mask_token, rt.carry_topk), (2, 2, 7, 2));
    assert_eq!(rt.draft.len(), 1);
    assert!(rt.embedding.exact_from_klsb == false);

    // Embedding hash mismatch in the head artifact fails closed before any scoring.
    let bad_hash_dir = write_head(&dir.join("head_bad_hash"), &tiny_head_config(), Some(&"00".repeat(32)));
    let err = SoloSpecRuntime::load(&m, Some(&adapter_dir), Some(&bad_hash_dir), &cfg).unwrap_err().to_string();
    assert!(err.contains("SHA-256 mismatch") || err.contains("embedding"), "{err}");

    // Both --spec-adapter and --spec-head are required together.
    assert!(SoloSpecRuntime::load(&m, Some(&adapter_dir), None, &cfg).is_err());
    assert!(SoloSpecRuntime::load(&m, None, Some(&head_dir), &cfg).is_err());
    assert!(rusting_strata::cpu_tree::validate_solospec_draft_lane(Some(&adapter_dir), None).is_err());

    // Adapter factor shape mismatch is rejected when bound against the base tensor.
    let bad_shape = write_adapter(&dir.join("adapter_bad_shape"), "q_proj", vec![2, 32], vec![64, 2], 0.05);
    let err = SoloSpecRuntime::load(&m, Some(&bad_shape), Some(&head_dir), &cfg).unwrap_err().to_string();
    assert!(err.contains("shape mismatch") || err.contains("invalid SoloSpec adapter"), "{err}");
    // Unsupported target module fails closed at the loader.
    let bad_target = write_adapter(&dir.join("adapter_bad_target"), "foo_proj", vec![2, 64], vec![64, 2], 0.05);
    assert!(SoloSpecRuntime::load(&m, Some(&bad_target), Some(&head_dir), &cfg).is_err());
    // Unsupported mapped target on the architecture (ssm_out has no base tensor in attention-only qwen3).
    let bad_base = write_adapter(&dir.join("adapter_bad_base"), "out_proj", vec![2, 64], vec![64, 2], 0.05);
    let err = SoloSpecRuntime::load(&m, Some(&bad_base), Some(&head_dir), &cfg).unwrap_err().to_string();
    assert!(err.contains("absent") || err.contains("unsupported"), "{err}");

    // Unsupported architecture fails closed in the draft-lane binder.
    let mut bad_arch = Model::load(m.w.g).unwrap();
    bad_arch.cfg.arch = "qwen4exp".into();
    let err = bad_arch.bind_draft_lora(&adapter).unwrap_err().to_string();
    assert!(err.contains("unsupported architecture"), "{err}");

    // A model with lossy F32 (or Q4) embedding and no KLSB sidecar cannot validate a LiteTree head.
    let dir2 = temp_dir("lossy");
    let path2 = dir2.join("model.gguf");
    write_qwen3(&path2, false);
    let g2 = Gguf::open(&path2).unwrap();
    let m2 = Model::load(&g2).unwrap();
    let head2 = write_head(&dir2.join("head"), &tiny_head_config(), None);
    let adapter2_dir = write_adapter(&dir2.join("adapter"), "q_proj", vec![2, 64], vec![64, 2], 0.05);
    let adapter2 = solospec::load_peft_adapter_dir(&adapter2_dir, None).unwrap();
    let err = SoloSpecRuntime::load(&m2, Some(&adapter2_dir), Some(&head2), &cfg).unwrap_err().to_string();
    assert!(err.contains("exact BF16") || err.contains("refusing"), "{err}");
    // Draft-lane LoRA itself still binds on a plain F32 model (embedding exactness is a head concern).
    assert!(m2.bind_draft_lora(&adapter2).is_ok());
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&dir2);
}

#[test]
fn solo_runtime_builds_clamped_layout_verifies_and_roundtrips_carry() {
    let (dir, m, _adapter, cfg, _) = valid_fixture("tree", true);
    let adapter_dir = dir.join("adapter");
    let head_dir = dir.join("head");
    let rt = SoloSpecRuntime::load(&m, Some(&adapter_dir), Some(&head_dir), &cfg).unwrap();
    let mut st = State::new(&m.cfg);
    for t in [1u32, 2] { let _ = m.step(&mut st, t); }
    let prefix = st.clone();
    let mut carry = SoloSpecCarryState::new(rt.depth.max(1), rt.mask_token, rt.carry_topk).unwrap();
    let mut stats = TreeStats::default();
    let layout = rt.build_tree_layout(&m, &st, 3, 8, 4, &cfg, &[], Some(&carry), &mut stats)
        .unwrap().expect("SoloSpec tree layout");
    assert_eq!(layout.tokens[0], 3);
    assert!(layout.len() > 1 && layout.len() <= 8);
    assert_eq!(stats.solo_draft_calls, 1);
    assert_eq!(stats.solo_carry_hits, 0);
    // Draft lane must leave the committed prefix untouched.
    assert_eq!(st.pos, prefix.pos);
    assert_eq!(st.snapshot_recurrent(), prefix.snapshot_recurrent());
    for (a, b) in st.layers.iter().zip(&prefix.layers) {
        if let (
            rusting_strata::model::LayerState::Attn { k: k1, v: v1, .. },
            rusting_strata::model::LayerState::Attn { k: k2, v: v2, .. },
        ) = (a, b) { assert_eq!(k1, k2); assert_eq!(v1, v2); }
    }
    // Exact CPU verification + carry update from the committed path.
    let snap = st.snapshot_recurrent();
    let start = st.pos;
    let (verified, row_logits) = m.tree_verify_greedy(&mut st, &snap, start, &layout).unwrap();
    assert_eq!(st.pos, start);
    let mut path_rows = vec![layout.root_row()];
    let mut cur = layout.root_row();
    for &tok in &verified.accepted_tokens {
        let child = layout.child_row_by_token(cur, tok).unwrap();
        path_rows.push(child);
        cur = child;
    }
    let vocab = m.cfg.n_vocab;
    let mut flat = Vec::new();
    for &r in &path_rows { flat.extend_from_slice(&row_logits[r]); }
    carry.finish_round(&flat, path_rows.len(), vocab, 0.0, Some(verified.next_token), &[], false).unwrap();
    assert!(carry.carry().is_some());
    assert!(carry.carry().unwrap().rows().len() == rt.depth);
    // Next draft block can use the soft carry embeddings (stats carry hits may be 0 if only root committed).
    let mut stats2 = TreeStats::default();
    let layout2 = rt.build_tree_layout(&m, &st, 3, 8, 4, &cfg, &[], Some(&carry), &mut stats2).unwrap().unwrap();
    assert_eq!(layout2.tokens[0], 3);
    assert_eq!(stats2.solo_draft_calls, 1);
    // Capacity clamp: a 2-row runtime yields at most 2 layout rows.
    let mut stats3 = TreeStats::default();
    let clamped = rt.build_tree_layout(&m, &st, 3, 2, 4, &cfg, &[], None, &mut stats3).unwrap().unwrap();
    assert!(clamped.len() <= 2);
    // EOS stop resets carry; JSON exposes SoloSpec stats.
    carry.finish_round(&flat, path_rows.len(), vocab, 0.0, Some(verified.next_token), &[verified.next_token], false).unwrap();
    assert!(carry.carry().is_none());
    let j = stats.to_json();
    for k in ["solo_draft_calls", "solo_carry_hits", "solo_scorer_us", "solo_scorer_ms"] {
        assert!(j.get(k).is_some(), "missing tree stat {k}");
    }
    assert_eq!(j["solo_draft_calls"], 1);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn solo_two_pass_gpu_greedy_matches_ar_tiny_cuda() {
    let (dir, m, _adapter, cfg, _) = valid_fixture("gpu", true);
    let adapter_dir = dir.join("adapter");
    let head_dir = dir.join("head");
    let rt = SoloSpecRuntime::load(&m, Some(&adapter_dir), Some(&head_dir), &cfg).unwrap();
    let gpu = match rusting_strata::cuda::Gpu::new(0) {
        Ok(g) => g,
        Err(e) if e.chain().any(|c| c.to_string() == "CUDA init") => {
            eprintln!("no CUDA device, skipping SoloSpec GPU parity: {e:#}");
            return;
        }
        Err(e) => panic!("CUDA device 0: {e:#}"),
    };
    let mut gm = rusting_strata::gpu_model::GpuModel::load(&m, Box::new(gpu), 64, 0, 0, 0).unwrap();
    let prompt = [1u32, 2];
    let logits = gm.prefill(&prompt).unwrap();
    let root = ops::argmax(&logits) as u32;

    // CPU reference shadow prefix for the SoloSpec draft lane.
    let mut shadow = State::new(&m.cfg);
    m.prefill(&mut shadow, &prompt, &mut |_| {});
    let mut stats = TreeStats::default();
    let layout = rt.build_tree_layout(&m, &shadow, root, gm.tree_capacity(), 4, &cfg, &[], None, &mut stats)
        .unwrap().expect("SoloSpec layout for GPU verify");
    assert_eq!(layout.tokens[0], root);
    assert!(layout.len() <= gm.tree_capacity());
    let out = gm.verify_tree_greedy(&layout).unwrap();
    assert_eq!(out.committed_tokens[0], root);
    assert_eq!(out.committed_tokens.len(), out.committed_count);
    assert_eq!(out.committed_tokens.len(), 1 + out.accepted_tokens.len());

    // Sequential AR greedy from the same prefix: accepted tree path + bonus must agree token-for-token
    // with target argmax stepping until the tree stops.
    let gpu2 = match rusting_strata::cuda::Gpu::new(0) {
        Ok(g) => g,
        Err(e) => panic!("second CUDA handle: {e:#}"),
    };
    let mut ar = rusting_strata::gpu_model::GpuModel::load(&m, Box::new(gpu2), 64, 0, 0, 0).unwrap();
    let _ = ar.prefill(&prompt).unwrap();
    let mut seq = Vec::new();
    let mut tok = root;
    for _ in 0..layout.len() + 1 {
        let l = ar.step(tok).unwrap();
        let next = ops::argmax(&l) as u32;
        seq.push(next);
        tok = next;
    }
    let mut tree_seq = out.accepted_tokens.clone();
    tree_seq.push(out.next_token);
    assert_eq!(tree_seq, seq[..tree_seq.len()], "SoloSpec GPU tree greedy differs from AR sequential greedy");
    let _ = std::fs::remove_dir_all(&dir);
}


#[test]
fn solo_runtime_cli_gpu_native_generate_and_cpu_fallback_tiny_cuda() {
    use std::process::Command;
    let (dir, _m, _adapter, _cfg, _) = valid_fixture("cli_gpu", true);
    // Skip cleanly when this machine has no CUDA device (the CLI then rejects --gpu).
    if rusting_strata::cuda::Gpu::new(0).is_err() { let _ = std::fs::remove_dir_all(&dir); return; }
    let model = dir.join("model.gguf");
    let adapter = dir.join("adapter");
    let head = dir.join("head");
    let bin = env!("CARGO_BIN_EXE_rustingstrata");
    let run = |args: &[&str]| {
        let out = Command::new(bin).args(args).output().unwrap();
        (out.status.success(), String::from_utf8_lossy(&out.stdout).to_string(), String::from_utf8_lossy(&out.stderr).to_string())
    };
    let base = ["generate", "--model", model.to_str().unwrap(), "--prompt", "a", "-n", "4", "--temp", "0"];
    // GPU-native path: draft block + LiteTree scorer run on device, verifier tree stays bit-identical.
    let mut args = base.to_vec();
    args.extend(["--gpu", "--spec-tree", "--spec-adapter", adapter.to_str().unwrap(),
        "--spec-head", head.to_str().unwrap(), "--spec-mask-token", "7"]);
    let (ok, stdout_gpu, stderr) = run(&args);
    assert!(ok, "SoloSpec GPU CLI generate failed:\nstdout: {stdout_gpu}\nstderr: {stderr}");
    assert!(!stderr.contains("panicked") && !stderr.contains("error:"), "{stderr}");
    assert!(stderr.contains("GPU-native draft lane + LiteTree scorer"), "GPU-native path not selected: {stderr}");
    assert!(stderr.contains("SoloSpec draft_calls="), "SoloSpec GPU tree stats line missing: {stderr}");
    assert!(!stderr.contains("draft_calls=0 "), "SoloSpec GPU tree path did not execute: {stderr}");
    // Same generation with the CPU reference draft lane on the GPU runner.
    let mut cpu_args = base.to_vec();
    cpu_args.extend(["--gpu", "--spec-tree", "--spec-adapter", adapter.to_str().unwrap(),
        "--spec-head", head.to_str().unwrap(), "--spec-mask-token", "7"]);
    let out = Command::new(bin).env("STRATA_SOLOSPEC_CPU_DRAFT", "1").args(&cpu_args).output().unwrap();
    let stderr_cpu = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(out.status.success(), "SoloSpec CPU-fallback GPU CLI generate failed:\n{stderr_cpu}");
    assert!(stderr_cpu.contains("CPU reference draft lane + LiteTree scorer"), "CPU fallback not selected: {stderr_cpu}");
    assert_eq!(String::from_utf8_lossy(&out.stdout), stdout_gpu, "GPU-native and CPU-reference draft lanes changed generated text");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn gpu_litetree_scorer_matches_cpu_and_tree_topology_tiny_cuda() {
    let (dir, m, _adapter, cfg, _) = valid_fixture("gpu_scorer", true);
    let rt = SoloSpecRuntime::load(&m, Some(&dir.join("adapter")), Some(&dir.join("head")), &cfg).unwrap();
    let Ok(gpu) = rusting_strata::cuda::Gpu::new(0) else { return; };
    let backend: &dyn Backend = &gpu;
    assert!(backend.supports_litetree_scorer());
    let shape = [rt.embedding.vocab, rt.embedding.dim];
    let gsc = solospec::GpuLiteTreeScorer::from_head_and_embedding_bf16(
        backend, &rt.head, &rt.embedding.bytes, &shape, None).unwrap();
    let depth = rt.depth;
    let k = rt.k;
    let ids: Vec<u32> = (0..depth * k).map(|i| ((i * 3 + 1) % 7) as u32).collect();
    let lp: Vec<f32> = (0..depth * k).map(|i| -0.7 - 0.11 * i as f32).collect();
    let hidden: Vec<f32> = (0..depth * rt.head.config().d_h)
        .map(|i| ((i * 7 + 3) % 23) as f32 * 0.017 - 0.19).collect();
    let root = 4u32;
    let cpu_scores = rt.scorer.scores(&ids, &lp, root, &hidden).unwrap();
    let gpu_scores = gsc.scores(backend, &rt.embedding.bytes, &ids, &lp, root, &hidden).unwrap();
    assert_eq!(cpu_scores.as_slice().len(), gpu_scores.len());
    let mut max_abs = 0f32;
    for (i, (c, g)) in cpu_scores.as_slice().iter().zip(&gpu_scores).enumerate() {
        assert!(g.is_finite(), "GPU score {i} non-finite");
        let d = (c - g).abs();
        max_abs = max_abs.max(d);
        assert!(d <= 2e-4 + 2e-4 * c.abs(), "GPU LiteTree score {i} differs: cpu={c} gpu={g} diff={d}");
    }
    let build = solospec::TreeBuildConfig::new(depth, k, depth + 1);
    let tree_cpu = solospec::build_best_first_tree(&ids, cpu_scores.as_slice(), root, depth, build, 7).unwrap();
    let tree_gpu = solospec::build_best_first_tree(&ids, &gpu_scores, root, depth, build, 7).unwrap();
    assert_eq!(tree_cpu.tokens(), tree_gpu.tokens(), "tree topology differs (max score diff {max_abs})");
    assert_eq!(tree_cpu.parents(), tree_gpu.parents());
    assert_eq!(tree_cpu.depths(), tree_gpu.depths());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn solospec_mtp_dflash_dspark_adapters_graft_into_treegraft_session() {
    use rusting_strata::solospec::{
        SoloSpecAdapterKind, SoloSpecDSparkAdapter, SoloSpecDFlashAdapter, SoloSpecMiddleAdapter,
        SoloSpecMtpAdapter,
    };
    use rusting_strata::spec_tree::{
        DraftSource, DraftSourceKind, DraftTree, GraftConfig, TreeGraftSession, ROOT,
    };
    // MTP/EAGLE3 top-k logits with mask/EOS exclusion.
    let mut mtp = SoloSpecMtpAdapter::new(2);
    let root_logits = [0.1f32, -2.0, 4.0, 3.0, 1.0, -1.0, 9.0, 7.0]; // token 6=EOS, 7=mask excluded
    let n = mtp.insert_logits(&[], &root_logits, 2, Some(7), &[6]).unwrap();
    assert_eq!(n, 2);
    let after_five = [0.5f32, 5.0, 0.0, -1.0, 2.0, 3.0, -9.0, -9.0];
    mtp.insert_logits(&[5], &after_five, 2, Some(7), &[6]).unwrap();
    // DFlash block proposal chain (one candidate per growing prefix).
    let mut dflash = SoloSpecDFlashAdapter::new(3);
    assert_eq!(dflash.insert_chain(&[], &[5, 4, 2], &[0.8, 0.6, 0.5]), 3);
    // DSpark Markov corrected logits: base + bias changes the winner.
    let mut dspark = SoloSpecDSparkAdapter::new(4);
    let base = [0.1f32, 2.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5];
    let bias = [0.0f32, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let n = dspark.insert_logits_with_bias(&[], &base, Some(&bias), 1, None, &[]).unwrap();
    assert_eq!(n, 1);
    let cands = dspark.candidates(&rusting_strata::spec_tree::DraftContext { prefix: &[], parent: ROOT, depth: 0, step: 0 });
    assert_eq!(cands.len(), 1);
    assert_eq!(cands[0].token, 2);
    assert!(cands[0].prob > 0.8);
    assert_eq!(dspark.adapter_kind(), SoloSpecAdapterKind::DSpark);
    // Graft middle-drafter candidates onto an existing small-drafter tree branch non-destructively.
    let mut tree = DraftTree::new();
    tree.add_child(ROOT, 5, 0.9, 1, DraftSourceKind::Small, 0).unwrap();
    let cfg = GraftConfig {
        max_depth: 4, top_w: 2, top_m: 2, max_nodes: 16, verify_budget: 8, ..GraftConfig::default()
    };
    let mut session = TreeGraftSession { tree, config: cfg, step: 0, last_generated: vec![ROOT] };
    let mut mid = SoloSpecMiddleAdapter::new(2, SoloSpecAdapterKind::Mtp).unwrap();
    if let SoloSpecMiddleAdapter::Mtp(a) = &mut mid {
        a.insert_logits(&[], &root_logits, 2, Some(7), &[6]).unwrap();
        a.insert_logits(&[5], &after_five, 2, Some(7), &[6]).unwrap();
    }
    let out = session.step_graft(&mut mid);
    assert!(!out.added.is_empty(), "middle adapter must graft scored candidates");
    let has_middle_child = session.tree.nodes().iter().any(|n| {
        n.source == 2 && n.source_kind == DraftSourceKind::Middle && n.parent.is_some()
    });
    assert!(has_middle_child, "grafted nodes must carry Middle source kind");
    assert!(session.tree.has_child_token(0, 5), "existing small branch preserved");
    // Both middle adapter kinds produce candidates for their prefixes.
    let dctx = rusting_strata::spec_tree::DraftContext { prefix: &[], parent: ROOT, depth: 0, step: 1 };
    assert!(!dflash.candidates(&dctx).is_empty());
    assert!(dflash.adapter_kind() == SoloSpecAdapterKind::DFlash);
    assert!(SoloSpecMiddleAdapter::new(4, SoloSpecAdapterKind::Ngram).is_none());
}

#[test]
fn cuda_solospec_topk_matches_cpu_ties_exclusions_and_lse() {
    use rusting_strata::backend::{Backend, SolospecTopkParams};
    let gpu = match rusting_strata::cuda::Gpu::new(0) {
        Ok(g) => g,
        Err(e) if e.chain().any(|c| c.to_string() == "CUDA init") => {
            eprintln!("no CUDA device, skipping SoloSpec top-K parity: {e:#}");
            return;
        }
        Err(e) => panic!("CUDA device 0: {e:#}"),
    };
    let gpu: &dyn Backend = &gpu;
    assert!(gpu.supports_solospec_topk());
    let (rows, vocab, k, mask) = (20usize, 97usize, 5usize, 3u32);
    let eos = [7u32, 11u32, 40u32];
    let mut logits = vec![0f32; rows * vocab];
    let mut seed = 123456789u32;
    for row in 0..rows {
        for t in 0..vocab {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let mut v = ((seed >> 8) % 2000) as f32 / 100.0 - 10.0;
            // Duplicate values across tokens to force tie-break by ascending token id.
            if t % 17 == 0 { v = 1.25; }
            // -0.0 and +0.0 must order by f32::total_cmp (+0.0 before -0.0).
            if t == 21 { v = 0.0; }
            if t == 22 { v = -0.0; }
            logits[row * vocab + t] = v;
        }
        // EOS/mask tokens get high values to prove they are excluded but still included in log-sum-exp.
        logits[row * vocab + mask as usize] = 99.0;
        logits[row * vocab + 7] = 98.0;
        logits[row * vocab + 11] = 97.0;
    }
    let x = gpu.zeros::<f32>(rows * vocab).unwrap();
    gpu.put(&logits, &x, 0).unwrap();
    let eos_dev = gpu.zeros::<i32>(eos.len()).unwrap();
    let eos_i: Vec<i32> = eos.iter().map(|&v| v as i32).collect();
    gpu.put(&eos_i, &eos_dev, 0).unwrap();
    let ids_dev = gpu.zeros::<i32>(rows * k).unwrap();
    let lp_dev = gpu.zeros::<f32>(rows * k).unwrap();
    let lse_dev = gpu.zeros::<f32>(rows).unwrap();
    let part = gpu.zeros::<i32>(rows * 32 * k * 2).unwrap();
    gpu.solospec_topk(&SolospecTopkParams {
        logits: x.addr(), rows, vocab, k, mask_token: mask as i32,
        eos: eos_dev.addr(), eos_count: eos.len(), part: part.addr(), parts: 32,
        out_ids: ids_dev.addr(), out_lp: lp_dev.addr(), out_lse: lse_dev.addr(),
    }).unwrap();
    gpu.sync().unwrap();
    let ids = gpu.get::<i32>(&ids_dev, 0, rows * k).unwrap();
    let lp = gpu.get::<f32>(&lp_dev, 0, rows * k).unwrap();
    let lse = gpu.get::<f32>(&lse_dev, 0, rows).unwrap();
    for row in 0..rows {
        let lr = &logits[row * vocab..(row + 1) * vocab];
        let max = lr.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = lr.iter().map(|&v| (v - max).exp()).sum();
        let want_lse = max + sum.ln();
        let mut order: Vec<usize> = (0..vocab)
            .filter(|&t| lr[t].is_finite() && t as u32 != mask && !eos.contains(&(t as u32)))
            .collect();
        order.sort_by(|&a, &b| lr[b].total_cmp(&lr[a]).then_with(|| a.cmp(&b)));
        let want_ids: Vec<i32> = order[..k].iter().map(|&t| t as i32).collect();
        assert_eq!(&ids[row * k..(row + 1) * k], want_ids.as_slice(),
            "top-K ids/tie order differ in row {row}");
        let dl = (lse[row] - want_lse).abs();
        assert!(dl <= 1e-4 + 1e-4 * want_lse.abs(),
            "log-sum-exp differs in row {row}: cpu={want_lse} gpu={} diff={dl}", lse[row]);
        for rank in 0..k {
            let want_lp = lr[want_ids[rank] as usize] - want_lse;
            let got = lp[row * k + rank];
            let d = (got - want_lp).abs();
            assert!(d <= 1e-4 + 1e-4 * want_lp.abs(),
                "logprob differs row {row} rank {rank}: cpu={want_lp} gpu={got} diff={d}");
        }
    }
}

#[test]
fn solo_live_middle_registration_grafts_per_node_into_ngram_tree() {
    use rusting_strata::cpu_tree::{
        build_ngram_tree_layout_filtered, build_ngram_tree_layout_with_middle, resolve_tree_runtime_config,
        TreeOptionInput,
    };
    use rusting_strata::ngram::{NgramConfig, NgramDrafter, SpecType};
    use rusting_strata::solospec::{SoloSpecAdapterKind, SoloSpecMiddleAdapter};
    let ncfg = NgramConfig {
        types: vec![SpecType::NgramSimple], draft_max: 4, size_n: 1, size_m: 48,
        min_hits: 1, n_vocab: 8, ..Default::default()
    };
    let mut ng = NgramDrafter::new(ncfg, None).unwrap();
    ng.history = vec![0, 4, 2];
    let cfg = resolve_tree_runtime_config(&TreeOptionInput {
        width: 20, k: 4, branch_k: Some(2), carry_topk: 2, mask_token: None, klsb_exact: false,
        top_w: 4, top_m: 4, verify_budget: Some(18),
    }, 8, false).unwrap();
    let base = build_ngram_tree_layout_filtered(&ng, 4, &cfg, 32, 20, &[]).unwrap().expect("ngram layout");
    // Live middle registration: root prefix candidates from MTP-style logits and a deeper chain from a block drafter.
    let mut mid = SoloSpecMiddleAdapter::new(9, SoloSpecAdapterKind::Mtp).unwrap();
    assert!(mid.is_empty());
    let root_logits = [0.0f32, 0.1, 0.0, 0.2, 0.0, 0.0, 7.5, 90.0]; // token 7=mask excluded, token 6 wins
    assert_eq!(mid.insert_node_logits(&[], &root_logits, 2, Some(7), &[]).unwrap(), 2);
    // Deeper per-node registration keyed by the growing prefix (DFlash-style chain).
    assert_eq!(mid.insert_node_chain(&[6], &[5, 1], &[0.9, 0.7]), 2);
    assert!(!mid.is_empty());
    let grafted = build_ngram_tree_layout_with_middle(&ng, 4, &cfg, 32, 20, &[], &mut mid)
        .unwrap().expect("grafted layout");
    assert_eq!(grafted.layout.root_token, 4);
    assert_eq!(grafted.layout.tokens[0], 4);
    assert!(grafted.layout.tokens.iter().any(|&t| t == 6), "middle root candidate 6 must be grafted");
    assert!(grafted.layout.tokens.iter().any(|&t| t == 5), "middle chain node 5 under prefix [6] must be grafted");
    assert!(grafted.layout.len() <= 20);
    // Existing small-drafter nodes are preserved and EOS filtering still holds.
    for t in &base.layout.tokens { assert!(grafted.layout.tokens.contains(t), "small-drafter token {t} dropped"); }
    let mut mid2 = SoloSpecMiddleAdapter::new(9, SoloSpecAdapterKind::DSpark).unwrap();
    let mut only_excluded = [f32::NEG_INFINITY; 8];
    only_excluded[6] = 7.5;
    only_excluded[7] = 90.0;
    assert_eq!(mid2.insert_node_logits(&[], &only_excluded, 2, Some(7), &[6]).unwrap(), 0,
        "mask/EOS-only top-k must produce no candidates");
    assert!(mid2.is_empty());
    mid.clear();
    assert!(mid.is_empty());
}

#[test]
fn solo_two_pass_gpu_native_draft_and_scorer_tree_greedy_matches_ar_tiny_cuda() {
    let (dir, m, _adapter, cfg, _) = valid_fixture("gpu_native", true);
    let rt = SoloSpecRuntime::load(&m, Some(&dir.join("adapter")), Some(&dir.join("head")), &cfg).unwrap();
    let gpu = match rusting_strata::cuda::Gpu::new(0) {
        Ok(g) => g,
        Err(e) if e.chain().any(|c| c.to_string() == "CUDA init") => {
            eprintln!("no CUDA device, skipping SoloSpec GPU-native parity: {e:#}");
            return;
        }
        Err(e) => panic!("CUDA device 0: {e:#}"),
    };
    let mut gm = rusting_strata::gpu_model::GpuModel::load(&m, Box::new(gpu), 64, 0, 0, 0).unwrap();
    assert!(gm.solospec_gpu_draft_supported());
    let prompt = [1u32, 2];
    let logits = gm.prefill(&prompt).unwrap();
    let root = ops::argmax(&logits) as u32;
    let lora = std::sync::Arc::new(gm.upload_solospec_draft_lora(&rt.draft).unwrap());
    let shape = [rt.embedding.vocab, rt.embedding.dim];
    let scorer = solospec::GpuLiteTreeScorer::from_head_and_embedding_bf16(
        gm.gpu.as_ref(), &rt.head, &rt.embedding.bytes, &shape, None).unwrap();
    let capacity = gm.tree_capacity();
    let max_draft = 4usize;
    let rows = cfg.effective_rows(capacity, max_draft);
    let width = rt.depth.min(rows.saturating_sub(1)).max(1);
    let (masked, _hits) = rt.masked_draft_embeddings(&m, None, width).unwrap();
    let out = gm.solospec_draft_forward_gpu(Some(&lora), root, width,
        if width > 1 { Some(&masked) } else { None }, rt.mask_token).unwrap();
    let mut stats = TreeStats::default();
    let layout = rt.tree_layout_from_draft_output(
        &out, root, capacity, rows, &[], &mut stats,
        Some((gm.gpu.as_ref(), &scorer))).unwrap().expect("GPU SoloSpec layout");
    assert_eq!(layout.tokens[0], root);
    assert!(layout.len() > 1 && layout.len() <= capacity);
    assert!(stats.solo_scorer_us > 0);
    let verified = gm.verify_tree_greedy(&layout).unwrap();
    assert_eq!(verified.committed_tokens[0], root);
    assert!(verified.committed_tokens.len() <= layout.len());

    // Sequential AR greedy on an independent GPU model must agree with accepted path + bonus token.
    let gpu2 = match rusting_strata::cuda::Gpu::new(0) {
        Ok(g) => g,
        Err(e) => panic!("second CUDA handle: {e:#}"),
    };
    let mut ar = rusting_strata::gpu_model::GpuModel::load(&m, Box::new(gpu2), 64, 0, 0, 0).unwrap();
    let _ = ar.prefill(&prompt).unwrap();
    let mut seq = Vec::new();
    let mut tok = root;
    for _ in 0..layout.len() + 1 {
        let l = ar.step(tok).unwrap();
        let next = ops::argmax(&l) as u32;
        seq.push(next);
        tok = next;
    }
    let mut tree_seq = verified.accepted_tokens.clone();
    tree_seq.push(verified.next_token);
    assert_eq!(tree_seq, seq[..tree_seq.len()], "GPU-native SoloSpec tree greedy differs from AR");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn solo_runtime_cli_cpu_generate_and_fail_closed() {
    use std::process::Command;
    let (dir, _m, _adapter, _cfg, _) = valid_fixture("cli", true);
    let model = dir.join("model.gguf");
    let adapter = dir.join("adapter");
    let head = dir.join("head");
    let bin = env!("CARGO_BIN_EXE_rustingstrata");
    let run = |args: &[&str]| {
        let out = Command::new(bin).args(args).output().unwrap();
        (out.status.success(), String::from_utf8_lossy(&out.stdout).to_string(), String::from_utf8_lossy(&out.stderr).to_string())
    };
    let model_s = model.to_str().unwrap();
    let adapter_s = adapter.to_str().unwrap();
    let head_s = head.to_str().unwrap();
    let base = ["generate", "--model", model_s, "--prompt", "a", "-n", "4", "--temp", "0"];
    let mut args = base.to_vec();
    args.extend(["--spec-tree", "--spec-adapter", adapter_s, "--spec-head", head_s, "--spec-mask-token", "7"]);
    let (ok, stdout, stderr) = run(&args);
    assert!(ok, "SoloSpec CLI generate failed:\nstdout: {stdout}\nstderr: {stderr}");
    assert!(!stderr.contains("panicked") && !stderr.contains("error:"), "{stderr}");
    assert!(stderr.contains("SoloSpec draft lane"), "SoloSpec runtime load note missing: {stderr}");
    assert!(stderr.contains("SoloSpec draft_calls="), "SoloSpec tree stats line missing: {stderr}");
    assert!(!stderr.contains("draft_calls=0 "), "SoloSpec tree path did not execute: {stderr}");
    // Enabling the lane without the paired artifact fails closed.
    let mut missing_head = base.to_vec();
    missing_head.extend(["--spec-tree", "--spec-adapter", adapter_s]);
    let (ok, _, stderr) = run(&missing_head);
    assert!(!ok, "adapter without head must fail closed");
    assert!(stderr.contains("together") || stderr.contains("--spec-head"), "{stderr}");
    // Adapter/head require --spec-tree.
    let mut no_tree = base.to_vec();
    no_tree.extend(["--spec-adapter", adapter_s, "--spec-head", head_s]);
    let (ok, _, stderr) = run(&no_tree);
    assert!(!ok, "adapter/head without --spec-tree must fail closed");
    assert!(stderr.contains("--spec-tree"), "{stderr}");
    // Embedding hash mismatch in the head artifact fails closed before streaming/generation.
    let bad_head = write_head(&dir.join("head_bad"), &tiny_head_config(), Some(&"00".repeat(32)));
    let mut bad = base.to_vec();
    bad.extend(["--spec-tree", "--spec-adapter", adapter_s, "--spec-head", bad_head.to_str().unwrap(), "--spec-mask-token", "7"]);
    let (ok, _, stderr) = run(&bad);
    assert!(!ok, "bad embedding hash must fail closed");
    assert!(stderr.contains("SHA-256 mismatch") || stderr.contains("embedding"), "{stderr}");
    let _ = std::fs::remove_dir_all(&dir);
}

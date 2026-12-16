use rusting_strata::solospec::*;
use serde_json::{Map, Value};
use std::collections::BTreeMap;

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        out.extend_from_slice(&half::bf16::from_f32(v).to_bits().to_le_bytes());
    }
    out
}

fn bf16_round(x: f32) -> f32 {
    half::bf16::from_f32(x).to_f32()
}

fn safetensors_bytes(
    entries: &[(&str, SafeDtype, Vec<usize>, Vec<u8>)],
    metadata: &[(&str, &str)],
) -> Vec<u8> {
    let mut header = Map::new();
    if !metadata.is_empty() {
        let mut meta = Map::new();
        for (k, v) in metadata {
            meta.insert((*k).to_string(), Value::String((*v).to_string()));
        }
        header.insert("__metadata__".into(), Value::Object(meta));
    }
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in entries {
        let begin = data.len();
        data.extend_from_slice(bytes);
        let end = data.len();
        let mut rec = Map::new();
        rec.insert("dtype".into(), Value::String(dtype.name().into()));
        rec.insert(
            "shape".into(),
            Value::Array(shape.iter().map(|&d| Value::from(d as u64)).collect()),
        );
        rec.insert(
            "data_offsets".into(),
            Value::Array(vec![Value::from(begin as u64), Value::from(end as u64)]),
        );
        header.insert((*name).to_string(), Value::Object(rec));
    }
    let header_json = serde_json::to_vec(&Value::Object(header)).unwrap();
    let mut out = Vec::with_capacity(8 + header_json.len() + data.len());
    out.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_json);
    out.extend_from_slice(&data);
    out
}

fn raw_safetensors(header_json: &str, data: &[u8]) -> Vec<u8> {
    let hb = header_json.as_bytes();
    let mut out = Vec::with_capacity(8 + hb.len() + data.len());
    out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    out.extend_from_slice(hb);
    out.extend_from_slice(data);
    out
}

fn small_config(k: usize, r: usize, m_h: usize) -> LiteTreeHeadConfig {
    LiteTreeHeadConfig {
        d_embed: 2,
        depth: 2,
        k,
        r,
        d_h: 2,
        hid: 2,
        m_h,
        drop: 0.5,
        drop_h: 0.1,
        extra: BTreeMap::new(),
    }
}

fn test3_config() -> LiteTreeHeadConfig {
    LiteTreeHeadConfig {
        d_embed: 2,
        depth: 2,
        k: 2,
        r: 2,
        d_h: 1,
        hid: 2,
        m_h: 1,
        drop: 0.5,
        drop_h: 0.1,
        extra: BTreeMap::new(),
    }
}

fn zero_head_tensors(cfg: &LiteTreeHeadConfig) -> BTreeMap<String, (Vec<usize>, Vec<f32>)> {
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
    defs.into_iter()
        .map(|(name, shape)| {
            let n = shape.iter().product::<usize>();
            (name.to_string(), (shape, vec![0.0; n]))
        })
        .collect()
}

fn make_head(
    cfg: LiteTreeHeadConfig,
    tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
) -> LiteTreeHead {
    LiteTreeHead::from_f32_tensors(cfg, tensors).unwrap()
}

fn head_tensors_for_safetensors(
    cfg: &LiteTreeHeadConfig,
) -> Vec<(&'static str, SafeDtype, Vec<usize>, Vec<u8>)> {
    let slots = cfg.k + 1;
    let feature = cfg.mlp1_out_dim().unwrap();
    let defs: Vec<(&'static str, Vec<usize>)> = vec![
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
    defs.into_iter()
        .map(|(name, shape)| {
            let n = shape.iter().product::<usize>();
            (name, SafeDtype::F32, shape, f32_bytes(&vec![0.0; n]))
        })
        .collect()
}

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "solospec_test_{}_{}_{}",
        std::process::id(),
        tag,
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn sha256_known_vectors() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
}

#[test]
fn safetensors_round_trip_and_dtype_decode() {
    let bytes = safetensors_bytes(
        &[
            (
                "a",
                SafeDtype::F32,
                vec![2, 2],
                f32_bytes(&[1.0, -2.0, 3.5, 4.0]),
            ),
            ("b", SafeDtype::BF16, vec![2], bf16_bytes(&[1.0, 2.0])),
        ],
        &[("format", "solospec")],
    );
    let hash = sha256_hex(&bytes);
    let file = SafetensorsFile::parse(&bytes, Some(&hash)).unwrap();
    assert_eq!(file.metadata().get("format").map(String::as_str), Some("solospec"));
    let a = file.tensor("a").unwrap();
    assert_eq!(a.dtype(), SafeDtype::F32);
    assert_eq!(a.shape(), &[2, 2]);
    assert_eq!(a.to_f32_vec().unwrap(), vec![1.0, -2.0, 3.5, 4.0]);
    let b = file.tensor("b").unwrap();
    assert_eq!(b.dtype(), SafeDtype::BF16);
    assert_eq!(b.shape(), &[2]);
    assert_eq!(b.to_f32_vec().unwrap(), vec![1.0, 2.0]);

    let bad = SafetensorsFile::parse(&bytes, Some(&"0".repeat(64))).unwrap_err();
    assert!(matches!(bad, SoloSpecError::HashMismatch { .. }));
    let bad_hex = SafetensorsFile::parse(&bytes, Some("xyz")).unwrap_err();
    assert!(matches!(bad_hex, SoloSpecError::InvalidHash(_)));
}

#[test]
fn safetensors_fail_closed_on_malformed_data() {
    assert!(matches!(
        SafetensorsFile::parse(&[0, 1, 2], None).unwrap_err(),
        SoloSpecError::InvalidSafetensors(_)
    ));
    let mut truncated = vec![10u8, 0, 0, 0, 0, 0, 0, 0];
    truncated.extend_from_slice(b"{}");
    assert!(matches!(
        SafetensorsFile::parse(&truncated, None).unwrap_err(),
        SoloSpecError::InvalidSafetensors(_)
    ));
    let bad_json = raw_safetensors("{not json", &[]);
    assert!(matches!(
        SafetensorsFile::parse(&bad_json, None).unwrap_err(),
        SoloSpecError::InvalidSafetensors(_)
    ));
    let header_nonobject = raw_safetensors("[]", &[]);
    assert!(matches!(
        SafetensorsFile::parse(&header_nonobject, None).unwrap_err(),
        SoloSpecError::InvalidSafetensors(_)
    ));
    let unknown_dtype = raw_safetensors(
        r#"{"x":{"dtype":"NOPE","shape":[1],"data_offsets":[0,1]}}"#,
        &[0u8],
    );
    assert!(matches!(
        SafetensorsFile::parse(&unknown_dtype, None).unwrap_err(),
        SoloSpecError::InvalidSafetensors(_)
    ));
    let oob = raw_safetensors(
        r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        &[0u8, 0, 0],
    );
    assert!(matches!(
        SafetensorsFile::parse(&oob, None).unwrap_err(),
        SoloSpecError::InvalidSafetensors(_)
    ));
    let backwards = raw_safetensors(
        r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[4,0]}}"#,
        &[0u8; 4],
    );
    assert!(matches!(
        SafetensorsFile::parse(&backwards, None).unwrap_err(),
        SoloSpecError::InvalidSafetensors(_)
    ));
    let wrong_len = raw_safetensors(
        r#"{"x":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#,
        &[0u8; 4],
    );
    assert!(matches!(
        SafetensorsFile::parse(&wrong_len, None).unwrap_err(),
        SoloSpecError::InvalidSafetensors(_)
    ));
    let overlap = raw_safetensors(
        r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[2,6]}}"#,
        &[0u8; 8],
    );
    assert!(matches!(
        SafetensorsFile::parse(&overlap, None).unwrap_err(),
        SoloSpecError::InvalidSafetensors(_)
    ));
    let bad_meta = raw_safetensors(
        r#"{"__metadata__":{"k":1},"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        &[0u8; 4],
    );
    assert!(matches!(
        SafetensorsFile::parse(&bad_meta, None).unwrap_err(),
        SoloSpecError::InvalidSafetensors(_)
    ));
    let bad_offsets = raw_safetensors(
        r#"{"x":{"dtype":"F32","shape":[1],"data_offsets":[0]}}"#,
        &[0u8; 4],
    );
    assert!(matches!(
        SafetensorsFile::parse(&bad_offsets, None).unwrap_err(),
        SoloSpecError::InvalidSafetensors(_)
    ));
}

#[test]
fn peft_config_and_gguf_module_mapping() {
    let cfg = PeftLoraConfig::from_json_str(
        r#"{
            "peft_type": "LORA",
            "r": 8,
            "lora_alpha": 16,
            "target_modules": ["q_proj", "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj", "gate_proj", "up_proj", "down_proj"],
            "base_model_name_or_path": "Qwen/Qwen3.8-27B",
            "revision": "abc"
        }"#,
    )
    .unwrap();
    assert_eq!(cfg.rank, 8);
    assert_eq!(cfg.alpha, 16.0);
    assert_eq!(cfg.peft_type, "LORA");
    assert_eq!(cfg.base_model.as_deref(), Some("Qwen/Qwen3.8-27B"));
    assert_eq!(cfg.revision.as_deref(), Some("abc"));
    assert_eq!(cfg.alpha_over_rank(), 2.0);

    let expected = [
        ("base_model.model.model.layers.3.self_attn.q_proj", 3, "attn_q"),
        ("model.layers.4.self_attn.k_proj", 4, "attn_k"),
        ("model.layers.5.self_attn.v_proj", 5, "attn_v"),
        ("model.layers.6.self_attn.o_proj", 6, "attn_output"),
        ("model.layers.7.linear_attn.in_proj_qkv", 7, "attn_qkv"),
        ("model.layers.8.linear_attn.in_proj_z", 8, "attn_gate"),
        ("model.layers.9.linear_attn.in_proj_b", 9, "ssm_beta"),
        ("model.layers.10.linear_attn.in_proj_a", 10, "ssm_alpha"),
        ("model.layers.11.linear_attn.out_proj", 11, "ssm_out"),
        ("model.layers.12.mlp.gate_proj", 12, "ffn_gate"),
        ("model.layers.13.mlp.up_proj", 13, "ffn_up"),
        ("model.layers.14.mlp.down_proj", 14, "ffn_down"),
    ];
    for (module, layer, gguf_module) in expected {
        let mapped = map_peft_module_name(module).unwrap();
        assert_eq!(mapped.layer, layer);
        assert_eq!(mapped.gguf_module, gguf_module);
        assert_eq!(mapped.gguf_tensor, format!("blk.{layer}.{gguf_module}.weight"));
        assert_eq!(map_peft_target_module(module).unwrap(), gguf_module);
    }
    assert!(matches!(
        map_peft_module_name("model.layers.1.linear_attn.in_proj_unknown").unwrap_err(),
        SoloSpecError::UnmappedModule(_)
    ));
    assert!(matches!(
        map_peft_module_name("q_proj").unwrap_err(),
        SoloSpecError::UnmappedModule(_)
    ));
    assert!(matches!(
        map_peft_target_module("all-linear").unwrap_err(),
        SoloSpecError::UnmappedModule(_)
    ));

    for bad in [
        r#"{"lora_alpha":16,"target_modules":["q_proj"]}"#,
        r#"{"r":0,"lora_alpha":16,"target_modules":["q_proj"]}"#,
        r#"{"r":8,"lora_alpha":0,"target_modules":["q_proj"]}"#,
        r#"{"r":8,"lora_alpha":16,"target_modules":[]}"#,
        r#"{"r":8,"lora_alpha":16,"target_modules":["bogus"]}"#,
        r#"{"peft_type":"ADAPTER","r":8,"lora_alpha":16,"target_modules":["q_proj"]}"#,
        r#"{"r":8,"lora_alpha":16,"target_modules":["q_proj"],"rank_pattern":{"x":16}}"#,
        r#"{"r":8,"lora_alpha":16,"target_modules":["q_proj"],"base_model_name_or_path":3}"#,
    ] {
        assert!(PeftLoraConfig::from_json_str(bad).is_err(), "accepted {bad}");
    }
    let minimal = PeftLoraConfig::from_json_str(
        r#"{"r":4,"alpha":8,"target_modules":"linear_attn.in_proj_z"}"#,
    )
    .unwrap();
    assert_eq!(minimal.rank, 4);
    assert_eq!(minimal.alpha, 8.0);
    assert!(minimal.base_model.is_none());
}

#[test]
fn peft_adapter_loader_validates_shapes_dtypes_and_pairs() {
    let _cfg = PeftLoraConfig::from_json_str(
        r#"{"r":2,"lora_alpha":4,"target_modules":["q_proj","in_proj_qkv"]}"#,
    )
    .unwrap();
    let a_key = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight";
    let b_key = "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight";
    let gdn_a = "base_model.model.model.layers.1.linear_attn.in_proj_qkv.lora_A.default.weight";
    let gdn_b = "base_model.model.model.layers.1.linear_attn.in_proj_qkv.lora_B.default.weight";
    let adapter_bytes = safetensors_bytes(
        &[
            (a_key, SafeDtype::F32, vec![2, 4], f32_bytes(&[0.0; 8])),
            (b_key, SafeDtype::F32, vec![4, 2], f32_bytes(&[0.0; 8])),
            (gdn_a, SafeDtype::BF16, vec![2, 4], bf16_bytes(&[0.0; 8])),
            (gdn_b, SafeDtype::BF16, vec![4, 2], bf16_bytes(&[0.0; 8])),
        ],
        &[("format", "pt")],
    );
    let cfg_json = serde_json::to_vec(&serde_json::json!({
        "r": 2, "lora_alpha": 4, "target_modules": ["q_proj", "in_proj_qkv"]
    }))
    .unwrap();
    let adapter = load_peft_adapter_from_bytes(&cfg_json, &adapter_bytes, None).unwrap();
    assert_eq!(adapter.tensors().len(), 4);
    assert_eq!(adapter.module_count(), 2);
    assert_eq!(adapter.metadata().get("format").map(String::as_str), Some("pt"));
    let q_a = adapter
        .tensor("blk.0.attn_q.weight", LoraRole::A)
        .unwrap();
    assert_eq!(q_a.source_key, a_key);
    assert_eq!(q_a.layer, 0);
    assert_eq!(q_a.shape, vec![2, 4]);
    assert_eq!(q_a.data.len(), 32);
    let q_b = adapter
        .tensor("blk.0.attn_q.weight", LoraRole::B)
        .unwrap();
    assert_eq!(q_b.role, LoraRole::B);
    let gdn = adapter
        .tensor("blk.1.attn_qkv.weight", LoraRole::A)
        .unwrap();
    assert_eq!(gdn.dtype, SafeDtype::BF16);

    let mut pins = PinnedHashes::default();
    pins.adapter_config = Some(sha256_hex(&cfg_json));
    pins.adapter_model = Some(sha256_hex(&adapter_bytes));
    pins.verify_all_hex().unwrap();
    assert!(load_peft_adapter_from_bytes(&cfg_json, &adapter_bytes, Some(&pins)).is_ok());
    let mut wrong = pins.clone();
    wrong.adapter_model = Some("0".repeat(64));
    assert!(matches!(
        load_peft_adapter_from_bytes(&cfg_json, &adapter_bytes, Some(&wrong)).unwrap_err(),
        SoloSpecError::HashMismatch { .. }
    ));

    let cases = [
        ("rank_a", safetensors_bytes(&[(a_key, SafeDtype::F32, vec![3, 4], f32_bytes(&[0.0; 12])), (b_key, SafeDtype::F32, vec![4, 2], f32_bytes(&[0.0; 8]))], &[])),
        ("rank_b", safetensors_bytes(&[(a_key, SafeDtype::F32, vec![2, 4], f32_bytes(&[0.0; 8])), (b_key, SafeDtype::F32, vec![4, 3], f32_bytes(&[0.0; 12]))], &[])),
        ("missing_b", safetensors_bytes(&[(a_key, SafeDtype::F32, vec![2, 4], f32_bytes(&[0.0; 8]))], &[])),
        ("nonfloat", safetensors_bytes(&[(a_key, SafeDtype::U8, vec![2, 4], vec![0; 8]), (b_key, SafeDtype::F32, vec![4, 2], f32_bytes(&[0.0; 8]))], &[])),
        ("mismatch_dtype", safetensors_bytes(&[(a_key, SafeDtype::F32, vec![2, 4], f32_bytes(&[0.0; 8])), (b_key, SafeDtype::BF16, vec![4, 2], bf16_bytes(&[0.0; 8]))], &[])),
        ("unmapped_key", safetensors_bytes(&[("model.layers.0.self_attn.q_proj.lora_A.weight", SafeDtype::F32, vec![2, 4], f32_bytes(&[0.0; 8])), ("model.layers.0.self_attn.q_proj.lora_B.weight", SafeDtype::F32, vec![4, 2], f32_bytes(&[0.0; 8])), ("model.layers.0.self_attn.bogus.lora_A.weight", SafeDtype::F32, vec![2, 4], f32_bytes(&[0.0; 8]))], &[])),
        ("undeclared_target", safetensors_bytes(&[("model.layers.0.self_attn.v_proj.lora_A.weight", SafeDtype::F32, vec![2, 4], f32_bytes(&[0.0; 8])), ("model.layers.0.self_attn.v_proj.lora_B.weight", SafeDtype::F32, vec![4, 2], f32_bytes(&[0.0; 8]))], &[])),
        ("random_key", safetensors_bytes(&[("other.weight", SafeDtype::F32, vec![2, 4], f32_bytes(&[0.0; 8]))], &[])),
    ];
    for (name, bytes) in cases {
        let err = load_peft_adapter_from_bytes(&cfg_json, &bytes, None).unwrap_err();
        assert!(
            matches!(
                err,
                SoloSpecError::InvalidAdapter(_)
                    | SoloSpecError::UnsupportedDtype { .. }
                    | SoloSpecError::UnmappedModule(_)
            ),
            "{name}: {err:?}"
        );
    }
}

#[test]
fn peft_and_litetree_directory_loaders_use_pins() {
    let dir = temp_dir("pair");
    let litetree = dir.join("litetree");
    std::fs::create_dir_all(&litetree).unwrap();
    let cfg = small_config(2, 2, 1);
    let cfg_json = serde_json::json!({
        "d_embed": cfg.d_embed, "depth": cfg.depth, "K": cfg.k,
        "r": cfg.r, "d_h": cfg.d_h, "hid": cfg.hid, "m_h": cfg.m_h
    })
    .to_string();
    let head_bytes = safetensors_bytes(&head_tensors_for_safetensors(&cfg), &[]);
    let adapter_cfg = r#"{"r":2,"lora_alpha":4,"target_modules":["q_proj"]}"#;
    let adapter_bytes = safetensors_bytes(
        &[
            (
                "model.layers.0.self_attn.q_proj.lora_A.weight",
                SafeDtype::F32,
                vec![2, 4],
                f32_bytes(&[0.0; 8]),
            ),
            (
                "model.layers.0.self_attn.q_proj.lora_B.weight",
                SafeDtype::F32,
                vec![4, 2],
                f32_bytes(&[0.0; 8]),
            ),
        ],
        &[],
    );
    std::fs::write(dir.join("adapter_config.json"), adapter_cfg).unwrap();
    std::fs::write(dir.join("adapter_model.safetensors"), &adapter_bytes).unwrap();
    std::fs::write(litetree.join("config.json"), &cfg_json).unwrap();
    std::fs::write(litetree.join("head.safetensors"), &head_bytes).unwrap();
    let mut pins = PinnedHashes::default();
    pins.adapter_config = Some(sha256_hex(adapter_cfg.as_bytes()));
    pins.adapter_model = Some(sha256_hex(&adapter_bytes));
    pins.litetree_config = Some(sha256_hex(cfg_json.as_bytes()));
    pins.litetree_head = Some(sha256_hex(&head_bytes));
    let (adapter, head) = load_litetree_pair_dir(&dir, Some(&pins)).unwrap();
    assert_eq!(adapter.module_count(), 1);
    assert_eq!(head.config().k, 2);
    let mut wrong = pins.clone();
    wrong.litetree_config = Some("f".repeat(64));
    assert!(matches!(
        load_litetree_pair_dir(&dir, Some(&wrong)).unwrap_err(),
        SoloSpecError::HashMismatch { .. }
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let pins_from_json = PinnedHashes::from_json_str(
        r#"{"adapter_model.safetensors":"0000000000000000000000000000000000000000000000000000000000000000"}"#,
    )
    .unwrap();
    assert!(pins_from_json.adapter_model.is_some());
    assert!(PinnedHashes::from_json_str(r#"{"bad":1}"#).is_err());
}

#[test]
fn litetree_config_defaults_generic_and_validation() {
    let default_cfg = LiteTreeHeadConfig::default();
    assert_eq!(
        (default_cfg.d_embed, default_cfg.depth, default_cfg.k, default_cfg.r,
         default_cfg.d_h, default_cfg.hid, default_cfg.m_h),
        (5120, 31, 20, 512, 5120, 512, 32)
    );
    assert!(default_cfg.is_qwen38_default());
    let parsed = LiteTreeHeadConfig::from_json_str(
        r#"{"d_embed":5120,"depth":31,"K":20,"r":512,"d_h":5120,"hid":512,"m_h":32,"drop":0.5,"drop_h":0.1}"#,
    )
    .unwrap();
    assert_eq!(parsed, default_cfg);
    assert_eq!(parsed.feature_dim().unwrap(), 147);
    assert_eq!(parsed.context_dim().unwrap(), 72);

    let generic = LiteTreeHeadConfig::from_json_str(
        r#"{"d_embed":8,"depth":2,"K":3,"r":4,"d_h":8,"hid":6,"m_h":2,"extra_field":"kept"}"#,
    )
    .unwrap();
    assert_eq!(generic.d_embed, 8);
    assert_eq!(generic.k, 3);
    assert_eq!(generic.extra.get("extra_field").and_then(Value::as_str), Some("kept"));
    assert_eq!(generic.feature_dim().unwrap(), 4 * 3 + 2 + 4 + 2);
    assert!(!generic.is_qwen38_default());

    let partial = LiteTreeHeadConfig::from_json_str("{}").unwrap();
    assert_eq!(partial, default_cfg);
    for bad in [
        r#"{"d_embed":0}"#,
        r#"{"K":-1}"#,
        r#"{"depth":"2"}"#,
        r#"{"drop":2.0}"#,
        r#"{"r":0}"#,
    ] {
        assert!(LiteTreeHeadConfig::from_json_str(bad).is_err(), "accepted {bad}");
    }
}

#[test]
fn litetree_head_loader_validates_shapes_and_dtypes() {
    let cfg = small_config(3, 2, 2);
    let bytes = safetensors_bytes(&head_tensors_for_safetensors(&cfg), &[]);
    let head = LiteTreeHead::from_bytes(br#"{"d_embed":2,"depth":2,"K":3,"r":2,"d_h":2,"hid":2,"m_h":2}"#, &bytes, None).unwrap();
    assert_eq!(head.config().k, 3);
    assert_eq!(head.tensor("g").unwrap().shape(), &[2, 2]);
    let hash = sha256_hex(&bytes);
    assert!(LiteTreeHead::from_bytes(br#"{"d_embed":2,"depth":2,"K":3,"r":2,"d_h":2,"hid":2,"m_h":2}"#, &bytes, Some(&hash)).is_ok());
    assert!(matches!(
        LiteTreeHead::from_bytes(br#"{"d_embed":2,"depth":2,"K":3,"r":2,"d_h":2,"hid":2,"m_h":2}"#, &bytes, Some(&"0".repeat(64))).unwrap_err(),
        SoloSpecError::HashMismatch { .. }
    ));
    let parse_err = LiteTreeHead::from_bytes(b"{", &bytes, None).unwrap_err();
    assert!(matches!(parse_err, SoloSpecError::InvalidHead(_)));

    let mut missing = head_tensors_for_safetensors(&cfg);
    missing.retain(|(name, _, _, _)| *name != "eq");
    let missing_bytes = safetensors_bytes(&missing, &[]);
    let err = LiteTreeHead::from_bytes(br#"{"d_embed":2,"depth":2,"K":3,"r":2,"d_h":2,"hid":2,"m_h":2}"#, &missing_bytes, None).unwrap_err();
    assert_eq!(err, SoloSpecError::TensorMissing("eq".into()));

    let mut wrong_shape = head_tensors_for_safetensors(&cfg);
    for (name, _, shape, data) in &mut wrong_shape {
        if *name == "g" {
            *shape = vec![2, 3];
            *data = f32_bytes(&[0.0; 6]);
        }
    }
    let wrong_bytes = safetensors_bytes(&wrong_shape, &[]);
    let err = LiteTreeHead::from_bytes(br#"{"d_embed":2,"depth":2,"K":3,"r":2,"d_h":2,"hid":2,"m_h":2}"#, &wrong_bytes, None).unwrap_err();
    assert!(matches!(err, SoloSpecError::ShapeMismatch { .. }));

    let mut wrong_dtype = head_tensors_for_safetensors(&cfg);
    for (name, dtype, _, data) in &mut wrong_dtype {
        if *name == "log_a" {
            *dtype = SafeDtype::U8;
            *data = vec![0, 0];
        }
    }
    let dtype_bytes = safetensors_bytes(&wrong_dtype, &[]);
    let err = LiteTreeHead::from_bytes(br#"{"d_embed":2,"depth":2,"K":3,"r":2,"d_h":2,"hid":2,"m_h":2}"#, &dtype_bytes, None).unwrap_err();
    assert!(matches!(err, SoloSpecError::UnsupportedDtype { .. }));

    let mut wrong_q = head_tensors_for_safetensors(&cfg);
    for (name, _, shape, data) in &mut wrong_q {
        if *name == "q.weight" {
            *shape = vec![1, 7];
            *data = f32_bytes(&[0.0; 7]);
        }
    }
    let q_bytes = safetensors_bytes(&wrong_q, &[]);
    let err = LiteTreeHead::from_bytes(br#"{"d_embed":2,"depth":2,"K":3,"r":2,"d_h":2,"hid":2,"m_h":2}"#, &q_bytes, None).unwrap_err();
    assert!(matches!(err, SoloSpecError::ShapeMismatch { .. }));
}

#[test]
fn embedding_checks_enforce_bf16_shape_and_hash() {
    let cfg = small_config(2, 2, 1);
    let vocab = 3usize;
    let values = vec![1.0f32, 0.0, 0.0, 1.0, 0.5, -0.5];
    let bytes = bf16_bytes(&values);
    let hash = sha256_hex(&bytes);
    check_embedding_bf16(&bytes, SafeDtype::BF16, &[vocab, 2], vocab, 2, Some(&hash)).unwrap();
    check_litetree_embedding(&cfg, &bytes, SafeDtype::BF16, &[vocab, 2], vocab, Some(&hash)).unwrap();
    assert!(matches!(
        check_embedding_bf16(&bytes, SafeDtype::F32, &[vocab, 2], vocab, 2, None).unwrap_err(),
        SoloSpecError::InvalidEmbedding(_)
    ));
    assert!(matches!(
        check_embedding_bf16(&bytes, SafeDtype::BF16, &[vocab, 3], vocab, 2, None).unwrap_err(),
        SoloSpecError::ShapeMismatch { .. }
    ));
    assert!(matches!(
        check_embedding_bf16(&bytes[..bytes.len() - 1], SafeDtype::BF16, &[vocab, 2], vocab, 2, None).unwrap_err(),
        SoloSpecError::InvalidEmbedding(_)
    ));
    assert!(matches!(
        check_embedding_bf16(&bytes, SafeDtype::BF16, &[vocab, 2], vocab, 2, Some(&"1".repeat(64))).unwrap_err(),
        SoloSpecError::HashMismatch { .. }
    ));
    let err = check_qwen38_embedding(&[], SafeDtype::BF16, &[1, 1], None).unwrap_err();
    assert!(matches!(err, SoloSpecError::ShapeMismatch { .. }));
}

#[test]
fn scorer_zero_head_recovers_draft_log_probabilities() {
    let cfg = small_config(3, 2, 2);
    let head = make_head(cfg.clone(), zero_head_tensors(&cfg));
    let vocab = 5;
    let embedding = vec![0.0f32; vocab * cfg.d_embed];
    let scorer = LiteTreeScorer::from_head_and_embedding_f32(&head, &embedding, vocab).unwrap();
    let lp = vec![
        0.5f32.ln(), 0.3f32.ln(), 0.1f32.ln(),
        0.4f32.ln(), 0.25f32.ln(), 0.15f32.ln(),
    ];
    let ids = vec![0u32, 1, 2, 2, 0, 1];
    let hidden = vec![0.0f32; cfg.depth * cfg.d_h];
    let out = scorer.scores(&ids, &lp, 3, &hidden).unwrap();
    assert_eq!(out.shape(), [2, 4, 3]);
    for j in 0..2 {
        for s in 0..4 {
            for c in 0..3 {
                let got = out.get(j, s, c).unwrap();
                let expected = lp[j * 3 + c];
                assert!(
                    (got - expected).abs() < 2e-5,
                    "row {j} slot {s} rank {c}: got {got}, expected {expected}"
                );
            }
        }
    }
}

#[test]
fn scorer_tail_mass_feature_flows_through_mlp_and_log_softmax() {
    let cfg = small_config(3, 2, 2);
    let mut tensors = zero_head_tensors(&cfg);
    let feature_dim = cfg.feature_dim().unwrap();
    {
        let (_, mlp0) = tensors.get_mut("mlp.0.weight").unwrap();
        mlp0[0 * feature_dim + 2 * cfg.k] = 1.0;
    }
    {
        let (_, mlp2) = tensors.get_mut("mlp.2.weight").unwrap();
        mlp2[0 * cfg.hid + 0] = 2.0;
    }
    let head = make_head(cfg.clone(), tensors);
    let vocab = 5;
    let scorer = LiteTreeScorer::from_head_and_embedding_f32(
        &head,
        &vec![0.0; vocab * cfg.d_embed],
        vocab,
    )
    .unwrap();
    let lp = vec![
        0.5f32.ln(), 0.3f32.ln(), 0.1f32.ln(),
        0.4f32.ln(), 0.25f32.ln(), 0.15f32.ln(),
    ];
    let ids = vec![0u32, 1, 2, 2, 0, 1];
    let hidden = vec![0.0f32; cfg.depth * cfg.d_h];
    let out = scorer.scores(&ids, &lp, 3, &hidden).unwrap();
    let missing = [0.1f32.ln(), 0.2f32.ln()];
    for j in 0..2 {
        let none = missing[j];
        let delta = 2.0 * (none / (1.0 + (-none).exp()));
        let logits = [
            lp[j * 3] + delta,
            lp[j * 3 + 1],
            lp[j * 3 + 2],
            none,
        ];
        let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let lse = max + logits.iter().map(|v| (v - max).exp()).sum::<f32>().ln();
        for s in 0..4 {
            for c in 0..3 {
                let got = out.get(j, s, c).unwrap();
                let expected = logits[c] - lse;
                assert!(
                    (got - expected).abs() < 2e-5,
                    "row {j} slot {s} rank {c}: got {got}, expected {expected}"
                );
            }
        }
    }
}

#[test]
fn scorer_projection_bilinear_and_feature_fixture() {
    let cfg = test3_config();
    let mut tensors = zero_head_tensors(&cfg);
    let set = |tensors: &mut BTreeMap<String, (Vec<usize>, Vec<f32>)>, name: &str, values: Vec<f32>| {
        let shape = tensors.get(name).unwrap().0.clone();
        tensors.insert(name.to_string(), (shape, values));
    };
    set(&mut tensors, "w.weight", vec![1.0, 0.0]);
    set(&mut tensors, "Wv.weight", vec![1.0, 0.0, 0.0, 1.0]);
    set(&mut tensors, "Wu.weight", vec![1.0, 0.0, 0.0, 1.0]);
    set(&mut tensors, "Wh.weight", vec![1.0, 0.0]);
    set(&mut tensors, "M.weight", vec![1.0, 0.0, 0.0, 1.0]);
    set(&mut tensors, "q.weight", vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    set(&mut tensors, "eq", vec![0.5, -0.25]);
    set(&mut tensors, "bn", vec![0.1, 0.2]);
    {
        let (_, t) = tensors.get_mut("T").unwrap();
        for j in 0..2 {
            for s in 0..3 {
                for c in 0..2 {
                    t[(j * 3 + s) * 2 + c] = (j * 100 + s * 10 + c) as f32 * 0.001;
                }
            }
        }
    }
    let head = make_head(cfg.clone(), tensors);
    let vocab = 4;
    let embedding = vec![
        1.0, 1.0,
        1.0, -1.0,
        -1.0, 1.0,
        -1.0, -1.0,
    ];
    let scorer = LiteTreeScorer::from_head_and_embedding_f32(&head, &embedding, vocab).unwrap();
    let tables = scorer.tables();
    assert_eq!(tables.unary_token(0), Some(1.0));
    assert_eq!(tables.unary_token(2), Some(-1.0));
    assert_eq!(tables.child_row(1).unwrap(), &[1.0, -1.0]);
    assert_eq!(tables.child_row(3).unwrap(), &[-1.0, -1.0]);
    let inv1 = 1.0 / (1.0f32 + 1e-5).sqrt();
    let p0 = tables.parent_row(0).unwrap();
    assert!(p0[0].abs() < 1e-6 && p0[1].abs() < 1e-6);
    let p1 = tables.parent_row(1).unwrap();
    assert!((p1[0] - inv1).abs() < 2e-5 && (p1[1] + inv1).abs() < 2e-5);
    let p2 = tables.parent_row(2).unwrap();
    assert!((p2[0] + inv1).abs() < 2e-5 && (p2[1] - inv1).abs() < 2e-5);

    let lp = vec![0.5f32.ln(), 0.25f32.ln(), 0.6f32.ln(), 0.1f32.ln()];
    let ids = vec![0u32, 1, 0, 1];
    let hidden = vec![1.0f32, -1.0];
    let out = scorer.scores(&ids, &lp, 2, &hidden).unwrap();
    let none0 = 0.25f32.ln();
    let none1 = 0.3f32.ln();
    let hp = 0.5 / (0.25f32 + 1e-5).sqrt();
    let sim0 = -2.0 * inv1 * hp / 2.0f32.sqrt();
    let tval = |j: usize, s: usize, c: usize| (j * 100 + s * 10 + c) as f32 * 0.001;
    let expect = |j: usize, s: usize, c: usize| -> f32 {
        let (z0, z1, zn) = if j == 0 {
            let base0 = lp[0] + 1.0 + 7.0;
            let base1 = lp[1] + 1.0 + 8.0;
            (
                base0 + tval(0, s, 0) + sim0,
                base1 + tval(0, s, 1),
                none0 + 0.1,
            )
        } else if s == 0 {
            (
                lp[2] + tval(1, 0, 0) + 1.0 + 7.0 - 0.25,
                lp[3] + tval(1, 0, 1) + 1.0 + 8.0,
                none1 + 0.2,
            )
        } else if s == 1 {
            (
                lp[2] + tval(1, 1, 0) + 1.0 + 7.0 + sim0,
                lp[3] + tval(1, 1, 1) + 1.0 + 8.0 - 0.25,
                none1 + 0.2,
            )
        } else {
            let sim_root1 = 2.0 * inv1 * hp / 2.0f32.sqrt();
            (
                lp[2] + tval(1, 2, 0) + 1.0 + 7.0 + sim_root1,
                lp[3] + tval(1, 2, 1) + 1.0 + 8.0,
                none1 + 0.2,
            )
        };
        let logits = [z0, z1, zn];
        let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let lse = max + logits.iter().map(|v| (v - max).exp()).sum::<f32>().ln();
        logits[c] - lse
    };
    for j in 0..2 {
        for s in 0..3 {
            for c in 0..2 {
                let got = out.get(j, s, c).unwrap();
                let want = expect(j, s, c);
                assert!(
                    (got - want).abs() < 3e-4,
                    "row {j} slot {s} rank {c}: got {got}, want {want}"
                );
            }
        }
    }
}

#[test]
fn projection_uses_bf16_rounding_boundaries() {
    let cfg = test3_config();
    let mut tensors = zero_head_tensors(&cfg);
    {
        let (_, w) = tensors.get_mut("w.weight").unwrap();
        w[0] = 1.0;
        w[1] = 1.0;
    }
    {
        let (_, wv) = tensors.get_mut("Wv.weight").unwrap();
        wv[0] = 1.0;
    }
    let head = make_head(cfg.clone(), tensors);
    let weights = LiteTreeWeights::from_head(&head).unwrap();
    let embedding = vec![2.0f32, 0.0];
    let tables = project_vocab_f32(&weights, &embedding, 1).unwrap();
    let inv = 1.0 / (2.0f32 + 1e-5).sqrt();
    let norm = bf16_round(2.0 * inv);
    assert_eq!(tables.child_row(0).unwrap()[0], norm);
    assert_eq!(
        tables.unary_token(0).unwrap(),
        bf16_round(norm)
    );
}

#[test]
fn scorer_rejects_bad_input_dimensions() {
    let cfg = small_config(2, 2, 1);
    let head = make_head(cfg.clone(), zero_head_tensors(&cfg));
    let scorer = LiteTreeScorer::from_head_and_embedding_f32(
        &head,
        &vec![0.0; 3 * cfg.d_embed],
        3,
    )
    .unwrap();
    let lp = vec![0.0f32; 4];
    let ids = vec![0u32; 4];
    let hidden = vec![0.0f32; 4];
    assert!(scorer.scores(&ids[..2], &lp, 0, &hidden).is_err());
    assert!(scorer.scores(&ids, &lp[..2], 0, &hidden).is_err());
    assert!(scorer.scores(&ids, &lp, 9, &hidden).is_err());
    assert!(scorer.scores(&ids, &lp, 0, &hidden[..1]).is_err());
    let mut bad_lp = lp.clone();
    bad_lp[0] = f32::NAN;
    assert!(scorer.scores(&ids, &bad_lp, 0, &hidden).is_err());
}

#[test]
fn tree_builder_uniform_ties_match_best_first_contract() {
    let cfg = TreeBuildConfig::qwen38();
    let ids: Vec<u32> = (0..cfg.depth * cfg.k)
        .map(|i| 100 + i as u32)
        .collect();
    let scores = vec![-1.0f32; cfg.depth * (cfg.k + 1) * cfg.k];
    let tree = build_best_first_tree(&ids, &scores, 17, cfg.depth, cfg, QWEN38_MASK_TOKEN).unwrap();
    assert_eq!(tree.valid_len(), 32);
    assert_eq!(tree.len(), 32);
    let mut expected_tokens = vec![17u32];
    expected_tokens.extend_from_slice(&ids[0..cfg.k]);
    expected_tokens.extend_from_slice(&ids[cfg.k..cfg.k + 11]);
    assert_eq!(tree.tokens(), expected_tokens.as_slice());
    let mut expected_parents = vec![None];
    expected_parents.extend(std::iter::repeat_n(Some(0), cfg.k));
    expected_parents.extend(std::iter::repeat_n(Some(1), 11));
    assert_eq!(tree.parents(), expected_parents.as_slice());
    let mut expected_depths = vec![0u32];
    expected_depths.extend(std::iter::repeat_n(1, cfg.k));
    expected_depths.extend(std::iter::repeat_n(2, 11));
    assert_eq!(tree.depths(), expected_depths.as_slice());
    for i in 1..tree.valid_len() {
        assert!(tree.path_logprobs()[i].is_finite());
        assert!(tree.path_scores()[i] > 0.0);
    }
    let draft = tree
        .to_draft_tree(1, rusting_strata::spec_tree::DraftSourceKind::Small, 7)
        .unwrap();
    assert_eq!(draft.len(), tree.valid_len());
    draft.validate().unwrap();
}

#[test]
fn tree_builder_sorts_per_parent_and_uses_original_slot_rank() {
    let cfg = TreeBuildConfig::new(2, 2, 4);
    let ids = vec![10u32, 11, 20, 21];
    let slots = cfg.k + 1;
    let mut scores = vec![-10.0f32; cfg.depth * slots * cfg.k];
    let mut set = |j: usize, s: usize, c: usize, v: f32| {
        scores[(j * slots + s) * cfg.k + c] = v;
    };
    set(0, 2, 0, -0.5);
    set(0, 2, 1, -0.1);
    set(1, 1, 0, -2.0);
    set(1, 1, 1, -0.2);
    set(1, 0, 0, -5.0);
    set(1, 0, 1, -5.0);
    let tree = build_best_first_tree(&ids, &scores, 99, 2, cfg, 777).unwrap();
    assert_eq!(tree.valid_len(), 4);
    assert_eq!(tree.tokens(), &[99, 11, 21, 10]);
    assert_eq!(tree.parents(), &[None, Some(0), Some(1), Some(0)]);
    assert_eq!(tree.depths(), &[0, 1, 2, 1]);
    let expected_logs = [0.0f64, -0.1, -0.3, -0.5];
    for (i, expected) in expected_logs.iter().enumerate() {
        assert!((tree.path_logprobs()[i] - expected).abs() < 1e-7);
        assert!((tree.path_scores()[i] - expected.exp()).abs() < 1e-7);
    }

    let tie_cfg = TreeBuildConfig::new(2, 2, 2);
    let mut tie_scores = vec![-10.0f32; 2 * slots * 2];
    tie_scores[(0 * slots + 2) * 2] = -0.2;
    tie_scores[(0 * slots + 2) * 2 + 1] = -0.2;
    let tie_tree = build_best_first_tree(&ids, &tie_scores, 7, 2, tie_cfg, 777).unwrap();
    assert_eq!(tie_tree.tokens(), &[7, 10]);
    assert_eq!(tie_tree.valid_len(), 2);
}

#[test]
fn tree_builder_budget_depth_and_exhausted_tail() {
    let cfg = TreeBuildConfig::new(2, 2, 6);
    let ids: Vec<u32> = (0..(cfg.depth * cfg.k) as u32).collect();
    let slots = cfg.k + 1;
    let scores = vec![-1.0f32; cfg.depth * slots * cfg.k];

    let zero_live = build_best_first_tree(&ids, &scores, 7, 0, cfg, 900).unwrap();
    assert_eq!(zero_live.valid_len(), 1);
    assert_eq!(zero_live.tokens(), &[7, 900, 900, 900, 900, 900]);
    assert_eq!(
        zero_live.parents(),
        &[None, Some(0), Some(0), Some(1), Some(1), Some(2)]
    );
    assert_eq!(zero_live.depths(), &[0, 1, 1, 2, 2, 2]);
    for i in 1..6 {
        assert_eq!(zero_live.path_scores()[i], 0.0);
        assert_eq!(zero_live.path_logprobs()[i], f64::NEG_INFINITY);
    }

    let one_live = build_best_first_tree(&ids, &scores, 7, 1, cfg, 900).unwrap();
    assert_eq!(one_live.valid_len(), 3);
    assert_eq!(one_live.tokens()[..3], [7, 0, 1]);
    assert_eq!(one_live.tokens()[3..], [900, 900, 900]);
    assert_eq!(
        one_live.parents(),
        &[None, Some(0), Some(0), Some(1), Some(1), Some(2)]
    );

    let small_budget = TreeBuildConfig::new(2, 2, 2);
    let tree = build_best_first_tree(&ids, &scores, 7, 2, small_budget, 900).unwrap();
    assert_eq!(tree.valid_len(), 2);
    assert_eq!(tree.len(), 2);
    let full = build_best_first_tree(&ids, &scores, 7, 2, TreeBuildConfig::new(2, 2, 7), 900).unwrap();
    assert_eq!(full.valid_len(), 7);
    assert_eq!(full.len(), 7);
    assert!(full.depths().iter().all(|&d| d <= 2));

    assert!(build_best_first_tree(&ids[..1], &scores, 7, 0, cfg, 900).is_err());
    assert!(build_best_first_tree(&ids, &scores[..1], 7, 0, cfg, 900).is_err());
    assert!(build_best_first_tree(&ids, &scores, 7, 3, cfg, 900).is_err());
    let mut bad = scores.clone();
    bad[0] = f32::NAN;
    assert!(build_best_first_tree(&ids, &bad, 7, 2, cfg, 900).is_err());
}

#[test]
fn carry_topk_masks_token_and_renormalizes() {
    let logits = vec![0.0f32, 5.0, 1.0, 4.0, 2.0];
    let row = CarryRow::from_logits(&logits, 3, 1.0, 1).unwrap();
    assert_eq!(row.tokens, vec![1, 3, 4]);
    assert_eq!(row.probs[0], 0.0);
    let denom = 4.0f32.exp() + 2.0f32.exp();
    let p3 = 4.0f32.exp() / denom;
    let p4 = 2.0f32.exp() / denom;
    assert!((row.probs[1] - p3).abs() < 1e-6);
    assert!((row.probs[2] - p4).abs() < 1e-6);
    assert!((row.probs[1] + row.probs[2] - 1.0).abs() < 1e-6);

    let tied = CarryRow::from_logits(&[1.0, 1.0, 1.0, 1.0], 2, 1.0, 99).unwrap();
    assert_eq!(tied.tokens, vec![0, 1]);
    assert!((tied.probs[0] - 0.5).abs() < 1e-6 && (tied.probs[1] - 0.5).abs() < 1e-6);

    let hot = CarryRow::from_topk_logits(&[10.0, 9.0, 8.0], &[4, 1, 2], 0.0, 1).unwrap();
    assert_eq!(hot.tokens, vec![4, 1, 2]);
    assert!(hot.probs[0] > 0.99 && hot.probs[1] == 0.0);
    assert!((hot.probs[0] + hot.probs[2] - 1.0).abs() < 1e-5);

    assert!(CarryRow::from_logits(&logits, 6, 1.0, 1).is_err());
    assert!(CarryRow::from_logits(&logits, 0, 1.0, 1).is_err());
    assert!(CarryRow::from_logits(&[f32::NAN, 0.0], 1, 1.0, 0).is_err());
    assert!(CarryRow::from_topk_logits(&[1.0], &[0, 1], 1.0, 0).is_err());
}

#[test]
fn verifier_carry_aligns_rows_and_shifts_after_accept() {
    let rows = 3;
    let vocab = 4;
    let out_k = 2;
    let logits = vec![
        0.0f32, 1.0, 2.0, 3.0,
        4.0, 0.0, 1.0, 2.0,
        0.0, 5.0, 1.0, 2.0,
    ];
    let carry = VerifierCarry::from_verifier_logits(&logits, rows, vocab, out_k, 1.0, 3).unwrap();
    assert_eq!(carry.len(), 3);
    assert_eq!(carry.row(0).unwrap().tokens, vec![3, 3]);
    assert_eq!(carry.row(0).unwrap().probs, vec![1.0, 0.0]);
    let r0 = carry.row(0).unwrap();
    assert_eq!(r0.tokens, vec![3, 3]);
    let r1 = carry.row(1).unwrap();
    assert_eq!(r1.tokens, vec![3, 2]);
    assert_eq!(r1.probs[0], 0.0);
    assert!((r1.probs[1] - 1.0).abs() < 1e-6);
    let r2 = carry.row(2).unwrap();
    assert_eq!(r2.tokens, vec![0, 3]);
    assert!((r2.probs[0] - 1.0).abs() < 1e-6);
    assert_eq!(r2.probs[1], 0.0);

    let shifted = carry.shift_after_accept(1, 9, 3).unwrap();
    assert_eq!(shifted.row(0).unwrap().tokens, vec![9, 3]);
    assert_eq!(shifted.row(0).unwrap().probs, vec![1.0, 0.0]);
    assert_eq!(shifted.row(1).unwrap(), carry.row(2).unwrap());
    assert_eq!(shifted.row(2).unwrap().tokens, vec![3, 3]);
    assert_eq!(shifted.row(2).unwrap().probs, vec![1.0, 0.0]);

    assert!(VerifierCarry::from_verifier_logits(&logits, 2, vocab, out_k, 1.0, 3).is_err());
    assert!(VerifierCarry::from_rows(vec![]).is_err());
}

#[test]
fn soft_carry_embedding_weighted_sum_and_bf16_accumulator() {
    let vocab = 4;
    let dim = 2;
    let embedding = vec![
        1.0f32, 0.0,
        0.0, 1.0,
        2.0, 2.0,
        10.0, 10.0,
    ];
    let out = soft_carry_embedding_f32(&embedding, vocab, dim, &[0, 2], &[0.5, 0.5], 3).unwrap();
    assert!((out[0] - 1.5).abs() < 1e-6 && (out[1] - 1.0).abs() < 1e-6);

    let masked = soft_carry_embedding_f32(
        &embedding,
        vocab,
        dim,
        &[0, 3, 2],
        &[0.5, 0.25, 0.25],
        3,
    )
    .unwrap();
    assert!((masked[0] - 4.0 / 3.0).abs() < 1e-6);
    assert!((masked[1] - 2.0 / 3.0).abs() < 1e-6);

    let all_masked =
        soft_carry_embedding_f32(&embedding, vocab, dim, &[3], &[1.0], 3).unwrap();
    assert_eq!(all_masked, vec![0.0, 0.0]);

    let bf = soft_carry_embedding_bf16(&embedding, vocab, dim, &[0, 2], &[0.5, 0.5], 3).unwrap();
    assert_eq!(bf, vec![1.5, 1.0]);

    let bf_frac = soft_carry_embedding_bf16(
        &embedding,
        vocab,
        dim,
        &[0, 1],
        &[1.0 / 3.0, 2.0 / 3.0],
        3,
    )
    .unwrap();
    assert!(bf_frac.iter().all(|v| bf16_round(*v) == *v));
    assert!((bf_frac[0] - 1.0 / 3.0).abs() < 0.01);
    assert!((bf_frac[1] - 2.0 / 3.0).abs() < 0.01);

    let bytes = bf16_bytes(&[1.0, 2.0]);
    let from_bytes = soft_carry_embedding_from_bf16_bytes(
        &bytes,
        2,
        1,
        &[0, 1],
        &[0.5, 0.5],
        99,
        CarryPrecision::F32,
    )
    .unwrap();
    assert!((from_bytes[0] - 1.5).abs() < 1e-6);

    let row = CarryRow { tokens: vec![0, 2], probs: vec![0.5, 0.5] };
    let normed = row.normalized_probs(None).unwrap();
    assert!((normed[0] - 0.5).abs() < 1e-6 && (normed[1] - 0.5).abs() < 1e-6);
    assert!(soft_carry_embedding_f32(&embedding, vocab, dim, &[0, 9], &[0.5, 0.5], 3).is_err());
    assert!(soft_carry_embedding_from_bf16_bytes(&bytes[..1], 2, 1, &[0], &[1.0], 99, CarryPrecision::F32).is_err());
}

#[test]
fn request_control_eligibility_rejects_and_accepts_contract() {
    let base = RequestControlState::default();
    assert!(check_solospec_request(&base).is_ok());
    assert!(is_solospec_request_eligible(&base));

    let reject = |mut state: RequestControlState,
                  mutate: &dyn Fn(&mut RequestControlState),
                  field: &'static str,
                  reason: IneligibilityReason| {
        mutate(&mut state);
        let err = state.check().unwrap_err();
        assert_eq!(err.field, field);
        assert_eq!(err.reason, reason);
        assert!(err.message.starts_with(&format!("SoloSpec does not support {field}")));
    };
    let state = RequestControlState::default();
    reject(
        state.clone(),
        &|s| {
            s.logit_bias.insert("1000".into(), 100.0);
        },
        "logit_bias",
        IneligibilityReason::LogitBias,
    );
    reject(state.clone(), &|s| s.min_new_tokens = 7, "min_new_tokens", IneligibilityReason::MinNewTokens);
    reject(state.clone(), &|s| s.min_tokens = 7, "min_tokens", IneligibilityReason::MinTokens);
    reject(state.clone(), &|s| s.presence_penalty = 2.0, "presence_penalty", IneligibilityReason::PresencePenalty);
    reject(state.clone(), &|s| s.frequency_penalty = 2.0, "frequency_penalty", IneligibilityReason::FrequencyPenalty);
    reject(state.clone(), &|s| s.repetition_penalty = 2.0, "repetition_penalty", IneligibilityReason::RepetitionPenalty);
    reject(state.clone(), &|s| s.repetition_penalty = f64::NAN, "repetition_penalty", IneligibilityReason::RepetitionPenalty);
    reject(state.clone(), &|s| s.dry_multiplier = 0.8, "dry_multiplier", IneligibilityReason::Dry);
    reject(state.clone(), &|s| s.regex = Some("Z{1,3}".into()), "regex", IneligibilityReason::Regex);
    reject(state.clone(), &|s| s.ebnf = Some("root ::= \"Z\"".into()), "ebnf", IneligibilityReason::Ebnf);
    reject(state.clone(), &|s| s.json_schema = Some("{}".into()), "json_schema", IneligibilityReason::JsonSchema);
    reject(state.clone(), &|s| s.structural_tag = Some("{}".into()), "structural_tag", IneligibilityReason::StructuralTag);
    reject(state.clone(), &|s| s.response_format = ResponseFormat::JsonObject, "response_format", IneligibilityReason::ResponseFormat);
    reject(state.clone(), &|s| s.response_format = ResponseFormat::JsonSchema, "response_format", IneligibilityReason::ResponseFormat);
    reject(state.clone(), &|s| s.tool_choice = ToolChoice::Required, "tool_choice", IneligibilityReason::ToolChoice);
    reject(state.clone(), &|s| s.tool_choice = ToolChoice::Specific, "tool_choice", IneligibilityReason::ToolChoice);
    reject(state.clone(), &|s| s.temperature = -1.0, "temperature", IneligibilityReason::InvalidTemperature);
    reject(state.clone(), &|s| s.temperature = f64::NAN, "temperature", IneligibilityReason::InvalidTemperature);
    reject(state.clone(), &|s| s.top_k = Some(0), "top_k", IneligibilityReason::TopKOutOfRange);
    reject(state.clone(), &|s| s.top_k = Some(65), "top_k", IneligibilityReason::TopKOutOfRange);
    reject(state.clone(), &|s| s.top_k = Some(-2), "top_k", IneligibilityReason::TopKOutOfRange);
    reject(state.clone(), &|s| s.top_k = Some(248321), "top_k", IneligibilityReason::TopKOutOfRange);
    reject(state.clone(), &|s| s.top_k = Some(65), "top_k", IneligibilityReason::TopKOutOfRange);
    reject(state.clone(), &|s| s.min_p = Some(0.5), "min_p", IneligibilityReason::MinPUnsupported);
    reject(state.clone(), &|s| s.min_p = Some(-0.1), "min_p", IneligibilityReason::MinPUnsupported);
    reject(state.clone(), &|s| s.top_p = Some(0.0), "top_p", IneligibilityReason::TopPOutOfRange);
    reject(state.clone(), &|s| s.top_p = Some(1.1), "top_p", IneligibilityReason::TopPOutOfRange);
    reject(state.clone(), &|s| s.top_p = Some(f64::NAN), "top_p", IneligibilityReason::TopPOutOfRange);

    let mut ok = state.clone();
    ok.min_new_tokens = 0;
    ok.min_tokens = -1;
    ok.presence_penalty = 0.0;
    ok.frequency_penalty = 0.0;
    ok.repetition_penalty = 1.0;
    ok.dry_multiplier = 0.0;
    ok.regex = None;
    ok.tool_choice = ToolChoice::None;
    for k in [None, Some(1), Some(64), Some(-1), Some(QWEN38_VOCAB_SIZE as i64)] {
        ok.top_k = k;
        assert!(check_solospec_request(&ok).is_ok(), "top_k {k:?}");
    }
    ok.top_k = None;
    for p in [None, Some(0.0)] {
        ok.min_p = p;
        assert!(check_solospec_request(&ok).is_ok());
    }
    ok.min_p = None;
    for p in [None, Some(1.0), Some(0.95), Some(0.4)] {
        ok.top_p = p;
        assert!(check_solospec_request(&ok).is_ok());
    }
    let mut greedy = state.clone();
    greedy.temperature = 0.0;
    greedy.top_k = Some(65);
    greedy.min_p = Some(0.5);
    greedy.top_p = Some(0.0);
    assert!(check_solospec_request(&greedy).is_ok());
    let mut generic_vocab = state.clone();
    generic_vocab.vocab_size = Some(100_000);
    generic_vocab.top_k = Some(100_000);
    assert!(check_solospec_request(&generic_vocab).is_ok());
    generic_vocab.top_k = Some(100_001);
    assert_eq!(
        check_solospec_request(&generic_vocab).unwrap_err().reason,
        IneligibilityReason::TopKOutOfRange
    );
    generic_vocab.vocab_size = None;
    generic_vocab.top_k = Some(248320);
    assert_eq!(
        check_solospec_request(&generic_vocab).unwrap_err().reason,
        IneligibilityReason::TopKOutOfRange
    );
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Native Rust port of the SoloSpec LiteTree scorer/head algorithms and verifier carry
// helpers. Original SoloSpec code is MIT licensed; see SoloSpec/LICENSE. This file is
// an independent native implementation and does not copy SGLang or FlashInfer patches.
//
// BF16/f32 arithmetic boundary notes for the CPU scorer:
// - Embedding RMSNorm runs in f32 with epsilon 1e-5; the reference then runs the
//   unary/child/parent projections under bf16 autocast, so projection inputs, weights
//   and outputs are rounded to bf16 (the parent table is then LayerNormed in f32).
// - Hidden-state RMSNorm uses epsilon 1e-5 and stores its normalized vector as bf16.
//   Wh is cast to bf16, the linear output is rounded to bf16, then f32 LayerNorm and
//   the M/Wm projections run in f32 (approximating the kernel's tf32x3 path).
// - All remaining candidate scoring (features, MLP SiLU, bilinear similarity, log-sum-exp)
//   runs deterministically in f32, matching the fused head kernel's arithmetic up to
//   tf32 matmul precision.

use crate::backend::{Backend, Buf, LiteTreeScoreParams};
use half::bf16;
use serde_json::Value;
use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap};
use std::fmt;
use std::path::Path;

pub const RMS_NORM_EPS: f32 = 1e-5;
pub const LAYER_NORM_EPS: f32 = 1e-5;
pub const NONE_FLOOR: f32 = 1e-6;
pub const QWEN38_VOCAB_SIZE: usize = 248320;
pub const QWEN38_D_EMBED: usize = 5120;
pub const QWEN38_MASK_TOKEN: u32 = 248063;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SoloSpecError {
    Io(String),
    Json(String),
    InvalidConfig(String),
    InvalidAdapter(String),
    InvalidHead(String),
    InvalidSafetensors(String),
    UnmappedModule(String),
    ShapeMismatch {
        name: String,
        expected: Vec<usize>,
        got: Vec<usize>,
    },
    UnsupportedDtype {
        name: String,
        dtype: String,
    },
    TensorMissing(String),
    HashMismatch {
        what: String,
        expected: String,
        actual: String,
    },
    InvalidHash(String),
    InvalidEmbedding(String),
    InvalidInput(String),
}

impl fmt::Display for SoloSpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SoloSpecError::Io(msg) => write!(f, "soloSpec IO error: {msg}"),
            SoloSpecError::Json(msg) => write!(f, "soloSpec JSON error: {msg}"),
            SoloSpecError::InvalidConfig(msg) => write!(f, "invalid SoloSpec config: {msg}"),
            SoloSpecError::InvalidAdapter(msg) => write!(f, "invalid SoloSpec adapter: {msg}"),
            SoloSpecError::InvalidHead(msg) => write!(f, "invalid LiteTree head: {msg}"),
            SoloSpecError::InvalidSafetensors(msg) => write!(f, "invalid safetensors: {msg}"),
            SoloSpecError::UnmappedModule(module) => {
                write!(f, "unmapped PEFT module target: {module}")
            }
            SoloSpecError::ShapeMismatch { name, expected, got } => {
                write!(f, "shape mismatch for {name}: expected {expected:?}, got {got:?}")
            }
            SoloSpecError::UnsupportedDtype { name, dtype } => {
                write!(f, "unsupported dtype {dtype} for tensor {name}")
            }
            SoloSpecError::TensorMissing(name) => write!(f, "missing tensor {name}"),
            SoloSpecError::HashMismatch { what, expected, actual } => {
                write!(f, "SHA-256 mismatch for {what}: expected {expected}, got {actual}")
            }
            SoloSpecError::InvalidHash(msg) => write!(f, "invalid SHA-256: {msg}"),
            SoloSpecError::InvalidEmbedding(msg) => {
                write!(f, "invalid LiteTree embedding: {msg}")
            }
            SoloSpecError::InvalidInput(msg) => write!(f, "invalid SoloSpec input: {msg}"),
        }
    }
}

impl std::error::Error for SoloSpecError {}

pub type SoloSpecResult<T> = Result<T, SoloSpecError>;

fn io_err(what: &str, err: std::io::Error) -> SoloSpecError {
    SoloSpecError::Io(format!("{what}: {err}"))
}

// ---------------------------------------------------------------------------
// SHA-256 (used for pinned adapter/head/embedding verification)
// ---------------------------------------------------------------------------

pub fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h = [
        0x6a09e667u32,
        0xbb67ae85,
        0x3c6ef372,
        0xa54ff53a,
        0x510e527f,
        0x9b05688c,
        0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            let mut b = [0u8; 4];
            b.copy_from_slice(&chunk[i * 4..i * 4 + 4]);
            w[i] = u32::from_be_bytes(b);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let mut a = h[0];
        let mut b = h[1];
        let mut c = h[2];
        let mut d = h[3];
        let mut e = h[4];
        let mut f = h[5];
        let mut g = h[6];
        let mut hh = h[7];
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

pub fn sha256_hex(data: &[u8]) -> String {
    let digest = sha256(data);
    let mut s = String::with_capacity(64);
    for byte in digest {
        use fmt::Write as _;
        let _ = write!(&mut s, "{byte:02x}");
    }
    s
}

fn validate_sha256_hex(what: &str, expected: &str) -> SoloSpecResult<()> {
    if expected.len() != 64 || !expected.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(SoloSpecError::InvalidHash(format!(
            "{what} must be exactly 64 hexadecimal characters"
        )));
    }
    Ok(())
}

fn verify_optional_sha256(
    what: &str,
    data: &[u8],
    expected: Option<&str>,
) -> SoloSpecResult<()> {
    if let Some(expected) = expected {
        validate_sha256_hex(what, expected)?;
        let actual = sha256_hex(data);
        if !actual.eq_ignore_ascii_case(expected) {
            return Err(SoloSpecError::HashMismatch {
                what: what.to_string(),
                expected: expected.to_ascii_lowercase(),
                actual,
            });
        }
    }
    Ok(())
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PinnedHashes {
    pub adapter_config: Option<String>,
    pub adapter_model: Option<String>,
    pub litetree_config: Option<String>,
    pub litetree_head: Option<String>,
}

impl PinnedHashes {
    pub fn from_json_str(text: &str) -> SoloSpecResult<Self> {
        let value: Value = serde_json::from_str(text)
            .map_err(|e| SoloSpecError::Json(format!("pinned hashes: {e}")))?;
        let obj = value
            .as_object()
            .ok_or_else(|| SoloSpecError::Json("pinned hashes must be a JSON object".into()))?;
        let mut pins = PinnedHashes::default();
        for (k, v) in obj {
            let slot = match k.as_str() {
                "adapter_config.json" | "adapter_config" => &mut pins.adapter_config,
                "adapter_model.safetensors" | "adapter_model" => &mut pins.adapter_model,
                "litetree/config.json" | "litetree_config" => &mut pins.litetree_config,
                "litetree/head.safetensors" | "litetree_head" => &mut pins.litetree_head,
                other => {
                    return Err(SoloSpecError::Json(format!(
                        "unknown pinned hash field {other}"
                    )));
                }
            };
            match v {
                Value::Null => *slot = None,
                Value::String(s) => {
                    validate_sha256_hex(k, s)?;
                    *slot = Some(s.clone());
                }
                _ => {
                    return Err(SoloSpecError::Json(format!(
                        "pinned hash for {k} must be a string or null"
                    )));
                }
            }
        }
        Ok(pins)
    }

    pub fn verify_all_hex(&self) -> SoloSpecResult<()> {
        for (name, value) in [
            ("adapter_config.json", &self.adapter_config),
            ("adapter_model.safetensors", &self.adapter_model),
            ("litetree/config.json", &self.litetree_config),
            ("litetree/head.safetensors", &self.litetree_head),
        ] {
            if let Some(v) = value {
                validate_sha256_hex(name, v)?;
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Safetensors loader
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SafeDtype {
    Bool,
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F16,
    BF16,
    F32,
    F64,
}

impl SafeDtype {
    pub fn parse(name: &str) -> SoloSpecResult<Self> {
        Ok(match name {
            "BOOL" => SafeDtype::Bool,
            "U8" => SafeDtype::U8,
            "I8" => SafeDtype::I8,
            "U16" => SafeDtype::U16,
            "I16" => SafeDtype::I16,
            "U32" => SafeDtype::U32,
            "I32" => SafeDtype::I32,
            "U64" => SafeDtype::U64,
            "I64" => SafeDtype::I64,
            "F16" => SafeDtype::F16,
            "BF16" => SafeDtype::BF16,
            "F32" => SafeDtype::F32,
            "F64" => SafeDtype::F64,
            other => {
                return Err(SoloSpecError::InvalidSafetensors(format!(
                    "unsupported tensor dtype {other}"
                )));
            }
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            SafeDtype::Bool => "BOOL",
            SafeDtype::U8 => "U8",
            SafeDtype::I8 => "I8",
            SafeDtype::U16 => "U16",
            SafeDtype::I16 => "I16",
            SafeDtype::U32 => "U32",
            SafeDtype::I32 => "I32",
            SafeDtype::U64 => "U64",
            SafeDtype::I64 => "I64",
            SafeDtype::F16 => "F16",
            SafeDtype::BF16 => "BF16",
            SafeDtype::F32 => "F32",
            SafeDtype::F64 => "F64",
        }
    }

    pub fn element_size(self) -> usize {
        match self {
            SafeDtype::Bool | SafeDtype::U8 | SafeDtype::I8 => 1,
            SafeDtype::U16 | SafeDtype::I16 | SafeDtype::F16 | SafeDtype::BF16 => 2,
            SafeDtype::U32 | SafeDtype::I32 | SafeDtype::F32 => 4,
            SafeDtype::U64 | SafeDtype::I64 | SafeDtype::F64 => 8,
        }
    }

    pub fn is_float(self) -> bool {
        matches!(
            self,
            SafeDtype::F16 | SafeDtype::BF16 | SafeDtype::F32 | SafeDtype::F64
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SafetensorTensor {
    dtype: SafeDtype,
    shape: Vec<usize>,
    data: Vec<u8>,
}

impl SafetensorTensor {
    pub fn dtype(&self) -> SafeDtype {
        self.dtype
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn data(&self) -> &[u8] {
        &self.data
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().try_fold(1usize, |a, &b| a.checked_mul(b)).unwrap_or(0)
    }

    pub fn to_f32_vec(&self) -> SoloSpecResult<Vec<f32>> {
        let n = self.numel();
        let need = n
            .checked_mul(self.dtype.element_size())
            .ok_or_else(|| SoloSpecError::InvalidSafetensors("tensor size overflow".into()))?;
        if self.data.len() != need {
            return Err(SoloSpecError::InvalidSafetensors(format!(
                "tensor data length {} does not match {} x {} bytes",
                self.data.len(),
                n,
                self.dtype.element_size()
            )));
        }
        let mut out = Vec::with_capacity(n);
        match self.dtype {
            SafeDtype::BF16 => {
                for c in self.data.chunks_exact(2) {
                    out.push(bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32());
                }
            }
            SafeDtype::F16 => {
                for c in self.data.chunks_exact(2) {
                    out.push(half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32());
                }
            }
            SafeDtype::F32 => {
                for c in self.data.chunks_exact(4) {
                    out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
            }
            SafeDtype::F64 => {
                for c in self.data.chunks_exact(8) {
                    let bits = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                    out.push(f64::from_bits(bits) as f32);
                }
            }
            SafeDtype::Bool => out.extend(self.data.iter().map(|&b| if b != 0 { 1.0 } else { 0.0 })),
            SafeDtype::U8 => out.extend(self.data.iter().map(|&b| b as f32)),
            SafeDtype::I8 => out.extend(self.data.iter().map(|&b| (b as i8) as f32)),
            SafeDtype::U16 => {
                for c in self.data.chunks_exact(2) {
                    out.push(u16::from_le_bytes([c[0], c[1]]) as f32);
                }
            }
            SafeDtype::I16 => {
                for c in self.data.chunks_exact(2) {
                    out.push(i16::from_le_bytes([c[0], c[1]]) as f32);
                }
            }
            SafeDtype::U32 => {
                for c in self.data.chunks_exact(4) {
                    out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32);
                }
            }
            SafeDtype::I32 => {
                for c in self.data.chunks_exact(4) {
                    out.push(i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32);
                }
            }
            SafeDtype::U64 => {
                for c in self.data.chunks_exact(8) {
                    let v = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                    out.push(v as f32);
                }
            }
            SafeDtype::I64 => {
                for c in self.data.chunks_exact(8) {
                    let v = i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                    out.push(v as f32);
                }
            }
        }
        Ok(out)
    }
}

#[derive(Clone, Debug)]
pub struct SafetensorsFile {
    metadata: BTreeMap<String, String>,
    tensors: BTreeMap<String, SafetensorTensor>,
    file_sha256: [u8; 32],
}

impl SafetensorsFile {
    pub fn parse(bytes: &[u8], expected_sha256: Option<&str>) -> SoloSpecResult<Self> {
        verify_optional_sha256("safetensors file", bytes, expected_sha256)?;
        if bytes.len() < 8 {
            return Err(SoloSpecError::InvalidSafetensors(
                "file is shorter than the 8-byte header length".into(),
            ));
        }
        let header_len_u64 = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        let header_len = usize::try_from(header_len_u64)
            .map_err(|_| SoloSpecError::InvalidSafetensors("header length overflow".into()))?;
        let data_start = 8usize
            .checked_add(header_len)
            .ok_or_else(|| SoloSpecError::InvalidSafetensors("header length overflow".into()))?;
        if data_start > bytes.len() {
            return Err(SoloSpecError::InvalidSafetensors(format!(
                "truncated header: need {data_start} bytes, file has {}",
                bytes.len()
            )));
        }
        let header_slice = &bytes[8..data_start];
        let header: Value = serde_json::from_slice(header_slice)
            .map_err(|e| SoloSpecError::InvalidSafetensors(format!("malformed header JSON: {e}")))?;
        let obj = header
            .as_object()
            .ok_or_else(|| SoloSpecError::InvalidSafetensors("header must be a JSON object".into()))?;
        let mut metadata = BTreeMap::new();
        if let Some(meta) = obj.get("__metadata__") {
            let meta = meta.as_object().ok_or_else(|| {
                SoloSpecError::InvalidSafetensors("__metadata__ must be an object".into())
            })?;
            for (k, v) in meta {
                let s = v.as_str().ok_or_else(|| {
                    SoloSpecError::InvalidSafetensors(format!(
                        "__metadata__ value for {k} must be a string"
                    ))
                })?;
                metadata.insert(k.clone(), s.to_string());
            }
        }
        let data_len = bytes.len() - data_start;
        let mut tensors = BTreeMap::new();
        let mut intervals: Vec<(usize, usize, String)> = Vec::new();
        for (name, raw) in obj {
            if name == "__metadata__" {
                continue;
            }
            if name.is_empty() {
                return Err(SoloSpecError::InvalidSafetensors(
                    "tensor name must not be empty".into(),
                ));
            }
            let rec = raw.as_object().ok_or_else(|| {
                SoloSpecError::InvalidSafetensors(format!("tensor {name} must be an object"))
            })?;
            let dtype_str = rec
                .get("dtype")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    SoloSpecError::InvalidSafetensors(format!("tensor {name} missing string dtype"))
                })?;
            let dtype = SafeDtype::parse(dtype_str).map_err(|_| {
                SoloSpecError::InvalidSafetensors(format!(
                    "tensor {name} has unsupported dtype {dtype_str}"
                ))
            })?;
            let shape_vals = rec
                .get("shape")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    SoloSpecError::InvalidSafetensors(format!("tensor {name} missing shape array"))
                })?;
            let mut shape = Vec::with_capacity(shape_vals.len());
            for dim in shape_vals {
                let d = dim.as_u64().ok_or_else(|| {
                    SoloSpecError::InvalidSafetensors(format!(
                        "tensor {name} shape entries must be nonnegative integers"
                    ))
                })?;
                shape.push(usize::try_from(d).map_err(|_| {
                    SoloSpecError::InvalidSafetensors(format!("tensor {name} shape overflow"))
                })?);
            }
            let offsets = rec
                .get("data_offsets")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    SoloSpecError::InvalidSafetensors(format!(
                        "tensor {name} missing data_offsets"
                    ))
                })?;
            if offsets.len() != 2 {
                return Err(SoloSpecError::InvalidSafetensors(format!(
                    "tensor {name} data_offsets must have two entries"
                )));
            }
            let begin = offsets[0]
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| {
                    SoloSpecError::InvalidSafetensors(format!(
                        "tensor {name} has invalid data_offsets begin"
                    ))
                })?;
            let end = offsets[1]
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| {
                    SoloSpecError::InvalidSafetensors(format!(
                        "tensor {name} has invalid data_offsets end"
                    ))
                })?;
            if end < begin || end > data_len {
                return Err(SoloSpecError::InvalidSafetensors(format!(
                    "tensor {name} data_offsets [{begin}, {end}] out of bounds for data length {data_len}"
                )));
            }
            let numel = shape
                .iter()
                .try_fold(1usize, |a, &b| a.checked_mul(b))
                .ok_or_else(|| {
                    SoloSpecError::InvalidSafetensors(format!("tensor {name} element count overflow"))
                })?;
            let need = numel.checked_mul(dtype.element_size()).ok_or_else(|| {
                SoloSpecError::InvalidSafetensors(format!("tensor {name} byte size overflow"))
            })?;
            if end - begin != need {
                return Err(SoloSpecError::InvalidSafetensors(format!(
                    "tensor {name} data length {} does not match dtype/shape (expected {need})",
                    end - begin
                )));
            }
            let abs_begin = data_start.checked_add(begin).ok_or_else(|| {
                SoloSpecError::InvalidSafetensors(format!("tensor {name} offset overflow"))
            })?;
            let abs_end = data_start.checked_add(end).ok_or_else(|| {
                SoloSpecError::InvalidSafetensors(format!("tensor {name} offset overflow"))
            })?;
            if abs_end > bytes.len() {
                return Err(SoloSpecError::InvalidSafetensors(format!(
                    "tensor {name} data is out of bounds"
                )));
            }
            intervals.push((begin, end, name.clone()));
            tensors.insert(
                name.clone(),
                SafetensorTensor {
                    dtype,
                    shape,
                    data: bytes[abs_begin..abs_end].to_vec(),
                },
            );
        }
        intervals.sort_by_key(|(begin, end, _)| (*begin, *end));
        for pair in intervals.windows(2) {
            if pair[0].1 > pair[1].0 {
                return Err(SoloSpecError::InvalidSafetensors(format!(
                    "tensor byte ranges overlap: {} and {}",
                    pair[0].2, pair[1].2
                )));
            }
        }
        Ok(SafetensorsFile {
            metadata,
            tensors,
            file_sha256: sha256(bytes),
        })
    }

    pub fn load(path: &Path, expected_sha256: Option<&str>) -> SoloSpecResult<Self> {
        let bytes = std::fs::read(path).map_err(|e| io_err(&format!("reading {}", path.display()), e))?;
        Self::parse(&bytes, expected_sha256)
    }

    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    pub fn tensors(&self) -> &BTreeMap<String, SafetensorTensor> {
        &self.tensors
    }

    pub fn tensor(&self, name: &str) -> Option<&SafetensorTensor> {
        self.tensors.get(name)
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &String> {
        self.tensors.keys()
    }

    pub fn file_sha256(&self) -> [u8; 32] {
        self.file_sha256
    }
}

// ---------------------------------------------------------------------------
// PEFT adapter config + PEFT -> GGUF tensor mapping
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct PeftLoraConfig {
    pub rank: usize,
    pub alpha: f64,
    pub peft_type: String,
    pub target_modules: Vec<String>,
    pub base_model: Option<String>,
    pub revision: Option<String>,
}

impl PeftLoraConfig {
    pub fn from_json_str(text: &str) -> SoloSpecResult<Self> {
        let value: Value = serde_json::from_str(text)
            .map_err(|e| SoloSpecError::InvalidAdapter(format!("adapter_config.json: {e}")))?;
        Self::from_value(&value)
    }

    pub fn from_value(value: &Value) -> SoloSpecResult<Self> {
        let obj = value
            .as_object()
            .ok_or_else(|| SoloSpecError::InvalidAdapter("adapter_config must be an object".into()))?;
        let peft_type = match obj.get("peft_type") {
            None | Some(Value::Null) => "LORA".to_string(),
            Some(Value::String(s)) if s == "LORA" => s.clone(),
            Some(other) => {
                return Err(SoloSpecError::InvalidAdapter(format!(
                    "peft_type must be LORA, got {other}"
                )));
            }
        };

        let mut rank: Option<usize> = None;
        for key in ["r", "rank"] {
            if let Some(v) = obj.get(key) {
                let r = v
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .filter(|&n| n > 0)
                    .ok_or_else(|| {
                        SoloSpecError::InvalidAdapter(format!(
                            "adapter rank {key} must be a positive integer"
                        ))
                    })?;
                if let Some(prev) = rank {
                    if prev != r {
                        return Err(SoloSpecError::InvalidAdapter(
                            "adapter r and rank disagree".into(),
                        ));
                    }
                }
                rank = Some(r);
            }
        }
        let rank = rank
            .ok_or_else(|| SoloSpecError::InvalidAdapter("adapter rank (r) is missing".into()))?;

        let alpha = ["lora_alpha", "alpha"]
            .iter()
            .find_map(|k| obj.get(*k))
            .ok_or_else(|| SoloSpecError::InvalidAdapter("lora_alpha is missing".into()))?;
        let alpha = alpha
            .as_f64()
            .filter(|a| a.is_finite() && *a > 0.0)
            .ok_or_else(|| {
                SoloSpecError::InvalidAdapter("lora_alpha must be a finite positive number".into())
            })?;

        for pattern_key in ["rank_pattern", "alpha_pattern"] {
            if let Some(v) = obj.get(pattern_key) {
                if !is_empty_json(v) {
                    return Err(SoloSpecError::InvalidAdapter(format!(
                        "{pattern_key} overrides are not supported"
                    )));
                }
            }
        }

        let target_value = obj
            .get("target_modules")
            .ok_or_else(|| SoloSpecError::InvalidAdapter("target_modules is missing".into()))?;
        let target_modules = match target_value {
            Value::String(s) => {
                if s.trim().is_empty() {
                    return Err(SoloSpecError::InvalidAdapter(
                        "target_modules must not be empty".into(),
                    ));
                }
                vec![s.clone()]
            }
            Value::Array(items) => {
                if items.is_empty() {
                    return Err(SoloSpecError::InvalidAdapter(
                        "target_modules must not be empty".into(),
                    ));
                }
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    let s = item.as_str().ok_or_else(|| {
                        SoloSpecError::InvalidAdapter(
                            "target_modules entries must be strings".into(),
                        )
                    })?;
                    if s.trim().is_empty() {
                        return Err(SoloSpecError::InvalidAdapter(
                            "target_modules entries must not be empty".into(),
                        ));
                    }
                    out.push(s.to_string());
                }
                out
            }
            _ => {
                return Err(SoloSpecError::InvalidAdapter(
                    "target_modules must be a string or array of strings".into(),
                ));
            }
        };
        for module in &target_modules {
            map_peft_target_module(module)?;
        }

        let base_model = optional_json_string(obj, &["base_model_name_or_path", "base_model", "model_name_or_path"], "base model")?;
        let revision = optional_json_string(obj, &["revision", "base_model_revision", "model_revision"], "revision")?;

        Ok(PeftLoraConfig {
            rank,
            alpha,
            peft_type,
            target_modules,
            base_model,
            revision,
        })
    }

    pub fn alpha_over_rank(&self) -> f64 {
        self.alpha / self.rank as f64
    }
}

fn is_empty_json(v: &Value) -> bool {
    match v {
        Value::Null => true,
        Value::String(s) => s.is_empty(),
        Value::Array(a) => a.is_empty(),
        Value::Object(o) => o.is_empty(),
        _ => false,
    }
}

fn optional_json_string(
    obj: &serde_json::Map<String, Value>,
    keys: &[&str],
    what: &str,
) -> SoloSpecResult<Option<String>> {
    for key in keys {
        if let Some(v) = obj.get(*key) {
            return match v {
                Value::Null => Ok(None),
                Value::String(s) if s.trim().is_empty() => Ok(None),
                Value::String(s) => Ok(Some(s.clone())),
                _ => Err(SoloSpecError::InvalidAdapter(format!(
                    "{what} ({key}) must be a string or null"
                ))),
            };
        }
    }
    Ok(None)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MappedPeftModule {
    pub layer: usize,
    pub peft_module: String,
    pub module_leaf: String,
    pub gguf_module: &'static str,
    pub gguf_tensor: String,
}

pub fn map_peft_module_leaf(leaf: &str) -> SoloSpecResult<&'static str> {
    match leaf {
        "q_proj" => Ok("attn_q"),
        "k_proj" => Ok("attn_k"),
        "v_proj" => Ok("attn_v"),
        "o_proj" => Ok("attn_output"),
        "in_proj_qkv" => Ok("attn_qkv"),
        "in_proj_z" => Ok("attn_gate"),
        "in_proj_b" => Ok("ssm_beta"),
        "in_proj_a" => Ok("ssm_alpha"),
        "out_proj" => Ok("ssm_out"),
        "gate_proj" => Ok("ffn_gate"),
        "up_proj" => Ok("ffn_up"),
        "down_proj" => Ok("ffn_down"),
        other => Err(SoloSpecError::UnmappedModule(other.to_string())),
    }
}

pub fn map_peft_target_module(target: &str) -> SoloSpecResult<&'static str> {
    let t = target.trim();
    if t.is_empty() {
        return Err(SoloSpecError::UnmappedModule(target.to_string()));
    }
    let leaf = t.rsplit('.').next().unwrap_or(t);
    map_peft_module_leaf(leaf).map_err(|_| SoloSpecError::UnmappedModule(target.to_string()))
}

pub fn map_peft_module_name(module: &str) -> SoloSpecResult<MappedPeftModule> {
    let module = module.trim();
    if module.is_empty() {
        return Err(SoloSpecError::UnmappedModule(module.to_string()));
    }
    let parts: Vec<&str> = module.split('.').filter(|p| !p.is_empty()).collect();
    let mut layer: Option<usize> = None;
    for pair in parts.windows(2) {
        if matches!(pair[0], "layers" | "layer" | "blk" | "h") {
            if let Ok(idx) = pair[1].parse::<usize>() {
                if let Some(prev) = layer {
                    if prev != idx {
                        return Err(SoloSpecError::UnmappedModule(format!(
                            "{module}: conflicting layer indices"
                        )));
                    }
                }
                layer = Some(idx);
            }
        }
    }
    let layer = layer.ok_or_else(|| {
        SoloSpecError::UnmappedModule(format!("{module}: no layer index found"))
    })?;
    let leaf = *parts
        .last()
        .ok_or_else(|| SoloSpecError::UnmappedModule(module.to_string()))?;
    let gguf_module = map_peft_module_leaf(leaf)
        .map_err(|_| SoloSpecError::UnmappedModule(module.to_string()))?;
    Ok(MappedPeftModule {
        layer,
        peft_module: module.to_string(),
        module_leaf: leaf.to_string(),
        gguf_module,
        gguf_tensor: format!("blk.{layer}.{gguf_module}.weight"),
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoraRole {
    A,
    B,
}

impl LoraRole {
    fn name(self) -> &'static str {
        match self {
            LoraRole::A => "lora_A",
            LoraRole::B => "lora_B",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PeftAdapterTensor {
    pub source_key: String,
    pub gguf_tensor: String,
    pub layer: usize,
    pub peft_module: String,
    pub gguf_module: String,
    pub role: LoraRole,
    pub dtype: SafeDtype,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct PeftAdapter {
    config: PeftLoraConfig,
    tensors: Vec<PeftAdapterTensor>,
    metadata: BTreeMap<String, String>,
    modules: Vec<MappedPeftModule>,
}

impl PeftAdapter {
    pub fn config(&self) -> &PeftLoraConfig {
        &self.config
    }

    pub fn tensors(&self) -> &[PeftAdapterTensor] {
        &self.tensors
    }

    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    pub fn modules(&self) -> &[MappedPeftModule] {
        &self.modules
    }

    pub fn tensor(&self, gguf_tensor: &str, role: LoraRole) -> Option<&PeftAdapterTensor> {
        self.tensors
            .iter()
            .find(|t| t.gguf_tensor == gguf_tensor && t.role == role)
    }

    pub fn module_count(&self) -> usize {
        self.modules.len()
    }
}

impl PeftAdapterTensor {
    /// Decode this float factor tensor to row-major f32 under the safetensors dtype contract. Non-float
    /// dtypes and byte lengths that do not match `shape` fail closed.
    pub fn to_f32_vec(&self) -> SoloSpecResult<Vec<f32>> {
        let n = self.shape.iter().try_fold(1usize, |a, &b| a.checked_mul(b)).ok_or_else(|| {
            SoloSpecError::InvalidAdapter(format!("{}: shape overflow", self.source_key))
        })?;
        let need = n.checked_mul(self.dtype.element_size()).ok_or_else(|| {
            SoloSpecError::InvalidAdapter(format!("{}: byte size overflow", self.source_key))
        })?;
        if self.data.len() != need {
            return Err(SoloSpecError::InvalidAdapter(format!(
                "{}: {} data bytes do not match shape {:?} x {} ({need} bytes)",
                self.source_key, self.data.len(), self.shape, self.dtype.name()
            )));
        }
        let mut out = Vec::with_capacity(n);
        match self.dtype {
            SafeDtype::F16 => {
                for c in self.data.chunks_exact(2) {
                    out.push(half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32());
                }
            }
            SafeDtype::BF16 => {
                for c in self.data.chunks_exact(2) {
                    out.push(bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32());
                }
            }
            SafeDtype::F32 => {
                for c in self.data.chunks_exact(4) {
                    out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
            }
            SafeDtype::F64 => {
                for c in self.data.chunks_exact(8) {
                    let bits = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
                    out.push(f64::from_bits(bits) as f32);
                }
            }
            other => {
                return Err(SoloSpecError::UnsupportedDtype {
                    name: self.source_key.clone(),
                    dtype: other.name().to_string(),
                });
            }
        }
        if out.iter().any(|v| !v.is_finite()) {
            return Err(SoloSpecError::InvalidAdapter(format!(
                "{}: non-finite value in adapter factor",
                self.source_key
            )));
        }
        Ok(out)
    }
}

/// One bound dense SoloSpec LoRA factor pair: `gguf_module` (e.g. `attn_q`, `ssm_beta`, `ffn_down`)
/// at `layer`, with row-major A `rank x in_dim` and B `out_dim x rank` and `scale = alpha / rank`.
#[derive(Clone, Debug, PartialEq)]
pub struct DraftLoraFactor {
    pub layer: usize,
    pub gguf_module: String,
    pub gguf_tensor: String,
    pub rank: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    pub scale: f32,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

/// Non-baked draft-lane adapter: decodes the PEFT factor tensors and maps them to GGUF projection names.
/// The verifier/base model never reads this structure; only the draft forward applies its deltas.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DraftLora {
    pub factors: Vec<DraftLoraFactor>,
}

impl DraftLora {
    pub fn from_peft(adapter: &PeftAdapter) -> SoloSpecResult<Self> {
        let cfg = adapter.config();
        let rank = cfg.rank;
        let scale = (cfg.alpha / rank as f64) as f32;
        if !scale.is_finite() || scale <= 0.0 {
            return Err(SoloSpecError::InvalidAdapter(format!(
                "adapter alpha/rank scale {} is not finite positive",
                scale
            )));
        }
        let mut factors: Vec<DraftLoraFactor> = Vec::new();
        let mut pending: BTreeMap<(usize, String), (Option<&PeftAdapterTensor>, Option<&PeftAdapterTensor>)> = BTreeMap::new();
        for t in adapter.tensors() {
            if t.shape.len() != 2 || t.shape[0] == 0 || t.shape[1] == 0 {
                return Err(SoloSpecError::InvalidAdapter(format!(
                    "{}: LoRA factor must be 2-D with positive dimensions, got {:?}",
                    t.source_key, t.shape
                )));
            }
            let slot = pending.entry((t.layer, t.gguf_module.clone())).or_insert((None, None));
            let dst = match t.role {
                LoraRole::A => &mut slot.0,
                LoraRole::B => &mut slot.1,
            };
            if dst.is_some() {
                return Err(SoloSpecError::InvalidAdapter(format!(
                    "duplicate {} for layer {} {}",
                    t.role.name(),
                    t.layer,
                    t.gguf_module
                )));
            }
            *dst = Some(t);
        }
        for ((layer, gguf_module), (a, b)) in pending {
            let (Some(a), Some(b)) = (a, b) else {
                return Err(SoloSpecError::InvalidAdapter(format!(
                    "layer {layer} {gguf_module} is missing {}",
                    if a.is_none() { "lora_A" } else { "lora_B" }
                )));
            };
            if a.dtype != b.dtype {
                return Err(SoloSpecError::InvalidAdapter(format!(
                    "layer {layer} {gguf_module} has mismatched LoRA dtypes"
                )));
            }
            if a.shape[0] != rank || b.shape[1] != rank {
                return Err(SoloSpecError::ShapeMismatch {
                    name: format!("layer {layer} {gguf_module} LoRA rank"),
                    expected: vec![rank],
                    got: vec![a.shape[0].min(b.shape[1]), a.shape[0].max(b.shape[1])],
                });
            }
            let (in_dim, out_dim) = (a.shape[1], b.shape[0]);
            let a_flat = a.to_f32_vec()?;
            let b_flat = b.to_f32_vec()?;
            if a_flat.len() != rank * in_dim || b_flat.len() != out_dim * rank {
                return Err(SoloSpecError::ShapeMismatch {
                    name: format!("layer {layer} {gguf_module} LoRA factor"),
                    expected: vec![rank, in_dim, out_dim],
                    got: vec![a_flat.len(), b_flat.len()],
                });
            }
            factors.push(DraftLoraFactor {
                layer,
                gguf_module,
                gguf_tensor: a.gguf_tensor.clone(),
                rank,
                in_dim,
                out_dim,
                scale,
                a: a_flat,
                b: b_flat,
            });
        }
        if factors.is_empty() {
            return Err(SoloSpecError::InvalidAdapter(
                "adapter contains no LoRA factors".into(),
            ));
        }
        Ok(DraftLora { factors })
    }

    pub fn factor(&self, layer: usize, gguf_module: &str) -> Option<&DraftLoraFactor> {
        self.factors
            .iter()
            .find(|f| f.layer == layer && f.gguf_module == gguf_module)
    }

    pub fn len(&self) -> usize {
        self.factors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.factors.is_empty()
    }
}

fn parse_lora_key(key: &str) -> SoloSpecResult<(String, LoraRole)> {
    for (marker, role) in [(".lora_A", LoraRole::A), (".lora_B", LoraRole::B)] {
        if let Some(pos) = key.find(marker) {
            let module = &key[..pos];
            let rest = &key[pos + marker.len()..];
            let valid = rest == ".weight"
                || (rest.starts_with('.')
                    && rest.ends_with(".weight")
                    && rest.len() > ".weight".len()
                    && !rest[1..rest.len() - ".weight".len()].is_empty());
            if valid && !module.is_empty() {
                return Ok((module.to_string(), role));
            }
        }
    }
    Err(SoloSpecError::InvalidAdapter(format!(
        "unsupported adapter tensor key {key}"
    )))
}

pub fn load_peft_adapter_from_safetensors(
    config: PeftLoraConfig,
    file: &SafetensorsFile,
) -> SoloSpecResult<PeftAdapter> {
    if config.target_modules.is_empty() {
        return Err(SoloSpecError::InvalidAdapter(
            "target_modules must not be empty".into(),
        ));
    }
    let mut allowed = BTreeSet::new();
    for target in &config.target_modules {
        allowed.insert(map_peft_target_module(target)?);
    }
    let mut tensors = Vec::new();
    let mut groups: BTreeMap<(usize, String), (Option<usize>, Option<usize>)> = BTreeMap::new();
    let mut seen_sources = BTreeSet::new();
    for (key, tensor) in file.tensors() {
        if !seen_sources.insert(key.clone()) {
            return Err(SoloSpecError::InvalidAdapter(format!(
                "duplicate adapter tensor {key}"
            )));
        }
        let (module_path, role) = parse_lora_key(key)?;
        let mapped = map_peft_module_name(&module_path)?;
        if !allowed.contains(mapped.gguf_module) {
            return Err(SoloSpecError::InvalidAdapter(format!(
                "adapter tensor {key} targets {} which is not listed in target_modules",
                mapped.gguf_module
            )));
        }
        if !tensor.dtype().is_float() {
            return Err(SoloSpecError::UnsupportedDtype {
                name: key.clone(),
                dtype: tensor.dtype().name().to_string(),
            });
        }
        let shape = tensor.shape().to_vec();
        if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
            return Err(SoloSpecError::InvalidAdapter(format!(
                "adapter tensor {key} must be 2-D with positive dimensions, got {shape:?}"
            )));
        }
        match role {
            LoraRole::A => {
                if shape[0] != config.rank {
                    return Err(SoloSpecError::InvalidAdapter(format!(
                        "adapter tensor {key} rank dimension {} does not match config rank {}",
                        shape[0], config.rank
                    )));
                }
            }
            LoraRole::B => {
                if shape[1] != config.rank {
                    return Err(SoloSpecError::InvalidAdapter(format!(
                        "adapter tensor {key} rank dimension {} does not match config rank {}",
                        shape[1], config.rank
                    )));
                }
            }
        }
        let idx = tensors.len();
        let group_key = (mapped.layer, mapped.gguf_module.to_string());
        let slot = groups.entry(group_key).or_insert((None, None));
        let target_slot = match role {
            LoraRole::A => &mut slot.0,
            LoraRole::B => &mut slot.1,
        };
        if target_slot.is_some() {
            return Err(SoloSpecError::InvalidAdapter(format!(
                "duplicate {} tensor for {} layer {}",
                role.name(),
                mapped.gguf_module,
                mapped.layer
            )));
        }
        *target_slot = Some(idx);
        tensors.push(PeftAdapterTensor {
            source_key: key.clone(),
            gguf_tensor: mapped.gguf_tensor.clone(),
            layer: mapped.layer,
            peft_module: mapped.peft_module.clone(),
            gguf_module: mapped.gguf_module.to_string(),
            role,
            dtype: tensor.dtype(),
            shape,
            data: tensor.data().to_vec(),
        });
    }
    if tensors.is_empty() {
        return Err(SoloSpecError::InvalidAdapter(
            "adapter contains no LoRA tensors".into(),
        ));
    }
    let mut modules = Vec::with_capacity(groups.len());
    for ((layer, gguf_module), (a_idx, b_idx)) in &groups {
        let (Some(a_idx), Some(b_idx)) = (*a_idx, *b_idx) else {
            return Err(SoloSpecError::InvalidAdapter(format!(
                "layer {layer} {gguf_module} is missing {}",
                if a_idx.is_none() { "lora_A" } else { "lora_B" }
            )));
        };
        if tensors[a_idx].dtype != tensors[b_idx].dtype {
            return Err(SoloSpecError::InvalidAdapter(format!(
                "layer {layer} {gguf_module} has mismatched LoRA dtypes"
            )));
        }
        let mapped = map_peft_module_name(&tensors[a_idx].peft_module)?;
        modules.push(mapped);
    }
    Ok(PeftAdapter {
        config,
        tensors,
        metadata: file.metadata().clone(),
        modules,
    })
}

pub fn load_peft_adapter_from_bytes(
    config_json: &[u8],
    adapter_model_safetensors: &[u8],
    pins: Option<&PinnedHashes>,
) -> SoloSpecResult<PeftAdapter> {
    let cfg_str = std::str::from_utf8(config_json)
        .map_err(|e| SoloSpecError::InvalidConfig(format!("adapter_config.json is not UTF-8: {e}")))?;
    if let Some(pins) = pins {
        verify_optional_sha256("adapter_config.json", config_json, pins.adapter_config.as_deref())?;
    }
    let config = PeftLoraConfig::from_json_str(cfg_str)?;
    let expected_model = pins.and_then(|p| p.adapter_model.as_deref());
    let file = SafetensorsFile::parse(adapter_model_safetensors, expected_model)?;
    load_peft_adapter_from_safetensors(config, &file)
}

pub fn load_peft_adapter_dir(dir: &Path, pins: Option<&PinnedHashes>) -> SoloSpecResult<PeftAdapter> {
    let cfg_path = dir.join("adapter_config.json");
    let model_path = dir.join("adapter_model.safetensors");
    let cfg_bytes = std::fs::read(&cfg_path)
        .map_err(|e| io_err(&format!("reading {}", cfg_path.display()), e))?;
    let model_bytes = std::fs::read(&model_path)
        .map_err(|e| io_err(&format!("reading {}", model_path.display()), e))?;
    load_peft_adapter_from_bytes(&cfg_bytes, &model_bytes, pins)
}

// ---------------------------------------------------------------------------
// LiteTree head config, artifact validation and embedding checks
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct LiteTreeHeadConfig {
    pub d_embed: usize,
    pub depth: usize,
    pub k: usize,
    pub r: usize,
    pub d_h: usize,
    pub hid: usize,
    pub m_h: usize,
    pub drop: f64,
    pub drop_h: f64,
    pub extra: BTreeMap<String, Value>,
}

impl Default for LiteTreeHeadConfig {
    fn default() -> Self {
        LiteTreeHeadConfig {
            d_embed: 5120,
            depth: 31,
            k: 20,
            r: 512,
            d_h: 5120,
            hid: 512,
            m_h: 32,
            drop: 0.5,
            drop_h: 0.1,
            extra: BTreeMap::new(),
        }
    }
}

impl LiteTreeHeadConfig {
    pub fn from_json_str(text: &str) -> SoloSpecResult<Self> {
        let value: Value = serde_json::from_str(text)
            .map_err(|e| SoloSpecError::InvalidHead(format!("config.json: {e}")))?;
        Self::from_value(&value)
    }

    pub fn from_value(value: &Value) -> SoloSpecResult<Self> {
        let obj = value
            .as_object()
            .ok_or_else(|| SoloSpecError::InvalidHead("head config must be an object".into()))?;
        let mut cfg = LiteTreeHeadConfig::default();
        for (key, v) in obj {
            match key.as_str() {
                "d_embed" => cfg.d_embed = parse_positive_usize(v, key)?,
                "depth" => cfg.depth = parse_positive_usize(v, key)?,
                "K" | "k" => cfg.k = parse_positive_usize(v, key)?,
                "r" => cfg.r = parse_positive_usize(v, key)?,
                "d_h" => cfg.d_h = parse_positive_usize(v, key)?,
                "hid" => cfg.hid = parse_positive_usize(v, key)?,
                "m_h" => cfg.m_h = parse_positive_usize(v, key)?,
                "drop" => cfg.drop = parse_unit_f64(v, key)?,
                "drop_h" => cfg.drop_h = parse_unit_f64(v, key)?,
                _ => {
                    cfg.extra.insert(key.clone(), v.clone());
                }
            }
        }
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> SoloSpecResult<()> {
        for (name, value) in [
            ("d_embed", self.d_embed),
            ("depth", self.depth),
            ("K", self.k),
            ("r", self.r),
            ("d_h", self.d_h),
            ("hid", self.hid),
            ("m_h", self.m_h),
        ] {
            if value == 0 {
                return Err(SoloSpecError::InvalidHead(format!(
                    "{name} must be positive"
                )));
            }
        }
        for (name, value) in [("drop", self.drop), ("drop_h", self.drop_h)] {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(SoloSpecError::InvalidHead(format!(
                    "{name} must be in [0, 1]"
                )));
            }
        }
        self.feature_dim()?;
        Ok(())
    }

    pub fn is_qwen38_default(&self) -> bool {
        self.d_embed == 5120
            && self.depth == 31
            && self.k == 20
            && self.r == 512
            && self.d_h == 5120
            && self.hid == 512
            && self.m_h == 32
            && (self.drop - 0.5).abs() < 1e-12
            && (self.drop_h - 0.1).abs() < 1e-12
    }

    pub fn context_dim(&self) -> SoloSpecResult<usize> {
        let a = self.k.checked_mul(2).ok_or_else(|| {
            SoloSpecError::InvalidHead("K overflow in feature dimension".into())
        })?;
        let b = a.checked_add(1).ok_or_else(|| {
            SoloSpecError::InvalidHead("feature dimension overflow".into())
        })?;
        b.checked_add(self.depth)
            .ok_or_else(|| SoloSpecError::InvalidHead("feature dimension overflow".into()))
    }

    pub fn feature_dim(&self) -> SoloSpecResult<usize> {
        let ctx = self.context_dim()?;
        let slots = self.k.checked_add(1).ok_or_else(|| {
            SoloSpecError::InvalidHead("slot dimension overflow".into())
        })?;
        let slots2 = slots.checked_mul(2).ok_or_else(|| {
            SoloSpecError::InvalidHead("feature dimension overflow".into())
        })?;
        ctx.checked_add(slots2)
            .and_then(|v| v.checked_add(1))
            .and_then(|v| v.checked_add(self.m_h))
            .ok_or_else(|| SoloSpecError::InvalidHead("feature dimension overflow".into()))
    }

    pub fn slots(&self) -> SoloSpecResult<usize> {
        self.k
            .checked_add(1)
            .ok_or_else(|| SoloSpecError::InvalidHead("slot dimension overflow".into()))
    }

    pub fn mlp1_out_dim(&self) -> SoloSpecResult<usize> {
        let ctx = self.context_dim()?;
        let slots = self.slots()?;
        ctx.checked_add(slots)
            .and_then(|v| v.checked_add(1))
            .and_then(|v| v.checked_add(slots))
            .and_then(|v| v.checked_add(self.m_h))
            .ok_or_else(|| SoloSpecError::InvalidHead("feature dimension overflow".into()))
    }
}

fn parse_positive_usize(v: &Value, key: &str) -> SoloSpecResult<usize> {
    let n = v
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .filter(|&n| n > 0)
        .ok_or_else(|| {
            SoloSpecError::InvalidHead(format!("{key} must be a positive integer"))
        })?;
    Ok(n)
}

fn parse_unit_f64(v: &Value, key: &str) -> SoloSpecResult<f64> {
    let n = v
        .as_f64()
        .filter(|f| f.is_finite() && (0.0..=1.0).contains(f))
        .ok_or_else(|| SoloSpecError::InvalidHead(format!("{key} must be a number in [0, 1]")))?;
    Ok(n)
}

#[derive(Clone, Debug)]
pub struct LiteTreeHead {
    config: LiteTreeHeadConfig,
    tensors: BTreeMap<String, SafetensorTensor>,
    metadata: BTreeMap<String, String>,
}

impl LiteTreeHead {
    pub fn from_safetensors(
        config: LiteTreeHeadConfig,
        file: SafetensorsFile,
    ) -> SoloSpecResult<Self> {
        validate_litetree_head_tensors(&config, &file)?;
        Ok(LiteTreeHead {
            config,
            tensors: file.tensors,
            metadata: file.metadata,
        })
    }

    pub fn from_f32_tensors(
        config: LiteTreeHeadConfig,
        tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    ) -> SoloSpecResult<Self> {
        config.validate()?;
        let mut converted = BTreeMap::new();
        for (name, (shape, values)) in tensors {
            let numel = shape
                .iter()
                .try_fold(1usize, |a, &b| a.checked_mul(b))
                .ok_or_else(|| SoloSpecError::InvalidHead("tensor shape overflow".into()))?;
            if numel != values.len() {
                return Err(SoloSpecError::ShapeMismatch {
                    name: name.clone(),
                    expected: shape,
                    got: vec![values.len()],
                });
            }
            let mut data = Vec::with_capacity(values.len() * 4);
            for v in values {
                data.extend_from_slice(&v.to_le_bytes());
            }
            converted.insert(
                name,
                SafetensorTensor {
                    dtype: SafeDtype::F32,
                    shape,
                    data,
                },
            );
        }
        let file = SafetensorsFile {
            metadata: BTreeMap::new(),
            tensors: converted,
            file_sha256: sha256(&[]),
        };
        Self::from_safetensors(config, file)
    }

    pub fn from_bytes(
        config_json: &[u8],
        head_safetensors: &[u8],
        expected_head_sha256: Option<&str>,
    ) -> SoloSpecResult<Self> {
        let text = std::str::from_utf8(config_json)
            .map_err(|e| SoloSpecError::InvalidHead(format!("config.json is not UTF-8: {e}")))?;
        let config = LiteTreeHeadConfig::from_json_str(text)?;
        let file = SafetensorsFile::parse(head_safetensors, expected_head_sha256)?;
        Self::from_safetensors(config, file)
    }

    pub fn config(&self) -> &LiteTreeHeadConfig {
        &self.config
    }

    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    pub fn tensor(&self, name: &str) -> Option<&SafetensorTensor> {
        self.tensors.get(name)
    }
}

pub fn validate_litetree_head_tensors(
    config: &LiteTreeHeadConfig,
    file: &SafetensorsFile,
) -> SoloSpecResult<()> {
    config.validate()?;
    let slots = config.slots()?;
    let feature_dim = config.mlp1_out_dim()?;
    let mut expected: Vec<(&str, Vec<usize>)> = vec![
        ("w.weight", vec![1, config.d_embed]),
        ("Wv.weight", vec![config.r, config.d_embed]),
        ("Wu.weight", vec![config.r, config.d_embed]),
        ("Wh.weight", vec![config.r, config.d_h]),
        ("M.weight", vec![config.r, config.r]),
        ("Wm.weight", vec![config.m_h, config.r]),
        ("g", vec![config.depth, config.r]),
        ("gh", vec![config.depth, config.r]),
        ("mlp.0.weight", vec![config.hid, feature_dim]),
        ("mlp.0.bias", vec![config.hid]),
        ("mlp.2.weight", vec![config.k + 2, config.hid]),
        ("mlp.2.bias", vec![config.k + 2]),
        ("log_a", vec![config.depth]),
        ("T", vec![config.depth, slots, config.k]),
        ("eq", vec![config.depth]),
        ("bn", vec![config.depth]),
    ];
    for (name, shape) in expected.drain(..) {
        let Some(tensor) = file.tensor(name) else {
            return Err(SoloSpecError::TensorMissing(name.to_string()));
        };
        if !tensor.dtype().is_float() {
            return Err(SoloSpecError::UnsupportedDtype {
                name: name.to_string(),
                dtype: tensor.dtype().name().to_string(),
            });
        }
        if tensor.shape() != shape.as_slice() {
            return Err(SoloSpecError::ShapeMismatch {
                name: name.to_string(),
                expected: shape,
                got: tensor.shape().to_vec(),
            });
        }
    }
    let q = file
        .tensor("q.weight")
        .ok_or_else(|| SoloSpecError::TensorMissing("q.weight".into()))?;
    if !q.dtype().is_float() {
        return Err(SoloSpecError::UnsupportedDtype {
            name: "q.weight".into(),
            dtype: q.dtype().name().to_string(),
        });
    }
    let expected_q = 2 * slots;
    if q.shape().len() != 2 || q.shape()[0] == 0 || q.shape()[1] != expected_q {
        return Err(SoloSpecError::ShapeMismatch {
            name: "q.weight".into(),
            expected: vec![1, expected_q],
            got: q.shape().to_vec(),
        });
    }
    Ok(())
}

pub fn load_litetree_head_from_bytes(
    config_json: &[u8],
    head_safetensors: &[u8],
    pins: Option<&PinnedHashes>,
) -> SoloSpecResult<LiteTreeHead> {
    if let Some(pins) = pins {
        verify_optional_sha256(
            "litetree/config.json",
            config_json,
            pins.litetree_config.as_deref(),
        )?;
    }
    let expected_head = pins.and_then(|p| p.litetree_head.as_deref());
    LiteTreeHead::from_bytes(config_json, head_safetensors, expected_head)
}

pub fn load_litetree_head_dir(
    litetree_dir: &Path,
    pins: Option<&PinnedHashes>,
) -> SoloSpecResult<LiteTreeHead> {
    let cfg_path = litetree_dir.join("config.json");
    let head_path = litetree_dir.join("head.safetensors");
    let cfg_bytes =
        std::fs::read(&cfg_path).map_err(|e| io_err(&format!("reading {}", cfg_path.display()), e))?;
    let head_bytes = std::fs::read(&head_path)
        .map_err(|e| io_err(&format!("reading {}", head_path.display()), e))?;
    load_litetree_head_from_bytes(&cfg_bytes, &head_bytes, pins)
}

pub fn load_litetree_pair_dir(
    root: &Path,
    pins: Option<&PinnedHashes>,
) -> SoloSpecResult<(PeftAdapter, LiteTreeHead)> {
    let adapter = load_peft_adapter_dir(root, pins)?;
    let head = load_litetree_head_dir(&root.join("litetree"), pins)?;
    Ok((adapter, head))
}

pub fn check_embedding_bf16(
    bytes: &[u8],
    dtype: SafeDtype,
    shape: &[usize],
    vocab: usize,
    d_embed: usize,
    expected_sha256: Option<&str>,
) -> SoloSpecResult<()> {
    if dtype != SafeDtype::BF16 {
        return Err(SoloSpecError::InvalidEmbedding(format!(
            "embedding dtype must be BF16, got {}",
            dtype.name()
        )));
    }
    let expected_shape = [vocab, d_embed];
    if shape != expected_shape.as_slice() {
        return Err(SoloSpecError::ShapeMismatch {
            name: "embedding".into(),
            expected: expected_shape.to_vec(),
            got: shape.to_vec(),
        });
    }
    let expected_len = vocab
        .checked_mul(d_embed)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| SoloSpecError::InvalidEmbedding("embedding size overflow".into()))?;
    if bytes.len() != expected_len {
        return Err(SoloSpecError::InvalidEmbedding(format!(
            "embedding byte length {} does not match BF16 shape {vocab}x{d_embed} ({expected_len} bytes)",
            bytes.len()
        )));
    }
    verify_optional_sha256("LiteTree embedding", bytes, expected_sha256)
}

pub fn check_litetree_embedding(
    config: &LiteTreeHeadConfig,
    bytes: &[u8],
    dtype: SafeDtype,
    shape: &[usize],
    vocab: usize,
    expected_sha256: Option<&str>,
) -> SoloSpecResult<()> {
    check_embedding_bf16(bytes, dtype, shape, vocab, config.d_embed, expected_sha256)
}

pub fn check_qwen38_embedding(
    bytes: &[u8],
    dtype: SafeDtype,
    shape: &[usize],
    expected_sha256: Option<&str>,
) -> SoloSpecResult<()> {
    check_embedding_bf16(
        bytes,
        dtype,
        shape,
        QWEN38_VOCAB_SIZE,
        QWEN38_D_EMBED,
        expected_sha256,
    )
}

// ---------------------------------------------------------------------------
// LiteTree CPU scorer
// ---------------------------------------------------------------------------

#[inline]
fn bf16_round(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

fn layer_norm_none(x: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let mean = x.iter().sum::<f32>() / n as f32;
    let var = x
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f32>()
        / n as f32;
    let inv = 1.0 / (var + eps).sqrt();
    x.iter().map(|&v| (v - mean) * inv).collect()
}

fn linear_bf16_round(x: &[f32], weight: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    let xb: Vec<f32> = x.iter().map(|&v| bf16_round(v)).collect();
    let mut out = vec![0.0f32; out_dim];
    for o in 0..out_dim {
        let row = &weight[o * in_dim..(o + 1) * in_dim];
        let mut acc = 0.0f32;
        for i in 0..in_dim {
            acc += xb[i] * bf16_round(row[i]);
        }
        out[o] = bf16_round(acc);
    }
    out
}

#[derive(Clone, Debug)]
pub struct LiteTreeWeights {
    config: LiteTreeHeadConfig,
    w: Vec<f32>,
    wv: Vec<f32>,
    wu: Vec<f32>,
    wh: Vec<f32>,
    m: Vec<f32>,
    wm: Vec<f32>,
    g: Vec<f32>,
    gh: Vec<f32>,
    mlp0_w: Vec<f32>,
    mlp0_b: Vec<f32>,
    mlp2_w: Vec<f32>,
    mlp2_b: Vec<f32>,
    q_next: Vec<f32>,
    q_prev: Vec<f32>,
    log_a: Vec<f32>,
    t_lat: Vec<f32>,
    eq: Vec<f32>,
    bn: Vec<f32>,
}

impl LiteTreeWeights {
    pub fn from_head(head: &LiteTreeHead) -> SoloSpecResult<Self> {
        let config = head.config().clone();
        let get = |name: &str| -> SoloSpecResult<Vec<f32>> {
            let t = head
                .tensor(name)
                .ok_or_else(|| SoloSpecError::TensorMissing(name.to_string()))?;
            t.to_f32_vec()
        };
        let slots = config.slots()?;
        let q_tensor = head
            .tensor("q.weight")
            .ok_or_else(|| SoloSpecError::TensorMissing("q.weight".into()))?;
        let q_vec = q_tensor.to_f32_vec()?;
        let row0 = &q_vec[..2 * slots];
        Ok(LiteTreeWeights {
            config: config.clone(),
            w: get("w.weight")?,
            wv: get("Wv.weight")?,
            wu: get("Wu.weight")?,
            wh: get("Wh.weight")?,
            m: get("M.weight")?,
            wm: get("Wm.weight")?,
            g: get("g")?,
            gh: get("gh")?,
            mlp0_w: get("mlp.0.weight")?,
            mlp0_b: get("mlp.0.bias")?,
            mlp2_w: get("mlp.2.weight")?,
            mlp2_b: get("mlp.2.bias")?,
            q_next: row0[..slots].to_vec(),
            q_prev: row0[slots..].to_vec(),
            log_a: get("log_a")?,
            t_lat: get("T")?,
            eq: get("eq")?,
            bn: get("bn")?,
        })
    }

    pub fn config(&self) -> &LiteTreeHeadConfig {
        &self.config
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ProjectionTables {
    vocab: usize,
    r: usize,
    unary: Vec<f32>,
    child: Vec<f32>,
    parent: Vec<f32>,
}

impl ProjectionTables {
    pub fn vocab(&self) -> usize {
        self.vocab
    }

    pub fn r(&self) -> usize {
        self.r
    }

    pub fn unary_token(&self, token: usize) -> Option<f32> {
        self.unary.get(token).copied()
    }

    pub fn child_row(&self, token: usize) -> Option<&[f32]> {
        let start = token.checked_mul(self.r)?;
        self.child.get(start..start + self.r)
    }

    pub fn parent_row(&self, token: usize) -> Option<&[f32]> {
        let start = token.checked_mul(self.r)?;
        self.parent.get(start..start + self.r)
    }

    pub fn unary_table(&self) -> &[f32] {
        &self.unary
    }

    pub fn child_table(&self) -> &[f32] {
        &self.child
    }

    pub fn parent_table(&self) -> &[f32] {
        &self.parent
    }
}

pub fn project_vocab_f32(
    weights: &LiteTreeWeights,
    embedding: &[f32],
    vocab: usize,
) -> SoloSpecResult<ProjectionTables> {
    let cfg = weights.config();
    let d_embed = cfg.d_embed;
    let r = cfg.r;
    if vocab == 0 {
        return Err(SoloSpecError::InvalidEmbedding(
            "vocabulary size must be positive".into(),
        ));
    }
    let expected = vocab
        .checked_mul(d_embed)
        .ok_or_else(|| SoloSpecError::InvalidEmbedding("embedding size overflow".into()))?;
    if embedding.len() != expected {
        return Err(SoloSpecError::InvalidEmbedding(format!(
            "embedding has {} values, expected {expected} ({vocab} x {d_embed})",
            embedding.len()
        )));
    }
    let mut unary = vec![0.0f32; vocab];
    let mut child = vec![0.0f32; vocab * r];
    let mut parent = vec![0.0f32; vocab * r];
    for token in 0..vocab {
        let row = &embedding[token * d_embed..(token + 1) * d_embed];
        let mean_square = row.iter().map(|&v| v * v).sum::<f32>() / d_embed as f32;
        let inv = 1.0 / (mean_square + RMS_NORM_EPS).sqrt();
        let norm: Vec<f32> = row.iter().map(|&v| v * inv).collect();
        let u = linear_bf16_round(&norm, &weights.w, 1, d_embed);
        let c = linear_bf16_round(&norm, &weights.wv, r, d_embed);
        let p_raw = linear_bf16_round(&norm, &weights.wu, r, d_embed);
        unary[token] = u[0];
        child[token * r..(token + 1) * r].copy_from_slice(&c);
        let p = layer_norm_none(&p_raw, LAYER_NORM_EPS);
        parent[token * r..(token + 1) * r].copy_from_slice(&p);
    }
    Ok(ProjectionTables {
        vocab,
        r,
        unary,
        child,
        parent,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct LiteTreeScores {
    depth: usize,
    k: usize,
    data: Vec<f32>,
}

impl LiteTreeScores {
    pub fn depth(&self) -> usize {
        self.depth
    }

    pub fn k(&self) -> usize {
        self.k
    }

    pub fn slots(&self) -> usize {
        self.k + 1
    }

    pub fn shape(&self) -> [usize; 3] {
        [self.depth, self.k + 1, self.k]
    }

    pub fn as_slice(&self) -> &[f32] {
        &self.data
    }

    pub fn get(&self, depth: usize, slot: usize, rank: usize) -> Option<f32> {
        if depth >= self.depth || slot >= self.k + 1 || rank >= self.k {
            return None;
        }
        Some(self.data[((depth * (self.k + 1) + slot) * self.k) + rank])
    }

    pub fn build_tree(
        &self,
        ids: &[u32],
        root_token: u32,
        live_rows: usize,
        config: TreeBuildConfig,
        mask_token: u32,
    ) -> SoloSpecResult<SoloSpecTree> {
        if config.depth != self.depth || config.k != self.k {
            return Err(SoloSpecError::InvalidInput(format!(
                "tree config depth/K ({}, {}) does not match scores ({}, {})",
                config.depth, config.k, self.depth, self.k
            )));
        }
        build_best_first_tree(ids, &self.data, root_token, live_rows, config, mask_token)
    }
}

#[derive(Clone, Debug)]
pub struct LiteTreeScorer {
    weights: LiteTreeWeights,
    tables: ProjectionTables,
}

impl LiteTreeScorer {
    pub fn from_head_and_embedding_f32(
        head: &LiteTreeHead,
        embedding: &[f32],
        vocab: usize,
    ) -> SoloSpecResult<Self> {
        let weights = LiteTreeWeights::from_head(head)?;
        Self::from_weights_and_embedding_f32(weights, embedding, vocab)
    }

    pub fn from_head_and_embedding_bf16(
        head: &LiteTreeHead,
        embedding_bytes: &[u8],
        shape: &[usize],
        expected_sha256: Option<&str>,
    ) -> SoloSpecResult<Self> {
        let vocab = shape.first().copied().unwrap_or(0);
        check_embedding_bf16(
            embedding_bytes,
            SafeDtype::BF16,
            shape,
            vocab,
            head.config().d_embed,
            expected_sha256,
        )?;
        let mut embedding = Vec::with_capacity(vocab * head.config().d_embed);
        for c in embedding_bytes.chunks_exact(2) {
            embedding.push(bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32());
        }
        Self::from_head_and_embedding_f32(head, &embedding, vocab)
    }

    pub fn from_weights_and_embedding_f32(
        weights: LiteTreeWeights,
        embedding: &[f32],
        vocab: usize,
    ) -> SoloSpecResult<Self> {
        let tables = project_vocab_f32(&weights, embedding, vocab)?;
        Ok(LiteTreeScorer { weights, tables })
    }

    pub fn from_weights_and_tables(
        weights: LiteTreeWeights,
        tables: ProjectionTables,
    ) -> SoloSpecResult<Self> {
        let cfg = weights.config();
        if tables.r != cfg.r {
            return Err(SoloSpecError::InvalidInput(format!(
                "projection width {} does not match config r {}",
                tables.r, cfg.r
            )));
        }
        if tables.unary.len() != tables.vocab
            || tables.child.len() != tables.vocab * tables.r
            || tables.parent.len() != tables.vocab * tables.r
        {
            return Err(SoloSpecError::InvalidInput(
                "projection table sizes are inconsistent".into(),
            ));
        }
        Ok(LiteTreeScorer { weights, tables })
    }

    pub fn config(&self) -> &LiteTreeHeadConfig {
        self.weights.config()
    }

    pub fn vocab(&self) -> usize {
        self.tables.vocab
    }

    pub fn tables(&self) -> &ProjectionTables {
        &self.tables
    }

    /// Score `depth` aligned draft rows. `ids` and `lp` are `depth * K` row-major;
    /// `hidden` is `depth * d_h` row-major. The returned tensor is `[depth, K + 1, K]`
    /// where the last slot (index K) carries the root's distribution at depth 0.
    pub fn scores(
        &self,
        ids: &[u32],
        lp: &[f32],
        root: u32,
        hidden: &[f32],
    ) -> SoloSpecResult<LiteTreeScores> {
        let cfg = self.weights.config();
        let depth = cfg.depth;
        let k = cfg.k;
        let slots = cfg.slots()?;
        let d_h = cfg.d_h;
        let r = cfg.r;
        let hid = cfg.hid;
        let m_h = cfg.m_h;
        let feature_dim = cfg.mlp1_out_dim()?;
        let context_dim = cfg.context_dim()?;
        let vocab = self.tables.vocab;
        if ids.len() != depth * k {
            return Err(SoloSpecError::InvalidInput(format!(
                "ids must have {} entries (depth * K), got {}",
                depth * k,
                ids.len()
            )));
        }
        if lp.len() != depth * k {
            return Err(SoloSpecError::InvalidInput(format!(
                "lp must have {} entries (depth * K), got {}",
                depth * k,
                lp.len()
            )));
        }
        if hidden.len() != depth * d_h {
            return Err(SoloSpecError::InvalidInput(format!(
                "hidden must have {} entries (depth * d_h), got {}",
                depth * d_h,
                hidden.len()
            )));
        }
        if root as usize >= vocab {
            return Err(SoloSpecError::InvalidInput(format!(
                "root token {root} is outside vocabulary {vocab}"
            )));
        }
        for &id in ids {
            if id as usize >= vocab {
                return Err(SoloSpecError::InvalidInput(format!(
                    "candidate token {id} is outside vocabulary {vocab}"
                )));
            }
        }
        for &v in lp {
            if v.is_nan() || v == f32::INFINITY {
                return Err(SoloSpecError::InvalidInput(format!(
                    "lp contains NaN or +infinity: {v}"
                )));
            }
        }
        for &v in hidden {
            if !v.is_finite() {
                return Err(SoloSpecError::InvalidInput(
                    "hidden contains a non-finite value".into(),
                ));
            }
        }
        let weights = &self.weights;
        if weights.w.len() != cfg.d_embed
            || weights.wv.len() != r * cfg.d_embed
            || weights.wu.len() != r * cfg.d_embed
            || weights.wh.len() != r * d_h
            || weights.m.len() != r * r
            || weights.wm.len() != m_h * r
            || weights.g.len() != depth * r
            || weights.gh.len() != depth * r
            || weights.mlp0_w.len() != hid * feature_dim
            || weights.mlp0_b.len() != hid
            || weights.mlp2_w.len() != (k + 2) * hid
            || weights.mlp2_b.len() != k + 2
            || weights.q_next.len() != slots
            || weights.q_prev.len() != slots
            || weights.log_a.len() != depth
            || weights.t_lat.len() != depth * slots * k
            || weights.eq.len() != depth
            || weights.bn.len() != depth
        {
            return Err(SoloSpecError::InvalidInput(
                "LiteTree weight buffer sizes do not match config".into(),
            ));
        }
        let none0: Vec<f32> = (0..depth)
            .map(|j| tail_none0(&lp[j * k..(j + 1) * k]))
            .collect();
        let inv_sqrt_r = 1.0 / (r as f32).sqrt();
        let mut out = vec![0.0f32; depth * slots * k];
        let hidden_feature_offset = context_dim + slots + 1 + slots;

        for j in 0..depth {
            let hrow = &hidden[j * d_h..(j + 1) * d_h];
            let mean_square = hrow.iter().map(|&v| v * v).sum::<f32>() / d_h as f32;
            let inv_rms = 1.0 / (mean_square + RMS_NORM_EPS).sqrt();
            let norm_bf: Vec<f32> = hrow.iter().map(|&v| bf16_round(v * inv_rms)).collect();
            let mut raw = vec![0.0f32; r];
            for o in 0..r {
                let wrow = &weights.wh[o * d_h..(o + 1) * d_h];
                let mut acc = 0.0f32;
                for i in 0..d_h {
                    acc += norm_bf[i] * bf16_round(wrow[i]);
                }
                raw[o] = bf16_round(acc);
            }
            let projected_h = layer_norm_none(&raw, LAYER_NORM_EPS);
            let mut mixed = vec![0.0f32; r + m_h];
            for o in 0..r {
                let mrow = &weights.m[o * r..(o + 1) * r];
                let mut acc = 0.0f32;
                for i in 0..r {
                    acc += projected_h[i] * mrow[i];
                }
                mixed[o] = acc;
            }
            for o in 0..m_h {
                let mrow = &weights.wm[o * r..(o + 1) * r];
                let mut acc = 0.0f32;
                for i in 0..r {
                    acc += projected_h[i] * mrow[i];
                }
                mixed[r + o] = acc;
            }

            let row_lp = &lp[j * k..(j + 1) * k];
            let row_ids = &ids[j * k..(j + 1) * k];
            let prev_ids = if j >= 1 {
                Some(&ids[(j - 1) * k..j * k])
            } else {
                None
            };
            let prev_lp = if j >= 1 {
                Some(&lp[(j - 1) * k..j * k])
            } else {
                None
            };
            let next_ids = if j + 1 < depth {
                Some(&ids[(j + 1) * k..(j + 2) * k])
            } else {
                None
            };

            let mut qcf = vec![0.0f32; k];
            for c in 0..k {
                let token = row_ids[c];
                let rn = next_ids
                    .and_then(|row| row.iter().position(|&t| t == token))
                    .unwrap_or(k);
                let rp = prev_ids
                    .and_then(|row| row.iter().position(|&t| t == token))
                    .unwrap_or(k);
                qcf[c] = weights.q_next[rn] + weights.q_prev[rp];
            }

            let mut a = vec![0.0f32; hid];
            for h in 0..hid {
                let wrow = &weights.mlp0_w[h * feature_dim..(h + 1) * feature_dim];
                let mut acc = weights.mlp0_b[h] + wrow[2 * k + 1 + j];
                for c in 0..k {
                    acc += row_lp[c] * wrow[c];
                }
                if let Some(prev) = prev_lp {
                    for c in 0..k {
                        acc += prev[c] * wrow[k + c];
                    }
                }
                acc += none0[j] * wrow[2 * k];
                for im in 0..m_h {
                    acc += mixed[r + im] * wrow[hidden_feature_offset + im];
                }
                a[h] = acc;
            }

            let mut gm = vec![0.0f32; r];
            let mut ghv = vec![0.0f32; r];
            for i in 0..r {
                gm[i] = weights.g[j * r + i] + mixed[i];
                ghv[i] = weights.gh[j * r + i] * projected_h[i];
            }

            for s in 0..slots {
                let has_parent = j >= 1 && s < k;
                let ptok = if has_parent {
                    ids[(j - 1) * k + s]
                } else {
                    root
                };
                let plp = if has_parent {
                    lp[(j - 1) * k + s]
                } else {
                    0.0
                };
                let mut eqm = vec![false; k];
                let mut pin = k;
                for c in 0..k {
                    if ptok == row_ids[c] {
                        eqm[c] = true;
                        if pin == k {
                            pin = c;
                        }
                    }
                }
                let slot_feature_col = context_dim + s;
                let parent_logp_col = context_dim + slots;
                let parent_rank_col = context_dim + slots + 1;
                let mut act = vec![0.0f32; hid];
                for h in 0..hid {
                    let wrow = &weights.mlp0_w[h * feature_dim..(h + 1) * feature_dim];
                    let pre = a[h]
                        + wrow[slot_feature_col]
                        + plp * wrow[parent_logp_col]
                        + wrow[parent_rank_col + pin];
                    act[h] = pre / (1.0 + (-pre).exp());
                }
                let mut acc_o = vec![0.0f32; k + 2];
                for o in 0..(k + 2) {
                    let wrow = &weights.mlp2_w[o * hid..(o + 1) * hid];
                    let mut acc = weights.mlp2_b[o];
                    for h in 0..hid {
                        acc += act[h] * wrow[h];
                    }
                    acc_o[o] = acc;
                }
                let temp = (weights.log_a[j] + acc_o[k + 1]).exp();
                let parent_row = self
                    .tables
                    .parent_row(ptok as usize)
                    .ok_or_else(|| SoloSpecError::InvalidInput("bad parent token".into()))?;
                let mut query = vec![0.0f32; r];
                for i in 0..r {
                    query[i] = parent_row[i] * gm[i] + ghv[i];
                }
                let mut z = vec![0.0f32; k];
                for c in 0..k {
                    let token = row_ids[c];
                    let child_row = self
                        .tables
                        .child_row(token as usize)
                        .ok_or_else(|| SoloSpecError::InvalidInput("bad child token".into()))?;
                    let mut dot = 0.0f32;
                    for i in 0..r {
                        dot += query[i] * child_row[i];
                    }
                    let similarity = dot * inv_sqrt_r;
                    let unary = self
                        .tables
                        .unary_token(token as usize)
                        .ok_or_else(|| SoloSpecError::InvalidInput("bad unary token".into()))?;
                    let tlat = weights.t_lat[(j * slots + s) * k + c];
                    z[c] = temp * row_lp[c]
                        + acc_o[c]
                        + tlat
                        + unary
                        + qcf[c]
                        + if eqm[c] { weights.eq[j] } else { 0.0 }
                        + similarity;
                }
                let zn = none0[j] + weights.bn[j] + acc_o[k];
                let mut max_v = zn;
                for &v in &z {
                    if v > max_v {
                        max_v = v;
                    }
                }
                let mut sum = (zn - max_v).exp();
                for &v in &z {
                    sum += (v - max_v).exp();
                }
                let lse = max_v + sum.ln();
                let base = (j * slots + s) * k;
                for c in 0..k {
                    out[base + c] = z[c] - lse;
                }
            }
        }

        Ok(LiteTreeScores { depth, k, data: out })
    }
}

/// GPU-native LiteTree scorer (CUDA): uploaded head weights, compact projection buffers and per-depth scratch.
/// Validates the exact BF16 embedding source/hash at construction like the CPU scorer, projects only the unique
/// candidate tokens appearing in `ids`/`root` through `litetree_project`, then runs the full head math on device
/// through `litetree_score`. The host reads back only the `[depth, K+1, K]` score tensor.
pub struct GpuLiteTreeScorer {
    config: LiteTreeHeadConfig,
    vocab: usize,
    max_tokens: usize,
    w: Buf, wv: Buf, wu: Buf, wh: Buf, m: Buf, wm: Buf, g: Buf, gh: Buf,
    mlp0_w: Buf, mlp0_b: Buf, mlp2_w: Buf, mlp2_b: Buf,
    q_next: Buf, q_prev: Buf, log_a: Buf, t_lat: Buf, eq: Buf, bn: Buf,
    embed_buf: Buf, ids_buf: Buf, lp_buf: Buf, hidden_buf: Buf,
    unary_buf: Buf, child_buf: Buf, parent_buf: Buf, parent_raw_buf: Buf, out_buf: Buf,
    s_hnorm: Buf, s_raw: Buf, s_ph: Buf, s_mixed: Buf, s_gm: Buf, s_ghv: Buf,
    s_a: Buf, s_none0: Buf, s_qcf: Buf,
}

impl GpuLiteTreeScorer {
    fn gpu_err(e: anyhow::Error) -> SoloSpecError {
        SoloSpecError::InvalidInput(format!("GPU LiteTree scorer: {e:#}"))
    }

    fn upload_f32(backend: &dyn Backend, data: &[f32]) -> SoloSpecResult<Buf> {
        let bytes = data.len().checked_mul(4).ok_or_else(|| SoloSpecError::InvalidHead("LiteTree weight size overflow".into()))?;
        let buf = backend.alloc(bytes.max(4)).map_err(Self::gpu_err)?;
        if bytes > 0 {
            let raw = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), bytes) };
            backend.htod(raw, &buf, 0).map_err(Self::gpu_err)?;
        }
        Ok(buf)
    }

    fn alloc_f32(backend: &dyn Backend, n: usize) -> SoloSpecResult<Buf> {
        backend.alloc(n.max(1).checked_mul(4).ok_or_else(|| SoloSpecError::InvalidHead("LiteTree scratch size overflow".into()))?)
            .map_err(Self::gpu_err)
    }

    /// Construct from a validated LiteTree head and exact BF16 embedding bytes (`[vocab, d_embed]`). Fails closed
    /// when the backend has no LiteTree scorer kernels, when the embedding is not exact BF16 / fails the pinned hash,
    /// or when the head weight buffers are inconsistent with the config.
    pub fn from_head_and_embedding_bf16(
        backend: &dyn Backend,
        head: &LiteTreeHead,
        embedding_bytes: &[u8],
        shape: &[usize],
        expected_sha256: Option<&str>,
    ) -> SoloSpecResult<Self> {
        if !backend.supports_litetree_scorer() {
            return Err(SoloSpecError::InvalidInput(format!(
                "GPU LiteTree scorer is not supported on backend {} (CPU scorer fallback)", backend.name())));
        }
        let config = head.config().clone();
        config.validate()?;
        let vocab = shape.first().copied().unwrap_or(0);
        check_embedding_bf16(embedding_bytes, SafeDtype::BF16, shape, vocab, config.d_embed, expected_sha256)?;
        let weights = LiteTreeWeights::from_head(head)?;
        let slots = config.slots()?;
        let depth = config.depth;
        let k = config.k;
        let r = config.r;
        let d_h = config.d_h;
        let hid = config.hid;
        let m_h = config.m_h;
        let feature_dim = config.mlp1_out_dim()?;
        if weights.w.len() != config.d_embed
            || weights.wv.len() != r * config.d_embed
            || weights.wu.len() != r * config.d_embed
            || weights.wh.len() != r * d_h
            || weights.m.len() != r * r
            || weights.wm.len() != m_h * r
            || weights.g.len() != depth * r
            || weights.gh.len() != depth * r
            || weights.mlp0_w.len() != hid * feature_dim
            || weights.mlp0_b.len() != hid
            || weights.mlp2_w.len() != (k + 2) * hid
            || weights.mlp2_b.len() != k + 2
            || weights.q_next.len() != slots
            || weights.q_prev.len() != slots
            || weights.log_a.len() != depth
            || weights.t_lat.len() != depth * slots * k
            || weights.eq.len() != depth
            || weights.bn.len() != depth
        {
            return Err(SoloSpecError::InvalidInput("LiteTree weight buffer sizes do not match config".into()));
        }
        let max_tokens = depth.checked_mul(k).and_then(|n| n.checked_add(1))
            .ok_or_else(|| SoloSpecError::InvalidHead("LiteTree token budget overflow".into()))?;
        let embed_bytes = max_tokens.checked_mul(config.d_embed).and_then(|n| n.checked_mul(2))
            .ok_or_else(|| SoloSpecError::InvalidHead("LiteTree embedding buffer overflow".into()))?;
        let up = |d: &[f32]| Self::upload_f32(backend, d);
        let al = |n: usize| Self::alloc_f32(backend, n);
        Ok(GpuLiteTreeScorer {
            config: config.clone(),
            vocab,
            max_tokens,
            w: up(&weights.w)?, wv: up(&weights.wv)?, wu: up(&weights.wu)?, wh: up(&weights.wh)?,
            m: up(&weights.m)?, wm: up(&weights.wm)?, g: up(&weights.g)?, gh: up(&weights.gh)?,
            mlp0_w: up(&weights.mlp0_w)?, mlp0_b: up(&weights.mlp0_b)?,
            mlp2_w: up(&weights.mlp2_w)?, mlp2_b: up(&weights.mlp2_b)?,
            q_next: up(&weights.q_next)?, q_prev: up(&weights.q_prev)?,
            log_a: up(&weights.log_a)?, t_lat: up(&weights.t_lat)?, eq: up(&weights.eq)?, bn: up(&weights.bn)?,
            embed_buf: backend.alloc(embed_bytes.max(2)).map_err(Self::gpu_err)?,
            ids_buf: backend.alloc(depth.checked_mul(k).and_then(|n| n.checked_mul(4)).unwrap_or(4).max(4)).map_err(Self::gpu_err)?,
            lp_buf: al(depth * k)?,
            hidden_buf: al(depth * d_h)?,
            unary_buf: al(max_tokens)?,
            child_buf: al(max_tokens * r)?,
            parent_buf: al(max_tokens * r)?,
            parent_raw_buf: al(max_tokens * r)?,
            out_buf: al(depth * slots * k)?,
            s_hnorm: al(depth * d_h)?,
            s_raw: al(depth * r)?,
            s_ph: al(depth * r)?,
            s_mixed: al(depth * (r + m_h))?,
            s_gm: al(depth * r)?,
            s_ghv: al(depth * r)?,
            s_a: al(depth * hid)?,
            s_none0: al(depth)?,
            s_qcf: al(depth * k)?,
        })
    }

    pub fn config(&self) -> &LiteTreeHeadConfig { &self.config }
    pub fn vocab(&self) -> usize { self.vocab }

    /// Score `depth` aligned draft rows on device, matching [`LiteTreeScorer::scores`]. `embedding_bf16` is the exact
    /// BF16 `[vocab, d_embed]` source validated at construction. Returns the `[depth, K+1, K]` scores on host.
    pub fn scores(&self, backend: &dyn Backend, embedding_bf16: &[u8], ids: &[u32], lp: &[f32],
                  root: u32, hidden: &[f32]) -> SoloSpecResult<Vec<f32>> {
        let cfg = &self.config;
        let depth = cfg.depth;
        let k = cfg.k;
        let slots = cfg.slots()?;
        let d_h = cfg.d_h;
        let r = cfg.r;
        let hid = cfg.hid;
        let m_h = cfg.m_h;
        let feature_dim = cfg.mlp1_out_dim()?;
        let context_dim = cfg.context_dim()?;
        let vocab = self.vocab;
        if ids.len() != depth * k {
            return Err(SoloSpecError::InvalidInput(format!("ids must have {} entries (depth * K), got {}", depth * k, ids.len())));
        }
        if lp.len() != depth * k {
            return Err(SoloSpecError::InvalidInput(format!("lp must have {} entries (depth * K), got {}", depth * k, lp.len())));
        }
        if hidden.len() != depth * d_h {
            return Err(SoloSpecError::InvalidInput(format!("hidden must have {} entries (depth * d_h), got {}", depth * d_h, hidden.len())));
        }
        if root as usize >= vocab {
            return Err(SoloSpecError::InvalidInput(format!("root token {root} is outside vocabulary {vocab}")));
        }
        let need = vocab.checked_mul(cfg.d_embed).and_then(|n| n.checked_mul(2))
            .ok_or_else(|| SoloSpecError::InvalidEmbedding("embedding size overflow".into()))?;
        if embedding_bf16.len() != need {
            return Err(SoloSpecError::InvalidEmbedding(format!(
                "BF16 embedding has {} bytes, expected {need} ({vocab} x {})", embedding_bf16.len(), cfg.d_embed)));
        }
        for &id in ids {
            if id as usize >= vocab {
                return Err(SoloSpecError::InvalidInput(format!("candidate token {id} is outside vocabulary {vocab}")));
            }
        }
        for &v in lp {
            if v.is_nan() || v == f32::INFINITY {
                return Err(SoloSpecError::InvalidInput(format!("lp contains NaN or +infinity: {v}")));
            }
        }
        for &v in hidden {
            if !v.is_finite() {
                return Err(SoloSpecError::InvalidInput("hidden contains a non-finite value".into()));
            }
        }
        let mut map: HashMap<u32, i32> = HashMap::new();
        let mut unique: Vec<u32> = Vec::new();
        let mut comp_ids: Vec<i32> = Vec::with_capacity(ids.len());
        for &id in ids {
            let idx = match map.get(&id) {
                Some(&i) => i,
                None => {
                    let i = unique.len() as i32;
                    map.insert(id, i);
                    unique.push(id);
                    i
                }
            };
            comp_ids.push(idx);
        }
        let root_compact = match map.get(&root) {
            Some(&i) => i,
            None => {
                let i = unique.len() as i32;
                map.insert(root, i);
                unique.push(root);
                i
            }
        };
        if unique.len() > self.max_tokens {
            return Err(SoloSpecError::InvalidInput(format!("unique candidate tokens {} exceed budget {}", unique.len(), self.max_tokens)));
        }
        let n_tokens = unique.len();
        let d_embed = cfg.d_embed;
        let mut embed_compact = vec![0u8; n_tokens * d_embed * 2];
        for (i, &tok) in unique.iter().enumerate() {
            let src = tok as usize * d_embed * 2;
            embed_compact[i * d_embed * 2..(i + 1) * d_embed * 2]
                .copy_from_slice(&embedding_bf16[src..src + d_embed * 2]);
        }
        backend.htod(&embed_compact, &self.embed_buf, 0).map_err(Self::gpu_err)?;
        let ids_i32: Vec<i32> = comp_ids;
        backend.htod(unsafe { std::slice::from_raw_parts(ids_i32.as_ptr().cast::<u8>(), ids_i32.len() * 4) }, &self.ids_buf, 0).map_err(Self::gpu_err)?;
        backend.htod(unsafe { std::slice::from_raw_parts(lp.as_ptr().cast::<u8>(), lp.len() * 4) }, &self.lp_buf, 0).map_err(Self::gpu_err)?;
        backend.htod(unsafe { std::slice::from_raw_parts(hidden.as_ptr().cast::<u8>(), hidden.len() * 4) }, &self.hidden_buf, 0).map_err(Self::gpu_err)?;
        backend.litetree_project(self.embed_buf.addr(), n_tokens, d_embed, r,
            self.w.addr(), self.wv.addr(), self.wu.addr(),
            self.unary_buf.addr(), self.child_buf.addr(), self.parent_buf.addr(), self.parent_raw_buf.addr())
            .map_err(Self::gpu_err)?;
        let p = LiteTreeScoreParams {
            depth, k, slots, r, d_h, hid, m_h, feature_dim, context_dim, n_tokens,
            ids: self.ids_buf.addr(), lp: self.lp_buf.addr(), hidden: self.hidden_buf.addr(),
            root_compact,
            unary: self.unary_buf.addr(), child: self.child_buf.addr(), parent: self.parent_buf.addr(),
            w_wh: self.wh.addr(), w_m: self.m.addr(), w_wm: self.wm.addr(), w_g: self.g.addr(), w_gh: self.gh.addr(),
            mlp0_w: self.mlp0_w.addr(), mlp0_b: self.mlp0_b.addr(),
            mlp2_w: self.mlp2_w.addr(), mlp2_b: self.mlp2_b.addr(),
            q_next: self.q_next.addr(), q_prev: self.q_prev.addr(),
            log_a: self.log_a.addr(), t_lat: self.t_lat.addr(), eq: self.eq.addr(), bn: self.bn.addr(),
            out: self.out_buf.addr(),
            s_hnorm: self.s_hnorm.addr(), s_raw: self.s_raw.addr(), s_ph: self.s_ph.addr(),
            s_mixed: self.s_mixed.addr(), s_gm: self.s_gm.addr(), s_ghv: self.s_ghv.addr(),
            s_a: self.s_a.addr(), s_none0: self.s_none0.addr(), s_qcf: self.s_qcf.addr(),
        };
        backend.litetree_score(&p).map_err(Self::gpu_err)?;
        backend.sync().map_err(Self::gpu_err)?;
        backend.get::<f32>(&self.out_buf, 0, depth * slots * k).map_err(Self::gpu_err)
    }
}

fn tail_none0(row: &[f32]) -> f32 {
    let mut m = f32::NEG_INFINITY;
    for &v in row {
        if v > m {
            m = v;
        }
    }
    if m.abs() == f32::INFINITY {
        m = 0.0;
    }
    let mut sum = 0.0f32;
    for &v in row {
        sum += (v - m).exp();
    }
    let mass = (sum.ln() + m).min(0.0);
    let missing_mass = (-mass.exp_m1()).max(NONE_FLOOR);
    missing_mass.ln()
}

// ---------------------------------------------------------------------------
// Best-first lattice tree builder
// ---------------------------------------------------------------------------

pub const DEFAULT_TREE_DEPTH: usize = 31;
pub const DEFAULT_TREE_K: usize = 20;
pub const DEFAULT_TREE_BUDGET: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeBuildConfig {
    pub depth: usize,
    pub k: usize,
    pub budget: usize,
}

impl TreeBuildConfig {
    pub const fn new(depth: usize, k: usize, budget: usize) -> Self {
        TreeBuildConfig { depth, k, budget }
    }

    pub fn from_head_config(config: &LiteTreeHeadConfig) -> Self {
        TreeBuildConfig {
            depth: config.depth,
            k: config.k,
            budget: config.depth.saturating_add(1),
        }
    }

    pub fn qwen38() -> Self {
        TreeBuildConfig::new(DEFAULT_TREE_DEPTH, DEFAULT_TREE_K, DEFAULT_TREE_BUDGET)
    }

    pub fn validate(&self, live_rows: usize) -> SoloSpecResult<usize> {
        if self.depth == 0 || self.k == 0 || self.budget == 0 {
            return Err(SoloSpecError::InvalidInput(
                "tree depth, K and budget must be positive".into(),
            ));
        }
        if live_rows > self.depth {
            return Err(SoloSpecError::InvalidInput(format!(
                "live_rows {live_rows} exceeds depth {}",
                self.depth
            )));
        }
        self.depth
            .checked_mul(self.k)
            .and_then(|n| {
                self.k
                    .checked_add(1)
                    .and_then(|slots| n.checked_mul(slots))
                    .and_then(|n| n.checked_mul(self.k))
            })
            .ok_or_else(|| SoloSpecError::InvalidInput("score tensor size overflow".into()))?;
        Ok(live_rows)
    }
}

impl Default for TreeBuildConfig {
    fn default() -> Self {
        TreeBuildConfig::qwen38()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SoloSpecTree {
    root_token: u32,
    tokens: Vec<u32>,
    parents: Vec<Option<u32>>,
    depths: Vec<u32>,
    path_logprobs: Vec<f64>,
    path_scores: Vec<f64>,
    valid: usize,
}

impl SoloSpecTree {
    pub fn root_token(&self) -> u32 {
        self.root_token
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub fn parents(&self) -> &[Option<u32>] {
        &self.parents
    }

    pub fn depths(&self) -> &[u32] {
        &self.depths
    }

    pub fn path_logprobs(&self) -> &[f64] {
        &self.path_logprobs
    }

    pub fn path_scores(&self) -> &[f64] {
        &self.path_scores
    }

    pub fn valid_len(&self) -> usize {
        self.valid
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub fn to_draft_tree(
        &self,
        source: crate::spec_tree::SourceId,
        kind: crate::spec_tree::DraftSourceKind,
        step: u64,
    ) -> Result<crate::spec_tree::DraftTree, crate::spec_tree::TreeError> {
        use crate::spec_tree::{DraftNode, DraftSourceKind, DraftTree, TreeError, ROOT};
        let mut nodes = Vec::with_capacity(self.valid);
        nodes.push(DraftNode::root());
        for i in 1..self.valid {
            let parent = match self.parents[i] {
                Some(p) if p as usize == 0 => ROOT,
                Some(p) => p,
                None => return Err(TreeError::MissingParent { node: i as u32 }),
            };
            let parent_log = if parent == ROOT {
                0.0
            } else {
                let parent_idx = parent as usize;
                if parent_idx >= nodes.len() {
                    return Err(TreeError::InvalidNode(parent));
                }
                nodes[parent_idx].path_logprob
            };
            let raw_edge = (self.path_logprobs[i] - parent_log).exp();
            if !raw_edge.is_finite() || raw_edge <= 0.0 {
                return Err(TreeError::InvalidProbability { token: self.tokens[i] });
            }
            let edge_prob = raw_edge as f32;
            if !edge_prob.is_finite() || edge_prob <= 0.0 {
                return Err(TreeError::InvalidProbability { token: self.tokens[i] });
            }
            let path_logprob = parent_log + (edge_prob as f64).ln();
            let path_score = path_logprob.exp();
            let mut metadata = crate::spec_tree::NodeMetadata::new();
            metadata.insert("soloSpecStep".into(), step.to_string());
            metadata.insert("pathLogprob".into(), format!("{:.17}", self.path_logprobs[i]));
            nodes.push(DraftNode {
                token: self.tokens[i],
                parent: Some(parent),
                depth: self.depths[i],
                edge_prob,
                path_logprob,
                path_score,
                source,
                source_kind: if kind == DraftSourceKind::Root {
                    DraftSourceKind::Other
                } else {
                    kind
                },
                children: Vec::new(),
                visited_by: Vec::new(),
                expanded_by: Vec::new(),
                metadata,
            });
        }
        DraftTree::from_raw_nodes(nodes)
    }

    /// Budgeted [`VerificationPlan`] for this SoloSpec tree expressed through the shared TreeGraft types.
    pub fn to_verification_plan(
        &self,
        source: crate::spec_tree::SourceId,
        kind: crate::spec_tree::DraftSourceKind,
        step: u64,
        budget: usize,
    ) -> Result<crate::spec_tree::VerificationPlan, crate::spec_tree::TreeError> {
        let tree = self.to_draft_tree(source, kind, step)?;
        crate::spec_tree::try_build_verification_plan(&tree, budget)
    }

    /// Root-inclusive runtime layout for GPU/CPU tree verification. The requested row count is
    /// the full tree size and is clamped to `runtime_capacity_rows` by the shared layout builder.
    pub fn to_layout(
        &self,
        source: crate::spec_tree::SourceId,
        kind: crate::spec_tree::DraftSourceKind,
        step: u64,
        runtime_capacity_rows: usize,
    ) -> Result<crate::spec_tree::TreeVerificationLayout, crate::spec_tree::TreeError> {
        let tree = self.to_draft_tree(source, kind, step)?;
        if runtime_capacity_rows == 0 {
            return Err(crate::spec_tree::TreeError::InvalidPlan(
                "tree verification runtime capacity is 0".into(),
            ));
        }
        let requested = tree.len().min(runtime_capacity_rows);
        crate::spec_tree::TreeVerificationLayout::from_tree_with_capacity(
            &tree,
            self.root_token,
            requested.max(1),
            runtime_capacity_rows,
        )
    }
}

/// Free-function conversion: SoloSpec tree -> shared [`DraftTree`](crate::spec_tree::DraftTree).
pub fn solospec_tree_to_draft_tree(
    tree: &SoloSpecTree,
    source: crate::spec_tree::SourceId,
    kind: crate::spec_tree::DraftSourceKind,
    step: u64,
) -> Result<crate::spec_tree::DraftTree, crate::spec_tree::TreeError> {
    tree.to_draft_tree(source, kind, step)
}

/// Free-function conversion: SoloSpec tree -> root-inclusive
/// [`TreeVerificationLayout`](crate::spec_tree::TreeVerificationLayout) clamped to a runtime row capacity.
pub fn solospec_tree_to_layout(
    tree: &SoloSpecTree,
    source: crate::spec_tree::SourceId,
    kind: crate::spec_tree::DraftSourceKind,
    step: u64,
    runtime_capacity_rows: usize,
) -> Result<crate::spec_tree::TreeVerificationLayout, crate::spec_tree::TreeError> {
    tree.to_layout(source, kind, step, runtime_capacity_rows)
}

/// [`DraftSource`](crate::spec_tree::DraftSource) adapter that replays a prebuilt SoloSpec
/// proposal tree as candidate children keyed by draft prefix tokens. Useful as a small/middle
/// drafter source in [`expand_standard`](crate::spec_tree::expand_standard) /
/// [`graft`](crate::spec_tree::graft) and for deterministic replay tests.
#[derive(Clone, Debug)]
pub struct SoloSpecTreeDraftSource {
    id: crate::spec_tree::SourceId,
    kind: crate::spec_tree::DraftSourceKind,
    max_candidates: usize,
    children: BTreeMap<Vec<u32>, Vec<(u32, f32)>>,
}

impl SoloSpecTreeDraftSource {
    /// Build a replay source from a SoloSpec tree (valid prefix only). Children are ordered by
    /// descending edge probability with deterministic token tie-break.
    pub fn from_tree(
        tree: &SoloSpecTree,
        source: crate::spec_tree::SourceId,
        kind: crate::spec_tree::DraftSourceKind,
    ) -> Self {
        let kind = if kind == crate::spec_tree::DraftSourceKind::Root {
            crate::spec_tree::DraftSourceKind::Other
        } else {
            kind
        };
        let valid = tree.valid.min(tree.tokens.len()).min(tree.parents.len()).min(tree.depths.len());
        let mut paths: Vec<Vec<u32>> = vec![Vec::new(); valid];
        for i in 1..valid {
            let parent = tree.parents[i].map(|p| p as usize);
            match parent {
                Some(p) if p < i => {
                    let mut path = paths[p].clone();
                    path.push(tree.tokens[i]);
                    paths[i] = path;
                }
                _ => {}
            }
        }
        let mut children: BTreeMap<Vec<u32>, Vec<(u32, f32)>> = BTreeMap::new();
        for i in 1..valid {
            let parent = tree.parents[i].map(|p| p as usize).unwrap_or(0);
            if parent >= valid { continue; }
            let parent_lp = if parent == 0 { 0.0 } else { tree.path_logprobs.get(parent).copied().unwrap_or(0.0) };
            let lp = tree.path_logprobs.get(i).copied().unwrap_or(f64::NEG_INFINITY);
            let edge = if lp.is_finite() && parent_lp.is_finite() {
                let e = (lp - parent_lp).exp();
                if e.is_finite() && e > 0.0 { e as f32 } else { 1.0 }
            } else {
                1.0
            };
            children.entry(paths[parent].clone()).or_default().push((tree.tokens[i], edge));
        }
        for list in children.values_mut() {
            list.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        }
        SoloSpecTreeDraftSource { id: source, kind, max_candidates: usize::MAX, children }
    }

    pub fn with_max_candidates(mut self, max: usize) -> Self {
        self.max_candidates = max;
        self
    }

    pub fn candidate_prefixes(&self) -> impl Iterator<Item = &[u32]> {
        self.children.keys().map(Vec::as_slice)
    }
}

impl crate::spec_tree::DraftSource for SoloSpecTreeDraftSource {
    fn id(&self) -> crate::spec_tree::SourceId {
        self.id
    }

    fn kind(&self) -> crate::spec_tree::DraftSourceKind {
        self.kind
    }

    fn candidates(&mut self, ctx: &crate::spec_tree::DraftContext<'_>) -> Vec<crate::spec_tree::Candidate> {
        let Some(list) = self.children.get(ctx.prefix) else { return Vec::new() };
        list.iter()
            .take(self.max_candidates)
            .map(|&(token, prob)| crate::spec_tree::Candidate { token, prob, source: self.id })
            .collect()
    }
}

/// Drafter kinds the SoloSpec integration can expose to TreeGraft. Only `SoloSpecTree` is
/// implemented in this runtime pass; `Mtp`/`DFlash`/`DSpark` are documented scaffolding that
/// emit no candidates until model-side hidden-state hooks are wired by `main.rs`/`model.rs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SoloSpecAdapterKind {
    SoloSpecTree,
    Mtp,
    DFlash,
    DSpark,
    Ngram,
}

/// Empty-candidate adapter scaffold for drafters whose model-side hooks are not wired yet.
/// It keeps the `DraftSource` contract safe: callers can graft/expand and simply get nothing.
#[derive(Clone, Debug)]
pub struct SoloSpecAdapterStub {
    id: crate::spec_tree::SourceId,
    kind: crate::spec_tree::DraftSourceKind,
    pub adapter_kind: SoloSpecAdapterKind,
    pub reason: &'static str,
}

impl SoloSpecAdapterStub {
    pub fn new(id: crate::spec_tree::SourceId, kind: crate::spec_tree::DraftSourceKind, adapter_kind: SoloSpecAdapterKind) -> Self {
        let reason = match adapter_kind {
            SoloSpecAdapterKind::SoloSpecTree => "use SoloSpecTreeDraftSource for a prebuilt SoloSpec tree",
            SoloSpecAdapterKind::Mtp => "MTP adapter is not implemented in the standalone SoloSpec runtime yet",
            SoloSpecAdapterKind::DFlash => "DFlash adapter is not implemented in the standalone SoloSpec runtime yet",
            SoloSpecAdapterKind::DSpark => "DSpark adapter is not implemented in the standalone SoloSpec runtime yet",
            SoloSpecAdapterKind::Ngram => "use crate::ngram::NgramDraftSource for n-gram drafting",
        };
        SoloSpecAdapterStub { id, kind, adapter_kind, reason }
    }
}

impl crate::spec_tree::DraftSource for SoloSpecAdapterStub {
    fn id(&self) -> crate::spec_tree::SourceId { self.id }
    fn kind(&self) -> crate::spec_tree::DraftSourceKind { self.kind }
    fn candidates(&mut self, _ctx: &crate::spec_tree::DraftContext<'_>) -> Vec<crate::spec_tree::Candidate> {
        Vec::new()
    }
}

/// Scored candidate table keyed by the token prefix from the tree root, shared by the functional MTP/DFlash/DSpark
/// middle-drafter adapters. Candidates are sanitized (finite positive probabilities, duplicate tokens keep the
/// highest probability, descending probability then ascending token tie-break) so TreeGraft grafting is deterministic.
#[derive(Clone, Debug, Default)]
pub struct SoloSpecCandidateTable {
    map: BTreeMap<Vec<u32>, Vec<(u32, f32)>>,
}

impl SoloSpecCandidateTable {
    pub fn new() -> Self { SoloSpecCandidateTable { map: BTreeMap::new() } }

    pub fn insert(&mut self, prefix: &[u32], raw: &[(u32, f32)]) {
        let mut by_token: BTreeMap<u32, f32> = BTreeMap::new();
        for &(token, prob) in raw {
            if !prob.is_finite() || prob <= 0.0 { continue; }
            match by_token.get(&token) {
                Some(&old) if old >= prob => {}
                _ => { by_token.insert(token, prob); }
            }
        }
        let mut list: Vec<(u32, f32)> = by_token.into_iter().collect();
        list.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if list.is_empty() { self.map.remove(prefix); } else { self.map.insert(prefix.to_vec(), list); }
    }

    /// Softmax the finite non-mask/non-EOS vocabulary entries of `logits` (+ optional per-token bias) and keep the
    /// top-`k` candidates at `prefix`. Shared hook for MTP/EAGLE3 logits, DFlash proposal logits and DSpark Markov
    /// corrected logits.
    pub fn insert_logits_with_bias(
        &mut self,
        prefix: &[u32],
        logits: &[f32],
        bias: Option<&[f32]>,
        top_k: usize,
        mask_token: Option<u32>,
        eos: &[u32],
    ) -> SoloSpecResult<usize> {
        if top_k == 0 {
            return Err(SoloSpecError::InvalidInput("adapter candidate top_k must be positive".into()));
        }
        if logits.is_empty() {
            return Err(SoloSpecError::InvalidInput("adapter logits must not be empty".into()));
        }
        if let Some(b) = bias {
            if b.len() != logits.len() {
                return Err(SoloSpecError::InvalidInput(format!(
                    "adapter bias has {} entries for {} logits", b.len(), logits.len())));
            }
        }
        let mut allowed = vec![false; logits.len()];
        let mut max = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            let z = v + bias.map_or(0.0, |b| b[i]);
            if !z.is_finite() { continue; }
            if mask_token == Some(i as u32) || eos.contains(&(i as u32)) { continue; }
            allowed[i] = true;
            if z > max { max = z; }
        }
        if !max.is_finite() {
            self.map.remove(prefix);
            return Ok(0);
        }
        let mut sum = 0f32;
        for (i, &ok) in allowed.iter().enumerate() {
            if ok {
                let z = logits[i] + bias.map_or(0.0, |b| b[i]);
                sum += (z - max).exp();
            }
        }
        if !sum.is_finite() || sum <= 0.0 {
            return Err(SoloSpecError::InvalidInput("adapter logits logsumexp is non-finite".into()));
        }
        let mut order: Vec<(u32, f32)> = allowed.iter().enumerate()
            .filter_map(|(i, &ok)| {
                if !ok { return None; }
                let z = logits[i] + bias.map_or(0.0, |b| b[i]);
                let p = ((z - max).exp() / sum).clamp(f32::MIN_POSITIVE, 1.0);
                Some((i as u32, p))
            })
            .collect();
        order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        order.truncate(top_k.min(order.len()));
        let len = order.len();
        self.insert(prefix, &order);
        Ok(len)
    }

    pub fn insert_logits(&mut self, prefix: &[u32], logits: &[f32], top_k: usize,
                         mask_token: Option<u32>, eos: &[u32]) -> SoloSpecResult<usize> {
        self.insert_logits_with_bias(prefix, logits, None, top_k, mask_token, eos)
    }

    /// Insert an autoregressive/block proposal chain: one candidate per position conditioned on the growing prefix
    /// (`token_probs` are proposal probabilities, missing/zero entries use equal mass 1.0).
    pub fn insert_chain(&mut self, prefix: &[u32], tokens: &[u32], token_probs: &[f32]) -> usize {
        let mut cur = prefix.to_vec();
        let mut inserted = 0usize;
        for (i, &tok) in tokens.iter().enumerate() {
            let p = token_probs.get(i).copied().filter(|p| p.is_finite() && *p > 0.0).unwrap_or(1.0);
            self.insert(&cur, &[(tok, p)]);
            cur.push(tok);
            inserted += 1;
        }
        inserted
    }

    pub fn get(&self, prefix: &[u32]) -> Option<&[(u32, f32)]> { self.map.get(prefix).map(Vec::as_slice) }
    pub fn prefixes(&self) -> impl Iterator<Item = &[u32]> { self.map.keys().map(Vec::as_slice) }
    pub fn len(&self) -> usize { self.map.len() }
    pub fn is_empty(&self) -> bool { self.map.is_empty() }
    pub fn clear(&mut self) { self.map.clear(); }
}

#[derive(Clone, Debug)]
struct ScoredTableSource {
    id: crate::spec_tree::SourceId,
    kind: crate::spec_tree::DraftSourceKind,
    max_candidates: usize,
    table: SoloSpecCandidateTable,
}

impl ScoredTableSource {
    fn new(id: crate::spec_tree::SourceId, kind: crate::spec_tree::DraftSourceKind) -> Self {
        ScoredTableSource { id, kind, max_candidates: usize::MAX, table: SoloSpecCandidateTable::new() }
    }
    fn candidates(&mut self, ctx: &crate::spec_tree::DraftContext<'_>) -> Vec<crate::spec_tree::Candidate> {
        let Some(list) = self.table.get(ctx.prefix) else { return Vec::new() };
        list.iter().take(self.max_candidates)
            .map(|&(token, prob)| crate::spec_tree::Candidate { token, prob, source: self.id })
            .collect()
    }
}

macro_rules! middle_adapter {
    ($name:ident, $kind:expr) => {
        #[derive(Clone, Debug)]
        pub struct $name {
            inner: ScoredTableSource,
        }
        impl $name {
            pub fn new(id: crate::spec_tree::SourceId) -> Self {
                Self { inner: ScoredTableSource::new(id, crate::spec_tree::DraftSourceKind::Middle) }
            }
            pub fn with_max_candidates(mut self, max: usize) -> Self {
                self.inner.max_candidates = max;
                self
            }
            pub fn adapter_kind(&self) -> SoloSpecAdapterKind { $kind }
            pub fn table(&self) -> &SoloSpecCandidateTable { &self.inner.table }
            pub fn table_mut(&mut self) -> &mut SoloSpecCandidateTable { &mut self.inner.table }
            pub fn insert(&mut self, prefix: &[u32], raw: &[(u32, f32)]) { self.inner.table.insert(prefix, raw); }
            pub fn insert_logits(&mut self, prefix: &[u32], logits: &[f32], top_k: usize,
                                 mask_token: Option<u32>, eos: &[u32]) -> SoloSpecResult<usize> {
                self.inner.table.insert_logits(prefix, logits, top_k, mask_token, eos)
            }
            pub fn insert_logits_with_bias(&mut self, prefix: &[u32], logits: &[f32], bias: Option<&[f32]>,
                                           top_k: usize, mask_token: Option<u32>, eos: &[u32]) -> SoloSpecResult<usize> {
                self.inner.table.insert_logits_with_bias(prefix, logits, bias, top_k, mask_token, eos)
            }
            pub fn insert_chain(&mut self, prefix: &[u32], tokens: &[u32], probs: &[f32]) -> usize {
                self.inner.table.insert_chain(prefix, tokens, probs)
            }
            pub fn clear(&mut self) { self.inner.table.clear(); }
            pub fn is_empty(&self) -> bool { self.inner.table.is_empty() }
        }
        impl crate::spec_tree::DraftSource for $name {
            fn id(&self) -> crate::spec_tree::SourceId { self.inner.id }
            fn kind(&self) -> crate::spec_tree::DraftSourceKind { self.inner.kind }
            fn candidates(&mut self, ctx: &crate::spec_tree::DraftContext<'_>) -> Vec<crate::spec_tree::Candidate> {
                self.inner.candidates(ctx)
            }
        }
    };
}

middle_adapter!(SoloSpecMtpAdapter, SoloSpecAdapterKind::Mtp);
middle_adapter!(SoloSpecDFlashAdapter, SoloSpecAdapterKind::DFlash);
middle_adapter!(SoloSpecDSparkAdapter, SoloSpecAdapterKind::DSpark);

/// Unified middle-drafter adapter for TreeGraft `step_graft` integration. Model-side hooks fill the scored candidate
/// table from the existing MTP/EAGLE3 head logits (`SoloSpecMtpAdapter::insert_logits`), DFlash block-diffusion
/// proposal chain (`SoloSpecDFlashAdapter::insert_chain`) or DSpark Markov-corrected logits
/// (`SoloSpecDSparkAdapter::insert_logits_with_bias`); the adapter then implements `DraftSource` for grafting.
#[derive(Clone, Debug)]
pub enum SoloSpecMiddleAdapter {
    Mtp(SoloSpecMtpAdapter),
    DFlash(SoloSpecDFlashAdapter),
    DSpark(SoloSpecDSparkAdapter),
}

impl SoloSpecMiddleAdapter {
    /// Build a middle adapter for MTP/EAGLE3, DFlash or DSpark; `None` for non-middle kinds.
    pub fn new(id: crate::spec_tree::SourceId, kind: SoloSpecAdapterKind) -> Option<Self> {
        match kind {
            SoloSpecAdapterKind::Mtp => Some(SoloSpecMiddleAdapter::Mtp(SoloSpecMtpAdapter::new(id))),
            SoloSpecAdapterKind::DFlash => Some(SoloSpecMiddleAdapter::DFlash(SoloSpecDFlashAdapter::new(id))),
            SoloSpecAdapterKind::DSpark => Some(SoloSpecMiddleAdapter::DSpark(SoloSpecDSparkAdapter::new(id))),
            _ => None,
        }
    }
    pub fn adapter_kind(&self) -> SoloSpecAdapterKind {
        match self {
            SoloSpecMiddleAdapter::Mtp(a) => a.adapter_kind(),
            SoloSpecMiddleAdapter::DFlash(a) => a.adapter_kind(),
            SoloSpecMiddleAdapter::DSpark(a) => a.adapter_kind(),
        }
    }
    pub fn insert_chain(&mut self, prefix: &[u32], tokens: &[u32], probs: &[f32]) -> usize {
        match self {
            SoloSpecMiddleAdapter::Mtp(a) => a.insert_chain(prefix, tokens, probs),
            SoloSpecMiddleAdapter::DFlash(a) => a.insert_chain(prefix, tokens, probs),
            SoloSpecMiddleAdapter::DSpark(a) => a.insert_chain(prefix, tokens, probs),
        }
    }
    pub fn insert_logits(&mut self, prefix: &[u32], logits: &[f32], bias: Option<&[f32]>,
                         top_k: usize, mask_token: Option<u32>, eos: &[u32]) -> SoloSpecResult<usize> {
        match self {
            SoloSpecMiddleAdapter::Mtp(a) => a.insert_logits_with_bias(prefix, logits, bias, top_k, mask_token, eos),
            SoloSpecMiddleAdapter::DFlash(a) => a.insert_logits_with_bias(prefix, logits, bias, top_k, mask_token, eos),
            SoloSpecMiddleAdapter::DSpark(a) => a.insert_logits_with_bias(prefix, logits, bias, top_k, mask_token, eos),
        }
    }
    /// Register plain top-k logits (no bias) for one tree-node prefix.
    pub fn insert_node_logits(&mut self, prefix: &[u32], logits: &[f32], top_k: usize,
                              mask_token: Option<u32>, eos: &[u32]) -> SoloSpecResult<usize> {
        self.insert_logits(prefix, logits, None, top_k, mask_token, eos)
    }
    pub fn insert_node_chain(&mut self, prefix: &[u32], tokens: &[u32], probs: &[f32]) -> usize {
        self.insert_chain(prefix, tokens, probs)
    }
    pub fn clear(&mut self) {
        match self {
            SoloSpecMiddleAdapter::Mtp(a) => a.clear(),
            SoloSpecMiddleAdapter::DFlash(a) => a.clear(),
            SoloSpecMiddleAdapter::DSpark(a) => a.clear(),
        }
    }
    pub fn is_empty(&self) -> bool {
        match self {
            SoloSpecMiddleAdapter::Mtp(a) => a.is_empty(),
            SoloSpecMiddleAdapter::DFlash(a) => a.is_empty(),
            SoloSpecMiddleAdapter::DSpark(a) => a.is_empty(),
        }
    }
}

impl crate::spec_tree::DraftSource for SoloSpecMiddleAdapter {
    fn id(&self) -> crate::spec_tree::SourceId {
        match self {
            SoloSpecMiddleAdapter::Mtp(a) => crate::spec_tree::DraftSource::id(a),
            SoloSpecMiddleAdapter::DFlash(a) => crate::spec_tree::DraftSource::id(a),
            SoloSpecMiddleAdapter::DSpark(a) => crate::spec_tree::DraftSource::id(a),
        }
    }
    fn kind(&self) -> crate::spec_tree::DraftSourceKind { crate::spec_tree::DraftSourceKind::Middle }
    fn candidates(&mut self, ctx: &crate::spec_tree::DraftContext<'_>) -> Vec<crate::spec_tree::Candidate> {
        match self {
            SoloSpecMiddleAdapter::Mtp(a) => crate::spec_tree::DraftSource::candidates(a, ctx),
            SoloSpecMiddleAdapter::DFlash(a) => crate::spec_tree::DraftSource::candidates(a, ctx),
            SoloSpecMiddleAdapter::DSpark(a) => crate::spec_tree::DraftSource::candidates(a, ctx),
        }
    }
}

/// Callable loader hook for model/CLI integration (model.rs is intentionally not edited here):
/// loads the PEFT adapter, LiteTree head and f32 projection scorer from a SoloSpec directory.
pub fn load_solospec_pair_and_scorer_f32(
    root: &Path,
    embedding: &[f32],
    pins: Option<&PinnedHashes>,
) -> SoloSpecResult<(PeftAdapter, LiteTreeHead, LiteTreeScorer)> {
    let (adapter, head) = load_litetree_pair_dir(root, pins)?;
    let vocab = embedding.len() / head.config().d_embed.max(1);
    let scorer = LiteTreeScorer::from_head_and_embedding_f32(&head, embedding, vocab)?;
    Ok((adapter, head, scorer))
}

/// Callable loader hook for a BF16 embedding artifact with optional pinned SHA-256 validation.
pub fn load_solospec_pair_and_scorer_bf16(
    root: &Path,
    embedding_bytes: &[u8],
    shape: &[usize],
    embedding_sha256: Option<&str>,
    pins: Option<&PinnedHashes>,
) -> SoloSpecResult<(PeftAdapter, LiteTreeHead, LiteTreeScorer)> {
    let (adapter, head) = load_litetree_pair_dir(root, pins)?;
    let scorer = LiteTreeScorer::from_head_and_embedding_bf16(&head, embedding_bytes, shape, embedding_sha256)?;
    Ok((adapter, head, scorer))
}

/// Score aligned draft rows and build the best-first SoloSpec tree in one callable hook.
pub fn score_and_build_solospec_tree(
    scorer: &LiteTreeScorer,
    ids: &[u32],
    lp: &[f32],
    root: u32,
    hidden: &[f32],
    live_rows: usize,
    config: TreeBuildConfig,
    mask_token: u32,
) -> SoloSpecResult<SoloSpecTree> {
    let scores = scorer.scores(ids, lp, root, hidden)?;
    build_best_first_tree(ids, scores.as_slice(), root, live_rows, config, mask_token)
}

#[derive(Clone, Copy, Debug)]
struct HeapEntry {
    neg_cum: f64,
    parent: usize,
    rank: usize,
    slot: usize,
    token: u32,
    cum: f64,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.neg_cum
            .total_cmp(&other.neg_cum)
            .then_with(|| self.parent.cmp(&other.parent))
            .then_with(|| self.rank.cmp(&other.rank))
    }
}

pub fn build_best_first_tree(
    ids: &[u32],
    scores: &[f32],
    root_token: u32,
    live_rows: usize,
    config: TreeBuildConfig,
    mask_token: u32,
) -> SoloSpecResult<SoloSpecTree> {
    config.validate(live_rows)?;
    let depth = config.depth;
    let k = config.k;
    let slots = k + 1;
    let expected_ids = depth
        .checked_mul(k)
        .ok_or_else(|| SoloSpecError::InvalidInput("ids size overflow".into()))?;
    let expected_scores = depth
        .checked_mul(slots)
        .and_then(|n| n.checked_mul(k))
        .ok_or_else(|| SoloSpecError::InvalidInput("scores size overflow".into()))?;
    if ids.len() != expected_ids {
        return Err(SoloSpecError::InvalidInput(format!(
            "ids must have {expected_ids} entries (depth * K), got {}",
            ids.len()
        )));
    }
    if scores.len() != expected_scores {
        return Err(SoloSpecError::InvalidInput(format!(
            "scores must have {expected_scores} entries (depth * slots * K), got {}",
            scores.len()
        )));
    }
    for (i, &v) in scores.iter().enumerate() {
        if v.is_nan() || v == f32::INFINITY {
            return Err(SoloSpecError::InvalidInput(format!(
                "score at index {i} is NaN or +infinity"
            )));
        }
    }

    let sorted_rows = live_rows * slots;
    let mut sorted_ranks = vec![0u32; sorted_rows * k];
    let mut sorted_scores = vec![0.0f32; sorted_rows * k];
    for depth_idx in 0..live_rows {
        for slot in 0..slots {
            let base = (depth_idx * slots + slot) * k;
            let mut order: Vec<usize> = (0..k).collect();
            order.sort_by(|&a, &b| {
                scores[base + b]
                    .total_cmp(&scores[base + a])
                    .then_with(|| a.cmp(&b))
            });
            for (rank, &orig) in order.iter().enumerate() {
                sorted_ranks[base + rank] = orig as u32;
                sorted_scores[base + rank] = scores[base + orig];
            }
        }
    }

    let mut tokens = vec![root_token];
    let mut parents: Vec<Option<u32>> = vec![None];
    let mut depths: Vec<u32> = vec![0];
    let mut path_logprobs: Vec<f64> = vec![0.0];
    let mut path_scores: Vec<f64> = vec![1.0];
    let mut heap: BinaryHeap<Reverse<HeapEntry>> = BinaryHeap::new();

    let offer = |heap: &mut BinaryHeap<Reverse<HeapEntry>>,
                 depth_idx: usize,
                 slot: usize,
                 parent: usize,
                 parent_cum: f64| {
        if depth_idx >= live_rows || slot > k {
            return;
        }
        let base = (depth_idx * slots + slot) * k;
        for sorted_rank in 0..k {
            let orig = sorted_ranks[base + sorted_rank] as usize;
            let score = sorted_scores[base + sorted_rank];
            let cum = parent_cum + score as f64;
            let token = ids[depth_idx * k + orig];
            heap.push(Reverse(HeapEntry {
                neg_cum: -cum,
                parent,
                rank: orig,
                slot: orig,
                token,
                cum,
            }));
        }
    };

    offer(&mut heap, 0, k, 0, 0.0);
    while tokens.len() < config.budget {
        let Some(Reverse(entry)) = heap.pop() else {
            break;
        };
        let new_id = tokens.len() as u32;
        let new_depth = depths[entry.parent] + 1;
        tokens.push(entry.token);
        parents.push(Some(entry.parent as u32));
        depths.push(new_depth);
        path_logprobs.push(entry.cum);
        path_scores.push(entry.cum.exp());
        offer(
            &mut heap,
            new_depth as usize,
            entry.slot,
            new_id as usize,
            entry.cum,
        );
    }
    let valid = tokens.len();
    while tokens.len() < config.budget {
        let parent = (tokens.len() - 1) / k;
        tokens.push(mask_token);
        parents.push(Some(parent as u32));
        depths.push(depths[parent] + 1);
        path_logprobs.push(f64::NEG_INFINITY);
        path_scores.push(0.0);
    }
    Ok(SoloSpecTree {
        root_token,
        tokens,
        parents,
        depths,
        path_logprobs,
        path_scores,
        valid,
    })
}

// ---------------------------------------------------------------------------
// Verifier carry and soft-carry embeddings
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct CarryRow {
    pub tokens: Vec<u32>,
    pub probs: Vec<f32>,
}

impl CarryRow {
    pub fn from_topk_logits(
        topk_logits: &[f32],
        topk_ids: &[u32],
        temperature: f32,
        mask_id: u32,
    ) -> SoloSpecResult<Self> {
        if topk_logits.is_empty() {
            return Err(SoloSpecError::InvalidInput(
                "carry top-k selection must not be empty".into(),
            ));
        }
        if topk_logits.len() != topk_ids.len() {
            return Err(SoloSpecError::InvalidInput(format!(
                "carry top-k logits ({}) and ids ({}) have different lengths",
                topk_logits.len(),
                topk_ids.len()
            )));
        }
        for &v in topk_logits {
            if !v.is_finite() {
                return Err(SoloSpecError::InvalidInput(format!(
                    "carry logits must be finite, got {v}"
                )));
            }
        }
        if !temperature.is_finite() {
            return Err(SoloSpecError::InvalidInput(format!(
                "carry temperature must be finite, got {temperature}"
            )));
        }
        let eff_temp = temperature.max(1e-6);
        let max_logit = topk_logits
            .iter()
            .cloned()
            .fold(f32::NEG_INFINITY, f32::max);
        let mut probs = Vec::with_capacity(topk_logits.len());
        let mut sum = 0.0f32;
        for &v in topk_logits {
            let e = ((v - max_logit) / eff_temp).exp();
            probs.push(e);
            sum += e;
        }
        if sum > 0.0 && sum.is_finite() {
            for p in &mut probs {
                *p /= sum;
            }
        } else {
            return Err(SoloSpecError::InvalidInput(
                "carry logits produce a non-finite softmax".into(),
            ));
        }
        Self::from_topk_ids_probs(topk_ids, &probs, mask_id)
    }

    pub fn from_logits(
        logits: &[f32],
        out_k: usize,
        temperature: f32,
        mask_id: u32,
    ) -> SoloSpecResult<Self> {
        if out_k == 0 {
            return Err(SoloSpecError::InvalidInput(
                "carry out_k must be positive".into(),
            ));
        }
        if logits.is_empty() {
            return Err(SoloSpecError::InvalidInput(
                "verifier logits row must not be empty".into(),
            ));
        }
        if out_k > logits.len() {
            return Err(SoloSpecError::InvalidInput(format!(
                "carry out_k {out_k} exceeds vocabulary size {}",
                logits.len()
            )));
        }
        for &v in logits {
            if !v.is_finite() {
                return Err(SoloSpecError::InvalidInput(format!(
                    "verifier logits must be finite, got {v}"
                )));
            }
        }
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|&a, &b| {
            logits[b]
                .total_cmp(&logits[a])
                .then_with(|| a.cmp(&b))
        });
        let selected = &order[..out_k];
        let top_logits: Vec<f32> = selected.iter().map(|&i| logits[i]).collect();
        let top_ids: Vec<u32> = selected.iter().map(|&i| i as u32).collect();
        Self::from_topk_logits(&top_logits, &top_ids, temperature, mask_id)
    }

    pub fn from_topk_ids_probs(
        topk_ids: &[u32],
        topk_probs: &[f32],
        mask_id: u32,
    ) -> SoloSpecResult<Self> {
        if topk_ids.is_empty() {
            return Err(SoloSpecError::InvalidInput(
                "carry top-k selection must not be empty".into(),
            ));
        }
        if topk_ids.len() != topk_probs.len() {
            return Err(SoloSpecError::InvalidInput(format!(
                "carry top-k ids ({}) and probs ({}) have different lengths",
                topk_ids.len(),
                topk_probs.len()
            )));
        }
        let mut probs = Vec::with_capacity(topk_probs.len());
        for &p in topk_probs {
            if !p.is_finite() || p < 0.0 {
                return Err(SoloSpecError::InvalidInput(format!(
                    "carry probabilities must be finite and nonnegative, got {p}"
                )));
            }
            probs.push(p);
        }
        for (id, p) in topk_ids.iter().zip(probs.iter_mut()) {
            if *id == mask_id {
                *p = 0.0;
            }
        }
        let sum: f32 = probs.iter().sum();
        let denom = sum.max(1e-9);
        for p in &mut probs {
            *p /= denom;
        }
        Ok(CarryRow {
            tokens: topk_ids.to_vec(),
            probs,
        })
    }

    pub fn normalized_probs(&self, excluded_token: Option<u32>) -> SoloSpecResult<Vec<f32>> {
        if self.tokens.is_empty() || self.tokens.len() != self.probs.len() {
            return Err(SoloSpecError::InvalidInput(format!(
                "carry row has {} tokens and {} probs",
                self.tokens.len(),
                self.probs.len()
            )));
        }
        let mut weights = Vec::with_capacity(self.probs.len());
        for (&token, &p) in self.tokens.iter().zip(&self.probs) {
            if !p.is_finite() || p < 0.0 {
                return Err(SoloSpecError::InvalidInput(format!(
                    "carry probability for token {token} must be finite and nonnegative"
                )));
            }
            if excluded_token == Some(token) {
                weights.push(0.0f32);
            } else {
                weights.push(p);
            }
        }
        let sum: f32 = weights.iter().sum();
        let denom = sum.max(1e-9);
        for w in &mut weights {
            *w /= denom;
        }
        Ok(weights)
    }

    /// Whether this row carries probability mass on tokens other than `mask_id` after masking. Anchor
    /// rows (`mask_id` with probability 1) return false, so the draft lane falls back to the mask embedding.
    pub fn has_non_mask_mass(&self, mask_id: u32) -> bool {
        self.tokens.iter().zip(&self.probs).any(|(&t, &p)| t != mask_id && p > 0.0)
    }

    pub fn soft_embedding(
        &self,
        embedding: &[f32],
        vocab: usize,
        dim: usize,
        excluded_token: Option<u32>,
        precision: CarryPrecision,
    ) -> SoloSpecResult<Vec<f32>> {
        let expected = vocab
            .checked_mul(dim)
            .ok_or_else(|| SoloSpecError::InvalidInput("embedding size overflow".into()))?;
        if dim == 0 || embedding.len() != expected {
            return Err(SoloSpecError::InvalidInput(format!(
                "embedding has {} values, expected {expected} ({vocab} x {dim})",
                embedding.len()
            )));
        }
        for &t in &self.tokens {
            if t as usize >= vocab {
                return Err(SoloSpecError::InvalidInput(format!(
                    "carry token {t} is outside vocabulary {vocab}"
                )));
            }
        }
        let weights = self.normalized_probs(excluded_token)?;
        let mut out = vec![0.0f32; dim];
        match precision {
            CarryPrecision::F32 => {
                for (&token, &weight) in self.tokens.iter().zip(&weights) {
                    if weight == 0.0 {
                        continue;
                    }
                    let row = &embedding[token as usize * dim..(token as usize + 1) * dim];
                    for d in 0..dim {
                        out[d] += row[d] * weight;
                    }
                }
            }
            CarryPrecision::Bf16 => {
                let mut acc = vec![0.0f32; dim];
                for (&token, &weight) in self.tokens.iter().zip(&weights) {
                    if weight == 0.0 {
                        continue;
                    }
                    let row = &embedding[token as usize * dim..(token as usize + 1) * dim];
                    let w = bf16_round(weight);
                    for d in 0..dim {
                        let term = bf16_round(bf16_round(row[d]) * w);
                        acc[d] = bf16_round(acc[d] + term);
                    }
                }
                out = acc;
            }
        }
        Ok(out)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CarryPrecision {
    F32,
    Bf16,
}

#[derive(Clone, Debug, PartialEq)]
pub struct VerifierCarry {
    rows: Vec<CarryRow>,
}

impl VerifierCarry {
    pub fn from_rows(rows: Vec<CarryRow>) -> SoloSpecResult<Self> {
        if rows.is_empty() {
            return Err(SoloSpecError::InvalidInput(
                "verifier carry must have at least one row".into(),
            ));
        }
        let width = rows[0].tokens.len();
        if width == 0 {
            return Err(SoloSpecError::InvalidInput(
                "verifier carry rows must not be empty".into(),
            ));
        }
        for row in &rows {
            if row.tokens.len() != width || row.probs.len() != width {
                return Err(SoloSpecError::InvalidInput(
                    "verifier carry rows must have identical top-k widths".into(),
                ));
            }
        }
        Ok(VerifierCarry { rows })
    }

    pub fn from_verifier_logits(
        logits: &[f32],
        rows: usize,
        vocab: usize,
        out_k: usize,
        temperature: f32,
        mask_id: u32,
    ) -> SoloSpecResult<Self> {
        if rows == 0 || vocab == 0 {
            return Err(SoloSpecError::InvalidInput(
                "verifier rows and vocabulary must be positive".into(),
            ));
        }
        let expected = rows
            .checked_mul(vocab)
            .ok_or_else(|| SoloSpecError::InvalidInput("logits size overflow".into()))?;
        if logits.len() != expected {
            return Err(SoloSpecError::InvalidInput(format!(
                "verifier logits have {} values, expected {expected} ({rows} x {vocab})",
                logits.len()
            )));
        }
        let mut selected = Vec::with_capacity(rows);
        for r in 0..rows {
            selected.push(CarryRow::from_logits(
                &logits[r * vocab..(r + 1) * vocab],
                out_k,
                temperature,
                mask_id,
            )?);
        }
        let anchor_tokens = vec![mask_id; out_k];
        let mut anchor_probs = vec![0.0f32; out_k];
        anchor_probs[0] = 1.0;
        let mut aligned = Vec::with_capacity(rows);
        aligned.push(CarryRow {
            tokens: anchor_tokens,
            probs: anchor_probs,
        });
        for r in 1..rows {
            aligned.push(selected[r - 1].clone());
        }
        VerifierCarry::from_rows(aligned)
    }

    pub fn rows(&self) -> &[CarryRow] {
        &self.rows
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    pub fn row(&self, idx: usize) -> Option<&CarryRow> {
        self.rows.get(idx)
    }

    pub fn shift_after_accept(
        &self,
        committed: usize,
        bonus: u32,
        mask_id: u32,
    ) -> SoloSpecResult<Self> {
        let rows = self.rows.len();
        let width = self.rows[0].tokens.len();
        let mut out: Vec<CarryRow> = (0..rows)
            .map(|_| {
                let mut tokens = vec![mask_id; width];
                let mut probs = vec![0.0f32; width];
                probs[0] = 1.0;
                tokens[0] = mask_id;
                CarryRow { tokens, probs }
            })
            .collect();
        let keep = rows as isize - committed as isize;
        if keep > 1 {
            let start = committed + 1;
            if start < rows {
                let count = rows - start;
                for offset in 0..count {
                    out[1 + offset] = self.rows[start + offset].clone();
                }
            }
        }
        out[0].tokens[0] = bonus;
        for p in &mut out[0].probs {
            *p = 0.0;
        }
        out[0].probs[0] = 1.0;
        VerifierCarry::from_rows(out)
    }

    pub fn soft_embeddings(
        &self,
        embedding: &[f32],
        vocab: usize,
        dim: usize,
        mask_id: u32,
        precision: CarryPrecision,
    ) -> SoloSpecResult<Vec<f32>> {
        let mut out = Vec::with_capacity(self.rows.len() * dim);
        for row in &self.rows {
            let emb = row.soft_embedding(embedding, vocab, dim, Some(mask_id), precision)?;
            out.extend_from_slice(&emb);
        }
        Ok(out)
    }
}

pub fn soft_carry_embedding_f32(
    embedding: &[f32],
    vocab: usize,
    dim: usize,
    tokens: &[u32],
    probs: &[f32],
    mask_id: u32,
) -> SoloSpecResult<Vec<f32>> {
    let row = CarryRow {
        tokens: tokens.to_vec(),
        probs: probs.to_vec(),
    };
    row.soft_embedding(embedding, vocab, dim, Some(mask_id), CarryPrecision::F32)
}

pub fn soft_carry_embedding_bf16(
    embedding: &[f32],
    vocab: usize,
    dim: usize,
    tokens: &[u32],
    probs: &[f32],
    mask_id: u32,
) -> SoloSpecResult<Vec<f32>> {
    let row = CarryRow {
        tokens: tokens.to_vec(),
        probs: probs.to_vec(),
    };
    row.soft_embedding(embedding, vocab, dim, Some(mask_id), CarryPrecision::Bf16)
}

pub fn soft_carry_embedding_from_bf16_bytes(
    embedding_bytes: &[u8],
    vocab: usize,
    dim: usize,
    tokens: &[u32],
    probs: &[f32],
    mask_id: u32,
    precision: CarryPrecision,
) -> SoloSpecResult<Vec<f32>> {
    let expected = vocab
        .checked_mul(dim)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| SoloSpecError::InvalidInput("embedding size overflow".into()))?;
    if embedding_bytes.len() != expected {
        return Err(SoloSpecError::InvalidInput(format!(
            "BF16 embedding has {} bytes, expected {expected}",
            embedding_bytes.len()
        )));
    }
    let mut embedding = Vec::with_capacity(vocab * dim);
    for c in embedding_bytes.chunks_exact(2) {
        embedding.push(bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32());
    }
    let row = CarryRow {
        tokens: tokens.to_vec(),
        probs: probs.to_vec(),
    };
    row.soft_embedding(&embedding, vocab, dim, Some(mask_id), precision)
}

// ---------------------------------------------------------------------------
// SoloSpec request-control eligibility
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ResponseFormat {
    #[default]
    Text,
    JsonObject,
    JsonSchema,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ToolChoice {
    #[default]
    Auto,
    None,
    Required,
    Specific,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RequestControlState {
    pub logit_bias: BTreeMap<String, f64>,
    pub min_new_tokens: i64,
    pub min_tokens: i64,
    pub presence_penalty: f64,
    pub frequency_penalty: f64,
    pub repetition_penalty: f64,
    pub dry_multiplier: f64,
    pub regex: Option<String>,
    pub ebnf: Option<String>,
    pub json_schema: Option<String>,
    pub structural_tag: Option<String>,
    pub response_format: ResponseFormat,
    pub tool_choice: ToolChoice,
    pub top_k: Option<i64>,
    pub top_p: Option<f64>,
    pub min_p: Option<f64>,
    pub temperature: f64,
    pub vocab_size: Option<usize>,
}

impl RequestControlState {
    pub fn check(&self) -> Result<(), RequestIneligibility> {
        check_solospec_request(self)
    }
}

impl Default for RequestControlState {
    fn default() -> Self {
        RequestControlState {
            logit_bias: BTreeMap::new(),
            min_new_tokens: 0,
            min_tokens: 0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            dry_multiplier: 0.0,
            regex: None,
            ebnf: None,
            json_schema: None,
            structural_tag: None,
            response_format: ResponseFormat::Text,
            tool_choice: ToolChoice::Auto,
            top_k: None,
            top_p: None,
            min_p: None,
            temperature: 1.0,
            vocab_size: Some(QWEN38_VOCAB_SIZE),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IneligibilityReason {
    LogitBias,
    MinNewTokens,
    MinTokens,
    PresencePenalty,
    FrequencyPenalty,
    RepetitionPenalty,
    Dry,
    Regex,
    Ebnf,
    JsonSchema,
    StructuralTag,
    ResponseFormat,
    ToolChoice,
    InvalidTemperature,
    TopKOutOfRange,
    MinPUnsupported,
    TopPOutOfRange,
}

impl IneligibilityReason {
    pub fn code(self) -> &'static str {
        match self {
            IneligibilityReason::LogitBias => "logit_bias",
            IneligibilityReason::MinNewTokens => "min_new_tokens",
            IneligibilityReason::MinTokens => "min_tokens",
            IneligibilityReason::PresencePenalty => "presence_penalty",
            IneligibilityReason::FrequencyPenalty => "frequency_penalty",
            IneligibilityReason::RepetitionPenalty => "repetition_penalty",
            IneligibilityReason::Dry => "dry",
            IneligibilityReason::Regex => "regex",
            IneligibilityReason::Ebnf => "ebnf",
            IneligibilityReason::JsonSchema => "json_schema",
            IneligibilityReason::StructuralTag => "structural_tag",
            IneligibilityReason::ResponseFormat => "response_format",
            IneligibilityReason::ToolChoice => "tool_choice",
            IneligibilityReason::InvalidTemperature => "temperature",
            IneligibilityReason::TopKOutOfRange => "top_k",
            IneligibilityReason::MinPUnsupported => "min_p",
            IneligibilityReason::TopPOutOfRange => "top_p",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestIneligibility {
    pub field: &'static str,
    pub reason: IneligibilityReason,
    pub message: String,
}

impl fmt::Display for RequestIneligibility {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for RequestIneligibility {}

fn reject(field: &'static str, reason: IneligibilityReason, detail: impl AsRef<str>) -> RequestIneligibility {
    RequestIneligibility {
        field,
        reason,
        message: format!("SoloSpec does not support {field}: {}", detail.as_ref()),
    }
}

pub fn check_solospec_request(
    state: &RequestControlState,
) -> Result<(), RequestIneligibility> {
    if !state.logit_bias.is_empty() {
        return Err(reject(
            "logit_bias",
            IneligibilityReason::LogitBias,
            "nonempty logit_bias maps are not supported",
        ));
    }
    if state.min_new_tokens > 0 {
        return Err(reject(
            "min_new_tokens",
            IneligibilityReason::MinNewTokens,
            format!("positive minimum length {}", state.min_new_tokens),
        ));
    }
    if state.min_tokens > 0 {
        return Err(reject(
            "min_tokens",
            IneligibilityReason::MinTokens,
            format!("positive minimum length {}", state.min_tokens),
        ));
    }
    if state.presence_penalty != 0.0 {
        return Err(reject(
            "presence_penalty",
            IneligibilityReason::PresencePenalty,
            format!("presence_penalty must be 0, got {}", state.presence_penalty),
        ));
    }
    if state.frequency_penalty != 0.0 {
        return Err(reject(
            "frequency_penalty",
            IneligibilityReason::FrequencyPenalty,
            format!("frequency_penalty must be 0, got {}", state.frequency_penalty),
        ));
    }
    if state.repetition_penalty != 1.0 {
        return Err(reject(
            "repetition_penalty",
            IneligibilityReason::RepetitionPenalty,
            format!("repetition_penalty must be 1, got {}", state.repetition_penalty),
        ));
    }
    if state.dry_multiplier != 0.0 {
        return Err(reject(
            "dry_multiplier",
            IneligibilityReason::Dry,
            format!("DRY requires dry_multiplier 0, got {}", state.dry_multiplier),
        ));
    }
    if state.regex.is_some() {
        return Err(reject(
            "regex",
            IneligibilityReason::Regex,
            "regex grammars are not supported",
        ));
    }
    if state.ebnf.is_some() {
        return Err(reject(
            "ebnf",
            IneligibilityReason::Ebnf,
            "EBNF grammars are not supported",
        ));
    }
    if state.json_schema.is_some() {
        return Err(reject(
            "json_schema",
            IneligibilityReason::JsonSchema,
            "JSON schema constraints are not supported",
        ));
    }
    if state.structural_tag.is_some() {
        return Err(reject(
            "structural_tag",
            IneligibilityReason::StructuralTag,
            "structural tags are not supported",
        ));
    }
    if state.response_format != ResponseFormat::Text {
        return Err(reject(
            "response_format",
            IneligibilityReason::ResponseFormat,
            "JSON response formats are not supported",
        ));
    }
    if matches!(state.tool_choice, ToolChoice::Required | ToolChoice::Specific) {
        return Err(reject(
            "tool_choice",
            IneligibilityReason::ToolChoice,
            "constrained tool choices are not supported",
        ));
    }
    if !state.temperature.is_finite() || state.temperature < 0.0 {
        return Err(reject(
            "temperature",
            IneligibilityReason::InvalidTemperature,
            format!("temperature must be a finite nonnegative number, got {}", state.temperature),
        ));
    }
    if state.temperature > 0.0 {
        if let Some(top_k) = state.top_k {
            let valid_full = top_k == -1;
            let valid_range = (1..=64).contains(&top_k);
            let valid_vocab = state
                .vocab_size
                .is_some_and(|v| v > 0 && top_k == v as i64);
            if !(valid_full || valid_range || valid_vocab) {
                return Err(reject(
                    "top_k",
                    IneligibilityReason::TopKOutOfRange,
                    format!(
                        "top_k={top_k} must be in 1..=64, -1 (full vocabulary), or vocab_size"
                    ),
                ));
            }
        }
        if let Some(min_p) = state.min_p {
            if !min_p.is_finite() || min_p < 0.0 || min_p > 1.0 || min_p != 0.0 {
                return Err(reject(
                    "min_p",
                    IneligibilityReason::MinPUnsupported,
                    format!("min_p must be 0, got {min_p}"),
                ));
            }
        }
        if let Some(top_p) = state.top_p {
            if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
                return Err(reject(
                    "top_p",
                    IneligibilityReason::TopPOutOfRange,
                    format!("top_p must be in (0, 1], got {top_p}"),
                ));
            }
        }
    }
    Ok(())
}

pub fn is_solospec_request_eligible(state: &RequestControlState) -> bool {
    check_solospec_request(state).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solospec_sha256_and_module_mapping_smoke() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let mapped = map_peft_module_name("model.layers.2.linear_attn.in_proj_b").unwrap();
        assert_eq!(mapped.gguf_module, "ssm_beta");
        assert_eq!(mapped.gguf_tensor, "blk.2.ssm_beta.weight");
    }

    #[test]
    fn solospec_carry_and_tree_smoke() {
        let row = CarryRow::from_topk_ids_probs(&[3, 4, 5], &[0.6, 0.3, 0.1], 3).unwrap();
        assert_eq!(row.probs[0], 0.0);
        assert!((row.probs[1] - 0.75).abs() < 1e-6);
        let cfg = TreeBuildConfig::new(1, 2, 2);
        let ids = [10u32, 11];
        let scores = [-0.2f32, -0.5, -0.3, -0.4, -1.0, -1.0];
        let tree = build_best_first_tree(&ids, &scores, 7, 1, cfg, 9).unwrap();
        assert_eq!(tree.tokens(), &[7, 10]);
    }

    #[test]
    fn solospec_request_eligibility_smoke() {
        let mut state = RequestControlState::default();
        assert!(state.check().is_ok());
        state.top_k = Some(65);
        assert_eq!(
            state.check().unwrap_err().reason,
            IneligibilityReason::TopKOutOfRange
        );
        state.top_k = Some(64);
        state.min_p = Some(0.5);
        assert_eq!(
            state.check().unwrap_err().reason,
            IneligibilityReason::MinPUnsupported
        );
    }
}

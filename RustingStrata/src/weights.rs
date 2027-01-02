//! Named tensor views over the mmapped GGUF, page cache advice for them, and a reference parallel matvec.

use crate::config::ModelConfig;
use crate::gguf::Gguf;
use crate::quant::{GgmlType, dequant_row};
use anyhow::Context;
use rayon::prelude::*;
use std::collections::HashMap;

#[derive(Clone, Copy)]
pub struct Tensor<'a> {
    pub ty: GgmlType,
    /// Elements per row (GGUF dims[0]).
    pub cols: usize,
    /// Product of the remaining dims; for 3-D expert tensors this is out_rows * n_expert.
    pub rows: usize,
    pub data: &'a [u8],
    /// Optional per-tensor post-dequant multiplier (e.g. NVFP4 `<stem>.scale` F32 scalar, else `1.0`).
    pub scale: f32,
}

impl<'a> Tensor<'a> {
    pub fn row_bytes(&self) -> usize { self.ty.row_bytes(self.cols as u64) }

    pub fn row(&self, r: usize, out: &mut [f32]) {
        let rb = self.row_bytes();
        self.row_of(&self.data[r * rb..(r + 1) * rb], out);
    }

    /// A row of this tensor from `bytes`, its bytes read elsewhere (`DirectRows`).
    pub fn row_of(&self, bytes: &[u8], out: &mut [f32]) {
        dequant_row(self.ty, bytes, out);
        if self.scale != 1.0 {
            for v in out.iter_mut() { *v *= self.scale; }
        }
    }

    /// Borrow the native F32 values when the mapped tensor needs no conversion.
    pub(crate) fn as_f32(&self) -> Option<&'a [f32]> {
        if self.ty != GgmlType::F32 || self.scale != 1.0 || !cfg!(target_endian = "little") { return None; }
        // Safety: every bit pattern is a valid f32 and align_to checks the alignment of the middle slice.
        let (prefix, values, _) = unsafe { self.data.align_to::<f32>() };
        if !prefix.is_empty() { return None; }
        values.get(..self.rows.checked_mul(self.cols)?)
    }

    /// y[r] = row_r · x for all rows.
    pub fn matvec(&self, x: &[f32], y: &mut [f32]) {
        self.matvec_with(x, y, |w, x| w.iter().zip(x).map(|(a, b)| a * b).sum());
    }

    /// Canonical BF16 matvec (EXACTNESS.md §2.6): BF16-rounded `x`, 32-lane tree per row,
    /// `scale` applied after the tree — bit-identical to the KLSB exact matvec over the same
    /// BF16 values. Panics unless the tensor is native BF16.
    pub fn matvec_canonical_bf16(&self, x: &[f32], y: &mut [f32]) {
        assert_eq!(self.ty, GgmlType::BF16, "canonical BF16 matvec requires a BF16 tensor");
        crate::klsb::bf16_canonical_matvec(self.data, self.rows, self.cols, x, self.scale, y);
    }

    fn matvec_with(&self, x: &[f32], y: &mut [f32], dot: fn(&[f32], &[f32]) -> f32) {
        assert_eq!((x.len(), y.len()), (self.cols, self.rows));
        if let Some(w) = self.as_f32() {
            return y.par_chunks_mut(16).enumerate().for_each(|(ci, ys)| {
                for (k, yv) in ys.iter_mut().enumerate() {
                    let r = ci * 16 + k;
                    *yv = dot(&w[r * self.cols..(r + 1) * self.cols], x);
                }
            });
        }
        y.par_chunks_mut(16).enumerate().for_each_init(|| vec![0f32; self.cols], |buf, (ci, ys)| {
            for (k, yv) in ys.iter_mut().enumerate() {
                self.row(ci * 16 + k, buf);
                *yv = dot(buf, x);
            }
        });
    }

    /// out[t][r] = row_r · x[t] for all rows and tokens. `x` is `n_tokens * cols`, `out` is `n_tokens * rows`.
    pub fn matmul(&self, x: &[f32], n_tokens: usize, out: &mut [f32]) {
        assert_eq!((x.len(), out.len()), (n_tokens * self.cols, n_tokens * self.rows));
        if n_tokens <= 1 {
            if n_tokens == 1 {
                self.matvec_with(x, out, dot);
            }
            return;
        }
        // Row-outer: each weight row is decoded once, whatever n_tokens is. Blocks of rows that fit the L2 cache stay
        // there while every token passes over them.
        let block = (1 << 16) / self.cols.max(1) + 1;
        let mut by_row = vec![0f32; out.len()];
        by_row.par_chunks_mut(block * n_tokens).enumerate().for_each_init(|| vec![0f32; block * self.cols], |buf, (b, ys)| {
            let nr = ys.len() / n_tokens;
            for (r, w) in buf.chunks_exact_mut(self.cols).take(nr).enumerate() { self.row(b * block + r, w); }
            for (t, xt) in x.chunks_exact(self.cols).enumerate() {
                for (r, w) in buf.chunks_exact(self.cols).take(nr).enumerate() { ys[r * n_tokens + t] = dot(w, xt); }
            }
        });
        out.par_chunks_mut(self.rows).enumerate().for_each(|(t, ys)| {
            for (r, yv) in ys.iter_mut().enumerate() { *yv = by_row[r * n_tokens + t]; }
        });
    }

    /// `matmul` through the register-blocked `sgemm_nt` for 8 or more tokens (vision encoder on the CPU). It sums in
    /// another order than `dot`, so the text model keeps `matmul`.
    pub fn matmul_tiled(&self, x: &[f32], n_tokens: usize, out: &mut [f32]) {
        assert_eq!((x.len(), out.len()), (n_tokens * self.cols, n_tokens * self.rows));
        if n_tokens < 8 { return self.matmul(x, n_tokens, out); }
        let n_threads = rayon::current_num_threads().max(1);
        // Strip-mine weight rows so the decoded f32 band fits comfortably in L3 (~8-16 MB).
        let r_band = ((4 << 20) / self.cols.max(1)).clamp(64, 1024);
        let t_blk = (n_tokens.div_ceil(n_threads * 4)).clamp(16, 64);
        let mut wf = vec![0f32; r_band.min(self.rows) * self.cols];
        for r0 in (0..self.rows).step_by(r_band) {
            let nr = (self.rows - r0).min(r_band);
            let w_slice = &mut wf[..nr * self.cols];
            w_slice.par_chunks_mut(self.cols).enumerate().for_each(|(r, dst)| self.row(r0 + r, dst));
            out.par_chunks_mut(t_blk * self.rows).enumerate().for_each(|(bi, out_blk)| {
                let t0 = bi * t_blk;
                let mt = out_blk.len() / self.rows;
                let x_blk = &x[t0 * self.cols..(t0 + mt) * self.cols];
                // Tile `w` rows in L2-resident chunks of 64.
                for rb in (0..nr).step_by(64) {
                    let nb = (nr - rb).min(64);
                    sgemm_nt(
                        x_blk,
                        &w_slice[rb * self.cols..(rb + nb) * self.cols],
                        &mut out_blk[r0 + rb..],
                        mt,
                        nb,
                        self.cols,
                        self.rows,
                        1.0,
                    );
                }
            });
        }
    }

    /// Rows belonging to expert `e` of an [cols, out, n_expert] tensor.
    pub fn expert(&self, e: usize, n_expert: usize) -> Tensor<'a> {
        let rows = self.rows / n_expert;
        let rb = self.row_bytes();
        Tensor { rows, data: &self.data[e * rows * rb..(e + 1) * rows * rb], ..*self }
    }

    pub fn to_f32(&self) -> Vec<f32> {
        let mut v = vec![0f32; self.rows * self.cols];
        for (r, out) in v.chunks_exact_mut(self.cols).enumerate() { self.row(r, out); }
        v
    }
}

pub struct Weights<'a> {
    pub g: &'a Gguf,
    pub aux_g: Option<&'a Gguf>,
    aliases: &'static [(&'static str, &'static str)],
    phys_layer: Vec<usize>,
    /// Loader-owned overrides: synthesized `ssm_beta`/`ssm_alpha` and LoRA-baked tensors.
    pub built: HashMap<String, Tensor<'a>>,
    /// Heap storage the baked tensors in `built` point into. Kept beside `built` so a reload frees it instead of
    /// leaking the F32 copy; `built` is cleared before `baked` so no tensor outlives its bytes.
    baked: HashMap<String, Box<[u8]>>,
    pub lora_baked: std::collections::HashSet<String>,
    /// Heap storage of the PTQ1_0 tensors `repack_ptq1_0` put in `built`. Declared after `built`, so it is dropped
    /// after the tensors that point into it, and `clear_baked` does not touch it.
    repacked: Vec<Box<[u8]>>,
    /// Bytes leaked into process-lifetime heap slices (the ssm beta/alpha
    /// re-splits in `new_with_aux`): never freed, so they stay charged in
    /// `heap_owned_bytes` for the process lifetime.
    leaked_bytes: usize,
}

impl<'a> Weights<'a> {
    pub fn new(g: &'a Gguf) -> anyhow::Result<Weights<'a>> {
        Self::new_with_aux(g, None)
    }

    pub fn new_with_aux(g: &'a Gguf, aux_g: Option<&'a Gguf>) -> anyhow::Result<Weights<'a>> {
        let c = ModelConfig::from_gguf(g)?;
        let mut w = Weights {
            g,
            aux_g,
            aliases: c.aliases,
            phys_layer: c.phys_layer.clone(),
            built: HashMap::new(),
            baked: HashMap::new(),
            lora_baked: std::collections::HashSet::new(),
            repacked: Vec::new(),
            leaked_bytes: 0,
        };
        // llama.cpp src/models/qwen3next.cpp: per key head group, r = nv / nk beta rows, then r alpha rows.
        for il in 0..c.n_layer {
            let p = c.phys_layer.get(il).copied().unwrap_or(il);
            if p != il { continue; }
            let leak = |v: Vec<u8>| -> &'a [u8] { Box::leak(v.into_boxed_slice()) };
            if let Ok(qkvg) = w.layer(il, "attn_qkv_gate.weight") {
                let channels = c.ssm_d_inner + 2 * c.ssm_n_group * c.ssm_d_state;
                let rb = qkvg.row_bytes();
                anyhow::ensure!(qkvg.rows == channels + c.ssm_d_inner,
                    "blk.{il}.attn_qkv_gate: {} rows, expected {}", qkvg.rows, channels + c.ssm_d_inner);
                let split_at = channels * rb;
                w.built.insert(format!("blk.{il}.attn_qkv.weight"), Tensor { rows: channels, data: &qkvg.data[..split_at], ..qkvg });
                w.built.insert(format!("blk.{il}.attn_gate.weight"), Tensor { rows: c.ssm_d_inner, data: &qkvg.data[split_at..], ..qkvg });
            }
            if let Ok(ba) = w.layer(il, "ssm_beta_alpha.weight") {
                let (nv, rb) = (c.ssm_dt_rank, ba.row_bytes());
                anyhow::ensure!(nv > 0 && ba.rows == 2 * nv, "blk.{il}.ssm_beta_alpha: {} rows for {nv}", ba.rows);
                let split_at = nv * rb;
                let half = Tensor { rows: nv, ..ba };
                w.built.insert(format!("blk.{il}.ssm_beta.weight"), Tensor { data: &ba.data[..split_at], ..half });
                w.built.insert(format!("blk.{il}.ssm_alpha.weight"), Tensor { data: &ba.data[split_at..], ..half });
            }
            let Ok(ba) = w.layer(il, "ssm_ba.weight") else { continue };
            let (nk, nv, rb) = (c.ssm_n_group, c.ssm_dt_rank, ba.row_bytes());
            anyhow::ensure!(nk > 0 && nv > 0 && nv % nk == 0 && ba.rows == 2 * nv && ba.data.len() == ba.rows * rb,
                "blk.{il}.ssm_ba: {} rows, {} bytes for group_count {nk}, time_step_rank {nv}", ba.rows, ba.data.len());
            let r = nv / nk;
            let (mut b, mut a) = (Vec::with_capacity(ba.data.len() / 2), Vec::with_capacity(ba.data.len() / 2));
            for grp in ba.data.chunks_exact(2 * r * rb) {
                b.extend_from_slice(&grp[..r * rb]);
                a.extend_from_slice(&grp[r * rb..]);
            }
            // ponytail: leaked, a few KB per layer per load; own the bytes in Weights if one process loads many models.
            // The leaked bytes are heap-owned anon RAM for the process lifetime:
            // charge them in heap_owned_bytes (wave 3) instead of the split-view
            // lengths ram_estimate used to sum over `built`.
            let leaked = b.len() + a.len();
            w.leaked_bytes += leaked;
            let half = Tensor { rows: ba.rows / 2, ..ba };
            w.built.insert(format!("blk.{il}.ssm_beta.weight"), Tensor { data: leak(b), ..half });
            w.built.insert(format!("blk.{il}.ssm_alpha.weight"), Tensor { data: leak(a), ..half });
        }
        // Qwen4 (qwen4exp) converters merge the hyper-connection down and inject matmuls: hc_rank hc_down rows, then
        // hc_n hc_inject rows (llama.cpp src/models/qwen4exp.cpp `create_merged`). The nextn block has them too.
        // A standalone MTP draft GGUF (`--mtp-model`) holds the block in the companion file: the target then has no
        // `nextn_predict_layers`, n_nextn is 0, and blk.{n_layer} still needs the split.
        for il in 0..c.n_layer + c.n_nextn.max(1) {
            for m in ["attn", "ffn"] {
                // Only an absent tensor is skipped (other architectures); a type or shape error stops the load.
                let di = match w.layer(il, &format!("hc_{m}_down_inject.weight")) {
                    Ok(t) => t,
                    Err(e) if e.to_string().starts_with("missing tensor ") => continue,
                    Err(e) => return Err(e),
                };
                anyhow::ensure!(c.hc_n > 0 && di.rows == c.hc_rank + c.hc_n,
                    "blk.{il}.hc_{m}_down_inject: {} rows, expected {}", di.rows, c.hc_rank + c.hc_n);
                let split_at = c.hc_rank * di.row_bytes();
                w.built.insert(format!("blk.{il}.hc_{m}_down.weight"), Tensor { rows: c.hc_rank, data: &di.data[..split_at], ..di });
                w.built.insert(format!("blk.{il}.hc_{m}_inject.weight"), Tensor { rows: c.hc_n, data: &di.data[split_at..], ..di });
            }
        }
        // Standalone llama.cpp DFlash / DFlash2 GGUF (`general.architecture = "dflash"` with unprefixed tensors).
        if let Some(ag) = aux_g.filter(|ag| {
            !ag.tensors.contains_key("dflash.fc.weight")
                && ag.meta.get("general.architecture").and_then(|v| v.as_str()) == Some("dflash")
        }) {
            for (name, t) in &ag.tensors {
                let Ok(ty) = GgmlType::from_u32(t.ty) else { continue };
                let dst = match name.as_str() {
                    "fc.weight" => "dflash.fc.weight".to_string(),
                    "enc.output_norm.weight" => "dflash.hidden_norm.weight".to_string(),
                    "output_norm.weight" => "dflash.norm.weight".to_string(),
                    "markov_w1.weight" => "dflash.markov_w1.weight".to_string(),
                    "markov_w2.weight" => "dflash.markov_w2.weight".to_string(),
                    "conf_proj.weight" => "dflash.conf_proj.weight".to_string(),
                    "conf_proj.bias" => "dflash.conf_proj.bias".to_string(),
                    "selector_hidden.weight" => "dflash.selector.hidden_proj.weight".to_string(),
                    "selector_predecessor.weight" => "dflash.selector.pred_codebook.weight".to_string(),
                    "selector_successor.weight" => "dflash.selector.succ_codebook.weight".to_string(),
                    _ if name.starts_with("blk.") => {
                        if let Some(s) = name.strip_suffix("_base") {
                            format!("dflash.{}_base.weight", s.replace(".ffn_conv", ".mlp_conv"))
                        } else if let Some(rest) = name.strip_prefix("blk.") {
                            format!("dflash.blk.{}", rest.replace(".ffn_conv", ".mlp_conv"))
                        } else {
                            continue;
                        }
                    }
                    _ => continue,
                };
                let Some(&cols) = t.dims.first() else { continue };
                w.built.insert(dst, Tensor {
                    ty,
                    cols: cols as usize,
                    rows: t.dims[1..].iter().product::<u64>() as usize,
                    data: ag.bytes(t),
                    scale: 1.0,
                });
            }
        }
        // Standalone EAGLE3 draft GGUF: remap layer-0 draft weights onto blk.{n_layer}.* so they never shadow layer 0.
        if let Some(ag) = aux_g.filter(|ag| {
            ag.tensors.contains_key("fc.weight")
                && ag.meta.get("general.architecture").and_then(|v| v.as_str()) != Some("dflash")
        }) {
            let nl = c.n_layer;
            for (name, t) in &ag.tensors {
                if matches!(name.as_str(), "d2t" | "t2d" | "token_embd.weight") { continue; }
                let Ok(ty) = GgmlType::from_u32(t.ty) else { continue };
                let dst = match name.as_str() {
                    "fc.weight" => format!("blk.{nl}.eagle3.fc.weight"),
                    "output.weight" => format!("blk.{nl}.eagle3.output.weight"),
                    "output_norm.weight" => format!("blk.{nl}.nextn.shared_head_norm.weight"),
                    "blk.0.attn_norm.weight" => format!("blk.{nl}.nextn.enorm.weight"),
                    "blk.0.attn_norm_2.weight" => format!("blk.{nl}.nextn.hnorm.weight"),
                    "blk.0.ffn_norm.weight" => format!("blk.{nl}.post_attention_norm.weight"),
                    _ if name.starts_with("blk.0.") => format!("blk.{nl}.{}", &name["blk.0.".len()..]),
                    _ => continue,
                };
                w.built.insert(dst, Tensor {
                    ty,
                    cols: t.dims[0] as usize,
                    rows: t.dims[1..].iter().product::<u64>() as usize,
                    data: ag.bytes(t),
                    scale: 1.0,
                });
            }
        }
        Ok(w)
    }

    /// `name` with the architecture's alias for a canonical suffix tried second.
    pub fn get(&self, name: &str) -> anyhow::Result<Tensor<'a>> {
        if let Some(t) = self.built.get(name) { return Ok(*t); }
        let find_t = |g: &'a Gguf| -> Option<(&'a crate::gguf::TensorInfo, &'a Gguf)> {
            if let Some(t) = g.tensors.get(name) {
                return Some((t, g));
            }
            if let Some(t) = self.aliases.iter().find_map(|&(c, a)| g.tensors.get(&format!("{}{a}", name.strip_suffix(c)?))) {
                return Some((t, g));
            }
            None
        };
        let (t, owner_g) = find_t(self.g)
            .or_else(|| self.aux_g.and_then(find_t))
            .with_context(|| format!("missing tensor {name}"))?;
        let ty = GgmlType::from_u32(t.ty).with_context(|| format!("tensor {name}"))?;
        let scale = t.name.strip_suffix(".weight")
            .and_then(|stem| owner_g.tensors.get(&format!("{stem}.scale")))
            .and_then(|st| {
                if st.ty == 0 && owner_g.bytes(st).len() == 4 {
                    Some(f32::from_le_bytes(owner_g.bytes(st).try_into().unwrap()))
                } else {
                    None
                }
            })
            .unwrap_or(1.0);
        Ok(Tensor {
            ty,
            cols: t.dims[0] as usize,
            rows: t.dims[1..].iter().product::<u64>() as usize,
            data: owner_g.bytes(t),
            scale,
        })
    }

    pub fn layer(&self, il: usize, suffix: &str) -> anyhow::Result<Tensor<'a>> {
        let p = self.phys_layer.get(il).copied().unwrap_or(il);
        if p != il
            && let Ok(t) = self.get(&format!("blk.{il}.{suffix}"))
        {
            return Ok(t);
        }
        self.get(&format!("blk.{p}.{suffix}"))
    }

    /// Every PTQ1_0 tensor but the token embedding (a row lookup, never a matvec) as a PTQ1_0R heap copy for the CPU
    /// integer kernels, which unpack its 2-bit codes with a shift and a mask instead of base-3 arithmetic. The copy is
    /// 34/28 of the file's bytes, read in place of them; the file's pages stay in the page cache, where the kernel can
    /// drop them. Returns the bytes copied.
    pub fn repack_ptq1_0(&mut self) -> usize {
        let mut names: Vec<String> = self.g.tensors.keys().chain(self.built.keys()).cloned().collect();
        names.sort();
        names.dedup();
        let mut total = 0;
        for name in names {
            if name == "token_embd.weight" || self.lora_baked.contains(&name) { continue; }
            let Ok(t) = self.get(&name) else { continue };
            if t.ty != GgmlType::PTQ1_0 || t.data.len() % 28 != 0 { continue; }
            let mut bytes = vec![0u8; t.data.len() / 28 * 34].into_boxed_slice();
            const CHUNK: usize = 28 * 512;
            bytes.par_chunks_mut(CHUNK / 28 * 34).zip(t.data.par_chunks(CHUNK))
                .for_each(|(d, s)| crate::quant::repack_ptq1_0(s, d));
            // `bytes` stays in `self.repacked` until `self` drops, after `built`.
            let data: &'a [u8] = unsafe { std::slice::from_raw_parts(bytes.as_ptr(), bytes.len()) };
            total += bytes.len();
            self.built.insert(name, Tensor { ty: GgmlType::PTQ1R, data, ..t });
            self.repacked.push(bytes);
        }
        total
    }

    /// Refuse files containing quant types this engine does not implement, except in the MTP (nextn) layers, blocks
    /// `n_layer` on: false if one of those has such a type, so that the model loads without MTP.
    /// Drop the LoRA-baked overrides and the heap copies they point into; synthesized `ssm_*` tensors stay.
    pub fn clear_baked(&mut self) {
        for name in std::mem::take(&mut self.lora_baked) {
            self.built.remove(&name);
            if let Some(prefix) = name.strip_suffix(".attn_qkv_gate.weight")
                && let Ok(orig) = self.get(&name)
            {
                self.split_qkv_gate(prefix, orig);
            }
        }
        self.baked.clear();
    }

    /// Heap-owned anon bytes this `Weights` keeps resident (wave 3): the LoRA
    /// F32 storage (`baked`), the PTQ1_0 repacked copies (`repacked`), and the
    /// leaked ssm re-splits. `built` entries are NOT summed: most are split
    /// VIEWS into the mmapped GGUF/aux (attn_qkv/attn_gate, ssm beta/alpha from
    /// `ssm_ba` slices, hc splits, DFlash/EAGLE re-splits) — page-cache bytes
    /// the OS owns, not anon RAM. Counting view lengths (the old
    /// `Model::ram_estimate`) charged mapped bytes as owned anon and starved
    /// the cache budgets that key off it.
    pub fn heap_owned_bytes(&self) -> usize {
        self.baked.values().map(|v| v.len()).sum::<usize>()
            .saturating_add(self.repacked.iter().map(|v| v.len()).sum::<usize>())
            .saturating_add(self.leaked_bytes)
    }

    /// Re-slice a fused `blk.{il}.attn_qkv_gate.weight` view into `attn_qkv` and `attn_gate` (preserving their row split).
    fn split_qkv_gate(&mut self, prefix: &str, qkvg: Tensor<'a>) {
        let qkv_name = format!("{prefix}.attn_qkv.weight");
        let gate_name = format!("{prefix}.attn_gate.weight");
        let (Some(qkv), Some(gate)) = (self.built.get(&qkv_name), self.built.get(&gate_name)) else { return };
        let (qkv_rows, gate_rows) = (qkv.rows, gate.rows);
        if qkvg.rows != qkv_rows + gate_rows { return; }
        let split_at = qkv_rows * qkvg.row_bytes();
        self.built.insert(qkv_name, Tensor { rows: qkv_rows, data: &qkvg.data[..split_at], ..qkvg });
        self.built.insert(gate_name, Tensor { rows: gate_rows, data: &qkvg.data[split_at..], ..qkvg });
    }

    pub fn bake_lora(&mut self, loras: &[crate::model::Lora]) -> anyhow::Result<()> {
        let mut todo = vec![];
        for lora in loras {
            for (name, entry) in &lora.entries {
                if name.ends_with("ffn_down_exps.weight") { continue; }
                if entry.n_expert != 1 {
                    crate::say!("lora: target {name} has {} experts, expected 1; skipping", entry.n_expert);
                    continue;
                }
                let base = match self.get(name) { Ok(t) => t, Err(_) => { crate::say!("lora: target {name} not found, skipping"); continue; } };
                if base.cols != entry.in_dim || base.rows != entry.out_dim {
                    crate::say!("lora: target {name} is {}x{}, adapter is {}x{}; skipping", base.rows, base.cols, entry.out_dim, entry.in_dim);
                    continue;
                }
                todo.push((lora, name, entry));
            }
        }
        // Each target becomes an F32 copy: a dense model with every projection targeted needs 4 bytes a weight
        // (about 100 GB for 27B), which swapped for minutes with no message (issue #142). Refuse that up front.
        let mut names: Vec<&String> = todo.iter().map(|t| t.1).collect();
        names.sort();
        names.dedup();
        let need: u64 = names.iter().map(|n| self.get(n).map_or(0, |t| (t.rows * t.cols * 4) as u64)).sum();
        if let Some(avail) = crate::memory::available_ram() {
            anyhow::ensure!(need < avail, "lora: the adapter targets {} tensors, which take {} MB of host RAM as F32 once \
                applied, and only {} MB is available; use an adapter with fewer targets (for example only attn_output and ffn_down)",
                names.len(), need >> 20, avail >> 20);
        }
        if !names.is_empty() { crate::say!("lora: applying to {} tensors ({} MB as F32)", names.len(), need >> 20); }
        for (lora, name, entry) in todo {
            let base = self.get(name)?;
            let mut w = base.to_f32();
            let (a, b) = (&entry.a[0], &entry.b[0]);
            let (rank, in_dim) = (entry.rank, entry.in_dim);
            let mult = if lora.alpha > 0.0 { lora.scale * lora.alpha / rank as f32 } else { lora.scale };
            // Row o of W += sum over r of (m * B[o][r]) * row r of A: contiguous rows, one output row per task.
            w.par_chunks_mut(in_dim).enumerate().for_each(|(o, row)| {
                for r in 0..rank {
                    let c = mult * b[o * rank + r];
                    for (wv, av) in row.iter_mut().zip(&a[r * in_dim..(r + 1) * in_dim]) { *wv += c * av; }
                }
            });
            self.built.remove(name);
            self.baked.remove(name);
            let bytes: Box<[u8]> = w.iter().flat_map(|f| f.to_le_bytes()).collect();
            // `bytes` lives in `self.baked` until `clear_baked`, which removes the tensor below first.
            let data: &'a [u8] = unsafe { std::slice::from_raw_parts(bytes.as_ptr(), bytes.len()) };
            let t = Tensor { ty: crate::quant::GgmlType::F32, cols: base.cols, rows: base.rows, data, scale: 1.0 };
            self.baked.insert(name.clone(), bytes);
            self.built.insert(name.clone(), t);
            self.lora_baked.insert(name.clone());
            if let Some(prefix) = name.strip_suffix(".attn_qkv_gate.weight") {
                self.split_qkv_gate(prefix, t);
            }
        }
        Ok(())
    }
    pub fn validate(&self, n_layer: usize) -> anyhow::Result<bool> {
        let mut nextn = true;
        let iter = self.g.tensors.values().chain(self.aux_g.into_iter().flat_map(|ag| ag.tensors.values()));
        for t in iter {
            if matches!(t.name.as_str(), "d2t" | "t2d") { continue; }
            if let Err(e) = GgmlType::from_u32(t.ty) {
                let il = t.name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|i| i.parse::<usize>().ok());
                if il.is_some_and(|il| il >= n_layer) { nextn = false; continue; }
                return Err(e).with_context(|| format!("tensor {}", t.name));
            }
        }
        Ok(nextn)
    }
}

#[cfg(target_os = "linux")]
fn madvise(p: usize, n: usize, advice: i32) {
    unsafe extern "C" { fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32; }
    unsafe { madvise(p as *mut _, n, advice) };
}
#[cfg(not(target_os = "linux"))]
fn madvise(_: usize, _: usize, _: i32) {}

/// `STRATA_MLOCK_EXPERTS` set and not "0". Linux only: elsewhere `mlock` is a no-op, and on Windows the expert pages
/// registered with the device then failed their staging copies (CUDA_ERROR_INVALID_VALUE in a long prefill, #263).
pub fn mlock_experts_asked() -> bool {
    std::env::var_os("STRATA_MLOCK_EXPERTS").is_some_and(|v| v != "0")
}
pub fn mlock_experts_on() -> bool { cfg!(target_os = "linux") && mlock_experts_asked() }

/// Pins mapped pages in RAM (`mlock`): the kernel cannot reclaim them, so memory pressure leaves them in place and a
/// prompt that streams them does not fault them back in. Returns 0, or -1 with the errno in
/// `std::io::Error::last_os_error()` (`ENOMEM` when the pages would exceed the `ulimit -l` locked-memory limit). The
/// lock lasts until the process exits or `munlock` releases it. A no-op elsewhere.
#[cfg(target_os = "linux")]
pub fn mlock(p: usize, n: usize) -> i32 {
    unsafe extern "C" { fn mlock(addr: *mut std::ffi::c_void, len: usize) -> i32; }
    unsafe { mlock(p as *mut _, n) }
}
#[cfg(not(target_os = "linux"))]
pub fn mlock(_: usize, _: usize) -> i32 { 0 }

/// Releases an `mlock`.
#[cfg(target_os = "linux")]
pub fn munlock(p: usize, n: usize) {
    unsafe extern "C" { fn munlock(addr: *const std::ffi::c_void, len: usize) -> i32; }
    unsafe { munlock(p as *const _, n); }
}
#[cfg(not(target_os = "linux"))]
pub fn munlock(_: usize, _: usize) {}

/// Windows counts the file pages a process has touched as its memory, so a model on the card looked loaded twice in
/// Task Manager. Emptying the working set after the upload leaves the pages in the file cache; the ones the CPU still
/// reads come back on use (issue #100). Callers must not call this while anonymous process-lifetime arenas (the
/// packed-tier RAM arena, a RAM pin arena) are resident: their dirty private pages would be written to the
/// pagefile and refaulted on next touch (Pass 38).
pub fn trim_working_set() {
    #[cfg(windows)]
    {
        unsafe extern "system" {
            fn GetCurrentProcess() -> isize;
            fn SetProcessWorkingSetSize(p: isize, min: usize, max: usize) -> i32;
        }
        unsafe { SetProcessWorkingSetSize(GetCurrentProcess(), usize::MAX, usize::MAX) };
    }
}

/// Pins the whole process to the given affinity mask (Windows; a no-op reporting false elsewhere).
/// `STRATA_PIN_PCORES` uses this to keep the expert workers off the E-cores: straggler E-threads made the
/// other threads wait at the MoE barrier for up to a third of the decode wall (Execution Pass 4).
pub fn pin_process_affinity(mask: u64) -> bool {
    #[cfg(windows)]
    {
        unsafe extern "system" {
            fn GetCurrentProcess() -> isize;
            fn SetProcessAffinityMask(h: isize, mask: usize) -> i32;
        }
        unsafe { SetProcessAffinityMask(GetCurrentProcess(), mask as usize) != 0 }
    }
    #[cfg(not(windows))]
    {
        let _ = mask;
        false
    }
}

/// Starts reading mapped bytes p..p + n into the page cache without waiting (MADV_WILLNEED).
pub fn will_need(p: usize, n: usize) {
    // Windows has no madvise: PrefetchVirtualMemory (Windows 8+) queues the reads of the whole range at once. Without
    // it the model on a hard disk was read a page fault at a time while it decoded.
    #[cfg(windows)]
    {
        #[repr(C)]
        struct Range { va: usize, n: usize }
        unsafe extern "system" {
            fn GetCurrentProcess() -> isize;
            fn PrefetchVirtualMemory(p: isize, count: usize, ranges: *const Range, flags: u32) -> i32;
        }
        let r = Range { va: p & !4095, n: p + n - (p & !4095) };
        unsafe { PrefetchVirtualMemory(GetCurrentProcess(), 1, &r, 0) };
    }
    // One call reads at most one readahead window and silently skips the rest of its range (16 MB steps on a 4 MB
    // window read 25% of a file). The window is read_ahead_kb, 128 KB unless the system or the file system raised it.
    #[cfg(not(windows))]
    {
        let (mut a, end) = (p & !4095, p + n);
        while a < end {
            let l = (end - a).min(128 << 10);
            madvise(a, l, 3);
            a += l;
        }
    }
}

/// Bytes of the GGUF files this process has mapped now.
static MAPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Bytes of read-only KLSB sidecar mappings currently held by the process.
static SIDECAR_MAPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Explicit footprint registration (wave 3): publishers that know the full
/// attached footprint after sidecar attach + packed-tier init (GGUF + sidecar
/// + tier file) store it here; `mapped_footprint_bytes` takes the max of the live
/// counters and this register, so a decision made after attach/init can never
/// under-count the tier the way map-time-only decisions did.
static FOOTPRINT_REGISTERED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Resident-estimate register (split mapped-vs-resident): a publisher that
/// knows the touched resident set (GGUF dense+embd touched estimate + sidecar
/// fitted/rec estimate + tier + anon caps) stores the TOTAL here via
/// `register_resident_footprint`; when nonzero it replaces the fallback
/// formula in `resident_footprint_bytes` (still floored at GGUF+tier, below).
static RESIDENT_REGISTERED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Sidecar resident-component register: fitted/rec resident estimate for the
/// clean sidecar mmap (publisher at sidecar attach), replacing the VA/16
/// fallback in `sidecar_resident_estimate` when nonzero.
static SIDECAR_RESIDENT_REGISTERED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// PLE-shard resident/mapped component (`--ple` file present): bytes of a PLE
/// file NOT already counted in `MAPPED` (the `take_ple` path unmaps it).
/// Counted in both mapped and resident footprints when a publisher registers
/// it via `register_ple_footprint`; 0 when no PLE shard is present.
static PLE_REGISTERED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Projected clean fill touch (wave 3, load-trim elimination): clean file
/// bytes the load/fill sequence will fault into the working set (GGUF
/// dense + fitted-expert spans, sidecar dense+fitted rec/idx, PLE shard,
/// tier-mmap source spans). Published by `runner` BEFORE fill via
/// `register_fill_projection_clean`; the WS governor sizes its file-page
/// room from it (`memory::effective_file_room`) instead of the legacy fixed
/// 8 GiB, so the quota reserves the projected touch by construction.
/// Kill-switch: `STRATA_NO_FILL_PROJECTION=1` zeroes the getter (legacy
/// fixed room). Never a watchdog override — the floor in `memory` is
/// untouched by this register.
static FILL_PROJECTION_CLEAN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Projected packed-tier cache materialization for the prefill window
/// (wave 4): the tier matrix-cache CAP (`tier_cache_cap`, pin region = 3/4 of
/// it) registered by `packed` at tier open. Distinct matrices first-touched
/// during prefill materialize as dirty anon arcs up to this total on top of
/// the fill working set; booking the whole cap against the headroom at
/// window admission (see `memory::pin_admission_ok`) is what makes cumulative
/// prefill materialization self-limiting instead of crossing the emergency
/// gate one governor-admitted insert at a time. Live cache bytes
/// are already counted once via `MATRIX_CACHE_BYTES` (see `anon_caps_bytes`);
/// this register carries the TOTAL projection, so consumers charge
/// `prefill_pin_remaining_bytes()` (projection minus live), never both.
/// Kill-switch: same `STRATA_NO_FILL_PROJECTION=1` gate as the clean
/// projection (getter returns 0; legacy one-by-one admission applies).
static PREFILL_PROJECTION_PIN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether projected fill accounting is on (default; `STRATA_NO_FILL_PROJECTION=1` disables).
pub fn fill_projection_enabled() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        !std::env::var("STRATA_NO_FILL_PROJECTION").is_ok_and(|v| v.trim() == "1")
    });
    *ON
}

/// `STRATA_BOUNDED_FOOTPRINT=va` restores raw mapped-VA counting for bounded
/// mode / `fits_ram` (kill-switch for the resident estimate below; default ON
/// is the resident estimate). Read once per process.
pub fn bounded_footprint_va() -> bool {
    static VA: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        std::env::var("STRATA_BOUNDED_FOOTPRINT").is_ok_and(|v| v.trim().eq_ignore_ascii_case("va"))
    });
    *VA
}

/// Register the full attached MAPPED footprint (GGUF + sidecar VA + packed tier
/// bytes) for VA-mode `fits_ram`/preload decisions. Call after attach + packed init.
pub fn register_footprint(bytes: u64) {
    FOOTPRINT_REGISTERED.store(bytes, std::sync::atomic::Ordering::Relaxed);
}

/// Register the resident-estimate TOTAL (touched dense+embd + sidecar
/// fitted/rec + tier file if open + anon caps + heap-owned baked/LoRA).
/// CONTRACT: the total EXCLUDES the PLE register (`ple_footprint_bytes`);
/// `resident_footprint_bytes` always adds PLE on top (wave-3 fix: the old
/// `reg.max(GGUF+tier+PLE)` floor silently dropped PLE bytes whenever a
/// publisher total exceeded the floor). Floored at GGUF+tier+PLE.
pub fn register_resident_footprint(bytes: u64) {
    RESIDENT_REGISTERED.store(bytes, std::sync::atomic::Ordering::Relaxed);
}

/// Register the sidecar fitted/rec resident estimate (clean-mmap VA excluded).
pub fn register_sidecar_resident(bytes: u64) {
    SIDECAR_RESIDENT_REGISTERED.store(bytes, std::sync::atomic::Ordering::Relaxed);
}

/// Register a present `--ple` shard's bytes not already in `MAPPED` (store;
/// 0/absent publisher = not counted).
pub fn register_ple_footprint(bytes: u64) {
    PLE_REGISTERED.store(bytes, std::sync::atomic::Ordering::Relaxed);
}

/// PLE-shard bytes registered via `register_ple_footprint` (0 when absent).
pub fn ple_footprint_bytes() -> u64 {
    PLE_REGISTERED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Register the projected clean fill touch (see `FILL_PROJECTION_CLEAN`).
/// Called before fill (and refined before the GPU expert fill); the last
/// registration wins.
pub fn register_fill_projection_clean(bytes: u64) {
    FILL_PROJECTION_CLEAN.store(bytes, std::sync::atomic::Ordering::Relaxed);
}

/// Projected clean bytes fill will fault into the working set; 0 under the
/// `STRATA_NO_FILL_PROJECTION=1` kill-switch (governor then uses its legacy
/// fixed file room).
pub fn fill_projection_clean_bytes() -> u64 {
    if fill_projection_enabled() { FILL_PROJECTION_CLEAN.load(std::sync::atomic::Ordering::Relaxed) } else { 0 }
}

/// Register the projected packed-tier cache materialization cap (see
/// `PREFILL_PROJECTION_PIN`). Called by `packed` at tier open with
/// `tier_cache_cap()`; the last registration wins.
pub fn register_prefill_projection_pin(bytes: u64) {
    PREFILL_PROJECTION_PIN.store(bytes, std::sync::atomic::Ordering::Relaxed);
}

/// Projected packed-tier cache bytes the prefill window can materialize
/// (0 under the kill-switch or before tier open).
pub fn prefill_projection_pin_bytes() -> u64 {
    if fill_projection_enabled() { PREFILL_PROJECTION_PIN.load(std::sync::atomic::Ordering::Relaxed) } else { 0 }
}

/// Projected pin bytes not yet materialized: projection minus LIVE matrix
/// cache bytes (`MATRIX_CACHE_BYTES`, already charged live in the arena
/// terms). Saturates at 0 when live bytes overshoot the soft cap.
pub fn prefill_pin_remaining_bytes() -> u64 {
    pin_remaining(
        prefill_projection_pin_bytes(),
        crate::klsb::packed::MATRIX_CACHE_BYTES.load(std::sync::atomic::Ordering::Relaxed),
    )
}

fn pin_remaining(projected: u64, live: u64) -> u64 {
    projected.saturating_sub(live)
}

/// Raw mapped-VA footprint (legacy): live GGUF + sidecar VA plus the packed-tier
/// file when open (`packed_tier_bytes`: the small 9.5 GiB tier when that file is
/// the open one, 0 when the tier is off), plus any registered PLE shard, floored
/// at any explicit `register_footprint` value.
pub fn mapped_footprint_bytes() -> u64 {
    let live = total_mapped_bytes()
        .saturating_add(crate::klsb::packed_tier_bytes())
        .saturating_add(ple_footprint_bytes());
    live.max(FOOTPRINT_REGISTERED.load(std::sync::atomic::Ordering::Relaxed))
}

/// Sidecar resident estimate: the sidecar is a CLEAN file mmap (51 GiB VA in
/// production) whose untouched pages are OS-evictable page cache, not resident
/// RAM. Only idx+rec spans of dense tensors and fitted/routed experts are
/// touched. Publisher value (`register_sidecar_resident`) when set; fallback
/// calibration is VA/16 (16-of-256 experts' rec+idx equivalent per layer),
/// deliberately conservative against the ~3.5 GiB measured touched set.
pub fn sidecar_resident_estimate() -> u64 {
    let reg = SIDECAR_RESIDENT_REGISTERED.load(std::sync::atomic::Ordering::Relaxed);
    if reg > 0 { return reg; }
    sidecar_mapped_bytes() / 16
}

/// Anonymous-RAM caps charged to the resident estimate: tier/pin/matrix-cache/
/// ring arenas (`klsb::arena_ram_bytes`, minus the tier RAM arena itself — the
/// tier file term already counts those bytes, so counting both would double
/// it) plus the exact KLSB CPU expert-cache capacity plus the live KLSB
/// upload-cache bytes (wave 3: previously governor-only, so the resident
/// estimate undercounted it; counted exactly once here — the governor's
/// separate private-floor charge is a different sum, not this estimate).
/// TL stage arcs are NOT added: they are `Arc` clones of matrix-cache
/// entries already counted via `MATRIX_CACHE_BYTES` inside
/// `arena_ram_bytes` (sole-TL-arc residue after a cache eviction is bounded
/// by the governor's TL charge and is ~0 at load-fill end).
/// Wave 4: the projected-but-not-yet-materialized pin/cache remainder
/// (`prefill_pin_remaining_bytes`) joins here so the resident estimate
/// carries the full cache cap from tier open — live bytes (inside `arena`)
/// plus remainder equals the projection exactly once, mirroring how the
/// exact-cache CAPACITY (not its live bytes) is charged below.
pub fn anon_caps_bytes() -> u64 {
    let arena = crate::klsb::arena_ram_bytes()
        .saturating_sub(crate::klsb::packed::arena_bytes());
    arena.saturating_add(prefill_pin_remaining_bytes())
        .saturating_add(crate::model::klsb_cache_stats().capacity_bytes)
        .saturating_add(crate::memory::upload_cache_bytes())
}

/// Resident footprint estimate (the ONE footprint `fits_ram`, bounded mode and
/// admissions weigh; `STRATA_BOUNDED_FOOTPRINT=va` restores VA instead):
///   resident = GGUF mapped (full file — conservative touched upper bound;
///              publishers with a dense+embd-only estimate register the total
///              via `register_resident_footprint`)
///            + sidecar resident estimate (`sidecar_resident_estimate`)
///            + packed-tier file bytes when open (0 when off)
///            + anon caps (`anon_caps_bytes`)
///            + registered PLE shard bytes
/// Floored at GGUF + tier (+PLE): never below GGUF+tier by construction.
/// PLE is added on BOTH paths: the fallback sum includes it, and the
/// registered-total path adds it on top of the publisher total (publisher
/// totals exclude PLE by contract — see `register_resident_footprint`).
/// Wave-3 verdict: PLE was counted in the fallback path but silently
/// dropped on the registered path whenever `reg > floor`; fixed below.
pub fn resident_footprint_bytes() -> u64 {
    combine_resident(
        RESIDENT_REGISTERED.load(std::sync::atomic::Ordering::Relaxed),
        mapped_bytes(),
        crate::klsb::packed_tier_bytes(),
        ple_footprint_bytes(),
        sidecar_resident_estimate(),
        anon_caps_bytes(),
    )
}

/// Pure resident-total combination (unit-tested): `reg` is the publisher
/// total EXCLUDING PLE (0 = no publisher, use the fallback sum); floored at
/// GGUF+tier+PLE so a publisher can never under-count below that floor.
fn combine_resident(reg: u64, gguf: u64, tier: u64, ple: u64, sidecar: u64, anon: u64) -> u64 {
    let floor = gguf.saturating_add(tier).saturating_add(ple);
    let total = if reg > 0 {
        reg.saturating_add(ple)
    } else {
        gguf.saturating_add(sidecar).saturating_add(tier).saturating_add(anon).saturating_add(ple)
    };
    total.max(floor)
}

#[test]
fn pin_remaining_saturates_at_the_projection() {
    assert_eq!(pin_remaining(600, 0), 600);
    assert_eq!(pin_remaining(600, 250), 350);
    // Live overshoot past the soft cap never underflows the remainder.
    assert_eq!(pin_remaining(600, 700), 0);
    assert_eq!(pin_remaining(0, 0), 0);
}

#[test]
fn combine_resident_counts_ple_on_both_paths() {
    let (gguf, tier, ple, sidecar, anon) = (100, 10, 7, 20, 5);
    // Fallback: every class exactly once.
    assert_eq!(combine_resident(0, gguf, tier, ple, sidecar, anon), 100 + 20 + 10 + 5 + 7);
    // Registered total excludes PLE by contract: PLE still added, once —
    // the pre-fix `reg.max(gguf+tier+ple)` dropped it here (200 > 117).
    assert_eq!(combine_resident(200, gguf, tier, ple, sidecar, anon), 207);
    // Floor still binds a too-small publisher total (PLE inside the floor).
    assert_eq!(combine_resident(50, gguf, tier, ple, sidecar, anon), 117);
}

/// Snapshot of the mapped-vs-resident footprint split, for the harness/logs.
pub struct FootprintCounters {
    pub mapped_va: u64,
    pub resident_est: u64,
    pub gguf_mapped: u64,
    pub sidecar_va: u64,
    pub sidecar_resident: u64,
    pub tier_bytes: u64,
    pub ple_registered: u64,
    pub anon_caps: u64,
    /// Projected clean fill touch registered for the governor (0 = legacy
    /// fixed room / kill-switch off); see `fill_projection_clean_bytes`.
    pub fill_projection_clean: u64,
    /// Projected packed-tier cache cap for the prefill window (0 = tier off /
    /// kill-switch off); see `prefill_projection_pin_bytes`.
    pub prefill_projection_pin: u64,
    pub va_mode: bool,
}

pub fn footprint_counters() -> FootprintCounters {
    FootprintCounters {
        mapped_va: mapped_footprint_bytes(),
        resident_est: resident_footprint_bytes(),
        gguf_mapped: mapped_bytes(),
        sidecar_va: sidecar_mapped_bytes(),
        sidecar_resident: sidecar_resident_estimate(),
        tier_bytes: crate::klsb::packed_tier_bytes(),
        ple_registered: ple_footprint_bytes(),
        anon_caps: anon_caps_bytes(),
        fill_projection_clean: fill_projection_clean_bytes(),
        prefill_projection_pin: prefill_projection_pin_bytes(),
        va_mode: bounded_footprint_va(),
    }
}

/// Single footprint register for fits/preload/bounded decisions: the resident
/// estimate by default (clean sidecar VA excluded — see
/// `resident_footprint_bytes`), raw mapped VA under `STRATA_BOUNDED_FOOTPRINT=va`.
pub fn footprint_bytes() -> u64 {
    if bounded_footprint_va() { mapped_footprint_bytes() } else { resident_footprint_bytes() }
}

fn preload_override() -> Option<bool> {
    match std::env::var("STRATA_PRELOAD").ok().as_deref().map(str::trim) {
        Some("0") => Some(false),
        Some(_) => Some(true),
        None => None,
    }
}

/// Advice for a read-only KLSB sidecar mapping: large-page preference where supported and
/// random-access readahead (records are addressed by block index). Best-effort and a no-op on
/// non-Linux platforms.
pub fn advise_sidecar_mapping(b: &[u8]) {
    register_mapping(b.as_ptr() as usize, b.len());
    #[cfg(target_os = "linux")]
    {
        let a = (b.as_ptr() as usize + 4095) & !4095;
        let e = (b.as_ptr() as usize + b.len()) & !4095;
        if e > a {
            // MADV_HUGEPAGE (14), MADV_RANDOM (1), MADV_DONTDUMP (16) — "sealed" against core dumps.
            madvise(a, e - a, 14);
            madvise(a, e - a, 1);
            madvise(a, e - a, 16);
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = b;
    }
}

/// Count bytes of a mapped KLSB sidecar toward the process RAM policy.
pub fn sidecar_mapped_add(n: usize) {
    SIDECAR_MAPPED.fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
}

/// Remove bytes of an unmapped KLSB sidecar from the RAM policy count.
pub fn sidecar_mapped_sub(n: usize) {
    let n = n as u64;
    let _ = SIDECAR_MAPPED.fetch_update(
        std::sync::atomic::Ordering::Relaxed,
        std::sync::atomic::Ordering::Relaxed,
        |cur| Some(cur.saturating_sub(n)),
    );
}

/// Bytes of read-only KLSB sidecar mappings held now.
pub fn sidecar_mapped_bytes() -> u64 {
    SIDECAR_MAPPED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Cached host RAM budget (total RAM capped by available RAM at first check, read once before model pages load).
pub(crate) fn ram_budget() -> Option<u64> {
    static RAM: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *RAM.get_or_init(|| crate::memory::total_ram().map(|t| crate::memory::available_ram().map_or(t, |a| a.min(t))))
}

/// Bytes of the non-PLE GGUF files this process has mapped now.
pub fn mapped_bytes() -> u64 {
    MAPPED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Bytes of mapped GGUF files plus mapped KLSB sidecars (the total RAM-relevant mapping count).
pub fn total_mapped_bytes() -> u64 {
    mapped_bytes().saturating_add(sidecar_mapped_bytes())
}

/// Whether the mapped model files fit in RAM with 4 GiB to spare: then their pages stay in the page cache (`cold` is
/// a no-op) and `preload` reads them. RAM is the total, or less what other programs hold when that is known (read
/// once: a 22 GB file on a 30 GB desktop with 20 GB available thrashed the page cache when it was preloaded).
/// The footprint is the single register (`footprint_bytes`): the resident estimate (GGUF + sidecar
/// fitted/rec + packed tier if open + anon caps; raw VA under `STRATA_BOUNDED_FOOTPRINT=va`), so
/// decisions made after attach + packed init include the tier. `STRATA_PRELOAD=0`/`1` overrides.
pub fn fits_ram() -> bool {
    match preload_override() {
        Some(v) => v,
        None => ram_budget().is_some_and(|t| footprint_bytes().saturating_add(4 << 30) <= t),
    }
}

/// Fresh preload decision (wave 3): like `fits_ram` but against LIVE available
/// RAM instead of the once-latched budget, so the deferred decisions made
/// after attach + packed init (`spawn_file_preload` via `start_deferred_preload`)
/// see the tier-inclusive footprint and the avail the machine has NOW, not the
/// avail latched at first map-time check. Runtime policy (`cold`, `random_access`)
/// keeps the latched-budget `fits_ram` for stability.
pub fn fits_ram_fresh() -> bool {
    match preload_override() {
        Some(v) => v,
        None => {
            let budget = match (crate::memory::total_ram(), crate::memory::available_ram()) {
                (Some(t), Some(a)) => Some(t.min(a)),
                (Some(t), None) => Some(t),
                _ => ram_budget(),
            };
            budget.is_some_and(|t| footprint_bytes().saturating_add(4 << 30) <= t)
        }
    }
}

/// Whether `path` is on a network file system (SMB, NFS, 9p, Ceph, Gluster or a FUSE mount), from
/// `/proc/self/mountinfo`. `preload` asks for the whole file at once: a server on the network then gets every read
/// together, and they take the link from all other programs (issue #94). So such a file is read when its pages are
/// touched. `STRATA_PRELOAD=1` reads it ahead all the same.
pub fn net_fs(path: &std::path::Path) -> bool {
    if std::env::var_os("STRATA_PRELOAD").is_some() { return false; }
    is_net_fs(path)
}

/// Pure network-filesystem check from `/proc/self/mountinfo`, ignoring `STRATA_PRELOAD`.
pub fn is_net_fs(path: &std::path::Path) -> bool {
    let (Ok(p), Ok(mounts)) = (path.canonicalize(), std::fs::read_to_string("/proc/self/mountinfo")) else { return false };
    net_fs_in(&p, &mounts)
}

/// `net_fs` for the text of a mountinfo file.
fn net_fs_in(p: &std::path::Path, mounts: &str) -> bool {
    fs_type_in(p, mounts).is_some_and(|t| ["cifs", "smb3", "smbfs", "nfs", "nfs4", "9p", "ceph", "glusterfs"].contains(&t) || t.starts_with("fuse."))
}

/// The mountinfo line of `p`'s mount: the longest mount point that is a prefix of `p` decides.
// ponytail: a mount point with a space is written with \040 and does not match, so the mount above it decides.
fn mount_line<'m>(p: &std::path::Path, mounts: &'m str) -> Option<&'m str> {
    mounts.lines().filter_map(|l| Some((l.split_once(" - ")?.0.split(' ').nth(4)?, l)))
        .filter(|(m, _)| p.starts_with(m)).max_by_key(|(m, _)| m.len()).map(|(_, l)| l)
}

/// The file system type of `p` in the text of a mountinfo file.
fn fs_type_in<'m>(p: &std::path::Path, mounts: &'m str) -> Option<&'m str> {
    mount_line(p, mounts)?.split_once(" - ")?.1.split(' ').next()
}

/// `p` is on a btrfs mount with `compress` or `compress-force` (the CachyOS default). A model that does not fit in RAM
/// re-reads expert pages from the drive, and each re-read decompresses: on a 7900 XTX + 9800X3D the CPU worker took
/// 11.6-12.3 ms a token instead of 5.4 on XFS, decode 48-78 tok/s instead of 76-86 (issue #168).
fn btrfs_compressed_in(p: &std::path::Path, mounts: &str) -> bool {
    mount_line(p, mounts).and_then(|l| l.split_once(" - ")).is_some_and(|(_, b)| {
        let mut f = b.split(' ');
        f.next() == Some("btrfs") && f.nth(1).is_some_and(|o| o.split(',').any(|o| o.starts_with("compress")))
    })
}

/// The file has `chattr +m` (no compression) or `+C` (no copy-on-write, which btrfs never compresses) set (issue #177).
#[cfg(target_os = "linux")]
fn uncompressed_file(p: &std::path::Path) -> bool {
    use std::os::fd::AsRawFd;
    unsafe extern "C" { fn ioctl(fd: i32, req: u64, ...) -> i32; }
    const FS_IOC_GETFLAGS: u64 = 0x8008_6601;
    const FS_NOCOMP_FL: u32 = 0x400;
    const FS_NOCOW_FL: u32 = 0x80_0000;
    let Ok(f) = std::fs::File::open(p) else { return false };
    let mut flags = 0u64; // the kernel writes an int; a long-sized buffer is safe either way
    unsafe { ioctl(f.as_raw_fd(), FS_IOC_GETFLAGS, &mut flags) == 0 && flags as u32 & (FS_NOCOMP_FL | FS_NOCOW_FL) != 0 }
}
#[cfg(not(target_os = "linux"))]
fn uncompressed_file(_: &std::path::Path) -> bool { false }

/// Says once when a model that does not fit in RAM is on a compressed btrfs mount (`btrfs_compressed_in`).
pub fn warn_compressed_fs(path: &std::path::Path) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if fits_ram() || ONCE.is_completed() { return; }
    let (Ok(p), Ok(m)) = (path.canonicalize(), std::fs::read_to_string("/proc/self/mountinfo")) else { return };
    if btrfs_compressed_in(&p, &m) && !uncompressed_file(&p) {
        ONCE.call_once(|| crate::say!("note: {} is on a btrfs mount with compression and does not fit in RAM, so reading it from the drive is slow. \
            Copy it into a folder with `chattr +m` or `chattr +C`, or onto another file system.", path.display()));
    }
}

/// Explicit table read-mode policy. `Auto` resolves from environment, file system, RAM fit and
/// platform; the other variants let a caller choose a mode per table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TableReadMode {
    #[default]
    Auto,
    /// Positioned reads through the OS page cache (`pread`/`preadv`).
    Pread,
    /// `O_DIRECT` reads past the page cache (Linux; falls back to [`TableReadMode::Pread`] where unavailable).
    Direct,
    /// The memory-mapped table view.
    Mmap,
}

impl TableReadMode {
    /// Whether this mode is the resolved `O_DIRECT` mode.
    pub fn is_direct(self) -> bool { self == TableReadMode::Direct }

    /// Whether this mode reads through the page cache and may be prewarmed.
    pub fn uses_page_cache(self) -> bool { !self.is_direct() }
}

/// Unified environment configuration for table reads and page-cache prewarm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TableReadConfig {
    /// `STRATA_DIRECT_ROWS`: `Some(true)` forces direct reads, `Some(false)` disables them, and
    /// `None` keeps the default ZFS + model-does-not-fit-RAM policy.
    pub direct_rows: Option<bool>,
    /// `STRATA_PRELOAD_PLE` opt-in (set, non-empty and not `0`).
    pub preload_ple: bool,
}

impl TableReadConfig {
    /// Parse the table-read environment once for a policy resolution.
    pub fn from_env() -> Self {
        Self {
            direct_rows: std::env::var("STRATA_DIRECT_ROWS").ok().map(|v| v != "0"),
            preload_ple: std::env::var_os("STRATA_PRELOAD_PLE")
                .is_some_and(|v| !v.is_empty() && v != "0"),
        }
    }
}

/// Resolved table read mode plus page-cache hint compatibility. Direct reads never request
/// page-cache prewarm, and the PLE preload opt-in is suppressed for a direct table so the two
/// policies cannot fight over the same reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TableReadPolicy {
    /// Mode requested by the caller.
    pub requested: TableReadMode,
    /// Effective mode, never [`TableReadMode::Auto`].
    pub mode: TableReadMode,
    /// Parsed `STRATA_DIRECT_ROWS` override.
    pub direct_rows: Option<bool>,
    /// Effective `STRATA_PRELOAD_PLE` opt-in (false when `mode` is direct).
    pub preload_ple: bool,
    /// Whether page-cache advice/prewarm (`will_need`, `fadvise(WILLNEED)`, PLE preload) is valid.
    pub page_cache_prewarm: bool,
}

impl TableReadPolicy {
    /// Pure policy resolution. `fits_ram` and `is_zfs` are used only for the `Auto` default;
    /// `direct_supported` is whether the platform implements `O_DIRECT` (Linux).
    pub fn resolve(
        requested: TableReadMode,
        config: TableReadConfig,
        fits_ram: bool,
        is_zfs: bool,
        direct_supported: bool,
    ) -> TableReadPolicy {
        let mode = match requested {
            TableReadMode::Auto => match config.direct_rows {
                Some(true) if direct_supported => TableReadMode::Direct,
                Some(_) => TableReadMode::Pread,
                None if direct_supported && !fits_ram && is_zfs => TableReadMode::Direct,
                None => TableReadMode::Pread,
            },
            TableReadMode::Direct if direct_supported => TableReadMode::Direct,
            TableReadMode::Direct => TableReadMode::Pread,
            TableReadMode::Pread => TableReadMode::Pread,
            TableReadMode::Mmap => TableReadMode::Mmap,
        };
        let page_cache_prewarm = mode.uses_page_cache();
        TableReadPolicy {
            requested,
            mode,
            direct_rows: config.direct_rows,
            preload_ple: config.preload_ple && page_cache_prewarm,
            page_cache_prewarm,
        }
    }

    /// Resolve `requested` for a table file at `path` using the current environment.
    pub fn for_path(path: &std::path::Path, requested: TableReadMode) -> TableReadPolicy {
        let config = TableReadConfig::from_env();
        let auto_zfs = requested == TableReadMode::Auto && config.direct_rows.is_none();
        let (fits, zfs) = if auto_zfs {
            let fits = fits_ram();
            let zfs = if fits { false } else { is_zfs_path(path) };
            (fits, zfs)
        } else {
            (false, false)
        };
        Self::resolve(requested, config, fits, zfs, cfg!(target_os = "linux"))
    }

    /// Whether the resolved mode permits page-cache prewarm/advice.
    pub fn prewarm_hint(&self) -> bool { self.page_cache_prewarm }

    /// Whether the effective mode is direct/O_DIRECT.
    pub fn is_direct(&self) -> bool { self.mode == TableReadMode::Direct }

    /// Whether `STRATA_PRELOAD_PLE` remains enabled after direct-mode suppression.
    pub fn preload_ple(&self) -> bool { self.preload_ple }
}

/// The directory mount file system type of `path` is ZFS.
fn is_zfs_path(path: &std::path::Path) -> bool {
    let (Ok(p), Ok(m)) = (path.canonicalize(), std::fs::read_to_string("/proc/self/mountinfo")) else { return false };
    fs_type_in(&p, &m) == Some("zfs")
}

/// Whether `STRATA_PRELOAD_PLE` is opted in, before table-mode suppression.
pub fn preload_ple_asked() -> bool { TableReadConfig::from_env().preload_ple }

/// Best-effort page-cache prewarm of `[offset, offset + len)` of `file` using
/// `posix_fadvise(POSIX_FADV_WILLNEED)` on 64-bit Linux. Safe no-op returning `false` on other
/// platforms, empty ranges, overflow, or advice failure.
pub fn prewarm_file_range(file: &std::fs::File, offset: u64, len: u64) -> bool {
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    {
        use std::os::fd::AsRawFd;
        const POSIX_FADV_WILLNEED: i32 = 3;
        const CHUNK: u64 = 16 << 20;
        unsafe extern "C" {
            fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
        }
        if len == 0 { return false; }
        let Some(end) = offset.checked_add(len) else { return false };
        if end > i64::MAX as u64 { return false; }
        let mut at = offset;
        while at < end {
            let n = (end - at).min(CHUNK);
            let rc = unsafe { posix_fadvise(file.as_raw_fd(), at as i64, n as i64, POSIX_FADV_WILLNEED) };
            if rc != 0 { return false; }
            at += n;
        }
        true
    }
    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    {
        let _ = (file, offset, len);
        false
    }
}

/// Open `path` read-only and prewarm `[offset, offset + len)` into the page cache. Safe no-op
/// returning `false` where file-range advice is unavailable or the file cannot be opened.
pub fn prewarm_path_range(path: &std::path::Path, offset: u64, len: u64) -> bool {
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    {
        if len == 0 { return false; }
        let Ok(f) = std::fs::File::open(path) else { return false };
        prewarm_file_range(&f, offset, len)
    }
    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    {
        let _ = (path, offset, len);
        false
    }
}

/// Policy-aware page-cache prewarm of a mapped range using the existing [`will_need`] advice
/// (`PrefetchVirtualMemory` on Windows, `MADV_WILLNEED` elsewhere). A no-op returning `false`
/// when the policy resolved to direct/O_DIRECT, so direct reads are never mixed with page-cache
/// prewarm assumptions.
pub fn prewarm_mapped_range(b: &[u8], policy: &TableReadPolicy) -> bool {
    if !policy.prewarm_hint() || b.is_empty() { return false; }
    will_need(b.as_ptr() as usize, b.len());
    true
}

/// Policy-aware file-range prewarm (`prewarm_path_range`) that is a safe no-op when the policy
/// resolved to direct/O_DIRECT.
pub fn prewarm_path_for_policy(
    path: &std::path::Path,
    offset: u64,
    len: u64,
    policy: &TableReadPolicy,
) -> bool {
    if !policy.prewarm_hint() || len == 0 { return false; }
    prewarm_path_range(path, offset, len)
}

/// Rows of a mapped table read from its file with `pread` and `O_DIRECT`, past the page cache and the file system's
/// own readahead. On ZFS a page fault in the mapped Flash-Next n-gram table starts ZFS's prefetch (up to 64 MB by
/// default), which no madvise reaches: a few scattered rows a token then read about 40 times the bytes they need
/// (issue #132). `STRATA_DIRECT_ROWS=1` reads this way on any file system, `0` never; by default on ZFS when the model
/// does not fit in RAM (when it fits, the preload keeps the table in the page cache).
// Only Linux opens one (O_DIRECT); elsewhere `open` returns `None`.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub struct DirectRows { f: std::fs::File, at: u64, row: usize }

/// One table-relative range for [`DirectRows::read_many`]. `offset` is relative to the table base
/// passed to [`DirectRows::open`], and exactly `dest.len()` bytes are read into `dest`.
#[derive(Debug)]
pub struct ReadRange<'a> {
    pub offset: u64,
    pub dest: &'a mut [u8],
}

impl<'a> ReadRange<'a> {
    pub fn new(offset: u64, dest: &'a mut [u8]) -> Self { ReadRange { offset, dest } }
}

/// Source of page-aligned windows for batch reads. Unix uses `preadv`; Windows uses positioned
/// `seek_read` in ascending file-offset order (overlapped offset I/O without a shared cursor).
#[cfg(unix)]
fn read_span_at(f: &std::fs::File, offset: u64, buf: &mut [u8]) -> std::io::Result<usize> {
    #[cfg(target_pointer_width = "64")]
    {
        use std::os::unix::io::AsRawFd;
        #[repr(C)]
        struct IoVec { base: *mut std::ffi::c_void, len: usize }
        unsafe extern "C" {
            fn preadv(fd: i32, iov: *const IoVec, iovcnt: i32, offset: i64) -> isize;
        }
        let off = i64::try_from(offset)
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "offset exceeds off_t"))?;
        let len = buf.len().min(isize::MAX as usize);
        if len == 0 { return Ok(0); }
        let iov = IoVec { base: buf.as_mut_ptr().cast(), len };
        loop {
            let n = unsafe { preadv(f.as_raw_fd(), &iov, 1, off) };
            if n >= 0 { return Ok(n as usize); }
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted { continue; }
            return Err(err);
        }
    }
    #[cfg(not(target_pointer_width = "64"))]
    {
        use std::os::unix::fs::FileExt;
        let len = buf.len().min(isize::MAX as usize);
        f.read_at(&mut buf[..len], offset)
    }
}

#[cfg(windows)]
fn read_span_at(f: &std::fs::File, offset: u64, buf: &mut [u8]) -> std::io::Result<usize> {
    use std::os::windows::fs::FileExt;
    let len = buf.len().min(isize::MAX as usize);
    f.seek_read(&mut buf[..len], offset)
}

#[cfg(not(any(unix, windows)))]
fn read_span_at(_: &std::fs::File, _: u64, _: &mut [u8]) -> std::io::Result<usize> {
    Err(std::io::ErrorKind::Unsupported.into())
}

pub(crate) fn read_span_until_required(
    f: &std::fs::File,
    offset: u64,
    buf: &mut [u8],
    required: usize,
) -> std::io::Result<()> {
    if required > buf.len() {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "required bytes exceed span buffer"));
    }
    let mut done = 0usize;
    while done < required {
        let n = read_span_at(f, offset + done as u64, &mut buf[done..])?;
        if n == 0 { return Err(std::io::ErrorKind::UnexpectedEof.into()); }
        done += n;
        if done < required
            && let Ok(md) = f.metadata()
            && md.len() < offset.saturating_add(required as u64)
        {
            // Avoid an unaligned follow-up read on O_DIRECT after a short read at EOF.
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
    }
    Ok(())
}

impl DirectRows {
    /// For the table at byte `at` of `path`, `row` bytes a row.
    pub fn open(path: &std::path::Path, at: u64, row: usize) -> Option<DirectRows> {
        Self::open_with_mode(path, at, row, TableReadMode::Auto)
    }

    /// Open a direct-read table when `mode` resolves to [`TableReadMode::Direct`]. `Auto` uses
    /// the unified [`TableReadPolicy`] (`STRATA_DIRECT_ROWS`, ZFS + RAM fit); an explicit
    /// `Direct` opts this table in regardless of the environment override.
    #[cfg_attr(not(target_os = "linux"), allow(unused_variables))]
    pub fn open_with_mode(
        path: &std::path::Path,
        at: u64,
        row: usize,
        mode: TableReadMode,
    ) -> Option<DirectRows> {
        let policy = TableReadPolicy::for_path(path, mode);
        let requested_direct = match mode {
            TableReadMode::Direct => cfg!(target_os = "linux"),
            TableReadMode::Auto => policy.mode == TableReadMode::Direct,
            TableReadMode::Pread | TableReadMode::Mmap => false,
        };
        if !requested_direct || policy.mode != TableReadMode::Direct { return None; }
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::OpenOptionsExt;
            // O_DIRECT differs between architectures.
            const O_DIRECT: i32 = if cfg!(any(target_arch = "aarch64", target_arch = "arm")) { 0o200000 }
                else if cfg!(any(target_arch = "powerpc", target_arch = "powerpc64")) { 0o400000 } else { 0o40000 };
            match std::fs::OpenOptions::new().read(true).custom_flags(O_DIRECT).open(path) {
                Ok(f) => {
                    crate::say!("reading rows of {} with O_DIRECT (STRATA_DIRECT_ROWS=0 maps them)", path.display());
                    return Some(DirectRows { f, at, row });
                }
                Err(e) => crate::say!("O_DIRECT open of {}: {e}; its rows are read through the map", path.display()),
            }
        }
        None
    }

    /// The bytes of row `r`, read into `buf` (whole 4 KiB pages, as O_DIRECT needs).
    pub fn read<'b>(&self, r: usize, buf: &'b mut Vec<u8>) -> std::io::Result<&'b [u8]> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            const P: u64 = 4096;
            let o = self.at + (r * self.row) as u64;
            let a = o & !(P - 1);
            let (len, start) = ((((o + self.row as u64) + P - 1) & !(P - 1)) - a, (o - a) as usize);
            buf.resize(len as usize + P as usize, 0);
            let s = buf.as_ptr().align_offset(P as usize);
            let w = &mut buf[s..s + len as usize];
            crate::expert_cache::global_pace_consume(w.len() as u64);
            let mut n = 0;
            // The last page of the file reads short; the row is in it.
            while n < start + self.row {
                let k = self.f.read_at(&mut w[n..], a + n as u64)?;
                if k == 0 { return Err(std::io::ErrorKind::UnexpectedEof.into()); }
                n += k;
            }
            Ok(&buf[s + start..s + start + self.row])
        }
        #[cfg(not(unix))]
        { let _ = (r, buf); Err(std::io::ErrorKind::Unsupported.into()) }
    }

    /// Read independent table-relative ranges, coalescing overlapping/adjacent 4 KiB windows
    /// into page-aligned scratch spans and issuing one `preadv` per span on Unix (or positioned
    /// `seek_read` in ascending file-offset order on Windows). Byte-for-byte identical to repeated
    /// [`DirectRows::read`] for the covered ranges, including partial reads, `EINTR`, and
    /// unexpected-EOF errors. Offsets/lengths that overflow the file-offset range return
    /// `InvalidInput` before any I/O.
    pub fn read_many(&self, ranges: &mut [ReadRange<'_>]) -> std::io::Result<()> {
        let mut scratch = Vec::new();
        self.read_many_with_scratch(ranges, &mut scratch)
    }

    /// Like [`DirectRows::read_many`], reusing `scratch` for the page-aligned buffers across calls.
    pub fn read_many_with_scratch(
        &self,
        ranges: &mut [ReadRange<'_>],
        scratch: &mut Vec<u8>,
    ) -> std::io::Result<()> {
        const PAGE: u64 = 4096;
        const PAGESZ: usize = 4096;
        if ranges.is_empty() { return Ok(()); }
        struct Plan { idx: usize, a: u64, end: u64, required_end: u64, start_in: usize, len: usize }
        struct Span { a: u64, end: u64, required: usize, start_idx: usize, end_idx: usize, scratch_off: usize }
        let invalid = |msg: &'static str| std::io::Error::new(std::io::ErrorKind::InvalidInput, msg);
        let mut plans = Vec::with_capacity(ranges.len());
        for (idx, r) in ranges.iter().enumerate() {
            let len = r.dest.len();
            if len == 0 { continue; }
            let len64 = u64::try_from(len).map_err(|_| invalid("range length exceeds u64"))?;
            let off = self.at.checked_add(r.offset).ok_or_else(|| invalid("table offset overflow"))?;
            let end = off.checked_add(len64).ok_or_else(|| invalid("table end overflow"))?;
            if end > i64::MAX as u64 { return Err(invalid("table range exceeds off_t")); }
            let a = off & !(PAGE - 1);
            let end_page = end.checked_add(PAGE - 1).map(|v| v & !(PAGE - 1))
                .ok_or_else(|| invalid("page-rounded range overflow"))?;
            if end_page > i64::MAX as u64 { return Err(invalid("page-rounded range exceeds off_t")); }
            let window = usize::try_from(end_page - a).map_err(|_| invalid("window too large"))?;
            let start_in = usize::try_from(off - a).map_err(|_| invalid("alignment offset too large"))?;
            let need = start_in.checked_add(len).ok_or_else(|| invalid("required bytes overflow"))?;
            if need > window { return Err(invalid("range window too small")); }
            plans.push(Plan { idx, a, end: end_page, required_end: end, start_in, len });
        }
        if plans.is_empty() { return Ok(()); }
        plans.sort_by_key(|p| (p.a, p.end, p.idx));
        let mut spans: Vec<Span> = Vec::new();
        let mut total = 0usize;
        let mut i = 0usize;
        while i < plans.len() {
            let start_idx = i;
            let a = plans[i].a;
            let mut end = plans[i].end;
            let mut required_end = plans[i].required_end;
            i += 1;
            while i < plans.len() && plans[i].a <= end {
                end = end.max(plans[i].end);
                required_end = required_end.max(plans[i].required_end);
                i += 1;
            }
            let span_len = usize::try_from(end - a).map_err(|_| invalid("span too large"))?;
            let required = usize::try_from(required_end - a).map_err(|_| invalid("required span too large"))?;
            let scratch_off = total;
            total = total.checked_add(span_len).ok_or_else(|| invalid("scratch size overflow"))?;
            spans.push(Span { a, end, required, start_idx, end_idx: i, scratch_off });
        }
        let total_alloc = total.checked_add(PAGESZ).ok_or_else(|| invalid("scratch size overflow"))?;
        scratch.clear();
        scratch.resize(total_alloc, 0);
        let mis = (scratch.as_ptr() as usize) & (PAGESZ - 1);
        let align_off = if mis == 0 { 0 } else { PAGESZ - mis };
        let end_align = align_off.checked_add(total).ok_or_else(|| invalid("scratch alignment overflow"))?;
        if end_align > scratch.len() { return Err(invalid("scratch alignment out of bounds")); }
        for span in &spans {
            let span_len = usize::try_from(span.end - span.a).map_err(|_| invalid("span too large"))?;
            let base = align_off + span.scratch_off;
            crate::expert_cache::global_pace_consume(span.required as u64);
            read_span_until_required(&self.f, span.a, &mut scratch[base..base + span_len], span.required)?;
            for p in &plans[span.start_idx..span.end_idx] {
                let rel = usize::try_from(p.a - span.a).map_err(|_| invalid("range offset too large"))?
                    .checked_add(p.start_in).ok_or_else(|| invalid("range offset overflow"))?;
                let end_rel = rel.checked_add(p.len).ok_or_else(|| invalid("range length overflow"))?;
                if end_rel > span_len { return Err(invalid("range outside span")); }
                ranges[p.idx].dest.copy_from_slice(&scratch[base + rel..base + end_rel]);
            }
        }
        Ok(())
    }

    /// Read a list of table-relative `(offset, len)` ranges concatenated into `out`. `out.len()`
    /// must equal the sum of the lengths.
    pub fn read_many_contig(
        &self,
        ranges: &[(u64, usize)],
        out: &mut [u8],
    ) -> std::io::Result<()> {
        let mut scratch = Vec::new();
        self.read_many_contig_with_scratch(ranges, out, &mut scratch)
    }

    /// Like [`DirectRows::read_many_contig`], reusing `scratch` across calls.
    pub fn read_many_contig_with_scratch(
        &self,
        ranges: &[(u64, usize)],
        out: &mut [u8],
        scratch: &mut Vec<u8>,
    ) -> std::io::Result<()> {
        let invalid = |msg: &'static str| std::io::Error::new(std::io::ErrorKind::InvalidInput, msg);
        let total = ranges.iter().try_fold(0usize, |a, &(_, len)| a.checked_add(len))
            .ok_or_else(|| invalid("total range length overflow"))?;
        if total != out.len() { return Err(invalid("output length does not match ranges")); }
        let mut rest = out;
        let mut reqs = Vec::with_capacity(ranges.len());
        for &(offset, len) in ranges {
            let (head, tail) = rest.split_at_mut(len);
            rest = tail;
            reqs.push(ReadRange::new(offset, head));
        }
        self.read_many_with_scratch(&mut reqs, scratch)
    }

    /// Read equal-length table rows by index in one batch, written consecutively into `out`
    /// (`out.len() == rows.len() * self.row`). Rows need not be sorted or unique.
    pub fn read_rows(&self, rows: &[usize], out: &mut [u8]) -> std::io::Result<()> {
        let mut scratch = Vec::new();
        self.read_rows_with_scratch(rows, out, &mut scratch)
    }

    /// Like [`DirectRows::read_rows`], reusing `scratch` across calls.
    pub fn read_rows_with_scratch(
        &self,
        rows: &[usize],
        out: &mut [u8],
        scratch: &mut Vec<u8>,
    ) -> std::io::Result<()> {
        let invalid = |msg: &'static str| std::io::Error::new(std::io::ErrorKind::InvalidInput, msg);
        let total = rows.len().checked_mul(self.row).ok_or_else(|| invalid("row total length overflow"))?;
        if out.len() != total { return Err(invalid("output length does not match rows")); }
        let row64 = u64::try_from(self.row).map_err(|_| invalid("row length exceeds u64"))?;
        let mut ranges = Vec::with_capacity(rows.len());
        for &r in rows {
            let r64 = u64::try_from(r).map_err(|_| invalid("row index exceeds u64"))?;
            let offset = r64.checked_mul(row64).ok_or_else(|| invalid("row offset overflow"))?;
            ranges.push((offset, self.row));
        }
        self.read_many_contig_with_scratch(&ranges, out, scratch)
    }
}

#[test]
fn net_fs_reads_mountinfo() {
    let m = "22 1 8:2 / / rw,relatime shared:1 - ext4 /dev/sda2 rw\n\
             40 22 0:35 / /mnt/nas rw,relatime shared:20 - cifs //nas/models rw,vers=3.1.1\n\
             41 40 8:17 / /mnt/nas/local rw - xfs /dev/sdb1 rw\n\
             42 22 0:40 / /home/u/remote rw,nosuid - fuse.sshfs u@host:/ rw\n\
             43 22 8:33 / /mnt/win rw - fuseblk /dev/sdc1 rw\n";
    let on = |p: &str| net_fs_in(std::path::Path::new(p), m);
    assert!(on("/mnt/nas/a.gguf") && on("/home/u/remote/a.gguf"));
    assert!(!on("/mnt/nas/local/a.gguf") && !on("/mnt/nasty/a.gguf") && !on("/home/u/a.gguf") && !on("/mnt/win/a.gguf"));
}

#[test]
fn btrfs_compression_reads_super_options() {
    let m = "22 1 0:30 /@ / rw,noatime - btrfs /dev/nvme0n1p2 rw,compress=zstd:1,ssd,subvol=/@\n\
             23 22 0:31 /@m /mnt/m rw - btrfs /dev/nvme1n1p1 rw,ssd,subvol=/@m\n\
             24 22 0:32 / /mnt/x rw - xfs /dev/sdb1 rw,compress\n\
             25 22 0:33 /@f /mnt/f rw - btrfs /dev/sdc1 rw,compress-force=zstd\n";
    let on = |p: &str| btrfs_compressed_in(std::path::Path::new(p), m);
    assert!(on("/home/u/a.gguf") && on("/mnt/f/a.gguf"));
    assert!(!on("/mnt/m/a.gguf") && !on("/mnt/x/a.gguf"));
}

#[cfg(test)]
static TABLE_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
struct TableEnvGuard {
    _lock: std::sync::MutexGuard<'static, ()>,
    prev: Vec<(&'static str, Option<std::ffi::OsString>)>,
}

#[cfg(test)]
impl TableEnvGuard {
    fn new(keys: &[&'static str]) -> Self {
        let lock = TABLE_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = keys.iter().map(|&k| (k, std::env::var_os(k))).collect();
        Self { _lock: lock, prev }
    }

    fn set(&self, key: &'static str, value: Option<&str>) {
        // SAFETY: mutation is serialized by TABLE_ENV_LOCK for tests using this guard.
        unsafe {
            match value {
                Some(v) => std::env::set_var(key, v),
                None => std::env::remove_var(key),
            }
        }
    }
}

#[cfg(test)]
impl Drop for TableEnvGuard {
    fn drop(&mut self) {
        for (key, prev) in self.prev.drain(..) {
            // SAFETY: restored while still holding TABLE_ENV_LOCK.
            unsafe {
                match prev {
                    Some(v) => std::env::set_var(key, v),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn direct_rows_read_what_the_file_holds() {
    let path = std::env::temp_dir().join(format!("strata-direct-{}", std::process::id()));
    let bytes: Vec<u8> = (0..19_017u32).map(|i| (i * 7 % 251) as u8).collect();
    std::fs::write(&path, &bytes).unwrap();
    let env = TableEnvGuard::new(&["STRATA_DIRECT_ROWS"]);
    env.set("STRATA_DIRECT_ROWS", Some("1"));
    // A table at an odd offset with rows that cross pages; the last row ends 4 bytes before EOF.
    let (at, row) = (13u64, 1000usize);
    let d = DirectRows::open(&path, at, row);
    drop(env);
    // tmpfs has no O_DIRECT before Linux 6.6; then there is nothing to check.
    if let Some(d) = d {
        let mut buf = Vec::new();
        let rows = [0, 3, 4, 18];
        for &r in &rows {
            let o = at as usize + r * row;
            assert_eq!(d.read(r, &mut buf).unwrap(), &bytes[o..o + row], "row {r}");
        }
        let mut rows_out = vec![0u8; rows.len() * row];
        let mut scratch = Vec::new();
        d.read_rows_with_scratch(&rows, &mut rows_out, &mut scratch).unwrap();
        for (i, &r) in rows.iter().enumerate() {
            let o = at as usize + r * row;
            assert_eq!(&rows_out[i * row..(i + 1) * row], &bytes[o..o + row], "batch row {r}");
        }
        let ranges = [(500u64, 7usize), (0, 1), (999, 2002), (3, 1)];
        let total: usize = ranges.iter().map(|&(_, len)| len).sum();
        let mut out = vec![0u8; total];
        d.read_many_contig_with_scratch(&ranges, &mut out, &mut scratch).unwrap();
        let mut pos = 0;
        for &(off, len) in &ranges {
            let o = at as usize + off as usize;
            assert_eq!(&out[pos..pos + len], &bytes[o..o + len], "range {off}+{len}");
            pos += len;
        }
    }
    std::fs::remove_file(&path).ok();
}

#[cfg(test)]
thread_local! {
    /// `(total_calls, read_calls, started_reads)` recorded by `preload` on the current thread.
    static THREAD_PRELOAD: std::cell::Cell<(usize, usize, usize)> = const { std::cell::Cell::new((0, 0, 0)) };
}

#[cfg(test)]
pub(crate) fn thread_preload_counts() -> (usize, usize, usize) {
    THREAD_PRELOAD.with(std::cell::Cell::get)
}

/// Cancellable handle for a background page-cache preload thread group; dropping cancels non-blockingly.
pub struct PreloadHandle {
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl Drop for PreloadHandle {
    fn drop(&mut self) {
        self.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Decrements `PRELOADING` on drop, ensuring `preloaded()` never gets stuck false on early exit or panic.
pub struct PreloadPermit {
    armed: bool,
}

impl PreloadPermit {
    pub fn acquire() -> Self {
        PRELOADING.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self { armed: true }
    }
}

impl Drop for PreloadPermit {
    fn drop(&mut self) {
        if self.armed {
            PRELOADING.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Worker thread count for file-backed page-cache preloading on Linux.
/// Bounded to 4 by default so synchronous `read_at` saturates NVMe / compressed-FS reads without
/// flooding all `blk_mq` tags and starving foreground startup reads (`token_embd`, GPU upload).
/// `STRATA_PRELOAD_THREADS=<n>` overrides (clamped to `1..=avail`).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn preload_threads_for(avail: usize, env_override: Option<&str>) -> usize {
    let avail = avail.max(1);
    if let Some(n) = env_override.and_then(|s| s.parse::<usize>().ok()).filter(|&n| n > 0) {
        return n.min(avail);
    }
    avail.min(4)
}

/// Initial CPU affinity mask and parallelism captured before `--pin` calls `pin_host()` on the main thread.
/// Without this, `start_deferred_preload()` running after `pin_host()` would see `available_parallelism() == 1`
/// (on non-SMT hosts) and inherit Core 0's single-core affinity mask onto every `strata-preload` worker thread.
#[cfg(target_os = "linux")]
fn initial_preload_affinity() -> &'static (Option<[u64; 16]>, usize) {
    static AFFINITY: std::sync::OnceLock<(Option<[u64; 16]>, usize)> = std::sync::OnceLock::new();
    AFFINITY.get_or_init(|| {
        unsafe extern "C" { fn sched_getaffinity(pid: i32, size: usize, mask: *mut u64) -> i32; }
        let mut set = [0u64; 16];
        let mask = unsafe {
            (sched_getaffinity(0, std::mem::size_of_val(&set), set.as_mut_ptr()) == 0).then_some(set)
        };
        let avail = std::thread::available_parallelism().map_or(1, |k| k.get());
        (mask, avail)
    })
}

#[cfg(target_os = "linux")]
fn restore_preload_affinity(mask: Option<[u64; 16]>) {
    if let Some(set) = mask {
        unsafe extern "C" { fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32; }
        unsafe { sched_setaffinity(0, std::mem::size_of_val(&set), set.as_ptr()); }
    }
}

#[cfg(target_os = "linux")]
pub fn spawn_file_preload(path: std::path::PathBuf, len: usize, permit: Option<PreloadPermit>) -> Option<PreloadHandle> {
    // Deferred decision point (wave 3): re-decide FRESH against live avail and
    // the tier-inclusive footprint. The deferred path reaches here after
    // attach + packed init, where the map-time latched answer is stale.
    if len == 0 || !fits_ram_fresh() {
        return None;
    }
    let permit = permit.unwrap_or_else(PreloadPermit::acquire);
    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let cancel_bg = std::sync::Arc::clone(&cancel);
    let &(affinity_mask, avail) = initial_preload_affinity();
    let env_k = std::env::var("STRATA_PRELOAD_THREADS").ok();
    let k = preload_threads_for(avail, env_k.as_deref());
    let spawn = std::thread::Builder::new().name("strata-preload".into()).spawn(move || {
        use std::os::unix::fs::FileExt;
        let _permit = permit;
        restore_preload_affinity(affinity_mask);
        let Ok(f) = std::fs::File::open(&path) else { return };
        let next = std::sync::atomic::AtomicUsize::new(0);
        let piece = 2usize << 20;
        let buf_len = (1usize << 20).min(len.max(4096));
        std::thread::scope(|s| {
            for _ in 0..k {
                let f = &f;
                let next = &next;
                let cancel_bg = &cancel_bg;
                s.spawn(move || {
                    let mut buf = vec![0u8; buf_len];
                    while !cancel_bg.load(std::sync::atomic::Ordering::Relaxed) {
                        let start = next.fetch_add(piece, std::sync::atomic::Ordering::Relaxed);
                        if start >= len {
                            break;
                        }
                        let mut off = start;
                        let end = (start + piece).min(len);
                        while off < end && !cancel_bg.load(std::sync::atomic::Ordering::Relaxed) {
                            let take = (end - off).min(buf.len());
                            crate::expert_cache::global_pace_consume(take as u64);
                            match f.read_at(&mut buf[..take], off as u64) {
                                Ok(0) | Err(_) => return,
                                Ok(got) => off += got,
                            }
                        }
                    }
                });
            }
        });
    });
    match spawn {
        Ok(_) => {
            #[cfg(test)]
            THREAD_PRELOAD.with(|c| {
                let (total, reads, starts) = c.get();
                c.set((total, reads, starts + 1));
            });
            Some(PreloadHandle { cancel })
        }
        Err(_) => None,
    }
}

/// Counts a newly mapped model file and, when `read` is set and the files fit in RAM (`fits_ram`), warms it into
/// the page cache in the background without starving foreground NVMe reads (Linux uses bounded synchronous `read_at`
/// instead of `N_cpu` async `MADV_WILLNEED` threads; other platforms fall back to `will_need`).
pub fn preload_file(b: &[u8], path: &std::path::Path, read: bool) -> Option<PreloadHandle> {
    #[cfg(target_os = "linux")]
    {
        // Snapshot the unpinned affinity mask before `--pin` later restricts the main thread to Core 0.
        let _ = initial_preload_affinity();
        #[cfg(test)]
        THREAD_PRELOAD.with(|c| {
            let (total, reads, starts) = c.get();
            c.set((total + 1, reads + usize::from(read), starts));
        });
        MAPPED.fetch_add(b.len() as u64, std::sync::atomic::Ordering::Relaxed);
        register_mapping(b.as_ptr() as usize, b.len());
        // spawn_file_preload re-decides fresh (tier-inclusive footprint, live
        // avail); gating here on the latched answer would only lose the
        // deferred recovery when avail improves after map time.
        if read {
            return spawn_file_preload(path.to_path_buf(), b.len(), None);
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        preload(b, read);
        None
    }
}

/// Counts a newly mapped model file; with `read`, when the files fit in RAM (`fits_ram`), a background thread starts
/// reading it into the page cache, so experts that run on the CPU do not wait for the drive on their first use
/// (issue #49).
pub fn preload(b: &[u8], read: bool) {
    #[cfg(test)]
    THREAD_PRELOAD.with(|c| {
        let (total, reads, starts) = c.get();
        c.set((total + 1, reads + usize::from(read), starts));
    });
    MAPPED.fetch_add(b.len() as u64, std::sync::atomic::Ordering::Relaxed);
    let (p, n) = (b.as_ptr() as usize, b.len());
    register_mapping(p, n);
    // The thread holds no borrow: MADV_WILLNEED on a range unmapped in the meantime fails without a fault.
    if read && fits_ram_fresh() {
        #[cfg(test)]
        THREAD_PRELOAD.with(|c| {
            let (total, reads, starts) = c.get();
            c.set((total, reads, starts + 1));
        });
        let permit = PreloadPermit::acquire();
        std::thread::spawn(move || {
            let _permit = permit;
            // One reader per CPU, taking 2 MB pieces in file order. A page cache page lands on the NUMA node of the
            // thread that reads it, so on a two-socket host the model spreads over both nodes instead of filling the
            // first. Not measured on two nodes; `numactl --interleave=all` is the sure way (docs/DEEPSEEK_L40S.md).
            let next = std::sync::atomic::AtomicUsize::new(0);
            // Wave 3: cap WINDOWS preload readers at 4 — a full-core storm of
            // will_need threads competes with decode for the drive and standby
            // list (the Linux file path already caps at 4 via preload_threads_for).
            let k = std::thread::available_parallelism().map_or(1, |k| k.get());
            let k = if cfg!(windows) { k.min(4) } else { k };
            std::thread::scope(|s| for _ in 0..k { s.spawn(|| loop {
                let a = next.fetch_add(2 << 20, std::sync::atomic::Ordering::Relaxed);
                if a >= n { break; }
                let piece = (2 << 20).min(n - a);
                crate::expert_cache::global_pace_consume(piece as u64);
                will_need(p + a, piece);
            }); });
        });
    }
}

#[cfg(test)]
mod preload_tests {
    use super::*;

    #[test]
    fn coalesce_ranges_rounds_tail_page_up() {
        // Unaligned start+len: start down AND end up (old code dropped the tail page).
        let base = 0x1_0000usize;
        let out = coalesce_ranges(&[(base + 100, 12000)]);
        assert_eq!(out, vec![(base, 12288)]);
        // Adjacent ranges across drained batches merge into one page run.
        let out = coalesce_ranges(&[(base + 4096, 4096), (base, 4096)]);
        assert_eq!(out, vec![(base, 8192)]);
    }

    #[test]
    fn preload_threads_clamps_default_and_override() {
        assert_eq!(preload_threads_for(16, None), 4);
        assert_eq!(preload_threads_for(2, None), 2);
        assert_eq!(preload_threads_for(1, None), 1);
        assert_eq!(preload_threads_for(16, Some("2")), 2);
        assert_eq!(preload_threads_for(4, Some("16")), 4);
        assert_eq!(preload_threads_for(8, Some("0")), 4);
        assert_eq!(preload_threads_for(8, Some("bad")), 4);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn restore_preload_affinity_unpins_child_thread() {
        let &(mask, avail) = initial_preload_affinity();
        assert!(avail >= 1);
        let Some(full_mask) = mask else { return };
        let expected_bits: u32 = full_mask.iter().map(|w| w.count_ones()).sum();
        if expected_bits <= 1 {
            return;
        }
        // Pin an isolated child thread to one CPU from full_mask, then verify restore_preload_affinity widens it back.
        let first_cpu = (0..1024).find(|&c| (full_mask[c / 64] & (1u64 << (c % 64))) != 0).unwrap();
        let restored_bits = std::thread::spawn(move || -> Option<u32> {
            unsafe extern "C" {
                fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32;
                fn sched_getaffinity(pid: i32, size: usize, mask: *mut u64) -> i32;
            }
            let mut single = [0u64; 16];
            single[first_cpu / 64] = 1u64 << (first_cpu % 64);
            if unsafe { sched_setaffinity(0, std::mem::size_of_val(&single), single.as_ptr()) } != 0 {
                return None;
            }
            restore_preload_affinity(Some(full_mask));
            let mut after = [0u64; 16];
            if unsafe { sched_getaffinity(0, std::mem::size_of_val(&after), after.as_mut_ptr()) } != 0 {
                return None;
            }
            Some(after.iter().map(|w| w.count_ones()).sum::<u32>())
        }).join().unwrap();
        if let Some(bits) = restored_bits {
            assert_eq!(bits, expected_bits);
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn spawn_file_preload_completes_and_releases_permit() {
        let path = std::env::temp_dir().join(format!("strata-preload-test-{}", std::process::id()));
        let bytes = vec![0x5Au8; 3 * (1 << 20) + 123];
        std::fs::write(&path, &bytes).unwrap();
        let handle = spawn_file_preload(path.clone(), bytes.len(), None);
        if fits_ram() {
            let h = handle.as_ref().expect("spawn_file_preload must return a handle when fits_ram()");
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            // Wait on the thread-local Arc refcount (drops together with `_permit` on thread exit)
            // instead of polling the process-global PRELOADING counter under parallel `cargo test`.
            while std::sync::Arc::strong_count(&h.cancel) > 1 && std::time::Instant::now() < deadline {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            assert_eq!(std::sync::Arc::strong_count(&h.cancel), 1, "preload worker thread did not finish");
        }
        drop(handle);
        std::fs::remove_file(&path).ok();
    }
}

/// Takes the bytes of an unmapped model file off the count.
pub fn unmapped(n: usize) {
    MAPPED.fetch_sub(n as u64, std::sync::atomic::Ordering::Relaxed);
}

/// `preload` threads still queueing reads.
static PRELOADING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Whether every read `preload` asked for is queued: from then on a readahead request for a part of the model adds
/// nothing. False until then, and always when the model does not fit in RAM.
pub fn preloaded() -> bool {
    // Wave 3: no OnceLock latch — the fits answer is recomputed live against
    // the tier-inclusive footprint each call (cheap atomic reads), so a model
    // whose tier/sidecar attached after the first check is judged on the full
    // footprint instead of the map-time partial one.
    PRELOADING.load(std::sync::atomic::Ordering::Relaxed) == 0 && fits_ram()
}

/// Drops the whole pages of `b` (MADV_DONTNEED): bytes now on the GPU, whose host copy competes with the experts that
/// missed VRAM for page cache. Expert files exceed the page cache, so pages read once at load would otherwise outlive
/// the experts a prompt reads from it. `STRATA_COLD_KEEP` only marks them reclaimable (MADV_COLD) instead. Nothing is
/// dropped when the model fits in RAM (`fits_ram`). On Windows `madvise` below is a
/// no-op (there is no per-range WS-eviction API), so this is inert there and the
/// WS governor's (gradual) quota owns trimming — per-expert `cold()` during load
/// fill cannot smooth WS growth on Windows.
pub fn cold(b: &[u8]) {
    if fits_ram() { return; }
    let (a, e) = ((b.as_ptr() as usize + 4095) & !4095, (b.as_ptr() as usize + b.len()) & !4095);
    if e > a { madvise(a, e - a, if std::env::var_os("STRATA_COLD_KEEP").is_some() { 20 } else { 4 }); }
}

/// MADV_RANDOM on a mapped table read a few scattered rows at a time (the n-gram table): a page fault then reads its
/// page, not a readahead window. With the window each 96-byte row of a 15 GB table brought ~88 KB into the page
/// cache, so a long prompt filled GBs of it and pushed out the experts that decode reads from the host.
/// Nothing when the model fits in RAM (`fits_ram`).
pub fn random_access(b: &[u8]) {
    if fits_ram() { return; }
    let (a, e) = ((b.as_ptr() as usize + 4095) & !4095, (b.as_ptr() as usize + b.len()) & !4095);
    if e > a { madvise(a, e - a, 1); }
}

/// `cold` for weights a VRAM copy now serves: MADV_PAGEOUT drops the pages from the page cache too, so a model
/// larger than RAM keeps room there for the experts it still reads from the host. STRATA_NO_PAGEOUT turns it off.
pub fn drop_cached(b: &[u8]) {
    if fits_ram() || std::env::var_os("STRATA_NO_PAGEOUT").is_some() { return cold(b); }
    let (a, e) = ((b.as_ptr() as usize + 4095) & !4095, (b.as_ptr() as usize + b.len()) & !4095);
    if e > a { madvise(a, e - a, 21); }
}

/// Registered mapped-weight spans (base, end) for split-by-mapping coalescing
/// (wave 3): GGUF files (`preload`/`preload_file`) and the sidecar
/// (`advise_sidecar_mapping`). Append-only; a reused VA resolves to the most
/// recently registered containing span. Ranges in no registered span (tier
/// mmap, anon arena slices) carry mapping id 0 and coalesce among themselves.
static MAPPING_REGISTRY: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());

fn register_mapping(base: usize, len: usize) {
    if len == 0 { return; }
    let end = base.saturating_add(len);
    let mut reg = MAPPING_REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
    if reg.iter().any(|&r| r == (base, end)) { return; }
    reg.push((base, end));
    if reg.len() > 64 { reg.remove(0); }
}

fn mapping_snapshot() -> Vec<(usize, usize)> {
    MAPPING_REGISTRY.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Prefetch counters (wave 3): batches dropped on a full queue (hint loss),
/// and PVM calls/ranges issued by `will_need_batch` (ranges/call is the
/// fragmentation signal: ~3.55 before cross-batch draining).
static PREFETCH_DROPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PVM_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PVM_RANGES_ISSUED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `(dropped_batches, pvm_calls, pvm_ranges)` for the prefetch/PVM reports.
pub fn prefetch_counters() -> (u64, u64, u64) {
    (
        PREFETCH_DROPPED.load(std::sync::atomic::Ordering::Relaxed),
        PVM_CALLS.load(std::sync::atomic::Ordering::Relaxed),
        PVM_RANGES_ISSUED.load(std::sync::atomic::Ordering::Relaxed),
    )
}

/// O-CPUCACHE-004: coalesce read-ahead ranges (page-aligned, sorted,
/// adjacent/overlapping merged) so the prefetch thread issues fewer, larger
/// `PrefetchVirtualMemory` calls instead of one per source range.
/// Wave 3 correctness: BOTH ends page-round — start aligns DOWN and length
/// extends UP to the page containing the last byte (the old start-only align
/// dropped the tail page of every unaligned range). Merging never crosses a
/// registered mapping boundary: adjacent ranges from different mappings stay
/// separate (overlapping ranges still merge within one mapping class).
fn coalesce_ranges(rs: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let snap = mapping_snapshot();
    let id_of = |p: usize| snap.iter().rev().find(|&&(b, e)| b <= p && p < e).map(|&(b, _)| b).unwrap_or(0);
    let mut v: Vec<(usize, usize, usize)> = rs.iter().filter(|&&(_, n)| n > 0).map(|&(p, n)| {
        let start = p & !4095;
        let end = (p.saturating_add(n).saturating_add(4095)) & !4095;
        (start, end, id_of(p))
    }).collect();
    if v.is_empty() { return Vec::new(); }
    v.sort_unstable();
    let mut out: Vec<(usize, usize, usize)> = Vec::with_capacity(v.len());
    for &(p, end, id) in &v {
        if let Some(last) = out.last_mut() {
            let le = last.1;
            let lid = last.2;
            let same_mapping = id == lid || (p < le && (id == 0 || lid == 0));
            if p <= le && same_mapping {
                last.1 = last.1.max(end);
                continue;
            }
        }
        out.push((p, end, id));
    }
    out.into_iter().map(|(p, e, _)| (p, e - p)).collect()
}

/// O-CPUCACHE-004: issue a coalesced batch of ranges as batched `PrefetchVirtualMemory` calls (chunked so one call
/// never exceeds the API's range limit). Off the decode hot path: called only from the dedicated BELOW_NORMAL
/// prefetch thread. Non-Windows falls back to per-range `will_need` (madvise).
#[cfg(windows)]
fn will_need_batch(ranges: &[(usize, usize)]) {
    #[repr(C)]
    struct Range { va: usize, n: usize }
    unsafe extern "system" {
        fn GetCurrentProcess() -> isize;
        fn PrefetchVirtualMemory(p: isize, count: usize, ranges: *const Range, flags: u32) -> i32;
    }
    let proc = unsafe { GetCurrentProcess() };
    // Wave 3: chunk 128 ranges/call (was 64) — within the 64-256/call band the
    // audit targets; cross-batch draining keeps chunks full.
    for chunk in ranges.chunks(128) {
        let rs: Vec<Range> = chunk.iter()
            .map(|&(p, n)| Range { va: p & !4095, n: p.saturating_add(n) - (p & !4095) })
            .filter(|r| r.n > 0)
            .collect();
        if rs.is_empty() { continue; }
        PVM_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        PVM_RANGES_ISSUED.fetch_add(rs.len() as u64, std::sync::atomic::Ordering::Relaxed);
        unsafe { PrefetchVirtualMemory(proc, rs.len(), rs.as_ptr(), 0) };
    }
}
#[cfg(not(windows))]
fn will_need_batch(ranges: &[(usize, usize)]) {
    for &(p, n) in ranges {
        PVM_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        PVM_RANGES_ISSUED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        will_need(p, n);
    }
}

/// Reads ranges of mapped weights into the page cache from a background thread (`will_need`), in the order sent, so
/// a cold read keeps many drive reads in flight instead of one page fault at a time. Dropping it joins the thread.
///
/// The queue is bounded and drops on overflow: prefetch is a hint, and an unbounded backlog lets staging/fill
/// producers enqueue speculative reads the thread issues long after demand has moved on, competing with demand
/// faults for the drive and standby list (thrash amplifier, Pass 29). A dropped batch degrades to plain demand
/// faults, exactly as if no prefetch had been sent.
///
/// O-CPUCACHE-004: each received batch (the CPU worker sends one per MoE layer) is coalesced and issued as batched
/// `PrefetchVirtualMemory` calls on this thread, which runs at BELOW_NORMAL priority so read-ahead never steals a
/// core from the expert pool. `STRATA_PVM=0` disables it; batches/ranges are counted for the report.
pub struct Prefetch { tx: Option<std::sync::mpsc::SyncSender<Vec<(usize, usize)>>>, th: Option<std::thread::JoinHandle<()>> }

impl Prefetch {
    pub fn start() -> Prefetch {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<(usize, usize)>>(64);
        let th = std::thread::spawn(move || {
            // Read-ahead must never steal a core from the expert dot pool or the driving thread (Pass 31).
            #[cfg(windows)]
            unsafe {
                #[link(name = "kernel32")]
                unsafe extern "system" {
                    fn GetCurrentThread() -> *mut core::ffi::c_void;
                    fn SetThreadPriority(thread: *mut core::ffi::c_void, priority: i32) -> i32;
                }
                // THREAD_PRIORITY_BELOW_NORMAL
                let _ = SetThreadPriority(GetCurrentThread(), -1);
            }
            // O-CPUCACHE-004: per-layer coalesced PVM batching on this dedicated BELOW_NORMAL thread. `STRATA_PVM=0`
            // disables the warming (demand faults then serve the reads, exactly as with no prefetch). Batches/ranges
            // are counted for the report; the work stays off the decode hot path.
            // Wave 3: drain up to 8 queued batches (bounded total ranges) and
            // coalesce ACROSS them — per-batch coalescing alone left ~3.55
            // ranges/batch fragmented across consecutive layer batches.
            let pvm_on = crate::klsb::packed::pvm_enabled();
            while let Ok(first) = rx.recv() {
                if !pvm_on { continue; }
                let mut all = first;
                let mut drained = 1usize;
                while drained < 8 && all.len() < 8192 {
                    match rx.try_recv() {
                        Ok(rs) => { all.extend(rs); drained += 1; }
                        Err(_) => break,
                    }
                }
                let coalesced = coalesce_ranges(&all);
                if coalesced.is_empty() || crate::expert_cache::pace_avail_low() { continue; }
                let mut group: Vec<(usize, usize)> = Vec::new();
                let mut group_bytes: usize = 0;
                for &(p, n) in &coalesced {
                    group.push((p, n));
                    group_bytes += n;
                    if group_bytes >= (4 << 20) {
                        crate::expert_cache::global_pace_consume(group_bytes as u64);
                        will_need_batch(&group);
                        group.clear();
                        group_bytes = 0;
                    }
                }
                if !group.is_empty() {
                    crate::expert_cache::global_pace_consume(group_bytes as u64);
                    will_need_batch(&group);
                }
                crate::klsb::packed::note_pvm_batch(coalesced.len());
            }
        });
        Prefetch { tx: Some(tx), th: Some(th) }
    }
    /// (address, bytes) ranges of mapped weights. Drops the batch when the queue is full (hint only);
    /// drops are counted (`prefetch_counters`) — with cross-batch draining the queue drains 8x
    /// faster per wakeup, so a rising drop count means producers outrun the drive, not the thread.
    pub fn send(&self, rs: Vec<(usize, usize)>) {
        if self.tx.as_ref().unwrap().try_send(rs).is_err() {
            PREFETCH_DROPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

impl Drop for Prefetch {
    fn drop(&mut self) {
        self.tx = None;
        if let Some(t) = self.th.take() { let _ = t.join(); }
    }
}

/// Dot product with 16 independent partial sums, so the compiler vectorizes it (a single running f32 sum cannot
/// be). 32 and 64 sums measured slower.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    let (ca, cb) = (a.chunks_exact(16), b.chunks_exact(16));
    let tail: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) { for i in 0..16 { acc[i] += x[i] * y[i]; } }
    acc.iter().sum::<f32>() + tail
}

/// Register-blocked `out[t * out_stride + r] = scale * dot(x[t], w[r])` for `t in 0..m`, `r in 0..n`
/// (`x` is `[m][k]`, `w` is `[n][k]`). Dispatches to AVX-512F (`4x4`) or AVX2+FMA (`3x3`) on x86_64.
pub fn sgemm_nt(x: &[f32], w: &[f32], out: &mut [f32], m: usize, n: usize, k: usize, out_stride: usize, scale: f32) {
    if m == 0 || n == 0 { return; }
    let x_need = m.checked_mul(k).expect("sgemm_nt: m * k overflow");
    let w_need = n.checked_mul(k).expect("sgemm_nt: n * k overflow");
    assert!(x.len() >= x_need, "sgemm_nt: x len {} < m * k ({})", x.len(), x_need);
    assert!(w.len() >= w_need, "sgemm_nt: w len {} < n * k ({})", w.len(), w_need);
    assert!(out_stride >= n, "sgemm_nt: out_stride {out_stride} < n {n}");
    let out_need = (m - 1).checked_mul(out_stride).and_then(|o| o.checked_add(n)).expect("sgemm_nt: out index overflow");
    assert!(out.len() >= out_need, "sgemm_nt: out len {} < required {}", out.len(), out_need);
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: avx512f checked above.
            unsafe { sgemm_nt_avx512(x, w, out, m, n, k, out_stride, scale); }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: avx2 + fma checked above.
            unsafe { sgemm_nt_avx2(x, w, out, m, n, k, out_stride, scale); }
            return;
        }
    }
    sgemm_nt_scalar(x, w, out, m, n, k, out_stride, scale);
}

fn sgemm_nt_scalar(x: &[f32], w: &[f32], out: &mut [f32], m: usize, n: usize, k: usize, out_stride: usize, scale: f32) {
    for t in 0..m {
        let xt = &x[t * k..(t + 1) * k];
        let o = &mut out[t * out_stride..t * out_stride + n];
        for r in 0..n {
            o[r] = dot(xt, &w[r * k..(r + 1) * k]) * scale;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn sgemm_nt_avx512(x: &[f32], w: &[f32], out: &mut [f32], m: usize, n: usize, k: usize, out_stride: usize, scale: f32) {
    use std::arch::x86_64::*;
    let k16 = k & !15;
    let mut t = 0;
    while t + 4 <= m {
        let xp = [
            unsafe { x.as_ptr().add(t * k) },
            unsafe { x.as_ptr().add((t + 1) * k) },
            unsafe { x.as_ptr().add((t + 2) * k) },
            unsafe { x.as_ptr().add((t + 3) * k) },
        ];
        let mut r = 0;
        while r + 4 <= n {
            let wp = [
                unsafe { w.as_ptr().add(r * k) },
                unsafe { w.as_ptr().add((r + 1) * k) },
                unsafe { w.as_ptr().add((r + 2) * k) },
                unsafe { w.as_ptr().add((r + 3) * k) },
            ];
            let mut c = [[_mm512_setzero_ps(); 4]; 4];
            let mut p = 0;
            while p < k16 {
                let w0 = unsafe { _mm512_loadu_ps(wp[0].add(p)) };
                let w1 = unsafe { _mm512_loadu_ps(wp[1].add(p)) };
                let w2 = unsafe { _mm512_loadu_ps(wp[2].add(p)) };
                let w3 = unsafe { _mm512_loadu_ps(wp[3].add(p)) };
                for ti in 0..4 {
                    let xv = unsafe { _mm512_loadu_ps(xp[ti].add(p)) };
                    c[ti][0] = _mm512_fmadd_ps(xv, w0, c[ti][0]);
                    c[ti][1] = _mm512_fmadd_ps(xv, w1, c[ti][1]);
                    c[ti][2] = _mm512_fmadd_ps(xv, w2, c[ti][2]);
                    c[ti][3] = _mm512_fmadd_ps(xv, w3, c[ti][3]);
                }
                p += 16;
            }
            let mut rem = [[0f32; 4]; 4];
            if p + 8 <= k {
                let w0 = unsafe { _mm256_loadu_ps(wp[0].add(p)) };
                let w1 = unsafe { _mm256_loadu_ps(wp[1].add(p)) };
                let w2 = unsafe { _mm256_loadu_ps(wp[2].add(p)) };
                let w3 = unsafe { _mm256_loadu_ps(wp[3].add(p)) };
                for ti in 0..4 {
                    let xv = unsafe { _mm256_loadu_ps(xp[ti].add(p)) };
                    let h = |v: __m256| -> f32 {
                        let lo = _mm256_castps256_ps128(v);
                        let hi = _mm256_extractf128_ps(v, 1);
                        let s = _mm_add_ps(lo, hi);
                        let sh = _mm_movehdup_ps(s);
                        let s = _mm_add_ps(s, sh);
                        _mm_cvtss_f32(_mm_add_ss(s, _mm_movehl_ps(sh, s)))
                    };
                    rem[ti][0] = h(_mm256_mul_ps(xv, w0));
                    rem[ti][1] = h(_mm256_mul_ps(xv, w1));
                    rem[ti][2] = h(_mm256_mul_ps(xv, w2));
                    rem[ti][3] = h(_mm256_mul_ps(xv, w3));
                }
                p += 8;
            }
            for ti in 0..4 {
                for rj in 0..4 {
                    let mut sum = _mm512_reduce_add_ps(c[ti][rj]) + rem[ti][rj];
                    for q in p..k {
                        sum += unsafe { *xp[ti].add(q) * *wp[rj].add(q) };
                    }
                    out[(t + ti) * out_stride + r + rj] = sum * scale;
                }
            }
            r += 4;
        }
        while r < n {
            let wp = unsafe { w.as_ptr().add(r * k) };
            let mut c = [_mm512_setzero_ps(); 4];
            let mut p = 0;
            while p < k16 {
                let wv = unsafe { _mm512_loadu_ps(wp.add(p)) };
                for ti in 0..4 {
                    c[ti] = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(xp[ti].add(p)) }, wv, c[ti]);
                }
                p += 16;
            }
            for ti in 0..4 {
                let mut sum = _mm512_reduce_add_ps(c[ti]);
                for q in k16..k { sum += unsafe { *xp[ti].add(q) * *wp.add(q) }; }
                out[(t + ti) * out_stride + r] = sum * scale;
            }
            r += 1;
        }
        t += 4;
    }
    while t < m {
        let xp = unsafe { x.as_ptr().add(t * k) };
        let mut r = 0;
        while r + 4 <= n {
            let wp = [
                unsafe { w.as_ptr().add(r * k) },
                unsafe { w.as_ptr().add((r + 1) * k) },
                unsafe { w.as_ptr().add((r + 2) * k) },
                unsafe { w.as_ptr().add((r + 3) * k) },
            ];
            let mut c = [_mm512_setzero_ps(); 4];
            let mut p = 0;
            while p < k16 {
                let xv = unsafe { _mm512_loadu_ps(xp.add(p)) };
                for rj in 0..4 { c[rj] = _mm512_fmadd_ps(xv, unsafe { _mm512_loadu_ps(wp[rj].add(p)) }, c[rj]); }
                p += 16;
            }
            for rj in 0..4 {
                let mut sum = _mm512_reduce_add_ps(c[rj]);
                for q in k16..k { sum += unsafe { *xp.add(q) * *wp[rj].add(q) }; }
                out[t * out_stride + r + rj] = sum * scale;
            }
            r += 4;
        }
        while r < n {
            out[t * out_stride + r] = dot(&x[t * k..(t + 1) * k], &w[r * k..(r + 1) * k]) * scale;
            r += 1;
        }
        t += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sgemm_nt_avx2(x: &[f32], w: &[f32], out: &mut [f32], m: usize, n: usize, k: usize, out_stride: usize, scale: f32) {
    use std::arch::x86_64::*;
    #[target_feature(enable = "avx2")]
    unsafe fn hsum256(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(s);
        let s = _mm_add_ps(s, shuf);
        let shuf = _mm_movehl_ps(shuf, s);
        _mm_cvtss_f32(_mm_add_ss(s, shuf))
    }
    let k8 = k & !7;
    let mut t = 0;
    while t + 3 <= m {
        let xp = [
            unsafe { x.as_ptr().add(t * k) },
            unsafe { x.as_ptr().add((t + 1) * k) },
            unsafe { x.as_ptr().add((t + 2) * k) },
        ];
        let mut r = 0;
        while r + 3 <= n {
            let wp = [
                unsafe { w.as_ptr().add(r * k) },
                unsafe { w.as_ptr().add((r + 1) * k) },
                unsafe { w.as_ptr().add((r + 2) * k) },
            ];
            let mut c = [[_mm256_setzero_ps(); 3]; 3];
            let mut p = 0;
            while p < k8 {
                let w0 = unsafe { _mm256_loadu_ps(wp[0].add(p)) };
                let w1 = unsafe { _mm256_loadu_ps(wp[1].add(p)) };
                let w2 = unsafe { _mm256_loadu_ps(wp[2].add(p)) };
                for ti in 0..3 {
                    let xv = unsafe { _mm256_loadu_ps(xp[ti].add(p)) };
                    c[ti][0] = _mm256_fmadd_ps(xv, w0, c[ti][0]);
                    c[ti][1] = _mm256_fmadd_ps(xv, w1, c[ti][1]);
                    c[ti][2] = _mm256_fmadd_ps(xv, w2, c[ti][2]);
                }
                p += 8;
            }
            for ti in 0..3 {
                for rj in 0..3 {
                    let mut sum = unsafe { hsum256(c[ti][rj]) };
                    for q in k8..k { sum += unsafe { *xp[ti].add(q) * *wp[rj].add(q) }; }
                    out[(t + ti) * out_stride + r + rj] = sum * scale;
                }
            }
            r += 3;
        }
        while r < n {
            let wp = unsafe { w.as_ptr().add(r * k) };
            let mut c = [_mm256_setzero_ps(); 3];
            let mut p = 0;
            while p < k8 {
                let wv = unsafe { _mm256_loadu_ps(wp.add(p)) };
                for ti in 0..3 { c[ti] = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(xp[ti].add(p)) }, wv, c[ti]); }
                p += 8;
            }
            for ti in 0..3 {
                let mut sum = unsafe { hsum256(c[ti]) };
                for q in k8..k { sum += unsafe { *xp[ti].add(q) * *wp.add(q) }; }
                out[(t + ti) * out_stride + r] = sum * scale;
            }
            r += 1;
        }
        t += 3;
    }
    while t < m {
        for r in 0..n {
            out[t * out_stride + r] = dot(&x[t * k..(t + 1) * k], &w[r * k..(r + 1) * k]) * scale;
        }
        t += 1;
    }
}

#[cfg(target_os = "linux")]
#[test]
fn nocow_file_counts_as_uncompressed() {
    let d = std::env::temp_dir().join(format!("strata-nocow-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let f = d.join("m");
    std::fs::write(&f, b"").unwrap();
    let plain = uncompressed_file(&f);
    // Only btrfs (and a few others) take +C; elsewhere there is nothing to check.
    let set = std::process::Command::new("chattr").arg("+C").arg(&f).status().is_ok_and(|s| s.success());
    let after = uncompressed_file(&f);
    std::fs::remove_dir_all(&d).ok();
    assert!(!plain);
    if set { assert!(after) }
}

#[test]
fn sgemm_nt_matches_scalar_for_odd_shapes() {
    for (m, n, k) in [(19, 23, 72), (17, 13, 37), (64, 65, 1152)] {
        let x: Vec<f32> = (0..m * k).map(|i| ((i * 19 + 1) % 71) as f32 * 0.02 - 0.7).collect();
        let w: Vec<f32> = (0..n * k).map(|i| ((i * 29 + 3) % 67) as f32 * 0.02 - 0.6).collect();
        let mut got = vec![0f32; m * n];
        let mut expected = vec![0f32; m * n];
        sgemm_nt(&x, &w, &mut got, m, n, k, n, 0.25);
        sgemm_nt_scalar(&x, &w, &mut expected, m, n, k, n, 0.25);
        let max_err = got.iter().zip(&expected).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(max_err < 1e-4, "({m},{n},{k}): max_err = {max_err}");
    }
}

#[test]
#[should_panic(expected = "sgemm_nt:")]
fn sgemm_nt_rejects_short_input_slice() {
    let x = vec![0f32; 4];
    let w = vec![0f32; 16];
    let mut out = vec![0f32; 16];
    sgemm_nt(&x, &w, &mut out, 4, 4, 4, 4, 1.0);
}

#[test]
#[should_panic(expected = "sgemm_nt:")]
fn sgemm_nt_rejects_short_output_slice() {
    let x = vec![0f32; 16];
    let w = vec![0f32; 16];
    let mut out = vec![0f32; 10];
    sgemm_nt(&x, &w, &mut out, 4, 4, 4, 4, 1.0);
}

#[cfg(test)]
mod table_read_tests {
    use super::*;
    use std::io::ErrorKind;

    fn temp_path(tag: &str) -> std::path::PathBuf {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        std::env::temp_dir().join(format!("strata-{tag}-{}-{n}", std::process::id()))
    }

    fn direct_rows_from_file(path: &std::path::Path, at: u64, row: usize) -> DirectRows {
        DirectRows { f: std::fs::File::open(path).unwrap(), at, row }
    }

    #[test]
    fn read_many_matches_single_read_and_file_bytes() {
        let path = temp_path("read-many-parity");
        let bytes: Vec<u8> = (0..19_017u32).map(|i| (i * 11 % 253) as u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        let (at, row) = (13u64, 1000usize);
        let d = direct_rows_from_file(&path, at, row);
        let rows = [0usize, 3, 4, 18, 0, 18];
        let mut rows_out = vec![0u8; rows.len() * row];
        let mut scratch = Vec::new();
        d.read_rows_with_scratch(&rows, &mut rows_out, &mut scratch).unwrap();
        for (i, &r) in rows.iter().enumerate() {
            let o = at as usize + r * row;
            assert_eq!(&rows_out[i * row..(i + 1) * row], &bytes[o..o + row], "row {r}");
        }
        #[cfg(unix)]
        {
            let mut single = Vec::new();
            for (i, &r) in rows.iter().enumerate() {
                assert_eq!(d.read(r, &mut single).unwrap(), &rows_out[i * row..(i + 1) * row], "single row {r}");
            }
        }

        let ranges = [
            (0u64, 1usize), (7, 4095), (1000, 1000), (4095, 3),
            (4096, 17), (18000, 1004), (100, 0), (5, 4096),
        ];
        let mut dests: Vec<Vec<u8>> = ranges.iter().map(|&(_, len)| vec![0xA5u8; len]).collect();
        {
            let mut reqs: Vec<ReadRange<'_>> =
                ranges.iter().zip(dests.iter_mut()).map(|(&(off, _), dst)| ReadRange::new(off, dst.as_mut_slice())).collect();
            d.read_many_with_scratch(&mut reqs, &mut scratch).unwrap();
        }
        for (i, &(off, len)) in ranges.iter().enumerate() {
            let o = at as usize + off as usize;
            assert_eq!(&dests[i][..len], &bytes[o..o + len], "range {off}+{len}");
        }

        // Reuse the same aligned scratch buffer for a contiguous batch covering overlapping rows.
        let contig_ranges = [(999u64, 2usize), (0, 1), (500, 7), (3, 4094), (18000, 1004)];
        let total: usize = contig_ranges.iter().map(|&(_, len)| len).sum();
        let mut out = vec![0u8; total];
        d.read_many_contig_with_scratch(&contig_ranges, &mut out, &mut scratch).unwrap();
        let mut pos = 0;
        for &(off, len) in &contig_ranges {
            let o = at as usize + off as usize;
            assert_eq!(&out[pos..pos + len], &bytes[o..o + len], "contig range {off}+{len}");
            pos += len;
        }
        // Read tall unaligned ranges after scratch reuse.
        let mut one = vec![0u8; 37];
        d.read_many_contig(&[(7, 37)], &mut one).unwrap();
        assert_eq!(one, &bytes[at as usize + 7..at as usize + 44]);

        // Concurrent readers keep independent results while sharing the DirectRows handle.
        std::thread::scope(|s| {
            for t in 0usize..4 {
                let d = &d;
                let bytes = &bytes;
                s.spawn(move || {
                    let mut scratch = Vec::new();
                    let mut local = vec![0u8; 4 * row];
                    for i in 0..24usize {
                        let rs = [
                            (t * 5 + i) % 19,
                            (t * 7 + i + 3) % 19,
                            (t * 11 + i + 1) % 19,
                            (t * 3 + i + 17) % 19,
                        ];
                        d.read_rows_with_scratch(&rs, &mut local, &mut scratch).unwrap();
                        for (k, r) in rs.into_iter().enumerate() {
                            let o = at as usize + r * row;
                            assert_eq!(&local[k * row..(k + 1) * row], &bytes[o..o + row]);
                        }
                    }
                });
            }
        });
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn read_many_reports_eof_overflow_and_shape_errors() {
        let path = temp_path("read-many-errors");
        let bytes: Vec<u8> = (0..10_000u32).map(|i| (i % 251) as u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        let (at, row) = (13u64, 1000usize);
        let d = direct_rows_from_file(&path, at, row);

        // Completely past EOF.
        let mut out = vec![0u8; row];
        assert_eq!(d.read_rows(&[19], &mut out).unwrap_err().kind(), ErrorKind::UnexpectedEof);
        // Row 9 ends 13 bytes past EOF (truncated).
        assert_eq!(d.read_rows(&[9], &mut out).unwrap_err().kind(), ErrorKind::UnexpectedEof);
        // The same truncation through read_many.
        let mut short = vec![0xFFu8; 1000];
        {
            let mut reqs = [ReadRange::new(9010, short.as_mut_slice())];
            assert_eq!(d.read_many(&mut reqs).unwrap_err().kind(), ErrorKind::UnexpectedEof);
        }

        // Overflow in any request is rejected before any destination is modified.
        let mut good = vec![0xEEu8; 4];
        let mut bad = vec![0x55u8; 4];
        let kind = {
            let mut reqs = [
                ReadRange::new(0, good.as_mut_slice()),
                ReadRange::new(u64::MAX, bad.as_mut_slice()),
            ];
            d.read_many(&mut reqs).unwrap_err().kind()
        };
        assert_eq!(kind, ErrorKind::InvalidInput);
        assert_eq!(good, vec![0xEEu8; 4]);
        assert_eq!(bad, vec![0x55u8; 4]);
        let kind = {
            let mut reqs = [ReadRange::new(u64::MAX - 4, bad.as_mut_slice())];
            d.read_many(&mut reqs).unwrap_err().kind()
        };
        assert_eq!(kind, ErrorKind::InvalidInput);
        if usize::BITS >= 64 {
            assert_eq!(d.read_rows(&[usize::MAX], &mut out).unwrap_err().kind(), ErrorKind::InvalidInput);
        }
        assert_eq!(d.read_rows(&[0, 1], &mut [0u8; 10]).unwrap_err().kind(), ErrorKind::InvalidInput);
        assert_eq!(d.read_many_contig(&[(0, 1)], &mut [0u8; 2]).unwrap_err().kind(), ErrorKind::InvalidInput);

        // Empty work succeeds without touching scratch or destinations.
        d.read_rows(&[], &mut []).unwrap();
        let mut empty: [u8; 0] = [];
        let mut reqs = [ReadRange::new(0, &mut empty[..])];
        d.read_many(&mut reqs).unwrap();
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn table_read_policy_resolves_modes_and_prewarm() {
        let auto_none = TableReadConfig { direct_rows: None, preload_ple: false };
        let normal = TableReadPolicy::resolve(TableReadMode::Auto, auto_none, true, false, true);
        assert_eq!(normal.mode, TableReadMode::Pread);
        assert!(normal.prewarm_hint());
        assert!(normal.page_cache_prewarm);
        assert_eq!(normal.requested, TableReadMode::Auto);

        let zfs_no_fit = TableReadPolicy::resolve(TableReadMode::Auto, auto_none, false, true, true);
        assert_eq!(zfs_no_fit.mode, TableReadMode::Direct);
        assert!(zfs_no_fit.is_direct());
        assert!(!zfs_no_fit.prewarm_hint());

        let zfs_fit = TableReadPolicy::resolve(TableReadMode::Auto, auto_none, true, true, true);
        assert_eq!(zfs_fit.mode, TableReadMode::Pread);

        let ple_on = TableReadConfig { direct_rows: None, preload_ple: true };
        let zfs_ple = TableReadPolicy::resolve(TableReadMode::Auto, ple_on, false, true, true);
        assert_eq!(zfs_ple.mode, TableReadMode::Direct);
        assert!(!zfs_ple.preload_ple(), "direct reads must not assume page-cache prewarm");
        assert!(!zfs_ple.prewarm_hint());
        let normal_ple = TableReadPolicy::resolve(TableReadMode::Auto, ple_on, false, false, true);
        assert_eq!(normal_ple.mode, TableReadMode::Pread);
        assert!(normal_ple.preload_ple());
        assert!(normal_ple.prewarm_hint());

        let force_direct = TableReadConfig { direct_rows: Some(true), preload_ple: false };
        assert_eq!(
            TableReadPolicy::resolve(TableReadMode::Auto, force_direct, true, false, true).mode,
            TableReadMode::Direct
        );
        let force_pread = TableReadConfig { direct_rows: Some(false), preload_ple: false };
        assert_eq!(
            TableReadPolicy::resolve(TableReadMode::Auto, force_pread, false, true, true).mode,
            TableReadMode::Pread
        );
        // Explicit per-table modes override the Auto environment default.
        assert_eq!(
            TableReadPolicy::resolve(TableReadMode::Pread, force_direct, false, true, true).mode,
            TableReadMode::Pread
        );
        assert_eq!(
            TableReadPolicy::resolve(TableReadMode::Mmap, force_direct, false, true, true).mode,
            TableReadMode::Mmap
        );
        assert_eq!(
            TableReadPolicy::resolve(TableReadMode::Direct, force_pread, false, true, true).mode,
            TableReadMode::Direct
        );
        // Platforms without O_DIRECT fall back to page-cache positioned reads.
        let unsupported = TableReadPolicy::resolve(TableReadMode::Direct, force_direct, false, true, false);
        assert_eq!(unsupported.mode, TableReadMode::Pread);
        assert!(unsupported.prewarm_hint());
        assert_eq!(
            TableReadPolicy::resolve(TableReadMode::Auto, force_direct, false, false, false).mode,
            TableReadMode::Pread
        );
    }

    #[test]
    fn table_read_config_parses_env_serialized() {
        let env = TableEnvGuard::new(&["STRATA_DIRECT_ROWS", "STRATA_PRELOAD_PLE"]);
        env.set("STRATA_DIRECT_ROWS", Some("0"));
        env.set("STRATA_PRELOAD_PLE", Some("0"));
        let c = TableReadConfig::from_env();
        assert_eq!(c.direct_rows, Some(false));
        assert!(!c.preload_ple);
        assert!(!preload_ple_asked());

        env.set("STRATA_DIRECT_ROWS", Some("1"));
        env.set("STRATA_PRELOAD_PLE", Some("1"));
        let c = TableReadConfig::from_env();
        assert_eq!(c.direct_rows, Some(true));
        assert!(c.preload_ple);
        assert!(preload_ple_asked());

        // Existing parsing: any non-"0" direct value enables it; empty PLE value disables it.
        env.set("STRATA_DIRECT_ROWS", Some(""));
        env.set("STRATA_PRELOAD_PLE", Some(""));
        let c = TableReadConfig::from_env();
        assert_eq!(c.direct_rows, Some(true));
        assert!(!c.preload_ple);

        env.set("STRATA_DIRECT_ROWS", None);
        env.set("STRATA_PRELOAD_PLE", None);
        let c = TableReadConfig::from_env();
        assert_eq!(c.direct_rows, None);
        assert!(!c.preload_ple);
    }

    #[test]
    fn table_read_policy_for_path_uses_unified_env_serialized() {
        let path = temp_path("read-policy");
        let bytes = vec![0x3Cu8; 8192];
        std::fs::write(&path, &bytes).unwrap();
        let env = TableEnvGuard::new(&["STRATA_DIRECT_ROWS", "STRATA_PRELOAD_PLE"]);
        env.set("STRATA_DIRECT_ROWS", Some("1"));
        env.set("STRATA_PRELOAD_PLE", Some("1"));
        let auto = TableReadPolicy::for_path(&path, TableReadMode::Auto);
        if cfg!(target_os = "linux") {
            assert_eq!(auto.mode, TableReadMode::Direct);
            assert!(!auto.prewarm_hint());
            assert!(!auto.preload_ple());
        } else {
            assert_eq!(auto.mode, TableReadMode::Pread);
            assert!(auto.prewarm_hint());
            assert!(auto.preload_ple());
        }
        let pread = TableReadPolicy::for_path(&path, TableReadMode::Pread);
        assert_eq!(pread.mode, TableReadMode::Pread);
        assert!(pread.prewarm_hint());
        assert!(pread.preload_ple());
        let mmap = TableReadPolicy::for_path(&path, TableReadMode::Mmap);
        assert_eq!(mmap.mode, TableReadMode::Mmap);
        assert!(mmap.prewarm_hint());
        // Pread/Mmap tables never open a DirectRows handle, even with STRATA_DIRECT_ROWS=1.
        assert!(DirectRows::open_with_mode(&path, 0, 4096, TableReadMode::Pread).is_none());
        assert!(DirectRows::open_with_mode(&path, 0, 4096, TableReadMode::Mmap).is_none());

        env.set("STRATA_DIRECT_ROWS", Some("0"));
        env.set("STRATA_PRELOAD_PLE", Some("1"));
        let off = TableReadPolicy::for_path(&path, TableReadMode::Auto);
        assert_eq!(off.mode, TableReadMode::Pread);
        assert!(off.prewarm_hint());
        assert!(off.preload_ple());
        assert!(DirectRows::open(&path, 0, 4096).is_none());
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn prewarm_helpers_are_safe_noops_and_respect_policy() {
        let path = temp_path("prewarm");
        let bytes = vec![0x5Au8; 10_000];
        std::fs::write(&path, &bytes).unwrap();
        let f = std::fs::File::open(&path).unwrap();
        let supported = cfg!(all(target_os = "linux", target_pointer_width = "64"));
        assert!(!prewarm_file_range(&f, 0, 0));
        assert!(!prewarm_path_range(&path, 0, 0));
        assert!(!prewarm_file_range(&f, u64::MAX, 2));
        assert!(!prewarm_file_range(&f, i64::MAX as u64, 2));
        assert_eq!(prewarm_file_range(&f, 0, bytes.len() as u64), supported);
        assert_eq!(prewarm_path_range(&path, 0, bytes.len() as u64), supported);
        let missing = path.with_extension("missing");
        assert!(!prewarm_path_range(&missing, 0, 100));

        let config = TableReadConfig { direct_rows: Some(false), preload_ple: true };
        let pread = TableReadPolicy::resolve(TableReadMode::Auto, config, false, false, true);
        let direct = TableReadPolicy::resolve(TableReadMode::Direct, config, false, false, true);
        assert!(pread.prewarm_hint());
        assert!(pread.preload_ple());
        assert!(!direct.prewarm_hint());
        assert!(!direct.preload_ple());

        let mapped = vec![0u8; 8192];
        assert!(prewarm_mapped_range(&mapped, &pread));
        assert!(!prewarm_mapped_range(&mapped, &direct));
        assert!(!prewarm_mapped_range(&[], &pread));
        assert!(!prewarm_path_for_policy(&path, 0, bytes.len() as u64, &direct));
        assert_eq!(prewarm_path_for_policy(&path, 0, bytes.len() as u64, &pread), supported);
        assert!(!prewarm_path_for_policy(&path, 0, 0, &pread));
        std::fs::remove_file(&path).ok();
    }
}

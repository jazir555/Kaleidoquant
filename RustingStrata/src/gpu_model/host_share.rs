use crate::backend::{Backend, Buf};
use crate::model::Model;
use crate::quant::GgmlType;

/// The GPU's share of the experts that missed the cache: in a layer where a token misses at least `hmin`
/// experts, `moe_route` gives the last of them to the GPU, which runs it with `moe_gemv` over the expert's weights in
/// pinned host memory (read over PCIe, beside the CPU worker's experts) instead of leaving it to the CPU. Needs the
/// model file in anonymous memory (`--arena`, gguf.rs), which the backend pins (`host_register`).
/// `--host-share N` sets `hmin` (default 0: off; with the pinned CPU pool it measured slower).
///
/// KLSB layers use the same mechanism with their exact Q4_0 + sidecar path: the sidecar record and index slices of
/// host-shared layers are copied into a bounded pinned staging buffer (`STRATA_KLSB_HOST_SHARE_MB`, default 512 MiB)
/// and registered with the device, so the exact host-share kernel reads the Q4 weights and sidecar streams in place
/// over PCIe. Layers whose sidecar is not staged stay on the CPU exact worker (`klsb: None`). `STRATA_KLSB_HOST_SHARE`
/// overrides the `hmin` threshold for KLSB (same units as `--host-share`; 0 disables the KLSB share).
pub(super) struct HostShare {
    pub(super) hid: Buf,
    pub(super) hmin: i32,
    pub(super) layers: Vec<Option<HostLayer>>,
    /// Page-aligned host allocations pinned for the KLSB sidecar staging buffers; kept alive with the share.
    _staged: Vec<Vec<u8>>,
}

/// Host-mapped matrix geometry for the exact KLSB host GEMV: whole registered world tensor base and expert stride,
/// pinned sidecar record/index base for the whole serviced tensor entry, and elements per expert matrix.
#[derive(Clone, Copy)]
pub(super) struct HostMatrix {
    pub(super) w: u64,
    pub(super) w_stride: usize,
    pub(super) rec: u64,
    pub(super) idx: u64,
    pub(super) elems: u64,
    pub(super) flags: u32,
}

/// Thread blocks of a host-share GEMV (per matrix): enough loads in flight to fill the PCIe link, few SMs held.
pub(super) const HOST_BLOCKS: usize = 8;

/// One layer's expert tensors in host memory: gate and up (`up_off` bytes after gate, the same stride), down.
#[derive(Clone, Copy)]
pub(super) struct HostLayer {
    pub(super) gate: u64,
    pub(super) up_off: i64,
    pub(super) down: u64,
    pub(super) stride_gu: usize,
    pub(super) stride_d: usize,
    /// Per-matrix exact KLSB host geometry when this layer's sidecar streams were staged (`None`: only the raw
    /// `moe_gemv` host share applies, and KLSB layers without a staged sidecar are excluded by `new`).
    pub(super) klsb: Option<[HostMatrix; 3]>,
}

/// `STRATA_BUS_SHARE` (Pass 66, items 3/5): the share of VRAM-missed experts routed to the zero-copy PCIe bus
/// (the GPU computes them from pinned host memory, bitwise-identical to the CPU exact worker) instead of the CPU.
/// `0` is the kill-switch — it forces `hmin` to 0, disabling the bus path entirely and falling back to the CPU for
/// every miss (the pre-Pass-66 behavior). A value in `(0, 1]` enables the bus path when the underlying share would
/// otherwise be off. Unset keeps the existing `--host-share` / `STRATA_KLSB_HOST_SHARE` policy, so the default run is
/// byte-for-byte unchanged. The adaptive bus/CPU split (EMA of measured `cpu_us`/`bus_us`) refines this threshold;
/// see `BusSplit`.
pub fn bus_share() -> Option<f32> {
    std::env::var("STRATA_BUS_SHARE").ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| (0.0..=1.0).contains(v))
}

fn host_hmin(m: &Model) -> i32 {
    // Kill-switch: STRATA_BUS_SHARE=0 disables the zero-copy bus path regardless of the other knobs.
    if let Some(share) = bus_share() && share <= 0.0 {
        return 0;
    }
    let base = if m.w.g.klsb().is_some()
        && let Some(v) = std::env::var("STRATA_KLSB_HOST_SHARE").ok().and_then(|v| v.trim().parse::<i32>().ok())
    {
        v
    } else {
        m.w.g.moe.host_share
    };
    // STRATA_BUS_SHARE in (0, 1] turns the bus path on when it would otherwise be off (hmin < 2 leaves the GPU
    // nothing to share). The bitwise-exact host GEMV makes this placement-only: no token moves.
    if let Some(share) = bus_share() && share > 0.0 && base < 2 {
        return 2;
    }
    base
}

/// Copy `bytes` into a 4 KiB-aligned pinned host allocation registered with the device; returns the device address
/// and the backing allocation (the caller keeps it alive for the share's lifetime). None when the registration fails,
/// so the caller falls back to the CPU exact path for that layer.
#[cfg(test)]
fn stage_pinned(gpu: &dyn Backend, bytes: &[u8]) -> anyhow::Result<Option<(u64, Vec<u8>)>> {
    let Some((dev, _, backing)) = stage_pinned_parts(gpu, &[bytes])? else { return Ok(None) };
    Ok(Some((dev, backing)))
}

/// Stage one or more byte slices in a single pinned, 4 KiB-aligned host allocation and register that allocation once.
/// Returns the device address of each slice and the backing allocation. One registration makes partial staging
/// impossible: either every slice has a valid device address or nothing is registered.
fn stage_pinned_parts(gpu: &dyn Backend, parts: &[&[u8]]) -> anyhow::Result<Option<(u64, Vec<u64>, Vec<u8>)>> {
    use anyhow::Context as _;
    const PAGE: usize = 4096;
    let mut offsets = Vec::with_capacity(parts.len());
    let mut total = 0usize;
    for p in parts {
        offsets.push(total);
        total = total.checked_add(p.len()).context("klsb host staging size overflow")?;
        total = total.next_multiple_of(16);
    }
    if total == 0 { return Ok(Some((0, vec![0; parts.len()], Vec::new()))); }
    let len = total.next_multiple_of(PAGE);
    let mut backing = vec![0u8; len + PAGE];
    let base = backing.as_ptr() as usize;
    let ptr = base.next_multiple_of(PAGE);
    let off = ptr - base;
    for (p, &po) in parts.iter().zip(&offsets) {
        backing[off + po..off + po + p.len()].copy_from_slice(p);
    }
    match gpu.host_register(ptr, len) {
        Ok(Some(dev)) => Ok(Some((dev, offsets.iter().map(|&o| dev + o as u64).collect(), backing))),
        Ok(None) => Ok(None),
        Err(e) => {
            crate::say!("host share: pinning {} KiB of KLSB sidecar staging failed ({e:#}); that layer stays on the exact CPU worker", len >> 10);
            Ok(None)
        }
    }
}

/// Stage one KLSB tensor matrix's whole sidecar entry (record + raw index stream) into bounded pinned host memory.
/// Returns the host matrix geometry and the pinned backing allocation; None when staging is unavailable/unbudgeted.
#[allow(clippy::too_many_arguments)]
fn stage_klsb_matrix(
    m: &Model, gpu: &dyn Backend, t: crate::weights::Tensor<'_>, w: u64, w_stride: usize,
    n_expert: usize, cap: usize, used: usize,
) -> anyhow::Result<Option<(HostMatrix, Vec<u8>, usize)>> {
    use anyhow::Context as _;
    let ks = m.klsb_slice(&t).context("klsb host share: sidecar slice unavailable")?;
    let e = ks.entry;
    anyhow::ensure!(t.ty == GgmlType::Q4_0 && ks.elem_base == 0,
        "klsb host share: {} is not a whole-tensor Q4_0 sidecar entry", e.name);
    let elems = (t.rows as u64).checked_mul(t.cols as u64).context("klsb host share: matrix size overflow")?;
    anyhow::ensure!(elems > 0 && elems % 256 == 0,
        "klsb host share: {} has {elems} elements (need a positive multiple of 256)", e.name);
    anyhow::ensure!(e.version == 2 || e.version == 4 || e.version == 6,
        "klsb host share: {} is unsupported KLSB v{}", e.name, e.version);
    anyhow::ensure!(e.nblocks == elems.checked_mul(n_expert as u64).context("klsb host share: block count overflow")? / 256,
        "klsb host share: {} sidecar blocks {} do not match {} experts of {elems} elements", e.name, e.nblocks, n_expert);
    let rec_s = ks.klsb.rec_slice(e).context("klsb host share: record slice unavailable")?;
    let _idx_s = ks.klsb.idx_slice(e).context("klsb host share: index slice unavailable")?;
    let out_width = if e.version == 4 || e.version == 6 { e.idx_width } else { 8 };
    // Validate framing/offsets once before registering the streams for the kernel. The whole-entry range starts at
    // block 0 so its rebased index equals the raw entry index, normalized to the device width; v4 gets one trailing
    // sentinel entry holding the record stream length so the kernel can frame its final block.
    let range = ks.klsb.validated_block_range_with(e, Some(ks.q4), 0, e.nblocks, Some(out_width))
        .with_context(|| format!("klsb host share: malformed sidecar entry {}", e.name))?;
    let mut idx_stage = range.idx;
    if e.version == 4 || e.version == 6 {
        let rec_len = rec_s.len() as u64;
        if out_width == 4 {
            let v = u32::try_from(rec_len).context("klsb host share: v4 u32 index record stream exceeds u32")?;
            idx_stage.extend_from_slice(&v.to_le_bytes());
        } else {
            idx_stage.extend_from_slice(&rec_len.to_le_bytes());
        }
    }
    let need = rec_s.len().checked_add(idx_stage.len()).context("klsb host share: sidecar size overflow")?;
    if used.checked_add(need).is_none_or(|v| v > cap) { return Ok(None); }
    let Some((_, addrs, back)) = stage_pinned_parts(gpu, &[rec_s, &idx_stage])? else { return Ok(None); };
    let flags = crate::backend::klsb_kernel_flags(e.version, out_width, e.v4_bitmap_mode, e.v4_compact_pool);
    Ok(Some((HostMatrix { w, w_stride, rec: addrs[0], idx: addrs[1], elems, flags }, back, need)))
}

/// Translate a tensor contained entirely in one registered span into its device address.
fn host_device_address(data: &[u8], pinned: &[(usize, usize, u64)]) -> Option<u64> {
    let start = data.as_ptr() as usize;
    pinned.iter().find_map(|&(host, len, device)| {
        let offset = start.checked_sub(host)?;
        if offset > len.checked_sub(data.len())? {
            return None;
        }
        device.checked_add(offset as u64)
    })
}

impl HostShare {
    /// Whether `new` can build a share for this model, without registering or allocating anything: `--host-share` at 2
    /// or more, a backend that pins the arena, the model's expert arena there, no hadamard rotation and no LoRA. The
    /// load asks this to size the room the share's hidden buffer takes after the expert slots.
    pub(super) fn will_build(m: &Model, gpu: &dyn Backend) -> bool {
        host_hmin(m) >= 2 && gpu.host_share() && !m.w.g.anon_spans().is_empty()
            && m.cfg.hadamard.is_none() && m.loras.is_empty()
            && (!(gpu.supports_klsb() && m.w.g.klsb().is_some())
                || (!m.w.g.anon_spans().is_empty() && gpu.supports_klsb()))
    }

    /// Bytes `new` allocates on the GPU for this model: the hidden buffer, a `TMAX` x `n_expert_used` i32 table.
    pub(super) fn device_bytes(m: &Model) -> usize { 4 * crate::cpu_worker::TMAX * m.cfg.n_expert_used }

    pub(super) fn new(
        m: &Model,
        gpu: &dyn Backend,
        moe_layers: &[usize],
    ) -> anyhow::Result<Option<HostShare>> {
        let c = &m.cfg;
        let hmin = host_hmin(m);
        // The arena is pinned with or without the share: prompt staging then copies from it with one DMA. This runs
        // before the build conditions, so a model without a share still gets the pinned staging.
        let mut pinned = Vec::new();
        if gpu.host_share() {
            for (host, len) in m.w.g.anon_spans() {
                if let Some(device) = gpu.host_register(host, len)? {
                    pinned.push((host, len, device));
                }
            }
        }
        // `will_build` holds the conditions that do not need the arena registered, and it is what the load asks to
        // size the room after the expert slots, so the two cannot disagree.
        if !Self::will_build(m, gpu) || pinned.is_empty() {
            return Ok(None);
        }
        let device_address = |data: &[u8]| host_device_address(data, &pinned);
        let klsb_model = gpu.supports_klsb() && m.w.g.klsb().is_some();
        let cap = std::env::var("STRATA_KLSB_HOST_SHARE_MB").ok().and_then(|v| v.trim().parse::<usize>().ok())
            .map_or(512usize, |mb| mb) << 20;
        let mut staged = Vec::new();
        let mut staged_bytes = 0usize;
        let mut budget_note = false;
        let mut layers = vec![None; c.n_layer + 1];
        for &il in moe_layers {
            let (Ok(g), Ok(u), Ok(d)) = (
                m.w.layer(il, "ffn_gate_exps.weight"),
                m.w.layer(il, "ffn_up_exps.weight"),
                m.w.layer(il, "ffn_down_exps.weight"),
            ) else {
                continue;
            };
            if g.ty != u.ty || g.data.len() != u.data.len() {
                continue;
            }
            let (Some(gate), Some(up), Some(down)) = (
                device_address(g.data),
                device_address(u.data),
                device_address(d.data),
            ) else {
                continue;
            };
            let (stride_gu, stride_d) = (g.data.len() / c.n_expert, d.data.len() / c.n_expert);
            let klsb = if klsb_model {
                // KLSB host share is exact only with all three matrices' sidecars staged; otherwise leave the whole
                // layer to the CPU exact worker.
                let gt = g.expert(0, c.n_expert);
                let ut = u.expert(0, c.n_expert);
                let dt = d.expert(0, c.n_expert);
                if m.klsb_slice(&gt).is_none() || m.klsb_slice(&ut).is_none() || m.klsb_slice(&dt).is_none() {
                    // A partially sidecar-backed layer cannot run the exact host share for all three matrices.
                    continue;
                }
                let Some((gm, gm_back, gb)) = stage_klsb_matrix(m, gpu, gt, gate, stride_gu, c.n_expert, cap, staged_bytes)? else {
                    if !budget_note { crate::say!("host share: KLSB sidecar staging unavailable or budget exhausted ({cap} MB, STRATA_KLSB_HOST_SHARE_MB); remaining KLSB layers stay on the CPU"); budget_note = true; }
                    continue;
                };
                let Some((um, um_back, ub)) = stage_klsb_matrix(m, gpu, ut, up, stride_gu, c.n_expert, cap, staged_bytes + gb)? else {
                    if !budget_note { crate::say!("host share: KLSB sidecar staging unavailable or budget exhausted ({cap} MB, STRATA_KLSB_HOST_SHARE_MB); remaining KLSB layers stay on the CPU"); budget_note = true; }
                    continue;
                };
                let Some((dm, dm_back, db)) = stage_klsb_matrix(m, gpu, dt, down, stride_d, c.n_expert, cap, staged_bytes + gb + ub)? else {
                    if !budget_note { crate::say!("host share: KLSB sidecar staging unavailable or budget exhausted ({cap} MB, STRATA_KLSB_HOST_SHARE_MB); remaining KLSB layers stay on the CPU"); budget_note = true; }
                    continue;
                };
                staged.extend([gm_back, um_back, dm_back]);
                staged_bytes += gb + ub + db;
                Some([gm, um, dm])
            } else {
                None
            };
            layers[il] = Some(HostLayer {
                gate,
                up_off: up.wrapping_sub(gate) as i64,
                down,
                stride_gu,
                stride_d,
                klsb,
            });
        }
        let n = layers.iter().flatten().count();
        if n == 0 {
            return Ok(None);
        }
        crate::say!(
            "host share: {n} MoE layers read a missed expert over PCIe when a token misses at least {hmin} (--host-share){}",
            if klsb_model { format!("; KLSB sidecar {} MB pinned", staged_bytes >> 20) } else { String::new() }
        );
        // Pass 66 item 5: charge the pinned bus arena into the governor's working-set budget so the zero-copy
        // host reads never push the resident set into a pagefile spill. 0 when the bus path is off.
        if staged_bytes > 0 {
            crate::memory::add_host_share_pinned(staged_bytes as u64);
        }
        Ok(Some(HostShare {
            hid: gpu.zeros::<i32>(Self::device_bytes(m) / 4)?,
            hmin,
            layers,
            _staged: staged,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::{host_device_address, stage_pinned, HostShare};

    #[test]
    fn klsb_host_share_stages_sidecar_and_runs_exact_kernel() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(gpu) = crate::cuda::Gpu::new(0) else { crate::say!("skipping KLSB host-share test: no CUDA device"); return; };
        let dir = std::env::temp_dir().join(format!("strata-klsb-host-share-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.gguf");
        let kpath = dir.join("model.klsb");
        crate::cpu_moe::klsb_test_util::make_moe_gguf(&path, 64, 64, 2, crate::quant::GgmlType::Q4_0, 2, crate::quant::GgmlType::Q4_0, 2);
        let g = crate::gguf::Gguf::open_with_moe_options(&path, crate::gguf::MoeOptions {
            arena: true, host_share: 2, ..crate::gguf::MoeOptions::default()
        }).unwrap();
        if g.anon_spans().is_empty() {
            crate::say!("skipping KLSB host-share test: arena not available on this machine");
            let _ = std::fs::remove_dir_all(&dir);
            return;
        }
        crate::cpu_moe::klsb_test_util::write_klsb_for_q4(&kpath, &g,
            &["blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"]);
        let mut g = g;
        g.attach_klsb(&kpath).unwrap();
        use crate::backend::Backend;
        let b: &dyn Backend = &gpu;
        let m = crate::model::Model::load(&g).unwrap();
        let hs = HostShare::new(&m, b, &[0]).unwrap().expect("KLSB host share builds with staged sidecar");
        let lx = hs.layers[0].expect("layer 0 shares missed experts");
        let hm = lx.klsb.expect("KLSB matrices staged")[0];
        let (rows, cols) = (64usize, 64usize);
        let scale = 0.75f32;
        let ids = vec![0i32];
        let ids_buf = b.zeros::<i32>(1).unwrap(); b.put(&ids, &ids_buf, 0).unwrap();
        let x: Vec<f32> = (0..cols).map(|i| ((i * 29 + 7) % 83) as f32 / 41.0 - 1.0).collect();
        let x_buf = b.zeros::<f32>(cols).unwrap(); b.put(&x, &x_buf, 0).unwrap();
        let y_buf = b.zeros::<f32>(rows).unwrap();
        b.moe_gemv_klsb_host(rows, cols, hm.w, hm.w_stride, hm.rec, hm.idx, hm.elems,
            ids_buf.addr(), 1, x_buf.addr(), cols, 1, y_buf.addr(), scale).unwrap();
        b.sync().unwrap();
        let got = b.get::<f32>(&y_buf, 0, rows).unwrap();
        let t = m.w.layer(0, "ffn_gate_exps.weight").unwrap().expert(0, 2);
        let ks = m.klsb_slice(&t).unwrap();
        let xr = crate::klsb::bf16_round_vec(&x);
        for r in 0..rows {
            let mut row = vec![0f32; cols];
            ks.reconstruct_row_f32(r, cols, &mut row);
            let want = crate::klsb::exact_dot_row(&row, &xr) * scale;
            assert_eq!(got[r].to_bits(), want.to_bits(), "host-share gate row {r}");
        }
        drop(gpu);
        drop(hs);
        drop(m);
        drop(g);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn klsb_v4_host_share_stages_sidecar_and_runs_exact_kernel() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use crate::backend::Backend;
        for (ci, (bitmap, compact, force_w)) in [(false, false, 4u8), (true, true, 8u8)].into_iter().enumerate() {
            let Ok(gpu) = crate::cuda::Gpu::new(0) else { crate::say!("skipping KLSB v4 host-share test: no CUDA device"); return; };
            let b: &dyn Backend = &gpu;
            let dir = std::env::temp_dir().join(format!("strata-klsb-v4-host-share-{}-{ci}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let path = dir.join("model.gguf");
            let kpath = dir.join("model.klsb");
            crate::cpu_moe::klsb_test_util::make_moe_gguf(&path, 64, 64, 2, crate::quant::GgmlType::Q4_0, 2, crate::quant::GgmlType::Q4_0, 2);
            let mut g = crate::gguf::Gguf::open_with_moe_options(&path, crate::gguf::MoeOptions {
                arena: true, host_share: 2, ..crate::gguf::MoeOptions::default()
            }).unwrap();
            if g.anon_spans().is_empty() {
                crate::say!("skipping KLSB v4 host-share test: arena not available on this machine");
                let _ = std::fs::remove_dir_all(&dir);
                return;
            }
            let names = ["blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"];
            crate::expert_cache::klsb_v4_test::write_klsb_v4_for_q4(&kpath, &g, &names, bitmap, compact, Some(force_w));
            g.attach_klsb(&kpath).unwrap();
            let m = crate::model::Model::load(&g).unwrap();
            let hs = HostShare::new(&m, b, &[0]).unwrap().expect("KLSB v4 host share builds with staged sidecar");
            let lx = hs.layers[0].expect("layer 0 shares missed experts");
            let hm = lx.klsb.expect("KLSB matrices staged")[0];
            assert_eq!(hm.flags, crate::backend::klsb_kernel_flags(4, force_w, bitmap, compact));
            let (rows, cols) = (64usize, 64usize);
            let scale = 0.75f32;
            let ids = vec![1i32];
            let ids_buf = b.zeros::<i32>(1).unwrap(); b.put(&ids, &ids_buf, 0).unwrap();
            let x: Vec<f32> = (0..cols).map(|i| ((i * 29 + 7) % 83) as f32 / 41.0 - 1.0).collect();
            let x_buf = b.zeros::<f32>(cols).unwrap(); b.put(&x, &x_buf, 0).unwrap();
            let y_buf = b.zeros::<f32>(rows).unwrap();
            b.moe_gemv_klsb_host_mode(rows, cols, hm.w, hm.w_stride, hm.rec, hm.idx, hm.elems,
                ids_buf.addr(), 1, x_buf.addr(), cols, 1, y_buf.addr(), scale, hm.flags).unwrap();
            b.sync().unwrap();
            let got = b.get::<f32>(&y_buf, 0, rows).unwrap();
            let t = m.w.layer(0, "ffn_gate_exps.weight").unwrap().expert(1, 2);
            let ks = m.klsb_slice(&t).unwrap();
            let xr = crate::klsb::bf16_round_vec(&x);
            for r in 0..rows {
                let mut row = vec![0f32; cols];
                ks.reconstruct_row_f32(r, cols, &mut row);
                let want = crate::klsb::exact_dot_row(&row, &xr) * scale;
                assert_eq!(got[r].to_bits(), want.to_bits(), "v4 host-share gate bitmap={bitmap} compact={compact} w={force_w} row {r}");
            }
            drop(hs);
            drop(m);
            drop(g);
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn staged_sidecar_pinned_buffer_registers_for_cuda() {
        let _guard = crate::gpu_model::PREFILL_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(gpu) = crate::cuda::Gpu::new(0) else { crate::say!("skipping host-share staging test: no CUDA device"); return; };
        let bytes: Vec<u8> = (0..8192).map(|i| (i * 37 % 251) as u8).collect();
        if let Some((dev, backing)) = stage_pinned(&gpu, &bytes).unwrap() {
            assert_ne!(dev, 0, "registered pinned host buffer has a device address");
            let base = backing.as_ptr() as usize;
            let off = base.next_multiple_of(4096) - base;
            assert_eq!(&backing[off..off + bytes.len()], &bytes[..]);
        }
    }

    #[test]
    fn host_device_address_uses_the_cuda_base_of_each_span() {
        let bytes = [0u8; 16];
        let host = bytes.as_ptr() as usize;
        let spans = [(host, 4, 0x1000), (host + 8, 4, 0x2000)];

        assert_eq!(host_device_address(&bytes[2..4], &spans), Some(0x1002));
        assert_eq!(host_device_address(&bytes[9..12], &spans), Some(0x2001));
        assert_eq!(host_device_address(&bytes[3..5], &spans), None);
        assert_eq!(host_device_address(&bytes[7..9], &spans), None);
        assert_eq!(host_device_address(&bytes[2..10], &spans), None);
    }
}

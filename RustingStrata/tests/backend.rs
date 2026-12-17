mod common;

#[test]
fn memory_ops_round_trip() {
    for (bk, g) in common::backends() {
        eprintln!("backend {bk}");
        let a = g.zeros::<f32>(8).unwrap();
        assert_eq!(a.len(), 32);
        assert_eq!(g.get::<f32>(&a, 0, 8).unwrap(), [0.0; 8]);
        g.put(&[1.0f32, 2.0, 3.0], &a, 2).unwrap();
        assert_eq!(g.get::<f32>(&a, 0, 6).unwrap(), [0.0, 0.0, 1.0, 2.0, 3.0, 0.0]);
        let b = g.zeros::<f32>(4).unwrap();
        g.dtod(&a, 8, &b, 4, 12).unwrap();
        assert_eq!(g.get::<f32>(&b, 0, 4).unwrap(), [0.0, 1.0, 2.0, 3.0]);
        g.memset(&a).unwrap();
        assert_eq!(g.get::<f32>(&a, 0, 8).unwrap(), [0.0; 8]);
        // A slice clears only its own bytes (issue 348: Vulkan cleared the whole buffer and wiped the experts).
        g.put(&[1u8; 32], &a, 0).unwrap();
        g.memset(&rusting_strata::backend::Buf::new(a.addr() + 8, 14, a.clone())).unwrap();
        let mut want = [1u8; 32];
        want[8..22].fill(0);
        assert_eq!(g.get::<u8>(&a, 0, 32).unwrap(), want, "{bk}");
        assert!(g.put(&[0f32; 9], &a, 0).is_err(), "a copy past the end must fail");
        let (free, total) = g.mem_info().unwrap();
        assert!(free > 0 && free <= total);
    }
}

/// `alloc_host_gpu_reads`: host memory the GPU reads over PCIe (HIP: non-coherent) has a device address and
/// round-trips through `htod`/`dtoh`.
#[test]
fn host_cache_gpu_reads_round_trip() {
    for (bk, g) in common::backends() {
        let len = 1 << 20;
        let Ok(b) = g.alloc_host_gpu_reads(len) else { eprintln!("{bk}: no host allocation"); continue };
        let src: Vec<u8> = (0..len).map(|i: usize| (i.wrapping_mul(31) ^ (i >> 8)) as u8).collect();
        g.htod(&src, &b, 0).unwrap();
        let mut dst = vec![0u8; len];
        g.dtoh(&b, 0, &mut dst).unwrap();
        assert_eq!(dst, src, "{bk}");
    }
}

/// The device timer that balances `--prefill-cpu`'s CPU share reads back. Built for CUDA 13, cudarc reads it with
/// cuEventElapsedTime_v2 (driver 570 and newer), which panicked on driver 550.
#[test]
fn device_timer_reads_back() {
    for (bk, g) in common::backends() {
        let Some(mut t) = g.device_timer().unwrap() else { continue };
        let a = g.zeros::<f32>(1 << 20).unwrap();
        g.memset(&a).unwrap();
        t.stop().unwrap();
        let d = t.elapsed().unwrap();
        assert!(d < std::time::Duration::from_secs(10), "{bk}: {d:?}");
    }
}

#[test]
fn large_copies_round_trip() {
    for (bk, g) in common::backends() {
        eprintln!("backend {bk}");
        let v: Vec<u32> = (0..20u32 << 20).map(|i| i.wrapping_mul(2654435761)).collect(); // 80 MB, past one staging chunk
        let a = g.zeros::<u32>(v.len() + 1).unwrap();
        g.put(&v, &a, 1).unwrap();
        let b = g.zeros::<u32>(v.len() + 1).unwrap();
        g.dtod(&a, 0, &b, 0, a.len()).unwrap();
        assert!(g.get::<u32>(&b, 1, v.len()).unwrap() == v);
    }
}

#[test]
fn graph_records_once_and_replays() {
    for (bk, g) in common::backends() {
        eprintln!("backend {bk}");
        if std::env::var_os("STRATA_NO_GRAPH").is_some() { return; }
        let (x, y) = (g.zeros::<f32>(4).unwrap(), g.zeros::<f32>(4).unwrap());
        g.put(&[1.0f32, 2.0, 3.0, 4.0], &y, 0).unwrap();
        let mut calls = 0;
        for _ in 0..3 { g.graph(5, &mut || { calls += 1; g.add(x.addr(), y.addr(), 4) }).unwrap(); }
        assert_eq!(calls, 1, "f runs only when recording");
        assert_eq!(g.get::<f32>(&x, 0, 4).unwrap(), [3.0, 6.0, 9.0, 12.0]);
        // A dropped graph is recorded again, and a drop of an unknown key does nothing.
        g.graph_drop(5).unwrap();
        g.graph_drop(6).unwrap();
        for _ in 0..2 { g.graph(5, &mut || { calls += 1; g.add(x.addr(), y.addr(), 4) }).unwrap(); }
        assert_eq!(calls, 2, "f runs again after the drop");
        assert_eq!(g.get::<f32>(&x, 0, 4).unwrap(), [5.0, 10.0, 15.0, 20.0]);
    }
}

#[test]
fn host_mailbox_is_shared_with_kernels() {
    for (bk, g) in common::backends() {
        eprintln!("backend {bk}");
        let (mb, host) = g.host_mailbox(4).unwrap();
        let ones = g.zeros::<f32>(4).unwrap();
        g.put(&[1.0f32; 4], &ones, 0).unwrap();
        unsafe { host.cast::<f32>().write_volatile(2.0) };
        g.add(mb.addr(), ones.addr(), 4).unwrap(); // the kernel reads and writes host memory
        g.sync().unwrap();
        let got: Vec<f32> = (0..4).map(|i| unsafe { host.cast::<f32>().add(i).read_volatile() }).collect();
        assert_eq!(got, [3.0, 1.0, 1.0, 1.0]);
    }
}

/// The Workgroup shared-memory accounting of the committed SPIR-V: no model, no GPU, no pipeline.
/// `gemmi_dp`'s table arrays are sized by the weight type `T` and the super-block bytes `SBB`; its KS (16 or 32) is
/// the difference between the two values, the measured sizes of the committed SPIR-V.
#[test]
fn shared_memory_matches_the_committed_spirv() {
    let q2k = [0, 10, 84, 0, 0];  // T = Q2_K (10), SBB = 84: KS = 16
    let iq3s = [0, 21, 110, 0, 0];  // T = IQ3_S (21), SBB = 110: KS = 32
    assert_eq!(rusting_strata::vulkan::spv_smem::shared_bytes("gemmi_dp", &q2k, 0).unwrap(), 49152, "gemmi_dp with Q2_K");
    assert_eq!(rusting_strata::vulkan::spv_smem::shared_bytes("gemmi_dp", &iq3s, 0).unwrap(), 40960, "gemmi_dp with IQ3_S");
    // The COOP variant reads the IQ tables from the buffer too: a shared copy asked for 49168 bytes (Xid 13 on a V100).
    assert_eq!(rusting_strata::vulkan::spv_smem::shared_bytes("gemmi", &q2k, 0).unwrap(), 49152, "gemmi with Q2_K");
    assert_eq!(rusting_strata::vulkan::spv_smem::shared_bytes("gemmi_16", &q2k, 0).unwrap(), 40960, "gemmi_16 with Q2_K");
    assert_eq!(rusting_strata::vulkan::spv_smem::shared_bytes("gemmi_s_16", &q2k, 0).unwrap(), 20992, "gemmi_s_16 with Q2_K");
    assert_eq!(rusting_strata::vulkan::spv_smem::shared_bytes("klsb_matvec", &[], 0).unwrap(), 8192);
    assert_eq!(rusting_strata::vulkan::spv_smem::shared_bytes("klsb_gemv_rows", &[], 0).unwrap(), 8192);
    assert_eq!(rusting_strata::vulkan::spv_smem::shared_bytes("klsb_moe_gemv", &[], 0).unwrap(), 1024);
    assert_eq!(rusting_strata::vulkan::spv_smem::shared_bytes("klsb_dequant", &[], 0).unwrap(), 0);
    assert_eq!(rusting_strata::vulkan::spv_smem::shared_bytes("klsb_gemm_grouped", &[], 0).unwrap(), 8192);
}

/// The refusal `Vk::pipeline` raises before it creates anything: kernel, specialization, bytes needed and limit.
/// A smaller limit stands in for an oversized specialization, so no doctored shader is needed; no backend, model
/// buffer or pipeline exists while this runs.
#[test]
fn shared_memory_refusal_names_kernel_spec_bytes_and_limit() {
    use rusting_strata::vulkan::spv_smem::check_shared_memory;
    let spec = [0u32, 10, 84, 0, 0];
    let e = format!("{:#}", check_shared_memory("gemmi_dp", &spec, 0, 0, 40960).unwrap_err());
    for want in ["gemmi_dp", "[0, 10, 84, 0, 0]", "49152", "40960", "maxComputeSharedMemorySize"] {
        assert!(e.contains(want), "{e:?} does not contain {want:?}");
    }
    // Exactly at the limit is accepted: the V100 reports 49152 and `gemmi_dp` with Q2_K needs 49152.
    assert_eq!(check_shared_memory("gemmi_dp", &spec, 0, 0, 49152).unwrap(), 49152);
}

/// The preflight over the reference model's weight types only (no weights uploaded): every pair must fit. Skips
/// cleanly without the model or a Vulkan device; the V100 window runs it for real.
#[test]
fn preflight_of_the_reference_model() {
    let Some(model) = common::model_path() else { return };
    let Ok(g) = common::vk_new() else { return eprintln!("SKIP: no Vulkan device"); };
    let gg = rusting_strata::gguf::Gguf::open(&model).unwrap();
    let types = rusting_strata::gpu_model::gpu_weight_types(&gg);
    assert!(!types.is_empty(), "no GPU weight type in {}", model.display());
    g.preflight(&types, true).unwrap();
}

/// The committed SPIR-V is what `tools/gen_spirv.sh` makes from the shaders now.
#[test]
fn spirv_is_fresh() {
    let ver = match std::process::Command::new("glslc").arg("--version").output() {
        Ok(o) => String::from_utf8_lossy(&o.stdout).trim().replace(['\r', '\n'], " | "),
        Err(_) => return eprintln!("SKIP: no glslc"),
    };
    let tmp = std::env::temp_dir().join(format!("strata-spv-{}", std::process::id()));
    let st = std::process::Command::new("sh").arg("tools/gen_spirv.sh").arg(&tmp).status().unwrap();
    assert!(st.success(), "tools/gen_spirv.sh failed with glslc: {ver}");
    let names = |d: &std::path::Path| { let mut v: Vec<_> = std::fs::read_dir(d).unwrap().map(|e| e.unwrap().file_name()).collect(); v.sort(); v };
    let committed = std::path::Path::new("src/vulkan/spv");
    assert_eq!(names(&tmp), names(committed), "run tools/gen_spirv.sh");
    for n in names(&tmp) {
        assert!(std::fs::read(tmp.join(&n)).unwrap() == std::fs::read(committed.join(&n)).unwrap(),
            "{n:?} is stale with glslc ({ver}): run tools/gen_spirv.sh with shaderc v2026.4 / glslang 16.6.0 / spirv-tools v2026.4 (Vulkan SDK 1.4.363.0 glslc)");
    }
    std::fs::remove_dir_all(&tmp).unwrap();
}

/// `src/vulkan/shaders/tables.glsl` is generated by `vulkan::iq_tables`; `STRATA_WRITE_TABLES=1` rewrites it.
#[test]
fn glsl_tables_are_fresh() {
    let want = rusting_strata::vulkan::iq_tables().1;
    let path = "src/vulkan/shaders/tables.glsl";
    if std::env::var_os("STRATA_WRITE_TABLES").is_some() { std::fs::write(path, &want).unwrap(); }
    assert!(std::fs::read_to_string(path).unwrap_or_default() == want, "{path} is stale: rerun with STRATA_WRITE_TABLES=1");
}

#[test]
fn batched_quantized_gemm_uses_prepared_x() {
    use rusting_strata::backend::SAME_X;
    use rusting_strata::quant::GgmlType;
    use rusting_strata::weights::Tensor;

    let data = include_bytes!("fixtures/Q4_K.raw").repeat(8);
    let weight = Tensor { ty: GgmlType::Q4K, cols: 256, rows: 64, data: &data, scale: 1.0 };
    assert_eq!(data.len(), weight.ty.row_bytes(256) * 64);
    let n = 128;
    let input: Vec<f32> = (0..n * 256).map(|i| (i % 127) as f32 / 63.0 - 1.0).collect();
    for (backend, gpu) in common::backends() {
        let weight = gpu.upload(&weight).unwrap();
        let x = common::up(&*gpu, &input);
        let y = gpu.zeros::<f32>(n * 64).unwrap();
        gpu.prequant_gemm_x(&weight, n, x.addr(), 256).unwrap();
        gpu.prequant_gemm_x(&weight, n, x.addr(), 256).unwrap();
        gpu.batch(&mut || gpu.gemm_dense(&weight, n, x.addr(), 256, y.addr(), 64, SAME_X)).unwrap();
        let got = common::down::<f32>(&*gpu, &y);

        let expected = gpu.zeros::<f32>(n * 64).unwrap();
        gpu.gemm_dense(&weight, n, x.addr(), 256, expected.addr(), 64, 0).unwrap();
        let expected = common::down::<f32>(&*gpu, &expected);
        assert!(got.iter().any(|v| v.abs() > 1e-5), "{backend}: empty GEMM result");
        assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{backend}: batched result differs from non-batched GEMM");

        // New rows at the same address: a GEMM without SAME_X quantizes them again.
        let input2: Vec<f32> = input.iter().map(|v| 0.5 - v * v).collect();
        let gemm = |x: u64| {
            let y = gpu.zeros::<f32>(n * 64).unwrap();
            gpu.gemm_dense(&weight, n, x, 256, y.addr(), 64, 0).unwrap();
            common::down::<f32>(&*gpu, &y).iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        };
        let want = gemm(common::up(&*gpu, &input2).addr());
        gemm(x.addr());
        gpu.put(&input2, &x, 0).unwrap();
        assert!(gemm(x.addr()) == want, "{backend}: GEMM used the quantization of the rows x held before");
    }
}

/// Q8_0 dense GEMM speed for batched-decode widths (`--ignored`): GB/s of weight read per call.
#[test]
#[ignore]
fn gemm_speed() {
    use rusting_strata::backend::BATCHED;
    use rusting_strata::quant::GgmlType;
    use rusting_strata::weights::Tensor;
    for (rows, cols) in [(12288usize, 2048usize), (2048, 6144), (4096, 4096)] {
        let mut data = vec![0u8; GgmlType::Q8_0.row_bytes(cols as u64) * rows];
        for (i, b) in data.chunks_mut(34).enumerate() {
            b[0] = 0; b[1] = 0x20;
            for (j, v) in b[2..].iter_mut().enumerate() { *v = ((i * 7 + j * 13) % 255) as u8; }
        }
        let t = Tensor { ty: GgmlType::Q8_0, cols, rows, data: &data, scale: 1.0 };
        for (bk, g) in common::backends() {
            let w = g.upload(&t).unwrap();
            let x = common::up(&*g, &(0..64 * cols).map(|i| (i % 97) as f32 / 50.0 - 1.0).collect::<Vec<_>>());
            let y = g.zeros::<f32>(64 * rows).unwrap();
            for nt in [1usize, 2, 4, 8] {
                let run = || if nt == 1 { g.gemv(&w, x.addr(), y.addr()).unwrap() } else { g.gemvn(&w, x.addr(), cols, y.addr(), rows, nt).unwrap() };
                for _ in 0..50 { run(); }
                g.sync().unwrap();
                let t0 = std::time::Instant::now();
                for _ in 0..300 { run(); }
                g.sync().unwrap();
                let us = t0.elapsed().as_secs_f64() * 1e6 / 300.0;
                println!("gemm_speed {bk} {rows}x{cols} gemv nt {nt}: {us:7.1} us, {:5.0} GB/s", data.len() as f64 / us / 1e3);
            }
            for n in [1usize, 8, 16, 32, 64] {
                for flag in [0, BATCHED] {
                    let run = || g.gemm_dense(&w, n, x.addr(), cols, y.addr(), rows, flag).unwrap();
                    for _ in 0..50 { run(); }
                    g.sync().unwrap();
                    let it = 300;
                    let t0 = std::time::Instant::now();
                    for _ in 0..it { run(); }
                    g.sync().unwrap();
                    let us = t0.elapsed().as_secs_f64() * 1e6 / it as f64;
                    println!("gemm_speed {bk} {rows}x{cols} n {n:2} {}: {us:7.1} us, {:5.0} GB/s", if flag == 0 { "plain  " } else { "batched" }, data.len() as f64 / us / 1e3);
                }
            }
        }
    }
}

#[test]
fn pin_host_rw_dtoh_async_and_beside_active_roundtrip() {
    for (bk, g) in common::backends() {
        let len = 1 << 20; // 1 MiB (> RING_MIN so htod exercises host_is_pinned)
        let src: Vec<u8> = (0..len).map(|i: usize| (i.wrapping_mul(31) ^ (i >> 8)) as u8).collect();
        let mut dst = vec![0u8; len];
        let pinned = g.pin_host_rw(&dst).unwrap();
        if bk == "cuda" {
            assert!(pinned, "cuda pin_host_rw must succeed on host Vec");
            // Re-pinning the same range must hit the existing (addr, len) record without overflow or error.
            assert!(g.pin_host_rw(&dst).unwrap());
        }
        let dev = g.alloc(len).unwrap();
        // Exercise htod from the pinned rw buffer too (checks host_is_pinned on self.pinned).
        g.htod(&dst, &dev, 0).unwrap();
        g.htod(&src, &dev, 0).unwrap();
        g.dtoh_async(&dev, 0, &mut dst).unwrap();
        g.sync().unwrap();
        assert_eq!(dst, src, "{bk} dtoh_async roundtrip mismatch");
        g.unpin_host(&dst);

        assert!(!g.beside_active(), "{bk} beside_active outside beside");
        if g.beside_overlaps() {
            g.beside(&mut || {
                assert!(g.beside_active(), "{bk} beside_active in outer beside");
                g.beside(&mut || {
                    assert!(g.beside_active(), "{bk} beside_active in nested beside");
                    Ok(())
                })?;
                assert!(g.beside_active(), "{bk} beside_active restored after nested beside");
                Ok(())
            }).unwrap();
            g.beside_join().unwrap();
            assert!(!g.beside_active(), "{bk} beside_active cleared after outer beside");
        }
    }
}

#[test]
fn dflash_capture_interleaves_layers_across_tiles() {
    for (bk, g) in common::backends() {
        let (n, nt, tile, layers) = (259, 11, 3, 5);
        for hc in [0usize, 4] {
            let count = nt * n * hc.max(1);
            let input: Vec<f32> = (0..count).map(|i| (i % 79) as f32 - 40.).collect();
            let x = g.zeros::<f32>(count).unwrap();
            g.put(&input, &x, 0).unwrap();
            let gate = g.zeros::<f32>(tile * n * hc.max(1)).unwrap();
            g.put(&vec![12f32; tile * n * hc.max(1)], &gate, 0).unwrap();
            let scratch = g.zeros::<f32>(tile * n).unwrap();
            let dst = g.zeros::<f32>(nt * layers * n).unwrap();
            g.dflash_capture(&x, &dst, &gate, &scratch, n, hc, nt, 3, layers).unwrap();
            let got = g.get::<f32>(&dst, 0, nt * layers * n).unwrap();
            let mut want = vec![0f32; got.len()];
            for t in 0..nt {
                for i in 0..n {
                    want[(t * layers + 3) * n + i] = if hc == 0 { input[t * n + i] } else {
                        (0..hc).map(|c| input[(t * hc + c) * n + i] / (1. + (-12f32).exp()) / hc as f32).sum()
                    };
                }
            }
            for (j, (&a, b)) in got.iter().zip(want).enumerate() {
                assert!((a - b).abs() < 1e-5, "{bk} hc={hc} at {j}: {a} vs {b}");
            }
        }
    }
}

/// Synthetic Q4_0 blocks plus a matching KLSB v2 record/index stream and the exact BF16-widened weights.
fn synthetic_klsb(rows: usize, cols: usize, mut seed: u64) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<f32>) {
    use rusting_strata::klsb::bf16_ceil_bits;
    let elems = rows * cols;
    assert_eq!(elems % 256, 0, "synthetic KLSB expects whole 256-element blocks");
    let nblocks = elems / 256;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    let mut q4 = vec![0u8; elems / 32 * 18];
    for g in 0..elems / 32 {
        let d = 0.03125f32 * (1.0 + (rnd() % 8) as f32 * 0.25);
        let bits = half::f16::from_f32(d).to_bits();
        q4[g * 18] = bits as u8;
        q4[g * 18 + 1] = (bits >> 8) as u8;
        for i in 0..16 { q4[g * 18 + 2 + i] = (rnd() & 0xFF) as u8; }
    }
    let mut target = vec![0u16; elems];
    let mut rec_stream = Vec::new();
    let mut idx_bytes = Vec::new();
    for b in 0..nblocks {
        let mut bmp = [0u8; 32];
        let mut lo = [0u8; 256];
        let mut pool: Vec<u16> = Vec::new();
        for local in 0..256 {
            let global = b * 256 + local;
            let group = global / 32;
            let p = global % 32;
            let qb = &q4[group * 18..group * 18 + 18];
            let d = half::f16::from_le_bytes([qb[0], qb[1]]).to_f32();
            let qn = if p < 16 { qb[2 + p] & 0x0F } else { qb[2 + p - 16] >> 4 };
            let anchor = bf16_ceil_bits(((qn as f32 - 8.0) - 0.5) * d);
            let bits = if rnd() % 11 == 0 {
                bmp[local >> 3] |= 1 << (7 - (local & 7));
                lo[local] = (rnd() & 0xFF) as u8;
                let v = 0x3C00u16.wrapping_add((rnd() % 0x0800) as u16);
                pool.push(v);
                v
            } else {
                let delta = (rnd() & 0xFF) as u8;
                lo[local] = delta;
                let mask: i32 = if anchor >> 15 != 0 { -1 } else { 0 };
                (anchor as i32 + ((delta as i32 ^ mask) - mask)) as u16
            };
            target[global] = bits;
        }
        idx_bytes.extend_from_slice(&(rec_stream.len() as u64).to_le_bytes());
        rec_stream.extend_from_slice(&bmp);
        rec_stream.extend_from_slice(&lo);
        for v in &pool { rec_stream.extend_from_slice(&v.to_le_bytes()); }
    }
    let weights: Vec<f32> = target.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
    (q4, rec_stream, idx_bytes, weights)
}

fn vk_klsb_tensor(b: &dyn rusting_strata::backend::Backend, q4: &[u8], rec: &[u8], idx: &[u8], rows: usize, cols: usize,
                  scale: f32, elem_base: u64, block_base: u64) -> rusting_strata::backend::GpuTensor {
    use rusting_strata::backend::{GpuTensor, KlsbSide};
    use rusting_strata::quant::GgmlType;
    let q4b = b.alloc(q4.len()).unwrap();
    b.htod(q4, &q4b, 0).unwrap();
    let recb = b.alloc(rec.len()).unwrap();
    b.htod(rec, &recb, 0).unwrap();
    let idxb = b.alloc(idx.len()).unwrap();
    b.htod(idx, &idxb, 0).unwrap();
    let mut gt = GpuTensor::new(GgmlType::Q4_0, rows, cols, q4b).with_scale(scale);
    gt.klsb = Some(KlsbSide::v2(recb, idxb, elem_base, block_base));
    gt
}

fn klsb_dense_ref(weights: &[f32], rows: usize, cols: usize, x: &[f32], x_stride: usize, nt: usize, scale: f32) -> Vec<f32> {
    let mut out = vec![0f32; nt * rows];
    for t in 0..nt {
        let xr = rusting_strata::klsb::bf16_round_vec(&x[t * x_stride..t * x_stride + cols]);
        for r in 0..rows {
            out[t * rows + r] = rusting_strata::klsb::exact_dot_row(&weights[r * cols..(r + 1) * cols], &xr) * scale;
        }
    }
    out
}

#[test]
fn vulkan_klsb_dense_rows_dequant_match_cpu() {
    use rusting_strata::backend::Backend;
    use rusting_strata::ops::silu;
    let vk = match common::vk_new() { Ok(v) => v, Err(e) => { eprintln!("SKIP: no Vulkan device: {e:#}"); return; } };
    let b: &dyn Backend = &vk;
    assert!(b.supports_klsb());
    assert!(b.supports_klsb_grouped());

    let (rows, cols, scale) = (6usize, 256usize, 0.875f32);
    let (q4, rec, idx, weights) = synthetic_klsb(rows, cols, 0x1234_5678);
    let gt = vk_klsb_tensor(b, &q4, &rec, &idx, rows, cols, scale, 0, 0);

    let nt = 9usize;
    let (xs, ys) = (cols + 7, rows + 5);
    let x: Vec<f32> = (0..nt * xs).map(|i| {
        if i % xs < cols { ((i * 37 % 101) as f32 - 50.0) * 0.013 } else { 999.0 }
    }).collect();
    let xb = common::up(b, &x);
    let want = klsb_dense_ref(&weights, rows, cols, &x, xs, nt, scale);
    let y_init: Vec<f32> = (0..nt * ys).map(|i| (i * 17 % 53) as f32 * 0.031 - 0.7).collect();
    let ybuf = b.zeros::<f32>(nt * ys).unwrap();

    // act 0: store.
    b.put(&y_init, &ybuf, 0).unwrap();
    b.gemm_dense(&gt, nt, xb.addr(), xs, ybuf.addr(), ys, 0).unwrap();
    b.sync().unwrap();
    let got = b.get::<f32>(&ybuf, 0, nt * ys).unwrap();
    for t in 0..nt {
        for r in 0..rows {
            let (g, w) = (got[t * ys + r], want[t * rows + r]);
            assert_eq!(g.to_bits(), w.to_bits(), "dense act0 t={t} r={r}: {g} vs {w}");
        }
        for r in rows..ys {
            assert_eq!(got[t * ys + r].to_bits(), y_init[t * ys + r].to_bits(), "dense wrote past row end t={t} r={r}");
        }
    }

    // act 1: silu(y_old) * result.
    b.put(&y_init, &ybuf, 0).unwrap();
    b.gemm_dense(&gt, nt, xb.addr(), xs, ybuf.addr(), ys, 1).unwrap();
    b.sync().unwrap();
    let got = b.get::<f32>(&ybuf, 0, nt * ys).unwrap();
    for t in 0..nt {
        for r in 0..rows {
            let y0 = y_init[t * ys + r];
            let w = silu(y0) * want[t * rows + r];
            let g = got[t * ys + r];
            assert!((g - w).abs() <= 2e-5 * w.abs().max(1.0), "dense act1 t={t} r={r}: {g} vs {w}");
        }
    }

    // act 2: y_old + result.
    b.put(&y_init, &ybuf, 0).unwrap();
    b.gemm_dense(&gt, nt, xb.addr(), xs, ybuf.addr(), ys, 2).unwrap();
    b.sync().unwrap();
    let got = b.get::<f32>(&ybuf, 0, nt * ys).unwrap();
    for t in 0..nt {
        for r in 0..rows {
            let w = y_init[t * ys + r] + want[t * rows + r];
            assert_eq!(got[t * ys + r].to_bits(), w.to_bits(), "dense act2 t={t} r={r}");
        }
    }

    // prequant_gemm_x is a no-op for a sidecar tensor, and gemvq ignores a supplied (garbage) xq.
    b.prequant_gemm_x(&gt, nt, xb.addr(), xs).unwrap();
    let xq = b.zeros::<u8>(nt * cols * 9 / 8).unwrap();
    b.put(&vec![0x5au8; nt * cols * 9 / 8], &xq, 0).unwrap();
    let yq = b.zeros::<f32>(nt * ys).unwrap();
    b.gemvq(&gt, xb.addr(), xs, xq.addr(), yq.addr(), ys, nt).unwrap();
    b.sync().unwrap();
    let got = b.get::<f32>(&yq, 0, nt * ys).unwrap();
    for t in 0..nt {
        for r in 0..rows {
            assert_eq!(got[t * ys + r].to_bits(), want[t * rows + r].to_bits(), "gemvq sidecar ignores xq t={t} r={r}");
        }
    }
    // gemvq2 with a sidecar tensor falls back to two exact gemvq launches.
    let ya = b.zeros::<f32>(nt * rows).unwrap();
    let yb = b.zeros::<f32>(nt * rows).unwrap();
    b.gemvq2(&gt, &gt, xb.addr(), xs, xq.addr(), ya.addr(), yb.addr(), nt).unwrap();
    b.sync().unwrap();
    for y in [&ya, &yb] {
        let got = b.get::<f32>(y, 0, nt * rows).unwrap();
        for i in 0..nt * rows {
            assert_eq!(got[i].to_bits(), want[i].to_bits(), "gemvq2 sidecar fallback");
        }
    }

    // gemv_rows_n: multiple tokens, duplicate ids, x_stride padding, and a negative id left untouched.
    let ids = vec![3i32, 0, 3, 5, -1];
    let n_rows = ids.len();
    let idsb = common::up(b, &ids);
    let sentinel = -123.25f32;
    let ysent: Vec<f32> = vec![sentinel; nt * n_rows];
    let yr = b.zeros::<f32>(nt * n_rows).unwrap();
    b.put(&ysent, &yr, 0).unwrap();
    b.gemv_rows_n(&gt, xb.addr(), xs, 0, idsb.addr(), n_rows, yr.addr(), nt).unwrap();
    b.sync().unwrap();
    let got = b.get::<f32>(&yr, 0, nt * n_rows).unwrap();
    for t in 0..nt {
        for i in 0..n_rows {
            let w = if ids[i] < 0 { sentinel } else { want[t * rows + ids[i] as usize] };
            assert_eq!(got[t * n_rows + i].to_bits(), w.to_bits(), "gemv_rows_n t={t} i={i} id={}", ids[i]);
        }
    }
    let x0 = common::up(b, &x[..cols]);
    let y1 = b.zeros::<f32>(n_rows).unwrap();
    b.put(&ysent[..n_rows], &y1, 0).unwrap();
    b.gemv_rows(&gt, x0.addr(), idsb.addr(), n_rows, y1.addr()).unwrap();
    b.sync().unwrap();
    let got = b.get::<f32>(&y1, 0, n_rows).unwrap();
    for i in 0..n_rows {
        let w = if ids[i] < 0 { sentinel } else { want[ids[i] as usize] };
        assert_eq!(got[i].to_bits(), w.to_bits(), "gemv_rows i={i}");
    }

    // dequant.
    let out = b.zeros::<f32>(rows * cols).unwrap();
    b.dequant(&gt, rows, out.addr()).unwrap();
    b.sync().unwrap();
    let got = b.get::<f32>(&out, 0, rows * cols).unwrap();
    for i in 0..rows * cols {
        assert_eq!(got[i].to_bits(), (weights[i] * scale).to_bits(), "dequant i={i}");
    }

    // Row-aligned subview whose sidecar elem_base (128) is not a multiple of the 256-element block.
    let (fq4, frec, fidx, fw) = synthetic_klsb(4, 128, 0xdead_beef);
    let row_bytes = 128 / 32 * 18;
    let (srows, scols, elem_base, block_base) = (2usize, 128usize, 128u64, 0u64);
    let q4s = &fq4[72..72 + 2 * row_bytes];
    let sw = &fw[128..128 + 2 * 128];
    let sgt = vk_klsb_tensor(b, q4s, &frec, &fidx[..16], srows, scols, scale, elem_base, block_base);
    let snt = 5usize;
    let sxs = scols + 3;
    let sx: Vec<f32> = (0..snt * sxs).map(|i| ((i * 29 % 83) as f32 - 41.0) * 0.017).collect();
    let sxb = common::up(b, &sx);
    let swant = klsb_dense_ref(sw, srows, scols, &sx, sxs, snt, scale);
    let sybuf = b.zeros::<f32>(snt * (srows + 2)).unwrap();
    b.gemm_dense(&sgt, snt, sxb.addr(), sxs, sybuf.addr(), srows + 2, 0).unwrap();
    b.sync().unwrap();
    let sgot = b.get::<f32>(&sybuf, 0, snt * (srows + 2)).unwrap();
    for t in 0..snt {
        for r in 0..srows {
            assert_eq!(sgot[t * (srows + 2) + r].to_bits(), swant[t * srows + r].to_bits(),
                       "subview elem_base=128 dense t={t} r={r}");
        }
    }
    let sids = vec![1i32, 1, 0, -1];
    let sidsb = common::up(b, &sids);
    let syr = b.zeros::<f32>(snt * sids.len()).unwrap();
    b.gemv_rows_n(&sgt, sxb.addr(), sxs, 0, sidsb.addr(), sids.len(), syr.addr(), snt).unwrap();
    b.sync().unwrap();
    let sgot = b.get::<f32>(&syr, 0, snt * sids.len()).unwrap();
    for t in 0..snt {
        for i in 0..sids.len() {
            if sids[i] < 0 { continue; }
            let w = swant[t * srows + sids[i] as usize];
            assert_eq!(sgot[t * sids.len() + i].to_bits(), w.to_bits(), "subview gemv_rows_n t={t} i={i}");
        }
    }
    let sout = b.zeros::<f32>(srows * scols).unwrap();
    b.dequant(&sgt, srows, sout.addr()).unwrap();
    b.sync().unwrap();
    let sgot = b.get::<f32>(&sout, 0, srows * scols).unwrap();
    for i in 0..srows * scols {
        assert_eq!(sgot[i].to_bits(), (sw[i] * scale).to_bits(), "subview dequant i={i}");
    }
}

#[test]
fn vulkan_klsb_moe_gemv_matches_cpu() {
    use rusting_strata::backend::Backend;
    use rusting_strata::klsb::{bf16_round_vec, exact_dot_row};
    use rusting_strata::quant::GgmlType;
    let vk = match common::vk_new() { Ok(v) => v, Err(e) => { eprintln!("SKIP: no Vulkan device: {e:#}"); return; } };
    let b: &dyn Backend = &vk;
    assert!(b.supports_klsb());

    let (rows, cols) = (5usize, 256usize);
    let ids = [1i32, 0, 1, -1];
    let k = ids.len();
    let xg = 2usize;
    let experts = vec![synthetic_klsb(rows, cols, 0x1111), synthetic_klsb(rows, cols, 0x2222)];
    let align8 = |n: usize| (n + 7) & !7;
    let q4_len = rows * cols / 32 * 18;
    let rec_off = align8(q4_len);
    let max_rec = experts.iter().map(|e| e.1.len()).max().unwrap();
    let max_idx = experts.iter().map(|e| e.2.len()).max().unwrap();
    let idx_off = align8(rec_off + max_rec);
    let stride = align8(idx_off + max_idx);
    let mut slots = vec![0u8; 2 * stride];
    for (e, (q4, rec, idx, _)) in experts.iter().enumerate() {
        let base = e * stride;
        slots[base..base + q4.len()].copy_from_slice(q4);
        slots[base + rec_off..base + rec_off + rec.len()].copy_from_slice(rec);
        slots[base + idx_off..base + idx_off + idx.len()].copy_from_slice(idx);
    }
    let slots_buf = b.alloc(slots.len()).unwrap();
    b.htod(&slots, &slots_buf, 0).unwrap();
    let (w, rec0, idx0) = (slots_buf.addr(), slots_buf.addr() + rec_off as u64, slots_buf.addr() + idx_off as u64);
    let idsb = common::up(b, &ids);
    let xs = cols + 3;
    let x: Vec<f32> = (0..(k / xg) * xs).map(|i| ((i * 41 % 97) as f32 - 48.0) * 0.011).collect();
    let xb = common::up(b, &x);
    let y_init: Vec<f32> = (0..k * rows).map(|i| (i as f32) * 0.01 - 9.0).collect();
    let ybuf = b.zeros::<f32>(k * rows).unwrap();
    b.put(&y_init, &ybuf, 0).unwrap();
    let scale = 0.75f32;
    b.moe_gemv_klsb(GgmlType::Q4_0, rows, cols, w, stride, rec0, idx0, idsb.addr(), k,
                     xb.addr(), xs, xg, ybuf.addr(), scale).unwrap();
    b.sync().unwrap();
    let got = b.get::<f32>(&ybuf, 0, k * rows).unwrap();
    for j in 0..k {
        let slot = ids[j];
        if slot < 0 {
            for r in 0..rows {
                assert_eq!(got[j * rows + r].to_bits(), y_init[j * rows + r].to_bits(), "moe negative slot j={j} r={r}");
            }
            continue;
        }
        let wts = &experts[slot as usize].3;
        let xr = bf16_round_vec(&x[(j / xg) * xs..(j / xg) * xs + cols]);
        for r in 0..rows {
            let want = exact_dot_row(&wts[r * cols..(r + 1) * cols], &xr) * scale;
            assert_eq!(got[j * rows + r].to_bits(), want.to_bits(), "moe j={j} slot={slot} r={r}: {} vs {want}", got[j * rows + r]);
        }
    }
}

#[test]
fn vulkan_klsb_grouped_gemm_matches_cpu() {
    use rusting_strata::backend::{Backend, Buf};
    use rusting_strata::klsb::{bf16_round_vec, exact_dot_row};
    use rusting_strata::ops::silu;
    let vk = match common::vk_new() { Ok(v) => v, Err(e) => { eprintln!("SKIP: no Vulkan device: {e:#}"); return; } };
    let b: &dyn Backend = &vk;
    assert!(b.supports_klsb());
    assert!(b.supports_klsb_grouped());

    struct Slot { q4: Buf, rec: Buf, idx: Buf, w: Vec<f32> }
    let upload = |rows: usize, cols: usize, seed: u64| -> Slot {
        let (q4, rec, idx, w) = synthetic_klsb(rows, cols, seed);
        let q4b = b.alloc(q4.len()).unwrap(); b.htod(&q4, &q4b, 0).unwrap();
        let recb = b.alloc(rec.len()).unwrap(); b.htod(&rec, &recb, 0).unwrap();
        let idxb = b.alloc(idx.len()).unwrap(); b.htod(&idx, &idxb, 0).unwrap();
        Slot { q4: q4b, rec: recb, idx: idxb, w }
    };
    let (g_rows, g_cols) = (48usize, 128usize);
    let (d_rows, d_cols) = (96usize, 64usize);
    let load = |rows: usize, cols: usize, base: u64| -> Vec<Slot> {
        (0..2usize).map(|e| upload(rows, cols, base + e as u64 * 17)).collect()
    };
    let gate = load(g_rows, g_cols, 0x1000);
    let up = load(g_rows, g_cols, 0x2000);
    let down = load(d_rows, d_cols, 0x3000);

    let ranges = [(0usize, 131usize), (131, 140)];
    let positions = 140usize;
    let expert_of = |p: usize| -> usize { if p < ranges[0].1 { 0 } else { 1 } };
    let build_tiles = |m: &[Slot]| -> Vec<u64> {
        let mut out = Vec::new();
        for (e, &(start, end)) in ranges.iter().enumerate() {
            let mut m0 = start;
            while m0 < end {
                let cnt = rusting_strata::backend::GEMM_BM.min(end - m0);
                out.extend([m[e].q4.addr(), m[e].rec.addr(), m[e].idx.addr(), m0 as u64 | ((cnt as u64) << 32)]);
                m0 += cnt;
            }
        }
        out
    };

    let t = 70usize;
    let gate_scale = 0.75f32;
    let up_scale = 0.5f32;
    let down_scale = 0.625f32;
    let x_gu: Vec<f32> = (0..t * g_cols).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013).collect();
    let x_gu_buf = common::up(b, &x_gu);
    let xrow: Vec<i32> = (0..positions).map(|p| ((p * 11 + 3) % t) as i32).collect();
    let xrow_buf = common::up(b, &xrow);

    // Gate act 0 with xrow gather: exact bits.
    let tiles_gate = build_tiles(&gate);
    let tb_gate = common::up(b, &tiles_gate);
    let ge = b.zeros::<f32>(positions * g_rows).unwrap();
    b.klsb_gemm_grouped(g_rows, g_cols, tb_gate.addr(), &tiles_gate, x_gu_buf.addr(), g_cols, t,
                        xrow_buf.addr(), ge.addr(), g_rows, gate_scale, 0).unwrap();
    b.sync().unwrap();
    let gate_got = b.get::<f32>(&ge, 0, positions * g_rows).unwrap();
    let mut gate_ref = vec![0f32; positions * g_rows];
    for p in 0..positions {
        let token = xrow[p] as usize;
        let xr = bf16_round_vec(&x_gu[token * g_cols..(token + 1) * g_cols]);
        let e = expert_of(p);
        for r in 0..g_rows {
            let want = exact_dot_row(&gate[e].w[r * g_cols..(r + 1) * g_cols], &xr) * gate_scale;
            gate_ref[p * g_rows + r] = want;
            assert_eq!(gate_got[p * g_rows + r].to_bits(), want.to_bits(), "grouped gate p={p} r={r}");
        }
    }

    // Up act 1 in place: silu(gate) * up (fused silu uses the common kernel approximation).
    let tiles_up = build_tiles(&up);
    let tb_up = common::up(b, &tiles_up);
    b.klsb_gemm_grouped(g_rows, g_cols, tb_up.addr(), &tiles_up, x_gu_buf.addr(), g_cols, t,
                        xrow_buf.addr(), ge.addr(), g_rows, up_scale, 1).unwrap();
    b.sync().unwrap();
    let gu_got = b.get::<f32>(&ge, 0, positions * g_rows).unwrap();
    for p in 0..positions {
        let token = xrow[p] as usize;
        let xr = bf16_round_vec(&x_gu[token * g_cols..(token + 1) * g_cols]);
        let e = expert_of(p);
        for r in 0..g_rows {
            let upv = exact_dot_row(&up[e].w[r * g_cols..(r + 1) * g_cols], &xr) * up_scale;
            let want = silu(gate_ref[p * g_rows + r]) * upv;
            let got = gu_got[p * g_rows + r];
            assert!((got - want).abs() <= 1e-4 * want.abs().max(1.0), "grouped up act1 p={p} r={r}: {got} vs {want}");
        }
    }

    // Gate act 2: y0 + result (exact bits).
    let y0: Vec<f32> = (0..positions * g_rows).map(|i| (i as f32) * 0.0007 - 0.3).collect();
    let wait = b.zeros::<f32>(positions * g_rows).unwrap();
    b.put(&y0, &wait, 0).unwrap();
    b.klsb_gemm_grouped(g_rows, g_cols, tb_gate.addr(), &tiles_gate, x_gu_buf.addr(), g_cols, t,
                        xrow_buf.addr(), wait.addr(), g_rows, gate_scale, 2).unwrap();
    b.sync().unwrap();
    let add_got = b.get::<f32>(&wait, 0, positions * g_rows).unwrap();
    for i in 0..positions * g_rows {
        let want = y0[i] + gate_ref[i];
        assert_eq!(add_got[i].to_bits(), want.to_bits(), "grouped gate act2 i={i}");
    }

    // Down projection act 0, null xrow.
    let xd: Vec<f32> = (0..positions * d_cols).map(|i| ((i * 23 % 89) as f32 - 44.0) * 0.019).collect();
    let xd_buf = common::up(b, &xd);
    let tiles_down = build_tiles(&down);
    let tb_down = common::up(b, &tiles_down);
    let yd = b.zeros::<f32>(positions * d_rows).unwrap();
    b.klsb_gemm_grouped(d_rows, d_cols, tb_down.addr(), &tiles_down, xd_buf.addr(), d_cols, positions,
                        0u64, yd.addr(), d_rows, down_scale, 0).unwrap();
    b.sync().unwrap();
    let yd_got = b.get::<f32>(&yd, 0, positions * d_rows).unwrap();
    for p in 0..positions {
        let xr = bf16_round_vec(&xd[p * d_cols..(p + 1) * d_cols]);
        let e = expert_of(p);
        for r in 0..d_rows {
            let want = exact_dot_row(&down[e].w[r * d_cols..(r + 1) * d_cols], &xr) * down_scale;
            assert_eq!(yd_got[p * d_rows + r].to_bits(), want.to_bits(), "grouped down p={p} r={r}");
        }
    }
}

fn v4_compact_pool_append(rec: &mut Vec<u8>, pool: &[u16]) {
    if pool.is_empty() { return; }
    let n = pool.len();
    let mut base = 0x7fu32;
    let mut max_hi = 0u32;
    for &v in pool {
        let hi7 = ((v >> 8) & 0x7f) as u32;
        base = base.min(hi7);
        max_hi = max_hi.max(hi7);
    }
    let width = if max_hi == base { 0 } else { (max_hi - base).ilog2() as usize + 1 };
    let base = base as u8;
    let sign_len = n.div_ceil(8);
    let hi_len = (n * width).div_ceil(8);
    let hdr = ((n as u32) & 0x1ff) | (((width as u32) & 7) << 9) | (((base as u32) & 0x7f) << 12);
    rec.extend_from_slice(&hdr.to_le_bytes()[..3]);
    let mut signs = vec![0u8; sign_len];
    for (i, &v) in pool.iter().enumerate() {
        if (v >> 15) & 1 != 0 { signs[i >> 3] |= 1u8 << (i & 7); }
    }
    rec.extend_from_slice(&signs);
    let mut hi = vec![0u8; hi_len];
    if width > 0 {
        for (i, &v) in pool.iter().enumerate() {
            let delta = (((v >> 8) & 0x7f) as u32).wrapping_sub(base as u32) as u32;
            let bit = i * width;
            let mut shifted = delta << (bit & 7);
            let mut by = bit >> 3;
            while shifted != 0 {
                hi[by] |= shifted as u8;
                shifted >>= 8;
                by += 1;
            }
        }
    }
    rec.extend_from_slice(&hi);
    rec.extend(pool.iter().map(|&v| (v & 0xff) as u8));
}

/// v4 synthetic fixture: q4 bytes, record stream, idx stream (with one trailing sentinel entry), weights.
fn synthetic_klsb_v4_fixture(rows: usize, cols: usize, mut seed: u64, bitmap_mode: bool, compact_pool: bool, idx_width: u8)
    -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<f32>) {
    use rusting_strata::klsb::bf16_ceil_bits;
    let elems = rows * cols;
    assert_eq!(elems % 256, 0, "synthetic KLSB v4 expects whole 256-element blocks");
    assert!(idx_width == 4 || idx_width == 8);
    let nblocks = elems / 256;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    let mut q4 = vec![0u8; elems / 32 * 18];
    for g in 0..elems / 32 {
        let d = 0.03125f32 * (1.0 + (rnd() % 8) as f32 * 0.25);
        let bits = half::f16::from_f32(d).to_bits();
        q4[g * 18] = bits as u8;
        q4[g * 18 + 1] = (bits >> 8) as u8;
        for i in 0..16 { q4[g * 18 + 2 + i] = (rnd() & 0xFF) as u8; }
    }
    let mut weights = vec![0f32; elems];
    let mut rec_stream = Vec::new();
    let mut offsets: Vec<u64> = Vec::with_capacity(nblocks + 1);
    for b in 0..nblocks {
        offsets.push(rec_stream.len() as u64);
        let mut esc_bmp = [0u8; 32];
        let mut exc_pos: Vec<u8> = Vec::new();
        let mut lo: Vec<u8> = Vec::new();
        let mut pool: Vec<u16> = Vec::new();
        for local in 0..256usize {
            let global = b * 256 + local;
            let group = global / 32;
            let p = global % 32;
            let qb = &q4[group * 18..group * 18 + 18];
            let d = half::f16::from_le_bytes([qb[0], qb[1]]).to_f32();
            let qn = if p < 16 { qb[2 + p] & 0x0F } else { qb[2 + p - 16] >> 4 };
            let anchor = bf16_ceil_bits(((qn as f32 - 8.0) - 0.5) * d);
            let mask: i32 = if anchor >> 15 != 0 { -1 } else { 0 };
            let is_q0 = qn == 8;
            let esc = if bitmap_mode { rnd() % 13 == 0 } else { is_q0 || rnd() % 97 == 0 };
            let bits = if esc {
                esc_bmp[local >> 3] |= 1 << (7 - (local & 7));
                if !bitmap_mode && !is_q0 { exc_pos.push(local as u8); }
                let v = 0x3C00u16.wrapping_add((rnd() % 0x0800) as u16);
                pool.push(v);
                v
            } else {
                let delta = (rnd() & 0xFF) as u8;
                lo.push(delta);
                (anchor as i32 + ((delta as i32 ^ mask) - mask)) as u16
            };
            weights[global] = f32::from_bits((bits as u32) << 16);
        }
        if bitmap_mode { rec_stream.extend_from_slice(&esc_bmp); } else { rec_stream.extend_from_slice(&exc_pos); }
        rec_stream.extend_from_slice(&lo);
        if compact_pool { v4_compact_pool_append(&mut rec_stream, &pool); }
        else { for v in &pool { rec_stream.extend_from_slice(&v.to_le_bytes()); } }
    }
    offsets.push(rec_stream.len() as u64);
    let mut idx_bytes = Vec::with_capacity(offsets.len() * idx_width as usize);
    for &off in &offsets {
        if idx_width == 4 { idx_bytes.extend_from_slice(&(off as u32).to_le_bytes()); }
        else { idx_bytes.extend_from_slice(&off.to_le_bytes()); }
    }
    (q4, rec_stream, idx_bytes, weights)
}

fn klsb_v4_tensor(b: &dyn rusting_strata::backend::Backend, q4: &[u8], rec: &[u8], idx: &[u8], rows: usize, cols: usize,
                  scale: f32, idx_width: u8, bitmap_mode: bool, compact_pool: bool) -> rusting_strata::backend::GpuTensor {
    use rusting_strata::backend::{GpuTensor, KlsbSide};
    use rusting_strata::quant::GgmlType;
    let q4b = b.alloc(q4.len()).unwrap();
    b.htod(q4, &q4b, 0).unwrap();
    let recb = b.alloc(rec.len()).unwrap();
    b.htod(rec, &recb, 0).unwrap();
    let idxb = b.alloc(idx.len()).unwrap();
    b.htod(idx, &idxb, 0).unwrap();
    let mut gt = GpuTensor::new(GgmlType::Q4_0, rows, cols, q4b).with_scale(scale);
    gt.klsb = Some(KlsbSide {
        rec: recb, idx: idxb, elem_base: 0, block_base: 0,
        version: 4, idx_width, v4_bitmap_mode: bitmap_mode, v4_compact_pool: compact_pool,
        n_elems: (rows * cols) as u64, q4_blocks: None,
    });
    gt
}

#[test]
fn klsb_v4_dense_dequant_and_indexed_match_cpu() {
    use rusting_strata::backend::Backend;
    for (bk, g) in common::backends() {
        let b: &dyn Backend = &*g;
        if !b.supports_klsb() { continue; }
        for (bitmap, compact, idx_width) in [(false, false, 4u8), (false, true, 4), (true, false, 8), (true, true, 4), (false, false, 8)] {
            let (rows, cols, scale) = (6usize, 256usize, 0.875f32);
            let (q4, rec, idx, weights) = synthetic_klsb_v4_fixture(rows, cols, 0x1234_5678, bitmap, compact, idx_width);
            let gt = klsb_v4_tensor(b, &q4, &rec, &idx, rows, cols, scale, idx_width, bitmap, compact);
            let nt = 5usize;
            let x: Vec<f32> = (0..nt * cols).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013).collect();
            let xb = common::up(b, &x);
            let want = klsb_dense_ref(&weights, rows, cols, &x, cols, nt, scale);
            let ybuf = b.zeros::<f32>(nt * rows).unwrap();
            b.gemm_dense(&gt, nt, xb.addr(), cols, ybuf.addr(), rows, 0).unwrap();
            b.sync().unwrap();
            let got = b.get::<f32>(&ybuf, 0, nt * rows).unwrap();
            for t in 0..nt {
                for r in 0..rows {
                    assert_eq!(got[t * rows + r].to_bits(), want[t * rows + r].to_bits(),
                        "{bk} v4 dense bitmap={bitmap} compact={compact} idx={idx_width} t={t} r={r}");
                }
            }
            let dbuf = b.zeros::<f32>(rows * cols).unwrap();
            b.dequant(&gt, rows, dbuf.addr()).unwrap();
            b.sync().unwrap();
            let dgot = b.get::<f32>(&dbuf, 0, rows * cols).unwrap();
            for (i, &w) in weights.iter().enumerate() {
                let want = w * scale;
                assert_eq!(dgot[i].to_bits(), want.to_bits(),
                    "{bk} v4 dequant bitmap={bitmap} compact={compact} idx={idx_width} i={i}");
            }
            let ids: Vec<i32> = vec![5, 1, 3];
            let idsb = b.zeros::<i32>(ids.len()).unwrap();
            b.put(&ids, &idsb, 0).unwrap();
            let yrows = b.zeros::<f32>(ids.len()).unwrap();
            b.gemv_rows_n(&gt, xb.addr(), cols, 0, idsb.addr(), ids.len(), yrows.addr(), 1).unwrap();
            b.sync().unwrap();
            let rgot = b.get::<f32>(&yrows, 0, ids.len()).unwrap();
            let xr = rusting_strata::klsb::bf16_round_vec(&x[..cols]);
            for (i, &row) in ids.iter().enumerate() {
                let want = rusting_strata::klsb::exact_dot_row(&weights[row as usize * cols..(row as usize + 1) * cols], &xr) * scale;
                assert_eq!(rgot[i].to_bits(), want.to_bits(), "{bk} v4 gemv_rows i={i} idx={idx_width}");
            }
        }
    }
}

#[test]
fn klsb_v4_moe_gemv_matches_cpu_all_modes() {
    use rusting_strata::backend::Backend;
    use rusting_strata::klsb::{bf16_round_vec, exact_dot_row};
    use rusting_strata::quant::GgmlType;
    for (bk, g) in common::backends() {
        let b: &dyn Backend = &*g;
        if !b.supports_klsb() { continue; }
        for (bitmap, compact, idx_width) in [(false, false, 4u8), (false, true, 4), (true, false, 8), (true, true, 4)] {
            let (rows, cols) = (4usize, 256usize);
            let e0 = synthetic_klsb_v4_fixture(rows, cols, 0x1111, bitmap, compact, idx_width);
            let e1 = synthetic_klsb_v4_fixture(rows, cols, 0x2222, bitmap, compact, idx_width);
            let q4_len = e0.0.len();
            let rec_cap = e0.1.len().max(e1.1.len()).next_multiple_of(16);
            let idx_len = e0.2.len().max(e1.2.len());
            let stride = (q4_len + rec_cap + idx_len).next_multiple_of(16);
            let slots = b.zeros::<u8>(stride * 2).unwrap();
            let mut image = vec![0u8; stride * 2];
            let experts = [&e0, &e1];
            for (e, ex) in experts.iter().enumerate() {
                let base = e * stride;
                let (q4, rec, idx) = (&ex.0, &ex.1, &ex.2);
                image[base..base + q4.len()].copy_from_slice(q4);
                image[base + q4_len..base + q4_len + rec.len()].copy_from_slice(rec);
                image[base + q4_len + rec_cap..base + q4_len + rec_cap + idx.len()].copy_from_slice(idx);
            }
            b.htod(&image, &slots, 0).unwrap();
            let ids = vec![1i32, 0];
            let idsb = b.zeros::<i32>(2).unwrap();
            b.put(&ids, &idsb, 0).unwrap();
            let x: Vec<f32> = (0..2 * cols).map(|i| ((i * 31 % 89) as f32 - 44.0) * 0.021).collect();
            let xb = common::up(b, &x);
            let y = b.zeros::<f32>(2 * rows).unwrap();
            let flags = rusting_strata::backend::klsb_kernel_flags(4, idx_width, bitmap, compact);
            b.moe_gemv_klsb_mode(GgmlType::Q4_0, rows, cols, slots.addr(), stride,
                slots.addr() + q4_len as u64, slots.addr() + (q4_len + rec_cap) as u64,
                idsb.addr(), 2, xb.addr(), cols, 1, y.addr(), 0.5, flags).unwrap();
            b.sync().unwrap();
            let got = b.get::<f32>(&y, 0, 2 * rows).unwrap();
            for (j, &e) in ids.iter().enumerate() {
                let w = if e == 0 { &e0.3 } else { &e1.3 };
                let xr = bf16_round_vec(&x[j * cols..(j + 1) * cols]);
                for r in 0..rows {
                    let want = exact_dot_row(&w[r * cols..(r + 1) * cols], &xr) * 0.5;
                    assert_eq!(got[j * rows + r].to_bits(), want.to_bits(),
                        "{bk} v4 moe bitmap={bitmap} compact={compact} idx={idx_width} j={j} r={r}");
                }
            }
        }
    }
}

#[test]
fn klsb_v4_grouped_gemm_matches_cpu_all_modes() {
    use rusting_strata::backend::Backend;
    use rusting_strata::klsb::{bf16_round_vec, exact_dot_row};
    for (bk, g) in common::backends() {
        let b: &dyn Backend = &*g;
        if !b.supports_klsb() || !b.supports_klsb_grouped() { continue; }
        for (bitmap, compact, idx_width) in [(false, false, 4u8), (false, true, 4), (true, false, 8), (true, true, 4)] {
            let (rows, cols) = (4usize, 256usize);
            let (q4, rec, idx, weights) = synthetic_klsb_v4_fixture(rows, cols, 0x7777, bitmap, compact, idx_width);
            let q4b = b.alloc(q4.len()).unwrap(); b.htod(&q4, &q4b, 0).unwrap();
            let recb = b.alloc(rec.len()).unwrap(); b.htod(&rec, &recb, 0).unwrap();
            let idxb = b.alloc(idx.len()).unwrap(); b.htod(&idx, &idxb, 0).unwrap();
            let positions = 3usize;
            let tiles: Vec<u64> = vec![q4b.addr(), recb.addr(), idxb.addr(), ((positions as u64) << 32)];
            let tb = b.zeros::<u64>(4).unwrap(); b.put(&tiles, &tb, 0).unwrap();
            let x: Vec<f32> = (0..positions * cols).map(|i| ((i * 23 % 89) as f32 - 44.0) * 0.019).collect();
            let xb = common::up(b, &x);
            let y = b.zeros::<f32>(positions * rows).unwrap();
            let scale = 0.75f32;
            let flags = rusting_strata::backend::klsb_kernel_flags(4, idx_width, bitmap, compact);
            b.klsb_gemm_grouped_mode(rows, cols, tb.addr(), &tiles, xb.addr(), cols, positions, 0,
                y.addr(), rows, scale, 0, flags).unwrap();
            b.sync().unwrap();
            let got = b.get::<f32>(&y, 0, positions * rows).unwrap();
            for p in 0..positions {
                let xr = bf16_round_vec(&x[p * cols..(p + 1) * cols]);
                for r in 0..rows {
                    let want = exact_dot_row(&weights[r * cols..(r + 1) * cols], &xr) * scale;
                    assert_eq!(got[p * rows + r].to_bits(), want.to_bits(),
                        "{bk} v4 grouped bitmap={bitmap} compact={compact} idx={idx_width} p={p} r={r}");
                }
            }
        }
    }
}

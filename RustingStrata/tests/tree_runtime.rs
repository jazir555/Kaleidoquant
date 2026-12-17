//! Synthetic RTX/CUDA parity tests for the Wave 3b/3d tree verification runtime:
//! tree-masked attention vs independent causal path attention, tree conv/DeltaNet branching
//! vs sequential path kernels, and exact KLSB multi-position verify reuse beyond TMAX.
//! Skips cleanly when no CUDA device is available.

use rusting_strata::backend::{Backend, Buf};
use rusting_strata::cuda::Gpu;
use rusting_strata::quant::GgmlType;

fn open_cu() -> Option<Gpu> {
    match Gpu::new(0) {
        Ok(g) => Some(g),
        Err(e) if format!("{e}") == "CUDA init" => { eprintln!("SKIP: CUDA: {e:#}"); None }
        Err(e) => panic!("{e:#}"),
    }
}

fn rnd(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let x = ((*seed >> 33) as u32) as f32 / (1u32 << 31) as f32;
    x * 2.0 - 1.0
}

fn rand_f32(n: usize, seed: &mut u64, scale: f32) -> Vec<f32> {
    (0..n).map(|_| rnd(seed) * scale).collect()
}

fn copy_row(g: &dyn Backend, src: &Buf, src_words: usize, dst: &Buf, dst_words: usize, row: usize, dst_row: usize) -> anyhow::Result<()> {
    g.dtod(src, row * src_words * 2, dst, dst_row * dst_words * 2, src_words * 2)
}

/// Tree attention over a 4-row branching layout (root, two siblings, grandchild) must match an
/// independent causal path attention run through the existing decode kernel bit for bit, for
/// both no-window and sliding-window attention and with attention sinks.
#[test]
fn tree_attention_matches_causal_path_attention_bitwise() {
    let Some(gpu) = open_cu() else { return };
    let g: &dyn Backend = &gpu;
    if !g.supports_tree_attention() {
        eprintln!("SKIP: backend {} has no tree attention", g.name());
        return;
    }
    let (nh, nkv, hd) = (4usize, 2usize, 64usize);
    let kv = nkv * hd;
    let scale = 1.0 / (hd as f32).sqrt();
    let prefix_rows = 5usize;
    let depths_i = [0usize, 1, 1, 2];
    let parents = [-1i32, 0, 0, 1];
    let nt = depths_i.len();
    let tree_base = prefix_rows;
    let cap = prefix_rows + nt;
    let row_w = g.kv_words(kv, hd);
    let row_wv = g.kv_words_v(kv, hd);
    assert_eq!(g.kv_words(cap * kv, hd), cap * row_w, "KV row layout must be linear for modes 0..3");
    assert_eq!(g.kv_words_v(cap * kv, hd), cap * row_wv);

    let mut seed = 0x1234_5678u64;
    let k = rand_f32(cap * kv, &mut seed, 0.5);
    let v = rand_f32(cap * kv, &mut seed, 0.5);
    let k_buf = g.zeros::<f32>(k.len()).unwrap();
    let v_buf = g.zeros::<f32>(v.len()).unwrap();
    g.put(&k, &k_buf, 0).unwrap();
    g.put(&v, &v_buf, 0).unwrap();
    let kc = g.zeros::<u16>(cap * row_w).unwrap();
    let vc = g.zeros::<u16>(cap * row_wv).unwrap();
    let zero_step = g.zeros::<i32>(2).unwrap();
    g.put(&[0i32, 0], &zero_step, 0).unwrap();
    g.kv_store(k_buf.addr(), v_buf.addr(), kc.addr(), vc.addr(), kv, cap, zero_step.addr(), hd).unwrap();
    g.sync().unwrap();

    let q = rand_f32(nt * nh * hd, &mut seed, 0.7);
    let q_buf = g.zeros::<f32>(q.len()).unwrap();
    g.put(&q, &q_buf, 0).unwrap();
    let depths = g.zeros::<i32>(nt).unwrap();
    g.put(&depths_i.iter().map(|&d| d as i32).collect::<Vec<_>>(), &depths, 0).unwrap();
    let mut masks = vec![0u64; nt];
    for row in 0..nt {
        let mut m = 1u64 << row;
        let mut cur = parents[row];
        while cur >= 0 {
            m |= 1u64 << cur as usize;
            cur = parents[cur as usize];
        }
        masks[row] = m;
    }
    let masks_buf = g.zeros::<u64>(nt).unwrap();
    g.put(&masks, &masks_buf, 0).unwrap();
    let steps: Vec<i32> = (0..nt).flat_map(|i| [(tree_base + i) as i32, 0]).collect();
    let step_buf = g.zeros::<i32>(steps.len()).unwrap();
    g.put(&steps, &step_buf, 0).unwrap();
    let sink_vals = rand_f32(nh, &mut seed, 0.8);
    let sink_buf = g.zeros::<f32>(nh).unwrap();
    g.put(&sink_vals, &sink_buf, 0).unwrap();
    let splits = rusting_strata::backend::ATT_SPLITS_1;
    let out_buf = g.zeros::<f32>(nt * nh * hd).unwrap();
    let part_buf = g.zeros::<f32>(nt * nh * splits * (hd + 2)).unwrap();

    for &win in &[0usize, 3usize] {
        let sink = if win == 0 { 0 } else { sink_buf.addr() };
        g.attn_tree(q_buf.addr(), kc.addr(), vc.addr(), 0, out_buf.addr(), part_buf.addr(), step_buf.addr(),
            nh, nkv, hd, scale, nt, 0, sink, win, prefix_rows, tree_base, 0, prefix_rows,
            depths.addr(), masks_buf.addr(), 1, splits).unwrap();
        g.sync().unwrap();
        let got = g.get::<f32>(&out_buf, 0, nt * nh * hd).unwrap();
        for row in 0..nt {
            let mut path = Vec::new();
            let mut cur = row as i32;
            while cur >= 0 { path.push(cur as usize); cur = parents[cur as usize]; }
            path.reverse();
            let plen = path.len();
            let p_cap = prefix_rows + plen;
            let kc_p = g.zeros::<u16>(p_cap * row_w).unwrap();
            let vc_p = g.zeros::<u16>(p_cap * row_wv).unwrap();
            for i in 0..prefix_rows {
                copy_row(g, &kc, row_w, &kc_p, row_w, i, i).unwrap();
                copy_row(g, &vc, row_wv, &vc_p, row_wv, i, i).unwrap();
            }
            for (i, &pr) in path.iter().enumerate() {
                copy_row(g, &kc, row_w, &kc_p, row_w, tree_base + pr, prefix_rows + i).unwrap();
                copy_row(g, &vc, row_wv, &vc_p, row_wv, tree_base + pr, prefix_rows + i).unwrap();
            }
            let q_row = g.zeros::<f32>(nh * hd).unwrap();
            g.put(&q[row * nh * hd..(row + 1) * nh * hd], &q_row, 0).unwrap();
            let out_p = g.zeros::<f32>(nh * hd).unwrap();
            let part_p = g.zeros::<f32>(nh * 32 * (hd + 2)).unwrap();
            let step_p = g.zeros::<i32>(2).unwrap();
            g.put(&[(p_cap - 1) as i32, 0], &step_p, 0).unwrap();
            g.attn_decode_q(q_row.addr(), kc_p.addr(), vc_p.addr(), 0, out_p.addr(), part_p.addr(), step_p.addr(),
                nh, nkv, hd, scale, i32::MAX, 1, 0, 0, 0, sink, win).unwrap();
            g.sync().unwrap();
            let want = g.get::<f32>(&out_p, 0, nh * hd).unwrap();
            let have = &got[row * nh * hd..(row + 1) * nh * hd];
            for d in 0..nh * hd {
                assert_eq!(have[d].to_bits(), want[d].to_bits(),
                    "tree vs causal path row {row} win {win} dim {d}: {} vs {}", have[d], want[d]);
            }
        }
    }
}

/// Exact branching conv + DeltaNet scan: process tree rows parent-before-child with per-depth
/// state slots using the existing FP32 kernels, then compare every row's output and post-row
/// conv/DeltaNet states against an independent sequential path from the same prefix state.
#[test]
fn tree_conv_deltanet_branching_matches_sequential_path() {
    let Some(gpu) = open_cu() else { return };
    let g: &dyn Backend = &gpu;
    let (dk, dv, nk, nv, kw) = (64usize, 64usize, 1usize, 1usize, 4usize);
    let channels = dv + 2 * nk * dk;
    let conv_len = (kw - 1) * channels;
    let s_len = dv * dk;
    let eps = 1e-6f32;
    let scale = 1.0 / (dk as f32).sqrt();
    let depths = [0usize, 1, 1, 2];
    let parents = [-1i32, 0, 0, 1];
    let nt = depths.len();
    let max_depth = *depths.iter().max().unwrap();
    let mut seed = 0x9E37_79B9u64;
    let conv_prefix = rand_f32(conv_len, &mut seed, 0.2);
    let s_prefix = rand_f32(s_len, &mut seed, 0.1);
    let qkv = rand_f32(nt * channels, &mut seed, 0.5);
    let beta = rand_f32(nt * nv, &mut seed, 0.5);
    let gates = rand_f32(nt * nv, &mut seed, 0.5);
    let conv_w = rand_f32(channels * kw, &mut seed, 0.3);
    let dt_bias = vec![0.1f32];
    let a = vec![0.7f32];

    let qkv_b = g.zeros::<f32>(qkv.len()).unwrap();
    let beta_b = g.zeros::<f32>(beta.len()).unwrap();
    let gates_b = g.zeros::<f32>(gates.len()).unwrap();
    let conv_w_b = g.zeros::<f32>(conv_w.len()).unwrap();
    let dt_b = g.zeros::<f32>(1).unwrap();
    let a_b = g.zeros::<f32>(1).unwrap();
    g.put(&qkv, &qkv_b, 0).unwrap();
    g.put(&beta, &beta_b, 0).unwrap();
    g.put(&gates, &gates_b, 0).unwrap();
    g.put(&conv_w, &conv_w_b, 0).unwrap();
    g.put(&dt_bias, &dt_b, 0).unwrap();
    g.put(&a, &a_b, 0).unwrap();
    let conv_prefix_b = g.zeros::<f32>(conv_len).unwrap();
    let s_prefix_b = g.zeros::<f32>(s_len).unwrap();
    g.put(&conv_prefix, &conv_prefix_b, 0).unwrap();
    g.put(&s_prefix, &s_prefix_b, 0).unwrap();

    // DFS order parent-before-child: 0, 1, 3, 2.
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); nt];
    for r in 1..nt { children[parents[r] as usize].push(r); }
    let mut dfs = Vec::new();
    let mut stack = vec![0usize];
    while let Some(r) = stack.pop() { dfs.push(r); for &c in children[r].iter().rev() { stack.push(c); } }
    assert_eq!(dfs, vec![0, 1, 3, 2]);

    let slots = max_depth + 2;
    let conv_stack = g.zeros::<f32>(slots * conv_len).unwrap();
    let conv_work = g.zeros::<f32>(conv_len).unwrap();
    let s_stack = g.zeros::<f32>(slots * s_len).unwrap();
    let s_work = g.zeros::<f32>(s_len).unwrap();
    let y_buf = g.zeros::<f32>(nt * channels).unwrap();
    let o_buf = g.zeros::<f32>(nt * nv * dv).unwrap();
    let conv_bytes = conv_len * 4;
    let s_bytes = s_len * 4;

    // Branching conv scan (same order as GpuModel::layer's tree Delta branch).
    g.dtod(&conv_prefix_b, 0, &conv_stack, 0, conv_bytes).unwrap();
    let mut branch_conv_state = vec![vec![0f32; conv_len]; nt];
    for &r in &dfs {
        let d = depths[r];
        g.dtod(&conv_stack, d * conv_bytes, &conv_work, 0, conv_bytes).unwrap();
        g.conv_silu(qkv_b.addr() + (r * channels * 4) as u64, conv_work.addr(), conv_w_b.addr(),
            y_buf.addr() + (r * channels * 4) as u64, channels, kw, 0, eps).unwrap();
        g.dtod(&conv_work, 0, &conv_stack, (d + 1) * conv_bytes, conv_bytes).unwrap();
        branch_conv_state[r] = g.get::<f32>(&conv_stack, (d + 1) * conv_len, conv_len).unwrap();
    }
    g.l2_norm(y_buf.addr(), dk, 2 * nk, channels, nt * 2 * nk, eps).unwrap();

    // Branching DeltaNet scan.
    g.dtod(&s_prefix_b, 0, &s_stack, 0, s_bytes).unwrap();
    let mut branch_s_state = vec![vec![0f32; s_len]; nt];
    for &r in &dfs {
        let d = depths[r];
        g.dtod(&s_stack, d * s_bytes, &s_work, 0, s_bytes).unwrap();
        g.deltanet(y_buf.addr() + (r * channels * 4) as u64, s_work.addr(),
            beta_b.addr() + (r * nv * 4) as u64, gates_b.addr() + (r * nv * 4) as u64,
            dt_b.addr(), a_b.addr(), o_buf.addr() + (r * nv * dv * 4) as u64,
            nk, nv, false, dk, dv, scale, 1, channels, 0, 0).unwrap();
        g.dtod(&s_work, 0, &s_stack, (d + 1) * s_bytes, s_bytes).unwrap();
        branch_s_state[r] = g.get::<f32>(&s_stack, (d + 1) * s_len, s_len).unwrap();
    }
    g.sync().unwrap();
    let branch_o = g.get::<f32>(&o_buf, 0, nt * nv * dv).unwrap();

    // Independent sequential paths from the prefix state for every layout row.
    for row in 0..nt {
        let mut path = Vec::new();
        let mut cur = row as i32;
        while cur >= 0 { path.push(cur as usize); cur = parents[cur as usize]; }
        path.reverse();
        let conv_seq = g.zeros::<f32>(conv_len).unwrap();
        let s_seq = g.zeros::<f32>(s_len).unwrap();
        g.dtod(&conv_prefix_b, 0, &conv_seq, 0, conv_bytes).unwrap();
        g.dtod(&s_prefix_b, 0, &s_seq, 0, s_bytes).unwrap();
        let y_seq = g.zeros::<f32>(path.len() * channels).unwrap();
        for (i, &pr) in path.iter().enumerate() {
            g.conv_silu(qkv_b.addr() + (pr * channels * 4) as u64, conv_seq.addr(), conv_w_b.addr(),
                y_seq.addr() + (i * channels * 4) as u64, channels, kw, 0, eps).unwrap();
        }
        let want_conv_state = g.get::<f32>(&conv_seq, 0, conv_len).unwrap();
        assert_eq!(branch_conv_state[row], want_conv_state, "conv state after path to row {row}");
        g.l2_norm(y_seq.addr(), dk, 2 * nk, channels, path.len() * 2 * nk, eps).unwrap();
        let o_seq = g.zeros::<f32>(path.len() * nv * dv).unwrap();
        for (i, &pr) in path.iter().enumerate() {
            g.deltanet(y_seq.addr() + (i * channels * 4) as u64, s_seq.addr(),
                beta_b.addr() + (pr * nv * 4) as u64, gates_b.addr() + (pr * nv * 4) as u64,
                dt_b.addr(), a_b.addr(), o_seq.addr() + (i * nv * dv * 4) as u64,
                nk, nv, false, dk, dv, scale, 1, channels, 0, 0).unwrap();
        }
        g.sync().unwrap();
        let want_s_state = g.get::<f32>(&s_seq, 0, s_len).unwrap();
        let want_o = g.get::<f32>(&o_seq, 0, path.len() * nv * dv).unwrap();
        for d in 0..nv * dv {
            assert_eq!(branch_o[row * nv * dv + d].to_bits(), want_o[(path.len() - 1) * nv * dv + d].to_bits(),
                "DeltaNet output row {row} dim {d}");
        }
        assert_eq!(branch_s_state[row], want_s_state, "DeltaNet state after path to row {row}");
    }
}

/// Exact KLSB MoE verify reuse over flattened multi-position rows (5 tokens x 2 experts) matches the
/// per-token exact path and the CPU exact dot bit for bit, and CUDA tree capacity is decoupled from
/// chain verify `TMAX=17`.
#[test]
fn klsb_exact_moe_verify_multi_position_matches_reference() {
    let Some(gpu) = open_cu() else { return };
    let g: &dyn Backend = &gpu;
    assert!(g.supports_klsb());
    assert!(g.tree_verify_rows() > rusting_strata::cpu_worker::TMAX, "tree capacity must decouple from TMAX");
    let (rows, cols) = (2usize, 256usize);
    let (nt, k, scale) = (5usize, 2usize, 0.75f32);
    let kt = nt * k;
    let mut seed = 0xD00Du64;
    let wa_f = rand_f32(rows * cols, &mut seed, 0.4);
    let wb_f = rand_f32(rows * cols, &mut seed, 0.4);
    let wa = rusting_strata::klsb::bf16_round_vec(&wa_f);
    let wb = rusting_strata::klsb::bf16_round_vec(&wb_f);
    let bits = |w: &[f32]| -> Vec<u8> { w.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect() };
    let mbytes = rows * cols * 2;
    let stride = 4096usize;
    let mut slots = vec![0u8; 2 * stride];
    slots[..mbytes].copy_from_slice(&bits(&wa));
    slots[stride..stride + mbytes].copy_from_slice(&bits(&wb));
    let slots_buf = g.alloc(slots.len()).unwrap();
    g.htod(&slots, &slots_buf, 0).unwrap();
    let w0 = slots_buf.addr();
    let ids: Vec<i32> = vec![1, 0, 0, 1, 1, 0, 0, 0, 1, 1];
    let ids_buf = g.zeros::<i32>(kt).unwrap();
    g.put(&ids, &ids_buf, 0).unwrap();
    let xs = cols + 3;
    let x = rand_f32(nt * xs, &mut seed, 0.3);
    let xbuf = g.zeros::<f32>(nt * xs).unwrap();
    g.put(&x, &xbuf, 0).unwrap();
    let ybuf = g.zeros::<f32>(kt * rows).unwrap();
    g.moe_gemv_klsb(GgmlType::BF16, rows, cols, w0, stride, 0, 0, ids_buf.addr(), kt,
        xbuf.addr(), xs, k, ybuf.addr(), scale).unwrap();
    let got = g.get::<f32>(&ybuf, 0, kt * rows).unwrap();
    let y_per = g.zeros::<f32>(kt * rows).unwrap();
    for t in 0..nt {
        g.moe_gemv_klsb(GgmlType::BF16, rows, cols, w0, stride, 0, 0,
            ids_buf.addr() + (t * k * 4) as u64, k,
            xbuf.addr() + (t * xs * 4) as u64, xs, k,
            y_per.addr() + (t * k * rows * 4) as u64, scale).unwrap();
    }
    let per = g.get::<f32>(&y_per, 0, kt * rows).unwrap();
    for j in 0..kt {
        let w = if ids[j] == 0 { &wa } else { &wb };
        let xr = rusting_strata::klsb::bf16_round_vec(&x[(j / k) * xs..(j / k) * xs + cols]);
        for r in 0..rows {
            let want = rusting_strata::klsb::exact_dot_row(&w[r * cols..(r + 1) * cols], &xr) * scale;
            assert_eq!(got[j * rows + r].to_bits(), want.to_bits(), "multi moe j={j} r={r}");
            assert_eq!(got[j * rows + r].to_bits(), per[j * rows + r].to_bits(), "multi vs per-token j={j} r={r}");
        }
    }
}

/// Layout conversion + capability surface is sane without a full model.
#[test]
fn tree_layout_and_backend_capacity_surface() {
    let Some(gpu) = open_cu() else { return };
    let cap = gpu.tree_verify_rows();
    assert!(cap >= 2 && cap <= 64, "CUDA tree capacity {cap}");
    assert!(gpu.supports_tree_verification());
    assert!(gpu.supports_tree_attention());
}

/// SoloSpec -> shared DraftTree/layout conversion and DraftSource adapter scaffolding (CPU only).
#[test]
fn solospec_tree_converts_to_shared_layout_and_draft_source() {
    use rusting_strata::solospec::{
        build_best_first_tree, solospec_tree_to_draft_tree, solospec_tree_to_layout, SoloSpecAdapterKind,
        SoloSpecAdapterStub, SoloSpecTreeDraftSource, TreeBuildConfig,
    };
    use rusting_strata::spec_tree::{DraftContext, DraftSource, DraftSourceKind, ROOT};
    let cfg = TreeBuildConfig::new(2, 2, 4);
    let ids = vec![10u32, 11, 20, 21];
    let scores = vec![-1.0f32; 2 * 3 * 2];
    let tree = build_best_first_tree(&ids, &scores, 5, 2, cfg, 0).unwrap();
    let draft = solospec_tree_to_draft_tree(&tree, 1, DraftSourceKind::Small, 7).unwrap();
    draft.validate().unwrap();
    let layout = solospec_tree_to_layout(&tree, 1, DraftSourceKind::Small, 7, 3).unwrap();
    layout.validate().unwrap();
    assert_eq!(layout.tokens[0], 5);
    assert!(layout.len() <= 3, "layout clamped to runtime rows: {}", layout.len());
    let full = tree.to_layout(1, DraftSourceKind::Small, 7, 16).unwrap();
    full.validate().unwrap();
    assert_eq!(full.len(), tree.valid_len());

    let mut src = SoloSpecTreeDraftSource::from_tree(&tree, 1, DraftSourceKind::Small);
    let cands = src.candidates(&DraftContext { prefix: &[], parent: ROOT, depth: 0, step: 0 });
    assert!(!cands.is_empty());
    assert!(cands.iter().all(|c| c.source == 1));
    let mut stub = SoloSpecAdapterStub::new(2, DraftSourceKind::Middle, SoloSpecAdapterKind::Mtp);
    assert!(stub.candidates(&DraftContext { prefix: &[], parent: ROOT, depth: 0, step: 0 }).is_empty());
    assert!(stub.reason.contains("not implemented"));
}


/// CPU worker mailbox layout is sized for the enlarged tree row capacity without changing the TMAX default.
#[test]
fn cpu_worker_mailbox_capacity_scales_for_tree_rows() {
    use rusting_strata::cpu_worker::{Mailbox, TMAX};
    let base = Mailbox::new(8, 128);
    let tree = Mailbox::with_capacity(8, 128, 33);
    assert_eq!(base.ntok, TMAX);
    assert_eq!(tree.ntok, 33);
    assert_eq!(tree.h % 16, 0);
    assert_eq!(tree.y, tree.h + 33 * 128);
    assert_eq!(tree.stride % 16, 0);
    assert!(tree.stride > base.stride);
    let small = Mailbox::with_capacity(8, 128, 0);
    assert_eq!(small.ntok, 1);
}

//! KLSB exact CPU dot benchmark over realistic shapes and thread counts.
//!
//! Builds synthetic Q4_0 + KLSB v2 sidecars in the temp directory, then times the public
//! exact matvec/matmul paths (fused decode+dot for one token, reconstruct-once for many tokens).
//!
//! Run with:
//!     cargo run --release --example klsb_dot_bench
//! Optional first arg: number of threads for the scaling table (default: all).

use rusting_strata::gguf::Gguf;
use rusting_strata::klsb::{Klsb, KlsbSlice};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

const MAGIC: &[u8; 4] = b"KLSB";
const VERSION: u32 = 2;
const HEADER_BYTES: usize = 20;

fn mix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn align_up(v: usize, a: usize) -> usize {
    v.div_ceil(a) * a
}

fn write_test_gguf(path: &Path, name: &str, dims: &[u64], q4: &[u8]) {
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    b.extend_from_slice(&(name.len() as u64).to_le_bytes());
    b.extend_from_slice(name.as_bytes());
    b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
    for &d in dims {
        b.extend_from_slice(&d.to_le_bytes());
    }
    b.extend_from_slice(&2u32.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    while b.len() % 32 != 0 {
        b.push(0);
    }
    b.extend_from_slice(q4);
    std::fs::write(path, b).unwrap();
}

struct Syn {
    klsb_path: PathBuf,
    gguf_path: PathBuf,
    name: &'static str,
}

fn build_sidecar(tag: &str, cols: usize, rows: usize, seed: u64) -> Syn {
    let name = "blk.0.test.weight";
    let n_elems = cols * rows;
    assert_eq!(n_elems % 256, 0);
    let nq4 = n_elems / 32;
    let scales: [u16; 16] = [
        0x3c00, 0xbc00, 0x3e00, 0xbe00, 0x0000, 0x8000, 0x0001, 0x8001,
        0x03ff, 0x0400, 0x8400, 0x7bff, 0xfbff, 0x3800, 0xb800, 0x3c01,
    ];
    let mut q4 = vec![0u8; nq4 * 18];
    let mut rng = seed.wrapping_mul(0x9e37_79b9) | 1;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    for b in 0..nq4 {
        let s = scales[(b * 7 + seed as usize) % scales.len()];
        q4[b * 18..b * 18 + 2].copy_from_slice(&s.to_le_bytes());
        for j in 0..16 {
            q4[b * 18 + 2 + j] = (next() & 0xff) as u8;
        }
    }
    let specials: [u16; 12] = [
        0x0000, 0x8000, 0x0001, 0x807f, 0x7f80, 0xff80,
        0x7fc0, 0xffc1, 0x7f81, 0x3f80, 0xbf80, 0x03ff,
    ];
    let nblocks = n_elems / 256;
    let mut rec_stream = Vec::with_capacity(nblocks * 360);
    let mut idx = Vec::with_capacity(nblocks * 8);
    for blk in 0..nblocks {
        let blk_start = blk * 256;
        let mut bmp = [0u8; 32];
        let mut lo = [0u8; 256];
        let mut pool = Vec::new();
        for local in 0..256usize {
            let global = blk_start + local;
            let h = mix64((global as u64) ^ seed ^ 0x1234_5678_9abc_def0);
            let forced = local == 0 || local == 255 || (local % 16 == 0 && local != 0);
            let escaped = forced || (h % 100) < 12;
            if escaped {
                bmp[local >> 3] |= 1 << (7 - (local & 7));
                let target = if global % 29 == 0 {
                    specials[(global / 29) % specials.len()]
                } else {
                    let r = (h >> 32) as u16;
                    if (h >> 16) & 1 != 0 { r | 0x8000 } else { r & 0x7fff }
                };
                pool.extend_from_slice(&target.to_le_bytes());
            } else {
                lo[local] = ((h >> 8) % 220) as u8;
            }
        }
        idx.extend_from_slice(&(rec_stream.len() as u64).to_le_bytes());
        rec_stream.extend_from_slice(&bmp);
        rec_stream.extend_from_slice(&lo);
        rec_stream.extend_from_slice(&pool);
    }
    let dims = [cols as u64, rows as u64];
    let rec_bytes = rec_stream.len() as u64;
    let entry_len = 4 + 8 + 8 * dims.len() + 48 + name.len();
    let data_off = align_up(HEADER_BYTES + entry_len, 256);
    let rec_off = align_up(data_off, 8);
    let idx_off = align_up(rec_off + rec_stream.len(), 8);
    let total = idx_off + nblocks * 8;
    let mut file = vec![0u8; total];
    {
        let mut w = &mut file[..];
        w.write_all(MAGIC).unwrap();
        w.write_all(&VERSION.to_le_bytes()).unwrap();
        w.write_all(&1u32.to_le_bytes()).unwrap();
        w.write_all(&(data_off as u64).to_le_bytes()).unwrap();
        w.write_all(&(name.len() as u16).to_le_bytes()).unwrap();
        w.write_all(&[dims.len() as u8, 0]).unwrap();
        w.write_all(&(n_elems as u64).to_le_bytes()).unwrap();
        for &d in &dims {
            w.write_all(&d.to_le_bytes()).unwrap();
        }
        w.write_all(&(rec_off as u64).to_le_bytes()).unwrap();
        w.write_all(&(idx_off as u64).to_le_bytes()).unwrap();
        w.write_all(&0u64.to_le_bytes()).unwrap();
        w.write_all(&0u64.to_le_bytes()).unwrap();
        w.write_all(&rec_bytes.to_le_bytes()).unwrap();
        w.write_all(&0u64.to_le_bytes()).unwrap();
        w.write_all(name.as_bytes()).unwrap();
    }
    file[rec_off..rec_off + rec_stream.len()].copy_from_slice(&rec_stream);
    for (b, off) in idx.chunks_exact(8).enumerate() {
        file[idx_off + b * 8..idx_off + b * 8 + 8].copy_from_slice(off);
    }
    let dir = std::env::temp_dir();
    let klsb_path = dir.join(format!("strata-bench-{}-{tag}.klsb", std::process::id()));
    let gguf_path = dir.join(format!("strata-bench-{}-{tag}.gguf", std::process::id()));
    std::fs::write(&klsb_path, &file).unwrap();
    write_test_gguf(&gguf_path, name, &dims, &q4);
    Syn { klsb_path, gguf_path, name }
}

fn test_activations(cols: usize, seed: u64) -> Vec<f32> {
    (0..cols)
        .map(|i| {
            let h = mix64((i as u64) ^ seed ^ 0xdead_beef);
            let bits = (h as u32) & 0x3fff_ffff;
            let v = f32::from_bits(bits | 0x3f80_0000);
            if h & 1 == 0 { v } else { -v }
        })
        .collect()
}

fn bench<F: FnMut()>(label: &str, elems_per_call: f64, reps: usize, mut f: F) {
    f();
    let t = Instant::now();
    for _ in 0..reps {
        f();
    }
    let dt = t.elapsed().as_secs_f64();
    println!(
        "{label:34}: {:8.3} ms/call  {:6.3} Gelem/s",
        dt * 1e3 / reps as f64,
        elems_per_call * reps as f64 / dt / 1e9
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let max_threads: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(0);

    // Keep the sidecar files alive for the duration of the mmap-backed slices.
    struct Keep {
        synth: Syn,
        k: Klsb,
        g: Gguf,
    }
    fn make(tag: &str, cols: usize, rows: usize, seed: u64) -> Keep {
        let syn = build_sidecar(tag, cols, rows, seed);
        let k = Klsb::open(&syn.klsb_path).unwrap();
        let g = Gguf::open(&syn.gguf_path).unwrap();
        k.validate_against(&g).unwrap();
        Keep { synth: syn, k, g }
    }
    fn slice<'a>(keep: &'a Keep) -> KlsbSlice<'a> {
        let g = &keep.g;
        let bytes = g.bytes(g.tensors.get(keep.synth.name).unwrap());
        KlsbSlice::resolve(&keep.k, g, bytes).unwrap()
    }

    // 1) 128x2048 single-token matvec x 64 tokens/iterations (matches the unit microbench shape).
    let small = make("small", 2048, 128, 0x00c0_ffee);
    let cols = 2048usize;
    let rows = 128usize;
    let x = test_activations(cols, 1);
    let mut y = vec![0f32; rows];
    let ks = slice(&small);
    let pool1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    pool1.install(|| {
        bench("128x2048 matvec x64 (1 thread)", (rows * cols) as f64, 64, || {
            ks.exact_matvec(rows, cols, &x, &mut y, 0.75);
            std::hint::black_box(&y);
        });
    });

    // 2) 128x2048 x 13 tokens multi-token matmul.
    let xs: Vec<Vec<f32>> = (0..13).map(|t| test_activations(cols, t as u64 + 3)).collect();
    let xrefs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
    pool1.install(|| {
        bench("128x2048 x13 matmul (1 thread)", (rows * cols * 13) as f64, 8, || {
            let out = ks.exact_matmul(rows, cols, &xrefs, 0.75);
            std::hint::black_box(&out);
        });
    });

    // 3) expert slab 512x2048, single token and 13 tokens.
    let slab = make("slab", 2048, 512, 0x51ab);
    let ks_slab = slice(&slab);
    let mut y_slab = vec![0f32; 512];
    pool1.install(|| {
        bench("512x2048 matvec x64 (1 thread)", (512 * cols) as f64, 64, || {
            ks_slab.exact_matvec(512, cols, &x, &mut y_slab, 0.75);
            std::hint::black_box(&y_slab);
        });
        bench("512x2048 x13 matmul (1 thread)", (512 * cols * 13) as f64, 16, || {
            let out = ks_slab.exact_matmul(512, cols, &xrefs, 0.75);
            std::hint::black_box(&out);
        });
    });

    // 4) dense 2048 -> 8192 x 13 prefill (33.5M weight elems, ~50 MB sidecar+q4 footprint).
    let dense = make("dense", 2048, 8192, 0x8192);
    let ks_dense = slice(&dense);
    pool1.install(|| {
        bench("8192x2048 x13 dense (1 thread)", (8192 * cols * 13) as f64, 3, || {
            let out = ks_dense.exact_matmul(8192, cols, &xrefs, 0.75);
            std::hint::black_box(&out);
        });
    });

    // 5) thread scaling on the dense prefill and on 128x2048x13.
    let avail = if max_threads == 0 { 12 } else { max_threads };
    let mut threads = vec![1usize, 4, 8, 12];
    threads.retain(|&t| t <= avail);
    println!("thread scaling (dense 8192x2048 x13, exact_matmul):");
    let mut base = 0f64;
    for &t in &threads {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(t).build().unwrap();
        pool.install(|| {
            let out = ks_dense.exact_matmul(8192, cols, &xrefs, 0.75);
            std::hint::black_box(&out);
            let st = Instant::now();
            let out = ks_dense.exact_matmul(8192, cols, &xrefs, 0.75);
            let dt = st.elapsed().as_secs_f64();
            std::hint::black_box(&out);
            let rate = (8192 * cols * 13) as f64 / dt / 1e9;
            if base == 0.0 {
                base = rate;
            }
            println!("  {:2} threads: {:8.3} ms  {:6.3} Gelem/s  {:.2}x", t, dt * 1e3, rate, rate / base);
        });
    }
    println!("thread scaling (128x2048 x13, exact_matmul):");
    let mut base = 0f64;
    for &t in &threads {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(t).build().unwrap();
        pool.install(|| {
            let out = ks.exact_matmul(rows, cols, &xrefs, 0.75);
            std::hint::black_box(&out);
            let reps = 16usize;
            let st = Instant::now();
            for _ in 0..reps {
                let out = ks.exact_matmul(rows, cols, &xrefs, 0.75);
                std::hint::black_box(&out);
            }
            let dt = st.elapsed().as_secs_f64();
            let rate = (rows * cols * 13 * reps) as f64 / dt / 1e9;
            if base == 0.0 {
                base = rate;
            }
            println!("  {:2} threads: {:8.3} ms  {:6.3} Gelem/s  {:.2}x", t, dt * 1e3 / reps as f64, rate, rate / base);
        });
    }
    for keep in [&small, &slab, &dense] {
        let _ = std::fs::remove_file(&keep.synth.klsb_path);
        let _ = std::fs::remove_file(&keep.synth.gguf_path);
    }
}

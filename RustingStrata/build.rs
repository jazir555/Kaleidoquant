use std::env;
use std::path::PathBuf;

fn main() {
    // Single source of truth for the KLSB v6 per-q-width lo table (index q+8).
    // Consumed by klsb.rs (`V6_QWIDTH` via generated include) and by the CUDA device
    // source (placeholder substitution in `cuda::source_with`). The Python mirror in
    // streaming_kaleidoscope.py (`_KLSB_V6_QWIDTH`) is golden-checked by byte-identical
    // Rust/Python builds and the pinned literal in the klsb tests.
    const QW: [u32; 16] = [8, 6, 6, 6, 6, 7, 7, 8, 8, 8, 7, 7, 6, 6, 6, 5];
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let rs = format!(
        "pub(crate) const V6_QWIDTH: [usize; 16] = [{}];\n",
        QW.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(", ")
    );
    std::fs::write(out.join("v6_qwidth.rs"), rs).unwrap();
    let cuda = QW.iter().map(|v| format!("{v}u")).collect::<Vec<_>>().join(", ");
    std::fs::write(out.join("v6_qwidth_values.txt"), cuda).unwrap();
    println!("cargo:rerun-if-changed=build.rs");
}

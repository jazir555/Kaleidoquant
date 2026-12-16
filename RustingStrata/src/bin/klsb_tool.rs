//! Kaleidoscope KLSB tooling: v2 encoder/build, verifier, v1->v2 converter, info.
//!
//! Usage:
//!   klsb_tool build   --q4 <q4.gguf> --bf16 <bf16.gguf> --out <path.klsb> [--only <name>]...
//!   klsb_tool verify  --q4 <q4.gguf> --bf16 <bf16.gguf> --klsb <sidecar.klsb> [--only <name>]...
//!   klsb_tool convert --in <v1.klsb> --out <v2.klsb> [--only <name>]...
//!   klsb_tool info    --klsb <path.klsb>
//!
//! Self-contained streaming parser/encoder/decoder over GGUF and KLSB files. No full tensor is
//! ever loaded: work is done in bounded 256-block chunks, and the per-tensor index stream is
//! staged in a temporary file while records are written.

use anyhow::{Context, Result, bail, ensure};
use std::collections::{HashMap, HashSet};
use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::process::ExitCode;

const KLSB_MAGIC: &[u8; 4] = b"KLSB";
const KLSB_V1: u32 = 1;
const KLSB_V2: u32 = 2;
const BLOCK_ELEMS: u64 = 256;
const REC_FIXED: usize = 288; // bmp[32] + lo[256]
const Q4_BLOCK_ELEMS: u64 = 32;
const Q4_BLOCK_BYTES: usize = 18;
const GGML_TYPE_Q4_0: u32 = 2;

// 16384 blocks = 4,194,304 elements per chunk (matches the Python default chunk size).
const CHUNK_BLOCKS: u64 = 16384;
const SUPER_BLOCKS: u64 = 16384;

const USAGE: &str = "\
Usage:
  klsb_tool build   --q4 <q4.gguf> --bf16 <bf16.gguf> --out <path.klsb> [--only <name>[,<name>...]]...
  klsb_tool verify  --q4 <q4.gguf> --bf16 <bf16.gguf> --klsb <sidecar.klsb> [--only <name>[,<name>...]]...
  klsb_tool convert --in <v1.klsb> --out <v2.klsb> [--only <name>[,<name>...]]...
  klsb_tool info    --klsb <path.klsb>
";

fn main() -> ExitCode {
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    if args.is_empty() {
        eprint!("{USAGE}");
        return ExitCode::from(2);
    }
    let cmd = args[0].to_string_lossy().into_owned();
    if matches!(cmd.as_str(), "-h" | "--help" | "help") {
        print!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let res = match cmd.as_str() {
        "build" => cmd_build(&args[1..]),
        "verify" => cmd_verify(&args[1..]),
        "convert" => cmd_convert(&args[1..]),
        "info" => cmd_info(&args[1..]),
        other => {
            eprintln!("klsb_tool: unknown subcommand {other:?}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match res {
        Ok(code) if code == 0 => ExitCode::SUCCESS,
        Ok(code) => ExitCode::from(code as u8),
        Err(e) => {
            eprintln!("klsb_tool: error: {e:#}");
            ExitCode::from(1)
        }
    }
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

fn align_up(x: u64, a: u64) -> u64 {
    debug_assert!(a.is_power_of_two());
    (x + a - 1) & !(a - 1)
}

fn read_u16_le(f: &mut File) -> Result<u16> {
    let mut b = [0u8; 2];
    f.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32_le(f: &mut File) -> Result<u32> {
    let mut b = [0u8; 4];
    f.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64_le(f: &mut File) -> Result<u64> {
    let mut b = [0u8; 8];
    f.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn skip_forward(f: &mut File, n: u64) -> Result<()> {
    if n == 0 {
        return Ok(());
    }
    let n = i64::try_from(n).context("seek length exceeds i64")?;
    f.seek(SeekFrom::Current(n))?;
    Ok(())
}

fn tensor_n_elems(name: &str, dims: &[u64]) -> Result<u64> {
    let mut n = 1u64;
    for &d in dims {
        n = n.checked_mul(d).with_context(|| format!("tensor {name}: dims overflow"))?;
    }
    Ok(n)
}

fn add_only_set(only: &mut HashSet<String>, raw: &str) -> std::result::Result<(), String> {
    let mut any = false;
    for part in raw.split(',') {
        let p = part.trim();
        if !p.is_empty() {
            only.insert(p.to_owned());
            any = true;
        }
    }
    if !any {
        return Err("--only requires a non-empty tensor name".to_owned());
    }
    Ok(())
}

fn next_value(
    args: &[OsString],
    idx: &mut usize,
    flag: &str,
    inline: Option<String>,
) -> std::result::Result<OsString, String> {
    if let Some(v) = inline {
        return Ok(OsString::from(v));
    }
    *idx += 1;
    args.get(*idx).cloned().ok_or_else(|| format!("missing value for {flag}"))
}

fn split_flag(s: &str) -> (String, Option<String>) {
    if let Some((f, v)) = s.split_once('=') {
        (f.to_owned(), Some(v.to_owned()))
    } else {
        (s.to_owned(), None)
    }
}

// ---------------------------------------------------------------------------
// CRC-32 (IEEE / zlib)
// ---------------------------------------------------------------------------

const fn make_crc_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0u32;
    while i < 256 {
        let mut c = i;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 };
            k += 1;
        }
        table[i as usize] = c;
        i += 1;
    }
    table
}

static CRC_TABLE: [u32; 256] = make_crc_table();

struct Crc32 {
    state: u32,
}

impl Crc32 {
    fn new() -> Self {
        Self { state: 0xffff_ffff }
    }

    fn update(&mut self, data: &[u8]) {
        let mut s = self.state;
        for &b in data {
            let idx = ((s ^ b as u32) & 0xff) as usize;
            s = CRC_TABLE[idx] ^ (s >> 8);
        }
        self.state = s;
    }

    fn finalize(&self) -> u32 {
        self.state ^ 0xffff_ffff
    }
}

// ---------------------------------------------------------------------------
// BF16 / fp16 / lex helpers (matches _klsb_bounds / kaleido_accel.c)
// ---------------------------------------------------------------------------

fn fp16_to_f32_bits(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp0 = ((h >> 10) & 0x1f) as i32;
    let mut mant = (h & 0x03ff) as u32;
    let bits = if exp0 == 0 {
        if mant == 0 {
            sign
        } else {
            let mut exp = 1i32;
            while mant & 0x0400 == 0 {
                mant <<= 1;
                exp -= 1;
            }
            mant &= 0x03ff;
            sign | (((exp + 112) as u32) << 23) | (mant << 13)
        }
    } else if exp0 == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | (((exp0 + 112) as u32) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

fn bf16_floor_f32bits(u: u32) -> u32 {
    let sign = u & 0x8000_0000;
    let mag = u & 0x7fff_ffff;
    let bump = if sign != 0 && (mag & 0xffff) != 0 { 0x1_0000 } else { 0 };
    ((mag & 0xffff_0000) + bump) | sign
}

fn bf16_ceil_f32bits(u: u32) -> u32 {
    let sign = u & 0x8000_0000;
    let mag = u & 0x7fff_ffff;
    let bump = if sign == 0 && (mag & 0xffff) != 0 { 0x1_0000 } else { 0 };
    ((mag & 0xffff_0000) + bump) | sign
}

fn lex16(u: u16) -> i32 {
    if u & 0x8000 != 0 { -1 - (u & 0x7fff) as i32 } else { (u & 0x7fff) as i32 }
}

fn lex_to_u16(l: i32) -> u16 {
    if l < 0 { (0x8000u32 | (-1 - l) as u32) as u16 } else { l as u16 }
}

fn bounds_for_group(d: f32, ll_tab: &mut [i32; 16], lh_tab: &mut [i32; 16]) {
    for qq in 0..16usize {
        let qf = (qq as i32 - 8) as f32;
        let lo_f = (qf - 0.5f32) * d;
        let hi_f = (qf + 0.5f32) * d;
        let llb = (bf16_ceil_f32bits(lo_f.to_bits()) >> 16) as u16;
        let lhb = (bf16_floor_f32bits(hi_f.to_bits()) >> 16) as u16;
        ll_tab[qq] = lex16(llb);
        lh_tab[qq] = lex16(lhb);
    }
}

// ---------------------------------------------------------------------------
// GGUF header parser (file order preserved, streaming seeks)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct GgufTensor {
    name: String,
    dims: Vec<u64>,
    ty: u32,
    offset: u64,
}

struct GgufHeader {
    tensors: Vec<GgufTensor>,
    data_start: u64,
}

fn fixed_value_size(ty: u32) -> Option<u64> {
    match ty {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4 | 5 | 6 => Some(4),
        10 | 11 | 12 => Some(8),
        _ => None,
    }
}

fn read_gguf_string(f: &mut File) -> Result<String> {
    let len = read_u64_le(f)?;
    ensure!(len <= (1u64 << 28), "GGUF string length {len} is unreasonable");
    let mut v = vec![0u8; len as usize];
    f.read_exact(&mut v)?;
    Ok(String::from_utf8_lossy(&v).into_owned())
}

fn skip_gguf_value(f: &mut File, ty: u32) -> Result<()> {
    if let Some(sz) = fixed_value_size(ty) {
        return skip_forward(f, sz);
    }
    match ty {
        8 => {
            let len = read_u64_le(f)?;
            skip_forward(f, len)?;
            Ok(())
        }
        9 => {
            let et = read_u32_le(f)?;
            let count = read_u64_le(f)?;
            if let Some(sz) = fixed_value_size(et) {
                let total = count.checked_mul(sz).context("GGUF array size overflow")?;
                skip_forward(f, total)?;
            } else if et == 8 {
                for _ in 0..count {
                    let len = read_u64_le(f)?;
                    skip_forward(f, len)?;
                }
            } else if et == 9 {
                for _ in 0..count {
                    skip_gguf_value(f, et)?;
                }
            } else {
                bail!("unknown GGUF array element type {et}");
            }
            Ok(())
        }
        _ => bail!("unknown GGUF metadata value type {ty}"),
    }
}

fn parse_gguf_header(f: &mut File) -> Result<GgufHeader> {
    f.seek(SeekFrom::Start(0))?;
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).context("read GGUF magic")?;
    ensure!(&magic == b"GGUF", "not a GGUF file (bad magic)");
    let version = read_u32_le(f)?;
    ensure!(version == 3, "unsupported GGUF version {version} (only v3 is supported)");
    let nt = read_u64_le(f)?;
    let nm = read_u64_le(f)?;
    ensure!(nt <= 2_000_000, "unreasonable GGUF tensor count {nt}");
    ensure!(nm <= 2_000_000, "unreasonable GGUF metadata count {nm}");

    let mut align = 32u64;
    for _ in 0..nm {
        let key = read_gguf_string(f)?;
        let ty = read_u32_le(f)?;
        if key == "general.alignment" && ty == 4 {
            align = read_u32_le(f)? as u64;
            ensure!(align > 0 && align.is_power_of_two(), "invalid general.alignment {align}");
        } else {
            skip_gguf_value(f, ty).with_context(|| format!("GGUF metadata key {key:?}"))?;
        }
    }

    let mut tensors = Vec::with_capacity(usize::try_from(nt).unwrap_or(0).min(4096));
    for i in 0..nt {
        let name = read_gguf_string(f).with_context(|| format!("GGUF tensor {i} name"))?;
        let nd = read_u32_le(f)?;
        ensure!((1..=8).contains(&nd), "tensor {name}: invalid n_dims {nd}");
        let mut dims = Vec::with_capacity(nd as usize);
        for _ in 0..nd {
            dims.push(read_u64_le(f)?);
        }
        let ty = read_u32_le(f)?;
        let offset = read_u64_le(f)?;
        tensors.push(GgufTensor { name, dims, ty, offset });
    }
    let header_end = f.stream_position()?;
    let data_start = align_up(header_end, align);
    Ok(GgufHeader { tensors, data_start })
}

// ---------------------------------------------------------------------------
// KLSB header parser
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct KlsbEntry {
    name: String,
    dims: Vec<u64>,
    n_elems: u64,
    fields: [u64; 6],
}

impl KlsbEntry {
    fn nblocks(&self) -> u64 {
        self.n_elems.div_ceil(BLOCK_ELEMS)
    }
    fn v2_rec_off(&self) -> u64 { self.fields[0] }
    fn v2_idx_off(&self) -> u64 { self.fields[1] }
    fn v2_rec_bytes(&self) -> u64 { self.fields[4] }
    fn v2_crc(&self) -> u32 { (self.fields[5] & 0xffff_ffff) as u32 }
    fn v1_lo_off(&self) -> u64 { self.fields[0] }
    fn v1_bmp_off(&self) -> u64 { self.fields[1] }
    fn v1_idx_off(&self) -> u64 { self.fields[2] }
    fn v1_hi_off(&self) -> u64 { self.fields[3] }
    fn v1_hi_bytes(&self) -> u64 { self.fields[4] }
    fn v1_crc(&self) -> u32 { (self.fields[5] & 0xffff_ffff) as u32 }
}

struct KlsbHeader {
    version: u32,
    data_off: u64,
    entries: Vec<KlsbEntry>,
}

fn parse_klsb_header(f: &mut File) -> Result<KlsbHeader> {
    f.seek(SeekFrom::Start(0))?;
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).context("truncated KLSB header")?;
    ensure!(&magic == KLSB_MAGIC, "not a KLSB file (bad magic)");
    let version = read_u32_le(f)?;
    ensure!(matches!(version, KLSB_V1 | KLSB_V2 | 3), "unsupported KLSB version {version}");
    let n = read_u32_le(f)?;
    let data_off = read_u64_le(f)?;
    let mut entries = Vec::with_capacity((n as usize).min(4096));
    for i in 0..n {
        let nl = read_u16_le(f).with_context(|| format!("KLSB entry {i}"))? as usize;
        let mut h = [0u8; 2];
        f.read_exact(&mut h)?;
        let ndim = h[0] as usize;
        let _flags = h[1];
        ensure!(ndim <= 64, "KLSB entry {i}: ndim {ndim} too large");
        let n_elems = read_u64_le(f)?;
        let mut dims = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            dims.push(read_u64_le(f)?);
        }
        let mut fields = [0u64; 6];
        for v in &mut fields {
            *v = read_u64_le(f)?;
        }
        let mut name_bytes = vec![0u8; nl];
        f.read_exact(&mut name_bytes)?;
        let name = String::from_utf8(name_bytes).with_context(|| format!("KLSB entry {i}: invalid UTF-8 name"))?;
        entries.push(KlsbEntry { name, dims, n_elems, fields });
    }
    Ok(KlsbHeader { version, data_off, entries })
}

fn entry_size(name: &str, ndim: usize) -> u64 {
    60 + 8 * ndim as u64 + name.len() as u64
}

// ---------------------------------------------------------------------------
// Temporary per-tensor idx staging file
// ---------------------------------------------------------------------------

struct TempIdx {
    path: PathBuf,
    file: Option<File>,
}

impl TempIdx {
    fn new() -> Result<Self> {
        let dir = std::env::temp_dir();
        for i in 0..1000u32 {
            let path = dir.join(format!("klsb_tool_{}_{}.idx.tmp", std::process::id(), i));
            match OpenOptions::new().read(true).write(true).create_new(true).open(&path) {
                Ok(file) => return Ok(Self { path, file: Some(file) }),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e).with_context(|| format!("create temp idx {}", path.display())),
            }
        }
        bail!("could not create a unique temporary idx file in {}", dir.display())
    }

    fn push(&mut self, v: u64) -> Result<()> {
        let f = self.file.as_mut().context("temp idx already closed")?;
        f.write_all(&v.to_le_bytes()).context("write temp idx")?;
        Ok(())
    }

    fn copy_to(&mut self, out: &mut File) -> Result<()> {
        let f = self.file.as_mut().context("temp idx already closed")?;
        f.flush()?;
        f.seek(SeekFrom::Start(0))?;
        std::io::copy(f, out).context("copy temp idx to output")?;
        Ok(())
    }

    fn close(&mut self) {
        self.file = None;
        let _ = std::fs::remove_file(&self.path);
    }
}

impl Drop for TempIdx {
    fn drop(&mut self) {
        self.close();
    }
}

// ---------------------------------------------------------------------------
// build
// ---------------------------------------------------------------------------

struct BuildArgs {
    q4: PathBuf,
    bf16: PathBuf,
    out: PathBuf,
    only: HashSet<String>,
}

fn parse_build(args: &[OsString]) -> std::result::Result<BuildArgs, String> {
    let mut q4: Option<PathBuf> = None;
    let mut bf16: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut only = HashSet::new();
    let mut i = 0;
    while i < args.len() {
        let s = args[i].to_string_lossy().into_owned();
        let (flag, inline) = split_flag(&s);
        match flag.as_str() {
            "-h" | "--help" => return Err("__help__".to_owned()),
            "--q4" => q4 = Some(PathBuf::from(next_value(args, &mut i, &flag, inline)?)),
            "--bf16" => bf16 = Some(PathBuf::from(next_value(args, &mut i, &flag, inline)?)),
            "--out" => out = Some(PathBuf::from(next_value(args, &mut i, &flag, inline)?)),
            "--only" => {
                let v = next_value(args, &mut i, &flag, inline)?;
                add_only_set(&mut only, &v.to_string_lossy())?;
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
        i += 1;
    }
    Ok(BuildArgs {
        q4: q4.ok_or_else(|| "missing --q4".to_owned())?,
        bf16: bf16.ok_or_else(|| "missing --bf16".to_owned())?,
        out: out.ok_or_else(|| "missing --out".to_owned())?,
        only,
    })
}

fn cmd_build(args: &[OsString]) -> Result<i32> {
    let a = match parse_build(args) {
        Ok(a) => a,
        Err(e) if e == "__help__" => {
            print!("{USAGE}");
            return Ok(0);
        }
        Err(e) => {
            eprintln!("klsb_tool build: {e}\n{USAGE}");
            return Ok(2);
        }
    };
    run_build(a)?;
    Ok(0)
}

struct OutEntry {
    name: String,
    dims: Vec<u64>,
    n_elems: u64,
    rec_off: u64,
    idx_off: u64,
    rec_bytes: u64,
    crc: u32,
}

fn run_build(a: BuildArgs) -> Result<()> {
    let mut fq = File::open(&a.q4).with_context(|| format!("open q4 {}", a.q4.display()))?;
    let mut fb = File::open(&a.bf16).with_context(|| format!("open bf16 {}", a.bf16.display()))?;
    let qlen = fq.metadata()?.len();
    let blen = fb.metadata()?.len();
    let q4_h = parse_gguf_header(&mut fq).with_context(|| format!("parse {}", a.q4.display()))?;
    let bf_h = parse_gguf_header(&mut fb).with_context(|| format!("parse {}", a.bf16.display()))?;

    let bf_map: HashMap<&str, usize> =
        bf_h.tensors.iter().enumerate().map(|(i, t)| (t.name.as_str(), i)).collect();

    let all_q4: Vec<&GgufTensor> = q4_h.tensors.iter().filter(|t| t.ty == GGML_TYPE_Q4_0).collect();
    if !a.only.is_empty() {
        let q4_names: HashSet<&str> = all_q4.iter().map(|t| t.name.as_str()).collect();
        for req in &a.only {
            ensure!(
                q4_names.contains(req.as_str()),
                "--only tensor {req:?} is not a Q4_0 tensor in {}",
                a.q4.display()
            );
        }
    }
    let selected: Vec<&GgufTensor> = all_q4
        .iter()
        .copied()
        .filter(|t| a.only.is_empty() || a.only.contains(&t.name))
        .collect();
    ensure!(!selected.is_empty(), "no Q4_0 tensors selected");

    let entries_size = selected
        .iter()
        .map(|t| entry_size(&t.name, t.dims.len()))
        .try_fold(0u64, |a, b| a.checked_add(b))
        .context("entries size overflow")?;
    let data_off = align_up(20 + entries_size, 256);

    // Validate tensor metadata up front so a bad input does not leave a partly-written file.
    let mut metas = Vec::with_capacity(selected.len());
    for qt in &selected {
        ensure!(qt.name.len() <= u16::MAX as usize, "tensor name too long for KLSB: {}", qt.name);
        ensure!(qt.dims.len() <= u8::MAX as usize, "tensor {}: too many dims", qt.name);
        let n = tensor_n_elems(&qt.name, &qt.dims)?;
        ensure!(n > 0 && n % Q4_BLOCK_ELEMS == 0, "tensor {}: element count {n} is not a positive multiple of 32", qt.name);
        let bidx = *bf_map.get(qt.name.as_str()).with_context(|| format!("tensor {} missing from BF16 GGUF", qt.name))?;
        let bt = &bf_h.tensors[bidx];
        ensure!(bt.dims == qt.dims, "tensor {}: BF16 dims {:?} != Q4 dims {:?}", qt.name, bt.dims, qt.dims);
        let qbytes = (n / Q4_BLOCK_ELEMS).checked_mul(Q4_BLOCK_BYTES as u64).context("q4 byte size overflow")?;
        let bbytes = n.checked_mul(2).context("bf16 byte size overflow")?;
        let qabs = q4_h.data_start.checked_add(qt.offset).context("q4 offset overflow")?;
        let babs = bf_h.data_start.checked_add(bt.offset).context("bf16 offset overflow")?;
        ensure!(qabs + qbytes <= qlen, "tensor {}: Q4 data range past EOF", qt.name);
        ensure!(babs + bbytes <= blen, "tensor {}: BF16 data range past EOF", qt.name);
        metas.push((qt, bt, n));
    }

    let mut fout = File::create(&a.out).with_context(|| format!("create {}", a.out.display()))?;
    fout.seek(SeekFrom::Start(data_off))?;

    let mut cursor = data_off;
    let mut out_entries = Vec::with_capacity(metas.len());
    let mut total_elems = 0u64;
    let mut total_rec = 0u64;
    let mut total_oow = 0u64;

    for (ti, (qt, bt, n)) in metas.iter().enumerate() {
        let rec_off = align_up(cursor, 8);
        let (crc, rec_bytes, idx_off, n_oow) = encode_tensor_v2(
            &mut fq,
            &mut fb,
            &mut fout,
            q4_h.data_start + qt.offset,
            bf_h.data_start + bt.offset,
            *n,
            rec_off,
        )
        .with_context(|| format!("encode tensor {}", qt.name))?;
        if n_oow > 0 {
            println!("[build] {}: {} out-of-window elems (absolute escapes)", qt.name, n_oow);
        }
        let nb = n.div_ceil(BLOCK_ELEMS);
        out_entries.push(OutEntry {
            name: qt.name.clone(),
            dims: qt.dims.clone(),
            n_elems: *n,
            rec_off,
            idx_off,
            rec_bytes,
            crc,
        });
        total_elems += *n;
        total_rec += rec_bytes;
        total_oow += n_oow;
        cursor = idx_off + 8 * nb;
        if (ti + 1) % 20 == 0 || ti + 1 == metas.len() {
            println!("[build] tensor {}/{} ({}) rec={} B", ti + 1, metas.len(), qt.name, rec_bytes);
        }
    }

    // Header + entry table at file start, zero-padded to data_off.
    let mut hdr = Vec::with_capacity(data_off as usize);
    hdr.extend_from_slice(KLSB_MAGIC);
    hdr.extend_from_slice(&KLSB_V2.to_le_bytes());
    hdr.extend_from_slice(&(out_entries.len() as u32).to_le_bytes());
    hdr.extend_from_slice(&data_off.to_le_bytes());
    for e in &out_entries {
        let name_bytes = e.name.as_bytes();
        hdr.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        hdr.push(e.dims.len() as u8);
        hdr.push(0u8);
        hdr.extend_from_slice(&e.n_elems.to_le_bytes());
        for &d in &e.dims {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&e.rec_off.to_le_bytes());
        hdr.extend_from_slice(&e.idx_off.to_le_bytes());
        hdr.extend_from_slice(&0u64.to_le_bytes());
        hdr.extend_from_slice(&0u64.to_le_bytes());
        hdr.extend_from_slice(&e.rec_bytes.to_le_bytes());
        hdr.extend_from_slice(&(e.crc as u64).to_le_bytes());
        hdr.extend_from_slice(name_bytes);
    }
    ensure!(hdr.len() as u64 <= data_off, "internal error: header exceeded data_off");
    fout.seek(SeekFrom::Start(0))?;
    fout.write_all(&hdr)?;
    if (hdr.len() as u64) < data_off {
        fout.write_all(&vec![0u8; (data_off - hdr.len() as u64) as usize])?;
    }
    fout.flush()?;
    let out_len = fout.metadata()?.len();
    println!(
        "[build] wrote {} ({} bytes, {} tensors, {} elems, rec {} B, out-of-window {})",
        a.out.display(),
        out_len,
        out_entries.len(),
        total_elems,
        total_rec,
        total_oow
    );
    Ok(())
}

fn encode_tensor_v2(
    fq: &mut File,
    fb: &mut File,
    fout: &mut File,
    q_off: u64,
    b_off: u64,
    n: u64,
    rec_off: u64,
) -> Result<(u32, u64, u64, u64)> {
    let nb = n.div_ceil(BLOCK_ELEMS);
    fout.seek(SeekFrom::Start(rec_off))?;
    fq.seek(SeekFrom::Start(q_off))?;
    fb.seek(SeekFrom::Start(b_off))?;
    let mut crc = Crc32::new();
    let mut tmp_idx = TempIdx::new()?;
    let mut rec_pos = 0u64;
    let mut done_blocks = 0u64;
    let mut tot_oow = 0u64;

    while done_blocks < nb {
        let bs = (nb - done_blocks).min(CHUNK_BLOCKS);
        let e_start = done_blocks * BLOCK_ELEMS;
        let m_pad = bs * BLOCK_ELEMS;
        let m_real = (n - e_start).min(m_pad);
        let q_real_bytes = ((m_real / Q4_BLOCK_ELEMS) as usize) * Q4_BLOCK_BYTES;
        let mut q4_chunk = vec![0u8; ((m_pad / Q4_BLOCK_ELEMS) as usize) * Q4_BLOCK_BYTES];
        fq.read_exact(&mut q4_chunk[..q_real_bytes])?;

        let mut raw = vec![0u8; (m_real * 2) as usize];
        fb.read_exact(&mut raw)?;
        crc.update(&raw);

        let mut target = vec![0u16; m_pad as usize];
        for (i, ch) in raw.chunks_exact(2).enumerate() {
            target[i] = u16::from_le_bytes([ch[0], ch[1]]);
        }

        let mut rec_out: Vec<u8> = Vec::with_capacity((bs as usize) * 400);
        let mut idx_vals: Vec<u64> = Vec::with_capacity(bs as usize);
        let mut pool: Vec<u8> = Vec::with_capacity(64);

        for k in 0..bs {
            let block_start = k * BLOCK_ELEMS;
            let block_global_start = e_start + block_start;
            let mut bmp = [0u8; 32];
            let mut lo = [0u8; 256];
            pool.clear();

            for g32 in 0..8usize {
                let gi0 = block_start + (g32 as u64) * 32;
                let padded_group = gi0 >= m_real;
                let d;
                let qbytes_off = ((gi0 / Q4_BLOCK_ELEMS) as usize) * Q4_BLOCK_BYTES;
                if padded_group {
                    d = 0.0f32;
                } else {
                    let d4bits = u16::from_le_bytes([q4_chunk[qbytes_off], q4_chunk[qbytes_off + 1]]);
                    d = fp16_to_f32_bits(d4bits);
                }
                let mut ll_tab = [0i32; 16];
                let mut lh_tab = [0i32; 16];
                bounds_for_group(d, &mut ll_tab, &mut lh_tab);
                let qs = if padded_group { &[][..] } else { &q4_chunk[qbytes_off + 2..qbytes_off + 18] };

                for p in 0..32usize {
                    let local = g32 * 32 + p;
                    let gi = gi0 + p as u64;
                    let (q, target_u16) = if padded_group {
                        (0i32, 0u16)
                    } else {
                        let qn = if p < 16 { qs[p] & 0x0f } else { qs[p - 16] >> 4 };
                        (qn as i32 - 8, target[gi as usize])
                    };
                    let lw = lex16(target_u16);
                    let qi = (q + 8) as usize;
                    let ll = ll_tab[qi];
                    let lh = lh_tab[qi];
                    if lw < ll || lw > lh {
                        tot_oow += 1;
                    }
                    let off = lw - ll;
                    lo[local] = (off & 0xff) as u8;
                    if off < 0 || off > 255 {
                        bmp[local >> 3] |= 1u8 << (7 - (local & 7));
                        pool.extend_from_slice(&target_u16.to_le_bytes());
                    }
                }
            }

            let real_in_block = if block_global_start >= n {
                0usize
            } else {
                (n - block_global_start).min(256) as usize
            };
            if real_in_block < 256 {
                lo[real_in_block..].fill(0);
            }

            idx_vals.push(rec_pos);
            rec_out.extend_from_slice(&bmp);
            rec_out.extend_from_slice(&lo);
            rec_out.extend_from_slice(&pool);
            rec_pos += (REC_FIXED + pool.len()) as u64;
        }

        fout.write_all(&rec_out).context("write record stream")?;
        for v in idx_vals {
            tmp_idx.push(v)?;
        }
        done_blocks += bs;
    }

    let idx_off = align_up(rec_off + rec_pos, 8);
    let cur = fout.stream_position()?;
    ensure!(cur == rec_off + rec_pos, "internal error: record stream position mismatch");
    if idx_off > cur {
        fout.write_all(&vec![0u8; (idx_off - cur) as usize])?;
    }
    tmp_idx.copy_to(fout)?;
    tmp_idx.close();
    let idx_bytes = nb.checked_mul(8).context("idx size overflow")?;
    let end = fout.stream_position()?;
    ensure!(end == idx_off + idx_bytes, "internal error: idx stream length mismatch");
    Ok((crc.finalize(), rec_pos, idx_off, tot_oow))
}

// ---------------------------------------------------------------------------
// verify
// ---------------------------------------------------------------------------

struct VerifyArgs {
    q4: PathBuf,
    bf16: PathBuf,
    klsb: PathBuf,
    only: HashSet<String>,
}

fn parse_verify(args: &[OsString]) -> std::result::Result<VerifyArgs, String> {
    let mut q4 = None;
    let mut bf16 = None;
    let mut klsb = None;
    let mut only = HashSet::new();
    let mut i = 0;
    while i < args.len() {
        let s = args[i].to_string_lossy().into_owned();
        let (flag, inline) = split_flag(&s);
        match flag.as_str() {
            "-h" | "--help" => return Err("__help__".to_owned()),
            "--q4" => q4 = Some(PathBuf::from(next_value(args, &mut i, &flag, inline)?)),
            "--bf16" => bf16 = Some(PathBuf::from(next_value(args, &mut i, &flag, inline)?)),
            "--klsb" => klsb = Some(PathBuf::from(next_value(args, &mut i, &flag, inline)?)),
            "--only" => {
                let v = next_value(args, &mut i, &flag, inline)?;
                add_only_set(&mut only, &v.to_string_lossy())?;
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
        i += 1;
    }
    Ok(VerifyArgs {
        q4: q4.ok_or_else(|| "missing --q4".to_owned())?,
        bf16: bf16.ok_or_else(|| "missing --bf16".to_owned())?,
        klsb: klsb.ok_or_else(|| "missing --klsb".to_owned())?,
        only,
    })
}

fn cmd_verify(args: &[OsString]) -> Result<i32> {
    let a = match parse_verify(args) {
        Ok(a) => a,
        Err(e) if e == "__help__" => {
            print!("{USAGE}");
            return Ok(0);
        }
        Err(e) => {
            eprintln!("klsb_tool verify: {e}\n{USAGE}");
            return Ok(2);
        }
    };
    run_verify(a)
}

fn run_verify(a: VerifyArgs) -> Result<i32> {
    let mut fq = File::open(&a.q4).with_context(|| format!("open q4 {}", a.q4.display()))?;
    let mut fb = File::open(&a.bf16).with_context(|| format!("open bf16 {}", a.bf16.display()))?;
    let mut fk = File::open(&a.klsb).with_context(|| format!("open klsb {}", a.klsb.display()))?;
    let qlen = fq.metadata()?.len();
    let blen = fb.metadata()?.len();
    let klen = fk.metadata()?.len();

    let q4_h = parse_gguf_header(&mut fq).with_context(|| format!("parse {}", a.q4.display()))?;
    let bf_h = parse_gguf_header(&mut fb).with_context(|| format!("parse {}", a.bf16.display()))?;
    let kh = parse_klsb_header(&mut fk).with_context(|| format!("parse {}", a.klsb.display()))?;
    ensure!(
        kh.version == KLSB_V2,
        "verify requires a KLSB v2 sidecar (got version {}); use convert for v1",
        kh.version
    );

    let mut qmap: HashMap<&str, usize> = HashMap::new();
    for (i, t) in q4_h.tensors.iter().enumerate() {
        qmap.insert(t.name.as_str(), i);
    }
    let mut bmap: HashMap<&str, usize> = HashMap::new();
    for (i, t) in bf_h.tensors.iter().enumerate() {
        bmap.insert(t.name.as_str(), i);
    }

    if !a.only.is_empty() {
        let present: HashSet<&str> = kh.entries.iter().map(|e| e.name.as_str()).collect();
        for req in &a.only {
            ensure!(present.contains(req.as_str()), "--only tensor {req:?} is not in {}", a.klsb.display());
        }
    }
    let selected: Vec<&KlsbEntry> = kh
        .entries
        .iter()
        .filter(|e| a.only.is_empty() || a.only.contains(&e.name))
        .collect();
    ensure!(!selected.is_empty(), "no KLSB entries selected");

    let mut total_elems = 0u64;
    let mut total_mism = 0u64;
    let mut bad_tensors = 0u64;

    for e in selected {
        let mut reasons: Vec<String> = Vec::new();
        let n = e.n_elems;
        let nb = e.nblocks();
        let rec_off = e.v2_rec_off();
        let idx_off = e.v2_idx_off();
        let rec_bytes = e.v2_rec_bytes();
        let want_crc = e.v2_crc();

        let prod = tensor_n_elems(&e.name, &e.dims).unwrap_or(u64::MAX);
        if prod != n {
            reasons.push(format!("n_elems {} != dims product {prod}", n));
        }

        let qi = match qmap.get(e.name.as_str()) {
            Some(&i) => i,
            None => {
                println!("[verify] {}: FAIL (missing from Q4 GGUF)", e.name);
                reasons.push("missing from Q4 GGUF".to_owned());
                bad_tensors += 1;
                continue;
            }
        };
        let bi = match bmap.get(e.name.as_str()) {
            Some(&i) => i,
            None => {
                println!("[verify] {}: FAIL (missing from BF16 GGUF)", e.name);
                reasons.push("missing from BF16 GGUF".to_owned());
                bad_tensors += 1;
                continue;
            }
        };
        let qt = &q4_h.tensors[qi];
        let bt = &bf_h.tensors[bi];
        if qt.ty != GGML_TYPE_Q4_0 {
            reasons.push(format!("Q4 GGUF tensor type {} is not Q4_0 (2)", qt.ty));
        }
        if qt.dims != e.dims {
            reasons.push(format!("Q4 dims {:?} != KLSB dims {:?}", qt.dims, e.dims));
        }
        if bt.dims != e.dims {
            reasons.push(format!("BF16 dims {:?} != KLSB dims {:?}", bt.dims, e.dims));
        }
        if n % Q4_BLOCK_ELEMS != 0 {
            reasons.push(format!("n_elems {n} is not a multiple of 32"));
        }
        let idx_len = nb.checked_mul(8).unwrap_or(u64::MAX);
        let qbytes = (n / Q4_BLOCK_ELEMS).checked_mul(Q4_BLOCK_BYTES as u64).unwrap_or(u64::MAX);
        let bbytes = n.checked_mul(2).unwrap_or(u64::MAX);
        let qabs = q4_h.data_start.checked_add(qt.offset).unwrap_or(u64::MAX);
        let babs = bf_h.data_start.checked_add(bt.offset).unwrap_or(u64::MAX);
        if idx_off.checked_add(idx_len).is_none_or(|x| x > klen) {
            reasons.push("idx range past sidecar EOF".to_owned());
        }
        if rec_off.checked_add(rec_bytes).is_none_or(|x| x > klen) {
            reasons.push("rec range past sidecar EOF".to_owned());
        }
        if qabs.checked_add(qbytes).is_none_or(|x| x > qlen) {
            reasons.push("Q4 tensor range past EOF".to_owned());
        }
        if babs.checked_add(bbytes).is_none_or(|x| x > blen) {
            reasons.push("BF16 tensor range past EOF".to_owned());
        }

        total_elems = total_elems.saturating_add(n);

        let mut mism = 0u64;
        let mut first_bad: Option<(u64, u16, u16)> = None;
        let mut idx_err = false;
        let mut rec_err = false;
        let mut crc = Crc32::new();
        let mut completed = false;

        if reasons.is_empty() {
            fq.seek(SeekFrom::Start(qabs))?;
            fb.seek(SeekFrom::Start(babs))?;
            let mut done_blocks = 0u64;
            while done_blocks < nb {
                let bs = (nb - done_blocks).min(CHUNK_BLOCKS);
                let e_start = done_blocks * BLOCK_ELEMS;
                let m_real = (n - e_start).min(bs * BLOCK_ELEMS);
                let q_real_bytes = ((m_real / Q4_BLOCK_ELEMS) as usize) * Q4_BLOCK_BYTES;

                let mut q4_chunk = vec![0u8; q_real_bytes];
                fq.read_exact(&mut q4_chunk).context("read Q4 chunk")?;
                let mut ref_raw = vec![0u8; (m_real * 2) as usize];
                fb.read_exact(&mut ref_raw).context("read BF16 chunk")?;

                let mut idx_raw = vec![0u8; (bs as usize) * 8];
                fk.seek(SeekFrom::Start(idx_off + done_blocks * 8))?;
                fk.read_exact(&mut idx_raw).context("read idx chunk")?;
                let idxs: Vec<u64> = idx_raw
                    .chunks_exact(8)
                    .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                let next_off = if done_blocks + bs < nb {
                    fk.seek(SeekFrom::Start(idx_off + (done_blocks + bs) * 8))?;
                    read_u64_le(&mut fk)?
                } else {
                    rec_bytes
                };

                let mut chunk_idx_bad = false;
                if done_blocks == 0 && idxs[0] != 0 {
                    chunk_idx_bad = true;
                }
                for b in 0..bs as usize {
                    let cur = idxs[b];
                    let next = if b + 1 < bs as usize { idxs[b + 1] } else { next_off };
                    if cur > rec_bytes || next < cur || next > rec_bytes {
                        chunk_idx_bad = true;
                    }
                    if b == 0 && idxs[0] > rec_bytes {
                        chunk_idx_bad = true;
                    }
                }
                if chunk_idx_bad {
                    idx_err = true;
                    break;
                }
                let rec_start = idxs[0];
                let rec_end = next_off;
                let rec_len = rec_end - rec_start;
                if rec_len > bs * 800 {
                    rec_err = true;
                    break;
                }
                let mut rec_chunk = vec![0u8; rec_len as usize];
                fk.seek(SeekFrom::Start(rec_off + rec_start))?;
                fk.read_exact(&mut rec_chunk).context("read record chunk")?;

                for b in 0..bs as usize {
                    let rec_s = (idxs[b] - rec_start) as usize;
                    let rec_e = (if b + 1 < bs as usize { idxs[b + 1] } else { next_off } - rec_start) as usize;
                    if rec_e < rec_s || rec_e > rec_chunk.len() || rec_e - rec_s < REC_FIXED {
                        rec_err = true;
                        break;
                    }
                    let rec = &rec_chunk[rec_s..rec_e];
                    let bmp = &rec[..32];
                    let lo = &rec[32..REC_FIXED];
                    let pool = &rec[REC_FIXED..];
                    let esc_count: usize = bmp.iter().map(|x| x.count_ones() as usize).sum();
                    if rec.len() != REC_FIXED + 2 * esc_count {
                        rec_err = true;
                    }
                    if rec.len() < REC_FIXED + 2 * esc_count {
                        // Pool is too short for the escapes claimed by the bitmap; fail safely below.
                        rec_err = true;
                    }
                    let block_global = e_start + (b as u64) * BLOCK_ELEMS;
                    if block_global >= n {
                        break;
                    }
                    let real_in_block = ((n - block_global) as usize).min(256);
                    let q4_block_base = b * 8 * Q4_BLOCK_BYTES;
                    let mut rank = 0usize;
                    for g in 0..8usize {
                        let g_base = g * 32;
                        if g_base >= real_in_block {
                            break;
                        }
                        let qb = &q4_chunk[q4_block_base + g * Q4_BLOCK_BYTES..q4_block_base + (g + 1) * Q4_BLOCK_BYTES];
                        let d = fp16_to_f32_bits(u16::from_le_bytes([qb[0], qb[1]]));
                        let qs = &qb[2..18];
                        let mut ll_tab = [0i32; 16];
                        let mut lh_tab = [0i32; 16];
                        bounds_for_group(d, &mut ll_tab, &mut lh_tab);
                        for p in 0..32usize {
                            let local = g_base + p;
                            if local >= real_in_block {
                                break;
                            }
                            let qn = if p < 16 { qs[p] & 0x0f } else { qs[p - 16] >> 4 };
                            let bit = (bmp[local >> 3] >> (7 - (local & 7))) & 1;
                            let got = if bit != 0 {
                                let poff = rank * 2;
                                rank += 1;
                                if poff + 2 > pool.len() {
                                    rec_err = true;
                                    0u16
                                } else {
                                    u16::from_le_bytes([pool[poff], pool[poff + 1]])
                                }
                            } else {
                                let lw = ll_tab[qn as usize] + lo[local] as i32;
                                lex_to_u16(lw)
                            };
                            let idx_in_chunk = b * 256 + local;
                            let want = u16::from_le_bytes([ref_raw[2 * idx_in_chunk], ref_raw[2 * idx_in_chunk + 1]]);
                            if got != want {
                                mism += 1;
                                if first_bad.is_none() {
                                    first_bad = Some((block_global + local as u64, got, want));
                                }
                            }
                            crc.update(&got.to_le_bytes());
                        }
                    }
                }
                if rec_err {
                    break;
                }
                done_blocks += bs;
            }
            completed = done_blocks >= nb && !idx_err && !rec_err;
        }

        let crc_ok = completed && crc.finalize() == want_crc;
        if completed && !crc_ok {
            reasons.push(format!("CRC mismatch got 0x{:08x} want 0x{:08x}", crc.finalize(), want_crc));
        }
        if idx_err {
            reasons.push("invalid idx (not monotonic or out of bounds)".to_owned());
        }
        if rec_err {
            reasons.push("invalid record framing/pool length".to_owned());
        }
        if mism > 0 {
            if let Some((elem, got, want)) = first_bad {
                reasons.push(format!("first mismatch elem {elem}: got 0x{got:04x} want 0x{want:04x}"));
            }
        }
        total_mism += mism;

        if reasons.is_empty() {
            println!(
                "[verify] {}: OK (elems={}, nblocks={}, rec_bytes={}, crc=0x{:08x})",
                e.name, n, nb, rec_bytes, want_crc
            );
        } else {
            println!(
                "[verify] {}: FAIL (elems={}, mismatches={}, {})",
                e.name,
                n,
                mism,
                reasons.join("; ")
            );
            bad_tensors += 1;
        }
    }

    println!(
        "[verify] {} elems checked, {} mismatches, {} bad tensors",
        total_elems, total_mism, bad_tensors
    );
    Ok(if bad_tensors == 0 && total_mism == 0 { 0 } else { 1 })
}

// ---------------------------------------------------------------------------
// convert (v1 -> v2)
// ---------------------------------------------------------------------------

struct ConvertArgs {
    input: PathBuf,
    out: PathBuf,
    only: HashSet<String>,
}

fn parse_convert(args: &[OsString]) -> std::result::Result<ConvertArgs, String> {
    let mut input = None;
    let mut out = None;
    let mut only = HashSet::new();
    let mut i = 0;
    while i < args.len() {
        let s = args[i].to_string_lossy().into_owned();
        let (flag, inline) = split_flag(&s);
        match flag.as_str() {
            "-h" | "--help" => return Err("__help__".to_owned()),
            "--in" => input = Some(PathBuf::from(next_value(args, &mut i, &flag, inline)?)),
            "--out" => out = Some(PathBuf::from(next_value(args, &mut i, &flag, inline)?)),
            "--only" => {
                let v = next_value(args, &mut i, &flag, inline)?;
                add_only_set(&mut only, &v.to_string_lossy())?;
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
        i += 1;
    }
    Ok(ConvertArgs {
        input: input.ok_or_else(|| "missing --in".to_owned())?,
        out: out.ok_or_else(|| "missing --out".to_owned())?,
        only,
    })
}

fn cmd_convert(args: &[OsString]) -> Result<i32> {
    let a = match parse_convert(args) {
        Ok(a) => a,
        Err(e) if e == "__help__" => {
            print!("{USAGE}");
            return Ok(0);
        }
        Err(e) => {
            eprintln!("klsb_tool convert: {e}\n{USAGE}");
            return Ok(2);
        }
    };
    run_convert(a)?;
    Ok(0)
}

struct ConvertEntry {
    name: String,
    dims: Vec<u64>,
    n_elems: u64,
    rec_off: u64,
    idx_off: u64,
    rec_bytes: u64,
    crc: u64,
}

fn run_convert(a: ConvertArgs) -> Result<()> {
    let mut fin = File::open(&a.input).with_context(|| format!("open input {}", a.input.display()))?;
    let ih = parse_klsb_header(&mut fin).with_context(|| format!("parse {}", a.input.display()))?;
    ensure!(ih.version == KLSB_V1, "convert input must be KLSB v1 (got version {})", ih.version);
    let in_len = fin.metadata()?.len();

    if !a.only.is_empty() {
        let present: HashSet<&str> = ih.entries.iter().map(|e| e.name.as_str()).collect();
        for req in &a.only {
            ensure!(present.contains(req.as_str()), "--only tensor {req:?} is not in {}", a.input.display());
        }
    }
    let selected: Vec<&KlsbEntry> = ih
        .entries
        .iter()
        .filter(|e| a.only.is_empty() || a.only.contains(&e.name))
        .collect();
    ensure!(!selected.is_empty(), "no KLSB entries selected");

    let entries_size = selected
        .iter()
        .map(|e| entry_size(&e.name, e.dims.len()))
        .try_fold(0u64, |a, b| a.checked_add(b))
        .context("entries size overflow")?;
    let data_off = align_up(20 + entries_size, 256);

    let mut fout = File::create(&a.out).with_context(|| format!("create {}", a.out.display()))?;
    fout.seek(SeekFrom::Start(data_off))?;
    let mut cursor = data_off;
    let mut out_entries = Vec::with_capacity(selected.len());
    let mut total_elems = 0u64;
    let mut total_rec = 0u64;

    for (ti, e) in selected.iter().enumerate() {
        let n = e.n_elems;
        let nb = n.div_ceil(BLOCK_ELEMS);
        ensure!(nb > 0 || n == 0, "tensor {}: invalid element count", e.name);
        let lo_off = e.v1_lo_off();
        let bmp_off = e.v1_bmp_off();
        let idx_off = e.v1_idx_off();
        let hi_off = e.v1_hi_off();
        let hi_bytes = e.v1_hi_bytes();
        let crc = e.fields[5];
        let ranges = [
            ("lo", lo_off, n),
            ("bmp", bmp_off, nb.checked_mul(32).unwrap_or(u64::MAX)),
            ("idx", idx_off, nb.checked_mul(4).unwrap_or(u64::MAX)),
            ("hi", hi_off, hi_bytes),
        ];
        for (label, off, len) in ranges {
            ensure!(
                off.checked_add(len).is_some_and(|x| x <= in_len),
                "tensor {}: v1 {label} range [{off}, +{len}) past input EOF",
                e.name
            );
        }

        let rec_off = align_up(cursor, 8);
        fout.seek(SeekFrom::Start(rec_off))?;
        let mut tmp_idx = TempIdx::new()?;
        let mut rec_pos = 0u64;
        let mut done_blocks = 0u64;

        while done_blocks < nb {
            let bs = (nb - done_blocks).min(SUPER_BLOCKS);
            let e_start = done_blocks * BLOCK_ELEMS;
            let m_real = (n - e_start).min(bs * BLOCK_ELEMS);
            let m_pad = bs * BLOCK_ELEMS;

            let mut lo_buf = vec![0u8; m_pad as usize];
            fin.seek(SeekFrom::Start(lo_off + e_start))?;
            fin.read_exact(&mut lo_buf[..m_real as usize]).context("read v1 lo")?;

            let mut bmp_buf = vec![0u8; (bs * 32) as usize];
            fin.seek(SeekFrom::Start(bmp_off + done_blocks * 32))?;
            fin.read_exact(&mut bmp_buf).context("read v1 bmp")?;

            let mut idx_raw = vec![0u8; (bs * 4) as usize];
            fin.seek(SeekFrom::Start(idx_off + done_blocks * 4))?;
            fin.read_exact(&mut idx_raw).context("read v1 idx")?;
            let idxs: Vec<u32> = idx_raw
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();

            let hi_start = idxs[0] as u64;
            let hi_end = if done_blocks + bs < nb {
                fin.seek(SeekFrom::Start(idx_off + (done_blocks + bs) * 4))?;
                read_u32_le(&mut fin)? as u64
            } else {
                hi_bytes
            };
            ensure!(
                hi_start <= hi_end && hi_end <= hi_bytes,
                "tensor {}: invalid v1 hi range {hi_start}..{hi_end} (hi_bytes {hi_bytes})",
                e.name
            );
            for w in idxs.windows(2) {
                ensure!(
                    w[0] <= w[1],
                    "tensor {}: v1 idx not monotonic in superchunk at block {}",
                    e.name,
                    done_blocks
                );
            }
            let hi_need = (hi_end - hi_start) as usize;
            ensure!(
                hi_need <= (m_pad * 2) as usize,
                "tensor {}: v1 hi range {hi_need} bytes exceeds 2 bytes/elem for {} elements",
                e.name,
                m_pad
            );
            let mut hi_buf = vec![0u8; hi_need];
            if hi_need > 0 {
                fin.seek(SeekFrom::Start(hi_off + hi_start))?;
                fin.read_exact(&mut hi_buf).context("read v1 hi")?;
            }

            let mut out_buf = Vec::with_capacity((bs as usize) * 350 + hi_need);
            let mut idx_vals = Vec::with_capacity(bs as usize);
            for b in 0..bs as usize {
                let cur_off = idxs[b] as u64;
                let next_off = if b + 1 < bs as usize { idxs[b + 1] as u64 } else { hi_end };
                ensure!(
                    cur_off <= next_off && next_off <= hi_end,
                    "tensor {}: invalid v1 idx at block {}",
                    e.name,
                    done_blocks + b as u64
                );
                let pool_off = (cur_off - hi_start) as usize;
                let pool_len = (next_off - cur_off) as usize;
                ensure!(
                    pool_off.checked_add(pool_len).is_some_and(|x| x <= hi_buf.len()),
                    "tensor {}: v1 pool range out of superchunk",
                    e.name
                );
                idx_vals.push(rec_pos);
                out_buf.extend_from_slice(&bmp_buf[b * 32..(b + 1) * 32]);
                out_buf.extend_from_slice(&lo_buf[b * 256..(b + 1) * 256]);
                out_buf.extend_from_slice(&hi_buf[pool_off..pool_off + pool_len]);
                rec_pos += (REC_FIXED + pool_len) as u64;
            }
            fout.write_all(&out_buf).context("write v2 records")?;
            for v in idx_vals {
                tmp_idx.push(v)?;
            }
            done_blocks += bs;
        }

        let idx_off_v2 = align_up(rec_off + rec_pos, 8);
        let cur = fout.stream_position()?;
        ensure!(cur == rec_off + rec_pos, "internal error: convert record position mismatch");
        if idx_off_v2 > cur {
            fout.write_all(&vec![0u8; (idx_off_v2 - cur) as usize])?;
        }
        tmp_idx.copy_to(&mut fout)?;
        tmp_idx.close();
        let end = fout.stream_position()?;
        ensure!(end == idx_off_v2 + 8 * nb, "internal error: convert idx length mismatch");
        cursor = end;

        out_entries.push(ConvertEntry {
            name: e.name.clone(),
            dims: e.dims.clone(),
            n_elems: n,
            rec_off,
            idx_off: idx_off_v2,
            rec_bytes: rec_pos,
            crc,
        });
        total_elems += n;
        total_rec += rec_pos;
        if (ti + 1) % 50 == 0 || ti + 1 == selected.len() {
            println!("[convert] tensor {}/{} ({}) rec={} B", ti + 1, selected.len(), e.name, rec_pos);
        }
    }

    let mut hdr = Vec::with_capacity(data_off as usize);
    hdr.extend_from_slice(KLSB_MAGIC);
    hdr.extend_from_slice(&KLSB_V2.to_le_bytes());
    hdr.extend_from_slice(&(out_entries.len() as u32).to_le_bytes());
    hdr.extend_from_slice(&data_off.to_le_bytes());
    for e in &out_entries {
        let name_bytes = e.name.as_bytes();
        ensure!(name_bytes.len() <= u16::MAX as usize, "tensor name too long: {}", e.name);
        hdr.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        hdr.push(e.dims.len() as u8);
        hdr.push(0u8);
        hdr.extend_from_slice(&e.n_elems.to_le_bytes());
        for &d in &e.dims {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&e.rec_off.to_le_bytes());
        hdr.extend_from_slice(&e.idx_off.to_le_bytes());
        hdr.extend_from_slice(&0u64.to_le_bytes());
        hdr.extend_from_slice(&0u64.to_le_bytes());
        hdr.extend_from_slice(&e.rec_bytes.to_le_bytes());
        hdr.extend_from_slice(&e.crc.to_le_bytes());
        hdr.extend_from_slice(name_bytes);
    }
    ensure!(hdr.len() as u64 <= data_off, "internal error: convert header exceeded data_off");
    fout.seek(SeekFrom::Start(0))?;
    fout.write_all(&hdr)?;
    if (hdr.len() as u64) < data_off {
        fout.write_all(&vec![0u8; (data_off - hdr.len() as u64) as usize])?;
    }
    fout.flush()?;
    let out_len = fout.metadata()?.len();
    println!(
        "[convert] wrote {} ({} bytes, {} tensors, {} elems, rec {} B)",
        a.out.display(),
        out_len,
        out_entries.len(),
        total_elems,
        total_rec
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// info
// ---------------------------------------------------------------------------

struct InfoArgs {
    klsb: PathBuf,
}

fn parse_info(args: &[OsString]) -> std::result::Result<InfoArgs, String> {
    let mut klsb = None;
    let mut i = 0;
    while i < args.len() {
        let s = args[i].to_string_lossy().into_owned();
        let (flag, inline) = split_flag(&s);
        match flag.as_str() {
            "-h" | "--help" => return Err("__help__".to_owned()),
            "--klsb" => klsb = Some(PathBuf::from(next_value(args, &mut i, &flag, inline)?)),
            other => return Err(format!("unknown argument {other:?}")),
        }
        i += 1;
    }
    Ok(InfoArgs { klsb: klsb.ok_or_else(|| "missing --klsb".to_owned())? })
}

fn cmd_info(args: &[OsString]) -> Result<i32> {
    let a = match parse_info(args) {
        Ok(a) => a,
        Err(e) if e == "__help__" => {
            print!("{USAGE}");
            return Ok(0);
        }
        Err(e) => {
            eprintln!("klsb_tool info: {e}\n{USAGE}");
            return Ok(2);
        }
    };
    let mut f = File::open(&a.klsb).with_context(|| format!("open {}", a.klsb.display()))?;
    let h = parse_klsb_header(&mut f).with_context(|| format!("parse {}", a.klsb.display()))?;
    let file_len = f.metadata()?.len();
    println!(
        "version={} entries={} data_off={} file_bytes={}",
        h.version,
        h.entries.len(),
        h.data_off,
        file_len
    );
    let mut total_elems = 0u64;
    let mut total_blocks = 0u64;
    let mut total_rec = 0u64;
    let mut total_idx = 0u64;
    let mut total_hi = 0u64;
    for e in &h.entries {
        let nblocks = e.nblocks();
        let dims_s: Vec<String> = e.dims.iter().map(|d| d.to_string()).collect();
        if h.version == KLSB_V1 {
            let hi_bytes = e.v1_hi_bytes();
            println!(
                "  {} dims=[{}] n_elems={} nblocks={} lo_off={} bmp_off={} idx_off={} hi_off={} hi_bytes={} crc=0x{:08x}",
                e.name,
                dims_s.join(","),
                e.n_elems,
                nblocks,
                e.v1_lo_off(),
                e.v1_bmp_off(),
                e.v1_idx_off(),
                e.v1_hi_off(),
                hi_bytes,
                e.v1_crc()
            );
            total_hi += hi_bytes;
        } else {
            let rec_bytes = e.v2_rec_bytes();
            let idx_bytes = nblocks * 8;
            println!(
                "  {} dims=[{}] n_elems={} nblocks={} rec_off={} idx_off={} rec_bytes={} idx_bytes={} crc=0x{:08x}",
                e.name,
                dims_s.join(","),
                e.n_elems,
                nblocks,
                e.v2_rec_off(),
                e.v2_idx_off(),
                rec_bytes,
                idx_bytes,
                e.v2_crc()
            );
            total_rec += rec_bytes;
            total_idx += idx_bytes;
        }
        total_elems += e.n_elems;
        total_blocks += nblocks;
    }
    if h.version == KLSB_V1 {
        println!(
            "total: tensors={} elems={} blocks={} lo_bytes={} bmp_bytes={} idx_bytes={} hi_bytes={}",
            h.entries.len(),
            total_elems,
            total_blocks,
            total_elems,
            total_blocks * 32,
            total_blocks * 4,
            total_hi
        );
    } else {
        println!(
            "total: tensors={} elems={} blocks={} rec_bytes={} idx_bytes={} data_bytes={}",
            h.entries.len(),
            total_elems,
            total_blocks,
            total_rec,
            total_idx,
            total_rec + total_idx
        );
    }
    Ok(0)
}

//! MT12-style entropy coding of exact BF16 bit patterns (Pulsar-inspired adaptation): sign-plane
//! separation, magnitude-triple run coding over the exponent stream, a compact canonical-Huffman LUT
//! (code lengths capped at 12, package-merge), 7-bit packed mantissas, and a raw escape pool for
//! Inf/NaN. Lossless: every u16 round-trips bit-for-bit. Entries are coded in independent 256-element
//! blocks so a decoder can seek by block (and a future GPU kernel can unpack a block in shared memory).
//!
//! Layout of one entry segment: `[u32 nblocks][u32 off[nblocks] from segment start][blocks...]`.
//! Block: `[u16 n][u16 exp_len][u16 n_esc][u16 pad]` then sign plane (`ceil(n/8)` bytes, bit i =
//! sign of element i, LSB-first), Huffman exponent stream, packed mantissa stream (`ceil(7n/8)+2`
//! bytes, 7 bits per element LSB-first; escape elements carry 0), escape pool (u16 LE, element order).
//! Exponent symbol 256 (RUN3) means "the previous exponent repeats for the next two elements".

pub(crate) const NSYM: usize = 257;
pub(crate) const RUN3: u16 = 256;
pub(crate) const MAX_LEN: u8 = 12;
pub(crate) const BLOCK: usize = 256;

/// Canonical Huffman table over the 257-symbol exponent alphabet with a flat 12-bit decode LUT
/// (entries pack `symbol << 4 | length`; `u32::MAX` = invalid prefix).
pub(crate) struct HuffTable {
    lengths: [u8; NSYM],
    codes: [(u32, u8); NSYM],
    lut: Box<[u32; 1 << MAX_LEN]>,
}

impl HuffTable {
    /// Length-limited (<= 12) canonical code lengths from symbol frequencies (package-merge).
    /// Unused symbols get length 0; a single used symbol gets length 1.
    pub(crate) fn build(freq: &[u64; NSYM]) -> Self {
        Self::from_lengths(limited_lengths(freq, MAX_LEN))
    }

    pub(crate) fn from_lengths(lengths: [u8; NSYM]) -> Self {
        let codes = canonical_codes(&lengths);
        let mut lut = Box::new([u32::MAX; 1 << MAX_LEN]);
        for (sym, &(code, len)) in codes.iter().enumerate() {
            if len == 0 { continue; }
            let rev = code.reverse_bits() >> (32 - len as u32);
            let step = 1u32 << len;
            let mut idx = rev;
            while idx < (1u32 << MAX_LEN) {
                lut[idx as usize] = ((sym as u32) << 4) | len as u32;
                idx += step;
            }
        }
        Self { lengths, codes, lut }
    }

    pub(crate) fn lengths(&self) -> &[u8; NSYM] { &self.lengths }

    /// Kraft sum scaled by 2^12: <= 4096 for a valid prefix code.
    pub(crate) fn kraft12(&self) -> u32 {
        self.lengths.iter().map(|&l| if l == 0 { 0 } else { 1u32 << (MAX_LEN - l) }).sum()
    }

    fn code(&self, sym: u16) -> (u32, u8) { self.codes[sym as usize] }
}

/// Frequencies of the exponent symbols `bits` emits under the RUN3 scan (the exact scan the encoder
/// performs, so the table built from these counts can code the stream).
pub(crate) fn freq_of(bits: &[u16], freq: &mut [u64; NSYM]) {
    let mut exps = [0u8; BLOCK];
    for chunk in bits.chunks(BLOCK) {
        for (i, &b) in chunk.iter().enumerate() { exps[i] = ((b >> 7) & 0xFF) as u8; }
        scan_exps(&exps[..chunk.len()], &mut |s| freq[s as usize] += 1);
    }
}

/// Greedy symbol scan shared by the frequency pass and the encoder: emits each exponent once, then a
/// RUN3 whenever the next two exponents equal it.
fn scan_exps(exps: &[u8], emit: &mut dyn FnMut(u16)) {
    let mut p = 0usize;
    while p < exps.len() {
        emit(exps[p] as u16);
        if p + 2 < exps.len() && exps[p + 1] == exps[p] && exps[p + 2] == exps[p] {
            emit(RUN3);
            p += 3;
        } else {
            p += 1;
        }
    }
}

/// Package-merge: optimal code lengths subject to `max_len`.
fn limited_lengths(freq: &[u64; NSYM], max_len: u8) -> [u8; NSYM] {
    let mut lengths = [0u8; NSYM];
    let used: Vec<usize> = (0..NSYM).filter(|&s| freq[s] > 0).collect();
    if used.is_empty() { return lengths; }
    if used.len() == 1 { lengths[used[0]] = 1; return lengths; }
    #[derive(Clone)]
    struct Item { w: u64, syms: Vec<u16> }
    let mut leaves: Vec<Item> = used.iter().map(|&s| Item { w: freq[s], syms: vec![s as u16] }).collect();
    leaves.sort_by_key(|it| it.w);
    let mut lists: Vec<Vec<Item>> = vec![Vec::new(); max_len as usize + 1];
    lists[max_len as usize] = leaves.clone();
    for lvl in (1..max_len as usize).rev() {
        let mut packages: Vec<Item> = Vec::with_capacity(lists[lvl + 1].len() / 2);
        for pair in lists[lvl + 1].chunks(2) {
            if pair.len() == 2 {
                let mut syms = pair[0].syms.clone();
                syms.extend_from_slice(&pair[1].syms);
                packages.push(Item { w: pair[0].w + pair[1].w, syms });
            }
        }
        let mut merged = Vec::with_capacity(leaves.len() + packages.len());
        let (mut i, mut j) = (0usize, 0usize);
        while i < leaves.len() || j < packages.len() {
            if j >= packages.len() || (i < leaves.len() && leaves[i].w <= packages[j].w) {
                merged.push(leaves[i].clone());
                i += 1;
            } else {
                merged.push(packages[j].clone());
                j += 1;
            }
        }
        lists[lvl] = merged;
    }
    for item in lists[1].iter().take(2 * used.len() - 2) {
        for &s in &item.syms { lengths[s as usize] += 1; }
    }
    lengths
}

fn canonical_codes(lengths: &[u8; NSYM]) -> [(u32, u8); NSYM] {
    let mut codes = [(0u32, 0u8); NSYM];
    let mut bl_count = [0u32; 32];
    for &l in lengths.iter() { if l > 0 { bl_count[l as usize] += 1; } }
    let mut next_code = [0u32; 32];
    let mut code = 0u32;
    for bits in 1..32 {
        code = (code + bl_count[bits - 1]) << 1;
        next_code[bits] = code;
    }
    for (s, &l) in lengths.iter().enumerate() {
        if l > 0 {
            codes[s] = (next_code[l as usize], l);
            next_code[l as usize] += 1;
        }
    }
    codes
}

struct BitWriter { out: Vec<u8>, acc: u64, nbits: u32 }

impl BitWriter {
    fn new() -> Self { Self { out: Vec::new(), acc: 0, nbits: 0 } }
    fn push(&mut self, code: u32, len: u8) {
        let rev = code.reverse_bits() >> (32 - len as u32);
        self.acc |= (rev as u64) << self.nbits;
        self.nbits += len as u32;
        while self.nbits >= 8 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.nbits -= 8;
        }
    }
    fn finish(mut self) -> Vec<u8> {
        if self.nbits > 0 { self.out.push(self.acc as u8); }
        self.out
    }
}

struct BitReader<'a> { bytes: &'a [u8], pos: usize, acc: u64, nbits: u32 }

impl<'a> BitReader<'a> {
    fn new(bytes: &'a [u8]) -> Self { Self { bytes, pos: 0, acc: 0, nbits: 0 } }
    fn peek(&mut self, n: u32) -> u32 {
        while self.nbits < n && self.pos < self.bytes.len() {
            self.acc |= (self.bytes[self.pos] as u64) << self.nbits;
            self.pos += 1;
            self.nbits += 8;
        }
        (self.acc as u32) & ((1u32 << n) - 1)
    }
    fn take(&mut self, n: u32) {
        let _ = self.peek(n);
        self.acc >>= n;
        self.nbits -= n;
    }
}

fn mant_at(mant: &[u8], i: usize) -> u16 {
    let bitpos = i * 7;
    let byte = bitpos / 8;
    let shift = (bitpos % 8) as u32;
    let lo = mant.get(byte).copied().unwrap_or(0) as u16;
    let hi = mant.get(byte + 1).copied().unwrap_or(0) as u16;
    ((lo | (hi << 8)) >> shift) & 0x7F
}

fn encode_block(bits: &[u16], table: &HuffTable, out: &mut Vec<u8>) {
    let n = bits.len();
    debug_assert!(n <= BLOCK);
    let mut sign = vec![0u8; n.div_ceil(8)];
    let mut mant = vec![0u8; (7 * n).div_ceil(8) + 2];
    let mut esc: Vec<u16> = Vec::new();
    let exps: Vec<u8> = bits.iter().map(|&b| ((b >> 7) & 0xFF) as u8).collect();
    for (i, &b) in bits.iter().enumerate() {
        if b >> 15 != 0 { sign[i / 8] |= 1 << (i % 8); }
        if exps[i] == 0xFF {
            esc.push(b);
        } else {
            let bitpos = i * 7;
            let byte = bitpos / 8;
            let shift = (bitpos % 8) as u32;
            let v = ((b & 0x7F) as u32) << shift;
            mant[byte] |= v as u8;
            mant[byte + 1] |= (v >> 8) as u8;
        }
    }
    let mut w = BitWriter::new();
    scan_exps(&exps, &mut |s| {
        let (code, len) = table.code(s);
        w.push(code, len);
    });
    let exp_bytes = w.finish();
    out.extend_from_slice(&(n as u16).to_le_bytes());
    out.extend_from_slice(&(exp_bytes.len() as u16).to_le_bytes());
    out.extend_from_slice(&(esc.len() as u16).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&sign);
    out.extend_from_slice(&exp_bytes);
    out.extend_from_slice(&mant);
    for &e in &esc { out.extend_from_slice(&e.to_le_bytes()); }
}

fn decode_block(seg: &[u8], table: &HuffTable, out: &mut [u16]) -> Option<()> {
    if seg.len() < 8 { return None; }
    let n = u16::from_le_bytes(seg[0..2].try_into().ok()?) as usize;
    let exp_len = u16::from_le_bytes(seg[2..4].try_into().ok()?) as usize;
    let n_esc = u16::from_le_bytes(seg[4..6].try_into().ok()?) as usize;
    if n == 0 || n > BLOCK || out.len() < n { return None; }
    let sign_len = n.div_ceil(8);
    let mant_len = (7 * n).div_ceil(8) + 2;
    let need = 8 + sign_len + exp_len + mant_len + 2 * n_esc;
    if seg.len() < need { return None; }
    let sign = &seg[8..8 + sign_len];
    let expb = &seg[8 + sign_len..8 + sign_len + exp_len];
    let mant = &seg[8 + sign_len + exp_len..8 + sign_len + exp_len + mant_len];
    let esc = &seg[8 + sign_len + exp_len + mant_len..need];
    let mut r = BitReader::new(expb);
    let (mut prev, mut run_left, mut esc_i) = (0u8, 0usize, 0usize);
    for i in 0..n {
        // RUN3, read at element i, covers i and i+1 (`prev` was already emitted for i-1: three total);
        // run_left counts the still-covered following elements.
        let e = if run_left > 0 {
            run_left -= 1;
            prev
        } else {
            let ent = table.lut[r.peek(MAX_LEN as u32) as usize];
            if ent == u32::MAX { return None; }
            let (sym, len) = ((ent >> 4) as u16, ent & 0xF);
            r.take(len);
            if sym == RUN3 {
                if i == 0 { return None; }
                run_left = 1;
                prev
            } else {
                prev = sym as u8;
                prev
            }
        };
        if e == 0xFF {
            if esc_i >= n_esc { return None; }
            out[i] = u16::from_le_bytes(esc[2 * esc_i..2 * esc_i + 2].try_into().ok()?);
            esc_i += 1;
        } else {
            let s = ((sign[i / 8] >> (i % 8)) & 1) as u16;
            out[i] = (s << 15) | ((e as u16) << 7) | mant_at(mant, i);
        }
    }
    Some(())
}

/// Encode one entry's BF16 bits into a segment (block offset table + independent 256-element blocks).
pub(crate) fn encode_entry(bits: &[u16], table: &HuffTable) -> Vec<u8> {
    let nblocks = bits.len().div_ceil(BLOCK);
    let mut seg = Vec::with_capacity(4 + 4 * nblocks + bits.len() * 2);
    seg.extend_from_slice(&0u32.to_le_bytes());
    seg.extend_from_slice(&vec![0u8; 4 * nblocks]);
    let mut offs = Vec::with_capacity(nblocks);
    for chunk in bits.chunks(BLOCK) {
        offs.push(seg.len() as u32);
        encode_block(chunk, table, &mut seg);
    }
    seg[0..4].copy_from_slice(&(nblocks as u32).to_le_bytes());
    for (i, &o) in offs.iter().enumerate() {
        seg[4 + 4 * i..8 + 4 * i].copy_from_slice(&o.to_le_bytes());
    }
    seg
}

fn block_at(seg: &[u8], bi: usize) -> Option<&[u8]> {
    if seg.len() < 4 { return None; }
    let nblocks = u32::from_le_bytes(seg[0..4].try_into().ok()?) as usize;
    if bi >= nblocks { return None; }
    let at = u32::from_le_bytes(seg[4 + 4 * bi..8 + 4 * bi].try_into().ok()?) as usize;
    let end = if bi + 1 < nblocks {
        u32::from_le_bytes(seg[4 + 4 * (bi + 1)..8 + 4 * (bi + 1)].try_into().ok()?) as usize
    } else {
        seg.len()
    };
    if at > end || end > seg.len() { return None; }
    Some(&seg[at..end])
}

/// Decode a whole entry segment into `out` (exactly the entry's element count). `None` on malformed input.
#[allow(dead_code)] // exercised by the round-trip tests; row-granular `decode_range` serves production.
pub(crate) fn decode_entry(seg: &[u8], table: &HuffTable, out: &mut [u16]) -> Option<()> {
    if seg.len() < 4 { return None; }
    let nblocks = u32::from_le_bytes(seg[0..4].try_into().ok()?) as usize;
    if seg.len() < 4 + 4 * nblocks { return None; }
    let mut filled = 0usize;
    for bi in 0..nblocks {
        let blk = block_at(seg, bi)?;
        let n = u16::from_le_bytes(blk[0..2].try_into().ok()?) as usize;
        if filled + n > out.len() { return None; }
        decode_block(blk, table, &mut out[filled..filled + n])?;
        filled += n;
    }
    if filled != out.len() { return None; }
    Some(())
}

/// Decode the `count` elements starting at `from_elem` (whole blocks decode, then the range is copied out).
pub(crate) fn decode_range(seg: &[u8], table: &HuffTable, from_elem: usize, out: &mut [u16]) -> Option<()> {
    if seg.len() < 4 { return None; }
    let first = from_elem / BLOCK;
    let last = (from_elem + out.len()).saturating_sub(1) / BLOCK;
    let mut scratch = [0u16; BLOCK];
    let mut done = 0usize;
    for bi in first..=last {
        let blk = block_at(seg, bi)?;
        let n = u16::from_le_bytes(blk[0..2].try_into().ok()?) as usize;
        let take = n.min(BLOCK);
        decode_block(blk, table, &mut scratch[..take])?;
        let base = bi * BLOCK;
        let lo = from_elem.max(base);
        let hi = (from_elem + out.len()).min(base + take);
        if lo < hi {
            out[lo - from_elem..hi - from_elem].copy_from_slice(&scratch[lo - base..hi - base]);
            done += hi - lo;
        }
    }
    if done == out.len() { Some(()) } else { None }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> u32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 33) as u32
    }

    fn fixture(bits: &[u16]) -> (Vec<u8>, HuffTable) {
        let mut freq = [0u64; NSYM];
        freq_of(bits, &mut freq);
        let table = HuffTable::build(&freq);
        (encode_entry(bits, &table), table)
    }

    fn roundtrip(bits: &[u16]) {
        let (seg, table) = fixture(bits);
        let mut out = vec![0u16; bits.len()];
        decode_entry(&seg, &table, &mut out).expect("decode");
        assert_eq!(out, bits, "round-trip must be bit-exact");
        // Range decode agrees with the full decode.
        for &(from, len) in &[(0usize, bits.len().min(300)), (257usize, bits.len().saturating_sub(257).min(511)), (bits.len().saturating_sub(1), 1usize)] {
            if from + len > bits.len() || len == 0 { continue; }
            let mut part = vec![0u16; len];
            decode_range(&seg, &table, from, &mut part).expect("range decode");
            assert_eq!(part, bits[from..from + len], "range [{from}..{})", from + len);
        }
    }

    #[test]
    fn ent_roundtrip_edges_and_random() {
        let mut seed = 0xC0FFEEu64;
        let mut v: Vec<u16> = (0..5000).map(|_| lcg(&mut seed) as u16).collect();
        v[..8].copy_from_slice(&[0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0xFFC1, 0x0001, 0xFFFF]);
        roundtrip(&v);
        roundtrip(&[]);
        roundtrip(&[0x3F80]);
        roundtrip(&vec![0x3C00u16; 777]); // long exponent runs -> RUN3
        let alt: Vec<u16> = (0..1024).map(|i| if i % 2 == 0 { 0x3C00 } else { 0xBC01 }).collect();
        roundtrip(&alt);
    }

    #[test]
    fn ent_ratio_on_weight_like_data() {
        let mut seed = 0xB17Cu64;
        let bits: Vec<u16> = (0..1 << 16).map(|_| {
            let e = 0x38 + (lcg(&mut seed) % 13) as u16; // exponents clustered like real weights
            let s = ((lcg(&mut seed) & 1) as u16) << 15;
            s | (e << 7) | ((lcg(&mut seed) & 0x7F) as u16)
        }).collect();
        let (seg, table) = fixture(&bits);
        assert!(table.kraft12() <= 4096, "valid prefix code");
        assert!(table.lengths().iter().all(|&l| l <= MAX_LEN));
        let bpw = seg.len() as f64 * 8.0 / bits.len() as f64;
        crate::say!("ent: {} bits/elem on weight-like data (raw 16)", bpw);
        assert!(bpw < 13.5, "expected a real saving, got {bpw} bits/elem");
        roundtrip(&bits);
    }
}

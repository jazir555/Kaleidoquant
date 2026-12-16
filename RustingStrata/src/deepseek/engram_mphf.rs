//! Experimental Engram-Nine collision-free hot-tier infrastructure.
//!
//! This module is **experimental and off by default**. The Engram-Nine study (arXiv:2601.16531) found that a
//! collision-free MPHF hot tier plus fingerprint membership test did not consistently improve validation loss and
//! cost roughly 11-12% throughput; collision noise in the original multi-head hash may act as a regularizer. The
//! default Engram retrieval path therefore remains the original collision-prone multi-head hash. Only code that
//! explicitly constructs an [`EngramTwoTier`] with an artifact opts into the hot tier.
//!
//! Artifacts are versioned byte blobs with a magic, table id, layer/order/range metadata, fingerprint parameters,
//! MPHF displacement data, hot key data and an FNV-1a checksum. Any parse/validation/expectation failure disables the
//! hot tier fail-safely and every lookup falls back to the cold multi-head rows supplied by the caller.

use super::engram::{LookupCounters, RouteMask};
use anyhow::{Context, ensure};
use std::collections::HashSet;

pub const MPHF_MAGIC: [u8; 8] = *b"ENGM9PHF";
pub const MPHF_VERSION: u32 = 1;
pub const MPHF_HEADER_LEN: usize = 104;
const NO_DISPLACEMENT: u32 = u32::MAX;

/// Experimental opt-in gate. The hot tier is never enabled implicitly by loading a model.
pub fn engram_mphf_opt_in_from_value(value: Option<&str>) -> bool {
    matches!(value, Some(v) if matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
}

pub fn engram_mphf_opt_in_from_env() -> bool {
    let value = std::env::var("STRATA_ENGRAM_MPHF").ok();
    engram_mphf_opt_in_from_value(value.as_deref())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct RowId(pub u64);

impl RowId {
    pub fn index(self) -> u64 { self.0 }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MphfHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub table_id: u64,
    pub layer_id: u32,
    pub ngram_order: u32,
    pub key_len: u32,
    pub key_count: u32,
    pub hot_row_start: u64,
    pub hot_row_count: u64,
    pub cold_row_start: u64,
    pub cold_row_count: u64,
    pub fingerprint_bits: u32,
    pub bucket_count: u32,
    pub mphf_seed: u64,
    pub fingerprint_seed: u64,
    pub checksum: u64,
}

impl MphfHeader {
    fn prefix_bytes(&self) -> [u8; MPHF_HEADER_LEN - 8] {
        let mut out = [0u8; MPHF_HEADER_LEN - 8];
        let mut p = 0usize;
        let mut put = |bytes: &[u8]| { out[p..p + bytes.len()].copy_from_slice(bytes); p += bytes.len(); };
        put(&self.magic);
        put(&self.version.to_le_bytes());
        put(&0u32.to_le_bytes()); // reserved
        put(&self.table_id.to_le_bytes());
        put(&self.layer_id.to_le_bytes());
        put(&self.ngram_order.to_le_bytes());
        put(&self.key_len.to_le_bytes());
        put(&self.key_count.to_le_bytes());
        put(&self.hot_row_start.to_le_bytes());
        put(&self.hot_row_count.to_le_bytes());
        put(&self.cold_row_start.to_le_bytes());
        put(&self.cold_row_count.to_le_bytes());
        put(&self.fingerprint_bits.to_le_bytes());
        put(&self.bucket_count.to_le_bytes());
        put(&self.mphf_seed.to_le_bytes());
        put(&self.fingerprint_seed.to_le_bytes());
        debug_assert_eq!(p, MPHF_HEADER_LEN - 8);
        out
    }

    fn to_bytes(&self) -> [u8; MPHF_HEADER_LEN] {
        let mut out = [0u8; MPHF_HEADER_LEN];
        let prefix = self.prefix_bytes();
        out[..MPHF_HEADER_LEN - 8].copy_from_slice(&prefix);
        out[MPHF_HEADER_LEN - 8..].copy_from_slice(&self.checksum.to_le_bytes());
        out
    }

    fn parse(bytes: &[u8]) -> anyhow::Result<Self> {
        ensure!(bytes.len() >= MPHF_HEADER_LEN, "Engram MPHF artifact too short for header");
        let mut p = 0usize;
        let mut take = |n: usize| -> &[u8] { let s = &bytes[p..p + n]; p += n; s };
        let mut magic = [0u8; 8];
        magic.copy_from_slice(take(8));
        let version = u32::from_le_bytes(take(4).try_into().unwrap());
        let reserved = u32::from_le_bytes(take(4).try_into().unwrap());
        ensure!(reserved == 0, "Engram MPHF header reserved field is {reserved}");
        let table_id = u64::from_le_bytes(take(8).try_into().unwrap());
        let layer_id = u32::from_le_bytes(take(4).try_into().unwrap());
        let ngram_order = u32::from_le_bytes(take(4).try_into().unwrap());
        let key_len = u32::from_le_bytes(take(4).try_into().unwrap());
        let key_count = u32::from_le_bytes(take(4).try_into().unwrap());
        let hot_row_start = u64::from_le_bytes(take(8).try_into().unwrap());
        let hot_row_count = u64::from_le_bytes(take(8).try_into().unwrap());
        let cold_row_start = u64::from_le_bytes(take(8).try_into().unwrap());
        let cold_row_count = u64::from_le_bytes(take(8).try_into().unwrap());
        let fingerprint_bits = u32::from_le_bytes(take(4).try_into().unwrap());
        let bucket_count = u32::from_le_bytes(take(4).try_into().unwrap());
        let mphf_seed = u64::from_le_bytes(take(8).try_into().unwrap());
        let fingerprint_seed = u64::from_le_bytes(take(8).try_into().unwrap());
        let checksum = u64::from_le_bytes(take(8).try_into().unwrap());
        debug_assert_eq!(p, MPHF_HEADER_LEN);
        Ok(Self {
            magic, version, table_id, layer_id, ngram_order, key_len, key_count,
            hot_row_start, hot_row_count, cold_row_start, cold_row_count,
            fingerprint_bits, bucket_count, mphf_seed, fingerprint_seed, checksum,
        })
    }
}

/// Optional expected table identity/ranges supplied by the caller when loading an artifact. Any mismatch disables
/// the hot tier fail-safely.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MphfExpectation {
    pub table_id: Option<u64>,
    pub layer_id: Option<u32>,
    pub ngram_order: Option<u32>,
    pub key_len: Option<u32>,
    pub hot_row_start: Option<u64>,
    pub hot_row_count: Option<u64>,
    pub cold_row_start: Option<u64>,
    pub cold_row_count: Option<u64>,
    pub table_rows: Option<u64>,
}

impl MphfExpectation {
    pub fn for_table(table_id: u64) -> Self { Self { table_id: Some(table_id), ..Default::default() } }
    pub fn with_layer(mut self, layer_id: u32) -> Self { self.layer_id = Some(layer_id); self }
    pub fn with_order(mut self, ngram_order: u32) -> Self { self.ngram_order = Some(ngram_order); self }
    pub fn with_key_len(mut self, key_len: u32) -> Self { self.key_len = Some(key_len); self }
    pub fn with_hot_rows(mut self, start: u64, count: u64) -> Self {
        self.hot_row_start = Some(start);
        self.hot_row_count = Some(count);
        self
    }
    pub fn with_cold_rows(mut self, start: u64, count: u64) -> Self {
        self.cold_row_start = Some(start);
        self.cold_row_count = Some(count);
        self
    }
    pub fn with_table_rows(mut self, rows: u64) -> Self { self.table_rows = Some(rows); self }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngramMphfBuildSpec {
    pub table_id: u64,
    pub layer_id: u32,
    pub ngram_order: u32,
    pub key_len: u32,
    pub hot_row_start: u64,
    pub cold_row_start: u64,
    pub cold_row_count: u64,
    pub fingerprint_bits: u32,
    pub mphf_seed: u64,
    pub fingerprint_seed: u64,
}

impl EngramMphfBuildSpec {
    pub fn new(table_id: u64, layer_id: u32, ngram_order: u32, key_len: u32, hot_row_start: u64) -> Self {
        Self {
            table_id, layer_id, ngram_order, key_len, hot_row_start,
            cold_row_start: 0, cold_row_count: 0, fingerprint_bits: 32,
            mphf_seed: 0x9e3779b97f4a7c15, fingerprint_seed: 0x243f6a8885a308d3,
        }
    }
    pub fn with_fingerprint_bits(mut self, bits: u32) -> Self { self.fingerprint_bits = bits; self }
    pub fn with_cold_rows(mut self, start: u64, count: u64) -> Self {
        self.cold_row_start = start;
        self.cold_row_count = count;
        self
    }
    pub fn with_seeds(mut self, mphf_seed: u64, fingerprint_seed: u64) -> Self {
        self.mphf_seed = mphf_seed;
        self.fingerprint_seed = fingerprint_seed;
        self
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngramMphfArtifact {
    header: MphfHeader,
    buckets: Vec<u32>,
    fingerprints: Vec<u64>,
    slot_keys: Vec<Vec<u64>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MphfLookupStatus {
    Hit(RowId),
    BucketMiss,
    FingerprintMismatch,
    KeyLengthMismatch,
}

impl MphfLookupStatus {
    pub fn hit(self) -> Option<RowId> { match self { Self::Hit(r) => Some(r), _ => None } }
    pub fn is_hit(self) -> bool { matches!(self, Self::Hit(_)) }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

fn hash_key(key: &[u64], seed: u64, tweak: u64) -> u64 {
    let mut h = splitmix64(seed ^ tweak.rotate_left(29) ^ (key.len() as u64).wrapping_mul(0x9e3779b97f4a7c15));
    for (i, &t) in key.iter().enumerate() {
        h = splitmix64(h ^ t.wrapping_add(0x9e3779b97f4a7c15).wrapping_mul(0xbf58476d1ce4e5b9 ^ i as u64));
    }
    h
}

fn bucket_hash(key: &[u64], seed: u64, bucket_count: usize) -> usize {
    (hash_key(key, seed, 0) % bucket_count as u64) as usize
}

fn slot_hash(key: &[u64], seed: u64, displacement: u32, key_count: usize) -> usize {
    let tweak = 1u64 ^ (displacement as u64).wrapping_mul(0x9e3779b97f4a7c15);
    (hash_key(key, seed ^ tweak, 1) % key_count as u64) as usize
}

fn fingerprint(key: &[u64], bits: u32, seed: u64) -> u64 {
    let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
    hash_key(key, seed, 0x5851f42d4c957f2d) & mask
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in bytes { h ^= b as u64; h = h.wrapping_mul(0x100000001b3); }
    h
}

impl EngramMphfArtifact {
    /// Build an MPHF hot tier from unique hot keys. The resulting mapping is minimal (`slot in 0..keys.len()`) and
    /// deterministic for the same spec and key order.
    pub fn build(spec: EngramMphfBuildSpec, keys: &[Vec<u64>]) -> anyhow::Result<Self> {
        ensure!(spec.key_len > 0, "Engram MPHF key_len must be positive");
        ensure!(!keys.is_empty(), "Engram MPHF artifact needs at least one hot key");
        ensure!(keys.len() <= u32::MAX as usize, "too many Engram MPHF hot keys");
        ensure!((1..=64).contains(&spec.fingerprint_bits), "Engram MPHF fingerprint_bits {} not in 1..=64", spec.fingerprint_bits);
        ensure!(spec.ngram_order >= 2, "Engram MPHF ngram_order {} must be at least 2", spec.ngram_order);
        let key_len = spec.key_len as usize;
        let mut unique = HashSet::with_capacity(keys.len());
        for (i, key) in keys.iter().enumerate() {
            ensure!(key.len() == key_len, "Engram MPHF key {i} has length {}, expected {key_len}", key.len());
            ensure!(unique.insert(key.clone()), "Engram MPHF key {i} is duplicated");
        }
        let n = keys.len();
        let mut chosen: Option<(u64, Vec<u32>, Vec<usize>)> = None;
        for attempt in 0..64u64 {
            let seed = spec.mphf_seed.wrapping_add(attempt.wrapping_mul(0x9e3779b97f4a7c15));
            let mut bucket_members: Vec<Vec<usize>> = vec![Vec::new(); n];
            for (ki, key) in keys.iter().enumerate() {
                bucket_members[bucket_hash(key, seed, n)].push(ki);
            }
            let mut order: Vec<usize> = (0..n).filter(|&b| !bucket_members[b].is_empty()).collect();
            order.sort_by_key(|&b| (std::cmp::Reverse(bucket_members[b].len()), b));
            let mut used = vec![false; n];
            let mut buckets = vec![NO_DISPLACEMENT; n];
            let mut slot_owner: Vec<Option<usize>> = vec![None; n];
            let mut ok_all = true;
            let max_d = (n as u64).saturating_mul(64).max(4096).min((u32::MAX - 1) as u64);
            for bucket in order {
                let members = &bucket_members[bucket];
                let mut placed = false;
                for d in 0..=max_d {
                    let mut slots = Vec::with_capacity(members.len());
                    let mut ok = true;
                    for &ki in members {
                        let slot = slot_hash(&keys[ki], seed, d as u32, n);
                        if used[slot] || slots.contains(&slot) {
                            ok = false;
                            break;
                        }
                        slots.push(slot);
                    }
                    if ok {
                        buckets[bucket] = d as u32;
                        for (&ki, &slot) in members.iter().zip(&slots) {
                            used[slot] = true;
                            slot_owner[slot] = Some(ki);
                        }
                        placed = true;
                        break;
                    }
                }
                if !placed {
                    ok_all = false;
                    break;
                }
            }
            if ok_all && slot_owner.iter().all(Option::is_some) {
                chosen = Some((seed, buckets, slot_owner.into_iter().map(Option::unwrap).collect()));
                break;
            }
        }
        let (seed, buckets, owner) = chosen.context("could not construct an Engram MPHF for the hot key set")?;
        let slot_keys: Vec<Vec<u64>> = owner.iter().map(|&ki| keys[ki].clone()).collect();
        let fingerprints: Vec<u64> = slot_keys.iter().map(|k| fingerprint(k, spec.fingerprint_bits, spec.fingerprint_seed)).collect();
        let header = MphfHeader {
            magic: MPHF_MAGIC,
            version: MPHF_VERSION,
            table_id: spec.table_id,
            layer_id: spec.layer_id,
            ngram_order: spec.ngram_order,
            key_len: spec.key_len,
            key_count: n as u32,
            hot_row_start: spec.hot_row_start,
            hot_row_count: n as u64,
            cold_row_start: spec.cold_row_start,
            cold_row_count: spec.cold_row_count,
            fingerprint_bits: spec.fingerprint_bits,
            bucket_count: n as u32,
            mphf_seed: seed,
            fingerprint_seed: spec.fingerprint_seed,
            checksum: 0,
        };
        let mut artifact = Self { header, buckets, fingerprints, slot_keys };
        artifact.header.checksum = artifact.compute_checksum();
        artifact.validate_internal()?;
        Ok(artifact)
    }

    pub fn header(&self) -> &MphfHeader { &self.header }
    pub fn hot_keys(&self) -> &[Vec<u64>] { &self.slot_keys }
    pub fn fingerprints(&self) -> &[u64] { &self.fingerprints }

    fn payload_len(&self) -> anyhow::Result<usize> {
        let buckets = (self.header.bucket_count as usize).checked_mul(4).context("Engram MPHF bucket payload overflow")?;
        let fps = (self.header.key_count as usize).checked_mul(8).context("Engram MPHF fingerprint payload overflow")?;
        let key_elems = (self.header.key_count as usize)
            .checked_mul(self.header.key_len as usize)
            .context("Engram MPHF key payload overflow")?;
        let keys = key_elems.checked_mul(8).context("Engram MPHF key byte payload overflow")?;
        buckets.checked_add(fps).and_then(|v| v.checked_add(keys)).context("Engram MPHF payload length overflow")
    }

    fn payload_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.payload_len().unwrap_or(0));
        for &b in &self.buckets { out.extend_from_slice(&b.to_le_bytes()); }
        for &fp in &self.fingerprints { out.extend_from_slice(&fp.to_le_bytes()); }
        for key in &self.slot_keys { for &t in key { out.extend_from_slice(&t.to_le_bytes()); } }
        out
    }

    fn compute_checksum(&self) -> u64 {
        let prefix = self.header.prefix_bytes();
        let payload = self.payload_bytes();
        let mut buf = Vec::with_capacity(prefix.len() + payload.len());
        buf.extend_from_slice(&prefix);
        buf.extend_from_slice(&payload);
        fnv1a64(&buf)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&self.header.to_bytes());
        out.extend_from_slice(&self.payload_bytes());
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> anyhow::Result<Self> {
        let header = MphfHeader::parse(bytes)?;
        ensure!(header.magic == MPHF_MAGIC, "bad Engram MPHF magic {:?}", header.magic);
        ensure!(header.version == MPHF_VERSION, "unsupported Engram MPHF version {} (expected {MPHF_VERSION})", header.version);
        let key_count = header.key_count as usize;
        let bucket_count = header.bucket_count as usize;
        let key_len = header.key_len as usize;
        ensure!(key_count > 0, "Engram MPHF artifact has no keys");
        ensure!(bucket_count == key_count, "Engram MPHF bucket_count {bucket_count} != key_count {key_count}");
        let payload_len = bucket_count.checked_mul(4)
            .and_then(|v| v.checked_add(key_count.checked_mul(8)?))
            .and_then(|v| v.checked_add(key_count.checked_mul(key_len)?.checked_mul(8)?))
            .context("Engram MPHF payload length overflow")?;
        let want_len = MPHF_HEADER_LEN.checked_add(payload_len).context("Engram MPHF total length overflow")?;
        ensure!(bytes.len() == want_len, "Engram MPHF artifact has {} bytes, expected {want_len}", bytes.len());
        let mut p = MPHF_HEADER_LEN;
        let mut take = |n: usize| -> &[u8] { let s = &bytes[p..p + n]; p += n; s };
        let mut buckets = Vec::with_capacity(bucket_count);
        for _ in 0..bucket_count { buckets.push(u32::from_le_bytes(take(4).try_into().unwrap())); }
        let mut fingerprints = Vec::with_capacity(key_count);
        for _ in 0..key_count { fingerprints.push(u64::from_le_bytes(take(8).try_into().unwrap())); }
        let mut slot_keys = Vec::with_capacity(key_count);
        for _ in 0..key_count {
            let mut key = Vec::with_capacity(key_len);
            for _ in 0..key_len { key.push(u64::from_le_bytes(take(8).try_into().unwrap())); }
            slot_keys.push(key);
        }
        debug_assert_eq!(p, bytes.len());
        let artifact = Self { header, buckets, fingerprints, slot_keys };
        artifact.validate_internal()?;
        Ok(artifact)
    }

    fn validate_internal(&self) -> anyhow::Result<()> {
        let h = &self.header;
        ensure!(h.magic == MPHF_MAGIC, "bad Engram MPHF magic {:?}", h.magic);
        ensure!(h.version == MPHF_VERSION, "unsupported Engram MPHF version {} (expected {MPHF_VERSION})", h.version);
        ensure!(h.key_len > 0, "Engram MPHF key_len must be positive");
        ensure!(h.key_count > 0 && h.key_count <= u32::MAX, "Engram MPHF key_count {} invalid", h.key_count);
        ensure!(h.bucket_count == h.key_count, "Engram MPHF bucket_count {} != key_count {}", h.bucket_count, h.key_count);
        ensure!(h.hot_row_count == h.key_count as u64, "Engram MPHF hot_row_count {} != key_count {}", h.hot_row_count, h.key_count);
        ensure!(h.hot_row_start.checked_add(h.hot_row_count).is_some(), "Engram MPHF hot row range overflow");
        ensure!(h.cold_row_start.checked_add(h.cold_row_count).is_some(), "Engram MPHF cold row range overflow");
        ensure!((1..=64).contains(&h.fingerprint_bits), "Engram MPHF fingerprint_bits {} not in 1..=64", h.fingerprint_bits);
        ensure!(self.buckets.len() == h.bucket_count as usize, "Engram MPHF bucket array length mismatch");
        ensure!(self.fingerprints.len() == h.key_count as usize, "Engram MPHF fingerprint array length mismatch");
        ensure!(self.slot_keys.len() == h.key_count as usize, "Engram MPHF hot key array length mismatch");
        let mut seen_keys: HashSet<&[u64]> = HashSet::with_capacity(self.slot_keys.len());
        let mut seen_slots: HashSet<usize> = HashSet::with_capacity(self.slot_keys.len());
        for (slot, key) in self.slot_keys.iter().enumerate() {
            ensure!(key.len() == h.key_len as usize, "Engram MPHF hot key {slot} has wrong length");
            ensure!(seen_keys.insert(key.as_slice()), "Engram MPHF hot key data contains a duplicate key");
            let mapped = self.lookup_slot(key).with_context(|| format!("Engram MPHF hot key {slot} does not resolve"))?;
            ensure!(mapped == slot, "Engram MPHF hot key {slot} maps to slot {mapped}");
            ensure!(seen_slots.insert(slot), "Engram MPHF slot duplicate");
            let fp = fingerprint(key, h.fingerprint_bits, h.fingerprint_seed);
            ensure!(self.fingerprints[slot] == fp, "Engram MPHF fingerprint mismatch at slot {slot}");
        }
        ensure!(h.checksum == self.compute_checksum(), "Engram MPHF checksum mismatch");
        Ok(())
    }

    fn lookup_slot(&self, key: &[u64]) -> Option<usize> {
        let h = &self.header;
        let n = h.key_count as usize;
        if key.len() != h.key_len as usize || n == 0 { return None; }
        let bucket = bucket_hash(key, h.mphf_seed, h.bucket_count as usize);
        let disp = *self.buckets.get(bucket)?;
        if disp == NO_DISPLACEMENT { return None; }
        let slot = slot_hash(key, h.mphf_seed, disp, n);
        if slot < n { Some(slot) } else { None }
    }

    /// Deterministic membership lookup: returns `Some(RowId)` only when the key is in the hot tier and its
    /// fingerprint matches the slot's stored fingerprint (and therefore the artifact's hot key data).
    pub fn lookup_status(&self, key: &[u64]) -> MphfLookupStatus {
        let h = &self.header;
        if key.len() != h.key_len as usize { return MphfLookupStatus::KeyLengthMismatch; }
        if h.key_count == 0 { return MphfLookupStatus::BucketMiss; }
        let bucket = bucket_hash(key, h.mphf_seed, h.bucket_count as usize);
        let Some(&disp) = self.buckets.get(bucket) else { return MphfLookupStatus::BucketMiss; };
        if disp == NO_DISPLACEMENT { return MphfLookupStatus::BucketMiss; }
        let slot = slot_hash(key, h.mphf_seed, disp, h.key_count as usize);
        let Some(&stored) = self.fingerprints.get(slot) else { return MphfLookupStatus::BucketMiss; };
        if stored != fingerprint(key, h.fingerprint_bits, h.fingerprint_seed) {
            return MphfLookupStatus::FingerprintMismatch;
        }
        // Exact hot key data is present and validated at load: a fingerprint collision with a non-hot key also
        // fails closed instead of returning a wrong hot row.
        match self.slot_keys.get(slot) {
            Some(k) if k.as_slice() == key => {
                match h.hot_row_start.checked_add(slot as u64) {
                    Some(row) if (slot as u64) < h.hot_row_count => MphfLookupStatus::Hit(RowId(row)),
                    _ => MphfLookupStatus::BucketMiss,
                }
            }
            _ => MphfLookupStatus::FingerprintMismatch,
        }
    }

    /// Deterministic lookup returning `None` on any miss, fingerprint mismatch, key length mismatch or corrupt
    /// in-memory state.
    pub fn lookup(&self, key: &[u64]) -> Option<RowId> { self.lookup_status(key).hit() }

    pub fn validate_expectation(&self, expected: &MphfExpectation) -> anyhow::Result<()> {
        let h = &self.header;
        if let Some(v) = expected.table_id { ensure!(h.table_id == v, "Engram MPHF table id {} does not match expected {v}", h.table_id); }
        if let Some(v) = expected.layer_id { ensure!(h.layer_id == v, "Engram MPHF layer {} does not match expected {v}", h.layer_id); }
        if let Some(v) = expected.ngram_order { ensure!(h.ngram_order == v, "Engram MPHF ngram order {} does not match expected {v}", h.ngram_order); }
        if let Some(v) = expected.key_len { ensure!(h.key_len == v, "Engram MPHF key_len {} does not match expected {v}", h.key_len); }
        if let Some(v) = expected.hot_row_start { ensure!(h.hot_row_start == v, "Engram MPHF hot row start {} does not match expected {v}", h.hot_row_start); }
        if let Some(v) = expected.hot_row_count { ensure!(h.hot_row_count == v, "Engram MPHF hot row count {} does not match expected {v}", h.hot_row_count); }
        if let Some(v) = expected.cold_row_start { ensure!(h.cold_row_start == v, "Engram MPHF cold row start {} does not match expected {v}", h.cold_row_start); }
        if let Some(v) = expected.cold_row_count { ensure!(h.cold_row_count == v, "Engram MPHF cold row count {} does not match expected {v}", h.cold_row_count); }
        if let Some(rows) = expected.table_rows {
            let hot_end = h.hot_row_start.checked_add(h.hot_row_count).context("Engram MPHF hot row range overflow")?;
            ensure!(hot_end <= rows, "Engram MPHF hot row range {}..{hot_end} exceeds table rows {rows}", h.hot_row_start);
            if h.cold_row_count > 0 {
                let cold_end = h.cold_row_start.checked_add(h.cold_row_count).context("Engram MPHF cold row range overflow")?;
                ensure!(cold_end <= rows, "Engram MPHF cold row range {}..{cold_end} exceeds table rows {rows}", h.cold_row_start);
            }
        }
        Ok(())
    }
}

/// Why a lookup used the cold multi-head path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MphfMissReason {
    NoArtifact,
    InvalidArtifact,
    KeyLengthMismatch,
    BucketMiss,
    FingerprintMismatch,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TwoTierRoute {
    Hot(RowId),
    Cold { rows: Vec<u64>, reason: MphfMissReason },
}

impl TwoTierRoute {
    pub fn route_mask(&self) -> RouteMask {
        match self {
            Self::Hot(_) => RouteMask::HOT,
            Self::Cold { .. } => RouteMask::COLD,
        }
    }
    pub fn hot_row(&self) -> Option<RowId> { match self { Self::Hot(r) => Some(*r), Self::Cold { .. } => None } }
    pub fn cold_rows(&self) -> Option<&[u64]> { match self { Self::Cold { rows, .. } => Some(rows.as_slice()), Self::Hot(_) => None } }
    pub fn miss_reason(&self) -> Option<MphfMissReason> { match self { Self::Cold { reason, .. } => Some(*reason), Self::Hot(_) => None } }
}

/// Fail-safe two-tier retriever: an optional, validated MPHF hot tier with the original cold multi-head rows as the
/// fallback. Construction without an explicitly supplied artifact leaves the default hash path untouched.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngramTwoTier {
    artifact: Option<EngramMphfArtifact>,
    invalid_reason: Option<String>,
}

impl Default for EngramTwoTier {
    fn default() -> Self { Self::disabled() }
}

impl EngramTwoTier {
    pub fn disabled() -> Self { Self { artifact: None, invalid_reason: None } }
    pub fn new(artifact: EngramMphfArtifact) -> Self { Self { artifact: Some(artifact), invalid_reason: None } }

    /// Validate supplied artifact bytes; any parse/checksum/version/expectation failure disables the hot tier and
    /// records the reason instead of failing retrieval.
    pub fn from_bytes(bytes: &[u8], expected: Option<&MphfExpectation>) -> Self {
        let result = EngramMphfArtifact::from_bytes(bytes).and_then(|a| {
            if let Some(exp) = expected { a.validate_expectation(exp)?; }
            Ok(a)
        });
        match result {
            Ok(a) => Self::new(a),
            Err(e) => Self { artifact: None, invalid_reason: Some(format!("{e:#}")) },
        }
    }

    pub fn with_expectation(artifact: EngramMphfArtifact, expected: &MphfExpectation) -> Self {
        match artifact.validate_internal().and_then(|_| artifact.validate_expectation(expected)) {
            Ok(()) => Self::new(artifact),
            Err(e) => Self { artifact: None, invalid_reason: Some(format!("{e:#}")) },
        }
    }

    pub fn is_enabled(&self) -> bool { self.artifact.is_some() }
    pub fn invalid_reason(&self) -> Option<&str> { self.invalid_reason.as_deref() }
    pub fn artifact(&self) -> Option<&EngramMphfArtifact> { self.artifact.as_ref() }

    /// Look up `key` in the hot tier. On a hit, `cold` is not called. On a miss, fingerprint mismatch, key-length
    /// mismatch, invalid artifact or disabled hot tier, the cold multi-head rows from `cold` are returned.
    pub fn lookup(&self, key: &[u64], cold: impl FnOnce() -> Vec<u64>, counters: &mut LookupCounters) -> TwoTierRoute {
        if let Some(artifact) = &self.artifact {
            counters.mphf_queries += 1;
            match artifact.lookup_status(key) {
                MphfLookupStatus::Hit(row) => {
                    counters.mphf_hits += 1;
                    return TwoTierRoute::Hot(row);
                }
                MphfLookupStatus::FingerprintMismatch => {
                    counters.fingerprint_rejects += 1;
                    counters.cold_fallbacks += 1;
                    let rows = cold();
                    counters.hash_lookups += rows.len() as u64;
                    return TwoTierRoute::Cold { rows, reason: MphfMissReason::FingerprintMismatch };
                }
                MphfLookupStatus::BucketMiss => {
                    counters.cold_fallbacks += 1;
                    let rows = cold();
                    counters.hash_lookups += rows.len() as u64;
                    return TwoTierRoute::Cold { rows, reason: MphfMissReason::BucketMiss };
                }
                MphfLookupStatus::KeyLengthMismatch => {
                    counters.cold_fallbacks += 1;
                    let rows = cold();
                    counters.hash_lookups += rows.len() as u64;
                    return TwoTierRoute::Cold { rows, reason: MphfMissReason::KeyLengthMismatch };
                }
            }
        }
        let reason = if self.invalid_reason.is_some() {
            counters.invalid_artifacts += 1;
            counters.cold_fallbacks += 1;
            MphfMissReason::InvalidArtifact
        } else {
            MphfMissReason::NoArtifact
        };
        let rows = cold();
        counters.hash_lookups += rows.len() as u64;
        TwoTierRoute::Cold { rows, reason }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deepseek::engram::{hashed_rows_from_values, EngramMaskPolicy, EngramTokenInput, mask_suffix};
    use std::cell::Cell;

    fn fixture_keys() -> Vec<Vec<u64>> {
        (0..12u64).map(|i| vec![i + 1, (i * 7 + 3) % 40, (i * 13 + 5) % 40]).collect()
    }

    fn fixture_artifact() -> (EngramMphfBuildSpec, Vec<Vec<u64>>, EngramMphfArtifact) {
        let keys = fixture_keys();
        let spec = EngramMphfBuildSpec::new(0x51a7_1001, 3, 3, 3, 1000)
            .with_fingerprint_bits(24)
            .with_cold_rows(2000, 512);
        let artifact = EngramMphfArtifact::build(spec.clone(), &keys).unwrap();
        (spec, keys, artifact)
    }

    #[test]
    fn artifact_roundtrip_and_deterministic_lookup() {
        let (spec, keys, artifact) = fixture_artifact();
        assert_eq!(artifact.header().magic, MPHF_MAGIC);
        assert_eq!(artifact.header().version, MPHF_VERSION);
        let mut stored_keys: Vec<Vec<u64>> = artifact.hot_keys().to_vec();
        let mut input_keys = keys.clone();
        stored_keys.sort();
        input_keys.sort();
        assert_eq!(stored_keys, input_keys);
        let mut rows = Vec::new();
        for key in &keys {
            let row = artifact.lookup(key).expect("built hot key must hit");
            assert!(row.0 >= spec.hot_row_start && row.0 < spec.hot_row_start + keys.len() as u64);
            assert_eq!(artifact.lookup(key), Some(row), "lookup is deterministic");
            rows.push(row);
        }
        rows.sort();
        rows.dedup();
        assert_eq!(rows.len(), keys.len(), "MPHF maps every hot key to a unique row");

        let bytes = artifact.to_bytes();
        let parsed = EngramMphfArtifact::from_bytes(&bytes).unwrap();
        assert_eq!(parsed, artifact);
        for key in &keys { assert_eq!(parsed.lookup(key), artifact.lookup(key)); }

        assert!(artifact.lookup(&[1, 2]).is_none());
        assert!(matches!(artifact.lookup_status(&[1, 2]), MphfLookupStatus::KeyLengthMismatch));
        let unknown = vec![9999, 8888, 7777];
        assert!(!artifact.lookup_status(&unknown).is_hit());
    }

    #[test]
    fn artifact_rejects_version_magic_checksum_and_shape_corruption() {
        let (_, _, artifact) = fixture_artifact();
        let bytes = artifact.to_bytes();

        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(EngramMphfArtifact::from_bytes(&bad_magic).is_err());

        let mut bad_version = bytes.clone();
        bad_version[8..12].copy_from_slice(&(MPHF_VERSION + 1).to_le_bytes());
        assert!(EngramMphfArtifact::from_bytes(&bad_version).is_err());

        let mut bad_checksum = bytes.clone();
        let last = bad_checksum.len() - 1;
        bad_checksum[last] ^= 0x80;
        assert!(EngramMphfArtifact::from_bytes(&bad_checksum).is_err());

        let mut bad_key_data = bytes.clone();
        let start = MPHF_HEADER_LEN;
        bad_key_data[start + 12] ^= 0x01;
        assert!(EngramMphfArtifact::from_bytes(&bad_key_data).is_err());

        assert!(EngramMphfArtifact::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(EngramMphfArtifact::from_bytes(&trailing).is_err());
        assert!(EngramMphfArtifact::from_bytes(b"short").is_err());
    }

    #[test]
    fn expectation_mismatch_and_invalid_bytes_disable_hot_tier_fail_safely() {
        let (spec, keys, artifact) = fixture_artifact();
        let expected = MphfExpectation::for_table(spec.table_id)
            .with_layer(3).with_order(3).with_key_len(3)
            .with_hot_rows(spec.hot_row_start, keys.len() as u64)
            .with_cold_rows(2000, 512)
            .with_table_rows(3000);
        artifact.validate_expectation(&expected).unwrap();
        let wrong = MphfExpectation::for_table(spec.table_id + 1);
        assert!(artifact.validate_expectation(&wrong).is_err());

        let bytes = artifact.to_bytes();
        let tier = EngramTwoTier::from_bytes(&bytes, Some(&expected));
        assert!(tier.is_enabled());
        let disabled = EngramTwoTier::from_bytes(&bytes, Some(&wrong));
        assert!(!disabled.is_enabled());
        assert!(disabled.invalid_reason().is_some());
        let mut counters = LookupCounters::default();
        let called = Cell::new(false);
        let route = disabled.lookup(&keys[0], || { called.set(true); vec![11, 12] }, &mut counters);
        assert!(called.get());
        assert_eq!(route.cold_rows(), Some(&[11, 12][..]));
        assert_eq!(route.miss_reason(), Some(MphfMissReason::InvalidArtifact));
        assert_eq!(counters.invalid_artifacts, 1);
        assert_eq!(counters.cold_fallbacks, 1);
        assert_eq!(counters.hash_lookups, 2);

        let mut corrupt = bytes.clone();
        corrupt[0] = 0;
        let invalid = EngramTwoTier::from_bytes(&corrupt, Some(&expected));
        assert!(!invalid.is_enabled());
        assert!(invalid.invalid_reason().is_some());
        let mut counters = LookupCounters::default();
        let route = invalid.lookup(&keys[0], || vec![7, 8, 9], &mut counters);
        assert_eq!(route.route_mask(), RouteMask::COLD);
        assert_eq!(route.cold_rows(), Some(&[7, 8, 9][..]));
        assert_eq!(route.miss_reason(), Some(MphfMissReason::InvalidArtifact));
    }

    #[test]
    fn two_tier_hit_miss_fingerprint_reject_and_cold_fallback() {
        let (_, keys, artifact) = fixture_artifact();
        let tier = EngramTwoTier::new(artifact.clone());
        let mut counters = LookupCounters::default();
        let called = Cell::new(false);
        let route = tier.lookup(&keys[0], || { called.set(true); vec![99] }, &mut counters);
        assert!(!called.get(), "hot hit must not call the cold hash fallback");
        assert!(route.hot_row().is_some());
        assert_eq!(route.route_mask(), RouteMask::HOT);
        assert_eq!(counters.mphf_queries, 1);
        assert_eq!(counters.mphf_hits, 1);
        assert_eq!(counters.hash_lookups, 0);

        // Find an unknown key that lands in a populated bucket and fails the fingerprint/test membership check.
        let mut rejected = None;
        'find: for a in 0u64..100_000 {
            for b in 0u64..8 {
                let key = vec![a, b, 4242];
                if keys.contains(&key) { continue; }
                if matches!(artifact.lookup_status(&key), MphfLookupStatus::FingerprintMismatch) {
                    rejected = Some(key);
                    break 'find;
                }
            }
        }
        let rejected = rejected.expect("an unknown key should hit a fingerprint mismatch on a populated bucket");
        let mut counters = LookupCounters::default();
        let route = tier.lookup(&rejected, || vec![41, 42], &mut counters);
        assert_eq!(route.route_mask(), RouteMask::COLD);
        assert_eq!(route.cold_rows(), Some(&[41, 42][..]));
        assert_eq!(route.miss_reason(), Some(MphfMissReason::FingerprintMismatch));
        assert_eq!(counters.mphf_queries, 1);
        assert_eq!(counters.mphf_hits, 0);
        assert_eq!(counters.fingerprint_rejects, 1);
        assert_eq!(counters.cold_fallbacks, 1);
        assert_eq!(counters.hash_lookups, 2);

        // Wrong key length is a fail-safe miss too.
        let mut counters = LookupCounters::default();
        let route = tier.lookup(&[1, 2], || vec![5], &mut counters);
        assert_eq!(route.miss_reason(), Some(MphfMissReason::KeyLengthMismatch));
        assert_eq!(counters.cold_fallbacks, 1);

        // The default disabled retriever is the original multi-head path and does not pretend to be a hot fallback.
        let off = EngramTwoTier::disabled();
        let mut counters = LookupCounters::default();
        let route = off.lookup(&keys[0], || vec![1, 2, 3, 4], &mut counters);
        assert_eq!(route.route_mask(), RouteMask::COLD);
        assert_eq!(route.miss_reason(), Some(MphfMissReason::NoArtifact));
        assert_eq!(counters.mphf_queries, 0);
        assert_eq!(counters.cold_fallbacks, 0);
        assert_eq!(counters.hash_lookups, 4);
    }

    #[test]
    fn collision_behavior_preserved_when_using_optional_hot_tier() {
        let mult = [3u64, 5, 7];
        let offsets = [0u64, 7, 18, 31];
        let primes = [7u64, 11, 13, 17];
        let cold_a = hashed_rows_from_values(&[1, 0, 0], &mult, &offsets, &primes, 2).unwrap();
        let cold_b = hashed_rows_from_values(&[8, 0, 0], &mult, &offsets, &primes, 2).unwrap();
        assert_eq!(cold_a[0], cold_b[0], "the default multi-head hash still collides");

        // Hot tier only knows key A; key B must fall back to the colliding cold hash, not be rewritten.
        let spec = EngramMphfBuildSpec::new(77, 0, 3, 3, 500);
        let artifact = EngramMphfArtifact::build(spec, &[vec![1, 0, 0]]).unwrap();
        let tier = EngramTwoTier::new(artifact);
        let mut counters = LookupCounters::default();
        let hit = tier.lookup(&[1, 0, 0], || cold_a.clone(), &mut counters);
        assert_eq!(hit.hot_row(), Some(RowId(500)));
        let fallback = tier.lookup(&[8, 0, 0], || cold_b.clone(), &mut counters);
        assert_eq!(fallback.cold_rows(), Some(cold_b.as_slice()));
        assert_eq!(fallback.cold_rows().unwrap()[0], cold_a[0]);
        assert!(matches!(fallback.miss_reason(), Some(MphfMissReason::BucketMiss | MphfMissReason::FingerprintMismatch)));
    }

    #[test]
    fn experimental_opt_in_is_off_by_default() {
        assert!(!engram_mphf_opt_in_from_value(None));
        assert!(!engram_mphf_opt_in_from_value(Some("0")));
        assert!(engram_mphf_opt_in_from_value(Some("1")));
    }

    #[test]
    fn mask_policy_examples_match_shared_core() {
        // Sanity: the MPHF module does not alter mask semantics used by either engine.
        let policy = EngramMaskPolicy::hy4(0);
        assert!(!mask_suffix(&policy, EngramTokenInput::unmapped(), &[], 3).emitted);
        let masked = mask_suffix(&EngramMaskPolicy::deepseek(0), EngramTokenInput::unmapped(), &[], 3);
        assert_eq!(masked.values, vec![0, 0, 0]);
    }
}
//! Backend seam: device memory as `Buf` (an address plus whatever keeps the memory alive) and the kernel ops the
//! model runs. Every op takes device addresses, so model code never sees backend types. `cuda` and `vulkan` implement it.

use crate::quant::GgmlType;
use crate::weights::Tensor;
use std::any::Any;

/// GPU-side exact-KLSB counters (`STRATA_KLSB_PROF=1`): sidecar upload bytes, mapped-host fallbacks, exact kernel
/// launches/elements and prefill routing. Off unless enabled, and only touched at launch/upload boundaries.
pub mod klsb_gpu_prof {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::sync::LazyLock;

    static ENABLED: LazyLock<bool> = LazyLock::new(|| std::env::var("STRATA_KLSB_PROF").as_deref() == Ok("1"));
    static SIDECAR_UPLOAD_BYTES: AtomicU64 = AtomicU64::new(0);
    static MAPPED_HOST_FALLBACK_BYTES: AtomicU64 = AtomicU64::new(0);
    static EXACT_LAUNCHES: AtomicU64 = AtomicU64::new(0);
    static EXACT_ELEMS: AtomicU64 = AtomicU64::new(0);
    static PREFILL_GPU_LAYERS: AtomicU64 = AtomicU64::new(0);
    static PREFILL_CPU_LAYERS: AtomicU64 = AtomicU64::new(0);
    static PREFILL_GPU_EXPERTS: AtomicU64 = AtomicU64::new(0);
    static PREFILL_CPU_EXPERTS: AtomicU64 = AtomicU64::new(0);
    static PREFILL_GPU_MISSED: AtomicU64 = AtomicU64::new(0);

    #[inline]
    pub fn enabled() -> bool { *ENABLED }
    #[inline] pub fn add_sidecar_upload(bytes: usize) { if *ENABLED { SIDECAR_UPLOAD_BYTES.fetch_add(bytes as u64, Relaxed); } }
    #[inline] pub fn add_mapped_fallback(bytes: usize) { if *ENABLED { MAPPED_HOST_FALLBACK_BYTES.fetch_add(bytes as u64, Relaxed); } }
    #[inline] pub fn add_exact_kernel(elems: u64) {
        if *ENABLED {
            EXACT_LAUNCHES.fetch_add(1, Relaxed);
            EXACT_ELEMS.fetch_add(elems, Relaxed);
        }
    }
    #[inline] pub fn add_prefill_gpu(experts: usize, missed: usize) {
        if *ENABLED {
            PREFILL_GPU_LAYERS.fetch_add(1, Relaxed);
            PREFILL_GPU_EXPERTS.fetch_add(experts as u64, Relaxed);
            PREFILL_GPU_MISSED.fetch_add(missed as u64, Relaxed);
        }
    }
    #[inline] pub fn add_prefill_cpu(experts: usize) {
        if *ENABLED {
            PREFILL_CPU_LAYERS.fetch_add(1, Relaxed);
            PREFILL_CPU_EXPERTS.fetch_add(experts as u64, Relaxed);
        }
    }
    pub fn dump() -> String {
        format!(
            "klsb_gpu_prof enabled={} sidecar_upload_bytes={} mapped_host_fallback_bytes={} \
             exact_launches={} exact_elems={} prefill_klsb_gpu_layers={} prefill_klsb_gpu_experts={} \
             prefill_klsb_gpu_missed={} prefill_klsb_cpu_layers={} prefill_klsb_cpu_experts={}",
            *ENABLED, SIDECAR_UPLOAD_BYTES.load(Relaxed), MAPPED_HOST_FALLBACK_BYTES.load(Relaxed),
            EXACT_LAUNCHES.load(Relaxed), EXACT_ELEMS.load(Relaxed),
            PREFILL_GPU_LAYERS.load(Relaxed), PREFILL_GPU_EXPERTS.load(Relaxed), PREFILL_GPU_MISSED.load(Relaxed),
            PREFILL_CPU_LAYERS.load(Relaxed), PREFILL_CPU_EXPERTS.load(Relaxed),
        )
    }
    pub fn print() { if *ENABLED { eprintln!("{}", dump()); } }
    pub fn reset() {
        for c in [&SIDECAR_UPLOAD_BYTES, &MAPPED_HOST_FALLBACK_BYTES, &EXACT_LAUNCHES, &EXACT_ELEMS,
                  &PREFILL_GPU_LAYERS, &PREFILL_CPU_LAYERS, &PREFILL_GPU_EXPERTS, &PREFILL_CPU_EXPERTS,
                  &PREFILL_GPU_MISSED] { c.store(0, Relaxed); }
    }
}

/// Blocks per head in decode attention (positions split across them). Scratch sizes depend on it.
pub const ATT_SPLITS: usize = 32;
/// Splits of the one-head-per-block decode attention used below ATT_GQA_MIN positions.
pub const ATT_SPLITS_1: usize = 16;
/// Positions from which decode attention shares K/V loads across a GQA group (break-even measured near 2K).
pub const ATT_GQA_MIN: i32 = 2048;
/// ATT_GQA_MIN, or STRATA_ATT_GQA_MIN when set (a test knob for drivers that get one of the two kernels wrong).
pub fn att_gqa_min() -> i32 {
    static M: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *M.get_or_init(|| std::env::var("STRATA_ATT_GQA_MIN").ok().and_then(|v| v.parse().ok()).filter(|&v: &i32| v >= 0).unwrap_or(ATT_GQA_MIN))
}
const _: () = assert!(ATT_SPLITS <= 256); // attn_merge keeps one weight per split in a 256-thread block
/// Positions per GEMM tile. Prefill cuts its tile lists at this size.
pub const GEMM_BM: usize = 128;

/// `len` bytes of device memory at device address `addr`, freed when the last clone drops.
#[derive(Clone)]
pub struct Buf {
    addr: u64,
    len: usize,
    _owner: std::sync::Arc<dyn Any + Send + Sync>,
}

impl Buf {
    pub fn new(addr: u64, len: usize, owner: impl Any + Send + Sync) -> Buf { Buf { addr, len, _owner: std::sync::Arc::new(owner) } }
    pub fn addr(&self) -> u64 { self.addr }
    pub fn len(&self) -> usize { self.len }
}

/// Page-locked host memory allocated for the bounded Qwen4Exp PLE hot-row/tile cache. The CPU accesses it through
/// the slice methods; the backend's side stream (or a kernel) reads it through `device_addr`. Implementations keep the
/// registration alive until drop and release it there.
pub trait PinnedHost: Send {
    fn len(&self) -> usize;
    fn as_slice(&self) -> &[u8];
    fn as_mut_slice(&mut self) -> &mut [u8];
    /// Device-visible address (UVA or mapped device pointer) for side-stream DMA or kernels.
    fn device_addr(&self) -> u64;
    #[inline] fn is_empty(&self) -> bool { self.len() == 0 }
}

/// Number of fixed event-ordering slots a [`PleOffload`] implements: two slots for decode/verify double buffering and
/// two more for prefill chunks.
pub const PLE_OFFLOAD_SLOTS: usize = 4;

/// Backend hook for the GPU side of the Qwen4Exp PLE offload path. CUDA implements pinned UVA tiles, a dedicated
/// side stream with per-slot events and graph-safe fixed-buffer copies; other backends return `None` from
/// `Backend::ple_offload` and keep the existing synchronous upload path.
///
/// Ordering contract for a slot `s < PLE_OFFLOAD_SLOTS`:
/// 1. `copy_host_to_slot` queues the copy on the side stream, after the main queue's last recorded read of `s`
///    (`mark_slot_read`) so it cannot overwrite memory still in use.
/// 2. `wait_slot` makes the main queue wait for that copy. Call it outside graph capture, before `dst` is read.
/// 3. `mark_slot_read` records an event on the main queue after the consumer of `dst` has been enqueued; the next
///    side copy into `s` waits for it.
pub trait PleOffload: Send + Sync {
    /// Allocate `bytes` of page-locked host memory readable by CPU and device. `None`: fall back to ordinary host RAM.
    fn alloc_pinned(&self, bytes: usize) -> anyhow::Result<Option<Box<dyn PinnedHost>>> {
        let _ = bytes;
        Ok(None)
    }
    /// Copy `src` into `dst` at `dst_off` (bytes) on the side stream for event slot `s`. Returns `true` when a side
    /// copy was queued and `wait_slot(s)` must be called before the main queue reads `dst`; `false` when the caller
    /// should use its existing synchronous upload path (no copy was queued).
    fn copy_host_to_slot(&self, src: &[u8], dst: &Buf, dst_off: usize, slot: usize) -> anyhow::Result<bool> {
        let _ = (src, dst, dst_off, slot);
        Ok(false)
    }
    /// Copy `bytes` from a pinned host tile at `src_off` into `dst` on the side stream for `slot`, same contract.
    fn copy_pinned_to_slot(&self, src: &dyn PinnedHost, src_off: usize, bytes: usize, dst: &Buf, dst_off: usize, slot: usize)
        -> anyhow::Result<bool> {
        let _ = (src, src_off, bytes, dst, dst_off, slot);
        Ok(false)
    }
    /// Gather `offsets.len()` exact rows (`row_bytes` each) directly from a pinned/UVA-mapped host slab at
    /// `src_dev_addr` into `dst` on the side stream for `slot`, same contract as `copy_pinned_to_slot`. No host
    /// copy or pageable staging is used; `offset` values are byte offsets into the pinned slab. Returns `false`
    /// when the backend cannot gather (caller falls back to its host upload path).
    fn gather_pinned_to_slot(&self, src_dev_addr: u64, offsets: &[u64], row_bytes: usize, dst: &Buf, dst_off: usize, slot: usize)
        -> anyhow::Result<bool> {
        let _ = (src_dev_addr, offsets, row_bytes, dst, dst_off, slot);
        Ok(false)
    }
    /// Make the main queue wait for the side-stream copy queued for `slot`. Must be called outside graph capture.
    fn wait_slot(&self, slot: usize) -> anyhow::Result<()> { let _ = slot; Ok(()) }
    /// Record on the main queue that the consumer of `slot` has been enqueued; later side copies into `slot` wait
    /// for this event before overwriting the destination.
    fn mark_slot_read(&self, slot: usize) -> anyhow::Result<()> { let _ = slot; Ok(()) }
    /// Record that device work may currently read pinned host tiles (host writes/evictions fence on this).
    fn note_gpu_read(&self) {}
    /// Before the host overwrites/evicts a pinned tile, wait for any device reads noted by `note_gpu_read`.
    fn fence_host_write(&self) {}
    /// Wait for all side-stream work and main-queue reads to finish (resize/drop/cleanup).
    fn sync(&self) -> anyhow::Result<()> { Ok(()) }
}

/// Exact KLSB kernel mode bits (shared with CUDA/HIP kernels and Vulkan push constants).
/// Bit 0: v4 compact records; bit 1: v4 explicit-bitmap mode; bit 2: v4 compact escape-pool payload;
/// bit 3: device index entries are 32-bit offsets (u64 when clear).
pub const KLSB_KERNEL_V4: u32 = 1;
pub const KLSB_KERNEL_BITMAP: u32 = 2;
pub const KLSB_KERNEL_COMPACT: u32 = 4;
pub const KLSB_KERNEL_IDX32: u32 = 8;
/// v6 records: per-q-width bit-packed lo offsets (implies V4 + COMPACT).
pub const KLSB_KERNEL_QWIDTH: u32 = 16;

pub fn klsb_kernel_flags(version: u32, idx_width: u8, v4_bitmap_mode: bool, v4_compact_pool: bool) -> u32 {
    if version == 6 {
        return (KLSB_KERNEL_V4 | KLSB_KERNEL_COMPACT | KLSB_KERNEL_QWIDTH
            | if idx_width == 4 { KLSB_KERNEL_IDX32 } else { 0 }) as u32;
    }
    if version != 4 { return 0; }
    (KLSB_KERNEL_V4
        | if v4_bitmap_mode { KLSB_KERNEL_BITMAP } else { 0 }
        | if v4_compact_pool { KLSB_KERNEL_COMPACT } else { 0 }
        | if idx_width == 4 { KLSB_KERNEL_IDX32 } else { 0 }) as u32
}

/// Device-resident KLSB sidecar for a dense `GpuTensor` slice: its record slice and a rebased index.
#[derive(Clone)]
pub struct KlsbSide {
    /// Record stream bytes covering blocks `block_base ..` of the sidecar entry.
    pub rec: Buf,
    /// Rebased record offsets (relative to `rec`) for blocks `block_base ..`, at `idx_width` bytes
    /// each. v4 streams carry one trailing sentinel entry holding the record slice length.
    pub idx: Buf,
    /// Flat element offset of this tensor slice inside the sidecar entry.
    pub elem_base: u64,
    /// First 256-element sidecar block held by `idx`.
    pub block_base: u64,
    /// On-disk sidecar version (2 or 4).
    pub version: u32,
    /// Device index entry width in bytes (4 or 8).
    pub idx_width: u8,
    /// v4 explicit-bitmap record mode.
    pub v4_bitmap_mode: bool,
    /// v4 compact escape-pool payload flag.
    pub v4_compact_pool: bool,
    /// Real element count of the sidecar entry (for v4 partial-block q==0 derivation); 0 = all
    /// submitted blocks are whole 256-element blocks.
    pub n_elems: u64,
    /// Block-aligned Q4_0 bytes starting at entry block `block_base` when the tensor slice's own
    /// Q4 buffer does not cover whole sidecar blocks (unaligned v4 dense subview).
    pub q4_blocks: Option<Buf>,
}

impl KlsbSide {
    /// v2 sidecar metadata helper (8-byte u64 index, full-block records).
    pub fn v2(rec: Buf, idx: Buf, elem_base: u64, block_base: u64) -> KlsbSide {
        KlsbSide {
            rec, idx, elem_base, block_base, version: 2, idx_width: 8,
            v4_bitmap_mode: false, v4_compact_pool: false, n_elems: 0, q4_blocks: None,
        }
    }
    /// Kernel mode flags for this sidecar upload.
    pub fn kernel_flags(&self) -> u32 {
        klsb_kernel_flags(self.version, self.idx_width, self.v4_bitmap_mode, self.v4_compact_pool)
    }
    /// Q4_0 byte address at entry block `block_base` (auxiliary aligned copy when present).
    pub fn q4_block_addr(&self, fallback: u64) -> u64 {
        self.q4_blocks.as_ref().map_or(fallback, Buf::addr)
    }
}

/// Geometry of the sidecar blocks a dense GPU tensor slice covers: `(block_base, block_count)`.
pub fn klsb_slice_geometry(ks: &crate::klsb::KlsbSlice<'_>, rows: usize, cols: usize) -> anyhow::Result<(u64, u64)> {
    use anyhow::Context as _;
    let elems = (rows as u64).checked_mul(cols as u64).context("KLSB tensor element count overflow")?;
    anyhow::ensure!(elems > 0, "klsb: tensor slice is empty");
    anyhow::ensure!(elems % 32 == 0, "klsb: tensor slice has {elems} elements, not a multiple of 32");
    let e = ks.entry;
    let elem_base = ks.elem_base;
    anyhow::ensure!(elem_base % 32 == 0, "klsb: sidecar slice base {elem_base} is not a multiple of 32");
    let last_elem = elem_base.checked_add(elems - 1).context("klsb: sidecar slice range overflow")?;
    anyhow::ensure!(
        last_elem < e.n_elems,
        "klsb: tensor slice elements {elem_base}..={last_elem} outside entry {} ({} elements)",
        e.name, e.n_elems
    );
    let block_base = elem_base / 256;
    let last_block = last_elem / 256;
    anyhow::ensure!(
        last_block < e.nblocks,
        "klsb: tensor slice blocks {block_base}..={last_block} outside entry {} ({} blocks)",
        e.name, e.nblocks
    );
    Ok((block_base, last_block - block_base + 1))
}

#[derive(Clone)]
pub struct GpuTensor {
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
    pub ptr: u64,
    pub scale: f32,
    /// Compressed KLSB sidecar for a Q4_0 tensor that matches a sidecar entry.
    pub klsb: Option<KlsbSide>,
    /// Dense BF16 storage reconstructed at upload. Still requires KLSB's exact dot.
    pub(crate) klsb_decoded: bool,
    _buf: Buf,
}

impl GpuTensor {
    /// `rows` x `cols` of `ty` stored in `buf` from its start.
    pub fn new(ty: GgmlType, rows: usize, cols: usize, buf: Buf) -> GpuTensor { GpuTensor { ty, rows, cols, ptr: buf.addr, scale: 1.0, klsb: None, klsb_decoded: false, _buf: buf } }
    pub fn with_scale(mut self, scale: f32) -> GpuTensor { self.scale = scale; self }
    pub fn bytes(&self) -> usize { self.ty.row_bytes(self.cols as u64) * self.rows }
    pub fn has_klsb(&self) -> bool { self.klsb_decoded || self.klsb.is_some() }
}

/// Values copied to and from device memory as raw bytes.
/// Safety: no padding bytes, and every bit pattern is a valid value.
pub unsafe trait Plain: Copy + Default + 'static {}
unsafe impl Plain for f32 {}
unsafe impl Plain for i32 {}
unsafe impl Plain for u32 {}
unsafe impl Plain for u16 {}
unsafe impl Plain for u8 {}
unsafe impl Plain for u64 {}

/// Device memory, recorded graphs and kernel ops. Host copies are synchronous; device work runs in queue order.
/// Pointer arguments are device addresses; strides are in floats unless named otherwise.
/// The backend `kind` ("cuda", "vulkan" or "hip") on GPU `device`; with no kind, CUDA if it loads, else Vulkan.
/// Refuses a `--device` list with several indices on the HIP backend: `hip::Gpu` opens one device per process
/// (`hipSetDevice` is per-thread, so every thread that calls into a `Gpu` reselects its card), so a split over two
/// cards would run both layers on the first one.
pub fn check_devices(kind: Option<&str>, devices: &[usize]) -> anyhow::Result<()> {
    if kind == Some("hip") && devices.len() > 1 {
        anyhow::bail!("the hip backend runs one device: --device {} needs cuda or vulkan", devices.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(","));
    }
    Ok(())
}

/// Opens every device of a `--device` list, after the check above. Callers open a list through this, not one device at a time.
pub fn open_all(kind: Option<&str>, devices: &[usize]) -> anyhow::Result<Vec<Box<dyn Backend>>> {
    check_devices(kind, devices)?;
    devices.iter().map(|&d| open(kind, d)).collect()
}

pub fn open(kind: Option<&str>, device: usize) -> anyhow::Result<Box<dyn Backend>> {
    match kind {
        Some("cuda") => Ok(Box::new(crate::cuda::Gpu::new(device)?)),
        Some("vulkan") => Ok(Box::new(crate::vulkan::Vk::new(device)?)),
        Some("hip") => Ok(Box::new(crate::hip::Gpu::new(device)?)),
        Some(k) => anyhow::bail!("unknown backend {k:?} (cuda, vulkan or hip)"),
        None => match crate::cuda::Gpu::new(device) {
            Ok(g) => Ok(Box::new(g)),
            Err(c) if format!("{c}") == "CUDA init" => {
                let v = crate::vulkan::Vk::new(device).map_err(|v| anyhow::anyhow!("no GPU backend loads: CUDA: {c:#}; Vulkan: {v:#}"))?;
                crate::say!("CUDA unavailable ({c:#}), using Vulkan");
                Ok(Box::new(v))
            }
            Err(c) => Err(c),
        },
    }
}

/// Which usable Vulkan device each GPU index opens, so that an index is the same card on both backends. `cuda` is the
/// identifier of every CUDA device in CUDA's order (`None`: the driver gives none), `vk` the one of every usable
/// Vulkan device in the order Vulkan alone would count them. Index i is the position in `vk` of CUDA device i's
/// identifier, `None` when no usable Vulkan device has it. A CUDA device without identifier takes the next Vulkan
/// device that no CUDA device names, and the rest of those follow the CUDA devices: with no CUDA device, or none
/// that Vulkan knows, the order is `vk`'s own.
pub fn device_order<T: PartialEq>(cuda: &[Option<T>], vk: &[T]) -> Vec<Option<usize>> {
    let mut rest = (0..vk.len()).filter(|&i| !cuda.iter().flatten().any(|c| *c == vk[i]));
    let mut order: Vec<_> = cuda.iter().map(|c| match c { Some(c) => vk.iter().position(|v| v == c), None => rest.next() }).collect();
    order.extend(rest.map(Some));
    order
}

/// `gemm` `act` flag: x is unchanged since the previous gemm call, which read the same x, so its int8 copy is reused.
pub const SAME_X: i32 = 4;
/// `gemm_dense` `act` flag: the call is a step of a batch of requests (`step_batch`), so the backend may take a kernel
/// that sums the products in another order than the prefill GEMM. Paths of a single request leave it clear: their bits
/// do not change.
pub const BATCHED: i32 = 8;
/// Cache a MoE layer's gate/up input separately from the staged down projections on CUDA.
pub const MOE_GATE_X: i32 = 16;

/// Runs of `pos` (M-RoPE positions, one a token) in which each section stays or moves by one a token: (first token,
/// tokens, whether section s moves). One row of an image grid is one run.
pub fn mrope_segments(pos: &[[i32; 4]]) -> Vec<(usize, usize, [bool; 4])> {
    let (mut segs, mut a, n) = (vec![], 0, pos.len());
    while a < n {
        let inc: [bool; 4] = std::array::from_fn(|s| a + 1 < n && pos[a + 1][s] - pos[a][s] == 1);
        let fits = |r: usize| (0..4).all(|s| pos[a + r][s] == pos[a][s] + if inc[s] { r as i32 } else { 0 });
        let len = (1..n - a).take_while(|&r| fits(r)).count() + 1;
        segs.push((a, len, inc));
        a += len;
    }
    segs
}

/// `rope_mrope` of many tokens (`per` heads each, `stride` floats apart) at `x`, run by `segs` (`mrope_segments`):
/// `pos` holds each segment's first positions as four [position, 0] pairs. A section that moves turns token by token,
/// one that stays turns the segment's tokens as one.
pub fn rope_mrope_segments(g: &dyn Backend, x: u64, stride: usize, per: usize, segs: &[(usize, usize, [bool; 4])], pos: u64,
                           n_rot: usize, base: f32, sections: [usize; 4]) -> anyhow::Result<()> {
    for (k, &(a, len, inc)) in segs.iter().enumerate() {
        let (half, mut lo, xa) = (n_rot / 2, 0, x + (4 * a * per * stride) as u64);
        for (s, n) in sections.into_iter().enumerate() {
            let hi = if s == 3 { half } else { (lo + n).min(half) };
            let p = pos + (32 * k + 8 * s) as u64;
            if hi > lo { g.rope_pairs(xa, stride, len * per, if inc[s] { per } else { len * per }, n_rot, p, base, lo, hi)?; }
            lo = hi;
        }
    }
    Ok(())
}

/// The weight type `Backend::upload` stores a tensor of type `ty` as: F16 as F32 (no F16 kernels; F32 holds every F16
/// value exactly). Expert tensors are copied raw by `GpuModel::load_part`, not through `upload`.
pub fn upload_type(ty: GgmlType) -> GgmlType { if ty == GgmlType::F16 { GgmlType::F32 } else { ty } }

pub trait PrefillRead {
    fn rows(&self) -> anyhow::Result<&[f32]>;
}

/// Page-locked host memory that every device may copy from and to directly (the prefill hand-off between the parts
/// of a `--device` split). Freed on drop.
pub trait SharedHost: Send {
    fn f32s(&mut self) -> &mut [f32];
}

pub trait DeviceTimer {
    fn stop(&mut self) -> anyhow::Result<()>;
    fn elapsed(&self) -> anyhow::Result<std::time::Duration>;
}

static MARGIN_FLOOR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Whether `--vram-margin` is a floor for every allocation (the default), or only the margin the expert slots leave,
/// as it was before the floor existed. The command line turns it off when the flag is not given, so a run that never
/// asked for a margin loads the slots and budgets it always did; a margin the user gave is held everywhere.
pub fn set_margin_floor(on: bool) { MARGIN_FLOOR.store(on, std::sync::atomic::Ordering::Relaxed) }

/// See `set_margin_floor`.
pub fn margin_floor() -> bool { MARGIN_FLOOR.load(std::sync::atomic::Ordering::Relaxed) }

/// The `--vram-margin` floor check the backends share. The placement aims to keep the whole margin free; a buffer
/// the engine makes later (scratch, K/V growth) may take up to half of it, with one warning, so a few MiB short of
/// the margin does not fail a request. Past half the margin the allocation is refused as out of memory.
pub fn check_margin(bytes: usize, free: usize, margin: usize) -> anyhow::Result<()> {
    if bytes + margin <= free { return Ok(()) }
    anyhow::ensure!(bytes + margin / 2 <= free, "out of memory: {} MiB requested with {} MiB of VRAM free would cut into \
        the {} MiB --vram-margin", bytes >> 20, free >> 20, margin >> 20);
    static WARNED: std::sync::Once = std::sync::Once::new();
    WARNED.call_once(|| crate::say!("VRAM: a {} MiB buffer uses part of the {} MiB --vram-margin ({} MiB free)", bytes >> 20, margin >> 20, free >> 20));
    Ok(())
}

/// Device addresses/geometry for the fused SoloSpec draft top-K + log-softmax kernel (`Backend::solospec_topk`).
/// `logits` is `[rows, vocab]` FP32; `eos` is `eos_count` i32 excluded token ids (0 when none); `part` is scratch
/// of `rows * parts * k` int2 pairs; outputs are `out_ids` `[rows, k]` i32 (selected token ids, or -1), `out_lp`
/// `[rows, k]` f32 (`logits[id] - logsumexp(all logits)`), `out_lse` `[rows]` f32.
#[derive(Clone, Copy, Debug)]
pub struct SolospecTopkParams {
    pub logits: u64, pub rows: usize, pub vocab: usize, pub k: usize,
    pub mask_token: i32, pub eos: u64, pub eos_count: usize,
    pub part: u64, pub parts: usize,
    pub out_ids: u64, pub out_lp: u64, pub out_lse: u64,
}

/// Device addresses and geometry for the SoloSpec LiteTree scorer kernels (`Backend::litetree_score`).
/// `ids` are compact token indices into the supplied projection tables (`i32`, `depth * k`), `lp` is `f32`
/// (`depth * k`), `hidden` is pre-output-norm last-layer hidden state (`depth * d_h`). `out` receives the
/// `[depth, k + 1, k]` log-softmax scores exactly as [`crate::solospec::LiteTreeScorer::scores`].
#[derive(Clone, Copy, Debug)]
pub struct LiteTreeScoreParams {
    pub depth: usize, pub k: usize, pub slots: usize, pub r: usize, pub d_h: usize,
    pub hid: usize, pub m_h: usize, pub feature_dim: usize, pub context_dim: usize,
    pub n_tokens: usize,
    pub ids: u64, pub lp: u64, pub hidden: u64, pub root_compact: i32,
    pub unary: u64, pub child: u64, pub parent: u64,
    pub w_wh: u64, pub w_m: u64, pub w_wm: u64, pub w_g: u64, pub w_gh: u64,
    pub mlp0_w: u64, pub mlp0_b: u64, pub mlp2_w: u64, pub mlp2_b: u64,
    pub q_next: u64, pub q_prev: u64, pub log_a: u64, pub t_lat: u64, pub eq: u64, pub bn: u64,
    pub out: u64,
    pub s_hnorm: u64, pub s_raw: u64, pub s_ph: u64, pub s_mixed: u64, pub s_gm: u64, pub s_ghv: u64,
    pub s_a: u64, pub s_none0: u64, pub s_qcf: u64,
}

pub trait Backend: Send {
    /// "cuda", "vulkan" or "hip".
    fn name(&self) -> &'static str;
    /// The GPU's name as the driver reports it.
    fn device(&self) -> String;
    /// Create a lightweight handle sharing the same underlying GPU device/context for an auxiliary draft model.
    fn share(&self) -> anyhow::Result<Box<dyn Backend>> {
        anyhow::bail!("backend {} does not support device sharing", self.name())
    }
    /// Zeroed buffer of `bytes` (at least 1).
    fn alloc(&self, bytes: usize) -> anyhow::Result<Buf>;
    /// Keep `bytes` of this device's VRAM free (`--vram-margin`): an `alloc` of 1 MiB or more that would leave less
    /// fails as out of memory, so the caller's fallback runs instead of the desktop losing its framebuffer. 0, the
    /// default, sets no floor. Backends that do not check it ignore it.
    fn set_vram_margin(&self, _bytes: usize) {}
    /// Zeroed buffer of `bytes` in host RAM the device reads over PCIe (CUDA: mapped pinned memory). Backends
    /// without it fall back to device memory.
    fn alloc_host(&self, bytes: usize) -> anyhow::Result<Buf> { self.alloc(bytes) }
    /// `alloc_host` for a cache only the GPU reads (a sparse layer's K/V): the CPU attention never touches it, so
    /// the memory need not be coherent with the CPU. HIP allocates it non-coherent here, which is measurably cheaper
    /// to read from the GPU; the default is `alloc_host`.
    fn alloc_host_gpu_reads(&self, bytes: usize) -> anyhow::Result<Buf> { self.alloc_host(bytes) }
    /// Decode attention of `nt` tokens over a host-RAM cache (`alloc_host`) computed on the CPU, written to `out`
    /// with the output gate `qg` applied. Ok(false): not supported here, use `attn_decode_q`.
    fn attn_host(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _out: u64, _step: u64, _nh: usize, _nkv: usize, _hd: usize, _scale: f32, _nt: usize) -> anyhow::Result<bool> { Ok(false) }
    fn htod(&self, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()>;
    fn dtoh(&self, src: &Buf, off: usize, dst: &mut [u8]) -> anyhow::Result<()>;
    /// Queue the read of `dst` instead of waiting for it, on the queue `beside` uses when there is one: the caller
    /// syncs before it reads `dst`. Backends without a second queue copy in place, as `dtoh` does.
    fn dtoh_async(&self, src: &Buf, off: usize, dst: &mut [u8]) -> anyhow::Result<()> { self.dtoh(src, off, dst) }
    /// Queue a read of immutable prefill activations beside routing, when supported.
    fn begin_prefill_read(&self, _src: &Buf, _offset: usize, _count: usize) -> anyhow::Result<Option<Box<dyn PrefillRead + '_>>> {
        Ok(None)
    }
    fn dtod(&self, src: &Buf, src_off: usize, dst: &Buf, dst_off: usize, bytes: usize) -> anyhow::Result<()>;
    /// Zero all of `dst`.
    fn memset(&self, dst: &Buf) -> anyhow::Result<()>;
    /// Free and total device memory in bytes.
    fn mem_info(&self) -> anyhow::Result<(usize, usize)>;
    /// Wait for all queued device work.
    fn sync(&self) -> anyhow::Result<()>;
    /// `sync`, and the memory of dropped buffers is free for other programs after it.
    fn sync_freed(&self) -> anyhow::Result<()> { self.sync() }
    /// Time work queued on the main stream. Record a stop after joining any dependent streams.
    fn device_timer(&self) -> anyhow::Result<Option<Box<dyn DeviceTimer>>> { Ok(None) }
    /// A second queue for host-to-device copies, so they run beside the kernels (a prompt chunk's expert staging).
    /// `htod_side` queues a copy there; `side_mark`/`main_mark` record the point each queue has reached, and
    /// `main_waits`/`side_waits` hold the other queue there. A backend with one queue copies in order with its
    /// kernels, so these defaults are already correct.
    fn htod_side(&self, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()> { self.htod(src, dst, off) }
    /// PLE GPU offload hook (side-stream copies + pinned host tiles). None (default): the caller keeps the existing
    /// synchronous `put_embed`/prefill upload semantics. HIP and Vulkan leave this unimplemented and fall back cleanly.
    fn ple_offload(&self) -> anyhow::Result<Option<std::sync::Arc<dyn PleOffload>>> { Ok(None) }
    /// Dedicated side-stream staging queue for expert-slot fills: a `PleOffload` instance reserved for cache
    /// uploads (async four-slot DMA), kept separate from the PLE offload's instance so their event slots can
    /// never alias. `None` (default): fills stay on the synchronous `htod` path.
    fn dma_staging(&self) -> anyhow::Result<Option<std::sync::Arc<dyn PleOffload>>> { Ok(None) }
    /// Page-lock `data` (host memory that outlives this backend, such as the mapped model file), so `htod` from it
    /// is a DMA without a copy through a staging buffer. False when the backend does not do that.
    fn pin_host(&self, _data: &[u8]) -> anyhow::Result<bool> { Ok(false) }
    /// The same for pages the host writes into too (a prefill buffer evicted to RAM). False unless the backend can
    /// register those for writes: `pin_host` may have registered them read-only, and a copy into them would fail.
    fn pin_host_rw(&self, _data: &[u8]) -> anyhow::Result<bool> { Ok(false) }
    /// Release what `pin_host` registered over `data`, so the pages are evictable again. Backends that register
    /// nothing need nothing; a partial overlap with a registration fails silently.
    fn unpin_host(&self, _data: &[u8]) {}
    /// Whether `pin_host` should be given only the experts that can stage (layers with experts outside the slots):
    /// true where registering may copy the pages into RAM (CUDA's fallback for a read-only mapping).
    fn pin_cold_only(&self) -> bool { false }
    fn side_mark(&self) -> anyhow::Result<usize> { Ok(0) }
    fn main_waits(&self, _side_mark: usize) -> anyhow::Result<()> { Ok(()) }
    fn main_mark(&self) -> anyhow::Result<usize> { Ok(0) }
    fn side_waits(&self, _main_mark: usize) -> anyhow::Result<()> { Ok(()) }
    /// Run the ops `f` queues as the graph recorded under `key`, recording it on first use. `f` runs only when
    /// recording, so its ops must read per-call values from device memory.
    fn graph(&self, key: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()>;
    /// Free the graph recorded under `key`, if there is one. For a caller whose keys change as it runs (a graph holds
    /// device memory, and CUDA stops recording at a fixed number of them).
    fn graph_drop(&self, _key: u64) -> anyhow::Result<()> { Ok(()) }
    /// Whether the stream is recording a graph right now: no synchronous call may be issued inside one.
    fn capturing(&self) -> bool { false }
    /// Free every recorded graph, after buffers they use were replaced (a slot's KV cache grew).
    fn graph_clear(&self) -> anyhow::Result<()> { Ok(()) }
    /// Queue the ops of `f`, none of which reads what another writes, with no ordering among them (Vulkan: no
    /// barriers between them); ops after the batch see all their results.
    fn batch(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { f() }
    /// Whether the ops of a `batch` run beside each other (CUDA: two streams, Vulkan: no barriers). Where they do not,
    /// the forward may merge a batched GEMV into an earlier launch instead.
    fn batch_overlaps(&self) -> bool { false }
    /// Queue the ops of `f` in order, its host copies beside its other ops (CUDA: on a side stream), so none of
    /// those ops may read what a copy writes. The copies see the ops before `f`. Ops after `f` see the copies of the
    /// `beside` before this one, not yet these: they run on beside the next `beside` too (`beside_join` waits).
    fn beside(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { f() }
    /// Ops after this see the copies of every `beside` so far.
    fn beside_join(&self) -> anyhow::Result<()> { Ok(()) }
    /// The host copies of `f` on a stream of their own (CUDA), after the ops queued before and beside every op queued
    /// after, until `copy_join`. Unlike `beside`, the kernels `batch` puts on its second stream do not wait for them.
    fn copy_beside(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { f() }
    /// Whether `copy_beside` puts its copies on a queue of their own, beside the ops queued after them.
    fn copy_beside_overlaps(&self) -> bool { false }
    /// Like `copy_beside`, for transfers whose buffers are already safe to write beside outstanding work.
    fn copy_independent(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { f() }
    /// Ops after this see the copies of the last `copy_beside` or `copy_independent`.
    fn copy_join(&self) -> anyhow::Result<()> { Ok(()) }
    /// Submit the ops queued so far without waiting. Long prefills call it per layer: amdgpu resets the GPU when one
    /// submission runs over its timeout (10 s).
    fn kick(&self) -> anyhow::Result<()> { Ok(()) }
    /// Whether `beside` really overlaps its copies with its other ops (else it queues them in order).
    fn beside_overlaps(&self) -> bool { false }
    /// Whether a block that splits the queues is running (`beside`, `batch`, a backend's own copy block): work outside
    /// it does not order against its copies, so a caller that needs every queue to meet must not run inside one.
    fn beside_active(&self) -> bool { false }
    /// Whether a MoE combine gave up waiting for the CPU worker since the last call (checked after a wait). Its layer
    /// added nothing and the rest of that submission was skipped: the caller waits for the worker and runs the
    /// forward again from that combine. Clears the flag. Backends whose combines never give up return false.
    fn stalled(&self) -> bool { false }
    /// Whether the prefill GEMM for `ty` runs on int8 tensor cores on this backend: the type policy of `Gpu::mmq`,
    /// gated on the device. Tests build their reference math from this, since the CUDA launcher takes the f16
    /// `gemm_*` path where the arch has no int8 tensor cores (sm_70) even for an int8 type.
    fn mmq(&self, ty: GgmlType) -> bool { crate::cuda::Gpu::mmq(ty) }
    /// Whether this backend runs the Volta (sm_70) CUDA fallbacks, whose kernels sum the same f16 products in
    /// another order than `mma.sync`. A cross-backend comparison against or from such a backend is by tolerance.
    fn volta(&self) -> bool { false }
    /// Zeroed host memory of `words` u32 that kernels read and write at the `Buf` address. The host pointer is
    /// valid while the `Buf` lives.
    fn host_mailbox(&self, words: usize) -> anyhow::Result<(Buf, *mut u32)>;
    /// Host memory of `bytes` that `dtod`, `get` and `put` reach, for state the device copies in and out rarely (the
    /// saved state of each `--parallel` slot), so that it takes RAM instead of VRAM. `None` where the backend has
    /// none; the caller then allocates VRAM.
    fn host_buf(&self, _bytes: usize) -> anyhow::Result<Option<Buf>> { Ok(None) }

    /// Refuse, before any weight is uploaded, if a pipeline these weight types (`GpuModel`'s upload types) need would
    /// exceed the device's shared-memory limit; `verbose` also lists each checked (kernel, specialization) pair.
    /// Vulkan computes it from the committed SPIR-V and the specialization constants; backends without a Workgroup
    /// shared-memory limit have nothing to check.
    fn preflight(&self, _types: &[GgmlType], _verbose: bool) -> anyhow::Result<()> { Ok(()) }

    fn upload(&self, t: &Tensor) -> anyhow::Result<GpuTensor> {
        let gt = match upload_type(t.ty) {
            GgmlType::F32 if t.ty == GgmlType::F16 => {
                let mut f = vec![0f32; t.rows * t.cols];
                crate::quant::dequant_row(GgmlType::F16, t.data, &mut f);
                let b = self.alloc(4 * f.len())?;
                self.htod(&f.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(), &b, 0)?;
                GpuTensor::new(GgmlType::F32, t.rows, t.cols, b)
            }
            ty => {
                let b = self.alloc(t.data.len())?;
                self.htod(t.data, &b, 0)?;
                GpuTensor::new(ty, t.rows, t.cols, b)
            }
        };
        Ok(gt.with_scale(t.scale))
    }

    fn upload_raw(&self, t: &Tensor) -> anyhow::Result<GpuTensor> {
        let b = self.alloc(t.data.len())?;
        self.htod(t.data, &b, 0)?;
        Ok(GpuTensor::new(t.ty, t.rows, t.cols, b).with_scale(t.scale))
    }

    /// Whether this backend executes sidecar-backed Q4_0 tensors exactly (CUDA). Other backends keep the existing
    /// Q4_0 kernels and warn when a sidecar is attached.
    fn supports_klsb(&self) -> bool { false }

    /// Attach the KLSB sidecar for `gt`'s tensor slice (uploading records and a rebased u64 index on CUDA).
    fn attach_klsb(&self, _gt: &mut GpuTensor, _ks: &crate::klsb::KlsbSlice<'_>) -> anyhow::Result<()> { Ok(()) }

    /// u16 words of a KV cache buffer for `n` values at head width `hd` in the K format (and, separately, the V
    /// format). `kv_row_words` is the size of one K buffer plus one V buffer.
    fn kv_words(&self, n: usize, hd: usize) -> usize;
    fn kv_words_v(&self, n: usize, hd: usize) -> usize { self.kv_words(n, hd) }
    fn kv_row_words(&self, n: usize, hd: usize) -> usize { self.kv_words(n, hd) + self.kv_words_v(n, hd) }
    /// GEMM over a tile list: for each tile, positions m0 .. m0 + cnt get y[m, 0..rows] = W_tile x[xrow[m]] (x row m
    /// when `xrow` is 0). `tiles` is a device array of [w, m0 | cnt << 32]. `act`: 0 stores, 1 computes
    /// y = silu(y) * result (SwiGLU with the gate already in y), 2 adds to y; `| SAME_X` as below. `n_x`: rows of x
    /// the tiles read.
    fn gemm(&self, ty: GgmlType, rows: usize, cols: usize, tiles: u64, n_tiles: usize, x: u64, x_stride: usize, n_x: usize, xrow: u64, y: u64, y_stride: usize, act: i32) -> anyhow::Result<()>;
    /// Whether `gemm` and `gemm_dense` run on int8 tensor cores for `ty` (the alternative is f16 products), so tests
    /// and callers build their reference the way this backend will.
    fn int8_gemm(&self, ty: GgmlType) -> bool;
    /// y[m] (op) W x[m] for positions m < n, x and y rows `x_stride` / `y_stride` floats apart.
    fn gemm_dense(&self, w: &GpuTensor, n: usize, x: u64, x_stride: usize, y: u64, y_stride: usize, act: i32) -> anyhow::Result<()>;
    fn prequant_gemm_x(&self, _w: &GpuTensor, _n: usize, _x: u64, _x_stride: usize) -> anyhow::Result<()> { Ok(()) }
    /// y = W x (all rows of `w`).
    fn gemv(&self, w: &GpuTensor, x: u64, y: u64) -> anyhow::Result<()>;
    /// y[t] = W x[t] for t < nt (1 to 4; x[t] at x + 4 * t * x_stride bytes, y[t] at y + 4 * t * y_stride); each
    /// weight block is read once for all nt.
    fn gemvn(&self, w: &GpuTensor, x: u64, x_stride: usize, y: u64, y_stride: usize, nt: usize) -> anyhow::Result<()>;
    /// `gemvn` that reads x pre-quantized by `quant_xq` at `xq` (0 = quantize x itself; float weights read x).
    fn gemvq(&self, w: &GpuTensor, x: u64, x_stride: usize, xq: u64, y: u64, y_stride: usize, nt: usize) -> anyhow::Result<()>;
    /// `gemvq` of `a` into `ya` and of `b` into `yb` on the same x (columns alike; output rows `a.rows` / `b.rows` apart).
    /// `gemvq2` of `nt` tokens (x rows `a.cols` apart, pre-quantized at `xq` when not 0) and then
    /// `hc_silu(ya, sc, nt * a.rows)`, in one launch where the backend can (false: nothing was run, the caller runs
    /// the two).
    fn gemvq2_silu(&self, _a: &GpuTensor, _b: &GpuTensor, _x: u64, _xq: u64, _ya: u64, _yb: u64, _sc: f32, _nt: usize) -> anyhow::Result<bool> { Ok(false) }
    fn gemvq2(&self, a: &GpuTensor, b: &GpuTensor, x: u64, x_stride: usize, xq: u64, ya: u64, yb: u64, nt: usize) -> anyhow::Result<()> {
        self.gemvq(a, x, x_stride, xq, ya, a.rows, nt)?;
        self.gemvq(b, x, x_stride, xq, yb, b.rows, nt)
    }
    /// Grouped exact GEMV for exact-mode (`exact_chunk`) prefill: `y[t * y_stride + row] = (W x[t])[row]`
    /// for `t < nt`, in one grouped launch (plus, on the plain CUDA path, a per-row `gemv` for a remainder
    /// of `< 4` rows), where every row's dot keeps the identical accumulation order/tree as a repeated
    /// `gemv` call on that row alone — tokens are batched across rows of x only; no row's reduction changes.
    /// `Ok(true)`: all `nt` rows were computed; `Ok(false)`: unsupported here, nothing was run and the caller
    /// loops `gemv` per row. Default: unsupported (HIP and the test doubles keep the per-row path).
    fn gemv_grouped(&self, _w: &GpuTensor, _x: u64, _x_stride: usize, _y: u64, _y_stride: usize, _nt: usize) -> anyhow::Result<bool> { Ok(false) }
    /// Grouped exact decode attention for `nt` tokens: the `attn_decode_q` arguments, plus `kvt` (0 = one shared
    /// K/V cache `kc`/`vc` for all tokens; else a table of 2 u64 per token, `[kc, vc]` of that token's slot, as
    /// `attn_rows`). `part` holds `nt` rows of `nh * ATT_SPLITS * (hd + 2)` floats and `step` `nt` rows of two
    /// i32 `[pos, seq]`, exactly as repeated `attn_decode_q(..., nt = 1)` calls on rows `0..nt` would read them.
    /// Every token keeps its single-token kernel, split count and merge reduction (the kernels index the token
    /// and select the regime per token from its step row), so grouping changes only which launch a token's
    /// blocks ride on, never a token's result. `Ok(true)`: all `nt` tokens were computed; `Ok(false)`: nothing
    /// was run and the caller loops `attn_decode_q` per token. The default delegates to `attn_decode_q` for a
    /// shared cache (the batched kernels already serve several tokens per launch) and declines the per-slot
    /// table, whose exact form needs the mixed-regime launcher (CUDA `attn_grouped` below).
    #[allow(clippy::too_many_arguments)]
    fn attn_grouped(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, gq_min: i32, nt: usize, xq: u64, sel: u64, sst: usize, sink: u64, win: usize, kvt: u64) -> anyhow::Result<bool> {
        if kvt != 0 { return Ok(false); }
        self.attn_decode_q(q, kc, vc, qg, out, part, step, nh, nkv, hd, scale, gq_min, nt, xq, sel, sst, sink, win)?;
        Ok(true)
    }
    /// Whether this backend supports indexed-row GEMV (`gemv_rows`).
    fn supports_gemv_rows(&self) -> bool { false }
    /// `y[i] = W[ids[i]] x` for `i < n_rows` (indexed subset of rows of `w`).
    fn gemv_rows(&self, _w: &GpuTensor, _x: u64, _ids: u64, _n_rows: usize, _y: u64) -> anyhow::Result<()> {
        anyhow::bail!("gemv_rows unsupported on this backend")
    }
    /// `y[t * n_rows + i] = W[ids[i]] x[t]` for `t < nt`, `i < n_rows`.
    fn gemv_rows_n(&self, w: &GpuTensor, x: u64, x_stride: usize, _xq: u64, ids: u64, n_rows: usize, y: u64, nt: usize) -> anyhow::Result<()> {
        for t in 0..nt {
            self.gemv_rows(w, x + (t * x_stride * 4) as u64, ids, n_rows, y + (t * n_rows * 4) as u64)?;
        }
        Ok(())
    }
    /// For j < k with ids[j] >= 0: y[j] = W_j x[j / xg], where W_j is the `rows` x `cols` matrix at w + ids[j] * stride
    /// bytes. `pair` = (w2, y2) also computes the same product for the matrices at byte offset w2 into the output at
    /// byte offset y2. `xq` (not 0): x pre-quantized by `quant_xq` (k / xg rows), read in place of x.
    fn moe_gemv(&self, ty: GgmlType, rows: usize, cols: usize, w: u64, stride: usize, ids: u64, k: usize, x: u64, x_stride: usize, xg: usize, y: u64, pair: Option<(i64, i64)>, xq: u64) -> anyhow::Result<()>;
    /// Exact KLSB MoE decode GEMV: like `moe_gemv` for one matrix whose per-slot KLSB sidecar pools start at
    /// `rec0`/`idx0` and advance by `stride` bytes with `w` (the three matrices share one slot layout).
    #[allow(clippy::too_many_arguments)]
    fn moe_gemv_klsb(&self, ty: GgmlType, rows: usize, cols: usize, w: u64, stride: usize,
                     rec0: u64, idx0: u64, ids: u64, k: usize, x: u64, x_stride: usize, xg: usize,
                     y: u64, scale: f32) -> anyhow::Result<()> {
        self.moe_gemv_klsb_mode(ty, rows, cols, w, stride, rec0, idx0, ids, k, x, x_stride, xg, y, scale, 0)
    }
    /// As `moe_gemv_klsb` with KLSB kernel mode flags (`KLSB_KERNEL_*`).
    #[allow(clippy::too_many_arguments)]
    fn moe_gemv_klsb_mode(&self, ty: GgmlType, rows: usize, cols: usize, _w: u64, _stride: usize,
                          _rec0: u64, _idx0: u64, _ids: u64, _k: usize, _x: u64, _x_stride: usize, _xg: usize,
                          _y: u64, _scale: f32, mode: u32) -> anyhow::Result<()> {
        let _ = (ty, rows, cols);
        if mode != 0 { anyhow::bail!("{}: KLSB v4 exact MoE GEMV not implemented", self.name()) }
        anyhow::bail!("{}: KLSB exact MoE GEMV not implemented", self.name())
    }
    /// Exact KLSB MoE decode GEMV over host-registered tensors (`--host-share`, v2).
    #[allow(clippy::too_many_arguments)]
    fn moe_gemv_klsb_host(&self, rows: usize, cols: usize, w: u64, w_stride: usize, rec: u64, idx: u64,
                          elems: u64, ids: u64, k: usize, x: u64, x_stride: usize, xg: usize,
                          y: u64, scale: f32) -> anyhow::Result<()> {
        self.moe_gemv_klsb_host_mode(rows, cols, w, w_stride, rec, idx, elems, ids, k, x, x_stride, xg, y, scale, 0)
    }
    /// As `moe_gemv_klsb_host` with KLSB kernel mode flags (`KLSB_KERNEL_*`).
    #[allow(clippy::too_many_arguments)]
    fn moe_gemv_klsb_host_mode(&self, _rows: usize, _cols: usize, _w: u64, _w_stride: usize, _rec: u64, _idx: u64,
                               _elems: u64, _ids: u64, _k: usize, _x: u64, _x_stride: usize, _xg: usize,
                               _y: u64, _scale: f32, mode: u32) -> anyhow::Result<()> {
        if mode != 0 { anyhow::bail!("{}: KLSB v4 exact host-share GEMV not implemented", self.name()) }
        anyhow::bail!("{}: KLSB exact host-share GEMV not implemented", self.name())
    }
    /// `moe_gemv` in about `blocks` thread blocks (more rows a warp): for weights read over PCIe (the host share),
    /// whose blocks wait on the link and would otherwise hold SMs the VRAM GEMVs beside them need.
    fn moe_gemv_blocks(&self, ty: GgmlType, rows: usize, cols: usize, w: u64, stride: usize, ids: u64, k: usize, x: u64, x_stride: usize, xg: usize, y: u64, pair: Option<(i64, i64)>, xq: u64, blocks: usize) -> anyhow::Result<()> {
        let _ = blocks;
        self.moe_gemv(ty, rows, cols, w, stride, ids, k, x, x_stride, xg, y, pair, xq)
    }
    /// out = the first `rows` rows of `w` as floats (a test helper).
    fn dequant(&self, w: &GpuTensor, rows: usize, out: u64) -> anyhow::Result<()>;
    /// Quantize `nt` rows of n floats (row t at x + 4 * t * x_stride bytes) for `gemvq` / `moe_gemv` into `out`:
    /// the nt rows of n int8 values, then their f32 scales (one per 32 values), nt * (n + n / 8) bytes in all.
    fn quant_xq(&self, x: u64, x_stride: usize, n: usize, nt: usize, out: u64) -> anyhow::Result<()>;
    /// `rows` rows: out[r] = rmsnorm(x[r]) * w.
    fn rms_norm(&self, x: u64, x_stride: usize, w: u64, out: u64, out_stride: usize, n: usize, rows: usize, eps: f32) -> anyhow::Result<()>;
    /// `rms_norm` that also writes its output quantized as `quant_xq` does to `xq` (when not 0), and first adds `res`
    /// (rows `x_stride` apart, when not 0) into x in place.
    fn rms_norm_q(&self, x: u64, x_stride: usize, w: u64, out: u64, out_stride: usize, n: usize, rows: usize, eps: f32, xq: u64, res: u64) -> anyhow::Result<()>;
    /// `rms_norm_streams` that also leaves `out` (rows of hc * n) quantized for the int8 GEMM, so the next GEMM with
    /// `SAME_X` on it need not. False (and nothing done, not even the norm) when the backend or the shape does not.
    fn rms_norm_streams_q8(&self, _x: u64, _w: u64, _out: u64, _n: usize, _hc: usize, _nt: usize, _eps: f32) -> anyhow::Result<bool> { Ok(false) }
    /// Per-stream RMSNorm of nt stacks of hc rows of n (contiguous) with the hc x n gamma `w`. `xq` not 0: the output
    /// also goes there as `quant_xq` writes nt rows of hc * n.
    fn rms_norm_streams(&self, x: u64, w: u64, out: u64, n: usize, hc: usize, nt: usize, eps: f32, xq: u64) -> anyhow::Result<()> {
        for s in 0..hc {
            let o = 4 * (s * n) as u64;
            self.rms_norm(x + o, hc * n, w + o, out + o, hc * n, n, nt, eps)?;
        }
        if xq != 0 { self.quant_xq(out, hc * n, hc * n, nt, xq)?; }
        Ok(())
    }
    /// out[r] = argmax of row r of x (`rows` rows of n floats), first index on ties.
    fn argmax_rows(&self, x: u64, n: usize, rows: usize, out: u64) -> anyhow::Result<()>;
    /// Top-`k` `(index, value)` pairs per row (descending; first index on ties) from `rows` contiguous rows of `n`
    /// f32s at `x`. Returns `Ok(None)` when unsupported or outside device kernel bounds so callers fall back to CPU.
    fn topk_rows(&self, _x: u64, _n: usize, _rows: usize, _k: usize) -> anyhow::Result<Option<Vec<(u32, f32)>>> {
        Ok(None)
    }
    /// Row r: vector r % per (n floats) of token r / per, tokens `stride` floats apart.
    fn l2_norm(&self, x: u64, n: usize, per: usize, stride: usize, rows: usize, eps: f32) -> anyhow::Result<()>;
    /// `heads` rows of `stride` floats, `per` per token; token t is at position step[0] + t.
    fn rope_neox(&self, x: u64, stride: usize, heads: usize, per: usize, n_rot: usize, step: u64, base: f32) -> anyhow::Result<()> {
        self.rope_pairs(x, stride, heads, per, n_rot, step, base, 0, n_rot / 2)
    }
    /// `rope_neox` of pairs `lo..hi` only (M-RoPE: one call per section, each with its own position buffer).
    fn rope_pairs(&self, x: u64, stride: usize, heads: usize, per: usize, n_rot: usize, step: u64, base: f32, lo: usize, hi: usize) -> anyhow::Result<()>;
    /// M-RoPE (`ops::rope_mrope`): section s of the pairs turns by position `pos[2 * s]` (`pos`: four [position, _]
    /// i32 pairs); pairs past the sections use the last position.
    fn rope_mrope(&self, x: u64, stride: usize, heads: usize, per: usize, n_rot: usize, pos: u64, base: f32, sections: [usize; 4]) -> anyhow::Result<()> {
        let (half, mut lo) = (n_rot / 2, 0);
        for (s, n) in sections.into_iter().enumerate() {
            let hi = if s == 3 { half } else { (lo + n).min(half) };
            if hi > lo { self.rope_pairs(x, stride, heads, per, n_rot, pos + 8 * s as u64, base, lo, hi)?; }
            lo = hi;
        }
        Ok(())
    }
    /// `rms_norm` of `rows` heads of n (output rows of n), then `rope_neox` on them.
    fn rms_norm_rope(&self, x: u64, x_stride: usize, w: u64, out: u64, n: usize, rows: usize, eps: f32, per: usize, n_rot: usize, step: u64, base: f32) -> anyhow::Result<()> {
        self.rms_norm(x, x_stride, w, out, n, n, rows, eps)?;
        self.rope_neox(out, n, rows, per, n_rot, step, base)
    }
    /// `rms_norm_rope` of the k heads (`per` per token), then `kv_store` of them and v (rows of n, like out).
    fn rms_norm_rope_kv(&self, x: u64, x_stride: usize, w: u64, out: u64, n: usize, rows: usize, eps: f32, per: usize, n_rot: usize, step: u64, base: f32, v: u64, kc: u64, vc: u64) -> anyhow::Result<()>;
    /// `rms_norm_rope` of the q heads (`qrows` rows, `qper` per token), then `rms_norm_rope_kv` of the k heads (rows of n).
    fn rms_norm_rope_qk(&self, q: u64, q_stride: usize, qw: u64, qo: u64, qrows: usize, qper: usize, k: u64, kw: u64, ko: u64, krows: usize, kper: usize,
                        n: usize, eps: f32, n_rot: usize, step: u64, base: f32, v: u64, kc: u64, vc: u64) -> anyhow::Result<()> {
        self.rms_norm_rope(q, q_stride, qw, qo, n, qrows, eps, qper, n_rot, step, base)?;
        self.rms_norm_rope_kv(k, n, kw, ko, n, krows, eps, kper, n_rot, step, base, v, kc, vc)
    }
    /// x += y.
    fn add(&self, x: u64, y: u64, n: usize) -> anyhow::Result<()>;
    /// g = silu(g) * u.
    fn swiglu(&self, g: u64, u: u64, n: usize) -> anyhow::Result<()>;
    /// `swiglu` of two independent sets in one launch where the backend can (true); false means nothing ran.
    /// Exact outputs and per-element operation order of the two separate launches.
    fn swiglu2(&self, _a: (u64, u64, usize), _b: (u64, u64, usize)) -> anyhow::Result<bool> { Ok(false) }
    /// g = silu(min(g, lim)) * clamp(u, -lim, lim).
    fn swiglu_clamp(&self, _g: u64, _u: u64, _n: usize, _lim: f32) -> anyhow::Result<()> { anyhow::bail!("{}: swiglu_clamp not implemented", self.name()) }
    /// DeepSeek-V4.1 query (or de-roped output) rows for `mla_attn`: x rows (hd, `xs` apart) times `scale` into y rows
    /// (`ow` wide, `ys` apart), the last `n_rot` dims rotated in adjacent pairs by `cs` (cos, sin a pair; `inverse`
    /// de-ropes); dims hd..ow are zero but `sink + row % nh`, which is 1 (`sink` 0: none).
    fn ds_rope(&self, _x: u64, _xs: usize, _y: u64, _ys: usize, _rows: usize, _nh: usize, _hd: usize, _ow: usize, _n_rot: usize, _cs: u64, _inverse: bool, _scale: f32, _sink: usize) -> anyhow::Result<()> { anyhow::bail!("{}: ds_rope not implemented", self.name()) }
    /// Beta*tanh(gate/beta) * sigmoid(gate) * lb*tanh(up/lb) as in `situ`, directly quantized as `quant_xq` into `xq`.
    fn situ_q(&self, _y: u64, _n: usize, _rows: usize, _scale: u64, _beta: f32, _lb: f32, _xq: u64) -> anyhow::Result<()> { anyhow::bail!("{}: situ_q not implemented", self.name()) }
    /// `x[i] = cap * tanh(x[i] / cap)` for `i < n`.
    fn softcap(&self, _x: u64, _n: usize, _cap: f32) -> anyhow::Result<()> { anyhow::bail!("{}: softcap not implemented", self.name()) }
    /// Inkling's activation on `rows` rows of 2n floats at `y`, n gates then n ups: each gate becomes
    /// beta*tanh(gate/beta) * sigmoid(gate) * lb*tanh(up/lb) (`lb` not above 0: times the up as it is).
    fn situ(&self, _y: u64, _n: usize, _rows: usize, _scale: u64, _beta: f32, _lb: f32) -> anyhow::Result<()> { anyhow::bail!("{}: SITU not implemented", self.name()) }
    // Inkling 2's decode token and batched prefill on the device (`inkling2::device`); the host math is in `inkling2::forward`.
    /// Depth mix: `out[j]` (n floats each, j < nq) = the softmax-weighted sum of the RMS-normed states, scored by
    /// query row j of `q`. The states are the `nb` rows of `blocks` (the newest last) and `cur`.
    fn ink_mix(&self, blocks: u64, nb: usize, cur: u64, q: u64, nq: usize, out: u64, n: usize) -> anyhow::Result<()> {
        self.ink_mix_n(blocks, nb, cur, q, nq, out, n, 1)
    }
    /// Batched depth mix across `nt` tokens: `blocks` `[nb][nt][n]`, `cur` `[nt][n]`, `q` `[nq][n]`, `out` `[nq][nt][n]`.
    fn ink_mix_n(&self, _blocks: u64, _nb: usize, _cur: u64, _q: u64, _nq: usize, _out: u64, _n: usize, _nt: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: Inkling 2 device decode not implemented", self.name())
    }
    /// `count` loop controllers: `out[j] = cur_j - tanh(forget)*cur_j + tanh(gain)*msg[j]`, `cur_j` row
    /// `min(j, nins - 1)` of `cur`. `down` (`[rank][2n]`), `gain` and `forget` (`[rank][n]`) are f16, a controller
    /// after another. `gate`: `count * rank` floats of scratch.
    fn ink_ctrl(&self, down: u64, gain: u64, forget: u64, cur: u64, nins: usize, msg: u64, gate: u64, out: u64, n: usize, rank: usize, count: usize) -> anyhow::Result<()> {
        self.ink_ctrl_n(down, gain, forget, cur, nins, msg, gate, out, n, rank, count, 1)
    }
    /// Batched loop controllers across `nt` tokens: `cur` `[min(nins, count)][nt][n]`, `msg`/`out` `[count][nt][n]`,
    /// `gate` `[nt][count][rank]`.
    fn ink_ctrl_n(&self, _down: u64, _gain: u64, _forget: u64, _cur: u64, _nins: usize, _msg: u64, _gate: u64, _out: u64, _n: usize, _rank: usize, _count: usize, _nt: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: Inkling 2 device decode not implemented", self.name())
    }
    /// Short causal convolution with a residual, `out` may be `cur`: weights `w` `[channel][lag]`, the last
    /// `n_conv - 1` inputs in `hist` (advanced by `cur`), and input-dependent `taps` `[channel / per][lag]` or 0.
    fn ink_conv(&self, _cur: u64, _w: u64, _taps: u64, _hist: u64, _out: u64, _n: usize, _n_conv: usize, _per: usize) -> anyhow::Result<()> { anyhow::bail!("{}: Inkling 2 device decode not implemented", self.name()) }
    /// Batched short causal convolution with a residual over `nt` tokens: `cur` and `out` (`[nt][n]`) must not alias;
    /// `taps` (`[nt][n / per][n_conv]`) may be 0. Advances `hist` by the last `n_conv - 1` inputs across `hist + cur`.
    fn ink_conv_batch(&self, _cur: u64, _w: u64, _taps: u64, _hist: u64, _out: u64, _n: usize, _n_conv: usize, _per: usize, _nt: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: Inkling 2 batched conv not implemented", self.name())
    }
    /// `rows` rows of `w` (at most 128) floats at `x`, in place: times `scale` (per value, or 0), then each row
    /// scaled to an L2 norm of at most `thr`, or with `thr` 0 to an RMS of 1 (`eps`); then times `mul`. `dst` not 0:
    /// the result also goes there in the active KV layout.
    fn ink_clip(&self, x: u64, scale: u64, w: usize, rows: usize, thr: f32, eps: f32, mul: f32, dst: u64) -> anyhow::Result<()> {
        self.ink_clip_n(x, scale, w, rows, 1, thr, eps, mul, dst, 0, 1, 0, 0.0, 1.0)
    }
    /// Like `ink_clip`, for a V cache.
    fn ink_clip_v(&self, x: u64, scale: u64, w: usize, rows: usize, thr: f32, eps: f32, mul: f32, dst: u64) -> anyhow::Result<()> {
        self.ink_clip_n_v(x, scale, w, rows, 1, thr, eps, mul, dst, 0, 1, 0, 0.0, 1.0)
    }
    /// Batched `ink_clip` over `nt` tokens of `rows` rows each (`x`: `[nt][rows][w]`, `scale`: `[rows][w]` or 0).
    /// When `dst != 0`, stores token `tok` at KV row `(dst_at0 + tok) % dst_ring`. When `log_alpha != 0.0`,
    /// scales `mul` by `1 + log_alpha * ln(max((pos0 + tok + 1) / log_floor, 1))`.
    fn ink_clip_n(
        &self, _x: u64, _scale: u64, _w: usize, _rows: usize, _nt: usize,
        _thr: f32, _eps: f32, _mul: f32,
        _dst: u64, _dst_at0: usize, _dst_ring: usize,
        _pos0: usize, _log_alpha: f32, _log_floor: f32,
    ) -> anyhow::Result<()> {
        anyhow::bail!("{}: Inkling 2 device decode not implemented", self.name())
    }
    /// Like `ink_clip_n`, for a V cache. Backends with one format for both halves treat it identically.
    fn ink_clip_n_v(
        &self, x: u64, scale: u64, w: usize, rows: usize, nt: usize,
        thr: f32, eps: f32, mul: f32,
        dst: u64, dst_at0: usize, dst_ring: usize,
        pos0: usize, log_alpha: f32, log_floor: f32,
    ) -> anyhow::Result<()> {
        self.ink_clip_n(x, scale, w, rows, nt, thr, eps, mul, dst, dst_at0, dst_ring, pos0, log_alpha, log_floor)
    }
    /// Graph-capturable `ink_clip_n`: reads `pos0` from device `i32` pointer `pos_ptr` (`dst_at0 = pos0 % dst_ring`).
    fn ink_clip_pos(
        &self, _x: u64, _scale: u64, _w: usize, _rows: usize, _nt: usize,
        _thr: f32, _eps: f32, _mul: f32,
        _dst: u64, _dst_ring: usize,
        _pos_ptr: u64, _log_alpha: f32, _log_floor: f32,
    ) -> anyhow::Result<()> {
        anyhow::bail!("{}: Inkling 2 device decode not implemented", self.name())
    }
    /// Like `ink_clip_pos`, for a V cache.
    fn ink_clip_pos_v(
        &self, x: u64, scale: u64, w: usize, rows: usize, nt: usize,
        thr: f32, eps: f32, mul: f32,
        dst: u64, dst_ring: usize,
        pos_ptr: u64, log_alpha: f32, log_floor: f32,
    ) -> anyhow::Result<()> {
        self.ink_clip_pos(x, scale, w, rows, nt, thr, eps, mul, dst, dst_ring, pos_ptr, log_alpha, log_floor)
    }
    /// Attention of one token over `rows` key and value rows (`nkv * hd` wide in active KV format; the token's own row is `at`, the
    /// row before it `at - 1` modulo `rows`). Logit: q.k / sqrt(hd) + r.bias[distance] (distance < `ext`) - sink, a
    /// softmax with one more logit of 0, times sigmoid(gate). `hd` divides 128. `sc`: `nh * rows.div_ceil(64) * (hd + 2)`
    /// floats of scratch.
    fn ink_attn(&self, _q: u64, _r: u64, _sink: u64, _gate: u64, _k: u64, _v: u64, _bias: u64, _sc: u64, _out: u64, _rows: usize, _at: usize, _nh: usize, _nkv: usize, _hd: usize, _nr: usize, _ext: usize) -> anyhow::Result<()> { anyhow::bail!("{}: Inkling 2 device decode not implemented", self.name()) }
    /// Graph-capturable `ink_attn`: reads `pos` from device `i32` pointer `pos_ptr`, sets `rows = min(pos + 1, ring)` and `at = pos % ring`,
    /// dispatching `max_rows.div_ceil(64)` chunks.
    fn ink_attn_pos(&self, _q: u64, _r: u64, _sink: u64, _gate: u64, _k: u64, _v: u64, _bias: u64, _sc: u64, _out: u64, _max_rows: usize, _ring: usize, _pos_ptr: u64, _nh: usize, _nkv: usize, _hd: usize, _nr: usize, _ext: usize) -> anyhow::Result<()> { anyhow::bail!("{}: Inkling 2 device decode not implemented", self.name()) }
    /// Batched causal Inkling 2 attention over `nt` query tokens starting at position `pos` (`hd` 32/64/128).
    /// When `kc_new != 0`, keys/values for `kp >= pos` read row `kp - pos` of `kc_new`/`vc_new` so SWA history `< pos` in `kc`/`vc` is preserved.
    /// `q`/`gate`/`out`: `[nt][nh][hd]`, `r`: `[nt][nh][nr]`, `sink`: `[nt][nh]`, `bias`: `[ext][nr]`.
    fn ink_attn_prefill(
        &self, _q: u64, _r: u64, _sink: u64, _gate: u64, _kc: u64, _vc: u64, _kc_new: u64, _vc_new: u64, _bias: u64, _out: u64,
        _pos: usize, _nt: usize, _nh: usize, _nkv: usize, _hd: usize, _nr: usize, _ext: usize, _ring: usize, _win: usize,
    ) -> anyhow::Result<()> {
        anyhow::bail!("{}: Inkling 2 prefill attention not implemented", self.name())
    }
    /// `acc[c] = (cpu ? cpu[c] : 0) + sum over e < ne of wts[e] * d[e * n + c]`.
    fn ink_ffn_sum(&self, acc: u64, d: u64, wts: u64, ne: usize, n: usize, cpu: u64) -> anyhow::Result<()> {
        self.ink_ffn_sum_n(acc, d, wts, ne, n, 1, cpu)
    }
    /// Batched `ink_ffn_sum` over `nt` tokens (`acc`/`cpu`: `[nt][n]`, `d`: `[nt][ne][n]`, `wts`: `[nt][ne]`).
    fn ink_ffn_sum_n(&self, _acc: u64, _d: u64, _wts: u64, _ne: usize, _n: usize, _nt: usize, _cpu: u64) -> anyhow::Result<()> {
        anyhow::bail!("{}: Inkling 2 device decode not implemented", self.name())
    }
    /// Inkling 2 sigmoid top-k router for `rows` tokens: picks top `k` from `logits` (`[rows, n_expert]`) using
    /// `sigmoid(logit) + bias`, writes indices `[rows, k]` to `ids`, normalized unbiased probs * `exp_scale` (* `dn_sc[id]`
    /// if non-null) to `wts`, and optional `gu_sc[id]` (or `1.0`) to `gsc_out`.
    /// Attention of `nt` queries, each over its own key list: row t of `idx` (`ns` u32 positions, the first `cnt[t]`
    /// valid) names the rows of the f16 caches `kc`/`vc` (`[(pos * nkv + g) * hd]`) that query t attends. `q` and
    /// `out` are f32 `[t][head][hd]`. Kolibri's sparse layers.
    fn attn_sel(&self, _q: u64, _kc: u64, _vc: u64, _idx: u64, _cnt: u64, _out: u64, _nt: usize, _nh: usize, _nkv: usize, _hd: usize, _ns: usize, _scale: f32) -> anyhow::Result<()> { anyhow::bail!("{}: attention over key lists not implemented", self.name()) }
    /// Lightning-indexer scores: out[t][j] = sum over heads h of max(q[t][h] . k[j], 0) * w[t][h]; q f32
    /// [nt][nh][hd], w f32 [nt][nh], k f32 [nk][hd]. The queries are the last nt of the nk positions; only the scores
    /// up to each query's own position (j <= nk - nt + t) are defined.
    fn idx_score(&self, _q: u64, _w: u64, _k: u64, _out: u64, _nt: usize, _nk: usize, _nh: usize, _hd: usize) -> anyhow::Result<()> { anyhow::bail!("{}: indexer scores not implemented", self.name()) }
    /// Absorbed MLA attention: `nh` heads of pre-scaled f32 queries (hd) over f16 latent rows `kc` (hd, V their first
    /// vd); query t sees `cnt[t]` keys, positions `idx[t * ns..]` or 0.. when `idx` is 0. `out`: f32 [t][head][vd].
    /// `qp` (not 0): the query dims from vd on are read there (rows `qps` apart) and `q` holds only the first vd
    /// (rows vd apart); all dims are scaled by `qsc`.
    fn mla_attn(&self, _q: u64, _kc: u64, _idx: u64, _cnt: u64, _out: u64, _nt: usize, _nh: usize, _hd: usize, _vd: usize, _ns: usize, _nmax: usize, _qp: u64, _qps: usize, _qsc: f32) -> anyhow::Result<()> { anyhow::bail!("{}: MLA attention not implemented", self.name()) }
    /// Attention of a vision encoder: each of the `n` rows of `q` sees all `n` keys (no mask). `q`, `k`, `v` and `out`
    /// are f32 `[n][nh][hd]`.
    /// Layer norm with bias of `rows` rows of `n` (vision encoder): out = (x - mean) / sqrt(var + eps) * w + b.
    fn vit_norm(&self, _x: u64, _out: u64, _w: u64, _b: u64, _rows: usize, _n: usize, _eps: f32) -> anyhow::Result<()> { anyhow::bail!("{}: vit_norm not implemented", self.name()) }
    /// y[r][c] = act(y[r][c] + bias[c]), rows `stride` floats apart; act 0 none, 1 GELU (tanh), 2 GELU (erf), 3 quick
    /// GELU, 4 SiLU. rows <= 65535.
    fn vit_bias(&self, _y: u64, _stride: usize, _bias: u64, _rows: usize, _cols: usize, _act: i32) -> anyhow::Result<()> { anyhow::bail!("{}: vit_bias not implemented", self.name()) }
    /// `ops::rope_vision` of Qwen3-VL tokens in 2x2 merge order (`m` the merge size, `mx` merged blocks a row), x
    /// [n][nh][hd]. n <= 65535.
    fn vit_rope(&self, _x: u64, _n: usize, _nh: usize, _hd: usize, _m: usize, _mx: usize, _base: f32) -> anyhow::Result<()> { anyhow::bail!("{}: vit_rope not implemented", self.name()) }
    fn vit_attn(&self, _q: u64, _k: u64, _v: u64, _out: u64, _n: usize, _nh: usize, _hd: usize, _scale: f32) -> anyhow::Result<()> { anyhow::bail!("{}: vision attention not implemented", self.name()) }
    /// Whether `ink_slots` and `ink_ffn_sum_mb` exist here.
    fn ink_pool(&self) -> bool { false }
    /// Inkling 2 decode with an expert pool: the lookup of `ink_route`'s experts in `table` (`slots`, `wh`), the
    /// routing and on a miss `h` (nh floats, at word `h_off`) written to the CPU worker's mailbox `mb`.
    fn ink_slots(&self, _ids: u64, _wts: u64, _table: u64, _slots: u64, _wh: u64, _h: u64, _mb: u64, _nh: usize, _h_off: usize, _step: u64, _k: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: no Inkling 2 expert pool kernels", self.name())
    }
    /// `ink_ffn_sum` of the pool's experts, plus the CPU worker's answer at word `y_off` of `mb` when one missed.
    fn ink_ffn_sum_mb(&self, _acc: u64, _d: u64, _wh: u64, _k: usize, _n: usize, _mb: u64, _y_off: usize, _step: u64, _slots: u64) -> anyhow::Result<()> {
        anyhow::bail!("{}: no Inkling 2 expert pool kernels", self.name())
    }
    fn ink_route(&self, _logits: u64, _bias: u64, _ids: u64, _wts: u64, _gu_sc: u64, _dn_sc: u64, _gsc_out: u64, _n_expert: usize, _k: usize, _exp_scale: f32, _rows: usize) -> anyhow::Result<()> { anyhow::bail!("{}: Inkling 2 router not implemented", self.name()) }
    /// Rotated files (`config::Hadamard`): each of `rows` rows of n floats at `x` (times silu(x) * u first when `u` is
    /// not 0) becomes H (s x) per `block` values, written to `out`. `s`: the row's n signs as floats. With `perm` (n u32
    /// indices, not 0) value c of a row is x[perm[c]] of that row and `out` must not be `x`; otherwise `out` may be `x`.
    fn hadamard(&self, _x: u64, _u: u64, _s: u64, _perm: u64, _out: u64, _n: usize, _block: usize, _rows: usize) -> anyhow::Result<()> {
        anyhow::bail!("this file rotates its matrix inputs (prism.hadamard), which the {} backend does not do", self.name())
    }
    /// The SwiGLU of `rows` rows of n for a GEMV with quantized weights: either g = silu(g) * u (returns 0), or
    /// silu(g) * u quantized into `xq` as `quant_xq` does (returns xq, for the GEMV's xq; g is then left as is).
    fn swiglu_q(&self, g: u64, u: u64, n: usize, rows: usize, _xq: u64) -> anyhow::Result<u64> {
        self.swiglu(g, u, rows * n)?;
        Ok(0)
    }
    /// `swiglu_q` of two (g, u, n, rows, xq) sets into their xq in one launch where the backend can (true); false:
    /// nothing ran. Only for a backend whose `swiglu_q` quantizes (returns its xq).
    fn swiglu_q2(&self, _a: (u64, u64, usize, usize, u64), _b: (u64, u64, usize, usize, u64)) -> anyhow::Result<bool> { Ok(false) }
    fn ssm_gates(&self, beta: u64, g: u64, dt_bias: u64, a: u64, n: usize, nv: usize) -> anyhow::Result<()>;
    /// One token's causal conv and SiLU; then the first `nn` groups of 128 channels are l2-normalized as `l2_norm` does.
    fn conv_silu(&self, qkv: u64, state: u64, w: u64, y: u64, ch: usize, kw: usize, nn: usize, eps: f32) -> anyhow::Result<()>;
    /// Scan `t` tokens (rows of y `ych` floats apart) through the DeltaNet state `s`.
    /// `snap`: room for `nsnap` states; the state after each of the first min(nsnap, t - 1) tokens is kept there.
    /// `interleave`: value head h reads key head h / (nv / nk), else h % nk.
    /// `dt_bias` not 0: beta and g are raw, and the kernel applies `ssm_gates` (with `dt_bias` and `a`) as it reads them.
    fn deltanet(&self, y: u64, s: u64, beta: u64, g: u64, dt_bias: u64, a: u64, o: u64, nk: usize, nv: usize, interleave: bool, dk: usize, dv: usize, scale: f32, t: usize, ych: usize, snap: u64, nsnap: usize) -> anyhow::Result<()>;
    /// `conv_silu` (no norm) of rows r = 0..states.len(), `ch` floats apart in qkv and y, each with its conv state
    /// states[r]; `tab` is a device table that holds states[r] at tab[2r], for a backend that does all rows in one launch.
    fn conv_silu_rows(&self, qkv: u64, tab: u64, states: &[u64], w: u64, y: u64, ch: usize, kw: usize, eps: f32) -> anyhow::Result<()> {
        let _ = tab;
        for (r, &s) in states.iter().enumerate() {
            let o = (4 * r * ch) as u64;
            self.conv_silu(qkv + o, s, w, y + o, ch, kw, 0, eps)?;
        }
        Ok(())
    }
    /// `deltanet` of one token a row (gates applied), row r at token r's place in y, beta, g and o, with its state
    /// states[r]; `tab` holds states[r] at tab[2r + 1] (as in `conv_silu_rows`).
    fn deltanet_rows(&self, y: u64, tab: u64, states: &[u64], beta: u64, g: u64, o: u64, nk: usize, nv: usize, interleave: bool, dk: usize, dv: usize, scale: f32, ych: usize) -> anyhow::Result<()> {
        let _ = tab;
        for (r, &s) in states.iter().enumerate() {
            self.deltanet(y + (4 * r * ych) as u64, s, beta + (4 * r * nv) as u64, g + (4 * r * nv) as u64, 0, 0, o + (4 * r * nv * dv) as u64,
                          nk, nv, interleave, dk, dv, scale, 1, ych, 0, 0)?;
        }
        Ok(())
    }
    /// Stride (in tokens) between saved DeltaNet checkpoints in `snap` (`1` saves every token, `4` saves every 4th token).
    fn delta_snap_stride(&self) -> usize { 1 }
    fn deltanet_strided(&self, y: u64, s: u64, beta: u64, g: u64, dt_bias: u64, a: u64, o: u64, nk: usize, nv: usize, interleave: bool, dk: usize, dv: usize, scale: f32, t: usize, ych: usize, snap: u64, nsnap: usize, _snap_stride: usize) -> anyhow::Result<()> {
        self.deltanet(y, s, beta, g, dt_bias, a, o, nk, nv, interleave, dk, dv, scale, t, ych, snap, nsnap)
    }
    /// Causal conv + SiLU over `t` tokens of `ch` channels, then roll the conv state forward (snapshots as in `deltanet`).
    fn conv_seq(&self, qkv: u64, state: u64, w: u64, y: u64, ch: usize, kw: usize, t: usize, snap: u64, nsnap: usize) -> anyhow::Result<()>;

    /// Whether the fused parent-before-child tree conv/DeltaNet scan kernels are implemented on this backend (CUDA).
    /// When false, tree verification keeps the exact per-DFS-row replay using `conv_silu`/`deltanet`.
    fn supports_fused_tree_scan(&self) -> bool { false }

    /// Fused tree conv + SiLU over `nrows` layout rows in parent-before-child DFS order (`order`/`depths` are device
    /// `i32[nrows]` arrays; row r's parent state is stack slot `depth[r]` and its updated state goes to slot
    /// `depth[r] + 1`). `state_floats` is one stack slot's stride (`(kw - 1) * ch`). Arithmetic matches `conv_silu`.
    #[allow(clippy::too_many_arguments)]
    fn conv_silu_tree(&self, _qkv: u64, _stack: u64, _w: u64, _y: u64, _ch: usize, _kw: usize, _nn: usize, _eps: f32,
                      _order: u64, _depths: u64, _nrows: usize, _state_floats: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: conv_silu_tree not implemented (exact per-row tree fallback)", self.name())
    }

    /// Fused tree DeltaNet scan over `nrows` layout rows in DFS order (`order`/`depths` device `i32[nrows]`).
    /// State stack slot stride is `state_floats` (`nv * dv * dk`), output row r at `o + r * nv * dv`, gate inputs at
    /// `beta`/`g + r * nv`, token rows at `y + r * ych`. Per-row arithmetic matches `deltanet` with `t = 1`.
    #[allow(clippy::too_many_arguments)]
    fn deltanet_tree(&self, _y: u64, _stack: u64, _beta: u64, _g: u64, _dt_bias: u64, _a: u64, _o: u64,
                     _nk: usize, _nv: usize, _interleave: bool, _dk: usize, _dv: usize, _scale: f32,
                     _ych: usize, _state_floats: usize, _order: u64, _depths: u64, _nrows: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: deltanet_tree not implemented (exact per-row tree fallback)", self.name())
    }
    /// Store one DFlash target layer at [token, layer, channel]. For hyper-connections,
    /// collapse streams with the same constant gate as decode. Scratch holds one tile.
    fn dflash_capture(&self, x: &Buf, out: &Buf, gate: &Buf, scratch: &Buf, n: usize, hc: usize, nt: usize, layer: usize, layers: usize) -> anyhow::Result<()> {
        let tile = if hc == 0 { nt } else { scratch.len() / (4 * n) };
        for start in (0..nt).step_by(tile) {
            let rows = tile.min(nt - start);
            let (src, base) = if hc > 0 {
                self.hc_mix(x.addr() + (4 * start * hc * n) as u64, gate.addr(), scratch.addr(), n, hc, rows)?;
                (scratch, 0)
            } else { (x, start) };
            self.batch(&mut || {
                for r in 0..rows {
                    self.dtod(src, 4 * (base + r) * n, out, 4 * ((start + r) * layers + layer) * n, 4 * n)?;
                }
                Ok(())
            })?;
        }
        Ok(())
    }
    /// Grouped dynamic causal convolution for DFlash2 (`part = 0` prepare, `part = 1` finish).
    fn dflash2_conv(&self, x: u64, dyn_w: u64, base: u64, out: u64, h: usize, gs: usize, k: usize, t: usize, part: usize) -> anyhow::Result<()>;
    /// `qg` 0: no output gate.
    fn attn_prefill(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, step: u64, t: usize, nh: usize, nkv: usize, hd: usize, scale: f32) -> anyhow::Result<()> {
        self.attn_prefill_m(q, kc, vc, qg, out, step, t, nh, nkv, hd, scale, 0, 0, 0, 0)
    }
    /// `attn_prefill` where query row i sees only the keys whose 4-cell block has its bit set in row i of `qm` (`mw`
    /// words a row, rows up to `t` rounded up to 64; see `qsa_select`). `qm` 0: no mask. `sink` (0 = none): per-head
    /// attention-sink logits. `win` (0 = none): sliding-window width.
    fn attn_prefill_m(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, step: u64, t: usize, nh: usize, nkv: usize, hd: usize, scale: f32, qm: u64, mw: usize, sink: u64, win: usize) -> anyhow::Result<()>;
    fn gemm_grouped(&self, ty: GgmlType, rows: usize, cols: usize, tiles_dev: u64, tiles_host: &[u64],
                    x: u64, x_stride: usize, n_x: usize, xrow: u64, y: u64, y_stride: usize, act: i32) -> anyhow::Result<()> {
        self.gemm(ty, rows, cols, tiles_dev, tiles_host.len() / 2, x, x_stride, n_x, xrow, y, y_stride, act)
    }
    /// Whether `klsb_gemm_grouped` is available (CUDA): exact KLSB routed-expert prefill runs on the GPU.
    fn supports_klsb_grouped(&self) -> bool { false }
    /// Exact KLSB grouped prefill GEMM over sidecar-backed Q4_0 expert tiles: like `gemm_grouped`, but `tiles` is a
    /// device array of four u64 per tile: `[q4, rec, idx, m0 | cnt << 32]`, where `rec`/`idx` are the slot's rebased
    /// sidecar streams. `scale` applies at the end of each dot, `act` as in `gemm`.
    #[allow(clippy::too_many_arguments)]
    fn klsb_gemm_grouped(&self, rows: usize, cols: usize, tiles: u64, tiles_host: &[u64],
                         x: u64, x_stride: usize, n_x: usize, xrow: u64, y: u64, y_stride: usize,
                         scale: f32, act: i32) -> anyhow::Result<()> {
        self.klsb_gemm_grouped_mode(rows, cols, tiles, tiles_host, x, x_stride, n_x, xrow, y, y_stride, scale, act, 0)
    }
    /// As `klsb_gemm_grouped` with KLSB kernel mode flags (`KLSB_KERNEL_*`).
    #[allow(clippy::too_many_arguments)]
    fn klsb_gemm_grouped_mode(&self, _rows: usize, _cols: usize, _tiles: u64, _tiles_host: &[u64],
                              _x: u64, _x_stride: usize, _n_x: usize, _xrow: u64, _y: u64, _y_stride: usize,
                              _scale: f32, _act: i32, mode: u32) -> anyhow::Result<()> {
        if mode != 0 { anyhow::bail!("{}: exact KLSB v4 grouped prefill GEMM not implemented", self.name()) }
        anyhow::bail!("{}: exact KLSB grouped prefill GEMM not implemented", self.name())
    }
    /// As `klsb_gemm_grouped_mode` with six-u64 whole-tensor base tiles
    /// `[q4_blk_base, rec, idx, m0 | cnt << 32, elem_base, n_elems]`.
    #[allow(clippy::too_many_arguments)]
    fn klsb_gemm_grouped_base_mode(&self, _rows: usize, _cols: usize, _tiles: u64, _tiles_host: &[u64],
                                   _x: u64, _x_stride: usize, _n_x: usize, _xrow: u64, _y: u64, _y_stride: usize,
                                   _scale: f32, _act: i32, _mode: u32) -> anyhow::Result<()> {
        anyhow::bail!("{}: exact KLSB whole-tensor base grouped prefill GEMM not implemented", self.name())
    }
    /// As `klsb_gemm_grouped_base_mode` with eight-u64 gathered active-row tiles
    /// `[q4, rec, idx, m0 | cnt << 32, r0 | nr << 32, row_map, blk_map, 0]`, where `q4`/`rec`/`idx` are packed
    /// contiguously for the `nr` gathered rows (`q4` 144 B per 256-elem block, `idx` rebased local record offsets
    /// plus sentinel) and `row_map`/`blk_map` (device `u32*`, null for affine `r0 + j` / `j * (cols >> 8)`) map
    /// gathered row `j` to its source row and packed block offset.
    #[allow(clippy::too_many_arguments)]
    fn klsb_gemm_grouped_active_mode(&self, _rows: usize, _cols: usize, _tiles: u64, _tiles_host: &[u64],
                                     _x: u64, _x_stride: usize, _n_x: usize, _xrow: u64, _y: u64, _y_stride: usize,
                                     _scale: f32, _act: i32, _mode: u32) -> anyhow::Result<()> {
        anyhow::bail!("{}: exact KLSB active-row grouped prefill GEMM not implemented", self.name())
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_prefill_m_at(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, step: u64, t: usize, nh: usize, nkv: usize, hd: usize,
                         scale: f32, qm: u64, mw: usize, sink: u64, win: usize, _pos: usize) -> anyhow::Result<()> {
        self.attn_prefill_m(q, kc, vc, qg, out, step, t, nh, nkv, hd, scale, qm, mw, sink, win)
    }
    /// QSA gather prefill (head_dim 256): query row i attends only its `sel` row — the cell lists of `qsa_select`'s
    /// `mw` 0 mode, rows of `sst` ints (`[count, cells...]`; count -1: dense, keys 0 ..= step[0] + i). Same `q`, `qg`,
    /// `out` and scale as `attn_prefill_m`; no sink and no window. fp32 dots in the cell order (the tile path rounds
    /// q and the softmax weights to f16, so the two agree only to that rounding).
    fn attn_prefill_gather(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _out: u64, _step: u64, _t: usize, _nh: usize, _nkv: usize,
                           _hd: usize, _scale: f32, _sel: u64, _sst: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: QSA gather prefill not implemented", self.name())
    }
    /// `attn_prefill_gather` is available: prefill may hand eligible QSA rows to it at depth. False keeps the tile
    /// sweep for unsupported KV layouts or backends without a gather implementation.
    fn has_qsa_gather(&self) -> bool { false }
    /// First prompt position eligible for QSA gather. Backends may keep this experimental and disabled by default.
    fn qsa_gather_min(&self) -> Option<usize> {
        self.has_qsa_gather().then(|| std::env::var("STRATA_QSA_GATHER").ok()
            .and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(8 * 1024)).filter(|&n| n > 0)
    }
    /// QSA indexer keys (see `Model::qsa`): pool the blocks of 4 positions that the `t` raw keys (rows of 128) at
    /// positions step[0] .. complete into `pool` (rows of 128 per block: mean, rms norm with `w`, NEOX rope at the
    /// block's first position). `ring`: 4 rows of 128, the raw keys of the incomplete block (row = position % 4).
    /// `off`: positions a sliding K/V window dropped (step[0] is then a cache row, RoPE turns by row + off).
    fn qsa_pool(&self, _ik: u64, _ring: u64, _pool: u64, _w: u64, _step: u64, _t: usize, _n_rot: usize, _base: f32, _eps: f32, _off: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: QSA sparse attention not implemented", self.name())
    }
    /// QSA block selection for `rows` query rows at positions step[0] + r0 + i (rows of 4 normed, roped heads of 128 in
    /// `q`): scores into `score` (rows of `nbs`), then either cell lists into `sel` (rows of `sst` ints, `mw` 0) for
    /// `attn_decode_q`, or block masks into `mask` (rows of `mw` words) for `attn_prefill_m`. `top`: blocks kept.
    /// `win` > 0: a sliding K/V window (`kv_reserve`); only the blocks inside a row's last `win` positions compete. An SWA
    /// layer's window is not passed: selection ignores it, as before the K/V window existed.
    /// `par` (see `qsa_par_min`): the backend may select with its multi-block kernels. The output is the same either
    /// way; the launches are not, so a caller that records a graph keys it by `par`.
    fn qsa_select(&self, _q: u64, _pool: u64, _score: u64, _sel: u64, _mask: u64, _step: u64, _r0: usize, _rows: usize, _nbs: usize, _top: usize, _sst: usize, _mw: usize, _win: usize, _par: bool) -> anyhow::Result<()> {
        anyhow::bail!("{}: QSA sparse attention not implemented", self.name())
    }
    /// Positions from which a decode or verify step whose rows select may pass `par` to `qsa_select`.
    /// `usize::MAX`: never (the backend has only the one-block kernel).
    fn qsa_par_min(&self) -> usize { usize::MAX }
    fn moe_combine_seq(&self, x: u64, ye: u64, wts: u64, inv: u64, k: usize, sh: u64, sg: u64, n: usize, t: usize) -> anyhow::Result<()>;
    fn norm_gate(&self, o: u64, w: u64, z: u64, n: usize, heads: usize, eps: f32) -> anyhow::Result<()>;
    /// `norm_gate`, then either returns 0, or also writes o (all heads of a token as one row) quantized as `quant_xq`
    /// does to `xq` and returns xq, for the GEMV's xq.
    fn norm_gate_q(&self, o: u64, w: u64, z: u64, n: usize, heads: usize, eps: f32, _xq: u64) -> anyhow::Result<u64> {
        self.norm_gate(o, w, z, n, heads, eps)?;
        Ok(0)
    }
    /// `norm_gate_q` gating with sigmoid(z) in place of silu(z) (qwen4exp).
    fn norm_gate_sig(&self, _o: u64, _w: u64, _z: u64, _n: usize, _heads: usize, _eps: f32, _xq: u64) -> anyhow::Result<u64> {
        anyhow::bail!("{}: sigmoid-gated norm not implemented", self.name())
    }
    // qwen4exp hyper-connections (see `Model::hc_read`); the residual of a token is hc rows of n.
    /// x = silu(x * sc) over n values.
    fn hc_silu(&self, _x: u64, _sc: f32, _n: usize) -> anyhow::Result<()> { anyhow::bail!("{}: hyper-connections not implemented", self.name()) }
    /// out[t] = sum over streams c of xn[t][c] * sigmoid(g[t][c]) / hc, for t < nt.
    fn hc_mix(&self, _xn: u64, _g: u64, _out: u64, _n: usize, _hc: usize, _nt: usize) -> anyhow::Result<()> { anyhow::bail!("{}: hyper-connections not implemented", self.name()) }
    /// `hc_write` and then `rms_norm_streams` of the streams it wrote (into `xn`), in one launch where the backend can.
    /// `cnt`: `nt` zeroed u32 the fused kernel uses (and leaves zero) to clear `out` after every stream read it.
    /// `xq`: as in `rms_norm_streams`.
    fn hc_write_norm(&self, r: u64, out: u64, inj: u64, w: u64, xn: u64, n: usize, hc: usize, nt: usize, clear: bool, eps: f32, cnt: u64, xq: u64) -> anyhow::Result<()> {
        let _ = cnt;
        self.hc_write(r, out, inj, n, hc, nt, clear)?;
        self.rms_norm_streams(r, w, xn, n, hc, nt, eps, xq)
    }
    /// Whether `rms_norm_streams` and `hc_write_norm` write `xq` inside their own launch and `gemvq2_silu` reads it:
    /// the hyper-connection read then asks the norm for it. `n`: the stream width (n_embd).
    fn hc_norm_xq(&self, _n: usize) -> bool { false }
    /// `gemvn(up, lo, ..)` (x rows `up.cols` apart) into a scratch g and then `hc_mix_q(xn, g, out, n, hc, nt, xq)`, in
    /// one launch where the backend can (false: nothing was run, the caller runs the two). The scratch is not written.
    fn hc_up_mix_q(&self, _up: &GpuTensor, _lo: u64, _xn: u64, _out: u64, _n: usize, _hc: usize, _nt: usize, _xq: u64) -> anyhow::Result<bool> { Ok(false) }
    /// `hc_mix`, then `quant_xq` of its output into `xq` when `xq` is not 0, in one launch where the backend can.
    fn hc_mix_q(&self, xn: u64, g: u64, out: u64, n: usize, hc: usize, nt: usize, xq: u64) -> anyhow::Result<()> {
        self.hc_mix(xn, g, out, n, hc, nt)?;
        if xq != 0 { self.quant_xq(out, n, n, nt, xq)?; }
        Ok(())
    }
    /// Stream c of r[t] += out[t] * 2 sigmoid(inj[t][c] / hc), for t < nt; `clear`: zero out afterwards.
    fn hc_write(&self, _r: u64, _out: u64, _inj: u64, _n: usize, _hc: usize, _nt: usize, _clear: bool) -> anyhow::Result<()> { anyhow::bail!("{}: hyper-connections not implemented", self.name()) }
    /// PLE gate (see `Model::ple`): key and query rows of hc * n per token, value rows of n.
    fn ple_gate(&self, _key: u64, _query: u64, _value: u64, _gated: u64, _n: usize, _hc: usize, _nt: usize) -> anyhow::Result<()> { anyhow::bail!("{}: PLE not implemented", self.name()) }
    /// PLE conv and residual add for nt tokens at positions step[0] .. (rows of d); `ring`: 16 rows of d.
    fn ple_conv(&self, _r: u64, _gated: u64, _norm: u64, _kw: u64, _ring: u64, _step: u64, _d: usize, _nt: usize) -> anyhow::Result<()> { anyhow::bail!("{}: PLE not implemented", self.name()) }
    /// Store `t` tokens of `n` values at positions step[0] ...
    fn kv_store(&self, k: u64, v: u64, kc: u64, vc: u64, n: usize, t: usize, step: u64, hd: usize) -> anyhow::Result<()>;
    /// Decode attention for `nt` query tokens, token t over positions 0 ..= step[2 t] (rows of q, qg, out and step per
    /// token, `part` holds `nh * ATT_SPLITS * (hd + 2)` floats per token). `qg` 0: no output gate.
    fn attn_decode(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, nt: usize) -> anyhow::Result<()> {
        self.attn_decode_gq(q, kc, vc, qg, out, part, step, nh, nkv, hd, scale, att_gqa_min(), nt, 0, 0)
    }
    /// `attn_decode_gq`, also writing `out` quantized for `gemvq` into `xq` where supported; returns the xq to use (0: none).
    /// `sel` not 0: QSA cell lists from `qsa_select` (rows of `sst` ints per token). `sink` (0 = none): per-head
    /// attention-sink logits. `win` (0 = none): sliding-window width.
    fn attn_decode_q(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, gq_min: i32, nt: usize, _xq: u64, sel: u64, _sst: usize, sink: u64, win: usize) -> anyhow::Result<u64> {
        anyhow::ensure!(sel == 0, "{}: QSA sparse attention not implemented", self.name());
        self.attn_decode_gq(q, kc, vc, qg, out, part, step, nh, nkv, hd, scale, gq_min, nt, sink, win)?;
        Ok(0)
    }
    /// Whether `rms_norm_rope_qk_rows` and `attn_rows` exist here (`GpuModel::step_batch` needs them).
    fn kv_rows(&self) -> bool { false }
    /// `rms_norm_rope_qk` for `nt` tokens of different sequences: token t is at position `step[2t]` and stores its K
    /// and V in the caches whose addresses are `kvt[2t]` and `kvt[2t + 1]` (u64 each).
    fn rms_norm_rope_qk_rows(&self, _q: u64, _q_stride: usize, _qw: u64, _qo: u64, _nh: usize, _k: u64, _kw: u64, _ko: u64, _nkv: usize, _hd: usize, _eps: f32, _n_rot: usize,
                             _step: u64, _base: f32, _v: u64, _kvt: u64, _nt: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: no per-row KV kernels", self.name())
    }
    /// `attn_decode_gq` with `gq_min` 0 for `nt` tokens of different sequences, with the caches of
    /// `rms_norm_rope_qk_rows`; `part` holds `nt` rows of the split partials. `splits` (1 ..= ATT_SPLITS): blocks a
    /// head group; many short rows run faster with few.
    fn attn_rows(&self, _q: u64, _qg: u64, _out: u64, _part: u64, _step: u64, _nh: usize, _nkv: usize, _hd: usize, _scale: f32, _nt: usize, _sink: u64, _win: usize, _kvt: u64,
                 _splits: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: no per-row KV kernels", self.name())
    }
    /// Tree-masked decode attention for `nt` layout rows sharing one KV cache. Each query row `r` attends to
    /// prefix cache rows `0..prefix_rows` plus only the layout rows whose bit is set in `masks[r]` (which must
    /// include row `r` itself and only its ancestors, never siblings), in ascending cache-row order. Tree layout
    /// row `r` is stored at cache row `tree_base + r`; prefix cache row `i` has logical position
    /// `prefix_logical_start + i`; root row 0 has absolute logical position `base_logical` and row `r` is at
    /// `base_logical + depths[r]`. `win` > 0 filters both prefix and ancestor keys by that sliding window on
    /// logical positions. `masks` is `nt` little-endian u64 words (`words == 1`, `nt <= 64`). Partials use
    /// `nh * splits * (hd + 2)` floats per row and are merged with the backend's `attn_merge` (sinks and output
    /// gate `qg` included). Factored `qg` is optional; `xq` receives the quantized output for `gemvq` when nonzero.
    #[allow(clippy::too_many_arguments)]
    fn attn_tree(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _out: u64, _part: u64, _step: u64,
                 _nh: usize, _nkv: usize, _hd: usize, _scale: f32, _nt: usize, _xq: u64,
                 _sink: u64, _win: usize, _prefix_rows: usize, _tree_base: usize,
                 _prefix_logical_start: usize, _base_logical: usize,
                 _depths: u64, _masks: u64, _words: usize, _splits: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: tree attention not implemented", self.name())
    }
    /// `attn_decode` that shares K/V loads across a GQA group from `gq_min` positions on (tests use 0 to force it).
    fn attn_decode_gq(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, gq_min: i32, nt: usize, sink: u64, win: usize) -> anyhow::Result<()>;
    /// Route `t` tokens (logit rows of n, ids / wts rows of k). `sigmoid` selects sigmoid scores instead of softmax.
    fn router_topk(&self, p: u64, n: usize, k: usize, extra_scale: f32, ids: u64, wts: u64, t: usize, sigmoid: bool) -> anyhow::Result<()>;
    /// MiniCPM5's biased selection and unbiased normalized weights for prefill rows.
    fn minicpm5_router_topk(&self, _p: u64, _bias: u64, _n: usize, _k: usize, _extra_scale: f32, _ids: u64, _wts: u64, _t: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: MiniCPM5 routing is not implemented", self.name())
    }
    /// MiniCPM5 selects sigmoid router scores plus bias, but weights the chosen experts with the unbiased scores.
    fn minicpm5_moe_route(&self, _p: u64, _bias: u64, _n: usize, _k: usize, _extra_scale: f32, _table: u64, _ids: u64, _wts: u64, _slots: u64, _wh: u64, _h: u64, _mb: u64, _nh: usize, _h_off: usize, _step: u64, _t: usize, _pid: u64, _hid: u64, _hmin: i32) -> anyhow::Result<()> {
        anyhow::bail!("{}: MiniCPM5 routing is not implemented", self.name())
    }
    /// Multiply an attention output by the sigmoid of a separate, equally sized gate.
    fn sigmoid_mul(&self, _x: u64, _gate: u64, _n: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: MiniCPM5 attention gate is not implemented", self.name())
    }
    /// Decode routing: `router_topk`, the expert cache lookup (slots[j] = table[ids[j]], -1 = not resident; wh[j] =
    /// wts[j] on a hit, else 0), then the routing and (on a miss) `h` (rows of nh) written to the layer mailbox at
    /// `mb` and its request flag raised. `mb` = 0 skips every mailbox store where `moe_mailbox_optional` holds. `pid`
    /// (0 = none) receives the last token's ids, the prediction the next token's prefetch uses.
    /// `hid`, `hmin`: the host share (see moe_route in kernels.cu); 0, 0 without one. Only CUDA takes it
    /// (`host_share`); the others leave every missed expert to the CPU.
    fn moe_route(&self, p: u64, n: usize, k: usize, extra_scale: f32, table: u64, ids: u64, wts: u64, slots: u64, wh: u64, h: u64, mb: u64, nh: usize, h_off: usize, step: u64, t: usize, pid: u64, sigmoid: bool, hid: u64, hmin: i32) -> anyhow::Result<()>;
    /// `mb` = 0: no CPU part. Otherwise adds the CPU experts' outputs from the mailbox rows region at word
    /// `y_off` (per token: `k` rows of `n` floats in routed order, zero for dropped picks) once its done flag
    /// is `seq`; the sum runs in routed order over every pick (residents from `ye`, misses from the rows) with
    /// separate rounded mul/add, then the shared term. `cap` is the mailbox token capacity.
    fn moe_combine(&self, x: u64, ye: u64, w: u64, k: usize, sh: u64, sg: u64, mb: u64, y_off: usize, cap: usize, step: u64, slots: u64, n: usize, t: usize) -> anyhow::Result<()>;
    /// Whether `moe_route`/`moe_combine` accept `mb = 0`, i.e. a fully resident expert cache costs the CPU worker
    /// nothing (no mailbox traffic at all). False where the kernels read the mailbox unconditionally (Vulkan).
    /// Most tokens of one `gemvn`/verify forward: 4 unless the backend's kernels take `cpu_worker::TMAX`.
    fn verify_rows(&self) -> usize { 4 }
    /// Total rows (including the root row) a tree verification forward may carry on this backend. 0 means tree
    /// verification is unsupported (chain verification capacity `verify_rows` is unchanged).
    fn tree_verify_rows(&self) -> usize { 0 }
    /// Whether this backend implements native tree verification kernels (tree attention and tree recurrence/commit).
    /// Unsupported backends explicitly return false so callers reject instead of using causal attention for tree rows.
    fn supports_tree_verification(&self) -> bool { false }
    /// Whether `attn_tree` is implemented (tree-masked attention over a shared KV cache).
    fn supports_tree_attention(&self) -> bool { false }
    /// Whether `moe_route` takes a host share and `host_register` can make host memory readable by kernels.
    fn host_share(&self) -> bool { false }

    /// Whether this range is already registered for direct host-to-device DMA.
    fn host_is_pinned(&self, _data: &[u8]) -> bool { false }

    /// Pins `len` bytes at host address `p` and maps them for kernels; returns the device address of `p` (on Windows it
    /// can differ from `p`), or None when either step fails.
    /// The backend releases the registration on drop.
    fn host_register(&self, _p: usize, _len: usize) -> anyhow::Result<Option<u64>> { Ok(None) }
    /// The device address at which kernels read `data` in place over the bus, when `pin_host` registered the pages
    /// under it; None otherwise (CUDA, Vulkan, or bytes outside every registered range).
    fn host_ptr(&self, _data: &[u8]) -> Option<u64> { None }

    /// `n` f32 of `SharedHost` memory, or None where the backend has none (the hand-off then copies through `Vec`s).
    fn alloc_shared_host(&self, _n: usize) -> anyhow::Result<Option<Box<dyn SharedHost>>> { Ok(None) }

    fn moe_mailbox_optional(&self) -> bool { false }

    /// Whether `lora_rows` runs here (CUDA); elsewhere the model adds the expert LoRA deltas on the host.
    fn has_lora_rows(&self) -> bool { false }
    /// LoRA delta of `rows` expert rows: y[d] += mult * sum over rows r of group d (r = d * group ..) of wts[r] *
    /// B_e (A_e x[r]), where e = ids[r] (0 when `nexp` is 1) and rows with gate[r] < 0 are skipped (wts 0: weight 1).
    /// A is nexp x rank x n, B nexp x ne x rank (f32). x rows of n floats, or with xq != 0 the `quant_xq` int8 rows of
    /// all `rows`. tmp: rows * rank floats. y rows are ne apart.
    fn lora_rows(&self, _a: u64, _b: u64, _rank: usize, _n: usize, _ne: usize, _nexp: usize, _x: u64, _xq: u64, _rows: usize,
                 _ids: u64, _gate: u64, _wts: u64, _mult: f32, _tmp: u64, _group: usize, _y: u64) -> anyhow::Result<()> {
        anyhow::bail!("{}: lora_rows not implemented", self.name())
    }

    /// Whether the SoloSpec LiteTree scorer kernels (`litetree_project`/`litetree_score`) are implemented here (CUDA).
    fn supports_litetree_scorer(&self) -> bool { false }

    /// Project `n_tokens` compact BF16 embedding rows into unary/child/parent LiteTree tables. `embed_bf16` holds
    /// `n_tokens * d_embed` little-endian BF16 words; `w` is `[d_embed]`, `wv`/`wu` are `[r * d_embed]` FP32. Outputs:
    /// `unary` `[n_tokens]`, `child` `[n_tokens * r]`, `parent` `[n_tokens * r]`; `parent_raw` is scratch of the same
    /// size. All addresses are device addresses; BF16/FP32 rounding matches [`crate::solospec::project_vocab_f32`].
    #[allow(clippy::too_many_arguments)]
    fn litetree_project(&self, _embed_bf16: u64, _n_tokens: usize, _d_embed: usize, _r: usize,
                        _w: u64, _wv: u64, _wu: u64,
                        _unary: u64, _child: u64, _parent: u64, _parent_raw: u64) -> anyhow::Result<()> {
        anyhow::bail!("{}: litetree_project not implemented (SoloSpec LiteTree scorer requires CUDA; CPU scorer fallback)", self.name())
    }

    /// Run the full SoloSpec LiteTree scorer (`crate::solospec::LiteTreeScorer::scores`) on compact projection tables.
    /// All buffers are device addresses; scratch buffers are sized from the head config. See [`LiteTreeScoreParams`].
    fn litetree_score(&self, _p: &LiteTreeScoreParams) -> anyhow::Result<()> {
        anyhow::bail!("{}: litetree_score not implemented (SoloSpec LiteTree scorer requires CUDA; CPU scorer fallback)", self.name())
    }

    /// Whether `solospec_topk` runs the fused SoloSpec draft top-K + log-softmax kernel here (CUDA).
    fn supports_solospec_topk(&self) -> bool { false }

    /// Fused per-row top-K selection + full-vocabulary log-softmax over draft candidate logits on device.
    /// Candidate order matches the CPU SoloSpec selection: finite logits only, tie-break by ascending token index
    /// under `f32::total_cmp`, excluding `mask_token` and the `eos` list. The log-sum-exp covers the full vocabulary
    /// (including excluded tokens) and uses a deterministic device reduction order. `part` is caller-provided scratch.
    fn solospec_topk(&self, _p: &SolospecTopkParams) -> anyhow::Result<()> {
        anyhow::bail!("{}: solospec_topk not implemented (SoloSpec compact top-K requires CUDA)", self.name())
    }

    /// Whether `lora_delta` runs the SoloSpec draft-lane dense LoRA delta on this backend (CUDA). Other
    /// backends fail closed; the draft lane runs its parser/reference delta on the host instead.
    fn supports_lora_delta(&self) -> bool { false }

    /// SoloSpec draft-lane dense LoRA delta `y += scale * B(A x)` for `rows` token rows. `a` is a device
    /// buffer of `rank x in_dim` FP32 values (row-major), `b` is `out_dim x rank` FP32, `x` holds `rows`
    /// rows of stride `x_stride` floats, and `y` holds `rows` rows of stride `y_stride` floats. Order and
    /// BF16/FP32 boundaries match [`crate::ops::lora_delta_apply`] bit-for-bit (sequential FP32 accumulators,
    /// BF16-rounded inputs/weights/delta).
    #[allow(clippy::too_many_arguments)]
    fn lora_delta(&self, _a: u64, _b: u64, _x: u64, _x_stride: usize, _y: u64, _y_stride: usize,
                  _rows: usize, _in_dim: usize, _out_dim: usize, _rank: usize, _scale: f32) -> anyhow::Result<()> {
        anyhow::bail!("{}: lora_delta not implemented (SoloSpec draft-lane LoRA is supported on CUDA and the CPU reference)", self.name())
    }

    /// Whether `moe_prefetch` does anything here (CUDA: yes; Vulkan: no kernel, the knob is ignored).
    fn moe_prefetch_supported(&self) -> bool { false }

    /// Hint into L2 the cached slots of the experts `ids` of a layer (`table` maps expert to slot, -1 = on the CPU):
    /// `STRATA_MOE_PREFETCH`, a performance knob only. A no-op where `moe_prefetch_supported` is false.
    fn moe_prefetch(&self, ids: u64, k: usize, table: u64, base: u64, stride: usize, bytes: usize) -> anyhow::Result<()> {
        let _ = (ids, k, table, base, stride, bytes);
        Ok(())
    }

    /// Whether `dense_prefetch` does anything here (HIP on gfx12 only).
    fn dense_prefetch_supported(&self) -> bool { false }

    /// While the CPU worker computes this layer's missed experts, read the next layer's dense weights into L2 / the
    /// Infinity Cache. `ranges`: `nr` pairs (address, bytes) of `u64` on the device. Returns at once when none of
    /// the `kt` `slots` missed, and stops when the worker's done flag in `mb` shows `step[1]`. `STRATA_DENSE_PREFETCH`,
    /// a performance knob only. A no-op where `dense_prefetch_supported` is false.
    fn dense_prefetch(&self, mb: u64, slots: u64, kt: usize, step: u64, ranges: u64, nr: usize) -> anyhow::Result<()> {
        let _ = (mb, slots, kt, step, ranges, nr);
        Ok(())
    }

    /// `moe_gemv` of the down experts (`k` slots per token, x pre-quantized at `xq` when not 0) into `ye`, then
    /// `moe_combine` of ye into x.
    fn moe_down_combine(&self, ty: GgmlType, rows: usize, cols: usize, w: u64, stride: usize, slots: u64, k: usize, h: u64, ye: u64, xq: u64,
                        x: u64, wh: u64, sh: u64, sg: u64, mb: u64, y_off: usize, cap: usize, step: u64, t: usize) -> anyhow::Result<()> {
        self.moe_gemv(ty, rows, cols, w, stride, slots, t * k, h, cols, 1, ye, None, xq)?;
        self.moe_combine(x, ye, wh, k, sh, sg, mb, y_off, cap, step, slots, rows, t)
    }
    /// Exact KLSB down GEMV + weighted combine (the `moe_down_combine` of a sidecar layer): `rec0`/`idx0` are zero
    /// for decoded BF16 slots; otherwise the sidecar slot bases as in `moe_gemv_klsb`. The default is the two exact
    /// launches; a backend may fuse them without changing any bit.
    #[allow(clippy::too_many_arguments)]
    fn moe_down_combine_klsb(&self, ty: GgmlType, rows: usize, cols: usize, w: u64, stride: usize,
                             rec0: u64, idx0: u64, slots: u64, k: usize, ge: u64, xout: u64,
                             ye: u64, scale: f32, wh: u64, sh: u64, sg: u64, mb: u64, y_off: usize, cap: usize,
                             step: u64, t: usize) -> anyhow::Result<()> {
        self.moe_gemv_klsb(ty, rows, cols, w, stride, rec0, idx0, slots, t * k, ge, cols, 1, ye, scale)?;
        self.moe_combine(xout, ye, wh, k, sh, sg, mb, y_off, cap, step, slots, rows, t)
    }
    /// As `moe_down_combine_klsb` with KLSB kernel mode flags for compressed slots.
    #[allow(clippy::too_many_arguments)]
    fn moe_down_combine_klsb_mode(&self, ty: GgmlType, rows: usize, cols: usize, w: u64, stride: usize,
                                  rec0: u64, idx0: u64, slots: u64, k: usize, ge: u64, xout: u64,
                                  ye: u64, scale: f32, wh: u64, sh: u64, sg: u64, mb: u64, y_off: usize, cap: usize,
                                  step: u64, t: usize, mode: u32) -> anyhow::Result<()> {
        self.moe_gemv_klsb_mode(ty, rows, cols, w, stride, rec0, idx0, slots, t * k, ge, cols, 1, ye, scale, mode)?;
        self.moe_combine(xout, ye, wh, k, sh, sg, mb, y_off, cap, step, slots, rows, t)
    }
}

/// Typed copies. Positions and counts are in elements of `T`.
impl<'a> dyn Backend + 'a {
    /// Zeroed buffer of `n` values of `T`.
    pub fn zeros<T: Plain>(&self, n: usize) -> anyhow::Result<Buf> { self.alloc(n * size_of::<T>()) }

    /// Copy `src` into `dst` from element `at` on.
    pub fn put<T: Plain>(&self, src: &[T], dst: &Buf, at: usize) -> anyhow::Result<()> {
        let b = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), size_of_val(src)) };
        self.htod(b, dst, at * size_of::<T>())
    }

    /// `n` values of `T` from `src`, starting at element `at`.
    pub fn get<T: Plain>(&self, src: &Buf, at: usize, n: usize) -> anyhow::Result<Vec<T>> {
        let mut v = vec![T::default(); n];
        let b = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), n * size_of::<T>()) };
        self.dtoh(src, at * size_of::<T>(), b)?;
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::{check_devices, check_margin, device_order};

    /// Issue 340: 22 MiB with 751 MiB free under a 768 MiB margin passes; past half the margin it is refused.
    #[test]
    fn margin_floor_lets_small_buffers_dip_into_half_the_margin() {
        const M: usize = 1 << 20;
        assert!(check_margin(22 * M, 751 * M, 768 * M).is_ok());
        assert!(check_margin(100 * M, 900 * M, 768 * M).is_ok());
        assert!(check_margin(400 * M, 751 * M, 768 * M).is_err());
        assert!(check_margin(0, 383 * M, 768 * M).is_err());
    }

    #[test]
    fn hip_refuses_a_device_split_and_nothing_else() {
        assert!(check_devices(Some("hip"), &[0, 1]).is_err());
        assert!(check_devices(Some("hip"), &[0]).is_ok());
        assert!(check_devices(Some("cuda"), &[0, 1]).is_ok());
        assert!(check_devices(None, &[0, 1]).is_ok());
    }

    /// Identifiers are letters here. Two cards of one model have one name and two identifiers, so names play no part.
    #[test]
    fn a_gpu_index_is_the_same_card_on_cuda_and_vulkan() {
        // CUDA counts the faster card first, Vulkan in bus order (the 5060 Ti and 3060 of the report).
        assert_eq!(device_order(&[Some('T'), Some('S')], &['S', 'T']), [Some(1), Some(0)]);
        // Two cards of the same model, and an integrated GPU that CUDA does not know: it follows the CUDA devices.
        assert_eq!(device_order(&[Some('B'), Some('A')], &['A', 'I', 'B']), [Some(2), Some(0), Some(1)]);
        // CUDA device 0 is not usable on Vulkan (filtered out): index 0 fails, index 1 is still CUDA's card 1.
        assert_eq!(device_order(&[Some('A'), Some('B')], &['B']), [None, Some(0)]);
        // A CUDA device without identifier takes the first Vulkan device that no CUDA device names.
        assert_eq!(device_order(&[None, Some('B')], &['B', 'A']), [Some(1), Some(0)]);
        // No CUDA (AMD, Intel, llvmpipe), or no identifier at all: Vulkan's own order, as before.
        assert_eq!(device_order(&[], &['A', 'B']), [Some(0), Some(1)]);
        assert_eq!(device_order(&[None, None], &['A', 'B']), [Some(0), Some(1)]);
        assert_eq!(device_order::<char>(&[Some('A')], &[]), [None]);
    }
}
